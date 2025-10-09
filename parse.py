#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse (convert) documents in an input folder to Markdown using docling.
Optionally annotates per-figure content with a Vision-Language Model (SmolVLM / Granite):
 - Runs strict Chart-QA for NMC811 battery figures (JSON) and appends to Markdown
 - Optionally asks a custom question per figure and appends the answer under each figure
 - Optionally appends a CSV row with extracted metrics

Usage:
  python parse.py --input-dir ./yadisk_download --output-dir ./output \
      [--test] [--force-overwrite] \
      [--annotate-figures] [--vlm granite|smolvlm|repo] [--repo-id ...] \
      [--scale 2.5] [--embed-images] [--do-chart-qa] [--csv-out out/nmc811.csv] \
      [--figure-question "Your question here"]
"""

import argparse
import sys
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from functools import lru_cache

from tqdm import tqdm

SUPPORTED_EXTS = {".pdf", ".doc", ".docx"}

def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)

# -------------------- processed index --------------------

def load_index(index_path: Path) -> Dict:
    if index_path.exists():
        try:
            with index_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {"items": []}
    return {"items": []}

def save_index(index_path: Path, data: Dict):
    index_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = index_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(index_path)

def make_processed_key(name: str, size: int) -> str:
    return f"{name}|{size}"

# -------------------- Docling / VLM integration --------------------

def ensure_docling() -> bool:
    try:
        from docling.document_converter import DocumentConverter  # noqa: F401
        return True
    except Exception as ex:
        eprint("Failed to import docling:", ex)
        eprint("Install: pip install 'docling[vlm]'")
        return False

# ---- Chart-QA (строгий JSON) по NMC811, ТОЛЬКО по содержимому картинки
CHART_QA_SYSTEM_PROMPT = """You are "NMC811 Minimal Extractor (Chart-only)", a precise extractor for Li-ion battery charts.

SCOPE (chart-only)
- Extract ONLY if the figure is about NMC811 (LiNi0.8Mn0.1Co0.1O2; allow Li1±δNi0.8Mn0.1Co0.1O2; synonyms: NMC811, NCM811).
  If NMC811 is absent in the image, set "relevance":"not_nmc811" and leave numeric fields null.

WHAT TO RETURN
Return STRICT JSON (UTF-8, no prose), keys in EXACT order:
{
  "article_title": string|null,
  "doi": string|null,
  "voltage_range_v": string|null,
  "first_discharge_capacity_mAh_g": number|null,
  "initial_coulombic_efficiency_pct": number|null,
  "relevance": "nmc811" | "not_nmc811"
}

NORMALIZATION RULES (chart-only)
- Numbers: plain digits with decimal point "."; no units or percent signs in values.
- Voltage range: normalize to "lower-upper" (e.g., "2.8-4.3").
- Prefer half-cell room-temperature main condition if multiple are printed; choose the most emphasized.
- Use only explicit numbers visible in the figure; do not invent. If absent, leave null.
- DOI and title are usually NOT inside figures; if not visible, keep them null.

Answer with STRICT JSON ONLY.
"""

CSV_COLUMNS = [
    "File",
    "Article title",
    "DOI",
    "Voltage range (V)",
    "First discharge capacity (mAh/g)",
    "Initial Coulombic Efficiency (%)",
]

def _extract_first_json_block(text: str) -> Optional[dict]:
    import re, json as _json
    start_idxs = [m.start() for m in re.finditer(r"\{", text)]
    for s in start_idxs:
        depth = 0
        for i, ch in enumerate(text[s:], start=s):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[s:i + 1]
                    try:
                        return _json.loads(chunk)
                    except Exception:
                        break
    return None

def _score_answer(ans: dict) -> int:
    score = 0
    if ans.get("relevance") == "nmc811":
        score += 2
    if ans.get("voltage_range_v"):
        score += 1
    if ans.get("first_discharge_capacity_mAh_g") is not None:
        score += 2
    if ans.get("initial_coulombic_efficiency_pct") is not None:
        score += 2
    return score

def _normalize_for_csv(best: dict, source_path: str, title_hint: Optional[str]) -> Dict[str, Optional[str]]:
    row = {
        "File": source_path,
        "Article title": best.get("article_title") or title_hint or None,
        "DOI": best.get("doi") or None,
        "Voltage range (V)": best.get("voltage_range_v") or None,
        "First discharge capacity (mAh/g)": best.get("first_discharge_capacity_mAh_g"),
        "Initial Coulombic Efficiency (%)": best.get("initial_coulombic_efficiency_pct"),
    }
    for k in ["First discharge capacity (mAh/g)", "Initial Coulombic Efficiency (%)"]:
        v = row[k]
        if isinstance(v, (int, float)):
            row[k] = f"{float(v)}"
        elif v is None:
            row[k] = None
    return row

def _append_csv(csv_path: Path, row: Dict[str, Optional[str]]) -> None:
    import csv
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow({c: row.get(c) for c in CSV_COLUMNS})

def _repo_from_choice(vlm_choice: str, repo_id: Optional[str]) -> str:
    if vlm_choice == "smolvlm":
        return repo_id or "HuggingFaceTB/SmolVLM-256M-Instruct"
    if vlm_choice == "granite":
        return repo_id or "ibm-granite/granite-vision-3.3-2b"
    if vlm_choice == "repo":
        if not repo_id:
            raise ValueError("--repo-id is required when --vlm repo")
        return repo_id
    raise ValueError(f"Unsupported --vlm value: {vlm_choice}")

@lru_cache(maxsize=4)
def _load_vlm(repo_id: str):
    import torch
    from transformers import AutoProcessor, AutoModelForVision2Seq
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(repo_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        repo_id, torch_dtype=dtype, trust_remote_code=True
    ).to(device)
    return processor, model, device

def _call_vlm_transformers(repo_id: str, pil_image, prompt_text: str, max_new_tokens: int = 800) -> str:
    import torch
    processor, model, device = _load_vlm(repo_id)
    messages = [{
        "role": "user",
        "content": [{"type": "image"},
                    {"type": "text", "text": prompt_text}]
    }]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(text=prompt, images=[pil_image], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens, temperature=0.0, do_sample=False
        )
    gen_only = out_ids[:, inputs["input_ids"].shape[1]:]
    text = processor.batch_decode(gen_only, skip_special_tokens=True)[0]
    return text.strip()

def _build_generic_question_prompt(question: str) -> str:
    return (
        "You are a precise chart analyst.\n"
        "Use ONLY the content visible INSIDE THIS FIGURE (axes, ticks, legend, labels, callouts).\n"
        "Answer CONCISELY in Markdown (<=5 sentences). If there are numeric values, quote them exactly.\n"
        "No speculation.\n\n"
        f"Question: {question}"
    )

# -------------------- Conversion (docling) --------------------

def _make_converter(pdf_scale: float):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    pipeline_options = PdfPipelineOptions()
    pipeline_options.images_scale = float(pdf_scale)
    pipeline_options.generate_picture_images = True
    pipeline_options.generate_page_images = False
    pipeline_options.do_picture_description = False  # мы делаем своё Chart-QA, дефолт выключаем

    converter = DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)}
    )
    return converter

def _convert_doc(converter, src_path: Path):
    """
    Returns: (doc, input_kind)
      input_kind in {"pdf", "docx", "doc->pdf"}
    """
    import shutil, subprocess
    suffix = src_path.suffix.lower()
    if suffix == ".doc":
        if shutil.which("libreoffice"):
            tmp_dir = src_path.parent / ".tmp_doc2pdf"
            tmp_dir.mkdir(exist_ok=True)
            out_pdf = tmp_dir / (src_path.stem + ".pdf")
            cmd = [
                "libreoffice", "--headless", "--convert-to", "pdf",
                "--outdir", str(tmp_dir), str(src_path)
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            conv = converter.convert(str(out_pdf))
            return conv.document, "doc->pdf"
        else:
            raise RuntimeError("LibreOffice is not installed, .doc is not supported. Install: sudo apt install -y libreoffice")
    else:
        conv = converter.convert(str(src_path))
        kind = "pdf" if suffix == ".pdf" else "docx"
        return conv.document, kind

def _save_markdown(doc, md_path: Path, embed_images: bool):
    from docling_core.types.doc import ImageRefMode
    md_path.parent.mkdir(parents=True, exist_ok=True)
    image_mode = ImageRefMode.EMBEDDED if embed_images else ImageRefMode.REFERENCED
    doc.save_as_markdown(md_path, image_mode=image_mode)

def _annotate_figures_and_append_md(
    doc,
    source_file: Path,
    out_dir: Path,
    md_path: Path,
    vlm_choice: str,
    repo_id: Optional[str],
    do_chart_qa: bool,
    figure_question: Optional[str],
    csv_out: Optional[Path],
):
    from PIL import Image
    from docling_core.types.doc import PictureItem
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    title_hint = getattr(doc, "name", None)
    qa_repo = _repo_from_choice(vlm_choice, repo_id)

    ann_lines: List[str] = []
    ann_lines.append("\n\n---\n\n## Figure annotations\n")

    if not getattr(doc, "pictures", None):
        ann_lines.append("_No figures detected in the document._\n")
    else:
        best_chart_candidate: Optional[dict] = None  # not strictly needed, но оставим
        for idx, pic in enumerate(doc.pictures, start=1):
            # Сохранить изображение фигуры
            fig_file = figures_dir / f"{source_file.stem}-figure-{idx:03d}.png"
            try:
                if isinstance(pic, PictureItem):
                    pic.get_image(doc).save(fig_file, "PNG")
                else:
                    # fallback
                    pic.image.pil_image.save(fig_file, "PNG")
            except Exception as ex:
                eprint(f"[figure save error] {source_file.name} Figure {idx}: {ex}")
                fig_file = None

            # Подпись
            caption = ""
            try:
                caption = pic.caption_text(doc=doc) or ""
            except Exception:
                pass

            # Заголовок секции по фигуре
            ann_lines.append(f"\n### Figure {idx}\n")
            if fig_file is not None:
                rel = fig_file.relative_to(out_dir)
                ann_lines.append(f"![Figure {idx}]({rel.as_posix()})\n")
            if caption.strip():
                ann_lines.append(f"**Caption (as in paper):** {caption}\n")

            # --- Chart-QA JSON (строго по NMC811)
            if do_chart_qa and fig_file is not None and fig_file.exists():
                try:
                    image = Image.open(fig_file).convert("RGB")
                    raw = _call_vlm_transformers(qa_repo, image, CHART_QA_SYSTEM_PROMPT, max_new_tokens=800)
                    cand = _extract_first_json_block(raw) or {}
                    ann_lines.append(f"\n**Chart-QA (NMC811, chart-only) JSON:**\n")
                    try:
                        pretty = json.dumps(cand, ensure_ascii=False, indent=2)
                        ann_lines.append("```json\n" + pretty + "\n```\n")
                    except Exception:
                        # если распарсить не удалось — положим необработанный фрагмент
                        ann_lines.append("```\n" + (raw[:1200] if isinstance(raw, str) else str(raw)) + "\n```\n")

                    # для CSV
                    if isinstance(cand, dict) and csv_out:
                        row = _normalize_for_csv(cand, str(source_file), title_hint)
                        _append_csv(csv_out, row)

                    # запомним лучший (не обязателен, но полезно)
                    if isinstance(cand, dict):
                        if best_chart_candidate is None or _score_answer(cand) > _score_answer(best_chart_candidate):
                            best_chart_candidate = cand
                except Exception as ex:
                    ann_lines.append(f"\n_Chart-QA failed: {ex}_\n")

            # --- Произвольный вопрос к рисунку
            if figure_question and fig_file is not None and fig_file.exists():
                try:
                    image = Image.open(fig_file).convert("RGB")
                    prompt = _build_generic_question_prompt(figure_question)
                    ans = _call_vlm_transformers(qa_repo, image, prompt, max_new_tokens=600)
                    ann_lines.append(f"\n**Answer (custom question):**\n\n{ans}\n")
                except Exception as ex:
                    ann_lines.append(f"\n_Custom question failed: {ex}_\n")

    with md_path.open("a", encoding="utf-8") as fp:
        fp.write("\n".join(ann_lines))

# -------------------- scanning & main loop --------------------

def scan_local_docs(input_dir: Path) -> List[Dict]:
    items: List[Dict] = []
    for p in input_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            try:
                st = p.stat()
                items.append({
                    "abs": p,
                    "rel": str(p.relative_to(input_dir)),
                    "name": p.name,
                    "size": st.st_size,
                    "ext": p.suffix.lower(),
                })
            except Exception:
                pass
    return items

def convert_all(
    input_dir: Path,
    output_dir: Path,
    test: bool,
    force_overwrite: bool,
    annotate_figures: bool,
    vlm_choice: str,
    repo_id: Optional[str],
    scale: float,
    embed_images: bool,
    do_chart_qa: bool,
    figure_question: Optional[str],
    csv_out: Optional[Path],
):
    index_path = output_dir / ".processed_index.json"
    index = load_index(index_path)
    processed_keys = {make_processed_key(it.get("name", ""), it.get("size", -1)) for it in index.get("items", [])}

    docs = scan_local_docs(input_dir)
    total_pdf = sum(1 for d in docs if d["ext"] == ".pdf")
    total_doc = sum(1 for d in docs if d["ext"] == ".doc")
    total_docx = sum(1 for d in docs if d["ext"] == ".docx")

    print(f"Found files: PDF={total_pdf}, DOC={total_doc}, DOCX={total_docx}, total={len(docs)}")

    if not ensure_docling():
        sys.exit(1)

    converter = _make_converter(pdf_scale=scale)

    def should_skip(d: Dict) -> bool:
        key = make_processed_key(d["name"], d["size"])
        return (not force_overwrite) and key in processed_keys

    docs_to_process = [d for d in docs if not should_skip(d)]
    if test:
        docs_to_process = docs_to_process[:5]

    skipped = len(docs) - len(docs_to_process)
    print(f"To process: {len(docs_to_process)} (skipped as already processed: {skipped})")

    successes, failures = 0, 0

    with tqdm(total=len(docs_to_process), unit="file", desc="Converting to Markdown + annotations") as pbar:
        for d in docs_to_process:
            src = d["abs"]
            rel = d["rel"]
            out_rel = str(Path(rel).with_suffix(".md"))
            out_path = output_dir / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                # 1) convert
                doc, kind = _convert_doc(converter, src)

                # 2) save MD with images
                _save_markdown(doc, out_path, embed_images=embed_images)

                # 3) annotate figures (Chart-QA + optional custom question)
                if annotate_figures:
                    _annotate_figures_and_append_md(
                        doc=doc,
                        source_file=src,
                        out_dir=out_path.parent,
                        md_path=out_path,
                        vlm_choice=vlm_choice,
                        repo_id=repo_id,
                        do_chart_qa=do_chart_qa,
                        figure_question=figure_question,
                        csv_out=csv_out,
                    )

                # 4) update index
                key = make_processed_key(d["name"], d["size"])
                if key not in processed_keys:
                    index["items"].append({
                        "name": d["name"],
                        "size": d["size"],
                        "source_rel_path": d["rel"],
                        "output_rel_path": out_rel,
                        "annotated": bool(annotate_figures),
                        "ts": time.time(),
                    })
                    processed_keys.add(key)
                successes += 1
            except Exception as ex:
                eprint(f"[convert error] {rel}: {ex}")
                failures += 1
            finally:
                pbar.update(1)

    save_index(index_path, index)
    print(f"Done. Success: {successes}, errors: {failures}. Markdown at: {output_dir}")

def main():
    parser = argparse.ArgumentParser(description="Convert documents in an input folder to Markdown using docling, with optional per-figure VLM annotations.")
    parser.add_argument("--input-dir", required=True, help="Input folder containing files to convert")
    parser.add_argument("--output-dir", default="output", help="Folder to write Markdown outputs")
    parser.add_argument("--test", action="store_true", help="Test mode: convert only first 5 documents")
    parser.add_argument("--force-overwrite", action="store_true", help="Ignore index and reconvert all")

    # VLM / annotations
    parser.add_argument("--annotate-figures", action="store_true", help="Run per-figure VLM annotations and append to Markdown")
    parser.add_argument("--vlm", default="granite", choices=["smolvlm", "granite", "repo"], help="Which VLM to use for per-figure QA (default: granite)")
    parser.add_argument("--repo-id", default=None, help="HF repo id if --vlm repo, or to override default model")
    parser.add_argument("--scale", type=float, default=2.5, help="Image render scale for PDF figures (try 2–3 for tiny numbers)")
    parser.add_argument("--embed-images", action="store_true", help="Embed images in Markdown (base64) instead of referenced files")

    # Chart-QA (NMC811)
    parser.add_argument("--do-chart-qa", action="store_true", help="Run chart-only extraction of NMC811 metrics (default: off)")
    parser.add_argument("--csv-out", default=None, help="Path to CSV to append a row with extracted metrics")

    # Custom question
    parser.add_argument("--figure-question", default=None, help="Custom question to ask for EACH figure; answer is appended under the figure")

    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.exists():
        eprint(f"Input folder does not exist: {input_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    mode = 'TEST (5 files)' if args.test else 'ALL'
    print(f"Mode: {mode} | force_overwrite={args.force_overwrite} | annotate_figures={args.annotate_figures}")

    csv_out_path = Path(args.csv_out).expanduser().resolve() if args.csv_out else None

    convert_all(
        input_dir=input_dir,
        output_dir=output_dir,
        test=args.test,
        force_overwrite=args.force_overwrite,
        annotate_figures=args.annotate_figures,
        vlm_choice=args.vlm,
        repo_id=args.repo_id,
        scale=args.scale,
        embed_images=args.embed_images,
        do_chart_qa=args.do_chart_qa,
        figure_question=args.figure_question,
        csv_out=csv_out_path,
    )

if __name__ == "__main__":
    main()
