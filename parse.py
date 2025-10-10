#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse (convert) documents in an input folder to Markdown using docling.
Optionally annotates per-figure content with a Vision-Language Model (SmolVLM / Granite):
 - Runs strict Chart-QA for NMC811 battery figures (JSON) and inserts it UNDER each figure
 - Optionally asks a custom question per figure and inserts the answer UNDER each figure
 - Optionally appends a CSV row with extracted metrics

Key requirements implemented:
1) Create output folder as md_{model_approach_name}, store ONLY Markdown (+ figures subfolder).
2) Store ALL figure images under that folder in subfolder 'figures'.
3) Place annotations EXACTLY where figure appears in the Markdown (inline injection).
4) Run for multiple models in one go with --imodels name1,name2,... (e.g. granite_docling_258m,granite_2b,granite_8b)

Usage (single model):
  python parse.py --input-dir ./pdf --imodel granite_2b --annotate-figures --vlm granite \
      --do-chart-qa --csv-out out/nmc811.csv --figure-question "What is compared?"

Usage (multiple models):
  python parse.py --input-dir ./pdf \
      --imodels granite_docling_258m,granite_2b,granite_8b \
      --annotate-figures --vlm granite --do-chart-qa

Repo per model (optional mapping):
  python parse.py --input-dir ./pdf \
      --imodels granite_docling_258m,granite_2b,granite_8b \
      --repo-map granite_docling_258m=ibm-granite/granite-vision-3.3-258m,granite_2b=ibm-granite/granite-vision-3.3-2b

Requirements:
  pip install "docling[vlm]" pillow transformers torch tqdm
"""

DEFAULT_PROMPT = (
    "You are a meticulous scientific figure annotator. "
    "Describe the image with a strong focus on NUMERIC details. "
    "Return Markdown only, with the following sections if applicable:\n"
    "1) **Type & layout** (chart/diagram/photo; subplots)\n"
    "2) **Axes** — titles, units, ranges, and ALL tick labels (verbatim)\n"
    "3) **Legend/series** — exact series names and colors/patterns\n"
    "4) **Data points** — list EVERY value you can read. "
    "For grouped bars or multi-series lines, enumerate by group/series. "
    "Quote digits exactly as shown (do NOT round). If unreadable, write `unreadable`.\n"
    "5) **Text in image** — any labels, callouts, numbers, table cells\n"
    "No speculation. No summaries. Only factual items you can read."
)

import argparse
import sys
import json
import time
import re
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from functools import lru_cache

from tqdm import tqdm

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '5' 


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
    import json as _json
    starts = [m.start() for m in re.finditer(r"\{", text or "")]
    for s in starts:
        depth = 0
        for i, ch in enumerate(text[s:], start=s):
            if ch == "{": depth += 1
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
    if vlm_choice == "granite_2b":
        return repo_id or "ibm-granite/granite-vision-3.3-2b"
    if vlm_choice == "granite_8b":
        return repo_id or "ibm-granite/granite-3.3-8b-instruct"
    if vlm_choice == "granite_docling":
        return repo_id or "ibm-granite/granite-docling-258M"
    if vlm_choice == "repo":
        if not repo_id:
            raise ValueError("--repo-id is required when --vlm repo")
        return repo_id
    raise ValueError(f"Unsupported --vlm value: {vlm_choice}")

@lru_cache(maxsize=8)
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
    pipeline_options.do_picture_description = False  # делаем своё Chart-QA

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

# -------------------- Inline figure injection helpers --------------------

_IMG_MD_RE = re.compile(r'!\[[^\]]*\]\([^)]+\)')  # matches a single Markdown image tag

def _inline_inject_annotations(original_md: str, inline_blocks: List[str]) -> str:
    """
    Replace each image occurrence in the Markdown sequentially with our prepared inline block.
    If images in the doc < len(inline_blocks), we inject for as many as found.
    If images in the doc > len(inline_blocks), leftover images remain unchanged.
    """
    def repl(match):
        nonlocal idx
        if idx < len(inline_blocks):
            block = inline_blocks[idx]
            idx += 1
            return block
        return match.group(0)

    idx = 0
    # Replace images one-by-one in reading order
    return _IMG_MD_RE.sub(repl, original_md)

def _render_inline_block(rel_fig_path: str, figure_idx: int, caption: str,
                         chart_json: Optional[dict], raw_fallback: Optional[str],
                         custom_answer_md: Optional[str]) -> str:
    parts = []
    parts.append(f"![Figure {figure_idx}]({rel_fig_path})\n")
    if caption.strip():
        parts.append(f"**Caption (as in paper):** {caption}\n")
    if chart_json is not None:
        pretty = json.dumps(chart_json, ensure_ascii=False, indent=2)
        parts.append("**Chart-QA (NMC811, chart-only) JSON:**\n")
        parts.append("```json\n" + pretty + "\n```\n")
    elif raw_fallback:
        parts.append("**Chart-QA (raw):**\n")
        parts.append("```\n" + raw_fallback[:1200] + "\n```\n")
    if custom_answer_md:
        parts.append("**Answer (custom question):**\n\n" + custom_answer_md.strip() + "\n")
    # ensure a trailing newline to separate from following text
    return "\n".join(parts).rstrip() + "\n"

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

def _per_model_repo(model_name: str, vlm_choice: str, repo_id: Optional[str], repo_map: Dict[str, str]) -> str:
    # priority: explicit map > global vlm/repo-id
    if model_name in repo_map:
        return repo_map[model_name]
    return _repo_from_choice(vlm_choice, repo_id)

def convert_all_for_model(
    model_name: str,
    input_dir: Path,
    base_output_dir: Optional[Path],
    test: bool,
    force_overwrite: bool,
    annotate_figures: bool,
    vlm_choice: str,
    repo_id: Optional[str],
    repo_map: Dict[str, str],
    scale: float,
    embed_images: bool,
    do_chart_qa: bool,
    figure_question: Optional[str],
    csv_out: Optional[Path],
):
    # --- Folder layout: md_{model_name}/... ; figures under md_{model_name}/figures
    out_root = (base_output_dir or Path.cwd()) / f"md_{model_name}"
    out_root.mkdir(parents=True, exist_ok=True)
    figures_dir = out_root / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    index_path = out_root / ".processed_index.json"
    index = load_index(index_path)
    processed_keys = {make_processed_key(it.get("name", ""), it.get("size", -1)) for it in index.get("items", [])}

    docs = scan_local_docs(input_dir)
    total_pdf = sum(1 for d in docs if d["ext"] == ".pdf")
    total_doc = sum(1 for d in docs if d["ext"] == ".doc")
    total_docx = sum(1 for d in docs if d["ext"] == ".docx")

    print(f"[{model_name}] Found files: PDF={total_pdf}, DOC={total_doc}, DOCX={total_docx}, total={len(docs)}")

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
    print(f"[{model_name}] To process: {len(docs_to_process)} (skipped: {skipped})")

    successes, failures = 0, 0
    qa_repo = _per_model_repo(model_name, vlm_choice, repo_id, repo_map)

    with tqdm(total=len(docs_to_process), unit="file", desc=f"[{model_name}] Converting + inline annotations") as pbar:
        for d in docs_to_process:
            src = d["abs"]
            rel = d["rel"]
            out_rel = str(Path(rel).with_suffix(".md"))
            out_path = out_root / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                # 1) convert
                doc, kind = _convert_doc(converter, src)

                # 2) save initial MD (with docling image refs — we will replace inline)
                _save_markdown(doc, out_path, embed_images=embed_images)

                # 3) Prepare our figures and per-figure annotations to inject inline
                inline_blocks: List[str] = []
                best_chart_candidate: Optional[dict] = None
                title_hint = getattr(doc, "name", None)

                if annotate_figures and getattr(doc, "pictures", None):
                    from PIL import Image
                    from docling_core.types.doc import PictureItem

                    for idx, pic in enumerate(doc.pictures, start=1):
                        # Save our own figure copy into md_{model}/figures/<stem>-figure-###.png
                        fig_file = figures_dir / f"{src.stem}-figure-{idx:03d}.png"
                        caption = ""
                        try:
                            if isinstance(pic, PictureItem):
                                pic.get_image(doc).save(fig_file, "PNG")
                            else:
                                pic.image.pil_image.save(fig_file, "PNG")
                        except Exception as ex:
                            eprint(f"[figure save error] {src.name} Figure {idx}: {ex}")

                        try:
                            caption = pic.caption_text(doc=doc) or ""
                        except Exception:
                            caption = ""

                        chart_json: Optional[dict] = None
                        raw_fallback: Optional[str] = None
                        custom_answer_md: Optional[str] = None

                        # Chart-QA
                        if do_chart_qa and fig_file.exists():
                            try:
                                image = Image.open(fig_file).convert("RGB")
                                raw = _call_vlm_transformers(qa_repo, image, CHART_QA_SYSTEM_PROMPT, max_new_tokens=800)
                                cand = _extract_first_json_block(raw)
                                if isinstance(cand, dict):
                                    chart_json = cand
                                    # CSV row
                                    # NB: File path in CSV — original source path for traceability
                                    row = _normalize_for_csv(cand, str(src), title_hint)
                                    if csv_out:
                                        _append_csv(csv_out, row)
                                    if (best_chart_candidate is None) or (_score_answer(cand) > _score_answer(best_chart_candidate)):
                                        best_chart_candidate = cand
                                else:
                                    raw_fallback = raw if isinstance(raw, str) else str(raw)
                            except Exception as ex:
                                raw_fallback = f"Chart-QA failed: {ex}"

                        # Custom question
                        if figure_question and fig_file.exists():
                            try:
                                image = Image.open(fig_file).convert("RGB")
                                prompt = _build_generic_question_prompt(figure_question)
                                ans = _call_vlm_transformers(qa_repo, image, prompt, max_new_tokens=600)
                                custom_answer_md = ans
                            except Exception as ex:
                                custom_answer_md = f"_Custom question failed: {ex}_"

                        rel_fig_path = fig_file.relative_to(out_root).as_posix()
                        block = _render_inline_block(
                            rel_fig_path=rel_fig_path,
                            figure_idx=idx,
                            caption=caption,
                            chart_json=chart_json,
                            raw_fallback=raw_fallback,
                            custom_answer_md=custom_answer_md,
                        )
                        inline_blocks.append(block)

                # 4) Read original MD and inject inline blocks after EACH image exactly in place
                # If no annotate_figures -> we still rewrite image links to our figures to satisfy requirement 1/2.
                original_md = out_path.read_text(encoding="utf-8")

                # If we didn't annotate but still must ensure images live under figures/, prepare replacements with just the image tag.
                if not inline_blocks and getattr(doc, "pictures", None):
                    # Create bare figure files and blocks matching picture count, no annotations.
                    from docling_core.types.doc import PictureItem
                    from PIL import Image

                    for idx, pic in enumerate(doc.pictures, start=1):
                        fig_file = figures_dir / f"{src.stem}-figure-{idx:03d}.png"
                        try:
                            if isinstance(pic, PictureItem):
                                pic.get_image(doc).save(fig_file, "PNG")
                            else:
                                pic.image.pil_image.save(fig_file, "PNG")
                        except Exception as ex:
                            eprint(f"[figure save error] {src.name} Figure {idx}: {ex}")
                        rel_fig_path = fig_file.relative_to(out_root).as_posix()
                        block = f"![Figure {idx}]({rel_fig_path})\n"
                        inline_blocks.append(block)

                if inline_blocks:
                    new_md = _inline_inject_annotations(original_md, inline_blocks)
                else:
                    new_md = original_md  # no figures at all; keep as is

                out_path.write_text(new_md, encoding="utf-8")

                # 5) update index
                key = make_processed_key(d["name"], d["size"])
                if key not in processed_keys:
                    index["items"].append({
                        "name": d["name"],
                        "size": d["size"],
                        "source_rel_path": d["rel"],
                        "output_rel_path": out_rel,
                        "annotated": bool(annotate_figures),
                        "model": model_name,
                        "ts": time.time(),
                    })
                    processed_keys.add(key)
                successes += 1
            except Exception as ex:
                eprint(f"[convert error][{model_name}] {rel}: {ex}")
                failures += 1
            finally:
                pbar.update(1)

    save_index(index_path, index)
    print(f"[{model_name}] Done. Success: {successes}, errors: {failures}. Markdown at: {out_root}")

def parse_repo_map(arg: Optional[str]) -> Dict[str, str]:
    """
    Parse --repo-map like: "granite_2b=ibm-granite/granite-vision-3.3-2b,granite_docling_258m=ibm-granite/granite-vision-3.3-258m"
    """
    if not arg:
        return {}
    mapping: Dict[str, str] = {}
    for item in arg.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Bad --repo-map pair (expected name=repo): {item}")
        name, repo = item.split("=", 1)
        mapping[name.strip()] = repo.strip()
    return mapping

def main():
    parser = argparse.ArgumentParser(description="Convert documents in an input folder to Markdown using docling, placing inline per-figure VLM annotations exactly at each image position.")
    parser.add_argument("--input-dir", required=True, help="Input folder containing .pdf/.doc/.docx")
    # Model selection (folder naming):
    parser.add_argument("--imodel", default=None, help="Single model_approach_name (output folder will be md_{name})")
    parser.add_argument("--imodels", default=None, help="Comma-separated list of model_approach_names to run in one go")
    parser.add_argument("--output-dir", default=None, help="Base output dir (default: current working dir); each run will create md_{name} inside")

    parser.add_argument("--test", action="store_true", help="Test mode: convert only first 5 documents")
    parser.add_argument("--force-overwrite", action="store_true", help="Ignore index and reconvert all")

    # VLM / annotations
    parser.add_argument("--annotate-figures", action="store_true", help="Run per-figure VLM annotations and insert inline")
    parser.add_argument("--vlm", default="granite", choices=["smolvlm", "granite_2b", "granite_8b", 
                                                             "granite_docling", "repo"], help="Which VLM to use (default: granite)")
    parser.add_argument("--repo-id", default=None, help="HF repo id if --vlm repo, or to override default model")
    parser.add_argument("--repo-map", default=None, help="Override repo per model name, e.g. name1=hf/repo1,name2=hf/repo2")
    parser.add_argument("--scale", type=float, default=2.5, help="Image render scale for PDF figures")
    parser.add_argument("--embed-images", action="store_true", help="(Not recommended) Embed images in Markdown (base64)")

    # Chart-QA (NMC811)
    parser.add_argument("--do-chart-qa", action="store_true", help="Run chart-only extraction of NMC811 metrics")
    parser.add_argument("--csv-out", default=None, help="Path to CSV to append a row with extracted metrics")

    # Custom question
    parser.add_argument("--figure-question", default=DEFAULT_PROMPT, help="Custom question to ask for EACH figure; answer is inserted under the figure")

    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists():
        eprint(f"Input folder does not exist: {input_dir}")
        sys.exit(1)

    base_output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else None
    csv_out_path = Path(args.csv_out).expanduser().resolve() if args.csv_out else None
    repo_map = parse_repo_map(args.repo_map)

    # Decide models to run
    models: List[str] = []
    if args.imodels:
        models = [m.strip() for m in args.imodels.split(",") if m.strip()]
    elif args.imodel:
        models = [args.imodel.strip()]
    else:
        # Fallback to a generic name if nothing provided
        models = ["default"]

    print(f"Input:  {input_dir}")
    print(f"Models: {models}")
    if base_output_dir:
        print(f"Base output dir: {base_output_dir} (each model → md_{{name}})")
    else:
        print(f"Base output dir: {Path.cwd()} (each model → md_{{name}})")
    print(f"Mode: {'TEST (5 files)' if args.test else 'ALL'} | force_overwrite={args.force_overwrite} | annotate_figures={args.annotate_figures}")

    # Process each model
    for model_name in models:
        convert_all_for_model(
            model_name=model_name,
            input_dir=input_dir,
            base_output_dir=base_output_dir,
            test=args.test,
            force_overwrite=args.force_overwrite,
            annotate_figures=args.annotate_figures,
            vlm_choice=args.vlm,
            repo_id=args.repo_id,
            repo_map=repo_map,
            scale=args.scale,
            embed_images=args.embed_images,
            do_chart_qa=args.do_chart_qa,
            figure_question=args.figure_question,
            csv_out=csv_out_path,
        )

if __name__ == "__main__":
    main()
