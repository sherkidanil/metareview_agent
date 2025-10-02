#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Parse (convert) documents in an input folder to Markdown using docling.
Shows progress with tqdm. Skips already processed files unless --force-overwrite is provided.

Usage:
  python parse.py --input-dir ./yadisk_download --output-dir ./output [--test] [--force-overwrite]
"""

import argparse
import sys
import json
import time
from pathlib import Path
from typing import List, Dict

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


# -------------------- Conversion (docling) --------------------

def ensure_docling() -> bool:
    try:
        from docling.document_converter import DocumentConverter  # noqa: F401
        return True
    except Exception as ex:
        eprint("Failed to import docling:", ex)
        eprint("Install: pip install docling")
        return False


def convert_with_docling(converter, src_path: Path) -> str:
    """
    Return Markdown string for src_path.
    For .doc (legacy format), if libreoffice is present, convert to a temporary PDF and process it.
    """
    import shutil
    import subprocess

    suffix = src_path.suffix.lower()
    if suffix == ".doc":
        if shutil.which("libreoffice"):
            tmp_dir = src_path.parent / ".tmp_doc2pdf"
            tmp_dir.mkdir(exist_ok=True)
            out_pdf = tmp_dir / (src_path.stem + ".pdf")
            cmd = [
                "libreoffice",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(tmp_dir),
                str(src_path),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            from docling.document_converter import DocumentConverter  # noqa: F401
            doc = converter.convert(str(out_pdf)).document
            md = doc.export_to_markdown()
            return md
        else:
            raise RuntimeError("LibreOffice is not installed, .doc is not supported. Install: sudo apt install -y libreoffice")
    else:
        doc = converter.convert(str(src_path)).document
        md = doc.export_to_markdown()
        return md


def scan_local_docs(input_dir: Path) -> List[Dict]:
    """
    Return list of documents to convert: pdf/doc/docx
    Fields: {"abs": Path, "rel": str, "name": str, "size": int, "ext": str}
    """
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


def convert_all(input_dir: Path, output_dir: Path, test: bool, force_overwrite: bool):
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
    from docling.document_converter import DocumentConverter
    converter = DocumentConverter()

    def should_skip(d: Dict) -> bool:
        key = make_processed_key(d["name"], d["size"])
        return (not force_overwrite) and key in processed_keys

    docs_to_process = [d for d in docs if not should_skip(d)]
    if test:
        docs_to_process = docs_to_process[:5]

    skipped = len(docs) - len(docs_to_process)
    print(f"To process: {len(docs_to_process)} (skipped as already processed: {skipped})")

    successes, failures = 0, 0

    with tqdm(total=len(docs_to_process), unit="file", desc="Converting to Markdown") as pbar:
        for d in docs_to_process:
            src = d["abs"]
            rel = d["rel"]
            out_rel = str(Path(rel).with_suffix(".md"))
            out_path = output_dir / out_rel
            out_path.parent.mkdir(parents=True, exist_ok=True)

            try:
                md = convert_with_docling(converter, src)
                with out_path.open("w", encoding="utf-8") as f:
                    f.write(md)

                key = make_processed_key(d["name"], d["size"])
                if key not in processed_keys:
                    index["items"].append({
                        "name": d["name"],
                        "size": d["size"],
                        "source_rel_path": d["rel"],
                        "output_rel_path": out_rel,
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
    parser = argparse.ArgumentParser(description="Convert documents in an input folder to Markdown using docling.")
    parser.add_argument("--input-dir", required=True, help="Input folder containing files to convert")
    parser.add_argument("--output-dir", default="output", help="Folder to write Markdown outputs")
    parser.add_argument("--test", action="store_true", help="Test mode: convert only first 5 documents")
    parser.add_argument("--force-overwrite", action="store_true", help="Ignore index and reconvert all")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if not input_dir.exists():
        eprint(f"Input folder does not exist: {input_dir}")
        sys.exit(1)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input:  {input_dir}")
    print(f"Output: {output_dir}")
    print(f"Mode: {'TEST (5 files)' if args.test else 'ALL'} | force_overwrite={args.force_overwrite}")

    convert_all(input_dir, output_dir, test=args.test, force_overwrite=args.force_overwrite)


if __name__ == "__main__":
    main()


