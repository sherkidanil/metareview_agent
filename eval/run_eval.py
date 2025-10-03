#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run evaluation pipeline:
- Parse PDFs from eval/pdfs → Markdown in eval/md (conditionally; skipped if all needed .md exist)
- Extract answers from Markdown using extract.py
- Write eval/eval_answers.yml mirroring eval_dataset.yml with an added 'answer' per task

Focus tasks: doi, voltage, voltage_min, voltage_max, capacity, coulombic_efficiency

Usage:
  python eval/run_eval.py

Optional env:
  EVAL_DATASET: path to dataset YAML (default: eval/eval_dataset.yml)
  EVAL_PDFS:    dir with PDFs         (default: eval/pdfs)
  MD_OUT:       dir for Markdown      (default: eval/md)
  ANSWERS_OUT:  path to answers YAML  (default: eval/eval_answers.yml)
  RAW_CSV_OUT:  path to raw CSV       (default: eval/eval_raw.csv)
"""

from __future__ import annotations

import os
import csv
import sys
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure project root is on sys.path so we can import top-level modules
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import yaml  # type: ignore
except Exception as ex:
    print("PyYAML is required. Install: pip install pyyaml", file=sys.stderr)
    raise

# Local modules
import parse as parse_mod  # parse.py
import extract as extract_mod  # extract.py


def read_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def write_yaml(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def compute_md_path(md_root: Path, dataset_file_field: str) -> Path:
    # dataset 'file' looks like 'pdfs/Some File.pdf'. Our input_dir will be eval/pdfs,
    # so relative part to 'pdfs' is the filename (possibly with subdirs in future).
    rel = Path(dataset_file_field)
    try:
        rel = rel.relative_to("pdfs")
    except Exception:
        # If already relative, keep as-is
        rel = rel
    return (md_root / rel).with_suffix(".md")


def extract_answers_for_tasks(rec: Dict[str, Any], task: Dict[str, Any]) -> Optional[Any]:
    t = str(task.get("type", "")).strip().lower()
    if t == "doi":
        return rec.get("doi")
    if t == "voltage":
        return rec.get("voltage_range_v")
    if t in {"voltage_min", "voltage_max"}:
        vr = rec.get("voltage_range_v")
        if isinstance(vr, str) and "-" in vr:
            parts = vr.split("-", 1)
            if len(parts) == 2:
                lo, hi = parts[0].strip(), parts[1].strip()
                return lo if t == "voltage_min" else hi
        return None
    if t == "capacity":
        # Dataset expects first discharge capacity; map accordingly
        return rec.get("first_discharge_capacity_mAh_g")
    if t == "coulombic_efficiency":
        return rec.get("initial_coulombic_efficiency_pct")
    # Unsupported task types are ignored for now
    return None


def main() -> int:
    dataset_path = Path(os.environ.get("EVAL_DATASET", PROJECT_ROOT / "eval" / "eval_dataset.yml"))
    pdfs_dir = Path(os.environ.get("EVAL_PDFS", PROJECT_ROOT / "eval" / "pdfs"))
    md_out = Path(os.environ.get("MD_OUT", PROJECT_ROOT / "eval" / "md"))
    answers_out = Path(os.environ.get("ANSWERS_OUT", PROJECT_ROOT / "eval" / "eval_answers.yml"))
    raw_csv_out = Path(os.environ.get("RAW_CSV_OUT", PROJECT_ROOT / "eval" / "eval_raw.csv"))

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}", file=sys.stderr)
        return 1
    if not pdfs_dir.exists():
        print(f"PDF directory not found: {pdfs_dir}", file=sys.stderr)
        return 1

    dataset = read_yaml(dataset_path)
    if not isinstance(dataset, list):
        print("Dataset YAML must be a list of items.", file=sys.stderr)
        return 1

    # 1) Ensure md dir exists; do NOT clean it
    md_out.mkdir(parents=True, exist_ok=True)

    # 2) Conditionally convert PDFs → Markdown
    # Skip conversion entirely if all required .md files already exist
    required_md_paths: List[Path] = []
    for item in dataset:
        file_field = item.get("file")
        if not file_field:
            continue
        required_md_paths.append(compute_md_path(md_out, str(file_field)))

    missing_md = [p for p in required_md_paths if not p.exists()]
    if missing_md:
        try:
            # Do not force overwrite; parse.py will skip already processed docs by index
            parse_mod.convert_all(pdfs_dir, md_out, test=False, force_overwrite=False)
        except SystemExit as se:
            # parse.convert_all may sys.exit on missing docling; surface meaningful message
            print(f"Conversion failed (docling likely missing). {se}", file=sys.stderr)
            return 1
        except Exception as ex:
            print(f"Conversion failed: {ex}", file=sys.stderr)
            return 1
    else:
        print("All required Markdown files already exist. Skipping conversion step.")

    # 3) Extract answers per dataset item
    llm = extract_mod.make_llm()
    results: List[Dict[str, Any]] = []
    csv_rows: List[Dict[str, Optional[str]]] = []

    total_items = len(dataset)
    print(f"Starting extraction for {total_items} dataset items...")

    for idx, item in enumerate(dataset, start=1):
        doi = item.get("doi")
        file_field = item.get("file")
        tasks = item.get("tasks", []) or []

        md_path = compute_md_path(md_out, str(file_field))
        print(f"[{idx}/{total_items}] Processing: {md_path}")
        if not md_path.exists():
            # If Markdown is missing, keep answers as None
            rec: Dict[str, Any] = {}
        else:
            try:
                rec = extract_mod.process_file(llm, str(md_path))
            except Exception as ex:
                print(f"Extraction error for {md_path}: {ex}", file=sys.stderr)
                rec = {}

        # Collect raw CSV row from extraction record when available
        if rec:
            try:
                filename = os.path.basename(str(md_path))
                csv_rows.append(extract_mod.to_csv_row(rec, filename))
            except Exception as ex:
                print(f"CSV row build error for {md_path}: {ex}", file=sys.stderr)

        out_tasks: List[Dict[str, Any]] = []
        for t in tasks:
            if not isinstance(t, dict):
                continue
            t_out = dict(t)
            ans = extract_answers_for_tasks(rec, t)
            t_out["answer"] = ans
            out_tasks.append(t_out)

        results.append({
            "doi": doi,
            "file": file_field,
            "tasks": out_tasks,
        })

    # 4) Write answers YAML
    write_yaml(answers_out, results)
    print(f"Wrote answers → {answers_out}")

    # 5) Write raw CSV
    try:
        raw_csv_out.parent.mkdir(parents=True, exist_ok=True)
        with raw_csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=extract_mod.CSV_COLUMNS)
            writer.writeheader()
            for row in csv_rows:
                writer.writerow(row)
        print(f"Wrote raw CSV → {raw_csv_out}")
    except Exception as ex:
        print(f"Failed to write raw CSV {raw_csv_out}: {ex}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


