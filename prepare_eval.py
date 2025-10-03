#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare eval dataset YAML by sampling unique-DOI rows from a curated CSV and
downloading their PDFs via PyPaperBot.

Behavior:
- Reads CSV (default: ./tables/human_table_formatted.csv)
- Keeps only rows where doi_canonical occurs once (unless --allow-duplicate-experiments)
- Skips DOIs whose PDF already exists under --pdf-dir
- Attempts to download using: python3 -m PyPaperBot --doi "<doi>" --dwn-dir <pdf_dir> --use-doi-as-filename
- Adds entry to YAML only if a new file actually appeared in --pdf-dir
- Writes YAML to ./eval/eval_dataset.yml with tasks: doi, voltage, capacity
- Enforces per-download timeout of 30s with 2 retries on failure

Usage:
  python prepare_eval.py \
    --size 10 \
    --pdf-dir ./eval/pdfs \
    --output-yaml ./eval/eval_dataset.yml \
    --input-csv ./tables/human_table_formatted.csv

Notes:
- Requires PyPaperBot installed and network access for downloads
- CSV must contain column `doi_canonical`. For answers we read
  `Voltage range (V)` and `First charge capacity (mAh/g)` if present.
"""

import argparse
import csv
import os
import sys
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Set
import logging
import time

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None  # type: ignore


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_csv_rows(csv_path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [dict(r) for r in reader]
        headers = list(reader.fieldnames or [])
    return rows, headers


def load_download_index(pdf_dir: Path) -> Dict[str, str]:
    idx_path = pdf_dir / "downloads_index.json"
    if not idx_path.exists():
        return {}
    try:
        import json
        with idx_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items()}
    except Exception:
        return {}
    return {}


def save_download_index(pdf_dir: Path, index: Dict[str, str]) -> None:
    import json
    idx_path = pdf_dir / "downloads_index.json"
    with idx_path.open("w", encoding="utf-8") as fh:
        json.dump(index, fh, ensure_ascii=False, indent=2)


def count_doi_normalized(rows: List[Dict[str, str]], doi_col: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in rows:
        raw = (r.get(doi_col) or "").strip()
        if not raw:
            continue
        norm = extract_pure_doi(raw) or raw
        norm = norm.strip()
        if not norm:
            continue
        counts[norm] = counts.get(norm, 0) + 1
    return counts


def extract_pure_doi(value: str) -> Optional[str]:
    if not value:
        return None
    s = value.strip()
    # If it's a URL like https://doi.org/10.xxxx, extract the 10.* part
    # Otherwise return s if it looks like a DOI
    import re
    m = re.search(r"(10\.[^\s]+)", s, flags=re.I)
    if m:
        return m.group(1)
    return None


def sanitize_doi_for_match(doi: str) -> str:
    # Used for fuzzy matching in filenames
    return doi.replace("/", "_").replace(":", "_").replace(" ", "")


def expected_filename_candidates(doi: str) -> List[str]:
    # Common ways PyPaperBot might encode the DOI into filename
    base = doi
    cand = []
    cand.append(base + ".pdf")
    cand.append(base.replace("/", "_") + ".pdf")
    cand.append(base.replace("/", "%2F") + ".pdf")
    cand.append(base.replace("/", "%252F") + ".pdf")
    cand.append(base.replace("/", "-") + ".pdf")
    cand.append(base.replace(":", "_") + ".pdf")
    return list(dict.fromkeys(cand))


def get_downloaded_filename(pdf_dir: Path, doi: str) -> Optional[str]:
    # Prefer the index for robust mapping (handles non-DOI filenames)
    index = load_download_index(pdf_dir)
    fname = index.get(doi)
    if fname:
        p = pdf_dir / fname
        if p.exists():
            return fname
    # Fallback heuristics by candidates or fuzzy match
    existing = {p.name for p in pdf_dir.glob("*.pdf")}
    if not existing:
        return None
    candidates = set(expected_filename_candidates(doi))
    inter = candidates & existing
    if inter:
        return sorted(list(inter))[0]
    doi_key = sanitize_doi_for_match(doi)
    for name in existing:
        if doi_key and doi_key in sanitize_doi_for_match(name):
            return name
    return None


def run_pypaperbot_download(doi: str, pdf_dir: Path, timeout_sec: int = 600) -> Optional[str]:
    before: Set[str] = {p.name for p in pdf_dir.glob("*.pdf")}

    # Prefer raw DOI string as in the working example
    doi_arg = extract_pure_doi(doi) or doi

    cmd = [
        sys.executable,
        "-m",
        "PyPaperBot",
        "--doi",
        doi_arg,
        "--dwn-dir",
        str(pdf_dir),
        "--use-doi-as-filename",
    ]
    logging.info(f"[PyPaperBot] CMD: {' '.join(cmd)}")
    candidate_from_log: Optional[str] = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            universal_newlines=True,
        )
        # Collect all output with a hard timeout to avoid hanging on blocked reads
        try:
            out, _ = proc.communicate(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            proc.kill()
            # Drain any remaining output
            try:
                out, _ = proc.communicate(timeout=5)
            except Exception:
                out = ""
            eprint(f"PyPaperBot timeout for DOI {doi_arg}")
            return None

        for line in (out or "").splitlines():
            line_stripped = line.rstrip("\n")
            if line_stripped:
                logging.info(f"[PyPaperBot] {line_stripped}")
                if "Successfully downloaded:" in line_stripped:
                    try:
                        part = line_stripped.split("Successfully downloaded:", 1)[1].strip()
                        if part:
                            candidate_from_log = part
                    except Exception:
                        pass

        rc = proc.returncode
        if rc != 0:
            eprint(f"PyPaperBot failed for DOI {doi_arg}: rc={rc}")
    except Exception as ex:
        eprint(f"PyPaperBot execution error for DOI {doi_arg}: {ex}")
        return None

    # Check result.csv to find the recorded status and filename
    result_csv = pdf_dir / "result.csv"
    if result_csv.exists():
        try:
            with result_csv.open("r", encoding="utf-8", newline="") as fh:
                import csv as _csv
                reader = _csv.DictReader(fh)
                matched_rows = [r for r in reader if (r.get("DOI") or "").strip() in {doi_arg, f"https://doi.org/{doi_arg}", f"http://dx.doi.org/{doi_arg}"}]
                for r in matched_rows:
                    downloaded = (r.get("Downloaded") or "").strip().lower() == "true"
                    pdf_name = (r.get("PDF Name") or "").strip()
                    if downloaded:
                        # Try reported name first
                        if pdf_name:
                            candidate = pdf_dir / pdf_name
                            if candidate.exists():
                                return candidate.name
                        # Otherwise detect new file by dir diff
                        after: Set[str] = {p.name for p in pdf_dir.glob("*.pdf")}
                        new = sorted(list(after - before))
                        if new:
                            return new[0]
        except Exception:
            pass

    # Try filename extracted from PyPaperBot logs
    if candidate_from_log:
        p = pdf_dir / candidate_from_log
        if p.exists():
            return p.name

    # Fallback: detect any new PDF in dir
    after: Set[str] = {p.name for p in pdf_dir.glob("*.pdf")}
    new = sorted(list(after - before))
    if new:
        # Pick the one containing DOI if any
        doi_key = sanitize_doi_for_match(doi_arg)
        for name in new:
            if doi_key and doi_key in sanitize_doi_for_match(name):
                return name
        return new[0]
    return None


def run_pypaperbot_with_retries(doi: str, pdf_dir: Path, retries: int = 2, timeout_sec: int = 30) -> Optional[str]:
    """
    Try downloading via PyPaperBot with a per-attempt timeout and limited retries.
    retries=2 implies up to 3 total attempts.
    """
    attempts_total = max(0, retries) + 1
    for attempt_idx in range(attempts_total):
        if attempt_idx > 0:
            logging.info(f"Retry {attempt_idx}/{retries} for DOI {doi}")
        name = run_pypaperbot_download(doi, pdf_dir, timeout_sec=timeout_sec)
        if name:
            return name
        # brief backoff before next attempt
        time.sleep(1)
    return None


def to_float_maybe(val: Optional[str]) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    # Drop percent sign if present (e.g., "96%")
    if s.endswith("%"):
        s = s[:-1].strip()
    # Replace comma decimal separator if present
    s = s.replace(",", ".")
    try:
        return float(s)
    except Exception:
        return None


def build_item(doi: str, pdf_filename: str, row: Dict[str, str], 
               vmin_col: Optional[str], vmax_col: Optional[str], capacity_col: Optional[str],
               ce_col: Optional[str]) -> Dict:
    vmin_value = row.get(vmin_col) if vmin_col else None
    vmax_value = row.get(vmax_col) if vmax_col else None
    # build combined range if both present
    voltage_range = None
    if (vmin_value not in (None, "")) and (vmax_value not in (None, "")):
        voltage_range = f"{str(vmin_value).strip()}-{str(vmax_value).strip()}"

    capacity_value = row.get(capacity_col) if capacity_col else None
    capacity_num = to_float_maybe(capacity_value)

    ce_value = row.get(ce_col) if ce_col else None
    ce_num = to_float_maybe(ce_value)

    tasks = [
        {
            "type": "doi",
            "question": "Укажите DOI статьи.",
            "correct_answer": doi,
        }
    ]

    tasks.append({"type": "voltage", "question": "Voltage range (V)", "correct_answer": voltage_range})
    tasks.append({"type": "voltage_min", "question": "Voltage min (V)", "correct_answer": to_float_maybe(vmin_value)})
    tasks.append({"type": "voltage_max", "question": "Voltage max (V)", "correct_answer": to_float_maybe(vmax_value)})

    tasks.append({
        "type": "capacity",
        "question": "First charge capacity (mAh/g)",
        "correct_answer": capacity_num,
    })

    tasks.append({
        "type": "coulombic_efficiency",
        "question": "First cycle Coulombic efficiency (%)",
        "correct_answer": ce_num,
    })

    return {
        "doi": doi,
        "file": pdf_filename,
        "tasks": tasks,
    }


def resolve_answer_columns(headers: List[str]) -> Tuple[Optional[str], Optional[str], Optional[str], Optional[str]]:
    # Prefer explicit min/max voltage columns from provided schema
    vmin_candidates = [
        "first_cycle_voltage_min_v",
        "voltage_min_v",
    ]
    vmax_candidates = [
        "first_cycle_voltage_max_v",
        "voltage_max_v",
    ]
    # Capacity: fall back to discharge if no charge column in CSV
    capacity_candidates = [
        "First charge capacity (mAh/g)",
        "First Charge Capacity (mAh/g)",
        "first_charge_capacity_mAh_g",
        "first_cycle_discharge_capacity_mah_g",
    ]
    ce_candidates = [
        "first_cycle_initial_coulombic_efficiency_pct",
        "First cycle initial Coulombic efficiency (%)",
        "first_cycle_coulombic_efficiency_%",
    ]

    vmin_col = next((h for h in vmin_candidates if h in headers), None)
    vmax_col = next((h for h in vmax_candidates if h in headers), None)
    capacity_col = next((h for h in capacity_candidates if h in headers), None)
    ce_col = next((h for h in ce_candidates if h in headers), None)

    # Heuristic fallbacks
    if vmin_col is None:
        for h in headers:
            hs = h.lower()
            if ("voltage" in hs and "min" in hs) or hs.endswith("_min_v"):
                vmin_col = h
                break
    if vmax_col is None:
        for h in headers:
            hs = h.lower()
            if ("voltage" in hs and "max" in hs) or hs.endswith("_max_v"):
                vmax_col = h
                break
    if capacity_col is None:
        for h in headers:
            hs = h.lower()
            if "capacity" in hs and ("discharge" in hs or "charge" in hs):
                capacity_col = h
                break
    if ce_col is None:
        for h in headers:
            hs = h.lower()
            if ("coulombic" in hs and "efficiency" in hs) or hs.endswith("_coulombic_efficiency_pct"):
                ce_col = h
                break

    return vmin_col, vmax_col, capacity_col, ce_col


def write_yaml(items: List[Dict], out_path: Path) -> None:
    # Try PyYAML first, fallback to manual writer
    try:
        import yaml  # type: ignore
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            yaml.safe_dump(items, fh, allow_unicode=True, sort_keys=False)
        return
    except Exception:
        pass

    # Minimal manual YAML emitter (sufficient for our flat structure)
    lines: List[str] = []
    for it in items:
        lines.append("- doi: " + str(it.get("doi", "")))
        lines.append("  file: " + str(it.get("file", "")))
        lines.append("  tasks:")
        for t in it.get("tasks", []):
            lines.append("    - type: " + str(t.get("type", "")))
            lines.append("      question: " + str(t.get("question", "")))
            ca = t.get("correct_answer")
            if isinstance(ca, (int, float)):
                lines.append(f"      correct_answer: {ca}")
            elif ca is None:
                lines.append("      correct_answer: null")
            else:
                # quote to be safe
                lines.append("      correct_answer: \"" + str(ca).replace("\"", "\\\"") + "\"")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def read_yaml_items(in_path: Path) -> List[Dict]:
    # Best-effort YAML loader; returns [] if unreadable or not found
    try:
        import yaml  # type: ignore
        if not in_path.exists():
            return []
        with in_path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
            if isinstance(data, list):
                return [dict(x) for x in data if isinstance(x, dict)]
    except Exception:
        return []
    return []


def main():
    ap = argparse.ArgumentParser(description="Prepare eval YAML from CSV and PyPaperBot downloads")
    ap.add_argument("--input-csv", default="./tables/human_table_formatted.csv", help="Path to curated CSV with doi_canonical column")
    ap.add_argument("--pdf-dir", default="./eval/pdfs", help="Directory to store downloaded PDFs")
    ap.add_argument("--output-yaml", default="./eval/eval_dataset.yml", help="Path to output YAML file")
    ap.add_argument("--size", type=int, default=10, help="Max number of articles to include (default: 10)")
    # Control uniqueness policy per DOI (default: unique only)
    ap.add_argument("--unique-experiment-per-doi", dest="unique", action="store_true", default=True, help="Keep only rows where doi_canonical occurs once (default: true)")
    ap.add_argument("--allow-duplicate-experiments", dest="unique", action="store_false", help="Include rows even if DOI repeats (sets unique=false)")
    args = ap.parse_args()

    # --- Logging setup
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )

    input_csv = Path(args.input_csv).expanduser().resolve()
    pdf_dir = Path(args.pdf_dir).expanduser().resolve()
    output_yaml = Path(args.output_yaml).expanduser().resolve()

    if not input_csv.exists():
        eprint(f"Input CSV not found: {input_csv}")
        sys.exit(1)
    ensure_dir(pdf_dir)
    ensure_dir(output_yaml.parent)

    logging.info(f"Preparing eval for {args.size} PDFs")
    logging.info(f"Input CSV: {input_csv}")
    logging.info(f"PDF dir: {pdf_dir}")
    logging.info(f"Output YAML: {output_yaml}")

    rows, headers = read_csv_rows(input_csv)
    if not rows:
        eprint("CSV is empty or unreadable")
        sys.exit(1)

    doi_col = "doi_canonical"
    if doi_col not in headers:
        eprint(f"CSV must contain column '{doi_col}'. Found: {headers}")
        sys.exit(1)

    vmin_col, vmax_col, ccol, ce_col = resolve_answer_columns(headers)

    doi_counts = count_doi_normalized(rows, doi_col)

    selected: List[Tuple[str, Dict[str, str]]] = []
    for r in rows:
        raw = (r.get(doi_col) or "").strip()
        doi_norm = extract_pure_doi(raw) or raw
        doi_norm = doi_norm.strip()
        if not doi_norm:
            continue
        if args.unique and doi_counts.get(doi_norm, 0) != 1:
            continue
        selected.append((doi_norm, r))

    logging.info(
        f"Candidates after filtering: {len(selected)}; unique_only={args.unique}; target size={args.size}"
    )

    # If output YAML already has enough items, skip downloads and just refresh tasks from CSV
    existing_items = read_yaml_items(output_yaml)
    if len(existing_items) >= args.size:
        logging.info(
            f"Found {len(existing_items)} items in YAML (>= target {args.size}); skipping downloads and refreshing tasks from CSV"
        )
        # Map DOI -> row for quick lookup
        doi_to_row: Dict[str, Dict[str, str]] = {}
        for d, r in selected:
            doi_to_row[d] = r

        refreshed: List[Dict] = []
        kept = 0
        for it in existing_items:
            if kept >= args.size:
                break
            doi = str(it.get("doi", "")).strip()
            file_rel = str(it.get("file", "")).strip()
            row = doi_to_row.get(doi)
            if not row:
                # Keep as-is if no CSV row found
                refreshed.append(it)
                kept += 1
                continue
            # Rebuild tasks using current CSV values but keep file path as-is
            rebuilt = build_item(
                doi=doi,
                pdf_filename=file_rel,
                row=row,
                vmin_col=vmin_col,
                vmax_col=vmax_col,
                capacity_col=ccol,
                ce_col=ce_col,
            )
            refreshed.append(rebuilt)
            kept += 1

        write_yaml(refreshed, output_yaml)
        logging.info(f"Refreshed {len(refreshed)} items in {output_yaml}")
        return

    # No proxy/mirror forwarding

    items: List[Dict] = []
    taken = 0

    logging.info(f"Starting selection loop to collect {args.size} unique articles")
    iterator = selected
    if tqdm is not None:
        iterator = tqdm(selected, total=len(selected), unit="row", desc="Iterating CSV")

    for doi, row in iterator:  # type: ignore
        if taken >= args.size:
            break

        # Only count towards target if we actually have the PDF (existing or freshly downloaded)
        existing_name = get_downloaded_filename(pdf_dir, doi)
        if existing_name is not None:
            # Existing PDF counts towards collected
            file_name = existing_name
            # Store path relative to YAML location (e.g., 'pdfs/<filename>')
            rel_path = os.path.relpath((pdf_dir / file_name), start=output_yaml.parent)
            item = build_item(doi=doi, pdf_filename=rel_path, row=row, vmin_col=vmin_col, vmax_col=vmax_col, capacity_col=ccol, ce_col=ce_col)
            items.append(item)
            taken += 1
            msg = f"exists: {doi} (collected {taken}/{args.size})"
            if tqdm is not None:
                iterator.write(msg)  # type: ignore
            else:
                logging.info(msg)
            continue

        msg = f"downloading: {doi}"
        if tqdm is not None:
            iterator.write(msg)  # type: ignore
        else:
            logging.info(msg)

        saved_name = run_pypaperbot_with_retries(doi, pdf_dir, retries=2, timeout_sec=30)
        if not saved_name:
            msg = f"failed: {doi}"
            if tqdm is not None:
                iterator.write(msg)  # type: ignore
            else:
                logging.info(msg)
            continue

        # Remember mapping for future runs
        try:
            index = load_download_index(pdf_dir)
            index[doi] = saved_name
            save_download_index(pdf_dir, index)
        except Exception:
            pass

        rel_path = os.path.relpath((pdf_dir / saved_name), start=output_yaml.parent)
        item = build_item(doi=doi, pdf_filename=rel_path, row=row, vmin_col=vmin_col, vmax_col=vmax_col, capacity_col=ccol, ce_col=ce_col)
        items.append(item)
        taken += 1
        msg = f"ok: {doi} -> {saved_name} (collected {taken}/{args.size})"
        if tqdm is not None:
            iterator.write(msg)  # type: ignore
        else:
            logging.info(msg)

    if not items:
        print("No new items were added. Nothing to write.")
        return

    write_yaml(items, output_yaml)
    logging.info(f"Wrote {len(items)} items to {output_yaml}")


if __name__ == "__main__":
    main()


