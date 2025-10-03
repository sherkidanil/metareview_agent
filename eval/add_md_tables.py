#!/usr/bin/env python3
"""
Add parsed markdown tables to eval_answers.yml.

For each entry in eval_answers.yml, this script attempts to find the corresponding
markdown article in /eval/md (using .processed_index.json mapping from PDF to MD),
extracts all markdown/HTML tables, and writes them under a new key:

tables:
  - md_table: "...table content..."

If no tables are found for an entry, it writes an empty list: tables: []

Usage:
  python eval/add_md_tables.py \
    --answers /home/bratishka/metareview_agent/eval/eval_answers.yml \
    --md-dir /home/bratishka/metareview_agent/eval/md \
    --index /home/bratishka/metareview_agent/eval/md/.processed_index.json \
    --write

By default (without --write), runs in dry-run mode and prints a brief report
without modifying the YAML file.
"""

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import yaml
except Exception as e:  # pragma: no cover
    raise SystemExit("PyYAML is required. Install with: pip install pyyaml")


# ---------------
# Helpers
# ---------------

def load_yaml(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(data, path: Path):
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def load_index(index_path: Path) -> Dict[str, str]:
    """Return mapping: pdf_name -> md_output_rel_path."""
    with index_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("items", [])
    mapping = {}
    for it in items:
        pdf_name = it.get("name")
        md_rel = it.get("output_rel_path")
        if isinstance(pdf_name, str) and isinstance(md_rel, str):
            mapping[pdf_name] = md_rel
    return mapping


def strip_code_fences(text: str) -> str:
    """Remove fenced code blocks to avoid false table matches inside code."""
    # Remove triple backtick and tildes fenced blocks
    pattern = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~", re.MULTILINE)
    return pattern.sub("\n", text)


def extract_html_tables(text: str) -> List[str]:
    tables = []
    for m in re.finditer(r"<table\b[\s\S]*?</table>", text, flags=re.IGNORECASE):
        tables.append(m.group(0).strip())
    return tables


def is_table_separator_line(line: str) -> bool:
    # Examples: | --- | :---: | ---: |
    return bool(re.match(r"^\s*\|?(\s*:?[-]{3,}:?\s*\|)+\s*:?[-]{3,}:?\s*\|?\s*$", line))


def is_table_row_line(line: str) -> bool:
    # Accept lines that look like table rows with pipes; exclude blockquotes
    if line.strip().startswith(">"):
        return False
    # A row usually has at least one pipe and some non-pipe content
    return ("|" in line) and (len(line.replace("|", "").strip()) > 0)


def extract_markdown_tables(md_text: str) -> List[str]:
    """Extract GFM-style markdown tables from text.

    Heuristic: header line with pipes, followed by a separator line of dashes/pipes,
    followed by 1+ row lines with pipes. Stops at first blank or non-row line.
    """
    text_wo_code = strip_code_fences(md_text)
    lines = text_wo_code.splitlines()
    i = 0
    tables: List[str] = []
    n = len(lines)

    while i < n - 1:
        line = lines[i]
        next_line = lines[i + 1]

        # Header heuristic: contains at least one pipe and some text
        header_ok = ("|" in line) and (len(line.replace("|", "").strip()) > 0)
        if header_ok and is_table_separator_line(next_line):
            # Collect table block
            block = [line.rstrip(), next_line.rstrip()]
            j = i + 2
            while j < n and is_table_row_line(lines[j]):
                block.append(lines[j].rstrip())
                j += 1

            # Must have at least one data row
            if len(block) >= 3:
                tables.append("\n".join(block).strip())
                i = j
                continue
        i += 1

    # Also capture HTML tables if present
    tables.extend(extract_html_tables(text_wo_code))
    return tables


def find_md_for_pdf(pdf_basename: str, index_map: Dict[str, str], md_dir: Path) -> Optional[Path]:
    # Prefer the mapping from index
    rel = index_map.get(pdf_basename)
    if rel:
        candidate = md_dir / rel
        if candidate.exists():
            return candidate

    # Fallback: naive basename swap .pdf -> .md
    md_name = os.path.splitext(pdf_basename)[0] + ".md"
    candidate2 = md_dir / md_name
    if candidate2.exists():
        return candidate2

    return None


def ensure_tables_field(entry: dict, tables: List[str]):
    entry["tables"] = [{"md_table": t} for t in tables] if tables else []


def process(answers_path: Path, md_dir: Path, index_path: Path, write: bool) -> Tuple[int, int, int]:
    answers = load_yaml(answers_path)
    if not isinstance(answers, list):
        raise ValueError("eval_answers.yml must be a list of entries")

    index_map = load_index(index_path) if index_path.exists() else {}

    updated = 0
    with_md = 0
    without_md = 0

    for entry in answers:
        if not isinstance(entry, dict):
            continue

        file_field = entry.get("file")
        pdf_basename = None
        if isinstance(file_field, str):
            pdf_basename = os.path.basename(file_field)

        md_path = find_md_for_pdf(pdf_basename, index_map, md_dir) if pdf_basename else None
        if md_path and md_path.exists():
            with_md += 1
            md_text = md_path.read_text(encoding="utf-8", errors="ignore")
            tables = extract_markdown_tables(md_text)
            ensure_tables_field(entry, tables)
            updated += 1
        else:
            without_md += 1
            ensure_tables_field(entry, [])

    if write:
        dump_yaml(answers, answers_path)

    return updated, with_md, without_md


def main():
    repo_root = Path(__file__).resolve().parents[1]
    default_answers = repo_root / "eval" / "eval_answers.yml"
    default_md_dir = repo_root / "eval" / "md"
    default_index = default_md_dir / ".processed_index.json"

    parser = argparse.ArgumentParser(description="Append extracted markdown tables to eval_answers.yml")
    parser.add_argument("--answers", type=Path, default=default_answers, help="Path to eval_answers.yml")
    parser.add_argument("--md-dir", type=Path, default=default_md_dir, help="Directory with .md files")
    parser.add_argument("--index", type=Path, default=default_index, help="Path to .processed_index.json")
    parser.add_argument("--write", action="store_true", help="Write changes back to YAML (in-place)")
    args = parser.parse_args()

    updated, with_md, without_md = process(args.answers, args.md_dir, args.index, args.write)

    mode = "WRITE" if args.write else "DRY-RUN"
    print(f"[{mode}] Entries processed: {updated}; with MD: {with_md}; without MD: {without_md}")
    if not args.write:
        print("Run with --write to modify eval_answers.yml in place.")


if __name__ == "__main__":
    main()


