# nmc_extractor_min.py
import os
import re
import json
import csv
import time
from typing import Dict, List, Optional

from langchain_openai import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage
from tqdm import tqdm

# ----------------------------
# Configuration
# ----------------------------
BASE_URL = os.environ.get("OPENAI_API_BASE", "http://172.17.0.1:8000/v1")
API_KEY  = os.environ.get("OPENAI_API_KEY", "sk-local-oss")
MODEL_ID = os.environ.get(
    "AISCI_MODEL_ID",
    "/root/.cache/llama.cpp/ggml-org_gpt-oss-120b-GGUF_gpt-oss-120b-mxfp4-00001-of-00003.gguf"
)

# Папка с markdown-статьями и имя выходного CSV
ARTICLES_DIR = os.environ.get("ARTICLES_DIR", "./data/papaers")
OUTPUT_CSV   = os.environ.get("OUT_CSV_MIN", "chemistry_meta_nmc811_min.csv")

# Чанкинг
CHUNK_CHARS   = int(os.environ.get("CHUNK_CHARS", "6000"))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "400"))

# Пауза между вызовами (сек) — не перегружать локальный сервер
SLEEP_BETWEEN_CALLS = float(os.environ.get("SLEEP_BETWEEN_CALLS", "0.1"))

# Колонки новой таблицы (порядок фиксирован)
CSV_COLUMNS = [
    "File",
    "Article title",
    "DOI",
    "Voltage range (V)",
    "First discharge capacity (mAh/g)",
    "Initial Coulombic Efficiency (%)",
]

# ----------------------------
# Prompt (system + user template)
# ----------------------------
SYSTEM_PROMPT = """You are "NMC811 Minimal Extractor", a precise scientific extractor for Li-ion battery literature.

SCOPE
- Extract ONLY if the article studies NMC811 (LiNi0.8Mn0.1Co0.1O2; allow Li1±δNi0.8Mn0.1Co0.1O2; synonyms: NMC811, NCM811).
- If NMC811 is absent, set "relevance":"not_nmc811" and leave all numeric fields null.

WHAT TO RETURN
Return STRICT JSON (UTF-8, no prose), keys in EXACT order:

{
  "article_title": string|null,
  "doi": string|null,
  "voltage_range_v": string|null,                    // "lower-upper", e.g. "2.8-4.3"
  "first_discharge_capacity_mAh_g": number|null,        // first-cycle discharge capacity, mAh/g
  "initial_coulombic_efficiency_pct": number|null,   // ICE (%). If not given but both first charge and first discharge are present, compute ICE = (discharge/charge)*100, round to 2 decimals
  "relevance": "nmc811" | "not_nmc811"
}

NORMALIZATION RULES
- Numbers: plain digits with decimal point "."; no units or percent signs in values.
- Voltage range: normalize to "lower-upper" (e.g., "2.8-4.3").
- Prefer half-cell data at room temperature. If multiple conditions exist, choose the main (most emphasized) conditions of the paper.
- Use only explicit numbers from text/tables; do not invent. If absent, leave null.
- DOI: return the paper’s own DOI (not from references).
"""

USER_PROMPT_TEMPLATE = """Extract NMC811 metrics from the following Markdown.

Title hint: "{title_hint}"
Source path: "{source_path}"

<BEGIN_DOCUMENT>
{markdown_chunk}
<END_DOCUMENT>

Return STRICT JSON as specified in the system message.
"""

# ----к------------------------
# LLM init
# ----------------------------
def make_llm() -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_ID,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=0.0,
        max_tokens=768,
    )

# ----------------------------
# Utilities
# ----------------------------
def iter_md_files(root_dir: str):
    for dp, _, files in os.walk(root_dir):
        for f in files:
            if f.lower().endswith(".md"):
                yield os.path.join(dp, f)

def read_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as fh:
        return fh.read()

def guess_title(md_text: str, fallback_name: str) -> Optional[str]:
    # YAML front matter: title: ...
    m = re.search(r"(?ms)^---\s*(.*?)\s*---", md_text)
    if m:
        block = m.group(1)
        m2 = re.search(r"(?mi)^\s*title\s*:\s*(.+)$", block)
        if m2:
            return m2.group(1).strip().strip('"').strip("'")
    # First H1 header
    m = re.search(r"(?m)^\s*#\s+(.+?)\s*$", md_text)
    if m:
        return m.group(1).strip()
    # Fallback: first non-empty line
    for line in md_text.splitlines():
        s = line.strip()
        if s:
            return s[:200]
    # Final fallback: filename without extension
    base = os.path.basename(fallback_name)
    return os.path.splitext(base)[0]

def split_into_chunks(text: str, chunk_chars: int, overlap: int) -> List[str]:
    if len(text) <= chunk_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def safe_json_from_str(s: str) -> Optional[Dict]:
    """
    Try strict json first; fall back to extracting the first {...} block.
    """
    s = s.strip()
    try:
        return json.loads(s)
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                return None
    return None

DOI_REGEX = re.compile(
    r"(10\.\d{4,9}/[A-Za-z0-9._;()/:+-]+)",
    re.IGNORECASE
)

def guess_doi(text: str) -> Optional[str]:
    m = DOI_REGEX.search(text)
    if not m:
        return None
    doi = m.group(1).rstrip(").,;]}>\"'")
    return doi

def find_voltage_range(text: str) -> Optional[str]:
    # ловим шаблоны "2.8-4.3 V", "2.8 – 4.3 V", "2.8–4.3V", "2.8 to 4.3 V"
    patterns = [
        r"(\d\.\d)\s*[-–—]\s*(\d\.\d)\s*V",
        r"(\d\.\d)\s*(?:to|–|—|-)\s*(\d\.\d)\s*V",
    ]
    for p in patterns:
        m = re.search(p, text, flags=re.I)
        if m:
            lo, hi = m.group(1), m.group(2)
            return f"{lo}-{hi}"
    return None

# ----------------------------
# Merge per-chunk results
# ----------------------------
def merge_records(recs: List[Dict], full_text: str, title_hint: str) -> Dict:
    keys = [
        "article_title",
        "doi",
        "voltage_range_v",
        "first_discharge_capacity_mAh_g",
        "initial_coulombic_efficiency_pct",
        "relevance",
    ]
    out = {k: None for k in keys}
    out["relevance"] = "not_nmc811"

    for r in recs:
        if not isinstance(r, dict):
            continue
        # if any chunk says it's nmc811 - consider the whole file relevant
        if r.get("relevance") == "nmc811":
            out["relevance"] = "nmc811"
        for k in keys:
            if out.get(k) is None and r.get(k) is not None:
                out[k] = r.get(k)

    # Fallbacks
    if out.get("article_title") in (None, ""):
        out["article_title"] = title_hint

    if not out.get("doi"):
        doi = guess_doi(full_text)
        if doi:
            out["doi"] = doi

    if not out.get("voltage_range_v"):
        vr = find_voltage_range(full_text)
        if vr:
            out["voltage_range_v"] = vr

    return out

# ----------------------------
# LLM call per chunk
# ----------------------------
def extract_from_chunk(llm: ChatOpenAI, chunk: str, title_hint: str, source_path: str) -> Optional[Dict]:
    user_prompt = USER_PROMPT_TEMPLATE.format(
        title_hint=title_hint or "null",
        source_path=source_path,
        markdown_chunk=chunk
    )
    msgs = [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user_prompt)]
    resp = llm.invoke(msgs)
    content = getattr(resp, "content", None)
    if not content:
        return None
    return safe_json_from_str(content)

# ----------------------------
# Process single file
# ----------------------------
def process_file(llm: ChatOpenAI, path: str) -> Dict:
    text = read_text(path)
    title_hint = guess_title(text, path)

    chunks = split_into_chunks(text, CHUNK_CHARS, CHUNK_OVERLAP)
    per_chunk = []
    for ch in chunks:
        data = extract_from_chunk(llm, ch, title_hint, path)
        if data is not None:
            per_chunk.append(data)
        time.sleep(SLEEP_BETWEEN_CALLS)

    merged = merge_records(per_chunk, text, title_hint)
    return merged

# ----------------------------
# CSV row mapping
# ----------------------------
def to_csv_row(rec: Dict, filename: str) -> Dict[str, Optional[str]]:
    return {
        "File": filename,
        "Article title": rec.get("article_title"),
        "DOI": rec.get("doi"),
        "Voltage range (V)": rec.get("voltage_range_v"),
        "First discharge capacity (mAh/g)": rec.get("first_discharge_capacity_mAh_g"),
        "Initial Coulombic Efficiency (%)": rec.get("initial_coulombic_efficiency_pct"),
    }

# ----------------------------
# Main
# ----------------------------
def main():
    llm = make_llm()
    rows = []
    files = list(iter_md_files(ARTICLES_DIR))

    if not files:
        print(f"No .md files found under: {ARTICLES_DIR}")
        return
    print(f"Found {len(files)} markdown files. Processing...")

    for idx, path in tqdm(list(enumerate(files, 1)), total=len(files)):
        try:
            rec = process_file(llm, path)
            # Берём только статьи по NMC811
            if rec.get("relevance") != "nmc811":
                # Можно пропускать, а можно писать пустую строку. Выберем пропуск.
                continue
            rows.append(to_csv_row(rec, os.path.basename(path)))
            print(f"[{idx}/{len(files)}] OK: {path}")
        except Exception as e:
            print(f"[{idx}/{len(files)}] ERROR: {path} -> {e}")

    # Write CSV
    with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Saved CSV -> {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
