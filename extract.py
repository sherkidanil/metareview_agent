#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
extract_battery_metrics.py

Рекурсивный поиск по .md, извлечение:
- first-cycle discharge capacity (mAh/g)
- Coulombic efficiency (%, initial/first-cycle CE)

Зависимости:
  pip install langchain-openai

Переменные окружения (как у тебя):
  OPENAI_API_BASE=http://172.17.0.1:8000/v1
  OPENAI_API_KEY=sk-local-oss
  AISCI_MODEL_ID=/root/.cache/llama.cpp/ggml-org_gpt-oss-120b-GGUF_gpt-oss-120b-mxfp4-00001-of-00003.gguf

Запуск:
  python extract_battery_metrics.py /path/to/folder output.csv
"""

import os
import sys
import json
import csv
import re
from pathlib import Path
from typing import Optional, Tuple, Dict, Any, List

from tqdm import tqdm

from langchain_openai import ChatOpenAI
from langchain.schema import HumanMessage, SystemMessage

# --------- Настройки ----------
BASE_URL = os.environ.get("OPENAI_API_BASE", "http://172.17.0.1:8000/v1")
API_KEY  = os.environ.get("OPENAI_API_KEY", "sk-local-oss")
MODEL_ID = os.environ.get(
    "AISCI_MODEL_ID",
    "/root/.cache/llama.cpp/ggml-org_gpt-oss-120b-GGUF_gpt-oss-120b-mxfp4-00001-of-00003.gguf"
)

TEMPERATURE = 0.1
MAX_TOKENS = 1024

# Примерная нарезка по символам (без токенизатора)
CHARS_PER_CHUNK = 8000
CHUNK_OVERLAP = 500

SYSTEM_PROMPT = """Ты — эксперт по электрохимии, извлекающий числовые метрики из одной научной статьи в формате Markdown.
Требуется извлечь два показателя:
1) first-cycle discharge capacity — удельная разрядная ёмкость в ПЕРВОМ цикле (мА·ч/г, mAh/g, mAh g−1).
2) Coulombic efficiency (CE) — кулоновский КПД, предпочтительно в ПЕРВОМ цикле (initial/first-cycle CE, ICE), в процентах.

Синонимы/варианты формулировок:
- first-cycle discharge capacity: "first(-)cycle discharge specific capacity", "initial discharge capacity", "first discharge capacity", "first cycle specific capacity (discharge)", "initial specific discharge capacity".
- Единицы: "mAh/g", "mAh g−1", "mA h g−1", "mA·h g−1".
- CE: "Coulombic efficiency", "first-cycle CE", "initial Coulombic efficiency", "ICE", "initial CE".

Правила:
- Ищи как в тексте, так и в таблицах/подписях к рисункам.
- Для discharge capacity брать ИМЕННО разрядную ёмкость первого цикла. Если указана только "first cycle capacity" в таблице Charge/Discharge, возьми значение из колонки Discharge. Игнорируй charge capacity, average/after N cycles и reversible capacity, если явно не сказано, что это first-cycle DISCHARGE.
- Для CE приоритет: initial/first-cycle CE. Если есть диапазон или несколько значений, возьми первое явно подписанное как initial/first-cycle. Если дано в доле (0.945), верни в процентах (94.5).
- Возвращай только числа без единиц: capacity — в mAh/g; CE — в процентах (0–100, можно с десятичной точкой).
- Если показатель не найден надёжно, верни null.
- Заголовок статьи возьми из первого h1 в Markdown, либо используй переданный title_guess, если h1 отсутствует.

Формат ответа: один JSON-объект БЕЗ комментариев:
{
  "title": string,
  "first_cycle_discharge_capacity_mAh_g": number | null,
  "coulombic_efficiency_percent": number | null
}
Никакого дополнительного текста.
"""

USER_PROMPT_TEMPLATE = """title_guess: {title_guess}

Ниже — фрагмент одной статьи в Markdown. Извлеки требуемые показатели согласно правилам из system:
---
{md_chunk}
---
Напомню: верни только JSON в нужном формате.
"""

# --------- Утилиты ----------

def read_text(path: Path) -> str:
    for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
        try:
            return path.read_text(encoding=enc, errors="ignore")
        except Exception:
            continue
    raise RuntimeError(f"Не удалось прочитать файл: {path}")

def extract_h1_title(md_text: str) -> Optional[str]:
    # Первый уровень заголовка: строка начинающаяся с "# "
    m = re.search(r'^\s*#\s+(.+?)\s*$', md_text, flags=re.MULTILINE)
    if m:
        return m.group(1).strip()
    return None

def chunk_text(text: str, size: int = CHARS_PER_CHUNK, overlap: int = CHUNK_OVERLAP) -> List[str]:
    if len(text) <= size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        chunks.append(text[start:end])
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def coerce_float_or_null(x: Any) -> Optional[float]:
    if x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        # Заменяем запятую на точку, убираем проценты/единицы
        s = s.replace(",", ".")
        s = re.sub(r'[%\s]*(mA\s*·?\s*h\s*/?\s*g|mAh\s*/?\s*g|g-1|g−1)\b', '', s, flags=re.IGNORECASE)
        s = re.sub(r'[^0-9.\-eE]', '', s)
        try:
            return float(s)
        except Exception:
            return None
    return None

def parse_json_from_model(text: str) -> Optional[Dict[str, Any]]:
    # Модель может вернуть текст вокруг JSON — достанем первую {...}
    m = re.search(r'\{.*\}', text, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        # Попытка поправить одинарные кавычки и NaN
        js = m.group(0).replace("'", '"').replace("NaN", "null")
        try:
            return json.loads(js)
        except Exception:
            return None

def ask_model(llm: ChatOpenAI, title_guess: str, md_chunk: str) -> Optional[Dict[str, Any]]:
    user = USER_PROMPT_TEMPLATE.format(title_guess=title_guess, md_chunk=md_chunk)
    resp = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=user)])
    content = getattr(resp, "content", str(resp))
    return parse_json_from_model(content)

# --------- Основной цикл ----------

def process_md_file(llm: ChatOpenAI, path: Path) -> Tuple[str, Optional[float], Optional[float]]:
    md = read_text(path)
    title = extract_h1_title(md) or path.stem

    fcdc: Optional[float] = None
    ce: Optional[float] = None

    for chunk in chunk_text(md):
        data = ask_model(llm, title, chunk)
        if not data:
            continue

        # Если модель нашла заголовок — можно принять его
        if isinstance(data.get("title"), str) and data["title"].strip():
            title = data["title"].strip()

        cand_fcdc = coerce_float_or_null(data.get("first_cycle_discharge_capacity_mAh_g"))
        cand_ce   = coerce_float_or_null(data.get("coulombic_efficiency_percent"))

        # Заполняем, если ещё пусто
        if fcdc is None and cand_fcdc is not None:
            fcdc = cand_fcdc
        if ce is None and cand_ce is not None:
            ce = cand_ce

        if fcdc is not None and ce is not None:
            break  # оба нашли — хватит

    return title, fcdc, ce

def main():
    if len(sys.argv) < 3:
        print("Usage: python extract_battery_metrics.py /path/to/folder output.csv")
        sys.exit(1)

    root = Path(sys.argv[1]).expanduser().resolve()
    out_csv = Path(sys.argv[2]).expanduser().resolve()
    if not root.exists():
        print(f"Папка не найдена: {root}")
        sys.exit(1)

    llm = ChatOpenAI(
        model=MODEL_ID,
        api_key=API_KEY,
        base_url=BASE_URL,
        temperature=TEMPERATURE,
        max_tokens=MAX_TOKENS,
    )

    rows = []
    md_files = list(root.rglob("*.md"))
    print(f"Найдено файлов: {len(md_files)}")
    for i, path in tqdm(enumerate(md_files, 1),total=len(md_files)):
        try:
            title, fcdc, ce = process_md_file(llm, path)
            rows.append({
                "title": title,
                "first_cycle_discharge_capacity_mAh_g": fcdc if fcdc is not None else "",
                "coulombic_efficiency_percent": ce if ce is not None else "",
            })
            print(f"[{i}/{len(md_files)}] OK: {path.name} -> FCDC={fcdc} mAh/g, CE={ce} %")
        except Exception as e:
            print(f"[{i}/{len(md_files)}] ERROR: {path} | {e}")
            rows.append({
                "title": path.stem,
                "first_cycle_discharge_capacity_mAh_g": "",
                "coulombic_efficiency_percent": "",
            })

    # Запись CSV
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "title",
            "first_cycle_discharge_capacity_mAh_g",
            "coulombic_efficiency_percent"
        ])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    print(f"Готово: {out_csv}")

if __name__ == "__main__":
    main()
