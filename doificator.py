#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Usage:
# python3 doificator.py chemistry_meta_nmc811_min.csv

import argparse
import os
import sys
import time
import re
import unicodedata
import difflib
from typing import Optional, Tuple, List, Dict, Any

import pandas as pd
import requests
from tqdm import tqdm


def normalize_title(s: str) -> str:
    """Нормализует заголовок: юникод, нижний регистр, убирает пунктуацию/лишние пробелы."""
    s = unicodedata.normalize('NFKC', s or '')
    s = s.lower()
    s = re.sub(r'\s+', ' ', s)
    s = re.sub(r'[^\w\s]', '', s, flags=re.UNICODE)
    return s.strip()


def similarity(a: str, b: str) -> float:
    """Похожесть строк [0..1] через SequenceMatcher."""
    return difflib.SequenceMatcher(None, a, b).ratio()


def fetch_crossref_items(
    title: str,
    year: Optional[int],
    email: Optional[str],
    timeout: float
) -> List[Dict[str, Any]]:
    """
    Делает 1–2 запроса к Crossref:
      - сперва по query.title,
      - при отсутствии кандидатов — по query.bibliographic.
    Возвращает список items (кандидатов).
    """
    url = "https://api.crossref.org/works"
    headers = {
        "User-Agent": f"doi-title-checker/1.0 (+https://api.crossref.org) "
                      f"(mailto:{email or 'example@example.com'})"
    }
    base_params = {"rows": 8}
    # mailto можно передать и в query, это приветствуется Crossref
    if email:
        base_params["mailto"] = email

    items: List[Dict[str, Any]] = []
    for query_field in ("query.title", "query.bibliographic"):
        params = dict(base_params)
        params[query_field] = title
        if year:
            params["filter"] = f"from-pub-date:{year}-01-01,until-pub-date:{year}-12-31"
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            data = resp.json()
            items = data.get("message", {}).get("items", []) or []
        except Exception:
            items = []
        if items:
            break
    return items


def best_match(items: List[Dict[str, Any]], query_title: str) -> Tuple[Optional[Dict[str, Any]], float]:
    """Ищет лучший по похожести кандидат среди результатов Crossref."""
    nq = normalize_title(query_title)
    best_item = None
    best_ratio = 0.0
    for it in items:
        titles = it.get("title") or []
        for t in titles:
            r = similarity(nq, normalize_title(t))
            if r > best_ratio:
                best_ratio = r
                best_item = it
    return best_item, best_ratio


def has_doi_for_title(
    title: str,
    year: Optional[int],
    email: Optional[str],
    timeout: float,
    threshold: float
) -> Tuple[bool, Optional[str]]:
    """
    Возвращает кортеж (True/False, DOI), если у статьи с таким title существует DOI,
    принимая кандидата при схожести >= threshold (усиленный порог для очень коротких названий).
    """
    title = (title or "").strip()
    if not title:
        return False, None

    items = fetch_crossref_items(title, year, email, timeout)
    if not items:
        return False, None

    match, ratio = best_match(items, title)
    doi = (match or {}).get("DOI")
    if not doi:
        return False, None

    # Для коротких заголовков требуем более строгую схожесть (меньше ложных срабатываний)
    effective_threshold = max(threshold, 0.95 if len(normalize_title(title)) < 20 else threshold)
    has_doi = bool(ratio >= effective_threshold)
    return has_doi, doi if has_doi else None


def main():
    parser = argparse.ArgumentParser(
        description="Проверяет наличие DOI по названию статьи (Article title) через Crossref и добавляет столбец 'is_doi'."
    )
    parser.add_argument("input_csv", help="Путь к входному CSV с колонкой 'Article title'")
    parser.add_argument(
        "-o", "--output_csv",
        help="Путь для сохранения результата (по умолчанию <имя>_with_is_doi.csv)"
    )
    parser.add_argument(
        "--threshold", type=float, default=0.90,
        help="Порог похожести заголовка [0..1], по умолчанию 0.90."
    )
    parser.add_argument(
        "--delay", type=float, default=0.2,
        help="Пауза между запросами в секундах (по умолчанию 0.2)"
    )
    parser.add_argument(
        "--email", type=str, default=os.environ.get("CROSSREF_MAILTO"),
        help="Ваш e‑mail для User-Agent/параметра mailto (вежливое использование API Crossref). "
             "Можно также задать через переменную окружения CROSSREF_MAILTO."
    )
    parser.add_argument(
        "--timeout", type=float, default=20.0,
        help="Таймаут HTTP-запроса Crossref, сек."
    )
    args = parser.parse_args()

    infile = args.input_csv
    outfile = args.output_csv or os.path.splitext(infile)[0] + "_with_is_doi.csv"

    try:
        df = pd.read_csv(infile)
    except Exception as e:
        print(f"Не удалось прочитать CSV: {e}", file=sys.stderr)
        sys.exit(1)

    if "Article title" not in df.columns:
        print("В файле нет столбца 'Article title'.", file=sys.stderr)
        sys.exit(1)

    # Если в таблице есть колонка year — используем её как дополнительный фильтр (не обязательно)
    has_year_col = "year" in df.columns

    # Кэшируем повторы заголовков
    cache: Dict[Tuple[str, Optional[int]], Tuple[bool, Optional[str]]] = {}

    results: List[bool] = []
    dois: List[Optional[str]] = []
    
    # Добавляем прогресс-бар
    for i, row in tqdm(df.iterrows(), total=len(df), desc="Processing articles"):
        raw_title = row.get("Article title", "")
        year: Optional[int] = None
        if has_year_col:
            try:
                year = int(row.get("year"))
            except Exception:
                year = None

        key = (normalize_title(str(raw_title)), year)
        if key in cache:
            ok, doi = cache[key]
        else:
            try:
                ok, doi = has_doi_for_title(str(raw_title), year, args.email, args.timeout, args.threshold)
            except Exception:
                ok, doi = False, None
            cache[key] = (bool(ok), doi)

        results.append(bool(ok))
        dois.append(doi)
        # мягкое ограничение скорости
        time.sleep(args.delay)

    df_out = df.copy()
    df_out["is_doi"] = results
    df_out["doi"] = dois

    try:
        df_out.to_csv(outfile, index=False)
    except Exception as e:
        print(f"Не удалось сохранить результат: {e}", file=sys.stderr)
        sys.exit(1)

    print(f"Готово. Сохранено: {outfile} ({len(df_out)} строк).")


if __name__ == "__main__":
    main()
