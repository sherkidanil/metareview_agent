#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Скачивает публичную папку с Яндекс.Диска, рекурсивно.
Считает pdf/doc/docx и конвертирует их в Markdown с помощью docling.
Показывает прогресс через tqdm. Есть тестовый режим (первые 5).
Пропускает уже обработанные файлы (сравнение по <basename + size>), если не задан --force-overwrite.
"""

import argparse
import os
import sys
import json
import time
import shutil
import subprocess
from pathlib import Path
from typing import List, Dict, Tuple

import requests
from tqdm import tqdm

YANDEX_LIST_URL = "https://cloud-api.yandex.net/v1/disk/public/resources"
YANDEX_DOWNLOAD_URL = "https://cloud-api.yandex.net/v1/disk/public/resources/download"

SUPPORTED_EXTS = {".pdf", ".doc", ".docx"}

def eprint(*a, **kw):
    print(*a, file=sys.stderr, **kw)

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

# -------------------- Yandex Disk listing --------------------

def yandex_get(session: requests.Session, url: str, params: Dict, retry=5, backoff=1.5) -> requests.Response:
    for i in range(retry):
        r = session.get(url, params=params, timeout=60)
        if r.status_code in (200, 206):
            return r
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(backoff ** i)
            continue
        r.raise_for_status()
    r.raise_for_status()
    return r  # never

def list_public_tree(session: requests.Session, public_url: str) -> List[Dict]:
    files = []

    def walk(path: str):
        offset = 0
        limit = 1000
        first = True
        while True:
            params = {"public_key": public_url}
            ppath = _norm_public_path(path)
            if ppath is not None:  # в корне path не передаём вообще
                params["path"] = ppath
            params["limit"] = limit
            params["offset"] = offset

            r = yandex_get(session, YANDEX_LIST_URL, params)
            meta = r.json()

            if meta.get("type") == "file":
                name = meta.get("name") or Path(path).name
                files.append({"path": path, "name": name, "size": meta.get("size"), "type": "file"})
                return

            embedded = meta.get("_embedded", {})
            items = embedded.get("items", [])
            total = embedded.get("total", len(items))

            if first and total == 0 and not items and path:
                return

            for it in items:
                it_type = it.get("type")
                it_name = it.get("name", "")
                child_path = f"{path}/{it_name}" if path else it_name
                if it_type == "file":
                    files.append({
                        "path": child_path,
                        "name": it_name,
                        "size": it.get("size"),
                        "type": "file",
                    })
                elif it_type == "dir":
                    walk(child_path)
            offset += len(items)
            first = False
            if offset >= total or not items:
                break

    walk("")
    return files


# -------------------- Download --------------------

def get_download_href(session: requests.Session, public_url: str, remote_path: str) -> str:
    params = {"public_key": public_url}
    ppath = _norm_public_path(remote_path)
    if ppath is not None:
        params["path"] = ppath
    r = yandex_get(session, YANDEX_DOWNLOAD_URL, params)
    data = r.json()
    href = data.get("href")
    if not href:
        raise RuntimeError(f"No download href for '{remote_path}'")
    return href


def _norm_public_path(p: str | None) -> str | None:
    """
    Для public API Я.Диска: пустой path — корень ресурса (параметр лучше не передавать),
    а для вложенных элементов нужен ведущий слэш: '/sub/dir'.
    """
    if not p:
        return None
    return "/" + p.lstrip("/")


def download_file(session: requests.Session, href: str, dst_path: Path, expected_size: int = None):
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with session.get(href, stream=True, timeout=600) as r:
        r.raise_for_status()
        total = int(r.headers.get("Content-Length") or (expected_size or 0))
        with tqdm(total=total if total > 0 else None,
                  unit="B", unit_scale=True, desc=dst_path.name, leave=False) as pbar:
            with open(dst_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        if total:
                            pbar.update(len(chunk))
    # Проверка размера (если известен)
    if expected_size is not None and dst_path.exists() and dst_path.stat().st_size != expected_size:
        raise RuntimeError(f"Size mismatch for {dst_path} (expected {expected_size}, got {dst_path.stat().st_size})")

def download_public_folder(public_url: str, download_dir: Path) -> List[Dict]:
    """
    Скачивает ВСЕ файлы публичной папки (с сохранением структуры) в download_dir.
    Возвращает список локальных файлов с полями: {"local_path": Path, "rel_path": str, "name": str, "size": int}
    """
    session = requests.Session()
    all_remote = list_public_tree(session, public_url)

    # Скачиваем все файлы (любых типов), сохраняя структуру
    local_files = []
    with tqdm(total=len(all_remote), unit="file", desc="Downloading files") as outer:
        for item in all_remote:
            rel_path = item["path"]
            name = item["name"]
            size = item.get("size")
            local_path = download_dir / rel_path
            if local_path.exists() and (size is None or local_path.stat().st_size == size):
                # уже есть и совпадает размер — пропускаем
                local_files.append({"local_path": local_path, "rel_path": rel_path, "name": name, "size": size})
                outer.update(1)
                continue
            try:
                href = get_download_href(session, public_url, rel_path)
                download_file(session, href, local_path, expected_size=size)
                local_files.append({"local_path": local_path, "rel_path": rel_path, "name": name, "size": size})
            except Exception as ex:
                eprint(f"[download error] {rel_path}: {ex}")
            finally:
                outer.update(1)
    return local_files

# -------------------- Conversion (docling) --------------------

def ensure_docling():
    try:
        from docling.document_converter import DocumentConverter  # noqa
        return True
    except Exception as ex:
        eprint("Не удалось импортировать docling:", ex)
        eprint("Установите: pip install docling")
        return False

def convert_with_docling(converter, src_path: Path) -> str:
    """
    Возвращает Markdown-строку для файла src_path.
    Для .doc (старый формат) при наличии libreoffice конвертирует во временный PDF и обрабатывает его.
    """
    suffix = src_path.suffix.lower()
    if suffix == ".doc":
        # Попытка конвертировать в PDF через libreoffice
        if shutil.which("libreoffice"):
            tmp_dir = src_path.parent / ".tmp_doc2pdf"
            tmp_dir.mkdir(exist_ok=True)
            out_pdf = tmp_dir / (src_path.stem + ".pdf")
            # Конвертация
            cmd = ["libreoffice", "--headless", "--convert-to", "pdf", "--outdir", str(tmp_dir), str(src_path)]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            from docling.document_converter import DocumentConverter
            doc = converter.convert(str(out_pdf)).document
            md = doc.export_to_markdown()
            # очищать временный PDF не будем (может пригодиться), но можно удалить при желании
            return md
        else:
            raise RuntimeError("LibreOffice не установлен, .doc не поддержан. Установите: sudo apt install -y libreoffice")
    else:
        doc = converter.convert(str(src_path)).document
        md = doc.export_to_markdown()
        return md

def scan_local_docs(download_dir: Path) -> List[Dict]:
    """
    Возвращает список документов для конвертации: pdf/doc/docx
    Поля: {"abs": Path, "rel": str, "name": str, "size": int, "ext": str}
    """
    items = []
    for p in download_dir.rglob("*"):
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
            try:
                st = p.stat()
                items.append({
                    "abs": p,
                    "rel": str(p.relative_to(download_dir)),
                    "name": p.name,
                    "size": st.st_size,
                    "ext": p.suffix.lower(),
                })
            except Exception:
                pass
    return items

def convert_all(download_dir: Path, output_dir: Path, test: bool, force_overwrite: bool):
    index_path = output_dir / ".processed_index.json"
    index = load_index(index_path)
    processed_keys = {make_processed_key(it.get("name", ""), it.get("size", -1)) for it in index.get("items", [])}

    docs = scan_local_docs(download_dir)
    total_pdf = sum(1 for d in docs if d["ext"] == ".pdf")
    total_doc = sum(1 for d in docs if d["ext"] == ".doc")
    total_docx = sum(1 for d in docs if d["ext"] == ".docx")

    print(f"Найдено файлов: PDF={total_pdf}, DOC={total_doc}, DOCX={total_docx}, всего={len(docs)}")

    # флаг test: ограничим первыми 5 к обработке (после фильтрации по processed/overwrite)
    if not ensure_docling():
        sys.exit(1)
    from docling.document_converter import DocumentConverter
    converter = DocumentConverter()

    # Фильтрация по уже обработанным
    def should_skip(d):
        key = make_processed_key(d["name"], d["size"])
        return (not force_overwrite) and key in processed_keys

    docs_to_process = [d for d in docs if not should_skip(d)]
    if test:
        docs_to_process = docs_to_process[:5]

    skipped = len(docs) - len(docs_to_process)
    print(f"К обработке: {len(docs_to_process)} (пропущено как уже обработанные: {skipped})")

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

                # Обновляем индекс
                key = make_processed_key(d["name"], d["size"])
                # если такой уже есть — не дублируем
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
    print(f"Готово. Успешно: {successes}, ошибок: {failures}. Markdown в: {output_dir}")

# -------------------- CLI --------------------

def main():
    parser = argparse.ArgumentParser(description="Скачать публичную папку Яндекс.Диск и конвертировать PDF/DOC/DOCX в Markdown через docling.")
    parser.add_argument("--public-url", required=True, help="Публичная ссылка на папку (как есть, например: https://disk.360.yandex.ru/d/xRneyPLHDwiOMQ)")
    parser.add_argument("--download-dir", default="yadisk_download", help="Локальная папка для скачивания")
    parser.add_argument("--output-dir", default="output", help="Папка для Markdown-экспорта")
    parser.add_argument("--test", action="store_true", help="Тестовый режим: конвертировать только первые 5 документов")
    parser.add_argument("--force-overwrite", action="store_true", help="Игнорировать индекс и конвертировать заново")
    args = parser.parse_args()

    download_dir = Path(args.download_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    download_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Публичная ссылка: {args.public_url}")
    print(f"Скачивание в:    {download_dir}")
    print(f"Экспорт в MD:     {output_dir}")
    print(f"Режим: {'TEST (5 файлов)' if args.test else 'ALL'} | force_overwrite={args.force_overwrite}")

    local_files = download_public_folder(args.public_url, download_dir)

    # после скачивания — считаем и конвертируем только pdf/doc/docx
    convert_all(download_dir, output_dir, test=args.test, force_overwrite=args.force_overwrite)

if __name__ == "__main__":
    main()
