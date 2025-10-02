#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Download all files from a Yandex Disk public folder (recursively) preserving structure.
Shows progress with tqdm.

Usage:
  python download.py --public-url <PUBLIC_LINK> --download-dir ./yadisk_download
"""

import argparse
import sys
import time
from pathlib import Path
from typing import List, Dict

import requests
from tqdm import tqdm


YANDEX_LIST_URL = "https://cloud-api.yandex.net/v1/disk/public/resources"
YANDEX_DOWNLOAD_URL = "https://cloud-api.yandex.net/v1/disk/public/resources/download"


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def yandex_get(session: requests.Session, url: str, params: Dict, retry: int = 5, backoff: float = 1.5) -> requests.Response:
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


def _norm_public_path(p: str | None) -> str | None:
    """
    For Yandex Disk public API: empty path is the root (better omit the param),
    nested elements require a leading slash: '/sub/dir'.
    """
    if not p:
        return None
    return "/" + p.lstrip("/")


def list_public_tree(session: requests.Session, public_url: str) -> List[Dict]:
    files: List[Dict] = []

    def walk(path: str):
        offset = 0
        limit = 1000
        first = True
        while True:
            params: Dict = {"public_key": public_url}
            ppath = _norm_public_path(path)
            if ppath is not None:  # do not pass path at the root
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


def get_download_href(session: requests.Session, public_url: str, remote_path: str) -> str:
    params: Dict = {"public_key": public_url}
    ppath = _norm_public_path(remote_path)
    if ppath is not None:
        params["path"] = ppath
    r = yandex_get(session, YANDEX_DOWNLOAD_URL, params)
    data = r.json()
    href = data.get("href")
    if not href:
        raise RuntimeError(f"No download href for '{remote_path}'")
    return href


def download_file(session: requests.Session, href: str, dst_path: Path, expected_size: int | None = None):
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
    if expected_size is not None and dst_path.exists() and dst_path.stat().st_size != expected_size:
        raise RuntimeError(
            f"Size mismatch for {dst_path} (expected {expected_size}, got {dst_path.stat().st_size})"
        )


def download_public_folder(public_url: str, download_dir: Path) -> List[Dict]:
    """
    Download ALL files from the public folder, preserving structure, into download_dir.
    Returns list of local files with fields: {"local_path": Path, "rel_path": str, "name": str, "size": int}
    """
    session = requests.Session()
    all_remote = list_public_tree(session, public_url)

    local_files: List[Dict] = []
    with tqdm(total=len(all_remote), unit="file", desc="Downloading files") as outer:
        for item in all_remote:
            rel_path = item["path"]
            name = item["name"]
            size = item.get("size")
            local_path = download_dir / rel_path
            if local_path.exists() and (size is None or local_path.stat().st_size == size):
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


def main():
    parser = argparse.ArgumentParser(description="Download Yandex Disk public folder contents recursively.")
    parser.add_argument("--public-url", required=True, help="Public link to a folder")
    parser.add_argument("--download-dir", default="yadisk_download", help="Local folder to save downloads")
    args = parser.parse_args()

    download_dir = Path(args.download_dir).expanduser().resolve()
    download_dir.mkdir(parents=True, exist_ok=True)

    print(f"Public link: {args.public_url}")
    print(f"Download to: {download_dir}")

    local_files = download_public_folder(args.public_url, download_dir)
    print(f"Done. Downloaded or verified: {len(local_files)} files")


if __name__ == "__main__":
    main()


