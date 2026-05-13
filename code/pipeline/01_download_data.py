#!/usr/bin/env python3
"""Generic downloader for project data sources.

The script reads a CSV registry with at least these columns:
- dataset_name
- source_url
- target_relpath
- status

Entries marked as `todo` or `manual` are recorded but not downloaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import requests


@dataclass
class DownloadRecord:
    dataset_name: str
    source_url: str
    target_path: str
    status: str
    bytes_downloaded: Optional[int] = None
    sha256: Optional[str] = None
    notes: Optional[str] = None


def sha256sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_registry(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            yield row


def download_file(url: str, target: Path, timeout: int = 60) -> int:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".part")
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        total = 0
        with tmp.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                fh.write(chunk)
                total += len(chunk)
    tmp.replace(target)
    return total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    records: list[DownloadRecord] = []
    for row in iter_registry(args.registry):
        status = (row.get("status") or "").strip().lower()
        dataset_name = row.get("dataset_name", "").strip()
        source_url = row.get("source_url", "").strip()
        target_relpath = row.get("target_relpath", "").strip()
        notes = row.get("notes", "").strip() or None
        target = root / target_relpath

        if status in {"manual", "todo", "deferred"}:
            records.append(
                DownloadRecord(
                    dataset_name=dataset_name,
                    source_url=source_url,
                    target_path=str(target),
                    status=status,
                    notes=notes,
                )
            )
            continue

        if args.dry_run:
            records.append(
                DownloadRecord(
                    dataset_name=dataset_name,
                    source_url=source_url,
                    target_path=str(target),
                    status="dry_run",
                    notes=notes,
                )
            )
            continue

        if target.exists() and target.is_file():
            records.append(
                DownloadRecord(
                    dataset_name=dataset_name,
                    source_url=source_url,
                    target_path=str(target),
                    status="exists",
                    bytes_downloaded=target.stat().st_size,
                    sha256=sha256sum(target),
                    notes=notes,
                )
            )
            continue

        bytes_downloaded = download_file(source_url, target)
        records.append(
            DownloadRecord(
                dataset_name=dataset_name,
                source_url=source_url,
                target_path=str(target),
                status="downloaded",
                bytes_downloaded=bytes_downloaded,
                sha256=sha256sum(target),
                notes=notes,
            )
        )

    payload = {
        "run_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "records": [asdict(r) for r in records],
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output_manifest:
        args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.output_manifest.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
