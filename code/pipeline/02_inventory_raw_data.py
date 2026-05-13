#!/usr/bin/env python3
"""Inventory raw data files and summarize Excel workbooks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


EXCEL_MAGIC = b"PK\x03\x04"


def sha256sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def write_tsv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def detect_kind(path: Path, prefix: bytes) -> str:
    if prefix != EXCEL_MAGIC:
        return "other"
    if not zipfile.is_zipfile(path):
        return "zip_like"
    try:
        with zipfile.ZipFile(path) as zf:
            names = set(zf.namelist())
        if "xl/workbook.xml" in names or any(name.startswith("xl/worksheets/") for name in names):
            return "excel_like"
        return "zip_archive"
    except Exception:
        return "zip_like"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/raw_file_inventory.tsv"))
    parser.add_argument("--xlsx-summary", type=Path, default=Path("data/manifests/xlsx_sheet_summary.tsv"))
    args = parser.parse_args()

    raw_root = args.root.resolve()
    run_at = datetime.now(timezone.utc).isoformat()
    file_rows = []
    xlsx_rows = []

    for path in sorted(p for p in raw_root.rglob("*") if p.is_file()):
        stat = path.stat()
        rel = path.relative_to(raw_root)
        with path.open("rb") as fh:
            prefix = fh.read(4)
        detected_kind = detect_kind(path, prefix)
        file_rows.append(
            {
                "run_at_utc": run_at,
                "relative_path": str(rel),
                "size_bytes": stat.st_size,
                "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                "suffix": path.suffix.lower(),
                "detected_kind": detected_kind,
                "sha256": sha256sum(path),
            }
        )

        if detected_kind == "excel_like" or path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
            try:
                xls = pd.ExcelFile(path)
                for sheet in xls.sheet_names:
                    try:
                        df = pd.read_excel(path, sheet_name=sheet)
                        xlsx_rows.append(
                            {
                                "run_at_utc": run_at,
                                "relative_path": str(rel),
                                "sheet_name": sheet,
                                "rows": int(df.shape[0]),
                                "columns": int(df.shape[1]),
                                "status": "ok",
                                "error": "",
                            }
                        )
                    except Exception as exc:
                        xlsx_rows.append(
                            {
                                "run_at_utc": run_at,
                                "relative_path": str(rel),
                                "sheet_name": sheet,
                                "rows": "",
                                "columns": "",
                                "status": "read_error",
                                "error": repr(exc),
                            }
                        )
            except Exception as exc:
                xlsx_rows.append(
                    {
                        "run_at_utc": run_at,
                        "relative_path": str(rel),
                        "sheet_name": "",
                        "rows": "",
                        "columns": "",
                        "status": "workbook_error",
                        "error": repr(exc),
                    }
                )

    write_tsv(
        args.output,
        file_rows,
        ["run_at_utc", "relative_path", "size_bytes", "mtime_utc", "suffix", "detected_kind", "sha256"],
    )
    write_tsv(
        args.xlsx_summary,
        xlsx_rows,
        ["run_at_utc", "relative_path", "sheet_name", "rows", "columns", "status", "error"],
    )
    print(f"files={len(file_rows)} xlsx_sheets={len(xlsx_rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
