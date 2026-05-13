#!/usr/bin/env python3
"""Stage 0 input audit helper.

This script audits the project root, key files, and the PLGA zip payload.
It is intentionally lightweight so it can run on both local and remote hosts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import sys
import zipfile
from pathlib import Path


def sha256sum(path: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_zip_info(path: Path) -> dict:
    info = {
        "exists": path.exists(),
        "path": str(path),
    }
    if not path.exists():
        return info
    info["size_bytes"] = path.stat().st_size
    info["sha256"] = sha256sum(path)
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            info["members"] = zf.namelist()
            info["member_count"] = len(info["members"])
            info["total_uncompressed_bytes"] = sum(i.file_size for i in zf.infolist())
    else:
        info["members"] = []
        info["member_count"] = 0
    return info


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = args.root.resolve()
    report = {
        "root": str(root),
        "platform": platform.platform(),
        "python": sys.version,
        "cwd": str(Path.cwd().resolve()),
        "env": {
            "CONDA_DEFAULT_ENV": os.environ.get("CONDA_DEFAULT_ENV"),
            "CONDA_PREFIX": os.environ.get("CONDA_PREFIX"),
            "VIRTUAL_ENV": os.environ.get("VIRTUAL_ENV"),
            "PATH": os.environ.get("PATH"),
        },
        "commands": {
            "python": shutil.which("python3") or shutil.which("python"),
            "conda": shutil.which("conda"),
            "mamba": shutil.which("mamba"),
            "ruff": shutil.which("ruff"),
        },
        "files": {},
    }

    for rel in ["AGENTS.md", "proposal.md", "A Dataset on Formulation Parameters and Characteristics of Drug-Loaded PLGA Microparticles.zip"]:
        p = root / rel
        report["files"][rel] = collect_zip_info(p) if p.suffix == ".zip" else {
            "exists": p.exists(),
            "path": str(p),
            "size_bytes": p.stat().st_size if p.exists() else None,
            "sha256": sha256sum(p) if p.exists() else None,
        }

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

