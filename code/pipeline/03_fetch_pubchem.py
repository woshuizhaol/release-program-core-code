#!/usr/bin/env python3
"""Fetch PubChem verification records for drug descriptors."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import requests


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input-curves", type=Path, default=Path("data/interim/curve_table.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/raw/pubchem/pubchem_lookup.csv"))
    parser.add_argument("--log", type=Path, default=Path("logs/downloads/pubchem.log"))
    parser.add_argument("--sleep", type=float, default=0.15)
    return parser.parse_args()


PUBCHEM_PROPERTIES = "MolecularFormula,MolecularWeight,ConnectivitySMILES,InChIKey,XLogP,TPSA,IUPACName"


def query_pubchem(url: str, method: str = "GET", data: dict[str, str] | None = None) -> tuple[str, dict[str, object] | None]:
    try:
        if method.upper() == "POST":
            resp = requests.post(url, data=data or {}, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
        else:
            resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
        status = f"HTTP_{resp.status_code}"
        if resp.status_code != 200:
            return status, None
        payload = resp.json()
        props = (payload.get("PropertyTable") or {}).get("Properties") or []
        if not props:
            return "NO_PROPERTIES", None
        return "OK", props[0]
    except Exception as exc:
        return f"ERROR:{type(exc).__name__}", None


def query_pubchem_json(url: str) -> tuple[str, dict[str, object] | None]:
    try:
        resp = requests.get(url, timeout=45, headers={"User-Agent": "Mozilla/5.0"})
        status = f"HTTP_{resp.status_code}"
        if resp.status_code != 200:
            return status, None
        return status, resp.json()
    except Exception as exc:
        return f"ERROR:{type(exc).__name__}", None


def build_query_rows(curve: pd.DataFrame) -> pd.DataFrame:
    rows = []
    unique = (
        curve[["drug_name", "drug_smiles", "source_id"]]
        .drop_duplicates()
        .sort_values(["drug_name", "drug_smiles"], na_position="last")
        .reset_index(drop=True)
    )
    for row in unique.itertuples(index=False):
        drug_name = None if pd.isna(row.drug_name) else str(row.drug_name).strip()
        drug_smiles = None if pd.isna(row.drug_smiles) else str(row.drug_smiles).strip()
        query_kind = "smiles" if drug_smiles else "name"
        query_value = drug_smiles if drug_smiles else drug_name
        if not query_value:
            rows.append(
                {
                    "drug_name": drug_name,
                    "input_kind": query_kind,
                    "input_value": query_value,
                    "query_status": "SKIP_EMPTY",
                }
            )
            continue
        if query_kind == "smiles":
            url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/" + PUBCHEM_PROPERTIES + "/JSON"
            status, props = query_pubchem(url, method="POST", data={"smiles": query_value})
        else:
            cid_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{quote(query_value, safe='')}/cids/JSON"
            cid_status, cid_payload = query_pubchem_json(cid_url)
            url = cid_url
            status = cid_status
            props = None
            if cid_payload is not None:
                cids = (cid_payload.get("IdentifierList") or {}).get("CID") or []
                cid = cids[0] if cids else None
                if cid is not None:
                    prop_url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/" + PUBCHEM_PROPERTIES + "/JSON"
                    status, props = query_pubchem(prop_url)
                    url = prop_url
            if props is None and drug_smiles:
                url = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/smiles/property/" + PUBCHEM_PROPERTIES + "/JSON"
                status, props = query_pubchem(url, method="POST", data={"smiles": drug_smiles})
        record = {
            "drug_name": drug_name,
            "source_id": row.source_id,
            "input_kind": query_kind,
            "input_value": query_value,
            "query_url": url,
            "query_status": status,
            "pubchem_cid": None,
            "pubchem_canonical_smiles": None,
            "pubchem_inchikey": None,
            "pubchem_formula": None,
            "pubchem_mw": None,
            "pubchem_xlogp": None,
            "pubchem_tpsa": None,
            "pubchem_iupac_name": None,
            "pubchem_smiles_matches_input": None,
        }
        if props:
            record.update(
                {
                    "pubchem_cid": props.get("CID"),
                    "pubchem_canonical_smiles": props.get("ConnectivitySMILES") or props.get("CanonicalSMILES"),
                    "pubchem_inchikey": props.get("InChIKey"),
                    "pubchem_formula": props.get("MolecularFormula"),
                    "pubchem_mw": props.get("MolecularWeight"),
                    "pubchem_xlogp": props.get("XLogP"),
                    "pubchem_tpsa": props.get("TPSA"),
                    "pubchem_iupac_name": props.get("IUPACName"),
                    "pubchem_smiles_matches_input": bool(
                        drug_smiles
                        and str(props.get("ConnectivitySMILES") or props.get("CanonicalSMILES") or "").replace(" ", "") == drug_smiles.replace(" ", "")
                    ),
                }
            )
        rows.append(record)
        time.sleep(0.15)
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    input_curves = (root / args.input_curves).resolve()
    output = (root / args.output).resolve()
    log_path = (root / args.log).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    curve = pd.read_parquet(input_curves)
    lookup = build_query_rows(curve)
    lookup.to_csv(output, index=False)

    status_counts = lookup["query_status"].fillna("UNKNOWN").value_counts().to_dict()
    payload = {
        "n_rows": int(len(lookup)),
        "status_counts": status_counts,
        "output": str(output),
    }
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
