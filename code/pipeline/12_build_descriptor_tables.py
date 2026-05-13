#!/usr/bin/env python3
"""Build descriptor, label, and medium parsing tables for Stage 3."""

from __future__ import annotations

import argparse
import json
import re
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=20260511)
    return parser.parse_args()


def normalize_text(value) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return text or None


def normalize_key(value) -> str | None:
    text = normalize_text(value)
    if text is None:
        return None
    return re.sub(r"[^A-Z0-9]+", "", text.upper())


def build_label_key_table(label_metadata: pd.DataFrame) -> pd.DataFrame:
    rows = []
    key_sources = ["drug_name", "generic_name", "brand_name", "title_clean"]
    for _, row in label_metadata.iterrows():
        for source in key_sources:
            key = normalize_key(row.get(source))
            if key:
                rows.append(
                    {
                        "label_source": row.get("label_source"),
                        "label_name_key": key,
                        "label_name_source": source,
                        "label_identifier": row.get("set_id") or row.get("application_number"),
                        "title_clean": row.get("title_clean"),
                    }
                )
    if not rows:
        return pd.DataFrame(columns=["label_source", "label_name_key", "label_name_source", "label_identifier", "title_clean"])
    return pd.DataFrame(rows).drop_duplicates(subset=["label_source", "label_name_key", "label_identifier"])


def compute_rdkit_descriptors(smiles: str | None) -> dict[str, object]:
    if not smiles or pd.isna(smiles):
        return {
            "rdkit_smiles": pd.NA,
            "rdkit_canonical_smiles": pd.NA,
            "rdkit_valid_smiles_flag": False,
            "rdkit_mw": pd.NA,
            "rdkit_xlogp": pd.NA,
            "rdkit_tpsa": pd.NA,
            "rdkit_hbd": pd.NA,
            "rdkit_hba": pd.NA,
            "rdkit_rotatable_bonds": pd.NA,
            "rdkit_heavy_atom_count": pd.NA,
            "rdkit_aromatic_ring_count": pd.NA,
            "rdkit_formal_charge": pd.NA,
            "rdkit_fraction_csp3": pd.NA,
            "rdkit_hetero_atom_count": pd.NA,
            "rdkit_ring_count": pd.NA,
        }
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        return {
            "rdkit_smiles": str(smiles),
            "rdkit_canonical_smiles": pd.NA,
            "rdkit_valid_smiles_flag": False,
            "rdkit_mw": pd.NA,
            "rdkit_xlogp": pd.NA,
            "rdkit_tpsa": pd.NA,
            "rdkit_hbd": pd.NA,
            "rdkit_hba": pd.NA,
            "rdkit_rotatable_bonds": pd.NA,
            "rdkit_heavy_atom_count": pd.NA,
            "rdkit_aromatic_ring_count": pd.NA,
            "rdkit_formal_charge": pd.NA,
            "rdkit_fraction_csp3": pd.NA,
            "rdkit_hetero_atom_count": pd.NA,
            "rdkit_ring_count": pd.NA,
        }
    return {
        "rdkit_smiles": str(smiles),
        "rdkit_canonical_smiles": Chem.MolToSmiles(mol, canonical=True),
        "rdkit_valid_smiles_flag": True,
        "rdkit_mw": float(Descriptors.MolWt(mol)),
        "rdkit_xlogp": float(Crippen.MolLogP(mol)),
        "rdkit_tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "rdkit_hbd": int(Lipinski.NumHDonors(mol)),
        "rdkit_hba": int(Lipinski.NumHAcceptors(mol)),
        "rdkit_rotatable_bonds": int(Lipinski.NumRotatableBonds(mol)),
        "rdkit_heavy_atom_count": int(Lipinski.HeavyAtomCount(mol)),
        "rdkit_aromatic_ring_count": int(rdMolDescriptors.CalcNumAromaticRings(mol)),
        "rdkit_formal_charge": int(Chem.GetFormalCharge(mol)),
        "rdkit_fraction_csp3": float(rdMolDescriptors.CalcFractionCSP3(mol)),
        "rdkit_hetero_atom_count": int(rdMolDescriptors.CalcNumHeteroatoms(mol)),
        "rdkit_ring_count": int(rdMolDescriptors.CalcNumRings(mol)),
    }


def load_curve_table(root: Path) -> pd.DataFrame:
    curve = pd.read_parquet(root / "data/interim/curve_table.parquet")
    curve["drug_key"] = curve["drug_name"].map(normalize_key)
    curve["drug_smiles_key"] = curve["drug_smiles"].map(normalize_text)
    return curve


def build_drug_lookup(curve: pd.DataFrame) -> pd.DataFrame:
    plga = curve[curve["source_id"] == "plga_mp"].copy()
    lookup = plga[["drug_name", "drug_smiles"]].drop_duplicates().reset_index(drop=True)
    desc_rows = [compute_rdkit_descriptors(smiles) for smiles in lookup["drug_smiles"]]
    desc = pd.DataFrame(desc_rows)
    lookup = pd.concat([lookup, desc], axis=1)
    lookup["drug_key"] = lookup["drug_name"].map(normalize_key)
    lookup["drug_smiles_key"] = lookup["drug_smiles"].map(normalize_text)
    lookup["descriptor_source"] = "plga_smiles"
    return lookup


def load_pubchem_lookup(root: Path) -> pd.DataFrame:
    path = root / "data/raw/pubchem/pubchem_lookup.csv"
    if not path.exists():
        return pd.DataFrame()
    lookup = pd.read_csv(path)
    if lookup.empty:
        return lookup
    lookup["drug_key"] = lookup["drug_name"].map(normalize_key)
    lookup["pubchem_smiles_key"] = lookup["pubchem_canonical_smiles"].map(normalize_text)
    return lookup


def fill_rdkit_from_smiles(descriptor: pd.DataFrame, smiles_col: str) -> pd.DataFrame:
    descriptor = descriptor.copy()
    need_cols = [
        "rdkit_smiles",
        "rdkit_canonical_smiles",
        "rdkit_valid_smiles_flag",
        "rdkit_mw",
        "rdkit_xlogp",
        "rdkit_tpsa",
        "rdkit_hbd",
        "rdkit_hba",
        "rdkit_rotatable_bonds",
        "rdkit_heavy_atom_count",
        "rdkit_aromatic_ring_count",
        "rdkit_formal_charge",
        "rdkit_fraction_csp3",
        "rdkit_hetero_atom_count",
        "rdkit_ring_count",
    ]
    if "rdkit_valid_smiles_flag" not in descriptor.columns:
        for col in need_cols:
            descriptor[col] = pd.NA
    for idx, row in descriptor.iterrows():
        valid = row.get("rdkit_valid_smiles_flag")
        if pd.notna(valid) and bool(valid):
            continue
        smiles = row.get(smiles_col)
        if pd.isna(smiles) or not str(smiles).strip():
            continue
        desc = compute_rdkit_descriptors(str(smiles))
        for key, value in desc.items():
            descriptor.at[idx, key] = value
    return descriptor


def enrich_with_pubchem(descriptor: pd.DataFrame, pubchem_lookup: pd.DataFrame) -> pd.DataFrame:
    descriptor = descriptor.copy()
    pubchem_cols = [
        "pubchem_cid",
        "pubchem_canonical_smiles",
        "pubchem_inchikey",
        "pubchem_formula",
        "pubchem_mw",
        "pubchem_xlogp",
        "pubchem_tpsa",
        "pubchem_iupac_name",
        "pubchem_smiles_matches_input",
    ]
    if pubchem_lookup is None or pubchem_lookup.empty:
        for col in pubchem_cols:
            if col not in descriptor.columns:
                descriptor[col] = pd.NA
        return fill_rdkit_from_smiles(descriptor, "drug_smiles")

    subset = (
        pubchem_lookup[["drug_key"] + pubchem_cols]
        .drop_duplicates(subset=["drug_key"], keep="first")
        .rename(columns={"drug_key": "drug_key"})
    )
    if "drug_key" not in descriptor.columns:
        descriptor["drug_key"] = descriptor["drug_name"].map(normalize_key)
    descriptor = descriptor.merge(subset, on="drug_key", how="left", suffixes=("", "_pubchem"))
    if "pubchem_canonical_smiles" in descriptor.columns:
        descriptor.loc[descriptor["drug_smiles"].isna(), "drug_smiles"] = descriptor.loc[descriptor["drug_smiles"].isna(), "pubchem_canonical_smiles"]
    return fill_rdkit_from_smiles(descriptor, "drug_smiles")


def build_descriptor_matrix(curve: pd.DataFrame, lookup: pd.DataFrame) -> pd.DataFrame:
    plga = curve[curve["source_id"] == "plga_mp"].merge(
        lookup,
        on=["drug_name", "drug_smiles", "drug_key", "drug_smiles_key"],
        how="left",
        suffixes=("", "_lookup"),
        validate="m:1",
    )

    lai = curve[curve["source_id"] == "lai_14"].copy()
    for col in lookup.columns:
        if col not in lai.columns and col not in {"drug_name", "drug_smiles", "drug_key", "drug_smiles_key", "descriptor_source"}:
            lai[col] = pd.NA
    lai["descriptor_source"] = "source_provided"

    oral_sources = {"oral_minitablet", "oral_cc_dissolution", "oral_direct_compression"}
    oral = curve[curve["source_id"].isin(oral_sources)].copy()
    if not oral.empty:
        oral["drug_name"] = oral["drug_name"].fillna("ibuprofen")
        oral["drug_smiles"] = oral["drug_smiles"].fillna("CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O")
        oral["drug_key"] = oral["drug_name"].map(normalize_key)
        oral["drug_smiles_key"] = oral["drug_smiles"].map(normalize_text)
        oral["descriptor_source"] = "source_provided_oral"
        for col in lookup.columns:
            if col not in oral.columns and col not in {"drug_name", "drug_smiles", "drug_key", "drug_smiles_key", "descriptor_source"}:
                oral[col] = pd.NA
        for col in ["n_points", "time_min", "time_max", "release_min", "release_max"]:
            if col not in oral.columns:
                oral[col] = pd.NA
    else:
        oral = pd.DataFrame()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        descriptor = pd.concat([plga, lai, oral], ignore_index=True, sort=False)
    descriptor["curve_source"] = descriptor["source_id"]
    descriptor = descriptor.sort_values(["source_id", "curve_id"]).reset_index(drop=True)
    return descriptor


def parse_dailymed_spls(path: Path) -> pd.DataFrame:
    obj = json.loads(path.read_text())
    rows = []
    for item in obj.get("data", []):
        title = normalize_text(item.get("title"))
        clean_title = title.split(" [", 1)[0] if title else None
        upper = clean_title.upper() if clean_title else ""
        rows.append(
            {
                "label_source": "DailyMed_spls_api",
                "source_file": path.name,
                "set_id": normalize_text(item.get("setid")),
                "application_number": pd.NA,
                "title": title,
                "title_clean": clean_title,
                "drug_name": clean_title,
                "brand_name": pd.NA,
                "generic_name": pd.NA,
                "dosage_form": _guess_dosage_form(upper),
                "route": pd.NA,
                "manufacturer": pd.NA,
                "sponsor_name": pd.NA,
                "published_date": normalize_text(item.get("published_date")),
                "effective_date": pd.NA,
                "approval_year": _parse_year(item.get("published_date")),
                "marketed_flag": True,
                "is_extended_release": bool(re.search(r"\b(EXTENDED RELEASE|XR|ER)\b", upper)),
                "is_delayed_release": bool(re.search(r"\b(DELAYED RELEASE|DR)\b", upper)),
                "is_depot": bool(re.search(r"\bDEPOT\b", upper)),
                "is_microsphere": bool(re.search(r"\bMICROSPHERE\b", upper)),
                "do_not_crush_flag": bool(re.search(r"DO NOT CRUSH", upper)),
                "source_system": "DailyMed",
                "evidence_text": title,
                "raw_json": json.dumps(item, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def parse_dailymed_xml(path: Path) -> pd.DataFrame:
    text = path.read_text(errors="ignore")
    root = ET.fromstring(text)

    def find_first(elem, local_name: str):
        for node in elem.iter():
            if node.tag.endswith("}" + local_name) or node.tag == local_name:
                return node
        return None

    def find_text(elem, local_name: str):
        node = find_first(elem, local_name)
        if node is None:
            return None
        text = "".join(node.itertext()).strip()
        return text or None

    def find_attr(elem, local_name: str, attr: str):
        node = find_first(elem, local_name)
        if node is None:
            return None
        return normalize_text(node.attrib.get(attr))

    title = find_text(root, "title")
    title_clean = re.sub(r"\s+", " ", title).strip() if title else None
    manufacturer = find_text(root, "name")
    rows = [
        {
            "label_source": "DailyMed_xml",
            "source_file": path.name,
            "set_id": find_attr(root, "setId", "root"),
            "application_number": pd.NA,
            "title": title,
            "title_clean": title_clean,
            "drug_name": title_clean,
            "brand_name": pd.NA,
            "generic_name": pd.NA,
            "dosage_form": _guess_dosage_form(title_clean.upper() if title_clean else ""),
            "route": pd.NA,
            "manufacturer": manufacturer,
            "sponsor_name": pd.NA,
            "published_date": pd.NA,
            "effective_date": find_attr(root, "effectiveTime", "value"),
            "approval_year": _parse_year(find_attr(root, "effectiveTime", "value")),
            "marketed_flag": True,
            "is_extended_release": bool(re.search(r"\b(EXTENDED RELEASE|XR|ER)\b", title_clean.upper() if title_clean else "")),
            "is_delayed_release": bool(re.search(r"\b(DELAYED RELEASE|DR)\b", title_clean.upper() if title_clean else "")),
            "is_depot": bool(re.search(r"\bDEPOT\b", title_clean.upper() if title_clean else "")),
            "is_microsphere": bool(re.search(r"\bMICROSPHERE\b", title_clean.upper() if title_clean else "")),
            "do_not_crush_flag": bool(re.search(r"DO NOT CRUSH", title_clean.upper() if title_clean else "")),
            "source_system": "DailyMed",
            "evidence_text": title_clean,
            "raw_xml": text,
        }
    ]
    return pd.DataFrame(rows)


def parse_openfda(path: Path) -> pd.DataFrame:
    obj = json.loads(path.read_text())
    rows = []
    for record in obj.get("results", []):
        openfda = record.get("openfda", {}) or {}
        products = record.get("products", []) or []
        product = products[0] if products else {}
        submission = (record.get("submissions") or [{}])[0]
        approval_date = normalize_text(submission.get("submission_status_date"))
        rows.append(
            {
                "label_source": "openFDA_drugsfda",
                "source_file": path.name,
                "set_id": (openfda.get("spl_set_id") or [None])[0],
                "application_number": normalize_text(record.get("application_number")),
                "title": normalize_text(record.get("application_number")),
                "title_clean": normalize_text(record.get("application_number")),
                "drug_name": (openfda.get("generic_name") or openfda.get("brand_name") or [None])[0],
                "brand_name": (openfda.get("brand_name") or [None])[0],
                "generic_name": (openfda.get("generic_name") or [None])[0],
                "dosage_form": normalize_text(product.get("dosage_form")),
                "route": (openfda.get("route") or [None])[0],
                "manufacturer": (openfda.get("manufacturer_name") or [None])[0],
                "sponsor_name": normalize_text(record.get("sponsor_name")),
                "published_date": approval_date,
                "effective_date": approval_date,
                "approval_year": _parse_year(approval_date),
                "marketed_flag": True,
                "is_extended_release": bool(re.search(r"\b(EXTENDED RELEASE|XR|ER)\b", (normalize_text(product.get("dosage_form")) or "").upper())),
                "is_delayed_release": bool(re.search(r"\b(DELAYED RELEASE|DR)\b", (normalize_text(product.get("dosage_form")) or "").upper())),
                "is_depot": bool(re.search(r"\bDEPOT\b", (normalize_text(product.get("dosage_form")) or "").upper())),
                "is_microsphere": bool(re.search(r"\bMICROSPHERE\b", (normalize_text(product.get("dosage_form")) or "").upper())),
                "do_not_crush_flag": pd.NA,
                "source_system": "openFDA",
                "evidence_text": json.dumps(record, ensure_ascii=False),
                "raw_json": json.dumps(record, ensure_ascii=False),
            }
        )
    return pd.DataFrame(rows)


def _guess_dosage_form(text: str | None) -> str | None:
    if not text:
        return None
    patterns = [
        "TABLET, ORALLY DISINTEGRATING",
        "EXTENDED RELEASE TABLET",
        "TABLET",
        "CAPSULE",
        "SOLUTION",
        "SUSPENSION",
        "INJECTION",
        "CREAM",
        "OINTMENT",
        "GEL",
        "LOTION",
        "SPRAY",
        "PATCH",
    ]
    for pattern in patterns:
        if pattern in text:
            return pattern
    return None


def _parse_year(value) -> int | pd.NA:
    text = normalize_text(value)
    if not text:
        return pd.NA
    m = re.search(r"(19|20)\d{2}", text)
    if m:
        return int(m.group(0))
    if len(text) == 8 and text.isdigit():
        return int(text[:4])
    return pd.NA


def parse_medium_parsed(root: Path) -> pd.DataFrame:
    rows = []
    oral_root = root / "data/raw/oral"
    candidates = [
        oral_root / "minitablets" / "Reseach_data_Mutylo_et_al_2024_R1.xlsx",
        oral_root / "tablet_disintegration" / "CC Dissolution.xlsx",
        oral_root / "tablet_disintegration" / "Tablet_residua.xlsx",
        oral_root / "direct_compression" / "FlexibleDissolutionModelling_Dataset.xlsx",
    ]
    for path in candidates:
        if not path.exists():
            continue
        xl = pd.ExcelFile(path)
        if path.name == "FlexibleDissolutionModelling_Dataset.xlsx":
            param_df = pd.read_excel(path, sheet_name="Fitting parameters", header=None)
            profile_sheets = [s for s in xl.sheet_names if s.endswith("_modelledprofiles")]
            for sheet in profile_sheets:
                drug_hint = sheet.split("_", 1)[0].lower()
                rows.append(
                    {
                        "source_file": path.name,
                        "sheet_name": sheet,
                        "medium_label": f"direct-compression modelled profiles; {drug_hint}",
                        "medium_family": "oral_direct_compression",
                        "context_kind": "modelled_profile",
                        "active_drug_hint": drug_hint,
                        "surfactant_type": pd.NA,
                        "surfactant_pct": pd.NA,
                        "evidence_text": f"{sheet}; Fitting parameters rows={int(param_df.dropna(how='all').shape[0])}",
                    }
                )
            continue
        if path.name == "Reseach_data_Mutylo_et_al_2024_R1.xlsx":
            df = pd.read_excel(path, sheet_name="Dissolution_experiments", header=None)
            r = 0
            block = 0
            while r < len(df):
                if normalize_text(df.iat[r, 2]) == "Time (min)":
                    label = normalize_text(df.iat[r - 1, 2]) if r > 0 else None
                    if not label or label.lower() == "nan":
                        label = f"minitablet_block_{block + 1}"
                    block += 1
                    rows.append(
                        {
                            "source_file": path.name,
                            "sheet_name": "Dissolution_experiments",
                            "medium_label": label,
                            "medium_family": "oral_minitablet",
                            "context_kind": "release_block",
                            "active_drug_hint": "ibuprofen",
                            "surfactant_type": pd.NA,
                            "surfactant_pct": pd.NA,
                            "evidence_text": label,
                        }
                    )
                r += 1
            continue
        for sheet in xl.sheet_names:
            if sheet in {"Average", "Average_Hard", "Median_Size", "d50_STD", "d90_STD", "STD_Data"}:
                continue
            df = pd.read_excel(path, sheet_name=sheet, header=None)
            first_strings = [
                normalize_text(v)
                for v in df.iloc[:3, :8].astype(str).replace("nan", pd.NA).stack().tolist()
                if normalize_text(v)
            ]
            evidence = "; ".join(first_strings[:3])
            pct_match = re.search(r"(?P<pct>\d+(?:\.\d+)?)\s*%\s*(?P<token>CC|CP)", sheet.upper())
            if not pct_match:
                header_text = evidence.upper() if evidence else ""
                pct_match = re.search(r"(?P<pct>\d+(?:\.\d+)?)\s*%\s*(?P<token>CC|CP)", header_text)
            medium_label = sheet
            surfactant_type = None
            surfactant_pct = pd.NA
            if pct_match:
                surfactant_type = pct_match.group("token")
                surfactant_pct = float(pct_match.group("pct"))
                medium_label = f"{surfactant_pct:g}% {surfactant_type}"
            if sheet.upper() == "CP" and evidence:
                medium_label = evidence.split(";")[0]
                surfactant_type = "CP"
                cp_match = re.search(r"(?P<pct>\d+(?:\.\d+)?)\s*%\s*CP", medium_label.upper())
                surfactant_pct = float(cp_match.group("pct")) if cp_match else pd.NA
            rows.append(
                {
                    "source_file": path.name,
                    "sheet_name": sheet,
                    "medium_label": medium_label,
                    "medium_family": "tablet_disintegration" if "CC Dissolution" in path.name else "tablet_residua",
                    "context_kind": "medium_condition",
                    "active_drug_hint": "IBU" if "CC Dissolution" in path.name else "IBU",
                    "surfactant_type": surfactant_type,
                    "surfactant_pct": surfactant_pct,
                    "evidence_text": evidence,
                }
            )
    return pd.DataFrame(rows)


def write_df(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    interim_dir = (root / args.interim_dir).resolve()
    processed_dir = (root / args.processed_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    curve = load_curve_table(root)
    lookup = build_drug_lookup(curve)
    descriptor = build_descriptor_matrix(curve, lookup)
    pubchem_lookup = load_pubchem_lookup(root)
    descriptor = enrich_with_pubchem(descriptor, pubchem_lookup)
    label_metadata = pd.concat(
        [
            parse_dailymed_spls(root / "data/raw/dailymed/risperidone_spls.json"),
            parse_dailymed_xml(root / "data/raw/dailymed/example_label.xml"),
            parse_openfda(root / "data/raw/openfda/drugsfda_one_record.json"),
        ],
        ignore_index=True,
        sort=False,
    )
    label_keys = build_label_key_table(label_metadata)
    if not label_keys.empty:
        label_match = lookup.merge(
            label_keys,
            left_on="drug_key",
            right_on="label_name_key",
            how="left",
            indicator=True,
        )
        label_match["label_match_flag"] = label_match["_merge"].eq("both")
        matched_lookup = label_match[label_match["label_match_flag"]].copy()
    else:
        matched_lookup = pd.DataFrame(columns=list(lookup.columns) + ["label_source", "label_name_key", "label_name_source", "label_identifier", "title_clean", "_merge", "label_match_flag"])
    matched_drug_keys = set(matched_lookup["drug_key"].dropna()) if not matched_lookup.empty else set()
    descriptor["label_match_flag"] = descriptor["drug_key"].isin(matched_drug_keys)
    curve_label_matches = (
        descriptor[descriptor["label_match_flag"]]
        .merge(label_keys, left_on="drug_key", right_on="label_name_key", how="inner")
        if matched_drug_keys and not label_keys.empty
        else pd.DataFrame(columns=list(descriptor.columns) + list(label_keys.columns))
    )
    medium_parsed = parse_medium_parsed(root)

    write_df(lookup, processed_dir / "drug_descriptor_lookup.parquet")
    if pubchem_lookup is not None and not pubchem_lookup.empty:
        write_df(pubchem_lookup, processed_dir / "pubchem_lookup.parquet")
    write_df(descriptor, processed_dir / "descriptor_matrix.parquet")
    write_df(label_metadata, processed_dir / "label_metadata.parquet")
    write_df(medium_parsed, processed_dir / "medium_parsed.parquet")
    write_df(matched_lookup, processed_dir / "drug_label_matches.parquet")
    write_df(curve_label_matches, processed_dir / "label_curve_matches.parquet")

    descriptor_summary = (
        descriptor.groupby("source_id", as_index=False)
        .agg(
            curves=("curve_id", "nunique"),
            rows=("curve_id", "size"),
            rdkit_valid_smiles=("rdkit_valid_smiles_flag", "sum"),
            rdkit_mw_nonnull=("rdkit_mw", lambda s: int(s.notna().sum())),
            label_direct_match=("label_match_flag", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
        )
    )
    descriptor_summary.to_csv(results_dir / "descriptor_matrix_summary.csv", index=False)

    label_summary = (
        label_metadata.groupby("label_source", as_index=False)
        .agg(
            rows=("label_source", "size"),
            marketed_flag=("marketed_flag", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
            extended_release=("is_extended_release", lambda s: int(pd.Series(s).fillna(False).astype(bool).sum())),
        )
    )
    label_summary.to_csv(results_dir / "label_metadata_summary.csv", index=False)

    medium_summary = (
        medium_parsed.groupby("source_file", as_index=False)
        .agg(rows=("sheet_name", "size"), conditions=("medium_label", "nunique"))
        if not medium_parsed.empty
        else pd.DataFrame(columns=["source_file", "rows", "conditions"])
    )
    medium_summary.to_csv(results_dir / "medium_parsed_summary.csv", index=False)

    qc = {
        "status": "PASS" if not descriptor.empty and not label_metadata.empty else "PARTIAL",
        "descriptor_rows": int(len(descriptor)),
        "descriptor_curves": int(descriptor["curve_id"].nunique()),
        "descriptor_sources": sorted(descriptor["source_id"].dropna().unique().tolist()),
        "label_rows": int(len(label_metadata)),
        "medium_rows": int(len(medium_parsed)),
        "lookup_rows": int(len(lookup)),
        "drug_label_matches": int(len(matched_lookup)),
        "curve_label_matches": int(len(curve_label_matches)),
    }
    (logs_dir / "stage3_descriptor_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
