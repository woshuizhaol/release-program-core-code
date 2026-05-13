#!/usr/bin/env python3
"""Build the release corpus from PLGA, LAI, and public oral dissolution datasets."""

from __future__ import annotations

import argparse
import math
import re
from pathlib import Path

import pandas as pd


def make_curve_id(prefix: str, value) -> str:
    try:
        return f"{prefix}_{int(value):04d}"
    except Exception:
        return f"{prefix}_{value}"


def _na_series(length: int, dtype: str = "string") -> pd.Series:
    return pd.Series([pd.NA] * length, dtype=dtype)


OBS_BASE_COLS = [
    "source_id", "dataset_id", "curve_id", "study_id", "paper_id",
    "system_family", "dosage_form", "route", "geometry",
    "drug_name", "drug_smiles", "polymer_name", "polymer_family",
    "time_value_raw", "time_unit_raw", "time_day",
    "release_value_raw", "release_frac", "is_cumulative", "digitized_flag",
    "release_unit_inferred", "empirical_profile_flag", "modelled_profile_flag", "profile_kind",
    "medium_text", "pH", "temperature_c", "surfactant_type",
    "surfactant_pct", "apparatus", "rpm", "volume_ml",
    "approval_application_number", "spl_set_id", "marketed_flag",
    "obs_index",
]


def as_float(value) -> float | None:
    if pd.isna(value):
        return None
    try:
        out = float(value)
    except Exception:
        text = str(value).strip()
        m = re.search(r"-?\d+(?:\.\d+)?", text)
        if not m:
            return None
        out = float(m.group(0))
    if not math.isfinite(out):
        return None
    return out


def release_value_to_fraction(value: float | None, unit: str) -> float | None:
    if value is None:
        return None
    unit_norm = str(unit).strip().lower()
    if unit_norm in {"percent", "percentage", "%", "pct"}:
        return value / 100.0
    if unit_norm in {"fraction", "normalized_fraction", "unit_fraction"}:
        return value
    raise ValueError(f"Unsupported release unit: {unit}")


def add_profile_provenance(
    row: dict[str, object],
    *,
    release_unit: str,
    empirical: bool,
    modelled: bool,
    profile_kind: str,
) -> dict[str, object]:
    row.update(
        {
            "release_unit_inferred": release_unit,
            "empirical_profile_flag": bool(empirical),
            "modelled_profile_flag": bool(modelled),
            "profile_kind": profile_kind,
        }
    )
    return row


def _curve_profile_fields(empirical: bool, modelled: bool, profile_kind: str, release_unit: str) -> dict[str, object]:
    return {
        "empirical_profile_flag": bool(empirical),
        "modelled_profile_flag": bool(modelled),
        "profile_kind": profile_kind,
        "release_unit_inferred": release_unit,
    }
    return value


def clean_label(value) -> str | None:
    if pd.isna(value):
        return None
    text = re.sub(r"\s+", " ", str(value).strip())
    return text or None


def coerce_string_columns(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].astype("string")
    return df


def classify_minitablet_dosage(label: str | None) -> str:
    text = (label or "").lower()
    if "suspension" in text:
        return "suspension"
    if "granulate" in text:
        return "granulate"
    if "minitablet" in text or "mintablet" in text:
        return "minitablet"
    if "api" in text:
        return "active_pharmaceutical_ingredient"
    return "oral_dissolution_sample"


def load_plga(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = root / "data/raw/plga/source/A Dataset on Formulation Parameters and Characteristics of Drug-Loaded PLGA Microparticles"
    processed = pd.read_excel(base / "mp_dataset_processed.xlsx")
    formulation = pd.read_excel(base / "mp_dataset_initial_formulation.xlsx")
    meta = formulation[["Formulation Index", "Drug", "Drug SMILES", "DOI"]].drop_duplicates()
    df = processed.merge(meta, on="Formulation Index", how="left", validate="m:1")
    df["source_id"] = "plga_mp"
    df["dataset_id"] = df["source_id"]
    df["study_id"] = df["Formulation Index"]
    df["paper_id"] = df["DOI"]
    df["system_family"] = "PLGA_microparticle"
    df["dosage_form"] = "microparticle"
    df["route"] = pd.NA
    df["geometry"] = pd.NA
    df["drug_name"] = df["Drug"]
    df["drug_smiles"] = df["Drug SMILES"]
    df["polymer_name"] = "PLGA"
    df["polymer_family"] = "PLGA"
    df["time_value_raw"] = df["Time"]
    df["time_unit_raw"] = "day"
    df["curve_id"] = df["Formulation Index"].apply(lambda x: make_curve_id("PLGA", x))
    df["time_day"] = pd.to_numeric(df["Time"], errors="coerce")
    df["release_frac"] = pd.to_numeric(df["Release"], errors="coerce")
    df["release_value_raw"] = df["Release"]
    df["is_cumulative"] = True
    df["digitized_flag"] = pd.NA
    df["release_unit_inferred"] = "fraction"
    df["empirical_profile_flag"] = True
    df["modelled_profile_flag"] = False
    df["profile_kind"] = "empirical_release_profile"
    df["medium_text"] = pd.NA
    df["pH"] = pd.NA
    df["temperature_c"] = pd.NA
    df["surfactant_type"] = pd.NA
    df["surfactant_pct"] = pd.NA
    df["apparatus"] = pd.NA
    df["rpm"] = pd.NA
    df["volume_ml"] = pd.NA
    df["approval_application_number"] = pd.NA
    df["spl_set_id"] = pd.NA
    df["marketed_flag"] = pd.NA
    df = df.sort_values(["curve_id", "time_day"]).reset_index(drop=True)
    df["obs_index"] = df.groupby("curve_id").cumcount() + 1
    obs_cols = [
        "source_id", "dataset_id", "curve_id", "study_id", "paper_id",
        "system_family", "dosage_form", "route", "geometry",
        "drug_name", "drug_smiles", "polymer_name", "polymer_family",
        "time_value_raw", "time_unit_raw", "time_day",
        "release_value_raw", "release_frac", "is_cumulative", "digitized_flag",
        "medium_text", "pH", "temperature_c", "surfactant_type",
        "surfactant_pct", "apparatus", "rpm", "volume_ml",
        "approval_application_number", "spl_set_id", "marketed_flag",
        "obs_index",
        "Formulation Index", "Drug", "Drug SMILES", "DOI",
        "Drug MW", "Drug TPSA", "Drug LogP", "Polymer MW", "LA/GA",
        "Initial Drug-to-Polymer Ratio", "Particle Size",
        "Drug Loading Capacity", "Drug Encapsulation Efficiency",
        "Solubility Enhancer Concentration",
    ]
    obs = df[obs_cols].copy()
    obs["source_file"] = "mp_dataset_processed.xlsx"

    curve = (
        df.groupby("curve_id", as_index=False)
        .agg(
            source_id=("source_id", "first"),
            dataset_id=("dataset_id", "first"),
            study_id=("study_id", "first"),
            paper_id=("paper_id", "first"),
            system_family=("system_family", "first"),
            dosage_form=("dosage_form", "first"),
            route=("route", "first"),
            geometry=("geometry", "first"),
            drug_name=("drug_name", "first"),
            drug_smiles=("drug_smiles", "first"),
            polymer_name=("polymer_name", "first"),
            polymer_family=("polymer_family", "first"),
            formulation_index=("Formulation Index", "first"),
            n_points=("obs_index", "size"),
            time_min=("time_day", "min"),
            time_max=("time_day", "max"),
            release_min=("release_frac", "min"),
            release_max=("release_frac", "max"),
            drug_mw=("Drug MW", "first"),
            drug_tpsa=("Drug TPSA", "first"),
            drug_logp=("Drug LogP", "first"),
            polymer_mw=("Polymer MW", "first"),
            la_ga=("LA/GA", "first"),
            drug_polymer_ratio=("Initial Drug-to-Polymer Ratio", "first"),
            particle_size=("Particle Size", "first"),
            loading_capacity=("Drug Loading Capacity", "first"),
            encapsulation_efficiency=("Drug Encapsulation Efficiency", "first"),
            enhancer_conc=("Solubility Enhancer Concentration", "first"),
        )
    )
    for key, value in _curve_profile_fields(True, False, "empirical_release_profile", "fraction").items():
        curve[key] = value

    entity = (
        df[["Drug", "Drug SMILES", "Drug MW", "Drug TPSA", "Drug LogP"]]
        .drop_duplicates()
        .rename(columns={"Drug": "entity_name"})
        .assign(entity_type="drug", source="plga_mp")
    )
    return obs, curve, entity


def load_lai(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    base = root / "data/raw/lai"
    lai14 = pd.read_excel(base / "Dataset_14_feat.tsv")
    lai17 = pd.read_excel(base / "Dataset_17_feat.tsv")

    for df, tag in [(lai14, "lai_14"), (lai17, "lai_17")]:
        df["source_id"] = tag
        df["dataset_id"] = df["source_id"]
        df["study_id"] = df["Experimental_index"]
        df["paper_id"] = "Bannigan_2022_Zenodo"
        df["system_family"] = "polymeric_lai"
        df["dosage_form"] = "long_acting_injectable"
        df["route"] = "parenteral"
        df["geometry"] = pd.NA
        df["drug_name"] = pd.NA
        df["drug_smiles"] = pd.NA
        df["polymer_name"] = pd.NA
        df["polymer_family"] = pd.NA
        df["time_value_raw"] = df["Time"]
        df["time_unit_raw"] = "day"
        df["curve_id"] = df["Experimental_index"].apply(lambda x: make_curve_id("LAI", x))
        df["time_day"] = pd.to_numeric(df["Time"], errors="coerce")
        df["release_frac"] = pd.to_numeric(df["Release"], errors="coerce")
        df["release_value_raw"] = df["Release"]
        df["is_cumulative"] = True
        df["digitized_flag"] = pd.NA
        df["release_unit_inferred"] = "fraction"
        df["empirical_profile_flag"] = True
        df["modelled_profile_flag"] = False
        df["profile_kind"] = "empirical_release_profile"
        df["medium_text"] = pd.NA
        df["pH"] = pd.NA
        df["temperature_c"] = pd.NA
        df["surfactant_type"] = pd.NA
        df["surfactant_pct"] = pd.NA
        df["apparatus"] = pd.NA
        df["rpm"] = pd.NA
        df["volume_ml"] = pd.NA
        df["approval_application_number"] = pd.NA
        df["spl_set_id"] = pd.NA
        df["marketed_flag"] = pd.NA
        df.sort_values(["curve_id", "time_day"], inplace=True)
        df["obs_index"] = df.groupby("curve_id").cumcount() + 1

    obs_cols = [
        "source_id", "dataset_id", "curve_id", "study_id", "paper_id",
        "system_family", "dosage_form", "route", "geometry",
        "drug_name", "drug_smiles", "polymer_name", "polymer_family",
        "time_value_raw", "time_unit_raw", "time_day",
        "release_value_raw", "release_frac", "is_cumulative", "digitized_flag",
        "medium_text", "pH", "temperature_c", "surfactant_type",
        "surfactant_pct", "apparatus", "rpm", "volume_ml",
        "approval_application_number", "spl_set_id", "marketed_flag",
        "obs_index",
        "Experimental_index", "DP_Group", "LA/GA", "Polymer_MW", "CL Ratio",
        "Drug_Tm", "Drug_Pka", "Initial D/M ratio", "DLC", "SA-V", "SE",
        "Drug_Mw", "Drug_TPSA", "Drug_NHA", "Drug_LogP",
    ]
    obs = lai14[obs_cols].copy()
    obs["source_file"] = "Dataset_14_feat.tsv"

    curve = (
        lai14.groupby("curve_id", as_index=False)
        .agg(
            source_id=("source_id", "first"),
            dataset_id=("dataset_id", "first"),
            study_id=("study_id", "first"),
            paper_id=("paper_id", "first"),
            system_family=("system_family", "first"),
            dosage_form=("dosage_form", "first"),
            route=("route", "first"),
            geometry=("geometry", "first"),
            drug_name=("drug_name", "first"),
            drug_smiles=("drug_smiles", "first"),
            polymer_name=("polymer_name", "first"),
            polymer_family=("polymer_family", "first"),
            experimental_index=("Experimental_index", "first"),
            dp_group=("DP_Group", "first"),
            la_ga=("LA/GA", "first"),
            polymer_mw=("Polymer_MW", "first"),
            cl_ratio=("CL Ratio", "first"),
            drug_tm=("Drug_Tm", "first"),
            drug_pka=("Drug_Pka", "first"),
            initial_dm_ratio=("Initial D/M ratio", "first"),
            dlc=("DLC", "first"),
            sa_v=("SA-V", "first"),
            se=("SE", "first"),
            drug_mw=("Drug_Mw", "first"),
            drug_tpsa=("Drug_TPSA", "first"),
            drug_nha=("Drug_NHA", "first"),
            drug_logp=("Drug_LogP", "first"),
            n_points=("obs_index", "size"),
            time_min=("time_day", "min"),
            time_max=("time_day", "max"),
            release_min=("release_frac", "min"),
            release_max=("release_frac", "max"),
        )
    )
    for key, value in _curve_profile_fields(True, False, "empirical_release_profile", "fraction").items():
        curve[key] = value

    aux17 = (
        lai17.groupby("curve_id", as_index=False)
        .agg(
            T_0_25=("T=0.25", "first"),
            T_0_5=("T=0.5", "first"),
            T_1_0=("T=1.0", "first"),
        )
    )

    entity = (
        lai14[["DP_Group", "Drug_Mw", "Drug_TPSA", "Drug_NHA", "Drug_LogP", "Polymer_MW", "LA/GA"]]
        .drop_duplicates()
        .rename(columns={"DP_Group": "entity_name"})
        .assign(entity_type="lai_group", source="lai_14")
    )
    return obs, curve, aux17, entity


def extract_minitablet_dissolution(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = root / "data/raw/oral/minitablets/Reseach_data_Mutylo_et_al_2024_R1.xlsx"
    if not path.exists():
        empty = pd.DataFrame()
        return empty, empty, empty
    df = pd.read_excel(path, sheet_name="Dissolution_experiments", header=None)
    rows: list[dict[str, object]] = []
    curve_meta: list[dict[str, object]] = []
    block_id = 0
    r = 0
    while r < len(df) - 4:
        if clean_label(df.iat[r, 2]) == "Time (min)":
            label = clean_label(df.iat[r - 1, 2]) if r > 0 else None
            if not label or label.lower() in {"nan"}:
                label = f"minitablet_block_{block_id + 1}"
            time_values = []
            for col in range(3, df.shape[1]):
                t = as_float(df.iat[r, col])
                if t is not None:
                    time_values.append((col, t))
            if len(time_values) < 5:
                r += 1
                continue

            # Prefer the published average profile when present; otherwise use the first Dis. (%) profile.
            value_row = None
            row_kind = None
            for rr in range(r + 1, min(r + 12, len(df))):
                marker = clean_label(df.iat[rr, 2])
                if marker == "Average":
                    value_row = rr
                    row_kind = "Average"
                    break
            if value_row is None:
                for rr in range(r + 1, min(r + 12, len(df))):
                    marker = clean_label(df.iat[rr, 2])
                    if marker == "Dis. (%)":
                        value_row = rr
                        row_kind = "Dis. (%)"
                        break
            if value_row is None:
                r += 1
                continue

            values = []
            for col, t_min in time_values:
                raw = as_float(df.iat[value_row, col])
                frac = release_value_to_fraction(raw, "percent")
                if frac is None:
                    continue
                values.append((col, t_min, raw, frac))
            if len(values) < 5:
                r += 1
                continue

            block_id += 1
            slug = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")[:40] or f"block_{block_id}"
            curve_id = f"ORAL_MINI_{block_id:04d}_{slug}"
            dosage = classify_minitablet_dosage(label)
            for obs_index, (_, t_min, raw, frac) in enumerate(values, start=1):
                rows.append(
                    add_profile_provenance(
                        {
                            "source_id": "oral_minitablet",
                            "dataset_id": "oral_minitablet_zenodo_13997250",
                            "curve_id": curve_id,
                            "study_id": block_id,
                            "paper_id": "Mutylo_2024_Zenodo_13997250",
                            "system_family": "oral_dissolution",
                            "dosage_form": dosage,
                            "route": "oral",
                            "geometry": "tablet" if "tablet" in dosage else pd.NA,
                            "drug_name": "ibuprofen",
                            "drug_smiles": pd.NA,
                            "polymer_name": pd.NA,
                            "polymer_family": pd.NA,
                            "time_value_raw": t_min,
                            "time_unit_raw": "minute",
                            "time_day": t_min / 1440.0,
                            "release_value_raw": raw,
                            "release_frac": frac,
                            "is_cumulative": True,
                            "digitized_flag": False,
                            "medium_text": "dissolution medium; see source workbook",
                            "pH": pd.NA,
                            "temperature_c": pd.NA,
                            "surfactant_type": pd.NA,
                            "surfactant_pct": pd.NA,
                            "apparatus": pd.NA,
                            "rpm": pd.NA,
                            "volume_ml": pd.NA,
                            "approval_application_number": pd.NA,
                            "spl_set_id": pd.NA,
                            "marketed_flag": False,
                            "obs_index": obs_index,
                            "source_file": path.name,
                            "source_sheet": "Dissolution_experiments",
                            "source_block_label": label,
                            "source_summary_row": row_kind,
                        },
                        release_unit="percent",
                        empirical=True,
                        modelled=False,
                        profile_kind="empirical_release_profile",
                    )
                )
            curve_meta.append(
                {
                    "curve_id": curve_id,
                    "source_id": "oral_minitablet",
                    "dataset_id": "oral_minitablet_zenodo_13997250",
                    "study_id": block_id,
                    "paper_id": "Mutylo_2024_Zenodo_13997250",
                    "system_family": "oral_dissolution",
                    "dosage_form": dosage,
                    "route": "oral",
                    "geometry": "tablet" if "tablet" in dosage else pd.NA,
                    "drug_name": "ibuprofen",
                    "drug_smiles": pd.NA,
                    "polymer_name": pd.NA,
                    "polymer_family": pd.NA,
                    "formulation_index": pd.NA,
                    "source_block_label": label,
                    **_curve_profile_fields(True, False, "empirical_release_profile", "percent"),
                }
            )
        r += 1

    obs = pd.DataFrame(rows)
    curve = pd.DataFrame(curve_meta)
    if not obs.empty:
        curve_stats = (
            obs.groupby("curve_id", as_index=False)
            .agg(
                n_points=("obs_index", "size"),
                time_min=("time_day", "min"),
                time_max=("time_day", "max"),
                release_min=("release_frac", "min"),
                release_max=("release_frac", "max"),
            )
        )
        curve = curve.merge(curve_stats, on="curve_id", how="left")
    entity = pd.DataFrame(
        [
            {
                "entity_name": "ibuprofen",
                "entity_type": "drug",
                "source": "oral_minitablet",
            }
        ]
    )
    return obs, curve, entity


def extract_cc_average_dissolution(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = root / "data/raw/oral/tablet_disintegration/CC Dissolution.xlsx"
    if not path.exists():
        empty = pd.DataFrame()
        return empty, empty, empty
    df = pd.read_excel(path, sheet_name="Average", header=None)
    rows: list[dict[str, object]] = []
    curve_meta: list[dict[str, object]] = []
    cc_values: list[tuple[int, float]] = []
    for col in range(1, df.shape[1]):
        cc = as_float(df.iat[1, col])
        ibu = as_float(df.iat[2, col])
        if cc is not None and ibu is not None:
            cc_values.append((col, cc))
    # Each block is five IBU loads under one CC concentration.
    curve_index = 0
    for col, cc_pct in cc_values:
        ibu_pct = as_float(df.iat[2, col])
        if ibu_pct is None:
            continue
        values = []
        for rr in range(3, len(df)):
            t_min = as_float(df.iat[rr, 0])
            if t_min is None:
                if values:
                    break
                continue
            raw = as_float(df.iat[rr, col])
            if t_min is None or raw is None:
                continue
            values.append((t_min, raw, release_value_to_fraction(raw, "fraction")))
        if len(values) < 5:
            continue
        curve_index += 1
        curve_id = f"ORAL_CC_{curve_index:04d}_CC{cc_pct:g}_IBU{ibu_pct:g}"
        medium = f"{cc_pct:g}% CC; IBU load {ibu_pct:g}"
        for obs_index, (t_min, raw, frac) in enumerate(values, start=1):
            rows.append(
                add_profile_provenance(
                    {
                        "source_id": "oral_cc_dissolution",
                        "dataset_id": "tablet_disintegration_mendeley_4f5zdgzs4z",
                        "curve_id": curve_id,
                        "study_id": curve_index,
                        "paper_id": "tablet_disintegration_mendeley_4f5zdgzs4z",
                        "system_family": "oral_dissolution",
                        "dosage_form": "tablet",
                        "route": "oral",
                        "geometry": "tablet",
                        "drug_name": "ibuprofen",
                        "drug_smiles": pd.NA,
                        "polymer_name": "CC",
                        "polymer_family": "cellulose_based_excipient",
                        "time_value_raw": t_min,
                        "time_unit_raw": "minute",
                        "time_day": t_min / 1440.0,
                        "release_value_raw": raw,
                        "release_frac": frac,
                        "is_cumulative": True,
                        "digitized_flag": False,
                        "medium_text": medium,
                        "pH": pd.NA,
                        "temperature_c": pd.NA,
                        "surfactant_type": "CC",
                        "surfactant_pct": cc_pct,
                        "apparatus": pd.NA,
                        "rpm": pd.NA,
                        "volume_ml": pd.NA,
                        "approval_application_number": pd.NA,
                        "spl_set_id": pd.NA,
                        "marketed_flag": False,
                        "obs_index": obs_index,
                        "source_file": path.name,
                        "source_sheet": "Average",
                        "ibu_load_pct": ibu_pct,
                        "cc_pct": cc_pct,
                    },
                    release_unit="fraction",
                    empirical=True,
                    modelled=False,
                    profile_kind="empirical_release_profile",
                )
            )
        curve_meta.append(
            {
                "curve_id": curve_id,
                "source_id": "oral_cc_dissolution",
                "dataset_id": "tablet_disintegration_mendeley_4f5zdgzs4z",
                "study_id": curve_index,
                "paper_id": "tablet_disintegration_mendeley_4f5zdgzs4z",
                "system_family": "oral_dissolution",
                "dosage_form": "tablet",
                "route": "oral",
                "geometry": "tablet",
                "drug_name": "ibuprofen",
                "drug_smiles": pd.NA,
                "polymer_name": "CC",
                "polymer_family": "cellulose_based_excipient",
                "formulation_index": pd.NA,
                "surfactant_pct": cc_pct,
                "ibu_load_pct": ibu_pct,
                "medium_text": medium,
                **_curve_profile_fields(True, False, "empirical_release_profile", "fraction"),
            }
        )

    obs = pd.DataFrame(rows)
    curve = pd.DataFrame(curve_meta)
    if not obs.empty:
        curve_stats = (
            obs.groupby("curve_id", as_index=False)
            .agg(
                n_points=("obs_index", "size"),
                time_min=("time_day", "min"),
                time_max=("time_day", "max"),
                release_min=("release_frac", "min"),
                release_max=("release_frac", "max"),
            )
        )
        curve = curve.merge(curve_stats, on="curve_id", how="left")
    entity = pd.DataFrame(
        [
            {
                "entity_name": "ibuprofen",
                "entity_type": "drug",
                "source": "oral_cc_dissolution",
            },
            {
                "entity_name": "CC",
                "entity_type": "excipient",
                "source": "oral_cc_dissolution",
            },
        ]
    )
    return obs, curve, entity


def _direct_compression_drug_from_sheet(sheet_name: str) -> str:
    text = sheet_name.lower()
    if "indomethacin" in text:
        return "indomethacin"
    if "ibuprofen" in text:
        return "ibuprofen"
    return re.sub(r"_modelledprofiles$", "", sheet_name, flags=re.IGNORECASE).lower()


def _direct_compression_smiles(drug: str) -> str | pd.NA:
    mapping = {
        "ibuprofen": "CC(C)Cc1ccc(cc1)[C@@H](C)C(=O)O",
        "indomethacin": "COc1ccc2c(c1)c(c(n2C(=O)Cc3ccc(cc3)Cl)C)CC(=O)O",
    }
    return mapping.get(drug.lower(), pd.NA)


def _parse_direct_compression_parameters(path: Path) -> dict[tuple[str, int, str], dict[str, object]]:
    if not path.exists():
        return {}
    df = pd.read_excel(path, sheet_name="Fitting parameters", header=None)
    params: dict[tuple[str, int, str], dict[str, object]] = {}
    current_drug: str | None = None
    current_loading: int | None = None
    b_counter = 0
    for _, row in df.iterrows():
        label = clean_label(row.iloc[0])
        if label and label.upper() in {"IBUPROFEN", "INDOMETHACIN"}:
            current_drug = label.lower()
            current_loading = None
            b_counter = 0
            continue
        if label and "% wt." in label.lower():
            m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*wt", label, flags=re.IGNORECASE)
            current_loading = int(float(m.group(1))) if m else None
            b_counter = 0
        porosity_mean = as_float(row.iloc[1])
        if current_drug is None or current_loading is None or porosity_mean is None:
            continue
        b_counter += 1
        batch = f"B{b_counter}"
        params[(current_drug, current_loading, batch)] = {
            "direct_compression_porosity_pct_mean": porosity_mean,
            "direct_compression_porosity_pct_sd": as_float(row.iloc[2]),
            "direct_compression_beta0_mean": as_float(row.iloc[3]),
            "direct_compression_beta0_sd": as_float(row.iloc[4]),
            "direct_compression_betat0_mean": as_float(row.iloc[5]),
            "direct_compression_betat0_sd": as_float(row.iloc[6]),
        }
    return params


def extract_direct_compression_dissolution(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    path = root / "data/raw/oral/direct_compression/FlexibleDissolutionModelling_Dataset.xlsx"
    if not path.exists():
        empty = pd.DataFrame()
        return empty, empty, empty
    param_lookup = _parse_direct_compression_parameters(path)
    rows: list[dict[str, object]] = []
    curve_meta: list[dict[str, object]] = []
    for sheet_name in ["Indomethacin_modelledprofiles", "Ibuprofen_modelledprofiles"]:
        df = pd.read_excel(path, sheet_name=sheet_name, header=None)
        drug = _direct_compression_drug_from_sheet(sheet_name)
        smiles = _direct_compression_smiles(drug)
        headers = df.iloc[1].tolist()
        group_headers = df.iloc[0].tolist()
        current_loading: int | None = None
        for col in range(1, df.shape[1]):
            group_label = clean_label(group_headers[col])
            if group_label and "% wt." in group_label.lower():
                m = re.search(r"(\d+(?:\.\d+)?)\s*%\s*wt", group_label, flags=re.IGNORECASE)
                current_loading = int(float(m.group(1))) if m else current_loading
            batch = clean_label(headers[col])
            if current_loading is None or not batch or not re.fullmatch(r"B\d+", batch):
                continue
            values = []
            for rr in range(2, len(df)):
                t_min = as_float(df.iat[rr, 0])
                raw = as_float(df.iat[rr, col])
                if t_min is None or raw is None:
                    continue
                frac = release_value_to_fraction(raw, "percent")
                if frac is None:
                    continue
                values.append((t_min, raw, frac))
            if len(values) < 5:
                continue
            curve_id = f"ORAL_DC_{drug.upper()}_{current_loading:02d}WT_{batch}"
            medium = f"direct-compression modelled profile; {current_loading}% wt. {drug}; batch {batch}"
            params = param_lookup.get((drug, current_loading, batch), {})
            for obs_index, (t_min, raw, frac) in enumerate(values, start=1):
                rows.append(
                    add_profile_provenance(
                        {
                            "source_id": "oral_direct_compression",
                            "dataset_id": "direct_compression_strathclyde_flexible_dissolution",
                            "curve_id": curve_id,
                            "study_id": f"{drug}_{current_loading}wt_{batch}",
                            "paper_id": "Strathclyde_FlexibleDissolutionModelling",
                            "system_family": "oral_dissolution",
                            "dosage_form": "direct_compression_tablet",
                            "route": "oral",
                            "geometry": "tablet",
                            "drug_name": drug,
                            "drug_smiles": smiles,
                            "polymer_name": pd.NA,
                            "polymer_family": pd.NA,
                            "time_value_raw": t_min,
                            "time_unit_raw": "minute",
                            "time_day": t_min / 1440.0,
                            "release_value_raw": raw,
                            "release_frac": frac,
                            "is_cumulative": True,
                            "digitized_flag": False,
                            "medium_text": medium,
                            "pH": pd.NA,
                            "temperature_c": pd.NA,
                            "surfactant_type": pd.NA,
                            "surfactant_pct": pd.NA,
                            "apparatus": pd.NA,
                            "rpm": pd.NA,
                            "volume_ml": pd.NA,
                            "approval_application_number": pd.NA,
                            "spl_set_id": pd.NA,
                            "marketed_flag": False,
                            "obs_index": obs_index,
                            "source_file": path.name,
                            "source_sheet": sheet_name,
                            "direct_compression_drug_loading_pct": current_loading,
                            "direct_compression_batch": batch,
                            **params,
                        },
                        release_unit="percent",
                        empirical=False,
                        modelled=True,
                        profile_kind="modelled_release_profile",
                    )
                )
            curve_meta.append(
                {
                    "curve_id": curve_id,
                    "source_id": "oral_direct_compression",
                    "dataset_id": "direct_compression_strathclyde_flexible_dissolution",
                    "study_id": f"{drug}_{current_loading}wt_{batch}",
                    "paper_id": "Strathclyde_FlexibleDissolutionModelling",
                    "system_family": "oral_dissolution",
                    "dosage_form": "direct_compression_tablet",
                    "route": "oral",
                    "geometry": "tablet",
                    "drug_name": drug,
                    "drug_smiles": smiles,
                    "polymer_name": pd.NA,
                    "polymer_family": pd.NA,
                    "formulation_index": pd.NA,
                    "direct_compression_drug_loading_pct": current_loading,
                    "direct_compression_batch": batch,
                    "medium_text": medium,
                    **_curve_profile_fields(False, True, "modelled_release_profile", "percent"),
                    **params,
                }
            )
    obs = pd.DataFrame(rows)
    curve = pd.DataFrame(curve_meta)
    if not obs.empty:
        curve_stats = (
            obs.groupby("curve_id", as_index=False)
            .agg(
                n_points=("obs_index", "size"),
                time_min=("time_day", "min"),
                time_max=("time_day", "max"),
                release_min=("release_frac", "min"),
                release_max=("release_frac", "max"),
            )
        )
        curve = curve.merge(curve_stats, on="curve_id", how="left")
    entity = pd.DataFrame(
        [
            {
                "entity_name": "ibuprofen",
                "entity_type": "drug",
                "source": "oral_direct_compression",
            },
            {
                "entity_name": "indomethacin",
                "entity_type": "drug",
                "source": "oral_direct_compression",
            },
        ]
    )
    return obs, curve, entity


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    args = parser.parse_args()

    root = args.root.resolve()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    plga_obs, plga_curve, plga_entity = load_plga(root)
    lai_obs, lai_curve, lai_aux17, lai_entity = load_lai(root)
    mini_obs, mini_curve, mini_entity = extract_minitablet_dissolution(root)
    cc_obs, cc_curve, cc_entity = extract_cc_average_dissolution(root)
    dc_obs, dc_curve, dc_entity = extract_direct_compression_dissolution(root)

    release_obs = pd.concat([plga_obs, lai_obs, mini_obs, cc_obs, dc_obs], ignore_index=True, sort=False)
    curve_table = pd.concat([plga_curve, lai_curve, mini_curve, cc_curve, dc_curve], ignore_index=True, sort=False)
    entity_table = pd.concat([plga_entity, lai_entity, mini_entity, cc_entity, dc_entity], ignore_index=True, sort=False)
    context_table = lai_aux17.copy()
    context_table["source"] = "lai_17_aux"

    # Keep the canonical columns first while preserving source-specific columns as provenance.
    release_obs = release_obs[[c for c in OBS_BASE_COLS if c in release_obs.columns] + [c for c in release_obs.columns if c not in OBS_BASE_COLS]]
    release_obs = release_obs.sort_values(["source_id", "curve_id", "time_day", "obs_index"]).reset_index(drop=True)
    curve_table = curve_table.sort_values(["source_id", "curve_id"]).reset_index(drop=True)
    entity_table = entity_table.drop_duplicates().reset_index(drop=True)
    string_cols = [
        "source_id",
        "dataset_id",
        "curve_id",
        "study_id",
        "paper_id",
        "system_family",
        "dosage_form",
        "route",
        "geometry",
        "drug_name",
        "drug_smiles",
        "polymer_name",
        "polymer_family",
        "time_unit_raw",
        "medium_text",
        "surfactant_type",
        "apparatus",
        "approval_application_number",
        "spl_set_id",
        "source_file",
        "source_sheet",
        "source_block_label",
        "direct_compression_batch",
    ]
    release_obs = coerce_string_columns(release_obs, string_cols)
    curve_table = coerce_string_columns(curve_table, string_cols)
    entity_table = coerce_string_columns(entity_table, ["entity_name", "entity_type", "source"])

    release_obs.to_parquet(out / "release_obs.parquet", index=False)
    curve_table.to_parquet(out / "curve_table.parquet", index=False)
    entity_table.to_parquet(out / "entity_table.parquet", index=False)
    context_table.to_parquet(out / "context_table.parquet", index=False)

    summary = (
        release_obs.groupby("source_id", as_index=False)
        .agg(curves=("curve_id", "nunique"), observations=("curve_id", "size"), time_min=("time_day", "min"), time_max=("time_day", "max"), release_min=("release_frac", "min"), release_max=("release_frac", "max"))
    )
    summary.to_csv(args.results_dir / "release_corpus_summary.csv", index=False)

    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
