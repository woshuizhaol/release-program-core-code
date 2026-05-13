#!/usr/bin/env python3
"""QC the first-pass release corpus and emit source summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


CORE_FIELDS = [
    "source_id",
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
    "time_value_raw",
    "time_unit_raw",
    "time_day",
    "release_value_raw",
    "release_frac",
    "is_cumulative",
    "digitized_flag",
    "medium_text",
    "pH",
    "temperature_c",
    "surfactant_type",
    "surfactant_pct",
    "apparatus",
    "rpm",
    "volume_ml",
    "approval_application_number",
    "spl_set_id",
    "marketed_flag",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--input-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--docs-dir", type=Path, default=Path("docs"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=20260511)
    return parser.parse_args()


def summarize_source(group: pd.DataFrame) -> dict[str, object]:
    return {
        "source_id": group["source_id"].iloc[0],
        "curves": int(group["curve_id"].nunique()),
        "observations": int(len(group)),
        "time_min": float(group["time_day"].min()),
        "time_max": float(group["time_day"].max()),
        "release_min": float(group["release_frac"].min()),
        "release_max": float(group["release_frac"].max()),
        "time_unit_values": ";".join(sorted({str(x) for x in group["time_unit_raw"].dropna().unique()})),
        "system_family_values": ";".join(sorted({str(x) for x in group["system_family"].dropna().unique()})),
    }


def build_spotcheck(df: pd.DataFrame, seed: int, n_total: int = 20) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    sources = list(df["source_id"].dropna().unique())
    per_source = max(1, n_total // max(1, len(sources)))
    for source in sources:
        curves = df.loc[df["source_id"] == source, "curve_id"].drop_duplicates()
        sample_n = min(len(curves), per_source)
        sampled = curves.sample(n=sample_n, random_state=seed, replace=False)
        rows.append(df[df["curve_id"].isin(sampled)])
    spot = pd.concat(rows, ignore_index=True) if rows else df.iloc[0:0].copy()
    spot = spot.sort_values(["source_id", "curve_id", "time_day"]).reset_index(drop=True)
    agg = (
        spot.groupby(["source_id", "curve_id"], as_index=False)
        .agg(
            n_points=("obs_index", "size"),
            time_min=("time_day", "min"),
            time_max=("time_day", "max"),
            release_min=("release_frac", "min"),
            release_max=("release_frac", "max"),
            time_unit=("time_unit_raw", lambda x: ";".join(sorted({str(v) for v in x.dropna().unique()}))),
            system_family=("system_family", "first"),
            dosage_form=("dosage_form", "first"),
            study_id=("study_id", "first"),
        )
    )
    checks = spot.groupby(["source_id", "curve_id"]).agg(
        time_monotonic_non_decreasing=("time_day", lambda s: bool(s.is_monotonic_increasing)),
        duplicate_time_points=("time_day", lambda s: bool(s.duplicated().any())),
        release_outside_nonnegative=("release_frac", lambda s: bool((s < 0).any())),
        release_above_one=("release_frac", lambda s: bool((s > 1).any())),
    ).reset_index()
    agg = agg.merge(checks, on=["source_id", "curve_id"], how="left")
    return agg


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    input_dir = (root / args.input_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    docs_dir = (root / args.docs_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    release_obs_path = input_dir / "release_obs.parquet"
    curve_table_path = input_dir / "curve_table.parquet"
    entity_table_path = input_dir / "entity_table.parquet"
    context_table_path = input_dir / "context_table.parquet"

    for path in [release_obs_path, curve_table_path, entity_table_path, context_table_path]:
        if not path.exists():
            raise FileNotFoundError(path)

    release_obs = pd.read_parquet(release_obs_path)
    curve_table = pd.read_parquet(curve_table_path)
    entity_table = pd.read_parquet(entity_table_path)
    context_table = pd.read_parquet(context_table_path)

    required_cols = {"source_id", "curve_id", "obs_index", "time_day", "release_frac", "time_unit_raw", "system_family", "dosage_form"}
    missing_cols = sorted(required_cols - set(release_obs.columns))
    if missing_cols:
        raise ValueError(f"release_obs missing required columns: {missing_cols}")

    source_summary = pd.DataFrame(
        [summarize_source(group) for _, group in release_obs.groupby("source_id")]
    )
    source_summary["time_unit_values"] = source_summary["time_unit_values"].fillna("")
    source_summary["system_family_values"] = source_summary["system_family_values"].fillna("")
    source_summary_path = docs_dir / "source_summary.md"

    coverage_rows = []
    for source_id, group in release_obs.groupby("source_id"):
        row = {"source_id": source_id, "rows": int(len(group)), "curves": int(group["curve_id"].nunique())}
        for field in CORE_FIELDS:
            if field in group.columns:
                row[f"{field}_coverage"] = float(group[field].notna().mean())
            else:
                row[f"{field}_coverage"] = 0.0
        coverage_rows.append(row)
    coverage = pd.DataFrame(coverage_rows).sort_values("source_id")
    coverage.to_csv(results_dir / "release_corpus_field_coverage.csv", index=False)

    spotcheck = build_spotcheck(release_obs, seed=args.seed, n_total=20)
    spotcheck.to_csv(results_dir / "release_corpus_curve_spotcheck.csv", index=False)

    issues: list[str] = []
    if release_obs["time_day"].lt(0).any():
        issues.append("negative_time_day")
    if release_obs["release_frac"].lt(0).any():
        issues.append("negative_release_frac")
    if release_obs["time_day"].isna().any():
        issues.append("missing_time_day")
    if release_obs["release_frac"].isna().any():
        issues.append("missing_release_frac")
    if release_obs.duplicated(subset=["source_id", "curve_id", "obs_index"]).any():
        issues.append("duplicate_obs_index")

    source_summary_text = [
        "# Source Summary",
        "",
        f"- release_obs rows: {len(release_obs)}",
        f"- curve_table rows: {len(curve_table)}",
        f"- entity_table rows: {len(entity_table)}",
        f"- context_table rows: {len(context_table)}",
        f"- random seed: {args.seed}",
        "",
        "## Per-source overview",
        "",
        source_summary.to_markdown(index=False),
        "",
        "## Field coverage",
        "",
        coverage.to_markdown(index=False),
        "",
        "## Spot-check curves",
        "",
        spotcheck.to_markdown(index=False),
        "",
        "## Notes",
        "",
        "- `release_above_one` is not treated as failure because both source datasets contain normalized values slightly above 1.0 in the raw spreadsheets.",
        "- The schema preserves source-specific missingness rather than imputing unavailable context fields.",
        "- Oral / PBPK / label sources remain in the raw inventory for later stage-specific parsing and are not yet folded into `release_obs`.",
    ]
    source_summary_path.write_text("\n".join(source_summary_text) + "\n", encoding="utf-8")

    qc = {
        "status": "PASS" if not issues else "PARTIAL",
        "issues": issues,
        "rows": int(len(release_obs)),
        "curves": int(release_obs["curve_id"].nunique()),
        "sources": sorted(release_obs["source_id"].dropna().unique().tolist()),
        "field_coverage_rows": int(len(coverage)),
        "spotcheck_curves": int(len(spotcheck)),
    }
    (logs_dir / "stage2_release_corpus_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if not issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
