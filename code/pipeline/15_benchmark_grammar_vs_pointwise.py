#!/usr/bin/env python3
"""Stage 6 benchmark protocols for release programs.

This script deliberately separates three information regimes:
1. oracle_skeleton_mass_reconstruction: test phase boundaries and phase masses are
   supplied from the full test curve. This is the legacy transductive protocol.
2. boundary_only_oracle: test phase boundaries are supplied, but phase mass and
   primitive sequence are predicted from training data/descriptor priors.
3. true_inductive_prediction: no test segmentation is supplied; phase count,
   durations, masses and primitive sequence are generated from training priors and
   descriptors only, then evaluated on the held-out curve time grid.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from release_program_utils import primitive_shape


RNG_SEED = 20260511
PRIMITIVES = ["burst", "lag/hold", "diffusion-like", "near-zero-order", "accelerating/erosion-like", "tail/plateau"]
ID_OR_OUTCOME_COLS = {
    "study_id",
    "formulation_index",
    "experimental_index",
    "n_points",
    "time_min",
    "time_max",
    "release_min",
    "release_max",
    "label_match_flag",
    "observed_phase_count",
    "observed_phase_count_clipped",
    "empirical_profile_flag",
    "modelled_profile_flag",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--test_size", type=float, default=0.2)
    return parser.parse_args()


def normalize_u(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size <= 1:
        return np.zeros_like(values, dtype=float)
    span = float(max(np.nanmax(values) - np.nanmin(values), 1e-8))
    return (values - float(np.nanmin(values))) / span


def curve_group_key(df: pd.DataFrame, kind: str) -> pd.Series:
    if kind == "drug":
        key = df["drug_key"].fillna(df["dp_group"]).fillna(df["curve_id"])
        return key.astype(str)
    if kind == "polymer":
        la_ga_bin = pd.cut(df["la_ga"].fillna(-1), bins=[-1.1, 0.25, 0.75, 1.5, 100.0], labels=["low", "mid", "high", "other"])
        key = df["polymer_family"].fillna("LA_GA_" + la_ga_bin.astype(str))
        return key.astype(str)
    return df["curve_id"].astype(str)


def build_split_folds(curve_meta: pd.DataFrame, kind: str, test_size: float, seed: int) -> list[dict[str, object]]:
    if kind == "source":
        folds = []
        for idx, source in enumerate(sorted(curve_meta["source_id"].dropna().unique())):
            test_ids = curve_meta.loc[curve_meta["source_id"] == source, "curve_id"].tolist()
            train_ids = curve_meta.loc[curve_meta["source_id"] != source, "curve_id"].tolist()
            if train_ids and test_ids:
                folds.append({"split_name": "source_grouped", "fold_id": idx + 1, "train": train_ids, "test": test_ids, "note": f"held_out_source={source}"})
        return folds

    group_col = {
        "curve": "curve_id",
        "paper": "paper_id",
        "drug": "drug_group",
        "polymer": "polymer_group",
    }[kind]
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    groups = curve_meta[group_col].astype(str)
    train_idx, test_idx = next(gss.split(curve_meta, groups=groups))
    return [
        {
            "split_name": f"{kind}_grouped" if kind != "curve" else "curve_random",
            "fold_id": 1,
            "train": curve_meta.iloc[train_idx]["curve_id"].tolist(),
            "test": curve_meta.iloc[test_idx]["curve_id"].tolist(),
            "note": group_col,
        }
    ]


def descriptor_features(descriptor: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    numeric_cols = [c for c in descriptor.select_dtypes(include=[np.number, "bool"]).columns if c not in ID_OR_OUTCOME_COLS]
    frame = descriptor[["curve_id"] + numeric_cols].copy()
    return frame.rename(columns={c: f"desc__{c}" for c in numeric_cols}).drop_duplicates("curve_id"), [f"desc__{c}" for c in numeric_cols]


def fit_rf_regressor(X: pd.DataFrame, y: pd.Series | np.ndarray, seed: int, n_estimators: int = 180) -> Pipeline:
    X = X.copy().dropna(axis=1, how="all")
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("rf", RandomForestRegressor(n_estimators=n_estimators, random_state=seed, n_jobs=1, min_samples_leaf=2, max_features=0.7)),
        ]
    )
    model.fit(X, y)
    model._stage6_feature_cols = list(X.columns)  # type: ignore[attr-defined]
    return model


def predict_with_model(model: Pipeline, X: pd.DataFrame) -> np.ndarray:
    cols = list(getattr(model, "_stage6_feature_cols", X.columns))
    return model.predict(X.reindex(columns=cols, fill_value=np.nan))


def add_phase_context(X: pd.DataFrame, phase_index: int, n_phases: int | None = None) -> pd.DataFrame:
    X = X.copy()
    phase_index = int(max(1, phase_index))
    n_phases = int(max(1, n_phases if n_phases is not None else phase_index))
    X["phase_index_prior"] = float(phase_index)
    X["phase_position_prior"] = float((phase_index - 0.5) / max(n_phases, 1))
    X["n_phases_prior"] = float(n_phases)
    return X


def fit_primitive_library(train_phase_params: pd.DataFrame) -> dict[str, dict[str, float]]:
    library: dict[str, dict[str, float]] = {}
    for primitive, group in train_phase_params.groupby("primitive"):
        params = []
        for raw in group["params_json"].fillna("{}"):
            try:
                params.append(json.loads(raw))
            except Exception:
                continue
        if params:
            param_df = pd.DataFrame(params)
            library[str(primitive)] = {k: float(v) for k, v in param_df.median(numeric_only=True).to_dict().items()}
        else:
            library[str(primitive)] = {}
    return library


def primitive_name(label: str) -> str:
    return label if label in PRIMITIVES else "diffusion-like"


def shape_for_phase(fam: str, u: np.ndarray, params: dict[str, float]) -> np.ndarray:
    return primitive_shape(primitive_name(fam), np.asarray(u, dtype=float), params or {})


def fit_phase_priors(train_phase_params: pd.DataFrame, train_descriptor: pd.DataFrame, seed: int) -> dict[str, Any]:
    phase = train_phase_params.copy()
    phase["curve_id"] = phase["curve_id"].astype(str)
    desc = train_descriptor.copy()
    desc["curve_id"] = desc["curve_id"].astype(str)
    merged = phase.merge(desc, on="curve_id", how="left")
    base_feature_cols = [c for c in desc.columns if c != "curve_id"]
    merged["phase_index_prior"] = merged["phase_index"].astype(float)
    merged["phase_position_prior"] = (merged["phase_index"].astype(float) - 0.5) / merged["n_phases"].astype(float).clip(lower=1.0)
    merged["n_phases_prior"] = merged["n_phases"].astype(float)
    phase_feature_cols = base_feature_cols + ["phase_index_prior", "phase_position_prior", "n_phases_prior"]
    if merged.empty:
        raise ValueError("No training phase rows available for Stage 6 priors")

    counts = phase.groupby("curve_id")["phase_index"].max().rename("observed_n_phases")
    count_train = desc.merge(counts, left_on="curve_id", right_index=True, how="inner")
    count_model = fit_rf_regressor(count_train[base_feature_cols], count_train["observed_n_phases"].astype(float), seed, n_estimators=80)

    duration_target = merged["phase_duration_day"].astype(float).clip(lower=1e-8)
    mass_target = merged["mass"].astype(float).clip(lower=0.0)
    duration_model = fit_rf_regressor(merged[phase_feature_cols], np.log1p(duration_target), seed + 1, n_estimators=80)
    mass_model = fit_rf_regressor(merged[phase_feature_cols], mass_target, seed + 2, n_estimators=80)

    primitive_codes = {name: idx for idx, name in enumerate(PRIMITIVES)}
    primitive_target = merged["primitive"].map(lambda x: primitive_codes.get(primitive_name(str(x)), 2)).astype(float)
    primitive_model = fit_rf_regressor(merged[phase_feature_cols], primitive_target, seed + 3, n_estimators=80)

    phase_position_stats = (
        phase.assign(phase_position_frac=lambda x: (x["phase_index"].astype(float) - 0.5) / x["n_phases"].astype(float).clip(lower=1.0))
        .groupby("phase_index")
        .agg(
            primitive_mode=("primitive", lambda s: primitive_name(str(s.mode().iloc[0])) if not s.mode().empty else "diffusion-like"),
            mass_median=("mass", "median"),
            duration_median=("phase_duration_day", "median"),
        )
    )
    global_stats = {
        "primitive_mode": primitive_name(str(phase["primitive"].mode().iloc[0])) if not phase["primitive"].mode().empty else "diffusion-like",
        "mass_median": float(phase["mass"].median()),
        "duration_median": float(phase["phase_duration_day"].median()),
        "final_release_median": float(phase.groupby("curve_id")["release_end"].max().median()) if "release_end" in phase else 1.0,
    }
    return {
        "feature_cols": base_feature_cols,
        "phase_feature_cols": phase_feature_cols,
        "count_model": count_model,
        "duration_model": duration_model,
        "mass_model": mass_model,
        "primitive_model": primitive_model,
        "primitive_codes": primitive_codes,
        "code_to_primitive": {v: k for k, v in primitive_codes.items()},
        "position_stats": phase_position_stats,
        "global_stats": global_stats,
    }


def descriptor_row(desc_by_curve: pd.DataFrame, curve_id: str, feature_cols: list[str]) -> pd.DataFrame:
    row = desc_by_curve.loc[desc_by_curve["curve_id"].astype(str).eq(str(curve_id)), feature_cols]
    if row.empty:
        return pd.DataFrame([{c: np.nan for c in feature_cols}])
    return row.iloc[[0]].copy()


def predict_phase_count(priors: dict[str, Any], X: pd.DataFrame) -> int:
    pred = float(predict_with_model(priors["count_model"], X)[0])
    return int(np.clip(np.rint(pred), 1, 6))


def predict_primitive(priors: dict[str, Any], X: pd.DataFrame, phase_index: int, n_phases: int | None = None) -> str:
    Xp = add_phase_context(X, phase_index, n_phases)
    raw = int(np.clip(np.rint(float(predict_with_model(priors["primitive_model"], Xp)[0])), 0, len(PRIMITIVES) - 1))
    fam = priors["code_to_primitive"].get(raw, "diffusion-like")
    if phase_index in priors["position_stats"].index and not fam:
        fam = str(priors["position_stats"].loc[phase_index, "primitive_mode"])
    return primitive_name(fam)


def phase_params_for_family(library: dict[str, dict[str, float]], primitive: str) -> dict[str, float]:
    if primitive in library:
        return library[primitive]
    if "diffusion-like" in library:
        return library["diffusion-like"]
    return {}


def predict_oracle_skeleton_mass(curve_obs: pd.DataFrame, curve_phases: pd.DataFrame, library: dict[str, dict[str, float]]) -> np.ndarray:
    y_hat = np.zeros(len(curve_obs), dtype=float)
    obs_index = curve_obs["obs_index"].to_numpy(dtype=int)
    for phase in curve_phases.sort_values("phase_index").itertuples(index=False):
        mask = (obs_index >= int(phase.phase_start_obs)) & (obs_index <= int(phase.phase_end_obs))
        seg = curve_obs.loc[mask].copy()
        if seg.empty:
            continue
        y0 = float(phase.release_start)
        mass = float(max(phase.release_end - phase.release_start, 0.0))
        u = normalize_u(seg["tau"].to_numpy(dtype=float))
        fam = primitive_name(str(phase.tentative_phase_label))
        shape = shape_for_phase(fam, u, library.get(fam, {}))
        y_hat[mask] = y0 + mass * shape
    return y_hat


def predict_boundary_only(
    curve_id: str,
    curve_obs: pd.DataFrame,
    curve_phases: pd.DataFrame,
    library: dict[str, dict[str, float]],
    priors: dict[str, Any],
    desc_by_curve: pd.DataFrame,
) -> np.ndarray:
    y_hat = np.zeros(len(curve_obs), dtype=float)
    obs_index = curve_obs["obs_index"].to_numpy(dtype=int)
    feature_cols = priors["feature_cols"]
    X = descriptor_row(desc_by_curve, curve_id, feature_cols)
    running = 0.0
    raw_masses = []
    phase_items = []
    for phase in curve_phases.sort_values("phase_index").itertuples(index=False):
        n_phases = int(getattr(phase, "n_phases", len(curve_phases)))
        Xp = add_phase_context(X, int(phase.phase_index), n_phases)
        primitive = predict_primitive(priors, X, int(phase.phase_index), n_phases)
        mass = float(max(predict_with_model(priors["mass_model"], Xp)[0], 0.0))
        if not np.isfinite(mass) or mass <= 1e-8:
            mass = float(priors["global_stats"].get("mass_median", 0.05))
        raw_masses.append(mass)
        phase_items.append((phase, primitive))
    total_mass = float(sum(raw_masses))
    target_final = float(np.clip(priors["global_stats"].get("final_release_median", 1.0), 0.05, 1.05))
    scale = target_final / total_mass if total_mass > 1e-8 else 1.0
    for (phase, primitive), raw_mass in zip(phase_items, raw_masses):
        mask = (obs_index >= int(phase.phase_start_obs)) & (obs_index <= int(phase.phase_end_obs))
        seg = curve_obs.loc[mask].copy()
        if seg.empty:
            continue
        mass = float(max(raw_mass * scale, 0.0))
        u = normalize_u(seg["tau"].to_numpy(dtype=float))
        shape = shape_for_phase(primitive, u, phase_params_for_family(library, primitive))
        y_hat[mask] = running + mass * shape
        running += mass
    return np.maximum.accumulate(np.clip(y_hat, 0.0, 1.2))


def predict_true_inductive(
    curve_id: str,
    curve_obs: pd.DataFrame,
    library: dict[str, dict[str, float]],
    priors: dict[str, Any],
    desc_by_curve: pd.DataFrame,
) -> np.ndarray:
    feature_cols = priors["feature_cols"]
    X = descriptor_row(desc_by_curve, curve_id, feature_cols)
    n_phases = predict_phase_count(priors, X)
    times = curve_obs["time_day"].to_numpy(dtype=float)
    if len(times) == 0:
        return np.array([], dtype=float)
    t0 = float(np.nanmin(times))
    t1 = float(np.nanmax(times))
    span = max(t1 - t0, 1e-8)
    durations = []
    masses = []
    primitives = []
    for phase_index in range(1, n_phases + 1):
        Xp = add_phase_context(X, phase_index, n_phases)
        dur = float(np.expm1(max(predict_with_model(priors["duration_model"], Xp)[0], -20.0)))
        if not np.isfinite(dur) or dur <= 0:
            dur = float(priors["global_stats"].get("duration_median", span / n_phases))
        mass = float(max(predict_with_model(priors["mass_model"], Xp)[0], 0.0))
        if not np.isfinite(mass) or mass <= 1e-8:
            mass = float(priors["global_stats"].get("mass_median", 0.05))
        durations.append(dur)
        masses.append(mass)
        primitives.append(predict_primitive(priors, X, phase_index, n_phases))
    duration_sum = float(sum(durations))
    if duration_sum <= 0:
        durations = [span / n_phases] * n_phases
        duration_sum = span
    durations = [float(d / duration_sum * span) for d in durations]
    mass_sum = float(sum(masses))
    target_final = float(np.clip(priors["global_stats"].get("final_release_median", 1.0), 0.05, 1.05))
    masses = [float(m / mass_sum * target_final) if mass_sum > 1e-8 else target_final / n_phases for m in masses]

    y_hat = np.zeros(len(curve_obs), dtype=float)
    running_y = 0.0
    start = t0
    for idx, (duration, mass, primitive) in enumerate(zip(durations, masses, primitives), start=1):
        end = t1 if idx == n_phases else min(t1, start + duration)
        if idx == n_phases:
            mask = (times >= start) & (times <= end)
        else:
            mask = (times >= start) & (times < end)
        if np.any(mask):
            u = (times[mask] - start) / max(end - start, 1e-8)
            shape = shape_for_phase(primitive, u, phase_params_for_family(library, primitive))
            y_hat[mask] = running_y + mass * shape
        running_y += mass
        start = end
    y_hat[times >= start] = running_y
    return np.maximum.accumulate(np.clip(y_hat, 0.0, 1.2))


def curve_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2)))


def curve_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def summarize_metrics(df: pd.DataFrame, method_col: str, rmse_col: str, pointwise_col: str) -> dict[str, float]:
    return {
        "median_rmse": float(df[rmse_col].median()) if not df.empty else np.nan,
        "median_mae": float(df[f"{method_col}_mae"].median()) if f"{method_col}_mae" in df else np.nan,
        "win_rate_vs_pointwise": float((df[rmse_col] < df[pointwise_col]).mean()) if not df.empty else np.nan,
    }


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    processed_dir = (root / args.processed_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    descriptor_all = pd.read_parquet(processed_dir / "descriptor_matrix.parquet").reset_index(drop=True)
    obs_qc_all = pd.read_parquet(processed_dir / "release_obs_qc.parquet")
    curve_qc = pd.read_parquet(processed_dir / "curve_qc.parquet")
    phase_proposals_all = pd.read_parquet(processed_dir / "phase_proposals.parquet")
    phase_params_all = pd.read_parquet(processed_dir / "phase_params.parquet")

    main_ids = set(curve_qc.loc[curve_qc["main_training_flag"].fillna(False).astype(bool), "curve_id"].astype(str))
    modelled_ids = set(curve_qc.loc[curve_qc.get("modelled_profile_flag", pd.Series(False, index=curve_qc.index)).fillna(False).astype(bool), "curve_id"].astype(str))
    descriptor = descriptor_all[descriptor_all["curve_id"].astype(str).isin(main_ids)].copy()
    obs_qc = obs_qc_all[obs_qc_all["curve_id"].astype(str).isin(main_ids)].copy()
    phase_proposals = phase_proposals_all[phase_proposals_all["curve_id"].astype(str).isin(main_ids)].copy()
    phase_params_full = phase_params_all[phase_params_all["curve_id"].astype(str).isin(main_ids)].copy()

    curve_meta = descriptor[["curve_id", "source_id", "paper_id", "drug_key", "dp_group", "polymer_family", "la_ga"]].copy()
    curve_meta["drug_group"] = curve_group_key(curve_meta, "drug")
    curve_meta["polymer_group"] = curve_group_key(curve_meta, "polymer")

    split_specs: list[dict[str, object]] = []
    split_specs.extend(build_split_folds(curve_meta, "curve", args.test_size, args.seed))
    split_specs.extend(build_split_folds(curve_meta, "paper", args.test_size, args.seed))
    split_specs.extend(build_split_folds(curve_meta, "source", args.test_size, args.seed))
    split_specs.extend(build_split_folds(curve_meta, "drug", args.test_size, args.seed))
    split_specs.extend(build_split_folds(curve_meta, "polymer", args.test_size, args.seed))
    oral_ids = curve_meta.loc[curve_meta["source_id"].isin(["oral_minitablet", "oral_cc_dissolution"]), "curve_id"].tolist()
    lai_ids = curve_meta.loc[curve_meta["source_id"].eq("lai_14"), "curve_id"].tolist()
    split_specs.append(
        {
            "split_name": "LAI_to_oral",
            "fold_id": 0,
            "train": lai_ids,
            "test": oral_ids,
            "note": "train_lai14_test_empirical_oral_public",
            "status": "ok" if oral_ids and lai_ids else "blocked",
        }
    )

    split_assignments = []
    benchmark_rows = []
    curve_metrics_rows = []
    protocol_rows = []

    obs_curve_lookup = {str(cid): g.sort_values(["tau", "obs_index"]).copy() for cid, g in obs_qc.groupby("curve_id")}
    phase_lookup = {str(cid): g.sort_values("phase_index").copy() for cid, g in phase_proposals.groupby("curve_id")}
    desc_by_curve, desc_feature_cols = descriptor_features(descriptor)

    for split in split_specs:
        split_name = str(split["split_name"])
        fold_id = int(split["fold_id"])
        if split.get("status") == "blocked":
            benchmark_rows.append(
                {
                    "split_name": split_name,
                    "fold_id": fold_id,
                    "status": "blocked",
                    "train_curves": 0,
                    "test_curves": 0,
                    "note": split["note"],
                }
            )
            continue

        train_ids = [str(x) for x in split["train"]]
        test_ids = [str(x) for x in split["test"]]
        train_phase_params = phase_params_full[phase_params_full["curve_id"].astype(str).isin(train_ids)].copy()
        train_descriptor = desc_by_curve[desc_by_curve["curve_id"].astype(str).isin(train_ids)].copy()
        test_descriptor = desc_by_curve[desc_by_curve["curve_id"].astype(str).isin(test_ids)].copy()
        if train_phase_params.empty or train_descriptor.empty or test_descriptor.empty:
            benchmark_rows.append(
                {
                    "split_name": split_name,
                    "fold_id": fold_id,
                    "status": "blocked",
                    "train_curves": len(train_ids),
                    "test_curves": len(test_ids),
                    "note": f"insufficient training/test data: {split['note']}",
                }
            )
            continue

        primitive_library = fit_primitive_library(train_phase_params)
        priors = fit_phase_priors(train_phase_params, train_descriptor, args.seed + fold_id)

        train_phase_counts = phase_proposals[phase_proposals["curve_id"].astype(str).isin(train_ids)].groupby("curve_id").size()
        test_phase_counts = phase_proposals[phase_proposals["curve_id"].astype(str).isin(test_ids)].groupby("curve_id").size()
        count_train = train_descriptor.merge(train_phase_counts.rename("observed_n_phases"), left_on="curve_id", right_index=True, how="inner")
        print(f"[stage6] {split_name}/{fold_id}: train={len(train_ids)} test={len(test_ids)}", flush=True)
        count_model = fit_rf_regressor(count_train[desc_feature_cols], count_train["observed_n_phases"].astype(float), args.seed + 11, n_estimators=80)
        count_pred = np.clip(np.rint(predict_with_model(count_model, test_descriptor[desc_feature_cols])), 1, 6).astype(int)
        descriptor_prior_rmse = float(np.sqrt(np.mean((test_phase_counts.reindex(test_descriptor["curve_id"]).astype(float).to_numpy() - count_pred) ** 2))) if len(test_descriptor) else np.nan

        train_obs = obs_qc[obs_qc["curve_id"].astype(str).isin(train_ids)].merge(desc_by_curve, on="curve_id", how="left")
        test_obs = obs_qc[obs_qc["curve_id"].astype(str).isin(test_ids)].merge(desc_by_curve, on="curve_id", how="left")
        pointwise_feature_cols = ["tau"] + desc_feature_cols + ["source_id"]
        train_X = pd.get_dummies(train_obs[pointwise_feature_cols], columns=["source_id"], dummy_na=True).dropna(axis=1, how="all")
        pointwise_model = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("rf", RandomForestRegressor(n_estimators=80, random_state=args.seed, n_jobs=1, min_samples_leaf=2, max_features=0.7)),
            ]
        )
        pointwise_model.fit(train_X, train_obs["release_frac_corrected"])

        split_curve_metrics = []
        for cid in test_ids:
            if cid not in obs_curve_lookup or cid not in phase_lookup:
                continue
            curve_obs = obs_curve_lookup[cid]
            phases = phase_lookup[cid]
            pointwise_points = test_obs[test_obs["curve_id"].astype(str).eq(cid)].sort_values(["tau", "obs_index"]).copy()
            pointwise_X = pd.get_dummies(pointwise_points[pointwise_feature_cols], columns=["source_id"], dummy_na=True)
            pointwise_X = pointwise_X.reindex(columns=train_X.columns, fill_value=0)
            pointwise_y = np.clip(pointwise_model.predict(pointwise_X), -0.05, 1.2)
            y_true = pointwise_points["release_frac_corrected"].to_numpy(dtype=float)

            oracle_y = predict_oracle_skeleton_mass(curve_obs, phases, primitive_library)
            boundary_y = predict_boundary_only(cid, curve_obs, phases, primitive_library, priors, desc_by_curve)
            inductive_y = predict_true_inductive(cid, curve_obs, primitive_library, priors, desc_by_curve)
            row = {
                "split_name": split_name,
                "fold_id": fold_id,
                "curve_id": cid,
                "oracle_skeleton_mass_rmse": curve_rmse(y_true, oracle_y),
                "boundary_only_oracle_rmse": curve_rmse(y_true, boundary_y),
                "true_inductive_rmse": curve_rmse(y_true, inductive_y),
                "pointwise_rmse": curve_rmse(y_true, pointwise_y),
                "oracle_skeleton_mass_mae": curve_mae(y_true, oracle_y),
                "boundary_only_oracle_mae": curve_mae(y_true, boundary_y),
                "true_inductive_mae": curve_mae(y_true, inductive_y),
                "pointwise_mae": curve_mae(y_true, pointwise_y),
                "oracle_skeleton_mass_better_flag": bool(curve_rmse(y_true, oracle_y) < curve_rmse(y_true, pointwise_y)),
                "boundary_only_oracle_better_flag": bool(curve_rmse(y_true, boundary_y) < curve_rmse(y_true, pointwise_y)),
                "true_inductive_better_flag": bool(curve_rmse(y_true, inductive_y) < curve_rmse(y_true, pointwise_y)),
                "n_points": int(len(y_true)),
            }
            split_curve_metrics.append(row)
            for protocol, col in [
                ("oracle_skeleton_mass_reconstruction", "oracle_skeleton_mass"),
                ("boundary_only_oracle", "boundary_only_oracle"),
                ("true_inductive_prediction", "true_inductive"),
                ("pointwise_random_forest", "pointwise"),
            ]:
                protocol_rows.append(
                    {
                        "split_name": split_name,
                        "fold_id": fold_id,
                        "curve_id": cid,
                        "method": protocol,
                        "rmse": row[f"{col}_rmse"],
                        "mae": row[f"{col}_mae"],
                        "n_points": int(len(y_true)),
                    }
                )
            split_assignments.append({"split_name": split_name, "fold_id": fold_id, "curve_id": cid, "role": "test"})
        for cid in train_ids:
            split_assignments.append({"split_name": split_name, "fold_id": fold_id, "curve_id": cid, "role": "train"})

        split_curve_df = pd.DataFrame(split_curve_metrics)
        if split_curve_df.empty:
            benchmark_rows.append({"split_name": split_name, "fold_id": fold_id, "status": "blocked", "train_curves": len(train_ids), "test_curves": len(test_ids), "note": "no evaluable test curves"})
            continue
        curve_metrics_rows.append(split_curve_df)
        benchmark_rows.append(
            {
                "split_name": split_name,
                "fold_id": fold_id,
                "status": "ok",
                "train_curves": int(len(train_ids)),
                "test_curves": int(split_curve_df["curve_id"].nunique()),
                "oracle_skeleton_mass_rmse_median": float(split_curve_df["oracle_skeleton_mass_rmse"].median()),
                "boundary_only_oracle_rmse_median": float(split_curve_df["boundary_only_oracle_rmse"].median()),
                "true_inductive_rmse_median": float(split_curve_df["true_inductive_rmse"].median()),
                "pointwise_rmse_median": float(split_curve_df["pointwise_rmse"].median()),
                "oracle_skeleton_mass_vs_pointwise_win_rate": float(split_curve_df["oracle_skeleton_mass_better_flag"].mean()),
                "boundary_only_oracle_vs_pointwise_win_rate": float(split_curve_df["boundary_only_oracle_better_flag"].mean()),
                "true_inductive_vs_pointwise_win_rate": float(split_curve_df["true_inductive_better_flag"].mean()),
                "descriptor_prior_rmse": descriptor_prior_rmse,
                "note": split["note"],
            }
        )

    split_assignment_df = pd.DataFrame(split_assignments)
    if not split_assignment_df.empty:
        split_assignment_df.to_parquet(processed_dir / "stage6_split_assignments.parquet", index=False)
    curve_metrics_df = pd.concat(curve_metrics_rows, ignore_index=True, sort=False) if curve_metrics_rows else pd.DataFrame()
    if not curve_metrics_df.empty:
        curve_metrics_df.to_parquet(processed_dir / "stage6_curve_metrics.parquet", index=False)
    protocol_curve_df = pd.DataFrame(protocol_rows)
    if not protocol_curve_df.empty:
        protocol_curve_df.to_parquet(processed_dir / "stage6_protocol_curve_metrics.parquet", index=False)
        protocol_curve_df.to_csv(results_dir / "stage6_protocol_curve_metrics.csv", index=False)

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(results_dir / "stage6_benchmark_summary.csv", index=False)
    if not curve_metrics_df.empty:
        curve_metrics_df.to_csv(results_dir / "stage6_curve_metrics.csv", index=False)

    ok = benchmark_df[benchmark_df["status"].eq("ok")].copy()
    qc = {
        "status": "PASS" if not ok.empty else "PARTIAL",
        "evaluation_note": "Stage 6 is separated into oracle skeleton+mass reconstruction, boundary-only oracle, and true inductive prediction to avoid interpreting test-derived phase skeletons as strict held-out prediction.",
        "main_empirical_curves": int(len(main_ids)),
        "modelled_profile_curves_excluded": int(len(modelled_ids)),
        "splits": int(len(benchmark_df)),
        "evaluated_splits": int(benchmark_df["status"].eq("ok").sum()),
        "blocked_splits": int(benchmark_df["status"].eq("blocked").sum()),
        "mean_oracle_skeleton_mass_rmse_median": float(ok["oracle_skeleton_mass_rmse_median"].mean()) if not ok.empty else np.nan,
        "mean_boundary_only_oracle_rmse_median": float(ok["boundary_only_oracle_rmse_median"].mean()) if not ok.empty else np.nan,
        "mean_true_inductive_rmse_median": float(ok["true_inductive_rmse_median"].mean()) if not ok.empty else np.nan,
        "mean_pointwise_rmse_median": float(ok["pointwise_rmse_median"].mean()) if not ok.empty else np.nan,
        "mean_oracle_win_rate": float(ok["oracle_skeleton_mass_vs_pointwise_win_rate"].mean()) if not ok.empty else np.nan,
        "mean_boundary_only_win_rate": float(ok["boundary_only_oracle_vs_pointwise_win_rate"].mean()) if not ok.empty else np.nan,
        "mean_true_inductive_win_rate": float(ok["true_inductive_vs_pointwise_win_rate"].mean()) if not ok.empty else np.nan,
    }
    (logs_dir / "stage6_benchmark_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
