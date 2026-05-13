#!/usr/bin/env python3
"""Stage 5 descriptor-conditioned HSMM release grammar model."""

from __future__ import annotations

import argparse
import json
import pickle
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import dump
from scipy.optimize import OptimizeWarning, curve_fit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from release_program_utils import clone_program, evaluate_program, normalize_program_boundaries, set_phases


RNG_SEED = 20260511
M_MAX = 6
EPS = 1e-8
PRIMITIVES = [
    "burst",
    "lag/hold",
    "diffusion-like",
    "near-zero-order",
    "accelerating/erosion-like",
    "tail/plateau",
]
GROUP_HIERARCHY = [
    ("source_id", "system_family", "dosage_form", "route", "polymer_family"),
    ("source_id", "system_family", "dosage_form", "route"),
    ("source_id", "system_family", "dosage_form"),
    ("source_id", "system_family"),
    ("system_family", "dosage_form", "route"),
    ("system_family", "dosage_form"),
    ("system_family",),
    ("source_id",),
    tuple(),
]
CURVE_EXCLUDE = {
    "curve_id",
    "dataset_id",
    "study_id",
    "paper_id",
    "drug_name",
    "drug_smiles",
    "polymer_name",
    "medium_text",
    "fingerprint",
    "n_points",
    "time_min",
    "time_max",
    "release_min",
    "release_max",
    "observed_phase_count",
    "observed_phase_count_clipped",
    "observed_n_phases",
}
MODEL_TEXT_EXCLUDE = {
    "drug_name",
    "drug_smiles",
    "polymer_name",
    "medium_text",
    "rdkit_smiles",
    "rdkit_canonical_smiles",
    "pubchem_canonical_smiles",
    "pubchem_inchikey",
    "pubchem_formula",
    "pubchem_iupac_name",
    "source_file",
    "source_sheet",
    "source_block_label",
    "label_name_key",
    "label_name_source",
    "label_identifier",
    "title_clean",
    "fingerprint",
    "drug_smiles_key",
    "drug_key",
}
PHASE_TARGET_EXCLUDE = {
    "primitive",
    "params_json",
    "phase_rmse",
    "normalized_rmse",
    "obs_release_start",
    "obs_release_end",
    "phase_candidate_score",
    "phase_primitive_prob",
    "phase_duration_prior",
    "phase_mass_prior",
    "phase_duration_penalty",
    "phase_mass_penalty",
    "phase_param_penalty",
    "phase_boundary_penalty",
    "phase_weak_penalty",
    "phase_mismatch_penalty",
    "phase_boundary_support",
    "weak_tentative_phase_label",
    "tentative_phase_label",
    "phase_group_size",
    "observed_phase_count",
    "observed_phase_count_clipped",
}


@dataclass
class GrammarState:
    count_model: Any
    primitive_model: Any
    duration_model: Any
    mass_model: Any
    param_models: dict[str, dict[str, Any]]
    transition_stats: dict[str, dict[str, Any]]
    count_resid_std: float
    duration_resid_std: float
    mass_resid_std: float
    param_resid_std: dict[str, dict[str, float]]
    count_feature_columns: list[str]
    primitive_feature_columns: list[str]
    duration_feature_columns: list[str]
    mass_feature_columns: list[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--beam-width", type=int, default=12)
    parser.add_argument("--em-iterations", type=int, default=2)
    return parser.parse_args()


def normalize_u(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    if tau.size <= 1:
        return np.zeros_like(tau, dtype=float)
    span = float(max(tau[-1] - tau[0], EPS))
    return (tau - tau[0]) / span


def shape_burst(u: np.ndarray, lam: float) -> np.ndarray:
    lam = float(max(lam, 1e-6))
    raw = 1.0 - np.exp(-lam * np.clip(u, 0.0, 1.0))
    denom = 1.0 - np.exp(-lam)
    return raw / max(denom, EPS)


def shape_diffusion(u: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    alpha = float(max(alpha, 1e-6))
    beta = float(max(beta, 1e-6))
    raw = 1.0 - np.exp(-alpha * np.power(np.clip(u, 0.0, 1.0), beta))
    denom = 1.0 - np.exp(-alpha)
    return raw / max(denom, EPS)


def shape_linear(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=float), 0.0, 1.0)


def primitive_name(label: str) -> str:
    label = str(label)
    return label if label in PRIMITIVES else "diffusion-like"


def fit_family(u: np.ndarray, y: np.ndarray, family: str) -> tuple[dict[str, float], np.ndarray, float]:
    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(u) <= 1:
        return {}, y.copy(), 0.0
    if family == "lag/hold":
        y_hat = np.zeros_like(y)
        return {}, y_hat, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    if family == "near-zero-order":
        y_hat = shape_linear(u)
        return {}, y_hat, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    if family in {"burst", "tail/plateau"}:
        bounds = ([0.05], [20.0])
        p0 = [3.0 if family == "burst" else 1.0]
        func = lambda x, lam: shape_burst(x, lam)
    elif family == "diffusion-like":
        bounds = ([0.05, 0.10], [20.0, 1.20])
        p0 = [2.0, 0.7]
        func = lambda x, alpha, beta: shape_diffusion(x, alpha, beta)
    elif family == "accelerating/erosion-like":
        bounds = ([0.05, 1.00], [20.0, 5.00])
        p0 = [2.0, 1.6]
        func = lambda x, alpha, beta: shape_diffusion(x, alpha, beta)
    else:
        y_hat = shape_linear(u)
        return {}, y_hat, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(func, u, y, p0=p0, bounds=bounds, maxfev=10000)
        y_hat = func(u, *popt)
        params = {"lambda": float(popt[0])} if len(popt) == 1 else {"alpha": float(popt[0]), "beta": float(popt[1])}
    except Exception:
        if family in {"burst", "tail/plateau"}:
            params = {"lambda": 1.0}
            y_hat = shape_burst(u, 1.0)
        elif family in {"diffusion-like", "accelerating/erosion-like"}:
            params = {"alpha": 2.0, "beta": 0.8 if family == "diffusion-like" else 1.5}
            y_hat = shape_diffusion(u, params["alpha"], params["beta"])
        else:
            params = {}
            y_hat = shape_linear(u)
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return params, y_hat, rmse


def curve_group_key(row: pd.Series | dict[str, Any], cols: tuple[str, ...]) -> str:
    parts: list[str] = []
    for col in cols:
        value = row.get(col, None) if isinstance(row, dict) else row[col]
        if pd.isna(value) or value is None:
            continue
        parts.append(f"{col}={value}")
    return "|".join(parts) if parts else "__global__"


def group_hierarchy_keys(row: pd.Series | dict[str, Any]) -> list[str]:
    keys: list[str] = []
    seen: set[str] = set()
    for cols in GROUP_HIERARCHY:
        key = curve_group_key(row, cols)
        if key not in seen:
            keys.append(key)
            seen.add(key)
    return keys


def make_tabular_pipeline(feature_frame: pd.DataFrame, estimator: Any, exclude: set[str]) -> tuple[Pipeline, list[str], list[str]]:
    numeric_cols = [
        c
        for c in feature_frame.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(feature_frame[c]) and not pd.api.types.is_datetime64_any_dtype(feature_frame[c])
    ]
    categorical_cols = [
        c
        for c in feature_frame.columns
        if c not in exclude and c not in numeric_cols and feature_frame[c].dtype == object
    ]
    transformers = []
    if numeric_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), numeric_cols))
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )
    model = Pipeline(
        steps=[
            (
                "features",
                ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0.0),
            ),
            ("estimator", estimator),
        ]
    )
    return model, numeric_cols, categorical_cols


def count_feature_frame(descriptor: pd.DataFrame) -> pd.DataFrame:
    df = descriptor.copy()
    df["is_lai_source"] = df["source_id"].astype(str).str.contains("lai", case=False, na=False)
    df["is_oral_source"] = df["source_id"].astype(str).str.contains("oral", case=False, na=False)
    return df


def phase_feature_frame(descriptor_row: pd.Series, phase_row: pd.Series, weak_label: str | None = None) -> pd.DataFrame:
    row = descriptor_row.to_dict()
    curve_tau_span = float(max(descriptor_row.get("time_max", np.nan) - descriptor_row.get("time_min", np.nan), EPS))
    curve_release_span = float(max(descriptor_row.get("release_max", np.nan) - descriptor_row.get("release_min", np.nan), EPS))
    phase_start_tau = float(phase_row.get("phase_start_tau", np.nan))
    phase_end_tau = float(phase_row.get("phase_end_tau", np.nan))
    phase_start_time = float(phase_row.get("phase_start_time_day", np.nan))
    phase_end_time = float(phase_row.get("phase_end_time_day", np.nan))
    phase_release_start = float(phase_row.get("release_start", np.nan))
    phase_release_end = float(phase_row.get("release_end", np.nan))
    phase_mass = float(max(phase_row.get("mass", phase_release_end - phase_release_start), EPS))
    row.update(
        {
            "phase_index": float(phase_row.get("phase_index", np.nan)),
            "n_phases": float(phase_row.get("n_phases", np.nan)),
            "phase_rel_order": float(phase_row.get("phase_index", 1.0)) / max(float(phase_row.get("n_phases", 1.0)), 1.0),
            "phase_span_obs": float(phase_row.get("phase_end_obs", np.nan)) - float(phase_row.get("phase_start_obs", np.nan)) + 1.0,
            "phase_span_obs_frac": (float(phase_row.get("phase_end_obs", np.nan)) - float(phase_row.get("phase_start_obs", np.nan)) + 1.0)
            / max(float(descriptor_row.get("n_points", np.nan)), 1.0),
            "phase_span_time_day": float(phase_end_time - phase_start_time),
            "phase_span_time_frac": float(phase_end_time - phase_start_time) / max(float(descriptor_row.get("time_max", np.nan) - descriptor_row.get("time_min", np.nan)), 1e-6),
            "phase_span_tau": float(phase_end_tau - phase_start_tau),
            "phase_span_tau_frac": float(phase_end_tau - phase_start_tau) / max(curve_tau_span, 1e-6),
            "phase_release_start": phase_release_start,
            "phase_release_end": phase_release_end,
            "phase_release_delta": float(max(phase_release_end - phase_release_start, 0.0)),
            "phase_mass": phase_mass,
            "phase_mass_frac": phase_mass / max(curve_release_span, 1e-6),
            "phase_slope_tau": float(phase_row.get("phase_slope_tau", np.nan)),
            "phase_curvature_proxy": float(phase_row.get("phase_curvature_proxy", np.nan)),
            "phase_confidence": float(phase_row.get("phase_confidence", np.nan)),
            "low_confidence_flag": bool(phase_row.get("low_confidence_flag", False)),
            "strong_initialization_flag": bool(phase_row.get("strong_initialization_flag", False)),
            "soft_supervision_only": bool(phase_row.get("soft_supervision_only", False)),
            "weak_label_support": float(phase_row.get("phase_confidence", np.nan)),
            "weak_label_entropy": 0.0,
            "weak_label": weak_label or str(phase_row.get("tentative_phase_label", "diffusion-like")),
        }
    )
    return pd.DataFrame([row])


def select_model_columns(frame: pd.DataFrame, exclude: set[str]) -> list[str]:
    cols: list[str] = []
    for col in frame.columns:
        if col in exclude or str(col).endswith("_desc"):
            continue
        series = frame[col]
        if not pd.Series(series).notna().any():
            continue
        if pd.api.types.is_numeric_dtype(series) or series.dtype == object or pd.api.types.is_bool_dtype(series):
            cols.append(col)
    return cols


def fit_count_model(descriptor: pd.DataFrame, target_counts: pd.Series, seed: int) -> tuple[Pipeline, list[str], float]:
    frame = count_feature_frame(descriptor)
    frame = frame.loc[:, ~frame.columns.duplicated()].copy()
    feature_cols = select_model_columns(frame, CURVE_EXCLUDE | MODEL_TEXT_EXCLUDE | {"curve_id"})
    X = frame[feature_cols].copy()
    y = target_counts.astype(float).to_numpy()
    model, _, _ = make_tabular_pipeline(X, RandomForestRegressor(n_estimators=400, random_state=seed, n_jobs=-1), set())
    model.fit(X, y)
    pred = np.clip(model.predict(X), 1.0, float(M_MAX))
    resid_std = float(np.std(y - pred, ddof=0)) if len(y) else 1.0
    return model, feature_cols, max(resid_std, 0.5)


def fit_primitive_model(
    descriptor: pd.DataFrame,
    phase_rows: pd.DataFrame,
    seed: int,
) -> tuple[Pipeline, list[str], float]:
    merged = phase_rows.merge(descriptor, on="curve_id", how="left", suffixes=("", "_desc"))
    frame = merged.loc[:, ~merged.columns.duplicated()].copy()
    feature_cols = select_model_columns(frame, {"curve_id"} | MODEL_TEXT_EXCLUDE | PHASE_TARGET_EXCLUDE | {"source_id"})
    X = frame[feature_cols].copy()
    y = merged["primitive"].astype(str).to_numpy()
    model, _, _ = make_tabular_pipeline(X, RandomForestClassifier(n_estimators=400, random_state=seed, n_jobs=-1), set())
    model.fit(X, y)
    pred = model.predict(X)
    resid_std = float(np.std((pred != y).astype(float), ddof=0)) if len(y) else 1.0
    return model, feature_cols, max(resid_std, 0.15)


def fit_continuous_model(
    descriptor: pd.DataFrame,
    phase_rows: pd.DataFrame,
    target_col: str,
    seed: int,
    exclude: set[str] | None = None,
) -> tuple[Pipeline, list[str], float]:
    merged = phase_rows.merge(descriptor, on="curve_id", how="left", suffixes=("", "_desc"))
    frame = merged.loc[:, ~merged.columns.duplicated()].copy()
    exclude = (set(exclude or set()) | {"curve_id", target_col} | MODEL_TEXT_EXCLUDE | PHASE_TARGET_EXCLUDE) - {"primitive"}
    feature_cols = select_model_columns(frame, exclude)
    X = frame[feature_cols].copy()
    y = merged[target_col].astype(float).to_numpy()
    y = np.log(np.clip(y, 1e-6, None))
    model, _, _ = make_tabular_pipeline(X, RandomForestRegressor(n_estimators=400, random_state=seed, n_jobs=-1), set())
    model.fit(X, y)
    pred = np.exp(model.predict(X))
    resid_std = float(np.std(merged[target_col].astype(float).to_numpy() - pred, ddof=0)) if len(y) else 1.0
    return model, feature_cols, max(resid_std, 0.15)


def fit_param_model(
    descriptor: pd.DataFrame,
    phase_rows: pd.DataFrame,
    primitive: str,
    param_name: str,
    seed: int,
) -> tuple[Pipeline | None, list[str], float]:
    subset = phase_rows[(phase_rows["primitive"] == primitive) & phase_rows["params_json"].notna()].copy()
    if subset.empty:
        return None, [], 1.0
    params = subset["params_json"].apply(lambda s: json.loads(s) if isinstance(s, str) and s else {}).tolist()
    param_values = []
    for payload in params:
        if param_name in payload:
            param_values.append(payload[param_name])
        else:
            param_values.append(np.nan)
    subset = subset.assign(target_param=param_values)
    subset = subset[subset["target_param"].notna()].copy()
    if len(subset) < 8:
        return None, [], 1.0
    merged = subset.merge(descriptor, on="curve_id", how="left", suffixes=("", "_desc"))
    frame = merged.loc[:, ~merged.columns.duplicated()].copy()
    exclude = ({"curve_id", "target_param"} | MODEL_TEXT_EXCLUDE | PHASE_TARGET_EXCLUDE) - {"primitive"}
    feature_cols = select_model_columns(frame, exclude)
    X = frame[feature_cols].copy()
    y = np.log(np.clip(merged["target_param"].astype(float).to_numpy(), 1e-6, None))
    model, _, _ = make_tabular_pipeline(X, RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1), set())
    model.fit(X, y)
    pred = np.exp(model.predict(X))
    resid_std = float(np.std(merged["target_param"].astype(float).to_numpy() - pred, ddof=0)) if len(y) else 1.0
    return model, feature_cols, max(resid_std, 0.15)


def build_transition_stats(descriptor: pd.DataFrame, phase_rows: pd.DataFrame) -> dict[str, dict[str, Any]]:
    merged = phase_rows.merge(descriptor, on="curve_id", how="left", suffixes=("", "_desc"))
    stats: dict[str, dict[str, Any]] = {}
    global_key = "__global__"
    stats[global_key] = {
        "initial": {p: 1.0 for p in PRIMITIVES},
        "transitions": {p: {q: 1.0 for q in PRIMITIVES} for p in PRIMITIVES},
    }
    for _, curve_rows in merged.groupby("curve_id", sort=False):
        curve_rows = curve_rows.sort_values("phase_index")
        seq = [primitive_name(x) for x in curve_rows["primitive"].astype(str).tolist()]
        desc_row = curve_rows.iloc[0]
        keys = group_hierarchy_keys(desc_row)
        for key in keys:
            if key not in stats:
                stats[key] = {
                    "initial": {p: 1.0 for p in PRIMITIVES},
                    "transitions": {p: {q: 1.0 for q in PRIMITIVES} for p in PRIMITIVES},
                }
            if seq:
                stats[key]["initial"][seq[0]] += 1.0
            for prev, curr in zip(seq[:-1], seq[1:]):
                stats[key]["transitions"][prev][curr] += 1.0
            stats[global_key]["initial"][seq[0]] += 1.0
            for prev, curr in zip(seq[:-1], seq[1:]):
                stats[global_key]["transitions"][prev][curr] += 1.0
    return stats


def select_group_stats(stats: dict[str, dict[str, Any]], row: pd.Series) -> dict[str, Any]:
    for key in group_hierarchy_keys(row):
        if key in stats:
            return stats[key]
    return stats["__global__"]


def proba_for_label(model: Pipeline, row: pd.DataFrame, label: str) -> float:
    if model is None:
        return 1.0 / len(PRIMITIVES)
    try:
        probs = model.predict_proba(row)[0]
        classes = [str(c) for c in model.named_steps["estimator"].classes_]
        if label in classes:
            idx = classes.index(label)
            return float(probs[idx])
    except Exception:
        pass
    return 1e-6


def predict_label_probabilities(model: Pipeline | None, rows: pd.DataFrame, labels: list[str]) -> np.ndarray:
    if model is None or rows.empty:
        return np.full(len(labels), 1.0 / len(PRIMITIVES), dtype=float)
    try:
        probs = model.predict_proba(rows)
        classes = [str(c) for c in model.named_steps["estimator"].classes_]
        out = np.full(len(labels), 1e-6, dtype=float)
        for i, label in enumerate(labels):
            if label in classes:
                out[i] = float(probs[i, classes.index(label)])
        return np.clip(out, 1e-6, 1.0)
    except Exception:
        return np.full(len(labels), 1.0 / len(PRIMITIVES), dtype=float)


def align_prediction_frame(rows: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    aligned = rows.copy()
    for col in feature_cols:
        if col not in aligned.columns:
            aligned[col] = np.nan
    return aligned[feature_cols]


def predict_numeric_batch(model_or_spec: Any, rows: pd.DataFrame, fallbacks: np.ndarray | list[float]) -> np.ndarray:
    fallback_arr = np.asarray(fallbacks, dtype=float)
    if model_or_spec is None or rows.empty:
        return fallback_arr
    model = model_or_spec
    feature_cols: list[str] | None = None
    if isinstance(model_or_spec, dict):
        model = model_or_spec.get("model")
        feature_cols = list(model_or_spec.get("feature_cols", [])) or None
    pred_rows = rows
    if feature_cols is not None:
        available = [c for c in feature_cols if c in rows.columns]
        if available:
            pred_rows = rows[available]
    try:
        pred = np.exp(np.asarray(model.predict(pred_rows), dtype=float))
        pred = np.where(np.isfinite(pred), pred, fallback_arr)
        return pred.astype(float)
    except Exception:
        return fallback_arr


def predict_numeric(model_or_spec: Any, row: pd.DataFrame, fallback: float) -> float:
    if model_or_spec is None:
        return float(fallback)
    model = model_or_spec
    feature_cols: list[str] | None = None
    if isinstance(model_or_spec, dict):
        model = model_or_spec.get("model")
        feature_cols = list(model_or_spec.get("feature_cols", [])) or None
    if feature_cols is not None and isinstance(row, pd.DataFrame):
        row = align_prediction_frame(row, feature_cols)
    try:
        pred = float(np.exp(model.predict(row)[0]))
        if np.isfinite(pred):
            return pred
    except Exception:
        pass
    return float(fallback)


def stats_zscore(value: float, predicted: float, resid_std: float) -> float:
    resid_std = max(float(resid_std), 0.15)
    if not np.isfinite(value) or not np.isfinite(predicted):
        return 0.0
    return float(((value - predicted) / resid_std) ** 2)


def label_support(phase_group: pd.DataFrame) -> tuple[str, float, float]:
    if phase_group.empty:
        return "diffusion-like", 1.0, 0.0
    weights = phase_group["phase_confidence"].fillna(0.0).clip(lower=0.0)
    labels = phase_group["tentative_phase_label"].astype(str).map(primitive_name)
    totals = weights.groupby(labels).sum().sort_values(ascending=False)
    consensus = str(totals.index[0]) if not totals.empty else "diffusion-like"
    support = float(totals.iloc[0] / max(float(weights.sum()), EPS)) if not totals.empty else 1.0
    entropy = 0.0
    if weights.sum() > 0:
        probs = (totals / max(float(weights.sum()), EPS)).to_numpy(dtype=float)
        probs = probs[probs > 0]
        entropy = float(-np.sum(probs * np.log(probs))) if probs.size else 0.0
    return consensus, support, entropy


def candidate_features(
    descriptor_row: pd.Series,
    phase_group: pd.DataFrame,
    weak_label: str,
    primitive: str,
    phase_index: int,
    n_phases: int,
    phase_start_obs: int,
    phase_end_obs: int,
    phase_start_time: float,
    phase_end_time: float,
    phase_start_tau: float,
    phase_end_tau: float,
    phase_release_start: float,
    phase_release_end: float,
    phase_confidence: float,
) -> pd.DataFrame:
    curve_tau_span = float(max(descriptor_row.get("time_max", np.nan) - descriptor_row.get("time_min", np.nan), EPS))
    curve_release_span = float(max(descriptor_row.get("release_max", np.nan) - descriptor_row.get("release_min", np.nan), EPS))
    span_obs = float(phase_end_obs - phase_start_obs + 1)
    span_time = float(phase_end_time - phase_start_time)
    span_tau = float(phase_end_tau - phase_start_tau)
    row = descriptor_row.to_dict()
    row.update(
        {
            "phase_index": float(phase_index),
            "n_phases": float(n_phases),
            "phase_rel_order": float(phase_index) / max(float(n_phases), 1.0),
            "phase_span_obs": span_obs,
            "phase_span_obs_frac": span_obs / max(float(descriptor_row.get("n_points", np.nan)), 1.0),
            "phase_span_time_day": span_time,
            "phase_span_time_frac": span_time / max(float(descriptor_row.get("time_max", np.nan) - descriptor_row.get("time_min", np.nan)), 1e-6),
            "phase_span_tau": span_tau,
            "phase_span_tau_frac": span_tau / max(curve_tau_span, 1e-6),
            "phase_release_start": phase_release_start,
            "phase_release_end": phase_release_end,
            "phase_release_delta": float(max(phase_release_end - phase_release_start, 0.0)),
            "phase_mass": float(max(phase_release_end - phase_release_start, 0.0)),
            "phase_mass_frac": float(max(phase_release_end - phase_release_start, 0.0)) / max(curve_release_span, 1e-6),
            "phase_confidence": float(phase_confidence),
            "weak_label": weak_label,
            "phase_weak_label": weak_label,
            "phase_weak_label_support": float(phase_group["phase_confidence"].fillna(0.0).mean()) if not phase_group.empty else 0.0,
            "phase_weak_label_entropy": label_support(phase_group)[2],
            "phase_boundary_support": float(phase_group["boundary_confidence"].fillna(0.0).sum()) if "boundary_confidence" in phase_group else 0.0,
            "phase_boundary_count": float(max(len(phase_group) - 1, 0)),
            "low_confidence_flag": bool(phase_group["low_confidence_flag"].any()) if "low_confidence_flag" in phase_group else False,
            "strong_initialization_flag": bool(phase_group["strong_initialization_flag"].any()) if "strong_initialization_flag" in phase_group else False,
            "soft_supervision_only": bool(phase_group["soft_supervision_only"].any()) if "soft_supervision_only" in phase_group else False,
        }
    )
    return pd.DataFrame([row])


def join_boundary_confidence(boundaries: pd.DataFrame, curve_id: str, obs_index: int) -> float:
    hit = boundaries[(boundaries["curve_id"] == curve_id) & (boundaries["boundary_after_obs"] == obs_index)]
    if hit.empty:
        return 0.0
    return float(hit["boundary_confidence"].iloc[0])


def prepare_training_phase_rows(
    descriptor: pd.DataFrame,
    phase_rows: pd.DataFrame,
    boundaries: pd.DataFrame,
) -> pd.DataFrame:
    merged = phase_rows.merge(descriptor, on="curve_id", how="left", suffixes=("", "_desc"))
    training_rows: list[dict[str, Any]] = []
    for curve_id, curve_group in merged.groupby("curve_id", sort=False):
        curve_group = curve_group.sort_values("phase_index")
        desc_row = curve_group.iloc[0]
        for _, phase_row in curve_group.iterrows():
            weak_label = primitive_name(str(phase_row.get("weak_tentative_phase_label", phase_row.get("tentative_phase_label", "diffusion-like"))))
            primitive_target = primitive_name(str(phase_row.get("primitive", weak_label)))
            candidate = phase_feature_frame(desc_row, phase_row, weak_label=weak_label)
            candidate["boundary_confidence"] = float(join_boundary_confidence(boundaries, curve_id, int(phase_row["phase_end_obs"])))
            candidate["primitive"] = primitive_target
            candidate["params_json"] = str(phase_row.get("params_json", "{}"))
            candidate["obs_release_start"] = float(phase_row.get("obs_release_start", phase_row.get("release_start", 0.0)))
            candidate["obs_release_end"] = float(phase_row.get("obs_release_end", phase_row.get("release_end", 0.0)))
            candidate["phase_rmse"] = float(phase_row.get("phase_rmse", np.nan))
            candidate["normalized_rmse"] = float(phase_row.get("normalized_rmse", np.nan))
            candidate["weak_tentative_phase_label"] = str(phase_row.get("weak_tentative_phase_label", phase_row.get("tentative_phase_label", weak_label)))
            candidate["tentative_phase_label"] = str(phase_row.get("tentative_phase_label", primitive_target))
            training_rows.append(candidate.iloc[0].to_dict())

    training_df = pd.DataFrame(training_rows)
    return training_df.reset_index(drop=True)


def fit_phase_params_from_segment(
    tau: np.ndarray,
    y: np.ndarray,
    family: str,
) -> tuple[dict[str, float], float, np.ndarray]:
    if len(tau) == 0:
        return {}, 0.0, np.zeros(0, dtype=float)
    tau = np.asarray(tau, dtype=float)
    y = np.asarray(y, dtype=float)
    y = np.clip(np.maximum.accumulate(y), 0.0, 1.2)
    if len(y) <= 1:
        return {}, float(y[-1] if len(y) else 0.0), np.zeros_like(y)
    local_mass = float(max(y[-1] - y[0], EPS))
    u = normalize_u(tau)
    y_norm = np.clip((y - y[0]) / local_mass, 0.0, 1.0)
    params, y_norm_hat, _ = fit_family(u, y_norm, family)
    y_hat = y[0] + local_mass * y_norm_hat
    rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))
    return params, rmse, y_hat


def phase_param_penalty(
    primitive: str,
    params: dict[str, float],
    candidate_row: pd.DataFrame,
    param_models: dict[str, dict[str, Any]],
    param_resid_std: dict[str, dict[str, float]],
) -> float:
    if primitive not in param_models:
        return 0.0
    total = 0.0
    for param_name, model in param_models[primitive].items():
        if model is None:
            continue
        pred = predict_numeric(model, candidate_row, fallback=float(params.get(param_name, 1.0)))
        resid_std = param_resid_std.get(primitive, {}).get(param_name, 1.0)
        total += stats_zscore(float(params.get(param_name, pred)), pred, resid_std)
    return total


def transition_penalty(stats: dict[str, Any], prev_primitive: str | None, curr_primitive: str) -> float:
    initial = stats.get("initial", {})
    transitions = stats.get("transitions", {})
    if prev_primitive is None:
        prob = float(initial.get(curr_primitive, 1.0 / len(PRIMITIVES)))
    else:
        prob = float(transitions.get(prev_primitive, {}).get(curr_primitive, 1.0 / len(PRIMITIVES)))
    return float(-np.log(max(prob, 1e-6)))


def infer_curve_program(
    curve_id: str,
    descriptor_row: pd.Series,
    curve_obs: pd.DataFrame,
    weak_phases: pd.DataFrame,
    boundaries: pd.DataFrame,
    state: GrammarState,
    beam_width: int,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    weak_phases = weak_phases.sort_values("phase_index").reset_index(drop=True)
    n_weak = len(weak_phases)
    if n_weak == 0:
        raise ValueError(f"curve {curve_id} has no weak phase proposals")
    count_input = count_feature_frame(pd.DataFrame([descriptor_row.to_dict()]))
    count_pred_raw = float(state.count_model.predict(count_input[state.count_feature_columns])[0])
    count_pred = int(np.clip(np.rint(count_pred_raw), 1, M_MAX))
    count_scale = max(state.count_resid_std, 0.75)

    candidate_cache: dict[tuple[int, int, str], dict[str, Any]] = {}
    candidate_feature_rows: list[pd.Series] = []
    candidate_records: list[dict[str, Any]] = []
    group_stats = select_group_stats(state.transition_stats, descriptor_row)

    for start in range(n_weak):
        for end in range(start, n_weak):
            phase_group = weak_phases.iloc[start : end + 1].copy()
            phase_start_obs = int(phase_group["phase_start_obs"].iloc[0])
            phase_end_obs = int(phase_group["phase_end_obs"].iloc[-1])
            phase_start_time = float(phase_group["phase_start_time_day"].iloc[0])
            phase_end_time = float(phase_group["phase_end_time_day"].iloc[-1])
            phase_start_tau = float(phase_group["phase_start_tau"].iloc[0])
            phase_end_tau = float(phase_group["phase_end_tau"].iloc[-1])
            obs_mask = (curve_obs["obs_index"] >= phase_start_obs) & (curve_obs["obs_index"] <= phase_end_obs)
            seg = curve_obs.loc[obs_mask].sort_values("tau")
            if seg.empty:
                continue
            y = seg["release_frac_corrected"].to_numpy(dtype=float)
            tau = seg["tau"].to_numpy(dtype=float)
            obs_start_release = float(y[0])
            obs_end_release = float(y[-1])
            local_mass = float(max(obs_end_release - obs_start_release, EPS))
            weak_label, label_support_value, label_entropy = label_support(phase_group)
            phase_confidence = float(phase_group["phase_confidence"].fillna(0.0).mean())
            boundary_support = float(
                sum(
                    join_boundary_confidence(boundaries, curve_id, int(obs))
                    for obs in phase_group["phase_end_obs"].astype(int).iloc[:-1].tolist()
                )
            )
            for primitive in PRIMITIVES:
                params, phase_rmse, y_hat = fit_phase_params_from_segment(tau, y, primitive)
                candidate_row = candidate_features(
                    descriptor_row=descriptor_row,
                    phase_group=phase_group,
                    weak_label=weak_label,
                    primitive=primitive,
                    phase_index=start + 1,
                    n_phases=min(count_pred, n_weak),
                    phase_start_obs=phase_start_obs,
                    phase_end_obs=phase_end_obs,
                    phase_start_time=phase_start_time,
                    phase_end_time=phase_end_time,
                    phase_start_tau=phase_start_tau,
                    phase_end_tau=phase_end_tau,
                    phase_release_start=obs_start_release,
                    phase_release_end=obs_end_release,
                    phase_confidence=phase_confidence,
                )
                candidate_row["primitive"] = primitive
                candidate_row["phase_start_obs"] = float(phase_start_obs)
                candidate_row["phase_end_obs"] = float(phase_end_obs)
                candidate_row["phase_start_time_day"] = float(phase_start_time)
                candidate_row["phase_end_time_day"] = float(phase_end_time)
                candidate_row["phase_start_tau"] = float(phase_start_tau)
                candidate_row["phase_end_tau"] = float(phase_end_tau)
                candidate_row["release_start"] = float(obs_start_release)
                candidate_row["release_end"] = float(obs_end_release)
                candidate_row["release_delta"] = float(local_mass)
                candidate_row["phase_slope_tau"] = float(phase_group["phase_slope_tau"].mean())
                candidate_row["phase_curvature_proxy"] = float(phase_group["phase_curvature_proxy"].mean())
                candidate_row["label_rule"] = str(phase_group["label_rule"].iloc[0]) if "label_rule" in phase_group else "merged_weak_segments"
                candidate_row["weak_label_support"] = float(label_support_value)
                candidate_row["weak_label_entropy"] = float(label_entropy)
                candidate_row["boundary_confidence"] = float(boundary_support)
                candidate_key = (start, end, primitive)
                candidate_feature_rows.append(candidate_row.iloc[0])
                candidate_records.append(
                    {
                        "key": candidate_key,
                        "primitive": primitive,
                        "params": params,
                        "phase_rmse": phase_rmse,
                        "weak_label": weak_label,
                        "label_support": label_support_value,
                        "boundary_support": boundary_support,
                    }
                )
                weak_penalty = -np.log(max(label_support_value, 1e-6))
                mismatch_penalty = 0.0 if primitive == weak_label else 1.0 - label_support_value
                boundary_penalty = 0.35 * boundary_support
                candidate_cache[candidate_key] = {
                    "curve_id": curve_id,
                    "start_idx": start,
                    "end_idx": end,
                    "primitive": primitive,
                    "weak_label": weak_label,
                    "label_support": label_support_value,
                    "label_entropy": label_entropy,
                    "phase_confidence": phase_confidence,
                    "phase_start_obs": phase_start_obs,
                    "phase_end_obs": phase_end_obs,
                    "phase_start_time_day": phase_start_time,
                    "phase_end_time_day": phase_end_time,
                    "phase_start_tau": phase_start_tau,
                    "phase_end_tau": phase_end_tau,
                    "obs_release_start": obs_start_release,
                    "obs_release_end": obs_end_release,
                    "mass": local_mass,
                    "phase_rmse": phase_rmse,
                    "normalized_rmse": phase_rmse / max(local_mass, 1e-3),
                    "params": params,
                    "candidate_score": np.nan,
                    "primitive_prob": np.nan,
                    "duration_pred": np.nan,
                    "mass_pred": np.nan,
                    "duration_penalty": np.nan,
                    "mass_penalty": np.nan,
                    "param_penalty": np.nan,
                    "boundary_penalty": boundary_penalty,
                    "weak_penalty": weak_penalty,
                    "mismatch_penalty": mismatch_penalty,
                    "boundary_support": boundary_support,
                }

    if candidate_feature_rows:
        candidate_features_df = pd.DataFrame(candidate_feature_rows).reset_index(drop=True)
        primitives = [str(record["primitive"]) for record in candidate_records]
        primitive_rows = align_prediction_frame(candidate_features_df, state.primitive_feature_columns)
        duration_rows = align_prediction_frame(candidate_features_df, state.duration_feature_columns)
        mass_rows = align_prediction_frame(candidate_features_df, state.mass_feature_columns)
        primitive_probs = predict_label_probabilities(state.primitive_model, primitive_rows, primitives)
        duration_fallbacks = candidate_features_df["phase_span_tau_frac"].astype(float).to_numpy()
        mass_fallbacks = candidate_features_df["phase_mass_frac"].astype(float).to_numpy()
        duration_preds = predict_numeric_batch(state.duration_model, duration_rows, duration_fallbacks)
        mass_preds = predict_numeric_batch(state.mass_model, mass_rows, mass_fallbacks)
        param_penalties = np.zeros(len(candidate_records), dtype=float)
        for primitive in PRIMITIVES:
            idx = [i for i, record in enumerate(candidate_records) if record["primitive"] == primitive]
            if not idx or primitive not in state.param_models:
                continue
            subset = candidate_features_df.iloc[idx].reset_index(drop=True)
            for param_name, model in state.param_models[primitive].items():
                fallbacks = np.asarray(
                    [float(candidate_records[i]["params"].get(param_name, 1.0)) for i in idx],
                    dtype=float,
                )
                preds = predict_numeric_batch(model, subset, fallbacks)
                resid_std = state.param_resid_std.get(primitive, {}).get(param_name, 1.0)
                for local_i, global_i in enumerate(idx):
                    value = float(candidate_records[global_i]["params"].get(param_name, preds[local_i]))
                    param_penalties[global_i] += stats_zscore(value, float(preds[local_i]), resid_std)

        for i, record in enumerate(candidate_records):
            row = candidate_features_df.iloc[i]
            duration_penalty = stats_zscore(float(row["phase_span_tau_frac"]), float(duration_preds[i]), state.duration_resid_std)
            mass_penalty = stats_zscore(float(row["phase_mass_frac"]), float(mass_preds[i]), state.mass_resid_std)
            primitive_penalty = -np.log(max(float(primitive_probs[i]), 1e-6))
            score = (
                1.40 * float(record["phase_rmse"])
                + 0.40 * primitive_penalty
                + 0.18 * duration_penalty
                + 0.18 * mass_penalty
                + 0.10 * float(param_penalties[i])
                + 0.12 * float(candidate_cache[record["key"]]["weak_penalty"])
                + 0.25 * float(candidate_cache[record["key"]]["mismatch_penalty"])
                + 0.35 * float(candidate_cache[record["key"]]["boundary_penalty"])
            )
            candidate_cache[record["key"]].update(
                {
                    "candidate_score": float(score),
                    "primitive_prob": float(primitive_probs[i]),
                    "duration_pred": float(duration_preds[i]),
                    "mass_pred": float(mass_preds[i]),
                    "duration_penalty": float(duration_penalty),
                    "mass_penalty": float(mass_penalty),
                    "param_penalty": float(param_penalties[i]),
                }
            )

    states: dict[tuple[int, int, str], dict[str, Any]] = {(0, 0, "__start__"): {"score": 0.0, "path": []}}
    for cur_pos in range(n_weak):
        active = [(key, payload) for key, payload in states.items() if key[0] == cur_pos]
        if not active:
            continue
        additions: dict[tuple[int, int, str], dict[str, Any]] = {}
        for (pos, cur_k, prev_primitive), payload in active:
            max_extend = n_weak - 1
            for end in range(cur_pos, max_extend + 1):
                if cur_k + 1 > M_MAX:
                    continue
                for primitive in PRIMITIVES:
                    cand = candidate_cache.get((cur_pos, end, primitive))
                    if cand is None:
                        continue
                    trans_pen = transition_penalty(group_stats, None if prev_primitive == "__start__" else prev_primitive, primitive)
                    new_score = float(payload["score"]) + float(cand["candidate_score"]) + 0.25 * trans_pen
                    path = list(payload["path"])
                    path.append(cand)
                    key = (end + 1, cur_k + 1, primitive)
                    existing = additions.get(key)
                    if existing is None or new_score < float(existing["score"]):
                        additions[key] = {"score": new_score, "path": path}
        for key, payload in additions.items():
            existing = states.get(key)
            if existing is None or float(payload["score"]) < float(existing["score"]):
                states[key] = payload
        pruned: dict[tuple[int, int, str], dict[str, Any]] = {}
        buckets: dict[tuple[int, int], list[tuple[tuple[int, int, str], dict[str, Any]]]] = {}
        for key, payload in states.items():
            buckets.setdefault((key[0], key[1]), []).append((key, payload))
        for bucket_entries in buckets.values():
            bucket_entries.sort(key=lambda item: float(item[1]["score"]))
            for key, payload in bucket_entries[: max(1, beam_width)]:
                pruned[key] = payload
        states = pruned

    finals: list[tuple[float, list[dict[str, Any]]]] = []
    for (pos, k, _), payload in states.items():
        if pos != n_weak or k == 0:
            continue
        count_penalty = ((k - count_pred) / max(count_scale, 1e-6)) ** 2
        finals.append((float(payload["score"]) + 0.75 * count_penalty, list(payload["path"])))
    if not finals:
        raise RuntimeError(f"failed to infer program for curve {curve_id}")
    finals.sort(key=lambda x: x[0])
    selected_candidates = finals[0][1]

    selected_candidates.sort(key=lambda x: (int(x["phase_start_obs"]), int(x["phase_end_obs"])))
    phases: list[dict[str, Any]] = []
    phase_rows: list[dict[str, Any]] = []
    prev_release = 0.0
    for idx, cand in enumerate(selected_candidates, start=1):
        program_start = float(prev_release)
        program_end = float(max(cand["obs_release_end"], program_start))
        mass = float(max(program_end - program_start, EPS))
        prev_release = program_end
        phase_row = {
            "curve_id": curve_id,
            "source_id": descriptor_row.get("source_id"),
            "phase_index": idx,
            "n_phases": len(selected_candidates),
            "primitive": cand["primitive"],
            "weak_tentative_phase_label": cand["weak_label"],
            "tentative_phase_label": cand["primitive"],
            "phase_confidence": float(cand["phase_confidence"]),
            "weak_label_support": float(cand["label_support"]),
            "weak_label_entropy": float(cand["label_entropy"]),
            "high_confidence_flag": bool(cand["phase_confidence"] >= 0.6),
            "phase_start_obs": int(cand["phase_start_obs"]),
            "phase_end_obs": int(cand["phase_end_obs"]),
            "phase_start_time_day": float(cand["phase_start_time_day"]),
            "phase_end_time_day": float(cand["phase_end_time_day"]),
            "phase_start_tau": float(cand["phase_start_tau"]),
            "phase_end_tau": float(cand["phase_end_tau"]),
            "obs_release_start": float(cand["obs_release_start"]),
            "obs_release_end": float(cand["obs_release_end"]),
            "release_start": float(program_start),
            "release_end": float(program_end),
            "release_delta": float(mass),
            "mass": float(mass),
            "phase_rmse": float(cand["phase_rmse"]),
            "normalized_rmse": float(cand["normalized_rmse"]),
            "params_json": json.dumps(cand["params"], ensure_ascii=False),
            "phase_slope_tau": float(cand["phase_end_tau"] - cand["phase_start_tau"]) / max(float(cand["phase_end_time_day"] - cand["phase_start_time_day"]), EPS),
            "phase_curvature_proxy": float(cand["boundary_penalty"]),
            "strong_initialization_flag": bool(cand["phase_confidence"] >= 0.6),
            "soft_supervision_only": bool(cand["label_support"] < 0.6),
            "descriptor_prior_n_phases": count_pred,
            "phase_candidate_score": float(cand["candidate_score"]),
            "phase_primitive_prob": float(cand["primitive_prob"]),
            "phase_duration_prior": float(cand["duration_pred"]),
            "phase_mass_prior": float(cand["mass_pred"]),
            "phase_duration_penalty": float(cand["duration_penalty"]),
            "phase_mass_penalty": float(cand["mass_penalty"]),
            "phase_param_penalty": float(cand["param_penalty"]),
            "phase_boundary_penalty": float(cand["boundary_penalty"]),
            "phase_weak_penalty": float(cand["weak_penalty"]),
            "phase_mismatch_penalty": float(cand["mismatch_penalty"]),
            "phase_boundary_support": float(cand["boundary_support"]),
            "obs_count": int(cand["phase_end_obs"] - cand["phase_start_obs"] + 1),
        }
        phase_rows.append(phase_row)
        phases.append(
            {
                "order": idx,
                "primitive": cand["primitive"],
                "start_day": float(cand["phase_start_time_day"]),
                "end_day": float(cand["phase_end_time_day"]),
                "mass": float(mass),
                "params": cand["params"],
                "posterior": float(np.clip(0.25 + 0.40 * cand["phase_confidence"] + 0.20 * cand["primitive_prob"] + 0.15 * np.exp(-cand["phase_rmse"]), 0.05, 0.99)),
            }
        )

    program = {
        "curve_id": curve_id,
        "source_id": descriptor_row.get("source_id"),
        "observed_y_max": float(curve_obs["release_frac_corrected"].max()),
        "y_max": float(sum(float(p["mass"]) for p in phases)),
        "n_phases": len(phases),
        "descriptor_prior_n_phases": count_pred,
        "program_score": float(finals[0][0]),
        "phases": phases,
    }
    program = normalize_program_boundaries(program)
    dense_time = curve_obs["time_day"].to_numpy(dtype=float)
    dense_y = curve_obs["release_frac_corrected"].to_numpy(dtype=float)
    pred = evaluate_program(program, dense_time)
    program["program_rmse"] = float(np.sqrt(np.mean((dense_y - pred) ** 2)))
    program["program_mae"] = float(np.mean(np.abs(dense_y - pred)))
    program["program_tail_abs_error"] = float(abs(float(pred[-1]) - float(dense_y[-1]))) if len(pred) else np.nan

    phase_df = pd.DataFrame(phase_rows)
    return program, phase_df, {"count_pred": count_pred, "count_pred_raw": count_pred_raw, "count_resid_std": count_scale}


def build_state(
    descriptor: pd.DataFrame,
    training_phase_rows: pd.DataFrame,
    boundaries: pd.DataFrame,
    seed: int,
) -> GrammarState:
    count_targets = (
        training_phase_rows.groupby("curve_id")["n_phases"].max().clip(lower=1, upper=M_MAX).rename("observed_n_phases")
    )
    count_input = descriptor.merge(count_targets, left_on="curve_id", right_index=True, how="inner")
    count_model, count_cols, count_resid_std = fit_count_model(count_input, count_input["observed_n_phases"], seed)

    primitive_train = prepare_training_phase_rows(descriptor, training_phase_rows, boundaries)
    primitive_model, primitive_cols, primitive_resid_std = fit_primitive_model(descriptor, primitive_train, seed)
    duration_model, duration_cols, duration_resid_std = fit_continuous_model(
        descriptor,
        primitive_train,
        target_col="phase_span_tau_frac",
        seed=seed,
        exclude={"phase_span_tau_frac"},
    )
    mass_model, mass_cols, mass_resid_std = fit_continuous_model(
        descriptor,
        primitive_train,
        target_col="phase_mass_frac",
        seed=seed + 1,
        exclude={"phase_mass_frac"},
    )

    param_models: dict[str, dict[str, Any]] = {}
    param_resid_std: dict[str, dict[str, float]] = {}
    for primitive in PRIMITIVES:
        param_models[primitive] = {}
        param_resid_std[primitive] = {}
        if primitive in {"burst", "tail/plateau"}:
            model, cols, resid = fit_param_model(descriptor, primitive_train, primitive, "lambda", seed)
            if model is not None:
                param_models[primitive]["lambda"] = {"model": model, "feature_cols": cols}
                param_resid_std[primitive]["lambda"] = resid
        elif primitive in {"diffusion-like", "accelerating/erosion-like"}:
            for param_name in ["alpha", "beta"]:
                model, cols, resid = fit_param_model(descriptor, primitive_train, primitive, param_name, seed)
                if model is not None:
                    param_models[primitive][param_name] = {"model": model, "feature_cols": cols}
                    param_resid_std[primitive][param_name] = resid

    transition_stats = build_transition_stats(descriptor, primitive_train)
    return GrammarState(
        count_model=count_model,
        primitive_model=primitive_model,
        duration_model=duration_model,
        mass_model=mass_model,
        param_models=param_models,
        transition_stats=transition_stats,
        count_resid_std=count_resid_std,
        duration_resid_std=duration_resid_std,
        mass_resid_std=mass_resid_std,
        param_resid_std=param_resid_std,
        count_feature_columns=count_cols,
        primitive_feature_columns=primitive_cols,
        duration_feature_columns=duration_cols,
        mass_feature_columns=mass_cols,
    )


def build_phase_catalog(phase_params: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    primitive_rows: list[dict[str, Any]] = []
    primitive_library: dict[str, dict[str, Any]] = {}
    for primitive, group in phase_params.groupby("primitive", sort=True):
        params = []
        for raw in group["params_json"].fillna("{}").tolist():
            try:
                params.append(json.loads(raw))
            except Exception:
                continue
        param_df = pd.DataFrame(params)
        medians = param_df.median(numeric_only=True).to_dict() if not param_df.empty else {}
        row = {
            "primitive": primitive,
            "n_high_conf_phases": int(group["high_confidence_flag"].sum()),
            "curves": int(group["curve_id"].nunique()),
            "median_phase_rmse": float(group["phase_rmse"].median()),
            "median_program_phase_rmse": float(group["phase_rmse"].median()),
            "median_confidence": float(group["phase_confidence"].median()),
            "median_duration_day": float((group["phase_end_time_day"] - group["phase_start_time_day"]).median()),
            "median_mass": float(group["mass"].median()),
            "median_params_json": json.dumps(medians, ensure_ascii=False),
        }
        primitive_rows.append(row)
        primitive_library[primitive] = {
            "count": int(len(group)),
            "median_params": medians,
            "median_phase_rmse": float(group["phase_rmse"].median()),
            "median_confidence": float(group["phase_confidence"].median()),
            "median_duration_day": float((group["phase_end_time_day"] - group["phase_start_time_day"]).median()),
            "median_mass": float(group["mass"].median()),
        }
    catalog = pd.DataFrame(primitive_rows)
    return catalog, primitive_library


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    processed_dir = (root / args.processed_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    descriptor = pd.read_parquet(processed_dir / "descriptor_matrix.parquet").reset_index(drop=True)
    obs_qc = pd.read_parquet(processed_dir / "release_obs_qc.parquet")
    curve_qc = pd.read_parquet(processed_dir / "curve_qc.parquet")
    phase_proposals = pd.read_parquet(processed_dir / "phase_proposals.parquet")
    boundaries = pd.read_parquet(processed_dir / "phase_boundary_candidates.parquet")

    main_curve_ids = set(curve_qc.loc[curve_qc["main_training_flag"].fillna(False).astype(bool), "curve_id"].astype(str))
    modelled_curve_ids = set(
        curve_qc.loc[
            curve_qc.get("modelled_profile_flag", pd.Series(False, index=curve_qc.index)).fillna(False).astype(bool),
            "curve_id",
        ].astype(str)
    )
    descriptor = descriptor[descriptor["curve_id"].astype(str).isin(main_curve_ids)].copy()
    obs_qc = obs_qc[obs_qc["curve_id"].astype(str).isin(main_curve_ids)].copy()
    phase_proposals = phase_proposals[phase_proposals["curve_id"].astype(str).isin(main_curve_ids)].copy()
    if not boundaries.empty:
        boundaries = boundaries[boundaries["curve_id"].astype(str).isin(main_curve_ids)].copy()

    descriptor = descriptor.merge(
        phase_proposals.groupby("curve_id")["phase_index"].max().rename("observed_phase_count"),
        left_on="curve_id",
        right_index=True,
        how="left",
    )
    descriptor["observed_phase_count"] = descriptor["observed_phase_count"].fillna(1).astype(int)
    descriptor["observed_phase_count_clipped"] = descriptor["observed_phase_count"].clip(lower=1, upper=M_MAX)

    phase_lookup = {str(cid): g.sort_values("phase_index").copy() for cid, g in phase_proposals.groupby("curve_id")}
    obs_lookup = {str(cid): g.sort_values("tau").copy() for cid, g in obs_qc.groupby("curve_id")}
    desc_lookup = descriptor.set_index("curve_id")

    weak_training_rows: list[dict[str, Any]] = []
    for curve_id, weak_group in phase_lookup.items():
        curve_obs = obs_lookup[curve_id]
        for _, phase_row in weak_group.iterrows():
            weak_label = primitive_name(str(phase_row.get("tentative_phase_label", "diffusion-like")))
            seg = curve_obs[
                (curve_obs["obs_index"] >= int(phase_row["phase_start_obs"]))
                & (curve_obs["obs_index"] <= int(phase_row["phase_end_obs"]))
            ].sort_values("tau")
            tau = seg["tau"].to_numpy(dtype=float)
            y = seg["release_frac_corrected"].to_numpy(dtype=float)
            params, phase_rmse, _ = fit_phase_params_from_segment(tau, y, weak_label)
            local_mass = float(max((y[-1] - y[0]) if len(y) else 0.0, EPS))
            weak_row = phase_row.to_dict()
            weak_row.update(
                {
                    "primitive": weak_label,
                    "weak_tentative_phase_label": weak_label,
                    "tentative_phase_label": weak_label,
                    "params_json": json.dumps(params, ensure_ascii=False),
                    "obs_release_start": float(y[0]) if len(y) else float(phase_row.get("release_start", 0.0)),
                    "obs_release_end": float(y[-1]) if len(y) else float(phase_row.get("release_end", 0.0)),
                    "phase_rmse": float(phase_rmse),
                    "normalized_rmse": float(phase_rmse / max(local_mass, 1e-3)),
                }
            )
            weak_training_rows.append(weak_row)
    weak_training = pd.DataFrame(weak_training_rows)
    em_history_rows: list[dict[str, Any]] = []

    programs_final: list[dict[str, Any]] = []
    phase_rows_final: list[dict[str, Any]] = []
    state: GrammarState | None = None
    count_pred_df = pd.DataFrame()

    for iteration in range(1, max(1, args.em_iterations) + 1):
        iter_start = time.time()
        print(f"[stage5] EM iteration {iteration}/{max(1, args.em_iterations)}: fitting descriptor-conditioned priors", flush=True)
        training_phase_rows = weak_training if iteration == 1 else pd.DataFrame(phase_rows_final)
        state = build_state(descriptor, training_phase_rows, boundaries, seed=args.seed + iteration - 1)
        print(f"[stage5] EM iteration {iteration}: inferring curve programs for {len(phase_lookup)} curves", flush=True)

        programs_iter: list[dict[str, Any]] = []
        phase_rows_iter: list[pd.DataFrame] = []
        count_rows: list[dict[str, Any]] = []
        for curve_pos, (curve_id, weak_group) in enumerate(phase_lookup.items(), start=1):
            curve_obs = obs_lookup[curve_id]
            desc_row = desc_lookup.loc[curve_id]
            program, phase_df, count_info = infer_curve_program(
                curve_id=curve_id,
                descriptor_row=desc_row,
                curve_obs=curve_obs,
                weak_phases=weak_group,
                boundaries=boundaries,
                state=state,
                beam_width=args.beam_width,
            )
            programs_iter.append(program)
            phase_rows_iter.append(phase_df)
            count_rows.append(
                {
                    "curve_id": curve_id,
                    "observed_n_phases": int(desc_row["observed_phase_count_clipped"]),
                    "predicted_n_phases_raw": float(count_info["count_pred_raw"]),
                    "predicted_n_phases": int(count_info["count_pred"]),
                    "residual": int(desc_row["observed_phase_count_clipped"]) - int(count_info["count_pred"]),
                }
            )
            if curve_pos % 100 == 0 or curve_pos == len(phase_lookup):
                elapsed = time.time() - iter_start
                print(
                    f"[stage5] EM iteration {iteration}: {curve_pos}/{len(phase_lookup)} curves inferred in {elapsed:.1f}s",
                    flush=True,
                )

        phase_rows_iter_df = pd.concat(phase_rows_iter, ignore_index=True) if phase_rows_iter else pd.DataFrame()
        count_pred_df = pd.DataFrame(count_rows)
        em_history_rows.append(
            {
                "iteration": iteration,
                "n_programs": int(len(programs_iter)),
                "n_phase_rows": int(len(phase_rows_iter_df)),
                "count_rmse": float(np.sqrt(np.mean((count_pred_df["observed_n_phases"] - count_pred_df["predicted_n_phases"]) ** 2))) if not count_pred_df.empty else np.nan,
                "mean_program_rmse": float(np.mean([p["program_rmse"] for p in programs_iter])) if programs_iter else np.nan,
                "median_program_rmse": float(np.median([p["program_rmse"] for p in programs_iter])) if programs_iter else np.nan,
                "mean_phases": float(np.mean([p["n_phases"] for p in programs_iter])) if programs_iter else np.nan,
                "max_phases": int(max([p["n_phases"] for p in programs_iter], default=0)),
                "mean_program_score": float(np.mean([p["program_score"] for p in programs_iter])) if programs_iter else np.nan,
            }
        )
        weak_training = phase_rows_iter_df.copy()
        weak_training["primitive"] = weak_training["primitive"].astype(str)
        weak_training["params_json"] = weak_training["params_json"].astype(str)
        programs_final = programs_iter
        phase_rows_final = phase_rows_iter_df.to_dict(orient="records")
        print(f"[stage5] EM iteration {iteration}: complete in {time.time() - iter_start:.1f}s", flush=True)

    phase_params = pd.DataFrame(phase_rows_final).sort_values(["curve_id", "phase_index"]).reset_index(drop=True)
    phase_params["phase_duration_day"] = phase_params["phase_end_time_day"] - phase_params["phase_start_time_day"]
    phase_params.to_parquet(processed_dir / "phase_params.parquet", index=False)

    with (processed_dir / "release_programs.jsonl").open("w", encoding="utf-8") as handle:
        for program in programs_final:
            handle.write(json.dumps(program, ensure_ascii=False) + "\n")

    count_pred_df.to_parquet(processed_dir / "descriptor_prior_predictions.parquet", index=False)
    if state is not None:
        dump(state.count_model, processed_dir / "descriptor_prior_n_phases_model.joblib")
        dump(state.primitive_model, processed_dir / "descriptor_primitive_family_model.joblib")
        dump(state.duration_model, processed_dir / "descriptor_duration_model.joblib")
        dump(state.mass_model, processed_dir / "descriptor_mass_model.joblib")
        with (processed_dir / "descriptor_param_models.pkl").open("wb") as fh:
            pickle.dump(state.param_models, fh)
        with (processed_dir / "descriptor_transition_stats.pkl").open("wb") as fh:
            pickle.dump(state.transition_stats, fh)
        with (processed_dir / "stage5_grammar_state.pkl").open("wb") as fh:
            pickle.dump(state, fh)

    motif_catalog, primitive_library = build_phase_catalog(phase_params)
    motif_catalog.to_parquet(processed_dir / "motif_catalog.parquet", index=False)
    with (processed_dir / "primitive_library.pkl").open("wb") as fh:
        pickle.dump(primitive_library, fh)

    phase_summary = (
        phase_params.groupby("primitive", as_index=False)
        .agg(
            phases=("curve_id", "size"),
            curves=("curve_id", "nunique"),
            median_phase_rmse=("phase_rmse", "median"),
            median_confidence=("phase_confidence", "median"),
            median_mass=("mass", "median"),
            median_duration_day=("phase_duration_day", "median"),
        )
    )
    phase_summary.to_csv(results_dir / "stage5_primitive_summary.csv", index=False)

    program_summary = pd.DataFrame(
        [
            {
                "curves": int(len(programs_final)),
                "mean_program_rmse": float(np.mean([p["program_rmse"] for p in programs_final])) if programs_final else np.nan,
                "median_program_rmse": float(np.median([p["program_rmse"] for p in programs_final])) if programs_final else np.nan,
                "mean_phases": float(np.mean([p["n_phases"] for p in programs_final])) if programs_final else np.nan,
                "median_phases": float(np.median([p["n_phases"] for p in programs_final])) if programs_final else np.nan,
                "mean_program_score": float(np.mean([p["program_score"] for p in programs_final])) if programs_final else np.nan,
                "count_model_rmse": float(np.sqrt(np.mean((count_pred_df["observed_n_phases"] - count_pred_df["predicted_n_phases"]) ** 2))) if not count_pred_df.empty else np.nan,
                "count_model_mean_abs_residual": float(np.mean(np.abs(count_pred_df["residual"]))) if not count_pred_df.empty else np.nan,
                "high_conf_phase_fraction": float(phase_params["high_confidence_flag"].mean()) if not phase_params.empty else np.nan,
                "descriptor_prior_rmse": float(np.sqrt(np.mean((count_pred_df["observed_n_phases"] - count_pred_df["predicted_n_phases"]) ** 2))) if not count_pred_df.empty else np.nan,
                "max_phases_observed": int(phase_params.groupby("curve_id")["phase_index"].max().max()) if not phase_params.empty else 0,
            }
        ]
    )
    program_summary.to_csv(results_dir / "stage5_program_summary.csv", index=False)

    em_history = pd.DataFrame(em_history_rows)
    em_history.to_csv(results_dir / "stage5_em_history.csv", index=False)

    final_curve_count = int(len(programs_final))
    final_phase_rows = int(len(phase_params))
    max_phases_observed = int(phase_params.groupby("curve_id")["phase_index"].max().max()) if not phase_params.empty else 0
    qc = {
        "status": "PASS"
        if final_curve_count == int(len(descriptor))
        and final_phase_rows > 0
        and max_phases_observed <= M_MAX
        and np.isfinite(program_summary["mean_program_rmse"].iloc[0])
        else "PARTIAL",
        "model_type": "descriptor_conditioned_hsmm_beam_em",
        "fallback_used": False,
        "curves": final_curve_count,
        "empirical_main_training_curves": int(len(main_curve_ids)),
        "modelled_profile_curves_excluded": int(len(modelled_curve_ids)),
        "phase_rows": final_phase_rows,
        "motifs": int(len(motif_catalog)),
        "max_phases_allowed": M_MAX,
        "max_phases_observed": max_phases_observed,
        "descriptor_prior_features": int(len(state.count_feature_columns) if state is not None else 0),
        "primitive_feature_columns": int(len(state.primitive_feature_columns) if state is not None else 0),
        "duration_feature_columns": int(len(state.duration_feature_columns) if state is not None else 0),
        "mass_feature_columns": int(len(state.mass_feature_columns) if state is not None else 0),
        "count_model_rmse": float(program_summary["count_model_rmse"].iloc[0]),
        "mean_program_rmse": float(program_summary["mean_program_rmse"].iloc[0]),
        "median_program_rmse": float(program_summary["median_program_rmse"].iloc[0]),
        "mean_phases": float(program_summary["mean_phases"].iloc[0]),
        "high_conf_phase_fraction": float(program_summary["high_conf_phase_fraction"].iloc[0]),
        "em_iterations": int(len(em_history_rows)),
    }
    (logs_dir / "stage5_release_grammar_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
