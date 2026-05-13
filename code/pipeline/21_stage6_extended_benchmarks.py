#!/usr/bin/env python3
"""Stage 6 extended baseline suite required by proposal.md.

    The Stage 6 main script separates oracle skeleton reconstruction,
boundary-only oracle, and true inductive prediction. This extension adds the
remaining proposal-specified families: classical kinetics, boosted trees, MLP,
continuous-time neural baselines, segmented changepoint fits, and LAI-to-oral
adaptation controls. The release-grammar row retained here is explicitly the
oracle skeleton + mass reconstruction protocol because it uses test-derived
phase boundaries and phase masses.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeWarning, curve_fit
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from release_program_utils import normalize_u, primitive_shape


RNG_SEED = 20260511
EPS = 1e-9
CLASSICAL_FAMILIES = [
    "zero_order",
    "first_order",
    "higuchi",
    "korsmeyer_peppas",
    "weibull",
    "gompertz",
    "biexponential",
    "logistic",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--neural-epochs", type=int, default=80)
    return parser.parse_args()


def curve_metrics(y_true: np.ndarray, y_pred: np.ndarray, time_day: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), -0.05, 1.2)
    time_day = np.asarray(time_day, dtype=float)
    order = np.argsort(time_day)
    y_true = y_true[order]
    y_pred = y_pred[order]
    time_day = time_day[order]
    diff = y_true - y_pred
    rmse = float(np.sqrt(np.mean(diff**2)))
    mae = float(np.mean(np.abs(diff)))
    if len(y_true) > 1 and float(np.nanvar(y_true)) > EPS:
        r2 = float(r2_score(y_true, y_pred))
    else:
        r2 = np.nan
    if len(time_day) > 1:
        auc_error = float(np.trapz(np.abs(diff), time_day) / max(time_day[-1] - time_day[0], EPS))
    else:
        auc_error = mae
    if len(time_day) >= 4:
        early_cut = max(float(np.nanmin(time_day)) + 1.0, float(np.nanquantile(time_day, 0.10)))
        late_cut = float(np.nanquantile(time_day, 0.75))
        early_mask = time_day <= early_cut
        late_mask = time_day >= late_cut
    else:
        early_mask = np.arange(len(time_day)) < max(1, len(time_day) // 3)
        late_mask = np.arange(len(time_day)) >= max(0, len(time_day) - max(1, len(time_day) // 3))
    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "area_between_curves": auc_error,
        "early_window_rmse": float(np.sqrt(np.mean(diff[early_mask] ** 2))) if np.any(early_mask) else np.nan,
        "late_window_rmse": float(np.sqrt(np.mean(diff[late_mask] ** 2))) if np.any(late_mask) else np.nan,
        "n_points": int(len(y_true)),
    }


def aggregate_curve_rows(rows: list[dict[str, object]]) -> dict[str, float]:
    df = pd.DataFrame(rows)
    if df.empty:
        return {
            "n_curves": 0,
            "rmse_median": np.nan,
            "mae_median": np.nan,
            "r2_median": np.nan,
            "area_between_curves_median": np.nan,
            "early_window_rmse_median": np.nan,
            "late_window_rmse_median": np.nan,
        }
    return {
        "n_curves": int(df["curve_id"].nunique()),
        "rmse_median": float(df["rmse"].median()),
        "mae_median": float(df["mae"].median()),
        "r2_median": float(df["r2"].median(skipna=True)),
        "area_between_curves_median": float(df["area_between_curves"].median()),
        "early_window_rmse_median": float(df["early_window_rmse"].median()),
        "late_window_rmse_median": float(df["late_window_rmse"].median()),
    }


def load_splits(processed_dir: Path) -> list[dict[str, object]]:
    assignments = pd.read_parquet(processed_dir / "stage6_split_assignments.parquet")
    splits = []
    for (split_name, fold_id), group in assignments.groupby(["split_name", "fold_id"], sort=True):
        train_ids = group.loc[group["role"].eq("train"), "curve_id"].astype(str).tolist()
        test_ids = group.loc[group["role"].eq("test"), "curve_id"].astype(str).tolist()
        splits.append({"split_name": split_name, "fold_id": int(fold_id), "train": train_ids, "test": test_ids})
    return splits


def descriptor_feature_frame(descriptor: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    exclude = {
        "study_id",
        "formulation_index",
        "experimental_index",
        "n_points",
        "time_min",
        "time_max",
        "release_min",
        "release_max",
        "label_match_flag",
    }
    numeric_cols = [c for c in descriptor.select_dtypes(include=[np.number, "bool"]).columns if c not in exclude]
    frame = descriptor[["curve_id", "source_id"] + numeric_cols].copy()
    frame = frame.rename(columns={c: f"desc__{c}" for c in numeric_cols})
    return frame.drop_duplicates("curve_id"), [f"desc__{c}" for c in numeric_cols]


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
    allowed = {"burst", "lag/hold", "diffusion-like", "near-zero-order", "accelerating/erosion-like", "tail/plateau"}
    return label if label in allowed else "diffusion-like"


def predict_grammar_curve(curve_obs: pd.DataFrame, curve_phases: pd.DataFrame, library: dict[str, dict[str, float]]) -> np.ndarray:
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
        shape = primitive_shape(fam, u, library.get(fam, {}))
        y_hat[mask] = y0 + mass * shape
    return y_hat


def fit_curve_family(t: np.ndarray, y: np.ndarray, family: str, t_eval: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, float], bool]:
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if t_eval is None:
        t_eval = t.copy()
    t_eval = np.asarray(t_eval, dtype=float)
    t0 = float(np.nanmin(t))
    x = np.maximum(t - t0, 0.0)
    span = float(max(np.nanmax(x), EPS))
    x = x / span
    x_eval = np.maximum(t_eval - t0, 0.0) / span
    y_clip = np.clip(y, 0.0, 1.2)

    def zero_order(xv, a, k):
        return a + k * xv

    def first_order(xv, ymax, k, base):
        return base + (ymax - base) * (1.0 - np.exp(-k * xv))

    def higuchi(xv, a, k):
        return a + k * np.sqrt(np.maximum(xv, 0.0))

    def korsmeyer(xv, a, k, n):
        return a + k * np.power(np.maximum(xv, 1e-6), n)

    def weibull(xv, ymax, tau, beta, base):
        return base + (ymax - base) * (1.0 - np.exp(-np.power(np.maximum(xv, 0.0) / max(tau, 1e-6), beta)))

    def gompertz(xv, ymax, a, b):
        return ymax * np.exp(-a * np.exp(-b * xv))

    def biexponential(xv, ymax, w, k1, k2, base):
        return base + (ymax - base) * (1.0 - w * np.exp(-k1 * xv) - (1.0 - w) * np.exp(-k2 * xv))

    def logistic(xv, ymax, k, mid, base):
        return base + (ymax - base) / (1.0 + np.exp(-k * (xv - mid)))

    funcs: dict[str, tuple[Callable, list[float], tuple[list[float], list[float]]]] = {
        "zero_order": (zero_order, [float(y_clip[0]), float(y_clip[-1] - y_clip[0])], ([-0.1, -0.5], [1.2, 1.5])),
        "first_order": (first_order, [float(max(y_clip[-1], 0.5)), 2.0, float(y_clip[0])], ([0.0, 0.01, -0.1], [1.2, 20.0, 1.0])),
        "higuchi": (higuchi, [float(y_clip[0]), float(y_clip[-1] - y_clip[0])], ([-0.1, -0.5], [1.0, 1.5])),
        "korsmeyer_peppas": (korsmeyer, [float(y_clip[0]), float(y_clip[-1] - y_clip[0]), 0.6], ([-0.1, -0.5, 0.05], [1.0, 1.5, 5.0])),
        "weibull": (weibull, [float(max(y_clip[-1], 0.5)), 0.5, 1.0, float(y_clip[0])], ([0.0, 0.02, 0.05, -0.1], [1.2, 5.0, 8.0, 1.0])),
        "gompertz": (gompertz, [float(max(y_clip[-1], 0.5)), 3.0, 3.0], ([0.0, 0.01, 0.01], [1.2, 20.0, 20.0])),
        "biexponential": (biexponential, [float(max(y_clip[-1], 0.5)), 0.5, 1.0, 5.0, float(y_clip[0])], ([0.0, 0.0, 0.01, 0.01, -0.1], [1.2, 1.0, 30.0, 30.0, 1.0])),
        "logistic": (logistic, [float(max(y_clip[-1], 0.5)), 5.0, 0.5, float(y_clip[0])], ([0.0, 0.01, -2.0, -0.1], [1.2, 50.0, 2.0, 1.0])),
    }
    func, p0, bounds = funcs[family]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            popt, _ = curve_fit(func, x, y_clip, p0=p0, bounds=bounds, maxfev=20000)
        pred = np.clip(func(x_eval, *popt), -0.05, 1.2)
        params = {f"p{i}": float(v) for i, v in enumerate(popt)}
        return pred, params, True
    except Exception:
        pred = np.interp(x_eval, [0.0, 1.0], [float(y_clip[0]), float(y_clip[-1])])
        return pred, {}, False


def precompute_classical(obs_lookup: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for curve_id, curve_obs in obs_lookup.items():
        curve_obs = curve_obs.sort_values(["time_day", "obs_index"])
        if len(curve_obs) < 6:
            continue
        split_idx = max(3, int(math.ceil(0.7 * len(curve_obs))))
        train = curve_obs.iloc[:split_idx].copy()
        holdout = curve_obs.iloc[split_idx:].copy()
        if holdout.empty:
            continue
        for family in CLASSICAL_FAMILIES:
            hold_pred, params, converged = fit_curve_family(
                train["time_day"].to_numpy(dtype=float),
                train["release_frac_corrected"].to_numpy(dtype=float),
                family,
                t_eval=holdout["time_day"].to_numpy(dtype=float),
            )
            metric = curve_metrics(
                holdout["release_frac_corrected"].to_numpy(dtype=float),
                hold_pred,
                holdout["time_day"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "curve_id": curve_id,
                    "method": f"classical_{family}",
                    "baseline_family": "classical_kinetics",
                    "evaluation_protocol": "within_curve_70_30_forecast_train_only_fit",
                    "converged": bool(converged),
                    "params_json": json.dumps(params, ensure_ascii=False),
                    **metric,
                }
            )
        family_rows = [r for r in rows if r["curve_id"] == curve_id and str(r["method"]).startswith("classical_")]
        if family_rows:
            best = min(family_rows, key=lambda r: float(r["rmse"]))
            rows.append({**best, "method": "classical_best_kinetics"})
    return pd.DataFrame(rows)


def fit_curve_family_transductive(t: np.ndarray, y: np.ndarray, family: str) -> tuple[np.ndarray, dict[str, float], bool]:
    return fit_curve_family(t, y, family, t_eval=t)


def precompute_segmented(obs_lookup: dict[str, pd.DataFrame], phase_lookup: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for curve_id, curve_obs in obs_lookup.items():
        if curve_id not in phase_lookup:
            continue
        curve_obs = curve_obs.sort_values(["obs_index"]).copy()
        phases = phase_lookup[curve_id].sort_values("phase_index").copy()
        obs_index = curve_obs["obs_index"].to_numpy(dtype=int)
        for mode in ["linear", "weibull_best"]:
            y_pred = np.zeros(len(curve_obs), dtype=float)
            for phase in phases.itertuples(index=False):
                mask = (obs_index >= int(phase.phase_start_obs)) & (obs_index <= int(phase.phase_end_obs))
                seg = curve_obs.loc[mask].copy()
                if seg.empty:
                    continue
                t = seg["time_day"].to_numpy(dtype=float)
                y = seg["release_frac_corrected"].to_numpy(dtype=float)
                if mode == "linear" or len(seg) <= 3:
                    pred = np.interp(t, [float(t[0]), float(t[-1])], [float(y[0]), float(y[-1])])
                else:
                    pred, _, _ = fit_curve_family(t, y, "weibull")
                    linear = np.interp(t, [float(t[0]), float(t[-1])], [float(y[0]), float(y[-1])])
                    if np.mean((y - linear) ** 2) < np.mean((y - pred) ** 2):
                        pred = linear
                y_pred[mask] = pred
            metric = curve_metrics(
                curve_obs["release_frac_corrected"].to_numpy(dtype=float),
                y_pred,
                curve_obs["time_day"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "curve_id": curve_id,
                    "method": f"segmented_changepoint_{mode}",
                    "baseline_family": "segmented_baseline",
                    "evaluation_protocol": "transductive_changepoint_segment_fit_no_descriptor_prior",
                    **metric,
                }
            )
    return pd.DataFrame(rows)


def build_pointwise_data(obs_qc: pd.DataFrame, descriptor_features: pd.DataFrame, feature_cols: list[str], train_ids: list[str], test_ids: list[str]) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    train_obs = obs_qc[obs_qc["curve_id"].isin(train_ids)].merge(descriptor_features, on=["curve_id", "source_id"], how="left")
    test_obs = obs_qc[obs_qc["curve_id"].isin(test_ids)].merge(descriptor_features, on=["curve_id", "source_id"], how="left")
    cols = ["tau", "time_day"] + feature_cols + ["source_id"]
    train_X = pd.get_dummies(train_obs[cols], columns=["source_id"], dummy_na=True)
    test_X = pd.get_dummies(test_obs[cols], columns=["source_id"], dummy_na=True)
    train_X = train_X.dropna(axis=1, how="all")
    test_X = test_X.reindex(columns=train_X.columns, fill_value=0)
    return train_X, train_obs["release_frac_corrected"], test_X, test_obs


def pointwise_models(seed: int) -> dict[str, object]:
    models: dict[str, object] = {
        "random_forest_pointwise": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("rf", RandomForestRegressor(n_estimators=120, random_state=seed, n_jobs=1))]),
        "mlp_drugnet_style": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", StandardScaler()), ("mlp", MLPRegressor(hidden_layer_sizes=(96, 48), activation="relu", alpha=1e-4, learning_rate_init=1e-3, max_iter=180, random_state=seed, early_stopping=True))]),
        "hist_gradient_boosting_tree": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("hgb", HistGradientBoostingRegressor(max_iter=180, learning_rate=0.06, max_leaf_nodes=31, random_state=seed))]),
        "xgboost_lightgbm_style_tree": Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("hgb", HistGradientBoostingRegressor(max_iter=220, learning_rate=0.045, l2_regularization=1e-3, max_leaf_nodes=31, random_state=seed + 1))]),
    }
    return models


def evaluate_pointwise_methods(obs_qc: pd.DataFrame, descriptor_features: pd.DataFrame, feature_cols: list[str], split: dict[str, object], seed: int) -> list[dict[str, object]]:
    train_ids = list(split["train"])
    test_ids = list(split["test"])
    if not train_ids or not test_ids:
        return []
    train_X, train_y, test_X, test_obs = build_pointwise_data(obs_qc, descriptor_features, feature_cols, train_ids, test_ids)
    rows = []
    for method, model in pointwise_models(seed).items():
        try:
            model.fit(train_X, train_y)
            pred = np.clip(model.predict(test_X), -0.05, 1.2)
        except Exception as exc:
            rows.append(
                {
                    "split_name": split["split_name"],
                    "fold_id": split["fold_id"],
                    "method": method,
                    "baseline_family": "pointwise_ml",
                    "evaluation_protocol": "curve_grouped_zero_shot_pointwise",
                    "status": "failed",
                    "note": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        for curve_id, g in test_obs.assign(pred=pred).groupby("curve_id"):
            g = g.sort_values(["time_day", "obs_index"])
            metric = curve_metrics(g["release_frac_corrected"].to_numpy(dtype=float), g["pred"].to_numpy(dtype=float), g["time_day"].to_numpy(dtype=float))
            rows.append(
                {
                    "split_name": split["split_name"],
                    "fold_id": split["fold_id"],
                    "curve_id": curve_id,
                    "method": method,
                    "baseline_family": "pointwise_ml",
                    "evaluation_protocol": "curve_grouped_zero_shot_pointwise",
                    "status": "ok",
                    **metric,
                }
            )
    return rows


class NeuralRateModel:
    def __init__(self, n_features: int, seed: int, epochs: int) -> None:
        import torch

        torch.manual_seed(seed)
        self.torch = torch
        self.epochs = epochs
        self.model = torch.nn.Sequential(
            torch.nn.Linear(n_features + 2, 64),
            torch.nn.Tanh(),
            torch.nn.Linear(64, 32),
            torch.nn.Tanh(),
            torch.nn.Linear(32, 1),
        )
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)

    def fit(self, X_desc: np.ndarray, transitions: pd.DataFrame) -> None:
        torch = self.torch
        desc = self.imputer.fit_transform(X_desc)
        desc = self.scaler.fit_transform(desc)
        desc_by_idx = {idx: desc[idx] for idx in range(desc.shape[0])}
        xs = []
        ys = []
        for row in transitions.itertuples(index=False):
            d = desc_by_idx[int(row.desc_index)]
            xs.append(np.r_[float(row.u_prev), float(row.y_prev), d])
            ys.append(float(row.rate_target))
        if not xs:
            return
        X = torch.tensor(np.asarray(xs, dtype=np.float32))
        y = torch.tensor(np.asarray(ys, dtype=np.float32)).reshape(-1, 1)
        opt = torch.optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        loss_fn = torch.nn.SmoothL1Loss()
        for _ in range(self.epochs):
            opt.zero_grad()
            pred = torch.nn.functional.softplus(self.model(X))
            loss = loss_fn(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            opt.step()

    def predict_curve(self, desc_row: np.ndarray, u_grid: np.ndarray) -> np.ndarray:
        torch = self.torch
        desc = self.scaler.transform(self.imputer.transform(desc_row.reshape(1, -1))).astype(np.float32)
        desc_t = torch.tensor(desc, dtype=torch.float32)
        u = np.asarray(u_grid, dtype=float)
        if len(u) == 0:
            return np.array([], dtype=float)
        y_values = [0.0]
        with torch.no_grad():
            current_y = torch.tensor([[0.0]], dtype=torch.float32)
            prev_u = float(u[0])
            for next_u in u[1:]:
                du = max(float(next_u) - prev_u, 0.0)
                inp = torch.cat([torch.tensor([[prev_u]], dtype=torch.float32), current_y, desc_t], dim=1)
                rate = torch.nn.functional.softplus(self.model(inp))
                current_y = torch.clamp(current_y + float(du) * rate, 0.0, 1.2)
                y_values.append(float(current_y.item()))
                prev_u = float(next_u)
        return np.clip(np.asarray(y_values, dtype=float), 0.0, 1.2)


def build_transition_table(obs_qc: pd.DataFrame, descriptor_features: pd.DataFrame, feature_cols: list[str], train_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    desc = descriptor_features[descriptor_features["curve_id"].isin(train_ids)].copy().reset_index(drop=True)
    desc["desc_index"] = np.arange(len(desc))
    desc_map = desc.set_index("curve_id")["desc_index"].to_dict()
    rows = []
    for curve_id, g in obs_qc[obs_qc["curve_id"].isin(train_ids)].groupby("curve_id"):
        if curve_id not in desc_map:
            continue
        g = g.sort_values(["tau", "obs_index"]).copy()
        tau = g["tau"].to_numpy(dtype=float)
        y = g["release_frac_corrected"].to_numpy(dtype=float)
        u = normalize_u(tau)
        for i in range(len(g) - 1):
            du = float(u[i + 1] - u[i])
            if du <= 1e-6:
                continue
            dy = max(float(y[i + 1] - y[i]), 0.0)
            rows.append(
                {
                    "curve_id": curve_id,
                    "desc_index": int(desc_map[curve_id]),
                    "u_prev": float(u[i]),
                    "u_next": float(u[i + 1]),
                    "du": du,
                    "y_prev": float(y[i]),
                    "y_next": float(y[i + 1]),
                    "rate_target": float(np.clip(dy / du, 0.0, 8.0)),
                }
            )
    return pd.DataFrame(rows), desc, feature_cols


def evaluate_neural_ode(obs_qc: pd.DataFrame, descriptor_features: pd.DataFrame, feature_cols: list[str], split: dict[str, object], seed: int, epochs: int) -> list[dict[str, object]]:
    train_ids = list(split["train"])
    test_ids = list(split["test"])
    if not train_ids or not test_ids:
        return []
    transitions, desc_train, _ = build_transition_table(obs_qc, descriptor_features, feature_cols, train_ids)
    rows: list[dict[str, object]] = []
    if transitions.empty or desc_train.empty:
        return rows
    model = NeuralRateModel(len(feature_cols), seed=seed, epochs=epochs)
    model.fit(desc_train[feature_cols].to_numpy(dtype=float), transitions)
    test_desc = descriptor_features[descriptor_features["curve_id"].isin(test_ids)].drop_duplicates("curve_id").set_index("curve_id")
    for curve_id, g in obs_qc[obs_qc["curve_id"].isin(test_ids)].groupby("curve_id"):
        if curve_id not in test_desc.index:
            continue
        g = g.sort_values(["tau", "obs_index"]).copy()
        u = normalize_u(g["tau"].to_numpy(dtype=float))
        pred = model.predict_curve(test_desc.loc[curve_id, feature_cols].to_numpy(dtype=float), u)
        metric = curve_metrics(g["release_frac_corrected"].to_numpy(dtype=float), pred, g["time_day"].to_numpy(dtype=float))
        rows.append(
            {
                "split_name": split["split_name"],
                "fold_id": split["fold_id"],
                "curve_id": curve_id,
                "method": "neural_ode_euler_derivative",
                "baseline_family": "continuous_time_black_box",
                "evaluation_protocol": "curve_grouped_zero_shot_neural_ode",
                "status": "ok",
                **metric,
            }
        )
    return rows


def evaluate_ode_rnn_proxy(obs_qc: pd.DataFrame, descriptor_features: pd.DataFrame, feature_cols: list[str], split: dict[str, object], seed: int) -> list[dict[str, object]]:
    train_ids = list(split["train"])
    test_ids = list(split["test"])
    transitions, desc_train, _ = build_transition_table(obs_qc, descriptor_features, feature_cols, train_ids)
    if transitions.empty or desc_train.empty:
        return []
    desc_values = desc_train[feature_cols].to_numpy(dtype=float)
    trans = transitions.merge(desc_train[["curve_id", "desc_index"] + feature_cols], on=["curve_id", "desc_index"], how="left")
    train_X = trans[["u_prev", "u_next", "du", "y_prev"] + feature_cols]
    train_y = trans["y_next"].clip(0.0, 1.2)
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(80, 40), max_iter=180, random_state=seed, early_stopping=True, alpha=1e-4)),
        ]
    )
    model.fit(train_X, train_y)
    del desc_values
    test_desc = descriptor_features[descriptor_features["curve_id"].isin(test_ids)].drop_duplicates("curve_id").set_index("curve_id")
    rows = []
    for curve_id, g in obs_qc[obs_qc["curve_id"].isin(test_ids)].groupby("curve_id"):
        if curve_id not in test_desc.index:
            continue
        g = g.sort_values(["tau", "obs_index"]).copy()
        u = normalize_u(g["tau"].to_numpy(dtype=float))
        y_pred = [0.0]
        for i in range(len(g) - 1):
            row = {"u_prev": float(u[i]), "u_next": float(u[i + 1]), "du": float(max(u[i + 1] - u[i], EPS)), "y_prev": float(y_pred[-1])}
            for col in feature_cols:
                row[col] = test_desc.loc[curve_id, col]
            next_y = float(model.predict(pd.DataFrame([row]))[0])
            y_pred.append(float(np.clip(max(next_y, y_pred[-1]), 0.0, 1.2)))
        metric = curve_metrics(g["release_frac_corrected"].to_numpy(dtype=float), np.asarray(y_pred), g["time_day"].to_numpy(dtype=float))
        rows.append(
            {
                "split_name": split["split_name"],
                "fold_id": split["fold_id"],
                "curve_id": curve_id,
                "method": "ode_rnn_transition_mlp",
                "baseline_family": "continuous_time_black_box",
                "evaluation_protocol": "curve_grouped_zero_shot_irregular_transition_model",
                "status": "ok",
                **metric,
            }
        )
    return rows


def evaluate_grammar_split(obs_lookup: dict[str, pd.DataFrame], phase_lookup: dict[str, pd.DataFrame], phase_params: pd.DataFrame, split: dict[str, object]) -> list[dict[str, object]]:
    train_ids = list(split["train"])
    test_ids = list(split["test"])
    library = fit_primitive_library(phase_params[phase_params["curve_id"].isin(train_ids)])
    rows = []
    for curve_id in test_ids:
        if curve_id not in obs_lookup or curve_id not in phase_lookup:
            continue
        g = obs_lookup[curve_id].sort_values(["tau", "obs_index"]).copy()
        pred = predict_grammar_curve(g, phase_lookup[curve_id], library)
        metric = curve_metrics(g["release_frac_corrected"].to_numpy(dtype=float), pred, g["time_day"].to_numpy(dtype=float))
        rows.append(
            {
                "split_name": split["split_name"],
                "fold_id": split["fold_id"],
                "curve_id": curve_id,
                "method": "release_grammar",
                "baseline_family": "release_program",
                    "evaluation_protocol": "oracle_skeleton_mass_reconstruction_test_boundaries_and_masses",
                "status": "ok",
                **metric,
            }
        )
    return rows


def aggregate_for_splits(curve_level: pd.DataFrame, splits: list[dict[str, object]], method_filter: list[str] | None = None) -> pd.DataFrame:
    rows = []
    for split in splits:
        test_ids = set(split["test"])
        sub = curve_level[curve_level["curve_id"].isin(test_ids)].copy()
        if method_filter is not None:
            sub = sub[sub["method"].isin(method_filter)]
        for (method, family, protocol), group in sub.groupby(["method", "baseline_family", "evaluation_protocol"], dropna=False):
            agg = aggregate_curve_rows(group.to_dict("records"))
            rows.append(
                {
                    "split_name": split["split_name"],
                    "fold_id": split["fold_id"],
                    "method": method,
                    "baseline_family": family,
                    "evaluation_protocol": protocol,
                    "status": "ok" if agg["n_curves"] else "no_test_curves",
                    **agg,
                }
            )
    return pd.DataFrame(rows)


SUMMARY_GROUP_COLS = ["split_name", "fold_id", "method", "baseline_family", "evaluation_protocol"]


def summarize_curve_records(records: list[dict[str, object]]) -> list[dict[str, object]]:
    """Aggregate per-curve rows using syntax compatible with older pandas releases."""
    if not records:
        return []
    df = pd.DataFrame(records)
    if df.empty:
        return []
    rows: list[dict[str, object]] = []
    for keys, group in df.groupby(SUMMARY_GROUP_COLS, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: keys[idx] for idx, col in enumerate(SUMMARY_GROUP_COLS)}
        row.update({"status": "ok", **aggregate_curve_rows(group.to_dict("records"))})
        rows.append(row)
    return rows


def evaluate_cross_system(obs_lookup: dict[str, pd.DataFrame], phase_lookup: dict[str, pd.DataFrame], phase_params: pd.DataFrame, descriptor: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    oral_ids = sorted(descriptor.loc[descriptor["source_id"].isin(["oral_minitablet", "oral_cc_dissolution"]), "curve_id"].astype(str).unique())
    lai_ids = sorted(descriptor.loc[descriptor["source_id"].eq("lai_14"), "curve_id"].astype(str).unique())
    if len(oral_ids) < 4 or not lai_ids:
        return pd.DataFrame(), pd.DataFrame()
    oral_train = oral_ids[::2]
    oral_test = oral_ids[1::2]
    if not oral_test:
        oral_train, oral_test = oral_ids[: len(oral_ids) // 2], oral_ids[len(oral_ids) // 2 :]

    lai_library = fit_primitive_library(phase_params[phase_params["curve_id"].isin(lai_ids)])
    oral_library = fit_primitive_library(phase_params[phase_params["curve_id"].isin(oral_train)])

    curve_rows = []
    adapter_x = []
    adapter_y = []
    for curve_id in oral_train:
        if curve_id not in obs_lookup or curve_id not in phase_lookup:
            continue
        g = obs_lookup[curve_id].sort_values(["tau", "obs_index"])
        pred = predict_grammar_curve(g, phase_lookup[curve_id], lai_library)
        adapter_x.extend(pred.tolist())
        adapter_y.extend(g["release_frac_corrected"].to_numpy(dtype=float).tolist())
    adapter = LinearRegression()
    if adapter_x:
        adapter.fit(np.asarray(adapter_x).reshape(-1, 1), np.asarray(adapter_y, dtype=float))
    else:
        adapter.coef_ = np.asarray([1.0])
        adapter.intercept_ = 0.0

    controls = [
        ("no_adaptation", lai_library, None),
        ("freeze_primitives_fit_head", lai_library, adapter),
        ("full_retrain", oral_library, None),
    ]
    for control, library, head in controls:
        for curve_id in oral_test:
            if curve_id not in obs_lookup or curve_id not in phase_lookup:
                continue
            g = obs_lookup[curve_id].sort_values(["tau", "obs_index"])
            pred = predict_grammar_curve(g, phase_lookup[curve_id], library)
            if head is not None:
                pred = head.predict(np.asarray(pred).reshape(-1, 1))
            pred = np.clip(pred, -0.05, 1.2)
            metric = curve_metrics(g["release_frac_corrected"].to_numpy(dtype=float), pred, g["time_day"].to_numpy(dtype=float))
            curve_rows.append(
                {
                    "split_name": "LAI_to_oral_fewshot",
                    "fold_id": 1,
                    "curve_id": curve_id,
                    "method": control,
                    "baseline_family": "cross_system_release_grammar",
                    "evaluation_protocol": "oral_fewshot_control_same_oral_holdout",
                    "status": "ok",
                    "oral_train_curves": len(oral_train),
                    "oral_test_curves": len(oral_test),
                    **metric,
                }
            )
    curve_df = pd.DataFrame(curve_rows)
    summary_rows = []
    for (method, family, protocol), group in curve_df.groupby(["method", "baseline_family", "evaluation_protocol"], dropna=False):
        summary_rows.append(
            {
                "split_name": "LAI_to_oral_fewshot",
                "fold_id": 1,
                "method": method,
                "baseline_family": family,
                "evaluation_protocol": protocol,
                "status": "ok",
                "oral_train_curves": len(oral_train),
                "oral_test_curves": len(oral_test),
                **aggregate_curve_rows(group.to_dict("records")),
            }
        )
    return pd.DataFrame(summary_rows), curve_df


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
    phase_params = pd.read_parquet(processed_dir / "phase_params.parquet")
    splits = load_splits(processed_dir)

    main_ids = set(curve_qc.loc[curve_qc["main_training_flag"].fillna(False).astype(bool), "curve_id"].astype(str))
    descriptor = descriptor[descriptor["curve_id"].astype(str).isin(main_ids)].copy()
    obs_qc = obs_qc[obs_qc["curve_id"].astype(str).isin(main_ids)].copy()
    phase_proposals = phase_proposals[phase_proposals["curve_id"].astype(str).isin(main_ids)].copy()
    phase_params = phase_params[phase_params["curve_id"].astype(str).isin(main_ids)].copy()
    for split in splits:
        split["train"] = [str(cid) for cid in split["train"] if str(cid) in main_ids]
        split["test"] = [str(cid) for cid in split["test"] if str(cid) in main_ids]
    splits = [split for split in splits if split["train"] and split["test"]]

    obs_lookup = {str(cid): g.sort_values(["tau", "obs_index"]).copy() for cid, g in obs_qc.groupby("curve_id")}
    phase_lookup = {str(cid): g.sort_values("phase_index").copy() for cid, g in phase_proposals.groupby("curve_id")}
    descriptor_features, feature_cols = descriptor_feature_frame(descriptor)

    all_curve_rows: list[dict[str, object]] = []
    split_summary_rows: list[dict[str, object]] = []

    classical = precompute_classical(obs_lookup)
    segmented = precompute_segmented(obs_lookup, phase_lookup)
    static_curve_level = pd.concat([classical, segmented], ignore_index=True, sort=False)
    all_curve_rows.extend(static_curve_level.to_dict("records"))
    split_summary_rows.extend(aggregate_for_splits(static_curve_level, splits).to_dict("records"))

    for split in splits:
        split_summary_rows.extend(summarize_curve_records(evaluate_grammar_split(obs_lookup, phase_lookup, phase_params, split)))
        pointwise_rows = evaluate_pointwise_methods(obs_qc, descriptor_features, feature_cols, split, args.seed)
        all_curve_rows.extend(pointwise_rows)
        if pointwise_rows:
            split_summary_rows.extend(summarize_curve_records([row for row in pointwise_rows if row.get("status") == "ok"]))
        try:
            neural_rows = evaluate_neural_ode(obs_qc, descriptor_features, feature_cols, split, args.seed, args.neural_epochs)
            all_curve_rows.extend(neural_rows)
            if neural_rows:
                split_summary_rows.extend(summarize_curve_records(neural_rows))
        except Exception as exc:
            split_summary_rows.append(
                {
                    "split_name": split["split_name"],
                    "fold_id": split["fold_id"],
                    "method": "neural_ode_euler_derivative",
                    "baseline_family": "continuous_time_black_box",
                    "evaluation_protocol": "curve_grouped_zero_shot_neural_ode",
                    "status": "failed",
                    "note": f"{type(exc).__name__}: {exc}",
                }
            )
        try:
            ode_rnn_rows = evaluate_ode_rnn_proxy(obs_qc, descriptor_features, feature_cols, split, args.seed)
            all_curve_rows.extend(ode_rnn_rows)
            if ode_rnn_rows:
                split_summary_rows.extend(summarize_curve_records(ode_rnn_rows))
        except Exception as exc:
            split_summary_rows.append(
                {
                    "split_name": split["split_name"],
                    "fold_id": split["fold_id"],
                    "method": "ode_rnn_transition_mlp",
                    "baseline_family": "continuous_time_black_box",
                    "evaluation_protocol": "curve_grouped_zero_shot_irregular_transition_model",
                    "status": "failed",
                    "note": f"{type(exc).__name__}: {exc}",
                }
            )

    curve_level_df = pd.DataFrame(all_curve_rows)
    summary_df = pd.DataFrame(split_summary_rows)
    cross_summary, cross_curve = evaluate_cross_system(obs_lookup, phase_lookup, phase_params, descriptor)
    if not cross_summary.empty:
        summary_df = pd.concat([summary_df, cross_summary], ignore_index=True, sort=False)
    if not cross_curve.empty:
        curve_level_df = pd.concat([curve_level_df, cross_curve], ignore_index=True, sort=False)

    summary_df.to_csv(results_dir / "stage6_extended_baselines.csv", index=False)
    curve_level_df.to_parquet(processed_dir / "stage6_extended_curve_metrics.parquet", index=False)
    curve_level_df.to_csv(results_dir / "stage6_extended_curve_metrics.csv", index=False)

    main_mask = summary_df["split_name"].isin(["curve_random", "paper_grouped"])
    ood_mask = summary_df["split_name"].isin(["source_grouped", "drug_grouped", "polymer_grouped", "LAI_to_oral"])
    summary_df.loc[main_mask].to_csv(results_dir / "benchmark_main.csv", index=False)
    summary_df.loc[ood_mask].to_csv(results_dir / "benchmark_ood.csv", index=False)
    cross_summary.to_csv(results_dir / "benchmark_cross_system.csv", index=False)

    expected_methods = {
        "release_grammar",
        "classical_zero_order",
        "classical_first_order",
        "classical_higuchi",
        "classical_korsmeyer_peppas",
        "classical_weibull",
        "classical_gompertz",
        "classical_biexponential",
        "classical_logistic",
        "classical_best_kinetics",
        "random_forest_pointwise",
        "mlp_drugnet_style",
        "hist_gradient_boosting_tree",
        "xgboost_lightgbm_style_tree",
        "neural_ode_euler_derivative",
        "ode_rnn_transition_mlp",
        "segmented_changepoint_linear",
        "segmented_changepoint_weibull_best",
    }
    observed_methods = set(summary_df["method"].dropna().astype(str))
    failed_rows = summary_df[summary_df["status"].astype(str).ne("ok")]
    qc = {
        "status": "PASS" if expected_methods.issubset(observed_methods) and failed_rows.empty and not cross_summary.empty else "PARTIAL",
        "summary_rows": int(len(summary_df)),
        "curve_metric_rows": int(len(curve_level_df)),
        "methods_observed": sorted(observed_methods),
        "missing_expected_methods": sorted(expected_methods - observed_methods),
        "failed_rows": int(len(failed_rows)),
        "cross_system_controls": sorted(cross_summary["method"].astype(str).tolist()) if not cross_summary.empty else [],
        "benchmark_main": str(results_dir / "benchmark_main.csv"),
        "benchmark_ood": str(results_dir / "benchmark_ood.csv"),
        "benchmark_cross_system": str(results_dir / "benchmark_cross_system.csv"),
    }
    (logs_dir / "stage6_extended_benchmark_qc.json").write_text(json.dumps(qc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2, ensure_ascii=False))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
