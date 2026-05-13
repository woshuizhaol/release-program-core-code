#!/usr/bin/env python3
"""Stage 4 curve QC and weakly supervised phase proposals."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.isotonic import IsotonicRegression


RNG_SEED = 20260511


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--max-breakpoints", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=20)
    parser.add_argument("--max-segmentation-points", type=int, default=240)
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    return parser.parse_args()


def curve_fingerprint(group: pd.DataFrame) -> str:
    payload = "|".join(
        f"{row.time_day:.4f}:{row.release_frac:.4f}"
        for row in group.sort_values("time_day")[["time_day", "release_frac"]].itertuples(index=False)
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def isotonic_correct(y: np.ndarray) -> tuple[np.ndarray, float, float]:
    if len(y) <= 1:
        return y.copy(), 0.0, 0.0
    iso = IsotonicRegression(increasing=True, out_of_bounds="clip")
    x = np.arange(len(y), dtype=float)
    corrected = iso.fit_transform(x, y)
    abs_adj = np.abs(corrected - y)
    return corrected, float(abs_adj.mean()), float(abs_adj.max())


def prepare_curve(group: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    g = group.sort_values(["time_day", "obs_index"]).copy().reset_index(drop=True)
    y_raw = pd.to_numeric(g["release_frac"], errors="coerce").to_numpy(dtype=float)
    time = pd.to_numeric(g["time_day"], errors="coerce").to_numpy(dtype=float)
    y_iso, adj_mean, adj_max = isotonic_correct(y_raw)
    y_clipped = y_iso.copy()
    final_release = float(y_iso[-1]) if len(y_iso) else math.nan
    clip_flag = bool(1.05 < final_release <= 1.20)
    manual_review_flag = bool(final_release > 1.20)
    if clip_flag:
        y_clipped = np.minimum(y_clipped, 1.05)
    tau = np.log1p(time / 0.0417)

    g["release_frac_isotonic"] = y_iso
    g["release_frac_corrected"] = y_clipped
    g["tau"] = tau

    n_points = int(len(g))
    missing_flag = bool(np.isnan(y_raw).any() or np.isnan(time).any())
    low_quality_flag = bool(adj_mean > 0.08 or missing_flag)
    empirical_profile_flag = first_bool(g, "empirical_profile_flag", True)
    modelled_profile_flag = first_bool(g, "modelled_profile_flag", False)
    row = {
        "source_id": g["source_id"].iloc[0],
        "curve_id": g["curve_id"].iloc[0],
        "study_id": g["study_id"].iloc[0] if "study_id" in g else pd.NA,
        "paper_id": g["paper_id"].iloc[0] if "paper_id" in g else pd.NA,
        "system_family": g["system_family"].iloc[0] if "system_family" in g else pd.NA,
        "dosage_form": g["dosage_form"].iloc[0] if "dosage_form" in g else pd.NA,
        "n_points": n_points,
        "time_min": float(np.nanmin(time)) if n_points else math.nan,
        "time_max": float(np.nanmax(time)) if n_points else math.nan,
        "release_min": float(np.nanmin(y_raw)) if n_points else math.nan,
        "release_max": float(np.nanmax(y_raw)) if n_points else math.nan,
        "final_release_isotonic": final_release,
        "isotonic_adjustment_mean": adj_mean,
        "isotonic_adjustment_max": adj_max,
        "low_quality_flag": low_quality_flag,
        "release_clip_flag": clip_flag,
        "manual_review_flag": manual_review_flag,
        "missing_flag": missing_flag,
        "empirical_profile_flag": empirical_profile_flag,
        "modelled_profile_flag": modelled_profile_flag,
        "profile_kind": g["profile_kind"].iloc[0] if "profile_kind" in g else pd.NA,
        "release_unit_inferred": g["release_unit_inferred"].iloc[0] if "release_unit_inferred" in g else pd.NA,
        "fingerprint": curve_fingerprint(g),
    }
    return g, row


def first_bool(df: pd.DataFrame, column: str, default: bool) -> bool:
    if column not in df.columns or df.empty:
        return default
    value = df[column].iloc[0]
    if pd.isna(value):
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def min_segment_size(n: int) -> int:
    return max(2, int(math.floor(0.1 * n)))


def _valid_breakpoints(breakpoints: list[int], n: int) -> list[int]:
    return sorted({int(b) for b in breakpoints if 1 <= int(b) < n})


def run_ruptures_candidates(tau: np.ndarray, y: np.ndarray, max_breakpoints: int) -> list[dict[str, object]]:
    n = len(y)
    if n < 5:
        return []
    min_size = min_segment_size(n)
    var_y = float(np.nanvar(y))
    var_y = max(var_y, 1e-6)
    candidates: list[dict[str, object]] = []
    penalties = [scale * math.log(max(n, 2)) * var_y for scale in (1.5, 2.0, 3.0)]

    for model in ("l2", "rbf"):
        signal = y.reshape(-1, 1)
        for scale, penalty in zip((1.5, 2.0, 3.0), penalties):
            try:
                algo = rpt.Pelt(model=model, min_size=min_size).fit(signal)
                bks = _valid_breakpoints(algo.predict(pen=penalty), n)
                for b in bks[:max_breakpoints]:
                    candidates.append(
                        {
                            "method": f"pelt_{model}_pen{scale}",
                            "method_family": f"pelt_{model}",
                            "boundary_after_obs": b,
                            "raw_score": 1.0,
                        }
                    )
            except Exception:
                continue

    max_possible = max(0, min(max_breakpoints, n // min_size - 1))
    if max_possible > 0:
        signal = np.column_stack([y, tau])
        try:
            algo = rpt.Binseg(model="linear", min_size=min_size).fit(signal)
            bks = _valid_breakpoints(algo.predict(n_bkps=max_possible), n)
            for b in bks:
                candidates.append(
                    {
                        "method": "binseg_linear",
                        "method_family": "binseg_linear",
                        "boundary_after_obs": b,
                        "raw_score": 1.0,
                    }
                )
        except Exception:
            try:
                algo = rpt.Binseg(model="l2", min_size=min_size).fit(y.reshape(-1, 1))
                bks = _valid_breakpoints(algo.predict(n_bkps=max_possible), n)
                for b in bks:
                    candidates.append(
                        {
                            "method": "binseg_l2_fallback",
                            "method_family": "binseg_l2",
                            "boundary_after_obs": b,
                            "raw_score": 0.75,
                        }
                    )
            except Exception:
                pass
    return candidates


def gaussian_pdf(x: float, mean: float, var: float) -> float:
    var = max(float(var), 1e-6)
    return float(np.exp(-0.5 * (x - mean) ** 2 / var) / np.sqrt(2 * np.pi * var))


def bocpd_slope_candidates(tau: np.ndarray, y: np.ndarray, max_breakpoints: int) -> list[dict[str, object]]:
    n = len(y)
    if n < 5:
        return []
    dt = np.diff(tau)
    dy = np.diff(y)
    valid = np.where(np.abs(dt) > 1e-8, dt, np.nan)
    slopes = np.divide(dy, valid, out=np.zeros_like(dy), where=~np.isnan(valid))
    m = len(slopes)
    if m < 3:
        return []
    global_mean = float(np.nanmean(slopes))
    global_var = float(np.nanvar(slopes) + 1e-4)
    hazard = min(0.5, 3.5 / max(m, 1))

    run_probs = np.zeros((m + 1, m + 1), dtype=float)
    run_probs[0, 0] = 1.0
    cp_post = np.zeros(m, dtype=float)
    for t, x in enumerate(slopes):
        preds = []
        for r in range(t + 1):
            history = slopes[t - r : t]
            if len(history) >= 2:
                mean = float(np.nanmean(history))
                var = float(np.nanvar(history) + 1e-4)
            elif len(history) == 1:
                mean = float(history[0])
                var = global_var
            else:
                mean = global_mean
                var = global_var
            preds.append(gaussian_pdf(float(x), mean, var))
        growth = run_probs[t, : t + 1] * (1.0 - hazard) * np.asarray(preds)
        changepoint = float(np.sum(run_probs[t, : t + 1] * hazard * np.asarray(preds)))
        total = float(changepoint + np.sum(growth))
        if total <= 0 or not np.isfinite(total):
            run_probs[t + 1, 0] = 1.0
            cp_post[t] = 1.0
        else:
            run_probs[t + 1, 0] = changepoint / total
            run_probs[t + 1, 1 : t + 2] = growth / total
            cp_post[t] = run_probs[t + 1, 0]

    candidate_indices = np.argsort(cp_post)[::-1][:max_breakpoints]
    rows = []
    for idx in candidate_indices:
        score = float(cp_post[idx])
        if idx == 0 or score < 0.10:
            continue
        b = int(idx + 1)
        if 1 <= b < n:
            rows.append(
                {
                    "method": "bocpd_slope_gaussian",
                    "method_family": "bocpd_slope",
                    "boundary_after_obs": b,
                    "raw_score": score,
                }
            )
    return rows


def segmentation_sample_indices(n: int, max_points: int) -> np.ndarray:
    if n <= max_points:
        return np.arange(n, dtype=int)
    idx = np.unique(np.rint(np.linspace(0, n - 1, max_points)).astype(int))
    if idx[0] != 0:
        idx = np.r_[0, idx]
    if idx[-1] != n - 1:
        idx = np.r_[idx, n - 1]
    return np.unique(idx)


def map_sample_boundary_to_full(sample_indices: np.ndarray, boundary_after_obs: int, n_full: int) -> int:
    b = int(boundary_after_obs)
    if b <= 0:
        return 0
    if b >= len(sample_indices):
        return n_full
    left = int(sample_indices[b - 1])
    right = int(sample_indices[b])
    mapped = int(round((left + right) / 2.0)) + 1
    return int(min(max(mapped, 1), n_full - 1))


def run_sampled_candidates(tau: np.ndarray, y: np.ndarray, max_breakpoints: int, max_points: int) -> list[dict[str, object]]:
    n = len(y)
    sample_idx = segmentation_sample_indices(n, max_points)
    tau_seg = tau[sample_idx]
    y_seg = y[sample_idx]
    rows = run_ruptures_candidates(tau_seg, y_seg, max_breakpoints)
    rows.extend(bocpd_slope_candidates(tau_seg, y_seg, max_breakpoints))
    if len(sample_idx) == n:
        return rows
    mapped_rows = []
    for row in rows:
        mapped = dict(row)
        mapped["boundary_after_obs"] = map_sample_boundary_to_full(sample_idx, int(row["boundary_after_obs"]), n)
        mapped["sampled_segmentation_flag"] = True
        mapped["segmentation_points"] = int(len(sample_idx))
        mapped_rows.append(mapped)
    return mapped_rows


def bootstrap_stability(tau: np.ndarray, y: np.ndarray, candidate_boundaries: list[int], n_boot: int, seed: int) -> dict[int, float]:
    if not candidate_boundaries or len(y) < 6 or n_boot <= 0:
        return {b: 0.0 for b in candidate_boundaries}
    rng = np.random.default_rng(seed)
    candidate_taus = {
        b: float((tau[b - 1] + tau[b]) / 2.0) if 1 <= b < len(tau) else float(tau[min(max(b, 0), len(tau) - 1)])
        for b in candidate_boundaries
    }
    tau_diffs = np.diff(np.unique(tau))
    tolerance = float(np.nanmedian(tau_diffs) * 1.5) if len(tau_diffs) else 0.25
    counts = {b: 0 for b in candidate_boundaries}
    attempts = 0
    n = len(y)
    keep_n = max(5, int(math.ceil(0.8 * n)))
    for _ in range(n_boot):
        subset = np.sort(rng.choice(np.arange(n), size=keep_n, replace=False))
        if subset[0] != 0:
            subset = np.r_[0, subset]
        if subset[-1] != n - 1:
            subset = np.r_[subset, n - 1]
        subset = np.unique(subset)
        if len(subset) < 5:
            continue
        try:
            bs = run_ruptures_candidates(tau[subset], y[subset], max_breakpoints=3)
        except Exception:
            continue
        boot_taus = []
        for row in bs:
            b = int(row["boundary_after_obs"])
            if 1 <= b < len(subset):
                boot_taus.append(float((tau[subset][b - 1] + tau[subset][b]) / 2.0))
        if not boot_taus:
            attempts += 1
            continue
        attempts += 1
        for b, ctau in candidate_taus.items():
            if any(abs(bt - ctau) <= tolerance for bt in boot_taus):
                counts[b] += 1
    denom = max(attempts, 1)
    return {b: float(counts[b] / denom) for b in candidate_boundaries}


def aggregate_boundaries(curve_id: str, group: pd.DataFrame, candidates: list[dict[str, object]], n_boot: int, seed: int) -> pd.DataFrame:
    if not candidates:
        return pd.DataFrame(columns=["curve_id", "boundary_after_obs"])
    n = len(group)
    tau = group["tau"].to_numpy(dtype=float)
    time = group["time_day"].to_numpy(dtype=float)
    y = group["release_frac_corrected"].to_numpy(dtype=float)
    raw = pd.DataFrame(candidates)
    grouped = (
        raw.groupby("boundary_after_obs", as_index=False)
        .agg(
            method_count=("method", "nunique"),
            method_families=("method_family", lambda s: ";".join(sorted(set(s)))),
            method_family_count=("method_family", "nunique"),
            raw_score_max=("raw_score", "max"),
            raw_score_mean=("raw_score", "mean"),
        )
    )
    stability = bootstrap_stability(tau, y, grouped["boundary_after_obs"].tolist(), n_boot=n_boot, seed=seed)
    rows = []
    for row in grouped.itertuples(index=False):
        b = int(row.boundary_after_obs)
        method_support = float(row.method_family_count / 4.0)
        boundary_tau = float((tau[b - 1] + tau[b]) / 2.0)
        boundary_time = float((time[b - 1] + time[b]) / 2.0)
        boundary_stability = stability.get(b, 0.0)
        confidence = float(np.clip(0.5 * method_support + 0.5 * boundary_stability, 0.0, 1.0))
        rows.append(
            {
                "curve_id": curve_id,
                "boundary_after_obs": b,
                "boundary_tau": boundary_tau,
                "boundary_time_day": boundary_time,
                "method_count": int(row.method_count),
                "method_family_count": int(row.method_family_count),
                "method_families": row.method_families,
                "method_support": method_support,
                "bootstrap_stability": boundary_stability,
                "raw_score_max": float(row.raw_score_max),
                "raw_score_mean": float(row.raw_score_mean),
                "boundary_confidence": confidence,
                "high_confidence_boundary": bool(confidence >= 0.6),
            }
        )
    return pd.DataFrame(rows).sort_values(["curve_id", "boundary_after_obs"]).reset_index(drop=True)


def aggregate_sampled_boundaries(
    curve_id: str,
    group: pd.DataFrame,
    candidates: list[dict[str, object]],
    n_boot: int,
    seed: int,
    max_points: int,
) -> pd.DataFrame:
    n = len(group)
    sample_idx = segmentation_sample_indices(n, max_points)
    sampled = group.iloc[sample_idx].copy().reset_index(drop=True)
    boundaries = aggregate_boundaries(curve_id, group.reset_index(drop=True), candidates, n_boot=0, seed=seed)
    if boundaries.empty or n_boot <= 0:
        return boundaries

    tau_full = group["tau"].to_numpy(dtype=float)
    tau_seg = sampled["tau"].to_numpy(dtype=float)
    y_seg = sampled["release_frac_corrected"].to_numpy(dtype=float)
    candidate_taus = {
        int(row.boundary_after_obs): float(row.boundary_tau)
        for row in boundaries.itertuples(index=False)
    }
    tau_diffs = np.diff(np.unique(tau_full))
    tolerance = float(np.nanmedian(tau_diffs) * max(3.0, n / max(len(sample_idx), 1))) if len(tau_diffs) else 0.25
    counts = {b: 0 for b in candidate_taus}
    attempts = 0
    rng = np.random.default_rng(seed)
    keep_n = max(5, int(math.ceil(0.8 * len(sample_idx))))
    for _ in range(n_boot):
        subset = np.sort(rng.choice(np.arange(len(sample_idx)), size=keep_n, replace=False))
        if subset[0] != 0:
            subset = np.r_[0, subset]
        if subset[-1] != len(sample_idx) - 1:
            subset = np.r_[subset, len(sample_idx) - 1]
        subset = np.unique(subset)
        if len(subset) < 5:
            continue
        try:
            bs = run_ruptures_candidates(tau_seg[subset], y_seg[subset], max_breakpoints=3)
        except Exception:
            continue
        boot_taus = []
        for row in bs:
            b = int(row["boundary_after_obs"])
            if 1 <= b < len(subset):
                boot_taus.append(float((tau_seg[subset][b - 1] + tau_seg[subset][b]) / 2.0))
        attempts += 1
        for b, ctau in candidate_taus.items():
            if any(abs(bt - ctau) <= tolerance for bt in boot_taus):
                counts[b] += 1
    denom = max(attempts, 1)
    stability = {b: float(counts[b] / denom) for b in counts}
    boundaries["bootstrap_stability"] = boundaries["boundary_after_obs"].map(stability).fillna(0.0)
    boundaries["boundary_confidence"] = np.clip(
        0.5 * boundaries["method_support"].astype(float) + 0.5 * boundaries["bootstrap_stability"].astype(float),
        0.0,
        1.0,
    )
    boundaries["high_confidence_boundary"] = boundaries["boundary_confidence"].ge(0.6)
    boundaries["sampled_segmentation_flag"] = bool(len(sample_idx) < n)
    boundaries["segmentation_points"] = int(len(sample_idx))
    return boundaries.sort_values(["curve_id", "boundary_after_obs"]).reset_index(drop=True)


def label_segment(seg: pd.DataFrame, phase_index: int, n_phases: int) -> tuple[str, str, float, float]:
    tau = seg["tau"].to_numpy(dtype=float)
    y = seg["release_frac_corrected"].to_numpy(dtype=float)
    duration = float(max(tau[-1] - tau[0], 1e-8))
    delta = float(y[-1] - y[0])
    slope = float(delta / duration)
    if len(seg) >= 4:
        mid = len(seg) // 2
        early = float((y[mid] - y[0]) / max(tau[mid] - tau[0], 1e-8))
        late = float((y[-1] - y[mid]) / max(tau[-1] - tau[mid], 1e-8))
    else:
        early = late = slope
    curvature_proxy = float(late - early)

    if phase_index == 1 and delta >= 0.15:
        return "burst", "initial_phase_high_release_gain", slope, curvature_proxy
    if abs(delta) < 0.03:
        return "lag/hold", "minimal_release_gain", slope, curvature_proxy
    if phase_index == n_phases and (slope < 0.03 or y[-1] >= 0.85):
        return "tail/plateau", "late_low_slope_or_high_final_release", slope, curvature_proxy
    if phase_index > 1 and late > max(early * 1.5, early + 0.02) and delta >= 0.05:
        return "accelerating/erosion-like", "late_slope_exceeds_early_slope", slope, curvature_proxy
    if delta >= 0.05 and abs(curvature_proxy) <= max(abs(slope) * 0.5, 0.02):
        return "near-zero-order", "approximately_constant_segment_slope", slope, curvature_proxy
    return "diffusion-like", "positive_release_gain_without_acceleration", slope, curvature_proxy


def build_phases(group: pd.DataFrame, boundaries: pd.DataFrame, curve_qc_row: dict[str, object]) -> pd.DataFrame:
    n = len(group)
    selected = boundaries[boundaries["boundary_confidence"] >= 0.25]["boundary_after_obs"].astype(int).tolist() if not boundaries.empty else []
    selected = sorted({b for b in selected if 1 <= b < n})
    endpoints = [0] + selected + [n]
    rows = []
    n_phases = len(endpoints) - 1
    for i in range(n_phases):
        start = endpoints[i]
        end = endpoints[i + 1]
        seg = group.iloc[start:end].copy()
        label, rule, slope, curvature = label_segment(seg, i + 1, n_phases)
        upstream_boundary_conf = 1.0 if i == 0 else float(boundaries.loc[boundaries["boundary_after_obs"] == start, "boundary_confidence"].max())
        downstream_boundary_conf = 1.0 if i == n_phases - 1 else float(boundaries.loc[boundaries["boundary_after_obs"] == end, "boundary_confidence"].max())
        confidence = float(min(upstream_boundary_conf, downstream_boundary_conf))
        rows.append(
            {
                "source_id": curve_qc_row["source_id"],
                "curve_id": curve_qc_row["curve_id"],
                "phase_index": i + 1,
                "n_phases": n_phases,
                "phase_start_obs": int(start + 1),
                "phase_end_obs": int(end),
                "phase_start_time_day": float(seg["time_day"].iloc[0]),
                "phase_end_time_day": float(seg["time_day"].iloc[-1]),
                "phase_start_tau": float(seg["tau"].iloc[0]),
                "phase_end_tau": float(seg["tau"].iloc[-1]),
                "release_start": float(seg["release_frac_corrected"].iloc[0]),
                "release_end": float(seg["release_frac_corrected"].iloc[-1]),
                "release_delta": float(seg["release_frac_corrected"].iloc[-1] - seg["release_frac_corrected"].iloc[0]),
                "phase_slope_tau": slope,
                "phase_curvature_proxy": curvature,
                "tentative_phase_label": label,
                "label_rule": rule,
                "phase_confidence": confidence,
                "low_confidence_flag": bool(confidence < 0.6),
                "strong_initialization_flag": bool(confidence >= 0.6 and curve_qc_row["main_training_flag"]),
                "soft_supervision_only": bool(confidence < 0.6 or not curve_qc_row["main_training_flag"]),
            }
        )
    return pd.DataFrame(rows)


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

    obs = pd.read_parquet(interim_dir / "release_obs.parquet")
    obs_qc_parts = []
    curve_rows = []
    boundary_parts = []
    phase_parts = []

    for curve_id, group in obs.groupby("curve_id", sort=True):
        g, row = prepare_curve(group)
        obs_qc_parts.append(g)
        curve_rows.append(row)

    curve_qc = pd.DataFrame(curve_rows)
    fingerprint_counts = curve_qc["fingerprint"].value_counts()
    curve_qc["duplicate_exact_flag"] = curve_qc["fingerprint"].map(fingerprint_counts).fillna(0).gt(1)
    curve_qc["main_training_flag"] = (
        curve_qc["n_points"].ge(5)
        & ~curve_qc["low_quality_flag"]
        & ~curve_qc["manual_review_flag"]
        & ~curve_qc["duplicate_exact_flag"]
        & curve_qc["empirical_profile_flag"].fillna(True).astype(bool)
        & ~curve_qc["modelled_profile_flag"].fillna(False).astype(bool)
    )

    obs_qc = pd.concat(obs_qc_parts, ignore_index=True, sort=False)
    curve_row_lookup = {row["curve_id"]: row for row in curve_qc.to_dict(orient="records")}

    for curve_id, group in obs_qc.groupby("curve_id", sort=True):
        qc_row = curve_row_lookup[curve_id]
        tau = group["tau"].to_numpy(dtype=float)
        y = group["release_frac_corrected"].to_numpy(dtype=float)
        candidates = run_sampled_candidates(tau, y, args.max_breakpoints, args.max_segmentation_points)
        boundaries = aggregate_sampled_boundaries(
            curve_id,
            group.reset_index(drop=True),
            candidates,
            n_boot=args.bootstrap,
            seed=args.seed,
            max_points=args.max_segmentation_points,
        )
        if not boundaries.empty:
            boundary_parts.append(boundaries)
        phases = build_phases(group.reset_index(drop=True), boundaries, qc_row)
        phase_parts.append(phases)

    boundary_candidates = pd.concat(boundary_parts, ignore_index=True, sort=False) if boundary_parts else pd.DataFrame()
    phase_proposals = pd.concat(phase_parts, ignore_index=True, sort=False) if phase_parts else pd.DataFrame()

    obs_qc.to_parquet(processed_dir / "release_obs_qc.parquet", index=False)
    curve_qc.to_parquet(processed_dir / "curve_qc.parquet", index=False)
    boundary_candidates.to_parquet(processed_dir / "phase_boundary_candidates.parquet", index=False)
    phase_proposals.to_parquet(processed_dir / "phase_proposals.parquet", index=False)

    curve_summary = pd.DataFrame(
        [
            {
                "curves": int(len(curve_qc)),
                "main_training_curves": int(curve_qc["main_training_flag"].sum()),
                "low_quality_curves": int(curve_qc["low_quality_flag"].sum()),
                "release_clip_curves": int(curve_qc["release_clip_flag"].sum()),
                "manual_review_curves": int(curve_qc["manual_review_flag"].sum()),
                "duplicate_exact_curves": int(curve_qc["duplicate_exact_flag"].sum()),
                "empirical_profile_curves": int(curve_qc["empirical_profile_flag"].fillna(False).astype(bool).sum()),
                "modelled_profile_curves": int(curve_qc["modelled_profile_flag"].fillna(False).astype(bool).sum()),
                "median_points": float(curve_qc["n_points"].median()),
            }
        ]
    )
    curve_summary.to_csv(results_dir / "stage4_curve_qc_summary.csv", index=False)

    phase_label_summary = (
        phase_proposals.groupby("tentative_phase_label", as_index=False)
        .agg(phases=("curve_id", "size"), curves=("curve_id", "nunique"), strong_init=("strong_initialization_flag", "sum"))
        if not phase_proposals.empty
        else pd.DataFrame(columns=["tentative_phase_label", "phases", "curves", "strong_init"])
    )
    phase_label_summary.to_csv(results_dir / "stage4_phase_label_summary.csv", index=False)

    boundary_summary = (
        boundary_candidates["boundary_confidence"].describe().to_frame().T
        if not boundary_candidates.empty
        else pd.DataFrame()
    )
    boundary_summary.to_csv(results_dir / "stage4_boundary_confidence_summary.csv", index=False)

    qc = {
        "status": "PASS" if len(phase_proposals) > 0 else "FAILED",
        "curves": int(len(curve_qc)),
        "main_training_curves": int(curve_qc["main_training_flag"].sum()),
        "obs_rows": int(len(obs_qc)),
        "phase_rows": int(len(phase_proposals)),
        "boundary_rows": int(len(boundary_candidates)),
        "low_quality_curves": int(curve_qc["low_quality_flag"].sum()),
        "release_clip_curves": int(curve_qc["release_clip_flag"].sum()),
        "manual_review_curves": int(curve_qc["manual_review_flag"].sum()),
        "empirical_profile_curves": int(curve_qc["empirical_profile_flag"].fillna(False).astype(bool).sum()),
        "modelled_profile_curves": int(curve_qc["modelled_profile_flag"].fillna(False).astype(bool).sum()),
        "bootstrap_replicates": int(args.bootstrap),
        "max_segmentation_points": int(args.max_segmentation_points),
        "sampled_segmentation_boundaries": int(boundary_candidates.get("sampled_segmentation_flag", pd.Series(dtype=bool)).fillna(False).sum()) if not boundary_candidates.empty else 0,
    }
    (logs_dir / "stage4_curve_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
