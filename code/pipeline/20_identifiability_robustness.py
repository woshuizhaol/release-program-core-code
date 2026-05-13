#!/usr/bin/env python3
"""Stage 10 identifiability and robustness stress tests."""

from __future__ import annotations

import argparse
import json
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from recovery_benchmark_utils import (
    boundary_confidences,
    boundary_f1,
    calibration_ece,
    entropy,
    phase_count_accuracy,
    primitive_accuracy,
    segment_curve,
    true_boundaries,
)


warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)


RNG_SEED = 20260511
SYNTHETIC_SAMPLE_PER_SPLIT = 1000
N_INITS = 20
MAX_SEGMENTATION_POINTS = 240
SCENARIOS = [
    "drop_first_24h",
    "downsample_4",
    "downsample_6",
    "downsample_8",
    "noise_2pct",
    "noise_5pct",
    "no_descriptors",
]


@dataclass
class CurveRecord:
    curve_id: str
    domain: str
    split_regime: str
    times: np.ndarray
    values: np.ndarray
    descriptor_prior_n_phases: int | None
    truth_program: dict[str, object] | None
    truth_boundaries_day: list[float] | None
    truth_n_phases: int | None
    truth_primitive_labels: list[str] | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--synthetic-sample-per-split", type=int, default=SYNTHETIC_SAMPLE_PER_SPLIT)
    parser.add_argument("--n-inits", type=int, default=N_INITS)
    parser.add_argument("--max-segmentation-points", type=int, default=MAX_SEGMENTATION_POINTS)
    return parser.parse_args()


def monotone_clean(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values.copy()
    return np.clip(np.maximum.accumulate(values), 0.0, 1.2)


def select_indices(n: int, target: int) -> np.ndarray:
    target = int(max(1, min(target, n)))
    if target >= n:
        return np.arange(n, dtype=int)
    idx = np.linspace(0, n - 1, target).round().astype(int)
    return np.unique(idx)


def cap_series_for_segmentation(times: np.ndarray, values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray, bool]:
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    max_points = int(max_points)
    if max_points <= 0 or len(times) <= max_points:
        return times, values, False
    idx = select_indices(len(times), max_points)
    if idx.size < min(len(times), 4):
        return times, values, False
    return times[idx], values[idx], True


def apply_scenario(times: np.ndarray, values: np.ndarray, scenario: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if scenario == "drop_first_24h":
        cutoff = 1.0
        keep = times >= cutoff
        if keep.sum() >= 4:
            return times[keep], values[keep]
        idx = select_indices(len(times), 4)
        return times[idx], values[idx]
    if scenario == "downsample_4":
        idx = select_indices(len(times), 4)
        return times[idx], values[idx]
    if scenario == "downsample_6":
        idx = select_indices(len(times), 6)
        return times[idx], values[idx]
    if scenario == "downsample_8":
        idx = select_indices(len(times), 8)
        return times[idx], values[idx]
    if scenario == "noise_2pct":
        noisy = np.clip(values + rng.uniform(-0.02, 0.02, size=len(values)), 0.0, 1.2)
        return times, monotone_clean(noisy)
    if scenario == "noise_5pct":
        noisy = np.clip(values + rng.uniform(-0.05, 0.05, size=len(values)), 0.0, 1.2)
        return times, monotone_clean(noisy)
    if scenario == "no_descriptors":
        return times, values
    raise ValueError(f"Unknown scenario: {scenario}")


def ensure_strictly_increasing(times: np.ndarray) -> np.ndarray:
    times = np.asarray(times, dtype=float).copy()
    if times.size <= 1:
        return times
    for idx in range(1, len(times)):
        if times[idx] <= times[idx - 1]:
            times[idx] = times[idx - 1] + 1e-6
    return times


def jitter_series(times: np.ndarray, values: np.ndarray, rng: np.random.Generator, mode: str) -> tuple[np.ndarray, np.ndarray]:
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.size <= 1:
        return times.copy(), values.copy()
    median_dt = float(np.median(np.diff(np.unique(times)))) if len(np.unique(times)) > 1 else 0.25
    time_jitter = rng.normal(0.0, 0.02 * max(median_dt, 0.05), size=len(times))
    value_scale = 0.01 if mode == "descriptor_bound" else 0.015
    jittered_times = np.clip(times + time_jitter, float(times[0]), float(times[-1]))
    jittered_times[0] = float(times[0])
    jittered_times[-1] = float(times[-1])
    jittered_times = ensure_strictly_increasing(jittered_times)
    jittered_values = monotone_clean(np.clip(values + rng.normal(0.0, value_scale, size=len(values)), 0.0, 1.2))
    return jittered_times, jittered_values


def segment_label_at_time(segments: list[dict[str, object]], time_day: float) -> str:
    for seg in segments:
        if time_day <= float(seg["end_time"]):
            return str(seg["label"])
    return str(segments[-1]["label"]) if segments else "lag/hold"


def boundary_shift_mean(base_times: list[float], pert_times: list[float], duration: float) -> float:
    if not base_times or not pert_times:
        return 1.0
    duration = max(float(duration), 1e-8)
    matched = []
    used = set()
    for pred in pert_times:
        best_idx = None
        best_dist = None
        for idx, truth in enumerate(base_times):
            if idx in used:
                continue
            dist = abs(float(pred) - float(truth))
            if best_dist is None or dist < best_dist:
                best_dist = dist
                best_idx = idx
        if best_idx is not None:
            used.add(best_idx)
            matched.append(float(best_dist) / duration)
    if not matched:
        return 1.0
    return float(np.mean(matched))


def primitive_overlap(base_segments: list[dict[str, object]], pert_segments: list[dict[str, object]]) -> float:
    if not base_segments or not pert_segments:
        return 0.0
    total = 0.0
    matched = 0.0
    for seg in pert_segments:
        midpoint = 0.5 * (float(seg["start_time"]) + float(seg["end_time"]))
        base_label = segment_label_at_time(base_segments, midpoint)
        weight = max(float(seg["end_time"]) - float(seg["start_time"]), 1e-8)
        matched += weight * float(str(seg["label"]) == base_label)
        total += weight
    return float(matched / max(total, 1e-12))


def build_fit(
    times: np.ndarray,
    values: np.ndarray,
    mode: str,
    prior_segments: int | None,
    n_inits: int,
    rng: np.random.Generator,
    truth_boundaries: list[float] | None = None,
    truth_program: dict[str, object] | None = None,
    truth_n_phases: int | None = None,
) -> dict[str, object]:
    runs = []
    for init in range(n_inits):
        run_rng = np.random.default_rng(int(rng.integers(0, 2**32 - 1)))
        jittered_times, jittered_values = jitter_series(times, values, run_rng, mode)
        penalty = float(run_rng.uniform(0.55, 0.95) if mode == "descriptor_bound" else run_rng.uniform(0.75, 1.10))
        fit = segment_curve(
            jittered_times,
            jittered_values,
            max_segments=6,
            min_size=2,
            penalty_scale=penalty,
            prior_segments=prior_segments if mode == "descriptor_bound" else None,
            prior_strength=0.85 if mode == "descriptor_bound" else 0.0,
        )
        confs = boundary_confidences(fit["segments"], fit["boundary_times"])
        if truth_boundaries is None:
            outcomes = []
            truth_bf1 = {"precision": np.nan, "recall": np.nan, "f1": np.nan, "tp": 0, "fp": 0, "fn": 0}
        else:
            tol = max(0.15, 0.10 * max(float(times[-1]) - float(times[0]), 1e-8))
            truth_bf1 = boundary_f1(truth_boundaries, fit["boundary_times"], tol)
            outcomes = []
            matched = set()
            for pred in fit["boundary_times"]:
                best_idx = None
                best_dist = None
                for idx, truth in enumerate(truth_boundaries):
                    if idx in matched:
                        continue
                    dist = abs(float(pred) - float(truth))
                    if dist <= tol and (best_dist is None or dist < best_dist):
                        best_idx = idx
                        best_dist = dist
                if best_idx is not None:
                    matched.add(best_idx)
                    outcomes.append(True)
                else:
                    outcomes.append(False)
        runs.append(
            {
                "curve_rmse": float(fit["curve_rmse"]),
                "n_segments": int(fit["n_segments"]),
                "segments": fit["segments"],
                "boundary_times": fit["boundary_times"],
                "boundary_confidences": confs,
                "boundary_outcomes": outcomes,
                "truth_boundary_f1": float(truth_bf1["f1"]) if truth_boundaries is not None else np.nan,
                "truth_boundary_precision": float(truth_bf1["precision"]) if truth_boundaries is not None else np.nan,
                "truth_boundary_recall": float(truth_bf1["recall"]) if truth_boundaries is not None else np.nan,
                "truth_phase_count_accuracy": float(fit["n_segments"] == truth_n_phases) if truth_n_phases is not None else np.nan,
                "truth_primitive_accuracy": float(primitive_accuracy(truth_program, fit["segments"])["accuracy"]) if truth_program is not None else np.nan,
                "truth_primitive_weighted_accuracy": float(primitive_accuracy(truth_program, fit["segments"])["weighted_accuracy"]) if truth_program is not None else np.nan,
            }
        )

    best = min(runs, key=lambda row: row["curve_rmse"])
    threshold = float(best["curve_rmse"] * 1.05 + 1e-9)
    near_opt = [row for row in runs if row["curve_rmse"] <= threshold]
    if not near_opt:
        near_opt = [best]

    max_boundaries = max((len(row["boundary_times"]) for row in near_opt), default=0)
    max_segments = max((len(row["segments"]) for row in near_opt), default=1)
    boundary_matrix = np.full((len(near_opt), max_boundaries), np.nan, dtype=float)
    mass_matrix = np.full((len(near_opt), max_segments), np.nan, dtype=float)
    labels: list[str] = []
    confs_all: list[float] = []
    outcomes_all: list[bool] = []
    for ridx, row in enumerate(near_opt):
        for bidx, boundary in enumerate(row["boundary_times"]):
            boundary_matrix[ridx, bidx] = float(boundary)
        for sidx, seg in enumerate(row["segments"]):
            mass_matrix[ridx, sidx] = float(seg["mass"])
            labels.append(str(seg["label"]))
        confs_all.extend(row["boundary_confidences"])
        outcomes_all.extend(row["boundary_outcomes"])

    if max_boundaries:
        valid_boundary_cols = np.any(~np.isnan(boundary_matrix), axis=0)
        if np.any(valid_boundary_cols):
            boundary_variance = float(np.nanmean(np.nanvar(boundary_matrix[:, valid_boundary_cols], axis=0)))
        else:
            boundary_variance = 0.0
    else:
        boundary_variance = 0.0
    if max_segments:
        valid_mass_cols = np.any(~np.isnan(mass_matrix), axis=0)
        if np.any(valid_mass_cols):
            mass_variance = float(np.nanmean(np.nanvar(mass_matrix[:, valid_mass_cols], axis=0)))
        else:
            mass_variance = 0.0
    else:
        mass_variance = 0.0
    phase_count_variance = float(np.var([row["n_segments"] for row in near_opt], ddof=0))
    primitive_entropy = float(entropy(labels))
    boundary_ece = float(calibration_ece(confs_all, outcomes_all)) if outcomes_all else np.nan

    summary = {
        "n_inits": int(n_inits),
        "near_opt_count": int(len(near_opt)),
        "best_curve_rmse": float(best["curve_rmse"]),
        "best_n_segments": int(best["n_segments"]),
        "boundary_variance": boundary_variance,
        "mass_variance": mass_variance,
        "phase_count_variance": phase_count_variance,
        "primitive_entropy": primitive_entropy,
        "boundary_ece": boundary_ece,
        "best_boundary_times": best["boundary_times"],
        "best_segments": best["segments"],
        "best_boundary_confidences": best["boundary_confidences"],
        "best_truth_boundary_f1": float(best["truth_boundary_f1"]) if truth_boundaries is not None else np.nan,
        "best_truth_boundary_precision": float(best["truth_boundary_precision"]) if truth_boundaries is not None else np.nan,
        "best_truth_boundary_recall": float(best["truth_boundary_recall"]) if truth_boundaries is not None else np.nan,
        "best_truth_phase_count_accuracy": float(best["truth_phase_count_accuracy"]) if truth_n_phases is not None else np.nan,
        "best_truth_primitive_accuracy": float(best["truth_primitive_accuracy"]) if truth_program is not None else np.nan,
        "best_truth_primitive_weighted_accuracy": float(best["truth_primitive_weighted_accuracy"]) if truth_program is not None else np.nan,
        "best_rmse": float(best["curve_rmse"]),
        "best_rmse_plus_5pct": threshold,
    }
    return summary


def compare_to_baseline(
    baseline: dict[str, object],
    perturbed: dict[str, object],
    duration: float,
    truth_boundaries: list[float] | None = None,
    truth_program: dict[str, object] | None = None,
    truth_n_phases: int | None = None,
) -> dict[str, float]:
    tol = max(0.15, 0.10 * max(duration, 1e-8))
    base_boundaries = list(baseline["best_boundary_times"])
    pert_boundaries = list(perturbed["boundary_times"])
    base_segments = list(baseline["best_segments"])
    pert_segments = list(perturbed["segments"])
    row = {
        "boundary_f1_vs_baseline": float(boundary_f1(base_boundaries, pert_boundaries, tol)["f1"]),
        "boundary_shift_mean": float(boundary_shift_mean(base_boundaries, pert_boundaries, duration)),
        "phase_count_delta": float(int(perturbed["n_segments"]) - int(baseline["best_n_segments"])),
        "primitive_overlap": float(primitive_overlap(base_segments, pert_segments)),
        "rmse_ratio": float(perturbed["curve_rmse"] / max(float(baseline["best_curve_rmse"]), 1e-12)),
        "rmse_delta": float(perturbed["curve_rmse"] - float(baseline["best_curve_rmse"])),
        "perturbed_n_segments": int(perturbed["n_segments"]),
        "baseline_n_segments": int(baseline["best_n_segments"]),
    }
    if truth_boundaries is not None:
        truth_stats = boundary_f1(truth_boundaries, pert_boundaries, tol)
        row.update(
            {
                "truth_boundary_f1": float(truth_stats["f1"]),
                "truth_boundary_precision": float(truth_stats["precision"]),
                "truth_boundary_recall": float(truth_stats["recall"]),
                "truth_phase_count_accuracy": float(perturbed["n_segments"] == truth_n_phases) if truth_n_phases is not None else np.nan,
                "truth_primitive_accuracy": float(primitive_accuracy(truth_program, pert_segments)["accuracy"]) if truth_program is not None else np.nan,
                "truth_primitive_weighted_accuracy": float(primitive_accuracy(truth_program, pert_segments)["weighted_accuracy"]) if truth_program is not None else np.nan,
            }
        )
    else:
        row.update(
            {
                "truth_boundary_f1": np.nan,
                "truth_boundary_precision": np.nan,
                "truth_boundary_recall": np.nan,
                "truth_phase_count_accuracy": np.nan,
                "truth_primitive_accuracy": np.nan,
                "truth_primitive_weighted_accuracy": np.nan,
            }
        )
    return row


def analyze_record(record: CurveRecord, n_inits: int, max_segmentation_points: int, seed: int) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rng = np.random.default_rng(seed)
    max_points = int(max_segmentation_points)
    truth_boundaries = record.truth_boundaries_day if record.domain == "synthetic" else None
    truth_program = record.truth_program if record.domain == "synthetic" else None
    truth_n_phases = record.truth_n_phases if record.domain == "synthetic" else None
    fit_times, fit_values, sampled_for_segmentation = cap_series_for_segmentation(record.times, record.values, max_points)

    baseline_rows = []
    baselines: dict[str, dict[str, object]] = {}
    for mode in ["curve_only", "descriptor_bound"]:
        prior = record.descriptor_prior_n_phases if mode == "descriptor_bound" else None
        summary = build_fit(
            fit_times,
            fit_values,
            mode=mode,
            prior_segments=prior,
            n_inits=n_inits,
            rng=np.random.default_rng(int(rng.integers(0, 2**32 - 1))),
            truth_boundaries=truth_boundaries,
            truth_program=truth_program,
            truth_n_phases=truth_n_phases,
        )
        baselines[mode] = summary
        baseline_row = {
            "curve_id": record.curve_id,
            "domain": record.domain,
            "split_regime": record.split_regime,
            "mode": mode,
            "descriptor_prior_n_phases": record.descriptor_prior_n_phases,
            "n_observations": int(len(record.times)),
            "n_segmentation_observations": int(len(fit_times)),
            "sampled_for_segmentation": bool(sampled_for_segmentation),
            "truth_n_phases": int(truth_n_phases) if truth_n_phases is not None else np.nan,
            "best_n_segments": int(summary["best_n_segments"]),
            "n_inits": int(summary["n_inits"]),
            "near_opt_count": int(summary["near_opt_count"]),
            "best_curve_rmse": float(summary["best_curve_rmse"]),
            "boundary_variance": float(summary["boundary_variance"]),
            "mass_variance": float(summary["mass_variance"]),
            "phase_count_variance": float(summary["phase_count_variance"]),
            "primitive_entropy": float(summary["primitive_entropy"]),
            "boundary_ece": float(summary["boundary_ece"]) if not math.isnan(float(summary["boundary_ece"])) else np.nan,
            "mean_boundary_confidence": float(np.mean(summary["best_boundary_confidences"])) if summary["best_boundary_confidences"] else 0.0,
            "best_truth_boundary_f1": float(summary["best_truth_boundary_f1"]),
            "best_truth_boundary_precision": float(summary["best_truth_boundary_precision"]),
            "best_truth_boundary_recall": float(summary["best_truth_boundary_recall"]),
            "best_truth_phase_count_accuracy": float(summary["best_truth_phase_count_accuracy"]),
            "best_truth_primitive_accuracy": float(summary["best_truth_primitive_accuracy"]),
            "best_truth_primitive_weighted_accuracy": float(summary["best_truth_primitive_weighted_accuracy"]),
            "best_boundary_times_json": json.dumps(summary["best_boundary_times"], ensure_ascii=False),
            "best_segments_json": json.dumps(summary["best_segments"], ensure_ascii=False),
        }
        baseline_rows.append(baseline_row)

    robustness_rows = []
    for scenario in SCENARIOS:
        if scenario == "no_descriptors":
            pert_times, pert_values = apply_scenario(record.times, record.values, scenario, np.random.default_rng(int(rng.integers(0, 2**32 - 1))))
            pert_times, pert_values, pert_sampled = cap_series_for_segmentation(pert_times, pert_values, max_points)
            pert = segment_curve(
                pert_times,
                pert_values,
                max_segments=6,
                min_size=2,
                penalty_scale=0.90,
                prior_segments=None,
                prior_strength=0.0,
            )
            robustness_rows.append(
                {
                    "curve_id": record.curve_id,
                    "domain": record.domain,
                    "split_regime": record.split_regime,
                    "scenario": scenario,
                    "baseline_mode": "descriptor_bound",
                    "perturbed_mode": "curve_only",
                    "n_observations_base": int(len(record.times)),
                    "n_observations_pert": int(len(pert_times)),
                    "sampled_for_segmentation": bool(sampled_for_segmentation or pert_sampled),
                    **compare_to_baseline(
                        baselines["descriptor_bound"],
                        {
                            "curve_rmse": float(pert["curve_rmse"]),
                            "n_segments": int(pert["n_segments"]),
                            "segments": pert["segments"],
                            "boundary_times": pert["boundary_times"],
                        },
                        duration=float(record.times[-1] - record.times[0]) if len(record.times) > 1 else 1.0,
                        truth_boundaries=truth_boundaries,
                        truth_program=truth_program,
                        truth_n_phases=truth_n_phases,
                    ),
                }
            )
            continue

        for mode in ["curve_only", "descriptor_bound"]:
            pert_times, pert_values = apply_scenario(record.times, record.values, scenario, np.random.default_rng(int(rng.integers(0, 2**32 - 1))))
            pert_times, pert_values, pert_sampled = cap_series_for_segmentation(pert_times, pert_values, max_points)
            pert = segment_curve(
                pert_times,
                pert_values,
                max_segments=6,
                min_size=2,
                penalty_scale=0.90 if mode == "descriptor_bound" else 1.00,
                prior_segments=record.descriptor_prior_n_phases if mode == "descriptor_bound" else None,
                prior_strength=0.85 if mode == "descriptor_bound" else 0.0,
            )
            robustness_rows.append(
                {
                    "curve_id": record.curve_id,
                    "domain": record.domain,
                    "split_regime": record.split_regime,
                    "scenario": scenario,
                    "baseline_mode": mode,
                    "perturbed_mode": mode,
                    "n_observations_base": int(len(record.times)),
                    "n_observations_pert": int(len(pert_times)),
                    "sampled_for_segmentation": bool(sampled_for_segmentation or pert_sampled),
                    **compare_to_baseline(
                        baselines[mode],
                        {
                            "curve_rmse": float(pert["curve_rmse"]),
                            "n_segments": int(pert["n_segments"]),
                            "segments": pert["segments"],
                            "boundary_times": pert["boundary_times"],
                        },
                        duration=float(record.times[-1] - record.times[0]) if len(record.times) > 1 else 1.0,
                        truth_boundaries=truth_boundaries,
                        truth_program=truth_program,
                        truth_n_phases=truth_n_phases,
                    ),
                }
            )
    return baseline_rows, robustness_rows


def summarize_table(df: pd.DataFrame, group_cols: list[str], name: str) -> pd.DataFrame:
    rows = []
    for keys, g in df.groupby(group_cols, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {group_cols[idx]: keys[idx] for idx in range(len(group_cols))}
        row["n_rows"] = int(len(g))
        for col in [
            "best_curve_rmse",
            "boundary_variance",
            "mass_variance",
            "phase_count_variance",
            "primitive_entropy",
            "boundary_ece",
            "mean_boundary_confidence",
            "best_truth_boundary_f1",
            "best_truth_phase_count_accuracy",
            "best_truth_primitive_accuracy",
            "boundary_f1_vs_baseline",
            "boundary_shift_mean",
            "phase_count_delta",
            "primitive_overlap",
            "rmse_ratio",
            "rmse_delta",
            "truth_boundary_f1",
            "truth_phase_count_accuracy",
            "truth_primitive_accuracy",
        ]:
            if col in g.columns:
                row[f"{col}_mean"] = float(g[col].mean())
                row[f"{col}_median"] = float(g[col].median())
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.insert(0, "table_name", name)
    return summary


def load_real_records(interim_dir: Path, processed_dir: Path, descriptor_prior: pd.DataFrame) -> list[CurveRecord]:
    obs = pd.read_parquet(interim_dir / "release_obs.parquet")
    programs: dict[str, dict[str, object]] = {}
    program_path = processed_dir / "release_programs_contiguous.jsonl"
    if program_path.exists():
        with program_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    programs[str(row.get("curve_id"))] = row
    if "empirical_profile_flag" in obs.columns:
        obs = obs.loc[obs["empirical_profile_flag"].fillna(True).astype(bool)].copy()
    if programs:
        obs = obs.loc[obs["curve_id"].astype(str).isin(programs)].copy()
    prior_map = descriptor_prior.set_index("curve_id")["predicted_n_phases"].to_dict()
    records: list[CurveRecord] = []
    for curve_id, g in obs.groupby("curve_id", sort=False):
        g = g.sort_values("obs_index")
        times = g["time_day"].to_numpy(dtype=float)
        values = g["release_frac"].to_numpy(dtype=float)
        ref = programs.get(str(curve_id), {})
        truth_program = json.loads(json.dumps(ref)) if ref else None
        records.append(
            CurveRecord(
                curve_id=str(curve_id),
                domain="real",
                split_regime=str(g["system_family"].iloc[0]) if "system_family" in g else "real",
                times=times,
                values=values,
                descriptor_prior_n_phases=int(prior_map.get(curve_id, len(ref.get("phases", [])) or 0)) or None,
                truth_program=truth_program,
                truth_boundaries_day=None,
                truth_n_phases=None,
                truth_primitive_labels=None,
            )
        )
    return records


def load_synthetic_records(processed_dir: Path, sample_per_split: int, seed: int) -> list[CurveRecord]:
    syn = pd.read_parquet(processed_dir / "syn_curves.parquet")
    rng = np.random.default_rng(seed)
    records: list[CurveRecord] = []
    for split_regime in ["iid_reference", "parameter_range_holdout", "motif_holdout"]:
        curve_ids = syn.loc[syn["split_regime"] == split_regime, "curve_id"].drop_duplicates().to_numpy()
        if len(curve_ids) == 0:
            continue
        choose = min(sample_per_split, len(curve_ids))
        sampled = rng.choice(curve_ids, size=choose, replace=False)
        for curve_id in sampled:
            g = syn[syn["curve_id"] == curve_id].sort_values("obs_index")
            first = g.iloc[0]
            truth_program = json.loads(first["truth_program_json"])
            truth_meta = json.loads(first["truth_meta_json"])
            records.append(
                CurveRecord(
                    curve_id=str(curve_id),
                    domain="synthetic",
                    split_regime=split_regime,
                    times=g["time_day"].to_numpy(dtype=float),
                    values=g["release_frac"].to_numpy(dtype=float),
                    descriptor_prior_n_phases=int(first["truth_n_phases"]),
                    truth_program=truth_program,
                    truth_boundaries_day=[float(x) for x in json.loads(first["truth_boundaries_json"])],
                    truth_n_phases=int(first["truth_n_phases"]),
                    truth_primitive_labels=[str(x) for x in json.loads(first["truth_primitives_json"])],
                )
            )
    return records


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    interim_dir = (root / args.interim_dir).resolve()
    processed_dir = (root / args.processed_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    descriptor_prior = pd.read_parquet(processed_dir / "descriptor_prior_predictions.parquet")
    real_records = load_real_records(interim_dir, processed_dir, descriptor_prior)
    synthetic_records = load_synthetic_records(processed_dir, args.synthetic_sample_per_split, args.seed)
    records = real_records + synthetic_records

    print(f"[stage10] analysing {len(real_records)} real curves and {len(synthetic_records)} synthetic curves")

    n_jobs = min(max(os.cpu_count() - 1 if os.cpu_count() else 1, 1), 16)
    tasks = (
        delayed(analyze_record)(
            record,
            args.n_inits,
            args.max_segmentation_points,
            int(np.random.default_rng(args.seed + idx).integers(0, 2**32 - 1)),
        )
        for idx, record in enumerate(records)
    )
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=0)(tasks)

    ident_rows: list[dict[str, object]] = []
    robustness_rows: list[dict[str, object]] = []
    for baseline_rows, robustness in results:
        ident_rows.extend(baseline_rows)
        robustness_rows.extend(robustness)

    ident_df = pd.DataFrame(ident_rows)
    robustness_df = pd.DataFrame(robustness_rows)

    ident_path = results_dir / "identifiability_report.csv"
    ident_df.to_csv(ident_path, index=False)
    ident_summary = summarize_table(ident_df, ["domain", "mode"], "identifiability")
    ident_summary_path = results_dir / "identifiability_summary.csv"
    ident_summary.to_csv(ident_summary_path, index=False)

    robustness_path = results_dir / "robustness_report.csv"
    robustness_df.to_csv(robustness_path, index=False)
    robustness_summary = summarize_table(robustness_df, ["domain", "scenario", "baseline_mode", "perturbed_mode"], "robustness")
    robustness_summary_path = results_dir / "robustness_summary.csv"
    robustness_summary.to_csv(robustness_summary_path, index=False)

    qc = {
        "status": "PASS"
        if len(ident_df) == 2 * len(records)
        and not ident_df.empty
        and not robustness_df.empty
        and {"real", "synthetic"}.issubset(set(ident_df["domain"]))
        else "PARTIAL",
        "n_real_curves": int(len(real_records)),
        "n_synthetic_curves": int(len(synthetic_records)),
        "ident_rows": int(len(ident_df)),
        "robustness_rows": int(len(robustness_df)),
        "n_jobs": int(n_jobs),
        "n_inits": int(args.n_inits),
        "max_segmentation_points": int(args.max_segmentation_points),
        "sampled_identifiability_rows": int(ident_df["sampled_for_segmentation"].sum()) if "sampled_for_segmentation" in ident_df else 0,
        "sampled_robustness_rows": int(robustness_df["sampled_for_segmentation"].sum()) if "sampled_for_segmentation" in robustness_df else 0,
        "identifiability_path": str(ident_path),
        "robustness_path": str(robustness_path),
        "identifiability_summary_path": str(ident_summary_path),
        "robustness_summary_path": str(robustness_summary_path),
        "mean_boundary_variance": float(ident_df["boundary_variance"].mean()),
        "mean_phase_count_variance": float(ident_df["phase_count_variance"].mean()),
        "mean_primitive_entropy": float(ident_df["primitive_entropy"].mean()),
        "mean_boundary_f1_truth": float(ident_df["best_truth_boundary_f1"].dropna().mean()) if ident_df["best_truth_boundary_f1"].notna().any() else np.nan,
    }
    (logs_dir / "stage10_identifiability_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
