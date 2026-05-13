#!/usr/bin/env python3
"""Stage 9 synthetic benchmark for release grammar recovery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recovery_benchmark_utils import (
    apply_sampling_noise,
    boundary_confidences,
    boundary_f1,
    build_reference_schedules,
    dense_truth_profile,
    entropy,
    phase_count_accuracy,
    primitive_accuracy,
    sample_schedule,
    simulate_truth_program,
    true_phase_index,
    segment_curve,
)


RNG_SEED = 20260511
N_SYNTH_CURVES = 10000
SPLIT_COUNTS = {
    "iid_reference": 7000,
    "parameter_range_holdout": 1500,
    "motif_holdout": 1500,
}
NOISE_CHOICES = {
    "iid_reference": [
        "gaussian_1pct",
        "gaussian_3pct",
        "digitized",
        "missing_early",
        "sparse_6",
        "combined_stress",
    ],
    "parameter_range_holdout": [
        "gaussian_3pct",
        "digitized",
        "missing_early",
        "sparse_4",
        "sparse_8",
        "combined_stress",
    ],
    "motif_holdout": [
        "gaussian_1pct",
        "gaussian_3pct",
        "digitized",
        "missing_early",
        "sparse_6",
        "combined_stress",
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--n-curves", type=int, default=N_SYNTH_CURVES)
    return parser.parse_args()


def choose_split_regime(idx: int, n_curves: int) -> str:
    split_order = ["iid_reference", "parameter_range_holdout", "motif_holdout"]
    target = int(round(n_curves * 0.70))
    if idx < target:
        return split_order[0]
    if idx < target + int(round(n_curves * 0.15)):
        return split_order[1]
    return split_order[2]


def boundary_match_outcomes(true_times: list[float], pred_times: list[float], tolerance: float) -> list[bool]:
    matched_true: set[int] = set()
    outcomes: list[bool] = []
    for pred in pred_times:
        best_idx = None
        best_dist = None
        for idx, truth in enumerate(true_times):
            if idx in matched_true:
                continue
            dist = abs(float(pred) - float(truth))
            if dist <= tolerance and (best_dist is None or dist < best_dist):
                best_idx = idx
                best_dist = dist
        if best_idx is not None:
            matched_true.add(best_idx)
            outcomes.append(True)
        else:
            outcomes.append(False)
    return outcomes


def build_curve_record(
    curve_id: str,
    split_regime: str,
    program: dict[str, object],
    meta: dict[str, object],
    schedule_id: int,
    schedule: np.ndarray,
    noise_mode: str,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, dict[str, object]]:
    clean_grid, clean_release = dense_truth_profile(program, float(meta["total_duration_day"]))
    clean_obs = np.interp(schedule, clean_grid, clean_release)
    obs_times, obs_release, noise_meta = apply_sampling_noise(schedule, clean_obs, rng, noise_mode)
    if len(obs_times) < 4:
        keep = np.linspace(0, len(schedule) - 1, max(4, len(schedule))).round().astype(int)
        keep = np.unique(keep)
        obs_times = schedule[keep]
        obs_release = np.interp(obs_times, clean_grid, clean_release)
        obs_release = np.clip(obs_release + rng.normal(0.0, 0.01, size=obs_release.size), 0.0, 1.2)

    pred = segment_curve(obs_times, obs_release, max_segments=6, min_size=2, penalty_scale=1.05)
    median_dt = float(np.median(np.diff(obs_times))) if len(obs_times) > 1 else 0.25
    tolerance = max(0.15, 2.0 * median_dt, 0.10 * float(meta["total_duration_day"]))
    b_f1 = boundary_f1(list(meta["truth_boundaries_day"]), pred["boundary_times"], tolerance)
    primitive_metrics = primitive_accuracy(program, pred["segments"])
    phase_metrics = phase_count_accuracy(int(meta["truth_n_phases"]), int(pred["n_segments"]))
    confs = boundary_confidences(pred["segments"], pred["boundary_times"])
    outcomes = boundary_match_outcomes(list(meta["truth_boundaries_day"]), pred["boundary_times"], tolerance)
    boundary_ece = float(np.nan if not confs else np.mean(np.abs(np.asarray(confs) - np.asarray(outcomes, dtype=float))))

    rows = []
    truth_boundaries = list(meta["truth_boundaries_day"])
    truth_program_json = json.dumps(program, sort_keys=True, ensure_ascii=False)
    truth_meta_json = json.dumps(meta, sort_keys=True, ensure_ascii=False)
    for obs_index, (time_day, clean_value, noisy_value) in enumerate(zip(obs_times, np.interp(obs_times, clean_grid, clean_release), obs_release), start=1):
        rows.append(
            {
                "curve_id": curve_id,
                "obs_index": obs_index,
                "time_day": float(time_day),
                "release_frac_clean": float(clean_value),
                "release_frac": float(noisy_value),
                "truth_phase_index": int(true_phase_index(program, float(time_day))),
                "truth_n_phases": int(meta["truth_n_phases"]),
                "truth_primitives_json": json.dumps(list(meta["truth_primitives"]), ensure_ascii=False),
                "truth_boundaries_json": json.dumps(truth_boundaries, ensure_ascii=False),
                "truth_program_json": truth_program_json,
                "truth_meta_json": truth_meta_json,
                "split_regime": split_regime,
                "noise_mode": noise_mode,
                "schedule_id": int(schedule_id),
                "motif_class": str(meta["motif_class"]),
                "total_duration_day": float(meta["total_duration_day"]),
                "n_observations": int(len(obs_times)),
                "gaussian_sigma": float(noise_meta["gaussian_sigma"]),
                "digitization_step": float(noise_meta["digitization_step"]),
                "is_missing_early": int(noise_meta["is_missing_early"]),
                "is_sparse": int(noise_meta["is_sparse"]),
            }
        )

    curve_row = {
        "curve_id": curve_id,
        "split_regime": split_regime,
        "noise_mode": noise_mode,
        "schedule_id": int(schedule_id),
        "motif_class": str(meta["motif_class"]),
        "truth_n_phases": int(meta["truth_n_phases"]),
        "observed_n_points": int(len(obs_times)),
        "total_duration_day": float(meta["total_duration_day"]),
        "boundary_precision": float(b_f1["precision"]),
        "boundary_recall": float(b_f1["recall"]),
        "boundary_f1": float(b_f1["f1"]),
        "boundary_tp": int(b_f1["tp"]),
        "boundary_fp": int(b_f1["fp"]),
        "boundary_fn": int(b_f1["fn"]),
        "phase_count_accuracy": float(phase_metrics["accuracy"]),
        "phase_count_abs_error": float(phase_metrics["abs_error"]),
        "phase_count_signed_error": float(phase_metrics["signed_error"]),
        "primitive_accuracy": float(primitive_metrics["accuracy"]),
        "primitive_weighted_accuracy": float(primitive_metrics["weighted_accuracy"]),
        "n_pred_segments": int(pred["n_segments"]),
        "curve_rmse": float(pred["curve_rmse"]),
        "selected_bic": float(pred["selected_bic"]),
        "mean_boundary_confidence": float(np.mean(confs)) if confs else 0.0,
        "boundary_ece": float(boundary_ece),
        "truth_boundaries_json": json.dumps(truth_boundaries, ensure_ascii=False),
        "truth_program_json": truth_program_json,
        "truth_meta_json": truth_meta_json,
    }
    return pd.DataFrame(rows), curve_row


def summarize_benchmark(curve_metrics: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["split_regime", "noise_mode"]
    rows = []
    for keys, g in curve_metrics.groupby(group_cols, sort=True):
        row = {
            "split_regime": keys[0],
            "noise_mode": keys[1],
            "n_curves": int(len(g)),
            "boundary_precision_mean": float(g["boundary_precision"].mean()),
            "boundary_recall_mean": float(g["boundary_recall"].mean()),
            "boundary_f1_mean": float(g["boundary_f1"].mean()),
            "phase_count_accuracy_mean": float(g["phase_count_accuracy"].mean()),
            "phase_count_abs_error_mean": float(g["phase_count_abs_error"].mean()),
            "primitive_accuracy_mean": float(g["primitive_accuracy"].mean()),
            "primitive_weighted_accuracy_mean": float(g["primitive_weighted_accuracy"].mean()),
            "n_pred_segments_mean": float(g["n_pred_segments"].mean()),
            "curve_rmse_mean": float(g["curve_rmse"].mean()),
            "curve_rmse_median": float(g["curve_rmse"].median()),
            "boundary_ece_mean": float(g["boundary_ece"].mean()),
            "mean_boundary_confidence": float(g["mean_boundary_confidence"].mean()),
        }
        rows.append(row)

    overall = {
        "split_regime": "overall",
        "noise_mode": "all",
        "n_curves": int(len(curve_metrics)),
        "boundary_precision_mean": float(curve_metrics["boundary_precision"].mean()),
        "boundary_recall_mean": float(curve_metrics["boundary_recall"].mean()),
        "boundary_f1_mean": float(curve_metrics["boundary_f1"].mean()),
        "phase_count_accuracy_mean": float(curve_metrics["phase_count_accuracy"].mean()),
        "phase_count_abs_error_mean": float(curve_metrics["phase_count_abs_error"].mean()),
        "primitive_accuracy_mean": float(curve_metrics["primitive_accuracy"].mean()),
        "primitive_weighted_accuracy_mean": float(curve_metrics["primitive_weighted_accuracy"].mean()),
        "n_pred_segments_mean": float(curve_metrics["n_pred_segments"].mean()),
        "curve_rmse_mean": float(curve_metrics["curve_rmse"].mean()),
        "curve_rmse_median": float(curve_metrics["curve_rmse"].median()),
        "boundary_ece_mean": float(curve_metrics["boundary_ece"].mean()),
        "mean_boundary_confidence": float(curve_metrics["mean_boundary_confidence"].mean()),
    }
    rows.append(overall)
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

    rng = np.random.default_rng(args.seed)
    release_obs = pd.read_parquet(interim_dir / "release_obs.parquet")
    if "empirical_profile_flag" in release_obs.columns:
        empirical_mask = release_obs["empirical_profile_flag"].fillna(True).astype(bool)
        excluded_modelled_rows = int((~empirical_mask).sum())
        release_obs = release_obs.loc[empirical_mask].copy()
    else:
        excluded_modelled_rows = 0
    reference_schedules = build_reference_schedules(release_obs)

    curve_rows = []
    long_rows = []
    programs_rows = []
    schedule_count = len(reference_schedules)

    for idx in range(int(args.n_curves)):
        split_regime = choose_split_regime(idx, int(args.n_curves))
        curve_id = f"syn_{idx:05d}"
        program, meta = simulate_truth_program(rng, curve_id=curve_id, regime=split_regime)
        schedule_id = int(rng.integers(0, schedule_count))
        schedule = sample_schedule(reference_schedules, float(meta["total_duration_day"]), rng)
        noise_mode = str(rng.choice(NOISE_CHOICES[split_regime]))
        obs_long, curve_row = build_curve_record(
            curve_id=curve_id,
            split_regime=split_regime,
            program=program,
            meta=meta,
            schedule_id=schedule_id,
            schedule=schedule,
            noise_mode=noise_mode,
            rng=rng,
        )
        long_rows.append(obs_long)
        curve_rows.append(curve_row)
        programs_rows.append(
            {
                "curve_id": curve_id,
                "split_regime": split_regime,
                "truth_n_phases": int(meta["truth_n_phases"]),
                "truth_boundaries_json": json.dumps(list(meta["truth_boundaries_day"]), ensure_ascii=False),
                "truth_primitives_json": json.dumps(list(meta["truth_primitives"]), ensure_ascii=False),
                "truth_program_json": json.dumps(program, sort_keys=True, ensure_ascii=False),
                "truth_meta_json": json.dumps(meta, sort_keys=True, ensure_ascii=False),
            }
        )
        if (idx + 1) % 500 == 0:
            print(f"[stage9] generated {idx + 1}/{args.n_curves} curves")

    syn_curves = pd.concat(long_rows, ignore_index=True)
    curve_metrics = pd.DataFrame(curve_rows)
    syn_programs = pd.DataFrame(programs_rows)

    syn_curves_path = processed_dir / "syn_curves.parquet"
    syn_curves.to_parquet(syn_curves_path, index=False)
    syn_programs_path = processed_dir / "syn_programs.jsonl"
    with syn_programs_path.open("w", encoding="utf-8") as handle:
        for row in programs_rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")

    curve_metrics_path = results_dir / "syn_curve_metrics.csv"
    curve_metrics.to_csv(curve_metrics_path, index=False)
    benchmark_summary = summarize_benchmark(curve_metrics)
    benchmark_summary_path = results_dir / "syn_benchmark.csv"
    benchmark_summary.to_csv(benchmark_summary_path, index=False)

    qc = {
        "status": "PASS"
        if len(syn_curves) > 0
        and len(curve_metrics) == int(args.n_curves)
        and set(benchmark_summary["split_regime"]) >= {"iid_reference", "parameter_range_holdout", "motif_holdout", "overall"}
        else "PARTIAL",
        "n_curves": int(args.n_curves),
        "n_rows": int(len(syn_curves)),
        "curve_metrics_rows": int(len(curve_metrics)),
        "program_rows": int(len(programs_rows)),
        "split_counts": {k: int((curve_metrics["split_regime"] == k).sum()) for k in SPLIT_COUNTS},
        "noise_modes": sorted(curve_metrics["noise_mode"].unique().tolist()),
        "boundary_f1_mean": float(curve_metrics["boundary_f1"].mean()),
        "phase_count_accuracy_mean": float(curve_metrics["phase_count_accuracy"].mean()),
        "primitive_accuracy_mean": float(curve_metrics["primitive_accuracy"].mean()),
        "boundary_ece_mean": float(curve_metrics["boundary_ece"].mean()),
        "reference_schedule_curves": int(release_obs["curve_id"].nunique()) if "curve_id" in release_obs.columns else int(len(reference_schedules)),
        "modelled_profile_rows_excluded_from_reference_schedules": int(excluded_modelled_rows),
        "benchmark_summary_path": str(benchmark_summary_path),
        "syn_curves_path": str(syn_curves_path),
        "syn_programs_path": str(syn_programs_path),
    }
    (logs_dir / "stage9_synthetic_benchmark_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
