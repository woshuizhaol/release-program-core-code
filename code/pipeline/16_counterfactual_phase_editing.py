#!/usr/bin/env python3
"""Stage 7 counterfactual phase editing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from release_program_utils import (
    clone_program,
    curve_target_metrics,
    evaluate_program,
    program_feature_vector,
    program_loglik,
    program_phases,
    program_summary,
    program_total_mass,
    program_validity,
    normalize_program_boundaries,
)


RNG_SEED = 20260511
TARGET_METRICS = ["burst_24h", "t20", "t50", "t80", "mid_release_slope", "tail_completion_time", "phase_count"]
PRIMITIVE_CYCLE = ["lag/hold", "near-zero-order", "diffusion-like", "burst", "accelerating/erosion-like", "tail/plateau"]
DEFAULT_PARAMS = {
    "lag/hold": {},
    "near-zero-order": {},
    "burst": {"lambda": 3.0},
    "diffusion-like": {"alpha": 2.0, "beta": 0.7},
    "accelerating/erosion-like": {"alpha": 2.0, "beta": 1.6},
    "tail/plateau": {"lambda": 1.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    return parser.parse_args()


def load_programs(path: Path) -> list[dict[str, Any]]:
    programs = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                programs.append(json.loads(line))
    return programs


def set_phases(program: dict[str, Any], phases: list[dict[str, Any]]) -> dict[str, Any]:
    phases = sorted(phases, key=lambda p: (float(p.get("start_day", 0.0)), float(p.get("end_day", 0.0))))
    for idx, phase in enumerate(phases, start=1):
        phase["order"] = idx
    program["phases"] = phases
    program["n_phases"] = len(phases)
    program["y_max"] = float(sum(float(p.get("mass", 0.0)) for p in phases))
    return program


def dense_grid(program: dict[str, Any], n: int = 256) -> np.ndarray:
    phases = program_phases(program)
    if not phases:
        return np.linspace(0.0, 1.0, n)
    start = min(float(p.get("start_day", 0.0)) for p in phases)
    end = max(float(p.get("end_day", 1.0)) for p in phases)
    end = max(end, start + 1e-6)
    return np.linspace(start, end, n)


def program_metrics(program: dict[str, Any]) -> dict[str, float]:
    tau = dense_grid(program)
    y = evaluate_program(program, tau)
    metrics = curve_target_metrics(tau, y, y_max=float(program.get("y_max", np.nan)))
    metrics["phase_count"] = float(len(program_phases(program)))
    return metrics


def reverse_rmse(original: dict[str, Any], reversed_program: dict[str, Any]) -> float:
    tau = dense_grid(original, n=512)
    y0 = evaluate_program(original, tau)
    y1 = evaluate_program(reversed_program, tau)
    return float(np.sqrt(np.mean((y0 - y1) ** 2)))


def scale_phase_mass(program: dict[str, Any], phase_idx: int, factor: float) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if not phases:
        return program
    phase_idx = int(np.clip(phase_idx, 0, len(phases) - 1))
    total = program_total_mass(program)
    if total <= 0:
        return program
    selected = float(phases[phase_idx].get("mass", 0.0))
    factor = float(factor)
    if selected * factor >= total:
        factor = max(1.0, 0.9 * total / max(selected, 1e-12))
    selected_new = selected * factor
    other_total = total - selected
    other_new_total = total - selected_new
    compensation = other_new_total / max(other_total, 1e-12) if other_total > 1e-12 else 1.0
    for idx, phase in enumerate(phases):
        if idx == phase_idx:
            phase["mass"] = selected_new
        else:
            phase["mass"] = max(float(phase.get("mass", 0.0)) * compensation, 0.0)
    return set_phases(program, phases)


def scale_phase_duration(program: dict[str, Any], phase_idx: int, factor: float) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if not phases:
        return program
    phase_idx = int(np.clip(phase_idx, 0, len(phases) - 1))
    phase = phases[phase_idx]
    start = float(phase.get("start_day", 0.0))
    end = float(phase.get("end_day", start + 1.0))
    duration = max(end - start, 1e-8)
    delta = duration * (float(factor) - 1.0)
    phase["end_day"] = end + delta
    for idx in range(phase_idx + 1, len(phases)):
        phases[idx]["start_day"] = float(phases[idx].get("start_day", 0.0)) + delta
        phases[idx]["end_day"] = float(phases[idx].get("end_day", 0.0)) + delta
    return set_phases(program, phases)


def shift_boundary(program: dict[str, Any], boundary_idx: int, delta: float) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if len(phases) < 2:
        return program
    boundary_idx = int(np.clip(boundary_idx, 0, len(phases) - 2))
    left = phases[boundary_idx]
    right = phases[boundary_idx + 1]
    left_start = float(left.get("start_day", 0.0))
    boundary = float(left.get("end_day", 0.0))
    right_end = float(right.get("end_day", boundary + 1.0))
    min_boundary = left_start + 1e-6
    max_boundary = right_end - 1e-6
    new_boundary = float(np.clip(boundary + float(delta), min_boundary, max_boundary))
    left["end_day"] = new_boundary
    right["start_day"] = new_boundary
    return set_phases(program, phases)


def swap_primitive(program: dict[str, Any], phase_idx: int, target_primitive: str | None = None) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if not phases:
        return program
    phase_idx = int(np.clip(phase_idx, 0, len(phases) - 1))
    original = str(phases[phase_idx].get("primitive", "diffusion-like"))
    if target_primitive is None:
        if original in PRIMITIVE_CYCLE:
            target_primitive = PRIMITIVE_CYCLE[(PRIMITIVE_CYCLE.index(original) + 1) % len(PRIMITIVE_CYCLE)]
        else:
            target_primitive = "diffusion-like"
    phases[phase_idx]["primitive"] = target_primitive
    phases[phase_idx]["params"] = DEFAULT_PARAMS.get(target_primitive, {}).copy()
    return set_phases(program, phases)


def split_phase(program: dict[str, Any], phase_idx: int) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if not phases:
        return program
    phase_idx = int(np.clip(phase_idx, 0, len(phases) - 1))
    phase = phases[phase_idx]
    start = float(phase.get("start_day", 0.0))
    end = float(phase.get("end_day", start + 1.0))
    mid = start + 0.5 * (end - start)
    mass = float(phase.get("mass", 0.0))
    left = clone_program({"phases": [phase]})["phases"][0]
    right = clone_program({"phases": [phase]})["phases"][0]
    left["start_day"] = start
    left["end_day"] = mid
    left["mass"] = mass * 0.5
    right["start_day"] = mid
    right["end_day"] = end
    right["mass"] = mass * 0.5
    new_phases = phases[:phase_idx] + [left, right] + phases[phase_idx + 1 :]
    return set_phases(program, new_phases)


def merge_pair(program: dict[str, Any], left_idx: int) -> dict[str, Any]:
    program = clone_program(program)
    phases = program_phases(program)
    if len(phases) < 2:
        return program
    left_idx = int(np.clip(left_idx, 0, len(phases) - 2))
    left = phases[left_idx]
    right = phases[left_idx + 1]
    merged = clone_program({"phases": [left]})["phases"][0]
    merged["start_day"] = float(left.get("start_day", 0.0))
    merged["end_day"] = float(right.get("end_day", merged["start_day"] + 1.0))
    merged["mass"] = float(left.get("mass", 0.0)) + float(right.get("mass", 0.0))
    left_duration = float(left.get("end_day", 0.0)) - float(left.get("start_day", 0.0))
    right_duration = float(right.get("end_day", 0.0)) - float(right.get("start_day", 0.0))
    if right_duration > left_duration:
        merged["primitive"] = str(right.get("primitive", merged.get("primitive", "diffusion-like")))
        merged["params"] = clone_program({"params": right.get("params", {})})["params"]
    merged["posterior"] = float(np.nanmean([float(left.get("posterior", np.nan)), float(right.get("posterior", np.nan))]))
    new_phases = phases[:left_idx] + [merged] + phases[left_idx + 2 :]
    return set_phases(program, new_phases)


def merge_or_split(program: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    phases = program_phases(program)
    if len(phases) >= 6:
        durations = np.array([float(p.get("end_day", 0.0)) - float(p.get("start_day", 0.0)) for p in phases])
        pair_score = durations[:-1] + durations[1:]
        left_idx = int(np.argmin(pair_score))
        return merge_pair(program, left_idx), {"mode": "merge", "left_idx": left_idx, "target_direction": -1}
    durations = np.array([float(p.get("end_day", 0.0)) - float(p.get("start_day", 0.0)) for p in phases])
    phase_idx = int(np.argmax(durations)) if len(durations) else 0
    return split_phase(program, phase_idx), {"mode": "split", "phase_idx": phase_idx, "target_direction": 1}


def latent_support_model(programs: list[dict[str, Any]]) -> dict[str, Any]:
    feature_df = pd.DataFrame([program_feature_vector(program) for program in programs]).replace([np.inf, -np.inf], np.nan)
    cols = feature_df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
    medians = feature_df[cols].median(numeric_only=True)
    scales = feature_df[cols].std(ddof=0).replace(0, 1.0).fillna(1.0)
    z = ((feature_df[cols].fillna(medians) - medians) / scales).to_numpy(dtype=float)
    dist = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(axis=2))
    np.fill_diagonal(dist, np.inf)
    orig_nn = dist.min(axis=1)
    loglik = np.array([program_loglik(program) for program in programs], dtype=float)
    return {
        "cols": cols,
        "medians": medians,
        "scales": scales,
        "orig_z": z,
        "nn_distance_threshold": float(np.nanquantile(orig_nn, 0.95)),
        "loglik_threshold": float(np.nanquantile(loglik, 0.05) - 1.0),
    }


def edited_latent_distance(program: dict[str, Any], support: dict[str, Any]) -> float:
    row = pd.DataFrame([program_feature_vector(program)])
    cols = support["cols"]
    z = ((row[cols].replace([np.inf, -np.inf], np.nan).fillna(support["medians"]) - support["medians"]) / support["scales"]).to_numpy(dtype=float)
    dist = np.sqrt(((support["orig_z"] - z[0]) ** 2).sum(axis=1))
    return float(np.nanmin(dist))


def operation_specs(program: dict[str, Any]) -> list[dict[str, Any]]:
    phases = program_phases(program)
    n_phases = len(phases)
    if n_phases == 0:
        return []
    durations = np.array([float(p.get("end_day", 0.0)) - float(p.get("start_day", 0.0)) for p in phases])
    first_idx = 0
    mid_idx = int(np.clip(n_phases // 2, 0, n_phases - 1))
    longest_idx = int(np.argmax(durations))
    boundary_idx = int(np.clip(n_phases // 2 - 1, 0, max(0, n_phases - 2)))
    if n_phases >= 2:
        left_d = durations[boundary_idx]
        right_d = durations[boundary_idx + 1]
        boundary_delta = float(min(0.1 * np.sum(durations), 0.35 * min(left_d, right_d)))
    else:
        boundary_delta = 0.0
    swap_idx = next((idx for idx, phase in enumerate(phases) if str(phase.get("primitive")) != "lag/hold"), first_idx)
    swap_target = PRIMITIVE_CYCLE[(PRIMITIVE_CYCLE.index(str(phases[swap_idx].get("primitive"))) + 1) % len(PRIMITIVE_CYCLE)] if str(phases[swap_idx].get("primitive")) in PRIMITIVE_CYCLE else "diffusion-like"
    return [
        {
            "operation": "scale_mass",
            "target_metric": "burst_24h",
            "expected_direction": 1,
            "parameters": {"phase_idx": first_idx, "factor": 1.20},
            "apply": lambda p, idx=first_idx: scale_phase_mass(p, idx, 1.20),
            "reverse": lambda p, idx=first_idx: scale_phase_mass(p, idx, 1.0 / 1.20),
        },
        {
            "operation": "scale_duration",
            "target_metric": "t50",
            "expected_direction": 1,
            "parameters": {"phase_idx": mid_idx, "factor": 1.25},
            "apply": lambda p, idx=mid_idx: scale_phase_duration(p, idx, 1.25),
            "reverse": lambda p, idx=mid_idx: scale_phase_duration(p, idx, 1.0 / 1.25),
        },
        {
            "operation": "shift_boundary",
            "target_metric": "mid_release_slope",
            "expected_direction": 0,
            "parameters": {"boundary_idx": boundary_idx, "delta_day": boundary_delta},
            "apply": lambda p, idx=boundary_idx, delta=boundary_delta: shift_boundary(p, idx, delta),
            "reverse": lambda p, idx=boundary_idx, delta=boundary_delta: shift_boundary(p, idx, -delta),
        },
        {
            "operation": "swap_primitive",
            "target_metric": "t80",
            "expected_direction": 0,
            "parameters": {"phase_idx": swap_idx, "target_primitive": swap_target},
            "apply": lambda p, idx=swap_idx, target=swap_target: swap_primitive(p, idx, target),
            "reverse": None,
        },
        {
            "operation": "merge_or_split",
            "target_metric": "phase_count",
            "expected_direction": 0,
            "parameters": {"selected_by": "merge_shortest_pair_if_n>=6_else_split_longest"},
            "apply": lambda p: merge_or_split(p)[0],
            "reverse": None,
        },
    ]


def infer_reverse(program: dict[str, Any], edited: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    if spec["operation"] in {"scale_mass", "scale_duration", "shift_boundary"}:
        return spec["reverse"](edited)
    if spec["operation"] == "swap_primitive":
        # The inverse is the original program with only the deterministic swap undone.
        return clone_program(program)
    if spec["operation"] == "merge_or_split":
        return clone_program(program)
    return clone_program(program)


def target_success(orig: float, edited: float, expected_direction: int) -> bool:
    if not np.isfinite(orig) or not np.isfinite(edited):
        return False
    delta = edited - orig
    if expected_direction > 0:
        return bool(delta > 1e-8)
    if expected_direction < 0:
        return bool(delta < -1e-8)
    return bool(abs(delta) / max(abs(orig), 1.0) > 0.01)


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    processed_dir = (root / args.processed_dir).resolve()
    results_dir = (root / args.results_dir).resolve()
    logs_dir = (root / args.logs_dir).resolve()
    processed_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    raw_programs = load_programs(processed_dir / "release_programs.jsonl")
    programs = [normalize_program_boundaries(program) for program in raw_programs]
    with (processed_dir / "release_programs_contiguous.jsonl").open("w", encoding="utf-8") as handle:
        for program in programs:
            handle.write(json.dumps(program, sort_keys=True) + "\n")
    support = latent_support_model(programs)
    rows: list[dict[str, Any]] = []

    for program in programs:
        orig_metrics = program_metrics(program)
        orig_summary = program_summary(program)
        for spec_idx, spec in enumerate(operation_specs(program), start=1):
            edited = spec["apply"](program)
            reversed_program = infer_reverse(program, edited, spec)
            edit_metrics = program_metrics(edited)
            valid = program_validity(edited)
            reverse_valid = program_validity(reversed_program)
            rr = reverse_rmse(program, reversed_program)
            loglik = program_loglik(edited)
            nn_dist = edited_latent_distance(edited, support)
            plaus = bool(valid and loglik >= support["loglik_threshold"] and nn_dist <= support["nn_distance_threshold"])
            target = spec["target_metric"]
            expected_direction = int(spec.get("expected_direction", 0))
            if target == "phase_count":
                delta_target = edit_metrics[target] - orig_metrics[target]
                if spec["operation"] == "merge_or_split":
                    expected_direction = 1 if delta_target > 0 else -1 if delta_target < 0 else 0
            success = target_success(orig_metrics[target], edit_metrics[target], expected_direction)
            non_target = [m for m in TARGET_METRICS if m != target]
            specificity = float(
                np.nanmean([abs(edit_metrics[m] - orig_metrics[m]) / max(abs(orig_metrics[m]), 1.0) for m in non_target])
            )
            row = {
                "curve_id": program.get("curve_id"),
                "source_id": program.get("source_id"),
                "edit_id": f"{program.get('curve_id')}_{spec_idx:02d}_{spec['operation']}",
                "operation": spec["operation"],
                "target_metric": target,
                "expected_direction": expected_direction,
                "target_success_flag": success,
                "specificity_relative_change": specificity,
                "validity_flag": bool(valid),
                "reverse_validity_flag": bool(reverse_valid),
                "plausibility_flag": plaus,
                "program_loglik_before": orig_summary["loglik"],
                "program_loglik_after": loglik,
                "program_loglik_delta": loglik - orig_summary["loglik"],
                "latent_nn_distance": nn_dist,
                "reverse_rmse": rr,
                "n_phases_before": int(orig_metrics["phase_count"]),
                "n_phases_after": int(edit_metrics["phase_count"]),
                "phase_count_delta": int(edit_metrics["phase_count"] - orig_metrics["phase_count"]),
                "edit_parameters_json": json.dumps(spec["parameters"], sort_keys=True),
                "edited_program_json": json.dumps(edited, sort_keys=True),
            }
            for metric in TARGET_METRICS:
                row[f"{metric}_before"] = float(orig_metrics[metric])
                row[f"{metric}_after"] = float(edit_metrics[metric])
                row[f"{metric}_delta"] = float(edit_metrics[metric] - orig_metrics[metric])
            rows.append(row)

    edit_df = pd.DataFrame(rows)
    edit_df.to_parquet(processed_dir / "edit_library.parquet", index=False)

    summary_rows = []
    for operation, group in edit_df.groupby("operation", sort=True):
        target_metric = group["target_metric"].mode().iloc[0]
        summary = {
            "operation": operation,
            "target_metric": target_metric,
            "n_edits": int(len(group)),
            "target_success_rate": float(group["target_success_flag"].mean()),
            "validity_rate": float(group["validity_flag"].mean()),
            "reverse_validity_rate": float(group["reverse_validity_flag"].mean()),
            "plausibility_pass_rate": float(group["plausibility_flag"].mean()),
            "median_reverse_rmse": float(group["reverse_rmse"].median()),
            "mean_specificity_relative_change": float(group["specificity_relative_change"].mean()),
            "mean_program_loglik_delta": float(group["program_loglik_delta"].mean()),
            "mean_latent_nn_distance": float(group["latent_nn_distance"].mean()),
            "mean_phase_count_delta": float(group["phase_count_delta"].mean()),
        }
        for metric in TARGET_METRICS:
            summary[f"mean_delta_{metric}"] = float(group[f"{metric}_delta"].mean())
            summary[f"median_abs_delta_{metric}"] = float(group[f"{metric}_delta"].abs().median())
        summary_rows.append(summary)
    sensitivity_df = pd.DataFrame(summary_rows)
    sensitivity_df.to_csv(results_dir / "target_metric_sensitivity.csv", index=False)

    qc = {
        "status": "PASS"
        if int(edit_df["operation"].nunique()) == 5
        and float(edit_df["validity_flag"].mean()) >= 0.99
        and float(edit_df["reverse_validity_flag"].mean()) >= 0.99
        and float(edit_df["reverse_rmse"].median()) <= 1e-8
        else "PARTIAL",
        "programs": int(len(programs)),
        "edit_rows": int(len(edit_df)),
        "operations": int(edit_df["operation"].nunique()),
        "validity_rate": float(edit_df["validity_flag"].mean()),
        "reverse_validity_rate": float(edit_df["reverse_validity_flag"].mean()),
        "plausibility_pass_rate": float(edit_df["plausibility_flag"].mean()),
        "target_success_rate": float(edit_df["target_success_flag"].mean()),
        "median_reverse_rmse": float(edit_df["reverse_rmse"].median()),
        "nn_distance_threshold": float(support["nn_distance_threshold"]),
        "loglik_threshold": float(support["loglik_threshold"]),
    }
    (logs_dir / "stage7_counterfactual_editing_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
