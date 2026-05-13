#!/usr/bin/env python3
"""Shared helpers for synthetic benchmark and identifiability analysis."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from release_program_utils import (
    clone_program,
    evaluate_program,
    normalize_program_boundaries,
    primitive_shape,
    program_phases,
)


PRIMITIVES = [
    "lag/hold",
    "near-zero-order",
    "diffusion-like",
    "burst",
    "accelerating/erosion-like",
    "tail/plateau",
]

MOTIF_LIBRARY = [
    ["lag/hold", "burst", "diffusion-like", "tail/plateau"],
    ["burst", "diffusion-like", "accelerating/erosion-like", "tail/plateau"],
    ["near-zero-order", "near-zero-order", "tail/plateau"],
    ["lag/hold", "near-zero-order", "tail/plateau"],
    ["burst", "tail/plateau"],
    ["lag/hold", "diffusion-like", "tail/plateau"],
]

TRANSITION_MATRIX = {
    "lag/hold": {
        "burst": 0.38,
        "near-zero-order": 0.26,
        "diffusion-like": 0.18,
        "accelerating/erosion-like": 0.10,
        "tail/plateau": 0.08,
    },
    "burst": {
        "diffusion-like": 0.38,
        "accelerating/erosion-like": 0.24,
        "tail/plateau": 0.20,
        "near-zero-order": 0.12,
        "lag/hold": 0.06,
    },
    "near-zero-order": {
        "diffusion-like": 0.32,
        "tail/plateau": 0.24,
        "burst": 0.18,
        "accelerating/erosion-like": 0.16,
        "lag/hold": 0.10,
    },
    "diffusion-like": {
        "tail/plateau": 0.30,
        "accelerating/erosion-like": 0.28,
        "near-zero-order": 0.20,
        "burst": 0.14,
        "lag/hold": 0.08,
    },
    "accelerating/erosion-like": {
        "tail/plateau": 0.34,
        "diffusion-like": 0.28,
        "near-zero-order": 0.16,
        "burst": 0.12,
        "lag/hold": 0.10,
    },
    "tail/plateau": {
        "tail/plateau": 0.46,
        "diffusion-like": 0.20,
        "near-zero-order": 0.14,
        "burst": 0.12,
        "lag/hold": 0.08,
    },
}

PRIMITIVE_MASS_WEIGHTS = {
    "lag/hold": 0.25,
    "near-zero-order": 1.00,
    "diffusion-like": 1.05,
    "burst": 1.35,
    "accelerating/erosion-like": 1.20,
    "tail/plateau": 0.80,
}


@dataclass
class SegmentFit:
    start_idx: int
    end_idx: int
    start_time: float
    end_time: float
    label: str
    label_confidence: float
    slope: float
    intercept: float
    rmse: float
    mass: float


def entropy(values: list[Any] | np.ndarray) -> float:
    arr = np.asarray(values)
    if arr.size == 0:
        return 0.0
    uniques, counts = np.unique(arr, return_counts=True)
    probs = counts.astype(float) / float(counts.sum())
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log(probs)))


def sample_primitive_sequence(rng: np.random.Generator, n_phases: int, motif_class: str) -> list[str]:
    if motif_class == "motif_holdout":
        motif = list(MOTIF_LIBRARY[int(rng.integers(0, len(MOTIF_LIBRARY)))])
        if n_phases <= len(motif):
            return motif[:n_phases]
        seq = motif[:]
        while len(seq) < n_phases:
            seq.append(str(rng.choice(PRIMITIVES)))
        return seq

    start_weights = np.array([0.10, 0.20, 0.18, 0.22, 0.16, 0.14], dtype=float)
    start_weights = start_weights / start_weights.sum()
    seq = [str(rng.choice(PRIMITIVES, p=start_weights))]
    for _ in range(1, n_phases):
        prev = seq[-1]
        choices = list(TRANSITION_MATRIX[prev].keys())
        probs = np.array(list(TRANSITION_MATRIX[prev].values()), dtype=float)
        probs = probs / probs.sum()
        seq.append(str(rng.choice(choices, p=probs)))
    return seq


def sample_total_duration(rng: np.random.Generator, regime: str) -> float:
    if regime == "parameter_range_holdout":
        raw = float(rng.lognormal(mean=1.1, sigma=0.55))
        return float(np.clip(raw, 0.8, 12.0))
    if regime == "motif_holdout":
        raw = float(rng.lognormal(mean=0.9, sigma=0.45))
        return float(np.clip(raw, 0.75, 9.0))
    raw = float(rng.lognormal(mean=0.8, sigma=0.40))
    return float(np.clip(raw, 0.60, 8.0))


def sample_schedule(reference_schedules: list[np.ndarray], total_duration: float, rng: np.random.Generator) -> np.ndarray:
    if reference_schedules:
        base = np.asarray(reference_schedules[int(rng.integers(0, len(reference_schedules)))], dtype=float)
    else:
        base = np.linspace(0.0, 1.0, int(rng.integers(6, 14)))
    base = np.unique(np.sort(base[np.isfinite(base)]))
    if base.size < 4:
        base = np.linspace(0.0, max(total_duration, 1.0), 6)
    span = float(max(base[-1], 1e-8))
    times = base / span * float(total_duration)
    times[0] = 0.0
    times[-1] = float(total_duration)
    return np.unique(np.round(times, 4))


def simulate_truth_program(
    rng: np.random.Generator,
    curve_id: str,
    regime: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if regime == "motif_holdout":
        n_phases = int(rng.integers(2, 5))
    elif regime == "parameter_range_holdout":
        n_phases = int(rng.integers(4, 7))
    else:
        n_phases = int(rng.integers(2, 6))

    primitives = sample_primitive_sequence(rng, n_phases=n_phases, motif_class=regime)
    total_duration = sample_total_duration(rng, regime)
    dur_alpha = np.linspace(1.2, 2.4, n_phases)
    if regime == "parameter_range_holdout":
        dur_alpha = dur_alpha * np.clip(rng.lognormal(mean=0.0, sigma=0.25, size=n_phases), 0.5, 2.0)
    durations = rng.dirichlet(dur_alpha) * total_duration
    durations = np.maximum(durations, 0.03 * total_duration / max(n_phases, 1))
    durations = durations / durations.sum() * total_duration

    mass_weights = np.array([PRIMITIVE_MASS_WEIGHTS[p] for p in primitives], dtype=float)
    mass_weights = mass_weights * np.clip(rng.lognormal(mean=0.0, sigma=0.25, size=n_phases), 0.5, 2.0)
    if regime == "parameter_range_holdout":
        mass_weights = mass_weights * np.clip(rng.lognormal(mean=0.0, sigma=0.35, size=n_phases), 0.35, 2.5)
    masses = mass_weights / mass_weights.sum()

    phases = []
    start = 0.0
    for idx, (primitive, duration, mass) in enumerate(zip(primitives, durations, masses), start=1):
        end = start + float(duration)
        params: dict[str, float] = {}
        if primitive == "burst":
            params = {"lambda": float(np.clip(rng.lognormal(mean=1.0, sigma=0.35), 0.8, 10.0))}
        elif primitive == "tail/plateau":
            params = {"lambda": float(np.clip(rng.lognormal(mean=0.1, sigma=0.30), 0.4, 4.0))}
        elif primitive == "diffusion-like":
            params = {
                "alpha": float(np.clip(rng.lognormal(mean=0.55, sigma=0.35), 0.5, 10.0)),
                "beta": float(np.clip(rng.normal(loc=0.75, scale=0.12), 0.15, 1.15)),
            }
        elif primitive == "accelerating/erosion-like":
            params = {
                "alpha": float(np.clip(rng.lognormal(mean=0.65, sigma=0.35), 0.5, 10.0)),
                "beta": float(np.clip(rng.normal(loc=1.65, scale=0.45), 1.05, 4.5)),
            }
        phases.append(
            {
                "order": idx,
                "primitive": primitive,
                "start_day": float(start),
                "end_day": float(end),
                "mass": float(mass),
                "params": params,
                "posterior": float(np.clip(rng.uniform(0.55, 0.99), 0.55, 0.99)),
            }
        )
        start = end

    program = {
        "curve_id": curve_id,
        "source_id": f"SYN_{curve_id}",
        "system_family": "synthetic",
        "motif_class": regime,
        "total_duration_day": float(total_duration),
        "phases": phases,
        "n_phases": len(phases),
        "y_max": 1.0,
    }
    program = normalize_program_boundaries(program)
    meta = {
        "curve_id": curve_id,
        "truth_n_phases": len(phases),
        "truth_boundaries_day": [float(p["end_day"]) for p in phases[:-1]],
        "truth_primitives": [str(p["primitive"]) for p in phases],
        "total_duration_day": float(total_duration),
        "motif_class": regime,
    }
    return program, meta


def build_reference_schedules(release_obs: "pd.DataFrame") -> list[np.ndarray]:
    schedules: list[np.ndarray] = []
    for _, g in release_obs.groupby("curve_id", sort=False):
        times = np.asarray(g.sort_values("obs_index")["time_day"], dtype=float)
        times = times[np.isfinite(times)]
        times = np.unique(np.round(times, 4))
        if times.size >= 4:
            schedules.append(times)
    if not schedules:
        schedules.append(np.linspace(0.0, 1.0, 8))
    return schedules


def true_phase_index(program: dict[str, Any], time_day: float) -> int:
    phases = program_phases(program)
    if not phases:
        return 0
    for idx, phase in enumerate(phases, start=1):
        if time_day <= float(phase.get("end_day", time_day)):
            return idx
    return len(phases)


def true_primitive_at_time(program: dict[str, Any], time_day: float) -> str:
    phases = program_phases(program)
    if not phases:
        return "lag/hold"
    for phase in phases:
        if time_day <= float(phase.get("end_day", time_day)):
            return str(phase.get("primitive", "diffusion-like"))
    return str(phases[-1].get("primitive", "tail/plateau"))


def dense_truth_profile(program: dict[str, Any], total_duration: float, dt: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    grid = np.arange(0.0, float(total_duration) + dt, dt)
    release = evaluate_program(program, grid)
    if np.nanmax(release) > 0:
        release = release / float(np.nanmax(release))
    release = np.clip(np.maximum.accumulate(release), 0.0, 1.0)
    release[0] = 0.0
    release[-1] = 1.0
    return grid, release


def apply_sampling_noise(
    times: np.ndarray,
    clean_release: np.ndarray,
    rng: np.random.Generator,
    noise_mode: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    times = np.asarray(times, dtype=float)
    clean_release = np.asarray(clean_release, dtype=float)
    observed = clean_release.copy()
    meta = {
        "gaussian_sigma": 0.0,
        "digitization_step": 0.0,
        "is_missing_early": 0.0,
        "is_sparse": 0.0,
    }

    if noise_mode in {"gaussian_1pct", "gaussian_3pct", "combined_stress"}:
        sigma = 0.01 if noise_mode == "gaussian_1pct" else 0.03
        if noise_mode == "combined_stress":
            sigma = float(rng.uniform(0.01, 0.03))
        observed = observed + rng.normal(0.0, sigma, size=observed.size)
        meta["gaussian_sigma"] = float(sigma)

    if noise_mode in {"digitized", "combined_stress"}:
        step = 0.01 if noise_mode == "digitized" else float(rng.choice([0.005, 0.01, 0.02]))
        observed = np.round(observed / step) * step
        observed = observed + rng.uniform(-0.5 * step, 0.5 * step, size=observed.size)
        meta["digitization_step"] = float(step)

    if noise_mode in {"missing_early", "combined_stress"} and len(times) >= 5:
        early_cut = min(1.0, float(times[-1]) * 0.25)
        keep = times >= early_cut
        if keep.sum() >= 4:
            times = times[keep]
            observed = observed[keep]
            meta["is_missing_early"] = 1.0

    if noise_mode.startswith("sparse") or noise_mode == "combined_stress":
        if noise_mode == "sparse_4":
            target_n = 4
        elif noise_mode == "sparse_6":
            target_n = 6
        elif noise_mode == "sparse_8":
            target_n = 8
        elif noise_mode == "combined_stress":
            target_n = int(rng.choice([4, 6, 8]))
        else:
            target_n = len(times)
        if len(times) > target_n >= 4:
            idx = np.linspace(0, len(times) - 1, target_n).round().astype(int)
            idx = np.unique(idx)
            if idx.size >= 4:
                times = times[idx]
                observed = observed[idx]
                meta["is_sparse"] = 1.0

    observed = np.clip(observed, 0.0, 1.2)
    return times, observed, meta


def _segment_sse(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    n = len(x)
    if n <= 1:
        return 0.0, 0.0, 0.0
    sx = float(np.sum(x))
    sy = float(np.sum(y))
    sxx = float(np.sum(x * x))
    sxy = float(np.sum(x * y))
    syy = float(np.sum(y * y))
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        slope = 0.0
    else:
        slope = (n * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / n
    resid = y - (slope * x + intercept)
    sse = float(np.sum(resid * resid))
    return float(max(sse, 0.0)), float(slope), float(intercept)


def _build_cost_matrix(x: np.ndarray, y: np.ndarray, min_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(y)
    cost = np.full((n + 1, n + 1), np.inf, dtype=float)
    slope = np.full((n + 1, n + 1), np.nan, dtype=float)
    intercept = np.full((n + 1, n + 1), np.nan, dtype=float)
    px = np.concatenate([[0.0], np.cumsum(x)])
    py = np.concatenate([[0.0], np.cumsum(y)])
    pxx = np.concatenate([[0.0], np.cumsum(x * x)])
    pxy = np.concatenate([[0.0], np.cumsum(x * y)])
    pyy = np.concatenate([[0.0], np.cumsum(y * y)])
    for i in range(n):
        js = np.arange(i + min_size, n + 1, dtype=int)
        if js.size == 0:
            continue
        m = (js - i).astype(float)
        sx = px[js] - px[i]
        sy = py[js] - py[i]
        sxx = pxx[js] - pxx[i]
        sxy = pxy[js] - pxy[i]
        syy = pyy[js] - pyy[i]
        denom = m * sxx - sx * sx
        seg_slope = np.divide(m * sxy - sx * sy, denom, out=np.zeros_like(denom), where=np.abs(denom) >= 1e-12)
        seg_intercept = (sy - seg_slope * sx) / m
        seg_cost = (
            syy
            - 2.0 * seg_slope * sxy
            - 2.0 * seg_intercept * sy
            + seg_slope * seg_slope * sxx
            + 2.0 * seg_slope * seg_intercept * sx
            + m * seg_intercept * seg_intercept
        )
        cost[i, js] = np.maximum(seg_cost, 0.0)
        slope[i, js] = seg_slope
        intercept[i, js] = seg_intercept
    return cost, slope, intercept


def _choose_label(time: np.ndarray, y: np.ndarray) -> tuple[str, float]:
    time = np.asarray(time, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(y) <= 1:
        return "lag/hold", 1.0
    span = float(max(time[-1] - time[0], 1e-8))
    u = (time - time[0]) / span
    y0 = float(y[0])
    y1 = float(y[-1])
    delta = max(y1 - y0, 1e-8)
    if delta <= 0.03:
        return ("tail/plateau" if y1 > 0.85 else "lag/hold", 0.85)

    y_norm = np.clip((y - y0) / delta, 0.0, 1.2)
    templates = {
        "near-zero-order": primitive_shape("near-zero-order", u),
        "burst": primitive_shape("burst", u, {"lambda": 4.0}),
        "diffusion-like": primitive_shape("diffusion-like", u, {"alpha": 2.0, "beta": 0.75}),
        "accelerating/erosion-like": primitive_shape("accelerating/erosion-like", u, {"alpha": 2.0, "beta": 1.65}),
        "tail/plateau": primitive_shape("tail/plateau", u, {"lambda": 1.0}),
    }
    scores = []
    for label, template in templates.items():
        scores.append((label, float(np.sqrt(np.mean((y_norm - template) ** 2)))))
    scores.sort(key=lambda item: item[1])
    best_label, best_score = scores[0]
    second_score = scores[1][1] if len(scores) > 1 else best_score + 1.0
    confidence = float(np.clip(1.0 - best_score / max(second_score, 1e-6), 0.0, 1.0))
    if y1 > 0.92 and y_norm[-1] > 0.9 and best_label not in {"tail/plateau", "burst"}:
        best_label = "tail/plateau"
    if y_norm[1] - y_norm[0] < 0.05 and y_norm[-1] > 0.5 and best_label != "lag/hold":
        confidence = min(1.0, confidence + 0.05)
    return best_label, confidence


def segment_curve(
    time: np.ndarray,
    y: np.ndarray,
    max_segments: int = 6,
    min_size: int = 2,
    penalty_scale: float = 1.0,
    prior_segments: int | None = None,
    prior_strength: float = 0.0,
) -> dict[str, Any]:
    time = np.asarray(time, dtype=float)
    y = np.asarray(y, dtype=float)
    order = np.argsort(time)
    time = time[order]
    y = y[order]
    if len(y) < 2:
        return {
            "n_segments": int(len(y)),
            "segments": [],
            "boundary_times": [],
            "boundary_indices": [],
            "curve_rmse": 0.0,
            "selected_bic": 0.0,
        }

    y = np.maximum.accumulate(np.clip(y, 0.0, 1.5))
    cost, slope, intercept = _build_cost_matrix(time, y, min_size=min_size)
    n = len(y)
    max_segments = int(max(1, min(max_segments, n // min_size)))
    dp = np.full((max_segments + 1, n + 1), np.inf, dtype=float)
    prev = np.full((max_segments + 1, n + 1), -1, dtype=int)
    dp[0, 0] = 0.0

    for k in range(1, max_segments + 1):
        start_j = k * min_size
        for j in range(start_j, n + 1):
            best_val = np.inf
            best_i = -1
            min_i = (k - 1) * min_size
            max_i = j - min_size
            for i in range(min_i, max_i + 1):
                if not np.isfinite(dp[k - 1, i]) or not np.isfinite(cost[i, j]):
                    continue
                cand = dp[k - 1, i] + cost[i, j]
                if cand < best_val:
                    best_val = cand
                    best_i = i
            dp[k, j] = best_val
            prev[k, j] = best_i

    candidates: list[dict[str, Any]] = []
    for k in range(1, max_segments + 1):
        sse = float(dp[k, n])
        if not np.isfinite(sse):
            continue
        bic = n * math.log(max(sse / max(n, 1), 1e-12)) + (3 * k - 1) * math.log(max(n, 2)) * penalty_scale
        if prior_segments is not None and prior_strength > 0:
            bic += prior_strength * float((k - prior_segments) ** 2)
        candidates.append({"k": k, "sse": sse, "bic": bic})

    if not candidates:
        return {
            "n_segments": 1,
            "segments": [
                {
                    "start_idx": 0,
                    "end_idx": n,
                    "start_time": float(time[0]),
                    "end_time": float(time[-1]),
                    "label": "diffusion-like",
                    "label_confidence": 0.0,
                    "slope": 0.0,
                    "intercept": float(np.nanmean(y)),
                    "rmse": float(np.sqrt(np.mean((y - np.nanmean(y)) ** 2))),
                    "mass": float(y[-1] - y[0]),
                }
            ],
            "boundary_times": [],
            "boundary_indices": [],
            "curve_rmse": float(np.sqrt(np.mean((y - np.nanmean(y)) ** 2))),
            "selected_bic": float("inf"),
        }

    chosen = min(candidates, key=lambda row: (row["bic"], row["k"]))
    k = int(chosen["k"])
    segments: list[tuple[int, int]] = []
    j = n
    for kk in range(k, 0, -1):
        i = int(prev[kk, j])
        if i < 0:
            i = max(0, j - min_size)
        segments.append((i, j))
        j = i
    segments.reverse()
    if segments and segments[0][0] != 0:
        segments[0] = (0, segments[0][1])
    if segments and segments[-1][1] != n:
        segments[-1] = (segments[-1][0], n)

    segment_rows: list[SegmentFit] = []
    boundary_times: list[float] = []
    boundary_indices: list[int] = []
    for idx, (i, j) in enumerate(segments):
        seg_time = time[i:j]
        seg_y = y[i:j]
        seg_sse, seg_slope, seg_intercept = _segment_sse(seg_time, seg_y)
        seg_rmse = float(np.sqrt(seg_sse / max(len(seg_y), 1)))
        label, conf = _choose_label(seg_time, seg_y)
        mass = float(max(seg_y[-1] - seg_y[0], 0.0))
        segment_rows.append(
            SegmentFit(
                start_idx=i,
                end_idx=j,
                start_time=float(seg_time[0]),
                end_time=float(seg_time[-1]),
                label=label,
                label_confidence=conf,
                slope=seg_slope,
                intercept=seg_intercept,
                rmse=seg_rmse,
                mass=mass,
            )
        )
        if idx < len(segments) - 1:
            boundary_indices.append(j - 1)
            boundary_times.append(float(0.5 * (time[j - 1] + time[j])))

    curve_rmse = float(np.sqrt(chosen["sse"] / max(n, 1)))
    return {
        "n_segments": k,
        "segments": [segment.__dict__ for segment in segment_rows],
        "boundary_times": boundary_times,
        "boundary_indices": boundary_indices,
        "curve_rmse": curve_rmse,
        "selected_bic": float(chosen["bic"]),
    }


def true_boundaries(program: dict[str, Any]) -> list[float]:
    return [float(phase["end_day"]) for phase in program_phases(program)[:-1]]


def boundary_f1(true_times: list[float], pred_times: list[float], tolerance: float) -> dict[str, float]:
    true_times = [float(t) for t in true_times]
    pred_times = [float(t) for t in pred_times]
    if not true_times and not pred_times:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    matched_true: set[int] = set()
    tp = 0
    for pred in pred_times:
        best_idx = None
        best_dist = None
        for idx, truth in enumerate(true_times):
            if idx in matched_true:
                continue
            dist = abs(pred - truth)
            if dist <= tolerance and (best_dist is None or dist < best_dist):
                best_idx = idx
                best_dist = dist
        if best_idx is not None:
            matched_true.add(best_idx)
            tp += 1
    fp = len(pred_times) - tp
    fn = len(true_times) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
    }


def primitive_accuracy(
    program: dict[str, Any],
    predicted_segments: list[dict[str, Any]],
) -> dict[str, float]:
    if not predicted_segments:
        return {"accuracy": 0.0, "weighted_accuracy": 0.0, "n_segments": 0}
    correct = []
    weights = []
    for segment in predicted_segments:
        midpoint = 0.5 * (float(segment["start_time"]) + float(segment["end_time"]))
        truth = true_primitive_at_time(program, midpoint)
        pred = str(segment["label"])
        weight = max(float(segment["end_time"]) - float(segment["start_time"]), 1e-8)
        correct.append(float(pred == truth))
        weights.append(weight)
    weights_arr = np.asarray(weights, dtype=float)
    weights_arr = weights_arr / max(weights_arr.sum(), 1e-12)
    accuracy = float(np.mean(correct))
    weighted_accuracy = float(np.sum(weights_arr * np.asarray(correct, dtype=float)))
    return {"accuracy": accuracy, "weighted_accuracy": weighted_accuracy, "n_segments": len(predicted_segments)}


def phase_count_accuracy(true_n: int, pred_n: int) -> dict[str, float]:
    return {
        "accuracy": float(true_n == pred_n),
        "abs_error": float(abs(true_n - pred_n)),
        "signed_error": float(pred_n - true_n),
    }


def boundary_confidences(predicted_segments: list[dict[str, Any]], boundary_times: list[float]) -> list[float]:
    confidences: list[float] = []
    for idx in range(len(boundary_times)):
        left = predicted_segments[idx]
        right = predicted_segments[idx + 1]
        jump = abs(float(right["slope"]) - float(left["slope"]))
        scale = abs(float(right["slope"])) + abs(float(left["slope"])) + 1e-6
        shape_conf = float(np.clip(jump / scale, 0.0, 1.0))
        conf = 0.5 * shape_conf + 0.5 * min(float(left["label_confidence"]), float(right["label_confidence"]))
        confidences.append(float(np.clip(conf, 0.0, 1.0)))
    return confidences


def calibration_ece(confidences: list[float], outcomes: list[bool], n_bins: int = 5) -> float:
    if not confidences:
        return 0.0
    conf = np.asarray(confidences, dtype=float)
    outcome = np.asarray(outcomes, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for start, stop in zip(bins[:-1], bins[1:]):
        if stop == 1.0:
            mask = (conf >= start) & (conf <= stop)
        else:
            mask = (conf >= start) & (conf < stop)
        if not np.any(mask):
            continue
        bin_acc = float(np.mean(outcome[mask]))
        bin_conf = float(np.mean(conf[mask]))
        ece += float(np.mean(mask)) * abs(bin_acc - bin_conf)
    return float(ece)


def per_curve_ambiguity_summary(
    programs: list[dict[str, Any]],
    segmentation_runs: list[dict[str, Any]],
) -> dict[str, float]:
    if not segmentation_runs:
        return {
            "n_runs": 0.0,
            "near_opt_run_count": 0.0,
            "boundary_variance": 0.0,
            "mass_variance": 0.0,
            "phase_count_variance": 0.0,
            "primitive_entropy": 0.0,
            "boundary_ece": 0.0,
        }

    rmse = np.array([float(row["curve_rmse"]) for row in segmentation_runs], dtype=float)
    threshold = float(np.min(rmse) * 1.05 + 1e-9)
    near_opt = [row for row in segmentation_runs if float(row["curve_rmse"]) <= threshold]
    if not near_opt:
        near_opt = segmentation_runs[:1]

    max_segments = max(int(row["n_segments"]) for row in near_opt)
    boundary_matrix = np.full((len(near_opt), max_segments - 1), np.nan, dtype=float)
    mass_matrix = np.full((len(near_opt), max_segments), np.nan, dtype=float)
    phase_counts = []
    primitive_labels: list[str] = []
    confs: list[float] = []
    outcomes: list[bool] = []

    for ridx, row in enumerate(near_opt):
        segments = row["segments"]
        phase_counts.append(int(row["n_segments"]))
        for idx, seg in enumerate(segments):
            primitive_labels.append(str(seg["label"]))
            mass_matrix[ridx, idx] = float(seg["mass"])
        for idx, boundary_time in enumerate(row["boundary_times"]):
            boundary_matrix[ridx, idx] = float(boundary_time)
        for conf, outcome in zip(row["boundary_confidences"], row["boundary_outcomes"]):
            confs.append(float(conf))
            outcomes.append(bool(outcome))

    boundary_variance = float(np.nanmean(np.nanvar(boundary_matrix, axis=0))) if boundary_matrix.size else 0.0
    mass_variance = float(np.nanmean(np.nanvar(mass_matrix, axis=0))) if mass_matrix.size else 0.0
    phase_count_variance = float(np.var(np.asarray(phase_counts, dtype=float), ddof=0)) if phase_counts else 0.0
    primitive_entropy = float(entropy(primitive_labels))
    boundary_ece = float(calibration_ece(confs, outcomes)) if confs else 0.0
    return {
        "n_runs": float(len(segmentation_runs)),
        "near_opt_run_count": float(len(near_opt)),
        "boundary_variance": boundary_variance,
        "mass_variance": mass_variance,
        "phase_count_variance": phase_count_variance,
        "primitive_entropy": primitive_entropy,
        "boundary_ece": boundary_ece,
    }
