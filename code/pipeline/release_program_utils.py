#!/usr/bin/env python3
"""Shared utilities for release grammar program analysis."""

from __future__ import annotations

import copy
import json
import math
from typing import Any

import numpy as np


EPS = 1e-12
PRIMITIVE_CYCLE = ["lag/hold", "near-zero-order", "diffusion-like", "burst", "accelerating/erosion-like", "tail/plateau"]
DEFAULT_PARAMS = {
    "lag/hold": {},
    "near-zero-order": {},
    "burst": {"lambda": 3.0},
    "diffusion-like": {"alpha": 2.0, "beta": 0.7},
    "accelerating/erosion-like": {"alpha": 2.0, "beta": 1.6},
    "tail/plateau": {"lambda": 1.0},
}


def normalize_u(tau: np.ndarray) -> np.ndarray:
    tau = np.asarray(tau, dtype=float)
    if tau.size <= 1:
        return np.zeros_like(tau, dtype=float)
    span = float(max(tau[-1] - tau[0], EPS))
    return (tau - tau[0]) / span


def shape_burst(u: np.ndarray, lam: float) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    lam = float(max(lam, 1e-6))
    raw = 1.0 - np.exp(-lam * np.clip(u, 0.0, 1.0))
    denom = 1.0 - np.exp(-lam)
    return raw / max(denom, EPS)


def shape_diffusion(u: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    alpha = float(max(alpha, 1e-6))
    beta = float(max(beta, 1e-6))
    raw = 1.0 - np.exp(-alpha * np.power(np.clip(u, 0.0, 1.0), beta))
    denom = 1.0 - np.exp(-alpha)
    return raw / max(denom, EPS)


def shape_linear(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=float), 0.0, 1.0)


def primitive_name(label: str) -> str:
    if label in {
        "burst",
        "lag/hold",
        "diffusion-like",
        "near-zero-order",
        "accelerating/erosion-like",
        "tail/plateau",
    }:
        return label
    return "diffusion-like"


def primitive_shape(primitive: str, u: np.ndarray, params: dict[str, Any] | None = None) -> np.ndarray:
    params = params or {}
    fam = primitive_name(primitive)
    if fam == "lag/hold":
        return np.zeros_like(np.asarray(u, dtype=float))
    if fam == "near-zero-order":
        return shape_linear(u)
    if fam in {"burst", "tail/plateau"}:
        return shape_burst(u, float(params.get("lambda", 1.0)))
    if fam in {"diffusion-like", "accelerating/erosion-like"}:
        alpha = float(params.get("alpha", 2.0))
        beta = float(params.get("beta", 0.8 if fam == "diffusion-like" else 1.5))
        return shape_diffusion(u, alpha, beta)
    return shape_linear(u)


def fit_family(u: np.ndarray, y: np.ndarray, family: str) -> tuple[dict[str, float], float]:
    from scipy.optimize import OptimizeWarning, curve_fit

    u = np.asarray(u, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(u) <= 1:
        return {}, 0.0
    if family == "lag/hold":
        y_hat = np.zeros_like(y)
        return {}, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    if family == "near-zero-order":
        y_hat = shape_linear(u)
        return {}, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    if family in {"burst", "tail/plateau"}:
        p0 = [3.0 if family == "burst" else 1.0]
        bounds = ([0.05], [20.0])
        func = lambda x, lam: shape_burst(x, lam)
    elif family == "diffusion-like":
        p0 = [2.0, 0.7]
        bounds = ([0.05, 0.10], [20.0, 1.20])
        func = lambda x, alpha, beta: shape_diffusion(x, alpha, beta)
    elif family == "accelerating/erosion-like":
        p0 = [2.0, 1.6]
        bounds = ([0.05, 1.00], [20.0, 5.00])
        func = lambda x, alpha, beta: shape_diffusion(x, alpha, beta)
    else:
        y_hat = shape_linear(u)
        return {}, float(np.sqrt(np.mean((y - y_hat) ** 2)))
    try:
        import warnings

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
    return params, rmse


def program_phases(program: dict[str, Any]) -> list[dict[str, Any]]:
    phases = copy.deepcopy(program.get("phases", []))
    phases.sort(key=lambda p: (p.get("order", 0), p.get("start_day", 0.0), p.get("end_day", 0.0)))
    return phases


def program_total_mass(program: dict[str, Any]) -> float:
    phases = program_phases(program)
    return float(sum(max(float(phase.get("mass", 0.0)), 0.0) for phase in phases))


def program_validity(program: dict[str, Any]) -> bool:
    phases = program_phases(program)
    if not phases:
        return False
    prev_end = None
    total_mass = 0.0
    for phase in phases:
        start = float(phase.get("start_day", np.nan))
        end = float(phase.get("end_day", np.nan))
        mass = float(phase.get("mass", np.nan))
        if not np.isfinite(start) or not np.isfinite(end) or not np.isfinite(mass):
            return False
        if end <= start or mass < 0:
            return False
        if prev_end is not None and abs(start - prev_end) > 1e-6:
            return False
        prev_end = end
        total_mass += mass
    y_max = float(program.get("y_max", total_mass))
    return bool(np.isfinite(y_max) and y_max >= -1e-8 and abs(total_mass - y_max) <= max(1e-6, 1e-3 * max(1.0, y_max)))


def normalize_program_boundaries(program: dict[str, Any], min_duration: float = 1e-6) -> dict[str, Any]:
    """Close observation gaps so a stage-5 program becomes a continuous editable program."""
    program = clone_program(program)
    phases = program_phases(program)
    if not phases:
        program["phases"] = []
        program["n_phases"] = 0
        program["y_max"] = 0.0
        return program
    starts = np.array([float(phase.get("start_day", 0.0)) for phase in phases], dtype=float)
    ends = np.array([float(phase.get("end_day", starts[idx] + min_duration)) for idx, phase in enumerate(phases)], dtype=float)
    first = float(np.nanmin([starts[0], ends[0]]))
    last = float(np.nanmax([starts[-1], ends[-1], first + len(phases) * min_duration]))
    boundaries = [first]
    for idx in range(len(phases) - 1):
        boundaries.append(float(0.5 * (ends[idx] + starts[idx + 1])))
    boundaries.append(last)
    for idx in range(1, len(boundaries)):
        if boundaries[idx] <= boundaries[idx - 1] + min_duration:
            boundaries[idx] = boundaries[idx - 1] + min_duration
    for idx, phase in enumerate(phases):
        phase["order"] = idx + 1
        phase["start_day"] = float(boundaries[idx])
        phase["end_day"] = float(boundaries[idx + 1])
    program["phases"] = phases
    program["n_phases"] = len(phases)
    program["y_max"] = float(sum(max(float(phase.get("mass", 0.0)), 0.0) for phase in phases))
    return program


def set_phases(program: dict[str, Any], phases: list[dict[str, Any]]) -> dict[str, Any]:
    phases = sorted(phases, key=lambda p: (float(p.get("start_day", 0.0)), float(p.get("end_day", 0.0))))
    for idx, phase in enumerate(phases, start=1):
        phase["order"] = idx
    program["phases"] = phases
    program["n_phases"] = len(phases)
    program["y_max"] = float(sum(float(p.get("mass", 0.0)) for p in phases))
    return program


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


def evaluate_program(program: dict[str, Any], tau: np.ndarray) -> np.ndarray:
    phases = program_phases(program)
    tau = np.asarray(tau, dtype=float)
    if tau.size == 0:
        return np.array([], dtype=float)
    y_hat = np.zeros_like(tau, dtype=float)
    total_mass = 0.0
    for phase in phases:
        start = float(phase.get("start_day", 0.0))
        end = float(phase.get("end_day", start + 1.0))
        mass = float(max(phase.get("mass", 0.0), 0.0))
        span = float(max(end - start, EPS))
        mask = (tau >= start) & (tau <= end)
        if np.any(mask):
            u = (tau[mask] - start) / span
            shape = primitive_shape(str(phase.get("primitive", "diffusion-like")), u, phase.get("params", {}))
            y_hat[mask] = total_mass + mass * shape
        total_mass += mass
    if phases:
        first_start = float(phases[0].get("start_day", 0.0))
        last_end = float(phases[-1].get("end_day", tau.max()))
        y_hat[tau < first_start] = 0.0
        y_hat[tau > last_end] = total_mass
    return y_hat


def curve_target_metrics(tau: np.ndarray, y: np.ndarray, y_max: float | None = None) -> dict[str, float]:
    tau = np.asarray(tau, dtype=float)
    y = np.asarray(y, dtype=float)
    if tau.size == 0 or y.size == 0:
        return {
            "burst_24h": np.nan,
            "t20": np.nan,
            "t50": np.nan,
            "t80": np.nan,
            "mid_release_slope": np.nan,
            "tail_completion_time": np.nan,
        }
    if y_max is None or not np.isfinite(float(y_max)):
        y_max = float(np.nanmax(y))
    y_max = float(max(y_max, EPS))
    y_norm = np.clip(y / y_max, 0.0, 1.5)

    def interp_time(target: float) -> float:
        if np.nanmax(y_norm) < target:
            return float(tau[-1])
        idx = int(np.argmax(y_norm >= target))
        if idx == 0:
            return float(tau[0])
        x0, x1 = float(tau[idx - 1]), float(tau[idx])
        y0, y1 = float(y_norm[idx - 1]), float(y_norm[idx])
        if abs(y1 - y0) < EPS:
            return x1
        frac = (target - y0) / (y1 - y0)
        return x0 + frac * (x1 - x0)

    t20 = interp_time(0.2)
    t50 = interp_time(0.5)
    t80 = interp_time(0.8)
    t95 = interp_time(0.95)
    burst_24h = float(np.interp(1.0, tau, y_norm, left=float(y_norm[0]), right=float(y_norm[-1]))) if tau[-1] >= 1.0 else float(y_norm[-1])
    mid_slope = float((0.8 - 0.2) / max(t80 - t20, EPS))
    return {
        "burst_24h": float(burst_24h),
        "t20": float(t20),
        "t50": float(t50),
        "t80": float(t80),
        "mid_release_slope": float(mid_slope),
        "tail_completion_time": float(t95),
    }


def program_summary(program: dict[str, Any]) -> dict[str, float]:
    phases = program_phases(program)
    durations = np.array([float(p.get("end_day", 0.0)) - float(p.get("start_day", 0.0)) for p in phases], dtype=float)
    masses = np.array([float(p.get("mass", 0.0)) for p in phases], dtype=float)
    posteriors = np.array([float(p.get("posterior", np.nan)) for p in phases], dtype=float)
    y_max = float(program.get("y_max", np.nansum(masses)))
    duration_sum = float(np.sum(durations))
    mass_sum = float(np.sum(masses))
    dur_p = durations / max(duration_sum, EPS)
    mass_p = masses / max(mass_sum, EPS)
    def entropy(p: np.ndarray) -> float:
        p = p[np.isfinite(p) & (p > 0)]
        if p.size == 0:
            return 0.0
        return float(-np.sum(p * np.log(p)))

    return {
        "n_phases": float(len(phases)),
        "y_max": y_max,
        "total_duration": duration_sum,
        "mean_duration": float(np.mean(durations)) if durations.size else np.nan,
        "sd_duration": float(np.std(durations, ddof=0)) if durations.size else np.nan,
        "min_duration": float(np.min(durations)) if durations.size else np.nan,
        "max_duration": float(np.max(durations)) if durations.size else np.nan,
        "mean_mass": float(np.mean(masses)) if masses.size else np.nan,
        "sd_mass": float(np.std(masses, ddof=0)) if masses.size else np.nan,
        "min_mass": float(np.min(masses)) if masses.size else np.nan,
        "max_mass": float(np.max(masses)) if masses.size else np.nan,
        "duration_entropy": entropy(dur_p),
        "mass_entropy": entropy(mass_p),
        "high_confidence_fraction": float(np.mean(posteriors >= 0.5)) if posteriors.size else np.nan,
        "mean_posterior": float(np.nanmean(posteriors)) if posteriors.size else np.nan,
        "loglik": program_loglik(program),
    }


def program_loglik(program: dict[str, Any]) -> float:
    phases = program_phases(program)
    if not phases:
        return float("-inf")
    scores = []
    for phase in phases:
        posterior = float(phase.get("posterior", 1e-6))
        if not np.isfinite(posterior):
            posterior = 1e-6
        scores.append(math.log(max(posterior, 1e-6)))
    return float(np.sum(scores))


def program_feature_vector(program: dict[str, Any]) -> dict[str, float]:
    summary = program_summary(program)
    phases = program_phases(program)
    masses = np.array([float(p.get("mass", 0.0)) for p in phases], dtype=float)
    durations = np.array([float(p.get("end_day", 0.0)) - float(p.get("start_day", 0.0)) for p in phases], dtype=float)
    primitives = [str(p.get("primitive", "diffusion-like")) for p in phases]
    total_mass = float(np.sum(masses))
    total_duration = float(np.sum(durations))
    summary.update(
        {
            "burst_mass_fraction": float(np.sum(masses[:1]) / max(total_mass, EPS)) if masses.size else 0.0,
            "tail_mass_fraction": float(np.sum(masses[-1:]) / max(total_mass, EPS)) if masses.size else 0.0,
            "early_mass_fraction": float(np.sum(masses[: max(1, len(masses) // 3)]) / max(total_mass, EPS)) if masses.size else 0.0,
            "mid_mass_fraction": float(
                np.sum(masses[max(0, len(masses) // 3) : max(1, 2 * len(masses) // 3)]) / max(total_mass, EPS)
            )
            if masses.size
            else 0.0,
            "late_mass_fraction": float(np.sum(masses[max(0, 2 * len(masses) // 3) :]) / max(total_mass, EPS)) if masses.size else 0.0,
            "phase_entropy": float(
                -np.sum((masses / max(total_mass, EPS)) * np.log(np.clip(masses / max(total_mass, EPS), EPS, 1.0)))
            )
            if masses.size
            else 0.0,
            "burst_primitive_flag": float(primitives[:1].count("burst") > 0),
            "lag_primitive_flag": float("lag/hold" in primitives),
            "diffusion_primitive_flag": float("diffusion-like" in primitives),
            "sustained_primitive_flag": float("near-zero-order" in primitives or "tail/plateau" in primitives),
            "duration_to_mass_ratio": float(total_duration / max(total_mass, EPS)),
        }
    )
    return summary


def clone_program(program: dict[str, Any]) -> dict[str, Any]:
    return json.loads(json.dumps(program))
