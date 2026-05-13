#!/usr/bin/env python3
"""Stage 8 PBPK case study with real OSPSuite-R snapshot execution."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from docx import Document
from openpyxl import load_workbook
from scipy.interpolate import PchipInterpolator
from scipy.optimize import minimize

from release_program_utils import (
    clone_program,
    curve_target_metrics,
    evaluate_program,
    merge_or_split,
    normalize_program_boundaries,
    program_phases,
    program_validity,
    scale_phase_duration,
    scale_phase_mass,
    shift_boundary,
    swap_primitive,
)


RNG_SEED = 20260511
SIM_DT_H = 0.05
SIM_END_H = 36.0
ORAL_HORIZON_H = 8.0
REFERENCE_T50_MIN = 240.0
REFERENCE_SHAPE = 0.92
REFERENCE_LAG_MIN = 0.0
REFERENCE_ORAL_DOSE_MG_KG = 1.0
REFERENCE_IV_DOSE_MG_KG = 0.0
REFERENCE_WATER_ML_KG = 10.0
BASE_SIMULATION_NAME = "Simulation - IV + Weibull - Default tolerance"
TARGET_CONC_COLUMN = (
    "Organism|PeripheralVenousBlood|Generic_compound|Plasma (Peripheral Venous Blood) [µmol/l]"
)


@dataclass(frozen=True)
class RunnerPaths:
    rscript: Path
    dotnet_root: Path
    r_libs_user: Path
    project_path: Path
    snapshot_json: Path
    batch_root: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tables"))
    parser.add_argument("--logs-dir", type=Path, default=Path("logs/qc"))
    parser.add_argument("--seed", type=int, default=RNG_SEED)
    parser.add_argument("--n-phase", type=int, default=20)
    parser.add_argument("--n-spline", type=int, default=20)
    parser.add_argument(
        "--osp-project",
        type=Path,
        default=Path("data/external/ospsuite_r_test_project/test_project.pksim5"),
    )
    parser.add_argument(
        "--osp-snapshot-json",
        type=Path,
        default=Path("data/external/ospsuite_r_test_project/test_project.json"),
    )
    parser.add_argument("--osp-rscript", type=Path, default=None)
    parser.add_argument("--osp-dotnet-root", type=Path, default=None)
    parser.add_argument("--osp-r-libs-user", type=Path, default=None)
    parser.add_argument("--osp-batch-root", type=Path, default=Path("run/checkpoints/stage8_snapshots"))
    parser.add_argument("--osp-batch-output", type=Path, default=Path("results/tables/stage8_osp_outputs"))
    parser.add_argument("--reference-t50-min", type=float, default=REFERENCE_T50_MIN)
    parser.add_argument("--reference-shape", type=float, default=REFERENCE_SHAPE)
    parser.add_argument("--reference-lag-min", type=float, default=REFERENCE_LAG_MIN)
    parser.add_argument("--reference-oral-dose", type=float, default=REFERENCE_ORAL_DOSE_MG_KG)
    parser.add_argument("--reference-iv-dose", type=float, default=REFERENCE_IV_DOSE_MG_KG)
    parser.add_argument("--reference-water-mlkg", type=float, default=REFERENCE_WATER_ML_KG)
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def set_parameter(entries: list[dict[str, Any]], name: str, value: float, unit: str | None = None) -> bool:
    found = False
    for entry in entries:
        if str(entry.get("Name")) == name:
            entry["Value"] = float(value)
            if unit is not None:
                entry["Unit"] = unit
            found = True
    return found


def load_clinical_doc(path: Path) -> pd.DataFrame:
    doc = Document(str(path))
    table_map = [
        ("fasting", "reference", 2),
        ("fasting", "test", 3),
        ("fed", "reference", 4),
        ("fed", "test", 5),
    ]
    rows = []
    for condition, product, table_idx in table_map:
        table = doc.tables[table_idx]
        times = []
        for cell in table.rows[1].cells[1:]:
            txt = cell.text.strip()
            if txt:
                times.append(float(txt))
        for row_idx in range(3, len(table.rows)):
            subject = table.rows[row_idx].cells[0].text.strip()
            if not subject:
                continue
            for time_idx, time_h in enumerate(times, start=1):
                txt = table.rows[row_idx].cells[time_idx].text.strip()
                if not txt:
                    continue
                if txt == "BLQ":
                    conc = 0.0
                elif txt == "M":
                    conc = np.nan
                else:
                    conc = float(txt)
                rows.append(
                    {
                        "condition": condition,
                        "product": product,
                        "subject": subject,
                        "time_h": float(time_h),
                        "conc_ng_mL": conc,
                    }
                )
    return pd.DataFrame(rows)


def summarize_clinical_nca(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (condition, product), group in long_df.groupby(["condition", "product"], sort=True):
        pivot = (
            group.pivot_table(index="subject", columns="time_h", values="conc_ng_mL", aggfunc="first")
            .sort_index(axis=0)
            .sort_index(axis=1)
        )
        med = pivot.median(axis=0, numeric_only=True).sort_index()
        times = med.index.to_numpy(dtype=float)
        conc = med.to_numpy(dtype=float)
        cmax = float(np.nanmax(conc))
        tmax = float(times[int(np.nanargmax(conc))])
        auc = float(np.trapz(np.nan_to_num(conc, nan=0.0), times))
        rows.append(
            {
                "condition": condition,
                "product": product,
                "n_subjects": int(pivot.shape[0]),
                "n_timepoints": int(len(times)),
                "cmax_ng_mL": cmax,
                "tmax_h": tmax,
                "auc0_last_ng_h_mL": auc,
                "median_profile_json": json.dumps({"time_h": times.tolist(), "conc_ng_mL": conc.tolist()}),
            }
        )
    return pd.DataFrame(rows)


def summarize_public_workbooks(base_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(base_dir.iterdir()):
        if path.name.startswith("supplementary meterial 1"):
            continue
        if not path.is_file():
            continue
        wb = load_workbook(BytesIO(path.read_bytes()), data_only=True, read_only=True)
        for ws in wb.worksheets:
            rows.append(
                {
                    "file_name": path.name,
                    "sheet_name": ws.title,
                    "max_row": int(ws.max_row),
                    "max_col": int(ws.max_column),
                    "source_type": "simulated",
                }
            )
    return pd.DataFrame(rows)


def weibull_release(time_h: np.ndarray, t50_h: float, shape: float, lag_h: float = 0.0) -> np.ndarray:
    time_h = np.asarray(time_h, dtype=float)
    t50_h = max(float(t50_h), 1e-6)
    shape = max(float(shape), 1e-6)
    tt = np.maximum(time_h - float(lag_h), 0.0)
    return np.clip(1.0 - np.exp(-np.log(2.0) * np.power(tt / t50_h, shape)), 0.0, 1.0)


def fit_weibull_to_release(time_h: np.ndarray, release: np.ndarray) -> dict[str, float]:
    time_h = np.asarray(time_h, dtype=float)
    release = np.clip(np.asarray(release, dtype=float), 0.0, 1.0)
    if time_h.size == 0:
        return {"t50_h": 1.0, "shape": 1.0, "lag_h": 0.0, "rmse": 0.0}
    t50_guess = float(np.clip(time_h[np.argmin(np.abs(release - 0.5))] if np.any(np.isfinite(release)) else time_h[-1] / 2.0, 0.05, max(time_h[-1], 0.1)))
    lag_guess = float(np.clip(time_h[np.argmax(release > 0.05)] if np.any(release > 0.05) else 0.0, 0.0, max(time_h[-1] * 0.8, 0.0)))
    x0 = np.array([t50_guess, 1.0, lag_guess], dtype=float)
    bounds = [(0.05, max(float(time_h[-1]), 0.1)), (0.2, 5.0), (0.0, max(float(time_h[-1]) * 0.9, 0.0))]

    def loss(x: np.ndarray) -> float:
        t50_h, shape, lag_h = x
        pred = weibull_release(time_h, t50_h, shape, lag_h)
        weights = 1.0 + 0.5 * np.maximum(0.0, 1.0 - time_h / max(float(time_h[-1]), 1e-6))
        return float(np.mean(np.square((pred - release) * weights)))

    res = minimize(loss, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 200})
    t50_h, shape, lag_h = res.x if res.success else x0
    pred = weibull_release(time_h, t50_h, shape, lag_h)
    rmse = float(np.sqrt(np.mean(np.square(pred - release))))
    return {"t50_h": float(t50_h), "shape": float(shape), "lag_h": float(lag_h), "rmse": rmse}


def release_curve_from_program(program: dict[str, Any], horizon_h: float = ORAL_HORIZON_H, dt_h: float = SIM_DT_H) -> tuple[np.ndarray, np.ndarray]:
    program = normalize_program_boundaries(clone_program(program))
    phases = program_phases(program)
    grid = np.arange(0.0, horizon_h + dt_h, dt_h)
    if not phases:
        return grid, np.zeros_like(grid)
    start = float(phases[0]["start_day"])
    end = float(phases[-1]["end_day"])
    span = max(end - start, 1e-6)
    scale = horizon_h / span
    scaled = clone_program(program)
    scaled_phases = []
    for phase in phases:
        item = dict(phase)
        item["start_day"] = (float(item["start_day"]) - start) * scale
        item["end_day"] = (float(item["end_day"]) - start) * scale
        scaled_phases.append(item)
    total_mass = sum(max(float(phase.get("mass", 0.0)), 0.0) for phase in scaled_phases)
    if total_mass <= 0:
        total_mass = 1.0
    for phase in scaled_phases:
        phase["mass"] = float(phase.get("mass", 0.0)) / total_mass
    scaled["phases"] = scaled_phases
    scaled["y_max"] = 1.0
    scaled["n_phases"] = len(scaled_phases)
    release = evaluate_program(scaled, grid)
    if np.nanmax(release) > 0:
        release = release / float(np.nanmax(release))
    release = np.clip(np.maximum.accumulate(release), 0.0, 1.0)
    release[0] = 0.0
    release[-1] = 1.0
    return grid, release


def release_roughness(release: np.ndarray, dt_h: float = SIM_DT_H) -> dict[str, float]:
    release = np.asarray(release, dtype=float)
    slope = np.diff(release) / max(dt_h, 1e-6)
    curvature = np.diff(slope)
    sign_changes = int(np.sum(np.diff(np.sign(curvature)) != 0)) if curvature.size > 2 else 0
    return {
        "roughness_tv": float(np.sum(np.abs(curvature))) if curvature.size else 0.0,
        "curvature_abs_sum": float(np.sum(np.abs(curvature))) if curvature.size else 0.0,
        "slope_sign_changes": sign_changes,
        "monotonicity_violation": float(np.sum(np.minimum(np.diff(release), 0.0))),
    }


def pk_objective(target_metrics: dict[str, float], candidate_metrics: dict[str, float]) -> float:
    cmax_ratio = candidate_metrics["cmax_umol_L"] / max(target_metrics["cmax_umol_L"], 1e-6)
    auc_ratio = candidate_metrics["auc0_last_umol_h_L"] / max(target_metrics["auc0_last_umol_h_L"], 1e-6)
    tmax_error = abs(candidate_metrics["tmax_h"] - target_metrics["tmax_h"]) / max(target_metrics["tmax_h"], 0.25)
    score = (
        np.log(max(cmax_ratio, 1e-6)) ** 2
        + np.log(max(auc_ratio, 1e-6)) ** 2
        + 0.5 * tmax_error**2
    )
    if not (0.8 <= cmax_ratio <= 1.25):
        score += abs(cmax_ratio - 1.0)
    if not (0.8 <= auc_ratio <= 1.25):
        score += abs(auc_ratio - 1.0)
    if tmax_error > 0.5:
        score += tmax_error
    return float(score)


def select_baseline_program(programs: list[dict[str, Any]]) -> dict[str, Any]:
    scored = []
    for program in programs:
        grid, release = release_curve_from_program(program)
        metrics = curve_target_metrics(grid, release, y_max=1.0)
        scored.append((metrics["tail_completion_time"], metrics["mid_release_slope"], program))
    scored.sort(key=lambda item: (item[0], item[1]))
    return copy.deepcopy(scored[-1][2])


def random_phase_candidate(baseline: dict[str, Any], rng: np.random.Generator) -> dict[str, Any]:
    candidate = clone_program(baseline)
    phases = program_phases(candidate)
    if not phases:
        return candidate
    for _ in range(int(rng.integers(1, 4))):
        op = str(rng.choice(["mass", "duration", "boundary", "swap", "merge"]))
        if op == "mass":
            idx = int(rng.integers(0, len(program_phases(candidate))))
            factor = float(np.clip(rng.lognormal(mean=0.0, sigma=0.45), 0.55, 1.8))
            candidate = scale_phase_mass(candidate, idx, factor)
        elif op == "duration":
            idx = int(rng.integers(0, len(program_phases(candidate))))
            factor = float(np.clip(rng.lognormal(mean=0.0, sigma=0.35), 0.6, 1.8))
            candidate = scale_phase_duration(candidate, idx, factor)
        elif op == "boundary" and len(program_phases(candidate)) >= 2:
            idx = int(rng.integers(0, len(program_phases(candidate)) - 1))
            phases_now = program_phases(candidate)
            local_span = float(phases_now[idx]["end_day"] - phases_now[idx]["start_day"])
            delta = float(rng.uniform(-0.3, 0.3) * local_span)
            candidate = shift_boundary(candidate, idx, delta)
        elif op == "swap":
            idx = int(rng.integers(0, len(program_phases(candidate))))
            current = str(program_phases(candidate)[idx]["primitive"])
            options = [x for x in ["lag/hold", "near-zero-order", "diffusion-like", "burst", "accelerating/erosion-like", "tail/plateau"] if x != current]
            candidate = swap_primitive(candidate, idx, str(rng.choice(options)))
        elif op == "merge" and len(program_phases(candidate)) >= 2:
            candidate, _ = merge_or_split(candidate)
    candidate = normalize_program_boundaries(candidate)
    candidate["y_max"] = 1.0
    phases = program_phases(candidate)
    total_mass = sum(max(float(phase.get("mass", 0.0)), 0.0) for phase in phases)
    if total_mass > 0:
        for phase in phases:
            phase["mass"] = float(phase.get("mass", 0.0)) / total_mass
    candidate["phases"] = phases
    candidate["y_max"] = 1.0
    candidate["n_phases"] = len(phases)
    return candidate


def random_spline_candidate(rng: np.random.Generator, horizon_h: float = ORAL_HORIZON_H) -> tuple[np.ndarray, np.ndarray]:
    knot_times = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, horizon_h], dtype=float)
    increments = rng.dirichlet(np.ones(len(knot_times) - 1))
    knot_values = np.concatenate([[0.0], np.cumsum(increments)])
    knot_values[-1] = 1.0
    return knot_times, knot_values


def make_candidate_spec(
    candidate_id: str,
    method: str,
    source_program_id: str | None,
    release_grid_h: np.ndarray,
    release_fraction: np.ndarray,
    program: dict[str, Any] | None = None,
    knot_times: np.ndarray | None = None,
    knot_values: np.ndarray | None = None,
) -> dict[str, Any]:
    release_grid_h = np.asarray(release_grid_h, dtype=float)
    release_fraction = np.clip(np.asarray(release_fraction, dtype=float), 0.0, 1.0)
    release_metrics = curve_target_metrics(release_grid_h, release_fraction, y_max=1.0)
    roughness = release_roughness(release_fraction)
    fit = fit_weibull_to_release(release_grid_h, release_fraction)
    row = {
        "candidate_id": candidate_id,
        "method": method,
        "source_program_id": source_program_id,
        "release_t50_h": float(release_metrics["t50"]),
        "release_t80_h": float(release_metrics["t80"]),
        "release_tail_h": float(release_metrics["tail_completion_time"]),
        "release_phase_count": int(len(program_phases(program)) if program is not None else 1),
        "release_fit_rmse": float(fit["rmse"]),
        "release_weibull_t50_h": float(fit["t50_h"]),
        "release_weibull_shape": float(fit["shape"]),
        "release_weibull_lag_h": float(fit["lag_h"]),
        "roughness_tv": float(roughness["roughness_tv"]),
        "slope_sign_changes": int(roughness["slope_sign_changes"]),
        "monotonicity_violation": float(roughness["monotonicity_violation"]),
        "release_grid_h": release_grid_h.tolist(),
        "release_fraction": release_fraction.tolist(),
        "program_json": program,
    }
    if knot_times is not None and knot_values is not None:
        row["knot_times_h"] = np.asarray(knot_times, dtype=float).tolist()
        row["knot_values"] = np.asarray(knot_values, dtype=float).tolist()
    return row


def build_release_candidate_specs(
    baseline_program: dict[str, Any],
    rng: np.random.Generator,
    n_phase: int,
    n_spline: int,
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    grid, release = release_curve_from_program(baseline_program)
    specs.append(
        make_candidate_spec(
            candidate_id="baseline_phase_program",
            method="phase_space",
            source_program_id=str(baseline_program.get("curve_id")),
            release_grid_h=grid,
            release_fraction=release,
            program=baseline_program,
        )
    )

    seen_programs: set[str] = set()
    attempts = 0
    while len([x for x in specs if x["method"] == "phase_space" and x["candidate_id"].startswith("phase_")]) < n_phase and attempts < max(100, n_phase * 20):
        attempts += 1
        candidate = random_phase_candidate(baseline_program, rng)
        if not program_validity(candidate):
            continue
        fingerprint = json.dumps(candidate, sort_keys=True)
        if fingerprint in seen_programs:
            continue
        seen_programs.add(fingerprint)
        grid, release = release_curve_from_program(candidate)
        idx = len([x for x in specs if x["method"] == "phase_space" and x["candidate_id"].startswith("phase_")])
        specs.append(
            make_candidate_spec(
                candidate_id=f"phase_{idx:04d}",
                method="phase_space",
                source_program_id=str(baseline_program.get("curve_id")),
                release_grid_h=grid,
                release_fraction=release,
                program=candidate,
            )
        )

    for idx in range(n_spline):
        knot_times, knot_values = random_spline_candidate(rng)
        spline = PchipInterpolator(knot_times, knot_values, extrapolate=True)
        release_grid = np.arange(0.0, ORAL_HORIZON_H + SIM_DT_H, SIM_DT_H)
        release = np.clip(np.maximum.accumulate(spline(release_grid)), 0.0, 1.0)
        release[0] = 0.0
        release[-1] = 1.0
        specs.append(
            make_candidate_spec(
                candidate_id=f"spline_{idx:04d}",
                method="pointwise_spline",
                source_program_id=None,
                release_grid_h=release_grid,
                release_fraction=release,
                program=None,
                knot_times=knot_times,
                knot_values=knot_values,
            )
        )
    return specs


def build_reference_spec() -> dict[str, Any]:
    release_grid = np.arange(0.0, ORAL_HORIZON_H + SIM_DT_H, SIM_DT_H)
    release = weibull_release(release_grid, REFERENCE_T50_MIN / 60.0, REFERENCE_SHAPE, REFERENCE_LAG_MIN / 60.0)
    release[0] = 0.0
    release[-1] = 1.0
    return {
        "candidate_id": "reference_default_oral",
        "method": "reference",
        "source_program_id": None,
        "release_grid_h": release_grid.tolist(),
        "release_fraction": release.tolist(),
        "release_weibull_t50_h": REFERENCE_T50_MIN / 60.0,
        "release_weibull_shape": REFERENCE_SHAPE,
        "release_weibull_lag_h": REFERENCE_LAG_MIN / 60.0,
        "release_t50_h": float(curve_target_metrics(release_grid, release, y_max=1.0)["t50"]),
        "release_t80_h": float(curve_target_metrics(release_grid, release, y_max=1.0)["t80"]),
        "release_tail_h": float(curve_target_metrics(release_grid, release, y_max=1.0)["tail_completion_time"]),
        "release_phase_count": 1,
        "release_fit_rmse": 0.0,
        "roughness_tv": float(release_roughness(release)["roughness_tv"]),
        "slope_sign_changes": int(release_roughness(release)["slope_sign_changes"]),
        "monotonicity_violation": float(release_roughness(release)["monotonicity_violation"]),
        "program_json": None,
    }


def write_r_helper(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return path


def osp_runner_paths(root: Path, args: argparse.Namespace) -> RunnerPaths:
    rscript = args.osp_rscript or (root / "env" / "r44" / "bin" / "Rscript")
    dotnet_root = args.osp_dotnet_root or (root / "env" / "dotnet")
    r_libs_user = args.osp_r_libs_user or (root / "env" / "Rlib_r44")
    project_path = (root / args.osp_project).resolve()
    snapshot_json = (root / args.osp_snapshot_json).resolve()
    batch_root = (root / args.osp_batch_root).resolve()
    return RunnerPaths(
        rscript=Path(rscript).resolve(),
        dotnet_root=Path(dotnet_root).resolve(),
        r_libs_user=Path(r_libs_user).resolve(),
        project_path=project_path,
        snapshot_json=snapshot_json,
        batch_root=batch_root,
    )


def run_r_script(runner: RunnerPaths, script_path: Path, script_args: list[str], cwd: Path) -> None:
    env = os.environ.copy()
    env["DOTNET_ROOT"] = str(runner.dotnet_root)
    env["R_LIBS_USER"] = str(runner.r_libs_user)
    env["PATH"] = os.pathsep.join([str(runner.rscript.parent), str(runner.dotnet_root), env.get("PATH", "")])
    subprocess.run(
        [str(runner.rscript), str(script_path), *[str(arg) for arg in script_args]],
        cwd=str(cwd),
        env=env,
        check=True,
    )


def ensure_snapshot_json(root: Path, runner: RunnerPaths, helper_root: Path) -> Path:
    if runner.snapshot_json.exists():
        return runner.snapshot_json
    if not runner.project_path.exists():
        raise FileNotFoundError(f"Missing OSP project file: {runner.project_path}")
    ensure_dir(runner.snapshot_json.parent)
    helper = write_r_helper(
        helper_root / "stage8_convert_snapshot.R",
        """suppressPackageStartupMessages(library(ospsuite))
args <- commandArgs(trailingOnly = TRUE)
project_path <- normalizePath(args[1], mustWork = TRUE)
snapshot_dir <- normalizePath(args[2], mustWork = FALSE)
dir.create(snapshot_dir, recursive = TRUE, showWarnings = FALSE)
convertSnapshot(project_path, format = "snapshot", output = snapshot_dir, runSimulations = FALSE)
""",
    )
    run_r_script(runner, helper, [str(runner.project_path), str(runner.snapshot_json.parent)], cwd=root)
    produced = sorted(runner.snapshot_json.parent.glob("*.json"))
    if not produced:
        raise RuntimeError("convertSnapshot did not produce a JSON snapshot")
    if produced[0] != runner.snapshot_json:
        runner.snapshot_json.write_text(produced[0].read_text(encoding="utf-8"), encoding="utf-8")
    return runner.snapshot_json


def find_simulation(snapshot: dict[str, Any], name_hint: str = BASE_SIMULATION_NAME) -> dict[str, Any]:
    for sim in snapshot.get("Simulations", []):
        if str(sim.get("Name")) == name_hint:
            return sim
    for sim in snapshot.get("Simulations", []):
        if "Weibull" in str(sim.get("Name", "")):
            return sim
    if not snapshot.get("Simulations"):
        raise ValueError("Snapshot has no simulations")
    return snapshot["Simulations"][0]


def build_candidate_snapshot(
    base_snapshot: dict[str, Any],
    candidate_id: str,
    t50_min: float,
    shape: float,
    lag_min: float,
    oral_dose_mgkg: float,
    iv_dose_mgkg: float,
    water_mlkg: float,
) -> dict[str, Any]:
    snapshot = copy.deepcopy(base_snapshot)
    if not snapshot.get("Formulations"):
        raise ValueError("Snapshot missing formulations")
    if not snapshot.get("Protocols"):
        raise ValueError("Snapshot missing protocols")
    formulation = next((item for item in snapshot["Formulations"] if str(item.get("Name")) == "Default Weibull"), snapshot["Formulations"][0])
    set_parameter(formulation.get("Parameters", []), "Dissolution time (50% dissolved)", float(t50_min), "min")
    set_parameter(formulation.get("Parameters", []), "Lag time", float(lag_min), "min")
    set_parameter(formulation.get("Parameters", []), "Dissolution shape", float(shape), None)
    set_parameter(formulation.get("Parameters", []), "Use as suspension", 1.0, None)

    protocol = next((item for item in snapshot["Protocols"] if str(item.get("Name")) == "IV + Weibull"), snapshot["Protocols"][-1])
    schema_1 = protocol.get("Schemas", [])[0]["SchemaItems"][0]["Parameters"]
    schema_2 = protocol.get("Schemas", [])[1]["SchemaItems"][0]["Parameters"]
    set_parameter(schema_1, "InputDose", float(iv_dose_mgkg), "mg/kg")
    set_parameter(schema_2, "InputDose", float(oral_dose_mgkg), "mg/kg")
    set_parameter(schema_2, "Volume of water/body weight", float(water_mlkg), "ml/kg")

    simulation = find_simulation(snapshot)
    simulation["Name"] = candidate_id
    if "HasResults" in simulation:
        simulation["HasResults"] = False
    snapshot["Simulations"] = [simulation]
    snapshot["SimulationComparisons"] = []
    return snapshot


def read_osp_result_metrics(csv_path: Path) -> dict[str, float]:
    df = pd.read_csv(csv_path)
    if "Time [min]" not in df.columns:
        raise ValueError(f"Missing time column in {csv_path}")
    conc_col = TARGET_CONC_COLUMN if TARGET_CONC_COLUMN in df.columns else None
    if conc_col is None:
        candidates = [col for col in df.columns if "Plasma" in col and "[µmol/l]" in col]
        if not candidates:
            raise ValueError(f"Could not identify concentration column in {csv_path}")
        conc_col = candidates[0]
    time_h = df["Time [min]"].to_numpy(dtype=float) / 60.0
    conc = df[conc_col].to_numpy(dtype=float)
    cmax = float(np.nanmax(conc))
    tmax = float(time_h[int(np.nanargmax(conc))])
    auc = float(np.trapz(np.nan_to_num(conc, nan=0.0), time_h))
    return {
        "cmax_umol_L": cmax,
        "tmax_h": tmax,
        "auc0_last_umol_h_L": auc,
        "concentration_column": conc_col,
    }


def run_osp_batch(runner: RunnerPaths, snapshot_dir: Path, output_dir: Path, root: Path, helper_root: Path) -> None:
    ensure_dir(output_dir)
    helper = write_r_helper(
        helper_root / "stage8_run_batch.R",
        """suppressPackageStartupMessages(library(ospsuite))
args <- commandArgs(trailingOnly = TRUE)
snapshot_dir <- normalizePath(args[1], mustWork = TRUE)
output_dir <- normalizePath(args[2], mustWork = FALSE)
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)
runSimulationsFromSnapshot(snapshot_dir, output = output_dir, exportCSV = TRUE, exportPKML = FALSE)
""",
    )
    run_r_script(runner, helper, [str(snapshot_dir), str(output_dir)], cwd=root)


def candidate_result_path(output_dir: Path, candidate_id: str) -> Path:
    pattern = f"{candidate_id}-{candidate_id}-Results.csv"
    hit = output_dir / pattern
    if hit.exists():
        return hit
    matches = sorted(output_dir.glob(f"*{candidate_id}*Results.csv"))
    if not matches:
        raise FileNotFoundError(f"No result CSV found for {candidate_id} in {output_dir}")
    return matches[0]


def prepare_snapshot_batch(
    base_snapshot: dict[str, Any],
    specs: list[dict[str, Any]],
    snapshot_dir: Path,
    reference_spec: dict[str, Any],
    runner_args: argparse.Namespace,
) -> None:
    ensure_dir(snapshot_dir)
    for path in snapshot_dir.glob("*.json"):
        path.unlink()
    all_specs = [reference_spec] + specs
    for spec in all_specs:
        snapshot = build_candidate_snapshot(
            base_snapshot=base_snapshot,
            candidate_id=str(spec["candidate_id"]),
            t50_min=float(spec["release_weibull_t50_h"]) * 60.0,
            shape=float(spec["release_weibull_shape"]),
            lag_min=float(spec["release_weibull_lag_h"]) * 60.0,
            oral_dose_mgkg=float(runner_args.reference_oral_dose),
            iv_dose_mgkg=float(runner_args.reference_iv_dose),
            water_mlkg=float(runner_args.reference_water_mlkg),
        )
        dump_json(snapshot_dir / f"{spec['candidate_id']}.json", snapshot)


def build_report(
    clinical_nca: pd.DataFrame,
    workbook_summary: pd.DataFrame,
    reference_metrics: dict[str, float],
    candidate_df: pd.DataFrame,
    best_phase: dict[str, Any],
    best_spline: dict[str, Any],
    runner: RunnerPaths,
    base_snapshot_path: Path,
) -> str:
    fasting = clinical_nca[(clinical_nca["condition"] == "fasting") & (clinical_nca["product"] == "reference")].iloc[0]
    fed = clinical_nca[(clinical_nca["condition"] == "fed") & (clinical_nca["product"] == "reference")].iloc[0]
    lines = [
        "# PBPK Case Study",
        "",
        "## Public clinical anchor",
        f"- Fasting reference median: Cmax {float(fasting['cmax_ng_mL']):.1f} ng/mL, Tmax {float(fasting['tmax_h']):.2f} h, AUC0-last {float(fasting['auc0_last_ng_h_mL']):.1f}",
        f"- Fed reference median: Cmax {float(fed['cmax_ng_mL']):.1f} ng/mL, Tmax {float(fed['tmax_h']):.2f} h, AUC0-last {float(fed['auc0_last_ng_h_mL']):.1f}",
        f"- Supplement workbook inventory: {int(len(workbook_summary))} sheets parsed from the public materials",
        "",
        "## Executable OSP coupling",
        f"- Public project: {runner.project_path}",
        f"- Snapshot JSON: {base_snapshot_path}",
        f"- Reference oral snapshot: Cmax {reference_metrics['cmax_umol_L']:.4f} µmol/L, Tmax {reference_metrics['tmax_h']:.2f} h, AUC0-last {reference_metrics['auc0_last_umol_h_L']:.4f} µmol/L·h",
        f"- Reference formulation: T50 {REFERENCE_T50_MIN:.1f} min, shape {REFERENCE_SHAPE:.2f}, lag {REFERENCE_LAG_MIN:.1f} min, oral dose {REFERENCE_ORAL_DOSE_MG_KG:.1f} mg/kg, IV dose {REFERENCE_IV_DOSE_MG_KG:.1f} mg/kg, water {REFERENCE_WATER_ML_KG:.1f} ml/kg",
        "",
        "## Candidate comparison",
        f"- Phase-space best objective: {float(best_phase['objective']):.4f}, window pass {bool(best_phase['window_pass'])}, roughness {float(best_phase['roughness_tv']):.4f}",
        f"- Pointwise spline best objective: {float(best_spline['objective']):.4f}, window pass {bool(best_spline['window_pass'])}, roughness {float(best_spline['roughness_tv']):.4f}",
        f"- Window pass count across candidate rows: {int(candidate_df['window_pass'].sum())} / {int(len(candidate_df))}",
        "",
        "## Interpretation",
        f"- Candidate rows evaluated: {int(len(candidate_df))}",
        "- The coupling is simulator-native: candidate release programs are fitted to Weibull-formulation inputs and run through the public OSPSuite-R project with the real PK-Sim engine.",
        "- The ISMN supplement contributes the clinical anchor and workbook inventory, while the executable PBPK demonstration uses the public OSP project because the supplement does not ship a machine-readable project file.",
        "",
        "## Limitations",
        "- This proof-of-principle is not a surrogate release-to-exposure model.",
        "- The public OSP project is used for executable coupling; the exact original ISMN PK-Sim engineering file is not available in the download bundle.",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    root = args.root.resolve()
    processed_dir = ensure_dir((root / args.processed_dir).resolve())
    results_dir = ensure_dir((root / args.results_dir).resolve())
    logs_dir = ensure_dir((root / args.logs_dir).resolve())
    osp_batch_root = ensure_dir((root / args.osp_batch_root).resolve())
    osp_batch_output = ensure_dir((root / args.osp_batch_output).resolve())
    runner = osp_runner_paths(root, args)
    helper_root = ensure_dir(osp_batch_root.parent)

    rng = np.random.default_rng(args.seed)

    clinical_path = processed_dir / "pbpk_clinical_concentration_long.parquet"
    if clinical_path.exists():
        clinical_long = pd.read_parquet(clinical_path)
    else:
        clinical_long = load_clinical_doc(root / "data/raw/pbpk/source/Supplementary Materials/supplementary meterial 1 (the detailed information of clinical study)")
        clinical_long.to_parquet(clinical_path, index=False)

    clinical_nca = summarize_clinical_nca(clinical_long)
    clinical_nca.to_csv(results_dir / "pbpk_clinical_nca.csv", index=False)

    workbook_summary = summarize_public_workbooks(root / "data/raw/pbpk/source/Supplementary Materials")
    workbook_summary.to_csv(results_dir / "pbpk_public_simulated_workbooks.csv", index=False)

    programs = []
    with (processed_dir / "release_programs_contiguous.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                programs.append(json.loads(line))
    if not programs:
        raise RuntimeError("No release programs available for Stage 8")

    baseline_program = select_baseline_program(programs)
    reference_spec = build_reference_spec()
    candidate_specs = build_release_candidate_specs(
        baseline_program=baseline_program,
        rng=rng,
        n_phase=int(args.n_phase),
        n_spline=int(args.n_spline),
    )

    for path in osp_batch_output.glob("*"):
        if path.is_file():
            path.unlink()
    base_snapshot_json = ensure_snapshot_json(root, runner, helper_root)
    base_snapshot = load_json(base_snapshot_json)
    prepare_snapshot_batch(base_snapshot, candidate_specs, osp_batch_root, reference_spec, args)
    run_osp_batch(runner, osp_batch_root, osp_batch_output, root, helper_root)

    reference_metrics_path = candidate_result_path(osp_batch_output, reference_spec["candidate_id"])
    reference_metrics = read_osp_result_metrics(reference_metrics_path)
    reference_df = pd.DataFrame([{
        "reference_id": reference_spec["candidate_id"],
        **reference_metrics,
        "snapshot_path": str(osp_batch_root / f"{reference_spec['candidate_id']}.json"),
    }])
    reference_df.to_csv(results_dir / "pbpk_osp_reference_metrics.csv", index=False)

    candidate_rows = []
    for spec in candidate_specs:
        result_csv = candidate_result_path(osp_batch_output, spec["candidate_id"])
        pk_metrics = read_osp_result_metrics(result_csv)
        candidate_row = {
            **spec,
            **pk_metrics,
            "snapshot_path": str(osp_batch_root / f"{spec['candidate_id']}.json"),
        }
        candidate_row["cmax_ratio"] = candidate_row["cmax_umol_L"] / max(reference_metrics["cmax_umol_L"], 1e-6)
        candidate_row["auc_ratio"] = candidate_row["auc0_last_umol_h_L"] / max(reference_metrics["auc0_last_umol_h_L"], 1e-6)
        candidate_row["tmax_error_h"] = abs(candidate_row["tmax_h"] - reference_metrics["tmax_h"])
        candidate_row["objective"] = pk_objective(reference_metrics, candidate_row)
        candidate_row["window_pass"] = bool(
            0.8 <= candidate_row["cmax_ratio"] <= 1.25
            and 0.8 <= candidate_row["auc_ratio"] <= 1.25
            and candidate_row["tmax_error_h"] <= 0.5
        )
        candidate_rows.append(candidate_row)

    candidate_df = pd.DataFrame(candidate_rows).sort_values(["objective", "method", "candidate_id"]).reset_index(drop=True)
    candidate_df.to_csv(results_dir / "phase_to_pk_map.csv", index=False)

    best_phase = candidate_df[candidate_df["method"] == "phase_space"].sort_values("objective").iloc[0].to_dict()
    best_spline = candidate_df[candidate_df["method"] == "pointwise_spline"].sort_values("objective").iloc[0].to_dict()

    optimized_rows = [
        {
            "role": "reference",
            "candidate_id": reference_spec["candidate_id"],
            "method": reference_spec["method"],
            "objective": 0.0,
            "program_json": None,
            "release_grid_h": reference_spec["release_grid_h"],
            "release_fraction": reference_spec["release_fraction"],
            "snapshot_path": str(osp_batch_root / f"{reference_spec['candidate_id']}.json"),
            "osp_result_csv": str(reference_metrics_path),
            "pk_metrics": reference_metrics,
        },
        {
            "role": "best_phase",
            "candidate_id": best_phase["candidate_id"],
            "method": best_phase["method"],
            "objective": float(best_phase["objective"]),
            "program_json": best_phase.get("program_json"),
            "release_grid_h": best_phase["release_grid_h"],
            "release_fraction": best_phase["release_fraction"],
            "snapshot_path": best_phase["snapshot_path"],
            "osp_result_csv": str(candidate_result_path(osp_batch_output, best_phase["candidate_id"])),
            "pk_metrics": {
                "cmax_umol_L": float(best_phase["cmax_umol_L"]),
                "tmax_h": float(best_phase["tmax_h"]),
                "auc0_last_umol_h_L": float(best_phase["auc0_last_umol_h_L"]),
            },
        },
        {
            "role": "best_spline",
            "candidate_id": best_spline["candidate_id"],
            "method": best_spline["method"],
            "objective": float(best_spline["objective"]),
            "program_json": best_spline.get("program_json"),
            "release_grid_h": best_spline["release_grid_h"],
            "release_fraction": best_spline["release_fraction"],
            "snapshot_path": best_spline["snapshot_path"],
            "osp_result_csv": str(candidate_result_path(osp_batch_output, best_spline["candidate_id"])),
            "pk_metrics": {
                "cmax_umol_L": float(best_spline["cmax_umol_L"]),
                "tmax_h": float(best_spline["tmax_h"]),
                "auc0_last_umol_h_L": float(best_spline["auc0_last_umol_h_L"]),
            },
        },
    ]
    with (processed_dir / "optimized_programs.jsonl").open("w", encoding="utf-8") as handle:
        for row in optimized_rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    report = build_report(
        clinical_nca=clinical_nca,
        workbook_summary=workbook_summary,
        reference_metrics=reference_metrics,
        candidate_df=candidate_df,
        best_phase=best_phase,
        best_spline=best_spline,
        runner=runner,
        base_snapshot_path=base_snapshot_json,
    )
    (root / "docs/pbpk_reproduction_report.md").write_text(report, encoding="utf-8")

    qc = {
        "status": "PASS" if not candidate_df.empty and len(reference_metrics) > 0 else "PARTIAL",
        "clinical_rows": int(len(clinical_long)),
        "clinical_nca_rows": int(len(clinical_nca)),
        "workbook_summary_rows": int(len(workbook_summary)),
        "candidate_rows": int(len(candidate_df)),
        "window_pass_count": int(candidate_df["window_pass"].sum()),
        "reference_metrics": reference_metrics,
        "best_phase_candidate": best_phase["candidate_id"],
        "best_phase_objective": float(best_phase["objective"]),
        "best_phase_window_pass": bool(best_phase["window_pass"]),
        "best_spline_candidate": best_spline["candidate_id"],
        "best_spline_objective": float(best_spline["objective"]),
        "best_spline_window_pass": bool(best_spline["window_pass"]),
        "snapshot_json": str(base_snapshot_json),
        "osp_batch_root": str(osp_batch_root),
        "osp_batch_output": str(osp_batch_output),
        "rscript": str(runner.rscript),
        "dotnet_root": str(runner.dotnet_root),
        "r_libs_user": str(runner.r_libs_user),
    }
    (logs_dir / "stage8_pbpk_case_qc.json").write_text(json.dumps(qc, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(qc, indent=2))
    return 0 if qc["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
