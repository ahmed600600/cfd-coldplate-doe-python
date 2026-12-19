"""Automated V&V guardrail gate for OpenFOAM 14 multi-region CHT cold plate runs.

Acceptance criteria (all must pass before a DOE point is accepted):
  - mass_err_pct   < max_mass_err_pct   (default 0.5%)
  - energy_err_pct < max_energy_err_pct (default 1.0%)
  - yplus_ok       == True              (yPlus_mean <= 1.0 and yPlus_max <= 5.0)
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def _find_latest_dat(func_dir: Path, filename: str) -> Optional[Path]:
    """Find the most recent time-directory .dat file inside a postProcessing folder."""
    if not func_dir.exists():
        return None
    candidates: List[Tuple[float, Path]] = []
    for child in func_dir.iterdir():
        if not child.is_dir():
            continue
        target = child / filename
        if not target.exists():
            continue
        try:
            t_val = float(child.name)
        except ValueError:
            t_val = -1.0
        candidates.append((t_val, target))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[-1][1]


def read_last_sfv_value(case_dir: Path, func_name: str, region: Optional[str] = None) -> Tuple[float, float]:
    """Read (time, value) from the last non-comment line of a surfaceFieldValue .dat file."""
    base = case_dir / "postProcessing"
    search_dirs = [base / region / func_name, base / func_name] if region else [base / func_name]
    dat_path: Optional[Path] = None
    for d in search_dirs:
        dat_path = _find_latest_dat(d, "surfaceFieldValue.dat")
        if dat_path is not None:
            break
    if dat_path is None:
        raise FileNotFoundError(f"Could not find surfaceFieldValue.dat for '{func_name}' in {case_dir / 'postProcessing'}")

    last_line = None
    with dat_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            last_line = stripped
    if last_line is None:
        raise ValueError(f"No data rows found in {dat_path}")
    parts = last_line.split()
    return float(parts[0]), float(parts[1])


def read_yplus_stats(case_dir: Path, func_name: str = "yPlusFluid", region: str = "fluid") -> Dict[str, Any]:
    """Read min, max, and area/face-average y+ from OpenFOAM yPlus.dat (latest row per patch)."""
    base = case_dir / "postProcessing"
    search_dirs = [base / region / func_name, base / func_name]
    dat_path: Optional[Path] = None
    for d in search_dirs:
        dat_path = _find_latest_dat(d, "yPlus.dat")
        if dat_path is not None:
            break
    if dat_path is None:
        raise FileNotFoundError(f"Could not find yPlus.dat for '{func_name}' in {case_dir / 'postProcessing'}")

    latest_time = -1.0
    rows_by_patch: Dict[str, Tuple[float, float, float]] = {}
    with dat_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 5:
                continue
            t_val = float(parts[0])
            patch = parts[1]
            y_min, y_max, y_avg = float(parts[2]), float(parts[3]), float(parts[4])
            if t_val > latest_time:
                latest_time = t_val
                rows_by_patch = {}
            if abs(t_val - latest_time) <= 1e-12:
                rows_by_patch[patch] = (y_min, y_max, y_avg)

    if not rows_by_patch:
        raise ValueError(f"No valid y+ rows found in {dat_path}")

    # Prefer wetted heated interface for mean/max check, while reporting all patches
    all_mins = [v[0] for v in rows_by_patch.values()]
    all_maxs = [v[1] for v in rows_by_patch.values()]
    all_avgs = [v[2] for v in rows_by_patch.values()]
    wetted = rows_by_patch.get("fluid_to_solid")
    return {
        "time": latest_time,
        "yplus_min": min(all_mins),
        "yplus_max": max(all_maxs),
        "yplus_mean": wetted[2] if wetted is not None else sum(all_avgs) / len(all_avgs),
        "yplus_patches": {
            k: {"min": v[0], "max": v[1], "avg": v[2]} for k, v in rows_by_patch.items()
        },
    }


def evaluate_case(
    case_dir: Path,
    case_meta: Dict[str, Any],
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Extract KPIs and evaluate V&V guardrails for one completed OpenFOAM case."""
    vv_cfg = cfg["vv_guardrails"]
    cp_fluid = float(cfg["materials"]["fluid"]["Cp"])
    rho_fluid = float(cfg["materials"]["fluid"]["rho"])
    t_in_k = float(cfg["operating_conditions"]["inlet_temp_K"])
    q_unit_w = float(case_meta["q_unit_W"])
    n_channels = int(case_meta["n_channels"])

    try:
        t_iter, m_in_signed = read_last_sfv_value(case_dir, "massFlowInlet", region="fluid")
        _, m_out_signed = read_last_sfv_value(case_dir, "massFlowOutlet", region="fluid")
        _, p_in = read_last_sfv_value(case_dir, "pressureInlet", region="fluid")
        _, p_out = read_last_sfv_value(case_dir, "pressureOutlet", region="fluid")
        _, t_bulk_in = read_last_sfv_value(case_dir, "tempBulkInlet", region="fluid")
        _, t_bulk_out = read_last_sfv_value(case_dir, "tempBulkOutlet", region="fluid")
        _, t_base_max = read_last_sfv_value(case_dir, "heatBaseMax", region="solid")
        _, t_base_avg = read_last_sfv_value(case_dir, "heatBaseAvg", region="solid")
        yplus_info = read_yplus_stats(case_dir, "yPlusFluid", region="fluid")
    except (FileNotFoundError, ValueError) as exc:
        return {
            **case_meta,
            "converged_iter": 0,
            "delta_p_Pa": math.nan,
            "t_max_C": math.nan,
            "t_base_avg_C": math.nan,
            "t_out_C": math.nan,
            "r_th_K_W": math.nan,
            "pump_power_W": math.nan,
            "mass_in_kg_s": math.nan,
            "mass_out_kg_s": math.nan,
            "q_out_W": math.nan,
            "mass_err_pct": math.nan,
            "energy_err_pct": math.nan,
            "yplus_min": math.nan,
            "yplus_mean": math.nan,
            "yplus_max": math.nan,
            "yplus_ok": False,
            "vv_passed": False,
            "reject_reasons": [f"MISSING_DATA: {exc}"],
        }

    m_in = abs(m_in_signed)
    m_out = abs(m_out_signed)
    mass_err_pct = abs(m_in - m_out) / max(m_in, 1e-12) * 100.0

    q_out_w = m_out * cp_fluid * (t_bulk_out - t_bulk_in)
    energy_err_pct = abs(q_unit_w - q_out_w) / max(abs(q_unit_w), 1e-12) * 100.0

    delta_p_pa = p_in - p_out
    t_max_c = t_base_max - 273.15
    t_base_avg_c = t_base_avg - 273.15
    t_out_c = t_bulk_out - 273.15
    q_total_w = float(cfg["operating_conditions"]["total_heat_load_W"])
    r_th_k_w = (t_base_max - t_in_k) / q_total_w
    vol_flow_total_m3_s = float(case_meta["flow_rate_lpm"]) / 60000.0
    pump_power_w = delta_p_pa * vol_flow_total_m3_s

    yplus_mean = float(yplus_info["yplus_mean"])
    yplus_max = float(yplus_info["yplus_max"])
    yplus_mean_max = float(vv_cfg["yplus_mean_max"])
    yplus_max_limit = float(vv_cfg["yplus_max_limit"])
    yplus_ok = (
        math.isfinite(yplus_mean)
        and math.isfinite(yplus_max)
        and yplus_mean <= yplus_mean_max
        and yplus_max <= yplus_max_limit
    )

    max_mass_err = float(vv_cfg["max_mass_err_pct"])
    max_energy_err = float(vv_cfg["max_energy_err_pct"])

    reject_reasons: List[str] = []
    if not math.isfinite(mass_err_pct) or mass_err_pct >= max_mass_err:
        reject_reasons.append(f"mass_err={mass_err_pct:.3f}%>={max_mass_err:.2f}%")
    if not math.isfinite(energy_err_pct) or energy_err_pct >= max_energy_err:
        reject_reasons.append(f"energy_err={energy_err_pct:.3f}%>={max_energy_err:.2f}%")
    if not yplus_ok:
        reject_reasons.append(
            f"y+_check_failed (mean={yplus_mean:.2f}>{yplus_mean_max:.1f} or max={yplus_max:.2f}>{yplus_max_limit:.1f})"
        )
    if not math.isfinite(delta_p_pa) or delta_p_pa <= 0.0:
        reject_reasons.append(f"invalid_delta_p={delta_p_pa:.2f}Pa")

    vv_passed = len(reject_reasons) == 0

    return {
        **case_meta,
        "converged_iter": int(round(t_iter)),
        "delta_p_Pa": round(delta_p_pa, 2),
        "t_max_C": round(t_max_c, 3),
        "t_base_avg_C": round(t_base_avg_c, 3),
        "t_out_C": round(t_out_c, 3),
        "r_th_K_W": round(r_th_k_w, 5),
        "pump_power_W": round(pump_power_w, 4),
        "mass_in_kg_s": round(m_in * n_channels, 6),
        "mass_out_kg_s": round(m_out * n_channels, 6),
        "mass_in_unit_kg_s": round(m_in, 7),
        "q_out_W": round(q_out_w * n_channels, 3),
        "mass_err_pct": round(mass_err_pct, 4),
        "energy_err_pct": round(energy_err_pct, 4),
        "yplus_min": round(float(yplus_info["yplus_min"]), 4),
        "yplus_mean": round(yplus_mean, 4),
        "yplus_max": round(yplus_max, 4),
        "yplus_patches": yplus_info["yplus_patches"],
        "yplus_ok": bool(yplus_ok),
        "vv_passed": bool(vv_passed),
        "reject_reasons": reject_reasons,
        "rho_used_kg_m3": rho_fluid,
    }


def write_vv_report(records: List[Dict[str, Any]], output_path: Path, cfg: Dict[str, Any]) -> None:
    """Write structured JSON V&V report summarizing accepted and rejected points."""
    passed = [r["case_id"] for r in records if r["vv_passed"]]
    rejected = [
        {"case_id": r["case_id"], "reasons": r["reject_reasons"]}
        for r in records
        if not r["vv_passed"]
    ]
    report = {
        "guardrails": cfg["vv_guardrails"],
        "total_points": len(records),
        "accepted_count": len(passed),
        "rejected_count": len(rejected),
        "accepted_cases": passed,
        "rejected_cases": rejected,
        "cases": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
