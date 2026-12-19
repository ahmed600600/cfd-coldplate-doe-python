"""Aggregate OpenFOAM CHT DOE results, compute Pareto front, and write CSV/JSON."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List

from .vv_gate import evaluate_case, write_vv_report

CSV_COLUMNS = [
    "case_id",
    "pitch_mm",
    "channel_width_mm",
    "n_channels",
    "flow_rate_lpm",
    "reynolds",
    "delta_p_Pa",
    "t_max_C",
    "t_base_avg_C",
    "t_out_C",
    "r_th_K_W",
    "pump_power_W",
    "mass_err_pct",
    "energy_err_pct",
    "yplus_mean",
    "yplus_max",
    "yplus_ok",
    "vv_passed",
    "reject_reason",
    "is_pareto",
    "is_selected_optimal",
]


def mark_pareto_and_optimal(records: List[Dict[str, Any]]) -> None:
    """Annotate records in-place with is_pareto and is_selected_optimal (utopia knee point).

    Only V&V-accepted points are eligible for the Pareto front and optimal selection.
    Objectives minimized: delta_p_Pa and t_max_C.
    """
    for r in records:
        r["is_pareto"] = False
        r["is_selected_optimal"] = False
        r["reject_reason"] = "; ".join(r.get("reject_reasons", [])) if not r["vv_passed"] else ""

    valid = [
        r for r in records
        if r["vv_passed"] and math.isfinite(r["delta_p_Pa"]) and math.isfinite(r["t_max_C"])
    ]
    if not valid:
        return

    pareto: List[Dict[str, Any]] = []
    for candidate in valid:
        dominated = any(
            (other["delta_p_Pa"] <= candidate["delta_p_Pa"] and other["t_max_C"] <= candidate["t_max_C"])
            and (other["delta_p_Pa"] < candidate["delta_p_Pa"] or other["t_max_C"] < candidate["t_max_C"])
            for other in valid
            if other["case_id"] != candidate["case_id"]
        )
        if not dominated:
            candidate["is_pareto"] = True
            pareto.append(candidate)

    if len(pareto) == 1:
        pareto[0]["is_selected_optimal"] = True
        return

    dp_vals = [r["delta_p_Pa"] for r in pareto]
    t_vals = [r["t_max_C"] for r in pareto]
    dp_min, dp_max = min(dp_vals), max(dp_vals)
    t_min, t_max = min(t_vals), max(t_vals)
    dp_span = max(dp_max - dp_min, 1e-12)
    t_span = max(t_max - t_min, 1e-12)

    best = min(
        pareto,
        key=lambda r: math.hypot((r["delta_p_Pa"] - dp_min) / dp_span, (r["t_max_C"] - t_min) / t_span),
    )
    best["is_selected_optimal"] = True


def collect_and_export(
    design_points: List[Dict[str, Any]],
    runs_dir: Path,
    results_dir: Path,
    cfg: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Evaluate all design points, compute Pareto front, and write CSV + JSON reports."""
    records = [
        evaluate_case(runs_dir / pt["case_id"], pt, cfg)
        for pt in design_points
    ]
    mark_pareto_and_optimal(records)

    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "doe_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow({col: r.get(col, "") for col in CSV_COLUMNS})

    write_vv_report(records, results_dir / "vv_report.json", cfg)
    return records
