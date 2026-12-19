#!/usr/bin/env python3
"""CLI entry point for the OpenFOAM 14 micro-channel cold plate DOE orchestrator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.parse_results import collect_and_export
from src.plot_pareto import plot_pareto_front
from src.runner import build_design_points, load_config, run_case


def _print_summary(records: List[dict]) -> None:
    header = (
        f"{'Case':<10} {'P(mm)':>6} {'Q(L/m)':>6} {'Re':>6} {'dP(Pa)':>9} {'Tmax(C)':>8} "
        f"{'Rth':>7} {'mass%':>7} {'E%':>7} {'y+avg':>6} {'y+max':>6} {'Status':<10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for r in records:
        status = "OPTIMAL*" if r.get("is_selected_optimal") else ("PARETO" if r.get("is_pareto") else ("PASS" if r["vv_passed"] else "REJECTED"))
        print(
            f"{r['case_id']:<10} {r['pitch_mm']:>6.1f} {r['flow_rate_lpm']:>6.1f} {r['reynolds']:>6.0f} "
            f"{r['delta_p_Pa']:>9.1f} {r['t_max_C']:>8.2f} {r['r_th_K_W']:>7.4f} "
            f"{r['mass_err_pct']:>7.3f} {r['energy_err_pct']:>7.3f} {r['yplus_mean']:>6.2f} "
            f"{r['yplus_max']:>6.2f} {status:<10}"
        )


def _render_optimal_paraview(records: List[dict], runs_dir: Path, results_dir: Path, cfg: dict) -> None:
    opt = next((r for r in records if r.get("is_selected_optimal")), None)
    if opt is None:
        print("No V&V-accepted optimal point available for ParaView rendering.")
        return
    case_dir = runs_dir / opt["case_id"]
    out_png = results_dir / "optimal_3d_cutaway.png"
    title = (
        f"Optimal Cold Plate: {opt['case_id']}  -  3D CHT Temperature Cutaway"
    )
    subtitle = (
        f"Pitch {opt['pitch_mm']:.1f} mm  ·  Flow {opt['flow_rate_lpm']:.0f} L/min (Re={opt['reynolds']:.0f})  ·  "
        f"ΔP = {opt['delta_p_Pa']:,.0f} Pa  ·  Tmax = {opt['t_max_C']:.2f} °C  ·  Rth = {opt['r_th_K_W']:.4f} K/W  ·  "
        f"V&V PASS (mass {opt['mass_err_pct']:.3f}%, E {opt['energy_err_pct']:.3f}%, y+max {opt['yplus_max']:.2f})"
    )
    script = ROOT / "src" / "render_paraview.py"
    cmd = [
        "pvpython",
        "--force-offscreen-rendering",
        str(script),
        "--case-dir", str(case_dir),
        "--output", str(out_png),
        "--pitch-mm", str(opt["pitch_mm"]),
        "--length-mm", str(cfg["geometry"]["plate_length_mm"]),
        "--title", title,
        "--subtitle", subtitle,
    ]
    print(f"\nRendering 3D ParaView cutaway for {opt['case_id']} ...")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"pvpython failed with exit code {res.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated OpenFOAM 14 cold plate CHT DOE runner")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "design_matrix.yaml")
    parser.add_argument("--cases", nargs="+", default=None, help="Subset of case IDs to execute (e.g., P2p5_Q4)")
    parser.add_argument("--np", type=int, default=None, help="MPI ranks per case (overrides YAML)")
    parser.add_argument("--jobs", type=int, default=None, help="Max concurrent cases (overrides YAML)")
    parser.add_argument("--dry-run", action="store_true", help="Generate blockMeshDict only without running OpenFOAM")
    parser.add_argument("--post-only", action="store_true", help="Skip CFD execution; run V&V gate, CSV export, and Pareto plot")
    parser.add_argument("--skip-paraview", action="store_true", help="Skip 3D ParaView cutaway render")
    args = parser.parse_args()

    cfg = load_config(args.config)
    n_procs = args.np if args.np is not None else int(cfg["solver"]["n_procs"])
    max_jobs = args.jobs if args.jobs is not None else int(cfg["solver"].get("max_concurrent_jobs", 1))
    runs_dir = ROOT / "runs"
    results_dir = ROOT / "results"
    base_case_dir = ROOT / "base_case"

    all_points = build_design_points(cfg)
    selected_points = (
        [pt for pt in all_points if pt["case_id"] in set(args.cases)]
        if args.cases
        else all_points
    )
    if not selected_points:
        raise ValueError(f"No matching cases found for {args.cases}. Available: {[p['case_id'] for p in all_points]}")

    if not args.post_only:
        workers = max(1, min(max_jobs, len(selected_points)))
        print(f"Launching {len(selected_points)} case(s) with jobs={workers}, np={n_procs} ({workers * n_procs} total MPI ranks)...")
        if workers == 1:
            for pt in selected_points:
                run_case(pt, base_case_dir, runs_dir, cfg, n_procs=n_procs, dry_run=args.dry_run)
        else:
            errors = []
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_map = {
                    executor.submit(run_case, pt, base_case_dir, runs_dir, cfg, n_procs, args.dry_run): pt["case_id"]
                    for pt in selected_points
                }
                for fut in as_completed(future_map):
                    cid = future_map[fut]
                    try:
                        fut.result()
                    except Exception as exc:
                        errors.append(f"{cid}: {exc}")
                        print(f"  [{cid}] ERROR: {exc}", flush=True)
            if errors:
                raise RuntimeError("One or more DOE cases failed:\n" + "\n".join(errors))

    if args.dry_run:
        print(f"Dry-run completed for {len(selected_points)} cases.")
        return

    # Always evaluate all points if full DOE or subset when --cases is used
    eval_points = selected_points if args.cases else all_points
    records = collect_and_export(eval_points, runs_dir, results_dir, cfg)
    _print_summary(records)

    csv_path = results_dir / "doe_results.csv"
    pareto_png = results_dir / "pareto_front.png"
    plot_pareto_front(csv_path, pareto_png)
    print(f"\nExported CSV:    {csv_path}")
    print(f"Exported V&V:    {results_dir / 'vv_report.json'}")
    print(f"Exported Pareto: {pareto_png}")

    if not args.skip_paraview and not args.cases:
        _render_optimal_paraview(records, runs_dir, results_dir, cfg)


if __name__ == "__main__":
    main()
