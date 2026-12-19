"""Publication-grade 300 DPI Matplotlib Pareto Front generator."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _parse_bool(val: Any) -> bool:
    return str(val).strip().lower() in ("true", "1", "yes")


def _format_reject_reason(row: Dict[str, Any]) -> str:
    """Format a concise, accurate rejection label showing the actual breached guardrail."""
    parts: List[str] = []
    if row["mass_err_pct"] >= 0.5:
        parts.append(f"mass err={row['mass_err_pct']:.2f}% (≥0.5%)")
    if row["energy_err_pct"] >= 1.0:
        parts.append(f"energy err={row['energy_err_pct']:.2f}% (≥1.0%)")
    if not _parse_bool(row["yplus_ok"]):
        if row["yplus_mean"] > 1.0:
            parts.append(f"y+ avg={row['yplus_mean']:.2f} (>1.0)")
        if row["yplus_max"] > 5.0:
            parts.append(f"y+ max={row['yplus_max']:.2f} (>5.0)")
    if not parts:
        raw = str(row.get("reject_reason", "")).strip()
        return raw[:36] if raw else "V&V check failed"
    return ", ".join(parts)


def plot_pareto_front(csv_path: Path, output_png: Path) -> None:
    """Plot Pressure Drop delta-P (Pa) vs. Peak Junction Temp T_max (C)."""
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            try:
                dp = float(row["delta_p_Pa"])
                tmax = float(row["t_max_C"])
            except (ValueError, KeyError):
                continue
            row["delta_p_Pa"] = dp
            row["t_max_C"] = tmax
            row["pitch_mm"] = float(row["pitch_mm"])
            row["flow_rate_lpm"] = float(row["flow_rate_lpm"])
            row["r_th_K_W"] = float(row["r_th_K_W"])
            row["mass_err_pct"] = float(row["mass_err_pct"])
            row["energy_err_pct"] = float(row["energy_err_pct"])
            row["yplus_mean"] = float(row["yplus_mean"])
            row["yplus_max"] = float(row["yplus_max"])
            row["vv_passed"] = _parse_bool(row["vv_passed"])
            row["is_pareto"] = _parse_bool(row["is_pareto"])
            row["is_selected_optimal"] = _parse_bool(row["is_selected_optimal"])
            rows.append(row)

    if not rows:
        raise ValueError(f"No valid numeric rows found in {csv_path}")

    accepted_dom = [r for r in rows if r["vv_passed"] and not r["is_pareto"]]
    pareto_pts = sorted([r for r in rows if r["is_pareto"]], key=lambda r: r["delta_p_Pa"])
    optimal_pts = [r for r in rows if r["is_selected_optimal"]]
    rejected_pts = [r for r in rows if not r["vv_passed"]]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#334155",
        "axes.linewidth": 1.0,
    })

    fig, ax = plt.subplots(figsize=(11.4, 7.0), dpi=300)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")

    ax.grid(True, linestyle="--", linewidth=0.65, color="#CBD5E1", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)

    # Pareto curve connecting V&V-accepted non-dominated points
    if len(pareto_pts) >= 2:
        ax.plot(
            [r["delta_p_Pa"] for r in pareto_pts],
            [r["t_max_C"] for r in pareto_pts],
            color="#0F766E",
            linestyle="--",
            linewidth=2.1,
            alpha=0.92,
            zorder=2,
            label="Pareto Front (V&V Accepted)",
        )

    if accepted_dom:
        ax.scatter(
            [r["delta_p_Pa"] for r in accepted_dom],
            [r["t_max_C"] for r in accepted_dom],
            s=120,
            color="#64748B",
            edgecolors="#1E293B",
            linewidths=1.05,
            zorder=3,
            label="V&V Accepted (Dominated)",
        )

    pareto_non_opt = [r for r in pareto_pts if not r["is_selected_optimal"]]
    if pareto_non_opt:
        ax.scatter(
            [r["delta_p_Pa"] for r in pareto_non_opt],
            [r["t_max_C"] for r in pareto_non_opt],
            s=160,
            color="#0D9488",
            edgecolors="#042F2E",
            linewidths=1.3,
            zorder=4,
            label="Pareto-Optimal Candidate",
        )

    if rejected_pts:
        ax.scatter(
            [r["delta_p_Pa"] for r in rejected_pts],
            [r["t_max_C"] for r in rejected_pts],
            s=190,
            marker="X",
            color="#DC2626",
            edgecolors="#450A0A",
            linewidths=1.05,
            zorder=5,
            label="Rejected by V&V Gate",
        )

    if optimal_pts:
        opt = optimal_pts[0]
        ax.scatter(
            [opt["delta_p_Pa"]],
            [opt["t_max_C"]],
            s=440,
            marker="*",
            color="#F59E0B",
            edgecolors="#451A03",
            linewidths=1.3,
            zorder=6,
            label="Selected Optimal (Knee Point)",
        )

    dp_all = [r["delta_p_Pa"] for r in rows]
    t_all = [r["t_max_C"] for r in rows]
    dp_span = max(max(dp_all) - min(dp_all), 100.0)
    t_span = max(max(t_all) - min(t_all), 2.0)
    ax.set_xlim(0.0, max(dp_all) + 0.14 * dp_span)
    ax.set_ylim(min(t_all) - 0.13 * t_span, max(t_all) + 0.16 * t_span)

    dp_lo, dp_hi = ax.get_xlim()
    t_lo, t_hi = ax.get_ylim()

    # Clean per-case label offsets to guarantee zero overlap across the 9-point matrix
    custom_offsets = {
        "P3p5_Q2": (12, 2, "left"),
        "P2p5_Q2": (12, 4, "left"),
        "P3p5_Q4": (-12, -3, "right"),
        "P2p5_Q4": (10, 12, "left"),
        "P3p5_Q6": (10, -14, "left"),
        "P1p5_Q4": (12, 10, "left"),
    }

    for r in rows:
        cid = r["case_id"]
        label_short = f"P={r['pitch_mm']:.1f} mm, {r['flow_rate_lpm']:.0f} L/min"
        if r["is_selected_optimal"]:
            box_text = (
                f"SELECTED OPTIMAL ({cid})\n"
                f"Pitch: {r['pitch_mm']:.1f} mm  |  Flow: {r['flow_rate_lpm']:.0f} L/min\n"
                f"ΔP = {r['delta_p_Pa']:,.0f} Pa  |  Tmax = {r['t_max_C']:.2f} °C\n"
                f"Rth = {r['r_th_K_W']:.4f} K/W\n"
                f"V&V: mass {r['mass_err_pct']:.3f}%, E {r['energy_err_pct']:.3f}%,\n"
                f"         y+ avg {r['yplus_mean']:.2f} (≤1.0), max {r['yplus_max']:.2f} (≤5.0)"
            )
            ax.annotate(
                box_text,
                xy=(r["delta_p_Pa"], r["t_max_C"]),
                xytext=(r["delta_p_Pa"] + 0.14 * (dp_hi - dp_lo), r["t_max_C"] + 0.25 * (t_hi - t_lo)),
                fontsize=8.3,
                fontweight="medium",
                color="#0F172A",
                bbox=dict(
                    boxstyle="round,pad=0.52",
                    facecolor="#FFFBEB",
                    edgecolor="#D97706",
                    linewidth=1.5,
                ),
                arrowprops=dict(
                    arrowstyle="->",
                    color="#B45309",
                    linewidth=1.5,
                    connectionstyle="arc3,rad=0.14",
                ),
                zorder=8,
            )
        elif not r["vv_passed"]:
            reason_line = _format_reject_reason(r)
            txt = f"{label_short}\nREJECTED: {reason_line}"
            if cid == "P2p5_Q6":
                dx, dy, ha = (12, 28, "left")
            elif cid == "P1p5_Q6":
                dx, dy, ha = (-14, 28, "right")
            else:
                dx, dy, ha = (-14, 24, "right") if r["delta_p_Pa"] > 0.5 * dp_hi else (14, 24, "left")
            ax.annotate(
                txt,
                xy=(r["delta_p_Pa"], r["t_max_C"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=7.8,
                fontweight="bold",
                color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.32", facecolor="#FEF2F2", edgecolor="#DC2626", linewidth=1.0, alpha=0.97),
                arrowprops=dict(arrowstyle="->", color="#DC2626", linewidth=1.0),
                zorder=7,
            )
        else:
            dx, dy, ha = custom_offsets.get(
                cid,
                (10, 8, "left") if r["delta_p_Pa"] < 0.78 * dp_hi else (-10, 8, "right"),
            )
            ax.annotate(
                label_short,
                xy=(r["delta_p_Pa"], r["t_max_C"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va="center",
                fontsize=8.0,
                color="#1E293B",
                bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
                zorder=5,
            )

    ax.set_xlabel("Pressure Drop, ΔP  (Pa)", fontsize=12, fontweight="bold", color="#0F172A", labelpad=9)
    ax.set_ylabel("Peak Junction Temperature, Tmax  (°C)", fontsize=12, fontweight="bold", color="#0F172A", labelpad=9)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.tick_params(axis="both", labelsize=10, colors="#334155")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.annotate(
        "← Better (lower ΔP & lower Tmax)",
        xy=(0.015, 0.025),
        xycoords="axes fraction",
        fontsize=8.3,
        color="#0F766E",
        fontstyle="italic",
        alpha=0.9,
    )

    fig.suptitle(
        "Micro-Channel Cold Plate DOE — Thermal-Hydraulic Pareto Front",
        fontsize=15.0,
        fontweight="bold",
        color="#0F172A",
        y=0.962,
    )
    ax.set_title(
        "300 W Copper Plate  |  Water Inlet 25 °C  |  OpenFOAM 14 CHT (foamMultiRun)  |  V&V Gate: mass < 0.5%, energy < 1.0%, y+ avg ≤ 1.0 & max ≤ 5.0",
        fontsize=8.9,
        color="#475569",
        pad=12,
    )

    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles,
        labels,
        loc="upper right",
        frameon=True,
        facecolor="#FFFFFF",
        edgecolor="#CBD5E1",
        framealpha=0.96,
        fontsize=8.9,
        borderpad=0.68,
        handletextpad=0.6,
    )

    n_acc = sum(1 for r in rows if r["vv_passed"])
    n_rej = len(rows) - n_acc
    fig.text(
        0.5,
        0.012,
        f"Automated Python + OpenFOAM 14 Batch Orchestrator  •  9-Point Matrix (Pitch 1.5/2.5/3.5 mm × Flow 2/4/6 L/min)  •  Accepted: {n_acc}  |  Rejected: {n_rej}",
        ha="center",
        fontsize=8.2,
        color="#64748B",
    )

    plt.tight_layout(rect=[0.0, 0.032, 1.0, 0.925])
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300, facecolor=fig.get_facecolor())
    plt.close(fig)
