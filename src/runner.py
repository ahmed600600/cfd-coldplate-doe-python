"""Headless OpenFOAM 14 batch orchestrator (foamDictionary + mpirun, zero GUI)."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from .geometry_mesh import generate_block_mesh_dict


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _format_case_id(pitch_mm: float, flow_lpm: float) -> str:
    p_str = f"{pitch_mm:.1f}".replace(".", "p")
    q_str = f"{int(flow_lpm)}" if abs(flow_lpm - round(flow_lpm)) < 1e-9 else f"{flow_lpm:.1f}".replace(".", "p")
    return f"P{p_str}_Q{q_str}"


def build_design_points(cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Expand YAML design matrix into concrete unit-channel physics and BC parameters."""
    geom = cfg["geometry"]
    ops = cfg["operating_conditions"]
    fluid = cfg["materials"]["fluid"]
    solid = cfg["materials"]["solid"]
    dm = cfg["design_matrix"]

    plate_w_mm = float(geom["plate_width_mm"])
    plate_l_m = float(geom["plate_length_mm"]) * 1e-3
    ch_h_m = float(geom["channel_height_mm"]) * 1e-3
    fin_t_mm = float(geom["fin_thickness_mm"])
    q_total_w = float(ops["total_heat_load_W"])
    turb_i = float(ops["turbulence_intensity"])
    mix_ratio = float(ops["mixing_length_ratio"])

    rho = float(fluid["rho"])
    mu = float(fluid["mu"])
    kappa_s = float(solid["kappa"])

    points: List[Dict[str, Any]] = []
    for pitch_mm in dm["fin_pitch_mm"]:
        pitch_mm = float(pitch_mm)
        ch_w_mm = pitch_mm - fin_t_mm
        ch_w_m = ch_w_mm * 1e-3
        pitch_m = pitch_mm * 1e-3
        n_channels = int(round(plate_w_mm / pitch_mm))
        area_ch = ch_w_m * ch_h_m
        d_h = 2.0 * ch_w_m * ch_h_m / (ch_w_m + ch_h_m)

        q_unit_w = q_total_w / n_channels
        heat_flux_w_m2 = q_unit_w / (pitch_m * plate_l_m)
        temp_grad_k_m = heat_flux_w_m2 / kappa_s

        for flow_lpm in dm["flow_rate_lpm"]:
            flow_lpm = float(flow_lpm)
            vol_flow_unit_m3_s = (flow_lpm / 60000.0) / n_channels
            mass_flow_unit_kg_s = rho * vol_flow_unit_m3_s
            u_in = vol_flow_unit_m3_s / area_ch
            reynolds = rho * u_in * d_h / mu

            # Standard turbulent inflow initialization estimates (kOmegaSST)
            mixing_len = mix_ratio * d_h
            k_in = max(1.5 * (u_in * turb_i) ** 2, 1e-6)
            omega_in = max(math.sqrt(k_in) / (0.09**0.25 * mixing_len), 1.0)

            points.append({
                "case_id": _format_case_id(pitch_mm, flow_lpm),
                "pitch_mm": round(pitch_mm, 3),
                "channel_width_mm": round(ch_w_mm, 3),
                "n_channels": n_channels,
                "flow_rate_lpm": round(flow_lpm, 3),
                "u_inlet_m_s": round(u_in, 4),
                "dh_mm": round(d_h * 1e3, 4),
                "reynolds": round(reynolds, 1),
                "q_unit_W": round(q_unit_w, 6),
                "heat_flux_W_m2": round(heat_flux_w_m2, 2),
                "temp_gradient_K_m": round(temp_grad_k_m, 4),
                "mass_flow_unit_kg_s": mass_flow_unit_kg_s,
                "k_inlet": k_in,
                "omega_inlet": omega_in,
                "mixing_length_m": mixing_len,
            })
    return points


def _run_cmd(cmd: List[str], cwd: Path, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if proc.returncode != 0:
        tail = ""
        try:
            lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
            tail = "\n".join(lines[-25:])
        except OSError:
            pass
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"Log: {log_path}\n--- tail ---\n{tail}"
        )


def _foam_dict_set(case_dir: Path, rel_dict: str, entry: str, value: str, log_path: Path) -> None:
    _run_cmd(["foamDictionary", rel_dict, "-entry", entry, "-set", value], case_dir, log_path)


def prepare_case(
    pt: Dict[str, Any],
    base_case_dir: Path,
    runs_dir: Path,
    cfg: Dict[str, Any],
    n_procs: int,
) -> Path:
    """Create run directory, generate conformal blockMeshDict, split regions, and inject BCs via foamDictionary."""
    case_dir = runs_dir / pt["case_id"]
    if case_dir.exists():
        shutil.rmtree(case_dir)
    shutil.copytree(base_case_dir, case_dir)

    logs_dir = case_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    mesh_stats = generate_block_mesh_dict(
        case_dir / "system" / "blockMeshDict",
        pitch_mm=pt["pitch_mm"],
        geometry=cfg["geometry"],
        mesh_cfg=cfg["mesh"],
    )
    print(
        f"  [{pt['case_id']}] Mesh plan: {mesh_stats['n_fluid_cells']:,} fluid + "
        f"{mesh_stats['n_solid_cells']:,} solid = {mesh_stats['n_total_cells']:,} cells "
        f"(r_y={mesh_stats['r_y']:.2f}, r_z={mesh_stats['r_z']:.2f})"
    )

    # Inject case-specific parameters cleanly using OpenFOAM's foamDictionary
    solver_cfg = cfg["solver"]
    _foam_dict_set(case_dir, "system/controlDict", "endTime", str(int(solver_cfg["end_time"])), logs_dir / "foamDict_control.log")
    _foam_dict_set(case_dir, "system/controlDict", "writeInterval", str(int(solver_cfg["write_interval"])), logs_dir / "foamDict_control_wi.log")
    _foam_dict_set(case_dir, "system/controlDict", "purgeWrite", str(int(solver_cfg["purge_write"])), logs_dir / "foamDict_control_pw.log")

    for rel_decomp in ("system/decomposeParDict", "system/fluid/decomposeParDict", "system/solid/decomposeParDict"):
        _foam_dict_set(
            case_dir,
            rel_decomp,
            "numberOfSubdomains",
            str(n_procs),
            logs_dir / f"foamDict_{Path(rel_decomp).parent.name}_decomp.log",
        )

    t_in_k = float(cfg["operating_conditions"]["inlet_temp_K"])
    _foam_dict_set(
        case_dir,
        "0/fluid/U",
        "boundaryField/inlet/massFlowRate",
        f"constant {pt['mass_flow_unit_kg_s']:.8e}",
        logs_dir / "foamDict_U.log",
    )
    _foam_dict_set(
        case_dir,
        "0/fluid/U",
        "internalField",
        f"uniform ({pt['u_inlet_m_s']:.6f} 0 0)",
        logs_dir / "foamDict_U_int.log",
    )
    _foam_dict_set(
        case_dir,
        "0/fluid/T",
        "internalField",
        f"uniform {t_in_k:.2f}",
        logs_dir / "foamDict_T_fluid.log",
    )
    _foam_dict_set(
        case_dir,
        "0/fluid/k",
        "internalField",
        f"uniform {pt['k_inlet']:.6e}",
        logs_dir / "foamDict_k.log",
    )
    _foam_dict_set(
        case_dir,
        "0/fluid/omega",
        "internalField",
        f"uniform {pt['omega_inlet']:.6e}",
        logs_dir / "foamDict_omega_int.log",
    )
    _foam_dict_set(
        case_dir,
        "0/fluid/omega",
        "boundaryField/inlet/mixingLength",
        f"{pt['mixing_length_m']:.6e}",
        logs_dir / "foamDict_omega_ml.log",
    )
    _foam_dict_set(
        case_dir,
        "0/solid/T",
        "boundaryField/heatBase/gradient",
        f"uniform {pt['temp_gradient_K_m']:.6f}",
        logs_dir / "foamDict_T_solid_grad.log",
    )
    # Warm-start solid close to expected average temperature (~T_in + 10 K) for faster convergence
    _foam_dict_set(
        case_dir,
        "0/solid/T",
        "internalField",
        f"uniform {t_in_k + 10.0:.2f}",
        logs_dir / "foamDict_T_solid_int.log",
    )
    return case_dir


def run_case(
    pt: Dict[str, Any],
    base_case_dir: Path,
    runs_dir: Path,
    cfg: Dict[str, Any],
    n_procs: int,
    dry_run: bool = False,
) -> Path:
    """Prepare, mesh, decompose, solve in parallel via mpirun, and reconstruct one DOE case."""
    print(
        f"[{pt['case_id']}] pitch={pt['pitch_mm']:.1f} mm, flow={pt['flow_rate_lpm']:.1f} L/min, "
        f"N={pt['n_channels']}, Re={pt['reynolds']:.0f}, u_in={pt['u_inlet_m_s']:.2f} m/s, "
        f"q''={pt['heat_flux_W_m2'] / 1e4:.2f} W/cm^2"
    )
    if dry_run:
        case_dir = runs_dir / pt["case_id"]
        if case_dir.exists():
            shutil.rmtree(case_dir)
        shutil.copytree(base_case_dir, case_dir)
        generate_block_mesh_dict(
            case_dir / "system" / "blockMeshDict",
            pitch_mm=pt["pitch_mm"],
            geometry=cfg["geometry"],
            mesh_cfg=cfg["mesh"],
        )
        print(f"  [{pt['case_id']}] Dry-run prepared at {case_dir}")
        return case_dir

    case_dir = prepare_case(pt, base_case_dir, runs_dir, cfg, n_procs)
    logs_dir = case_dir / "logs"

    print(f"  [{pt['case_id']}] Running blockMesh -> checkMesh -> splitMeshRegions ...")
    _run_cmd(["blockMesh"], case_dir, logs_dir / "blockMesh.log")
    _run_cmd(["checkMesh"], case_dir, logs_dir / "checkMesh.log")
    _run_cmd(["splitMeshRegions", "-cellZones", "all"], case_dir, logs_dir / "splitMeshRegions.log")

    # Remove single-region parent mesh so foamMultiRun reads fluid/solid cleanly
    parent_poly = case_dir / "constant" / "polyMesh"
    if parent_poly.exists():
        shutil.rmtree(parent_poly)

    print(f"  [{pt['case_id']}] Running decomposePar -> mpirun -np {n_procs} foamMultiRun -parallel ...")
    _run_cmd(["decomposePar", "-allRegions", "-force"], case_dir, logs_dir / "decomposePar.log")
    _run_cmd(
        ["mpirun", "--bind-to", "none", "-np", str(n_procs), "foamMultiRun", "-parallel"],
        case_dir,
        logs_dir / "foamMultiRun.log",
    )
    _run_cmd(["reconstructPar", "-allRegions", "-latestTime"], case_dir, logs_dir / "reconstructPar.log")

    # Touch .foam file for ParaView loading
    (case_dir / "case.foam").touch()
    print(f"  [{pt['case_id']}] Solver finished cleanly.")
    return case_dir
