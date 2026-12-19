# cfd-coldplate-doe-python

Automated Python + **OpenFOAM 14** multi-region conjugate heat transfer (CHT) Design of Experiments (DOE) pipeline for a **300 W copper micro-channel liquid cold plate** (zero manual GUI clicks).

- **Geometry**: Parametric periodic unit micro-channel CHT slice (`half-fin + fluid channel + half-fin + copper base`, conformal 6-block `blockMesh` hex mesh, zero non-orthogonality, 152,000 cells/case)
- **Operating Point**: `300 W` constant total base heat load, liquid water inlet at `25.0 °C` (`298.15 K`)
- **Design Matrix (9 points, YAML-driven)**: Fin pitch `[1.5, 2.5, 3.5] mm` × total flow rate `[2, 4, 6] L/min`
- **Batch Orchestrator**: Python calling OpenFOAM 14 (`blockMesh`, `checkMesh`, `splitMeshRegions`, `foamDictionary`, `decomposePar`, `mpirun --bind-to none`, `foamMultiRun`, `reconstructPar`)
- **Automated V&V Guardrail Gate** (evaluated before accepting any point):
  - Mass conservation error: `mass_err < 0.5%`
  - Energy balance error: `energy_err < 1.0%`
  - Wall-resolution check: `y+ avg <= 1.0` and `y+ max <= 5.0` (wetted walls, fixed baseline `first_cell_um = 11.0 μm` across all 9 points)

---

## Key Results

### Thermal-Hydraulic Pareto Front (`ΔP` vs. `Tmax`)
![Micro-Channel Cold Plate Pareto Front](results/pareto_front.png)

### Selected Optimal Design — 3D ParaView Temperature Cutaway (`P1p5_Q2`)
![Optimal Cold Plate 3D CHT Cutaway](results/optimal_3d_cutaway.png)

---

## 9-Point DOE & V&V Summary

| Case | Pitch (mm) | Ch. Width (mm) | $N_{\text{ch}}$ | Flow (L/min) | $Re$ | $\Delta P$ (Pa) | $T_{\max}$ (°C) | $R_{\text{th}}$ (K/W) | Mass Err (%) | Energy Err (%) | $y^+_{\text{avg}}$ | $y^+_{\max}$ | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **P1p5_Q2** | 1.5 | 0.9 | 14 | 2.0 | 1,839 | 2,710.2 | 38.04 | 0.0435 | 0.000 | 0.015 | 0.57 | 1.61 | **OPTIMAL\*** |
| P1p5_Q4 | 1.5 | 0.9 | 14 | 4.0 | 3,679 | 7,667.5 | 33.29 | 0.0276 | 0.000 | 0.199 | 0.98 | 2.61 | PARETO |
| P1p5_Q6 | 1.5 | 0.9 | 14 | 6.0 | 5,518 | 14,515.2 | 31.45 | 0.0215 | 0.000 | 0.742 | **1.36** | 3.45 | **REJECTED** (`y+ avg > 1.0`) |
| P2p5_Q2 | 2.5 | 1.9 | 8 | 2.0 | 2,394 | 1,097.4 | 46.95 | 0.0732 | 0.000 | 0.263 | 0.42 | 1.40 | PARETO |
| P2p5_Q4 | 2.5 | 1.9 | 8 | 4.0 | 4,787 | 3,191.4 | 38.41 | 0.0447 | 0.000 | 0.291 | 0.74 | 2.28 | PASS (dominated) |
| P2p5_Q6 | 2.5 | 1.9 | 8 | 6.0 | 7,181 | 6,090.4 | 35.21 | 0.0340 | 0.000 | 0.499 | **1.04** | 3.02 | **REJECTED** (`y+ avg > 1.0`) |
| P3p5_Q2 | 3.5 | 2.9 | 6 | 2.0 | 2,540 | 711.7 | 52.92 | 0.0931 | 0.000 | 0.212 | 0.36 | 1.27 | PARETO |
| P3p5_Q4 | 3.5 | 2.9 | 6 | 4.0 | 5,080 | 2,065.9 | 41.73 | 0.0558 | 0.000 | 0.215 | 0.63 | 2.07 | PARETO |
| P3p5_Q6 | 3.5 | 2.9 | 6 | 6.0 | 7,621 | 3,948.9 | 37.52 | 0.0417 | 0.000 | 0.201 | 0.90 | 2.75 | PARETO |

> **Notes**
> - Active plate footprint: `W = 21 mm` nominal (`N_ch = round(W / P)` → `14, 8, 6` whole channels; exact active width `21.0, 20.0, 21.0 mm`), flow length `L = 60 mm`, copper base thickness `2.0 mm`, channel height `2.0 mm`, fin thickness `0.6 mm`. Total heat load is held constant at `300 W` across all 9 cases.
> - **Selected Optimal (`P1p5_Q2`)** is chosen as the utopia knee point (minimum Euclidean distance in min-max normalized `ΔP`–`Tmax` space) strictly among V&V-accepted Pareto candidates.
> - Full structured data and rejection diagnostics are saved in [`results/doe_results.csv`](results/doe_results.csv) and [`results/vv_report.json`](results/vv_report.json).

---

## Repository Structure

```text
cfd-coldplate-doe-python/
├── config/
│   └── design_matrix.yaml      # Geometry, materials, 9-point matrix, solver & V&V thresholds
├── base_case/                  # OpenFOAM 14 multi-region CHT template (foamMultiRun)
│   ├── 0/{fluid,solid}/
│   ├── constant/{fluid,solid}/
│   └── system/{controlDict,fvSolution,decomposeParDict,fluid/*,solid/*}
├── src/
│   ├── geometry_mesh.py        # Conformal 6-block blockMeshDict generator (brentq grading)
│   ├── runner.py               # Headless batch driver (foamDictionary + mpirun)
│   ├── vv_gate.py              # Automated mass, energy & y+ V&V guardrail checker
│   ├── parse_results.py        # postProcessing CSV parser + Pareto & knee-point selector
│   ├── plot_pareto.py          # 300 DPI Matplotlib Pareto Front plotter
│   └── render_paraview.py      # Headless pvpython 3D CHT cutaway renderer
├── scripts/
│   └── run_doe.py              # CLI orchestrator (--cases, --jobs, --np, --post-only, --dry-run)
├── results/
│   ├── doe_results.csv
│   ├── vv_report.json
│   ├── pareto_front.png
│   └── optimal_3d_cutaway.png
├── requirements.txt
└── README.md
```

---

## Quick Start

Requires **OpenFOAM 14**, **OpenMPI**, **ParaView (`pvpython`)**, and Python 3.10+.

```bash
pip install -r requirements.txt

# Dry-run: generate parametric blockMeshDicts without running OpenFOAM
python3 scripts/run_doe.py --dry-run

# Run full 9-point DOE batch (4 concurrent cases × 5 MPI ranks = 20 threads)
python3 scripts/run_doe.py --jobs 4 --np 5

# Re-run V&V gate, CSV/JSON export, and Pareto plot from existing runs/
python3 scripts/run_doe.py --post-only --skip-paraview

# Render 3D ParaView cutaway for the Selected Optimal design
pvpython --force-offscreen-rendering src/render_paraview.py \
  --case-dir runs/P1p5_Q2 \
  --output results/optimal_3d_cutaway.png \
  --pitch-mm 1.5 --length-mm 60.0
```
