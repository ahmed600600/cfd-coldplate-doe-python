"""Parametric conformal blockMeshDict generator for a unit micro-channel CHT slice.

Geometry (6 hexahedral blocks, 2 cellZones: 'solid' and 'fluid'):
  Cross-section (y-z plane):
    z2 = t_base + H_ch  +--------+-------------------+--------+
                        | block3 |      block4       | block5 |
                        | solid  |      fluid        | solid  |
    z1 = t_base         +--------+-------------------+--------+
                        | block0 |      block1       | block2 |
                        | solid  |      solid        | solid  |
    z0 = 0              +--------+-------------------+--------+
                       y0=0    y1=tf/2           y2=P-tf/2   y3=P
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

from scipy.optimize import brentq


def compute_double_sided_expansion(span_m: float, n_cells: int, first_cell_m: float) -> float:
    """Return OpenFOAM simpleGrading expansion ratio r = last_cell / first_cell for half-span.

    Uses a geometric progression across n_half = n_cells // 2 cells covering span_m / 2.
    """
    if n_cells % 2 != 0:
        raise ValueError(f"n_cells must be even for symmetric double-sided grading, got {n_cells}")
    n_half = n_cells // 2
    half_span = 0.5 * span_m
    uniform_cell = half_span / n_half
    if first_cell_m >= uniform_cell * (1.0 - 1e-9):
        return 1.0

    def residual(alpha: float) -> float:
        return first_cell_m * (alpha**n_half - 1.0) / (alpha - 1.0) - half_span

    # Upper bound safely exceeds realistic geometric stretching
    alpha = brentq(residual, 1.0 + 1e-9, 10.0)
    return float(alpha ** (n_half - 1))


def _vid(ix: int, iy: int, iz: int) -> int:
    """Map structured grid index (ix in 0..1, iy in 0..3, iz in 0..2) to vertex ID."""
    return ix * 12 + iz * 4 + iy


def generate_block_mesh_dict(
    output_path: Path,
    pitch_mm: float,
    geometry: Dict[str, Any],
    mesh_cfg: Dict[str, Any],
) -> Dict[str, float]:
    """Write a conformal 6-block OpenFOAM 14 system/blockMeshDict and return mesh metrics."""
    length_m = float(geometry["plate_length_mm"]) * 1e-3
    base_m = float(geometry["base_thickness_mm"]) * 1e-3
    ch_h_m = float(geometry["channel_height_mm"]) * 1e-3
    fin_t_m = float(geometry["fin_thickness_mm"]) * 1e-3
    pitch_m = float(pitch_mm) * 1e-3
    ch_w_m = pitch_m - fin_t_m

    if ch_w_m <= 0.0:
        raise ValueError(f"Channel width must be positive: pitch={pitch_mm} mm, fin={geometry['fin_thickness_mm']} mm")

    nx = int(mesh_cfg["nx"])
    x_grad = float(mesh_cfg["x_grading"])
    ny_ch = int(mesh_cfg["ny_channel"])
    nz_ch = int(mesh_cfg["nz_channel"])
    ny_hf = int(mesh_cfg["ny_half_fin"])
    nz_base = int(mesh_cfg["nz_base"])
    first_cell_m = float(mesh_cfg["first_cell_um"]) * 1e-6

    r_y = compute_double_sided_expansion(ch_w_m, ny_ch, first_cell_m)
    r_z = compute_double_sided_expansion(ch_h_m, nz_ch, first_cell_m)

    xs = [0.0, length_m]
    ys = [0.0, 0.5 * fin_t_m, pitch_m - 0.5 * fin_t_m, pitch_m]
    zs = [0.0, base_m, base_m + ch_h_m]

    vertex_lines = []
    for ix, x in enumerate(xs):
        for iz, z in enumerate(zs):
            for iy, y in enumerate(ys):
                vertex_lines.append(f"    ({x:.8g} {y:.8g} {z:.8g}) // {_vid(ix, iy, iz)}")

    def hex_block(iy0: int, iz0: int, zone: str, n_y: int, n_z: int, g_y: str, g_z: str) -> str:
        verts = (
            _vid(0, iy0, iz0),
            _vid(1, iy0, iz0),
            _vid(1, iy0 + 1, iz0),
            _vid(0, iy0 + 1, iz0),
            _vid(0, iy0, iz0 + 1),
            _vid(1, iy0, iz0 + 1),
            _vid(1, iy0 + 1, iz0 + 1),
            _vid(0, iy0 + 1, iz0 + 1),
        )
        vstr = " ".join(str(v) for v in verts)
        return f"    hex ({vstr}) {zone} ({nx} {n_y} {n_z}) simpleGrading ({x_grad:.6g} {g_y} {g_z})"

    g_y_mid = f"((0.5 0.5 {r_y:.6f}) (0.5 0.5 {1.0 / r_y:.6f}))"
    g_z_ch = f"((0.5 0.5 {r_z:.6f}) (0.5 0.5 {1.0 / r_z:.6f}))"

    blocks = [
        # Base layer (solid)
        hex_block(0, 0, "solid", ny_hf, nz_base, "1", "1"),
        hex_block(1, 0, "solid", ny_ch, nz_base, g_y_mid, "1"),
        hex_block(2, 0, "solid", ny_hf, nz_base, "1", "1"),
        # Fin & fluid channel layer
        hex_block(0, 1, "solid", ny_hf, nz_ch, "1", g_z_ch),
        hex_block(1, 1, "fluid", ny_ch, nz_ch, g_y_mid, g_z_ch),
        hex_block(2, 1, "solid", ny_hf, nz_ch, "1", g_z_ch),
    ]

    def face_x0(iy: int, iz: int) -> str:
        return f"            ({_vid(0, iy, iz)} {_vid(0, iy, iz + 1)} {_vid(0, iy + 1, iz + 1)} {_vid(0, iy + 1, iz)})"

    def face_x1(iy: int, iz: int) -> str:
        return f"            ({_vid(1, iy, iz)} {_vid(1, iy + 1, iz)} {_vid(1, iy + 1, iz + 1)} {_vid(1, iy, iz + 1)})"

    def face_y0(iz: int) -> str:
        return f"            ({_vid(0, 0, iz)} {_vid(1, 0, iz)} {_vid(1, 0, iz + 1)} {_vid(0, 0, iz + 1)})"

    def face_y3(iz: int) -> str:
        return f"            ({_vid(0, 3, iz)} {_vid(0, 3, iz + 1)} {_vid(1, 3, iz + 1)} {_vid(1, 3, iz)})"

    def face_z0(iy: int) -> str:
        return f"            ({_vid(0, iy, 0)} {_vid(0, iy + 1, 0)} {_vid(1, iy + 1, 0)} {_vid(1, iy, 0)})"

    def face_z2(iy: int) -> str:
        return f"            ({_vid(0, iy, 2)} {_vid(1, iy, 2)} {_vid(1, iy + 1, 2)} {_vid(0, iy + 1, 2)})"

    solid_adiabatic_faces = [
        # x = 0 solid faces (base + left/right half-fins)
        face_x0(0, 0), face_x0(1, 0), face_x0(2, 0),
        face_x0(0, 1), face_x0(2, 1),
        # x = L solid faces (base + left/right half-fins)
        face_x1(0, 0), face_x1(1, 0), face_x1(2, 0),
        face_x1(0, 1), face_x1(2, 1),
        # Fin tops (insulated cover contact)
        face_z2(0), face_z2(2),
    ]

    content = f"""/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\\\    /   O peration     | Website:  https://openfoam.org
    \\\\  /    A nd           | Version:  14
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    location    "system";
    object      blockMeshDict;
}}
// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //

scale   1;

vertices
(
{chr(10).join(vertex_lines)}
);

blocks
(
{chr(10).join(blocks)}
);

edges
(
);

boundary
(
    inlet
    {{
        type patch;
        faces
        (
{face_x0(1, 1)}
        );
    }}

    outlet
    {{
        type patch;
        faces
        (
{face_x1(1, 1)}
        );
    }}

    topWall
    {{
        type wall;
        faces
        (
{face_z2(1)}
        );
    }}

    heatBase
    {{
        type wall;
        faces
        (
{face_z0(0)}
{face_z0(1)}
{face_z0(2)}
        );
    }}

    solidAdiabatic
    {{
        type wall;
        faces
        (
{chr(10).join(solid_adiabatic_faces)}
        );
    }}

    symLeft
    {{
        type symmetry;
        faces
        (
{face_y0(0)}
{face_y0(1)}
        );
    }}

    symRight
    {{
        type symmetry;
        faces
        (
{face_y3(0)}
{face_y3(1)}
        );
    }}
);

// ************************************************************************* //
"""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(content, encoding="utf-8")

    n_fluid = nx * ny_ch * nz_ch
    n_solid = nx * ((2 * ny_hf + ny_ch) * nz_base + 2 * ny_hf * nz_ch)
    return {
        "n_fluid_cells": n_fluid,
        "n_solid_cells": n_solid,
        "n_total_cells": n_fluid + n_solid,
        "r_y": r_y,
        "r_z": r_z,
    }
