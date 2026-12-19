"""Headless ParaView 3D cutaway renderer for the Selected Optimal cold plate channel.

Executed via `pvpython --force-offscreen-rendering src/render_paraview.py ...`
Builds a 6-channel periodic array from the reconstructed OpenFOAM 14 unit-channel CHT
solution (1:1 true geometric proportions), cuts away the front-left solid fins to expose
the developing thermal boundary layers inside the micro-channels, and exports a crisp
1920x1080 PNG.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _load_region(case_foam: Path, region_path: str, arrays: list[str], name: str):
    import paraview.simple as pvs

    reader = pvs.OpenFOAMReader(registrationName=name, FileName=str(case_foam))
    reader.CaseType = "Reconstructed Case"
    reader.MeshRegions = [region_path]
    reader.CellArrays = arrays
    reader.UpdatePipeline()
    times = list(reader.TimestepValues)
    latest_time = times[-1] if times else 0.0
    reader.UpdatePipeline(latest_time)

    merged = pvs.MergeBlocks(registrationName=f"{name}_merged", Input=reader)
    merged.UpdatePipeline(latest_time)
    return merged, latest_time


def render_with_paraview(
    case_foam: Path,
    output_png: Path,
    pitch_m: float,
    length_m: float,
    title: str,
    subtitle: str,
) -> None:
    import paraview.simple as pvs

    pvs._DisableFirstRenderCameraReset()

    solid_raw, latest_time = _load_region(case_foam, "/solid/internalMesh", ["T"], "solid")
    fluid_raw, _ = _load_region(case_foam, "/fluid/internalMesh", ["T", "U"], "fluid")

    def add_celsius(src, name):
        calc = pvs.Calculator(registrationName=name, Input=src)
        calc.AttributeType = "Cell Data"
        calc.ResultArrayName = "T_C"
        calc.Function = "T - 273.15"
        calc.UpdatePipeline(latest_time)
        return calc

    solid_c = add_celsius(solid_raw, "solid_C")
    fluid_c = add_celsius(fluid_raw, "fluid_C")

    # Array 6 periodic unit channels side-by-side (width = 6 * 1.5 = 9 mm) for a balanced 3D slab
    n_channels_show = 6
    solid_copies = []
    fluid_copies = []
    for i in range(n_channels_show):
        ts = pvs.Transform(registrationName=f"solid_{i}", Input=solid_c)
        ts.Transform.Translate = [0.0, i * pitch_m, 0.0]
        ts.UpdatePipeline(latest_time)
        solid_copies.append(ts)

        tf = pvs.Transform(registrationName=f"fluid_{i}", Input=fluid_c)
        tf.Transform.Translate = [0.0, i * pitch_m, 0.0]
        tf.UpdatePipeline(latest_time)
        fluid_copies.append(tf)

    solid_grp = pvs.AppendDatasets(registrationName="solid_array", Input=solid_copies)
    fluid_grp = pvs.AppendDatasets(registrationName="fluid_array", Input=fluid_copies)
    solid_grp.UpdatePipeline(latest_time)
    fluid_grp.UpdatePipeline(latest_time)

    s_range = solid_grp.GetCellDataInformation().GetArray("T_C").GetRange()
    f_range = fluid_grp.GetCellDataInformation().GetArray("T_C").GetRange()
    t_min = min(s_range[0], f_range[0])
    t_max = max(s_range[1], f_range[1])

    total_w = n_channels_show * pitch_m
    base_h = 0.0020

    # Opaque heated copper base (full slab below z = base_h)
    solid_base = pvs.Clip(registrationName="solid_base", Input=solid_grp)
    solid_base.ClipType = "Plane"
    solid_base.ClipType.Origin = [0.0, 0.0, base_h]
    solid_base.ClipType.Normal = [0.0, 0.0, 1.0]
    solid_base.Invert = 1
    solid_base.UpdatePipeline(latest_time)

    # Upper copper fins (z > base_h), cut away in front of diagonal plane to expose channels
    solid_fins_full = pvs.Clip(registrationName="solid_fins_full", Input=solid_grp)
    solid_fins_full.ClipType = "Plane"
    solid_fins_full.ClipType.Origin = [0.0, 0.0, base_h]
    solid_fins_full.ClipType.Normal = [0.0, 0.0, 1.0]
    solid_fins_full.Invert = 0
    solid_fins_full.UpdatePipeline(latest_time)

    solid_fins_cut = pvs.Clip(registrationName="solid_fins_cut", Input=solid_fins_full)
    solid_fins_cut.ClipType = "Plane"
    solid_fins_cut.ClipType.Origin = [0.42 * length_m, 0.45 * total_w, base_h + 0.001]
    solid_fins_cut.ClipType.Normal = [0.94, 0.34, 0.0]
    solid_fins_cut.Invert = 0
    solid_fins_cut.UpdatePipeline(latest_time)

    # Fluid mid-height thermal slice across the entire 6-channel footprint (crisp opaque)
    fluid_h_slice = pvs.Slice(registrationName="fluid_mid_z", Input=fluid_grp)
    fluid_h_slice.SliceType = "Plane"
    fluid_h_slice.SliceType.Origin = [0.0, 0.0, base_h + 0.0010]
    fluid_h_slice.SliceType.Normal = [0.0, 0.0, 1.0]
    fluid_h_slice.UpdatePipeline(latest_time)

    # Exposed fluid channel volume strictly in the cutaway region (front of fins cut)
    fluid_front = pvs.Clip(registrationName="fluid_front", Input=fluid_grp)
    fluid_front.ClipType = "Plane"
    fluid_front.ClipType.Origin = [0.42 * length_m, 0.45 * total_w, base_h + 0.001]
    fluid_front.ClipType.Normal = [0.94, 0.34, 0.0]
    fluid_front.Invert = 1
    fluid_front.UpdatePipeline(latest_time)

    # Render view: clean dark-slate studio gradient background
    view = pvs.GetActiveViewOrCreate("RenderView")
    view.ViewSize = [1920, 1080]
    view.OrientationAxesVisibility = 1
    view.OrientationAxesLabelColor = [0.85, 0.90, 0.96]
    view.UseColorPaletteForBackground = 0
    view.Background = [0.07, 0.10, 0.15]
    view.Background2 = [0.14, 0.20, 0.28]
    view.BackgroundColorMode = "Gradient"

    lut = pvs.GetColorTransferFunction("T_C")
    lut.ApplyPreset("Turbo", True)
    lut.AutomaticRescaleRangeMode = "Never"
    lut.RescaleTransferFunction(t_min, t_max)

    # Solid copper base (opaque)
    d_base = pvs.Show(solid_base, view)
    d_base.Representation = "Surface"
    pvs.ColorBy(d_base, ("CELLS", "T_C"))
    d_base.LookupTable = lut
    d_base.Opacity = 1.0
    d_base.Specular = 0.18
    d_base.SpecularPower = 18

    # Solid fins (opaque behind cutaway plane)
    d_fins = pvs.Show(solid_fins_cut, view)
    d_fins.Representation = "Surface"
    pvs.ColorBy(d_fins, ("CELLS", "T_C"))
    d_fins.LookupTable = lut
    d_fins.Opacity = 1.0
    d_fins.Specular = 0.18
    d_fins.SpecularPower = 18

    # Horizontal fluid temperature slice (opaque, shows cold inlet core -> heated outlet)
    d_fslice = pvs.Show(fluid_h_slice, view)
    d_fslice.Representation = "Surface"
    pvs.ColorBy(d_fslice, ("CELLS", "T_C"))
    d_fslice.LookupTable = lut
    d_fslice.Opacity = 1.0

    # Front exposed fluid channels (lightly translucent 3D body for depth)
    d_fluid = pvs.Show(fluid_front, view)
    d_fluid.Representation = "Surface"
    pvs.ColorBy(d_fluid, ("CELLS", "T_C"))
    d_fluid.LookupTable = lut
    d_fluid.Opacity = 0.32

    # Crisp dark charcoal outlines via separate ExtractSurface proxies (avoids overwriting Surface rep!)
    for idx, src_edge in enumerate((solid_base, solid_fins_cut)):
        surf = pvs.ExtractSurface(registrationName=f"edge_surf_{idx}", Input=src_edge)
        surf.UpdatePipeline(latest_time)
        d_edge = pvs.Show(surf, view)
        d_edge.Representation = "Feature Edges"
        d_edge.ColorArrayName = [None, ""]
        d_edge.DiffuseColor = [0.06, 0.08, 0.12]
        d_edge.AmbientColor = [0.06, 0.08, 0.12]
        d_edge.LineWidth = 1.5
        d_edge.Opacity = 0.80

    # Lock full global CHT range (inlet water 25 C -> peak copper base ~38 C)
    lut.RescaleTransferFunction(t_min, t_max)

    # Vertical scalar bar cleanly on far right
    bar = pvs.GetScalarBar(lut, view)
    bar.Title = "Temperature (°C)"
    bar.ComponentTitle = ""
    bar.TitleFontSize = 23
    bar.LabelFontSize = 18
    bar.TitleColor = [0.95, 0.97, 1.0]
    bar.LabelColor = [0.87, 0.91, 0.96]
    bar.Orientation = "Vertical"
    bar.WindowLocation = "Any Location"
    bar.Position = [0.90, 0.17]
    bar.ScalarBarLength = 0.62
    bar.ScalarBarThickness = 24
    bar.LabelFormat = "%.1f"
    bar.UseCustomLabels = 0
    bar.AddRangeLabels = 1
    bar.RangeLabelFormat = "%.1f"
    bar.Visibility = 1

    # Crisp title & subtitle (avoid pipe glyph quirks in ParaView bitmap font)
    txt_title = pvs.Text(registrationName="title_text")
    txt_title.Text = title
    dt = pvs.Show(txt_title, view)
    dt.WindowLocation = "Any Location"
    dt.Position = [0.032, 0.915]
    dt.FontSize = 26
    dt.Bold = 1
    dt.Color = [0.97, 0.98, 1.0]

    txt_sub = pvs.Text(registrationName="subtitle_text")
    txt_sub.Text = subtitle
    ds = pvs.Show(txt_sub, view)
    ds.WindowLocation = "Any Location"
    ds.Position = [0.032, 0.868]
    ds.FontSize = 15
    ds.Color = [0.76, 0.84, 0.92]

    txt_note = pvs.Text(registrationName="note_text")
    txt_note.Text = (
        "Inlet (25.0 °C) near-left  -->  Heated Copper Base (300 W constant)  -->  Outlet far-right   -   "
        "6 periodic unit channels shown (1:1 CAD proportions, front solid fins cut away)"
    )
    dn = pvs.Show(txt_note, view)
    dn.WindowLocation = "Any Location"
    dn.Position = [0.032, 0.042]
    dn.FontSize = 14
    dn.Color = [0.76, 0.83, 0.91]

    # Full-plate isometric camera framed cleanly to the left of the colorbar
    cx = 0.50 * length_m + 0.004
    cy = 0.50 * total_w
    cz = 0.0020
    view.CameraFocalPoint = [cx, cy, cz]
    view.CameraPosition = [cx - 0.056, cy - 0.052, cz + 0.036]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.CameraParallelProjection = 0
    view.CameraViewAngle = 30.0
    view.ResetCamera(True)
    # Re-apply elevated isometric perspective with slight pull-back so full inlet & outlet fit cleanly
    view.CameraFocalPoint = [cx, cy, cz]
    view.CameraPosition = [cx - 0.046, cy - 0.046, cz + 0.030]
    view.CameraViewUp = [0.0, 0.0, 1.0]
    view.ResetCamera(True)
    view.GetActiveCamera().Dolly(0.94)

    pvs.Render(view)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    pvs.SaveScreenshot(str(output_png), view, ImageResolution=[1920, 1080])
    print(f"Saved 3D ParaView cutaway: {output_png} (T range: {t_min:.2f} .. {t_max:.2f} C, t={latest_time})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 3D ParaView cutaway for optimal cold plate case")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pitch-mm", type=float, required=True)
    parser.add_argument("--length-mm", type=float, default=60.0)
    parser.add_argument("--title", type=str, default="Optimal Micro-Channel Cold Plate - 3D CHT Temperature Cutaway")
    parser.add_argument("--subtitle", type=str, default="OpenFOAM 14 foamMultiRun  -  Water Inlet 25.0 °C  -  Constant 300 W Copper Base Heat Load")
    args = parser.parse_args()

    case_foam = args.case_dir / "case.foam"
    if not case_foam.exists():
        case_foam.touch()
    render_with_paraview(
        case_foam=case_foam,
        output_png=args.output,
        pitch_m=args.pitch_mm * 1e-3,
        length_m=args.length_mm * 1e-3,
        title=args.title,
        subtitle=args.subtitle,
    )


if __name__ == "__main__":
    main()
