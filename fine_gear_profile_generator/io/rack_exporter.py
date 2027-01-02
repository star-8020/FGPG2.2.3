"""Files of a rack and its pinion (:mod:`..core.rack`).

* ``<base>.dxf``: both in mesh, the transverse section in the plane of the pinion's face I: layers
  ``GEAR_1`` (blue, as for a gear pair) and ``RACK`` (red);
* ``<base>_rack.dxf``: the rack alone, its datum line on the x axis; for a helical rack also some
  teeth in the normal section below it (layer ``RACK_NORMAL``), the profile a form cutter has;
* ``<base>.png``: preview; ``<base>.txt``: the report; ``<base>.json``: inputs, files and values;
* with the optional CAD layer ``<base>.step`` (both in mesh), ``<base>_gear1.step`` and
  ``<base>_rack.step`` (each in its own frame, face I at z = 0).

On request a layer ``REFERENCE`` has the pinion's reference circle, which rolls on the pitch line of
the rack, its datum line and the line of centres.  Lines and arcs are exact; an arc of the normal
section is an exact ellipse in the transverse section of a helical rack, and a flank with profile
crowning an exact parabola (SPLINE of degree 2).  Lengths in mm.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import ezdxf
import numpy as np
from ezdxf import units
from ezdxf.layouts import Modelspace
from matplotlib.figure import Figure

from ..core import rack as racks, transformations
from ..core.models import InfoNote, SkivingCutterParameters
from ..core.rack import RackPair
from ..core.tool_curves import ToolCurve
from . import step_exporter, tool_exporter
from .dxf_exporter import GEAR_LAYERS, REFERENCE_LAYER, _render_tooth_profile
from .image_exporter import _structured_profile_to_polyline

PINION_LAYER, RACK_LAYER, NORMAL_LAYER = GEAR_LAYERS[0], ("RACK", 1), ("RACK_NORMAL", 4)
# Teeth of the normal section drawn below a helical rack, and its distance (x m_n) from the back.
NORMAL_TEETH, NORMAL_GAP = 3, 4.0


def _document(layers: Sequence[Tuple[str, int]]):
    doc = ezdxf.new("R2000")
    doc.units = units.MM
    for name, colour in layers:
        doc.layers.add(name, color=colour)
    return doc


def _add_outline(msp: Modelspace, curves: Sequence[ToolCurve], stretch: float, layer: str,
                 body: Optional[np.ndarray] = None, shift=(0.0, 0.0)) -> None:
    """Draw a chain of the rack's teeth, ``stretch`` times as long along x, and its ``body``."""

    attribs = {"layer": layer}
    dx, dy = shift

    def place(p):
        return float(p[0] * stretch + dx), float(p[1] + dy)

    for curve in curves:
        if curve.poles is not None:  # a parabola: a spline of degree 2 is exact
            spline = msp.add_open_spline([place(pole) for pole in curve.poles], degree=2, dxfattribs=attribs)
            spline.control_point_tolerance = 1e-10
            continue
        if curve.arc is None:
            msp.add_line(place(curve.start), place(curve.end), dxfattribs=attribs)
            continue
        cx, cy, radius, a0, a1 = curve.arc
        low, high = sorted((a0, a1))
        if stretch == 1.0:
            msp.add_arc(place((cx, cy)), radius, float(np.rad2deg(low)), float(np.rad2deg(high)), dxfattribs=attribs)
        else:
            msp.add_ellipse(place((cx, cy)), major_axis=(radius * stretch, 0.0, 0.0), ratio=1.0 / stretch,
                            start_param=float(low), end_param=float(high), dxfattribs=attribs)
    if body is not None:
        right, left = place(curves[-1].end), place(curves[0].start)
        corners = [right, (right[0], float(body[0, 1] + dy)), (left[0], float(body[1, 1] + dy)), left]
        for a, b in zip(corners[:-1], corners[1:], strict=True):
            msp.add_line(a, b, dxfattribs=attribs)


def _stretch(pair: RackPair) -> float:
    return 1.0 / float(np.cos(pair.beta)) if pair.params.helix_angle_deg else 1.0


def export_mesh_dxf(pair: RackPair, path: str, include_reference: bool = False) -> str:
    """Pinion and rack in mesh."""

    p = pair.params
    doc = _document((PINION_LAYER, RACK_LAYER) + ((REFERENCE_LAYER,) if include_reference else ()))
    msp = doc.modelspace()
    for i in range(pair.pinion.teeth):
        _render_tooth_profile(msp, pair.pinion.profile, PINION_LAYER[0], pair.pinion.pitch_angle * i - 0.5 * np.pi,
                              p.center_x, p.center_y)
    _add_outline(msp, pair.outline(float(p.axial_offset)), _stretch(pair), RACK_LAYER[0], pair.body(),
                 pair.mesh_place())
    if include_reference:
        attribs = {"layer": REFERENCE_LAYER[0]}
        x0, y0 = pair.mesh_place()
        left, right = x0 + pair.first_end, x0 + pair.first_end + pair.length
        centre = (float(p.center_x), float(p.center_y))
        msp.add_circle(centre, pair.reference_radius, dxfattribs=attribs)
        msp.add_point(centre, dxfattribs=attribs)
        msp.add_line(centre, (centre[0], y0 - pair.pitch_line_height), dxfattribs=attribs)
        for height in ((0.0, pair.shift) if pair.shift else (0.0,)):     # datum line, pitch line of the mesh
            msp.add_line((left, y0 + height), (right, y0 + height), dxfattribs=attribs)
    doc.saveas(path)
    return path


def export_rack_dxf(pair: RackPair, path: str, include_reference: bool = False) -> str:
    """The rack alone: the section at its face I, and for a helical rack teeth in the normal section."""

    helical = bool(pair.params.helix_angle_deg)
    doc = _document((RACK_LAYER,) + ((NORMAL_LAYER,) if helical else ())
                    + ((REFERENCE_LAYER,) if include_reference else ()))
    msp = doc.modelspace()
    _add_outline(msp, pair.outline(), _stretch(pair), RACK_LAYER[0], pair.body())
    lines = [(pair.first_end, pair.first_end + pair.length, 0.0)]
    if helical:
        down = -(pair.pitch_line_height + NORMAL_GAP * pair.module + pair.addendum)
        teeth = pair.normal_teeth(-(NORMAL_TEETH // 2), NORMAL_TEETH // 2)
        back = -pair.pitch_line_height
        body = np.array([[teeth[-1].end[0], back], [teeth[0].start[0], back]])
        _add_outline(msp, teeth, 1.0, NORMAL_LAYER[0], body, (0.0, down))
        lines.append((body[1, 0], body[0, 0], down))
    if include_reference:
        for left, right, y in lines:
            msp.add_line((left, y), (right, y), dxfattribs={"layer": REFERENCE_LAYER[0]})
    doc.saveas(path)
    return path


def rack_polyline(pair: RackPair, z: float = 0.0, count: int = 16) -> np.ndarray:
    """The closed outline of the rack at the height ``z`` of its frame, as points."""

    points = np.vstack([pair.transverse(curve, count) for curve in pair.outline(z)])
    return np.vstack([points, pair.body(), points[:1]])


def export_image(pair: RackPair, path: str) -> str:
    """Preview of the mesh."""

    fig = Figure(figsize=(10, 6))  # standalone: no GUI backend or display needed
    ax = fig.add_subplot(111)
    ax.set_aspect("equal")
    ax.set_title("Fine Gear Profile Generator - Rack and Pinion Preview")
    ax.grid(True)
    p = pair.params
    x_tooth, y_tooth = _structured_profile_to_polyline(pair.pinion.profile)
    for i in range(pair.pinion.teeth):
        x, y = transformations.rotate(x_tooth, y_tooth, pair.pinion.pitch_angle * i - 0.5 * np.pi)
        ax.plot(x + p.center_x, y + p.center_y, "-", linewidth=1.2, color="blue")
    points = rack_polyline(pair, float(p.axial_offset)) + np.asarray(pair.mesh_place())
    ax.plot(points[:, 0], points[:, 1], "-", linewidth=1.2, color="red")
    xs = np.concatenate([line.get_xdata() for line in ax.get_lines()])
    ys = np.concatenate([line.get_ydata() for line in ax.get_lines()])
    margin = 0.05 * max(np.ptp(xs), np.ptp(ys))
    ax.set_xlim(xs.min() - margin, xs.max() + margin)
    ax.set_ylim(ys.min() - margin, ys.max() + margin)
    width = 10.0
    height = width * (np.ptp(ys) + 2 * margin) / (np.ptp(xs) + 2 * margin) + 0.6
    fig.set_size_inches(width, float(np.clip(height, 3.0, 20.0)))
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def write_rack_pair(pair: RackPair, working_dir: str, base: str, inputs: Dict[str, object], step: bool = False,
                    dxf_reference: bool = False, step_tolerance: float = 0.0,
                    pin_diameter: Optional[float] = None,
                    tools: Optional[SkivingCutterParameters] = None) -> Tuple[str, Dict[str, object]]:
    """Write every file of a run; returns the report and the paths by kind.

    ``tools``: also write the cutting tools of the pinion, with this skiving cutter.

    ``inputs`` go into the ``.json`` record, which both the GUI and ``--params`` can load again.

    Raises:
        ImportError: ``step`` without the CAD layer.
        ValueError: A solid cannot be built (for example without a face width).
        OSError: A file cannot be written.
    """

    step_exporter.check_tolerance(step_tolerance)
    os.makedirs(working_dir, exist_ok=True)
    found = racks.pinion_inspection(pair, pin_diameter)
    lines = racks.report_lines(pair) + found.summary_lines("Pinion")
    lines += [f"{'Note' if isinstance(note, InfoNote) else 'Warning'} (pinion inspection): {note}"
              for note in found.notes]

    def path(ending):
        return os.path.join(working_dir, base + ending)

    paths: Dict[str, object] = {"dxf": export_mesh_dxf(pair, path(".dxf"), dxf_reference),
                                "rack_dxf": export_rack_dxf(pair, path("_rack.dxf"), dxf_reference),
                                "png": export_image(pair, path(".png"))}
    if step:
        from .. import cad

        cad.require()
        from ..cad import rack_solid

        accuracies: List[object] = []
        paths["step"] = rack_solid.write_steps(pair, working_dir, base, step_tolerance, accuracies)
        lines += [f"STEP accuracy   : {one.line()}" for one in accuracies]
    tool_files = None
    if tools is not None:
        tool_files = tool_exporter.export_tools(working_dir, pair.params, pair.as_result(), base, tools, step,
                                                gears=("driver",))
        paths["tools"] = tool_files.paths
        lines += tool_files.lines()
    report = "\n".join(lines)
    with open(path(".txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
    paths["txt"] = path(".txt")
    record = {"inputs": inputs,
              "files": {kind: (os.path.basename(one) if isinstance(one, str) else [os.path.basename(p) for p in one])
                        for kind, one in paths.items()},
              "rack": pair.mesh_data(), "pinion_inspection": found.to_dict(),
              "warnings": pair.warnings, "notes": pair.notes}
    if pair.pinion.fillet_info is not None:
        record["pinion_fillet"] = pair.pinion.fillet_info.to_dict()
    if pair.root_fit is not None:
        record["rack_root"] = pair.root_fit.to_dict()
    if tool_files is not None:
        record["tools"] = tool_files.to_dict()
    with open(path(".json"), "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    paths["json"] = path(".json")
    return report, paths

