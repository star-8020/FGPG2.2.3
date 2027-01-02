"""Files of the cutting tools of a gear pair (core.tool_shapes, core.skiving).

For each gear the tool that makes the gear as drawn and a power skiving cutter:

* ``<base>_gearN_hob.dxf``: five teeth of the rack or hob in the normal section, datum line and pitch lines;
* ``<base>_gearN_shaper.dxf``: the whole shaper cutter in the transverse section;
* ``<base>_gearN_ball.dxf``: the largest ball end mill in the drawn tooth space;
* ``<base>_gearN_skiving.dxf``: the cutting edge in its rake face, true size, and next to it all the
  cutting edges seen along the axis of the cutter;
* ``<base>_tools.txt``: main dimensions and notes;
* with the optional CAD layer, the solids as STEP files with the same names (:mod:`..cad.tool_solid`).

Lengths in mm.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import ezdxf
import numpy as np
from ezdxf import units
from ezdxf.layouts import Modelspace
from ezdxf.math import Vec3

from .. import cad
from ..core import segmentation, skiving, tool_curves, tool_shapes
from ..core.models import GearPairParameters, GearPairResult, SkivingCutterParameters
from ..core.tool_shapes import ToolShape

# Largest distance (mm) of a written spline from the exact curve.
SPLINE_TOLERANCE = 1e-5
# Layers: the tool (the part that cuts and the rest of it), what it is placed against and its datum lines.
CUTTING_LAYER, BODY_LAYER = ("TOOL_CUTTING", 1), ("TOOL_BODY", 5)
SPACE_LAYER, REFERENCE_LAYER = ("TOOTH_SPACE", 3), ("REFERENCE", 8)
# Roles of the parts of a tool that cut nothing.
BODY_ROLES = ("root", "root_flank")


@dataclass
class ToolFiles:
    """What was written for a gear pair."""

    tools: List[ToolShape] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    paths: List[str] = field(default_factory=list)

    def lines(self) -> List[str]:
        """The main dimensions, notes and reasons, for the report."""

        out = []
        for tool in self.tools:
            label = f"Tool ({tool.gear.label})"
            out += [f"{label}: {line}" for line in tool.lines()]
            out += [f"Note ({tool.gear.label} {tool.name}): {note}" for note in tool.notes]
        out += [f"Note (tools): {note}" for note in self.notes]
        return out + [f"Note (tools): {problem}" for problem in self.problems]

    def sheet(self) -> str:
        """The same as a text file, tool by tool."""

        out = ["Cutting tools of the gears as drawn (lengths in mm)"]
        for tool in self.tools:
            out += ["", f"{tool.gear.label}: {tool.name}"]
            out += [f"  {dimension.line()}" for dimension in tool.dimensions]
            out += [f"  Note: {note}" for note in tool.notes]
        return "\n".join(out + [""] + [f"Note: {note}" for note in self.notes + self.problems]).rstrip() + "\n"

    def to_dict(self) -> Dict[str, object]:
        """For the run record."""

        found: Dict[str, object] = {}
        for tool in self.tools:
            key = "gear1" if tool.gear.label == "Gear 1" else "gear2"
            found.setdefault(key, {})[tool.kind] = tool.to_dict()
        found["notes"] = self.notes + self.problems
        return found


def make_tools(params: GearPairParameters, result: GearPairResult,
               given: Optional[SkivingCutterParameters] = None,
               gears: Sequence[str] = ("driver", "driven")) -> ToolFiles:
    """The tools of both gears (centre distance resolved in ``params``), or of those in ``gears``, without
    writing them."""

    made, problems = tool_shapes.pair_tools(params, result, gears)
    cutters, others = skiving.pair_cutters(params, result, given or SkivingCutterParameters(), gears)
    notes = []
    if params.flank_lines:
        notes.append("the lead modifications come from the motion of the machine and are not in the tools.")
    if params.herringbone:
        notes.append("herringbone: the tools are those of the helix given as the hand of each gear; the other "
                     "half needs the same tools with the other hand.")
    return ToolFiles(sorted(made + cutters, key=lambda tool: tool.gear.label), problems + others, notes)


def export_tools(working_dir: str, params: GearPairParameters, result: GearPairResult, base: str,
                 given: Optional[SkivingCutterParameters] = None, step: bool = False,
                 gears: Sequence[str] = ("driver", "driven")) -> ToolFiles:
    """Write the tools of both gears (or of those in ``gears``) as DXF (and with ``step`` as STEP) files and the sheet of their dimensions.

    Raises:
        ImportError: ``step`` without the CAD layer.
        OSError: A file cannot be written.
    """

    if step:
        cad.require()
    found = make_tools(params, result, given, gears)
    for tool in found.tools:
        number = 1 if tool.gear.label == "Gear 1" else 2
        stem = os.path.join(working_dir, f"{base}_gear{number}_{tool.kind}")
        found.paths.append(write_dxf(tool, stem + ".dxf"))
        if step:
            from ..cad import tool_solid
            try:
                found.paths.append(tool_solid.write_step(tool, stem + ".step"))
            except ValueError as error:
                found.problems.append(f"{tool.gear.label}: {tool.name}: no STEP file was written: {error}")
    path = os.path.join(working_dir, base + "_tools.txt")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(found.sheet())
    found.paths.append(path)
    return found


# --- DXF ---------------------------------------------------------------------------------

def write_dxf(tool: ToolShape, path: str) -> str:
    """Draw one tool (see the module) and return ``path``."""

    doc = ezdxf.new("R2000")
    doc.units = units.MM
    for name, colour in (CUTTING_LAYER, BODY_LAYER, SPACE_LAYER, REFERENCE_LAYER):
        doc.layers.add(name, color=colour)
    msp = doc.modelspace()
    {"hob": _draw_hob, "shaper": _draw_shaper, "ball": _draw_ball, "skiving": _draw_skiving}[tool.kind](msp, tool)
    doc.saveas(path)
    return path


def _add_curves(msp: Modelspace, curves: Sequence[tool_curves.ToolCurve], layer: Optional[str] = None) -> None:
    """The curves on the layer of their role, or on ``layer``."""

    for curve in curves:
        attribs = {"layer": layer or (BODY_LAYER[0] if curve.role in BODY_ROLES else CUTTING_LAYER[0])}
        if curve.arc is not None:
            x, y, radius, start, end = curve.arc
            low, high = sorted((start, end))
            msp.add_arc((x, y), radius, np.rad2deg(low), np.rad2deg(high), dxfattribs=attribs)
        elif curve.kind == "line":
            msp.add_line(tuple(curve.start), tuple(curve.end), dxfattribs=attribs)
        else:
            _add_spline(msp, curve.points, attribs)


def _add_spline(msp: Modelspace, points: np.ndarray, attribs: Dict[str, object]) -> None:
    chosen, (start, end) = segmentation.fit_curve(points, SPLINE_TOLERANCE)
    spline = msp.add_spline(fit_points=[Vec3(x, y, 0) for x, y in chosen], dxfattribs=attribs)
    spline.dxf.set("start_tangent", Vec3(*start, 0))
    spline.dxf.set("end_tangent", Vec3(*end, 0))


def _turned(points: np.ndarray, turn: float, shift=(0.0, 0.0)) -> np.ndarray:
    c, s = np.cos(turn), np.sin(turn)
    return points @ np.array([[c, s], [-s, c]]) + np.asarray(shift, dtype=float)


def _draw_hob(msp: Modelspace, tool: ToolShape) -> None:
    outline = tool.outline()
    _add_curves(msp, outline)
    reference = {"layer": REFERENCE_LAYER[0]}
    low, high = outline[0].start, outline[-1].end
    msp.add_line((low[0], 0.0), (high[0], 0.0), dxfattribs=reference)       # datum line
    depth = min(low[1], high[1])
    for k in range(tool_shapes.RACK_TEETH):                                  # middles of the teeth
        x = (k - tool_shapes.RACK_TEETH // 2) * tool.pitch
        msp.add_line((x, depth), (x, max(c.points[:, 1].max() for c in outline)), dxfattribs=reference)


def _draw_shaper(msp: Modelspace, tool: ToolShape) -> None:
    half = tool.half_tooth
    tooth = [c.mirrored("x") for c in reversed(half)] + list(half)
    fitted = []
    for curve in tooth:     # each tooth has the same points, turned
        fitted.append((curve, segmentation.fit_curve(curve.points, SPLINE_TOLERANCE)
                       if curve.kind == "spline" else None))
    for k in range(tool.teeth):
        turn = 2 * np.pi * k / tool.teeth
        for curve, spline in fitted:
            if spline is None:
                _add_curves(msp, [curve.moved(turn=turn)])
                continue
            layer = BODY_LAYER[0] if curve.role in BODY_ROLES else CUTTING_LAYER[0]
            points, tangents = spline
            entity = msp.add_spline(fit_points=[Vec3(x, y, 0) for x, y in _turned(points, turn)],
                                    dxfattribs={"layer": layer})
            for name, tangent in zip(("start_tangent", "end_tangent"), tangents, strict=True):
                entity.dxf.set(name, Vec3(*_turned(np.asarray(tangent)[None, :], turn)[0], 0))
    _reference_circle(msp, tool.value("reference_diameter_mm"))


def _reference_circle(msp: Modelspace, diameter: float, centre=(0.0, 0.0)) -> None:
    msp.add_circle(centre, 0.5 * float(diameter), dxfattribs={"layer": REFERENCE_LAYER[0]})
    msp.add_point(centre, dxfattribs={"layer": REFERENCE_LAYER[0]})


def _draw_ball(msp: Modelspace, tool: ToolShape) -> None:
    """The ball at the place of the root where its radius of curvature is the smallest."""

    space = tool.gear
    for _, curve in tool_shapes.space_curves(space, 400):     # each on its own: a relief starts with a corner
        if len(curve) > 3 and np.hypot(*(curve[-1] - curve[0])) > 1e-6:
            for sign in (1.0, -1.0):
                _add_spline(msp, curve * np.array([1.0, sign]), {"layer": SPACE_LAYER[0]})
    points, normals = tool_shapes.root_curve(space)
    at = int(np.argmax(np.cumsum(tool_shapes._on_fillet(space, points)) > 0.5 * np.sum(
        tool_shapes._on_fillet(space, points))))
    radius = float(tool.value("largest_radius_mm"))
    for sign in (1.0, -1.0):
        centre = (points[at] + radius * normals[at]) * np.array([1.0, sign])
        msp.add_circle(tuple(centre), radius, dxfattribs={"layer": CUTTING_LAYER[0]})
        msp.add_point(tuple(centre), dxfattribs={"layer": REFERENCE_LAYER[0]})


def skiving_end_view(tool: ToolShape) -> List[Tuple[str, np.ndarray]]:
    """The cutting edge of one tooth seen along the cutter's axis, turned onto +x."""

    turn = 0.0 if tool.cutter.space.internal else np.pi
    return [(part.role, _turned(part.points[:, :2], turn)) for part in tool.cutter.edges[0]]


def _draw_skiving(msp: Modelspace, tool: ToolShape) -> None:
    flat = skiving.flat_edge(tool.cutter)
    for _, points in flat:
        _add_spline(msp, points, {"layer": CUTTING_LAYER[0]})
    every = np.vstack([points for _, points in flat])
    reference = {"layer": REFERENCE_LAYER[0]}
    wide = 1.2 * float(np.abs(every[:, 0]).max())
    msp.add_line((-wide, 0.0), (wide, 0.0), dxfattribs=reference)            # on the reference cylinder
    msp.add_line((0.0, every[:, 1].min()), (0.0, every[:, 1].max()), dxfattribs=reference)
    # To the right: all teeth, seen along the axis.
    edge = skiving_end_view(tool)
    reach = float(max(np.hypot(*points.T).max() for _, points in edge))
    centre = (wide + 1.2 * reach, 0.0)
    fitted = [segmentation.fit_curve(points, SPLINE_TOLERANCE) for _, points in edge]
    for k in range(tool.teeth):
        turn = 2 * np.pi * k / tool.teeth
        for points, tangents in fitted:
            entity = msp.add_spline(fit_points=[Vec3(x, y, 0) for x, y in _turned(points, turn, centre)],
                                    dxfattribs={"layer": CUTTING_LAYER[0]})
            for name, tangent in zip(("start_tangent", "end_tangent"), tangents, strict=True):
                entity.dxf.set(name, Vec3(*_turned(np.asarray(tangent)[None, :], turn)[0], 0))
    _reference_circle(msp, tool.value("reference_diameter_mm"), centre)
