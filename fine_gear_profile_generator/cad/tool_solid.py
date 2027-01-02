"""Cutting tools (core.tool_shapes, core.skiving) as solids and STEP files.

* Rack or hob: the teeth of the basic rack (normal section) as a straight prism with a back.
* Shaper cutter: the transverse section turned along the helix, without clearance angles: the
  cutting edges moved along the cutter's teeth (the generating gear).
* Ball end mill: the ball with a shank of the same diameter.
* Skiving cutter: each tooth with its own plane rake face and relief surfaces through the cutting
  edges of the new and the reground cutter, on a round body.

Lengths in mm.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from . import require

require()

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Fuse  # noqa: E402
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,  # noqa: E402
                                BRepBuilderAPI_MakeWire, BRepBuilderAPI_Transform)
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import (BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakePrism,  # noqa: E402
                             BRepPrimAPI_MakeRevol)
from OCP.GeomAPI import GeomAPI_Interpolate  # noqa: E402
from OCP.GC import GC_MakeArcOfCircle  # noqa: E402
from OCP.gp import gp_Ax1, gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
from OCP.TColgp import TColgp_HArray1OfPnt  # noqa: E402
from OCP.TopAbs import TopAbs_SOLID  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS_Edge, TopoDS_Shape, TopoDS_Wire  # noqa: E402
from OCP.TopTools import TopTools_ListOfShape  # noqa: E402

from ..core import skiving, tool_curves, tool_shapes  # noqa: E402
from ..core.tool_shapes import ToolShape  # noqa: E402
from . import solid as gear_solid  # noqa: E402

# Points of each smooth curve of a tool's solid, and how far (mm) the curve may be from the exact one.
COUNTS = (21, 41, 61, 121)
CURVE_TOLERANCE = 2e-5
# Turn (rad) of a helical cutter between two sections of its teeth.
SECTION_TURN = 0.04
# Height (x m_n) of the back of the rack tool, and length (x R) of the shank of the ball end mill.
RACK_BACK, SHANK = 2.0, 4.0
# Clearance (x m_n) between the gear's tip and the body of the skiving cutter.
BODY_CLEARANCE = tool_shapes.ROOT_CLEARANCE


def _point(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]) if len(p) > 2 else 0.0)


def _line(a, b) -> TopoDS_Edge:
    return BRepBuilderAPI_MakeEdge(_point(a), _point(b)).Edge()


def _spline(points: np.ndarray) -> TopoDS_Edge:
    array = TColgp_HArray1OfPnt(1, len(points))
    for i, p in enumerate(points, 1):
        array.SetValue(i, _point(p))
    found = GeomAPI_Interpolate(array, False, 1e-9)
    found.Perform()
    if not found.IsDone():
        raise ValueError("a curve of the tool could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(found.Curve()).Edge()


def _thinned(points: np.ndarray, count: int) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    sound = np.concatenate([[True], np.diff(s) > 1e-9])
    out = tool_curves.CubicSpline(s[sound], points[sound])(np.linspace(0.0, s[-1], count))
    out[[0, -1]] = points[[0, -1]]
    return out


def _count_for(curves: Sequence[np.ndarray]) -> int:
    """The fewest points that keep every one of ``curves`` within :data:`CURVE_TOLERANCE`."""

    for count in COUNTS[:-1]:
        worst = 0.0
        for points in curves:
            few = _thinned(points, count)
            s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(few, axis=0), axis=1))])
            fine = _thinned(points, 2 * count - 1)[1::2]
            worst = max(worst, float(np.abs(tool_curves.CubicSpline(s, few)(0.5 * (s[1:] + s[:-1])) - fine).max()))
        if worst <= CURVE_TOLERANCE:
            return count
    return COUNTS[-1]


def _wire(edges: Sequence[TopoDS_Edge]) -> TopoDS_Wire:
    builder = BRepBuilderAPI_MakeWire()
    for edge in edges:
        builder.Add(edge)
        if not builder.IsDone():
            raise ValueError("the outline of the tool does not join.")
    return builder.Wire()


def _edge(curve: tool_curves.ToolCurve, place) -> TopoDS_Edge:
    """A curve of the outline; ``place`` is the height of the section."""

    if curve.arc is not None:
        x, y, radius, start, end = curve.arc
        circle = gp_Circ(gp_Ax2(gp_Pnt(x, y, place), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), radius)
        found = GC_MakeArcOfCircle(circle, min(start, end), max(start, end), True)
        return BRepBuilderAPI_MakeEdge(found.Value()).Edge()
    lifted = np.column_stack([curve.points, np.full(len(curve.points), place)])
    if curve.kind == "line":
        return _line(*lifted)
    return _spline(_thinned(lifted, _count_for([lifted])))


def _prism(wire: TopoDS_Wire, length: float) -> TopoDS_Shape:
    face = BRepBuilderAPI_MakeFace(wire, True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(0, 0, float(length))).Shape()


def _rack(tool: ToolShape) -> TopoDS_Shape:
    outline = tool.outline()
    low, high = outline[0].start, outline[-1].end
    back = min(low[1], high[1]) - RACK_BACK * float(tool.value("module_mm"))
    corners = [(high[0], high[1], 0.0), (high[0], back, 0.0), (low[0], back, 0.0), (low[0], low[1], 0.0)]
    edges = [_edge(curve, 0.0) for curve in outline]
    edges += [_line(a, b) for a, b in zip(corners[:-1], corners[1:], strict=True)]
    return _prism(_wire(edges), tool.length)


def _shaper(tool: ToolShape) -> TopoDS_Shape:
    outline = tool.outline()
    twist = tool.screw * tool.length
    if twist == 0:
        return _prism(_wire([_edge(curve, 0.0) for curve in outline]), tool.length)
    sections = max(4, int(np.ceil(abs(twist) / SECTION_TURN)) + 1)
    # The same points on every section: each is the first one, turned and lifted.
    first = _wire([_edge(curve, 0.0) for curve in outline])
    wires = [gear_solid._moved(first, twist * w, tool.length * w) for w in np.linspace(0.0, 1.0, sections)]
    sides = gear_solid._side_faces(wires, tool.name)
    caps = [BRepBuilderAPI_MakeFace(gear_solid.TopoDS.Wire_s(wire), True).Face() for wire in (wires[0], wires[-1])]
    return gear_solid._sewn_solid([sides, *caps], tool.name)


def _ball(tool: ToolShape) -> TopoDS_Shape:
    """The ball's centre is the origin; the shank points to +z."""

    r = float(tool.value("largest_radius_mm"))
    quarter = gp_Circ(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, -1, 0), gp_Dir(1, 0, 0)), r)
    arc = GC_MakeArcOfCircle(quarter, gp_Pnt(0, 0, -r), gp_Pnt(r, 0, 0), True)
    edges = [BRepBuilderAPI_MakeEdge(arc.Value()).Edge(), _line((r, 0, 0), (r, 0, SHANK * r)),
             _line((r, 0, SHANK * r), (0, 0, SHANK * r)), _line((0, 0, SHANK * r), (0, 0, -r))]
    face = BRepBuilderAPI_MakeFace(_wire(edges), True).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1))).Shape()


def _skiving(tool: ToolShape) -> TopoDS_Shape:
    """Axis z, rake faces towards +z, the middle of the first tooth's rake face at z = 0."""

    cutter = tool.cutter
    space = cutter.space
    m = space.normal_module
    # The body stays clear of the gear's tip also when the cutter is ground off.
    centres = [cutter.centre_at(float(depth)) for depth in cutter.depths]
    room = (space.tip_radius - max(centres)) if space.internal else min(centres) - space.tip_radius
    body = room - BODY_CLEARANCE * m
    ends = min(float(np.hypot(*part.points[k, :2])) for edge in cutter.edges for part in (edge[0], edge[-1])
               for k in (0, -1))
    body = min(body, ends - 0.05 * m)
    if body <= 0.5 * m:
        raise ValueError(f"{space.label}: no body is left below the teeth of the skiving cutter.")
    sections, feet = [], []
    depths, cutting = skiving.relief_sections(cutter)
    counts = [_count_for([edge[k].points for edge in cutting]) if len(cutting[0][k].points) > 3 else 2
              for k in range(len(cutting[0]))]
    # Where the plane of the rake face cuts the axis.
    axis_point = np.array([0.0, 0.0, -cutter.reference_radius * np.tan(np.deg2rad(cutter.given.rake_angle_deg))
                           / np.cos(cutter.helix_angle)])
    for depth, edge in zip(depths, cutting, strict=True):
        curves = [_thinned(part.points, count) for part, count in zip(edge, counts, strict=True)]
        first, last = curves[0][0], curves[-1][-1]
        # Down to inside the body, in the plane of the rake face towards the cutter's axis.
        foot = [axis_point + (0.9 * body / np.hypot(*p[:2])) * (p - axis_point) for p in (first, last)]
        rim = [axis_point + (body / np.hypot(*p[:2])) * (p - axis_point) for p in (first, last)]
        placed = [cutter.in_body(np.vstack([c]), float(depth)) for c in curves]
        low, high = cutter.in_body(np.vstack(foot), float(depth))
        feet.append(cutter.in_body(np.vstack(rim), float(depth))[:, 2])
        edges = [_spline(c) for c in placed]
        edges += [_line(placed[-1][-1], high), _line(high, low), _line(low, placed[0][0])]
        sections.append(_wire(edges))
    loft = BRepOffsetAPI_ThruSections(True, False)
    loft.CheckCompatibility(False)
    loft.SetMaxDegree(3)    # the kernel's default of 8 swings between the first two and the last two sections
    for wire in sections:
        loft.AddWire(wire)
    loft.Build()
    if not loft.IsDone():
        raise ValueError(f"{space.label}: the teeth of the skiving cutter could not be lofted.")
    top, bottom = float(min(feet[0])), float(max(feet[-1]))
    thick = top - bottom
    wide = 1.5 * float(tool.value("outside_diameter_mm"))
    room_above = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, bottom), gp_Dir(0, 0, 1)), wide, wide).Shape()
    tooth = BRepAlgoAPI_Common(loft.Shape(), room_above).Shape()
    if not TopExp_Explorer(tooth, TopAbs_SOLID).More() or not BRepCheck_Analyzer(loft.Shape()).IsValid():
        raise ValueError(f"{space.label}: the teeth of the skiving cutter are no sound solid.")
    hub = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0, 0, bottom), gp_Dir(0, 0, 1)), body, thick).Shape()
    arguments, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    arguments.Append(hub)
    for k in range(cutter.teeth):
        turn = gp_Trsf()
        turn.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * np.pi * k / cutter.teeth)
        tools.Append(BRepBuilderAPI_Transform(tooth, turn, True).Shape())
    fuse = BRepAlgoAPI_Fuse()
    fuse.SetArguments(arguments)
    fuse.SetTools(tools)
    fuse.SetRunParallel(True)
    fuse.Build()
    if not fuse.IsDone():
        raise ValueError(f"{space.label}: the teeth and the body of the skiving cutter could not be joined.")
    return fuse.Shape()


def tool_solid(tool: ToolShape) -> TopoDS_Shape:
    """The solid of one tool.

    Raises:
        ValueError: With the reason, when it cannot be built.
    """

    return {"hob": _rack, "shaper": _shaper, "ball": _ball, "skiving": _skiving}[tool.kind](tool)


def write_step(tool: ToolShape, path: str) -> str:
    """Write one tool as a STEP file (mm) and return ``path``."""

    names: List[str] = [f"{tool.gear.label} {tool.name}"]
    return gear_solid.write_named_step([(names[0], tool_solid(tool))], path)
