"""The rack of :mod:`..core.rack` and its pinion as solids and STEP files.

The rack's teeth are the basic rack tooth in the normal section moved along the straight tooth
line, so its faces are exact planes and cylinders (the fillets and tip rounds).  A spur rack is
one prism; a helical one is the prism along its teeth, longer and wider than the rack, cut square
by the block of the rack.  A profile crowning makes the flank a parabola, in the solid too.  With flank
line modifications, and on a herringbone rack, the teeth are lofted through transverse sections, as
those of a gear (:mod:`.solid`), and cut by the block.  Lengths in mm; frames as in :mod:`..core.rack`.
"""

from __future__ import annotations

import os
from itertools import pairwise
from typing import List, Optional, Sequence

import numpy as np

from . import require

require()

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Cut  # noqa: E402
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,  # noqa: E402
                                BRepBuilderAPI_MakeWire)
from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox, BRepPrimAPI_MakePrism  # noqa: E402
from OCP.GC import GC_MakeArcOfCircle  # noqa: E402
from OCP.Geom import Geom_BezierCurve  # noqa: E402
from OCP.GeomConvert import GeomConvert  # noqa: E402
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec  # noqa: E402
from OCP.TColgp import TColgp_Array1OfPnt  # noqa: E402
from OCP.TopAbs import TopAbs_SOLID  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Shape  # noqa: E402

from ..core import model3d  # noqa: E402
from ..core.rack import RackPair, groove_depth  # noqa: E402
from ..core.tool_curves import ToolCurve  # noqa: E402
from . import accuracy, solid as gear_solid  # noqa: E402

PART_NAMES = ("Gear 1", "Rack")


def _parabola(poles: Sequence[gp_Pnt]) -> Geom_BezierCurve:
    found = TColgp_Array1OfPnt(1, 3)
    for k, pole in enumerate(poles, 1):
        found.SetValue(k, pole)
    return Geom_BezierCurve(found)


def _prism_of(curves: Sequence[ToolCurve], back: float, along: np.ndarray, across: np.ndarray,
              start: float, length: float) -> TopoDS_Shape:
    """The section (``curves`` closed by the ``back``) swept from ``start`` over ``length`` in the
    direction ``along``; the abscissa of the section runs in the direction ``across``."""

    origin = start * along

    def point(x, y) -> gp_Pnt:
        p = origin + x * across
        return gp_Pnt(float(p[0]), float(y), float(p[2]))

    builder = BRepBuilderAPI_MakeWire()
    # Normal of the section such that the angles of an arc run from ``across`` towards +y.
    normal = np.cross(across, [0.0, 1.0, 0.0])
    for curve in curves:
        if curve.arc is not None:
            cx, cy, radius, a0, a1 = curve.arc
            axes = gp_Ax2(point(cx, cy), gp_Dir(*map(float, normal)), gp_Dir(*map(float, across)))
            made = GC_MakeArcOfCircle(gp_Circ(axes, float(radius)), min(a0, a1), max(a0, a1), True)
            builder.Add(BRepBuilderAPI_MakeEdge(made.Value()).Edge())
        elif curve.poles is not None:
            builder.Add(BRepBuilderAPI_MakeEdge(_parabola([point(*pole) for pole in curve.poles])).Edge())
        else:
            builder.Add(BRepBuilderAPI_MakeEdge(point(*curve.start), point(*curve.end)).Edge())
    left, right = curves[0].start, curves[-1].end
    corners = [right, (right[0], back), (left[0], back), left]
    for a, b in zip(corners[:-1], corners[1:], strict=True):
        builder.Add(BRepBuilderAPI_MakeEdge(point(*a), point(*b)).Edge())
    if not builder.IsDone():
        raise ValueError("The outline of the rack does not join.")
    face = BRepBuilderAPI_MakeFace(builder.Wire(), True).Face()
    return BRepPrimAPI_MakePrism(face, gp_Vec(*map(float, length * along))).Shape()


def _section_edge(curve: ToolCurve, place):
    """A curve of the normal section as an edge in a transverse one: ``place(x, y)`` is affine in x."""

    if curve.arc is not None:
        cx, cy, radius, a0, a1 = curve.arc
        circle = gp_Circ(gp_Ax2(gp_Pnt(cx, cy, 0.0), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), float(radius))
        # As a rational spline an arc takes the stretch of the transverse section exactly.
        made = GeomConvert.CurveToBSplineCurve_s(GC_MakeArcOfCircle(circle, min(a0, a1), max(a0, a1), True).Value())
        for k in range(1, made.NbPoles() + 1):
            pole = made.Pole(k)
            made.SetPole(k, place(pole.X(), pole.Y()))
        if a1 < a0:
            made.Reverse()
    elif curve.role == "flank":  # a parabola at every depth, also where it is straight
        poles = (curve.start, 0.5 * (curve.start + curve.end), curve.end) if curve.poles is None else curve.poles
        made = _parabola([place(*pole) for pole in poles])
    else:
        return BRepBuilderAPI_MakeEdge(place(*curve.start), place(*curve.end)).Edge()
    return BRepBuilderAPI_MakeEdge(made).Edge()


def _lofted(pair: RackPair) -> TopoDS_Shape:
    """Teeth with flank line modifications on a body, longer than the rack at both ends."""

    width, back = pair.face_width, -pair.pitch_line_height - pair.module
    low, high = pair.first_end - pair.module, pair.first_end + pair.length + pair.module
    edges = sorted({0.0, *model3d.modification_breaks(pair.params, "driven"),
                    *model3d.herringbone_breaks(pair.params, "driven"), width})
    shifts = [-pair.side_step(depth) for depth in edges]
    first = int(np.floor((low + min(shifts)) / pair.pitch)) - 1
    last = int(np.ceil((high + max(shifts)) / pair.pitch)) + 1
    stretch = 1.0 / float(np.cos(pair.beta))

    def wire(depth):
        curves = pair.teeth_at(depth, first, last)
        shift = pair.side_step(depth)

        def place(x, y):
            return gp_Pnt(float(x * stretch + shift), float(y), float(-depth))

        builder = BRepBuilderAPI_MakeWire()
        for curve in curves:
            builder.Add(_section_edge(curve, place))
        left, right = curves[0].start, curves[-1].end
        for a, b in pairwise([right, (right[0], back), (left[0], back), left]):
            builder.Add(BRepBuilderAPI_MakeEdge(place(*a), place(*b)).Edge())
        if not builder.IsDone():
            raise ValueError("The outline of the rack does not join.")
        return builder.Wire()

    middle, rounding = 0.5 * width, float(pair.params.herringbone_round) if pair.params.herringbone else 0.0
    faces = [BRepBuilderAPI_MakeFace(wire(depth), True).Face() for depth in (0.0, width)]
    pieces = [np.linspace(start, end, gear_solid.ROUND_SECTIONS if max(abs(start - middle), abs(end - middle))
                          < rounding + 1e-12 else gear_solid.MIN_SECTIONS) for start, end in pairwise(edges)]
    if rounding:     # no seam in the middle plane
        k = next(i for i, piece in enumerate(pieces) if abs(piece[-1] - middle) < 1e-9)
        pieces[k:k + 2] = [np.concatenate([pieces[k], pieces[k + 1][1:]])]
    for piece in pieces:
        faces.append(gear_solid._side_faces([wire(float(depth)) for depth in piece], "the rack"))
    return gear_solid._sewn_solid(faces, "the rack")


def rack_solid(pair: RackPair) -> TopoDS_Shape:
    """The rack in its own frame: datum line on x, teeth to +y, face I at ``z = 0``, the body to -z; the
    middle plane of a herringbone rack at ``z = 0``, as of a herringbone gear.

    Raises:
        ValueError: Without a face width, or when the solid cannot be built.
    """

    width, back = pair.face_width, -pair.pitch_line_height
    if not width > 0:
        raise ValueError("The solid of the rack needs its face width.")
    if not pair.lean and not pair.lead_modified:
        return _prism_of(pair.outline(), back, np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), 0.0, width)
    low, high = pair.first_end, pair.first_end + pair.length
    margin = pair.module
    if pair.params.herringbone:
        return gear_solid._moved(_grooved(pair, _cut(pair, _lofted(pair))), z=0.5 * width)
    if pair.lead_modified:
        return _cut(pair, _lofted(pair))
    lean = np.arctan(pair.lean)                          # signed helix angle about +y
    along = np.array([np.sin(lean), 0.0, np.cos(lean)])
    across = np.array([np.cos(lean), 0.0, -np.sin(lean)])
    corners = np.array([[x, 0.0, z] for x in (low, high) for z in (0.0, -width)])
    s, t = corners @ along, corners @ across
    first = int(np.floor((t.min() - margin) / pair.normal_pitch)) - 1
    last = int(np.ceil((t.max() + margin) / pair.normal_pitch)) + 1
    prism = _prism_of(pair.normal_teeth(first, last), back - margin, along, across, float(s.min() - margin),
                      float(np.ptp(s) + 2 * margin))
    return _cut(pair, prism)


def _grooved(pair: RackPair, rack: TopoDS_Shape) -> TopoDS_Shape:
    """``rack`` with the gap of a herringbone one: a slot across all teeth, flat at its bottom."""

    gap, width = float(pair.params.herringbone_gap), pair.face_width
    if not gap > 0:
        return rack
    bottom = -pair.dedendum - groove_depth(pair)
    if not bottom > -pair.pitch_line_height:
        raise ValueError("The herringbone gap goes through the back of the rack: make the rack higher.")
    slot = BRepPrimAPI_MakeBox(
        gp_Pnt(pair.first_end - pair.module, bottom, -0.5 * (width + gap)),
        gp_Pnt(pair.first_end + pair.length + pair.module, pair.addendum + pair.module, -0.5 * (width - gap))).Shape()
    cut = BRepAlgoAPI_Cut(rack, slot)
    if not cut.IsDone():
        raise ValueError("The gap of the herringbone rack could not be cut.")
    return _single(cut.Shape())


def _cut(pair: RackPair, teeth: TopoDS_Shape) -> TopoDS_Shape:
    """The part of ``teeth`` within the block of the rack."""

    block = BRepPrimAPI_MakeBox(
        gp_Pnt(pair.first_end, -pair.pitch_line_height, -pair.face_width),
        gp_Pnt(pair.first_end + pair.length, pair.addendum + pair.module, 0.0)).Shape()
    common = BRepAlgoAPI_Common(teeth, block)
    if not common.IsDone():
        raise ValueError("The rack could not be cut to its length.")
    return _single(common.Shape())


def _single(shape: TopoDS_Shape) -> TopoDS_Shape:
    """The one solid of ``shape``."""

    explorer, solids = TopExp_Explorer(shape, TopAbs_SOLID), []
    while explorer.More():
        solids.append(TopoDS.Solid_s(explorer.Current()))
        explorer.Next()
    if len(solids) != 1:
        raise ValueError(f"The rack came out as {len(solids)} solids, not one.")
    return solids[0]


def placed_rack(pair: RackPair, rack: TopoDS_Shape) -> TopoDS_Shape:
    """The rack in mesh: below the pinion, its face I at ``z = -axial_offset`` (herringbone: both middle planes at 0)."""

    (x, y), z = pair.mesh_place(), 0.0 if pair.params.herringbone else -float(pair.params.axial_offset)
    return gear_solid._moved(rack, 0.0, z, (x, y))


def placed_pinion(pair: RackPair, pinion: TopoDS_Shape) -> TopoDS_Shape:
    """The pinion in mesh: a tooth space (at face I) pointing down to the rack."""

    return gear_solid._moved(pinion, -0.5 * np.pi, 0.0, (float(pair.params.center_x), float(pair.params.center_y)))


def write_steps(pair: RackPair, output_dir: str, base_name: str, tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[str]:
    """Write ``<base>.step`` (both in mesh), ``<base>_gear1.step`` and ``<base>_rack.step``.

    A ``tolerance`` (mm) makes the pinion lighter, as for a gear pair; the rack is exact in any case.
    """

    result = pair.as_result()
    gear_solid.check_inputs(pair.params, "driver")
    detail = gear_solid.FULL_DETAIL
    if tolerance > 0:
        detail, found = gear_solid.detail_within(pair.params, "driver", pair.pinion, tolerance)
        if accuracies is not None:
            accuracies.append(found)
    pinion = gear_solid.gear_solid(pair.params, "driver", result, detail)
    rack = rack_solid(pair)
    full = not tolerance > 0

    def path(ending):
        return os.path.join(output_dir, base_name + ending)

    return [gear_solid.write_named_step([(PART_NAMES[0], placed_pinion(pair, pinion)),
                                         (PART_NAMES[1], placed_rack(pair, rack))], path(".step"), full),
            gear_solid.write_named_step([(PART_NAMES[0], pinion)], path("_gear1.step"), full),
            gear_solid.write_named_step([(PART_NAMES[1], rack)], path("_rack.step"), full)]
