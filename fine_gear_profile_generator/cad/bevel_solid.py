"""Solids and STEP files of straight bevel gears (issue #45).

Every tooth surface of a generated straight bevel gear is a cone through the
apex (:mod:`core.bevel`), so any plane square to the gear axis cuts the teeth in
a curve that is the central projection of the unit-sphere outline, and a plane
farther out cuts them in the same curve scaled about the apex.  The teeth are
built as one ruled loft between the full gear outline in two such planes, one
before the toe and one beyond the heel; the ruling lines run through the apex,
so the lofted faces are the exact cones (to the interpolation of the outline,
about 0.001 um).  This toothed cone is then cut to the blank: a solid of
revolution bounded by

* the front cone at the toe and the back cone at the heel, square to the pitch
  cone at the inner and outer cone distance, from beyond the tip to half the
  dedendum angle below the root cone,
* a front face and a back face square to the axis from there inwards (FGPG's
  blank; the drawing of a real gear sets its hub, mounting distance and faces),
* the bore (if any),
* a cone outside the tip cone (the teeth's own top lands bound the gear there).

Frames (lengths in mm): a gear's own frame is :mod:`core.bevel`'s gear frame,
apex at the origin, axis +z, the gear in ``z > 0``; tooth 0 on azimuth 0.  The
mesh is :func:`core.bevel.gear_to_mesh` at roll 0: the common pitch plane is
``z = 0`` with the pitch line along +x, gear 1 below it, gear 2 above.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import require

require()

from OCP.BRepAdaptor import BRepAdaptor_Curve  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common  # noqa: E402
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,  # noqa: E402
                                BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeWire,
                                BRepBuilderAPI_Transform)
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol  # noqa: E402
from OCP.GC import GC_MakeArcOfCircle  # noqa: E402
from OCP.GeomAPI import GeomAPI_Interpolate  # noqa: E402
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf  # noqa: E402
from OCP.TColgp import TColgp_HArray1OfPnt  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Wire  # noqa: E402

from ..core import bevel  # noqa: E402
from ..core.bevel_blank import GEARS, BevelBlank, BevelGearPair  # noqa: E402
from . import accuracy  # noqa: E402
from .solid import write_named_step  # noqa: E402

# Points per root fillet and flank; the interpolated curves are within about
# 1e-9 of the outline's size (a few nm on a 100 mm gear).
FILLET_POINTS = 80
FLANK_POINTS = 120
# Lighter models for a STEP tolerance, as parts of these counts, coarsest first.
LIGHTER = (0.08, 0.12, 0.18, 0.27, 0.4, 0.6, 1.0)
# How far beyond the tip cone the blank's outer cone lies (rad).
OUTER_MARGIN = math.radians(3.0)
# A tip cone that does not run through the apex is cut by the blank's outer cone: the teeth
# are lofted this many addendum angles higher (less where they would become pointed).
TIP_MARGINS = (0.05, 0.01, 0.002)
# The front and back cones end this many dedendum angles below the root cone, where
# the front and back faces (square to the axis) begin (FGPG's blank).
BELOW_ROOT = 0.5
# The planes of the loft lie this much (relative) before and beyond the blank.
PLANE_MARGIN = 0.03
INTERPOLATION_TOLERANCE = 1e-9

PART_NAMES = {1: "Gear 1", 2: "Gear 2"}


def _pnt(p) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(p[2]))


def _spline_edge(points: np.ndarray):
    array = TColgp_HArray1OfPnt(1, len(points))
    for i, p in enumerate(points, 1):
        array.SetValue(i, _pnt(p))
    interp = GeomAPI_Interpolate(array, False, INTERPOLATION_TOLERANCE)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError("A bevel tooth curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def _arc_edge(points: np.ndarray):
    a, b, c = points[0], points[len(points) // 2], points[-1]
    return BRepBuilderAPI_MakeEdge(GC_MakeArcOfCircle(_pnt(a), _pnt(b), _pnt(c)).Value()).Edge()


def _planar_curves(section: bevel.BevelToothSection, height: float, counts: Tuple[int, int]) -> List[np.ndarray]:
    """The fillets and flanks of one tooth in the plane ``z = height``, with ``counts`` points each."""

    return [pts * (height / pts[:, 2:3]) for role, _, pts in
            section.outline(land_count=3, fillet_count=counts[0], flank_count=counts[1])
            if role not in ("bottom_land", "top_land")]


def outline_deviation(section: bevel.BevelToothSection, height: float, counts: Tuple[int, int],
                      exact_curves: Optional[List[np.ndarray]] = None) -> float:
    """Largest distance (mm) in the plane ``z = height`` between the fillets and flanks of one
    tooth drawn with ``counts`` points and the exact ones."""

    if exact_curves is None:
        exact_curves = _planar_curves(section, height, (accuracy.EXACT_POINTS,) * 2)
    worst = 0.0
    for drawn, exact in zip(_planar_curves(section, height, counts), exact_curves, strict=True):
        curve = BRepAdaptor_Curve(_spline_edge(drawn))
        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), 8 * len(drawn))
        points = np.array([(q.X(), q.Y(), q.Z()) for q in (curve.Value(float(u)) for u in params)])
        worst = max(worst, float(accuracy.polyline_distance(points, exact).max()))
    return worst


def counts_within(section: bevel.BevelToothSection, height: float, tolerance: float
                  ) -> Tuple[Tuple[int, int], accuracy.StepAccuracy]:
    """The fewest points per fillet and flank that stay within ``tolerance`` (mm) of the exact
    curves in the plane ``z = height`` (the heel, where the teeth are largest)."""

    ladder = [(round(part * FILLET_POINTS), round(part * FLANK_POINTS)) for part in LIGHTER]
    exact = _planar_curves(section, height, (accuracy.EXACT_POINTS,) * 2)
    level, found = accuracy.coarsest(PART_NAMES[section.blank.gear], tolerance, len(ladder),
                                     lambda k: outline_deviation(section, height, ladder[k], exact))
    return ladder[level], found


def outline_wire(section: bevel.BevelToothSection, height: float,
                 counts: Tuple[int, int] = (FILLET_POINTS, FLANK_POINTS)) -> TopoDS_Wire:
    """All teeth cut by the plane ``z = height`` (central projection of the sphere outline),
    with ``counts`` points per fillet and flank."""

    outline = section.outline(land_count=3, fillet_count=counts[0], flank_count=counts[1])
    z = section.teeth
    builder = BRepBuilderAPI_MakeWire()
    for k in range(z):
        turn = bevel.rot_z(2 * math.pi * k / z)
        for role, _, points in outline:
            planar = points @ turn.T
            planar = planar * (height / planar[:, 2:3])
            # A land is a circle about the axis in the plane; the rest are splines.
            edge = _arc_edge(planar) if role in ("bottom_land", "top_land") else _spline_edge(planar)
            builder.Add(edge)
            if not builder.IsDone():
                raise ValueError(f"The bevel gear outline does not join at the {role} curve.")
    wire = builder.Wire()
    if not wire.Closed():
        raise ValueError("The bevel gear outline is not closed.")
    return wire


def _square_to_pitch(b: BevelBlank, cone_distance: float, radius: float) -> Tuple[float, float]:
    """``(r, z)`` of the point at ``radius`` from the axis on the cone square to the
    pitch cone at ``cone_distance``."""

    d = b.pitch_angle
    t = (radius - cone_distance * math.sin(d)) / math.cos(d)
    return radius, cone_distance * math.cos(d) - t * math.sin(d)


def _square_to_pitch_at_polar(b: BevelBlank, cone_distance: float, polar: float) -> Tuple[float, float]:
    """``(r, z)`` where the cone square to the pitch cone at ``cone_distance`` meets the
    cone of half angle ``polar`` (the point lies ``R tan(polar - delta)`` off the pitch cone)."""

    d = b.pitch_angle
    t = cone_distance * math.tan(polar - d)
    return cone_distance * math.sin(d) + t * math.cos(d), cone_distance * math.cos(d) - t * math.sin(d)


def _below_root(b: BevelBlank) -> float:
    """Polar angle where the front and back cones end, below the root cone."""

    return b.root_angle - BELOW_ROOT * b.dedendum_angle


def blank_profile(b: BevelBlank, bore: float = 0.0) -> List[Tuple[float, float]]:
    """The blank's axial section ``[(r, z), ...]`` (closed polygon).

    Front face (square to the axis), front cone, outer cone (``OUTER_MARGIN`` beyond the tip
    cone, or the tip cone itself when it does not run through the apex), back cone, back face
    (square to the axis), bore.  The front and back cones run from beyond the tip
    to ``BELOW_ROOT`` dedendum angles below the root cone.
    """

    inner, outer = b.inner_cone_distance, b.outer_cone_distance
    if b.tip_tilt is None:
        polar_inner = polar_outer = b.face_angle + OUTER_MARGIN
    else:  # the outer cone is the tip cone itself
        polar_inner, polar_outer = b.tip_polar_at(inner), b.tip_polar_at(outer)
    front = _square_to_pitch_at_polar(b, inner, _below_root(b))
    back = _square_to_pitch_at_polar(b, outer, _below_root(b))
    return [(bore / 2, front[1]), front, _square_to_pitch_at_polar(b, inner, polar_inner),
            _square_to_pitch_at_polar(b, outer, polar_outer), back, (bore / 2, back[1])]


def check_bore(b: BevelBlank, bore: float) -> None:
    """The bore must stay inside the root cone at the toe (where the gear is thinnest)."""

    if bore < 0:
        raise ValueError(f"Gear {b.gear}: the bore diameter must not be negative (got {bore}).")
    if bore == 0:
        return
    # The front face ends where the front cone starts, below the root cone at the toe.
    r_front, _ = _square_to_pitch_at_polar(b, b.inner_cone_distance, _below_root(b))
    if not bore / 2 < r_front:
        raise ValueError(f"Gear {b.gear}: the bore ({bore:g} mm) must be smaller than the front face "
                         f"(diameter {2 * r_front:.4f} mm).")


def _above_the_tip(pair: BevelGearPair, gear: int, section: bevel.BevelToothSection) -> bevel.BevelToothSection:
    """The tooth a little higher than its tip cone reaches, for the blank to cut."""

    for margin in TIP_MARGINS:
        try:
            return bevel.tooth_section(pair, gear, section.tip_polar + margin * section.blank.addendum_angle)
        except ValueError:  # pointed there
            continue
    raise ValueError(f"Gear {gear}: the top land is too narrow for the solid.")


def gear_solid(pair: BevelGearPair, gear: int, bore: float = 0.0,
               section: Optional[bevel.BevelToothSection] = None, tolerance: float = 0.0,
               accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> TopoDS_Shape:
    """The solid of gear 1 or 2 in its own frame (apex at the origin, axis +z).

    With a ``tolerance`` (mm) the model is lighter (:func:`counts_within`), and what it keeps
    is added to ``accuracies``."""

    section = section if section is not None else bevel.tooth_section(pair, gear)
    b = section.blank
    if b.tip_tilt is not None:
        section = _above_the_tip(pair, gear, section)
    check_bore(b, bore)
    profile = blank_profile(b, bore)
    # The body's seam lies in the middle of a tooth space: on a tooth it would split the top
    # land that the tip cone cuts.
    seam = 0.0 if b.tip_tilt is None else math.pi / b.teeth
    polygon = BRepBuilderAPI_MakePolygon()
    for r, z in profile:
        polygon.Add(gp_Pnt(float(r) * math.cos(seam), float(r) * math.sin(seam), float(z)))
    polygon.Close()
    face = BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face()
    body = BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * math.pi).Shape()

    heights = [z for _, z in profile]
    near, far = min(heights) * (1 - PLANE_MARGIN), max(heights) * (1 + PLANE_MARGIN)
    counts = (FILLET_POINTS, FLANK_POINTS)
    if tolerance > 0:
        counts, found = counts_within(section, far, tolerance)
        if accuracies is not None:
            accuracies.append(found)
    first = outline_wire(section, near, counts)
    scale = gp_Trsf()
    scale.SetScale(gp_Pnt(0, 0, 0), far / near)
    second = TopoDS.Wire_s(BRepBuilderAPI_Transform(first, scale, True).Shape())
    loft = BRepOffsetAPI_ThruSections(True, True)
    loft.CheckCompatibility(False)
    loft.AddWire(first)
    loft.AddWire(second)
    loft.Build()
    if not loft.IsDone():
        raise ValueError(f"The teeth of gear {gear} could not be lofted.")
    common = BRepAlgoAPI_Common(loft.Shape(), body)
    common.Build()
    if not common.IsDone():
        raise ValueError(f"The teeth of gear {gear} could not be cut to the blank.")
    return common.Shape()


def placed_solid(pair: BevelGearPair, gear: int, solid: TopoDS_Shape, roll: float = 0.0) -> TopoDS_Shape:
    """A gear's solid moved into the mesh frame (:func:`core.bevel.gear_to_mesh`)."""

    m = bevel.gear_to_mesh(pair, gear, roll)
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in np.hstack([m, np.zeros((3, 1))]).ravel()))
    return BRepBuilderAPI_Transform(solid, trsf, True).Shape()


def pair_solids(pair: BevelGearPair, bores: Sequence[float] = (0.0, 0.0), tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[Tuple[int, TopoDS_Shape]]:
    return [(gear, gear_solid(pair, gear, bores[gear - 1], None, tolerance, accuracies)) for gear in GEARS]


def write_steps(pair: BevelGearPair, output_dir: str, base_name: str,
                bores: Sequence[float] = (0.0, 0.0), tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[str]:
    """Write ``<base>.step`` (both gears in mesh), ``<base>_gear1.step`` and
    ``<base>_gear2.step`` (each in its own frame) and return their paths (``tolerance`` and
    ``accuracies`` as for :func:`gear_solid`)."""

    solids = dict(pair_solids(pair, bores, tolerance, accuracies))
    full = not tolerance > 0
    paths = [write_named_step([(PART_NAMES[g], placed_solid(pair, g, solids[g])) for g in GEARS],
                              os.path.join(output_dir, f"{base_name}.step"), full)]
    for g in GEARS:
        paths.append(write_named_step([(PART_NAMES[g], solids[g])],
                                      os.path.join(output_dir, f"{base_name}_gear{g}.step"), full))
    return paths

