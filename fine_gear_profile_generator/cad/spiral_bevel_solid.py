"""Solids and STEP files of face-milled spiral bevel gears (issue #45).

The teeth of a spiral bevel gear are not cones through the apex, but each sphere
about the apex cuts them in a curve that :mod:`core.spiral_bevel` gives exactly.
The teeth of the whole gear are lofted through such sphere sections, from before
the toe to beyond the heel, and closed at both ends by ruled caps to points of
the axis (the toe's to the apex), so that the closed solid also holds the body
under the roots; a few sections beyond both ends keep the loft's end effects out
of the part that is kept (the lofted faces are within about 0.01 um of the
exact flanks between the sections and 0.0001 um on them).  The gear is then
this solid cut to the blank, a solid of revolution, in one boolean.

The blank (FGPG's; a drawing sets a real gear's hub and faces), in the axial
section, with lines parallel to the pitch cone's generatrix (uniform depth):

* front cone at the toe and back cone at the heel, square to the pitch cone at
  ``R_i`` and ``R_e``, from beyond the tip to half the dedendum below the root,
* front and back faces square to the axis from there inwards, and the bore,
* outside the tips, half a mean normal module beyond them (the top lands bound
  the gear there).

Frames as :mod:`core.spiral_bevel`: a gear's own frame has the apex at the
origin and the axis +z; in the mesh the pitch plane is ``z = 0`` with the pitch
line along +x, gear 1 below and gear 2 above.
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from . import require

require()

from OCP.Approx import Approx_ParametrizationType  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Common  # noqa: E402
from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,  # noqa: E402
                                BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeSolid,
                                BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeWire, BRepBuilderAPI_Sewing,
                                BRepBuilderAPI_Transform)
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeRevol  # noqa: E402
from OCP.GeomAPI import GeomAPI_Interpolate  # noqa: E402
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf  # noqa: E402
from OCP.TColgp import TColgp_HArray1OfPnt  # noqa: E402
from OCP.TColStd import TColStd_HArray1OfReal  # noqa: E402
from OCP.ShapeFix import ShapeFix_Solid  # noqa: E402
from OCP.TopAbs import TopAbs_SHELL, TopAbs_SOLID  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Shape, TopoDS_Wire  # noqa: E402
from OCP.TopTools import TopTools_ListOfShape  # noqa: E402

from ..core import spiral_bevel  # noqa: E402
from ..core.bevel import rot_z  # noqa: E402
from ..core.bevel_blank import GEARS, SpiralBevelPair  # noqa: E402
from .bevel_solid import INTERPOLATION_TOLERANCE, _arc_edge  # noqa: E402
from .solid import write_named_step  # noqa: E402

# Points per bottom land, root fillet and flank in a sphere section.
LAND_POINTS = 5
FILLET_POINTS = 25
FLANK_POINTS = 40
# Sections: at most this many mean normal modules apart, at least MIN_SECTIONS, and
# EXTRA_SECTIONS beyond both ends of the part that is kept.
SECTION_STEP = 0.6
MIN_SECTIONS = 9
EXTRA_SECTIONS = 2
# How far the blank lies beyond the tips (m_mn) and how deep below the root the front and
# back cones end (h_f).
OUTER_MARGIN = 0.5
BELOW_ROOT = 0.5
# Least distance (in section steps) from R_i and R_e to a section.
SECTION_CLEARANCE = 0.15
# Bottom land (mm) of the section shared by the two lofts where the bottom land runs out.
LAND_SPLIT = 2e-4
SEWING_TOLERANCE = 1e-6
BOOLEAN_FUZZY = 1e-6

PART_NAMES = {1: "Gear 1", 2: "Gear 2"}


def _axial(gear: spiral_bevel.SpiralBevelGear, cone_distance: float, offset: float) -> Tuple[float, float]:
    """``(r, z)`` of the point at ``cone_distance`` along the pitch cone and ``offset`` off it
    (outwards positive), in the axial section."""

    d = gear.delta
    return (cone_distance * math.sin(d) + offset * math.cos(d), cone_distance * math.cos(d) - offset * math.sin(d))


def blank_profile(gear: spiral_bevel.SpiralBevelGear, bore: float = 0.0,
                  outer: Optional[float] = None) -> List[Tuple[float, float]]:
    """The blank's axial section (closed polygon); ``outer`` replaces its outer line's offset.

    The outer line lies ``OUTER_MARGIN`` mean normal modules beyond the face cone and the
    front and back cones end ``BELOW_ROOT`` dedendums below the root cone, at the toe and the
    heel (with tapered depth the addendum and dedendum there)."""

    pair = gear.pair
    inner_r, outer_r = pair.outer_cone_distance - pair.face_width, pair.outer_cone_distance

    def out(radius: float) -> float:
        return gear.addendum_at(radius) + OUTER_MARGIN * pair.mean_normal_module if outer is None else outer

    front = _axial(gear, inner_r, -(1 + BELOW_ROOT) * gear.dedendum_at(inner_r))
    back = _axial(gear, outer_r, -(1 + BELOW_ROOT) * gear.dedendum_at(outer_r))
    return [(bore / 2, front[1]), front, _axial(gear, inner_r, out(inner_r)), _axial(gear, outer_r, out(outer_r)),
            back, (bore / 2, back[1])]


def check_bore(gear: spiral_bevel.SpiralBevelGear, bore: float) -> None:
    if bore < 0:
        raise ValueError(f"Gear {gear.gear}: the bore diameter must not be negative (got {bore}).")
    r_front = blank_profile(gear)[1][0]
    if not bore / 2 < r_front:
        raise ValueError(f"Gear {gear.gear}: the bore ({bore:g} mm) must be smaller than the front face "
                         f"(diameter {2 * r_front:.4f} mm).")


def _revolved(profile: Sequence[Tuple[float, float]]) -> TopoDS_Shape:
    polygon = BRepBuilderAPI_MakePolygon()
    for r, z in profile:
        polygon.Add(gp_Pnt(float(r), 0.0, float(z)))
    polygon.Close()
    face = BRepBuilderAPI_MakeFace(polygon.Wire(), True).Face()
    return BRepPrimAPI_MakeRevol(face, gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), 2 * math.pi).Shape()


def section_radii(gear: spiral_bevel.SpiralBevelGear) -> np.ndarray:
    """Radii of the sphere sections: the kept part from ``R_i`` to the farthest point of the
    blank above the body, ``EXTRA_SECTIONS`` beyond either end.

    No section lies on ``R_i`` or ``R_e``: the sphere of such a radius touches the front or
    back cone along the pitch circle, and a section edge tangent to a face of the blank
    makes the boolean cut fail (it came out empty for a 15/41 pair)."""

    pair = gear.pair
    first = pair.outer_cone_distance - pair.face_width
    last = max(math.hypot(pair.outer_cone_distance, offset) for offset in
               (gear.addendum_at(pair.outer_cone_distance) + OUTER_MARGIN * pair.mean_normal_module,
                (1 + BELOW_ROOT) * gear.dedendum_at(pair.outer_cone_distance)))
    count = max(MIN_SECTIONS, math.ceil((last - first) / (SECTION_STEP * pair.mean_normal_module)) + 1)
    step = (last - first) / (count - 1)
    # Sections at first + (j - phase) * step; pick the phase that keeps R_e off them too.
    heel = (pair.outer_cone_distance - first) / step
    phase = next(p for p in (0.5, 0.3, 0.7) if abs((heel + p) - round(heel + p)) >= SECTION_CLEARANCE)
    extra_toe = EXTRA_SECTIONS
    # The tooth is thinnest at the toe: drop extra sections there that would be pointed.
    while extra_toe > 0:
        try:
            gear.section(first - (extra_toe + phase) * step)
            break
        except ValueError:
            extra_toe -= 1
    return first + (np.arange(-extra_toe, count + EXTRA_SECTIONS) - phase) * step


def section_groups(gear: spiral_bevel.SpiralBevelGear) -> List[np.ndarray]:
    """The section radii, split where the bottom land runs out (gear 2 toward the toe).

    There the faces of the space change: toward the toe the two root fillets meet in a
    crease, toward the heel a bottom land lies between them.  A loft through both kinds of
    section would round off that change and miss the fillets by a few um nearby, so the
    teeth are lofted in two parts that share the section just on the land side of it (a
    bottom land of ``LAND_SPLIT`` mm, exact)."""

    radii = section_radii(gear)
    lands = [gear.section(float(r)).bottom_land for r in radii]
    step = radii[1] - radii[0]
    splits = []
    for i in range(len(radii) - 1):
        if (lands[i] < 0) == (lands[i + 1] < 0):
            continue
        ends = brentq(lambda r: gear.section(r).bottom_land, radii[i], radii[i + 1], xtol=1e-12)
        land_side = radii[i + 1] if lands[i + 1] > 0 else radii[i]
        splits.append(brentq(lambda r: gear.section(r).bottom_land - LAND_SPLIT, ends, land_side, xtol=1e-12))
    if not splits:
        return [radii]
    # Each part evenly spaced again: the loft takes its sections at even parameters, and
    # uneven spacing would cost accuracy everywhere along it.
    pair = gear.pair
    ends = [float(radii[0])] + splits + [float(radii[-1])]
    avoid = (pair.outer_cone_distance - pair.face_width, pair.outer_cone_distance)
    groups = []
    for lo, hi in zip(ends[:-1], ends[1:], strict=True):
        count = max(2, math.ceil((hi - lo) / step) + 1)
        while True:
            grid = np.linspace(lo, hi, count)
            gap = (hi - lo) / (count - 1)
            if all(np.min(np.abs(grid - r)) >= SECTION_CLEARANCE * gap for r in avoid if lo < r < hi):
                break
            count += 1
        groups.append(grid)
    return groups


def _uniform_spline_edge(points: np.ndarray):
    """Spline through ``points`` at evenly spaced parameters.

    Every section's curve of a face then has the same knots, so the loft keeps the
    sections' poles (chord-length parameters would differ from section to section and
    the loft would merge all their knots into one huge surface).
    """

    array = TColgp_HArray1OfPnt(1, len(points))
    params = TColStd_HArray1OfReal(1, len(points))
    for i, p in enumerate(points, 1):
        array.SetValue(i, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
        params.SetValue(i, (i - 1) / (len(points) - 1))
    interp = GeomAPI_Interpolate(array, params, False, INTERPOLATION_TOLERANCE)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError("A spiral bevel tooth curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def section_wire(gear: spiral_bevel.SpiralBevelGear, radius: float) -> TopoDS_Wire:
    """All teeth on the sphere of ``radius`` about the apex, as one closed wire."""

    outline = gear.section(radius).outline(land_count=LAND_POINTS, fillet_count=FILLET_POINTS,
                                           flank_count=FLANK_POINTS)
    builder = BRepBuilderAPI_MakeWire()
    for k in range(gear.teeth):
        turn = rot_z(2 * math.pi * k / gear.teeth)
        for role, _, points in outline:
            pts = radius * points @ turn.T
            # The bottom land is a spline too: where the root fillets meet it is a piece of
            # fillet, and the loft wants the same kind of curve on every sphere.
            builder.Add(_arc_edge(pts) if role == "top_land" else _uniform_spline_edge(pts))
            if not builder.IsDone():
                raise ValueError(f"The spiral bevel outline does not join at the {role} curve.")
    return builder.Wire()


def _cap(wire: TopoDS_Wire, height: float) -> TopoDS_Shape:
    """A cap that closes a section: ruled faces from the wire to the point of the axis at
    ``z = height``.  The caps lie outside the blank (see :func:`teeth_solid`)."""

    loft = BRepOffsetAPI_ThruSections(False, True)
    loft.CheckCompatibility(False)
    loft.AddWire(wire)
    loft.AddVertex(BRepBuilderAPI_MakeVertex(gp_Pnt(0.0, 0.0, float(height))).Vertex())
    loft.Build()
    if not loft.IsDone():
        raise ValueError("A spiral bevel section could not be closed.")
    return loft.Shape()


def teeth_solid(gear: spiral_bevel.SpiralBevelGear) -> TopoDS_Shape:
    """The teeth (with everything inside them down to the axis) between the first and last sphere."""

    groups = section_groups(gear)
    radii = [float(r) for g in groups for r in g]
    built = {}
    sewing = BRepBuilderAPI_Sewing(SEWING_TOLERANCE)
    for group in groups:
        loft = BRepOffsetAPI_ThruSections(False, False)
        loft.CheckCompatibility(False)
        # The sections' points correspond (same meridian parameters), so keep their parameters.
        loft.SetParType(Approx_ParametrizationType.Approx_IsoParametric)
        for r in group:
            if float(r) not in built:  # a split section is shared by two lofts
                built[float(r)] = section_wire(gear, float(r))
            loft.AddWire(built[float(r)])
        loft.Build()
        if not loft.IsDone():
            raise ValueError(f"The teeth of gear {gear.gear} could not be lofted.")
        sewing.Add(loft.Shape())
    wires = [built[radii[0]], built[radii[-1]]]
    # Toe: to the apex; every point of that cap is nearer the apex along the pitch cone
    # than R_i, so in front of the front cone and the front face.  Heel: to a point of the
    # axis whose distance along the pitch cone exceeds R_e, so the cap lies beyond the
    # back cone and the back face.
    sewing.Add(_cap(wires[0], 0.0))
    sewing.Add(_cap(wires[-1], 2.0 * float(radii[-1]) / math.cos(gear.delta)))
    sewing.Perform()
    builder = BRepBuilderAPI_MakeSolid()
    explorer = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    shells = 0
    while explorer.More():
        builder.Add(TopoDS.Shell_s(explorer.Current()))
        shells += 1
        explorer.Next()
    if shells != 1 or not builder.IsDone():
        raise ValueError(f"The teeth of gear {gear.gear} do not close into one solid.")
    fix = ShapeFix_Solid(builder.Solid())
    fix.Perform()
    return fix.Solid()


def gear_solid(pair: SpiralBevelPair, gear_number: int, bore: float = 0.0,
               gear: spiral_bevel.SpiralBevelGear = None) -> TopoDS_Shape:
    """The solid of gear 1 or 2 in its own frame (apex at the origin, axis +z)."""

    gear = gear if gear is not None else spiral_bevel.SpiralBevelGear(pair, gear_number)
    check_bore(gear, bore)
    common = BRepAlgoAPI_Common()
    arguments, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    arguments.Append(teeth_solid(gear))
    tools.Append(_revolved(blank_profile(gear, bore)))
    common.SetArguments(arguments)
    common.SetTools(tools)
    common.SetRunParallel(False)
    common.SetFuzzyValue(BOOLEAN_FUZZY)
    common.Build()
    if not common.IsDone():
        raise ValueError(f"The teeth of gear {gear.gear} could not be cut to the blank.")
    shape = common.Shape()
    solids = TopExp_Explorer(shape, TopAbs_SOLID)
    count = 0
    while solids.More():
        count += 1
        solids.Next()
    if count != 1:
        raise ValueError(f"Cutting the teeth of gear {gear.gear} to the blank gave {count} solids, not one.")
    return shape


def placed_solid(gear: spiral_bevel.SpiralBevelGear, solid: TopoDS_Shape, roll: float = 0.0) -> TopoDS_Shape:
    """A gear's solid in the mesh frame (:func:`core.spiral_bevel.gear_to_mesh`)."""

    m = spiral_bevel.gear_to_mesh(gear, roll)
    trsf = gp_Trsf()
    trsf.SetValues(*(float(v) for v in np.hstack([m, np.zeros((3, 1))]).ravel()))
    return BRepBuilderAPI_Transform(solid, trsf, True).Shape()


def write_steps(pair: SpiralBevelPair, output_dir: str, base_name: str,
                bores: Sequence[float] = (0.0, 0.0)) -> List[str]:
    """Write ``<base>.step`` (both gears in mesh), ``<base>_gear1.step`` and
    ``<base>_gear2.step`` (each in its own frame) and return their paths."""

    gears = {g: spiral_bevel.SpiralBevelGear(pair, g) for g in GEARS}
    solids = {g: gear_solid(pair, g, bores[g - 1], gears[g]) for g in GEARS}
    paths = [write_named_step([(PART_NAMES[g], placed_solid(gears[g], solids[g])) for g in GEARS],
                              os.path.join(output_dir, f"{base_name}.step"))]
    for g in GEARS:
        paths.append(write_named_step([(PART_NAMES[g], solids[g])],
                                      os.path.join(output_dir, f"{base_name}_gear{g}.step")))
    return paths
