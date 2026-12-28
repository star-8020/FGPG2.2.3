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
from dataclasses import dataclass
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
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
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
from . import accuracy  # noqa: E402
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


@dataclass(frozen=True)
class Detail:
    """Points per curve and spacing of the sections of a model.

    ``splines_only``: the top lands are splines too.  Among splines an exact arc makes the
    loft raise every surface to rational pieces of a higher degree with twice the poles."""

    land: int = LAND_POINTS
    fillet: int = FILLET_POINTS
    flank: int = FLANK_POINTS
    section_step: float = SECTION_STEP
    min_sections: int = MIN_SECTIONS
    splines_only: bool = False


FULL_DETAIL = Detail()
FINE = 8
# Lighter models for a STEP tolerance, as parts of the full point counts, coarsest first.
LIGHTER = (0.2, 0.27, 0.36, 0.48, 0.64, 0.8, 1.0)


def lighter_detail(level: int) -> Detail:
    """The model of ``LIGHTER[level]``; beyond the last one the full model."""

    if level >= len(LIGHTER):
        return FULL_DETAIL
    part = LIGHTER[level]
    return Detail(land=LAND_POINTS, fillet=max(5, round(part * FILLET_POINTS)),
                  flank=max(5, round(part * FLANK_POINTS)), section_step=SECTION_STEP / part,
                  min_sections=max(4, round(part * MIN_SECTIONS)), splines_only=True)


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


def section_radii(gear: spiral_bevel.SpiralBevelGear, detail: Detail = FULL_DETAIL) -> np.ndarray:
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
    count = max(detail.min_sections,
                math.ceil((last - first) / (detail.section_step * pair.mean_normal_module)) + 1)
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


def section_groups(gear: spiral_bevel.SpiralBevelGear, detail: Detail = FULL_DETAIL) -> List[np.ndarray]:
    """The section radii, split where the bottom land runs out (gear 2 toward the toe).

    There the faces of the space change: toward the toe the two root fillets meet in a
    crease, toward the heel a bottom land lies between them.  A loft through both kinds of
    section would round off that change and miss the fillets by a few um nearby, so the
    teeth are lofted in two parts that share the section just on the land side of it (a
    bottom land of ``LAND_SPLIT`` mm, exact)."""

    radii = section_radii(gear, detail)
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


def _uniform_spline_edge(points: np.ndarray, ends: Optional[Tuple[np.ndarray, np.ndarray]] = None):
    """Spline through ``points`` at evenly spaced parameters.

    Every section's curve of a face then has the same knots, so the loft keeps the
    sections' poles (chord-length parameters would differ from section to section and
    the loft would merge all their knots into one huge surface).  ``ends``: the curve's
    derivatives by that parameter (0 to 1) at both ends, where they are known.
    """

    array = TColgp_HArray1OfPnt(1, len(points))
    params = TColStd_HArray1OfReal(1, len(points))
    for i, p in enumerate(points, 1):
        array.SetValue(i, gp_Pnt(float(p[0]), float(p[1]), float(p[2])))
        params.SetValue(i, (i - 1) / (len(points) - 1))
    interp = GeomAPI_Interpolate(array, params, False, INTERPOLATION_TOLERANCE)
    if ends is not None:
        interp.Load(*(gp_Vec(*(float(v) for v in end)) for end in ends), False)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError("A spiral bevel tooth curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def _end_derivatives(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Derivatives at both ends of a curve given at even parameters from 0 to 1 (five-point differences)."""

    weights = np.array([-25.0, 48.0, -36.0, 16.0, -3.0]) / 12 * (len(points) - 1)
    return weights @ points[:5], -weights @ points[::-1][:5]


def section_wire(gear: spiral_bevel.SpiralBevelGear, radius: float, detail: Detail = FULL_DETAIL,
                 teeth: Optional[int] = None) -> TopoDS_Wire:
    """All teeth (or the first ``teeth``) on the sphere of ``radius`` about the apex, as one wire."""

    # A lighter model takes the fillets' end tangents from points FINE times closer: with few
    # points the ends, where the fillet meets the flank, would be farthest off without them.
    fine = FINE if detail.splines_only else 1
    outline = gear.section(radius).outline(land_count=detail.land, fillet_count=(detail.fillet - 1) * fine + 1,
                                           flank_count=detail.flank)
    builder = BRepBuilderAPI_MakeWire()
    for k in range(gear.teeth if teeth is None else teeth):
        turn = rot_z(2 * math.pi * k / gear.teeth)
        for role, _, points in outline:
            pts = radius * points @ turn.T
            # The bottom land is a spline too: where the root fillets meet it is a piece of
            # fillet, and the loft wants the same kind of curve on every sphere.
            if role == "top_land" and not detail.splines_only:
                edge = _arc_edge(pts)
            elif role == "root_fillet" and fine > 1:
                edge = _uniform_spline_edge(pts[::fine], _end_derivatives(pts))
            else:
                edge = _uniform_spline_edge(pts)
            builder.Add(edge)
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


def _lofts(gear: spiral_bevel.SpiralBevelGear, detail: Detail, teeth: Optional[int] = None):
    """The lofted tooth surfaces: ``[(section radii, shell)]``, and the wires by radius."""

    built, lofts = {}, []
    for group in section_groups(gear, detail):
        loft = BRepOffsetAPI_ThruSections(False, False)
        loft.CheckCompatibility(False)
        # The sections' points correspond (same meridian parameters), so keep their parameters.
        loft.SetParType(Approx_ParametrizationType.Approx_IsoParametric)
        for r in group:
            if float(r) not in built:  # a split section is shared by two lofts
                built[float(r)] = section_wire(gear, float(r), detail, teeth)
            loft.AddWire(built[float(r)])
        loft.Build()
        if not loft.IsDone():
            raise ValueError(f"The teeth of gear {gear.gear} could not be lofted.")
        lofts.append((group, loft.Shape()))
    return lofts, built


def tooth_deviation(gear: spiral_bevel.SpiralBevelGear, detail: Detail) -> float:
    """Largest distance found between one lofted tooth and the exact one (mm), over the part of
    the face that the blank keeps (see :mod:`.accuracy`)."""

    pair = gear.pair
    inner, outer = pair.outer_cone_distance - pair.face_width, pair.outer_cone_distance
    share = np.linspace(0.0, 1.0, accuracy.EXACT_POINTS)

    def exact(radius: float) -> List[np.ndarray]:
        """Fillets and flanks on a sphere, as unit vectors at the same shares of their length."""
        section = gear.section(radius)
        return [curve(side, span[0] + share * (span[1] - span[0])) for side in (section.lower, section.upper)
                for curve, span in ((section.fillet_points, side.fillet), (section.flank_points, side.flank))]

    worst = 0.0
    for group, shell in _lofts(gear, detail, teeth=1)[0]:
        for grid in accuracy.isolines(shell, len(group) - 1):
            points = grid.reshape(-1, 3)
            radii = np.linalg.norm(points, axis=1)
            keep = (radii >= inner) & (radii <= outer)
            if not keep.any():
                continue
            points, radii = points[keep], radii[keep]
            # The points of one place along the loft lie on nearly one sphere: the exact curves
            # on a point's own sphere, from those on the smallest and the largest.
            low, high = float(radii.min()), float(radii.max())
            high = max(high, low + 1e-4)
            at_low, at_high = exact(low), exact(high)
            root, tip = gear.root_polar(low), gear.face_polar(low)
            for p, r in zip(points, radii, strict=True):
                unit, t = p / r, (r - low) / (high - low)
                polar = math.acos(min(1.0, max(-1.0, float(unit[2]))))
                lands = (abs(polar - root - t * (gear.root_polar(high) - root)),
                         abs(polar - tip - t * (gear.face_polar(high) - tip)))
                curves = min(float(accuracy.polyline_distance(unit[None], (1 - t) * a + t * b)[0])
                             for a, b in zip(at_low, at_high, strict=True))
                worst = max(worst, r * min(curves, *lands))
    return worst


def detail_within(gear: spiral_bevel.SpiralBevelGear, tolerance: float) -> Tuple[Detail, accuracy.StepAccuracy]:
    """The lightest model whose teeth stay within ``tolerance`` (mm) of the exact ones."""

    level, found = accuracy.coarsest(PART_NAMES[gear.gear], tolerance, len(LIGHTER) + 1,
                                     lambda k: tooth_deviation(gear, lighter_detail(k)))
    return lighter_detail(level), found


def teeth_solid(gear: spiral_bevel.SpiralBevelGear, detail: Detail = FULL_DETAIL) -> TopoDS_Shape:
    """The teeth (with everything inside them down to the axis) between the first and last sphere."""

    lofts, built = _lofts(gear, detail)
    radii = [float(r) for g, _ in lofts for r in g]
    sewing = BRepBuilderAPI_Sewing(SEWING_TOLERANCE)
    for _, shell in lofts:
        sewing.Add(shell)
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
               gear: spiral_bevel.SpiralBevelGear = None, detail: Detail = FULL_DETAIL) -> TopoDS_Shape:
    """The solid of gear 1 or 2 in its own frame (apex at the origin, axis +z)."""

    gear = gear if gear is not None else spiral_bevel.SpiralBevelGear(pair, gear_number)
    check_bore(gear, bore)
    common = BRepAlgoAPI_Common()
    arguments, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    arguments.Append(teeth_solid(gear, detail))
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
                bores: Sequence[float] = (0.0, 0.0), tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[str]:
    """Write ``<base>.step`` (both gears in mesh), ``<base>_gear1.step`` and
    ``<base>_gear2.step`` (each in its own frame) and return their paths.

    With a ``tolerance`` (mm) the models are lighter (:func:`detail_within`), and what they
    keep is added to ``accuracies``."""

    gears = {g: spiral_bevel.SpiralBevelGear(pair, g) for g in GEARS}
    details = dict.fromkeys(GEARS, FULL_DETAIL)
    if tolerance > 0:
        for g in GEARS:
            details[g], found = detail_within(gears[g], tolerance)
            if accuracies is not None:
                accuracies.append(found)
    solids = {g: gear_solid(pair, g, bores[g - 1], gears[g], details[g]) for g in GEARS}
    full = not tolerance > 0
    paths = [write_named_step([(PART_NAMES[g], placed_solid(gears[g], solids[g])) for g in GEARS],
                              os.path.join(output_dir, f"{base_name}.step"), full)]
    for g in GEARS:
        paths.append(write_named_step([(PART_NAMES[g], solids[g])],
                                      os.path.join(output_dir, f"{base_name}_gear{g}.step"), full))
    return paths
