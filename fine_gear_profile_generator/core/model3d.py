"""Inputs and frames of the 3D model of a gear pair (preparation for 3D/STEP output).

FGPG draws each gear in a transverse section.  A solid model also needs to know
where that section lies along the axis, how far each gear extends, which way
its helix turns and what is inside and outside the teeth.  This module puts
those conventions in one place:

Axial frame (ISO 21771-1, 4.3.1 and 8.6)
    The gear axis is the z axis.  The datum face I of a gear faces +z (it is
    the face seen in the drawing) and the gear extends from it towards -z, to
    the non-datum face II.  Positions along the facewidth are measured from
    face I towards face II, as ISO 21771-1, 8.6 measures flank line
    modifications: ``y = 0`` at face I, ``y = b`` at face II.  The DXF section
    is the transverse section at face I.  Gear 1's face I is at ``z = 0``;
    gear 2's at ``z = -axial_offset``.

Helix (ISO 21771-1, 4.4.7 and Annex E)
    Seen from the datum face, a right-hand helix turns clockwise as it goes into
    the gear (away from the viewer).  The transverse section at depth ``y``
    is the face I section turned by :func:`section_turn` about the axis.  Gear 1
    has the given hand; an external mate has the other hand, an internal mate
    the same.

Body
    An external gear may have a bore; an internal gear has a rim: its material
    lies between the tooth outline and the rim circle (the rim diameter, or by
    default ``DEFAULT_RIM_THICKNESS`` x m beyond the root circle; this default
    is FGPG's, not from a standard).
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Tuple

import numpy as np

from . import outline, projection, transformations
from .models import FLANK_SIDES, Arc, GearPairParameters, ProfileSegment, Spline, StructuredToothProfile

# Rim thickness (x m_n) of an internal gear when no rim diameter is given.
DEFAULT_RIM_THICKNESS = 3.0


def _gear(params: GearPairParameters, gear_type: str):
    return params.driven if gear_type == 'driven' else params.driver


def helix_hand(params: GearPairParameters, gear_type: str) -> Optional[str]:
    """``'right'`` or ``'left'`` for a helical gear, ``None`` for a spur gear."""

    if not params.helix_angle_deg:
        return None
    if gear_type != 'driven':
        return params.helix_hand
    internal_pair = params.driver.teeth < 0 or params.driven.teeth < 0
    if internal_pair:
        return params.helix_hand
    return 'left' if params.helix_hand == 'right' else 'right'


def reference_radius(params: GearPairParameters, gear_type: str) -> float:
    """Transverse reference radius ``r = m_n |z| / (2 cos(beta))`` (mm)."""

    beta = np.deg2rad(params.helix_angle_deg)
    return float(params.module * abs(_gear(params, gear_type).teeth) / (2 * np.cos(beta)))


def helix_turn(params: GearPairParameters, gear_type: str, depth) -> np.ndarray:
    """Turn (rad, counter-clockwise seen from +z) of the transverse section at ``depth``
    (mm from the gear's face I towards face II) of a plain helical gear, relative to
    the section at face I.

    The points of the flank move along their helices, of reduced lead
    ``p_z2 = r / tan(beta)`` (ISO 21771-1, E.1, E.2): ``turn = -depth / p_z2``,
    with ``p_z2`` positive for a right-hand helix.  0 for spur gears.  The helix
    goes on past the face width (``depth`` < 0 or > b).
    """

    depth = np.asarray(depth, dtype=float)
    hand = helix_hand(params, gear_type)
    if hand is None:
        return np.zeros_like(depth)
    lead = projection.reduced_lead(reference_radius(params, gear_type), params.helix_angle_deg,
                                   hand == 'right')
    return -depth / lead


def section_turn(params: GearPairParameters, gear_type: str, depth) -> np.ndarray:
    """Turn (rad, counter-clockwise seen from +z) of the transverse section at ``depth``
    (mm from the gear's face I towards face II) relative to the section at face I.

    The helix turn :func:`helix_turn`; for a herringbone gear the helix turn at
    the depth :func:`herringbone_depth`, so that the gear is symmetric about the
    middle plane of its face width.
    """

    if params.herringbone and params.helix_angle_deg:
        depth = herringbone_depth(params, gear_type, depth)
    return helix_turn(params, gear_type, depth)


# --- Herringbone (double helical) gears ---
#
# The face I half is the plain helix of the gear's hand; the face II half is its
# mirror image about the middle plane y = B/2 of the face width.  The section at
# depth y is turned by the helix turn at e(y) = B/2 - |y - B/2| (a "V").  With no
# gap, e(y) may be rounded over d = |y - B/2| < L: there it is the even quartic
#     e = B/2 - 3L/8 - 3 d^2 / (4L) + d^4 / (8 L^3),
# which meets the straight helix at d = L with the same value, slope and second
# derivative (zero), so the helix angle and the rate at which it changes are
# continuous (FGPG's choice; no standard gives the middle zone).  Every
# transverse section stays the exact section of the gear; only its turn changes.
# The mate, whose middle plane coincides, has the same e(y) with its own hand, so
# the sections of the pair are in mesh at every depth.


def herringbone_depth(params: GearPairParameters, gear_type: str, depth) -> np.ndarray:
    """The depth e(y) along the plain helix whose turn the herringbone section at
    ``depth`` takes (mm); ``depth`` for a gear that is not herringbone."""

    depth = np.asarray(depth, dtype=float)
    if not params.herringbone:
        return depth
    width = params.gear_face_width(gear_type)
    middle = 0.5 * width
    d = np.abs(depth - middle)
    e = middle - d
    rounding = float(params.herringbone_round) if not params.herringbone_gap else 0.0
    if rounding > 0:
        inside = d < rounding
        di = d[inside] if e.ndim else d
        curve = middle - 3 * rounding / 8 - 3 * di ** 2 / (4 * rounding) + di ** 4 / (8 * rounding ** 3)
        if e.ndim:
            e[inside] = curve
        elif inside:
            e = curve
    return e


def herringbone_breaks(params: GearPairParameters, gear_type: str) -> List[float]:
    """Depths (mm from face I) strictly inside the face width where a herringbone
    gear changes: the ends of the gap, or the middle plane and the ends of the
    rounded zone."""

    if not params.herringbone:
        return []
    width = params.gear_face_width(gear_type)
    gap = float(params.herringbone_gap)
    half = params.herringbone_half_width(gear_type)
    if gap > 0:
        breaks = [half, half + gap]
    else:
        rounding = float(params.herringbone_round)
        breaks = [0.5 * width - rounding, 0.5 * width, 0.5 * width + rounding] if rounding else [0.5 * width]
    return sorted({float(y) for y in breaks if 1e-9 < y < width - 1e-9})


def groove_radius(params: GearPairParameters, profile: StructuredToothProfile) -> float:
    """Radius (mm) of the bottom of a herringbone gear's gap: the given depth (None =
    0.25 m_n) below the root circle; outside it for an internal gear."""

    depth = (0.25 * params.module if params.herringbone_groove_depth is None
             else float(params.herringbone_groove_depth))
    smallest, largest = _outline_radii(profile)
    return largest + depth if profile.internal else smallest - depth


def overlap_face_width(params: GearPairParameters) -> float:
    """Face width (mm) that gives the overlap ratio ``eps_beta``: the common face
    width, or for herringbone gears one helix of it, b_B, less the turn the rounded
    middle zone gives up (3L/8 of the quartic)."""

    common = common_face_width(params)
    if not params.herringbone or not common > 0:
        return common
    half = 0.5 * (common - float(params.herringbone_gap))
    rounding = float(params.herringbone_round) if not params.herringbone_gap else 0.0
    return float(max(0.0, half - 3 * rounding / 8))


def loaded_face_width(params: GearPairParameters, gear_type: Optional[str] = None) -> float:
    """Face width (mm) that carries load: the common face width (or the gear's own,
    with ``gear_type``) less a herringbone gap, i.e. 2 b_B (ISO 6336-1)."""

    width = common_face_width(params) if gear_type is None else params.gear_face_width(gear_type)
    if params.herringbone and width > 0:
        width = max(0.0, width - float(params.herringbone_gap))
    return float(width)


def herringbone_lines(params: GearPairParameters, result=None) -> List[str]:
    """Report of a herringbone pair: widths, gap, middle zone, overlap and the
    curvature of the flanks along the axis at the middle plane."""

    if not params.herringbone:
        return []
    beta = np.deg2rad(params.helix_angle_deg)
    alpha_t = np.arctan(np.tan(np.deg2rad(params.pressure_angle_deg)) / np.cos(beta))
    b1 = params.gear_face_width('driver')
    gap = float(params.herringbone_gap)
    lines = [f"Herringbone: two helices of opposite hand, symmetric about the middle plane; "
             f"B = {b1:g} mm, b_B = {params.herringbone_half_width('driver'):g} mm"
             + (f", gap {gap:g} mm" if gap else ", no gap")
             + " (gear 1; the middle planes of both gears coincide)"]
    if gap:
        if result is not None:
            for label, geometry in (("gear 1", result.gear1), ("gear 2", result.gear2)):
                lines.append(f"Herringbone gap of {label}: bottom diameter "
                             f"{2 * groove_radius(params, geometry.profile):.4f} mm")
        lines.append("Herringbone with a gap: each helix can be hobbed; the gap width is the "
                     "hob's run-out and is not checked here.")
    else:
        rounding = float(params.herringbone_round)
        if rounding > 0:
            # At the middle plane the turn rate is 0, so the axis and the profile are the
            # principal directions of the flank.  A flank point at radius r_y moves
            # tangentially by r_y e(y) tan(beta) / r: its curvature along the axis is
            # r_y |e''| tan(beta) / r times cos(alpha_y), the cosine between the tangent
            # and the involute's normal, i.e. |e''| tan(beta) cos(alpha_t) at every
            # radius (r_y cos(alpha_y) = r_b = r cos(alpha_t)), with |e''(0)| = 3 / (2L).
            kappa = 1.5 * np.tan(beta) * np.cos(alpha_t) / rounding
            lines.append(f"Herringbone middle zone: the helix turns back along a quartic over "
                         f"{rounding:g} mm either side of the middle plane (helix angle and its rate of "
                         "change continuous); every transverse section is the exact one, turned.")
            lines.append(f"Herringbone middle zone: the flanks' curvature along the axis at the middle "
                         f"plane is {kappa:.4f} 1/mm (radius {1 / kappa:.4f} mm) at every radius; a ball "
                         f"end mill that cuts the concave flank there needs a radius below it.")
            if params.mating_tool_radius > 0 and params.mating_tool_radius >= 1 / kappa:
                lines.append(f"Herringbone middle zone: the end mill radius {params.mating_tool_radius:g} mm "
                             f"does not fit the curvature radius {1 / kappa:.4f} mm of the flanks; "
                             "widen the rounding.")
            lines.append("Herringbone middle zone: there the helix angle falls to 0 with the transverse "
                         "section unchanged, so the normal module, pressure angle and tooth thickness "
                         "are the nominal ones only outside it.")
        else:
            lines.append("Herringbone with a sharp apex: the flank lines meet at a corner in the middle "
                         "plane (as a shaper cuts it); a ball end mill cannot follow it, so give a "
                         "rounding for a machining centre.")
        relief = float(params.herringbone_relief)
        if relief > 0:
            lines.append(f"Herringbone middle relief: {relief:g} mm off both flanks of both gears at the "
                         f"middle plane (normal to the involute in the transverse plane), falling smoothly to "
                         f"0 at {params.herringbone_relief_zone:g} mm either side; the backlash there grows by "
                         f"{2 * relief:g} mm, and the pair is in contact only outside the relief.")
        else:
            lines.append("Herringbone middle: exact shape, in contact up to the middle plane (no middle "
                         "relief); an error in making or assembly touches there first.")
    if any(has_flank_line_modifications(replace(params, herringbone_relief=0.0), g)
           for g in ('driver', 'driven')):
        width = params.gear_face_width('driver')
        local = params.flank_line_width('driver')
        parts = []
        for side in FLANK_SIDES:
            mod = params.flank_line('driver', side)
            if mod.is_zero:
                continue
            plain = float(mod.amount(local, local, 0.5))
            smooth = float(flank_line_amount(params, 'driver', mod, 0.5 * width, 0.5, None))
            parts.append(f"{side} flank {1000 * smooth:.2f} um ({1000 * plain:.2f} um unsmoothed)")
        text = "; ".join(parts) if parts else "gear 1 has none"
        lines.append(f"Herringbone flank line modifications: given for one helix over b_B from its outer "
                     f"face and mirrored about the middle plane; at the middle plane (gear 1, middle of the "
                     f"flank): {text}" + (f", smoothed over {params.herringbone_round:g} mm either side so "
                                         "that the flank stays tangent-continuous." if params.herringbone_round
                                         and not gap else "."))
    width = overlap_face_width(params)
    if width > 0:
        eps = width * np.sin(beta) / (np.pi * params.module)
        lines.append(f"Herringbone overlap ratio of one helix eps_beta = {eps:.4f} "
                     f"(over {width:.4f} mm); the load is carried by both helices, "
                     f"2 b_B = {loaded_face_width(params):.4f} mm.")
    lines.append("Herringbone gears cannot be put together by sliding along the axis, and any "
                 "axial shift of one gear takes up backlash on opposite flanks of the two halves.")
    return lines


def face_range(params: GearPairParameters, gear_type: str) -> Tuple[float, float]:
    """``(z_I, z_II)``: z of the datum face and of the non-datum face (mm)."""

    front = -float(params.axial_offset) if gear_type == 'driven' else 0.0
    return front, front - params.gear_face_width(gear_type)


def common_face_width(params: GearPairParameters) -> float:
    """Facewidth (mm) over which the two gears overlap; 0 when a face width is not given.

    The face width of gear 1 when gear 2 has the same width and no axial offset.
    """

    b1, b2 = params.gear_face_width('driver'), params.gear_face_width('driven')
    if not (b1 > 0 and b2 > 0):
        return float(b1) if params.driven_face_width is None and not params.axial_offset else 0.0
    (f1, e1), (f2, e2) = face_range(params, 'driver'), face_range(params, 'driven')
    return float(max(0.0, min(f1, f2) - max(e1, e2)))


def placement(params: GearPairParameters, gear_type: str, teeth: int,
              center_distance: float) -> Tuple[Tuple[float, float], float]:
    """Centre ``(x, y)`` (mm) and turn (rad) that put a gear's outline in mesh, as the DXF does."""

    if gear_type != 'driven':
        return (float(params.center_x), float(params.center_y)), 0.0
    return ((float(params.center_x + center_distance), float(params.center_y)),
            transformations.mating_gear_rotation(teeth, center_distance))


def _outline_radii(profile: StructuredToothProfile) -> Tuple[float, float]:
    radii = np.concatenate([np.hypot(*seg.points().T) for seg in profile.segments])
    return float(radii.min()), float(radii.max())


def rim_radius(params: GearPairParameters, profile: StructuredToothProfile) -> float:
    """Rim radius (mm) of an internal gear: the rim diameter / 2, or the default."""

    largest = _outline_radii(profile)[1]
    if params.rim_diameter is not None:
        return 0.5 * float(params.rim_diameter)
    return largest + DEFAULT_RIM_THICKNESS * params.module


def check_body(params: GearPairParameters, gear_type: str, profile: StructuredToothProfile) -> None:
    """Raise ``ValueError`` when the bore or the rim does not fit the teeth."""

    label = "Gear 2" if gear_type == 'driven' else "Gear 1"
    smallest, largest = _outline_radii(profile)
    bore = params.bore_diameter(gear_type)
    if profile.internal:
        if bore > 0:
            raise ValueError(f"{label} is an internal gear: give its rim diameter, not a bore.")
        if params.rim_diameter is not None and not 0.5 * params.rim_diameter > largest:
            raise ValueError(f"The rim diameter {params.rim_diameter:g} mm of the internal gear must "
                             f"be above its root diameter {2 * largest:.4f} mm.")
    elif bore > 0 and not 0.5 * bore < smallest:
        raise ValueError(f"The bore diameter {bore:g} mm of {label.lower()} must be below its root "
                         f"diameter {2 * smallest:.4f} mm.")


def _circle(role: str, radius: float) -> ProfileSegment:
    return ProfileSegment(role=role, side=None,
                          curve=Arc(center=(0.0, 0.0), radius=float(radius), start_angle=0.0,
                                    end_angle=float(2 * np.pi)),
                          start_tangent=(0.0, 1.0), end_tangent=(0.0, 1.0), smooth=True)


def section_outline(params: GearPairParameters, gear_type: str, geometry) -> outline.GearOutline:
    """The face I section of a gear in its own frame: the tooth loop with a bore
    hole (external gear) or inside the rim circle (internal gear).

    ``geometry`` is ``GearPairResult.gear1`` or ``gear2``.
    """

    profile = geometry.profile
    check_body(params, gear_type, profile)
    if profile.internal:
        return outline.gear_outline(profile, geometry.teeth, geometry.pitch_angle,
                                    rim_radius=rim_radius(params, profile))
    shape = outline.gear_outline(profile, geometry.teeth, geometry.pitch_angle)
    bore = params.bore_diameter(gear_type)
    if bore > 0:
        shape.holes.append([_circle('bore', 0.5 * bore)])
    return shape


# --- Flank line modifications in the transverse sections (ISO 21771-1, 8.1, 8.4, 8.5.3) ---

def base_radius(params: GearPairParameters, gear_type: str) -> float:
    """Transverse base radius ``r_b = r cos(alpha_t)`` (mm)."""

    alpha_t = np.arctan(np.tan(np.deg2rad(params.pressure_angle_deg))
                        / np.cos(np.deg2rad(params.helix_angle_deg)))
    return float(reference_radius(params, gear_type) * np.cos(alpha_t))


def has_flank_line_modifications(params: GearPairParameters, gear_type: str) -> bool:
    """Whether a gear's sections change along the face width other than by the helix
    turn: flank line modifications or a herringbone middle relief."""

    if params.herringbone and params.herringbone_relief > 0:
        return True
    return any(not params.flank_line(gear_type, side).is_zero for side in FLANK_SIDES)


def flank_line_amount(params: GearPairParameters, gear_type: str, mod, depth: float, u, diameter):
    """Flank line modification (mm, material off) of one flank at ``depth`` (mm from
    face I), profile position ``u`` and ``diameter``.

    For a herringbone gear the modification is that of one helix, given over b_B from
    its outer face, and mirrored about the middle plane.  Where the two helices meet
    (no gap) the mirrored amounts would meet with a kink; within the rounded zone
    (``d = |y - B/2| < L``) the amount is the quadratic in ``d`` with the amount and
    slope of the helix at ``d = L`` and slope 0 at the middle plane, so the flank
    stays tangent-continuous (FGPG's choice).
    """

    if not params.herringbone:
        return mod.amount(depth, params.gear_face_width(gear_type), u, diameter=diameter)
    width = params.gear_face_width(gear_type)
    local = params.flank_line_width(gear_type)
    rounding = float(params.herringbone_round) if not params.herringbone_gap else 0.0
    d = abs(float(depth) - 0.5 * width)
    if rounding > 0 and d < rounding and not mod.is_zero:
        h = 1e-6 * rounding
        at = mod.amount(local - rounding, local, u, diameter=diameter)
        # Slope in d = -slope along y (y = b_B - d on the face I helix).
        slope = (mod.amount(local - rounding - h, local, u, diameter=diameter)
                 - mod.amount(local - rounding + h, local, u, diameter=diameter)) / (2 * h)
        return at + slope * (d - rounding) + slope * (d - rounding) ** 2 / (2 * rounding)
    return mod.amount(min(float(depth), width - float(depth)), local, u, diameter=diameter)


def herringbone_relief_amount(params: GearPairParameters, gear_type: str, depth) -> np.ndarray:
    """Middle relief (mm, material off both flanks, normal to the involute in the
    transverse plane) of a herringbone gear at ``depth``: ``C (1 - (d/l)^2)^2`` with
    ``d`` the distance from the middle plane and ``l`` the relief length; 0 beyond.

    It is the largest, C, at the middle plane with slope 0 there and falls to 0 at
    ``d = l`` with slope 0 (FGPG's choice), the same either side of the middle plane."""

    depth = np.asarray(depth, dtype=float)
    if not (params.herringbone and params.herringbone_relief > 0):
        return np.zeros_like(depth)
    length = params.herringbone_relief_zone
    d = np.abs(depth - 0.5 * params.gear_face_width(gear_type)) / length
    return float(params.herringbone_relief) * np.where(d < 1.0, (1.0 - np.minimum(d, 1.0) ** 2) ** 2, 0.0)


def modification_breaks(params: GearPairParameters, gear_type: str) -> List[float]:
    """Depths (mm from face I) strictly inside the face width where a flank line
    modification has a kink (the ends of the end reliefs) or a knot (the grid of a
    topographical modification, ISO 21771-1, 8.5.1)."""

    width = params.gear_face_width(gear_type)
    local = params.flank_line_width(gear_type)  # one helix of a herringbone gear
    breaks = set()
    for side in FLANK_SIDES:
        mod = params.flank_line(gear_type, side)
        if mod.end_relief_I:
            breaks.add(float(mod.end_relief_length_I))
        if mod.end_relief_II:
            breaks.add(float(local - mod.end_relief_length_II))
        if mod.topography is not None and not mod.topography.is_zero:
            breaks.update(float(y) for y in mod.topography.positions)
    if params.herringbone:  # the same on the mirrored helix
        breaks.update([width - y for y in breaks])
    if params.herringbone and params.herringbone_relief > 0:
        # The ends of the middle relief (its curvature changes there).
        breaks.update((0.5 * width - params.herringbone_relief_zone, 0.5 * width + params.herringbone_relief_zone))
    return sorted(y for y in breaks if 1e-9 < y < width - 1e-9)


def _polar(points: np.ndarray) -> np.ndarray:
    return np.arctan2(points[:, 1], points[:, 0])


def _rotate(points: np.ndarray, angles) -> np.ndarray:
    c, s = np.cos(angles), np.sin(angles)
    return np.column_stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]])


def _turned_tangent(tangent, point, angle: float, rate: float) -> Tuple[float, float]:
    """Tangent of a curve whose points are turned by an angle that changes at
    ``rate`` (rad per mm along the curve)."""

    t = np.asarray(tangent, dtype=float) + rate * np.array([-point[1], point[0]])
    t = _rotate(t[None, :], angle)[0]
    return outline._unit(t)


def _check_triangular(mod, side: str, rolls, rb: float, gear_type: str) -> None:
    """Raise ``ValueError`` when a triangular end relief does not start on the usable flank."""

    label = f"{'Gear 2' if gear_type == 'driven' else 'Gear 1'}, {side} flank"
    low, high = sorted(np.rad2deg(np.asarray(rolls) / rb))
    starts = {}
    for key, amount, angle in (("a", mod.triangular_tip, mod.triangular_tip_angle),
                               ("f", mod.triangular_root, mod.triangular_root_angle)):
        if amount:
            if not low < angle < high:
                raise ValueError(f"{label}: the triangular end relief C_T{key} must start on the usable "
                                 f"flank, at a roll angle xi_T{key} between {low:.3f} and {high:.3f} deg "
                                 f"(got {angle:g}).")
            starts[key] = angle
    if len(starts) == 2:
        tip_side = 1.0 if rolls[1] > rolls[0] else -1.0
        if not tip_side * (starts["a"] - starts["f"]) > 0:
            raise ValueError(f"{label}: the triangular end relief towards the tip (xi_Ta) must start "
                             f"nearer the tip than the one towards the root (xi_Tf).")


# Points of a flank with a triangular end relief (it has a kink along a line of contact)
# and, with a shape tolerance, of a flank whose modification changes along the profile
# (the counts are chosen for the flank of the drawn section, without the modification).
TRIANGULAR_FLANK_POINTS = 61
VARYING_FLANK_POINTS = 31


def _resampled(seg: ProfileSegment, count: int, base_radius: Optional[float] = None) -> np.ndarray:
    """``count`` points of a spline curve, evenly along its length (with ``base_radius``:
    evenly along the length of roll, in which the modifications of a flank are smooth, so
    closer together near the base circle): the cubic spline through its vertices (chord
    length) with its end tangents."""

    from scipy.interpolate import CubicSpline

    pts = seg.points()
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    spline = CubicSpline(s, pts, bc_type=((1, np.asarray(seg.start_tangent)), (1, np.asarray(seg.end_tangent))))
    at = np.linspace(0.0, s[-1], count)
    if base_radius is not None:
        fine = np.linspace(0.0, 1.0, 20 * count) ** 2 * s[-1]  # closer at the start ...
        fine = np.unique(np.concatenate([fine, s[-1] - fine]))  # ... and at the end
        roll = np.sqrt(np.maximum(np.sum(spline(fine) ** 2, axis=1) - base_radius ** 2, 0.0))
        if roll[0] > roll[-1]:
            at = np.interp(np.linspace(roll[-1], roll[0], count), roll[::-1], fine[::-1])[::-1]
        else:
            at = np.interp(np.linspace(roll[0], roll[-1], count), roll, fine)
        at[0], at[-1] = 0.0, s[-1]
    return spline(at)


# Largest distance (mm) between an arc and the cubic spline drawn for it.
ARC_SPLINE_TOLERANCE = 1e-6


def _arc_points(arc: Arc) -> int:
    """Points of an arc that becomes a spline: the spline through points ``h`` rad apart is
    at most ``5 r h^4 / 384`` off (the bound of cubic spline interpolation)."""

    h = (384 * ARC_SPLINE_TOLERANCE / (5 * arc.radius)) ** 0.25
    return max(24, int(np.ceil(abs(arc.end_angle - arc.start_angle) / h)) + 1)


# Length (x m_n) over which a root fillet or tip curve bends to meet a flank whose
# modification changes along the profile tangentially (G1); FGPG's choice.
G1_BLEND_LENGTH = 0.1


def _blended(seg: ProfileSegment, first: float, last: float, start_rate, end_rate,
             blend_length: float):
    """Points of a curve next to a modified flank and their turns: the turns go from
    ``first`` to ``last`` linearly along the curve, and within ``blend_length`` of an
    end that joins a flank they bend so that their rate there is the flank's
    (``start_rate``/``end_rate``; ``None`` for an end that does not join one).  The
    curve then meets the flank with the flank's tangent.  Returns the points, their
    turns and the rates at both ends."""

    length_hint = seg.points()
    total = float(np.sum(np.hypot(*np.diff(length_hint, axis=0).T)))
    blend = min(blend_length, 0.5 * total)
    count = int(min(400, max(len(length_hint), np.ceil(10 * total / blend) + 1)))
    pts = seg.points(count) if isinstance(seg.curve, Arc) else _resampled(seg, count)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    base_rate = (last - first) / s[-1]
    angles = first + base_rate * s
    rates = [base_rate, base_rate]
    if start_rate is not None:
        sigma = np.clip(s, 0.0, blend)
        angles = angles + (start_rate - base_rate) * sigma * (1 - sigma / blend) ** 2
        rates[0] = start_rate
    if end_rate is not None:
        sigma = np.clip(s[-1] - s, 0.0, blend)
        angles = angles - (end_rate - base_rate) * sigma * (1 - sigma / blend) ** 2
        rates[1] = end_rate
    return pts, angles, rates


def modified_pitch(params: GearPairParameters, gear_type: str, profile: StructuredToothProfile,
                   depth: float) -> List[ProfileSegment]:
    """One pitch of the outline chain (:attr:`StructuredToothProfile.segments`) with the
    flank line modifications of the section at ``depth`` (mm from face I).

    A modification is a depth normal to the involute in the transverse section
    (ISO 21771-1, 8.1), i.e. a turn of the flank point by ``C / r_b`` about the
    axis.  The flank takes the modification of each of its points (its profile
    position ``u`` along the length of roll, 0 at the root form, 1 at the tip form
    diameter); the root fillet moves with the flank's root end and the tip round or
    chamfer with its tip end (FGPG's choice: the curves that bound the flank go
    with it, as when the whole tooth space is cut to the modified flank).  Lands
    keep their circles: their ends follow the curves they join, their ends on a
    tooth centre line stay.  A curve that spans both flanks (the mating-optimised
    fillet) blends the two ends' turns along its length.
    """

    segments = profile.segments
    mods = {side: params.flank_line(gear_type, side) for side in FLANK_SIDES}
    width = params.gear_face_width(gear_type)
    relief = float(herringbone_relief_amount(params, gear_type, depth))
    if all(m.is_zero for m in mods.values()) and not relief:
        return list(segments)
    rb = base_radius(params, gear_type)
    # Material off turns a flank away from the drawn space centre (+x): for the
    # ring the drawn space is a tooth, so the other way.
    off, rolls, unwinds, contact_ends = {}, {}, {}, {}
    for side in FLANK_SIDES:
        flank = [s for s in segments if s.role == "flank" and s.side == side]
        if not flank:
            raise ValueError("The outline has no flank to modify.")
        pts = np.vstack([s.points() for s in flank])
        sign = float(np.sign(np.mean(_polar(pts))))
        off[side] = -sign if profile.internal else sign
        rho = np.sqrt(np.maximum(np.hypot(*pts.T) ** 2 - rb ** 2, 0.0))
        # Root form at the smaller radius of an external gear, the larger of a ring.
        rolls[side] = (rho.max(), rho.min()) if profile.internal else (rho.min(), rho.max())
        # Triangular end relief (8.5.2) is constant along the lines of contact: a line
        # of contact is where the roll angle eps plus (or minus, as the involute
        # unwinds) the section's helix turn is the same.
        radii = np.hypot(*pts.T)
        unwinds[side] = float(np.sign(np.polyfit(radii, np.unwrap(_polar(pts)), 1)[0]))
        direction = float(np.sign(rolls[side][1] - rolls[side][0]))
        shifts = direction * unwinds[side] * np.array([0.0, float(section_turn(params, gear_type, width))])
        tip_end = direction * rolls[side][1] / rb + shifts.max()
        root_end = direction * rolls[side][0] / rb + shifts.min()
        contact_ends[side] = (direction * tip_end, direction * root_end, direction)
        _check_triangular(mods[side], side, rolls[side], rb, gear_type)

    tau = float(section_turn(params, gear_type, depth))

    def turn(side, radius):
        radius = np.asarray(radius, dtype=float)
        rho = np.sqrt(np.maximum(radius ** 2 - rb ** 2, 0.0))
        rho_f, rho_a = rolls[side]
        u = np.clip((rho - rho_f) / (rho_a - rho_f), 0.0, 1.0)
        amount = flank_line_amount(params, gear_type, mods[side], depth, u, 2 * radius) + relief
        if mods[side].triangular_tip or mods[side].triangular_root:
            amount = amount + mods[side].triangular_amount(rho / rb + unwinds[side] * tau,
                                                           *contact_ends[side])
        return off[side] * amount / rb

    def end_turns(seg):
        """Turn at the start and end of a curve that is not a land, and its rate there."""
        pts = seg.points()
        if seg.side is None:
            return None
        if seg.role == "flank":
            h = 1e-6
            out = []
            first, last = float(np.hypot(*pts[0])), float(np.hypot(*pts[-1]))
            for p, t, other in ((pts[0], seg.start_tangent, last), (pts[-1], seg.end_tangent, first)):
                radius = float(np.hypot(*p))
                dr_ds = float(np.dot(t, p) / radius)
                # Into the curve: beyond the end of the flank the amount is held constant,
                # and at a corner between two pieces of it the slopes differ.
                step = h if other > radius else -h
                rate = float(turn(seg.side, radius + step) - turn(seg.side, radius)) / step * dr_ds
                out.append((float(turn(seg.side, radius)), rate))
            return out
        # The root form (u = 0) or tip form (u = 1) end of the flank.
        rho = rolls[seg.side][0 if seg.role == "root_fillet" else 1]
        value = float(turn(seg.side, np.hypot(rho, rb)))
        return [(value, 0.0), (value, 0.0)]

    ends = [None if s.role in ("top_land", "bottom_land") else end_turns(s) for s in segments]
    blend_length = G1_BLEND_LENGTH * params.module

    def _flank_rate(k, end):
        """The turn rate of segment ``k`` at its ``end`` (0 start, 1 end) if it is a flank."""
        if 0 <= k < len(segments) and segments[k].role == "flank":
            return ends[k][end][1]
        return None

    out = []
    for i, seg in enumerate(segments):
        known = ends[i]
        if seg.role in ("top_land", "bottom_land") or known is None:
            # Ends follow the neighbouring curves; chain ends (tooth centre lines) stay.
            before = ends[i - 1][1][0] if i > 0 and ends[i - 1] is not None else 0.0
            after = ends[i + 1][0][0] if i + 1 < len(segments) and ends[i + 1] is not None else 0.0
            if seg.side is None and seg.role not in ("top_land", "bottom_land"):
                # A curve across the space: blend along its length.
                if any(m.varies_along_profile for m in mods.values()):
                    pts, angles, rates = _blended(seg, before, after, _flank_rate(i - 1, 1),
                                                  _flank_rate(i + 1, 0), blend_length)
                else:
                    pts = seg.points(_arc_points(seg.curve)) if isinstance(seg.curve, Arc) else seg.points()
                    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                    angles = before + (after - before) * s / s[-1]
                    rates = [(after - before) / s[-1]] * 2
                new = _rotate(pts, angles)
                out.append(ProfileSegment(
                    role=seg.role, side=seg.side, curve=Spline([tuple(map(float, p)) for p in new]),
                    start_tangent=_turned_tangent(seg.start_tangent, pts[0], before, rates[0]),
                    end_tangent=_turned_tangent(seg.end_tangent, pts[-1], after, rates[1]),
                    reverse=seg.reverse, smooth=seg.smooth))
                ends[i] = [(before, rates[0]), (after, rates[1])]
                continue
            arc = seg.curve
            first, last = (after, before) if seg.reverse else (before, after)
            curve = Arc(center=arc.center, radius=arc.radius, start_angle=arc.start_angle + first,
                        end_angle=arc.end_angle + last)
            pts = seg.points(2)
            out.append(ProfileSegment(
                role=seg.role, side=seg.side, curve=curve,
                start_tangent=_turned_tangent(seg.start_tangent, pts[0], before, 0.0),
                end_tangent=_turned_tangent(seg.end_tangent, pts[-1], after, 0.0),
                reverse=seg.reverse, smooth=seg.smooth))
            continue
        pts = seg.points()
        joins = (_flank_rate(i - 1, 1), _flank_rate(i + 1, 0))
        if seg.role != "flank" and mods[seg.side].varies_along_profile and any(r is not None for r in joins):
            # Bend near the flank so that the curve meets it tangentially (G1).
            pts, angles, rates = _blended(seg, known[0][0], known[1][0], *joins, blend_length)
            out.append(ProfileSegment(
                role=seg.role, side=seg.side, curve=Spline([tuple(map(float, p)) for p in _rotate(pts, angles)]),
                start_tangent=_turned_tangent(seg.start_tangent, pts[0], known[0][0], rates[0]),
                end_tangent=_turned_tangent(seg.end_tangent, pts[-1], known[1][0], rates[1]),
                reverse=seg.reverse, smooth=seg.smooth))
            continue
        if isinstance(seg.curve, Arc):  # a tip round: turned whole
            arc = seg.curve
            angle = known[0][0]
            centre = _rotate(np.array([arc.center], dtype=float), angle)[0]
            curve = Arc(center=(float(centre[0]), float(centre[1])), radius=arc.radius,
                        start_angle=arc.start_angle + angle, end_angle=arc.end_angle + angle)
        else:
            if seg.role == "flank" and (mods[seg.side].triangular_tip or mods[seg.side].triangular_root):
                # A triangular end relief starts with a kink inside the flank: more points.
                pts = _resampled(seg, TRIANGULAR_FLANK_POINTS)
            elif (seg.role == "flank" and params.segmentation.tolerance is not None
                  and mods[seg.side].varies_along_profile):
                pts = _resampled(seg, max(VARYING_FLANK_POINTS, len(pts)), rb)
            angles = (turn(seg.side, np.hypot(*pts.T)) if seg.role == "flank"
                      else np.full(len(pts), known[0][0]))
            curve = Spline([tuple(map(float, p)) for p in _rotate(pts, angles)])
        out.append(ProfileSegment(
            role=seg.role, side=seg.side, curve=curve,
            start_tangent=_turned_tangent(seg.start_tangent, pts[0], *known[0]),
            end_tangent=_turned_tangent(seg.end_tangent, pts[-1], *known[1]),
            reverse=seg.reverse, smooth=seg.smooth))
    return out


def modified_section(params: GearPairParameters, gear_type: str, geometry, depth: float) -> outline.GearOutline:
    """The section of a gear at ``depth`` (mm from face I) in its own frame, with the
    flank line modifications, before the helix turn (:func:`section_turn`).

    The same as :func:`section_outline` (the face I section that the DXF draws)
    when the gear has no flank line modifications.
    """

    if not has_flank_line_modifications(params, gear_type):
        return section_outline(params, gear_type, geometry)
    profile = geometry.profile
    check_body(params, gear_type, profile)
    changed = replace(profile, segments=modified_pitch(params, gear_type, profile, depth))
    if profile.internal:
        return outline.gear_outline(changed, geometry.teeth, geometry.pitch_angle,
                                    rim_radius=rim_radius(params, profile))
    shape = outline.gear_outline(changed, geometry.teeth, geometry.pitch_angle)
    bore = params.bore_diameter(gear_type)
    if bore > 0:
        shape.holes.append([_circle('bore', 0.5 * bore)])
    return shape
