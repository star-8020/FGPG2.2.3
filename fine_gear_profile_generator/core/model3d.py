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

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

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


def helix_end(params: GearPairParameters, gear_type: str) -> float:
    """Depth (mm from face I) where the helix that starts at face I ends: face II, or for a
    herringbone gear the gap or the middle plane (the other helix is its mirror image)."""

    if params.herringbone:
        return params.herringbone_half_width(gear_type)
    return params.gear_face_width(gear_type)


def _depths_at(params: GearPairParameters, gear_type: str, helix_depth: float) -> List[float]:
    """The depths inside the face width whose section has the turn of the plain helix at
    ``helix_depth``: one, or for a herringbone gear one on each helix (or none)."""

    if not params.herringbone:
        return [helix_depth]
    last = helix_end(params, gear_type)
    if not 0.0 < helix_depth < float(herringbone_depth(params, gear_type, last)):
        return []
    depth = brentq(lambda y: float(herringbone_depth(params, gear_type, y)) - helix_depth, 0.0, last, xtol=1e-12)
    return [float(depth), params.gear_face_width(gear_type) - float(depth)]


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


# Points of a flank whose modification changes along the profile, with a shape tolerance
# (the counts are chosen for the flank of the drawn section, without the modification),
# and of each part of a flank with a triangular end relief.
VARYING_FLANK_POINTS = 31
# Least length of roll (x m_n) of a part of a flank with a triangular end relief.
TRIANGULAR_STRIP = 0.025


@dataclass(frozen=True)
class _Flank:
    """One flank of the drawn section, by its length of roll ``rho`` (mm)."""

    off: float  # sign of the turn that takes material off
    rolls: Tuple[float, float]  # rho at the root form and the tip form diameter
    unwind: float  # how the polar angle changes with the radius (+1 or -1)
    ends: Tuple[float, float, float]  # tip_end, root_end, direction of triangular_amount()


def _flank_frame(params: GearPairParameters, gear_type: str, profile: StructuredToothProfile,
                 side: str) -> _Flank:
    """The flank of ``side`` (see :func:`modified_pitch`)."""

    rb = base_radius(params, gear_type)
    flank = [s for s in profile.segments if s.role == "flank" and s.side == side]
    if not flank:
        raise ValueError("The outline has no flank to modify.")
    pts = np.vstack([s.points() for s in flank])
    sign = float(np.sign(np.mean(_polar(pts))))
    radii = np.hypot(*pts.T)
    rho = np.sqrt(np.maximum(radii ** 2 - rb ** 2, 0.0))
    # Root form at the smaller radius of an external gear, the larger of a ring.
    rolls = (rho.max(), rho.min()) if profile.internal else (rho.min(), rho.max())
    # Triangular end relief (8.5.2) is constant along the lines of contact: a line
    # of contact is where the roll angle eps plus (or minus, as the involute
    # unwinds) the section's helix turn is the same.
    unwind = float(np.sign(np.polyfit(radii, np.unwrap(_polar(pts)), 1)[0]))
    direction = float(np.sign(rolls[1] - rolls[0]))
    # For a herringbone gear the lines of contact of one helix; the other mirrors them.
    last = float(section_turn(params, gear_type, helix_end(params, gear_type)))
    shifts = direction * unwind * np.array([0.0, last])
    tip_end = direction * rolls[1] / rb + shifts.max()
    root_end = direction * rolls[0] / rb + shifts.min()
    # Material off turns a flank away from the drawn space centre (+x): for the
    # ring the drawn space is a tooth, so the other way.
    return _Flank(-sign if profile.internal else sign, rolls, unwind,
                  (direction * tip_end, direction * root_end, direction))


def _triangular_parts(params: GearPairParameters, mod, flank: _Flank, rb: float, low: float, high: float):
    """How a flank curve from ``low`` to ``high`` (length of roll) is split where its
    triangular end reliefs start: ``(starts, limits, strip)``.

    ``starts``: the roll angles (rad, at face I) of the start lines, by length of roll.
    A start line runs slanted over the flank, but a loft needs the same curves in every
    section, so the curve is split at the start line as long as that lies within
    ``limits`` and at the limit elsewhere: every part is at least ``strip`` long."""

    tip_end, root_end, _ = flank.ends
    starts, strip = [], min(TRIANGULAR_STRIP * params.module, 0.1 * (high - low))
    for amount, angle, end in ((mod.triangular_root, mod.triangular_root_angle, root_end),
                               (mod.triangular_tip, mod.triangular_tip_angle, tip_end)):
        if amount:
            starts.append(float(np.deg2rad(angle)))
            strip = min(strip, 0.1 * rb * abs(end - starts[-1]))
    starts.sort()
    limits = [(low + (k + 1) * strip, high - (len(starts) - k) * strip) for k in range(len(starts))]
    return starts, limits, strip


def triangular_breaks(params: GearPairParameters, gear_type: str, profile: StructuredToothProfile) -> List[float]:
    """Depths (mm from face I) inside the face width where the start line of a triangular
    end relief reaches a limit of the part of the flank that it splits (:func:`_triangular_parts`):
    the tooth is lofted in pieces between them."""

    rb, width = base_radius(params, gear_type), params.gear_face_width(gear_type)
    breaks = []
    for side in FLANK_SIDES:
        mod = params.flank_line(gear_type, side)
        if not (mod.triangular_tip or mod.triangular_root):
            continue
        flank = _flank_frame(params, gear_type, profile, side)
        rate = flank.unwind * float(helix_turn(params, gear_type, width)) / width
        if not rate:
            continue  # spur: the start line runs along the flank line
        for seg in profile.segments:
            if seg.role == "flank" and seg.side == side:
                ends = _roll_range(seg, rb)
                starts, limits, _ = _triangular_parts(params, mod, flank, rb, *ends)
                breaks += [y for start, pair in zip(starts, limits, strict=True) for rho in (*pair, *ends)
                           for y in _depths_at(params, gear_type, (start - rho / rb) / rate)]
    return sorted(y for y in breaks if 0.0 < y < width)


def _roll_range(seg: ProfileSegment, rb: float) -> Tuple[float, float]:
    """Least and largest length of roll (mm) of a flank curve."""

    radii = np.hypot(*np.array([seg.start, seg.end]).T)
    low, high = sorted(np.sqrt(np.maximum(radii ** 2 - rb ** 2, 0.0)).tolist())
    return low, high


def _chord_spline(seg: ProfileSegment):
    """The cubic spline through a curve's vertices (chord length) with its end tangents, and its length."""

    from scipy.interpolate import CubicSpline

    pts = seg.points()
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    spline = CubicSpline(s, pts, bc_type=((1, np.asarray(seg.start_tangent)), (1, np.asarray(seg.end_tangent))))
    return spline, s[-1]


def _at_rolls(spline, length: float, base_radius: float, count: int, rolls=None) -> np.ndarray:
    """Where a flank's spline has the given lengths of roll; without them, ``count`` even ones."""

    fine = np.linspace(0.0, 1.0, 20 * count) ** 2 * length  # closer at the start ...
    fine = np.unique(np.concatenate([fine, length - fine]))  # ... and at the end
    roll = np.sqrt(np.maximum(np.sum(spline(fine) ** 2, axis=1) - base_radius ** 2, 0.0))
    falls = roll[0] > roll[-1]
    if rolls is None:
        rolls = np.linspace(roll[-1], roll[0], count)[::-1] if falls else np.linspace(roll[0], roll[-1], count)
    at = np.interp(rolls, roll[::-1] if falls else roll, fine[::-1] if falls else fine)
    at[0], at[-1] = 0.0, length
    return at


def _resampled(seg: ProfileSegment, count: int, base_radius: Optional[float] = None) -> np.ndarray:
    """``count`` points of a spline curve, evenly along its length (with ``base_radius``:
    evenly along the length of roll, in which the modifications of a flank are smooth, so
    closer together near the base circle): the cubic spline through its vertices (chord
    length) with its end tangents."""

    spline, length = _chord_spline(seg)
    if base_radius is None:
        return spline(np.linspace(0.0, length, count))
    return spline(_at_rolls(spline, length, base_radius, count))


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


def _eased(first: float, last: float, s: np.ndarray, centre: Optional[int] = None):
    """Turns from ``first`` to ``last`` along a curve with the arc lengths ``s``, and their
    rates at its ends: a cubic whose rate is 0 at both ends, so that the curve keeps the
    tangents it is turned with there.  ``centre``: the curve is half of a round, with its
    start (0) or end (1) on the centre line: the half of that cubic, 1.5 x steeper there
    than on average."""

    x = s / s[-1]
    if centre is None:
        part, slopes = x * x * (3 - 2 * x), (0.0, 0.0)
    elif centre == 1:
        part, slopes = 0.5 * x * x * (3 - x), (0.0, 1.5)
    else:
        part, slopes = 1 - 0.5 * (1 - x) ** 2 * (2 + x), (1.5, 0.0)
    return first + (last - first) * part, [k * (last - first) / s[-1] for k in slopes]


def _blended(seg: ProfileSegment, first: float, last: float, start_rate, end_rate,
             blend_length: float, centre: Optional[int] = None):
    """Points of a curve next to a modified flank and their turns: the turns go from
    ``first`` to ``last`` along the curve (:func:`_eased`), and within ``blend_length`` of
    an end that joins a flank they bend so that their rate there is the flank's
    (``start_rate``/``end_rate``; ``None`` for an end that does not join one).  The
    curve then meets the flank with the flank's tangent.  Returns the points, their
    turns and the rates at both ends."""

    length_hint = seg.points()
    total = float(np.sum(np.hypot(*np.diff(length_hint, axis=0).T)))
    blend = min(blend_length, 0.5 * total)
    count = int(min(400, max(len(length_hint), np.ceil(10 * total / blend) + 1)))
    pts = seg.points(count) if isinstance(seg.curve, Arc) else _resampled(seg, count)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
    angles, rates = _eased(first, last, s, centre)
    if start_rate is not None:
        sigma = np.clip(s, 0.0, blend)
        angles = angles + (start_rate - rates[0]) * sigma * (1 - sigma / blend) ** 2
        rates[0] = start_rate
    if end_rate is not None:
        sigma = np.clip(s[-1] - s, 0.0, blend)
        angles = angles - (end_rate - rates[1]) * sigma * (1 - sigma / blend) ** 2
        rates[1] = end_rate
    return pts, angles, rates


def _pointed_flanks(profile: StructuredToothProfile, rb: float, turn, depth: float,
                    gear_type: str) -> List[ProfileSegment]:
    """The pitch of a tooth without a land on its centre line (a pointed tip, or a ring's
    pointed root), its two last flank curves ending where the flanks of the section at
    ``depth``, turned by ``turn(side, radius)``, meet.

    The drawn flanks meet on the centre line; turned, they meet nearer the axis where
    material is taken off and farther out where it is added (the involutes run on; for a
    ring the other way), up to the circle asked for (``uncut_tip_radius``).  The curves are
    the drawn involutes with their profile modification, before their turn.
    """

    segments = list(profile.segments)
    last = segments[-1]
    rho = np.sqrt(np.maximum(np.sum(np.array([last.start, last.end]) ** 2, axis=1) - rb ** 2, 0.0))
    (centre,) = _polar(last.end[None, :])

    relief = profile.flank_modification

    def polar(r):  # of the last flank, which is drawn up to the centre line
        out = centre + (r - rho[1]) / rb - np.arctan(r / rb) + np.arctan(rho[1] / rb)
        return out if relief is None else out + relief.turn(r) - relief.turn(rho[1])

    def apart(r):  # the angle by which the flanks are past each other
        radius = np.hypot(r, rb)
        return float(2 * (polar(r) - centre) + turn(last.side, radius) - turn(segments[0].side, radius))

    label = "Gear 2" if gear_type == "driven" else "Gear 1"
    uncut = profile.uncut_tip_radius or float(np.hypot(rho[1], rb))
    most = float(np.sqrt(uncut ** 2 - rb ** 2))
    place = f"{label}: the flank line modifications at {depth:.4g} mm from face I"
    if apart(rho[0]) >= 0:
        raise ValueError(f"{place} take more off than the pointed tooth has: its flanks meet at the start of the "
                         "involute. Reduce the amounts.")
    if apart(most) < 0:
        raise ValueError(f"{place} add material, and the flanks of the pointed tooth no longer meet within the "
                         f"diameter {2 * uncut:.4f} mm asked for: a land would start inside the face width. "
                         f"Reduce the {'dedendum' if profile.internal else 'addendum'} or the amounts.")
    meet = float(brentq(apart, rho[0], most, xtol=1e-14, rtol=1e-15))
    rolls = np.linspace(rho[0], meet, len(last.points()))
    angles = polar(rolls)
    points = np.hypot(rolls, rb)[:, None] * np.column_stack([np.cos(angles), np.sin(angles)])
    points[0] = last.start
    segments[-1] = replace(last, curve=Spline([tuple(map(float, p)) for p in points]),
                           end_tangent=outline.involute_tangent(meet / rb, polar(meet) - meet / rb + np.arctan(meet / rb))
                           if relief is None else outline.relieved_tangent(relief, meet))
    segments[0] = replace(outline._mirrored(segments[-1]), smooth=segments[0].smooth)
    return segments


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
    fillet) goes over from one end's turn to the other's along its length and meets each
    flank tangentially (:func:`_eased`; FGPG's choice).  So does one that the ends
    of the pitch cut in two on the tooth centre line (the full root round of a ring,
    the full tip round of an external tooth), and one of two fillets that meet on the
    space centre line (a full round root cut by a rack): each half blends from its
    flank's turn to the mean of both on the centre line, where it meets the other half.
    The flanks of a pointed tooth end where they meet (:func:`_pointed_flanks`), so its
    tip diameter changes with the depth.
    """

    segments = profile.segments
    mods = {side: params.flank_line(gear_type, side) for side in FLANK_SIDES}
    relief = float(herringbone_relief_amount(params, gear_type, depth))
    if all(m.is_zero for m in mods.values()) and not relief:
        return list(segments)
    rb = base_radius(params, gear_type)
    flanks = {side: _flank_frame(params, gear_type, profile, side) for side in FLANK_SIDES}
    for side in FLANK_SIDES:
        _check_triangular(mods[side], side, flanks[side].rolls, rb, gear_type)
    triangular = {side: bool(m.triangular_tip or m.triangular_root) for side, m in mods.items()}

    tau = float(section_turn(params, gear_type, depth))
    pointed = segments[0].role == segments[-1].role == "flank"  # no land on the tooth centre line
    # Its flanks may meet beyond the drawn ones: beyond the tip, or the root of a ring.
    least, most = (0.0, 1.0) if not pointed else (-np.inf, 1.0) if profile.internal else (0.0, np.inf)

    def triangular_turn(side, rho):
        flank = flanks[side]
        return flank.off * mods[side].triangular_amount(np.asarray(rho) / rb + flank.unwind * tau, *flank.ends) / rb

    def turn(side, radius, whole=True):
        """Turn of the flank point at ``radius`` (``whole=False``: without triangular end reliefs)."""
        radius = np.asarray(radius, dtype=float)
        rho = np.sqrt(np.maximum(radius ** 2 - rb ** 2, 0.0))
        rho_f, rho_a = flanks[side].rolls
        u = np.clip((rho - rho_f) / (rho_a - rho_f), least, most)
        amount = flank_line_amount(params, gear_type, mods[side], depth, u, 2 * radius) + relief
        out = flanks[side].off * amount / rb
        return out + triangular_turn(side, rho) if whole and triangular[side] else out

    if pointed:
        segments = _pointed_flanks(profile, rb, turn, depth, gear_type)

    def flank_end(side, point, tangent, other, strip=0.0):
        """Turn and its rate along the curve at an end of a flank curve; ``other`` is the
        radius of its other end, ``strip`` that of :func:`_triangular_parts`."""
        radius = float(np.hypot(*point))
        dr_ds = float(np.dot(tangent, point) / radius)
        # Into the curve: beyond the end of the flank the amount is held constant,
        # and at a corner between two pieces of it the slopes differ.
        step = 1e-6 if other > radius else -1e-6
        rate = float(turn(side, radius + step, False) - turn(side, radius, False)) / step * dr_ds
        if triangular[side]:
            # Over the length of a strip, so that the rate does not jump from one section to
            # the next where the start line of the relief leaves the flank.
            rho = float(np.sqrt(max(radius ** 2 - rb ** 2, 0.0)))
            into = strip if other > radius else -strip
            slope = float(triangular_turn(side, rho + into) - triangular_turn(side, rho)) / into
            rate += slope * rb / max(rho, 0.5 * strip) * np.sign(dr_ds)
        return float(turn(side, radius)), rate

    def end_turns(seg):
        """Turn at the start and end of a curve that is not a land, and its rate there."""
        pts = seg.points()
        if seg.side is None:
            return None
        if seg.role == "flank":
            first, last = float(np.hypot(*pts[0])), float(np.hypot(*pts[-1]))
            strip = _triangular_parts(params, mods[seg.side], flanks[seg.side], rb, *_roll_range(seg, rb))[2]
            return [flank_end(seg.side, pts[0], seg.start_tangent, last, strip),
                    flank_end(seg.side, pts[-1], seg.end_tangent, first, strip)]
        # The root form (u = 0) or tip form (u = 1) end of the flank.
        rho = flanks[seg.side].rolls[0 if seg.role == "root_fillet" else 1]
        value = float(turn(seg.side, np.hypot(rho, rb)))
        return [(value, 0.0), (value, 0.0)]

    def flank_parts(seg):
        """A flank curve with triangular end reliefs, split where they start: there the
        flank has a corner, and one spline over it would round that off."""
        starts, limits, strip = _triangular_parts(params, mods[seg.side], flanks[seg.side], rb, *_roll_range(seg, rb))
        cuts = []
        for start, (least, most) in zip(starts, limits, strict=True):
            cuts.append(min(max(rb * (start - flanks[seg.side].unwind * tau), least), most))
            if len(cuts) == 2:
                cuts[1] = max(cuts[1], cuts[0] + strip)
        spline, length = _chord_spline(seg)
        first, last = (float(np.sqrt(max(np.hypot(*p) ** 2 - rb ** 2, 0.0))) for p in (seg.start, seg.end))
        edges = [first] + (cuts if last > first else cuts[::-1]) + [last]
        count = max(VARYING_FLANK_POINTS, len(seg.points()))
        rolls = np.concatenate([[first]] + [np.linspace(a, b, count)[1:] for a, b in zip(edges, edges[1:], strict=False)])
        at = _at_rolls(spline, length, rb, count, rolls)
        pts, slopes = spline(at), spline(at, 1)
        slopes[0], slopes[-1] = seg.start_tangent, seg.end_tangent
        parts = []
        for k in range(len(edges) - 1):
            i, j = k * (count - 1), (k + 1) * (count - 1)
            points = pts[i:j + 1]
            radii = np.hypot(*points.T)
            turns = [flank_end(seg.side, points[0], outline._unit(slopes[i]), radii[-1], strip),
                     flank_end(seg.side, points[-1], outline._unit(slopes[j]), radii[0], strip)]
            parts.append(ProfileSegment(
                role=seg.role, side=seg.side,
                curve=Spline([tuple(map(float, p)) for p in _rotate(points, turn(seg.side, radii))]),
                start_tangent=_turned_tangent(outline._unit(slopes[i]), points[0], *turns[0]),
                end_tangent=_turned_tangent(outline._unit(slopes[j]), points[-1], *turns[1]),
                reverse=seg.reverse, smooth=seg.smooth if k == 0 else False))
        return parts

    ends = [None if s.role in ("top_land", "bottom_land") else end_turns(s) for s in segments]
    blend_length = G1_BLEND_LENGTH * params.module
    # A round over both flanks in two halves, which meet on a centre line: at the ends of the
    # pitch or in the middle of the space.  Their turns go to the mean there.
    halves = {}
    for i, k in pairwise([len(segments) - 1, *range(len(segments))]):  # the pitch and the next one
        if (all(ends[j] is not None and segments[j].role != "flank" for j in (i, k))
                and segments[i].side != segments[k].side):
            middle = 0.5 * (ends[i][0][0] + ends[k][1][0])
            halves.update({i: (ends[i][0][0], middle, 1), k: (middle, ends[k][1][0], 0)})

    def _flank_rate(k, end):
        """The turn rate of segment ``k`` at its ``end`` (0 start, 1 end) if it is a flank."""
        if 0 <= k < len(segments) and segments[k].role == "flank":
            return ends[k][end][1]
        return None

    def blended_across(i, seg, before, after, centre=None):
        """Segment ``i``, a round over both flanks or half of one (``centre``: its end on
        the centre line): its turn goes from ``before`` to ``after`` along its length."""
        if any(m.varies_along_profile for m in mods.values()):
            pts, angles, rates = _blended(seg, before, after, _flank_rate(i - 1, 1), _flank_rate(i + 1, 0),
                                          blend_length, centre)
        else:
            pts = seg.points(_arc_points(seg.curve)) if isinstance(seg.curve, Arc) else seg.points()
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
            angles, rates = _eased(before, after, s, centre)
        return ProfileSegment(
            role=seg.role, side=seg.side, curve=Spline([tuple(map(float, p)) for p in _rotate(pts, angles)]),
            start_tangent=_turned_tangent(seg.start_tangent, pts[0], before, rates[0]),
            end_tangent=_turned_tangent(seg.end_tangent, pts[-1], after, rates[1]),
            reverse=seg.reverse, smooth=seg.smooth)

    out = []
    for i, seg in enumerate(segments):
        known = ends[i]
        if i in halves:
            out.append(blended_across(i, seg, *halves[i]))
            continue
        if seg.role in ("top_land", "bottom_land") or known is None:
            # Ends follow the neighbouring curves; chain ends (tooth centre lines) stay.
            before = ends[i - 1][1][0] if i > 0 and ends[i - 1] is not None else 0.0
            after = ends[i + 1][0][0] if i + 1 < len(segments) and ends[i + 1] is not None else 0.0
            if seg.side is None and seg.role not in ("top_land", "bottom_land"):
                # A curve across the space: blend along its length.
                out.append(blended_across(i, seg, before, after))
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
        if seg.role == "flank" and triangular[seg.side]:
            out.extend(flank_parts(seg))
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
            if (seg.role == "flank" and params.segmentation.tolerance is not None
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
    _check_lands(out, depth, gear_type)
    return out


def _check_lands(segments: List[ProfileSegment], depth: float, gear_type: str) -> None:
    """Raise ``ValueError`` when a flank line modification leaves nothing of a land (a top land
    with material off, a bottom land with material added)."""

    def width(seg):
        return seg.curve.end_angle - seg.curve.start_angle

    lands = [seg for seg in segments if seg.role in ("top_land", "bottom_land")]
    # The two halves on the centre lines at the pitch's ends are one land.
    for land in ([seg for seg in lands if seg.side is not None], *[[seg] for seg in lands if seg.side is None]):
        if land and sum(map(width, land)) <= 0:
            name, change = {"top_land": ("top land", "take the whole narrow top land off"),
                            "bottom_land": ("bottom land", "fill the whole narrow bottom land")}[land[0].role]
            raise ValueError(
                f"{'Gear 2' if gear_type == 'driven' else 'Gear 1'}: the flank line modifications at {depth:.4g} mm "
                f"from face I {change}, so the {name} would end inside the face width. Reduce the amounts.")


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
