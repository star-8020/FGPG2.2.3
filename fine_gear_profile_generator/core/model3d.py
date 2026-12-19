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

from typing import Optional, Tuple

import numpy as np

from . import outline, projection, transformations
from .models import Arc, GearPairParameters, ProfileSegment, StructuredToothProfile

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


def section_turn(params: GearPairParameters, gear_type: str, depth) -> np.ndarray:
    """Turn (rad, counter-clockwise seen from +z) of the transverse section at ``depth``
    (mm from the gear's face I towards face II) relative to the section at face I.

    The points of the flank move along their helices, of reduced lead
    ``p_z2 = r / tan(beta)`` (ISO 21771-1, E.1, E.2): ``turn = -depth / p_z2``,
    with ``p_z2`` positive for a right-hand helix.  0 for spur gears.
    """

    depth = np.asarray(depth, dtype=float)
    hand = helix_hand(params, gear_type)
    if hand is None:
        return np.zeros_like(depth)
    lead = projection.reduced_lead(reference_radius(params, gear_type), params.helix_angle_deg,
                                   hand == 'right')
    return -depth / lead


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
