# SPDX-License-Identifier: GPL-3.0-only
# handle_internal_gear_parameters, calculate_gear_parameters, get_involute_coords,
# get_trochoid_coords and rack_tip_path
# correspond to FGPG2 (https://github.com/dymaxionkim/FGPG2, GPL-3.0), modified for
# FGPG since 2025-10-11: see the file NOTICE.
"""Mathematical utilities used by the gear generation engine."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, fsolve

FULL_TURN = 2 * np.pi
RIGHT_ANGLE = np.pi / 2


def inv(alpha_rad: float) -> float:
    """Calculate the involute function for the provided angle in radians."""

    return float(np.tan(alpha_rad) - alpha_rad)


def involute(angle):
    """Involute function ``tan(a) - a`` for a scalar or an array of angles."""

    return np.tan(angle) - angle


def inverse_involute(value: float, message: str = "the involute function value is not positive") -> float:
    """Return the angle ``a`` in ``(0, pi/2)`` with ``involute(a) == value``.

    ``message`` is the error raised when ``value`` is not positive.
    """

    if value <= 0.0:
        raise ValueError(message)
    return float(brentq(lambda a: involute(a) - value, 1e-9, RIGHT_ANGLE - 1e-9, xtol=1e-15))


def rotation_matrix(angle: float) -> np.ndarray:
    """2 x 2 matrix of a counter-clockwise rotation by ``angle``."""

    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


def rotate_points(points: np.ndarray, angle) -> np.ndarray:
    """Rotate ``(..., 2)`` points by ``angle`` (scalar or broadcastable array)."""

    c, s = np.cos(angle), np.sin(angle)
    x, y = points[..., 0], points[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


def calculate_operating_pressure_angle(
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
) -> float:
    """Determine the operating pressure angle for a meshing gear pair."""

    alpha_rad = np.deg2rad(alpha_deg)
    inv_alpha_w = inv(alpha_rad) + 2 * (x1 + x2) * np.tan(alpha_rad) / (z1 + z2)
    if inv_alpha_w <= 0:
        internal = z1 < 0 or z2 < 0
        hint = ("For an internal pair reduce the pinion profile shift or increase the "
                "ring gear profile shift." if internal else "Increase the sum of the profile shifts.")
        raise ValueError(
            f"These gears cannot mesh: the profile shifts x1={x1:g}, x2={x2:g} give no valid "
            f"operating pressure angle. {hint}"
        )
    alpha_w = alpha_rad
    for _ in range(50):
        function_val = inv(alpha_w) - inv_alpha_w
        derivative = np.tan(alpha_w) ** 2
        if abs(derivative) < 1e-12:
            break
        alpha_w = alpha_w - function_val / derivative
        if abs(function_val) < 1e-15:
            break
    if not 0 < alpha_w < np.pi / 2 or abs(inv(alpha_w) - inv_alpha_w) > 1e-10:
        raise ValueError("Operating pressure angle did not converge; check the profile shifts.")
    return float(alpha_w)


def shift_sum_for_center_distance(
    module: float,
    z1: int,
    z2: int,
    alpha_deg: float,
    center_distance: float,
) -> float:
    """Sum of the profile shifts ``x1 + x2`` that gives a centre distance (ISO 21771-1, 5.4).

    ``cos(alpha_w) = a_d cos(alpha) / a_w`` with ``a_d = m (z1 + z2) / 2``, then
    ``x1 + x2 = (z1 + z2) (inv alpha_w - inv alpha) / (2 tan alpha)``.  Signed
    convention: for an internal pair ``z1 + z2 < 0``; ``center_distance`` is the
    magnitude either way.
    """

    if z1 < 0 and z2 < 0:
        raise ValueError("Two internal gears cannot mesh.")
    teeth_sum = z1 + z2
    if teeth_sum == 0:
        raise ValueError("The internal gear must have more teeth than the pinion.")
    alpha = np.deg2rad(alpha_deg)
    reference = module * abs(teeth_sum) / 2
    cos_aw = reference * np.cos(alpha) / center_distance
    if not 0 < cos_aw < 1:
        limit = reference * np.cos(alpha)
        raise ValueError(
            f"Centre distance a_w = {center_distance:g} mm is too small: it must be more than "
            f"{limit:.4f} mm (the reference centre distance {reference:.4f} mm times cos alpha)."
        )
    alpha_w = np.arccos(cos_aw)
    return float(teeth_sum * (inv(alpha_w) - inv(alpha)) / (2 * np.tan(alpha)))


def tip_radius(module: float, teeth: int, profile_shift: float, addendum: float) -> float:
    """Tip radius (always positive) using the signed convention for internal gears.

    For an internal gear (``teeth < 0``) the tip circle is the *inner* circle of
    the ring: ``m * (|z|/2 - a - x)`` (ISO 21771 signed convention, the same one
    the geometry generator uses).
    """

    if teeth > 0:
        return module * (teeth / 2 + addendum + profile_shift)
    return module * (abs(teeth) / 2 - addendum - profile_shift)


def calculate_contact_ratio(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    a1: float = 1.0,
    tip_radius1: Optional[float] = None,
    tip_radius2: Optional[float] = None,
) -> Tuple[float, float]:
    """Calculate the transverse contact ratio and the centre distance of a gear pair.

    External and internal pairs are handled with the signed convention of
    ISO 21771 (``z < 0`` for the internal gear).  The returned centre distance is
    signed as well: it is negative for an internal pair, which places the ring
    centre on the opposite side of the pinion; use ``abs()`` for display.

    Args:
        a1: Addendum factor used for both gears.
        tip_radius1, tip_radius2: Optional actual tip radii (e.g. after a pointed
            tip was topped); default to the nominal tip radii.

    Raises:
        ValueError: For two internal gears or an internal gear that is not
            larger than its pinion.
    """

    if z1 < 0 and z2 < 0:
        raise ValueError("Two internal gears cannot mesh.")
    if (z1 < 0 or z2 < 0) and abs(min(z1, z2)) <= max(z1, z2):
        raise ValueError("The internal gear must have more teeth than the pinion.")

    alpha_rad = np.deg2rad(alpha_deg)
    alpha_w_rad = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)

    center_distance = module * (z1 + z2) / 2 * (np.cos(alpha_rad) / np.cos(alpha_w_rad))

    def flank_length(z, x, tip):
        rb = module * abs(z) * np.cos(alpha_rad) / 2
        ra = tip if tip is not None else tip_radius(module, z, x, a1)
        return np.sign(z) * np.sqrt(max(ra ** 2 - rb ** 2, 0.0))

    # Length of the path of contact (signed form, valid for external and internal pairs).
    path_of_contact = (
        flank_length(z1, x1, tip_radius1)
        + flank_length(z2, x2, tip_radius2)
        - center_distance * np.sin(alpha_w_rad)
    )
    base_pitch = module * np.pi * np.cos(alpha_rad)
    epsilon_alpha = max(path_of_contact / base_pitch, 0.0)
    return float(epsilon_alpha), float(center_distance)


def tip_shortening_factor(
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
) -> float:
    """Tip shortening coefficient ``k`` of a profile-shifted external pair.

    Profile shift moves the gears apart by ``y*m`` (centre distance
    modification) but lengthens each tip by ``x*m``.  When ``x1 + x2 > y`` the
    clearance between a tip and the mating root falls below the nominal
    ``(d - a)*m``.  Shortening both tips by ``k*m`` with ``k = x1 + x2 - y``
    restores it (KHK, *Gear Technical Reference*, Table 4.3; ISO 21771).  ``k``
    is never negative for an external pair.

    Internal pairs return 0: KHK does not shorten the tips of internal gears,
    and their tip conditions are checked by :func:`internal_mesh_interference`.
    """

    if z1 <= 0 or z2 <= 0:
        return 0.0
    alpha = np.deg2rad(alpha_deg)
    alpha_w = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)
    y = (z1 + z2) / 2 * (np.cos(alpha) / np.cos(alpha_w) - 1)
    return float(max(x1 + x2 - y, 0.0))


def drawn_flank_contact(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    flank1: Tuple[float, float],
    flank2: Tuple[float, float],
) -> Tuple[float, List[str]]:
    """Contact ratio over the involute flanks as drawn, with cautions.

    The nominal contact ratio (:func:`calculate_contact_ratio`) takes the path
    of contact from tip to tip and assumes involute contact over all of it.
    Here each gear only contributes the part of the line of action that its
    drawn involute covers, from the start of the involute (SOI) to the tangent
    point of the tip round, and the contact ratio is the overlap of the two
    parts divided by the base pitch.

    A caution is returned when the tip end of a drawn involute (the tip form
    circle ``d_Fa``, where the tip round or chamfer begins) meets the mating
    gear outside the mate's drawn involute (below its start of involute, or
    for an internal gear past the end of its flank): there the path of contact
    is not involute contact.  The basic data (:mod:`.basic_data`, ``d_Nf``
    against ``d_Ff``) take the same circle.  The tip round beyond it falls
    back from the involute and does not reach the line of action.

    Args:
        flank1, flank2: ``(start, end)`` radii of the drawn involute of each
            gear (:attr:`StructuredToothProfile.involute_radii`).  For an
            internal gear the radii of its complement, which are the same circles.

    Returns:
        ``(contact_ratio, cautions)``; the gears may be given in either order
        (signed convention of :func:`calculate_contact_ratio`).
    """

    labels = ("gear 1", "gear 2")
    if z1 < 0:  # put the external gear (pinion) first
        z1, z2, x1, x2 = z2, z1, x2, x1
        flank1, flank2 = flank2, flank1
        labels = labels[::-1]

    alpha = np.deg2rad(alpha_deg)
    alpha_w = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)
    centre = abs(module * (z1 + z2) / 2 * np.cos(alpha) / np.cos(alpha_w))
    rb1 = module * z1 * np.cos(alpha) / 2
    rb2 = module * abs(z2) * np.cos(alpha) / 2
    span = centre * np.sin(alpha_w)  # distance between the two base tangent points
    base_pitch = module * np.pi * np.cos(alpha)

    def roll(r, rb):  # distance from the base tangent point along the line of action
        return float(np.sqrt(max(r * r - rb * rb, 0.0)))

    # Positions on the line of action, measured from the pinion's base tangent point.
    lo1, hi1 = roll(flank1[0], rb1), roll(flank1[1], rb1)
    if z2 > 0:
        lo2, hi2 = span - roll(flank2[1], rb2), span - roll(flank2[0], rb2)
    else:  # internal gear: its flank runs from its tip (inner) outwards
        lo2, hi2 = roll(flank2[0], rb2) - span, roll(flank2[1], rb2) - span
    form1, form2 = 2 * flank1[1], 2 * (flank2[1] if z2 > 0 else flank2[0])  # tip form diameters

    epsilon = max(min(hi1, hi2) - max(lo1, lo2), 0.0) / base_pitch

    def diameter(u, rb):
        return 2 * float(np.hypot(rb, u))

    cautions: List[str] = []
    def below_soi(tip_label, form, mate_label, u, rb, soi):
        where = (f"reaches {mate_label} past its base circle (d = {2 * rb:.4f})" if u < 0
                 else f"meets {mate_label} at d = {diameter(u, rb):.4f}")
        return (f"The tip of {tip_label} (d_Fa = {form:.4f}) {where}, below the start of its drawn involute "
                f"(d = {2 * soi:.4f}); that part of the path is not involute contact.")

    tolerance = 1e-9 * module
    if lo2 < lo1 - tolerance:
        cautions.append(below_soi(labels[1], form2, labels[0], lo2, rb1, flank1[0]))
    if z2 > 0:
        meets = span - hi1
        if meets < roll(flank2[0], rb2) - tolerance:
            cautions.append(below_soi(labels[0], form1, labels[1], meets, rb2, flank2[0]))
    elif hi1 > hi2 + tolerance:
        cautions.append(
            f"The tip of {labels[0]} (d_Fa = {form1:.4f}) meets {labels[1]} at d = {diameter(hi1 + span, rb2):.4f}, "
            f"beyond the end of its drawn involute (d = {2 * flank2[1]:.4f}); that part of the path "
            f"is not involute contact."
        )
    return float(epsilon), cautions


def internal_mesh_interference(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    a1: float = 1.0,
    tip_radius1: Optional[float] = None,
    tip_radius2: Optional[float] = None,
) -> List[str]:
    """Check an internal pair for involute and trochoid interference.

    Uses the signed convention of :func:`calculate_contact_ratio` (the ring gear
    has ``z < 0``); the gears may be given in either order.  External pairs
    return no warnings.  The conditions are the usual ones for internal gears
    (see e.g. KHK, *Gear Technical Reference*, internal gears):

    * The ring tip circle must lie outside the ring base circle, otherwise the
      ring has no involute at its tip.
    * Involute interference: the ring tip must not reach past the point where
      the line of action touches the pinion base circle, i.e.
      ``z_p/|z_r| >= 1 - tan(alpha_a,r) / tan(alpha_w)``.
    * Trochoid interference: when the pinion leaves the mesh its tip must not
      cut into the ring tooth,
      ``theta_p * z_p/|z_r| + inv(alpha_w) - inv(alpha_a,r) >= theta_r``.

    Args:
        a1: Addendum factor used for both gears (as in
            :func:`calculate_contact_ratio`).
        tip_radius1, tip_radius2: Optional actual tip radii, default nominal.

    Returns:
        Human readable warnings; an empty list means no interference was found.
    """

    if (z1 < 0) == (z2 < 0):
        return []
    if z1 < 0:  # put the pinion first
        z1, z2, x1, x2 = z2, z1, x2, x1
        tip_radius1, tip_radius2 = tip_radius2, tip_radius1

    alpha = np.deg2rad(alpha_deg)
    alpha_w = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)
    inv_w = inv(alpha_w)
    zr = abs(z2)
    centre = module * (zr - z1) / 2 * np.cos(alpha) / np.cos(alpha_w)
    rb1 = module * z1 * np.cos(alpha) / 2
    rb2 = module * zr * np.cos(alpha) / 2
    ra1 = tip_radius1 if tip_radius1 is not None else tip_radius(module, z1, x1, a1)
    ra2 = tip_radius2 if tip_radius2 is not None else tip_radius(module, z2, x2, a1)

    if ra2 <= rb2:
        return [
            f"Involute interference: the ring gear tip circle (d = {2 * ra2:.4f}) lies inside its "
            f"base circle (d = {2 * rb2:.4f}), so the ring has no involute at its tip. Use more "
            f"ring teeth, a smaller ring addendum or a negative ring profile shift."
        ]

    warnings: List[str] = []
    alpha_a1 = np.arccos(min(rb1 / ra1, 1.0))
    alpha_a2 = np.arccos(rb2 / ra2)

    if z1 / zr < 1 - np.tan(alpha_a2) / np.tan(alpha_w):
        warnings.append(
            "Involute interference: the ring gear tip reaches below the pinion base circle "
            "(z1/z2 < 1 - tan(alpha_a2)/tan(alpha_w)). Reduce the ring addendum, use a negative "
            "ring profile shift or more pinion teeth. The nominal contact ratio assumes involute "
            "contact over the full tip-to-tip path and is too high; use the contact ratio over the "
            "drawn flanks."
        )

    cos_1 = (ra2 ** 2 - ra1 ** 2 - centre ** 2) / (2 * centre * ra1)
    cos_2 = (centre ** 2 + ra2 ** 2 - ra1 ** 2) / (2 * centre * ra2)
    if abs(cos_1) <= 1 and abs(cos_2) <= 1:
        theta1 = np.arccos(cos_1) + inv(alpha_a1) - inv_w
        theta2 = np.arccos(cos_2)
        if theta1 * z1 / zr + inv_w - inv(alpha_a2) < theta2:
            warnings.append(
                "Trochoid interference: the pinion tip cuts into the ring tooth as it leaves the "
                "mesh. Increase the tooth number difference or the operating pressure angle "
                "(profile shift)."
            )
    else:
        # The tip circles do not intersect, so the teeth do not engage at all.
        warnings.append(
            "The tip circles of the pinion and the ring gear do not intersect, so the teeth "
            "do not engage; check the tooth numbers and profile shifts."
        )
    return warnings


def trimming_margin(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    a1: float = 1.0,
    tip_radius1: Optional[float] = None,
    tip_radius2: Optional[float] = None,
) -> Optional[float]:
    """Left-hand side of the trimming interference condition of an internal pair.

    Trimming interference stops the pinion from being put into or taken out of
    the ring gear in the radial direction; the pair then has to be assembled
    axially.  The pair can be assembled radially when (SDP/SI, *Elements of
    Metric Gear Technology*, section 5.2 (c), eq. 5-9 and 5-10; KHK's article
    on internal ring gears gives the same condition)::

        theta1 + inv(alpha_a1) - inv(alpha_w)
            - (z2/z1) * (theta2 + inv(alpha_a2) - inv(alpha_w)) >= 0

        theta1 = asin(sqrt((1 - (cos alpha_a1 / cos alpha_a2)**2) / (1 - (z1/z2)**2)))
        theta2 = asin(sqrt(((cos alpha_a2 / cos alpha_a1)**2 - 1) / ((z2/z1)**2 - 1)))

    with ``z1`` the pinion and ``z2`` the ring tooth number (both positive here)
    and ``alpha_a1``, ``alpha_a2`` the pressure angles at the two tip circles.

    Uses the signed convention of :func:`calculate_contact_ratio`; the gears may
    be given in either order.

    Returns:
        The margin in radians (negative means trimming interference), or
        ``None`` for an external pair or when the condition does not apply
        (ring tip circle inside its base circle, which
        :func:`internal_mesh_interference` already reports, or a pinion tip
        pressure angle not above the ring's).
    """

    if (z1 < 0) == (z2 < 0):
        return None
    if z1 < 0:  # put the pinion first
        z1, z2, x1, x2 = z2, z1, x2, x1
        tip_radius1, tip_radius2 = tip_radius2, tip_radius1

    alpha = np.deg2rad(alpha_deg)
    alpha_w = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)
    zr = abs(z2)
    rb1 = module * z1 * np.cos(alpha) / 2
    rb2 = module * zr * np.cos(alpha) / 2
    ra1 = tip_radius1 if tip_radius1 is not None else tip_radius(module, z1, x1, a1)
    ra2 = tip_radius2 if tip_radius2 is not None else tip_radius(module, z2, x2, a1)
    if ra1 <= rb1 or ra2 <= rb2:
        return None

    alpha_a1 = np.arccos(rb1 / ra1)
    alpha_a2 = np.arccos(rb2 / ra2)
    ratio = np.cos(alpha_a1) / np.cos(alpha_a2)
    if ratio >= 1.0:
        return None
    theta1 = np.arcsin(min(np.sqrt((1 - ratio ** 2) / (1 - (z1 / zr) ** 2)), 1.0))
    theta2 = np.arcsin(min(np.sqrt((1 / ratio ** 2 - 1) / ((zr / z1) ** 2 - 1)), 1.0))
    inv_w = inv(alpha_w)
    return float(theta1 + inv(alpha_a1) - inv_w - zr / z1 * (theta2 + inv(alpha_a2) - inv_w))


def radial_assembly_interference(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    a1: float = 1.0,
    tip_radius1: Optional[float] = None,
    tip_radius2: Optional[float] = None,
    a2: Optional[float] = None,
) -> List[str]:
    """Check whether an internal pair can be assembled radially.

    ``a1`` and ``a2`` are the addendum factors of gear 1 and gear 2
    (``a2 = None``: the gear 1 value); they give the nominal tip radii.

    Returns a warning when :func:`trimming_margin` is negative.  Trimming
    interference does not affect the running mesh: the pair still works when it
    is assembled axially, so this is a caution about assembly only.  The
    warning names the smallest ring tooth number (same profile shifts and tip
    radius of the pinion) that would allow radial assembly.

    Returns:
        Human readable warnings; empty for an external pair or when the pair
        can be assembled radially.
    """

    a2 = a1 if a2 is None else a2
    if tip_radius1 is None:
        tip_radius1 = tip_radius(module, z1, x1, a1)
    if tip_radius2 is None:
        tip_radius2 = tip_radius(module, z2, x2, a2)
    margin = trimming_margin(module, z1, z2, x1, x2, alpha_deg, a1, tip_radius1, tip_radius2)
    if margin is None or margin >= 0:
        return []

    labels = ("gear 1", "gear 2")
    ring_addendum = a2
    if z1 < 0:  # put the pinion first
        z1, z2, x1, x2 = z2, z1, x2, x1
        tip_radius1, tip_radius2 = tip_radius2, tip_radius1
        labels = labels[::-1]
        ring_addendum = a1

    remedy = "use more ring teeth"
    for teeth in range(abs(z2) + 1, abs(z2) + 201):
        try:
            # The ring tip radius follows its tooth number, so the given ring tip is not reused.
            m = trimming_margin(module, z1, -teeth, x1, x2, alpha_deg, a1, tip_radius1,
                                tip_radius(module, -teeth, x2, ring_addendum))
        except ValueError:
            continue
        if m is not None and m >= 0:
            remedy = f"use at least {teeth} ring teeth (same profile shifts)"
            break

    return [
        f"Trimming interference: the pinion ({labels[0]}) cannot be put into or taken out of "
        f"the ring gear ({labels[1]}) in the radial direction (margin {margin:.4f} rad < 0); "
        f"assemble the pair axially. The running mesh is not affected. For radial assembly "
        f"{remedy}; a negative ring profile shift (larger ring tip circle) or a smaller pinion "
        f"tip also helps."
    ]


def root_radius(module: float, teeth: int, profile_shift: float, dedendum: float) -> float:
    """Root radius (always positive), signed convention for internal gears.

    For an internal gear (``teeth < 0``) the root circle is the *outer* circle of
    the ring: ``m * (|z|/2 + d - x)``.
    """

    if teeth > 0:
        return module * (teeth / 2 - dedendum + profile_shift)
    return module * (abs(teeth) / 2 + dedendum - profile_shift)


def tip_root_clearance(
    module: float,
    z1: int,
    z2: int,
    x1: float,
    x2: float,
    alpha_deg: float,
    a1: float = 1.0,
    d1: float = 1.25,
    tip_radius1: Optional[float] = None,
    tip_radius2: Optional[float] = None,
    root_radius1: Optional[float] = None,
    root_radius2: Optional[float] = None,
    backlash_factor: float = 0.0,
    a2: Optional[float] = None,
    d2: Optional[float] = None,
) -> Tuple[Tuple[float, float], List[str]]:
    """Radial clearance between each tip and the mating root circle.

    At the operating centre distance ``a_w`` the tip of gear 1 and the root of
    gear 2 lie on the line of centres, so the clearance is
    ``a_w - r_a1 - r_f2`` for an external pair and ``r_f2 - a_w - r_a1`` for a
    pinion in a ring gear (and the same with the gears swapped).  It is
    ``(d - a) * m`` for a pair without profile shift and shrinks by
    ``(x1 + x2 - y) * m`` with profile shift (see :func:`tip_shortening_factor`).
    A negative clearance means the tip cuts into the mating root.

    Uses the signed convention of :func:`calculate_contact_ratio`; ``a1`` and
    ``d1`` are the addendum and dedendum factors of gear 1, ``a2`` and ``d2``
    those of gear 2 (``None``: the gear 1 values), and the tip radii default to
    the nominal ones.  ``root_radius1`` / ``root_radius2`` are the
    radii of the bottom of the tooth space as drawn (external gears), when a
    fillet raised it above the nominal root circle.  The nominal root circles
    follow the generating profile shift (:func:`generating_shift`) of the
    backlash factor ``backlash_factor``.

    Returns:
        ``((clearance at gear 2's root, clearance at gear 1's root), warnings)``
        in mm, with a warning for each negative clearance.
    """

    alpha = np.deg2rad(alpha_deg)
    alpha_w = calculate_operating_pressure_angle(z1, z2, x1, x2, alpha_deg)
    centre = abs(module * (z1 + z2) / 2 * np.cos(alpha) / np.cos(alpha_w))
    ra1 = tip_radius1 if tip_radius1 is not None else tip_radius(module, z1, x1, a1)
    a2 = a1 if a2 is None else a2
    d2 = d1 if d2 is None else d2
    ra2 = tip_radius2 if tip_radius2 is not None else tip_radius(module, z2, x2, a2)
    xe1, xe2 = (generating_shift(x, backlash_factor, alpha_deg) for x in (x1, x2))
    rf1 = root_radius1 if root_radius1 is not None else root_radius(module, z1, xe1, d1)
    rf2 = root_radius2 if root_radius2 is not None else root_radius(module, z2, xe2, d2)

    def clearance(tip_teeth, ra, root_teeth, rf):
        if tip_teeth > 0 and root_teeth > 0:
            return centre - ra - rf
        if tip_teeth > 0:  # pinion tip in the ring root (outer circle)
            return rf - centre - ra
        return ra - centre - rf  # ring tip (inner circle) over the pinion root

    values = (clearance(z1, ra1, z2, rf2), clearance(z2, ra2, z1, rf1))
    warnings: List[str] = []
    for (tip_label, root_label), value in zip((("gear 1", "gear 2"), ("gear 2", "gear 1")), values, strict=True):
        if value < -1e-9:
            warnings.append(
                f"Tip interference: the tip of {tip_label} reaches {-value:.4f} mm past the root "
                f"circle of {root_label} (clearance {value:.4f} mm < 0). Switch on tip shortening, "
                f"reduce the addendum or the profile shifts, or increase the dedendum."
            )
    return (float(values[0]), float(values[1])), warnings


def contact_ratio_cautions(nominal: float, drawn: Optional[float]) -> List[str]:
    """Cautions for a contact ratio below 1 (no continuous contact)."""

    if nominal < 1.0:
        return [
            f"The contact ratio {nominal:.4f} is below 1: one pair of teeth leaves the mesh before "
            f"the next one engages, so the motion is not transmitted smoothly. Use more teeth, a "
            f"larger addendum or a smaller pressure angle."
        ]
    if drawn is not None and drawn < 1.0:
        return [
            f"The contact ratio over the drawn involute flanks is {drawn:.4f}, below 1 (nominal "
            f"{nominal:.4f}): the involute contact is not continuous. Reduce the undercut (positive "
            f"profile shift on the small gear) or the tip rounds."
        ]
    return []


def fit_tooth_tip(
    teeth: int,
    pressure_angle_deg: float,
    profile_shift: float,
    backlash_factor: float,
    addendum_factor: float,
    tooth_edge_radius: float,
) -> Tuple[float, float, List[str]]:
    """Make the tooth tip geometrically feasible (all values in module units).

    The tip round (radius ``e``) touches the tip circle and the involute flank.
    Its centre must not pass the tooth centre line, otherwise the two flanks'
    rounds overlap and the outline folds over.

    * If the round does not fit, its radius is reduced until the two rounds
      meet on the centre line.
    * If even a sharp tip (``e = 0``) would pass the centre line, the tooth is
      pointed: the tip circle is reduced to where the two flanks meet and the
      round is removed.

    Returns:
        ``(addendum_factor, tooth_edge_radius, notes)`` with the possibly
        reduced values and human readable notes describing any change.

    Raises:
        ValueError: If the tooth has no thickness even on the base circle.
    """

    alpha = np.deg2rad(pressure_angle_deg)
    z = float(teeth)
    rb = z * np.cos(alpha) / 2
    start = (
        alpha + np.pi / (2 * z) + backlash_factor / (z * np.cos(alpha))
        - (1 + 2 * profile_shift / z) * np.tan(alpha)
    )
    mid = np.pi / z
    ra = z / 2 + profile_shift + addendum_factor
    notes: List[str] = []

    if start >= mid:
        raise ValueError("The tooth has no thickness on the base circle; "
                         "check the profile shift and backlash.")

    def centre_angle(rho, tip):
        rc = tip - rho
        if rc <= rb:
            return start + rho / rb
        return start + np.sqrt((rc / rb) ** 2 - 1) - np.arccos(rb / rc) + rho / rb

    if centre_angle(tooth_edge_radius, ra) <= mid:
        return addendum_factor, tooth_edge_radius, notes

    if centre_angle(0.0, ra) <= mid:
        rho = brentq(lambda r: centre_angle(r, ra) - mid, 0.0, tooth_edge_radius, xtol=1e-14)
        notes.append(
            f"Tip round too large for the narrow tooth tip: e reduced from "
            f"{tooth_edge_radius:g} to {rho:.4f} (x m)."
        )
        return addendum_factor, float(rho), notes

    # Pointed tooth: top the tip circle where the flanks meet.
    inv_tip = mid - start
    alpha_tip = brentq(lambda a: inv(a) - inv_tip, 1e-12, np.pi / 2 - 1e-9, xtol=1e-15)
    ra_new = rb / np.cos(alpha_tip)
    new_addendum = ra_new - z / 2 - profile_shift
    notes.append(
        f"Tooth tip is pointed: addendum reduced from {addendum_factor:g} to "
        f"{new_addendum:.4f} (x m) and the tip round removed."
    )
    return float(new_addendum), 0.0, notes


def ring_tip_round(teeth: int, pressure_angle_deg: float, profile_shift: float, backlash_factor: float,
                   dedendum_factor: float, tip_radius: float) -> Optional[Tuple[float, float]]:
    """Tip round of a ring tooth: ``(roll, centre)`` of the arc of radius ``tip_radius`` tangent to
    the ring's tip circle and its involute (ISO 21771-1, Annex A.3.1).

    The other arguments are those of the ring's complement (:func:`handle_internal_gear_parameters`,
    :func:`apply_tool_infeed`), lengths x m.  ``roll`` is ``tan(alpha)`` of the involute where the
    arc leaves it, the ring's tip form circle, and ``centre`` the polar angle of the arc's centre
    from the middle of the ring tooth: negative when the arcs of the two flanks overlap.  Without
    a radius the involute ends at the tip circle.  ``None`` when the tip circle lies so far inside
    the base circle that the arc meets no involute.
    """

    alpha = np.deg2rad(pressure_angle_deg)
    z = float(teeth)
    rb = z * np.cos(alpha) / 2
    start = (alpha + np.pi / (2 * z) + backlash_factor / (z * np.cos(alpha))
             - (1 + 2 * profile_shift / z) * np.tan(alpha))
    r_centre = z / 2 + profile_shift - dedendum_factor + tip_radius
    if r_centre <= rb:
        return None
    # The centre lies on the involute's normal, tip_radius beyond the flank.
    unwound = np.sqrt((r_centre / rb) ** 2 - 1)
    roll = unwound - tip_radius / rb
    if roll < 0:
        return None
    return float(roll), float(start + roll - np.arctan(unwound))


def fit_ring_tip(teeth: int, pressure_angle_deg: float, profile_shift: float, backlash_factor: float,
                 dedendum_factor: float, tip_radius: float
                 ) -> Tuple[float, Optional[Tuple[float, float]], List[str]]:
    """The tip round of a ring tooth that fits: ``(tip_radius, (roll, centre), notes)``.

    A round too large for the tooth tip is reduced until the two rounds meet in the middle of
    the tooth, and a note says so.  The arguments are those of :func:`ring_tip_round`; its
    ``None`` (a tip circle inside the base circle) is passed on.

    Raises:
        ValueError: If the two flanks meet before the tip circle (the tooth is pointed).
    """

    def fitted(radius):
        return ring_tip_round(teeth, pressure_angle_deg, profile_shift, backlash_factor,
                              dedendum_factor, radius)

    found = fitted(tip_radius)
    if found is None or found[1] >= 0:
        return tip_radius, found, []
    sharp = fitted(0.0)
    if sharp is None:
        return tip_radius, None, []
    if sharp[1] < 0:
        raise ValueError(
            "The ring tooth would be pointed: its flanks meet before the tip circle. Reduce the "
            "addendum a or the profile shift of the internal gear.")
    limit = float(brentq(lambda r: fitted(r)[1], 0.0, tip_radius, xtol=1e-14))
    return limit, (fitted(limit)[0], 0.0), [
        f"Tip round too large for the ring tooth tip: e reduced from {tip_radius:g} to {limit:.4f} (x m), "
        "the largest that fits."]


def max_rack_tip_radius(pressure_angle_deg: float, backlash_factor: float,
                        dedendum_factor: float) -> float:
    """Largest tip radius (in module units) that fits on the tip of the rack.

    The rack (hob) that cuts the root has the addendum ``d`` and a tooth that is
    ``b`` thicker than nominal.  The geometry generator gives the backlash as tool
    infeed (:func:`apply_tool_infeed`), so it calls this with the standard rack,
    ``b = 0``.  The tip round of radius ``c`` touches the rack tip line and both
    flanks.  The two rounds of one rack tooth meet on its centre line when

        c = (pi/2 * cos(alpha) - 2 d sin(alpha) + b) / (2 (1 - sin(alpha)))

    This does not depend on the tooth number or the profile shift.  A larger
    ``c`` makes the two root fillets of a tooth space cross before the space
    centre line (issue #14).  A negative value means that the rack tooth is
    pointed even with a sharp tip.
    """

    alpha = np.deg2rad(pressure_angle_deg)
    return float((np.pi / 2 * np.cos(alpha) - 2 * dedendum_factor * np.sin(alpha) + backlash_factor)
                 / (2 * (1 - np.sin(alpha))))


def fit_rack_tip(
    pressure_angle_deg: float,
    backlash_factor: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    internal: bool = False,
) -> Tuple[float, List[str]]:
    """Reduce a rack tip radius that does not fit on the rack tooth tip.

    Arguments are in module units and use the values of the gear being cut
    (for an internal gear: of its complement, see
    :func:`handle_internal_gear_parameters`, where ``hob_edge_radius`` is the
    ring's tip round ``e``).

    Returns:
        ``(hob_edge_radius, notes)`` with the possibly reduced radius.  When it
        is reduced, the two root fillets meet on the space centre line (full
        round root) and a note says so.

    Raises:
        ValueError: If even a sharp rack tip does not fit (the rack tooth is
            pointed: dedendum too large for the pressure angle).
    """

    limit = max_rack_tip_radius(pressure_angle_deg, backlash_factor, dedendum_factor)
    if limit < 0:
        what = "addendum a" if internal else "dedendum d"
        raise ValueError(
            f"The cutting rack would be pointed: the {what} is too large for a pressure angle "
            f"of {pressure_angle_deg:g} degrees. Reduce the {what} or the pressure angle."
        )
    if hob_edge_radius <= limit:
        return hob_edge_radius, []
    if internal:
        note = (f"Tip round too large for the ring tooth tip: e reduced from {hob_edge_radius:g} "
                f"to {limit:.4f} (x m), the largest that fits.")
    else:
        note = (f"Hob edge radius too large for the rack tooth tip: c reduced from "
                f"{hob_edge_radius:g} to {limit:.4f} (x m); the two root fillets now meet on "
                f"the space centre line (full round root).")
    return limit, [note]


def tool_infeed(backlash_factor: float, pressure_angle_deg: float) -> float:
    """Radial tool infeed (x m) that thins each flank by ``b m / 2`` normal to it.

    ISO 21771-1 (9.5, 9.6, 10.1): the backlash comes from the generating tool
    moving in by ``b m / (2 sin(alpha))``.  The tool is the standard basic rack,
    so the flanks are the thinned ones and the root circle moves in by the same
    amount; the tip circle stays where the profile shift ``x`` puts it.
    """

    return float(backlash_factor / (2 * np.sin(np.deg2rad(pressure_angle_deg))))


def generating_shift(profile_shift: float, backlash_factor: float,
                     pressure_angle_deg: float) -> float:
    """Generating profile shift ``x_E`` (ISO 21771-1, 9.5) of a gear thinned by ``b``.

    Signed convention: for an internal gear (``z < 0``, ``x`` as entered) the
    same formula moves the ring's root circle outward.
    """

    return float(profile_shift - tool_infeed(backlash_factor, pressure_angle_deg))


def apply_tool_infeed(
    external: bool,
    profile_shift: float,
    backlash_factor: float,
    addendum_factor: float,
    dedendum_factor: float,
    pressure_angle_deg: float,
) -> Tuple[float, float, float, float]:
    """Express the backlash as tool infeed in the calculation values of a tooth.

    Arguments are the values returned by :func:`handle_internal_gear_parameters`
    (for a ring gear: of its complement).  Returns ``(shift, backlash, addendum,
    dedendum)`` with the generating profile shift, no backlash left on the rack
    and the addendum (external) or dedendum (complement) changed so that the
    tip circle (external) or the ring's tip circle stays where it was.  The
    involute flank is unchanged; only the root circle and the rack fillet move.
    """

    delta = tool_infeed(backlash_factor, pressure_angle_deg)
    shift = profile_shift - delta
    if external:
        addendum_factor += delta
    else:
        dedendum_factor -= delta
    return float(shift), 0.0, float(addendum_factor), float(dedendum_factor)


def handle_internal_gear_parameters(
    teeth: int,
    profile_shift: float,
    backlash_factor: float,
    addendum_factor: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    tooth_edge_radius: float,
) -> Tuple[int, float, float, float, float, float, float]:
    """Normalize the sign conventions for internal gears."""

    if teeth < 0:
        teeth, profile_shift, backlash_factor = -teeth, -profile_shift, -backlash_factor
        addendum_factor, dedendum_factor = dedendum_factor, addendum_factor
        hob_edge_radius, tooth_edge_radius = tooth_edge_radius, hob_edge_radius
    return (
        int(teeth),
        float(profile_shift),
        float(backlash_factor),
        float(addendum_factor),
        float(dedendum_factor),
        float(hob_edge_radius),
        float(tooth_edge_radius),
    )


def calculate_gear_parameters(
    module: float,
    teeth: int,
    pressure_angle_deg: float,
    profile_shift: float,
    backlash_factor: float,
    addendum_factor: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    tooth_edge_radius: float,
) -> Tuple[float, float, float, float, float, float, float, float, float]:
    """Derive the angular parameters used to build the tooth profile."""

    base_pressure_angle = np.deg2rad(pressure_angle_deg)
    tooth_center_angle = np.pi / teeth
    half_tooth_center_angle = tooth_center_angle / 2
    pitch_angle = FULL_TURN / teeth
    mid_tooth_angle = tooth_center_angle
    involute_start_angle = (
        base_pressure_angle
        + half_tooth_center_angle
        + backlash_factor / (teeth * np.cos(base_pressure_angle))
        - (1 + 2 * profile_shift / teeth) * np.sin(base_pressure_angle) / np.cos(base_pressure_angle)
    )
    involute_theta_start = np.tan(base_pressure_angle) + 2 * (
        hob_edge_radius * (1 - np.sin(base_pressure_angle)) + profile_shift - dedendum_factor
    ) / (teeth * np.cos(base_pressure_angle) * np.sin(base_pressure_angle))

    sqrt_val_ie = ((teeth + 2 * (profile_shift + addendum_factor - tooth_edge_radius)) / (teeth * np.cos(base_pressure_angle)))**2 - 1
    sqrt_val_ie = max(sqrt_val_ie, 0)
    involute_theta_end = 2 * tooth_edge_radius / (teeth * np.cos(base_pressure_angle)) + np.sqrt(sqrt_val_ie)

    sqrt_val_ae = ((teeth + 2 * (profile_shift + addendum_factor - tooth_edge_radius)) / (teeth * np.cos(base_pressure_angle)))**2 - 1
    sqrt_val_ae = max(sqrt_val_ae, 0)
    edge_angle = involute_start_angle + involute_theta_end - np.arctan(np.sqrt(sqrt_val_ae))

    # A tip round that does not fit (edge_angle > mid_tooth_angle) is resolved
    # beforehand by fit_tooth_tip().

    alignment_angle = RIGHT_ANGLE - tooth_center_angle

    return (
        float(base_pressure_angle),
        float(mid_tooth_angle),
        float(involute_start_angle),
        float(involute_theta_start),
        float(involute_theta_end),
        float(edge_angle),
        float(tooth_edge_radius),
        float(pitch_angle),
        float(alignment_angle),
    )



def get_involute_coords(
    theta_values: np.ndarray,
    module: float,
    teeth: int,
    base_angle: float,
    start_angle: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate the coordinates of points on the involute curve."""
    radius = 0.5 * module * teeth * np.cos(base_angle) * np.sqrt(1 + theta_values**2)
    angle = start_angle + theta_values - np.arctan(theta_values)
    x_coords = radius * np.cos(angle)
    y_coords = radius * np.sin(angle)
    return x_coords, y_coords


def get_trochoid_coords(
    theta_values: np.ndarray,
    module: float,
    teeth: int,
    profile_shift: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    alpha_transition: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Calculate the coordinates of points on the trochoid root curve."""
    denominator = module * (dedendum_factor - profile_shift - hob_edge_radius)
    if hob_edge_radius != 0 and denominator == 0:
        theta_s = np.full_like(theta_values, np.pi / 2)
    elif denominator != 0:
        theta_s = np.arctan((module * teeth * theta_values / 2) / denominator)
    else:
        theta_s = np.zeros_like(theta_values)

    common_factor = teeth / 2 + profile_shift - dedendum_factor + hob_edge_radius
    angle = theta_values + alpha_transition

    x_coords = module * (
        common_factor * np.cos(angle)
        + (teeth / 2) * theta_values * np.sin(angle)
        - hob_edge_radius * np.cos(theta_s + angle)
    )
    y_coords = module * (
        common_factor * np.sin(angle)
        - (teeth / 2) * theta_values * np.cos(angle)
        - hob_edge_radius * np.sin(theta_s + angle)
    )
    return x_coords, y_coords


def rack_tip_path(
    teeth: int,
    base_angle: float,
    profile_shift: float,
    backlash_factor: float,
    dedendum_factor: float,
    hob_edge_radius: float,
) -> Tuple[float, float]:
    """Path of the rack's tip round relative to the tooth it cuts.

    Arguments are the external (calculation) values of the tooth, as in
    :func:`handle_internal_gear_parameters`, with the hob edge radius already
    fitted by :func:`fit_rack_tip`.

    Returns ``(alpha_transition, theta_end)``: the polar angle where the
    trochoid (see :func:`get_trochoid_coords`) meets the root circle, and the
    trochoid parameter where it would join the involute tangentially (negative
    for an undercut tooth).
    """

    sin_a, cos_a = np.sin(base_angle), np.cos(base_angle)
    c, d, z = hob_edge_radius, dedendum_factor, teeth
    alpha_transition = (
        (2 * (c * (1 - sin_a) - d) * sin_a + backlash_factor) / (z * cos_a)
        - 2 * c * cos_a / z + np.pi / (2 * z)
    )
    theta_end = 2 * c * cos_a / z - 2 * (d - profile_shift - c * (1 - sin_a)) * cos_a / (z * sin_a)
    return float(alpha_transition), float(theta_end)


def rack_fillet_start(
    module: float,
    teeth: int,
    base_angle: float,
    profile_shift: float,
    backlash_factor: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    involute_start_angle: float,
    involute_theta_start: float,
) -> Tuple[float, float, float, bool]:
    """Where a rack-cut flank starts: the single place this is worked out.

    Arguments as in :func:`rack_tip_path`, plus the polar angle of the flank on
    the base circle and the roll parameter where the fillet would join the
    involute tangentially (from :func:`calculate_gear_parameters`, negative
    when the rack undercuts the tooth).

    Returns ``(involute_theta_start, alpha_transition, theta_end, undercut)``.
    Without undercut the inputs come back unchanged.  With undercut the flank
    starts where the path of the rack's tip round leaves the involute, on the
    flank's own branch above the base circle (issue #8), and ``theta_end`` is
    the trochoid parameter of that point.
    """

    alpha_transition, theta_end = rack_tip_path(
        teeth, base_angle, profile_shift, backlash_factor, dedendum_factor, hob_edge_radius)
    if involute_theta_start >= 0:
        return float(involute_theta_start), alpha_transition, theta_end, False
    theta_is, theta_end = solve_undercut_angles(
        module, teeth, base_angle, profile_shift, dedendum_factor, hob_edge_radius,
        involute_start_angle, alpha_transition, trochoid_end=theta_end,
    )
    return theta_is, alpha_transition, theta_end, True


def solve_undercut_angles(
    module: float,
    teeth: int,
    base_angle: float,
    profile_shift: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    involute_start_angle: float,
    alpha_transition: float,
    initial_guess: Optional[List[float]] = None,
    trochoid_end: Optional[float] = None,
) -> Tuple[float, float]:
    """
    Solve for the intersection point of involute and trochoid curves in case of an undercut.

    Returns the corrected involute start angle (theta_is) and trochoid end angle (theta_te).

    Without ``initial_guess`` the solve starts from the crossing found by
    sampling the trochoid up to ``trochoid_end`` (see ``find_undercut_crossing``)
    and returns the crossing on the flank's own branch of the involute
    (``theta_is > 0``).  A bare ``initial_guess`` can converge to the other
    branch below the base circle (issue #8).
    """

    crossing: Optional[Tuple[float, float]] = None
    if initial_guess is None and trochoid_end is None:
        raise ValueError("Give initial_guess or trochoid_end.")

    def equations(p):
        theta_i, theta_t = p

        # Involute coordinates for a single point
        x_i, y_i = get_involute_coords(
            np.array([theta_i]), module, teeth, base_angle, involute_start_angle
        )

        # Trochoid coordinates for a single point
        x_t, y_t = get_trochoid_coords(
            np.array([theta_t]), module, teeth, profile_shift, dedendum_factor, hob_edge_radius, alpha_transition
        )

        return (x_i[0] - x_t[0], y_i[0] - y_t[0])

    if initial_guess is None:
        crossing = find_undercut_crossing(
            module, teeth, base_angle, profile_shift, dedendum_factor, hob_edge_radius,
            involute_start_angle, alpha_transition, trochoid_end,
        )
        if crossing is None:
            raise RuntimeError("Undercut intersection could not be found: the path of the "
                               "rack's tip round does not cross the involute flank.")
        initial_guess = list(crossing)

    solution, _info, ier, message = fsolve(equations, initial_guess, full_output=True)
    if ier != 1:
        if crossing is None:
            raise RuntimeError(f"Undercut intersection could not be found: {message}")
        return crossing
    theta_is, theta_te = float(solution[0]), float(solution[1])
    if crossing is not None and (theta_is <= 0 or abs(theta_te - crossing[1]) > 1e-3):
        # The solve jumped to another intersection (e.g. the other branch of
        # the involute): keep the sampled crossing.
        return crossing

    return theta_is, theta_te


def find_undercut_crossing(
    module: float,
    teeth: int,
    base_angle: float,
    profile_shift: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    involute_start_angle: float,
    alpha_transition: float,
    trochoid_end: float,
    samples: int = 20001,
) -> Optional[Tuple[float, float]]:
    """Where the path of a rack's tip round leaves the involute flank (undercut).

    The trochoid is sampled from ``0`` to ``4 * trochoid_end`` (the uncorrected
    end parameter, negative for an undercut tooth).  The outermost point where
    it crosses the involute above the base circle, going from inside the tooth
    to the tooth space, is returned as ``(theta_is, theta_te)``: the roll
    parameter of the involute (``> 0``, on the flank's own branch) and the
    trochoid parameter.  ``None`` if the path does not cross the involute.
    """

    if trochoid_end >= 0:
        return None
    rb = 0.5 * module * teeth * np.cos(base_angle)
    t = np.linspace(0.0, 4 * trochoid_end, samples)
    x, y = get_trochoid_coords(t, module, teeth, profile_shift, dedendum_factor,
                               hob_edge_radius, alpha_transition)
    r = np.hypot(x, y)
    roll = np.sqrt(np.maximum((r / rb) ** 2 - 1, 0.0))
    # > 0 where the tip round's path lies inside the tooth (undercut).
    inside = np.arctan2(y, x) - (involute_start_angle + roll - np.arctan(roll))
    best: Optional[Tuple[float, float]] = None
    # Only the outer sample needs to lie above the base circle, so that a
    # crossing just above it (a barely undercut tooth) is not missed.
    for i in np.nonzero((r[1:] > rb) & (inside[:-1] > 0) & (inside[1:] <= 0))[0]:
        w = inside[i] / (inside[i] - inside[i + 1])
        theta_is = float(roll[i] + w * (roll[i + 1] - roll[i]))
        if best is None or theta_is > best[0]:
            best = (theta_is, float(t[i] + w * (t[i + 1] - t[i])))
    return best
