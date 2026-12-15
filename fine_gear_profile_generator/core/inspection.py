"""Inspection dimensions: span measurement and measurement over/between pins.

These are the numbers a drawing gives for checking the tooth thickness of a
spur gear:

* **Span measurement** ``W`` (base tangent length) over ``k`` teeth, measured
  with a disc micrometer.  External gears only: the anvils cannot reach across
  the teeth of an internal gear, so no span is given for a ring gear.
* **Measurement over pins** ``M`` for an external gear and **between pins** for
  an internal gear.  For a spur gear the measurement over two balls is the same
  as over two pins of the same diameter, so ``M`` serves for both.

All values follow the tooth thickness that FGPG draws: the profile shift ``x``
and the backlash factor ``b``.  ``b`` thins every tooth by ``b*m`` along the
line of action, i.e. by ``b*m/cos(alpha)`` on the reference circle, so the span
over ``k`` teeth is ``b*m`` smaller than the nominal value.

Internal gears use FGPG's signed convention (ISO 21771): ``z < 0`` and a ring
profile shift of ``+x`` here is ``-x`` in KHK and AGMA.  With this convention
the circular tooth thickness on the reference circle is
``s = m*(pi/2 + 2*x*tan(alpha)) - b*m/cos(alpha)`` for both kinds of gear.

Formulas: KHK, *Gear Technical Reference*, "Gear tooth thickness" (span
measurement over ``k`` teeth, ideal pin diameter, over-pin and between-pin
measurement), the same as in ISO 21771 and most gear handbooks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import gear_math
from .models import GearPairParameters, GearPairResult, GearProfileGeometry, Spline


INTERNAL_SPAN_NOTE = ("not applicable to an internal gear (the anvils cannot reach across "
                      "the teeth); use the measurement between pins")


def _check_inputs(module: float, teeth: int, alpha_deg: float) -> float:
    if module <= 0:
        raise ValueError("Module must be positive.")
    if teeth == 0:
        raise ValueError("Gear teeth count must be non-zero.")
    if not 0 < alpha_deg < 90:
        raise ValueError("Pressure angle must be between 0 and 90 degrees.")
    return float(np.deg2rad(alpha_deg))


def tooth_thickness(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                    backlash_factor: float = 0.0) -> float:
    """Circular tooth thickness on the reference circle (mm).

    Signed convention: for an internal gear (``teeth < 0``) this is the
    thickness of a ring tooth.
    """

    alpha = _check_inputs(module, teeth, alpha_deg)
    return float(module * (np.pi / 2 + 2 * profile_shift * np.tan(alpha))
                 - backlash_factor * module / np.cos(alpha))


def _space_half_angle(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                      backlash_factor: float) -> float:
    """Half the angle a tooth space spans on the reference circle (``e/d``)."""

    s = tooth_thickness(module, teeth, alpha_deg, profile_shift, backlash_factor)
    z = abs(teeth)
    return float((np.pi * module - s) / (module * z))


def span_teeth(teeth: int, alpha_deg: float, profile_shift: float) -> int:
    """Number of teeth ``k`` to span, so that the anvils touch near ``d + 2xm``.

    KHK: ``k_th = z*K(f) + 0.5`` with ``f = x/z`` and
    ``K(f) = (sec(a)*sqrt((1+2f)^2 - cos^2(a)) - inv(a) - 2f*tan(a)) / pi``;
    ``k`` is the nearest whole number, halves rounded down as in the usual
    tables (``z = 36`` at 20 deg gives ``k_th = 4.5`` and ``k = 4``), at least 1.
    External gears only.
    """

    if teeth <= 0:
        raise ValueError("Span measurement applies to external gears only.")
    alpha = np.deg2rad(alpha_deg)
    f = profile_shift / teeth
    # max(): when d + 2xm lies inside the base circle aim at the base circle.
    k_f = (np.sqrt(max((1 + 2 * f) ** 2 - np.cos(alpha) ** 2, 0.0)) / np.cos(alpha)
           - gear_math.inv(alpha) - 2 * f * np.tan(alpha)) / np.pi
    k_th = teeth * k_f + 0.5
    k = int(np.ceil(k_th - 0.5 - 1e-9))
    return int(min(max(k, 1), teeth - 1))


def span_measurement(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                     backlash_factor: float = 0.0, k: Optional[int] = None) -> float:
    """Span measurement (base tangent length) ``W`` over ``k`` teeth (mm).

    ``W = m*cos(a)*(pi*(k - 0.5) + z*inv(a)) + 2*x*m*sin(a) - b*m``.

    Raises:
        ValueError: For an internal gear, where span measurement does not apply.
    """

    alpha = _check_inputs(module, teeth, alpha_deg)
    if teeth < 0:
        raise ValueError("Span measurement does not apply to internal gears; "
                         "use the measurement between pins.")
    if k is None:
        k = span_teeth(teeth, alpha_deg, profile_shift)
    if not 1 <= k < teeth:
        raise ValueError(f"The number of teeth spanned must be between 1 and {teeth - 1}.")
    return float(module * np.cos(alpha) * (np.pi * (k - 0.5) + teeth * gear_math.inv(alpha))
                 + 2 * profile_shift * module * np.sin(alpha) - backlash_factor * module)


def ideal_pin_diameter(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                       backlash_factor: float = 0.0,
                       contact_diameter: Optional[float] = None) -> float:
    """Pin diameter that touches the flanks on the circle ``d + 2xm`` (mm).

    This is the "ideal" pin of KHK (on the reference circle for ``x = 0``).
    Signed convention for internal gears: the contact circle is
    ``|m*(z + 2x)|``.  ``contact_diameter`` asks for contact on another circle.
    """

    alpha = _check_inputs(module, teeth, alpha_deg)
    z = abs(teeth)
    db = module * z * np.cos(alpha)
    dc = abs(module * (teeth + 2 * profile_shift)) if contact_diameter is None else contact_diameter
    if dc <= db:
        raise ValueError("The circle d + 2xm lies inside the base circle; enter a pin diameter.")
    tan_c = np.sqrt((dc / db) ** 2 - 1)  # tan of the pressure angle at the contact
    eta = _space_half_angle(module, teeth, alpha_deg, profile_shift, backlash_factor)
    inv_a = gear_math.inv(alpha)
    if teeth > 0:
        phi = tan_c - inv_a + eta  # pressure angle at the pin centre
        diameter = db * (np.tan(phi) - tan_c)
    else:
        phi = tan_c - inv_a - eta
        diameter = db * (tan_c - np.tan(phi))
    if not 0 < phi < np.pi / 2 or diameter <= 0:
        raise ValueError("No ideal pin fits this tooth space; enter a pin diameter.")
    return float(diameter)


def _inverse_involute(value: float) -> float:
    # inv(phi) is monotonic; Newton from a safe start (cube-root estimate).
    phi = min((3 * value) ** (1 / 3), 1.5)
    for _ in range(60):
        step = (gear_math.inv(phi) - value) / np.tan(phi) ** 2
        phi -= step
        phi = min(max(phi, 1e-9), np.pi / 2 - 1e-9)
        if abs(step) < 1e-15:
            break
    return float(phi)


def pin_centre_angle(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                     backlash_factor: float, pin_diameter: float) -> float:
    """Pressure angle ``phi`` at the pin centre (radians).

    External: ``inv(phi) = inv(a) + dp/db - e/d``.  Internal:
    ``inv(phi) = inv(a) + e/d - dp/db`` (``e`` = space width on the reference
    circle, ``d``/``db`` = reference and base diameter).
    """

    alpha = _check_inputs(module, teeth, alpha_deg)
    if pin_diameter <= 0:
        raise ValueError("Pin diameter must be positive.")
    db = module * abs(teeth) * np.cos(alpha)
    eta = _space_half_angle(module, teeth, alpha_deg, profile_shift, backlash_factor)
    sign = 1 if teeth > 0 else -1
    value = gear_math.inv(alpha) + sign * (pin_diameter / db - eta)
    if value <= 0:
        size = "small" if teeth > 0 else "large"
        raise ValueError(f"dp={pin_diameter:.4f} is too {size}: its centre would lie inside "
                         f"the base circle, below the involute flanks.")
    return _inverse_involute(value)


def pin_measurement(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                    backlash_factor: float, pin_diameter: float) -> float:
    """Measurement over two pins (external) or between two pins (internal), mm.

    Even ``z``: ``M = db/cos(phi) +/- dp``; odd ``z``:
    ``M = db*cos(90deg/z)/cos(phi) +/- dp`` (``+`` external, ``-`` internal).
    """

    phi = pin_centre_angle(module, teeth, alpha_deg, profile_shift, backlash_factor, pin_diameter)
    z = abs(teeth)
    db = module * z * np.cos(np.deg2rad(alpha_deg))
    centres = db / np.cos(phi) * (1.0 if z % 2 == 0 else np.cos(np.pi / (2 * z)))
    return float(centres + pin_diameter if teeth > 0 else centres - pin_diameter)


@dataclass
class SpanResult:
    """Span measurement of one external gear."""

    teeth_spanned: int
    span: float  # W, mm
    contact_diameter: float  # where the anvils touch the flanks, mm


@dataclass
class PinResult:
    """Measurement over (external) or between (internal) pins of one gear."""

    pin_diameter: float  # mm
    ideal: bool  # True when the ideal pin diameter was used
    measurement: float  # M, mm
    contact_diameter: float  # where the pins touch the flanks, mm
    between_pins: bool  # True for an internal gear


@dataclass
class InspectionDimensions:
    """Inspection dimensions of one gear, as FGPG draws it."""

    teeth: int  # signed: negative for an internal gear
    tooth_thickness: float  # circular, on the reference circle, mm
    span: Optional[SpanResult]
    pins: Optional[PinResult]
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        """Values for the run record (lengths in mm)."""

        values: Dict[str, object] = {
            "tooth_thickness_mm": self.tooth_thickness,
            "span_teeth_k": self.span.teeth_spanned if self.span else None,
            "span_W_mm": self.span.span if self.span else None,
            "span_note": INTERNAL_SPAN_NOTE if self.teeth < 0 else None,
            "pin_diameter_mm": self.pins.pin_diameter if self.pins else None,
            "pin_diameter_ideal": self.pins.ideal if self.pins else None,
            "pin_measurement": (None if self.pins is None
                                else "between pins" if self.pins.between_pins else "over pins"),
            "pin_M_mm": self.pins.measurement if self.pins else None,
            "notes": list(self.notes),
        }
        return values

    def summary_lines(self, label: str) -> List[str]:
        """Short text lines for the console and the GUI."""

        lines = []
        if self.teeth < 0:
            lines.append(f"{label} span W : {INTERNAL_SPAN_NOTE}")
        if self.span is not None:
            lines.append(f"{label} span W (k={self.span.teeth_spanned}) : {self.span.span:.4f} mm")
        if self.pins is not None:
            kind = "between pins" if self.pins.between_pins else "over pins"
            which = " (ideal)" if self.pins.ideal else ""
            lines.append(f"{label} M {kind}, dp={self.pins.pin_diameter:.4f}{which} : "
                         f"{self.pins.measurement:.4f} mm")
        return lines


def _involute_roll_range(profile_geometry: GearProfileGeometry, params: GearPairParameters,
                         gear_type: str) -> Tuple[float, float]:
    """Roll parameters ``tan(alpha_y)`` where the drawn involute flank starts and ends.

    Read from the generated outline, so the root fillet, undercut and any tip
    change are taken into account.  For an internal gear the outline is the
    complementary external tooth, whose flank is the ring's flank.
    """

    spec = params.driver if gear_type == 'driver' else params.driven
    zc, xc, bc, _, dc, cc, _ = gear_math.handle_internal_gear_parameters(
        spec.teeth, spec.profile_shift, params.backlash_factor, params.addendum_factor,
        params.dedendum_factor, params.hob_edge_radius, params.tooth_edge_radius,
    )
    alpha = np.deg2rad(params.pressure_angle_deg)
    rb = params.module * zc * np.cos(alpha) / 2
    # Polar angle of the flank on the base circle (the tooth space is centred on
    # the x axis), the same expression the geometry generator uses.
    start = (alpha + np.pi / (2 * zc) + bc / (zc * np.cos(alpha))
             - (1 + 2 * xc / zc) * np.tan(alpha))
    rolls = []
    profile = profile_geometry.profile
    for element in getattr(profile, "elements", []):
        if not isinstance(element, Spline):
            continue
        for x, y in element.vertices:
            r = np.hypot(x, y)
            if r < rb * (1 - 1e-12) or y <= 0:
                continue
            roll = np.sqrt(max((r / rb) ** 2 - 1, 0.0))
            if abs(np.arctan2(y, x) - (start + roll - np.arctan(roll))) < 1e-9:
                rolls.append(roll)
    if not rolls:
        raise ValueError("No involute flank found in the tooth outline.")
    low = float(min(rolls))
    if spec.teeth < 0 or params.fillet_method_for(gear_type) == 'rack_trochoid':
        # Undercut by a rack: the flank starts where the path of the rack's tip
        # round crosses the involute.  Computed here rather than read from the
        # outline, because the outline of a strongly undercut tooth can follow
        # the wrong branch of the involute below this point.
        low = max(low, _rack_undercut_roll(params.module, params.pressure_angle_deg,
                                           zc, xc, bc, dc, cc))
    return low, float(max(rolls))


def _rack_undercut_roll(module: float, alpha_deg: float, zc: int, xc: float, bc: float,
                        dc: float, cc: float) -> float:
    """Roll parameter where a rack-cut flank leaves the undercut (0 if not undercut).

    Arguments are the external (calculation) values of the tooth: tooth number,
    profile shift, backlash factor, dedendum factor and hob edge radius factor.
    """

    alpha = np.deg2rad(alpha_deg)
    sin_a, cos_a = np.sin(alpha), np.cos(alpha)
    # Same rack path as the geometry generator (rack_trochoid branch).
    transition = ((2 * (cc * (1 - sin_a) - dc) * sin_a + bc) / (zc * cos_a)
                  - 2 * cc * cos_a / zc + np.pi / (2 * zc))
    theta_end = (2 * cc * cos_a / zc
                 - 2 * (dc - xc - cc * (1 - sin_a)) * cos_a / (zc * sin_a))
    if theta_end >= 0:
        return 0.0
    m = module
    rb = m * zc * cos_a / 2
    start = alpha + np.pi / (2 * zc) + bc / (zc * cos_a) - (1 + 2 * xc / zc) * np.tan(alpha)
    t = np.linspace(0.0, 4 * theta_end, 20001)
    x, y = gear_math.get_trochoid_coords(t, m, zc, xc, dc, cc, transition)
    r = np.hypot(x, y)
    roll = np.sqrt(np.maximum((r / rb) ** 2 - 1, 0.0))
    # > 0 where the tip round's path lies inside the tooth (undercut).
    inside = np.arctan2(y, x) - (start + roll - np.arctan(roll))
    crossing = 0.0
    for i in np.nonzero((r[:-1] > rb) & (r[1:] > rb) & (inside[:-1] > 0) & (inside[1:] <= 0))[0]:
        w = inside[i] / (inside[i] - inside[i + 1])
        crossing = max(crossing, float(roll[i] + w * (roll[i + 1] - roll[i])))
    return crossing


def inspect_gear(
    params: GearPairParameters,
    gear_type: str,
    geometry: GearProfileGeometry,
    pin_diameter: Optional[float] = None,
    teeth_spanned: Optional[int] = None,
) -> InspectionDimensions:
    """Inspection dimensions of gear 1 (``'driver'``) or gear 2 (``'driven'``).

    Args:
        geometry: The gear's generated geometry (``GearPairResult.gear1``/``gear2``).
        pin_diameter: Pin (or ball) diameter in mm; ``None`` uses the ideal pin.
        teeth_spanned: ``k`` for the span measurement; ``None`` picks it.

    Each value is checked against the drawn outline: the anvils and pins must
    touch the involute flank (not the root fillet or the tip round), a pin must
    not sit on the root, and it must stand out past the tip circle so that it
    can be measured.  Problems are reported in ``notes``.
    """

    spec = params.driver if gear_type == 'driver' else params.driven
    m, z, x, b = params.module, spec.teeth, spec.profile_shift, params.backlash_factor
    alpha_deg = params.pressure_angle_deg
    alpha = np.deg2rad(alpha_deg)
    zabs = abs(z)
    rb = m * zabs * np.cos(alpha) / 2
    db = 2 * rb
    notes: List[str] = []

    thickness = tooth_thickness(m, z, alpha_deg, x, b)
    roll_lo, roll_hi = _involute_roll_range(geometry, params, gear_type)

    def on_flank(roll: float) -> bool:
        return roll_lo - 1e-9 <= roll <= roll_hi + 1e-9

    def diameter_at(roll: float) -> float:
        return float(db * np.sqrt(1 + roll ** 2))

    # Span measurement (external gears only).
    span: Optional[SpanResult] = None
    if z > 0:
        def span_for(k: int) -> Tuple[float, float]:
            w = span_measurement(m, z, alpha_deg, x, b, k)
            return w, w / db  # anvils touch where the roll length is W/2

        if teeth_spanned is not None:
            k = int(teeth_spanned)
            w, roll = span_for(k)
            if not on_flank(roll):
                notes.append(f"Span over k={k}: the anvils touch outside the involute flank "
                             f"(at d = {diameter_at(roll):.4f}); choose another k.")
            span = SpanResult(k, w, diameter_at(roll))
        else:
            k = span_teeth(z, alpha_deg, x)
            w, roll = span_for(k)
            if not on_flank(roll):
                middle = (roll_lo + roll_hi) / 2
                fits = [(abs(span_for(j)[1] - middle), j) for j in range(1, z)
                        if on_flank(span_for(j)[1])]
                if fits:
                    k = min(fits)[1]
                    w, roll = span_for(k)
                else:
                    notes.append("Span measurement: no number of teeth k lets the anvils touch "
                                 "the involute flank; use the measurement over pins.")
                    k = 0
            if k:
                span = SpanResult(k, w, diameter_at(roll))

    # Measurement over / between pins.
    pins: Optional[PinResult] = None
    ideal = pin_diameter is None
    try:
        if not ideal:
            dp = float(pin_diameter)
        elif abs(m * (z + 2 * x)) > db * (1 + 1e-9):
            dp = ideal_pin_diameter(m, z, alpha_deg, x, b)
        else:
            # d + 2xm lies inside the base circle: touch the middle of the flank.
            middle = diameter_at((roll_lo + roll_hi) / 2)
            dp = ideal_pin_diameter(m, z, alpha_deg, x, b, contact_diameter=middle)
            notes.append(f"The circle d + 2xm lies inside the base circle, so the pin is sized "
                         f"to touch the middle of the involute flank (d = {middle:.4f}).")
        measurement = pin_measurement(m, z, alpha_deg, x, b, dp)
        phi = pin_centre_angle(m, z, alpha_deg, x, b, dp)
    except ValueError as exc:
        notes.append(f"Pin measurement: {exc}")
    else:
        centre_r = rb / np.cos(phi)
        roll = np.tan(phi) - dp / db if z > 0 else np.tan(phi) + dp / db
        pins = PinResult(dp, ideal, measurement, diameter_at(roll), z < 0)
        zc, xc, _, _, dc, *_ = gear_math.handle_internal_gear_parameters(
            z, x, b, params.addendum_factor, params.dedendum_factor,
            params.hob_edge_radius, params.tooth_edge_radius,
        )
        root_calc = m * (zc / 2 - dc + xc)  # external root / ring tip (inner)
        tip_calc = geometry.profile.tip_radius  # external tip / ring root (outer)
        if tip_calc is None:
            tip_calc = gear_math.tip_radius(m, zc, xc, params.addendum_factor)
        if roll < 0 or not on_flank(roll):
            notes.append(f"Pin dp={dp:.4f}: it touches outside the involute flank "
                         f"(at d = {diameter_at(max(roll, 0.0)):.4f}); choose another pin size.")
        if z > 0:
            if centre_r - dp / 2 < root_calc - 1e-9:
                notes.append(f"Pin dp={dp:.4f}: it reaches the root circle; use a smaller pin.")
            if centre_r + dp / 2 <= tip_calc:
                notes.append(f"Pin dp={dp:.4f}: it does not stand out past the tip circle, so it "
                             f"cannot be measured over; use a larger pin.")
        else:
            if centre_r + dp / 2 > tip_calc + 1e-9:
                notes.append(f"Pin dp={dp:.4f}: it reaches the root circle of the ring; "
                             f"use a smaller pin.")
            if centre_r - dp / 2 >= root_calc:
                notes.append(f"Pin dp={dp:.4f}: it does not stand out past the ring's tip circle, "
                             f"so it cannot be measured between; use a larger pin.")

    return InspectionDimensions(teeth=z, tooth_thickness=thickness, span=span, pins=pins,
                                notes=notes)


def inspect_gear_pair(
    params: GearPairParameters,
    result: GearPairResult,
    pin_diameters: Tuple[Optional[float], Optional[float]] = (None, None),
) -> Tuple[InspectionDimensions, InspectionDimensions]:
    """Inspection dimensions of both gears of a generated pair."""

    return (
        inspect_gear(params, 'driver', result.gear1, pin_diameters[0]),
        inspect_gear(params, 'driven', result.gear2, pin_diameters[1]),
    )
