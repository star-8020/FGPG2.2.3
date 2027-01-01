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

**Helical gears** (normal-plane inputs ``m_n``, ``alpha_n``, ``x_n``, ``b``):
the tooth thickness is the normal circular thickness on the reference circle.
The span is measured normal to the teeth,
``W = m_n*cos(alpha_n)*(pi*(k - 0.5) + z*inv(alpha_t)) + 2*x_n*m_n*sin(alpha_n) - b*m_n``,
and the anvils touch where the transverse roll length is ``W / (2*cos(beta_b))``.
The over-pin measurement becomes a measurement over two **balls** (a pin does
not fit a helical space): a ball of diameter ``dp`` sits in the transverse
section like a pin of diameter ``dp / cos(beta_b)``, so
``inv(phi) = inv(alpha_t) + dp/(z*m_n*cos(alpha_n)) - e_t/d`` and
``M = d_b/cos(phi) + dp`` (times ``cos(90 deg / z)`` for odd ``z``), while it
touches the flank at the transverse roll ``tan(phi) - dp*cos(beta_b)/d_b``.
An internal helical gear is measured between two balls:
``inv(phi) = inv(alpha_t) + e_t/d - dp/(|z|*m_n*cos(alpha_n))``,
``M = d_b/cos(phi) - dp`` (times ``cos(90 deg / |z|)`` for odd ``z``), contact at
the transverse roll ``tan(phi) + dp*cos(beta_b)/d_b``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from . import gear_math, geometry_generator, helical
from .gear_core import resolve_center_distance
from .models import (GearPairParameters, GearPairResult, GearProfileGeometry, InfoNote, Spline,
                     warning_notes)


INTERNAL_SPAN_NOTE = ("not applicable to an internal gear (the anvils cannot reach across "
                      "the teeth); use the measurement between pins")


HELICAL_NOTE = ("Helical gear: the tooth thickness is the normal circular thickness on the "
                "reference circle, the span W is measured normal to the teeth, and M is the "
                "measurement over two balls.")

INTERNAL_HELICAL_NOTE = ("Helical internal gear: the tooth thickness is the normal circular "
                         "thickness of a ring tooth on the reference circle, and M is the "
                         "measurement between two balls.")


def _helix(module: float, teeth: int, alpha_deg: float, helix_angle_deg: float):
    """Transverse values of a helical gear: ``(m_t, alpha_t, d_b, cos(beta_b))``."""

    alpha_n = _check_inputs(module, teeth, alpha_deg)
    beta = np.deg2rad(helix_angle_deg)
    alpha_t = float(np.arctan(np.tan(alpha_n) / np.cos(beta)))
    m_t = module / np.cos(beta)
    beta_b = np.arctan(np.tan(beta) * np.cos(alpha_t))
    return float(m_t), alpha_t, float(m_t * abs(teeth) * np.cos(alpha_t)), float(np.cos(beta_b))


def _helical_space_half_angle(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                              backlash_factor: float, helix_angle_deg: float) -> float:
    """``e_t/d`` of a helical gear: half the space angle in the transverse plane."""

    m_t = _helix(module, teeth, alpha_deg, helix_angle_deg)[0]
    # The transverse circular thickness is the normal one divided by cos(beta).
    s_t = tooth_thickness(module, teeth, alpha_deg, profile_shift, backlash_factor) * m_t / module
    return float((np.pi * m_t - s_t) / (m_t * abs(teeth)))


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


def span_teeth(teeth: int, alpha_deg: float, profile_shift: float,
               helix_angle_deg: float = 0.0) -> int:
    """Number of teeth ``k`` to span, so that the anvils touch near ``d + 2xm``.

    KHK: ``k_th = z*K(f) + 0.5`` with ``f = x/z`` and
    ``K(f) = (sec(a)*sqrt((1+2f)^2 - cos^2(a)) - inv(a) - 2f*tan(a)) / pi``;
    ``k`` is the nearest whole number, halves rounded down as in the usual
    tables (``z = 36`` at 20 deg gives ``k_th = 4.5`` and ``k = 4``), at least 1.
    External gears only.  A helical gear (normal ``alpha_deg`` and
    ``profile_shift``) aims at the transverse circle ``d + 2*x_n*m_n``.
    """

    if teeth <= 0:
        raise ValueError("Span measurement applies to external gears only.")
    if helix_angle_deg:
        return _helical_span_teeth(teeth, alpha_deg, profile_shift, helix_angle_deg)
    alpha = np.deg2rad(alpha_deg)
    f = profile_shift / teeth
    # max(): when d + 2xm lies inside the base circle aim at the base circle.
    k_f = (np.sqrt(max((1 + 2 * f) ** 2 - np.cos(alpha) ** 2, 0.0)) / np.cos(alpha)
           - gear_math.inv(alpha) - 2 * f * np.tan(alpha)) / np.pi
    k_th = teeth * k_f + 0.5
    k = int(np.ceil(k_th - 0.5 - 1e-9))
    return int(min(max(k, 1), teeth - 1))


def _helical_span_teeth(teeth: int, alpha_deg: float, profile_shift: float,
                        helix_angle_deg: float) -> int:
    # Same rule as for a spur gear: the anvils touch near d + 2*x_n*m_n (any m_n).
    m_t, alpha_t, db, cos_bb = _helix(1.0, teeth, alpha_deg, helix_angle_deg)
    alpha_n = np.deg2rad(alpha_deg)
    dc = m_t * teeth + 2 * profile_shift
    w = np.sqrt(max(dc ** 2 - db ** 2, 0.0)) * cos_bb  # W that touches on dc
    k_th = ((w - 2 * profile_shift * np.sin(alpha_n)) / (np.cos(alpha_n) * np.pi)
            - teeth * gear_math.inv(alpha_t) / np.pi + 0.5)
    k = int(np.ceil(k_th - 0.5 - 1e-9))
    return int(min(max(k, 1), teeth - 1))


def span_measurement(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                     backlash_factor: float = 0.0, k: Optional[int] = None,
                     helix_angle_deg: float = 0.0) -> float:
    """Span measurement (base tangent length) ``W`` over ``k`` teeth (mm).

    ``W = m*cos(a)*(pi*(k - 0.5) + z*inv(a)) + 2*x*m*sin(a) - b*m``.  For a
    helical gear (normal ``module``, ``alpha_deg``, ``profile_shift``) ``W`` is
    measured normal to the teeth and ``inv(a)`` is ``inv(alpha_t)``.

    Raises:
        ValueError: For an internal gear, where span measurement does not apply.
    """

    alpha = _check_inputs(module, teeth, alpha_deg)
    if teeth < 0:
        raise ValueError("Span measurement does not apply to internal gears; "
                         "use the measurement between pins.")
    if k is None:
        k = span_teeth(teeth, alpha_deg, profile_shift, helix_angle_deg)
    if not 1 <= k < teeth:
        raise ValueError(f"The number of teeth spanned must be between 1 and {teeth - 1}.")
    if helix_angle_deg:
        alpha_t = _helix(module, teeth, alpha_deg, helix_angle_deg)[1]
        return float(module * np.cos(alpha) * (np.pi * (k - 0.5) + teeth * gear_math.inv(alpha_t))
                     + 2 * profile_shift * module * np.sin(alpha) - backlash_factor * module)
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


def ideal_ball_diameter(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                        backlash_factor: float, helix_angle_deg: float,
                        contact_diameter: Optional[float] = None) -> float:
    """Ball diameter that touches the flanks of a helical gear on ``d + 2*x_n*m_n`` (mm).

    The transverse circle ``|m_t*z + 2*x_n*m_n|`` (or ``contact_diameter``);
    signed convention for internal gears (``z < 0``).  With
    ``helix_angle_deg = 0`` it is the ideal pin.
    """

    m_t, alpha_t, db, cos_bb = _helix(module, teeth, alpha_deg, helix_angle_deg)
    dc = (abs(m_t * teeth + 2 * profile_shift * module) if contact_diameter is None
          else contact_diameter)
    if dc <= db:
        raise ValueError("The circle d + 2xm lies inside the base circle; enter a ball diameter.")
    roll_c = np.sqrt((dc / db) ** 2 - 1)
    eta = _helical_space_half_angle(module, teeth, alpha_deg, profile_shift, backlash_factor,
                                    helix_angle_deg)
    shift = (1 - cos_bb ** 2) / cos_bb  # sin^2(beta_b)/cos(beta_b)
    # External: the ball centre lies outside the contact (tan(phi) = roll + u*cos(beta_b)),
    # internal: inside it (tan(phi) = roll - u*cos(beta_b)); u = dp/db.
    sign = 1.0 if teeth > 0 else -1.0
    phi0 = roll_c - gear_math.inv(alpha_t) + sign * eta

    def miss(u):
        phi = phi0 - sign * u * shift
        return sign * (np.tan(phi) - roll_c - sign * u * cos_bb)

    hi = 0.5
    if miss(0.0) <= 0 or not 0 < phi0 < np.pi / 2:
        raise ValueError("No ideal ball fits this tooth space; enter a ball diameter.")
    while miss(hi) > 0:
        hi *= 2
        if hi > 64:
            raise ValueError("No ideal ball fits this tooth space; enter a ball diameter.")
    return float(db * brentq(miss, 0.0, hi, xtol=1e-15))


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
                     backlash_factor: float, pin_diameter: float,
                     helix_angle_deg: float = 0.0) -> float:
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
    if helix_angle_deg:
        # A ball: |z|*m_n*cos(alpha_n) = d_b*cos(beta_b).
        alpha_t = _helix(module, teeth, alpha_deg, helix_angle_deg)[1]
        eta = _helical_space_half_angle(module, teeth, alpha_deg, profile_shift, backlash_factor,
                                        helix_angle_deg)
        value = gear_math.inv(alpha_t) + sign * (pin_diameter / db - eta)
    if value <= 0:
        size = "small" if teeth > 0 else "large"
        raise ValueError(f"dp={pin_diameter:.4f} is too {size}: its centre would lie inside "
                         f"the base circle, below the involute flanks.")
    return _inverse_involute(value)


def pin_measurement(module: float, teeth: int, alpha_deg: float, profile_shift: float,
                    backlash_factor: float, pin_diameter: float,
                    helix_angle_deg: float = 0.0) -> float:
    """Measurement over two pins (external) or between two pins (internal), mm.

    Even ``z``: ``M = db/cos(phi) +/- dp``; odd ``z``:
    ``M = db*cos(90deg/z)/cos(phi) +/- dp`` (``+`` external, ``-`` internal).
    A helical gear is measured over two balls; ``db`` is the transverse base
    diameter.
    """

    phi = pin_centre_angle(module, teeth, alpha_deg, profile_shift, backlash_factor, pin_diameter,
                           helix_angle_deg)
    z = abs(teeth)
    db = module * z * np.cos(np.deg2rad(alpha_deg))
    if helix_angle_deg:
        db = _helix(module, teeth, alpha_deg, helix_angle_deg)[2]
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
    balls: bool = False  # True for a helical gear (measured over / between two balls)

    @property
    def kind(self) -> str:
        """``over pins``, ``over balls``, ``between pins`` or ``between balls``."""
        return f"{'between' if self.between_pins else 'over'} {'balls' if self.balls else 'pins'}"


@dataclass
class ThicknessLimits:
    """Inspection dimensions at the tooth thickness limits (ISO 21771-1, 9.4 and 9.5).

    ``upper``/``lower`` are the limit deviations ``E_sns``/``E_sni`` of the
    normal tooth thickness on the reference cylinder (mm).  The span and pin
    values use the same ``k`` and pin diameter as the nominal ones; ``None``
    where that measurement is not made.  ``drawn`` is the deviation of the
    tooth as drawn (from the backlash factor, ``-b*m_n/cos(alpha_n)``).
    """

    upper: float  # E_sns
    lower: float  # E_sni
    thickness_upper: float  # s_ns, circular on the reference circle (normal), mm
    thickness_lower: float  # s_ni
    shift_upper: float  # x_Es = x + E_sns / (2 m_n tan alpha_n)
    shift_lower: float  # x_Ei
    drawn: float
    span_upper: Optional[float] = None  # W at E_sns
    span_lower: Optional[float] = None  # W at E_sni
    pin_upper: Optional[float] = None  # M at E_sns
    pin_lower: Optional[float] = None  # M at E_sni

    def to_dict(self) -> Dict[str, object]:
        return {
            "E_sns_mm": self.upper,
            "E_sni_mm": self.lower,
            "tooth_thickness_upper_mm": self.thickness_upper,
            "tooth_thickness_lower_mm": self.thickness_lower,
            "generating_shift_upper_x_Es": self.shift_upper,
            "generating_shift_lower_x_Ei": self.shift_lower,
            "drawn_deviation_mm": self.drawn,
            "span_W_upper_mm": self.span_upper,
            "span_W_lower_mm": self.span_lower,
            "pin_M_upper_mm": self.pin_upper,
            "pin_M_lower_mm": self.pin_lower,
        }


@dataclass
class InspectionDimensions:
    """Inspection dimensions of one gear, as FGPG draws it."""

    teeth: int  # signed: negative for an internal gear
    tooth_thickness: float  # circular, on the reference circle, mm
    span: Optional[SpanResult]
    pins: Optional[PinResult]
    notes: List[str] = field(default_factory=list)
    # Values at the tooth thickness limits, when the limit deviations are given.
    limits: Optional[ThicknessLimits] = None

    def to_dict(self) -> Dict[str, object]:
        """Values for the run record (lengths in mm)."""

        values: Dict[str, object] = {
            "tooth_thickness_mm": self.tooth_thickness,
            "span_teeth_k": self.span.teeth_spanned if self.span else None,
            "span_W_mm": self.span.span if self.span else None,
            "span_note": INTERNAL_SPAN_NOTE if self.teeth < 0 else None,
            "pin_diameter_mm": self.pins.pin_diameter if self.pins else None,
            "pin_diameter_ideal": self.pins.ideal if self.pins else None,
            "pin_measurement": None if self.pins is None else self.pins.kind,
            "pin_M_mm": self.pins.measurement if self.pins else None,
            "notes": list(self.notes),
            "warnings": warning_notes(self.notes),
        }
        if self.limits is not None:
            values["thickness_limits"] = self.limits.to_dict()
        return values

    def summary_lines(self, label: str) -> List[str]:
        """Short text lines for the console and the GUI."""

        lines = []
        if self.teeth < 0:
            lines.append(f"{label} span W : {INTERNAL_SPAN_NOTE}")
        if self.span is not None:
            lines.append(f"{label} span W (k={self.span.teeth_spanned}) : {self.span.span:.4f} mm")
        if self.pins is not None:
            kind = self.pins.kind
            which = " (ideal)" if self.pins.ideal else ""
            lines.append(f"{label} M {kind}, dp={self.pins.pin_diameter:.4f}{which} : "
                         f"{self.pins.measurement:.4f} mm")
        limits = self.limits
        if limits is not None:
            deviations = f"E_sns {limits.upper:+.4f} / E_sni {limits.lower:+.4f}"
            if limits.span_upper is not None:
                lines.append(f"{label} span W limits : {limits.span_upper:.4f} / "
                             f"{limits.span_lower:.4f} mm ({deviations})")
            if limits.pin_upper is not None:
                lines.append(f"{label} M limits : {limits.pin_upper:.4f} / "
                             f"{limits.pin_lower:.4f} mm ({deviations})")
        return lines


def _involute_roll_range(profile_geometry: GearProfileGeometry, params: GearPairParameters,
                         gear_type: str) -> Tuple[float, float]:
    """Roll parameters ``tan(alpha_y)`` where the drawn involute flank starts and ends.

    Read from the generated outline, so the root fillet, undercut and any tip
    change are taken into account.  For an internal gear the outline is the
    complementary external tooth, whose flank is the ring's flank.
    """

    tooth = geometry_generator.resolve_tooth(params, gear_type)
    rb = params.module * tooth.teeth * np.cos(tooth.base_angle) / 2
    # Polar angle of the flank on the base circle (the tooth space is centred on
    # the x axis), as the geometry generator draws it.
    start = tooth.involute_start_angle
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
    if params.transverse:
        # Helical: the flank starts where the drawn involute starts.
        r0 = profile.involute_radii[0]
        low = max(low, float(np.sqrt(max((r0 / rb) ** 2 - 1, 0.0))))
    elif tooth.method == 'rack_trochoid':
        # Undercut by a rack: the flank starts where the path of the rack's tip
        # round crosses the involute.  Taken from the calculation the geometry
        # generator uses, not read from the outline.
        low = max(low, _rack_undercut_roll(params, tooth) if tooth.ring_tip is None else tooth.ring_tip[0])
    return low, float(max(rolls))


def _rack_undercut_roll(params: GearPairParameters, tooth) -> float:
    """Roll parameter where a rack-cut flank leaves the undercut (0 if not undercut)."""

    theta_is, _, _, undercut = gear_math.rack_fillet_start(
        params.module, tooth.teeth, tooth.base_angle, tooth.shift, tooth.backlash,
        tooth.dedendum, tooth.hob_edge, tooth.involute_start_angle, tooth.involute_theta_start,
    )
    return theta_is if undercut else 0.0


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

    params = resolve_center_distance(params)
    spec = params.driver if gear_type == 'driver' else params.driven
    m, z, x, b = params.module, spec.teeth, spec.profile_shift, params.backlash_factor
    alpha_deg = params.pressure_angle_deg
    alpha = np.deg2rad(alpha_deg)
    zabs = abs(z)
    rb = m * zabs * np.cos(alpha) / 2
    db = 2 * rb
    notes: List[str] = []
    helix = params.helix_angle_deg
    section = params
    cos_bb = 1.0  # cos(beta_b): a ball touches the flank at the roll tan(phi) - dp*cos_bb/db
    if helix:
        section = helical.transverse_parameters(params)
        _, _, db, cos_bb = _helix(m, z, alpha_deg, helix)
        rb = db / 2
        notes.append(InfoNote(HELICAL_NOTE if z > 0 else INTERNAL_HELICAL_NOTE))

    thickness = tooth_thickness(m, z, alpha_deg, x, b)
    # A profile slope or crowning (ISO 21771-1, 8.3.3, 8.3.4) changes the whole
    # flank: the anvils and pins touch the modified flank, so W and M take the
    # modification at the contact point off (to first order in its slope).
    modification = getattr(geometry.profile, "flank_modification", None)
    if modification is not None and not modification.whole_flank:
        modification = None
    if modification is not None:
        r0, r1 = geometry.profile.involute_radii
        roll_lo = float(np.sqrt(max((r0 / rb) ** 2 - 1, 0.0)))
        roll_hi = float(np.sqrt(max((r1 / rb) ** 2 - 1, 0.0)))
    else:
        roll_lo, roll_hi = _involute_roll_range(geometry, section, gear_type)

    def modified(roll: float) -> float:
        """Profile modification [mm, transverse, normal to the flank] at ``roll``."""
        if modification is None:
            return 0.0
        return float(modification.amount(roll * rb))

    exact = modification is not None and not helix

    def on_flank(roll: float) -> bool:
        return roll_lo - 1e-9 <= roll <= roll_hi + 1e-9

    def diameter_at(roll: float) -> float:
        return float(db * np.sqrt(1 + roll ** 2))

    # Span measurement (external gears only).
    span: Optional[SpanResult] = None
    if z > 0:
        def span_for(k: int) -> Tuple[float, float]:
            w = span_measurement(m, z, alpha_deg, x, b, k, helix)
            # The anvils touch where the transverse roll length is W/(2 cos(beta_b)).
            roll = w / (db * cos_bb)
            if exact:
                return _modified_span(modification, z, k, roll_lo * rb, roll_hi * rb)
            return w - 2 * modified(roll) * cos_bb, roll

        if teeth_spanned is not None:
            k = int(teeth_spanned)
            w, roll = span_for(k)
            if not on_flank(roll):
                notes.append(f"Span over k={k}: the anvils touch outside the involute flank "
                             f"(at d = {diameter_at(roll):.4f}); choose another k.")
            span = SpanResult(k, w, diameter_at(roll))
        else:
            k = span_teeth(z, alpha_deg, x, helix)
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
        width = params.gear_face_width(gear_type)
        if span is not None and helix and width:
            # The anvils need room along the teeth: W*sin(beta_b) of face width.
            need = span.span * np.sqrt(1 - cos_bb ** 2)
            if need > width:
                notes.append(f"Span over k={span.teeth_spanned}: it needs a face width of at least "
                             f"{need:.2f} mm (W*sin(beta_b)); the face width is "
                             f"{width:g} mm, so use the measurement over balls.")

    # Measurement over / between pins.
    pins: Optional[PinResult] = None
    ideal = pin_diameter is None
    try:
        contact = abs(m * z / np.cos(np.deg2rad(helix)) + 2 * x * m)  # d + 2*x*m (transverse d)
        if not ideal:
            dp = float(pin_diameter)
        elif contact > db * (1 + 1e-9):
            dp = (ideal_ball_diameter(m, z, alpha_deg, x, b, helix) if helix
                  else ideal_pin_diameter(m, z, alpha_deg, x, b))
        else:
            # d + 2xm lies inside the base circle: touch the middle of the flank.
            middle = diameter_at((roll_lo + roll_hi) / 2)
            dp = (ideal_ball_diameter(m, z, alpha_deg, x, b, helix, contact_diameter=middle)
                  if helix else ideal_pin_diameter(m, z, alpha_deg, x, b, contact_diameter=middle))
            notes.append(InfoNote(f"The circle d + 2xm lies inside the base circle, so the pin is sized "
                                  f"to touch the middle of the involute flank (d = {middle:.4f})."))
        measurement = pin_measurement(m, z, alpha_deg, x, b, dp, helix)
        phi = pin_centre_angle(m, z, alpha_deg, x, b, dp, helix)
    except ValueError as exc:
        notes.append(f"Pin measurement: {exc}")
    else:
        centre_r = rb / np.cos(phi)
        roll = np.tan(phi) - dp * cos_bb / db if z > 0 else np.tan(phi) + dp * cos_bb / db
        pin_shift = 0.0
        factor = np.cos(np.pi / (2 * zabs)) if zabs % 2 else 1.0
        # Material off the flanks lets a pin sink in: towards the axis, in a ring away from it.
        inwards = 1.0 if z > 0 else -1.0
        if exact:
            # Spur gear: place the pin on the modified flank.
            centre, rho = _modified_pin_centre(modification, dp, centre_r, roll_lo * rb,
                                               roll_hi * rb, zabs)
            pin_shift = centre_r - centre
            roll = rho / rb
            measurement = measurement - 2 * pin_shift * factor
            centre_r = centre
        elif modification is not None:
            # Helical: the flanks move by delta along their normals, so the ball centre
            # moves in by delta / sin(phi) (phi: transverse pressure angle at its centre),
            # in a ring out by as much.
            pin_shift = inwards * modified(roll) / np.sin(phi)
            measurement = measurement - 2 * pin_shift * factor
            centre_r = centre_r - pin_shift
        pins = PinResult(dp, ideal, measurement, diameter_at(roll), z < 0, bool(helix))
        sec_spec = section.driver if gear_type == 'driver' else section.driven
        zc, xc, bc, ac, dc, *_ = gear_math.handle_internal_gear_parameters(
            z, sec_spec.profile_shift, section.backlash_factor, *section.rack_factors(gear_type),
        )
        xc, _, ac, dc = gear_math.apply_tool_infeed(z > 0, xc, bc, ac, dc,
                                                    section.pressure_angle_deg)
        m_s = section.module
        root_calc = m_s * (zc / 2 - dc + xc)  # external root / ring tip (inner)
        tip_calc = geometry.profile.tip_radius  # external tip / ring root (outer)
        if tip_calc is None:
            tip_calc = gear_math.tip_radius(m_s, zc, xc, ac)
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

    limits = None
    deviations = params.thickness_deviations(gear_type)
    span_change = 0.0 if span is None else (
        span_measurement(m, z, alpha_deg, x, b, span.teeth_spanned, helix) - span.span)
    pin_change = 0.0 if pins is None else (
        pins.measurement - pin_measurement(m, z, alpha_deg, x, b, pins.pin_diameter, helix))
    if deviations is not None:
        limits = _thickness_limits(m, z, alpha_deg, x, b, helix, deviations, span, pins, notes,
                                   span_change=span_change, pin_change=pin_change)
    if modification is not None:
        parts = []
        if span is not None:
            parts.append(f"W by {span_change:.4f} mm")
        if pins is not None:
            parts.append(f"M by {abs(pin_change):.4f} mm")
        if parts:
            how = ("measured on the modified flank" if exact else
                   "first order in the modification's slope")
            notes.append(InfoNote("With the profile slope / crowning, "
                                  + " and ".join(parts) + f" {'smaller' if z > 0 else 'larger'} than for "
                                  "the unmodified involute ("
                                  + how + ")."))

    return InspectionDimensions(teeth=z, tooth_thickness=thickness, span=span, pins=pins,
                                notes=notes, limits=limits)


def _thickness_limits(m: float, z: int, alpha_deg: float, x: float, b: float, helix: float,
                      deviations: Tuple[float, float], span: Optional[SpanResult],
                      pins: Optional[PinResult], notes: List[str], span_change: float = 0.0,
                      pin_change: float = 0.0) -> ThicknessLimits:
    """Inspection dimensions at the limit deviations ``(E_sns, E_sni)`` (ISO 21771-1, 9.4).

    A deviation ``E`` of the normal tooth thickness acts like the backlash
    factor ``-E cos(alpha_n) / m_n`` (the tooth is thinned along the flank
    normal), and its generating profile shift is ``x + E / (2 m_n tan(alpha_n))``
    (9.5).  Lengths in mm; ``m``, ``alpha_deg`` and ``x`` are normal values.
    """

    alpha = np.deg2rad(alpha_deg)
    upper, lower = deviations

    def backlash(e: float) -> float:
        return float(-e * np.cos(alpha) / m)

    values = {}
    for key, e in (("upper", upper), ("lower", lower)):
        values[f"thickness_{key}"] = tooth_thickness(m, z, alpha_deg, x, backlash(e))
        values[f"shift_{key}"] = float(x + e / (2 * m * np.tan(alpha)))
        if span is not None:
            values[f"span_{key}"] = span_measurement(m, z, alpha_deg, x, backlash(e),
                                                     span.teeth_spanned, helix) - span_change
        if pins is not None:
            try:
                values[f"pin_{key}"] = pin_measurement(m, z, alpha_deg, x, backlash(e),
                                                       pins.pin_diameter, helix) + pin_change
            except ValueError as exc:
                notes.append(f"Pin measurement at E_s{key[0]}: {exc}")
    if values["thickness_lower"] <= 0:
        notes.append(f"The lower tooth thickness limit leaves no tooth "
                     f"(s_ni = {values['thickness_lower']:.4f} mm).")
    drawn = float(-b * m / np.cos(alpha))
    if not lower - 1e-12 <= drawn <= upper + 1e-12:
        notes.append(f"The tooth is drawn with E_sn = {drawn:.4f} mm (backlash factor b = {b:g}), "
                     f"outside the thickness limits {lower:+.4f} .. {upper:+.4f} mm; a backlash "
                     f"factor between {backlash(upper):.4f} and {backlash(lower):.4f} draws it "
                     f"inside them.")
    return ThicknessLimits(upper=upper, lower=lower, drawn=drawn, **values)


def _modified_span(modification, z: int, k: int, rho_lo: float,
                   rho_hi: float) -> Tuple[float, float]:
    """Span ``W`` over ``k`` teeth of a spur gear with a modified flank, and the
    contact roll ``tan(alpha_y)``.

    The two outer flanks are symmetric about the line at ``k*pi/z``, and the
    anvils are parallel to it, so ``W/2`` is the largest distance of the flank
    from that line (tooth space centred on the x axis, flank at positive angles).
    """

    half = k * np.pi / z

    def distance(rho):
        radius, angle = modification.polar(rho)
        return float(radius * np.sin(half - angle))

    found = minimize_scalar(lambda rho: -distance(rho), bounds=(rho_lo, rho_hi),
                            method="bounded", options={"xatol": 1e-12})
    best = max([(distance(rho_lo), rho_lo), (distance(rho_hi), rho_hi),
                (-found.fun, float(found.x))])
    rho = best[1]
    tol = 1e-7 * (rho_hi - rho_lo)
    if rho <= rho_lo + tol:
        rho = rho_lo - 10 * tol  # the anvil would sit on the end of the flank, not on it
    elif rho >= rho_hi - tol:
        rho = rho_hi + 10 * tol
    return 2 * best[0], rho / modification.base_radius


def _modified_pin_centre(modification, dp: float, guess: float, rho_lo: float,
                         rho_hi: float, teeth: int) -> Tuple[float, float]:
    """Radius of the centre of a pin of diameter ``dp`` that touches the modified
    flank of a spur gear of ``teeth`` teeth (tooth space centred on the x axis), and
    the contact roll length ``rho`` [mm].  A ring is drawn with its tooth on the x axis."""

    span = rho_hi - rho_lo
    ring = modification.direction < 0

    def nearest(centre):
        def gap(rho):
            radius, angle = modification.polar(rho)
            if ring:
                angle = np.pi / teeth - angle
            return float(np.hypot(radius * np.cos(angle) - centre, radius * np.sin(angle)))
        lo, hi = rho_lo - 0.5 * span, rho_hi + 0.5 * span
        found = minimize_scalar(gap, bounds=(max(lo, 0.0), hi), method="bounded",
                                options={"xatol": 1e-13})
        return float(found.fun), float(found.x)

    def miss(centre):
        return nearest(centre)[0] - dp / 2

    # ``lo``: too tight, ``hi``: with room; outwards the space of a ring gets narrower.
    step = -0.05 * dp if ring else 0.05 * dp
    lo, hi = guess - step, guess + step
    while miss(lo) > 0:
        lo -= step
    while miss(hi) < 0:
        hi += step
    centre = float(brentq(miss, *sorted((lo, hi)), xtol=1e-13))
    return centre, nearest(centre)[1]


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
