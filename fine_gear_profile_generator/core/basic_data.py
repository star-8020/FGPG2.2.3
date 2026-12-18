"""Basic gear data of a pair in ISO 21771-1 terms (report only).

Collects the values a designer looks for on a gear drawing or in a gear
calculation: the diameters of each gear (reference, base, tip, root, working
pitch, tip and root form, active tip and root), the form over dimension, the
tooth thickness at the tip, the tip clearances, the backlash and the sliding
along the path of contact.  Nothing here changes the drawn geometry.

All values are taken in the transverse section that is drawn
(:attr:`GearPairResult.section`), so they hold for spur and helical pairs.
Diameters are given as positive numbers; for an internal gear (ring) the tip
circle is the inner and the root circle the outer circle.

ISO 21771-1:2024 clauses: 4.6 (diameters), 5.3.5 (working pitch diameters),
5.3.8 (tip clearance), 5.5.5 (form over dimension), 5.5.6 (path of contact),
5.6 (backlash), 5.7.6 (sliding factor), 5.7.7 (specific sliding), 9.7 (tip and
root form diameters), 9.10 (tooth thickness at the tip).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import gear_math
from .models import GearPairParameters, StructuredToothProfile

# Rule-of-thumb lower limit of the tooth thickness at the tip, as a factor of
# the normal module.  ISO 21771-1 (9.10) leaves the limit to the material, the
# heat treatment and the application; 0.2 m (0.4 m for case-hardened teeth) is
# the common guideline.
TIP_THICKNESS_GUIDE = 0.2
TIP_THICKNESS_GUIDE_HARDENED = 0.4


@dataclass
class GearBasicData:
    """Diameters and tooth values of one gear (mm, transverse section)."""

    teeth: int  # signed: negative for an internal gear
    reference_diameter: float  # d
    base_diameter: float  # d_b
    tip_diameter: float  # d_a (as drawn)
    root_diameter: float  # d_f (bottom of the tooth space as drawn)
    working_diameter: float  # d_w
    tip_form_diameter: float  # d_Fa (end of the drawn involute towards the tip)
    root_form_diameter: float  # d_Ff (start of the drawn involute towards the root)
    active_tip_diameter: float  # d_Na
    active_root_diameter: Optional[float]  # d_Nf; None when the mate's tip passes the base circle
    tip_thickness: float  # s_at, transverse arc on the tip circle
    tip_thickness_normal: float  # s_an (= s_at for a spur gear)
    tip_clearance: float  # c: this gear's tip to the mate's root circle, at a_w
    specific_sliding_root: Optional[float]  # zeta at d_Nf (None at the base circle)
    specific_sliding_tip: Optional[float]  # zeta at d_Na
    notes: List[str] = field(default_factory=list)
    # x_E = x - b / (2 sin alpha_n) (ISO 21771-1, 9.6): the tool infeed of the backlash.
    generating_shift: float = 0.0

    @property
    def is_internal(self) -> bool:
        return self.teeth < 0

    @property
    def form_over_dimension(self) -> Optional[float]:
        """``c_F = (d_Nf - d_Ff) / 2`` (ISO 21771-1, 5.5.5); for a ring ``(d_Ff - d_Nf) / 2``.

        Negative when the mating tip reaches below the involute (into the fillet).
        """
        if self.active_root_diameter is None:
            return None
        if self.is_internal:
            return (self.root_form_diameter - self.active_root_diameter) / 2
        return (self.active_root_diameter - self.root_form_diameter) / 2

    def lines(self, module: float, helical: bool = False) -> List[str]:
        """Human readable summary lines (``module`` = normal module)."""

        ring = " (ring: tip = inner, root = outer circle)" if self.is_internal else ""
        out = [
            f"d = {self.reference_diameter:.4f}, d_b = {self.base_diameter:.4f}, "
            f"d_a = {self.tip_diameter:.4f}, d_f = {self.root_diameter:.4f}, "
            f"d_w = {self.working_diameter:.4f} mm{ring}, "
            f"generating profile shift x_E = {self.generating_shift:.4f}",
        ]
        nf = "past the base circle" if self.active_root_diameter is None else f"{self.active_root_diameter:.4f}"
        cf = self.form_over_dimension
        out.append(
            f"d_Fa = {self.tip_form_diameter:.4f}, d_Na = {self.active_tip_diameter:.4f}, "
            f"d_Nf = {nf}, d_Ff = {self.root_form_diameter:.4f} mm"
            + ("" if cf is None else f", c_F = {cf:.4f} mm")
        )
        thickness = f"s_a = {self.tip_thickness:.4f} mm"
        if helical:
            thickness = (f"s_at = {self.tip_thickness:.4f} mm, "
                         f"s_an = {self.tip_thickness_normal:.4f} mm")
        out.append(f"{thickness} ({self.tip_thickness_normal / module:.3f} m), "
                   f"tip clearance c = {self.tip_clearance:.4f} mm ({self.tip_clearance / module:.3f} m)")

        def zeta(value):
            return "inf (base circle)" if value is None else f"{value:.3f}"
        out.append(f"specific sliding zeta: root {zeta(self.specific_sliding_root)}, "
                   f"tip {zeta(self.specific_sliding_tip)}")
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "reference_diameter_mm": self.reference_diameter,
            "base_diameter_mm": self.base_diameter,
            "tip_diameter_mm": self.tip_diameter,
            "root_diameter_mm": self.root_diameter,
            "generating_profile_shift": self.generating_shift,
            "working_pitch_diameter_mm": self.working_diameter,
            "tip_form_diameter_mm": self.tip_form_diameter,
            "root_form_diameter_mm": self.root_form_diameter,
            "active_tip_diameter_mm": self.active_tip_diameter,
            "active_root_diameter_mm": self.active_root_diameter,
            "form_over_dimension_mm": self.form_over_dimension,
            "tip_thickness_transverse_mm": self.tip_thickness,
            "tip_thickness_normal_mm": self.tip_thickness_normal,
            "tip_clearance_mm": self.tip_clearance,
            "specific_sliding_root": self.specific_sliding_root,
            "specific_sliding_tip": self.specific_sliding_tip,
            "notes": list(self.notes),
        }


@dataclass
class MeshBasicData:
    """Values of the mesh (mm, degrees)."""

    working_pressure_angle_deg: float  # alpha_wt
    path_of_contact: float  # g_alpha = AE
    backlash_transverse: float  # j_bt
    backlash_normal: float  # j_bn
    backlash_circumferential: float  # j_wt
    backlash_radial: float  # j_r
    sliding_factor_a: float  # K_g at A (pinion root)
    sliding_factor_e: float  # K_g at E (pinion tip)

    def lines(self) -> List[str]:
        return [
            f"alpha_wt = {self.working_pressure_angle_deg:.4f} deg, "
            f"path of contact g_alpha = {self.path_of_contact:.4f} mm",
            f"backlash j_bn = {self.backlash_normal:.4f}, j_bt = {self.backlash_transverse:.4f}, "
            f"j_wt = {self.backlash_circumferential:.4f}, j_r = {self.backlash_radial:.4f} mm "
            f"(from the backlash factor, at a_w)",
            f"sliding factor K_g = {self.sliding_factor_a:.3f} at A, {self.sliding_factor_e:.3f} at E",
        ]

    def to_dict(self) -> Dict[str, object]:
        return {
            "working_transverse_pressure_angle_deg": self.working_pressure_angle_deg,
            "path_of_contact_mm": self.path_of_contact,
            "backlash_normal_j_bn_mm": self.backlash_normal,
            "backlash_transverse_j_bt_mm": self.backlash_transverse,
            "backlash_circumferential_j_wt_mm": self.backlash_circumferential,
            "backlash_radial_j_r_mm": self.backlash_radial,
            "sliding_factor_at_A": self.sliding_factor_a,
            "sliding_factor_at_E": self.sliding_factor_e,
        }


@dataclass
class PairBasicData:
    gear1: GearBasicData
    gear2: GearBasicData
    mesh: MeshBasicData

    def to_dict(self) -> Dict[str, object]:
        return {"gear1": self.gear1.to_dict(), "gear2": self.gear2.to_dict(),
                "mesh": self.mesh.to_dict()}


def half_tooth_angle(teeth: int, shift: float, backlash: float, alpha: float, radius_factor: float) -> float:
    """Half the angular tooth thickness of an external gear at a radius.

    ``radius_factor`` is the radius in module units; the gear values are
    transverse factors.  The tooth is thinned by the backlash factor as in the
    profile generator (each flank by ``b m / (2 cos(alpha))`` along the
    reference circle).
    """

    rb = teeth * np.cos(alpha) / 2
    alpha_r = np.arccos(min(rb / radius_factor, 1.0))
    return float((np.pi / 2 + 2 * shift * np.tan(alpha) - backlash / np.cos(alpha)) / teeth
                 + gear_math.inv(alpha) - gear_math.inv(alpha_r))


def _space_or_tooth(teeth, shift, backlash, alpha, r):
    """``(tooth half angle, space half angle)`` at radius ``r`` (module units), any gear."""

    if teeth > 0:
        tooth = half_tooth_angle(teeth, shift, backlash, alpha, r)
        return tooth, np.pi / teeth - tooth
    # Ring: its tooth space is the tooth of the complement (z -> |z|, x -> -x, b -> -b).
    space = half_tooth_angle(-teeth, -shift, -backlash, alpha, r)
    return np.pi / -teeth - space, space


def pair_basic_data(
    given: GearPairParameters,
    section: GearPairParameters,
    profiles: Tuple[object, object],
    centre_distance: float,
    tip_clearances: Tuple[float, float],
) -> PairBasicData:
    """Basic data of the pair.

    Args:
        given: Parameters as given (normal values for a helical pair).
        section: Transverse section parameters (:func:`helical.transverse_parameters`).
        profiles: Tooth profiles of gear 1 and gear 2 as drawn.
        centre_distance: Operating centre distance (signed, negative internal).
        tip_clearances: ``(clearance at gear 2's root, clearance at gear 1's
            root)`` from :func:`gear_math.tip_root_clearance`.
    """

    p = section
    m = p.module
    alpha = np.deg2rad(p.pressure_angle_deg)
    z = (p.driver.teeth, p.driven.teeth)
    x = (p.driver.profile_shift, p.driven.profile_shift)
    b = p.backlash_factor
    alpha_w = float(gear_math.calculate_operating_pressure_angle(z[0], z[1], x[0], x[1], p.pressure_angle_deg))
    a_w = abs(centre_distance)
    rb = [m * abs(t) * np.cos(alpha) / 2 for t in z]
    r_ref = [m * abs(t) / 2 for t in z]
    rw = [r * np.cos(alpha) / np.cos(alpha_w) for r in r_ref]

    def drawn(profile, attr):
        if isinstance(profile, StructuredToothProfile):
            return getattr(profile, attr)
        return None

    tips, roots, forms = [], [], []
    for i in range(2):
        tip = drawn(profiles[i], 'tip_radius') if z[i] > 0 else None
        rack_a, rack_d, *_ = p.rack_factors(('driver', 'driven')[i])
        tips.append(tip if tip is not None else gear_math.tip_radius(m, z[i], x[i], rack_a))
        root = drawn(profiles[i], 'root_radius')
        roots.append(root if root is not None else gear_math.root_radius(
            m, z[i], gear_math.generating_shift(x[i], p.backlash_factor, p.pressure_angle_deg),
            rack_d))
        flank = drawn(profiles[i], 'involute_radii')
        if flank is None:
            flank = (rb[i], tips[i]) if z[i] > 0 else (tips[i], roots[i])
        lo, hi = float(min(flank)), float(max(flank))
        # (tip form, root form): the ring's tip is the inner end of its flank.
        forms.append((hi, lo) if z[i] > 0 else (lo, hi))

    # Positions on the line of action from the pinion's base tangent point;
    # the pinion is the external gear (gear 1 unless gear 1 is the ring).
    pi, gi = (0, 1) if z[0] > 0 else (1, 0)
    span = a_w * np.sin(alpha_w)
    internal = z[gi] < 0

    def roll(r, base):
        return float(np.sqrt(max(r * r - base * base, 0.0)))

    def mate_rho(u):  # distance of the point u from the other gear's base tangent point
        return u + span if internal else span - u

    active_tip = [forms[i][0] for i in range(2)]
    u_e = roll(active_tip[pi], rb[pi])  # pinion tip
    u_a = (roll(active_tip[gi], rb[gi]) - span) if internal else (span - roll(active_tip[gi], rb[gi]))
    ratio = z[pi] / abs(z[gi])  # omega_other / omega_pinion

    def zeta_pinion(u):
        return None if u <= 1e-12 else float(1 - mate_rho(u) * ratio / u)

    def zeta_other(u):
        rho = mate_rho(u)
        return None if rho <= 1e-12 else float(1 - u / (rho * ratio))

    def sliding_factor(u):
        return float(abs(u - mate_rho(u) * ratio) / rw[pi])

    active_root = [None, None]
    active_root[pi] = None if u_a < -1e-12 else 2 * float(np.hypot(rb[pi], u_a))
    rho_e = mate_rho(u_e)
    active_root[gi] = None if rho_e < -1e-12 else 2 * float(np.hypot(rb[gi], rho_e))
    sliding = [None, None]
    sliding[pi] = (zeta_pinion(u_a), zeta_pinion(u_e))  # (root, tip)
    sliding[gi] = (zeta_other(u_e), zeta_other(u_a))

    # Backlash on the working pitch circle (ISO 21771-1, 5.6).
    halves = [_space_or_tooth(z[i], x[i], b, alpha, rw[i] / m) for i in range(2)]
    if internal:
        j_wt = 2 * rw[gi] * halves[gi][1] - 2 * rw[pi] * halves[pi][0]
    else:
        j_wt = 2 * rw[pi] * halves[pi][1] - 2 * rw[gi] * halves[gi][0]
    j_bt = j_wt * np.cos(alpha_w)
    beta = np.deg2rad(given.helix_angle_deg)
    cos_beta_b = np.sqrt(1 - (np.sin(beta) * np.cos(np.deg2rad(given.pressure_angle_deg))) ** 2)
    mesh = MeshBasicData(
        working_pressure_angle_deg=float(np.rad2deg(alpha_w)),
        path_of_contact=float(u_e - u_a),
        backlash_transverse=float(j_bt),
        backlash_normal=float(j_bt * cos_beta_b),
        backlash_circumferential=float(j_wt),
        backlash_radial=float(j_wt / (2 * np.tan(alpha_w))),
        sliding_factor_a=sliding_factor(u_a),
        sliding_factor_e=sliding_factor(u_e),
    )

    m_n = given.module
    gears = []
    for i in range(2):
        # Tooth thickness on the tip circle (ISO 21771-1, 9.10).
        s_at = 2 * tips[i] * halves_at(z[i], x[i], b, alpha, tips[i] / m)
        tan_beta_a = np.tan(beta) * tips[i] / r_ref[i]
        s_an = s_at * np.cos(np.arctan(tan_beta_a))
        notes = []
        if s_an < TIP_THICKNESS_GUIDE * m_n - 1e-9:
            notes.append(
                f"Tip thickness s_a = {s_an:.4f} mm ({s_an / m_n:.3f} m) is below "
                f"{TIP_THICKNESS_GUIDE:g} m; ISO 21771-1 (9.10) leaves the limit to the material "
                f"and heat treatment ({TIP_THICKNESS_GUIDE:g} m is a common guideline, "
                f"{TIP_THICKNESS_GUIDE_HARDENED:g} m for case-hardened teeth).")
        gear = GearBasicData(
            teeth=int(z[i]),
            reference_diameter=2 * r_ref[i],
            base_diameter=2 * rb[i],
            tip_diameter=2 * float(tips[i]),
            root_diameter=2 * float(roots[i]),
            working_diameter=2 * float(rw[i]),
            tip_form_diameter=2 * forms[i][0],
            root_form_diameter=2 * forms[i][1],
            active_tip_diameter=2 * active_tip[i],
            active_root_diameter=active_root[i],
            tip_thickness=float(s_at),
            tip_thickness_normal=float(s_an),
            tip_clearance=float(tip_clearances[0] if i == 0 else tip_clearances[1]),
            generating_shift=gear_math.generating_shift(
                (given.driver, given.driven)[i].profile_shift, given.backlash_factor,
                given.pressure_angle_deg),
            specific_sliding_root=sliding[i][0],
            specific_sliding_tip=sliding[i][1],
            notes=notes,
        )
        gears.append(gear)
    return PairBasicData(gear1=gears[0], gear2=gears[1], mesh=mesh)


def halves_at(teeth, shift, backlash, alpha, r):
    """Half angle of the tooth itself at radius ``r`` (module units), any gear."""

    return _space_or_tooth(teeth, shift, backlash, alpha, r)[0]
