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
5.3.8 (tip clearance), 5.5.2 (active tip and root diameters), 5.5.5 (form over
dimension), 5.5.6 (path of contact), 9.5 (generating profile shift),
5.6 (backlash), 5.7.6 (sliding factor), 5.7.7 (specific sliding), 9.7 (tip and
root form diameters), 9.10 (tooth thickness at the tip); and 4.4.6 to 4.4.11
(lead, base helix angle, length of roll, length of the involute), 4.5
(pitches), 4.7 (tooth depth), 5.3.6 (working helix angle), 5.3.7 (working
depth), 5.5.6 (points A to E of the path of contact, addendum and dedendum
paths), 5.5.7 and 4.9 (radii of curvature), 7.4 (equivalent radius of
curvature), 5.5.9.4 (overlap roll length), 5.5.10 (contact lines) and 5.6.6
(angular backlash).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import gear_math, model3d
from .models import GearPairParameters, StructuredToothProfile, warning_notes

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
    active_root_diameter: Optional[float]  # d_Nf (None only past the base circle, see pair_basic_data)
    tip_thickness: float  # s_at, transverse arc on the tip circle
    tip_thickness_normal: float  # s_an (= s_at for a spur gear)
    tip_clearance: float  # c: this gear's tip to the mate's root circle, at a_w
    specific_sliding_root: Optional[float]  # zeta at d_Nf (None at the base circle)
    specific_sliding_tip: Optional[float]  # zeta at d_Na
    notes: List[str] = field(default_factory=list)
    # x_E = x - b / (2 sin alpha_n) (ISO 21771-1, 9.5): the tool infeed of the backlash.
    generating_shift: float = 0.0
    # s_aK: transverse tip thickness left by a tip chamfer (8.2.2), None without one.
    tip_thickness_chamfered: Optional[float] = None
    # Tooth depth h, addendum h_a, dedendum h_f of the drawn tooth (4.7).
    tooth_depth: float = 0.0
    addendum: float = 0.0
    dedendum: float = 0.0
    # Diameters of the lowest and highest point of single tooth contact (5.5.6:
    # B and D); None unless 1 <= contact ratio over the active flanks < 2.
    single_contact_low: Optional[float] = None
    single_contact_high: Optional[float] = None
    # Transverse radius of curvature (= length of roll, 4.4.10, 5.5.7) at the
    # points A, B, C, D, E of the path of contact (B and D may be None).
    curvature_points: Dict[str, Optional[float]] = field(default_factory=dict)
    # Length of roll at d_Ff and d_Fa and the length of the drawn involute (4.4.10, 4.4.11).
    roll_root_form: float = 0.0
    roll_tip_form: float = 0.0
    involute_length: float = 0.0
    # Lead p_z of a helical gear (4.4.6), None for a spur gear.
    lead: Optional[float] = None
    # Smallest radius of curvature of the generated root fillet (trochoid, 10.4
    # and 11.4.5) and the diameter where it lies; None where not given.
    fillet_curvature_min: Optional[float] = None
    fillet_curvature_diameter: Optional[float] = None
    # How far (mm along the line of action) the mate's tip form circle passes the
    # end of this gear's involute at d_Ff, when d_Ff limits the active flank
    # (5.5.2, Formulas 81 and 88); None when the mate's tip limits it.
    mate_tip_past_involute: Optional[float] = None
    # Teeth z_0 and outside diameter d_a0 of the shaper cutter that cuts the root
    # circle d_f as drawn (derived from d_f); None for a gear not cut by one.
    shaper_cutter_teeth: Optional[int] = None
    shaper_cutter_outside_diameter: Optional[float] = None

    @property
    def is_internal(self) -> bool:
        return self.teeth < 0

    @property
    def form_over_dimension(self) -> Optional[float]:
        """``c_F = (d_Nf - d_Ff) / 2`` (ISO 21771-1, 5.5.5); for a ring ``(d_Ff - d_Nf) / 2``.

        0 when ``d_Ff`` limits the active flank (5.5.2); ``mate_tip_past_involute``
        then says how far the mating tip goes past the involute.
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
            + ("" if self.mate_tip_past_involute is None else
               f" (d_Ff limits the active flank: the mating tip passes it by "
               f"{self.mate_tip_past_involute:.4f} mm along the line of action)")
        )
        thickness = f"s_a = {self.tip_thickness:.4f} mm"
        if helical:
            thickness = (f"s_at = {self.tip_thickness:.4f} mm, "
                         f"s_an = {self.tip_thickness_normal:.4f} mm")
        if self.tip_thickness_chamfered is not None:
            thickness += f" (s_aK = {self.tip_thickness_chamfered:.4f} mm with the tip chamfer)"
        out.append(f"{thickness} ({self.tip_thickness_normal / module:.3f} m), "
                   f"tip clearance c = {self.tip_clearance:.4f} mm ({self.tip_clearance / module:.3f} m)")
        single = "no single tooth contact range (contact ratio not between 1 and 2)"
        if self.single_contact_low is not None:
            single = (f"single tooth contact: lowest point d = {self.single_contact_low:.4f}, "
                      f"highest point d = {self.single_contact_high:.4f} mm")
        out.append(f"h = {self.tooth_depth:.4f}, h_a = {self.addendum:.4f}, "
                   f"h_f = {self.dedendum:.4f} mm, {single}")

        def mm(value):
            return "-" if value is None else f"{value:.4f}"
        rho = "/".join(mm(self.curvature_points.get(k)) for k in "ABCDE")
        out.append(f"radius of curvature rho_t at A/B/C/D/E = {rho} mm; involute L_Ff = "
                   f"{self.roll_root_form:.4f}, L_Fa = {self.roll_tip_form:.4f} mm (roll), "
                   f"length L_yt = {self.involute_length:.4f} mm"
                   + ("" if self.lead is None else f"; lead p_z = {self.lead:.4f} mm"))

        def zeta(value):
            return "inf (base circle)" if value is None else f"{value:.3f}"
        out.append(f"specific sliding zeta: root {zeta(self.specific_sliding_root)}, "
                   f"tip {zeta(self.specific_sliding_tip)}")
        if self.fillet_curvature_min is not None:
            out.append(f"root fillet (trochoid): smallest radius of curvature "
                       f"rho = {self.fillet_curvature_min:.4f} mm at d = "
                       f"{self.fillet_curvature_diameter:.4f} mm")
        if self.shaper_cutter_outside_diameter is not None:
            out.append(f"shaper cutter (z_0 = {self.shaper_cutter_teeth}): outside diameter "
                       f"d_a0 = {self.shaper_cutter_outside_diameter:.4f} mm, which cuts the root "
                       f"circle d_f = {self.root_diameter:.4f} mm")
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
            "mate_tip_past_involute_mm": self.mate_tip_past_involute,
            "tip_thickness_transverse_mm": self.tip_thickness,
            "tip_thickness_normal_mm": self.tip_thickness_normal,
            "tip_clearance_mm": self.tip_clearance,
            "specific_sliding_root": self.specific_sliding_root,
            "specific_sliding_tip": self.specific_sliding_tip,
            "tip_thickness_chamfered_s_aK_mm": self.tip_thickness_chamfered,
            "tooth_depth_h_mm": self.tooth_depth,
            "addendum_h_a_mm": self.addendum,
            "dedendum_h_f_mm": self.dedendum,
            "single_tooth_contact_low_diameter_mm": self.single_contact_low,
            "single_tooth_contact_high_diameter_mm": self.single_contact_high,
            "radius_of_curvature_transverse_mm": dict(self.curvature_points),
            "roll_length_at_root_form_mm": self.roll_root_form,
            "roll_length_at_tip_form_mm": self.roll_tip_form,
            "involute_length_L_yt_mm": self.involute_length,
            "fillet_smallest_radius_of_curvature_mm": self.fillet_curvature_min,
            "fillet_smallest_radius_of_curvature_diameter_mm": self.fillet_curvature_diameter,
            "shaper_cutter_teeth": self.shaper_cutter_teeth,
            "shaper_cutter_outside_diameter_mm": self.shaper_cutter_outside_diameter,
            "lead_p_z_mm": self.lead,
            "notes": list(self.notes),
            "warnings": warning_notes(self.notes),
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
    addendum_path: float = 0.0  # g_a1 = CE (pinion addendum path, gear dedendum path)
    dedendum_path: float = 0.0  # g_f1 = AC
    transverse_pitch: float = 0.0  # p_t on the reference circle
    base_pitch: float = 0.0  # p_bt
    working_depth: float = 0.0  # h_w
    angular_backlash_deg: Tuple[float, float] = (0.0, 0.0)  # phi_j1, phi_j2
    # Equivalent radius of curvature in the normal plane at B, C, D (7.4;
    # transverse for a spur gear); B and D None without single tooth contact.
    equivalent_curvature: Dict[str, Optional[float]] = field(default_factory=dict)
    # Helical pairs only (None for spur gears).
    base_helix_angle_deg: Optional[float] = None  # beta_b
    working_helix_angle_deg: Optional[float] = None  # beta_w (pinion)
    normal_pitch: Optional[float] = None  # p_n
    axial_pitch: Optional[float] = None  # p_x
    # With a face width: overlap roll length g_beta, longest single contact
    # line l_max, and the least and greatest sum of the contact lines.
    overlap_roll_length: Optional[float] = None
    contact_line_max: Optional[float] = None
    contact_lines_sum: Optional[Tuple[float, float]] = None
    # With a speed n1 of gear 1 (5.7): angular velocities (rad/s), circumferential
    # velocity of gear 1 on its reference circle and of the pair on the working
    # pitch circles, normal velocity (m/s), sliding velocity at A and E and the
    # rolling velocities (gear 1, gear 2) at A and E (m/s).
    angular_velocity: Optional[Tuple[float, float]] = None
    reference_velocity: Optional[float] = None
    pitch_line_velocity: Optional[float] = None
    normal_velocity: Optional[float] = None
    sliding_velocity: Optional[Tuple[float, float]] = None
    rolling_velocity: Optional[Dict[str, Tuple[float, float]]] = None

    def lines(self) -> List[str]:
        def mm(value):
            return "-" if value is None else f"{value:.4f}"
        rho = "/".join(mm(self.equivalent_curvature.get(k)) for k in "BCD")
        extra = [
            f"addendum path of the pinion (external gear) g_a1 (C to E) = {self.addendum_path:.4f}, dedendum path "
            f"g_f1 (A to C) = {self.dedendum_path:.4f} mm; p_t = {self.transverse_pitch:.4f}, "
            f"p_bt = {self.base_pitch:.4f} mm; working depth h_w = {self.working_depth:.4f} mm",
            f"angular backlash phi_j1 = {self.angular_backlash_deg[0] * 60:.3f}', "
            f"phi_j2 = {self.angular_backlash_deg[1] * 60:.3f}' (arc minutes); "
            f"equivalent radius of curvature rho_red at B/C/D = {rho} mm (normal plane)",
        ]
        if self.base_helix_angle_deg is not None:
            helix = (f"beta_b = {self.base_helix_angle_deg:.4f} deg, beta_w = "
                     f"{self.working_helix_angle_deg:.4f} deg, p_n = {self.normal_pitch:.4f}, "
                     f"p_x = {self.axial_pitch:.4f} mm")
            if self.contact_lines_sum is not None:
                helix += (f"; g_beta = {self.overlap_roll_length:.4f}, l_max = "
                          f"{self.contact_line_max:.4f}, sum of contact lines "
                          f"{self.contact_lines_sum[0]:.4f} to {self.contact_lines_sum[1]:.4f} mm")
            extra.append(helix)
        if self.angular_velocity is not None:
            roll_a, roll_e = self.rolling_velocity["A"], self.rolling_velocity["E"]
            extra.append(
                f"omega1 = {self.angular_velocity[0]:.3f}, omega2 = {self.angular_velocity[1]:.3f} "
                f"rad/s; v (gear 1, d) = {self.reference_velocity:.4f}, v_w = "
                f"{self.pitch_line_velocity:.4f}, v_n = {self.normal_velocity:.4f} m/s; sliding "
                f"v_g = {self.sliding_velocity[0]:.4f} at A, {self.sliding_velocity[1]:.4f} at E; "
                f"rolling v_r1/v_r2 = {roll_a[0]:.4f}/{roll_a[1]:.4f} at A, "
                f"{roll_e[0]:.4f}/{roll_e[1]:.4f} at E m/s")
        return [
            f"alpha_wt = {self.working_pressure_angle_deg:.4f} deg, "
            f"path of contact g_alpha = {self.path_of_contact:.4f} mm",
            f"backlash j_bn = {self.backlash_normal:.4f}, j_bt = {self.backlash_transverse:.4f}, "
            f"j_wt = {self.backlash_circumferential:.4f}, j_r = {self.backlash_radial:.4f} mm "
            f"(from the backlash factor, at a_w)",
            f"sliding factor K_g = {self.sliding_factor_a:.3f} at A, {self.sliding_factor_e:.3f} at E",
        ] + extra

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
            "addendum_path_g_a1_mm": self.addendum_path,
            "dedendum_path_g_f1_mm": self.dedendum_path,
            "transverse_pitch_p_t_mm": self.transverse_pitch,
            "transverse_base_pitch_p_bt_mm": self.base_pitch,
            "working_depth_h_w_mm": self.working_depth,
            "angular_backlash_deg": list(self.angular_backlash_deg),
            "equivalent_radius_of_curvature_normal_mm": dict(self.equivalent_curvature),
            "base_helix_angle_deg": self.base_helix_angle_deg,
            "working_helix_angle_deg": self.working_helix_angle_deg,
            "normal_pitch_p_n_mm": self.normal_pitch,
            "axial_pitch_p_x_mm": self.axial_pitch,
            "overlap_roll_length_g_beta_mm": self.overlap_roll_length,
            "contact_line_max_mm": self.contact_line_max,
            "contact_lines_sum_min_max_mm": (None if self.contact_lines_sum is None
                                             else list(self.contact_lines_sum)),
            "angular_velocity_rad_s": (None if self.angular_velocity is None
                                       else list(self.angular_velocity)),
            "reference_velocity_gear1_m_s": self.reference_velocity,
            "pitch_line_velocity_m_s": self.pitch_line_velocity,
            "normal_velocity_m_s": self.normal_velocity,
            "sliding_velocity_A_E_m_s": (None if self.sliding_velocity is None
                                         else list(self.sliding_velocity)),
            "rolling_velocity_m_s": (None if self.rolling_velocity is None
                                     else {k: list(v) for k, v in self.rolling_velocity.items()}),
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
    limit_to_involute: bool = True,
) -> PairBasicData:
    """Basic data of the pair.

    Args:
        given: Parameters as given (normal values for a helical pair).
        section: Transverse section parameters (:func:`helical.transverse_parameters`).
        profiles: Tooth profiles of gear 1 and gear 2 as drawn.
        centre_distance: Operating centre distance (signed, negative internal).
        tip_clearances: ``(clearance at gear 2's root, clearance at gear 1's
            root)`` from :func:`gear_math.tip_root_clearance`.
        limit_to_involute: End the path of contact where either gear's involute
            ends (ISO 21771-1, 5.5.2): the active root diameter ``d_Nf`` is not
            below ``d_Ff``, and the mate's active tip diameter follows (Formulas
            79 to 82 and 86 to 89).  ``False`` takes it from tip form circle to
            tip form circle, as the stress estimates still do.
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

    def pinion_u(rho):  # the point u where the other gear's length of roll is rho
        return rho - span if internal else span - rho

    active_tip = [forms[i][0] for i in range(2)]
    u_e = roll(active_tip[pi], rb[pi])  # pinion tip
    u_a = pinion_u(roll(active_tip[gi], rb[gi]))  # tip of the other gear
    past_involute: List[Optional[float]] = [None, None]
    if limit_to_involute:
        # 5.5.2: the involutes end at d_Ff, so contact cannot go past it.
        start = roll(forms[pi][1], rb[pi])
        end = pinion_u(roll(forms[gi][1], rb[gi]))
        if start - u_a > 1e-9 * m:
            past_involute[pi], u_a = float(start - u_a), start
            active_tip[gi] = float(np.hypot(rb[gi], mate_rho(u_a)))
        if u_e - end > 1e-9 * m:
            past_involute[gi], u_e = float(u_e - end), end
            active_tip[pi] = float(np.hypot(rb[pi], u_e))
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
        path_of_contact=float(max(u_e - u_a, 0.0)),
        backlash_transverse=float(j_bt),
        backlash_normal=float(j_bt * cos_beta_b),
        backlash_circumferential=float(j_wt),
        backlash_radial=float(j_wt / (2 * np.tan(alpha_w))),
        sliding_factor_a=sliding_factor(u_a),
        sliding_factor_e=sliding_factor(u_e),
    )

    # Points of the path of contact (5.5.6) as positions u on the line of action.
    p_bt = float(np.pi * m * np.cos(alpha))
    u_c = float(rb[pi] * np.tan(alpha_w))
    ratio_active = (u_e - u_a) / p_bt
    single = 1 - 1e-12 <= ratio_active < 2
    points = {"A": u_a, "B": u_e - p_bt if single else None, "C": u_c,
              "D": u_a + p_bt if single else None, "E": u_e}

    def rho_of(i, u):  # transverse radius of curvature of gear i at u (= its length of roll)
        if u is None:
            return None
        return float(u) if i == pi else float(mate_rho(u))

    def diameter_at(i, u):
        return 2 * float(np.hypot(rb[i], rho_of(i, u)))

    def equivalent(u):  # 7.4: 1/rho_red = 1/rho_1 + 1/rho_2 (ring concave), normal plane
        if u is None:
            return None
        r1, r2 = u, mate_rho(u)
        if r1 <= 1e-12 or r2 <= 1e-12:
            return None
        inv_rho = 1 / r1 + (-1 / r2 if internal else 1 / r2)
        return float(1 / inv_rho / cos_beta_b) if inv_rho > 0 else None

    alpha_n = np.deg2rad(given.pressure_angle_deg)
    helical = bool(given.helix_angle_deg)
    beta_b = float(np.arcsin(np.sin(beta) * np.cos(alpha_n)))
    helix = {}
    if helical:
        beta_w = float(np.arctan(np.tan(beta_b) * rw[pi] / rb[pi]))
        helix = dict(base_helix_angle_deg=float(np.rad2deg(beta_b)),
                     working_helix_angle_deg=float(np.rad2deg(beta_w)),
                     normal_pitch=float(np.pi * given.module),
                     axial_pitch=float(np.pi * given.module / np.sin(beta)))
        # Herringbone pairs: one helix (b_B, less its rounded middle) for the overlap
        # and the contact lines, which both helices carry.
        width = model3d.overlap_face_width(given)
        helices = 2 if given.herringbone else 1
        if width > 0:
            low, high = contact_line_sum_range(u_e - u_a, width, beta_b, p_bt)
            helix.update(overlap_roll_length=float(width * np.tan(beta_w)),
                         contact_line_max=float(min((u_e - u_a) / np.sin(beta_b),
                                                    width / np.cos(beta_b))),
                         contact_lines_sum=(helices * low, helices * high))
    if internal:
        working_depth = tips[pi] - tips[gi] + a_w
    else:
        working_depth = tips[0] + tips[1] - a_w
    mesh.addendum_path = float(u_e - u_c)
    mesh.dedendum_path = float(u_c - u_a)
    mesh.transverse_pitch = float(np.pi * m)
    mesh.base_pitch = p_bt
    mesh.working_depth = float(working_depth)
    mesh.angular_backlash_deg = tuple(float(np.rad2deg(2 * j_wt / (2 * rw[i]))) for i in range(2))
    mesh.equivalent_curvature = {k: equivalent(points[k]) for k in "BCD"}
    for key, value in helix.items():
        setattr(mesh, key, value)
    if given.speed_n1 > 0:
        # 5.7: omega = pi n / 30; velocities in m/s (lengths in mm).
        omega = [np.pi * given.speed_n1 / 30 * z[0] / abs(t) for t in z]
        mesh.angular_velocity = (float(omega[0]), float(omega[1]))
        mesh.reference_velocity = float(omega[0] * r_ref[0] / 1000)
        mesh.pitch_line_velocity = float(omega[pi] * rw[pi] / 1000)
        mesh.normal_velocity = float(omega[pi] * rb[pi] / 1000)
        mesh.sliding_velocity = (float(sliding_factor(u_a) * mesh.pitch_line_velocity),
                                 float(sliding_factor(u_e) * mesh.pitch_line_velocity))
        mesh.rolling_velocity = {
            key: tuple(float(omega[i] * rho_of(i, points[key]) / 1000) for i in range(2))
            for key in ("A", "E")}

    m_n = given.module
    gears = []
    for i in range(2):
        # Tooth thickness on the tip circle (ISO 21771-1, 9.10).
        s_at = 2 * tips[i] * halves_at(z[i], x[i], b, alpha, tips[i] / m)
        tan_beta_a = np.tan(beta) * tips[i] / r_ref[i]
        s_an = s_at * np.cos(np.arctan(tan_beta_a))
        # A tip chamfer leaves a thinner tip (8.2.2); 9.10 asks for it to be counted.
        s_ak = getattr(profiles[i], 'tip_chamfer_thickness', None) if z[i] > 0 else None
        s_check = s_an if s_ak is None else min(s_an, s_ak * np.cos(np.arctan(tan_beta_a)))
        notes = []
        if s_check < TIP_THICKNESS_GUIDE * m_n - 1e-9:
            label = "s_a" if s_ak is None else "s_aK (with the tip chamfer)"
            s_an_note = s_check
            notes.append(
                f"Tip thickness {label} = {s_an_note:.4f} mm ({s_an_note / m_n:.3f} m) is below "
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
            mate_tip_past_involute=past_involute[i],
            tip_thickness=float(s_at),
            tip_thickness_normal=float(s_an),
            tip_clearance=float(tip_clearances[0] if i == 0 else tip_clearances[1]),
            generating_shift=gear_math.generating_shift(
                (given.driver, given.driven)[i].profile_shift, given.backlash_factor,
                given.pressure_angle_deg),
            specific_sliding_root=sliding[i][0],
            specific_sliding_tip=sliding[i][1],
            notes=notes,
            tip_thickness_chamfered=None if s_ak is None else float(s_ak),
            tooth_depth=float(abs(tips[i] - roots[i])),
            addendum=float(tips[i] - r_ref[i]) if z[i] > 0 else float(r_ref[i] - tips[i]),
            dedendum=float(r_ref[i] - roots[i]) if z[i] > 0 else float(roots[i] - r_ref[i]),
            single_contact_low=(None if not single else
                                diameter_at(i, points["B"] if i == pi else points["D"])),
            single_contact_high=(None if not single else
                                 diameter_at(i, points["D"] if i == pi else points["B"])),
            curvature_points={k: rho_of(i, points[k]) for k in "ABCDE"},
            roll_root_form=roll(forms[i][1], rb[i]),
            roll_tip_form=roll(forms[i][0], rb[i]),
            involute_length=float(abs(roll(forms[i][0], rb[i]) ** 2 - roll(forms[i][1], rb[i]) ** 2)
                                  / (2 * rb[i])),
            lead=float(np.pi * 2 * r_ref[i] / np.tan(beta)) if helical else None,
        )
        curvature = getattr(profiles[i], 'fillet_curvature', None)
        if curvature is not None:
            gear.fillet_curvature_min, gear.fillet_curvature_diameter = curvature
        cutter = getattr(profiles[i], 'shaper_cutter', None)
        if cutter is not None:
            gear.shaper_cutter_teeth, gear.shaper_cutter_outside_diameter = cutter
        gears.append(gear)
    return PairBasicData(gear1=gears[0], gear2=gears[1], mesh=mesh)


def contact_line_sum_range(path: float, width: float, beta_b: float,
                           base_pitch: float) -> Tuple[float, float]:
    """Least and greatest sum of the contact line lengths (ISO 21771-1, 5.5.10).

    In the zone of action (``path`` along the line of action times ``width``
    across the face) the contact lines run at ``beta_b`` to the axis, one
    transverse base pitch apart.  The sum is piecewise linear in the mesh
    position, so its extremes lie where a line passes a corner of the zone.
    """

    t = np.tan(beta_b)
    shift = width * t

    def total(c):
        k_lo = int(np.floor((-shift - c) / base_pitch)) - 1
        k_hi = int(np.ceil((path - c) / base_pitch)) + 1
        out = 0.0
        for k in range(k_lo, k_hi + 1):
            ck = c + k * base_pitch
            y0 = max(0.0, -ck / t)
            y1 = min(width, (path - ck) / t)
            if y1 > y0:
                out += (y1 - y0) / np.cos(beta_b)
        return out

    starts = [v % base_pitch for v in (0.0, path, -shift, path - shift)]
    values = [total(c) for c in starts]
    return float(min(values)), float(max(values))


def halves_at(teeth, shift, backlash, alpha, r):
    """Half angle of the tooth itself at radius ``r`` (module units), any gear."""

    return _space_or_tooth(teeth, shift, backlash, alpha, r)[0]
