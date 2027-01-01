"""Hertz contact stress along the path of contact (report only, issue #40).

A first estimate of the flank pressure of the pair from the torque on gear 1,
the face width and the material of both gears.  Nothing here changes the
drawn geometry, and nothing is computed unless a torque is given.

Model (2D line contact, load uniform across the face width):

* The normal force ``F_bn = F_bt / cos beta_b`` with ``F_bt = 2000 T1 / d_b1``
  acts along the line of action (transverse plane) and is spread evenly over
  all contact lines in mesh: ``w = F_bn / sum(l)`` in N/mm.  For spur gears the
  sum is the face width times the number of tooth pairs in contact, so the
  load is shared equally in double contact (teeth of equal stiffness, without
  profile modifications).  For helical gears the least sum of the contact lines
  (ISO 21771-1, 5.5.10) is used for every point, an upper bound.
* The equivalent radius of curvature in the normal plane (ISO 21771-1, 7.4)
  at a point ``u`` of the path of contact gives the Hertz pressure
  ``sigma_H = Z_E sqrt(w / rho_red)`` with
  ``Z_E = sqrt(1 / (pi ((1 - nu1^2) / E1 + (1 - nu2^2) / E2)))``.

Not covered: the load distribution across the face width (lead crowning, end
relief, misalignment; after the 3D model, issues #42/#43), the effect of
profile modifications and tooth deflection on the load sharing, and the load
factors K of ISO 6336.

For comparison the nominal flank stress of ISO 6336-2 is given with all K
factors 1: ``sigma_H0 = Z_H Z_E Z_eps Z_beta sqrt(F_t / (d_1 b) (u + 1) / u)``
and the single pair tooth contact factors ``Z_B``, ``Z_D``.  These formulas are
the well-known ones of ISO 6336-2; the standard itself was not at hand when
this was written, so they are a scoped first step towards issue #44, not a
rating to the standard.  ``M_1``, ``M_2`` are taken from the points B and D of
the drawn flanks (ISO 6336-2 writes them with the tip diameters); for internal
pairs ``Z_B`` and ``Z_D`` are not given.

Relief recommendation (the second half of issue #40).  The single stiffness
``c'`` and the mesh stiffness ``c_gamma_alpha`` follow ISO 6336-1 method B
(``q'`` polynomial in the virtual numbers of teeth and the profile shifts,
``C_M = 0.8``, ``C_R = 1`` for solid gears, ``C_B`` from the basic rack,
``c' = c'_th C_M C_R C_B cos beta``, ``c_gamma_alpha = c' (0.75 eps_alpha +
0.25)``), again written from the well-known form without the standard at hand.
The suggested tip relief is the deflection of one tooth pair under the load,
``C_a = F_t / (b c')`` (ISO 6336-1 calls this amount the effective tip relief
that just makes up for the deflection; ``K_A = 1``), on each gear's tip, from
one of two start points:

* long relief from the point of single contact next to the tip (D on the
  pinion of FGPG, B on its mate), so the whole double contact zone is relieved;
* short relief from halfway between that point and the tip contact (E, A).

ISO 21771-1 (8.3.2) defines the shape of a relief but no amounts.  This is a
first estimate for one load (no LTCA or FEA): the transmission error, the load
sharing with the relief and the profile crowning are not worked out.  For an
internal pair the relief of the ring tip is given as a root relief of the pinion;
the same amount can be taken off the ring tip instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import model3d
from .models import GearPairParameters

# Points along the path of contact sampled for the curve and the maximum.
SAMPLES = 201


@dataclass
class IsoNominalFlankStress:
    """ISO 6336-2 nominal flank stress, all K factors 1 (step towards issue #44)."""

    zone_factor: float  # Z_H
    contact_ratio_factor: float  # Z_eps
    helix_angle_factor: float  # Z_beta
    tangential_force: float  # F_t on the reference circle, N
    nominal_stress: float  # sigma_H0, MPa
    pinion: int  # 1 or 2: the gear that ISO 6336 calls the pinion
    m1: Optional[float] = None  # M_1 (pinion, inner point of single contact)
    m2: Optional[float] = None  # M_2 (wheel)
    single_pair_factor_pinion: Optional[float] = None  # Z_B
    single_pair_factor_wheel: Optional[float] = None  # Z_D

    def to_dict(self) -> Dict[str, object]:
        return {
            "Z_H": self.zone_factor, "Z_eps": self.contact_ratio_factor,
            "Z_beta": self.helix_angle_factor, "F_t_N": self.tangential_force,
            "sigma_H0_MPa": self.nominal_stress, "pinion_gear": self.pinion,
            "M1": self.m1, "M2": self.m2, "Z_B": self.single_pair_factor_pinion,
            "Z_D": self.single_pair_factor_wheel,
        }


@dataclass
class ContactStressReport:
    """Hertz contact stress of the pair (MPa) from a torque on gear 1."""

    torque: float  # T1, N m
    face_width: float  # common face width b, mm (0 = not given)
    note: Optional[str] = None  # why nothing was computed
    base_force: Optional[float] = None  # F_bt, N (transverse, along the line of action)
    normal_force: Optional[float] = None  # F_bn, N (normal plane)
    elasticity_factor: Optional[float] = None  # Z_E, sqrt(MPa)
    helical: bool = False
    contact_lines_min: Optional[float] = None  # least sum of the contact lines (helical), mm
    # sigma_H at A to E (None where it is not defined), the line load there (N/mm)
    # and the number of tooth pairs in contact (spur gears).
    points: Dict[str, Optional[float]] = field(default_factory=dict)
    line_load: Dict[str, Optional[float]] = field(default_factory=dict)
    pairs: Dict[str, Optional[int]] = field(default_factory=dict)
    # Largest sigma_H along the path and where: diameters on gear 1 and gear 2.
    maximum: Optional[float] = None
    maximum_diameters: Optional[Tuple[float, float]] = None
    # Curve along the path of contact: (diameter on gear 1, diameter on gear 2, sigma_H).
    curve: List[Tuple[float, float, float]] = field(default_factory=list)
    iso: Optional[IsoNominalFlankStress] = None
    relief: Optional["ReliefRecommendation"] = None

    def lines(self) -> List[str]:
        if self.note is not None:
            return [f"T1 = {self.torque:g} N m: {self.note}"]

        def mpa(value):
            return "-" if value is None else f"{value:.1f}"
        sigma = "/".join(mpa(self.points.get(k)) for k in "ABCDE")
        load = (f"least sum of contact lines {self.contact_lines_min:.4f} mm (upper bound)"
                if self.helical else
                "pairs in contact at A/B/C/D/E = " + "/".join(
                    "-" if self.pairs.get(k) is None else str(self.pairs[k]) for k in "ABCDE"))
        out = [
            f"T1 = {self.torque:g} N m, b = {self.face_width:.4f} mm: F_bt = {self.base_force:.2f} N, "
            f"F_bn = {self.normal_force:.2f} N, Z_E = {self.elasticity_factor:.2f} sqrt(MPa); {load}",
            f"Hertz sigma_H at A/B/C/D/E = {sigma} MPa; maximum {mpa(self.maximum)} MPa at d1 = "
            f"{self.maximum_diameters[0]:.4f}, d2 = {self.maximum_diameters[1]:.4f} mm "
            f"(load uniform across the face width, no load factors)",
        ]
        if self.iso is not None:
            iso = self.iso
            line = (f"ISO 6336-2 nominal (K = 1): Z_H = {iso.zone_factor:.4f}, Z_eps = "
                    f"{iso.contact_ratio_factor:.4f}, Z_beta = {iso.helix_angle_factor:.4f}, "
                    f"F_t = {iso.tangential_force:.2f} N, sigma_H0 = {iso.nominal_stress:.1f} MPa")
            if iso.single_pair_factor_pinion is not None:
                line += (f"; Z_B = {iso.single_pair_factor_pinion:.4f} (gear {iso.pinion}), Z_D = "
                         f"{iso.single_pair_factor_wheel:.4f} (gear {3 - iso.pinion})")
            out.append(line)
        if self.relief is not None:
            out += self.relief.lines()
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "torque_T1_Nm": self.torque,
            "face_width_mm": self.face_width,
            "note": self.note,
            "F_bt_N": self.base_force,
            "F_bn_N": self.normal_force,
            "Z_E": self.elasticity_factor,
            "contact_lines_min_mm": self.contact_lines_min,
            "sigma_H_at_points_MPa": dict(self.points),
            "line_load_at_points_N_mm": dict(self.line_load),
            "pairs_in_contact_at_points": dict(self.pairs),
            "sigma_H_max_MPa": self.maximum,
            "sigma_H_max_at_d1_d2_mm": None if self.maximum_diameters is None else list(self.maximum_diameters),
            "curve_d1_d2_sigma_H": [list(p) for p in self.curve],
            "iso_6336_2_nominal": None if self.iso is None else self.iso.to_dict(),
            "relief_recommendation": None if self.relief is None else self.relief.to_dict(),
        }


# ISO 6336-1 method B, coefficients C1 to C9 of q' (mm um / N).
Q_COEFFICIENTS = (0.04723, 0.15551, 0.25791, -0.00635, -0.11654, -0.00193, -0.24188,
                  0.00529, 0.00182)
STIFFNESS_C_M = 0.8  # theoretical to measured single stiffness
STIFFNESS_C_R = 1.0  # solid gear blanks (no web or rim)


@dataclass
class GearRelief:
    """Suggested relief at one gear's tip contact (mm)."""

    gear: int  # 1 or 2: the gear whose flank gets the relief
    kind: str  # "tip" or "root" (root relief of the pinion for a ring tip)
    amount: float  # C_alpha_a (or C_alpha_f), mm
    long_start: float  # start diameter of a long relief, mm
    short_start: float  # start diameter of a short relief, mm
    end_diameter: float  # where the relief ends (the contact at A or E), mm
    given: Optional[Tuple[float, float]] = None  # (amount, start diameter) given on this flank

    def to_dict(self) -> Dict[str, object]:
        return {"gear": self.gear, "kind": self.kind, "amount_mm": self.amount,
                "long_relief_start_diameter_mm": self.long_start,
                "short_relief_start_diameter_mm": self.short_start,
                "contact_end_diameter_mm": self.end_diameter,
                "given_amount_and_start_mm": None if self.given is None else list(self.given)}


@dataclass
class ReliefRecommendation:
    """Tooth deflection and suggested profile relief (issue #40, first estimate)."""

    single_stiffness: float  # c', N/(mm um)
    mesh_stiffness: float  # c_gamma_alpha, N/(mm um)
    deflection: float  # F_t / (b c'), mm
    reliefs: List[GearRelief] = field(default_factory=list)
    note: Optional[str] = None

    def lines(self) -> List[str]:
        out = [f"Relief (ISO 6336-1 method B stiffness): c' = {self.single_stiffness:.2f}, c_gamma_alpha = "
               f"{self.mesh_stiffness:.2f} N/(mm um); deflection of one pair F_t/(b c') = "
               f"{self.deflection * 1000:.1f} um"]
        for r in self.reliefs:
            symbol = "C_alpha_a" if r.kind == "tip" else "C_alpha_f"
            text = (f"Relief suggestion gear {r.gear} {r.kind}: {symbol} = {r.amount:.4f} mm from "
                    f"d = {r.long_start:.4f} (long) or {r.short_start:.4f} mm (short) to "
                    f"{r.end_diameter:.4f} mm")
            if r.given is not None:
                text += f"; given {r.given[0]:.4f} mm from {r.given[1]:.4f} mm"
            out.append(text)
        if self.note:
            out.append(f"Relief note: {self.note}")
        return out

    def to_dict(self) -> Dict[str, object]:
        return {"single_stiffness_c_prime_N_mm_um": self.single_stiffness,
                "mesh_stiffness_c_gamma_alpha_N_mm_um": self.mesh_stiffness,
                "deflection_one_pair_mm": self.deflection,
                "reliefs": [r.to_dict() for r in self.reliefs], "note": self.note}


def single_stiffness(given: GearPairParameters) -> float:
    """c' of ISO 6336-1 method B in N/(mm um) for the pair as given (solid gear blanks).

    A ring gear counts with an infinite virtual number of teeth.
    """

    beta = np.deg2rad(given.helix_angle_deg)
    alpha_n = np.deg2rad(given.pressure_angle_deg)
    beta_b = np.arcsin(np.sin(beta) * np.cos(alpha_n))
    specs = (given.driver, given.driven)

    def virtual(z):
        return z / (np.cos(beta_b) ** 2 * np.cos(beta))
    # Pinion of ISO 6336: the external gear with fewer teeth.
    if specs[0].teeth < 0 or (specs[1].teeth > 0 and specs[1].teeth < specs[0].teeth):
        g1, g2 = specs[1], specs[0]
    else:
        g1, g2 = specs[0], specs[1]
    inv_zn1 = 1 / virtual(g1.teeth)
    inv_zn2 = 0.0 if g2.teeth < 0 else 1 / virtual(g2.teeth)
    x1, x2 = g1.profile_shift, g2.profile_shift
    c = Q_COEFFICIENTS
    q = (c[0] + c[1] * inv_zn1 + c[2] * inv_zn2 + c[3] * x1 + c[4] * x1 * inv_zn1 + c[5] * x2
         + c[6] * x2 * inv_zn2 + c[7] * x1 ** 2 + c[8] * x2 ** 2)

    def basic_rack(gear_type):
        h_fp = given.rack_factors(gear_type)[1]  # dedendum of the basic rack, factor of m_n
        return (1 + 0.5 * (1.2 - h_fp)) * (1 - 0.02 * (20 - given.pressure_angle_deg))
    c_b = 0.5 * (basic_rack('driver') + basic_rack('driven'))
    return float(1 / q * STIFFNESS_C_M * STIFFNESS_C_R * c_b * np.cos(beta))


def elasticity_factor(e1: float, nu1: float, e2: float, nu2: float) -> float:
    """Z_E in sqrt(MPa) from the moduli of elasticity (MPa) and Poisson's ratios."""

    return float(np.sqrt(1 / (np.pi * ((1 - nu1 ** 2) / e1 + (1 - nu2 ** 2) / e2))))


def pair_contact_stress(given: GearPairParameters, section: GearPairParameters,
                        basic) -> Optional[ContactStressReport]:
    """Contact stress of the pair, or ``None`` without a torque.

    Args:
        given: Parameters as given (normal values for a helical pair).
        section: Transverse section parameters.
        basic: :class:`basic_data.PairBasicData` of the pair.
    """

    torque = float(given.torque_t1)
    if not torque > 0:
        return None
    width = model3d.loaded_face_width(given)  # both helices of a herringbone pair
    report = ContactStressReport(torque=torque, face_width=float(width))
    if not width > 0:
        report.note = "the contact stress needs the face width (face_width)"
        return report

    gears = (basic.gear1, basic.gear2)
    mesh = basic.mesh
    pi, gi = (0, 1) if gears[0].teeth > 0 else (1, 0)
    internal = gears[gi].teeth < 0
    rho_p = gears[pi].curvature_points
    rho_g = gears[gi].curvature_points
    u_a, u_c, u_e = rho_p["A"], rho_p["C"], rho_p["E"]
    span = (rho_g["C"] - u_c) if internal else (rho_g["C"] + u_c)
    rb = [g.base_diameter / 2 for g in gears]
    p_bt = mesh.base_pitch
    beta_b = np.deg2rad(mesh.base_helix_angle_deg or 0.0)
    cos_beta_b = float(np.cos(beta_b))
    helical = bool(given.helix_angle_deg)

    def mate(u):
        return u + span if internal else span - u

    def rho_red(u):  # normal plane (ISO 21771-1, 7.4)
        r1, r2 = u, mate(u)
        if r1 <= 1e-12 or r2 <= 1e-12:
            return None
        inv = 1 / r1 + (-1 / r2 if internal else 1 / r2)
        return 1 / inv / cos_beta_b if inv > 0 else None

    def pairs_at(u):  # tooth pairs in contact when one pair is at u (spur)
        eps = 1e-9 * max(1.0, p_bt)
        n, k = 1, 1
        while True:
            more = 0
            for v in (u + k * p_bt, u - k * p_bt):
                if u_a + eps < v < u_e - eps:
                    more += 1
            if not more and (u + k * p_bt > u_e and u - k * p_bt < u_a):
                return n
            n += more
            k += 1

    f_bt = 2000 * torque / gears[0].base_diameter
    f_bn = f_bt / cos_beta_b
    e1, nu1 = given.material('driver')
    e2, nu2 = given.material('driven')
    z_e = elasticity_factor(e1, nu1, e2, nu2)
    report.base_force = float(f_bt)
    report.normal_force = float(f_bn)
    report.elasticity_factor = z_e
    report.helical = helical
    if helical:
        lines_min = (mesh.contact_lines_sum[0] if mesh.contact_lines_sum is not None else None)
        if not lines_min or lines_min <= 0:
            report.note = "the least sum of the contact lines is zero (path of contact too short)"
            return report
        report.contact_lines_min = float(lines_min)

    def load_at(u):
        if helical:
            return f_bn / report.contact_lines_min, None
        n = pairs_at(u)
        return f_bn / (n * width), n

    def stress(u):
        if u is None:
            return None, None, None
        rho = rho_red(u)
        w, n = load_at(u)
        if rho is None:
            return None, w, n
        return float(z_e * np.sqrt(w / rho)), float(w), n

    def diameter(i, u):
        rho = u if i == pi else mate(u)
        return 2 * float(np.hypot(rb[i], rho))

    for key in "ABCDE":
        s, w, n = stress(rho_p[key])
        report.points[key] = s
        report.line_load[key] = w
        report.pairs[key] = n

    samples = list(np.linspace(u_a, u_e, SAMPLES))
    samples += [u for u in (rho_p["B"], rho_p["D"]) if u is not None]
    best = None
    for u in sorted(samples):
        s = stress(u)[0]
        if s is None:
            continue
        report.curve.append((diameter(0, u), diameter(1, u), s))
        if best is None or s > best[0]:
            best = (s, u)
    if best is not None:
        report.maximum = best[0]
        report.maximum_diameters = (diameter(0, best[1]), diameter(1, best[1]))

    report.iso = _iso_nominal(given, section, basic, pi, gi, internal, width, torque, z_e, rho_p, rho_g)
    report.relief = _relief(given, basic, pi, gi, internal, width, report.iso.tangential_force,
                            rho_p, diameter, mate)
    return report


def _relief(given, basic, pi, gi, internal, width, f_t, rho_p, diameter, mate) -> ReliefRecommendation:
    mesh = basic.mesh
    c_single = single_stiffness(given)
    eps_alpha = mesh.path_of_contact / mesh.base_pitch
    amount = f_t / (width * c_single) / 1000  # um -> mm
    rec = ReliefRecommendation(single_stiffness=c_single, mesh_stiffness=float(c_single * (0.75 * eps_alpha + 0.25)),
                               deflection=float(amount))
    if rho_p["B"] is None:
        rec.note = ("no single tooth contact over the drawn flanks (contact ratio not between 1 and 2), "
                    "so no relief start is suggested")
        return rec
    gear_types = ('driver', 'driven')
    u_a, u_b, u_d, u_e = rho_p["A"], rho_p["B"], rho_p["D"], rho_p["E"]

    def given_relief(i, kind):
        tip_amount, tip_d, root_amount, root_d = given.profile_relief(gear_types[i])
        pair = (tip_amount, tip_d) if kind == "tip" else (root_amount, root_d)
        return (float(pair[0]), float(pair[1])) if pair[0] > 0 else None

    # Tip of the pinion of FGPG (gear pi) meets the mate at E; single contact ends at D.
    rec.reliefs.append(GearRelief(gear=pi + 1, kind="tip", amount=float(amount),
                                  long_start=diameter(pi, u_d), short_start=diameter(pi, (u_d + u_e) / 2),
                                  end_diameter=diameter(pi, u_e), given=given_relief(pi, "tip")))
    # The mate's tip meets the pinion at A; single contact starts at B.
    if internal:
        rec.reliefs.append(GearRelief(gear=pi + 1, kind="root", amount=float(amount),
                                      long_start=diameter(pi, u_b), short_start=diameter(pi, (u_a + u_b) / 2),
                                      end_diameter=diameter(pi, u_a), given=given_relief(pi, "root")))
        rec.note = ("the relief for the ring's tip is given as a root relief of the pinion; the same amount "
                    "can be taken off the ring's tip instead")
    else:
        rec.reliefs.append(GearRelief(gear=gi + 1, kind="tip", amount=float(amount),
                                      long_start=diameter(gi, u_b), short_start=diameter(gi, (u_a + u_b) / 2),
                                      end_diameter=diameter(gi, u_a), given=given_relief(gi, "tip")))
    rec.reliefs.sort(key=lambda r: r.gear)
    return rec


def _iso_nominal(given, section, basic, pi, gi, internal, width, torque, z_e,
                 rho_p, rho_g) -> IsoNominalFlankStress:
    gears = (basic.gear1, basic.gear2)
    mesh = basic.mesh
    alpha_t = np.deg2rad(section.pressure_angle_deg)
    alpha_wt = np.deg2rad(mesh.working_pressure_angle_deg)
    beta = np.deg2rad(given.helix_angle_deg)
    beta_b = np.deg2rad(mesh.base_helix_angle_deg or 0.0)
    eps_alpha = mesh.path_of_contact / mesh.base_pitch
    eps_beta = model3d.overlap_face_width(given) * np.sin(beta) / (np.pi * given.module)
    z_h = float(np.sqrt(2 * np.cos(beta_b) * np.cos(alpha_wt) / (np.cos(alpha_t) ** 2 * np.sin(alpha_wt))))
    if eps_beta >= 1:
        z_eps = float(np.sqrt(1 / eps_alpha))
    else:
        z_eps = float(np.sqrt(max((4 - eps_alpha) / 3 * (1 - eps_beta) + eps_beta / eps_alpha, 0.0)))
    z_beta = float(np.sqrt(1 / np.cos(beta)))
    # ISO 6336 pinion: the gear with fewer teeth (the external gear of an internal pair).
    if internal:
        p_idx, w_idx = pi, gi
    else:
        p_idx, w_idx = (0, 1) if abs(gears[0].teeth) <= abs(gears[1].teeth) else (1, 0)
    d_p = gears[p_idx].reference_diameter
    u_ratio = gears[w_idx].teeth / gears[p_idx].teeth  # negative for an internal pair
    f_t = 2000 * torque / gears[0].reference_diameter
    sigma_h0 = z_h * z_e * z_eps * z_beta * np.sqrt(f_t / (d_p * width) * (u_ratio + 1) / u_ratio)
    iso = IsoNominalFlankStress(zone_factor=z_h, contact_ratio_factor=z_eps, helix_angle_factor=z_beta,
                                tangential_force=float(f_t), nominal_stress=float(sigma_h0),
                                pinion=p_idx + 1)
    if internal or rho_p["B"] is None:
        return iso

    # M = sqrt(rho_1C rho_2C / (rho_1X rho_2X)) at the inner point of single
    # contact X of each gear: B for the pinion of FGPG (gear pi), D for its mate.
    def m_at(key):
        return float(np.sqrt(rho_p["C"] * rho_g["C"] / (rho_p[key] * rho_g[key])))
    m_inner = {pi: m_at("B"), gi: m_at("D")}
    m1, m2 = m_inner[p_idx], m_inner[w_idx]

    def single(m):
        if eps_beta >= 1:
            return 1.0
        return float(max(1.0, m - eps_beta * (m - 1)))
    iso.m1, iso.m2 = m1, m2
    iso.single_pair_factor_pinion = single(m1)
    iso.single_pair_factor_wheel = single(m2)
    return iso
