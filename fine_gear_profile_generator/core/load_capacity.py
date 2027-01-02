"""ISO 6336 load capacity of the pair: load factors, stresses and safety factors (issue #44).

Report only, and only when one of the ISO 6336 inputs (``RATING_OPTIONS`` in
:mod:`.models`) is given.  It builds on the contact stress report of
:mod:`.contact_stress` (torque T1 and face width, ``F_t``, ``sigma_H0``, ``Z_B``,
``Z_D``, the stiffness ``c'`` and ``c_gamma_alpha``) and on the root form
factors ``Y_F``, ``Y_S`` of each drawn fillet (ISO 6336-3 method B).

REFERENCE VALUES.  The ISO 6336 texts were not at hand when this was written.
Every formula here is the generally known form of ISO 6336-1, -2, -3 (and the
material limits of -5 are inputs, not values from its tables).  The report
says so on its first line, and :data:`CHECK_AGAINST_STANDARD` lists every item
to verify against the standard once the texts are available
(``docs/iso6336-check.md`` keeps the same list).

Load factors.  Each factor is taken as given; when it is not given:

* ``K_A``, ``K_v``: 1 (assumed, flagged in the report).
* ``K_H_beta``: from the effective mesh misalignment ``F_beta_y`` (um) when it
  is given, method B form: with ``F_m / b = F_t K_A K_v / b`` and
  ``c_gamma_beta = 0.85 c_gamma_alpha``, ``K_H_beta = 1 + F_beta_y c_gamma_beta
  / (2 F_m / b)`` while that ratio is below 1, else ``sqrt(2 F_beta_y
  c_gamma_beta / (F_m / b))``; otherwise 1 (assumed).
* ``K_F_beta = K_H_beta ** N_F`` with ``N_F = (b/h)^2 / (1 + b/h + (b/h)^2)``,
  ``b/h`` the smaller of the two gears' ratios of face width to tooth depth,
  at least 3.
* ``K_H_alpha``, ``K_F_alpha``: from the base pitch deviation ``f_pb`` (um) and
  the running-in allowance ``y_alpha`` (um) when ``f_pb`` is given, method B
  form: with ``F_tH = F_t K_A K_v K_H_beta``, for ``eps_gamma <= 2``
  ``K = eps_gamma / 2 (0.9 + 0.4 c_gamma_alpha (f_pb - y_alpha) / (F_tH / b))``,
  else ``K = 0.9 + 0.4 sqrt(2 (eps_gamma - 1) / eps_gamma) c_gamma_alpha
  (f_pb - y_alpha) / (F_tH / b)``; ``K_H_alpha`` is kept between 1 and
  ``eps_gamma / (eps_alpha Z_eps^2)``, ``K_F_alpha`` between 1 and
  ``eps_gamma / (0.25 eps_alpha + 0.75)``.  A ``K_H_alpha`` given directly is
  used for ``K_F_alpha`` too.  Otherwise both are 1 (assumed).

Contact (ISO 6336-2 form): ``sigma_H = Z_B,D sigma_H0 sqrt(K_A K_v K_H_beta
K_H_alpha)`` for each gear (``Z_B`` for the ISO pinion, ``Z_D`` for the wheel;
1 where they are not given, as for an internal pair), ``sigma_HG = sigma_Hlim
Z_NT (Z_L Z_v Z_R Z_W Z_X)`` and ``S_H = sigma_HG / sigma_H``.

Root (ISO 6336-3 form): ``sigma_F = F_t / (b_F m_n) Y_F Y_S Y_beta Y_B Y_DT
K_A K_v K_F_beta K_F_alpha`` with ``Y_F``, ``Y_S`` of the drawn fillet, ``Y_beta
= 1 - eps_beta beta / 120 deg`` (``eps_beta`` at most 1, ``beta`` at most 30
deg), ``Y_B = 1`` (solid rim) and ``Y_DT = 1``; ``b_F`` is the gear's own face
width, at most the common face width plus one normal module on each side.
``sigma_FG = sigma_Flim Y_ST Y_NT (Y_delta_relT Y_R_relT Y_X)`` with ``Y_ST =
2`` and ``S_F = sigma_FG / sigma_F``.  A ring gear has no ``Y_F``, ``Y_S`` in
FGPG, so it gets no root rating.

Not covered: ``K_v`` from the speed and accuracy (method B resonance), life
factors from the number of load cycles, the lubricant, velocity, roughness,
work hardening and size factors (one product input each for contact and
root), the rim factor of a thin rim and the deep tooth factor.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import model3d
from .models import GearPairParameters

REFERENCE_NOTE = ("reference values: ISO 6336 formulas in their generally known form, not yet "
                  "checked against the standard text (see docs/iso6336-check.md)")

STRESS_CORRECTION_TEST_GEAR = 2.0  # Y_ST of the standard reference test gear
FACE_STIFFNESS_RATIO = 0.85  # c_gamma_beta / c_gamma_alpha
MIN_WIDTH_TO_DEPTH = 3.0  # least b/h in N_F

# Items to check against the ISO 6336 texts: (part, key, what).  The same list
# is in docs/iso6336-check.md (a test keeps the two in step).
CHECK_AGAINST_STANDARD: Tuple[Tuple[str, str, str], ...] = (
    ("6336-1", "K_A", "application factor: guidance values by driving and driven machine (input here)"),
    ("6336-1", "K_v", "dynamic factor: method B resonance ratio N, ranges and the C_v/B factors "
                      "(input here, 1 when not given)"),
    ("6336-1", "c_prime", "single stiffness c' (method B): q' coefficients C1 to C9, C_M = 0.8, C_R, "
                          "C_B and cos(beta) (PR #71)"),
    ("6336-1", "c_gamma", "mesh stiffness c_gamma_alpha = c' (0.75 eps_alpha + 0.25) and "
                          "c_gamma_beta = 0.85 c_gamma_alpha"),
    ("6336-1", "K_H_beta", "face load factor from F_beta_y: both branches and the limit at 1"),
    ("6336-1", "F_beta_y", "effective misalignment from F_beta_x and running-in (input here)"),
    ("6336-1", "N_F", "exponent N_F, which b/h (smaller of the two gears) and the least b/h = 3"),
    ("6336-1", "K_H_alpha", "transverse load factor (method B): both eps_gamma branches, F_tH and "
                            "the upper limits of K_H_alpha and K_F_alpha"),
    ("6336-1", "y_alpha", "running-in allowance y_alpha by material (input here)"),
    ("6336-1", "line_load_floor", "whether a least line load (such as 100 N/mm) applies in K_v, "
                                  "K_H_beta or K_H_alpha (none applied here)"),
    ("6336-2", "Z_H", "zone factor (PR #70)"),
    ("6336-2", "Z_E", "elasticity factor (PR #70)"),
    ("6336-2", "Z_eps", "contact ratio factor, both eps_beta branches (PR #70)"),
    ("6336-2", "Z_beta", "helix angle factor sqrt(1/cos(beta)) (PR #70; edition dependent)"),
    ("6336-2", "Z_B_Z_D", "single pair tooth contact factors: M_1, M_2 from the drawn flanks, the "
                          "helical blend and the internal pair (taken as 1 here)"),
    ("6336-2", "sigma_H", "sigma_H = Z_B,D sigma_H0 sqrt(K_A K_v K_H_beta K_H_alpha) and sigma_H0 "
                          "with u negative for an internal pair"),
    ("6336-2", "Z_NT", "life factor curves by material (input here)"),
    ("6336-2", "Z_other", "Z_L, Z_v, Z_R, Z_W, Z_X (one product input here)"),
    ("6336-2", "S_H", "S_H = sigma_HG / sigma_H with sigma_HG = sigma_Hlim Z_NT Z_L Z_v Z_R Z_W Z_X"),
    ("6336-3", "Y_F_Y_S", "form and stress correction factors (method B), load at the outer point "
                          "of single contact, helical virtual gear (earlier PRs)"),
    ("6336-3", "Y_beta", "helix angle factor (1 - eps_beta beta/120 deg form; edition dependent)"),
    ("6336-3", "Y_B", "rim thickness factor (1 here, solid rim)"),
    ("6336-3", "Y_DT", "deep tooth factor (1 here)"),
    ("6336-3", "b_F", "face width at the root: own width, at most common width plus one module "
                      "each side"),
    ("6336-3", "sigma_F", "sigma_F = F_t / (b m_n) Y_F Y_S Y_beta Y_B Y_DT K_A K_v K_F_beta K_F_alpha"),
    ("6336-3", "Y_ST", "stress correction factor of the reference test gear Y_ST = 2"),
    ("6336-3", "Y_NT", "life factor curves by material (input here)"),
    ("6336-3", "Y_other", "Y_delta_relT, Y_R_relT, Y_X (one product input here)"),
    ("6336-3", "S_F", "S_F = sigma_FG / sigma_F with sigma_FG = sigma_Flim Y_ST Y_NT Y_delta_relT "
                      "Y_R_relT Y_X"),
    ("6336-5", "sigma_lim", "material limits sigma_Hlim, sigma_Flim by material, heat treatment and "
                            "quality grade (inputs here, no defaults)"),
)


@dataclass
class RatingFactor:
    """One factor of the rating and where its value came from."""

    value: float
    source: str  # 'given', 'assumed' (1, not given) or how it was worked out

    @property
    def assumed(self) -> bool:
        return self.source == 'assumed'

    def to_dict(self) -> Dict[str, object]:
        return {"value": self.value, "source": self.source}


@dataclass
class GearRating:
    """Contact and root rating of one gear."""

    gear: int  # 1 or 2
    contact_stress: Optional[float] = None  # sigma_H, MPa
    single_pair_factor: Optional[float] = None  # Z_B or Z_D used
    single_pair_symbol: str = "Z_B"
    contact_limit: Optional[float] = None  # sigma_Hlim, MPa
    contact_life_factor: float = 1.0  # Z_NT
    contact_strength: Optional[float] = None  # sigma_HG, MPa
    contact_safety: Optional[float] = None  # S_H
    contact_permissible: Optional[float] = None  # sigma_HP = sigma_HG / S_Hmin, MPa
    root_face_width: Optional[float] = None  # b_F, mm
    form_factor: Optional[float] = None  # Y_F
    stress_correction: Optional[float] = None  # Y_S
    root_stress: Optional[float] = None  # sigma_F, MPa
    bending_limit: Optional[float] = None  # sigma_Flim, MPa
    bending_life_factor: float = 1.0  # Y_NT
    bending_strength: Optional[float] = None  # sigma_FG, MPa
    bending_safety: Optional[float] = None  # S_F
    bending_permissible: Optional[float] = None  # sigma_FP = sigma_FG / S_Fmin, MPa
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "gear": self.gear, "sigma_H_MPa": self.contact_stress,
            self.single_pair_symbol: self.single_pair_factor,
            "sigma_Hlim_MPa": self.contact_limit, "Z_NT": self.contact_life_factor,
            "sigma_HG_MPa": self.contact_strength, "S_H": self.contact_safety,
            "sigma_HP_MPa": self.contact_permissible,
            "b_F_mm": self.root_face_width, "Y_F": self.form_factor, "Y_S": self.stress_correction,
            "sigma_F_MPa": self.root_stress, "sigma_Flim_MPa": self.bending_limit,
            "Y_NT": self.bending_life_factor, "sigma_FG_MPa": self.bending_strength,
            "S_F": self.bending_safety, "sigma_FP_MPa": self.bending_permissible,
            "notes": list(self.notes),
        }


@dataclass
class LoadCapacityReport:
    """ISO 6336 load capacity of the pair (reference values, issue #44)."""

    note: Optional[str] = None  # why nothing was computed
    factors: Dict[str, RatingFactor] = field(default_factory=dict)
    # Other values used: eps_alpha, eps_beta, eps_gamma, N_F, b/h, Y_beta, F_t, b.
    values: Dict[str, float] = field(default_factory=dict)
    gears: List[GearRating] = field(default_factory=list)
    min_safety_contact: Optional[float] = None
    min_safety_bending: Optional[float] = None

    @property
    def assumed(self) -> List[str]:
        return [name for name, f in self.factors.items() if f.assumed]

    def lines(self) -> List[str]:
        if self.note is not None:
            return [f"ISO 6336: {self.note}"]
        out = [f"ISO 6336 rating, {REFERENCE_NOTE}"]
        out.append("Factors: " + ", ".join(
            f"{name} = {f.value:.4f} ({f.source})" for name, f in self.factors.items()))
        v = self.values
        out.append(f"eps_alpha = {v['eps_alpha']:.4f}, eps_beta = {v['eps_beta']:.4f}, eps_gamma = "
                   f"{v['eps_gamma']:.4f}, F_t = {v['F_t_N']:.2f} N, b = {v['b_mm']:.4f} mm, "
                   f"Y_beta = {v['Y_beta']:.4f}")
        for g in self.gears:
            out += self._gear_lines(g)
        if self.assumed:
            out.append("Taken as 1 (not given): " + ", ".join(self.assumed))
        return out

    def _gear_lines(self, g: GearRating) -> List[str]:
        def mpa(value):
            return "-" if value is None else f"{value:.1f}"

        def verdict(safety, minimum):
            if safety is None or minimum is None:
                return ""
            return f" ({'at least' if safety >= minimum else 'BELOW'} {minimum:g})"
        out = []
        text = (f"Gear {g.gear} contact: sigma_H = {mpa(g.contact_stress)} MPa "
                f"({g.single_pair_symbol} = {g.single_pair_factor:.4f})")
        if g.contact_strength is not None:
            text += (f", sigma_HG = {mpa(g.contact_strength)} MPa (sigma_Hlim {g.contact_limit:g}, "
                     f"Z_NT {g.contact_life_factor:g}), S_H = {g.contact_safety:.3f}"
                     f"{verdict(g.contact_safety, self.min_safety_contact)}")
        else:
            text += ", S_H needs sigma_Hlim"
        out.append(text)
        if g.root_stress is not None:
            text = (f"Gear {g.gear} root: sigma_F = {mpa(g.root_stress)} MPa (Y_F = {g.form_factor:.3f}, "
                    f"Y_S = {g.stress_correction:.3f}, b_F = {g.root_face_width:.4f} mm)")
            if g.bending_strength is not None:
                text += (f", sigma_FG = {mpa(g.bending_strength)} MPa (sigma_Flim {g.bending_limit:g}, "
                         f"Y_ST 2, Y_NT {g.bending_life_factor:g}), S_F = {g.bending_safety:.3f}"
                         f"{verdict(g.bending_safety, self.min_safety_bending)}")
            else:
                text += ", S_F needs sigma_Flim"
            out.append(text)
        out += [f"Gear {g.gear} note: {n}" for n in g.notes]
        return out

    def to_dict(self) -> Dict[str, object]:
        return {
            "reference_only": REFERENCE_NOTE,
            "note": self.note,
            "factors": {name: f.to_dict() for name, f in self.factors.items()},
            "values": dict(self.values),
            "S_Hmin": self.min_safety_contact,
            "S_Fmin": self.min_safety_bending,
            "gears": [g.to_dict() for g in self.gears],
            "assumed_1": self.assumed,
        }


def _factor(given_value: Optional[float]) -> RatingFactor:
    return RatingFactor(1.0, 'assumed') if given_value is None else RatingFactor(float(given_value), 'given')


def _gear_factor(given: GearPairParameters, attr: str, gear_type: str) -> RatingFactor:
    """A per-gear input; gear 2 takes the gear 1 value when its own is not given."""

    factor = _factor(given.rating_input(attr, gear_type))
    if gear_type == 'driven' and getattr(given, 'driven_' + attr) is None and not factor.assumed:
        factor.source = 'given for gear 1'
    return factor


def face_load_factor(misalignment: float, c_gamma_alpha: float, mean_line_load: float) -> float:
    """``K_H_beta`` from ``F_beta_y`` (um), ``c_gamma_alpha`` (N/(mm um)) and ``F_m / b`` (N/mm)."""

    c_gamma_beta = FACE_STIFFNESS_RATIO * c_gamma_alpha
    ratio = misalignment * c_gamma_beta / (2 * mean_line_load)
    if ratio < 1:
        return float(1 + ratio)
    return float(np.sqrt(2 * misalignment * c_gamma_beta / mean_line_load))


def face_load_exponent(width_to_depth: float) -> float:
    """``N_F`` from ``b/h`` (at least :data:`MIN_WIDTH_TO_DEPTH`)."""

    r = max(float(width_to_depth), MIN_WIDTH_TO_DEPTH)
    return r * r / (1 + r + r * r)


def transverse_load_factors(pitch_deviation: float, running_in: float, c_gamma_alpha: float,
                            line_load_h: float, eps_alpha: float, eps_gamma: float,
                            z_eps: float) -> Tuple[float, float]:
    """``(K_H_alpha, K_F_alpha)`` from ``f_pb``, ``y_alpha`` (um) and ``F_tH / b`` (N/mm)."""

    term = c_gamma_alpha * (pitch_deviation - running_in) / line_load_h
    if eps_gamma <= 2:
        k = eps_gamma / 2 * (0.9 + 0.4 * term)
    else:
        k = 0.9 + 0.4 * np.sqrt(2 * (eps_gamma - 1) / eps_gamma) * term
    k_h = float(min(max(k, 1.0), eps_gamma / (eps_alpha * z_eps ** 2)))
    k_f = float(min(max(k, 1.0), eps_gamma / (0.25 * eps_alpha + 0.75)))
    return k_h, k_f


def helix_factor_root(eps_beta: float, beta_deg: float) -> float:
    """``Y_beta = 1 - eps_beta beta / 120 deg`` (``eps_beta`` at most 1, ``beta`` at most 30 deg)."""

    return float(1 - min(eps_beta, 1.0) * min(abs(beta_deg), 30.0) / 120.0)


def pair_load_capacity(given: GearPairParameters, basic, contact,
                       root_strength: Tuple[object, object]) -> Optional[LoadCapacityReport]:
    """ISO 6336 rating of the pair, or ``None`` when none of its inputs is given.

    Args:
        given: Parameters as given (normal values for a helical pair).
        basic: :class:`basic_data.PairBasicData` of the pair.
        contact: :class:`contact_stress.ContactStressReport` (``None`` without a torque).
        root_strength: :class:`models.RootStrengthReport` of gear 1 and gear 2.
    """

    if not given.rating_requested():
        return None
    report = LoadCapacityReport(min_safety_contact=given.min_safety_contact,
                                min_safety_bending=given.min_safety_bending)
    if contact is None:
        report.note = "the rating needs the torque T1 (torque_t1) and the face width"
        return report
    if contact.note is not None or contact.iso is None or contact.relief is None:
        report.note = f"no rating: {contact.note or 'the contact stress was not worked out'}"
        return report

    iso, relief, mesh = contact.iso, contact.relief, basic.mesh
    gears = (basic.gear1, basic.gear2)
    width = float(contact.face_width)
    f_t = float(iso.tangential_force)
    m_n = float(given.module)
    eps_alpha = float(mesh.path_of_contact / mesh.base_pitch)
    eps_beta = float(model3d.overlap_face_width(given) * np.sin(np.deg2rad(given.helix_angle_deg)) / (np.pi * m_n))
    eps_gamma = eps_alpha + eps_beta
    c_gamma = float(relief.mesh_stiffness)

    k_a = _factor(given.application_factor)
    k_v = _factor(given.dynamic_factor)
    line_m = f_t * k_a.value * k_v.value / width  # F_m / b
    if given.face_load_factor is not None:
        k_hb = _factor(given.face_load_factor)
    elif given.mesh_misalignment is not None:
        k_hb = RatingFactor(face_load_factor(given.mesh_misalignment, c_gamma, line_m),
                            f"from F_beta_y = {given.mesh_misalignment:g} um")
    else:
        k_hb = RatingFactor(1.0, 'assumed')
    depths = [abs(g.tooth_depth) for g in gears if abs(g.tooth_depth) > 0]
    width_to_depth = min(width / h for h in depths) if depths else MIN_WIDTH_TO_DEPTH
    n_f = face_load_exponent(width_to_depth)
    k_fb = RatingFactor(float(k_hb.value ** n_f), f"K_H_beta^N_F, N_F = {n_f:.4f}")
    if given.transverse_load_factor is not None:
        k_ha = _factor(given.transverse_load_factor)
        k_fa = RatingFactor(k_ha.value, "= K_H_alpha (given)")
    elif given.base_pitch_deviation is not None:
        y_alpha = float(given.running_in_allowance or 0.0)
        kh, kf = transverse_load_factors(given.base_pitch_deviation, y_alpha, c_gamma,
                                         line_m * k_hb.value, eps_alpha, eps_gamma,
                                         iso.contact_ratio_factor)
        source = f"from f_pb = {given.base_pitch_deviation:g} um, y_alpha = {y_alpha:g} um"
        k_ha, k_fa = RatingFactor(kh, source), RatingFactor(kf, source)
    else:
        k_ha, k_fa = RatingFactor(1.0, 'assumed'), RatingFactor(1.0, 'assumed')
    report.factors = {"K_A": k_a, "K_v": k_v, "K_H_beta": k_hb, "K_F_beta": k_fb,
                      "K_H_alpha": k_ha, "K_F_alpha": k_fa,
                      "Z_NT1": _gear_factor(given, 'contact_life_factor', 'driver'),
                      "Z_NT2": _gear_factor(given, 'contact_life_factor', 'driven'),
                      "Y_NT1": _gear_factor(given, 'bending_life_factor', 'driver'),
                      "Y_NT2": _gear_factor(given, 'bending_life_factor', 'driven'),
                      "Z_L Z_v Z_R Z_W Z_X": _factor(given.contact_other_factors),
                      "Y_delta_relT Y_R_relT Y_X": _factor(given.bending_other_factors)}
    y_beta = helix_factor_root(eps_beta, given.helix_angle_deg)
    beta_b = np.deg2rad(mesh.base_helix_angle_deg or 0.0)
    eps_alpha_n = eps_alpha / np.cos(beta_b) ** 2
    report.values = {"eps_alpha": eps_alpha, "eps_beta": eps_beta, "eps_gamma": eps_gamma,
                     "eps_alpha_n": float(eps_alpha_n), "b_over_h": float(width_to_depth),
                     "N_F": float(n_f), "Y_beta": y_beta, "F_t_N": f_t, "b_mm": width,
                     "c_gamma_alpha_N_mm_um": c_gamma}

    k_h = k_a.value * k_v.value * k_hb.value * k_ha.value
    k_f = k_a.value * k_v.value * k_fb.value * k_fa.value
    z_other = report.factors["Z_L Z_v Z_R Z_W Z_X"].value
    y_other = report.factors["Y_delta_relT Y_R_relT Y_X"].value
    common = model3d.loaded_face_width(given)
    for index, gear_type in enumerate(('driver', 'driven')):
        g = GearRating(gear=index + 1)
        g.contact_life_factor = report.factors[f"Z_NT{index + 1}"].value
        g.bending_life_factor = report.factors[f"Y_NT{index + 1}"].value
        # Contact: Z_B for the ISO pinion, Z_D for the wheel.
        is_pinion = (index + 1) == iso.pinion
        g.single_pair_symbol = "Z_B" if is_pinion else "Z_D"
        z_bd = iso.single_pair_factor_pinion if is_pinion else iso.single_pair_factor_wheel
        if z_bd is None:
            z_bd = 1.0
            g.notes.append(f"{g.single_pair_symbol} taken as 1 (not worked out for this pair)")
        g.single_pair_factor = float(z_bd)
        g.contact_stress = float(z_bd * iso.nominal_stress * np.sqrt(k_h))
        g.contact_limit = given.rating_input('contact_limit', gear_type)
        if g.contact_limit is not None:
            g.contact_strength = float(g.contact_limit * g.contact_life_factor * z_other)
            g.contact_safety = float(g.contact_strength / g.contact_stress)
            if given.min_safety_contact is not None:
                g.contact_permissible = float(g.contact_strength / given.min_safety_contact)
        # Root.
        strength = root_strength[index]
        if gears[index].teeth < 0:
            g.notes.append("no root rating for a ring gear (Y_F, Y_S are not estimated for an "
                           "internal gear)")
        elif strength is None or strength.product is None:
            reason = getattr(strength, 'note', None) or "Y_F, Y_S not estimated"
            g.notes.append(f"no root rating: {reason}")
        else:
            own = model3d.loaded_face_width(given, gear_type) or common
            g.root_face_width = float(min(own, common + 2 * m_n))
            g.form_factor = float(strength.form_factor)
            g.stress_correction = float(strength.stress_correction)
            g.root_stress = float(f_t / (g.root_face_width * m_n) * g.form_factor * g.stress_correction
                                  * y_beta * k_f)
            g.bending_limit = given.rating_input('bending_limit', gear_type)
            if g.bending_limit is not None:
                g.bending_strength = float(g.bending_limit * STRESS_CORRECTION_TEST_GEAR
                                           * g.bending_life_factor * y_other)
                g.bending_safety = float(g.bending_strength / g.root_stress)
                if given.min_safety_bending is not None:
                    g.bending_permissible = float(g.bending_strength / given.min_safety_bending)
            if eps_alpha_n > 2.05:
                g.notes.append(f"eps_alpha_n = {eps_alpha_n:.3f} > 2.05: the deep tooth factor "
                               "Y_DT is taken as 1")
        report.gears.append(g)
    return report
