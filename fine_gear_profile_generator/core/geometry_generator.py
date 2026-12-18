"""Generate tooth geometry for spur gears."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Tuple, Union

import numpy as np

from . import gear_math, helical, transformations
from . import internal_shaper_fillet as internal_shaper_generator
from . import mating_fillet as mating_fillet_generator
from . import internal_mating_fillet as internal_mating_generator
from . import root_strength
from . import shaper_fillet as shaper_fillet_generator
from . import tip_chamfer as tip_chamfer_generator
from . import profile_relief as profile_relief_generator
from .models import (Arc, FilletReport, GearPairParameters, RootStrengthReport,
                     ShaperCutterParameters, Spline, StructuredToothProfile)


def involute_curve(
    module: float,
    teeth: int,
    segment_count: int,
    theta_start: float,
    theta_end: float,
    base_angle: float,
    start_angle: float,
) -> List[Tuple[float, float]]:
    """Generate the involute flank curve."""
    theta_values = np.linspace(theta_start, theta_end, segment_count)
    x_coords, y_coords = gear_math.get_involute_coords(theta_values, module, teeth, base_angle, start_angle)
    return list(zip(x_coords, y_coords))


def rack_trochoid_root_curve(
    module: float,
    teeth: int,
    profile_shift: float,
    dedendum_factor: float,
    hob_edge_radius: float,
    theta_end: float,
    alpha_transition: float,
    segment_count: int,
) -> List[Tuple[float, float]]:
    """Generate the trochoidal root fillet curve based on a rack cutter."""
    theta_values = np.linspace(0, theta_end, segment_count)
    x_coords, y_coords = gear_math.get_trochoid_coords(
        theta_values, module, teeth, profile_shift, dedendum_factor, hob_edge_radius, alpha_transition
    )
    return list(zip(x_coords, y_coords))


def outer_arc(
    module: float, teeth: int, profile_shift: float, addendum_factor: float, edge_angle: float, mid_angle: float
) -> Arc:
    """Generate the outer arc at the tooth tip (addendum circle)."""
    radius = module * (teeth / 2 + addendum_factor + profile_shift)
    return Arc(center=(0, 0), radius=radius, start_angle=edge_angle, end_angle=mid_angle)


def root_arc(
    module: float, teeth: int, profile_shift: float, dedendum_factor: float, transition_angle: float
) -> Arc:
    """Generate the root arc at the bottom of the tooth space (dedendum circle)."""
    radius = module * (teeth / 2 - dedendum_factor + profile_shift)
    return Arc(center=(0, 0), radius=radius, start_angle=0, end_angle=transition_angle)


@dataclass
class ResolvedTooth:
    """Tooth values after internal-gear handling, tip shortening and tip fitting.

    Lengths in ``teeth``-scaled module units are kept as factors (x m) as in
    :func:`gear_math.calculate_gear_parameters`; angles are in radians.
    """

    method: str
    notes: List[str]
    teeth: int
    shift: float
    backlash: float
    addendum: float
    dedendum: float
    hob_edge: float
    tooth_edge: float
    base_angle: float
    mid_angle: float
    involute_start_angle: float
    involute_theta_start: float
    involute_theta_end: float
    edge_angle: float
    pitch_angle: float
    alignment_angle: float
    # Protuberance hob: pr - q as a normal factor of m_n and the protuberance
    # angle (normal, radians); 0 for a plain hob or when it does not apply.
    protuberance: float = 0.0
    protuberance_angle: float = 0.0
    # Tip corner chamfer (ISO 21771-1, 8.2.2); None without one.  With a chamfer,
    # involute_theta_end is the tip form circle and edge_angle where the tip
    # circle starts after the chamfer (and its tip round).
    chamfer: Optional[tip_chamfer_generator.TipChamfer] = None
    # Tip and root relief (ISO 21771-1, 8.3.2) as given, (C_alpha_a, d_Ca,
    # C_alpha_f, d_Cf) in mm; None without one.  Resolved on the flank by
    # generate_tooth_profile(), where the root form diameter is known.
    relief: Optional[Tuple[float, float, float, float]] = None


def resolve_tooth(params: GearPairParameters, gear_type: str) -> ResolvedTooth:
    """Resolve the values that :func:`generate_tooth_profile` draws one tooth from."""

    gear_spec = params.driver if gear_type == 'driver' else params.driven
    rack_a, rack_d, rack_c, rack_e = params.rack_factors(gear_type)

    (teeth_calc, shift_calc, backlash_calc, addendum_calc, dedendum_calc,
     hob_edge_calc, tooth_edge_calc) = gear_math.handle_internal_gear_parameters(
        gear_spec.teeth, gear_spec.profile_shift, params.backlash_factor, rack_a,
        rack_d, rack_c, rack_e
    )
    # The backlash comes from the tool moving in (ISO 21771-1, 9.6): the same
    # thinned flanks, a deeper root, the tip circle unchanged.
    shift_calc, backlash_calc, addendum_calc, dedendum_calc = gear_math.apply_tool_infeed(
        gear_spec.teeth > 0, shift_calc, backlash_calc, addendum_calc, dedendum_calc,
        params.pressure_angle_deg,
    )

    notes: List[str] = []
    method = params.fillet_method_for(gear_type)
    if params.tip_shortening:
        # Same k for both gears of an external pair (0 for internal pairs).
        addendum_calc -= gear_math.tip_shortening_factor(
            params.driver.teeth, params.driven.teeth,
            params.driver.profile_shift, params.driven.profile_shift,
            params.pressure_angle_deg,
        )

    # Narrow or pointed tips: shrink the tip round / top the tip instead of
    # producing a folded outline.
    addendum_calc, tooth_edge_calc, tip_notes = gear_math.fit_tooth_tip(
        teeth_calc, params.pressure_angle_deg, shift_calc, backlash_calc,
        addendum_calc, tooth_edge_calc,
    )
    notes.extend(tip_notes)

    if method == 'rack_trochoid' or (method != 'rack_trochoid' and gear_spec.teeth < 0):
        # For an internal gear this is the ring's tip round, which the rack
        # model also draws when its root is shaper-cut or mating-optimised.
        # A rack tip round that does not fit makes the two root fillets cross
        # before the space centre line (issue #14): reduce it to a full round root.
        if params.transverse:
            # The tip round fits the rack tooth in the normal plane exactly when it
            # fits in the transverse plane (one is the other stretched).
            normal = _normal_rack(params, backlash_calc, dedendum_calc, hob_edge_calc)
            m_n, alpha_n, beta = helical.normal_values(params)
            c_n, rack_notes = gear_math.fit_rack_tip(
                float(np.rad2deg(alpha_n)), normal[0], normal[1], normal[2])
            hob_edge_calc = c_n * np.cos(beta)
        else:
            hob_edge_calc, rack_notes = gear_math.fit_rack_tip(
                params.pressure_angle_deg, backlash_calc, dedendum_calc, hob_edge_calc,
                internal=gear_spec.teeth < 0,
            )
        notes.extend(rack_notes)

    protuberance, protuberance_angle = _protuberance(params, gear_type, gear_spec.teeth, method,
                                                     notes)

    (
        base_angle, mid_angle, involute_start_angle, involute_theta_start, involute_theta_end,
        edge_angle, tooth_edge_calc, pitch_angle, alignment_angle,
    ) = gear_math.calculate_gear_parameters(
        params.module, teeth_calc, params.pressure_angle_deg, shift_calc, backlash_calc,
        addendum_calc, dedendum_calc, hob_edge_calc, tooth_edge_calc,
    )

    chamfer = _tip_chamfer(params, gear_type, gear_spec.teeth, teeth_calc, shift_calc,
                           addendum_calc, tooth_edge_calc, base_angle, mid_angle,
                           involute_start_angle, notes)
    if chamfer is not None:
        rb = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        involute_theta_end = float(np.sqrt((chamfer.form_radius / rb) ** 2 - 1.0))
        edge_angle = chamfer.edge_angle
    relief = _relief_inputs(params, gear_type, gear_spec.teeth, chamfer, notes)

    return ResolvedTooth(
        method=method, notes=notes, teeth=teeth_calc, shift=shift_calc, backlash=backlash_calc,
        addendum=addendum_calc, dedendum=dedendum_calc, hob_edge=hob_edge_calc,
        tooth_edge=tooth_edge_calc, base_angle=base_angle, mid_angle=mid_angle,
        involute_start_angle=involute_start_angle, involute_theta_start=involute_theta_start,
        involute_theta_end=involute_theta_end, edge_angle=edge_angle, pitch_angle=pitch_angle,
        alignment_angle=alignment_angle, protuberance=protuberance,
        protuberance_angle=protuberance_angle, chamfer=chamfer, relief=relief,
    )


def _tip_chamfer(params: GearPairParameters, gear_type: str, given_teeth: int, teeth: int,
                 shift: float, addendum: float, tooth_edge: float, base_angle: float,
                 mid_angle: float, involute_start_angle: float, notes: List[str]):
    """Tip chamfer of this gear (ISO 21771-1, 8.2.2), or ``None``."""

    height, angle = params.tip_chamfer(gear_type)
    if height <= 0:
        return None
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    if given_teeth < 0:
        notes.append(f"{label}: the tip chamfer is not used for an internal gear.")
        return None
    if 'mating_optimized' in (params.fillet_method_for('driver'),
                              params.fillet_method_for('driven')):
        raise ValueError("A tip chamfer cannot be combined with the mating-optimised fillet "
                         "yet (that fillet is generated against the mate's tip round).")
    m = params.module
    try:
        chamfer = tip_chamfer_generator.resolve(
            height, angle, params.helix_angle_deg if params.transverse else 0.0, m, teeth,
            base_angle, involute_start_angle, mid_angle, m * (teeth / 2 + shift + addendum),
            m * tooth_edge, m * shift)
    except ValueError as exc:
        raise ValueError(f"{label}: {exc}") from None
    notes.append(
        f"{label}: tip chamfer h_K = {chamfer.height:.4f} mm, tip form diameter d_Fa = "
        f"{2 * chamfer.form_radius:.4f} mm, tip thickness s_aK = {chamfer.tip_thickness:.4f} mm "
        f"(transverse), chamfering base diameter d_bK = {2 * chamfer.base_radius:.4f} mm, tool "
        f"form height h_FfP0 = {chamfer.tool_form_height:.4f} mm (ISO 21771-1, 8.2.2).")
    return chamfer


def _relief_inputs(params: GearPairParameters, gear_type: str, given_teeth: int,
                   chamfer: Optional[tip_chamfer_generator.TipChamfer],
                   notes: List[str]) -> Optional[Tuple[float, float, float, float]]:
    """Tip and root relief of this gear as given (ISO 21771-1, 8.3.2), or ``None``."""

    relief = params.profile_relief(gear_type)
    if relief[0] <= 0 and relief[2] <= 0:
        return None
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    if given_teeth < 0:
        notes.append(f"{label}: the tip and root relief are not used for an internal gear.")
        return None
    if 'mating_optimized' in (params.fillet_method_for('driver'),
                              params.fillet_method_for('driven')):
        raise ValueError("A tip or root relief cannot be combined with the mating-optimised "
                         "fillet yet: use the rack or shaper-cutter fillet.")
    if relief[0] > 0 and chamfer is not None:
        raise ValueError(f"{label}: a tip relief cannot be combined with a tip chamfer yet: "
                         "use one of them.")
    return relief


def _profile_relief(tooth: ResolvedTooth, base_radius: float, roll_start: float,
                    roll_end: float, label: str,
                    notes: List[str]) -> profile_relief_generator.ProfileRelief:
    """Resolve the relief of a flank from ``roll_start`` to ``roll_end`` (rolls ``tan alpha``)."""

    tip, d_ca, root, d_cf = tooth.relief
    rb = base_radius
    rho_ff, rho_fa = rb * roll_start, rb * roll_end
    d_ff, d_fa = 2 * rb * np.hypot(1.0, roll_start), 2 * rb * np.hypot(1.0, roll_end)

    def roll(diameter, symbol):
        if not d_ff < diameter < d_fa:
            raise ValueError(
                f"{label}: the relief start diameter {symbol} = {diameter:g} mm must lie on the "
                f"involute flank, between d_Ff = {d_ff:.4f} mm and d_Fa = {d_fa:.4f} mm.")
        return float(np.sqrt((0.5 * diameter) ** 2 - rb * rb))

    rho_ca = roll(d_ca, "d_Ca") if tip > 0 else rho_fa
    rho_cf = roll(d_cf, "d_Cf") if root > 0 else rho_ff
    if tip > 0 and root > 0 and rho_cf > rho_ca:
        raise ValueError(f"{label}: the root relief (from d_Cf = {d_cf:g} mm) and the tip relief "
                         f"(from d_Ca = {d_ca:g} mm) overlap: d_Cf must not be above d_Ca.")
    parts = []
    if tip > 0:
        parts.append(f"tip relief C_alpha_a = {tip:.4f} mm from d_Ca = {d_ca:.4f} mm "
                     f"(L_Ca = {rho_fa - rho_ca:.4f} mm to d_Fa = {d_fa:.4f} mm)")
    if root > 0:
        parts.append(f"root relief C_alpha_f = {root:.4f} mm from d_Cf = {d_cf:.4f} mm "
                     f"(L_Cf = {rho_cf - rho_ff:.4f} mm to d_Ff = {d_ff:.4f} mm)")
    notes.append(f"{label}: " + ", ".join(parts) + ", linear along the line of action, "
                 "transverse (ISO 21771-1, 8.3.2).")
    return profile_relief_generator.ProfileRelief(
        base_radius=float(rb), start_angle=float(tooth.involute_start_angle),
        tip_amount=float(tip), tip_start=rho_ca, tip_end=rho_fa,
        root_amount=float(root), root_start=rho_cf, root_end=rho_ff)


def _protuberance(params: GearPairParameters, gear_type: str, teeth: int, method: str,
                  notes: List[str]) -> Tuple[float, float]:
    """Protuberance hob ``((pr - q) / m_n, alpha_pr)`` that cuts this gear (radians).

    ``(0, 0)`` for a plain hob, and, with a note, where the hob does not cut the
    root: an internal gear, a shaper-cut or mating-optimised fillet, or
    ``q = pr`` (finishing takes the protuberance's undercut away).
    """

    pr, angle, q = params.protuberance(gear_type)
    if pr <= 0:
        return 0.0, 0.0
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    if teeth < 0:
        notes.append(f"{label}: the protuberance hob is not used for an internal gear.")
        return 0.0, 0.0
    if method != 'rack_trochoid':
        notes.append(f"{label}: the protuberance hob is not used with the "
                     f"{FILLET_NAMES.get(method, method)}.")
        return 0.0, 0.0
    if pr - q <= 0:
        notes.append(f"{label}: protuberance pr = machining allowance q, so no undercut is left "
                     "after finishing; the plain hob fillet is drawn.")
        return 0.0, 0.0
    # pr and q are in mm; the rack tool takes normal factors of m_n (the module of
    # transverse parameters is m_n / cos(beta)).
    normal_module = params.module
    if params.transverse:
        normal_module *= np.cos(np.deg2rad(params.helix_angle_deg))
    return float((pr - q) / normal_module), float(np.deg2rad(angle))



FILLET_NAMES = {'shaper_trochoid': "shaper-cutter fillet",
                'mating_optimized': "mating-optimised fillet"}


def _normal_rack(params: GearPairParameters, backlash: float, dedendum: float,
                 hob_edge: float) -> Tuple[float, float, float]:
    """Normal-plane ``(b, d, c)`` of a helical rack from transverse factors."""
    m_n, alpha_n, beta = helical.normal_values(params)
    alpha_t = np.deg2rad(params.pressure_angle_deg)
    cb = np.cos(beta)
    return (float(backlash * np.cos(alpha_n) / np.cos(alpha_t)), float(dedendum / cb),
            float(hob_edge / cb))


def _tooth_tip(params: GearPairParameters, tooth: ResolvedTooth) -> mating_fillet_generator.ToothTip:
    """Tip region of a resolved external tooth, in a frame with the tooth axis on +x."""
    m, z = params.module, tooth.teeth
    rb = 0.5 * m * z * np.cos(tooth.base_angle)
    return mating_fillet_generator.ToothTip(
        teeth=z, base_radius=float(rb),
        tip_radius=float(m * (z / 2 + tooth.shift + tooth.addendum)),
        edge_radius=float(m * tooth.tooth_edge),
        half_base_angle=float(tooth.mid_angle - tooth.involute_start_angle),
        round_angle=float(tooth.mid_angle - tooth.edge_angle),
        tip_form_radius=float(rb * np.sqrt(1 + tooth.involute_theta_end ** 2)),
    )


def _centre_distance(params: GearPairParameters) -> float:
    _, centre_distance = gear_math.calculate_contact_ratio(
        params.module, params.driver.teeth, params.driven.teeth,
        params.driver.profile_shift, params.driven.profile_shift, params.pressure_angle_deg,
    )
    return abs(float(centre_distance))


def _mating_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                   root_radius: float) -> mating_fillet_generator.MatingFilletResult:
    """Largest root fillet of the external gear ``gear_type`` that clears the other gear (issue #21)."""
    other = 'driven' if gear_type == 'driver' else 'driver'
    work_tip = _tooth_tip(params, tooth)
    work = mating_fillet_generator.WorkGear(
        teeth=tooth.teeth, base_radius=work_tip.base_radius,
        flank_base_angle=tooth.involute_start_angle, root_radius=float(root_radius),
        tip_form_radius=work_tip.tip_form_radius,
    )
    centre_distance = _centre_distance(params)
    allowance = params.mating_allowance * params.module
    mate_spec = params.driven if gear_type == 'driver' else params.driver
    if mate_spec.teeth < 0:
        ring = _ring_tooth(params, other, centre_distance + allowance + work_tip.tip_form_radius)
        return internal_mating_generator.optimise_pinion_fillet(work, ring, centre_distance, allowance)
    mate = _tooth_tip(params, resolve_tooth(params, other))
    return mating_fillet_generator.optimise_fillet(work, mate, centre_distance, allowance)


def _ring_tooth(params: GearPairParameters, gear_type: str,
                reach: float) -> internal_mating_generator.RingTooth:
    """The ring ``gear_type`` as a mating tooth, from its drawn outline (complement frame)."""
    from dataclasses import replace
    from .models import SegmentationSettings

    # The ring tip is drawn by the rack model whatever the ring's own fillet method.
    if gear_type == 'driver':
        rack = replace(params, root_fillet_method='rack_trochoid',
                       driven_fillet_method=params.fillet_method_for('driven'))
    else:
        rack = replace(params, driven_fillet_method='rack_trochoid')
    rack = replace(rack, segmentation=SegmentationSettings(
        involute=400, edge=max(params.segmentation.edge, 100), root_round=400))
    profile = generate_tooth_profile(rack, gear_type)[0]
    half = internal_mating_generator.ring_outline_half(profile.elements)
    outline = np.vstack([(half * np.array([1.0, -1.0]))[::-1], half[1:]])
    tooth = resolve_tooth(rack, gear_type)
    m, z = params.module, tooth.teeth
    rb = 0.5 * m * z * np.cos(tooth.base_angle)
    outer = float(np.hypot(outline[:, 0], outline[:, 1]).max())
    clip = min(1.02 * reach, outer * (1 - 1e-6))
    return internal_mating_generator.RingTooth(
        teeth=z, base_radius=float(rb), flank_base_angle=tooth.involute_start_angle,
        tip_form_radius=float(profile.involute_radii[0]), outline=outline, clip_radius=clip,
    )


def _ring_mating_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                        ring_tip_form_radius: float) -> mating_fillet_generator.MatingFilletResult:
    """Largest root fillet of the ring ``gear_type`` that clears the pinion (complement frame)."""
    other = 'driven' if gear_type == 'driver' else 'driver'
    m, z = params.module, tooth.teeth
    work = internal_mating_generator.RingWork(
        teeth=z, base_radius=float(0.5 * m * z * np.cos(tooth.base_angle)),
        flank_base_angle=tooth.involute_start_angle,
        root_radius=float(m * (z / 2 + tooth.shift + tooth.addendum)),
        tip_form_radius=float(ring_tip_form_radius),
    )
    pinion = _tooth_tip(params, resolve_tooth(params, other))
    return internal_mating_generator.optimise_ring_fillet(
        work, pinion, _centre_distance(params), params.mating_allowance * params.module)


def _flank_points(fillet_points, rb: float, psi: float, roll_start: float, roll_end: float,
                  samples: int = 400) -> np.ndarray:
    """Fillet points followed by the involute of flank 1, root to tip."""
    u = np.linspace(roll_start, roll_end, samples)[1:]
    r = rb * np.sqrt(1 + u * u)
    a = psi + u - np.arctan(u)
    return np.vstack([np.asarray(fillet_points), np.column_stack([r * np.cos(a), r * np.sin(a)])])


def _strength_report(method: str, own, load: float, base_radius: float,
                     rack=None, note: Optional[str] = None) -> RootStrengthReport:
    """Root strength report from :func:`root_strength.root_form_factors` results."""
    report = RootStrengthReport(method=method, rack_product=rack.product if rack else None)
    if own is None:
        report.note = note or ("the 30 deg tangent point of the critical section was not found "
                               "on the fillet")
        return report
    report.form_factor = own.form_factor
    report.stress_correction = own.stress_correction
    report.critical_thickness = own.critical_thickness
    report.critical_radius = own.critical_radius
    report.bending_arm = own.bending_arm
    report.load_diameter = float(2 * np.hypot(base_radius, load))
    return report


def _fillet_report(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                   mating: mating_fillet_generator.MatingFilletResult, root_radius: float,
                   base_radius: float) -> Tuple[FilletReport, Optional[RootStrengthReport]]:
    """Summary of a mating-optimised fillet, with the root strength compared to the rack fillet."""
    report = FilletReport(
        fillet_radius=mating.radius, full_root_radius=mating.full_root_radius,
        form_diameter=2 * mating.form_radius, sap_diameter=2 * mating.sap_radius,
        sap_diameter_min=2 * mating.sap_radius_min, root_diameter=2 * mating.root_radius,
        nominal_root_diameter=2 * root_radius, allowance=mating.allowance,
        min_clearance=mating.min_clearance,
        internal_pair=(params.driver.teeth < 0 or params.driven.teeth < 0),
    )
    strength = None
    if params.transverse:
        try:
            flank = _flank_points(mating.points(400), base_radius, tooth.involute_start_angle,
                                  mating.form_roll, tooth.involute_theta_end)
            own, ref, virtual = _helical_mating_strength(params, tooth, mating, flank, gear_type)
            report.strength = own.product if own else None
            report.rack_strength = ref.product if ref else None
            strength = _strength_report('mating_optimized', own, virtual.load, virtual.base_radius,
                                        rack=ref)
            if strength.product is not None:
                strength.note = (virtual.note + "; the transverse fillet is taken to the normal "
                                 "section approximately")
        except (ValueError, FloatingPointError):  # pragma: no cover - report only
            pass
        return report, strength
    try:
        sap_roll = float(np.sqrt(max(mating.sap_radius ** 2 - base_radius ** 2, 0.0)))
        load = root_strength.load_roll_length(params.module, tooth.base_angle, sap_roll)
        roll_end = tooth.involute_theta_end
        own = root_strength.root_form_factors(
            _flank_points(mating.points(400), base_radius, tooth.involute_start_angle,
                          mating.form_roll, roll_end),
            params.module, tooth.teeth, tooth.base_angle, tooth.involute_start_angle, load)
        report.strength = own.product if own else None
        ref = None
        rack = _rack_flank(params, gear_type)
        if rack is not None:
            ref = root_strength.root_form_factors(
                rack, params.module, tooth.teeth, tooth.base_angle, tooth.involute_start_angle, load)
            report.rack_strength = ref.product if ref else None
        strength = _strength_report('mating_optimized', own, load, base_radius, rack=ref)
    except (ValueError, FloatingPointError):  # pragma: no cover - report only
        pass
    return report, strength


def _ring_fillet_report(params: GearPairParameters, mating: mating_fillet_generator.MatingFilletResult,
                        root_radius: float) -> Tuple[FilletReport, RootStrengthReport]:
    """Summary of a ring's mating-optimised root fillet (no strength estimate for a ring)."""
    report = FilletReport(
        fillet_radius=mating.radius, full_root_radius=mating.full_root_radius,
        form_diameter=2 * mating.form_radius, sap_diameter=2 * mating.sap_radius,
        sap_diameter_min=2 * mating.sap_radius_min, root_diameter=2 * mating.root_radius,
        nominal_root_diameter=2 * root_radius, allowance=mating.allowance,
        min_clearance=mating.min_clearance, internal_pair=True, ring=True,
    )
    strength = RootStrengthReport(
        method='mating_optimized',
        note="not estimated for an internal gear (the estimate is for an external tooth)")
    return report, strength


def _rack_flank(params: GearPairParameters, gear_type: str):
    """Densely sampled flank 1 (root to tip) of the same gear with the rack fillet."""
    return _method_flank(params, gear_type, 'rack_trochoid')


def _method_flank(params: GearPairParameters, gear_type: str, method: str):
    """Densely sampled flank 1 (root to tip) of the same gear with fillet ``method``."""
    from dataclasses import replace
    from .models import SegmentationSettings

    dense = replace(
        params, root_fillet_method=method, driven_fillet_method=method,
        segmentation=SegmentationSettings(involute=400, edge=params.segmentation.edge, root_round=400),
    )
    profile = generate_tooth_profile(dense, gear_type)[0]
    pts = []
    for element in profile.elements:
        if isinstance(element, Spline):
            v = np.asarray(element.vertices)
            if np.mean(v[:, 1]) > 0:
                pts.append(v if not pts else v[1:])
    if not pts:
        return None
    return np.vstack(pts)


def root_strength_report(params: GearPairParameters, gear_type: str,
                         profile: StructuredToothProfile, mate_profile: StructuredToothProfile,
                         centre_distance: float) -> RootStrengthReport:
    """ISO 6336-3 method B ``Y_F``, ``Y_S`` of the fillet of ``gear_type`` as drawn.

    The mating-optimised fillet carries its own report (made with the fillet
    arc itself); for the rack and shaper-cutter fillets the flank is generated
    again with dense sampling.  The load is applied at the outer point of single
    tooth contact: the start of active profile, set by where the mate's drawn
    involute ends, plus one base pitch.  Internal gears are not estimated.
    """

    tooth = resolve_tooth(params, gear_type)
    method = tooth.method if tooth.method != 'mating_optimized' else 'rack_trochoid'
    spec, mate = ((params.driver, params.driven) if gear_type == 'driver'
                  else (params.driven, params.driver))
    if spec.teeth < 0:
        return RootStrengthReport(
            method=method, note="not estimated for an internal gear (the estimate is for an "
                                "external tooth)")
    if params.transverse:
        return _helical_root_strength(params, gear_type, tooth, method, profile, mate_profile,
                                      centre_distance)
    m, alpha = params.module, tooth.base_angle
    rb1 = 0.5 * m * tooth.teeth * np.cos(alpha)
    rb2 = 0.5 * m * abs(mate.teeth) * np.cos(alpha)
    a = abs(float(centre_distance))
    radii = getattr(mate_profile, 'involute_radii', None)
    if radii is None or a <= 0:
        return RootStrengthReport(method=method, note="the mating flank is not known")
    try:
        if mate.teeth > 0:
            # External mate: its involute ends where its tip round starts.
            alpha_w = np.arccos(np.clip((rb1 + rb2) / a, -1.0, 1.0))
            sap_roll = a * np.sin(alpha_w) - np.sqrt(max(radii[1] ** 2 - rb2 ** 2, 0.0))
        else:
            # Internal mate: its involute ends towards its tip, on the inner circle.
            alpha_w = np.arccos(np.clip((rb2 - rb1) / a, -1.0, 1.0))
            sap_roll = np.sqrt(max(radii[0] ** 2 - rb2 ** 2, 0.0)) - a * np.sin(alpha_w)
        load = root_strength.load_roll_length(m, alpha, float(max(sap_roll, 0.0)))
        flank = _method_flank(params, gear_type, method)
        own = None if flank is None else root_strength.root_form_factors(
            flank, m, tooth.teeth, alpha, tooth.involute_start_angle, load)
        ref = None
        if method != 'rack_trochoid':
            rack = _rack_flank(params, gear_type)
            if rack is not None:
                ref = root_strength.root_form_factors(
                    rack, m, tooth.teeth, alpha, tooth.involute_start_angle, load)
    except (ValueError, FloatingPointError) as exc:  # pragma: no cover - report only
        return RootStrengthReport(method=method, note=f"could not be estimated: {exc}")
    own_tip = rb1 * tooth.involute_theta_end
    pitch = np.pi * m * np.cos(alpha)
    if load > own_tip + 1e-9 * pitch:
        return RootStrengthReport(
            method=method, note="the drawn flanks give a contact ratio below 1, so there is no "
                                "single tooth contact to load")
    report = _strength_report(method, own, load, rb1, rack=ref)
    contact = (own_tip - max(sap_roll, 0.0)) / pitch
    if contact >= 2 and report.form_factor is not None:
        report.note = ("the contact ratio over the drawn flanks is 2 or more: the load is at "
                       "SAP + one base pitch as in ISO 6336-3 method B; the deep tooth factor "
                       "Y_DT is not applied")
    return report


def _helical_root_strength(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                           method: str,
                           profile: StructuredToothProfile, mate_profile: StructuredToothProfile,
                           centre_distance: float) -> RootStrengthReport:
    """``Y_F``, ``Y_S`` of a helical gear on its virtual spur gear (ISO 6336-3 method B).

    See :func:`_helical_virtual_gear`; the start of active profile is where the
    mate's drawn involute ends.
    """
    mate = params.driven if gear_type == 'driver' else params.driver
    radii, own_radii = getattr(mate_profile, 'involute_radii', None), getattr(profile, 'involute_radii', None)
    a = abs(float(centre_distance))
    if radii is None or own_radii is None or a <= 0:
        return RootStrengthReport(method=method, note="the mating flank is not known")
    try:
        m_t, alpha_t = params.module, tooth.base_angle
        rb1 = 0.5 * m_t * tooth.teeth * np.cos(alpha_t)
        rb2 = 0.5 * m_t * abs(mate.teeth) * np.cos(alpha_t)
        if mate.teeth > 0:
            alpha_w = np.arccos(np.clip((rb1 + rb2) / a, -1.0, 1.0))
            sap_t = a * np.sin(alpha_w) - np.sqrt(max(radii[1] ** 2 - rb2 ** 2, 0.0))
        else:
            # Internal mate (ring): its involute ends towards its tip, on the inner circle.
            alpha_w = np.arccos(np.clip((rb2 - rb1) / a, -1.0, 1.0))
            sap_t = np.sqrt(max(radii[0] ** 2 - rb2 ** 2, 0.0)) - a * np.sin(alpha_w)
        virtual = _helical_virtual_gear(params, tooth, sap_t, own_radii[1])
        rack = root_strength.root_form_factors(virtual.rack_flank, virtual.module, virtual.teeth,
                                               virtual.pressure_angle, virtual.flank_base_angle,
                                               virtual.load)
        own, ref = rack, None
        if method != 'rack_trochoid':
            flank = _method_flank(params, gear_type, method)
            own = None if flank is None else _helical_mapped_factors(
                params, tooth, virtual, flank, rack, gear_type)
            ref = rack
    except (ValueError, FloatingPointError) as exc:  # pragma: no cover - report only
        return RootStrengthReport(method=method, note=f"could not be estimated: {exc}")
    report = _strength_report(method, own, virtual.load, virtual.base_radius, rack=ref)
    if report.product is not None:
        report.note = virtual.note
        if method != 'rack_trochoid':
            report.note += "; the transverse fillet is taken to the normal section approximately"
    return report


@dataclass
class _VirtualGear:
    """The virtual spur gear of a helical gear (ISO 6336-3), in the normal plane."""

    teeth: float
    module: float
    pressure_angle: float
    base_radius: float
    flank_base_angle: float
    load: float
    rack_flank: np.ndarray

    @property
    def note(self) -> str:
        return (f"helical gear: on the virtual spur gear z_n = {self.teeth:.2f} in the normal "
                f"plane (ISO 6336-3); the load diameter is the virtual gear's")


def _helical_virtual_gear(params: GearPairParameters, tooth: ResolvedTooth, sap_roll: float,
                          tip_form_radius: float) -> _VirtualGear:
    """Virtual spur gear of a helical gear, with its hob-cut flank and load point.

    The virtual gear has ``z_n = z / (cos^2(beta_b) cos(beta))`` teeth of the
    normal module and is cut by the hob in the normal plane, its involute ending
    at the same height above the reference circle as the drawn one
    (``tip_form_radius``).  The load is applied at its outer point of single
    tooth contact, one virtual contact ratio ``eps_alpha_n = eps_alpha /
    cos^2(beta_b)`` below the end of its involute; ``eps_alpha`` is the
    transverse contact ratio from ``sap_roll`` (transverse roll length of the
    start of active profile) to ``tip_form_radius``.
    """
    m_t, alpha_t = params.module, tooth.base_angle
    m_n, alpha_n, beta = helical.normal_values(params)
    beta_b = np.arctan(np.tan(beta) * np.cos(alpha_t))
    rb1 = 0.5 * m_t * tooth.teeth * np.cos(alpha_t)
    tip_t = np.sqrt(max(tip_form_radius ** 2 - rb1 ** 2, 0.0))
    eps_alpha = (tip_t - max(sap_roll, 0.0)) / (np.pi * m_t * np.cos(alpha_t))
    z_n = helical.virtual_teeth(tooth.teeth, params.helix_angle_deg, alpha_t)
    b_n, d_n, c_n = _normal_rack(params, tooth.backlash, tooth.dedendum, tooth.hob_edge)
    end = m_n * z_n / 2 + (tip_form_radius - m_t * tooth.teeth / 2)  # same height above d
    flank, start, _, rb_n = helical.virtual_rack_flank(
        params, z_n, tooth.shift / np.cos(beta), b_n, d_n, c_n, end,
        protuberance=tooth.protuberance, protuberance_angle=tooth.protuberance_angle)
    tip_n = np.sqrt(max(end ** 2 - rb_n ** 2, 0.0))
    p_bn = np.pi * m_n * np.cos(alpha_n)
    # The virtual start of contact stays on the base circle (as for spur gears).
    sap_n = tip_n - eps_alpha / np.cos(beta_b) ** 2 * p_bn
    load = root_strength.load_roll_length(m_n, alpha_n, float(max(sap_n, 0.0)))
    return _VirtualGear(teeth=z_n, module=m_n, pressure_angle=alpha_n, base_radius=float(rb_n),
                        flank_base_angle=start, load=load, rack_flank=flank)


def _helical_mapped_factors(params: GearPairParameters, tooth: ResolvedTooth, virtual: _VirtualGear,
                            transverse_flank: np.ndarray, exact_rack, gear_type: str):
    """Root form factors of a drawn helical fillet on the virtual gear.

    The transverse outline is taken to the virtual gear with
    :func:`helical.transverse_to_virtual`.  That reading is approximate, so the
    rack-cut flank of the same tooth is read the same way, and each factor is
    scaled by the ratio of the hob-cut virtual flank's factor (``exact_rack``)
    to the read rack flank's.
    """
    _, _, beta = helical.normal_values(params)

    def factors(points):
        mapped = helical.transverse_to_virtual(points, tooth.teeth, params.module, beta,
                                               virtual.teeth, virtual.module)
        return root_strength.root_form_factors(mapped, virtual.module, virtual.teeth,
                                               virtual.pressure_angle, virtual.flank_base_angle,
                                               virtual.load)

    rack_points = _rack_flank(params, gear_type)
    mapped_rack = None if rack_points is None else factors(rack_points)
    own = factors(transverse_flank)
    if own is None or exact_rack is None or mapped_rack is None:
        return None
    return root_strength.RootStrength(
        form_factor=own.form_factor * exact_rack.form_factor / mapped_rack.form_factor,
        stress_correction=own.stress_correction * exact_rack.stress_correction
        / mapped_rack.stress_correction,
        critical_thickness=own.critical_thickness, critical_radius=own.critical_radius,
        bending_arm=own.bending_arm)


def _helical_mating_strength(params: GearPairParameters, tooth: ResolvedTooth,
                             mating: mating_fillet_generator.MatingFilletResult,
                             transverse_flank: np.ndarray, gear_type: str):
    """``(own, rack, virtual gear)`` root form factors of a mating-optimised helical fillet."""
    rb = 0.5 * params.module * tooth.teeth * np.cos(tooth.base_angle)
    sap_roll = float(np.sqrt(max(mating.sap_radius ** 2 - rb ** 2, 0.0)))
    tip_form_radius = float(rb * np.sqrt(1 + tooth.involute_theta_end ** 2))
    virtual = _helical_virtual_gear(params, tooth, sap_roll, tip_form_radius)
    exact = root_strength.root_form_factors(virtual.rack_flank, virtual.module, virtual.teeth,
                                            virtual.pressure_angle, virtual.flank_base_angle,
                                            virtual.load)
    own = _helical_mapped_factors(params, tooth, virtual, transverse_flank, exact, gear_type)
    return own, exact, virtual


def _internal_shaper_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                            ring_tip_radius: float):
    """Root fillet of an internal gear cut by the pinion-type cutter (complement frame)."""
    cutter = params.shaper_cutter or ShaperCutterParameters()
    # The cutter's tip round cuts the ring root, so the default is the ring's
    # own hob edge radius c (the complement values have it swapped with e).
    tip_factor = (params.rack_factors(gear_type)[2] if cutter.tip_radius_factor is None
                  else cutter.tip_radius_factor)
    m, z = params.module, tooth.teeth
    tip, protuberance, cutter_shift, helix = (tip_factor * m, cutter.protuberance_factor * m,
                                              cutter.profile_shift, 0.0)
    if params.transverse:
        tip, protuberance, cutter_shift, helix = _helical_cutter(params, tooth, cutter, tip)
    return internal_shaper_generator.generate_internal_shaper_fillet(
        module=m,
        teeth=z,
        pressure_angle_rad=tooth.base_angle,
        flank_base_angle=tooth.involute_start_angle,
        root_radius=m * (z / 2 + tooth.shift + tooth.addendum),
        cutter_teeth=cutter.teeth,
        tip_radius=tip,
        protuberance=protuberance,
        cutter_profile_shift=cutter_shift,
        ring_tip_radius=ring_tip_radius,
        samples=params.segmentation.root_round,
        helix_angle_rad=float(helix),
    )


def _helical_cutter(params: GearPairParameters, tooth: ResolvedTooth,
                    cutter: ShaperCutterParameters, tip: float):
    """Transverse ``(tip radius, protuberance, profile shift, helix)`` of a helical cutter.

    The cutter's factors are normal ones (of ``m_n``), like the hob's; ``tip``
    is the default tip radius already in length units.
    """
    m_n, _, helix = helical.normal_values(params)
    beta_b = np.arctan(np.tan(helix) * np.cos(tooth.base_angle))
    if cutter.tip_radius_factor is not None:
        tip = cutter.tip_radius_factor * m_n
    return (tip, cutter.protuberance_factor * m_n / np.cos(beta_b),
            cutter.profile_shift * np.cos(helix), helix)


def ring_mating_nominal_root(params: GearPairParameters, tooth: ResolvedTooth) -> float:
    """Nominal ring root radius (the complement's tip circle)."""
    return float(params.module * (tooth.teeth / 2 + tooth.shift + tooth.addendum))


def _centre_line_overlap(elements, mid_angle: float) -> float:
    """How far (mm) points of ``elements`` lie past the tooth centre line ``mid_angle``."""
    largest = 0.0
    for element in elements:
        if isinstance(element, Spline):
            pts = np.asarray(element.vertices, dtype=float)
        else:
            t = np.linspace(element.start_angle, element.end_angle, 33)
            pts = np.column_stack([element.center[0] + element.radius * np.cos(t),
                                   element.center[1] + element.radius * np.sin(t)])
        past = np.hypot(pts[:, 0], pts[:, 1]) * np.sin(np.arctan2(pts[:, 1], pts[:, 0]) - mid_angle)
        largest = max(largest, float(np.max(past)))
    return largest


def _rack_instead(params: GearPairParameters, gear_type: str, use_structured_output: bool, note: str):
    """Generate this gear with the rack fillet and add ``note`` to its notes."""
    from dataclasses import replace

    if gear_type == 'driver':
        rack = replace(params, root_fillet_method='rack_trochoid',
                       driven_fillet_method=params.fillet_method_for('driven'))
    else:
        rack = replace(params, driven_fillet_method='rack_trochoid')
    result = generate_tooth_profile(rack, gear_type, use_structured_output)
    result[0].notes.insert(0, note)
    return result

def generate_tooth_profile(
    params: GearPairParameters, gear_type: str, use_structured_output: bool = True
) -> Union[
    Tuple[np.ndarray, np.ndarray, float, float, float],
    Tuple[StructuredToothProfile, float, float, float, str],
]:
    """Generate a single gear tooth profile with associated metadata."""

    tooth = resolve_tooth(params, gear_type)
    gear_spec = params.driver if gear_type == 'driver' else params.driven
    method, notes = tooth.method, tooth.notes
    teeth_calc, shift_calc, backlash_calc = tooth.teeth, tooth.shift, tooth.backlash
    addendum_calc, dedendum_calc, hob_edge_calc = tooth.addendum, tooth.dedendum, tooth.hob_edge
    tooth_edge_calc = tooth.tooth_edge
    base_angle, mid_angle = tooth.base_angle, tooth.mid_angle
    involute_start_angle = tooth.involute_start_angle
    involute_theta_start, involute_theta_end = tooth.involute_theta_start, tooth.involute_theta_end
    edge_angle, pitch_angle, alignment_angle = tooth.edge_angle, tooth.pitch_angle, tooth.alignment_angle

    root_radius = params.module * (teeth_calc / 2 - dedendum_calc + shift_calc)
    if not root_radius > 0:
        raise ValueError(
            f"The root circle diameter d_f = {2 * root_radius:.4f} mm is not above zero: too few "
            "teeth for this profile shift and dedendum.")
    if method == 'rack_trochoid' and gear_spec.teeth < 0:
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        notes.append(f"{label}: an internal gear is cut by a shaper cutter, not a rack (ISO 21771-1, "
                     "clause 11); the rack root drawn here is an approximation. The shaper-cutter "
                     "fillet (shaper_trochoid) gives the generated root.")

    # An internal gear is drawn through its complement: the ring's root fillet is
    # where the complement has its tip round.  With the shaper-cutter method that
    # part is generated by the cutter inside the ring; the ring's tip (the
    # complement's root) keeps the rack model's tip round.
    ring_fillet = None
    if method == 'shaper_trochoid' and gear_spec.teeth < 0:
        try:
            ring_fillet = _internal_shaper_fillet(params, gear_type, tooth, root_radius)
        except ValueError as exc:
            return _rack_instead(params, gear_type, use_structured_output,
                                 f"Internal gear: the shaper-cutter fillet is not possible "
                                 f"({exc}). The rack fillet is used.")
        notes.extend(ring_fillet.warnings)

    if method == 'shaper_trochoid' and ring_fillet is None:
        cutter = params.shaper_cutter or ShaperCutterParameters()
        tip_factor = hob_edge_calc if cutter.tip_radius_factor is None else cutter.tip_radius_factor
        tip, protuberance, cutter_shift, helix = (tip_factor * params.module,
                                                  cutter.protuberance_factor * params.module,
                                                  cutter.profile_shift, 0.0)
        if params.transverse:
            tip, protuberance, cutter_shift, helix = _helical_cutter(params, tooth, cutter, tip)
        fillet = shaper_fillet_generator.generate_shaper_fillet(
            module=params.module,
            teeth=teeth_calc,
            pressure_angle_rad=base_angle,
            flank_base_angle=involute_start_angle,
            root_radius=root_radius,
            cutter_teeth=cutter.teeth,
            tip_radius=tip,
            protuberance=protuberance,
            cutter_profile_shift=cutter_shift,
            samples=params.segmentation.root_round,
            helix_angle_rad=float(helix),
        )
        root1_vertices = [(float(x), float(y)) for x, y in fillet.points]
        root_end_angle = fillet.root_angle
        base_radius = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        involute_theta_start = float(np.sqrt(max((fillet.soi_radius / base_radius) ** 2 - 1.0, 0.0)))
        undercut_status = "OK" if fillet.tangent_to_involute else "Corrected"
    elif method == 'mating_optimized' and gear_spec.teeth > 0:
        try:
            mating = _mating_fillet(params, gear_type, tooth, root_radius)
        except mating_fillet_generator.FilletNotFound as exc:
            return _rack_instead(params, gear_type, use_structured_output,
                                 f"Mating-optimised fillet not possible: {exc}. The rack fillet is used.")
        root1_vertices = [(float(x), float(y)) for x, y in mating.points(params.segmentation.root_round)]
        root_end_angle = 0.0 if mating.full_root_radius else float(
            np.arctan2(mating.root_point[1], mating.root_point[0]))
        involute_theta_start = mating.form_roll
        undercut_status = "OK"
    elif params.transverse:  # helical: the rack's tip round is an ellipse in this plane
        b_n, d_n, c_n = _normal_rack(params, backlash_calc, dedendum_calc, hob_edge_calc)
        involute_theta_start, root1_vertices, root_end_angle, undercut = helical.rack_fillet(
            params, teeth_calc, shift_calc / np.cos(np.deg2rad(params.helix_angle_deg)), b_n, d_n,
            c_n, involute_start_angle, params.segmentation.root_round,
            tooth.protuberance, tooth.protuberance_angle)
        undercut_status = "Corrected" if undercut else "OK"
    elif tooth.protuberance > 0:  # spur gear cut by a protuberance hob
        involute_theta_start, root1_vertices, root_end_angle, undercut = helical.rack_fillet(
            replace(params, transverse=True), teeth_calc, shift_calc, backlash_calc,
            dedendum_calc, hob_edge_calc, involute_start_angle, params.segmentation.root_round,
            tooth.protuberance, tooth.protuberance_angle)
        undercut_status = "Corrected" if undercut else "OK"
    else:  # 'rack_trochoid' (and the tip of a shaper-cut or mating-optimised ring)
        involute_theta_start, alpha_transition, theta_end, undercut = gear_math.rack_fillet_start(
            params.module, teeth_calc, base_angle, shift_calc, backlash_calc, dedendum_calc,
            hob_edge_calc, involute_start_angle, involute_theta_start,
        )
        undercut_status = "Corrected" if undercut else "OK"

        root1_vertices = rack_trochoid_root_curve(
            params.module, teeth_calc, shift_calc, dedendum_calc, hob_edge_calc,
            theta_end, alpha_transition, params.segmentation.root_round,
        )
        root_end_angle = alpha_transition

    base_radius = 0.5 * params.module * teeth_calc * np.cos(base_angle)
    # Mating-optimised ring: its root fillet is where the complement has its tip round.
    ring_mating = None
    if method == 'mating_optimized' and gear_spec.teeth < 0:
        try:
            ring_mating = _ring_mating_fillet(
                params, gear_type, tooth, float(base_radius * np.sqrt(1 + involute_theta_start ** 2)))
        except mating_fillet_generator.FilletNotFound as exc:
            return _rack_instead(params, gear_type, use_structured_output,
                                 f"Mating-optimised fillet not possible: {exc}. The rack fillet is used.")
        involute_theta_end = ring_mating.form_roll
    if ring_fillet is not None:
        # The ring involute ends where the cutter's tip round leaves it.
        involute_theta_end = float(np.sqrt(max((ring_fillet.soi_radius / base_radius) ** 2 - 1.0, 0.0)))
        if not ring_fillet.tangent_to_involute:
            undercut_status = "Corrected"

    if tooth.protuberance > 0:
        rb_fillet = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        depth = helical.fillet_undercut(root1_vertices, rb_fillet, involute_start_angle)
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        notes.append(f"{label}: protuberance hob undercut q_Fs = {depth:.4f} mm, root form "
                     f"diameter d_Ff = {2 * rb_fillet * np.hypot(1.0, involute_theta_start):.4f} mm "
                     "(ISO 21771-1, 8.2.1).")
    if tooth.chamfer is not None and involute_theta_start >= involute_theta_end:
        raise ValueError("The tip chamfer reaches the start of the involute: make it lower.")
    if involute_theta_start >= involute_theta_end:
        raise ValueError(
            "The root fillet reaches the tooth tip: no involute flank is left. "
            "Check the profile shift, dedendum and tip radius values."
        )

    tip_radius = params.module * (teeth_calc / 2 + shift_calc + addendum_calc)
    edge_radius = params.module * tooth_edge_calc
    relief = None
    flank_end = involute_theta_end
    if tooth.relief is not None:
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        relief = _profile_relief(tooth, base_radius, involute_theta_start, involute_theta_end,
                                 label, notes)
        if relief.root_amount > 0:
            # The tool that relieves the root generates the fillet turned with it, so
            # the fillet still meets the relieved flank.
            turn = relief.root_amount / base_radius
            cos_t, sin_t = np.cos(turn), np.sin(turn)
            root1_vertices = [(float(cos_t * x - sin_t * y), float(sin_t * x + cos_t * y))
                              for x, y in root1_vertices]
            root_end_angle = float(root_end_angle + turn)
        if relief.tip_amount > 0:
            if edge_radius > 0:
                # The tip round is tangent to the relieved flank and the tip circle.
                rho, centre = relief.tip_round(relief.tip_start * (1 + 1e-9), tip_radius,
                                               edge_radius)
                flank_end = rho / base_radius
                edge_angle = float(np.arctan2(centre[1], centre[0]))
            else:
                edge_angle = float(edge_angle + relief.tip_amount / base_radius)
            if edge_angle > mid_angle:
                raise ValueError(
                    f"{label}: the tip relief C_alpha_a = {relief.tip_amount:g} mm makes the "
                    "tooth tip pointed: make it smaller or the tip round smaller.")
        flank1_vertices = relief.flank(base_radius * involute_theta_start,
                                       base_radius * flank_end, params.segmentation.involute)
    else:
        flank1_vertices = involute_curve(
            params.module, teeth_calc, params.segmentation.involute,
            involute_theta_start, involute_theta_end, base_angle, involute_start_angle,
        )
    pinion_mating = method == 'mating_optimized' and ring_mating is None
    if method == 'shaper_trochoid' or pinion_mating:
        # Make the junction exact (the fillet end lies on the involute to ~1e-12).
        flank1_vertices[0] = root1_vertices[-1]

    chamfer1_vertices = None
    if tooth.chamfer is not None:
        chamfer1_vertices = tooth.chamfer.points(params.segmentation.edge)
        chamfer1_vertices[0] = flank1_vertices[-1]

    # Tip round: a true circular arc tangent to the involute and the tip circle.
    edge1: Optional[Union[Arc, Spline]] = None
    ring_root: Optional[List[Tuple[float, float]]] = None
    if ring_fillet is not None:
        # Shaper-cut ring root: the fillet runs from the end of the involute to
        # the ring root circle (the complement's tip circle).
        ring_root = [(float(x), float(y)) for x, y in ring_fillet.points[::-1]]
        flank1_vertices[-1] = ring_root[0]
        edge_angle = ring_fillet.root_angle
    elif ring_mating is not None:
        # Mating-optimised ring root: a circular arc from the involute to the
        # ring root circle (the complement's tip circle), ISO 21771-1 A.2.3/A.2.4.
        start, end = ring_mating.arc_angles()
        edge1 = Arc(center=ring_mating.centre, radius=ring_mating.radius,
                    start_angle=start, end_angle=end)
        flank1_vertices[-1] = tuple(float(v) for v in ring_mating.points(2)[-1])
        edge_angle = mid_angle if ring_mating.full_root_radius else float(
            np.arctan2(ring_mating.root_point[1], ring_mating.root_point[0]))
    elif edge_radius > 0:
        centre = (tip_radius - edge_radius) * np.array([np.cos(edge_angle), np.sin(edge_angle)])
        tip_side = chamfer1_vertices if chamfer1_vertices is not None else flank1_vertices
        tangent_point = np.array(tip_side[-1])
        start = float(np.arctan2(*(tangent_point - centre)[::-1]))
        end = float(edge_angle)
        while end < start:
            end += 2 * np.pi
        edge1 = Arc(center=(float(centre[0]), float(centre[1])), radius=float(edge_radius),
                    start_angle=start, end_angle=end)
        # Snap the flank (or chamfer) end onto the arc (it lies on it to rounding error).
        tip_side[-1] = (float(centre[0] + edge_radius * np.cos(start)),
                        float(centre[1] + edge_radius * np.sin(start)))

    outer1 = outer_arc(params.module, teeth_calc, shift_calc, addendum_calc, edge_angle, mid_angle)
    root1_arc = root_arc(params.module, teeth_calc, shift_calc, dedendum_calc, root_end_angle)

    def mirrored(element):
        if element is None:
            return None
        if isinstance(element, Spline):
            return Spline(vertices=list(reversed(transformations.reflect_y_vertices(element.vertices))))
        return transformations.reflect_y_arc(element)

    if ring_root is not None:
        if undercut_status == "OK":
            # Rack-cut ring tip, involute and shaper-cut root form one smooth curve.
            flank1_vertices = flank1_vertices + ring_root[1:]
        else:
            edge1 = Spline(vertices=ring_root)

    if outer1.end_angle - outer1.start_angle <= 1e-12:
        outer1 = None  # the two tip rounds (or flanks) meet on the centre line
    if root1_arc.end_angle - root1_arc.start_angle <= 1e-12:
        # The two root fillets meet on the space centre line (full round root).
        # A reversed arc would be written to the DXF as an almost full circle.
        root1_arc = None

    if pinion_mating:
        # The fillet is a true circular arc (ISO 21771-1, Annex A.2.3 / A.2.4).
        start, end = mating.arc_angles()
        fillet1 = Arc(center=mating.centre, radius=mating.radius, start_angle=start, end_angle=end)
        flank1 = Spline(vertices=flank1_vertices)
        side1 = [root1_arc, fillet1, flank1, edge1, outer1]
        side2 = [mirrored(outer1), mirrored(edge1),
                 Spline(vertices=transformations.reflect_y_vertices(flank1_vertices)),
                 mirrored(fillet1), mirrored(root1_arc)]
    elif undercut_status == "OK":
        profile1 = Spline(vertices=root1_vertices + flank1_vertices[1:])
        profile2 = Spline(vertices=list(reversed(
            transformations.reflect_y_vertices(profile1.vertices))))
        side1 = [root1_arc, profile1, edge1, outer1]
        side2 = [mirrored(outer1), mirrored(edge1), profile2, mirrored(root1_arc)]
    else:
        root1 = Spline(vertices=root1_vertices)
        flank1 = Spline(vertices=flank1_vertices)
        side1 = [root1_arc, root1, flank1, edge1, outer1]
        side2 = [mirrored(outer1), mirrored(edge1),
                 Spline(vertices=transformations.reflect_y_vertices(flank1_vertices)),
                 Spline(vertices=transformations.reflect_y_vertices(root1_vertices)),
                 mirrored(root1_arc)]
    if chamfer1_vertices is not None:
        # The chamfer is a second involute between the flank and the tip (round).
        chamfer1 = Spline(vertices=chamfer1_vertices)
        side1.insert(len(side1) - 2, chamfer1)
        side2.insert(2, mirrored(chamfer1))
    if _centre_line_overlap([el for el in side1 if el is not None],
                            mid_angle) > 0.01 * params.module:
        # A very small gear (few teeth, negative shift): the root fillet loops past
        # the tooth centre line, so the outline would span more than one pitch.
        # (Up to 0.01 m is let through: the smallest pinions' fillets touch there.)
        raise ValueError(
            "The root fillet loops past the tooth centre line, so the outline would overlap the "
            "next tooth: too few teeth for this profile shift. Increase the profile shift or "
            "the number of teeth.")
    elements = [el for el in side2 + side1 if el is not None]

    base_radius = 0.5 * params.module * teeth_calc * np.cos(base_angle)
    involute_radii = (float(base_radius * np.sqrt(1 + involute_theta_start ** 2)),
                      float(base_radius * np.sqrt(1 + involute_theta_end ** 2)))
    structured_profile = StructuredToothProfile(elements=elements, notes=notes, tip_radius=float(tip_radius),
                                                involute_radii=involute_radii)
    if ring_mating is not None:
        if ring_mating.full_root_radius:
            structured_profile.root_radius = ring_mating.root_radius
        structured_profile.fillet_info, structured_profile.root_strength = _ring_fillet_report(
            params, ring_mating, ring_mating_nominal_root(params, tooth))
    elif pinion_mating:
        structured_profile.root_radius = mating.root_radius
        structured_profile.fillet_info, structured_profile.root_strength = _fillet_report(
            params, gear_type, tooth, mating, root_radius, base_radius)

    return structured_profile, float(teeth_calc), float(pitch_angle), float(alignment_angle), undercut_status
