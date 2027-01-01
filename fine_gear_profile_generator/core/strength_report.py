"""Root strength (ISO 6336-3 method B ``Y_F``, ``Y_S``) of the drawn fillets.

Used by :mod:`.geometry_generator` for the mating-optimised fillet report and by
:mod:`.gear_core` for the report of every fillet method.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import numpy as np

from . import helical
from . import mating_fillet as mating_fillet_generator
from . import root_strength
from .models import (FilletReport, GearPairParameters, RootStrengthReport,
                     Spline, StructuredToothProfile)
from .tooth_setup import (ResolvedTooth, _normal_rack, resolve_tooth)


def _flank_points(fillet_points, rb: float, psi: float, roll_start: float, roll_end: float,
                  samples: int = 400, relief=None) -> np.ndarray:
    """Fillet points followed by the involute of flank 1, root to tip (``relief``: as modified)."""
    u = np.linspace(roll_start, roll_end, samples)[1:]
    if relief is not None:
        return np.vstack([np.asarray(fillet_points), relief.point(rb * u).T])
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
                   base_radius: float, relief=None) -> Tuple[FilletReport, Optional[RootStrengthReport]]:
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
                                  mating.form_roll, tooth.involute_theta_end, relief=relief)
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
                          mating.form_roll, roll_end, relief=relief),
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
    from .geometry_generator import generate_tooth_profile  # drawing needs the set-up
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
