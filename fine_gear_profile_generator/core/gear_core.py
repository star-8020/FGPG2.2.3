"""Core calculation orchestrator for the Fine Gear Profile Generator."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional, Union

import numpy as np

from . import (basic_data, contact_stress, gear_math, geometry_generator, helical, load_capacity, model3d,
               segmentation)
from .models import (
    GearPairAnalysis,
    GearPairParameters,
    GearPairResult,
    GearProfileGeometry,
    StructuredToothProfile,
)


def _resolve_parameters(
    params: Union[GearPairParameters, Dict[str, float]],
) -> GearPairParameters:
    """Normalize legacy dictionaries into ``GearPairParameters`` instances."""

    if isinstance(params, GearPairParameters):
        return params
    return GearPairParameters.from_dict(params)


def resolve_center_distance(params: GearPairParameters) -> GearPairParameters:
    """Parameters with the gear 2 profile shift derived from a given centre distance.

    Returns ``params`` itself when no centre distance is given.  For a helical
    pair the centre distance fixes the transverse working pressure angle; the
    shifts stay normal-plane values (``x_n = x_t / cos(beta)``).  The result
    keeps ``center_distance``, so applying this twice gives the same values.
    """

    if params.center_distance is None:
        return params
    cb = float(np.cos(np.deg2rad(params.helix_angle_deg)))
    alpha_t = np.rad2deg(np.arctan(np.tan(np.deg2rad(params.pressure_angle_deg)) / cb))
    shift_sum = gear_math.shift_sum_for_center_distance(
        params.module / cb, params.driver.teeth, params.driven.teeth, alpha_t,
        params.center_distance) / cb
    driven = replace(params.driven, profile_shift=shift_sum - params.driver.profile_shift)
    return replace(params, driven=driven)


def _describe_undercut(geometry_status: str) -> str:
    """Translate the geometry generator status into a user-facing message.

    The geometry generator detects undercut exactly (the fillet intersects the
    involute instead of joining it tangentially), so its result is used rather
    than the approximate ``x_min = h_a - z sin^2(alpha) / 2`` rule.
    """

    return "OK" if geometry_status == "OK" else "Undercut (profile corrected)"


def generate_gear_pair(
    params: Union[GearPairParameters, Dict[str, float]],
    drawn: Optional[Dict[str, GearProfileGeometry]] = None,
) -> GearPairResult:
    """Compute all derived geometry and analysis data for the supplied gear pair.

    ``drawn`` holds a gear (``'driver'`` or ``'driven'``) that is drawn already, for one that meshes
    with two others (the planet of :mod:`.planetary`): its outline is used as it is.
    """

    given = resolve_center_distance(_resolve_parameters(params))
    # Helical gears are drawn in the transverse section, which meshes like a
    # spur pair with the transverse values; spur gears pass through unchanged.
    p = helical.transverse_parameters(given)

    # With a shape tolerance, each gear gets the point counts that keep its
    # splines within it (core.segmentation); else the counts given are drawn.
    draw = (geometry_generator.generate_tooth_profile if p.segmentation.tolerance is None
            else segmentation.fit)
    drawn = drawn or {}
    profiles = {gear_type: draw(p, gear_type) for gear_type in ('driver', 'driven') if gear_type not in drawn}
    for gear_type, ready in drawn.items():
        report = ready.fillet_info and replace(ready.fillet_info)  # its tip clearance is that of this pair
        profiles[gear_type] = (replace(ready.profile, fillet_info=report), ready.teeth, ready.pitch_angle,
                               ready.alignment_angle, None)

    def actual_tip(gear_type: str, teeth: int):
        # External gears: use the tip radius actually drawn (it may have been
        # topped because the tooth was pointed).  Internal gears: nominal, with
        # the gear's own addendum (each gear may have its own basic rack).
        if teeth > 0:
            return profiles[gear_type][0].tip_radius
        spec = p.driver if gear_type == 'driver' else p.driven
        return gear_math.tip_radius(p.module, teeth, spec.profile_shift,
                                    p.rack_factors(gear_type)[0])

    contact_ratio, center_dist = gear_math.calculate_contact_ratio(
        p.module, p.driver.teeth, p.driven.teeth,
        p.driver.profile_shift, p.driven.profile_shift,
        p.pressure_angle_deg, p.addendum_factor,
        tip_radius1=actual_tip('driver', p.driver.teeth),
        tip_radius2=actual_tip('driven', p.driven.teeth),
    )

    mesh_warnings = gear_math.internal_mesh_interference(
        p.module, p.driver.teeth, p.driven.teeth,
        p.driver.profile_shift, p.driven.profile_shift,
        p.pressure_angle_deg, p.addendum_factor,
        tip_radius1=actual_tip('driver', p.driver.teeth),
        tip_radius2=actual_tip('driven', p.driven.teeth),
    )

    _clearances, tip_warnings = gear_math.tip_root_clearance(
        p.module, p.driver.teeth, p.driven.teeth,
        p.driver.profile_shift, p.driven.profile_shift,
        p.pressure_angle_deg, p.addendum_factor, p.dedendum_factor,
        tip_radius1=actual_tip('driver', p.driver.teeth),
        tip_radius2=actual_tip('driven', p.driven.teeth),
        root_radius1=getattr(profiles['driver'][0], 'root_radius', None),
        root_radius2=getattr(profiles['driven'][0], 'root_radius', None),
        backlash_factor=p.backlash_factor,
        d2=p.rack_factors('driven')[1],
    )
    mesh_warnings = mesh_warnings + tip_warnings
    # Tip clearance over a mating-optimised root (ISO 21771-1, 5.3.8).
    for gear_type, value in (('driven', _clearances[0]), ('driver', _clearances[1])):
        info = getattr(profiles[gear_type][0], 'fillet_info', None)
        if info is not None:
            info.tip_clearance = value

    # Root strength (ISO 6336-3 method B Y_F*Y_S) of every fillet method, so that
    # methods can be compared; the mating-optimised fillet already has its own.
    for gear_type, other in (('driver', 'driven'), ('driven', 'driver')):
        profile = profiles[gear_type][0]
        if isinstance(profile, StructuredToothProfile) and profile.root_strength is None:
            profile.root_strength = geometry_generator.root_strength_report(
                p, gear_type, profile, profiles[other][0], center_dist)

    assembly_warnings = gear_math.radial_assembly_interference(
        p.module, p.driver.teeth, p.driven.teeth,
        p.driver.profile_shift, p.driven.profile_shift,
        p.pressure_angle_deg, p.addendum_factor,
        tip_radius1=actual_tip('driver', p.driver.teeth),
        tip_radius2=actual_tip('driven', p.driven.teeth),
        a2=p.rack_factors('driven')[0],
    )

    contact_ratio_drawn, contact_warnings = gear_math.drawn_flank_contact(
        p.module, p.driver.teeth, p.driven.teeth,
        p.driver.profile_shift, p.driven.profile_shift,
        p.pressure_angle_deg,
        profiles['driver'][0].involute_radii, profiles['driven'][0].involute_radii,
    )

    contact_warnings = contact_warnings + gear_math.contact_ratio_cautions(
        contact_ratio, contact_ratio_drawn)

    tip_shortening = 0.0
    if p.tip_shortening:
        tip_shortening = gear_math.tip_shortening_factor(
            p.driver.teeth, p.driven.teeth, p.driver.profile_shift, p.driven.profile_shift,
            p.pressure_angle_deg,
        ) * p.module / given.module  # factor of the module as given (normal for helical)

    # Herringbone gears: the overlap ratio of one helix (ISO 6336-1, b_B).
    overlap = helical.overlap_ratio(model3d.overlap_face_width(given), given.helix_angle_deg, given.module)

    def geometry(gear_type: str) -> GearProfileGeometry:
        profile, teeth, pitch, align, status = profiles[gear_type]
        if gear_type in drawn:
            return replace(drawn[gear_type], profile=profile)
        return GearProfileGeometry(
            profile=profile,
            teeth=int(teeth),
            pitch_angle=float(pitch),
            alignment_angle=float(align),
            undercut_status=_describe_undercut(status),
            notes=list(profile.notes),
        )

    for gear_type in ('driver', 'driven'):  # bore and rim of the 3D model
        model3d.check_body(given, gear_type, profiles[gear_type][0])

    pair = (given, p, (profiles['driver'][0], profiles['driven'][0]), center_dist, _clearances)
    basic = basic_data.pair_basic_data(*pair)
    # The stress estimates keep the path of contact from tip form to tip form circle
    # until they are checked against the ISO 6336 texts (issue #44).
    loaded = basic
    if any(g.mate_tip_past_involute is not None for g in (basic.gear1, basic.gear2)):
        loaded = basic_data.pair_basic_data(*pair, limit_to_involute=False)
    contact = contact_stress.pair_contact_stress(given, p, loaded)
    return GearPairResult(
        analysis=GearPairAnalysis(
            contact_ratio=contact_ratio, center_distance=center_dist, mesh_warnings=mesh_warnings,
            tip_shortening=tip_shortening,
            contact_ratio_drawn=contact_ratio_drawn, contact_warnings=contact_warnings,
            assembly_warnings=assembly_warnings,
            helix_angle_deg=given.helix_angle_deg,
            overlap_ratio=overlap,
            total_contact_ratio=None if overlap is None else contact_ratio + overlap,
            driven_shift_from_center_distance=(
                None if given.center_distance is None else given.driven.profile_shift),
        ),
        gear1=geometry('driver'),
        gear2=geometry('driven'),
        section=p,
        basic=basic,
        contact=contact,
        rating=load_capacity.pair_load_capacity(
            given, loaded, contact,
            tuple(getattr(profiles[g][0], 'root_strength', None) for g in ('driver', 'driven'))),
    )
