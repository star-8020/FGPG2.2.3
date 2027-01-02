# SPDX-License-Identifier: GPL-3.0-only
# involute_curve, rack_trochoid_root_curve, outer_arc and root_arc
# correspond to FGPG2 (https://github.com/dymaxionkim/FGPG2, GPL-3.0), modified for
# FGPG since 2025-10-11: see the file NOTICE.
"""Tooth set-up for the outline: basic curves, the resolved tooth data and the cutters.

:func:`resolve_tooth` gathers what one gear's outline needs (teeth, shift, rack
factors, involute range, tip round); the other helpers set up the tip chamfer,
the tip and root relief, the protuberance hob, the mating-optimised and the
shaper-cutter fillets that :mod:`.geometry_generator` draws.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass, fields, replace
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from . import gear_math, helical
from . import internal_shaper_fillet as internal_shaper_generator
from . import mating_fillet as mating_fillet_generator
from . import internal_mating_fillet as internal_mating_generator
from . import tip_chamfer as tip_chamfer_generator
from . import mating_fit as mating_fit_generator
from . import profile_relief as profile_relief_generator
from .models import (Arc, GearPairParameters, InfoNote, ShaperCutterParameters)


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
    return list(zip(x_coords, y_coords, strict=True))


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
    return list(zip(x_coords, y_coords, strict=True))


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
    # Tip and root relief (ISO 21771-1, 8.3.2), profile slope (8.3.3) and
    # profile crowning (8.3.4) as given, (C_alpha_a, d_C_alpha_a, C_alpha_f, d_C_alpha_f,
    # C_H_alpha, C_alpha, crowning centre diameter) in mm; None without any.
    # Resolved on the flank by generate_tooth_profile(), where the root form
    # diameter is known.
    relief: Optional[Tuple[float, ...]] = None
    # Rise of the roughing hob's tip line for the machining allowance q
    # (ISO 21771-1, 9.3), a factor of the module, already taken off ``dedendum``;
    # 0 without one.
    allowance_raise: float = 0.0
    # Addendum (x m) asked for when the flanks meet before that tip circle (a pointed
    # tip, ``addendum`` being where they meet); None for a tooth with a top land.
    uncut_addendum: Optional[float] = None
    # Internal gear: roll (tan alpha) where the ring's tip round leaves the involute and the
    # polar angle of the arc's centre (gear_math.ring_tip_round), its radius being
    # ``hob_edge`` x m; None for an external gear and for a ring whose tip circle lies
    # inside its base circle, which keeps the rack model's curve there.
    ring_tip: Optional[Tuple[float, float]] = None
    # An internal gear, drawn through its complement: the drawn root is the ring's tip.
    internal: bool = False


def resolve_tooth(params: GearPairParameters, gear_type: str) -> ResolvedTooth:
    """Resolve the values that :func:`generate_tooth_profile` draws one tooth from."""

    gear_spec = params.driver if gear_type == 'driver' else params.driven
    rack_a, rack_d, rack_c, rack_e = params.rack_factors(gear_type)

    (teeth_calc, shift_calc, backlash_calc, addendum_calc, dedendum_calc,
     hob_edge_calc, tooth_edge_calc) = gear_math.handle_internal_gear_parameters(
        gear_spec.teeth, gear_spec.profile_shift, params.backlash_factor, rack_a,
        rack_d, rack_c, rack_e
    )
    # The backlash comes from the tool moving in (ISO 21771-1, 9.5): the same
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
    asked = addendum_calc
    addendum_calc, tooth_edge_calc, tip_notes = gear_math.fit_tooth_tip(
        teeth_calc, params.pressure_angle_deg, shift_calc, backlash_calc,
        addendum_calc, tooth_edge_calc,
    )
    notes.extend(tip_notes)

    # Machining allowance (ISO 21771-1, 9.2.1, 9.3 and 9.5): a protuberance hob roughs
    # with the allowance q left on each flank, i.e. at a profile shift larger by
    # q / (m_n sin(alpha_n)); its tip line, and so the root it leaves, stands that
    # much higher than a hob at the finishing position.
    allowance_raise = _allowance_raise(params, gear_type, gear_spec.teeth, method)
    if allowance_raise > 0:
        dedendum_calc -= allowance_raise
        notes.append(InfoNote(
            f"{'Gear 1' if gear_type == 'driver' else 'Gear 2'}: machining allowance "
            f"q = {params.protuberance(gear_type)[2]:g} mm: the hob roughs at a profile "
            f"shift larger by q / (m_n sin(alpha_n)), so the root circle is "
            f"{2 * allowance_raise * params.module:.4f} mm larger in diameter than at "
            "the finishing position (ISO 21771-1, 9.3)."))

    ring_tip = None
    if gear_spec.teeth < 0:
        # The ring's tip round: an arc of radius e tangent to the tip circle and the
        # involute, as on an external tooth (ISO 21771-1, A.3.1), whatever cuts the root.
        hob_edge_calc, ring_tip, tip_notes = gear_math.fit_ring_tip(
            teeth_calc, params.pressure_angle_deg, shift_calc, backlash_calc, dedendum_calc, hob_edge_calc)
        notes.extend(tip_notes)
    ring_chamfer = gear_spec.teeth < 0 and params.tip_chamfer(gear_type)[0] > 0
    if ring_tip is None and not ring_chamfer and (method == 'rack_trochoid' or gear_spec.teeth < 0):
        # (A ring whose tip circle lies inside its base circle: the rack model's tip.)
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

    relief = _relief_inputs(params, gear_type)
    internal = gear_spec.teeth < 0
    chamfer = _tip_chamfer(params, gear_type, internal, teeth_calc, shift_calc,
                           dedendum_calc if internal else addendum_calc,
                           hob_edge_calc if internal else tooth_edge_calc, base_angle, mid_angle,
                           involute_start_angle)
    if internal and params.tip_chamfer_height > 0 and params.driven_tip_chamfer_height is None:
        notes.append("Gear 2: the tip chamfer of gear 1 is not used for the internal gear; "
                     "give gear 2 its own height h_K to chamfer the ring too.")
    if chamfer is not None:
        rb = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        form_roll = float(np.sqrt((chamfer.form_radius / rb) ** 2 - 1.0))
        if internal:
            ring_tip = (form_roll, chamfer.edge_angle)
        else:
            involute_theta_end = form_roll
            edge_angle = chamfer.edge_angle
        if not _changes_tip(relief):  # else the chamfer turned with the flank is noted
            notes.append(chamfer_note("Gear 1" if gear_type == 'driver' else "Gear 2", chamfer))

    return ResolvedTooth(
        method=method, notes=notes, teeth=teeth_calc, shift=shift_calc, backlash=backlash_calc,
        addendum=addendum_calc, dedendum=dedendum_calc, hob_edge=hob_edge_calc,
        tooth_edge=tooth_edge_calc, base_angle=base_angle, mid_angle=mid_angle,
        involute_start_angle=involute_start_angle, involute_theta_start=involute_theta_start,
        involute_theta_end=involute_theta_end, edge_angle=edge_angle, pitch_angle=pitch_angle,
        alignment_angle=alignment_angle, protuberance=protuberance,
        protuberance_angle=protuberance_angle, chamfer=chamfer, relief=relief,
        allowance_raise=allowance_raise, ring_tip=ring_tip,
        uncut_addendum=asked if addendum_calc < asked else None, internal=internal,
    )


def _tip_chamfer(params: GearPairParameters, gear_type: str, internal: bool, teeth: int,
                 shift: float, addendum: float, tooth_edge: float, base_angle: float,
                 mid_angle: float, involute_start_angle: float):
    """Tip chamfer of this gear (ISO 21771-1, 8.2.2), or ``None``.

    ``addendum`` and ``tooth_edge`` are the gear's own (of a ring: towards the axis)."""

    height, angle = params.tip_chamfer(gear_type)
    if height <= 0:
        return None
    m = params.module
    try:
        return tip_chamfer_generator.resolve(
            height, angle, params.helix_angle_deg if params.transverse else 0.0, m, teeth,
            base_angle, involute_start_angle, mid_angle,
            m * (teeth / 2 + shift + (-addendum if internal else addendum)),
            m * tooth_edge, m * shift, internal)
    except ValueError as exc:
        raise ValueError(f"{'Gear 1' if gear_type == 'driver' else 'Gear 2'}: {exc}") from None


def chamfer_note(label: str, chamfer: tip_chamfer_generator.TipChamfer) -> InfoNote:
    """The values of a tip chamfer as drawn."""

    return InfoNote(
        f"{label}: tip chamfer h_K = {chamfer.height:.4f} mm, tip form diameter d_Fa = "
        f"{2 * chamfer.form_radius:.4f} mm, tip thickness s_aK = {chamfer.tip_thickness:.4f} mm "
        f"(transverse), chamfering base diameter d_bK = {2 * chamfer.base_radius:.4f} mm, tool "
        f"form height h_FfP0 = {chamfer.tool_form_height:.4f} mm (ISO 21771-1, 8.2.2).")


def _relief_inputs(params: GearPairParameters, gear_type: str) -> Optional[Tuple[float, ...]]:
    """Profile modifications of this gear as given (ISO 21771-1, 8.3.2 to 8.3.4), or ``None``."""

    relief = params.profile_relief(gear_type)
    slope, crowning, centre = params.profile_modification(gear_type)
    if not (relief[0] > 0 or relief[2] > 0 or slope != 0 or crowning > 0):
        return None
    return tuple(relief) + (slope, crowning, centre)


def _changes_tip(relief: Optional[Tuple[float, ...]]) -> bool:
    """Whether profile modifications as given take material off at the tip form diameter."""

    return relief is not None and (relief[0] > 0 or relief[4] > 0 or relief[5] > 0)


def _profile_relief(tooth: ResolvedTooth, base_radius: float, roll_start: float,
                    roll_end: float, label: str,
                    notes: List[str]) -> profile_relief_generator.ProfileRelief:
    """Resolve the modifications of a flank drawn from ``roll_start`` to ``roll_end`` (rolls
    ``tan alpha``, increasing; a ring's tip lies at ``roll_start``)."""

    tip, d_ca, root, d_cf, slope, crowning, d_crown = tooth.relief
    rb = base_radius
    if tooth.internal:
        roll_start, roll_end = roll_end, roll_start
    rho_ff, rho_fa = rb * roll_start, rb * roll_end
    d_ff, d_fa = 2 * rb * np.hypot(1.0, roll_start), 2 * rb * np.hypot(1.0, roll_end)
    direction = -1.0 if tooth.internal else 1.0

    def roll(diameter, symbol, what="relief start diameter"):
        if not min(d_ff, d_fa) < diameter < max(d_ff, d_fa):
            raise ValueError(
                f"{label}: the {what} {symbol} = {diameter:g} mm must lie on the "
                f"involute flank, between d_Ff = {d_ff:.4f} mm and d_Fa = {d_fa:.4f} mm.")
        return float(np.sqrt((0.5 * diameter) ** 2 - rb * rb))

    rho_ca = roll(d_ca, "d_C_alpha_a") if tip > 0 else rho_fa
    rho_cf = roll(d_cf, "d_C_alpha_f") if root > 0 else rho_ff
    if tip > 0 and root > 0 and direction * (rho_cf - rho_ca) > 0:
        raise ValueError(f"{label}: the root relief (from d_C_alpha_f = {d_cf:g} mm) and the tip relief "
                         f"(from d_C_alpha_a = {d_ca:g} mm) overlap: d_C_alpha_f must not be "
                         f"{'below' if tooth.internal else 'above'} d_C_alpha_a.")
    rho_c = 0.5 * (rho_ff + rho_fa)
    half = 0.5 * abs(rho_fa - rho_ff)
    if crowning > 0:
        if d_crown > 0:
            rho_c = roll(d_crown, "d", "profile crowning centre diameter")
        half = max(abs(rho_c - rho_ff), abs(rho_fa - rho_c))
    parts = []
    if tip > 0:
        parts.append(f"tip relief C_alpha_a = {tip:.4f} mm from d_C_alpha_a = {d_ca:.4f} mm "
                     f"(L_C_alpha_a = {abs(rho_fa - rho_ca):.4f} mm to d_Fa = {d_fa:.4f} mm)")
    if root > 0:
        parts.append(f"root relief C_alpha_f = {root:.4f} mm from d_C_alpha_f = {d_cf:.4f} mm "
                     f"(L_C_alpha_f = {abs(rho_cf - rho_ff):.4f} mm to d_Ff = {d_ff:.4f} mm)")
    if tip > 0 or root > 0:
        notes.append(InfoNote(f"{label}: " + ", ".join(parts) + ", linear along the line of action, "
                              "transverse (ISO 21771-1, 8.3.2)."))
    parts = []
    if slope != 0:
        towards = "tip" if slope > 0 else "root"
        parts.append(f"profile slope C_H_alpha = {slope:+.4f} mm (material off towards the "
                     f"{towards}, linear from d_Ff = {d_ff:.4f} to d_Fa = {d_fa:.4f} mm, 8.3.3)")
    if crowning > 0:
        d_c = 2 * float(np.hypot(rb, rho_c))
        parts.append(f"profile crowning C_alpha = {crowning:.4f} mm (parabolic from d = "
                     f"{d_c:.4f} mm, C_alpha reached {half:.4f} mm of roll away, 8.3.4)")
    if parts:
        notes.append(InfoNote(f"{label}: " + ", ".join(parts) + "; transverse, normal to the involute "
                              "(ISO 21771-1)."))
    return profile_relief_generator.ProfileRelief(
        base_radius=float(rb), start_angle=float(tooth.involute_start_angle),
        tip_amount=float(tip), tip_start=rho_ca, tip_end=rho_fa,
        root_amount=float(root), root_start=rho_cf, root_end=rho_ff,
        slope_amount=float(slope), crowning_amount=float(crowning),
        crowning_centre=float(rho_c), crowning_half=float(half), direction=direction)


@dataclass
class TipShape:
    """The tip of a tooth whose flank is modified: where the modified flank ends and what follows.

    For a ring these are the ring's tip on its complement (the drawn root)."""

    flank_roll: float                                    # roll (tan alpha) where the flank ends
    edge_angle: float                                    # polar angle where the tip circle starts
    round_centre: Optional[Tuple[float, float]]          # centre of the tip round, if any
    round_radius: float                                  # its radius [mm]
    chamfer: Optional[tip_chamfer_generator.TipChamfer]  # turned with the flank


def modified_tip(tooth: ResolvedTooth, module: float, relief: profile_relief_generator.ProfileRelief,
                 label: str) -> Optional[TipShape]:
    """The tip next to a modified flank, or ``None`` when the modification leaves it as it is
    (nothing is taken off next to the tip form diameter).

    A tip round is tangent to the modified flank and the tip circle; a tip chamfer is turned
    with the flank's end at ``d_Fa``; a sharp tip moves along the tip circle.  A ring whose
    tip circle lies inside its base circle (``tooth.ring_tip`` None) gives ``None`` too: its
    tip curve is turned whole (:func:`.geometry_generator._build_flank_and_tip`).
    """

    if not (relief.tip_amount > 0 or relief.whole_flank):
        return None
    internal = tooth.internal
    rb = relief.base_radius
    roll_fa = relief.tip_end / rb
    turn = float(relief.turn(relief.tip_end))
    radius = module * (tooth.hob_edge if internal else tooth.tooth_edge)
    if tooth.chamfer is not None:
        chamfer = tooth.chamfer.turned(turn)
        shape = TipShape(roll_fa, chamfer.edge_angle, chamfer.round_centre, radius, chamfer)
    elif internal and tooth.ring_tip is None:
        return None
    elif radius > 0:
        tip_circle = module * (tooth.teeth / 2 + tooth.shift
                               + (-tooth.dedendum if internal else tooth.addendum))
        # Where the round does not reach the tip circle yet: just past the start of a tip
        # relief, or the middle of a flank that is modified over its whole length.
        low = relief.tip_start if relief.tip_amount > 0 else 0.5 * (relief.root_end + relief.tip_end)
        rho, centre = relief.tip_round(low * (1 + relief.direction * 1e-9), tip_circle, radius)
        shape = TipShape(rho / rb, float(np.arctan2(centre[1], centre[0])), centre, radius, None)
    else:
        start = tooth.ring_tip[1] if internal else tooth.edge_angle
        shape = TipShape(roll_fa, float(start + turn), None, 0.0, None)
    if shape.edge_angle < 0 if internal else shape.edge_angle > tooth.mid_angle:
        what = (f"tip relief C_alpha_a = {relief.tip_amount:g} mm" if relief.tip_amount > 0
                else "profile modification")
        raise ValueError(f"{label}: the {what} makes the "
                         "tooth tip pointed: make it smaller or the tip round smaller.")
    return shape


def _allowance_raise(params: GearPairParameters, gear_type: str, teeth: int, method: str) -> float:
    """Rise of the roughing hob's tip line for the machining allowance (ISO 21771-1, 9.3).

    A factor of ``params.module``: ``q / sin(alpha_n)`` radially, the allowance
    taken as an increase of the profile shift.  0 unless a protuberance hob with
    ``q > 0`` cuts this (external) gear's rack fillet.
    """

    pr, _, q = params.protuberance(gear_type)
    if pr <= 0 or q <= 0 or teeth < 0 or method != 'rack_trochoid':
        return 0.0
    _, alpha_n, _ = helical.normal_values(params)
    return float(q / np.sin(alpha_n) / params.module)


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
        notes.append(InfoNote(f"{label}: protuberance pr = machining allowance q, so no undercut is left "
                              "after finishing; the plain hob fillet is drawn, cut at the roughing "
                              "position (ISO 21771-1, 9.3)."))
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


# While :func:`reuse_mating_fillets` is active: the mating-optimised fillets found,
# by the inputs they depend on.  Their search does not depend on the numbers of
# points drawn, so a tooth drawn again with other counts reuses them.
_MATING_CACHE: ContextVar[Optional[Dict[tuple, object]]] = ContextVar("mating_fillets", default=None)


@contextmanager
def reuse_mating_fillets() -> Iterator[None]:
    """Find each mating-optimised fillet once while the same pair is drawn with
    several point counts (see :mod:`.segmentation`)."""
    token = _MATING_CACHE.set({})
    try:
        yield
    finally:
        _MATING_CACHE.reset(token)


def _cached(kind: str, params: GearPairParameters, gear_type: str, args: tuple, find):
    cache = _MATING_CACHE.get()
    if cache is None:
        return find()
    # Everything but the point counts of the flank and the fillet (the ring's
    # outline for the pinion's fillet is drawn with max(edge, 100) points).
    key = (kind, gear_type, repr(args), params.segmentation.edge) + tuple(
        repr(getattr(params, f.name)) for f in fields(params) if f.name != "segmentation")
    if key not in cache:
        cache[key] = find()
    return cache[key]


def _mating_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                   root_radius: float) -> mating_fillet_generator.MatingFilletResult:
    """Largest root fillet of the external gear ``gear_type`` that clears the other gear (issue #21)."""
    if params.mate_rack is not None or _modified_teeth(params):
        return _fitted_to_modified(params, gear_type)
    return _cached("pinion", params, gear_type, (tooth, root_radius),
                   lambda: _find_mating_fillet(params, gear_type, tooth, root_radius))


def _find_mating_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                        root_radius: float) -> mating_fillet_generator.MatingFilletResult:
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
    tool = 0.0 if params.transverse else params.mating_tool_radius
    return mating_fillet_generator.optimise_fillet(work, mate, centre_distance, allowance,
                                                   tool_radius=tool)


def _ring_tooth(params: GearPairParameters, gear_type: str,
                reach: float) -> internal_mating_generator.RingTooth:
    """The ring ``gear_type`` as a mating tooth, from its drawn outline (complement frame)."""
    from .geometry_generator import generate_tooth_profile  # drawing needs the set-up
    from .models import SegmentationSettings

    # The ring tip does not depend on the ring's own fillet method.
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
    if _modified_teeth(params):
        return _fitted_to_modified(params, gear_type)
    return _cached("ring", params, gear_type, (tooth, ring_tip_form_radius),
                   lambda: _find_ring_mating_fillet(params, gear_type, tooth, ring_tip_form_radius))


def _find_ring_mating_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                             ring_tip_form_radius: float) -> mating_fillet_generator.MatingFilletResult:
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


# --- Mating-optimised fillets of teeth with modifications (core.mating_fit) ---

def _modified_teeth(params: GearPairParameters) -> bool:
    """Whether either gear has a profile modification or a tip chamfer, so that the
    mating-optimised fillet is fitted to the teeth as drawn."""

    return any(_relief_inputs(params, g) is not None or params.tip_chamfer(g)[0] > 0
               for g in ('driver', 'driven'))


def relief_from(tooth: ResolvedTooth, base_radius: float, root_roll: float,
                tip_roll: float) -> Optional[profile_relief_generator.ProfileRelief]:
    """The modifications of a flank between two form rolls (``tan alpha``) for the search of a
    fillet: the same as :func:`_profile_relief`, but a relief that does not start on the flank
    counts as none (the tooth that is drawn in the end is checked)."""

    if tooth.relief is None:
        return None
    tip, d_ca, root, d_cf, slope, crowning, d_crown = tooth.relief
    rb = base_radius
    ends = sorted((root_roll, tip_roll))

    def on_flank(diameter):
        roll = np.sqrt(max((0.5 * diameter / rb) ** 2 - 1.0, 0.0))
        return ends[0] + 1e-9 < roll < ends[1] - 1e-9

    given = (tip if on_flank(d_ca) else 0.0, d_ca, root if on_flank(d_cf) else 0.0, d_cf, slope, crowning,
             d_crown if on_flank(d_crown) else 0.0)
    return _profile_relief(replace(tooth, relief=given), rb, *ends, "", [])


def _fit_gear(params: GearPairParameters, gear_type: str) -> mating_fit_generator.FitGear:
    """A gear of the pair for :mod:`.mating_fit`, with the tip that is drawn."""

    tooth = resolve_tooth(params, gear_type)
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    m, z, internal = params.module, tooth.teeth, tooth.internal
    rb = float(0.5 * m * z * np.cos(tooth.base_angle))
    inner, outer = m * (z / 2 - tooth.dedendum + tooth.shift), m * (z / 2 + tooth.shift + tooth.addendum)
    tip_radius, root_radius = (inner, outer) if internal else (outer, inner)
    curve = None
    if not internal:
        tip_roll = tooth.involute_theta_end
    elif tooth.ring_tip is not None:
        tip_roll = tooth.ring_tip[0]
    else:
        # A tip circle inside the base circle: the tip curve as drawn without modifications.
        curve, tip_roll = _plain_ring_tip(params, gear_type, rb)
    centre_line = 0.0 if internal else tooth.mid_angle

    def relief_at(root_roll):
        return relief_from(tooth, rb, root_roll, tip_roll)

    def tip_points(root_roll):
        relief = relief_at(root_roll)
        shape = None if relief is None else modified_tip(tooth, m, relief, label)
        if curve is not None:
            turn = 0.0 if relief is None else float(relief.turn(relief.tip_end))
            c, s = np.cos(turn), np.sin(turn)
            points = curve @ np.array([[c, s], [-s, c]])
            return points, tip_roll
        if shape is None:
            radius = m * (tooth.hob_edge if internal else tooth.tooth_edge)
            edge = tooth.ring_tip[1] if internal else tooth.edge_angle
            reach = tip_radius + (radius if internal else -radius)
            shape = TipShape(tip_roll, edge, (reach * np.cos(edge), reach * np.sin(edge)) if radius > 0 else None,
                             radius, tooth.chamfer)
        parts = []
        if relief is None:
            t = shape.flank_roll
            angle = tooth.involute_start_angle + t - np.arctan(t)
            foot = rb * np.hypot(1.0, t) * np.array([np.cos(angle), np.sin(angle)])
        else:
            foot = relief.point(rb * shape.flank_roll)
        if shape.chamfer is not None:
            chamfer = np.array(shape.chamfer.points(200))
            parts.append(chamfer[::-1] if internal else chamfer)
            foot = parts[-1][-1]
        if shape.round_centre is not None:
            centre = np.asarray(shape.round_centre)
            edge_point = centre + shape.round_radius * np.array([np.cos(shape.edge_angle), np.sin(shape.edge_angle)]
                                                                ) * (-1.0 if internal else 1.0)
            first = np.arctan2(*(foot - centre)[::-1])
            last = np.arctan2(*(edge_point - centre)[::-1])
            t = first + np.linspace(0.0, 1.0, 300) * ((last - first + np.pi) % (2 * np.pi) - np.pi)
            parts.append(centre + shape.round_radius * np.column_stack([np.cos(t), np.sin(t)]))
        t = np.linspace(shape.edge_angle, centre_line, 100)
        parts.append(tip_radius * np.column_stack([np.cos(t), np.sin(t)]))
        return np.vstack(parts), shape.flank_roll

    return mating_fit_generator.FitGear(
        teeth=z, internal=internal, base_radius=rb, start_angle=float(tooth.involute_start_angle),
        root_radius=float(root_radius), tip_radius=float(tip_radius), tip_roll=float(tip_roll),
        relief_at=relief_at, tip_points=tip_points)


def _with_method(params: GearPairParameters, gear_type: str, method: str) -> GearPairParameters:
    """``params`` with the fillet method of one gear replaced."""

    if gear_type == 'driver':
        return replace(params, root_fillet_method=method, driven_fillet_method=params.fillet_method_for('driven'))
    return replace(params, driven_fillet_method=method)


def _plain_ring_tip(params: GearPairParameters, gear_type: str, base_radius: float) -> Tuple[np.ndarray, float]:
    """Points of the tip of a ring without modifications, from the flank to the middle of the tip
    circle, and the roll where its flank ends (complement frame)."""
    from .geometry_generator import generate_tooth_profile  # drawing needs the set-up
    from .models import SegmentationSettings

    names = ("tip_relief", "root_relief", "profile_slope", "profile_crowning")
    plain = replace(_with_method(params, gear_type, 'rack_trochoid'), **{
        ('driven_' if gear_type == 'driven' else '') + name: 0.0 for name in names},
        segmentation=SegmentationSettings(involute=50, edge=params.segmentation.edge, root_round=400))
    profile = generate_tooth_profile(plain, gear_type)[0]
    half = internal_mating_generator.ring_outline_half(profile.elements)
    radius = np.hypot(half[:, 0], half[:, 1])
    tip = half[radius <= profile.involute_radii[0] * (1 + 1e-12)][::-1]
    return tip, float(np.sqrt(max((profile.involute_radii[0] / base_radius) ** 2 - 1.0, 0.0)))


# The fillets fitted to modified teeth, by the inputs they depend on; the newest few pairs.
_MODIFIED_FITS: Dict[tuple, Dict[str, object]] = {}
_MODIFIED_FITS_KEPT = 8


def _fitted_to_modified(params: GearPairParameters, gear_type: str) -> mating_fillet_generator.MatingFilletResult:
    """Mating-optimised fillet of ``gear_type`` against the other gear, both with their
    modifications and chamfers.  Both gears of the pair are solved at once."""

    key = tuple(repr(getattr(params, f.name)) for f in fields(params) if f.name != "segmentation")
    found = _MODIFIED_FITS.get(key)
    if found is None:
        found = _fit_modified_pair(params)
        while len(_MODIFIED_FITS) >= _MODIFIED_FITS_KEPT:
            _MODIFIED_FITS.pop(next(iter(_MODIFIED_FITS)))
        _MODIFIED_FITS[key] = found
    if isinstance(found[gear_type], Exception):
        raise type(found[gear_type])(*found[gear_type].args)
    result = copy(found[gear_type])
    both_external = params.driver.teeth > 0 and params.driven.teeth > 0
    if both_external and not params.transverse and params.mating_tool_radius > 0:
        result.tool_radius = float(params.mating_tool_radius)
        result.tool_too_large = bool(result.radius < result.tool_radius)
    return result


def _fit_modified_pair(params: GearPairParameters) -> Dict[str, object]:
    from .geometry_generator import generate_tooth_profile  # drawing needs the set-up

    if params.mate_rack is not None:    # gear 1 and a rack (core.rack), whose own root is not fitted
        gears = {'driver': _fit_gear(params, 'driver'), 'driven': params.mate_rack}
        try:
            return dict(mating_fit_generator.fit_pair(gears, {'driver': None, 'driven': 0.0}, params.mate_rack.distance,
                                                      params.mating_allowance * params.module))
        except mating_fillet_generator.FilletNotFound as exc:
            return {'driver': exc}
    gears = {g: _fit_gear(params, g) for g in ('driver', 'driven')}
    out: Dict[str, object] = {}
    while True:
        rolls: Dict[str, Optional[float]] = {}
        for g, gear in gears.items():
            rolls[g] = None
            if params.fillet_method_for(g) != 'mating_optimized':
                radii = generate_tooth_profile(params, g, end_mill=False)[0].involute_radii
                rolls[g] = float(np.sqrt(max((radii[1 if gear.internal else 0] / gear.base_radius) ** 2 - 1.0, 0.0)))
        try:
            out.update(mating_fit_generator.fit_pair(gears, rolls, _centre_distance(params),
                                                     params.mating_allowance * params.module))
            return out
        except mating_fillet_generator.FilletNotFound as exc:
            # This gear is drawn with the rack fillet: fit the other one to that.
            out[exc.gear_type] = exc
            params = _with_method(params, exc.gear_type, 'rack_trochoid')
            if 'mating_optimized' not in (params.fillet_method_for('driver'), params.fillet_method_for('driven')):
                return out


def _internal_shaper_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                            ring_tip_radius: Optional[float], samples: Optional[int] = None):
    """Root fillet of an internal gear cut by the pinion-type cutter (complement frame).

    ``ring_tip_radius`` None skips the interference checks; ``samples``
    overrides the number of fillet points.
    """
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
    protuberance_angle = None
    if cutter.protuberance_angle_deg is not None and protuberance > 0:
        # Transverse pressure angle of the secondary involute (ISO 21771-1, B.2).
        protuberance_angle = float(np.arctan(np.tan(np.deg2rad(cutter.protuberance_angle_deg))
                                             / np.cos(helix)))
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
        samples=params.segmentation.root_round if samples is None else samples,
        helix_angle_rad=float(helix),
        protuberance_angle_rad=protuberance_angle,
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
