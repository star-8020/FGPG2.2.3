"""Generate the tooth outline of one gear (spur, helical transverse section, internal).

The set-up of the tooth and its cutters is in :mod:`.tooth_setup`, the root
strength reports in :mod:`.strength_report`; this module draws the outline.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import List, Optional, Tuple, Union

import numpy as np

from . import fillet_curvature, fillet_join, gear_math, helical, machining, machining3d, model3d, outline, transformations
from . import mating_fillet as mating_fillet_generator
from . import shaper_fillet as shaper_fillet_generator
from .models import (Arc, GearPairParameters, InfoNote, ShaperCutterParameters, Spline, StructuredToothProfile)
from .strength_report import _fillet_report, _ring_fillet_report, root_strength_report
from .tooth_setup import (FILLET_NAMES, ResolvedTooth, _helical_cutter, _internal_shaper_fillet,
                          _mating_fillet, _normal_rack, _profile_relief, _ring_mating_fillet, chamfer_note,
                          involute_curve, modified_tip, outer_arc, rack_trochoid_root_curve, resolve_tooth,
                          ring_mating_nominal_root, root_arc)

__all__ = ["FILLET_NAMES", "ResolvedTooth", "generate_tooth_profile", "involute_curve",
           "outer_arc", "rack_trochoid_root_curve", "resolve_tooth", "ring_mating_nominal_root",
           "root_arc", "root_strength_report"]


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


def _rack_instead(params: GearPairParameters, gear_type: str, note: str, end_mill: bool = True):
    """Generate this gear with the rack fillet and add ``note`` to its notes."""
    if gear_type == 'driver':
        rack = replace(params, root_fillet_method='rack_trochoid',
                       driven_fillet_method=params.fillet_method_for('driven'))
    else:
        rack = replace(params, driven_fillet_method='rack_trochoid')
    result = generate_tooth_profile(rack, gear_type, end_mill)
    result[0].notes.insert(0, note)
    return result

def _outline_parts(params, relief, base_radius, theta_start, theta_end, flank_end, start_angle,
                   root_arc_, root_vertices, flank_vertices, chamfer_vertices, edge, ring_root,
                   outer, mating, tangent_fillet, ring_tip=None, ring_chamfer=None,
                   bridge=None, tangent_ring_tip=True) -> List[outline.Part]:
    """The right half of the pitch (space centre to tooth centre) as curves with
    roles and the tangents known exactly, for :func:`outline.pitch_chain`.

    The root fillet and the flank are separate curves; a relieved flank is split
    where a relief starts (the flank has a corner there).  ``ring_tip``: for an
    internal gear ``(arc,)``, its tip round, or ``(None,)`` for a sharp tip;
    ``ring_chamfer``: the points of its tip chamfer, which runs from there to the flank.
    ``tangent_fillet``: the generated fillet (of a ring, its root) is tangent to the flank;
    ``bridge``: the involute between it and the flank of an undercut tooth, if any.
    """

    flank_vertices = list(flank_vertices)
    if mating is None and ring_chamfer is None and bridge is None:
        flank_vertices[0] = root_vertices[-1]  # the same point (to rounding error)
    if relief is not None:
        rho0, rho1 = base_radius * theta_start, base_radius * flank_end
        corners = sorted(r for r, c in ((relief.tip_start, relief.tip_amount),
                                        (relief.root_start, relief.root_amount))
                         if c > 0 and rho0 < r < rho1)
        # The same roll lengths as ProfileRelief.flank(), so the corners are vertices.
        rolls = np.unique(np.concatenate([
            np.linspace(rho0, rho1, max(int(params.segmentation.involute), 2)), corners]))
        cuts = [int(np.searchsorted(rolls, r)) for r in corners]
        bounds = [rho0] + corners + [rho1]
        flanks = []
        for k, (lo, hi) in enumerate(pairwise(bounds)):
            first = 0 if k == 0 else cuts[k - 1]
            last = len(flank_vertices) - 1 if k == len(cuts) else cuts[k]
            eps = 1e-9 * (hi - lo)  # one-sided at a corner
            flanks.append(outline.Part(
                'flank', Spline(vertices=flank_vertices[first:last + 1]),
                outline.relieved_tangent(relief, lo + (eps if k else 0.0)),
                outline.relieved_tangent(relief, hi - (eps if k < len(cuts) else 0.0))))
    else:
        flanks = [outline.Part('flank', Spline(vertices=flank_vertices),
                               outline.involute_tangent(theta_start, start_angle),
                               outline.involute_tangent(theta_end, start_angle))]
    if mating is not None:
        start, end = mating.arc_angles()
        fillet = Arc(center=mating.centre, radius=mating.radius, start_angle=start, end_angle=end)
    elif ring_tip is not None:
        fillet = ring_tip[0]
    else:
        fillet = Spline(vertices=list(root_vertices))
    parts = [outline.Part('bottom_land', root_arc_),
             outline.Part('root_fillet', fillet, smooth_start=True)]
    if ring_chamfer is not None:
        parts.append(outline.Part('tip_chamfer', Spline(vertices=list(ring_chamfer)),
                                  smooth_start=fillet is not None))
        fillet = None  # the flank meets the chamfer at a corner
    if bridge is not None:
        # Tangent to the flank; the fillet crosses it.
        points, normals = bridge.tool_flank(max(len(root_vertices), 4), drawn=True)
        points[-1] = flank_vertices[0]
        start, end = ((float(n[1]), float(-n[0])) for n in normals[[0, -1]])
        parts[-1].end_tangent = bridge.end_tangent()
        parts.append(outline.Part('root_fillet', Spline(vertices=[tuple(map(float, p)) for p in points]),
                                  start, end))
    if relief is not None and relief.direction < 0:  # of a ring the drawn root is the tip
        tangent = tangent_ring_tip and abs(float(relief.slope(base_radius * theta_start))) < fillet_join.NO_SLOPE
    else:
        tangent = tangent_fillet or bridge is not None
    flanks[0].smooth_start = tangent and fillet is not None
    parts += flanks
    if chamfer_vertices is not None:
        parts.append(outline.Part('tip_chamfer', Spline(vertices=list(chamfer_vertices))))
    if ring_root is not None:
        # Shaper-cut ring root (drawn where the complement has its tip round).
        tip = outline.Part('tip_round', Spline(vertices=list(ring_root)), smooth_start=tangent_fillet)
    else:
        tip = outline.Part('tip_round', edge, smooth_start=edge is not None)
    parts.append(tip)
    parts.append(outline.Part('top_land', outer, smooth_start=tip.curve is not None))
    return parts


# Angle (deg) between a generated root fillet and the modified flank from which a note gives it.
ROOT_CORNER_NOTE = 1.0
# A bottom land shorter than this (mm, half of it) that a full round root gets from a profile
# modification is not drawn: the two fillets meet on the centre line as before (within 1e-6 mm).
LEAST_LAND = 1e-3


def _joined_root(params: GearPairParameters, tooth: ResolvedTooth, root: "_RootFillet", label: str,
                 notes: List[str]):
    """The modification of the flank, with the generated fillet in ``root`` moved to meet it.

    The fillet is the one that a tool with the modification on its own flank cuts
    (:mod:`.fillet_join`): tangent to the flank, or where the tooth is undercut crossing it as
    without the modification.  It and the modification, which reaches its amount at ``d_Ff``,
    are found together, so ``d_Ff`` moves a little.
    """

    rb = root.base_radius
    ring = tooth.internal
    plain = _profile_relief(tooth, rb, root.theta_start, root.theta_end, label, [])
    generated = root.mating is None and root.ring_mating is None and (not ring or root.ring_fillet is not None)
    if not generated or not fillet_join.sloped(plain):
        return _profile_relief(tooth, rb, root.theta_start, root.theta_end, label, notes)

    def law(rho):
        ends = (root.theta_start, rho / rb) if ring else (rho / rb, root.theta_end)
        try:
            return _profile_relief(tooth, rb, *ends, label, []) if ends[0] < ends[1] else None
        except ValueError:  # a start diameter is not on this flank
            return None

    rho = rb * (root.theta_end if ring else root.theta_start)
    joint = None
    if root.envelope is not None:
        joint = fillet_join.join_fillet(root.envelope, law, rho, plain, float(tooth.mid_angle) if ring else 0.0)
    if joint is None:
        relief = _profile_relief(tooth, rb, root.theta_start, root.theta_end, label, notes)
        fillet = root.vertices if not ring else np.asarray(root.ring_fillet.points)
        # The fillet is turned with the end of the flank, which changes no angle there.
        lean = np.arctan2(*(np.array(outline.points_tangents(fillet)[1]) @ _frame(fillet[-1])[:, ::-1]))
        lean = lean if abs(lean) < 0.5 * np.pi else lean - np.copysign(np.pi, lean)
        corner = abs(np.rad2deg(fillet_join.flank_lean(relief, rho) - lean))
        own = abs(np.rad2deg(np.arctan(rho / rb) - lean))
        if corner >= ROOT_CORNER_NOTE:
            why = ("no fillet of the tool is tangent to the modified flank" if root.envelope is not None
                   and not root.envelope.undercut else
                   f"the tool undercuts the root, so the fillet crosses the flank (at {own:.2f} deg without "
                   "the profile modification)")
            notes.append(InfoNote(f"{label}: {why}: it meets the modified flank at a corner of {corner:.2f} deg."))
        return relief

    root.joint = joint
    d_plain, d_ff = 2 * float(np.hypot(rb, rho)), 2 * float(np.hypot(rb, joint.rho))
    if joint.short_of is not None:
        relief = _profile_relief(tooth, rb, root.theta_start, root.theta_end, label, notes)
    else:
        relief = joint.relief
    if ring:
        root.theta_end = joint.rho / rb
    else:
        root.theta_start = joint.rho / rb
        pieces = [[(float(x), float(y)) for x, y in piece]
                  for piece in fillet_join.drawn_pieces(joint, len(root.vertices))]
        root.vertices, root.bridge_vertices = pieces[0], pieces[1] if len(pieces) > 1 else None
        root.end_angle = float(root.end_angle + joint.turn) if joint.first == joint.envelope.start else 0.0
        radius = float(np.hypot(*root.vertices[0]))
        if 0 < root.end_angle * radius < LEAST_LAND:
            root.vertices[0], root.end_angle = (radius, 0.0), 0.0
    if joint.short_of is None:
        relief = _profile_relief(tooth, rb, root.theta_start, root.theta_end, label, notes)
        joint.relief = relief
    if root.curvature is not None:
        root.curvature = fillet_curvature.smallest_radius(joint.fillet(fillet_curvature.DENSE_SAMPLES))
    text = (f"{label}: the root fillet is the one cut by a tool with the profile modification on its flank; it meets "
            f"the modified flank at d_Ff = {d_ff:.4f} mm ({d_plain:.4f} mm without the modification)")
    crossed = "the flank there"
    if joint.bridge is not None and joint.bridge.length >= fillet_join.LEAST_BRIDGE:
        text += (f". Close to the base circle no tool can cut this modification, so below d_Ff the tooth has the "
                 f"{1000 * joint.bridge.length:.3g} µm of involute that a straight tool flank cuts")
        crossed = "that piece"
    if joint.corner:
        text += f". The tooth is undercut, so the fillet crosses {crossed} at {np.rad2deg(joint.corner):.2f} deg"
    if joint.short_of is not None:
        reached, full = joint.short_of
        text += (f". The modification is so steep that the fillet cuts its end off: {reached:.4f} mm of its "
                 f"{full:.4f} mm are reached at d_Ff")
    notes.append(InfoNote(text + "."))
    return relief


def _frame(point) -> np.ndarray:
    """Unit vectors outwards and square to that at ``point``, as columns."""

    x, y = np.asarray(point, dtype=float) / np.hypot(*point)
    return np.array([[x, -y], [y, x]])


def _corner_note(label: str, mating) -> List[str]:
    """Where a mating-optimised fillet could not be made tangent to the modified flank."""

    if not mating.corner_angle:
        return []
    return [InfoNote(f"{label}: no fillet arc tangent to the modified flank clears the mating tip, so the arc "
                     f"is tangent to the involute at d_Ff and meets the modified flank at a corner of "
                     f"{np.rad2deg(mating.corner_angle):.2f} deg.")]


@dataclass
class _RootFillet:
    """The root fillet of one tooth side and the involute range it leaves."""
    vertices: List[Tuple[float, float]]
    end_angle: float              # where the fillet meets the root circle
    theta_start: float            # involute roll angles of the drawn flank
    theta_end: float
    undercut_status: str
    base_radius: float
    mating: object = None         # pinion's mating-optimised arc
    ring_fillet: object = None    # shaper-cut ring root
    ring_mating: object = None    # mating-optimised ring root
    # Smallest radius of curvature of the generated trochoid and the diameter
    # there (ISO 21771-1, 10.4 and 11.4.5), or None (see fillet_curvature).
    curvature: Optional[Tuple[float, float]] = None
    # Teeth and outside diameter of the shaper cutter used, or None.
    shaper_cutter: Optional[Tuple[int, float]] = None
    # Internal gear: the tip round as an arc (``vertices`` are points on it).
    tip_arc: Optional[Arc] = None
    # The whole curve that the tool's tip round cuts; None for a protuberance and the other fillets.
    envelope: Optional[fillet_join.RoundEnvelope] = None
    # How that curve meets a flank modified at its root form diameter; None without such a modification.
    joint: Optional[fillet_join.FilletJoint] = None
    # Points of the involute between the fillet of an undercut tooth and the flank, if any.
    bridge_vertices: Optional[List[Tuple[float, float]]] = None

    def turn(self, angle: float) -> None:
        """Turn the curve about the gear axis by ``angle`` (rad)."""

        self.vertices = _turned(self.vertices, angle)
        self.end_angle = float(self.end_angle + angle)

    def set_ring_tip(self, edge_angle: float, centre, radius: float, relief, flank_start: float,
                     chamfer, samples: int) -> None:
        """The ring's tip next to its modified flank (see :func:`.tooth_setup.modified_tip`)."""

        self.end_angle = float(edge_angle)
        if centre is None:
            self.tip_arc = None
            self.vertices = [tuple(float(v) for v in relief.point(self.base_radius * flank_start))]
            return
        foot = (relief.point(self.base_radius * flank_start) if chamfer is None
                else np.array(chamfer.points(2)[0]))
        self.tip_arc, self.vertices = _ring_tip_round(centre, radius, foot, samples)


@dataclass
class _FlankAndTip:
    """The flank, chamfer, tip round, tip and root arcs of one tooth side."""
    relief: object
    flank_end: float
    flank_vertices: List[Tuple[float, float]]
    chamfer_vertices: Optional[List[Tuple[float, float]]]
    edge: Optional[Union[Arc, Spline]]
    ring_root: Optional[List[Tuple[float, float]]]
    outer: Optional[Arc]
    root_arc: Optional[Arc]
    tip_radius: float
    pinion_mating: bool
    flank_start: float                # roll angle where the flank is drawn from
    smooth: bool = True               # the generated fillet (of a ring, its root) is tangent to the flank
    bridge: object = None             # the involute between the fillet of an undercut tooth and the flank


def _turned(points, angle: float) -> List[Tuple[float, float]]:
    cos_t, sin_t = np.cos(angle), np.sin(angle)
    return [(float(cos_t * x - sin_t * y), float(sin_t * x + cos_t * y)) for x, y in points]


def _ring_tip_round(centre, radius: float, foot, samples: int) -> Tuple[Arc, List[Tuple[float, float]]]:
    """The tip round of a ring tooth (complement frame) about ``centre``, from the tip circle
    to ``foot`` on the flank or the chamfer: the arc, and points on it in that direction."""

    polar = float(np.arctan2(centre[1], centre[0]))
    end = polar + np.pi
    start = float(np.arctan2(foot[1] - centre[1], foot[0] - centre[0]))
    start += 2 * np.pi * np.floor((end - start) / (2 * np.pi))
    arc = Arc(center=(float(centre[0]), float(centre[1])), radius=float(radius), start_angle=float(start),
              end_angle=float(end))
    angles = np.linspace(end, start, max(samples, 2))
    points = [(float(centre[0] + radius * np.cos(t)), float(centre[1] + radius * np.sin(t))) for t in angles]
    points[-1] = (float(foot[0]), float(foot[1]))
    return arc, points


class _UseRackFillet(Exception):
    """This gear's fillet method is not possible: draw it with the rack fillet."""


def _build_root_fillet(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                       root_radius: float, notes: List[str]) -> _RootFillet:
    """Root fillet of one side (shaper, mating-optimised, helical elliptical rack,
    protuberance hob or plain rack), the ring roots of an internal gear, and the
    involute range that is left.  Raises :class:`_UseRackFillet` when the chosen
    method is not possible."""

    gear_spec = params.driver if gear_type == 'driver' else params.driven
    method = tooth.method
    teeth_calc, shift_calc, backlash_calc = tooth.teeth, tooth.shift, tooth.backlash
    dedendum_calc, hob_edge_calc = tooth.dedendum, tooth.hob_edge
    base_angle, involute_start_angle = tooth.base_angle, tooth.involute_start_angle
    involute_theta_start, involute_theta_end = tooth.involute_theta_start, tooth.involute_theta_end
    mating = None
    tip_arc = None  # the ring's tip round
    dense = None  # the generated fillet with n points, for its radius of curvature
    curvature = None  # (rho_min, d) where it is found otherwise
    cutter_used = None  # (z_0, d_a0) of the shaper cutter
    envelope = None  # the whole curve of the tool's tip round

    # An internal gear is drawn through its complement: the ring's root fillet is
    # where the complement has its tip round.  With the shaper-cutter method that
    # part is generated by the cutter inside the ring; the ring's tip (the
    # complement's root) is the arc of tooth.ring_tip with every method.
    ring_fillet = None
    if method == 'shaper_trochoid' and gear_spec.teeth < 0:
        try:
            ring_fillet = _internal_shaper_fillet(params, gear_type, tooth, root_radius)
        except ValueError as exc:
            raise _UseRackFillet(f"Internal gear: the shaper-cutter fillet is not possible "
                                 f"({exc}). The rack fillet is used.") from None
        notes.extend(ring_fillet.warnings)
        ring_cutter = params.shaper_cutter or ShaperCutterParameters()
        ring_tip = (params.rack_factors(gear_type)[2] if ring_cutter.tip_radius_factor is None
                    else ring_cutter.tip_radius_factor)
        secondary = (ring_cutter.protuberance_angle_deg is not None
                     and ring_cutter.protuberance_factor > 0)
        cutter_used = (ring_cutter.teeth, 2 * ring_fillet.cutter_outside_radius)
        envelope = ring_fillet.envelope
        if ring_tip > 0 and not secondary:
            # The same generation with many points, for its radius of curvature.
            ring_dense = _internal_shaper_fillet(params, gear_type, tooth, None,
                                                 samples=fillet_curvature.DENSE_SAMPLES)
            curvature = fillet_curvature.smallest_radius(ring_dense.points)

    if method == 'shaper_trochoid' and ring_fillet is None:
        cutter = params.shaper_cutter or ShaperCutterParameters()
        tip_factor = hob_edge_calc if cutter.tip_radius_factor is None else cutter.tip_radius_factor
        tip, protuberance, cutter_shift, helix = (tip_factor * params.module,
                                                  cutter.protuberance_factor * params.module,
                                                  cutter.profile_shift, 0.0)
        if params.transverse:
            tip, protuberance, cutter_shift, helix = _helical_cutter(params, tooth, cutter, tip)
        protuberance_angle = None
        if cutter.protuberance_angle_deg is not None and protuberance > 0:
            # Transverse pressure angle of the secondary involute (ISO 21771-1, B.2).
            protuberance_angle = float(np.arctan(np.tan(np.deg2rad(cutter.protuberance_angle_deg))
                                                 / np.cos(helix)))
        shaper_args = dict(
            module=params.module,
            teeth=teeth_calc,
            pressure_angle_rad=base_angle,
            flank_base_angle=involute_start_angle,
            root_radius=root_radius,
            cutter_teeth=cutter.teeth,
            tip_radius=tip,
            protuberance=protuberance,
            cutter_profile_shift=cutter_shift,
            helix_angle_rad=float(helix),
            protuberance_angle_rad=protuberance_angle,
        )
        fillet = shaper_fillet_generator.generate_shaper_fillet(
            samples=params.segmentation.root_round,
            dense_samples=fillet_curvature.DENSE_SAMPLES if tip > 0 else 0, **shaper_args)
        cutter_used = (cutter.teeth, 2 * fillet.cutter_outside_radius)
        envelope = fillet.envelope
        if fillet.dense_points is not None:
            def dense(_n, points=fillet.dense_points):
                return points
        root1_vertices = [(float(x), float(y)) for x, y in fillet.points]
        root_end_angle = fillet.root_angle
        base_radius = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        involute_theta_start = float(np.sqrt(max((fillet.soi_radius / base_radius) ** 2 - 1.0, 0.0)))
        undercut_status = "OK" if fillet.tangent_to_involute else "Corrected"
    elif method == 'mating_optimized' and gear_spec.teeth > 0:
        try:
            mating = _mating_fillet(params, gear_type, tooth, root_radius)
        except mating_fillet_generator.FilletNotFound as exc:
            raise _UseRackFillet(
                f"Mating-optimised fillet not possible: {exc}. The rack fillet is used.") from None
        root1_vertices = [(float(x), float(y)) for x, y in mating.points(params.segmentation.root_round)]
        root_end_angle = 0.0 if mating.full_root_radius else float(
            np.arctan2(mating.root_point[1], mating.root_point[0]))
        involute_theta_start = mating.form_roll
        undercut_status = "OK"
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        notes.extend(_corner_note(label, mating))
        if mating.tool_too_large:
            notes.append(
                f"{label}: the end mill r_T = {mating.tool_radius:.4f} mm is larger than the "
                f"fillet rho_f = {mating.radius:.4f} mm and cannot cut it; a larger fillet would "
                "meet the mating tip, so use an end mill of at most rho_f (issue #41).")
        elif mating.tool_radius > 0:
            notes.append(InfoNote(f"{label}: the fillet (rho_f = {mating.radius:.4f} mm) fits the end mill "
                                  f"r_T = {mating.tool_radius:.4f} mm (issue #41)."))
    elif tooth.ring_tip is not None:
        # The ring's tip: an arc tangent to the tip circle and the involute, or the
        # involute up to the tip circle (ISO 21771-1, A.3.1).
        involute_theta_start, root_end_angle = tooth.ring_tip
        undercut_status = "OK"
        tip_arc = None if tooth.chamfer is not None else _ring_tip_arc(params.module, tooth, root_radius)
        if tooth.chamfer is not None and tooth.chamfer.round_centre is not None:
            tip_arc, root1_vertices = _ring_tip_round(
                tooth.chamfer.round_centre, params.module * tooth.hob_edge, tooth.chamfer.points(2)[0],
                params.segmentation.root_round)
        elif tip_arc is None:
            root1_vertices = involute_curve(params.module, teeth_calc, 1, involute_theta_start,
                                            involute_theta_start, base_angle, involute_start_angle)
        else:
            # From the tip circle to the involute: against the arc's direction.
            angles = np.linspace(tip_arc.end_angle, tip_arc.start_angle, max(params.segmentation.root_round, 2))
            root1_vertices = [(float(tip_arc.center[0] + tip_arc.radius * np.cos(t)),
                               float(tip_arc.center[1] + tip_arc.radius * np.sin(t))) for t in angles]
    elif params.transverse:  # helical: the rack's tip round is an ellipse in this plane
        b_n, d_n, c_n = _normal_rack(params, backlash_calc, dedendum_calc, hob_edge_calc)
        x_n = shift_calc / np.cos(np.deg2rad(params.helix_angle_deg))

        def helical_fillet(n):
            return helical.rack_fillet(params, teeth_calc, x_n, b_n, d_n, c_n, involute_start_angle,
                                       n, tooth.protuberance, tooth.protuberance_angle)

        involute_theta_start, root1_vertices, root_end_angle, undercut = helical_fillet(
            params.segmentation.root_round)
        undercut_status = "Corrected" if undercut else "OK"
        if tooth.protuberance == 0 and gear_spec.teeth > 0 and tooth.relief is not None:
            envelope = helical.rack_envelope(params, teeth_calc, x_n, b_n, d_n, c_n, involute_theta_start)
        if c_n > 0 and tooth.protuberance == 0 and gear_spec.teeth > 0:
            def dense(n):
                return helical_fillet(n)[1]
        elif tooth.protuberance > 0 and gear_spec.teeth > 0:
            curvature = helical.protuberance_fillet_curvature(
                params, teeth_calc, x_n, b_n, d_n, c_n, involute_start_angle,
                tooth.protuberance, tooth.protuberance_angle, theta_start=involute_theta_start)
    elif tooth.protuberance > 0:  # spur gear cut by a protuberance hob
        involute_theta_start, root1_vertices, root_end_angle, undercut = helical.rack_fillet(
            replace(params, transverse=True), teeth_calc, shift_calc, backlash_calc,
            dedendum_calc, hob_edge_calc, involute_start_angle, params.segmentation.root_round,
            tooth.protuberance, tooth.protuberance_angle)
        undercut_status = "Corrected" if undercut else "OK"
        if gear_spec.teeth > 0:
            curvature = helical.protuberance_fillet_curvature(
                replace(params, transverse=True), teeth_calc, shift_calc, backlash_calc,
                dedendum_calc, hob_edge_calc, involute_start_angle, tooth.protuberance,
                tooth.protuberance_angle, theta_start=involute_theta_start)
    else:  # 'rack_trochoid' (and the tip of a ring inside its base circle)
        involute_theta_start, alpha_transition, theta_end, undercut = gear_math.rack_fillet_start(
            params.module, teeth_calc, base_angle, shift_calc, backlash_calc, dedendum_calc,
            hob_edge_calc, involute_start_angle, involute_theta_start,
        )
        undercut_status = "Corrected" if undercut else "OK"

        def rack_curve(n):
            return rack_trochoid_root_curve(params.module, teeth_calc, shift_calc, dedendum_calc,
                                            hob_edge_calc, theta_end, alpha_transition, n)

        root1_vertices = rack_curve(params.segmentation.root_round)
        root_end_angle = alpha_transition
        if hob_edge_calc > 0 and gear_spec.teeth > 0:
            dense = rack_curve
        if gear_spec.teeth > 0 and tooth.relief is not None:
            envelope = helical.rack_envelope(params, teeth_calc, shift_calc, backlash_calc, dedendum_calc,
                                             hob_edge_calc, involute_theta_start)

    base_radius = 0.5 * params.module * teeth_calc * np.cos(base_angle)
    # Mating-optimised ring: its root fillet is where the complement has its tip round.
    ring_mating = None
    if method == 'mating_optimized' and gear_spec.teeth < 0:
        try:
            ring_mating = _ring_mating_fillet(
                params, gear_type, tooth, float(base_radius * np.sqrt(1 + involute_theta_start ** 2)))
        except mating_fillet_generator.FilletNotFound as exc:
            raise _UseRackFillet(
                f"Mating-optimised fillet not possible: {exc}. The rack fillet is used.") from None
        involute_theta_end = ring_mating.form_roll
        notes.extend(_corner_note("Gear 1" if gear_type == 'driver' else "Gear 2", ring_mating))
    if ring_fillet is not None:
        # The ring involute ends where the cutter's tip round leaves it.
        involute_theta_end = float(np.sqrt(max((ring_fillet.soi_radius / base_radius) ** 2 - 1.0, 0.0)))
        if not ring_fillet.tangent_to_involute:
            undercut_status = "Corrected"

    if tooth.protuberance > 0:
        rb_fillet = 0.5 * params.module * teeth_calc * np.cos(base_angle)
        depth = helical.fillet_undercut(root1_vertices, rb_fillet, involute_start_angle)
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        notes.append(InfoNote(
            f"{label}: protuberance hob undercut q_Fs = {depth:.4f} mm, root form diameter d_Ff = "
            f"{2 * rb_fillet * np.hypot(1.0, involute_theta_start):.4f} mm (ISO 21771-1, 8.2.1)."))
    if tooth.chamfer is not None and involute_theta_start >= involute_theta_end:
        raise ValueError("The tip chamfer reaches the start of the involute: make it lower.")
    if involute_theta_start >= involute_theta_end:
        raise ValueError(
            "The root fillet reaches the tooth tip: no involute flank is left. "
            "Check the profile shift, dedendum and tip radius values."
        )
    if dense is not None and ring_fillet is None and ring_mating is None:
        curvature = fillet_curvature.smallest_radius(dense(fillet_curvature.DENSE_SAMPLES))
    return _RootFillet(root1_vertices, root_end_angle, involute_theta_start, involute_theta_end,
                       undercut_status, base_radius, mating, ring_fillet, ring_mating, curvature,
                       cutter_used, tip_arc, envelope)


def _ring_tip_arc(module: float, tooth: ResolvedTooth, root_radius: float) -> Optional[Arc]:
    """The tip round of a ring tooth (complement frame), or ``None`` for a sharp tip."""

    radius = float(module * tooth.hob_edge)
    if not radius > 0:
        return None
    roll, polar = tooth.ring_tip
    centre = (root_radius + radius) * np.array([np.cos(polar), np.sin(polar)])
    # The flank's normal at the tangent point, and the direction to the ring's axis.
    return Arc(center=(float(centre[0]), float(centre[1])), radius=radius,
               start_angle=float(tooth.involute_start_angle + roll + 0.5 * np.pi),
               end_angle=float(polar + np.pi))


def _build_flank_and_tip(params: GearPairParameters, gear_type: str, tooth: ResolvedTooth,
                         root: _RootFillet, notes: List[str]) -> _FlankAndTip:
    """Flank (involute, or modified by relief, slope and crowning), tip chamfer,
    tip round or ring root, and the tip and root arcs of one side.

    A modification with an amount or a slope at ``d_Ff`` moves the fillet in ``root`` to the flank
    (:func:`_joined_root`)."""

    method = tooth.method
    teeth_calc, shift_calc = tooth.teeth, tooth.shift
    addendum_calc, dedendum_calc = tooth.addendum, tooth.dedendum
    base_angle, mid_angle, edge_angle = tooth.base_angle, tooth.mid_angle, tooth.edge_angle
    involute_start_angle = tooth.involute_start_angle
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    relief = None
    if tooth.relief is not None:
        relief = _joined_root(params, tooth, root, label, notes)
    joint = root.joint
    involute_theta_start, involute_theta_end = root.theta_start, root.theta_end
    base_radius = root.base_radius
    ring_fillet, ring_mating = root.ring_fillet, root.ring_mating

    tip_radius = params.module * (teeth_calc / 2 + shift_calc + addendum_calc)
    edge_radius = params.module * tooth.tooth_edge
    flank_end = involute_theta_end
    flank_start = involute_theta_start
    chamfer = tooth.chamfer
    ring_root = None if ring_fillet is None else np.asarray(ring_fillet.points, dtype=float)
    ring_root_angle = None if ring_fillet is None else ring_fillet.root_angle
    smooth = root.undercut_status == "OK" and not fillet_join.sloped(relief)
    if joint is not None:
        smooth = not joint.corner
    if relief is not None:
        root_turn = float(relief.turn(relief.root_end)) if joint is None else joint.turn
        if root_turn > 0 and root.mating is None and joint is None:
            # The fillet moves with the end of the flank.  (A mating-optimised fillet is fitted to
            # the modified flank itself.)
            root.turn(root_turn)
        if tooth.internal and ring_mating is None:
            if ring_root is not None:
                if joint is None:
                    ring_root = np.asarray(_turned(ring_root, root_turn))
                    ring_root_angle += root_turn
                else:
                    (ring_root,) = fillet_join.drawn_pieces(joint, len(ring_root))
                    ring_root_angle = (float(ring_root_angle + joint.turn) if joint.first == joint.envelope.start
                                       else float(mid_angle))
                    radius = float(np.hypot(*ring_root[0]))
                    if 0 < (mid_angle - ring_root_angle) * radius < LEAST_LAND:
                        ring_root[0] = radius * np.array([np.cos(mid_angle), np.sin(mid_angle)])
                        ring_root_angle = float(mid_angle)
            elif edge_radius > 0 and (relief.root_amount > 0 or relief.whole_flank):
                # The ring's root arc is tangent to the modified flank and the root circle.
                low = relief.root_start if relief.root_amount > 0 else 0.5 * (
                    relief.root_end + relief.tip_end)
                try:
                    rho, centre = relief.round_to_circle(low * (1 + 1e-9), tip_radius, edge_radius)
                except ValueError:
                    raise ValueError(f"{label}: the root round (c = {edge_radius:g} mm) does not fit on the "
                                     "modified flank: make it smaller or start the root relief "
                                     "higher.") from None
                flank_end = rho / base_radius
                edge_angle = float(np.arctan2(centre[1], centre[0]))
            else:
                edge_angle = float(edge_angle + root_turn)
        shape = modified_tip(tooth, params.module, relief, label)
        if shape is not None:
            chamfer = shape.chamfer
            if chamfer is not tooth.chamfer:
                notes.append(chamfer_note(label, chamfer))
            if tooth.internal:
                flank_start = shape.flank_roll
                root.set_ring_tip(shape.edge_angle, shape.round_centre, shape.round_radius, relief,
                                  flank_start, chamfer, params.segmentation.root_round)
            else:
                flank_end, edge_angle = shape.flank_roll, shape.edge_angle
        elif tooth.internal and tooth.ring_tip is None:
            # A tip circle inside the base circle: the tip curve goes with the flank's end.
            turn = float(relief.turn(relief.tip_end))
            if root.end_angle + turn < 0:
                raise ValueError(f"{label}: the profile modification makes the tooth tip pointed: "
                                 "make it smaller.")
            root.turn(turn)
        flank1_vertices = relief.flank(base_radius * flank_start,
                                       base_radius * flank_end, params.segmentation.involute)
    else:
        flank1_vertices = involute_curve(
            params.module, teeth_calc, params.segmentation.involute,
            involute_theta_start, involute_theta_end, base_angle, involute_start_angle,
        )
    pinion_mating = method == 'mating_optimized' and ring_mating is None
    if (method == 'shaper_trochoid' or pinion_mating) and not (tooth.internal and chamfer is not None):
        # Make the junction exact (the fillet end lies on the involute to ~1e-12).
        flank1_vertices[0] = (root.bridge_vertices or root.vertices)[-1]

    chamfer1_vertices = None
    if chamfer is not None:
        tooth.chamfer = chamfer
        chamfer1_vertices = chamfer.points(params.segmentation.edge)
        if tooth.internal:  # from the tip round out to the flank
            chamfer1_vertices[-1] = flank1_vertices[0]
            if root.tip_arc is not None:
                chamfer1_vertices[0] = root.vertices[-1]
        else:
            chamfer1_vertices[0] = flank1_vertices[-1]

    # Tip round: a true circular arc tangent to the involute and the tip circle.
    edge1: Optional[Union[Arc, Spline]] = None
    if ring_fillet is not None:
        # Shaper-cut ring root: the fillet runs from the end of the involute to
        # the ring root circle (the complement's tip circle).
        ring_root = [(float(x), float(y)) for x, y in ring_root[::-1]]
        flank1_vertices[-1] = ring_root[0]
        edge_angle = ring_root_angle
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
        tip_side = (chamfer1_vertices if chamfer1_vertices is not None and not tooth.internal
                    else flank1_vertices)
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
    root1_arc = root_arc(params.module, teeth_calc, shift_calc, dedendum_calc, root.end_angle)
    return _FlankAndTip(relief, flank_end, flank1_vertices, chamfer1_vertices, edge1, ring_root,
                        outer1, root1_arc, float(tip_radius), pinion_mating, flank_start, smooth,
                        joint if joint is not None and root.bridge_vertices is not None else None)


def _mirrored(element):
    """``element`` reflected about the x axis, run in the opposite direction."""
    if element is None:
        return None
    if isinstance(element, Spline):
        return Spline(vertices=list(reversed(transformations.reflect_y_vertices(element.vertices))))
    return transformations.reflect_y_arc(element)


def _assemble_tooth_elements(params: GearPairParameters, tooth: ResolvedTooth, root: _RootFillet,
                             side: _FlankAndTip) -> Tuple[list, List[outline.Part]]:
    """Both sides of the tooth as DXF elements (``side2 + side1``) and the right
    half pitch as outline parts; checks that the outline stays within one pitch."""

    mating = root.mating
    root1_vertices, flank1_vertices = root.vertices, side.flank_vertices
    chamfer1_vertices, edge1, ring_root = side.chamfer_vertices, side.edge, side.ring_root
    outer1, root1_arc = side.outer, side.root_arc

    flank_only = list(flank1_vertices)  # before a shaper-cut ring root is joined on
    if ring_root is not None:
        if side.smooth:
            # Involute and shaper-cut root form one smooth curve.
            flank1_vertices = flank1_vertices + ring_root[1:]
        else:
            edge1 = Spline(vertices=ring_root)

    if outer1.end_angle - outer1.start_angle <= 1e-12:
        outer1 = None  # the two tip rounds (or flanks) meet on the centre line
    if root1_arc.end_angle - root1_arc.start_angle <= 1e-12:
        # The two root fillets meet on the space centre line (full round root).
        # A reversed arc would be written to the DXF as an almost full circle.
        root1_arc = None

    outline_parts = _outline_parts(
        params, side.relief, root.base_radius, side.flank_start, root.theta_end, side.flank_end,
        tooth.involute_start_angle, root1_arc, root1_vertices, flank_only,
        None if tooth.internal else chamfer1_vertices, edge1,
        ring_root, outer1, mating if side.pinion_mating else None, side.smooth,
        (root.tip_arc,) if tooth.ring_tip is not None else None,
        chamfer1_vertices if tooth.internal else None, side.bridge, root.undercut_status == "OK")

    if side.pinion_mating:
        # The fillet is a true circular arc (ISO 21771-1, Annex A.2.3 / A.2.4).
        start, end = mating.arc_angles()
        fillet1 = Arc(center=mating.centre, radius=mating.radius, start_angle=start, end_angle=end)
        flank1 = Spline(vertices=flank1_vertices)
        side1 = [root1_arc, fillet1, flank1, edge1, outer1]
        side2 = [_mirrored(outer1), _mirrored(edge1),
                 Spline(vertices=transformations.reflect_y_vertices(flank1_vertices)),
                 _mirrored(fillet1), _mirrored(root1_arc)]
    elif tooth.ring_tip is not None:
        flank1 = Spline(vertices=flank1_vertices)
        side1 = [root1_arc, root.tip_arc, flank1, edge1, outer1]
        side2 = [_mirrored(outer1), _mirrored(edge1), _mirrored(flank1), _mirrored(root.tip_arc),
                 _mirrored(root1_arc)]
    elif side.smooth:
        profile1 = Spline(vertices=root1_vertices + flank1_vertices[1:])
        profile2 = Spline(vertices=list(reversed(
            transformations.reflect_y_vertices(profile1.vertices))))
        side1 = [root1_arc, profile1, edge1, outer1]
        side2 = [_mirrored(outer1), _mirrored(edge1), profile2, _mirrored(root1_arc)]
    else:
        # An undercut root crosses the flank, or the involute that runs into it.
        root1 = Spline(vertices=root1_vertices)
        flank1 = Spline(vertices=flank1_vertices if root.bridge_vertices is None
                        else root.bridge_vertices[:-1] + flank1_vertices)
        side1 = [root1_arc, root1, flank1, edge1, outer1]
        side2 = [_mirrored(outer1), _mirrored(edge1),
                 Spline(vertices=transformations.reflect_y_vertices(flank1.vertices)),
                 Spline(vertices=transformations.reflect_y_vertices(root1_vertices)),
                 _mirrored(root1_arc)]
    if chamfer1_vertices is not None:
        # The chamfer is a second involute between the flank and the tip (round).
        chamfer1 = Spline(vertices=chamfer1_vertices)
        if tooth.internal:  # next to the ring's tip round, the second curve from the space centre
            side1.insert(2, chamfer1)
            side2.insert(len(side2) - 2, _mirrored(chamfer1))
        else:
            side1.insert(len(side1) - 2, chamfer1)
            side2.insert(2, _mirrored(chamfer1))
    if _centre_line_overlap([el for el in side1 if el is not None],
                            tooth.mid_angle) > 0.01 * params.module:
        # A very small gear (few teeth, negative shift): the root fillet loops past
        # the tooth centre line, so the outline would span more than one pitch.
        # (Up to 0.01 m is let through: the smallest pinions' fillets touch there.)
        raise ValueError(
            "The root fillet loops past the tooth centre line, so the outline would overlap the "
            "next tooth: too few teeth for this profile shift. Increase the profile shift or "
            "the number of teeth.")
    return [el for el in side2 + side1 if el is not None], outline_parts


def _screw_rate(params: GearPairParameters, gear_type: str) -> float:
    """Turn of the transverse section per unit height (rad/mm) along +z, 0 for a spur gear.

    The section at ``z`` is the drawn one turned by ``z / p_z2`` (see
    :func:`.model3d.section_turn`); ``params`` are the transverse section's.
    """
    hand = model3d.helix_hand(params, gear_type)
    if hand is None:
        return 0.0
    gear_spec = params.driven if gear_type == 'driven' else params.driver
    radius = 0.5 * params.module * abs(gear_spec.teeth)  # transverse reference radius
    rate = float(np.tan(np.deg2rad(params.helix_angle_deg)) / radius)
    return rate if hand == 'right' else -rate


def _tool_notes(label: str, lines) -> List[str]:
    """The lines on the end mill as notes of the gear; a line keeps its kind (:class:`.models.InfoNote`)."""
    return [type(line)(f"{label}: {line} (issue #41).") for line in lines]


def _machining_centre(params: GearPairParameters, gear_type: str, root: "_RootFillet",
                      side: "_FlankAndTip", elements, profile: StructuredToothProfile,
                      notes: List[str]) -> None:
    """Machining-centre mode (issue #41): the end mill's fit, access and passes.

    An external spur gear against an external mate keeps the transverse
    check of :mod:`.machining` (the set-ups 3+1 and 4 axes with a radial entry
    are the same for it); every other gear, set-up and entry is checked on
    the tooth space as a surface (:mod:`.machining3d`).
    """
    r_t = float(params.mating_tool_radius)
    fillet = root.mating if root.mating is not None else root.ring_mating
    if r_t <= 0 or fillet is None:
        return
    label = "Gear 1" if gear_type == 'driver' else "Gear 2"
    gear_spec = params.driven if gear_type == 'driven' else params.driver
    internal = gear_spec.teeth < 0
    teeth = abs(int(gear_spec.teeth))
    omega = _screw_rate(params, gear_type)
    setup = machining3d.ToolSetup(
        radius=r_t, neck=float(params.mating_tool_neck or 2 * r_t), machine=params.mating_tool_machine,
        entry=params.mating_tool_entry, holder=float(params.mating_tool_holder),
        length=float(params.mating_tool_length),
        # A herringbone gear: one helix (the other is its mirror image).
        face_width=float(params.herringbone_half_width(gear_type) if params.herringbone
                         else params.gear_face_width(gear_type)))
    if params.herringbone and omega != 0:
        notes.append(InfoNote(
            f"{label}: herringbone: the end mill is checked on one helix, b_B = "
            f"{setup.face_width:g} mm; the other helix is its mirror image about the middle "
            "plane, and the middle zone itself is not in the check or the tool path (issue #41)."))
    transverse = root.mating is not None and root.mating.tool_radius > 0  # external spur pair
    if transverse and root.mating.tool_too_large:
        return  # the note is made with the fillet
    scallop = float(params.mating_tool_scallop)
    step = r_t / 40.0
    if scallop > 0:
        step = max(min(step, float(np.sqrt(8.0 * r_t * scallop)) / 20.0), 1e-5)
    tip_radius = float(side.tip_radius)
    pitch = 2 * np.pi * tip_radius / teeth
    copies = int(min(max(1, np.ceil((0.5 * setup.holder + 2 * max(r_t, setup.neck)) / pitch) + 1), teeth // 2))
    space = machining3d.Space.from_elements(elements, teeth, omega, internal, tip_radius, step, copies)
    if space is None:
        return
    helical_text = " of the helical fillet surface" if omega != 0 else ""
    if not transverse:
        largest = float(fillet.radius) if omega == 0 else space.largest_ball(1.5 * float(fillet.radius))
        if r_t > largest * (1 + 1e-9):
            notes.append(
                f"{label}: the end mill r_T = {r_t:.4f} mm is larger than the largest ball that cuts "
                f"the fillet{helical_text} ({largest:.4f} mm; rho_f = {fillet.radius:.4f} mm in the "
                "transverse section) and cannot cut it; a larger fillet would meet the mating tip, "
                "so use an end mill of at most that size (issue #41).")
            return
        largest_text = f", largest ball {largest:.4f} mm{helical_text}" if omega != 0 else ""
        notes.append(InfoNote(f"{label}: the fillet (rho_f = {fillet.radius:.4f} mm{largest_text}) fits the "
                              f"end mill r_T = {r_t:.4f} mm (issue #41)."))
    plain = transverse and setup.machine in ('3+1', '4axis') and setup.entry == 'radial'
    found = machining3d.access(space, setup)
    if plain:
        access = machining.tool_access(elements, r_t, setup.neck, root.mating.root_radius, tip_radius)
        if access is not None:
            profile.tool_access = access
            if setup.machine == '4axis':
                notes.append(InfoNote(
                    f"{label}: simultaneous 4 axes: a spur gear's space is the same along the "
                    "face width, so the end mill reaches it as with 3+1 axes (issue #41)."))
            notes.extend(_tool_notes(label, access.lines()))
        if found is not None:
            notes.extend(_tool_notes(label, [line for line in found.lines()
                                             if line.startswith(("holder", "inside the bore"))]))
    elif found is not None:
        profile.tool_access = found
        notes.extend(_tool_notes(label, found.lines()))
    if scallop <= 0:
        return
    if setup.entry != 'radial':
        path = machining3d.level_path(space, setup, scallop, found)
    elif plain:
        old = machining.tool_path(elements, r_t, scallop, tip_radius)
        path = machining3d.from_transverse_path(old, found) if old is not None else None
    else:
        path = machining3d.tool_path(space, setup, scallop, found)
    if path is not None:
        profile.tool_path = path
        notes.extend(_tool_notes(label, path.lines()))


def generate_tooth_profile(
    params: GearPairParameters, gear_type: str, end_mill: bool = True
) -> Tuple[StructuredToothProfile, float, float, float, str]:
    """Outline of one tooth of ``gear_type`` (``'driver'`` or ``'driven'``).

    ``end_mill=False`` leaves out the machining centre's check of the end mill and its
    passes, for an outline that is drawn only to be measured (:mod:`.segmentation`).

    Returns ``(profile, teeth, pitch_angle, alignment_angle, undercut_status)``.
    """

    tooth = resolve_tooth(params, gear_type)
    gear_spec = params.driver if gear_type == 'driver' else params.driven
    notes = tooth.notes
    root_radius = params.module * (tooth.teeth / 2 - tooth.dedendum + tooth.shift)
    if not root_radius > 0:
        raise ValueError(
            f"The root circle diameter d_f = {2 * root_radius:.4f} mm is not above zero: too few "
            "teeth for this profile shift and dedendum.")
    if tooth.method == 'rack_trochoid' and gear_spec.teeth < 0:
        label = "Gear 1" if gear_type == 'driver' else "Gear 2"
        notes.append(f"{label}: an internal gear is cut by a shaper cutter, not a rack (ISO 21771-1, "
                     "clause 11); the rack root drawn here is an approximation. The shaper-cutter "
                     "fillet (shaper_trochoid) gives the generated root.")

    try:
        root = _build_root_fillet(params, gear_type, tooth, root_radius, notes)
    except _UseRackFillet as exc:
        return _rack_instead(params, gear_type, str(exc), end_mill)
    side = _build_flank_and_tip(params, gear_type, tooth, root, notes)
    elements, outline_parts = _assemble_tooth_elements(params, tooth, root, side)

    base_radius = root.base_radius
    involute_radii = (float(base_radius * np.sqrt(1 + root.theta_start ** 2)),
                      float(base_radius * np.sqrt(1 + root.theta_end ** 2)))
    structured_profile = StructuredToothProfile(elements=elements, notes=notes, tip_radius=side.tip_radius,
                                                involute_radii=involute_radii)
    if tooth.chamfer is not None:
        structured_profile.tip_chamfer_thickness = float(tooth.chamfer.tip_thickness)
    structured_profile.flank_modification = side.relief
    structured_profile.fillet_joint = root.joint
    structured_profile.fillet_curvature = root.curvature
    structured_profile.shaper_cutter = root.shaper_cutter
    if end_mill:
        _machining_centre(params, gear_type, root, side, elements, structured_profile, notes)
    structured_profile.internal = gear_spec.teeth < 0
    if tooth.uncut_addendum is not None:
        structured_profile.uncut_tip_radius = float(
            params.module * (tooth.teeth / 2 + tooth.shift + tooth.uncut_addendum))
    structured_profile.segments = outline.pitch_chain(outline_parts, internal=gear_spec.teeth < 0)
    ring_mating, mating = root.ring_mating, root.mating
    if ring_mating is not None:
        if ring_mating.full_root_radius:
            structured_profile.root_radius = ring_mating.root_radius
        structured_profile.fillet_info, structured_profile.root_strength = _ring_fillet_report(
            params, ring_mating, ring_mating_nominal_root(params, tooth))
    elif side.pinion_mating:
        structured_profile.root_radius = mating.root_radius
        structured_profile.fillet_info, structured_profile.root_strength = _fillet_report(
            params, gear_type, tooth, mating, root_radius, base_radius, side.relief)
    elif tooth.allowance_raise > 0:
        # The roughing hob leaves the root higher than the nominal root circle (9.3).
        structured_profile.root_radius = float(root_radius)

    return (structured_profile, float(tooth.teeth), float(tooth.pitch_angle),
            float(tooth.alignment_angle), root.undercut_status)
