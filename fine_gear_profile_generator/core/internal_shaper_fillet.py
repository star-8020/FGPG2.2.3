# -*- coding: utf-8 -*-
"""Root fillet of an internal (ring) gear cut by a pinion-type shaper cutter.

An internal gear cannot be hobbed; it is shaped by a pinion-type cutter that
meshes *inside* the ring without backlash.  This module is the internal-gear
counterpart of :mod:`fine_gear_profile_generator.core.shaper_fillet` and uses
the same model: the tip round of the cutter (radius ``rho0``) is tangent to the
cutter's outside circle and to its involute flank (offset by the protuberance
``delta0``), its centre traces a trochoid in the ring frame while the two roll,
and the root fillet of the ring is the envelope of the tip round.

Differences from the external case (ISO 21771-1:2024, clause 11 describes the
pinion-type cutter generation of both kinds of gear):

* Internal generating mesh: the centre distance is
  ``C = (rb - rb0) / cos(alpha_w)``, the cutter centre lies on the same side
  of the pitch point as the ring centre, and both turn the same way,
  ``d(theta0)/d(theta) = +N/n0``.
* Zero backlash: the ring *space* on the operating pitch circle equals the
  cutter tooth there, which gives
  ``inv(alpha_w) = (N * eta_b - n0 * psi_b0) / (N - n0)`` with ``eta_b`` the
  half space angle of the ring on its base circle and ``psi_b0`` the half
  tooth angle of the cutter on its base circle.
* The root of a ring lies on the *outer* circle, so the cutter outside radius
  is ``ra0 = r_root - C`` and the fillet is the envelope on the outer side of
  the tip round.

FGPG draws an internal gear through its complement (an external tooth with
``|z|`` teeth whose tooth is the ring's space, see
:func:`gear_math.handle_internal_gear_parameters`).  The result is returned in
that frame: the complement's space centre line on +x, its tooth (the ring's
space) centred at ``pi/N`` and the generated flank is the complement's flank 1,
whose polar angle on the base circle is ``flank_base_angle``.

The generation is also checked for the interferences that limit internal
gear shaping (KHK, *Gear Technical Reference*, internal gears; SDP/SI,
*Elements of Metric Gear Technology*, section 5.2):

* involute interference: the ring tip reaches inside the point where the line
  of action touches the cutter base circle, so the cutter cannot generate the
  ring flank there;
* trochoid (secondary) interference: a cutter tooth cuts the ring tooth tip as
  it enters or leaves the space (checked numerically on the cutter's tip and
  flank, which is what the cutter actually sweeps);
* trimming interference: a purely radial infeed or withdrawal of the cutter
  would trim the ring tooth tips.

Those are reported as warnings; the fillet itself is still valid.  Geometry
that cannot be generated at all raises :class:`ValueError`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.optimize import brentq

from . import shaper_fillet as shaper
from .fillet_join import RoundEnvelope
from .gear_math import involute as _inv, inverse_involute, rotation_matrix as _rot

_J = np.array([[0.0, -1.0], [1.0, 0.0]])  # +90 degree rotation


def _cross(u, v):
    return u[0] * v[1] - u[1] * v[0]


@dataclass
class InternalShaperFilletResult:
    """Root fillet of an internal gear cut by a pinion-type cutter.

    Points are in the complement frame of FGPG (see the module docstring).

    Attributes:
        points: ``(N, 2)`` array ordered from the root circle (outer circle of
            the ring) to the end of the fillet on the involute.
        root_radius: Radius of the ring root circle cut by the cutter.
        root_angle: Polar angle of ``points[0]``.
        soi_radius: Radius of the last fillet point: where the ring involute
            ends at its root (start of involute, SOI, counted from the root).
        tangent_to_involute: ``True`` when the fillet joins the involute
            tangentially, ``False`` when it cuts into it (protuberance or
            undercut).
        center_distance: Generating centre distance ``C`` (positive).
        operating_pressure_angle: Generating pressure angle in radians.
        cutter_outside_radius: Cutter outside radius ``ra0``.
        warnings: Generation interferences found (empty when none).
        envelope: The whole curve that the tip round cuts, for a flank with a profile
            modification; ``None`` with a protuberance.
    """

    points: np.ndarray
    root_radius: float
    root_angle: float
    soi_radius: float
    tangent_to_involute: bool
    center_distance: float
    operating_pressure_angle: float
    cutter_outside_radius: float
    warnings: List[str] = field(default_factory=list)
    envelope: Optional[RoundEnvelope] = None


class _Kinematics:
    """Cutter-frame points seen in the ring frame (local frame, see below)."""

    def __init__(self, center_distance: float, ratio: float):
        self.C = center_distance
        self.ratio = ratio  # d(theta0)/d(theta) = +N/n0

    def point(self, theta, s):
        fixed = np.array([self.C, 0.0]) + _rot(self.ratio * theta) @ s
        return _rot(-theta) @ fixed

    def velocity(self, theta, s):
        theta0 = self.ratio * theta
        fixed = np.array([self.C, 0.0]) + _rot(theta0) @ s
        d_fixed = self.ratio * (_J @ (_rot(theta0) @ s))
        return -_J @ (_rot(-theta) @ fixed) + _rot(-theta) @ d_fixed

    def to_cutter_frame(self, theta, vector):
        return _rot(-self.ratio * theta) @ (_rot(theta) @ vector)


def generate_internal_shaper_fillet(
    module: float,
    teeth: int,
    pressure_angle_rad: float,
    flank_base_angle: float,
    root_radius: float,
    cutter_teeth: int,
    tip_radius: float,
    protuberance: float = 0.0,
    cutter_profile_shift: float = 0.0,
    ring_tip_radius: Optional[float] = None,
    samples: int = 30,
    helix_angle_rad: float = 0.0,
    protuberance_angle_rad: Optional[float] = None,
) -> InternalShaperFilletResult:
    """Generate the root fillet of an internal gear cut by a pinion-type cutter.

    Args:
        module: Module (length unit of the result).
        teeth: Number of ring teeth ``N`` as a positive number (``|z|``).
        pressure_angle_rad: Reference pressure angle shared by ring and cutter.
        flank_base_angle: Polar angle on the base circle of flank 1 of the
            complement tooth (``involute_start_angle`` of
            :func:`gear_math.calculate_gear_parameters` called with the
            complement values).  It contains profile shift and backlash.
        root_radius: Ring root radius (outer circle) to be cut.
        cutter_teeth: Cutter tooth number ``n0`` (``< N``).
        tip_radius: Cutter tip-round radius ``rho0``.
        protuberance: Cutter protuberance ``delta0``.
        cutter_profile_shift: Cutter profile shift coefficient ``x0``.
        ring_tip_radius: Ring tip radius (inner circle).  When given, the
            generation is checked for involute, trochoid and trimming
            interference.
        samples: Number of points of the returned fillet polyline.
        helix_angle_rad: Helix angle of a helical ring and cutter at the
            reference circle (0 for spur).  All other values are then the
            transverse ones and the tip round, of normal radius ``tip_radius``,
            is an ellipse in this plane (``tip_radius`` radially,
            ``tip_radius / cos(beta_s)`` across, ``tan(beta_s) = tan(beta) *
            r_s0 / r_0`` at the radius of its centre), as for
            :func:`shaper_fillet.generate_shaper_fillet`.
        protuberance_angle_rad: Transverse pressure angle of the cutter's
            protuberance flank, a secondary involute (ISO 21771-1, 11.1.3 and
            B.3.2), as for :func:`shaper_fillet.generate_shaper_fillet`;
            ``None`` takes the protuberance as an offset of the main flank.

    Raises:
        ValueError: With a reason, if the cutter cannot generate this ring.
    """

    m, N, n0 = float(module), int(teeth), int(cutter_teeth)
    alpha = float(pressure_angle_rad)
    rho, delta = float(tip_radius), float(protuberance)
    if N <= 0:
        raise ValueError("give the ring tooth number as a positive number")
    if n0 < 5:
        raise ValueError("the cutter must have at least 5 teeth")
    if n0 >= N:
        raise ValueError(f"a {n0}-tooth cutter does not fit inside a {N}-tooth ring; "
                         f"use fewer cutter teeth than ring teeth")
    if rho < 0 or delta < 0:
        raise ValueError("tip radius and protuberance must be non-negative")
    if delta > rho:
        raise ValueError("the protuberance must not exceed the tip radius")

    rb = 0.5 * m * N * np.cos(alpha)
    rb0 = 0.5 * m * n0 * np.cos(alpha)
    psi0 = (np.pi / 2 + 2 * cutter_profile_shift * np.tan(alpha)) / n0 + _inv(alpha)
    eta = np.pi / N - flank_base_angle  # ring half space angle on the base circle

    alpha_w = inverse_involute((N * eta - n0 * psi0) / (N - n0),
                               "the generating pressure angle would be non-positive "
                               "(the ring space is too narrow for the cutter tooth)")
    C = (rb - rb0) / np.cos(alpha_w)
    ra0 = root_radius - C
    rs0 = ra0 - rho
    if rs0 <= rb0:
        raise ValueError(f"the cutter tip-round centre lies inside the cutter base circle "
                         f"(r = {rs0:.4f} <= rb0 = {rb0:.4f}); use more cutter teeth or a "
                         f"smaller tip radius")

    # Local frame: ring space centre line and cutter tooth axis on +x (the
    # cutter tooth points away from the ring centre), generated flank on +y.
    # The ring flank there is at polar angle eta - inv(alpha_r); the cutter
    # flank at psi0 - inv(alpha_r0) (+ delta/rb0 for the protuberance flank).
    gamma = psi0 - _inv(np.arccos(rb0 / rs0)) - (rho - delta) / rb0
    if gamma < 0:
        raise ValueError("the cutter tip round does not fit on the cutter tooth (tooth too "
                         "pointed); reduce the tip radius or the ring dedendum")
    stretch = float(1.0 / np.cos(np.arctan(np.tan(helix_angle_rad) * rs0 / (0.5 * m * n0))))
    elliptical = rho > 0 and helix_angle_rad != 0.0
    if elliptical:
        try:
            gamma = shaper._elliptical_tip_angle(rs0, rho, stretch, rb0, psi0, delta)
        except ValueError:
            raise ValueError("the cutter tip round does not fit on the cutter tooth (tooth too "
                             "pointed); reduce the tip radius or the ring dedendum") from None
    s = rs0 * np.array([np.cos(gamma), np.sin(gamma)])
    od_dir = s / rs0
    # Normal of the protuberance flank at the tip-round centre: along the
    # generating line, which touches the base circle at polar angle phi - beta.
    foot_angle = gamma - np.arccos(rb0 / rs0)
    foot = rb0 * np.array([np.cos(foot_angle), np.sin(foot_angle)])
    flank_dir = (s - foot) / np.linalg.norm(s - foot)

    kin = _Kinematics(C, N / n0)
    theta_deep = -(n0 / N) * gamma  # tip-round centre at its largest radius

    def normal(theta):
        n = _J @ kin.velocity(theta, s)
        n = n / np.linalg.norm(n)
        c = kin.point(theta, s)
        return n if np.dot(n, c) > 0 else -n  # outward: the side of the ring root

    def contact(theta):
        n = normal(theta)
        return kin.point(theta, s) + rho * n, n

    arc_end = np.arctan2(_cross(od_dir, flank_dir), np.dot(od_dir, flank_dir))

    def arc_position(theta):
        w0 = kin.to_cutter_frame(theta, contact(theta)[1])
        return np.arctan2(_cross(od_dir, w0), np.dot(od_dir, w0))

    tip_points = None
    if elliptical:
        contact, arc_position, arc_end = shaper._elliptical_envelope(
            kin, s, rho, stretch, rb0, psi0, delta, mirror=True)
        flip = np.array([-1.0, 1.0])
        tip_points = shaper._ellipse(s * flip, rho, stretch, np.linspace(0.0, arc_end, 8))[0] * flip

    if protuberance_angle_rad is not None and delta > 0 and rho > 0:
        points, soi_radius = _secondary_involute_fillet(
            kin=kin, s=s, gamma=gamma, theta_deep=theta_deep, N=N, m=m, rb=rb, rb0=rb0,
            r0=0.5 * m * n0, rs0=rs0, alpha_w=alpha_w, rho=rho, stretch=stretch,
            elliptical=elliptical, psi0=psi0, eta=eta, alpha_pr=float(protuberance_angle_rad),
            root_radius=float(root_radius), samples=samples)
        found: List[str] = []
        if ring_tip_radius is not None:
            found = _generation_warnings(
                kin, N, n0, alpha_w, rb, rb0, ra0, rho, gamma, s, psi0, eta,
                float(ring_tip_radius), soi_radius, m, tip_points)
        return InternalShaperFilletResult(
            points=points, root_radius=float(root_radius),
            root_angle=float(np.arctan2(points[0, 1], points[0, 0])), soi_radius=soi_radius,
            tangent_to_involute=False, center_distance=float(C),
            operating_pressure_angle=float(alpha_w), cutter_outside_radius=float(ra0),
            warnings=found)

    step = 1e-5
    direction = 1.0 if np.sign(arc_position(theta_deep + step)) == np.sign(arc_end) else -1.0
    delta_t = direction * 0.01 / N
    t_prev, t_cur = theta_deep, theta_deep + delta_t
    for _ in range(100000):
        if abs(arc_position(t_cur)) >= abs(arc_end):
            break
        t_prev, t_cur = t_cur, t_cur + delta_t
    else:  # pragma: no cover - defensive
        raise ValueError("the end of the fillet could not be found")
    if abs(arc_end) < 1e-14:
        theta_end = theta_deep
    else:
        theta_end = brentq(lambda t: abs(arc_position(t)) - abs(arc_end), t_prev, t_cur,
                           xtol=1e-14)

    def gap(theta):
        """Arc length by which a fillet point lies inside the ring tooth (> 0: cuts it)."""
        p = contact(theta)[0]
        r = np.hypot(*p)
        if r <= rb:
            return 1.0
        return (np.arctan2(p[1], p[0]) - (eta - _inv(np.arccos(rb / r)))) * r

    tangent = True
    touch = theta_end
    tol = 1e-7 * m
    probe = np.linspace(theta_deep, theta_end, 400)
    probe_gap = np.array([gap(t) for t in probe])
    cutting = np.where(probe_gap > tol)[0]
    if gap(theta_end) <= tol and cutting.size:
        tangent = False  # undercut that leaves the involute again before the flank
        k = int(cutting[-1])
        theta_end = brentq(gap, probe[k], probe[k + 1], xtol=1e-14)
    elif gap(theta_end) > tol:
        tangent = False  # protuberance: follow the tip round until it meets the involute
        delta_t = direction * 0.002 / N
        t_prev, t_cur = theta_end, theta_end + delta_t
        for _ in range(100000):
            if gap(t_cur) <= 0.0:
                break
            t_prev, t_cur = t_cur, t_cur + delta_t
        else:  # pragma: no cover - defensive
            raise ValueError("the fillet does not meet the involute")
        theta_end = brentq(gap, t_prev, t_cur, xtol=1e-14)

    thetas = np.linspace(theta_deep, theta_end, max(int(samples), 2))
    local = np.array([contact(t)[0] for t in thetas])
    points = _to_complement_frame(local, N)
    soi_radius = float(np.hypot(*points[-1]))

    def drawn(theta):
        """The envelope in the complement's frame, its normal into the complement's tooth."""
        point, outward = contact(theta)
        return _to_complement_frame(point[None], N)[0], -_to_complement_frame(outward[None], N)[0]

    warnings: List[str] = []
    if ring_tip_radius is not None:
        warnings = _generation_warnings(
            kin, N, n0, alpha_w, rb, rb0, ra0, rho, gamma, s, psi0, eta, float(ring_tip_radius),
            soi_radius, m, tip_points)

    return InternalShaperFilletResult(
        points=points,
        root_radius=float(root_radius),
        root_angle=float(np.arctan2(points[0, 1], points[0, 0])),
        soi_radius=soi_radius,
        tangent_to_involute=tangent,
        center_distance=float(C),
        operating_pressure_angle=float(alpha_w),
        cutter_outside_radius=float(ra0),
        warnings=warnings,
        envelope=None if delta > 0 else RoundEnvelope(drawn, theta_deep, touch, theta_end),
    )


def _secondary_involute_fillet(*, kin, s, gamma, theta_deep, N, m, rb, rb0, r0, rs0, alpha_w,
                               rho, stretch, elliptical, psi0, eta, alpha_pr, root_radius,
                               samples):
    """Ring fillet of a pinion-type cutter whose protuberance is a secondary involute.

    The internal counterpart of :func:`shaper_fillet._secondary_involute_fillet`
    (ISO 21771-1, 11.1.3, B.3.2): the cutter flank near the tip is an involute
    of base radius ``r0 cos(alpha_pr)``, tangent to the tip round (placed as
    without the angle) and meeting the main involute at the corner K.  The
    ring space is cut by the round, the secondary involute and the corner; the
    outline is the outermost of their cuts at each radius (local frame: the
    ring flank on +y at polar angle ``eta - inv``, the tooth beyond it), and
    the main flank cuts the ring involute from the radius K generates down to
    the ring tip.  Returns the points (complement frame, from the root circle
    to the involute) and the radius where the involute starts.
    """

    rbp = r0 * np.cos(alpha_pr)
    if not 0 < alpha_pr < np.arccos(rb0 / r0):
        raise ValueError("the cutter's protuberance angle must be above 0 and below the "
                         "pressure angle")
    if rs0 <= rbp:
        raise ValueError("the cutter's tip round lies inside the base circle of its protuberance "
                         "flank; give a larger protuberance angle or more cutter teeth")
    flip = np.array([-1.0, 1.0])

    def flank_point(r, half, base):
        psi = half - _inv(np.arccos(np.clip(base / r, -1.0, 1.0)))
        return np.stack([r * np.cos(psi), r * np.sin(psi)], axis=-1)

    # Secondary involute tangent to the tip round (angle from the tooth axis, +x).
    half_p = gamma + _inv(np.arccos(rbp / rs0)) + rho / rbp
    if elliptical:
        def excess(half):
            return shaper._ellipse_flank_contact(rs0, rho, stretch, rbp, half, 0.0, gamma)[0]

        lo, hi = half_p - 2 * rho * stretch / rbp, half_p + 2 * rho * stretch / rbp
        half_p = float(brentq(excess, lo, hi, xtol=1e-15))
        t_tan = shaper._ellipse_flank_contact(rs0, rho, stretch, rbp, half_p, 0.0, gamma)[1]
        tangent_point = shaper._ellipse(s * flip, rho, stretch, t_tan)[0] * flip
    else:
        foot_angle = gamma - np.arccos(rbp / rs0)
        foot = rbp * np.array([np.cos(foot_angle), np.sin(foot_angle)])
        tangent_point = s + rho * (s - foot) / np.linalg.norm(s - foot)
    r_t = float(np.linalg.norm(tangent_point))
    main_angle = psi0 - _inv(np.arccos(rb0 / r_t))
    if (np.arctan2(tangent_point[1], tangent_point[0]) - main_angle) * r_t <= 1e-9 * m:
        raise ValueError("the cutter's protuberance flank does not stand out of the main flank: "
                         "give a larger protuberance or a smaller protuberance angle")

    # Corner K where the secondary involute meets the main involute (below T).
    def corner_gap(r):
        return (half_p - _inv(np.arccos(rbp / r))) - (psi0 - _inv(np.arccos(rb0 / r)))

    r_low = max(rbp, rb0) * (1 + 1e-12)
    if corner_gap(r_low) >= 0:
        raise ValueError("the cutter's protuberance flank does not meet the main flank above its "
                         "base circle; give a larger protuberance angle")
    r_k = float(brentq(corner_gap, r_low, r_t, xtol=1e-14 * r0))
    corner = flank_point(r_k, psi0, rb0)

    # The round's envelope up to its tangency with the secondary involute.
    if elliptical:
        contact, arc_position, arc_end = shaper._elliptical_envelope(
            kin, s, rho, stretch, rbp, half_p, 0.0, mirror=True)
    else:
        od_dir = s / rs0
        flank_dir = (tangent_point - s) / rho

        def normal(theta):
            n = _J @ kin.velocity(theta, s)
            n = n / np.linalg.norm(n)
            return n if np.dot(n, kin.point(theta, s)) > 0 else -n

        def contact(theta):
            n = normal(theta)
            return kin.point(theta, s) + rho * n, n

        def arc_position(theta):
            w0 = kin.to_cutter_frame(theta, contact(theta)[1])
            return np.arctan2(_cross(od_dir, w0), np.dot(od_dir, w0))

        arc_end = np.arctan2(_cross(od_dir, flank_dir), np.dot(od_dir, flank_dir))
    direction = 1.0 if np.sign(arc_position(theta_deep + 1e-5)) == np.sign(arc_end) else -1.0
    delta_t = direction * 0.01 / N
    t_prev, t_cur = theta_deep, theta_deep + delta_t
    for _ in range(100000):
        if abs(arc_position(t_cur)) >= abs(arc_end):
            break
        t_prev, t_cur = t_cur, t_cur + delta_t
    else:  # pragma: no cover - defensive
        raise ValueError("the end of the fillet could not be found")
    theta_round = brentq(lambda t: abs(arc_position(t)) - abs(arc_end), t_prev, t_cur, xtol=1e-14)
    round_cut = np.array([contact(t)[0] for t in np.linspace(theta_deep, theta_round, 401)])

    # The secondary involute's envelope (closed form) and the corner's path.
    radii_p = np.linspace(r_t, r_k, 401)
    flank_points = flank_point(radii_p, half_p, rbp)
    tan_p = np.tan(np.arccos(rbp / radii_p))
    tangents = (flank_points / radii_p[:, None]
                - tan_p[:, None] * (flank_points @ _J.T) / radii_p[:, None])
    sec_cut = shaper._generated_points(kin, flank_points, tangents @ _J.T, theta_round)
    window = 2 * np.pi / N
    corner_path = shaper._generated_path(
        kin, corner, np.linspace(theta_deep - 1.5 * window, theta_deep + 1.5 * window, 6001))

    # The main flank cuts the ring involute from the radius K generates down
    # to the tip: along the line of action, the ring's roll is the cutter's
    # plus C sin(alpha_w).
    gear_roll = kin.C * np.sin(alpha_w) + np.sqrt(max(r_k ** 2 - rb0 ** 2, 0.0))
    r_main = float(np.hypot(rb, gear_roll))
    r_bottom = max(r_main - 2.0 * m, rb * (1 + 1e-9))
    corner_path = corner_path[np.hypot(corner_path[:, 0], corner_path[:, 1]) >= r_bottom]

    def involute_angle(radius):
        return eta - _inv(np.arccos(np.clip(rb / radius, -1.0, 1.0)))

    pieces = [round_cut, sec_cut, corner_path]
    w = np.linspace(0.0, 1.0, 2001)[1:]
    radii = root_radius - (root_radius - r_bottom) * w ** 2
    cut = shaper._outermost_angle(pieces, radii)
    main = np.where(radii <= r_main, involute_angle(radii), -np.inf)
    below = np.nonzero((radii < r_main) & (cut - main > 1e-10))[0]
    r_start = r_main
    if len(below):
        i = int(below[-1])
        if i >= len(radii) - 1:
            raise ValueError("the cutter's protuberance relief reaches the ring tip")

        def gap(radius):
            return float(shaper._outermost_angle(pieces, np.array([radius]))[0]
                         - involute_angle(radius))

        r_start = float(brentq(gap, radii[i + 1], radii[i], xtol=1e-13 * rb))
    keep = radii > r_start
    outline_r = np.concatenate([[root_radius], radii[keep], [r_start]])
    root_angle = float(np.arctan2(round_cut[0, 1], round_cut[0, 0]))
    outline_a = np.concatenate([[root_angle], np.maximum(cut[keep], main[keep]),
                                [involute_angle(r_start)]])
    if not np.all(np.isfinite(outline_a)):
        raise ValueError("could not find the outline of the cutter's protuberance fillet")
    xy = np.column_stack([outline_r * np.cos(outline_a), outline_r * np.sin(outline_a)])
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = np.linspace(0.0, length[-1], max(int(samples), 2))
    local = np.column_stack([np.interp(at, length, xy[:, 0]), np.interp(at, length, xy[:, 1])])
    return _to_complement_frame(local, N), float(r_start)


def _to_complement_frame(local: np.ndarray, teeth: int) -> np.ndarray:
    """Local frame (space centre on +x, flank on +y) -> FGPG complement frame."""
    mirrored = np.column_stack([local[:, 0], -local[:, 1]])
    return mirrored @ _rot(np.pi / teeth).T


def _generation_warnings(kin, N, n0, alpha_w, rb, rb0, ra0, rho, gamma, s, psi0, eta,
                         ra2, soi_radius, m, tip_points=None) -> List[str]:
    """Involute, trochoid and trimming interference of the cutter with the ring."""
    warnings: List[str] = []
    if ra2 <= rb:
        return warnings  # no involute at the ring tip: the mesh checks report it
    C = kin.C

    # Involute interference: the line of action touches the cutter base circle
    # at radius sqrt(rb^2 + (C sin aw)^2) from the ring centre.
    r_limit = float(np.hypot(rb, C * np.sin(alpha_w)))
    if ra2 < r_limit - 1e-9 * m:
        warnings.append(
            f"Cutter involute interference: the ring tip circle (d = {2 * ra2:.4f}) lies inside "
            f"d = {2 * r_limit:.4f}, where the generating line of action touches the base circle "
            f"of the {n0}-tooth cutter; the ring flank below that diameter is not generated as an "
            f"involute and its tip region may be cut. Use more cutter teeth, a smaller ring "
            f"addendum or a negative ring profile shift.")

    # Trochoid interference: sweep the cutter tooth (tip round, top land and
    # flank above the base circle) through the whole engagement and look for
    # points inside the ring teeth between the ring tip and the fillet end.
    # Below r_limit the ring flank cannot be generated anyway (reported above),
    # so only the part from there to the fillet is checked.
    if _sweeps_into_ring_tooth(kin, N, n0, rb, rb0, ra0, rho, gamma, s, psi0, eta,
                               max(ra2, r_limit), soi_radius, m, tip_points):
        warnings.append(
            f"Cutter trochoid interference: the {n0}-tooth cutter cuts into the ring tooth tips "
            f"as it enters or leaves the tooth space, so the drawn tooth tips would be damaged. "
            f"Use fewer cutter teeth (a larger tooth number difference) or a larger generating "
            f"pressure angle (profile shift).")

    # Trimming interference (SDP/SI eq. 5-9, 5-10 with the cutter as pinion).
    margin = trimming_margin(N, n0, alpha_w, rb, rb0, ra0, ra2)
    if margin is not None and margin < 0:
        warnings.append(
            f"Cutter trimming interference: a purely radial infeed or withdrawal of the "
            f"{n0}-tooth cutter would trim the ring tooth tips (margin {margin:.4f} rad < 0). "
            f"Feed the cutter in while it generates, or use fewer cutter teeth.")
    return warnings


def trimming_margin(N: int, n0: int, alpha_w: float, rb: float, rb0: float, ra0: float,
                    ra2: float) -> Optional[float]:
    """SDP/SI trimming margin of the cutter in the ring (``None`` if not applicable)."""
    if ra2 <= rb or ra0 <= rb0:
        return None
    alpha_a0 = np.arccos(rb0 / ra0)
    alpha_a2 = np.arccos(rb / ra2)
    ratio = np.cos(alpha_a0) / np.cos(alpha_a2)
    if ratio >= 1.0:
        return None
    theta1 = np.arcsin(min(np.sqrt((1 - ratio ** 2) / (1 - (n0 / N) ** 2)), 1.0))
    theta2 = np.arcsin(min(np.sqrt((1 / ratio ** 2 - 1) / ((N / n0) ** 2 - 1)), 1.0))
    inv_w = _inv(alpha_w)
    return float(theta1 + _inv(alpha_a0) - inv_w - N / n0 * (theta2 + _inv(alpha_a2) - inv_w))


def _cutter_tooth_points(rb0, ra0, rho, gamma, s, psi0, count=24, tip_points=None):
    """Points of one cutter tooth side (+y) in the cutter frame: land, tip round, flank.

    ``tip_points`` replaces the circular tip round (an elliptical tip of a
    helical cutter, ordered from the outside circle to the flank).
    """
    pts = []
    # Top land from the axis to the tip round.
    for a in np.linspace(0.0, gamma, 4):
        pts.append(ra0 * np.array([np.cos(a), np.sin(a)]))
    # Tip round from the outside circle to the flank tangency.
    rs0 = np.linalg.norm(s)
    foot_angle = gamma - np.arccos(rb0 / rs0)
    foot = rb0 * np.array([np.cos(foot_angle), np.sin(foot_angle)])
    flank_dir = (s - foot) / np.linalg.norm(s - foot)
    a0 = np.arctan2(s[1], s[0])
    a1 = np.arctan2(flank_dir[1], flank_dir[0])
    if tip_points is not None:
        pts.extend(np.asarray(tip_points))
        r_top = float(np.linalg.norm(tip_points[-1]))
    else:
        if rho > 0:
            for a in np.linspace(a0, a1, 8):
                pts.append(s + rho * np.array([np.cos(a), np.sin(a)]))
        r_top = float(np.linalg.norm(s + rho * flank_dir))
    # Nominal flank from the tip-round tangency down to the base circle.
    for r in np.linspace(r_top, rb0 * (1 + 1e-9), count):
        pts.append(r * np.array([np.cos(psi0 - _inv(np.arccos(min(rb0 / r, 1.0)))),
                                 np.sin(psi0 - _inv(np.arccos(min(rb0 / r, 1.0))))]))
    return np.array(pts)


def _sweeps_into_ring_tooth(kin, N, n0, rb, rb0, ra0, rho, gamma, s, psi0, eta, ra2,
                            soi_radius, m, tip_points=None) -> bool:
    """True when the swept cutter tooth enters a ring tooth between radius ``ra2`` and the SOI."""
    half = _cutter_tooth_points(rb0, ra0, rho, gamma, s, psi0, tip_points=tip_points)
    tooth = np.vstack([half, half * np.array([1.0, -1.0])]).T  # (2, K), cutter frame
    C = kin.C
    # The tooth reaches outside the ring tip circle only while
    # |C + ra0 e^(i theta0)| > ra2; sweep that range of cutter rotation.
    cos_lim = (ra2 ** 2 - C ** 2 - ra0 ** 2) / (2 * C * ra0)
    if cos_lim >= 1.0:
        return False
    limit = float(np.arccos(max(cos_lim, -1.0))) + 2 * np.pi / n0
    count = int(np.clip(limit * ra0 / (0.002 * m), 2001, 40001))
    tol = 1e-6 * m
    r_hi = soi_radius - 1e-6 * m
    pitch = 2 * np.pi / N
    for theta0 in np.linspace(-limit, limit, count):
        theta = theta0 * n0 / N
        c0, s0 = np.cos(theta0), np.sin(theta0)
        x = C + c0 * tooth[0] - s0 * tooth[1]
        y = s0 * tooth[0] + c0 * tooth[1]
        r = np.hypot(x, y)
        sel = (r > ra2) & (r < r_hi)
        if not np.any(sel):
            continue
        ang = np.arctan2(y[sel], x[sel]) - theta  # ring frame
        ang = (ang + pitch / 2) % pitch - pitch / 2  # relative to the nearest space centre
        flank = eta - _inv(np.arccos(rb / r[sel]))
        if np.any((np.abs(ang) - flank) * r[sel] > tol):
            return True
    return False
