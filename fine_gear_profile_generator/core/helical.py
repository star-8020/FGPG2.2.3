"""Helical gears: the transverse section that FGPG draws.

A helical gear with parallel axes meshes, in every transverse plane (normal to
the gear axis), like a spur gear with the transverse values (ISO 21771-1).
FGPG takes the module, pressure angle, profile shift and the
rack factors in the normal plane, where the hob or cutter is specified, and
draws the transverse section.

Conversions (beta = helix angle at the reference circle):

* ``m_t = m_n / cos(beta)``, ``tan(alpha_t) = tan(alpha_n) / cos(beta)``;
* lengths in the radial direction (addendum, dedendum, profile shift, tip and
  root circles) are the same in both planes, so their factors of ``m_t`` are the
  normal factors times ``cos(beta)``;
* the backlash factor ``b`` thins each flank by ``b m_n / 2`` normal to the
  flank in the normal plane, ``b m_n / (2 cos(alpha_n) cos(beta))`` along the
  pitch line in the transverse plane.

The transverse section of the rack is its normal section stretched by
``1 / cos(beta)`` along the pitch line, so the circular tip round of the hob
becomes an ellipse (semi-axes ``c m_n`` radially and ``c m_n / cos(beta)``
along the pitch line).  :func:`rack_fillet` generates the root fillet from that
ellipse by the envelope (meshing) condition.  With ``beta = 0`` it gives the
rack trochoid of :func:`gear_math.get_trochoid_coords`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .fillet_join import RoundEnvelope
from .fillet_curvature import radii_of_curvature
from .models import GearPairParameters, GearSpec

MAX_HELIX_ANGLE_DEG = 45.0


def normal_values(params: GearPairParameters) -> Tuple[float, float, float]:
    """``(m_n, alpha_n [rad], beta [rad])`` of transverse parameters from :func:`transverse_parameters`."""

    beta = np.deg2rad(params.helix_angle_deg)
    m_n = params.module * np.cos(beta) if params.transverse else params.module
    alpha = np.deg2rad(params.pressure_angle_deg)
    alpha_n = np.arctan(np.tan(alpha) * np.cos(beta)) if params.transverse else alpha
    return float(m_n), float(alpha_n), float(beta)


def _scaled(value: Optional[float], factor: float) -> Optional[float]:
    return None if value is None else value * factor


def transverse_parameters(params: GearPairParameters) -> GearPairParameters:
    """Spur-gear parameters of the transverse section of a helical pair.

    Returns ``params`` itself when the helix angle is 0 (spur gears), so spur
    results are untouched.  The returned parameters are flagged
    ``transverse=True`` and keep the helix angle.
    """

    if params.helix_angle_deg == 0 or params.transverse:
        return params
    beta = np.deg2rad(params.helix_angle_deg)
    cb = float(np.cos(beta))
    alpha_n = np.deg2rad(params.pressure_angle_deg)
    alpha_t = float(np.arctan(np.tan(alpha_n) / cb))
    return replace(
        params,
        module=params.module / cb,
        pressure_angle_deg=float(np.rad2deg(alpha_t)),
        backlash_factor=params.backlash_factor * float(np.cos(alpha_t) / np.cos(alpha_n)),
        addendum_factor=params.addendum_factor * cb,
        dedendum_factor=params.dedendum_factor * cb,
        # The rack tip round is an ellipse in this plane; this is its radial
        # semi-axis.  rack_fillet() draws the ellipse itself.
        hob_edge_radius=params.hob_edge_radius * cb,
        tooth_edge_radius=params.tooth_edge_radius * cb,
        driven_addendum_factor=_scaled(params.driven_addendum_factor, cb),
        driven_dedendum_factor=_scaled(params.driven_dedendum_factor, cb),
        driven_hob_edge_radius=_scaled(params.driven_hob_edge_radius, cb),
        driven_tooth_edge_radius=_scaled(params.driven_tooth_edge_radius, cb),
        driver=GearSpec(teeth=params.driver.teeth, profile_shift=params.driver.profile_shift * cb),
        driven=GearSpec(teeth=params.driven.teeth, profile_shift=params.driven.profile_shift * cb),
        mating_allowance=params.mating_allowance * cb,
        transverse=True,
    )


def overlap_ratio(face_width: float, helix_angle_deg: float, normal_module: float) -> Optional[float]:
    """Overlap ratio ``eps_beta = b sin(beta) / (pi m_n)``; None without a face width."""

    if not face_width or helix_angle_deg == 0:
        return None
    return float(face_width * np.sin(np.deg2rad(helix_angle_deg)) / (np.pi * normal_module))


def _rack_tip(m_n: float, alpha_n: float, beta: float, shift: float, backlash: float,
              dedendum: float, tip_radius: float):
    """Tip round of the rack tooth that cuts the space on the +x axis.

    Rack frame: ``h`` radial (outwards) from the rolling line, ``t`` along the
    pitch line, rack tooth centred on ``t = 0``; its ``+t`` flank cuts the flank
    of the gear at positive polar angles.  Returns a function of the normal
    angle ``psi`` of the normal-plane round (0 at the bottom, ``pi/2 - alpha_n``
    where the round meets the straight flank) giving the transverse point and
    the transverse normal.
    """

    rho = tip_radius * m_n
    h_ref = shift * m_n
    h_tip = (shift - dedendum) * m_n
    h_c = h_tip + rho
    # Normal plane: half thickness of the rack tooth at height h.
    w_ref = np.pi * m_n / 4 + backlash * m_n / (2 * np.cos(alpha_n))
    t_c = w_ref + (h_c - h_ref) * np.tan(alpha_n) - rho / np.cos(alpha_n)
    stretch = 1.0 / np.cos(beta)

    def point(psi):
        psi = np.asarray(psi, dtype=float)
        h = h_c - rho * np.cos(psi)
        t = (t_c + rho * np.sin(psi)) * stretch
        nh = -np.cos(psi) * stretch  # normal of the stretched curve (not unit)
        nt = np.sin(psi)
        return h, t, nh, nt

    return point


def _generated(h, t, nh, nt, pitch_radius: float):
    """Point of the gear generated by a rack point (meshing condition)."""

    s = h * nt / nh - t  # rack travel at which the normal passes the pitch point
    phi = s / pitch_radius
    x, y = pitch_radius + h, t + s
    c, sn = np.cos(phi), np.sin(phi)
    return c * x + sn * y, -sn * x + c * y


def rack_fillet(params: GearPairParameters, teeth: int, shift: float, backlash: float,
                dedendum: float, tip_radius: float, involute_start_angle: float,
                samples: int, protuberance: float = 0.0,
                protuberance_angle: float = 0.0) -> Tuple[float, List[Tuple[float, float]], float, bool]:
    """Root fillet of an external helical gear cut by a rack, in the transverse plane.

    ``params`` are transverse parameters (:func:`transverse_parameters`); the
    tooth values ``shift``, ``backlash``, ``dedendum`` and ``tip_radius`` are
    normal-plane factors of ``m_n``.  ``involute_start_angle`` is the polar
    angle of the flank on the base circle.

    Returns ``(involute_theta_start, points, root_angle, undercut)``: the roll
    parameter where the involute starts, the fillet from the root circle to the
    involute, the polar angle where the fillet meets the root circle, and
    whether the rack undercuts the tooth (the fillet then crosses the
    involute instead of joining it tangentially).

    ``protuberance`` (``pr - q``, a normal factor of ``m_n``) and
    ``protuberance_angle`` (normal, radians) describe a protuberance hob (see
    :func:`_protuberance_tool`); with ``protuberance`` 0 the plain hob is used.
    """

    if protuberance > 0:
        return _protuberance_fillet(params, teeth, shift, backlash, dedendum, tip_radius,
                                    involute_start_angle, samples, protuberance,
                                    protuberance_angle)
    m_n, alpha_n, beta = normal_values(params)
    m_t = params.module
    r = 0.5 * m_t * teeth
    alpha_t = np.deg2rad(params.pressure_angle_deg)
    rb = r * np.cos(alpha_t)
    tip = _rack_tip(m_n, alpha_n, beta, shift, backlash, dedendum, tip_radius)
    psi_t = np.pi / 2 - alpha_n

    def gen(psi):
        # A sharp rack tip (tip_radius 0) gives the path of the corner itself.
        return _generated(*tip(psi), r)

    def roll_at_tangent() -> float:
        # Signed roll of the flank point where the round meets the straight flank.
        h, t, nh, nt = tip(psi_t)
        # Contact point in the fixed frame, on the line of action through (r, 0).
        s = h * nt / nh - t
        p = np.array([r + h, t + s])
        n = np.array([nh, nt]) / np.hypot(nh, nt)
        foot = np.array([r, 0.0]) - n * np.dot(np.array([r, 0.0]), n)
        direction = np.array([r, 0.0]) - foot
        direction /= np.linalg.norm(direction)
        return float(np.dot(p - foot, direction))

    root_angle = float(np.arctan2(*gen(0.0)[::-1]))
    u_t = roll_at_tangent()
    psis = np.linspace(0.0, psi_t, max(samples, 2))

    if u_t >= 0:
        theta_start = u_t / rb
        x, y = gen(psis)
        return float(theta_start), list(zip(map(float, x), map(float, y), strict=True)), root_angle, False

    # Undercut: the fillet crosses the involute; the flank starts where the
    # fillet leaves it for the last time (on the involute's own branch).
    def gap(psi):
        x, y = gen(psi)
        radius = np.hypot(x, y)
        theta = np.sqrt(np.maximum((radius / rb) ** 2 - 1.0, 0.0))
        flank = involute_start_angle + theta - np.arctan(theta)
        return np.where(radius > rb, np.arctan2(y, x) - flank, np.inf)

    grid = np.linspace(0.0, psi_t, 4001)
    values = gap(grid)
    crossings = np.nonzero((values[:-1] > 0) & (values[1:] <= 0))[0]
    if len(crossings) == 0:
        raise ValueError("Could not find where the undercut fillet meets the involute.")
    i = crossings[-1]
    lo, hi = grid[i], grid[i + 1]
    if not np.isfinite(values[i]):
        # The fillet leaves the base circle here; the crossing is just above it.
        lo = brentq(lambda p: np.hypot(*gen(p)) - rb * (1 + 1e-12), lo, hi)
    psi_x = brentq(lambda p: float(gap(p)), lo, hi, xtol=1e-14)
    x, y = gen(np.linspace(0.0, psi_x, max(samples, 2)))
    radius = np.hypot(x[-1], y[-1])
    theta_start = float(np.sqrt(max((radius / rb) ** 2 - 1.0, 0.0)))
    return theta_start, list(zip(map(float, x), map(float, y), strict=True)), root_angle, True


def rack_envelope(params: GearPairParameters, teeth: int, shift: float, backlash: float, dedendum: float,
                  tip_radius: float, theta_start: float) -> RoundEnvelope:
    """The whole curve that the tip round of a plain hob cuts, by the normal angle ``psi`` of the round.

    Arguments as for :func:`rack_fillet`, of a spur gear or a transverse section; ``theta_start`` is
    the roll parameter where its fillet ends."""

    m_n, alpha_n, beta = normal_values(params)
    tip = _rack_tip(m_n, alpha_n, beta, shift, backlash, dedendum, tip_radius)
    r = 0.5 * params.module * teeth

    def at(psi):
        h, t, nh, nt = (float(v) for v in tip(psi))
        x, y = _generated(h, t, nh, nt, r)
        phi = (h * nt / nh - t) / r
        c, s = np.cos(phi), np.sin(phi)
        normal = np.array([c * nh + s * nt, -s * nh + c * nt])
        return np.array([x, y]), normal / np.hypot(nh, nt)

    end = np.pi / 2 - alpha_n
    joint = end
    radius = r * np.cos(np.deg2rad(params.pressure_angle_deg)) * np.hypot(1.0, theta_start)
    if radius < np.hypot(*at(end)[0]) * (1 - 1e-12):  # undercut: it crosses the flank before that
        joint = float(brentq(lambda psi: np.hypot(*at(psi)[0]) - radius, 0.0, end, xtol=1e-15))
    return RoundEnvelope(at, 0.0, float(end), joint)


def _protuberance_tool(m_n: float, alpha_n: float, beta: float, shift: float, backlash: float,
                       dedendum: float, tip_radius: float, protuberance: float,
                       protuberance_angle: float):
    """Tip of a protuberance rack tool (ISO 21771-1, 9.2.1, Figures 49 b and 51).

    Same frame and factors as :func:`_rack_tip`.  The tip round (radius
    ``tip_radius`` x m_n) stands ``protuberance`` x m_n (``pr - q``) out of the
    main flank, normal to it, and runs into the protuberance flank at the
    protuberance angle; that flank meets the main flank at a corner K.

    Returns ``(round, flank, corner)``: functions giving the transverse point
    and normal as :func:`_rack_tip` does, of the round (``u`` 0 at its bottom to
    1 where it meets the protuberance flank) and of the protuberance flank
    (``u`` 0 to 1 up to the corner), and the corner's transverse ``(h, t)``.
    ``ValueError`` when the protuberance flank does not stand out of the main
    flank.
    """

    rho = tip_radius * m_n
    h_ref = shift * m_n
    h_c = (shift - dedendum) * m_n + rho
    w_ref = np.pi * m_n / 4 + backlash * m_n / (2 * np.cos(alpha_n))
    lift = protuberance * m_n
    t_c = w_ref + (h_c - h_ref) * np.tan(alpha_n) - (rho - lift) / np.cos(alpha_n)
    a_pr = float(protuberance_angle)
    if not 0 < a_pr < alpha_n:
        raise ValueError("The protuberance angle must be above 0 and below the pressure angle.")
    psi_p = np.pi / 2 - a_pr
    # How far the round's tangent point with the protuberance flank stands out
    # of the main flank (normal to it).
    out = lift - rho * (1 - np.cos(alpha_n - a_pr))
    if out <= 1e-9 * m_n:
        raise ValueError(
            f"The protuberance does not stand out of the main flank: with the tip radius "
            f"{tip_radius:g} m and the protuberance angle {np.rad2deg(a_pr):g} deg, pr - q must "
            f"be above {rho * (1 - np.cos(alpha_n - a_pr)):.4g} mm.")
    h_t, t_t = h_c - rho * np.cos(psi_p), t_c + rho * np.sin(psi_p)
    run = out / np.sin(alpha_n - a_pr)  # along the protuberance flank to the corner
    h_k, t_k = h_t + run * np.cos(a_pr), t_t + run * np.sin(a_pr)
    stretch = 1.0 / np.cos(beta)

    def round_(u):
        psi = np.asarray(u, dtype=float) * psi_p
        return (h_c - rho * np.cos(psi), (t_c + rho * np.sin(psi)) * stretch,
                -np.cos(psi) * stretch, np.sin(psi))

    def flank(u):
        lam = np.asarray(u, dtype=float) * run
        return (h_t + lam * np.cos(a_pr), (t_t + lam * np.sin(a_pr)) * stretch,
                np.full_like(lam, -np.sin(a_pr) * stretch), np.full_like(lam, np.cos(a_pr)))

    return round_, flank, (float(h_k), float(t_k * stretch))


def _point_path(h: float, t: float, pitch_radius: float, outer_radius: float,
                samples: int = 4001) -> np.ndarray:
    """Path of one rack point relative to the gear, inside ``outer_radius``."""

    reach = outer_radius ** 2 - (pitch_radius + h) ** 2
    if reach <= 0:
        return np.empty((0, 2))
    span = np.sqrt(reach) * 1.05
    s = np.linspace(-t - span, -t + span, samples)
    phi = s / pitch_radius
    x, y = pitch_radius + h, t + s
    c, sn = np.cos(phi), np.sin(phi)
    return np.column_stack([c * x + sn * y, -sn * x + c * y])


def _outermost_angle(curves, radii: np.ndarray) -> np.ndarray:
    """Greatest polar angle at which any of ``curves`` crosses each radius (-inf: none).

    The tool cuts the tooth space up to that angle: the flank of the space
    lies at positive polar angles, the tooth beyond it.
    """

    best = np.full(radii.shape, -np.inf)
    for curve in curves:
        if len(curve) < 2:
            continue
        rad = np.hypot(curve[:, 0], curve[:, 1])
        ang = np.unwrap(np.arctan2(curve[:, 1], curve[:, 0]))
        r0, r1, a0, a1 = rad[:-1], rad[1:], ang[:-1], ang[1:]
        for chunk in np.array_split(np.arange(len(radii)), max(1, len(radii) // 500)):
            g = radii[chunk][:, None]
            hit = (r0 - g) * (r1 - g) <= 0
            dr = np.where(r1 != r0, r1 - r0, 1.0)
            w = np.clip((g - r0) / dr, 0.0, 1.0)
            ang_at = np.where(hit, a0 + w * (a1 - a0), -np.inf)
            best[chunk] = np.maximum(best[chunk], ang_at.max(axis=1))
    return best


def _protuberance_fillet(params: GearPairParameters, teeth: int, shift: float, backlash: float,
                         dedendum: float, tip_radius: float, involute_start_angle: float,
                         samples: int, protuberance: float,
                         protuberance_angle: float) -> Tuple[float, List[Tuple[float, float]], float, bool]:
    """:func:`rack_fillet` for a protuberance hob (same arguments and result).

    The space is cut by the tip round, the protuberance flank and the corner K
    where it meets the main flank (ISO 21771-1, Figure 52); the main flank cuts
    the involute only from the point K generates upwards.  The outline is the
    outermost of their cuts at each radius.  The flank starts at the highest
    radius where that outline reaches the involute; below it the root is
    undercut.  The fillet always meets the involute at a corner or a crossing
    (``undercut`` is True).
    """

    m_n, alpha_n, beta = normal_values(params)
    r = 0.5 * params.module * teeth
    alpha_t = np.deg2rad(params.pressure_angle_deg)
    rb = r * np.cos(alpha_t)
    round_, flank, (h_k, t_k) = _protuberance_tool(
        m_n, alpha_n, beta, shift, backlash, dedendum, tip_radius, protuberance,
        protuberance_angle)
    r_root = r + (shift - dedendum) * m_n
    # The involute cut by the main flank above the corner (its own branch).
    theta_k = max((r * np.sin(alpha_t) + h_k / np.sin(alpha_t)) / rb, 0.0)
    r_main = rb * np.hypot(1.0, theta_k)
    r_top = max(r_main, r + (shift + 1.0) * m_n) + 2.0 * m_n

    def involute_angle(radius):
        theta = np.sqrt(np.maximum((radius / rb) ** 2 - 1.0, 0.0))
        return involute_start_angle + theta - np.arctan(theta)

    u = np.linspace(0.0, 1.0, 1201)
    h_t, t_t, _, _ = flank(0.0)
    pieces = [np.column_stack(_generated(*round_(u), r)),
              np.column_stack(_generated(*flank(u), r)),
              _point_path(float(h_t), float(t_t), r, r_top, 1601),
              _point_path(h_k, t_k, r, r_top, 1601)]
    pieces = [p[np.hypot(p[:, 0], p[:, 1]) <= r_top] for p in pieces]
    w = np.linspace(0.0, 1.0, 2001)[1:]
    radii = r_root + (r_top - r_root) * w ** 2
    cut = _outermost_angle(pieces, radii)
    main = np.where(radii >= r_main, involute_angle(radii), -np.inf)
    # The flank starts where the cut by the tip last leaves the involute above
    # the corner's point (a crossing), or else at the corner's point, where
    # the corner's path touches the involute.
    above = np.nonzero((radii > r_main) & (cut - main > 1e-10))[0]
    r_start = r_main
    if len(above):
        i = int(above[-1])
        if i >= len(radii) - 1:
            raise ValueError("The protuberance relief reaches the tooth tip.")

        def excess(radius):
            return float(_outermost_angle(pieces, np.array([radius]))[0] - involute_angle(radius))

        r_start = float(brentq(excess, radii[i], radii[i + 1], xtol=1e-13 * r))
    keep = radii < r_start
    outline_r = np.concatenate([radii[keep], [r_start]])
    outline_a = np.concatenate([np.maximum(cut[keep], main[keep]), [involute_angle(r_start)]])
    if not np.all(np.isfinite(outline_a)):
        raise ValueError("Could not find the outline of the protuberance fillet.")
    root_point = _generated(*round_(0.0), r)
    root_angle = float(np.arctan2(root_point[1], root_point[0]))
    outline = np.column_stack([np.concatenate([[r_root], outline_r]),
                               np.concatenate([[root_angle], outline_a])])
    # Resample along the outline's length.
    xy = np.column_stack([outline[:, 0] * np.cos(outline[:, 1]),
                          outline[:, 0] * np.sin(outline[:, 1])])
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    at = np.linspace(0.0, length[-1], max(samples, 2))
    x, y = np.interp(at, length, xy[:, 0]), np.interp(at, length, xy[:, 1])
    theta_start = float(np.sqrt(max((r_start / rb) ** 2 - 1.0, 0.0)))
    return theta_start, list(zip(map(float, x), map(float, y), strict=True)), root_angle, True


def protuberance_fillet_curvature(params: GearPairParameters, teeth: int, shift: float,
                                  backlash: float, dedendum: float, tip_radius: float,
                                  involute_start_angle: float, protuberance: float,
                                  protuberance_angle: float,
                                  samples: int = 601,
                                  theta_start: Optional[float] = None) -> Optional[Tuple[float, float]]:
    """``(rho_min, d)`` of the fillet a protuberance hob cuts (ISO 21771-1, 10.4).

    The fillet of :func:`_protuberance_fillet` is pieced together from the
    trochoid of the tip round and the curve the protuberance flank generates;
    each is taken here from the exact generated points of its tool part (not
    the resampled outline, whose pieces meet at corners), only where it is
    the outermost cut below the start of the involute (roll ``theta_start``,
    found again when not given).  ``None`` for a sharp tool tip.
    """


    if tip_radius <= 0:
        return None
    m_n, alpha_n, beta = normal_values(params)
    r = 0.5 * params.module * teeth
    rb = r * np.cos(np.deg2rad(params.pressure_angle_deg))
    if theta_start is None:
        theta_start, _, _, _ = _protuberance_fillet(
            params, teeth, shift, backlash, dedendum, tip_radius, involute_start_angle, 2,
            protuberance, protuberance_angle)
    r_start = rb * np.hypot(1.0, theta_start)
    round_, flank, (h_k, t_k) = _protuberance_tool(
        m_n, alpha_n, beta, shift, backlash, dedendum, tip_radius, protuberance,
        protuberance_angle)
    r_top = r_start + 2.0 * m_n
    u = np.linspace(0.0, 1.0, samples)
    h_t, t_t, _, _ = flank(0.0)
    tool_parts = [np.column_stack(_generated(*round_(u), r)),
                  np.column_stack(_generated(*flank(u), r))]
    others = tool_parts + [_point_path(float(h_t), float(t_t), r, r_top, 1601),
                           _point_path(h_k, t_k, r, r_top, 1601)]
    best = None
    others = [p[np.hypot(p[:, 0], p[:, 1]) <= r_start * (1 + 1e-6)] for p in others]
    for part in tool_parts:
        radius = np.hypot(part[:, 0], part[:, 1])
        angle = np.arctan2(part[:, 1], part[:, 0])
        on = radius < r_start
        outer = np.full(len(part), np.inf)
        outer[on] = _outermost_angle(others, radius[on])
        on &= angle >= outer - 1e-7
        # Contiguous runs of points on the outline.
        edges = np.flatnonzero(np.diff(np.concatenate([[0], on.astype(int), [0]])))
        for start, stop in zip(edges[::2], edges[1::2], strict=True):
            run = part[start:stop]
            rho = radii_of_curvature(run)
            if rho.size and np.isfinite(rho).any():
                i = int(np.argmin(rho))
                if best is None or rho[i] < best[0]:
                    best = (float(rho[i]), float(2 * np.hypot(*run[i + 1])))
    return best


def fillet_undercut(points, base_radius: float, involute_start_angle: float) -> float:
    """Undercut ``q_Fs`` of a fillet: its greatest distance inside the involute imagined
    as extended (ISO 21771-1, 8.2.1); below the base circle the radial line from
    the involute's start.  Points as drawn (flank on the +y side of +x)."""

    p = np.asarray(points, dtype=float)
    radius = np.hypot(p[:, 0], p[:, 1])
    angle = np.arctan2(p[:, 1], p[:, 0])
    theta = np.sqrt(np.maximum((radius / base_radius) ** 2 - 1.0, 0.0))
    above = base_radius * (angle - (involute_start_angle + theta - np.arctan(theta)))
    below = radius * np.sin(angle - involute_start_angle)
    depth = np.where(radius > base_radius, above, below)
    return float(max(np.max(depth), 0.0))


def virtual_teeth(teeth: float, helix_angle_deg: float, alpha_t: float) -> float:
    """Virtual number of teeth ``z_n = z / (cos^2(beta_b) cos(beta))`` (ISO 6336-3)."""

    beta = np.deg2rad(helix_angle_deg)
    beta_b = np.arctan(np.tan(beta) * np.cos(alpha_t))
    return float(teeth / (np.cos(beta_b) ** 2 * np.cos(beta)))


def virtual_rack_flank(params: GearPairParameters, teeth: float, shift: float, backlash: float,
                       dedendum: float, tip_radius: float, end_radius: float,
                       samples: int = 400, protuberance: float = 0.0,
                       protuberance_angle: float = 0.0) -> Tuple[np.ndarray, float, float, float]:
    """Flank 1 of the virtual spur gear of a helical gear, cut by the hob.

    ``params`` give the normal module and pressure angle (any helix angle);
    ``teeth`` is the virtual number of teeth ``z_n`` (not a whole number);
    ``shift``, ``backlash``, ``dedendum`` and ``tip_radius`` are normal factors
    (and ``protuberance``, ``protuberance_angle`` as in :func:`rack_fillet`).
    The involute is drawn up to ``end_radius``.  Returns ``(points, flank base
    angle, involute start roll, base radius)``; the points run from the root
    to ``end_radius`` on the +y side of the space centred on +x.
    """

    m_n, alpha_n, _ = normal_values(params)
    spur = replace(params, module=m_n, pressure_angle_deg=float(np.rad2deg(alpha_n)),
                   helix_angle_deg=0.0, herringbone=False, transverse=True)
    r = m_n * teeth / 2
    rb = r * np.cos(alpha_n)
    thickness = m_n * (np.pi / 2 + 2 * shift * np.tan(alpha_n)) - backlash * m_n / np.cos(alpha_n)
    eta = (np.pi * m_n - thickness) / (2 * r)
    start = float(eta - (np.tan(alpha_n) - alpha_n))
    theta0, fillet, _, _ = rack_fillet(spur, teeth, shift, backlash, dedendum, tip_radius, start,
                                       samples, protuberance, protuberance_angle)
    theta1 = np.sqrt(max((end_radius / rb) ** 2 - 1.0, 0.0))
    theta = np.linspace(theta0, max(theta1, theta0), samples)[1:]
    radius = rb * np.hypot(1.0, theta)
    angle = start + theta - np.arctan(theta)
    involute = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    return np.vstack([np.asarray(fillet), involute]), start, float(theta0), float(rb)


def transverse_to_virtual(points, teeth: float, transverse_module: float, helix_angle_rad: float,
                          virtual_teeth_n: float, normal_module: float) -> np.ndarray:
    """Points of a transverse flank taken to the virtual spur gear (approximate).

    A point at radius ``r`` and half tooth thickness (arc) ``s_t/2`` keeps its
    height ``r - d/2`` above the reference circle; its half thickness becomes
    the normal one, ``s_t/2 * cos(beta_r)`` with ``tan(beta_r) = tan(beta)
    r / (d/2)``, on the virtual gear (``d_n = m_n z_n``).  Both frames have the
    tooth space centred on +x and the flank on its +y side.  This is the usual
    normal-section reading of a transverse outline; it is not exact at the
    root, where the fillet curves (see :func:`virtual_rack_flank` for the exact
    hob-cut virtual flank).
    """

    p = np.asarray(points, dtype=float)
    a = -np.pi / teeth
    x = np.cos(a) * p[:, 0] - np.sin(a) * p[:, 1]
    y = np.sin(a) * p[:, 0] + np.cos(a) * p[:, 1]
    r = np.hypot(x, y)
    r_ref = transverse_module * teeth / 2
    half = r * np.arctan2(y, x) * np.cos(np.arctan(np.tan(helix_angle_rad) * r / r_ref))
    r_v = normal_module * virtual_teeth_n / 2 + (r - r_ref)
    phi = half / r_v + np.pi / virtual_teeth_n
    return np.column_stack([r_v * np.cos(phi), r_v * np.sin(phi)])
