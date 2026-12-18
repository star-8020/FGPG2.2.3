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
                samples: int) -> Tuple[float, List[Tuple[float, float]], float, bool]:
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
    """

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
        return float(theta_start), list(zip(map(float, x), map(float, y))), root_angle, False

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
    return theta_start, list(zip(map(float, x), map(float, y))), root_angle, True


def virtual_teeth(teeth: float, helix_angle_deg: float, alpha_t: float) -> float:
    """Virtual number of teeth ``z_n = z / (cos^2(beta_b) cos(beta))`` (ISO 6336-3)."""

    beta = np.deg2rad(helix_angle_deg)
    beta_b = np.arctan(np.tan(beta) * np.cos(alpha_t))
    return float(teeth / (np.cos(beta_b) ** 2 * np.cos(beta)))


def virtual_rack_flank(params: GearPairParameters, teeth: float, shift: float, backlash: float,
                       dedendum: float, tip_radius: float, end_radius: float,
                       samples: int = 400) -> Tuple[np.ndarray, float, float, float]:
    """Flank 1 of the virtual spur gear of a helical gear, cut by the hob.

    ``params`` give the normal module and pressure angle (any helix angle);
    ``teeth`` is the virtual number of teeth ``z_n`` (not a whole number);
    ``shift``, ``backlash``, ``dedendum`` and ``tip_radius`` are normal factors.
    The involute is drawn up to ``end_radius``.  Returns ``(points, flank base
    angle, involute start roll, base radius)``; the points run from the root
    to ``end_radius`` on the +y side of the space centred on +x.
    """

    m_n, alpha_n, _ = normal_values(params)
    spur = replace(params, module=m_n, pressure_angle_deg=float(np.rad2deg(alpha_n)),
                   helix_angle_deg=0.0, transverse=True)
    r = m_n * teeth / 2
    rb = r * np.cos(alpha_n)
    thickness = m_n * (np.pi / 2 + 2 * shift * np.tan(alpha_n)) - backlash * m_n / np.cos(alpha_n)
    eta = (np.pi * m_n - thickness) / (2 * r)
    start = float(eta - (np.tan(alpha_n) - alpha_n))
    theta0, fillet, _, _ = rack_fillet(spur, teeth, shift, backlash, dedendum, tip_radius, start,
                                       samples)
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
