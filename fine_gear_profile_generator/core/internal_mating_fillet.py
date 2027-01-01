# -*- coding: utf-8 -*-
"""Root fillet optimised against the mating gear, internal gear pairs.

This is the internal-pair counterpart of :mod:`.mating_fillet` (issue #21)
and uses the same model: the fillet is a circular arc tangent to the involute
at the root form diameter and to the root circle (ISO 21771-1:2024,
Annex A.2.3), or a full root radius once its centre reaches the axis of the
tooth space (A.2.4); it is the largest such arc that clears the mating tooth
over the whole mesh (Annex A.1), with the pair moved an allowance ``delta_a``
deeper into mesh.

What is different in an internal pair:

* The pinion and the ring turn the same way, ``d(beta)/d(phi) = +z_work/z_mate``,
  and the ring centre lies on the same side of the pitch point as the pinion
  centre, ``a_w = (r_b,ring - r_b,pinion) / cos(alpha_w)``.
* The teeth go deeper into mesh when the centre distance *grows* (the pinion
  moves towards the ring rim), so the clearance is checked at
  ``a_w + delta_a`` (for an external pair at ``a_w - delta_a``).
* The start of active profile of the pinion is set by the ring tip (inner
  circle): ``g = sqrt(r_Fa,ring^2 - r_b,ring^2) - a_w sin(alpha_w)``; that of the
  ring by the pinion tip: ``g = a_w sin(alpha_w) + sqrt(r_Fa,pinion^2 - r_b,pinion^2)``
  (ISO 21771-1, 5.5.2, with the signed internal-pair convention).
* The ring root fillet lies on its *outer* circle.  The arc is tangent to the
  ring flank and, from inside, to the root circle; a full root radius larger
  than the A.2.4 one makes the tooth space shallower (the root circle moves
  inwards).

Frames follow FGPG.  A pinion (external work gear) uses the frame of
:mod:`.mating_fillet`: tooth space on +x, flank 1 on the +y side.  An internal
gear is drawn through its complement (see
:func:`gear_math.handle_internal_gear_parameters`); its fillet is returned in
that complement frame, where the complement's tooth (the ring's space) is
centred at ``pi/N`` and the fillet is the complement's tip round on flank 1.
The ring tooth of a mating ring is given by its drawn outline in the same
complement frame (the complement's space, centred on +x).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from matplotlib.path import Path as _Polygon
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .mating_fillet import (
    _NO_ARC,
    FilletNotFound,
    MatingFilletResult,
    ToothTip,
    WorkGear,
    _arc_for_roll,
    _inv,
    _involute_point,
    _rot,
)


# ---------------------------------------------------------------------------
# The mating ring tooth (for a pinion fillet)
# ---------------------------------------------------------------------------


class RingTooth:
    """Tooth of an internal gear, ring centre at the origin, tooth axis along +x.

    The tooth is described by its drawn outline (the complement's space in the
    complement frame, sampled from one space centre to the other).  Only the
    part inside ``clip_radius`` is kept: it is the part that can reach the
    pinion root.

    Args:
        teeth: Number of ring teeth (positive).
        base_radius: Ring base radius.
        flank_base_angle: Polar angle of the ring flank on the base circle (the
            complement's ``involute_start_angle``); the flank on the +y side is
            at ``flank_base_angle + inv(alpha_r)``.
        tip_form_radius: Radius where the ring involute ends towards its tip
            (inner circle).
        outline: ``(n, 2)`` ordered points of the outline (both sides).
        clip_radius: Outer radius of the modelled part.
    """

    def __init__(self, teeth: int, base_radius: float, flank_base_angle: float,
                 tip_form_radius: float, outline: np.ndarray, clip_radius: float):
        self.teeth = int(teeth)
        self.base_radius = float(base_radius)
        self.flank_base_angle = float(flank_base_angle)
        self.tip_form_radius = float(tip_form_radius)
        self.clip_radius = float(clip_radius)
        pts = np.asarray(outline, dtype=float)
        r = np.hypot(pts[:, 0], pts[:, 1])
        if r.max() <= clip_radius:  # pragma: no cover - the outline reaches the ring root
            raise ValueError("the ring outline does not reach the clip radius")
        self.tip_radius = float(r.min())
        keep = np.where(r <= clip_radius)[0]
        part = pts[keep.min():keep.max() + 1]
        # Close with the arc at the clip radius on the ring rim side.
        a0 = np.arctan2(part[0, 1], part[0, 0])
        a1 = np.arctan2(part[-1, 1], part[-1, 0])
        # The outline runs from -pi/N to +pi/N; the cap goes back through the tooth axis.
        t = np.linspace(a1, a0, 40)[1:-1]
        cap = clip_radius * 1.001 * np.column_stack([np.cos(t), np.sin(t)])
        self._polygon = _Polygon(np.vstack([part, cap, part[:1]]), closed=True)
        # Dense boundary for distances (linear between the outline points).
        seg = np.diff(part, axis=0)
        length = np.hypot(seg[:, 0], seg[:, 1])
        step = max(length.sum() / 6000.0, 1e-9)
        dense = [part[:1]]
        for p, d, n in zip(part[:-1], seg, np.maximum(np.ceil(length / step), 1).astype(int), strict=True):
            dense.append(p + d * (np.arange(1, n + 1) / n)[:, None])
        self._tree = cKDTree(np.vstack(dense))

    def flank_points(self, samples: int = 60) -> np.ndarray:
        """Points of both ring flanks from the tip form radius to the clip radius."""
        r = np.linspace(max(self.tip_form_radius, self.base_radius), self.clip_radius, samples)
        a = self.flank_base_angle + _inv(np.arccos(self.base_radius / r))
        upper = np.column_stack([r * np.cos(a), r * np.sin(a)])
        return np.vstack([upper * np.array([1.0, -1.0]), upper])

    def inside(self, q: np.ndarray) -> np.ndarray:
        """``True`` for points ``q`` (``(n, 2)``, ring frame) inside the tooth or the rim."""
        r = np.hypot(q[:, 0], q[:, 1])
        result = r > self.clip_radius  # the ring rim
        sel = np.where((r >= self.tip_radius) & (r <= self.clip_radius))[0]
        if sel.size:
            result[sel] = self._polygon.contains_points(q[sel])
        return result

    def near(self, q: np.ndarray) -> np.ndarray:
        """Points that can lie within ``margin`` of the tooth (the others are farther)."""
        return np.hypot(q[:, 0], q[:, 1]) > self.tip_radius - self.margin

    @property
    def margin(self) -> float:
        return self.clip_radius - self.tip_radius

    def clearance(self, q: np.ndarray) -> np.ndarray:
        """Distance of points ``q`` (``(..., 2)``, ring frame) from the tooth; negative inside."""
        flat = q.reshape(-1, 2)
        bound = 0.1 * self.margin
        d, _ = self._tree.query(flat, distance_upper_bound=bound)
        d = np.minimum(d, bound)
        return np.where(self.inside(flat), -d, d).reshape(q.shape[:-1])


class _PinionTip:
    """A :class:`~.mating_fillet.ToothTip` with a fast inside test and a fast distance."""

    def __init__(self, tip: ToothTip):
        self.tip = tip
        self.teeth, self.tip_radius = tip.teeth, tip.tip_radius
        self.base_radius, self.tip_form_radius = tip.base_radius, tip.tip_form_radius
        pts = [tip.flank_points(3000)]
        g = tip.round_angle
        if g > 0:
            t = np.linspace(-g, g, 400)
            pts.append(tip.tip_radius * np.column_stack([np.cos(t), np.sin(t)]))
        if tip.edge_radius > 0:
            t = np.linspace(0, 2 * np.pi, 1200, endpoint=False)
            for c in tip.round_centres():
                ring = c + tip.edge_radius * np.column_stack([np.cos(t), np.sin(t)])
                rr = np.hypot(ring[:, 0], ring[:, 1])
                pts.append(ring[rr >= tip.tip_form_radius - 1e-12])
        self._tree = cKDTree(np.vstack(pts))

    @property
    def margin(self) -> float:
        return self.tip_radius - self.base_radius

    def flank_points(self, samples: int = 60) -> np.ndarray:
        return self.tip.flank_points(samples)

    def near(self, q: np.ndarray) -> np.ndarray:
        return np.hypot(q[:, 0], q[:, 1]) < self.tip_radius + self.margin

    def inside(self, q: np.ndarray) -> np.ndarray:
        tip = self.tip
        r = np.hypot(q[:, 0], q[:, 1])
        ang = np.abs(np.arctan2(q[:, 1], q[:, 0]))
        result = (r <= tip.tip_radius) & (r >= tip.base_radius) & (ang <= tip.flank_half_angle(r))
        if tip.edge_radius > 0:
            d = np.full(len(q), np.inf)
            for c in tip.round_centres():
                d = np.minimum(d, np.hypot(q[:, 0] - c[0], q[:, 1] - c[1]) - tip.edge_radius)
            result &= ~((r > tip.tip_form_radius) & (ang > tip.round_angle) & (d > 0))
        return result

    def clearance(self, q: np.ndarray) -> np.ndarray:
        flat = q.reshape(-1, 2)
        bound = 0.1 * self.margin
        d, _ = self._tree.query(flat, distance_upper_bound=bound)
        d = np.minimum(d, bound)
        return np.where(self.inside(flat), -d, d).reshape(q.shape[:-1])


def ring_outline_half(elements, samples_per_arc: int = 200) -> np.ndarray:
    """Ordered points of the +y half of a drawn tooth outline (x axis to tooth centre).

    ``elements`` are those of a :class:`~.models.StructuredToothProfile`: the
    elements of the +y side (root arc, fillet, flank, tip round, tip arc) are
    taken in their order, each run head to tail (the ring's tip round is a clockwise arc).
    """

    from .models import Arc, Spline

    parts = []
    for el in elements:
        if isinstance(el, Spline):
            v = np.asarray(el.vertices, dtype=float)
            if np.mean(v[:, 1]) > 0:
                parts.append(v)
        elif isinstance(el, Arc):
            t = np.linspace(el.start_angle, el.end_angle, samples_per_arc)
            v = np.asarray(el.center) + el.radius * np.column_stack([np.cos(t), np.sin(t)])
            if np.mean(v[:, 1]) > 0:
                parts.append(v)
    if not parts:  # pragma: no cover - defensive
        raise ValueError("the ring outline is empty")
    half = parts[0] if abs(parts[0][0, 1]) <= abs(parts[0][-1, 1]) else parts[0][::-1]
    for p in parts[1:]:
        if np.hypot(*(p[-1] - half[-1])) < np.hypot(*(p[0] - half[-1])):
            p = p[::-1]
        half = np.vstack([half, p[1:]])
    return half


# ---------------------------------------------------------------------------
# Kinematics of an internal mesh
# ---------------------------------------------------------------------------


@dataclass
class _Side:
    """The work gear's flank 1 in the mesh frame: where its tooth begins."""

    teeth: int
    r_lo: float
    r_hi: float
    flank_angle: Callable[[np.ndarray], np.ndarray]

    def gap(self, pts: np.ndarray, mirror: bool) -> float:
        """Largest penetration of ``pts`` into the tooth beside flank 1 (or 2)."""
        if mirror:
            pts = pts * np.array([1.0, -1.0])
        r = np.hypot(pts[..., 0], pts[..., 1])
        ang = np.arctan2(pts[..., 1], pts[..., 0])
        ok = (r > self.r_lo) & (r < self.r_hi) & (np.abs(ang) < np.pi / self.teeth)
        if not np.any(ok):
            return -np.inf
        return float(((ang[ok] - self.flank_angle(r[ok])) * r[ok]).max())


class _InternalMesh:
    """The mating tooth over the mesh, seen in the work frame (internal pair).

    The work gear turns by ``phi`` about the origin; the mate's centre is at
    ``centre`` and its tooth frame is turned by ``offset + theta0 + k phi``.
    """

    def __init__(self, side: _Side, mate, a_centre: np.ndarray, offset: float, k: float,
                 axis_point: np.ndarray, reach: Callable[[np.ndarray], np.ndarray]):
        self.side, self.mate = side, mate
        self.centre = np.asarray(a_centre, dtype=float)
        self.offset, self.k = float(offset), float(k)
        self.theta0 = 0.0
        pitch = 2 * np.pi / side.teeth
        # Work rotation range while the mate tooth is in this tooth space.
        wide = np.linspace(-np.pi, np.pi, 40001)
        inside = reach(self.to_work(np.atleast_2d(axis_point), wide)[0])
        i0 = int(np.argmin(np.abs(wide)))
        if not inside[i0]:
            raise ValueError("the mating tooth does not enter the tooth space "
                             "(mating-optimised fillet)")
        lo = i0
        while lo > 0 and inside[lo - 1]:
            lo -= 1
        hi = i0
        while hi < len(wide) - 1 and inside[hi + 1]:
            hi += 1
        lo_phi, hi_phi = wide[lo] - 0.5 * pitch, wide[hi] + 0.5 * pitch
        count = int(np.clip((hi_phi - lo_phi) / pitch * 200, 401, 2001))
        self.phis = np.linspace(lo_phi, hi_phi, count)
        self.coarse = np.linspace(lo_phi, hi_phi, max(count // 3, 201))
        self.theta0 = self._contact_phase()

    def to_mate(self, p: np.ndarray, phis: np.ndarray) -> np.ndarray:
        phis = np.atleast_2d(phis)
        w = _rot(p[:, None, :], phis) - self.centre
        return _rot(w, -(self.offset + self.theta0 + self.k * phis))

    def to_work(self, q: np.ndarray, phis: np.ndarray, theta0: Optional[float] = None) -> np.ndarray:
        t0 = self.theta0 if theta0 is None else theta0
        w = _rot(q[:, None, :], self.offset + t0 + self.k * phis[None, :]) + self.centre
        return _rot(w, -phis[None, :])

    def _contact_phase(self) -> float:
        """Mate rotation that puts its flank on flank 1 of the work gear (zero gap)."""
        flank = self.mate.flank_points(80)
        pitch = 2 * np.pi / self.side.teeth
        phis = np.linspace(-0.6, 0.6, 61) * pitch
        big = 10.0 * self.side.r_hi

        def gap(theta0, mirror=False):
            g = self.side.gap(self.to_work(flank, phis, theta0), mirror)
            return -big if g == -np.inf else g

        span = np.pi / self.mate.teeth
        grid = np.linspace(-span, span, 81)
        values = np.array([gap(t) for t in grid])
        roots = []
        for i in range(len(grid) - 1):
            if values[i] * values[i + 1] < 0 and abs(values[i]) < big and abs(values[i + 1]) < big:
                t = brentq(gap, grid[i], grid[i + 1], xtol=1e-13)
                if abs(gap(t)) < 1e-7 * self.side.r_hi:
                    roots.append(t)
        roots = [t for t in roots if gap(t, mirror=True) <= 1e-9 * self.side.r_hi]
        if not roots:
            # Either no placement exists, or every placement leaves the other
            # flank penetrating: the teeth jam.
            if any(abs(v) < big for v in values):
                raise ValueError(
                    "The centre distance allowance of the mating-optimised fillet is too large: "
                    "at a_w + allowance the teeth of the internal pair jam (no backlash left). "
                    "Reduce the allowance.")
            raise ValueError("Could not place the mating gear against the flank "
                             "(mating-optimised fillet).")
        return float(min(roots, key=abs))

    def _distances(self, q: np.ndarray) -> np.ndarray:
        """Clearance of mate-frame points ``q`` (``(n, k, 2)``); far points get ``margin``."""
        flat = q.reshape(-1, 2)
        out = np.full(len(flat), self.mate.margin)
        near = np.where(self.mate.near(flat))[0]
        if near.size:
            out[near] = self.mate.clearance(flat[near])
        return out.reshape(q.shape[:-1])

    def interferes(self, p: np.ndarray) -> bool:
        """Fast test: does any work-frame point ``p`` enter the mating tooth (coarse mesh)?"""
        flat = self.to_mate(p, self.coarse).reshape(-1, 2)
        near = flat[self.mate.near(flat)]
        return bool(near.size and self.mate.inside(near).any())

    def clearance(self, p: np.ndarray) -> float:
        """Smallest clearance of work-frame points ``p`` to the mating tooth over the mesh."""
        d = self._distances(self.to_mate(p, self.phis))
        step = self.phis[1] - self.phis[0]
        centre = self.phis[d.argmin(axis=1)]
        fine = centre[:, None] + np.linspace(-step, step, 21)[None, :]
        return float(min(d.min(), self._distances(self.to_mate(p, fine)).min()))


# ---------------------------------------------------------------------------
# Pinion (external work gear) meshing with a ring
# ---------------------------------------------------------------------------


def _pinion_sap(rb1: float, rb2: float, ring_tip_form: float, a: float):
    """Start of active profile of the pinion in the ring at centre distance ``a``."""
    alpha = np.arccos((rb2 - rb1) / a)
    roll = np.sqrt(max(ring_tip_form ** 2 - rb2 ** 2, 0.0)) - a * np.sin(alpha)
    return float(np.hypot(rb1, max(roll, 0.0))), float(roll)


def optimise_pinion_fillet(work: WorkGear, ring: RingTooth, centre_distance: float,
                           allowance: float, arc_samples: int = 200) -> MatingFilletResult:
    """Largest circular-arc fillet on flank 1 of a pinion that clears the mating ring tooth.

    Args:
        work: The pinion (external gear).
        ring: The mating ring tooth (see :class:`RingTooth`).
        centre_distance: Operating centre distance ``a_w`` (positive).
        allowance: Centre distance allowance ``delta_a`` (length, ``>= 0``); the
            check is made at ``a_w + delta_a``.

    Raises:
        FilletNotFound: If no arc clears the ring tooth.
        ValueError: If the allowance leaves no backlash (the teeth jam).
    """

    if allowance < 0:
        raise ValueError("The centre distance allowance must not be negative.")
    a_w = float(centre_distance)
    a = a_w + float(allowance)
    rb1, rb2 = work.base_radius, ring.base_radius
    if a * 0.999999 <= rb2 - rb1:  # pragma: no cover - a_w > rb2 - rb1 always
        raise ValueError("The centre distance is too small for an internal pair.")
    r_sap, _ = _pinion_sap(rb1, rb2, ring.tip_form_radius, a_w)
    r_sap_min, roll_min = _pinion_sap(rb1, rb2, ring.tip_form_radius, a)
    if roll_min <= 0:
        raise FilletNotFound(
            "the ring tip reaches the pinion base circle at a_w + allowance, so no involute is "
            "left for a fillet to join")
    u_max = roll_min / rb1
    side = _Side(work.teeth, rb1, work.tip_form_radius,
                 lambda r: work.flank_base_angle + _inv(np.arccos(rb1 / r)))
    k = work.teeth / ring.teeth
    mesh = _InternalMesh(side, ring, np.array([-a, 0.0]), 0.0, k,
                         axis_point=np.array([ring.tip_radius, 0.0]),
                         reach=lambda p: np.hypot(p[:, 0], p[:, 1]) < work.tip_form_radius)

    def build(u):
        rho, c, root, full = _arc_for_roll(work, u)
        res = MatingFilletResult(
            centre=(float(c[0]), float(c[1])), radius=float(rho),
            form_radius=float(rb1 * np.sqrt(1 + u * u)), form_roll=float(u),
            root_point=(float(root[0]), float(root[1])), full_root_radius=bool(full),
            root_radius=float(np.hypot(*root)), sap_radius=r_sap, sap_radius_min=r_sap_min,
            min_clearance=0.0, centre_distance=a_w, allowance=float(allowance),
        )
        res._rb, res._psi = rb1, work.flank_base_angle
        return res, rho

    def feasible(u, exact=False):
        res, rho = build(u)
        if rho <= 0:
            return False
        if not exact:
            return not mesh.interferes(res.points(60)[:-1])
        return mesh.clearance(res.points(arc_samples)[:-1]) >= -1e-6 * rb1

    u = _largest(feasible, 0.0, u_max)
    res, _ = build(u)
    res.min_clearance = mesh.clearance(res.points(arc_samples)[:-1])
    return res


# ---------------------------------------------------------------------------
# Ring (internal work gear) meshing with a pinion
# ---------------------------------------------------------------------------


def _ring_sap(rb1: float, rb2: float, pinion_tip_form: float, a: float):
    """Start of active profile of the ring (towards its root) at centre distance ``a``."""
    alpha = np.arccos((rb2 - rb1) / a)
    roll = a * np.sin(alpha) + np.sqrt(max(pinion_tip_form ** 2 - rb1 ** 2, 0.0))
    return float(np.hypot(rb2, roll)), float(roll)


@dataclass
class RingWork:
    """The ring whose root fillet is generated, given by its complement values.

    Attributes:
        teeth: Number of ring teeth ``N`` (positive).
        base_radius: Base radius.
        flank_base_angle: ``involute_start_angle`` of the complement (polar
            angle of the complement's flank 1 on the base circle).
        root_radius: Ring root radius (outer circle, the complement's tip circle).
        tip_form_radius: Radius where the ring involute ends towards its tip
            (inner circle).
    """

    teeth: int
    base_radius: float
    flank_base_angle: float
    root_radius: float
    tip_form_radius: float


def _reflect(points: np.ndarray, teeth: int) -> np.ndarray:
    """Local frame (ring space on +x, flank on +y) <-> complement frame (an involution)."""
    c, s = np.cos(np.pi / teeth), np.sin(np.pi / teeth)
    m = np.array([[c, s], [s, -c]])
    return np.asarray(points) @ m.T


def _ring_arc_for_roll(work: RingWork, u: float):
    """Ring root fillet tangent to the ring flank at roll ``u`` (local frame).

    Returns ``(rho, centre, root_point, full)``; the arc is tangent from inside to
    the root circle, or is a full root radius centred on the space axis.
    """

    f_c, n_c = _involute_point(work.base_radius, work.flank_base_angle, u)
    return ring_arc_tangent(_reflect(f_c, work.teeth), _reflect(n_c, work.teeth), work.root_radius)


def ring_arc_tangent(f: np.ndarray, n: np.ndarray, R: float):
    """Ring root fillet tangent to a flank at its point ``f`` (local frame) with the unit normal
    ``n`` into the ring tooth, and to the root circle of radius ``R`` from inside."""

    m = -n  # into the ring space
    denom = 2 * (f @ m + R)
    rho = (R * R - f @ f) / denom if abs(denom) > 1e-15 else -1.0
    if rho > 0:
        c = f + rho * m
        if c[1] >= 0:
            return float(rho), c, c * R / np.hypot(*c), False
    if m[1] >= 0:  # pragma: no cover - the normal points towards the axis
        return -1.0, f, f, True
    rho = -f[1] / m[1]
    c = f + rho * m
    if rho <= 0:  # pragma: no cover - defensive
        return -1.0, c, c, True
    return float(rho), c, np.array([c[0] + rho, 0.0]), True


def optimise_ring_fillet(work: RingWork, pinion: ToothTip, centre_distance: float,
                         allowance: float, arc_samples: int = 200) -> MatingFilletResult:
    """Largest circular-arc root fillet of a ring gear that clears the mating pinion tooth.

    The result is in the complement frame (see the module docstring); its
    ``points()`` run from the root point to the tangent point on the involute.

    Raises:
        FilletNotFound: If no arc clears the pinion tooth.
        ValueError: If the allowance leaves no backlash (the teeth jam).
    """

    if allowance < 0:
        raise ValueError("The centre distance allowance must not be negative.")
    a_w = float(centre_distance)
    a = a_w + float(allowance)
    rb1, rb2, N = pinion.base_radius, work.base_radius, work.teeth
    R = work.root_radius
    r_sap, _ = _ring_sap(rb1, rb2, pinion.tip_form_radius, a_w)
    r_sap_min, roll_min = _ring_sap(rb1, rb2, pinion.tip_form_radius, a)
    if r_sap_min >= R:
        raise FilletNotFound("the pinion tip reaches the ring root circle at a_w + allowance")
    u_min = roll_min / rb2
    u_root = np.sqrt((R / rb2) ** 2 - 1.0)
    eta = np.pi / N - work.flank_base_angle
    side = _Side(N, work.tip_form_radius, R, lambda r: eta - _inv(np.arccos(rb2 / r)))
    k = N / pinion.teeth
    mesh = _InternalMesh(side, _PinionTip(pinion), np.array([a, 0.0]), 0.0, k,
                         axis_point=np.array([pinion.tip_radius, 0.0]),
                         reach=lambda p: np.hypot(p[:, 0], p[:, 1]) > work.tip_form_radius)

    def build(u):
        rho, c, root, full = _ring_arc_for_roll(work, u)
        c_c, root_c = _reflect(c, N), _reflect(root, N)
        res = MatingFilletResult(
            centre=(float(c_c[0]), float(c_c[1])), radius=float(rho),
            form_radius=float(rb2 * np.sqrt(1 + u * u)), form_roll=float(u),
            root_point=(float(root_c[0]), float(root_c[1])), full_root_radius=bool(full),
            root_radius=float(np.hypot(*root)), sap_radius=r_sap, sap_radius_min=r_sap_min,
            min_clearance=0.0, centre_distance=a_w, allowance=float(allowance),
        )
        res._rb, res._psi = rb2, work.flank_base_angle
        return res, rho

    def local_points(res, samples):
        return _reflect(res.points(samples), N)

    def feasible(u, exact=False):
        res, rho = build(u)
        if rho <= 0:
            return False
        if not exact:
            return not mesh.interferes(local_points(res, 60)[:-1])
        return mesh.clearance(local_points(res, arc_samples)[:-1]) >= -1e-6 * rb2

    # The arc grows as the tangent point moves away from the root (smaller u).
    u = _largest(lambda t, exact=False: feasible(u_root - t, exact), 0.0, u_root - u_min)
    u = u_root - u
    res, _ = build(u)
    res.min_clearance = mesh.clearance(local_points(res, arc_samples)[:-1])
    return res


def _largest(feasible, lo_u: float, hi_u: float) -> float:
    """Largest parameter in ``[lo_u, hi_u]`` whose arc clears (the arc grows with it)."""
    us = np.linspace(lo_u, hi_u, 41)
    ok = [feasible(u) for u in us]
    good = [i for i, flag in enumerate(ok) if flag]
    if not good:
        raise FilletNotFound(_NO_ARC.replace("a_w - allowance", "a_w + allowance"))
    i = max(good)
    if i == len(us) - 1:
        u = us[-1]
    else:
        lo, hi = us[i], us[i + 1]
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if feasible(mid):
                lo = mid
            else:
                hi = mid
        u = lo
    if not feasible(u, exact=True):
        # Step back over the scan points until the full check passes.
        j = i - 1
        while j >= 0 and not (ok[j] and feasible(us[j], exact=True)):
            j -= 1
        if j < 0:
            raise FilletNotFound(_NO_ARC.replace("a_w - allowance", "a_w + allowance"))
        lo, hi = us[j], u
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if feasible(mid, exact=True):
                lo = mid
            else:
                hi = mid
        u = lo
    return float(u)
