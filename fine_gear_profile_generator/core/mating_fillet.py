# -*- coding: utf-8 -*-
"""Root fillet optimised against the mating gear (issue #21, external spur pairs).

A rack or shaper cutter leaves the fillet that its tip happens to cut.  What
the root actually has to clear is the path of the *mating* tooth tip while
the pair runs.  This module finds the largest circular-arc root fillet that
stays clear of that path.

Terms and relations follow ISO 21771-1:2024:

* The fillet is a circular arc in the transverse plane, tangent to the
  involute at the root form diameter ``d_Ff`` and to the root circle
  (Annex A.2.3).  When its centre reaches the axis of symmetry of the tooth
  space the arc becomes the full root radius ``rho_f_max`` (Annex A.2.4); a
  larger arc is then still a full root radius, centred on that axis, and the
  bottom of the space rises above the nominal root circle (the root diameter
  changes, see the note to A.2.4).  The root never goes below the nominal
  root circle.
* The start of active profile ``d_Nf`` is set by the tip form diameter
  ``d_Fa`` of the mate (5.5.2); the form over dimension is
  ``c_F = (d_Nf - d_Ff) / 2`` (5.5.5).
* As Annex A.1 recommends, the clearance is verified over the whole meshing
  cycle.  The check is made with the pair moved closer by an allowance
  ``delta_a`` (centre distance ``a_w - delta_a``), with the mating tooth
  pressed against the flank being checked (the side of the backlash that
  brings its tip closest).  This covers the start of active profile as well:
  ``c_F >= 0`` holds at ``a_w - delta_a``.

The fillet is not tied to a cutting tool (moulded, sintered or EDM-cut
gears, see Annex A.1); no tool shape is derived.

Conventions are those of :mod:`.geometry_generator`: the tooth space of the
work gear is centred on the +x axis and flank 1 is the flank on the +y side,
its polar angle on the base circle being ``flank_base_angle``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from .gear_math import involute as _inv, rotate_points as _rot


class FilletNotFound(ValueError):
    """No circular-arc fillet joining the involute clears the mating gear."""


@dataclass
class ToothTip:
    """Tip region of an external gear tooth, in a frame with the tooth axis along +x.

    Attributes:
        teeth: Number of teeth.
        base_radius: Base radius ``r_b``.
        tip_radius: Tip radius ``r_a`` (as drawn, after tip shortening or topping).
        edge_radius: Tip corner radius ``rho_a`` (0 for a sharp tip).
        half_base_angle: Half tooth angle on the base circle (from the tooth
            axis to the start of the involute).
        round_angle: Angle of the tip corner round centre from the tooth axis.
        tip_form_radius: Radius where the involute ends (tip form radius,
            ``d_Fa / 2``).
    """

    teeth: int
    base_radius: float
    tip_radius: float
    edge_radius: float
    half_base_angle: float
    round_angle: float
    tip_form_radius: float

    def flank_half_angle(self, r):
        """Angle from the tooth axis to the involute flank at radius ``r``."""
        r = np.maximum(r, self.base_radius)
        return self.half_base_angle - _inv(np.arccos(self.base_radius / r))

    def flank_points(self, samples: int = 60) -> np.ndarray:
        """Points of both involute flanks from the base circle to the tip form radius."""
        r = np.linspace(self.base_radius, self.tip_form_radius, samples)
        a = self.flank_half_angle(r)
        lower = np.column_stack([r * np.cos(a), -r * np.sin(a)])
        upper = lower * np.array([1.0, -1.0])
        return np.vstack([lower, upper])

    def round_centres(self) -> np.ndarray:
        rc = self.tip_radius - self.edge_radius
        g = self.round_angle
        return rc * np.array([[np.cos(g), -np.sin(g)], [np.cos(g), np.sin(g)]])

    def clearance(self, q: np.ndarray) -> np.ndarray:
        """Distance of points ``q`` (``(..., 2)``, tooth frame) from the tooth tip region.

        Negative inside the tooth.  Only the part of the tooth above the base
        circle is modelled, which is the part that can reach the mating root.
        """

        r = np.hypot(q[..., 0], q[..., 1])
        ang = np.abs(np.arctan2(q[..., 1], q[..., 0]))
        inside = (r <= self.tip_radius) & (r >= self.base_radius) & (ang <= self.flank_half_angle(r))
        # Tip rounds (points when the tip is sharp).
        d = np.full(q.shape[:-1], np.inf)
        for c in self.round_centres():
            d = np.minimum(d, np.hypot(q[..., 0] - c[0], q[..., 1] - c[1]) - self.edge_radius)
        # The corner outside a tip round is not material.
        inside &= ~((r > self.tip_form_radius) & (ang > self.round_angle) & (d > 0))
        # Top land.
        top = ang <= self.round_angle
        d = np.where(top, np.minimum(d, np.abs(r - self.tip_radius)), d)
        # Flanks (dense points).
        fp = self.flank_points()
        for chunk in np.array_split(fp, 4):
            dd = np.hypot(q[..., None, 0] - chunk[:, 0], q[..., None, 1] - chunk[:, 1]).min(-1)
            d = np.minimum(d, dd)
        return np.where(inside, -np.abs(d), d)


@dataclass
class WorkGear:
    """The gear whose fillet is generated (flank 1 of the space on the +x axis)."""

    teeth: int
    base_radius: float
    flank_base_angle: float
    root_radius: float
    tip_form_radius: float


@dataclass
class MatingFilletResult:
    """Largest interference-free circular-arc fillet on flank 1.

    Attributes:
        centre: Centre ``Q`` of the fillet arc.
        radius: Fillet radius ``rho_f``.
        form_radius: Root form radius ``r_Ff`` (tangent point on the involute).
        form_roll: Involute roll parameter at ``r_Ff`` (``tan(alpha_Ff)``).
        root_point: Lowest point of the arc on the root circle, or on the space
            centre line for a full root radius.
        full_root_radius: ``True`` when the centre lies on the space axis (A.2.4).
        root_radius: Radius of the bottom of the space as generated (equal to
            the nominal root radius unless the full root radius raised it).
        sap_radius: Start of active profile radius ``r_Nf`` at ``a_w``.
        sap_radius_min: Start of active profile radius at ``a_w - delta_a``.
        min_clearance: Smallest distance between the fillet and the mating
            tooth at ``a_w - delta_a`` over the whole mesh.
        centre_distance: Operating centre distance ``a_w``.
        allowance: Centre distance allowance ``delta_a`` (length).
        tool_radius: Radius of the end mill the fillet has to fit (issue #41;
            0: none).
        tool_too_large: ``True`` when the tool is larger than the fillet,
            so it cannot cut it.
    """

    centre: Tuple[float, float]
    radius: float
    form_radius: float
    form_roll: float
    root_point: Tuple[float, float]
    full_root_radius: bool
    root_radius: float
    sap_radius: float
    sap_radius_min: float
    min_clearance: float
    centre_distance: float
    allowance: float
    tool_radius: float = 0.0
    tool_too_large: bool = False
    # Where the arc meets a modified flank (core.mating_fit); None: on the involute.
    form_point: Optional[Tuple[float, float]] = None
    # Angle (rad) of the corner between the arc and a modified flank; 0: they are tangent.
    corner_angle: float = 0.0

    def _foot(self) -> np.ndarray:
        if self.form_point is not None:
            return np.asarray(self.form_point)
        return _involute_point(self._rb, self._psi, self.form_roll)[0]

    @property
    def form_over_dimension(self) -> float:
        """``c_F = r_Nf - r_Ff`` at the operating centre distance (ISO 21771-1, 5.5.5)."""
        return self.sap_radius - self.form_radius

    def points(self, samples: int) -> np.ndarray:
        """Arc points from the root point to the tangent point on the involute."""
        c = np.asarray(self.centre)
        a0 = np.arctan2(self.root_point[1] - c[1], self.root_point[0] - c[0])
        f = self._foot()
        a1 = np.arctan2(f[1] - c[1], f[0] - c[0])
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        t = np.linspace(a0, a0 + d, max(int(samples), 2))
        pts = c + self.radius * np.column_stack([np.cos(t), np.sin(t)])
        pts[-1] = f
        return pts

    def arc_angles(self) -> Tuple[float, float]:
        """Counter-clockwise start and end angles of the arc (for an ``Arc`` element)."""
        c = np.asarray(self.centre)
        a0 = np.arctan2(self.root_point[1] - c[1], self.root_point[0] - c[0])
        f = self._foot()
        a1 = np.arctan2(f[1] - c[1], f[0] - c[0])
        d = (a1 - a0 + np.pi) % (2 * np.pi) - np.pi
        return (float(a0), float(a0 + d)) if d > 0 else (float(a0 + d), float(a0))


def _involute_point(rb: float, psi: float, u: float):
    """Point of flank 1 at roll parameter ``u`` and the unit normal into the space."""
    r = rb * np.sqrt(1.0 + u * u)
    ang = psi + u - np.arctan(u)
    point = r * np.array([np.cos(ang), np.sin(ang)])
    normal = np.array([np.sin(psi + u), -np.cos(psi + u)])
    return point, normal


def annex_a_form_diameter(root_diameter: float, fillet_radius: float, base_diameter: float) -> float:
    """Root form diameter of a circular-arc fillet, ISO 21771-1 Annex A, Formula (A.10)."""
    oq = root_diameter / 2 + fillet_radius
    tm = np.sqrt(oq ** 2 - (base_diameter / 2) ** 2) - fillet_radius
    return float(2 * np.hypot(tm, base_diameter / 2))


def _arc_for_roll(work: WorkGear, u: float):
    """Fillet arc tangent to flank 1 at roll ``u``: ``(rho, centre, root_point, full)``.

    Annex A.2.3 arc (tangent to the root circle) while its centre stays on the
    flank-1 side of the space axis, otherwise a full root radius centred on
    that axis (A.2.4 and beyond).
    """

    return arc_tangent(*_involute_point(work.base_radius, work.flank_base_angle, u), work.root_radius)


def arc_tangent(f: np.ndarray, n: np.ndarray, rf: float):
    """Fillet arc tangent to a flank at its point ``f`` with the unit normal ``n`` into the space,
    and to the root circle of radius ``rf``: ``(rho, centre, root_point, full)``."""

    denom = 2 * (rf - f @ n)
    rho = (f @ f - rf * rf) / denom if abs(denom) > 1e-15 else -1.0
    if rho > 0:
        c = f + rho * n
        if c[1] >= 0:
            return float(rho), c, c * rf / np.hypot(*c), False
    if n[1] >= 0:  # pragma: no cover - the normal always points towards the axis
        return -1.0, f, f, True
    rho = -f[1] / n[1]
    c = f + rho * n
    if rho <= 0:
        return -1.0, c, c, True
    return float(rho), c, np.array([c[0] - rho, 0.0]), True


class _Mesh:
    """Mating tooth positions in the work-gear frame at centre distance ``a``."""

    def __init__(self, work: WorkGear, mate: ToothTip, a: float, samples: int = 601):
        self.work, self.mate, self.a = work, mate, float(a)
        self.k = work.teeth / mate.teeth
        pitch = 2 * np.pi / work.teeth
        self.phis = np.linspace(-1.5 * pitch, 1.5 * pitch, int(samples))
        self.theta0 = self._contact_phase()
        self._build_tip_paths()

    def _build_tip_paths(self, samples: int = 6001) -> None:
        """Paths of the tip round centres and top land points (fast search)."""
        pitch = 2 * np.pi / self.work.teeth
        phis = np.linspace(-1.5 * pitch, 1.5 * pitch, samples)
        mate = self.mate
        centres = mate.round_centres()
        g = mate.round_angle
        top = mate.tip_radius * np.column_stack([np.cos(t := np.linspace(-g, g, 31)), np.sin(t)]) \
            if g > 0 else np.zeros((0, 2))
        flank = mate.flank_points(200)
        r = np.hypot(flank[:, 0], flank[:, 1])
        flank = flank[r > mate.tip_form_radius - 0.3 * (mate.tip_form_radius - mate.base_radius)]
        limit = self.work.tip_form_radius
        trees = []
        for pts, rad in ((centres, mate.edge_radius), (np.vstack([top, flank]), 0.0)):
            if not len(pts):
                continue
            cloud = self.to_work(pts, phis, self.theta0).reshape(-1, 2)
            cloud = cloud[np.hypot(cloud[:, 0], cloud[:, 1]) - rad < limit]
            if len(cloud):
                trees.append((cKDTree(cloud), rad))
        self._trees = trees

    def fast_clearance(self, p: np.ndarray) -> float:
        """Clearance of points ``p`` to the mate's tip rounds and top land over the mesh."""
        best = np.inf
        for tree, rad in self._trees:
            d, _ = tree.query(p)
            best = min(best, float(d.min()) - rad)
        return best

    def to_mate(self, p: np.ndarray, phis: np.ndarray) -> np.ndarray:
        """Work-frame points ``p`` (``(n, 2)``) in the mate tooth frame for each ``phi``.

        ``phis`` is either one row of angles for all points or one row per point.
        """
        phis = np.atleast_2d(phis)
        # world (work gear turned by phi) -> mate frame
        w = _rot(p[:, None, :], phis) - np.array([self.a, 0.0])
        return _rot(w, -(np.pi + self.theta0 - phis * self.k))

    def to_work(self, q: np.ndarray, phis: np.ndarray, theta0: float) -> np.ndarray:
        """Mate-frame points ``q`` (``(n, 2)``) in the work frame for each ``phi``."""
        w = _rot(q[:, None, :], np.pi + theta0 - phis[None, :] * self.k) + np.array([self.a, 0.0])
        return _rot(w, -phis[None, :])

    def _flank_gap(self, pts: np.ndarray, mirror: bool) -> float:
        """Largest penetration of ``pts`` (work frame) into the tooth beside flank 1 (or 2)."""
        if mirror:
            pts = pts * np.array([1.0, -1.0])
        w = self.work
        r = np.hypot(pts[..., 0], pts[..., 1])
        ang = np.arctan2(pts[..., 1], pts[..., 0])
        ok = (r > w.base_radius) & (r < w.tip_form_radius) & (ang < np.pi / w.teeth) & (ang > -np.pi / w.teeth)
        if not np.any(ok):
            return -np.inf
        rr = r[ok]
        g = (ang[ok] - w.flank_base_angle - _inv(np.arccos(w.base_radius / rr))) * rr
        return float(g.max())

    def _contact_phase(self) -> float:
        """Mate rotation that puts its flank on flank 1 of the work gear (zero gap)."""
        flank = self.mate.flank_points(80)
        phis = np.linspace(-0.6, 0.6, 61) * 2 * np.pi / self.work.teeth

        def gap(theta0):
            return self._flank_gap(self.to_work(flank, phis, theta0), mirror=False)

        span = np.pi / self.mate.teeth
        lo, hi = -span, span
        glo, ghi = gap(lo), gap(hi)
        if not (glo > 0 > ghi):
            raise ValueError("Could not place the mating gear against the flank "
                             "(mating-optimised fillet).")
        theta0 = brentq(gap, lo, hi, xtol=1e-13)
        if gap_other := self._flank_gap(self.to_work(flank, phis, theta0), mirror=True):
            if gap_other > 1e-9 * self.work.base_radius:
                raise ValueError(
                    "The centre distance allowance of the mating-optimised fillet is too large: "
                    "at a_w - allowance the teeth jam (no backlash left). Reduce the allowance."
                )
        return float(theta0)

    def clearance(self, p: np.ndarray) -> float:
        """Smallest clearance of work-frame points ``p`` to the mating tooth over the mesh."""
        d = self.mate.clearance(self.to_mate(p, self.phis))  # (n, k)
        # Refine around the closest position of each point.
        step = self.phis[1] - self.phis[0]
        centre = self.phis[d.argmin(axis=1)]
        fine = centre[:, None] + np.linspace(-step, step, 21)[None, :]
        return float(min(d.min(), self.mate.clearance(self.to_mate(p, fine)).min()))


def _sap_radius(work: WorkGear, mate: ToothTip, a: float) -> float:
    """Start of active profile radius of the work gear at centre distance ``a``."""
    rb1, rb2 = work.base_radius, mate.base_radius
    alpha = np.arccos((rb1 + rb2) / a)
    roll = a * np.sin(alpha) - np.sqrt(max(mate.tip_form_radius ** 2 - rb2 ** 2, 0.0))
    return float(np.hypot(rb1, max(roll, 0.0))), float(roll)


_NO_ARC = ("no circular-arc fillet tangent to the involute at or above the base circle clears "
           "the mating tip at a_w - allowance")


def optimise_fillet(work: WorkGear, mate: ToothTip, centre_distance: float,
                    allowance: float, arc_samples: int = 200,
                    tool_radius: float = 0.0) -> MatingFilletResult:
    """Largest circular-arc fillet on flank 1 that clears the mating tooth.

    Args:
        work: The gear that gets the fillet (external).
        mate: Tip of the mating gear (external).
        centre_distance: Operating centre distance ``a_w`` (positive).
        allowance: Centre distance allowance ``delta_a`` (length, ``>= 0``).
        arc_samples: Points per candidate arc used for the clearance check.
        tool_radius: Radius of a ball end mill the fillet has to fit (issue
            #41, hard milling on a machining centre; 0: no limit).  The
            fillet is not changed; ``tool_too_large`` says whether the tool
            is larger than it.

    Raises:
        FilletNotFound: If no arc clears the mating tooth.
        ValueError: If the allowance leaves no backlash (the teeth jam).
    """

    if allowance < 0:
        raise ValueError("The centre distance allowance must not be negative.")
    a = float(centre_distance) - float(allowance)
    if a <= work.base_radius + mate.base_radius:
        raise ValueError("The centre distance allowance is larger than the centre distance permits.")
    r_sap, _ = _sap_radius(work, mate, float(centre_distance))
    r_sap_min, roll_min = _sap_radius(work, mate, a)
    if roll_min <= 0:
        raise FilletNotFound(
            "the mating tip reaches the base circle at a_w - allowance, so no involute is left "
            "for a fillet to join"
        )
    u_max = roll_min / work.base_radius
    mesh = _Mesh(work, mate, a)

    def feasible(u, exact=False):
        rho, c, root, full = _arc_for_roll(work, u)
        if rho <= 0:
            return False
        pts = _build(u, rho, c, root, full, 0.0).points(arc_samples)[:-1]
        if exact:  # allow for rounding at the contact found by the fast search
            return mesh.clearance(pts) >= -1e-6 * work.base_radius
        return mesh.fast_clearance(pts) >= 0.0

    def _build(u, rho, c, root, full, cl):
        res = MatingFilletResult(
            centre=(float(c[0]), float(c[1])), radius=float(rho),
            form_radius=float(work.base_radius * np.sqrt(1 + u * u)), form_roll=float(u),
            root_point=(float(root[0]), float(root[1])), full_root_radius=bool(full),
            root_radius=float(np.hypot(*root)), sap_radius=r_sap, sap_radius_min=r_sap_min,
            min_clearance=float(cl), centre_distance=float(centre_distance), allowance=float(allowance),
        )
        res._rb, res._psi = work.base_radius, work.flank_base_angle
        return res

    # The arc grows with u; scan, then bisect at the last feasible step.
    us = np.linspace(0.0, u_max, 41)
    ok = [feasible(u) for u in us]
    good = [i for i, flag in enumerate(ok) if flag]
    if not good:
        raise FilletNotFound(_NO_ARC)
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
    # Confirm with the full tooth outline (flanks included); step back if needed.
    lower = us[i - 1] if i > 0 else 0.0
    if not feasible(u, exact=True):
        lo, hi = lower, u
        if not feasible(lo, exact=True):
            raise FilletNotFound(_NO_ARC)
        for _ in range(20):
            mid = 0.5 * (lo + hi)
            if feasible(mid, exact=True):
                lo = mid
            else:
                hi = mid
        u = lo
    rho, c, root, full = _arc_for_roll(work, u)
    res = _build(u, rho, c, root, full, 0.0)
    if tool_radius > 0:
        # A ball end mill cuts the fillet only if it is no larger than the fillet
        # (issue #41).  A larger arc tangent higher on the involute comes closer to
        # the mating tip, and one tangent lower does not fit the narrower space
        # (the free fillet is mostly a full root radius already).
        res.tool_radius = float(tool_radius)
        res.tool_too_large = bool(rho < tool_radius)
    res.min_clearance = mesh.clearance(res.points(arc_samples)[:-1])
    return res

