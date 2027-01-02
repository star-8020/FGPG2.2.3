# -*- coding: utf-8 -*-
"""Mating-optimised root fillets of gears with profile modifications or a tip chamfer.

:mod:`.mating_fillet` and :mod:`.internal_mating_fillet` fit the largest circular-arc root
fillet of an unmodified involute flank (ISO 21771-1:2024, Annex A.2.3, A.2.4) against the
mate's tooth.  This module does the same for the teeth **as drawn**, when either gear has a
profile modification (tip or root relief, slope, crowning; 8.3.2 to 8.3.4) or a tip chamfer
(8.2.2):

* The arc is tangent to the *modified* flank at the root form diameter ``d_Ff`` and to the
  root circle (or centred on the axis of the space, the full root radius), so the fillet
  meets the flank without a corner.  Close to the base circle of a small gear a slope
  modification turns the flank's tangent by degrees, and no such arc may clear the mate;
  then the arc is tangent to the involute there, as the other root fillets are, and meets
  the modified flank at a corner.
* The mating tooth has its modified flanks, its tip chamfer and its tip round.
* The pair runs at the centre distance ``a_w - delta_a`` (``a_w + delta_a`` for an internal
  pair), and in every position of the mesh the mating tooth lies against the flank being
  checked.  Modified flanks do not touch all along the line of action, so that position
  (the transmission error of the unloaded pair) is found for each angle of rotation, over
  all tooth pairs that can touch.

The amounts of a modification are given at ``d_Ff`` and ``d_Fa``, and ``d_Ff`` follows from the
fillet, which follows from the mate's tooth, so the two gears are solved in turn until
neither changes (a few rounds; the coupling is weak).

Frames: a gear is described in the frame it is drawn in (space centred on +x, a ring through
its complement).  For the fit the space of the work gear and the tooth of its mate are
centred on +x, each given by the half angle of its +y boundary over the roll length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .internal_mating_fillet import _pinion_sap, _reflect, _ring_sap, ring_arc_tangent
from .mating_fillet import _NO_ARC, FilletNotFound, MatingFilletResult, _involute_point, arc_tangent
from .profile_relief import ProfileRelief

# Positions of the mesh per pitch at which the contact of the modified flanks is found, and
# at which the mating tooth is set against the fillet.
CONTACT_STEPS = 240
SWEEP_STEPS = 1200
# Points of a flank, and of the curves at the tip, of the mating tooth.
FLANK_POINTS = 700
# How far (x base radius) the mating tooth may reach past the fillet: rounding error.
TOLERANCE = 1e-7


@dataclass
class FitGear:
    """One gear of the pair as the fit needs it (drawn frame, lengths in mm).

    Attributes:
        teeth, internal, base_radius, start_angle: tooth number (positive), ring or not, base
            radius and polar angle of the involute on the base circle.
        root_radius: nominal root circle.
        tip_radius: tip circle.
        tip_roll: roll ``tan(alpha)`` at the tip form diameter ``d_Fa``.
        relief_at: the modification of the flank for a root form roll, or ``None``.
        tip_points: points of the tip (chamfer, round, half of the top land) after the end of
            the flank, for a root form roll, and the roll where the drawn flank ends.
    """

    teeth: int
    internal: bool
    base_radius: float
    start_angle: float
    root_radius: float
    tip_radius: float
    tip_roll: float
    relief_at: Callable[[float], Optional[ProfileRelief]]
    tip_points: Callable[[float], tuple]

    @property
    def tip_form_radius(self) -> float:
        return float(self.base_radius * np.hypot(1.0, self.tip_roll))

    def polar(self, rho, relief: Optional[ProfileRelief]):
        """Polar angle of the drawn flank; past its ends the modification stays as it is there."""

        t = np.asarray(rho, dtype=float) / self.base_radius
        out = self.start_angle + t - np.arctan(t)
        if relief is None:
            return out
        ends = sorted((relief.root_end, relief.tip_end))
        return out + relief.turn(np.clip(rho, *ends))

    def space(self, rho, relief):
        """Half angle of the tooth space at the roll length ``rho``."""

        angle = self.polar(rho, relief)
        return np.pi / self.teeth - angle if self.internal else angle

    def tooth(self, root_roll: float) -> np.ndarray:
        """Points of the +y half of a tooth centred on +x, from its flank to its tip."""

        relief = self.relief_at(root_roll)
        tip, end = self.tip_points(root_roll)
        # From the base circle of an external tooth, the root form circle of a ring's.
        first = self.base_radius * root_roll if self.internal else 0.0
        rho = np.linspace(first, self.base_radius * end, FLANK_POINTS)
        angle = self.polar(rho, relief)
        radius = np.hypot(self.base_radius, rho)
        flank = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
        points = np.vstack([flank, tip]) if len(tip) else flank
        return points if self.internal else _reflect(points, self.teeth)

    def motion_about(self, work: "FitGear", a: float) -> "_Motion":
        """How this gear moves as the mate of ``work`` at the centre distance ``a``."""

        return _Motion(work, self, a)

    def nearest(self, work: "FitGear") -> float:
        """The centre distance that leaves no mesh with the external gear ``work``."""

        return work.base_radius + self.base_radius

    def start_of_contact(self, work: "FitGear", a: float) -> Tuple[float, float]:
        """Radius of the start of active profile ``d_Nf / 2`` of ``work`` in mesh with this gear at the
        centre distance ``a``, and the roll length there."""

        rb1, rb2, tip = work.base_radius, self.base_radius, self.tip_form_radius
        if work.internal:
            return _ring_sap(rb2, rb1, tip, a)
        if self.internal:
            return _pinion_sap(rb1, rb2, tip, a)
        roll = a * np.sin(np.arccos((rb1 + rb2) / a)) - np.sqrt(max(tip ** 2 - rb2 ** 2, 0.0))
        return float(np.hypot(rb1, max(roll, 0.0))), float(roll)


class _Motion:
    """The mating tooth in the frame of the work gear over the mesh."""

    def __init__(self, work: FitGear, mate: FitGear, a: float):
        self.external = not (work.internal or mate.internal)
        self.ratio = (-1.0 if self.external else 1.0) * work.teeth / mate.teeth
        self.offset = np.pi if self.external else 0.0
        self.centre = -a if mate.internal else a

    def to_work(self, points: np.ndarray, phi: np.ndarray, theta) -> np.ndarray:
        """Complex positions (``len(phi) x len(points)``) of points of the mating tooth."""

        q = points[:, 0] + 1j * points[:, 1]
        return self.at(q[None, :], np.asarray(phi)[:, None], np.broadcast_to(theta, np.shape(phi))[:, None])

    def at(self, q: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """The same for complex points ``q`` at their own ``phi`` and ``theta``."""

        return (q * np.exp(1j * (self.offset + theta + self.ratio * phi)) + self.centre) * np.exp(-1j * phi)


class _Fit:
    """The mesh of a work gear's tooth space with a mating tooth at the centre distance ``a``."""

    def __init__(self, work: FitGear, mate: FitGear, work_roll: float, mate_roll: float, a: float):
        self.work, self.mate, self.a = work, mate, float(a)
        self.motion = mate.motion_about(work, a)
        self.relief, self.mate_relief = work.relief_at(work_roll), mate.relief_at(mate_roll)
        half = mate.tooth(mate_roll)
        # The side of the mating tooth that faces flank 1 (+y); the whole tooth.
        side = np.array([1.0, -1.0]) if self.motion.external else np.array([1.0, 1.0])
        self.facing, self.away = half * side, half * side * np.array([1.0, -1.0])
        self.pitch = 2 * np.pi / work.teeth
        # Roll lengths of the flank, up to the root circle of a ring, the base circle of an external gear.
        root = np.sqrt(max(work.root_radius ** 2 - work.base_radius ** 2, 0.0)) if work.internal else 0.0
        self._rolls = sorted((float(root), work.base_radius * work.tip_roll))
        self._contact()

    def _into_flank(self, z: np.ndarray, mirror: bool = False) -> np.ndarray:
        """How far points lie inside the work tooth beside flank 1 (``mirror``: flank 2),
        normal to the flank; ``-inf`` for points off it."""

        rb = self.work.base_radius
        angle = np.angle(z)
        if mirror:
            angle = -angle
        rho2 = (z * z.conj()).real - rb * rb
        rho = np.sqrt(np.maximum(rho2, 0.0))
        on = (rho2 >= 0) & (rho >= self._rolls[0]) & (rho <= self._rolls[1]) & (np.abs(angle) < 0.5 * self.pitch)
        depth = np.full(z.shape, -np.inf)
        depth[on] = (angle[on] - self.work.space(rho[on], self.relief)) * rb
        return depth

    def _contact(self) -> None:
        """Rotation of the mate, over one pitch, that lays its teeth against flank 1."""

        span = np.pi / self.mate.teeth
        near = np.linspace(-0.6, 0.6, 61) * self.pitch
        coarse = slice(None, None, 5)
        big = 10.0 * self.work.base_radius

        def deepest(theta, points, mirror=False):
            value = self._into_flank(self.motion.to_work(points, near, theta), mirror).max()
            return -big if value == -np.inf else float(value)

        facing, away = self.facing[coarse], self.away[coarse]
        grid = np.linspace(-span, span, 81)
        values = np.array([deepest(t, facing) for t in grid])
        found, jam = [], False
        for i in range(len(grid) - 1):
            if values[i] * values[i + 1] < 0 and max(abs(values[i]), abs(values[i + 1])) < big:
                root = brentq(deepest, grid[i], grid[i + 1], args=(facing,), xtol=1e-13)
                if abs(deepest(root, facing)) > 1e-7 * self.work.base_radius:
                    continue
                if deepest(root, away, mirror=True) > 1e-9 * self.work.base_radius:
                    jam = True
                    continue
                found.append(root)
        if not found:
            if jam:
                raise ValueError(
                    "The centre distance allowance of the mating-optimised fillet is too large: at "
                    f"a_w {'-' if self.motion.external else '+'} allowance the teeth jam (no backlash left). "
                    "Reduce the allowance.")
            raise ValueError("Could not place the mating gear against the flank (mating-optimised fillet).")
        theta0 = min(found, key=abs)
        step = 1e-4 * span
        rising = np.sign(deepest(theta0 + step, facing) - deepest(theta0 - step, facing))

        # How many pitches the mating tooth stays in the space: its tip on the centre line.
        wide = np.linspace(-np.pi, np.pi, 20001)
        tip = self.motion.to_work(np.array([[self.mate.tip_radius, 0.0]]), wide, theta0)[:, 0]
        radius = np.abs(tip)
        inside = radius > self.work.tip_form_radius if self.work.internal else radius < self.work.tip_form_radius
        i0 = len(wide) // 2
        if not inside[i0]:
            raise ValueError("the mating tooth does not enter the tooth space (mating-optimised fillet)")
        outside = np.flatnonzero(~inside)
        reach = float(np.min(np.abs(wide[outside]))) if outside.size else np.pi
        pitches = int(min(2 * np.ceil(reach / self.pitch + 0.5), max(2, self.work.teeth)))

        phi = (np.arange(pitches * CONTACT_STEPS) / CONTACT_STEPS - 0.5 * pitches) * self.pitch
        theta = np.full(phi.shape, theta0)
        # The flanks can come closer than the unmodified ones only by what is taken off both.
        most = 0.0
        for relief in (self.relief, self.mate_relief):
            if relief is not None:
                rho = np.linspace(*sorted((relief.root_end, relief.tip_end)), 201)
                most += float(np.max(relief.amount(rho)))
        limit = (1.5 * most + 1e-4 * self.work.base_radius) / self.mate.base_radius
        active = np.ones(phi.shape, dtype=bool)
        for _ in range(25):
            depth = self._into_flank(self.motion.to_work(self.facing, phi[active], theta[active])).max(axis=1)
            change = np.where(np.isfinite(depth), -rising * depth / self.mate.base_radius, rising * limit)
            new = np.clip(theta[active] + change, theta0 - limit, theta0 + limit)
            moved = np.abs(new - theta[active])
            theta[active] = new
            index = np.flatnonzero(active)
            active[index[moved < 1e-13]] = False
            if not active.any():
                break
        # Of all tooth pairs the one that touches first holds the mate off.
        per_pair = theta.reshape(pitches, CONTACT_STEPS)
        held = per_pair.min(axis=0) if rising > 0 else per_pair.max(axis=0)
        self._phase = np.arange(CONTACT_STEPS + 1) / CONTACT_STEPS
        self._theta = np.append(held, held[0])
        self._shift = 0.5 * pitches
        self.window = reach + 0.5 * self.pitch

    def theta(self, phi: np.ndarray) -> np.ndarray:
        """Rotation of the mate against flank 1 at the work gear's angles ``phi``."""

        return np.interp(np.mod(np.asarray(phi) / self.pitch + self._shift, 1.0), self._phase, self._theta)

    def sweep(self, radius: float) -> None:
        """Positions of the mating tooth nearer the root than ``radius``: ``self.near``, with the
        angle of the work gear and the point of the tooth of each."""

        points = np.vstack([self.facing, self.away])
        sign = -1.0 if self.work.internal else 1.0

        def beyond(z):
            return sign * np.abs(z) < sign * radius

        step = self.pitch / SWEEP_STEPS
        phi = np.arange(-self.window, self.window, 8 * step)
        rough = points[::7]
        reached = np.flatnonzero(beyond(self.motion.to_work(rough, phi, self.theta(phi))).any(axis=1))
        if not reached.size:
            self.near = np.zeros(0, dtype=complex)
            return
        phi = np.arange(phi[reached[0]] - 16 * step, phi[reached[-1]] + 16 * step, step)
        which = np.flatnonzero(beyond(self.motion.to_work(points, phi[::4], self.theta(phi[::4]))).any(axis=0))
        points = points[which]
        found = [(np.zeros(0, dtype=complex), np.zeros(0), np.zeros(0, dtype=int))]
        for part in np.array_split(phi, max(1, len(phi) * len(points) // 400000)):
            z = self.motion.to_work(points, part, self.theta(part))
            i, k = np.nonzero(beyond(z))
            found.append((z[i, k], part[i], k))
        self.near, self._near_phi, self._near_point = (np.concatenate(v) for v in zip(*found, strict=True))
        self._near_points, self._near_step = points, step

    def clearance(self, arc: "_Arc") -> Tuple[float, float]:
        """Smallest distance between the fillet arc and the mating tooth over the mesh (negative
        where it reaches past the arc): at the positions looked at, and between them too."""

        for reach in (0.01, 0.1, 1.0):
            index = arc.past(self.near, -reach * arc.radius)
            if index.size:
                break
        else:
            return np.inf, np.inf
        depth = arc.depth(self.near[index])
        worst = float(depth.max())
        top = index[depth > worst - 1e-3 * arc.radius]
        top = top[np.argsort(-np.abs(self.near[top] - arc.centre))[:400]]
        phi = self._near_phi[top][:, None] + np.linspace(-1, 1, 33)[None, :] * self._near_step
        q = self._near_points[self._near_point[top]]
        q = (q[:, 0] + 1j * q[:, 1])[:, None]
        z = self.motion.at(q, phi, self.theta(phi)).ravel()
        index = arc.past(z, worst)
        return -worst, -max(worst, float(arc.depth(z[index]).max()) if index.size else worst)


@dataclass
class _Arc:
    """A candidate fillet in the frame of the fit, from the root to the flank."""

    roll: float
    radius: float
    centre: complex
    root: complex
    foot: complex
    full: bool

    def past(self, z: np.ndarray, distance: float = 0.0) -> np.ndarray:
        """Indices (flat) of points that lie more than ``distance`` past the arc and face it."""

        v = z.ravel() - self.centre
        out = np.flatnonzero(v.real ** 2 + v.imag ** 2 > max(self.radius + distance, 0.0) ** 2)
        v = v[out]
        first, last = self.root - self.centre, self.foot - self.centre  # less than half a turn apart
        side = np.sign((first.conjugate() * last).imag)
        facing = ((side * (first.conjugate() * v).imag >= 0) & (side * (v.conj() * last).imag >= 0))
        return out[facing]

    def depth(self, z: np.ndarray) -> np.ndarray:
        """How far points past the arc reach."""

        return np.abs(z - self.centre) - self.radius


def _arc(work: FitGear, roll: float, tangent: bool = True) -> Optional[_Arc]:
    """The fillet arc that is tangent to flank 1 at the roll ``roll`` with the modification that
    the flank has when it ends there (``tangent=False``: to the involute through that point);
    ``None`` when there is none."""

    relief = work.relief_at(roll)
    if relief is None:
        foot, into_space = _involute_point(work.base_radius, work.start_angle, roll)
    elif not tangent:
        turn = float(relief.turn(work.base_radius * roll))
        foot, into_space = _involute_point(work.base_radius, work.start_angle + turn, roll)
    else:
        rho = work.base_radius * roll
        foot, into_space = relief.point(rho), -relief.normal(rho)
    if work.internal:
        radius, centre, root, full = ring_arc_tangent(
            _reflect(foot, work.teeth), _reflect(into_space, work.teeth), work.root_radius)
        foot = _reflect(foot, work.teeth)
    else:
        radius, centre, root, full = arc_tangent(foot, into_space, work.root_radius)
    if not radius > 0:
        return None
    return _Arc(float(roll), float(radius), complex(*centre), complex(*root), complex(*foot), bool(full))


def fit_fillet(work: FitGear, mate: FitGear, work_roll: float, mate_roll: float,
               centre_distance: float, allowance: float, tangent: bool = True) -> MatingFilletResult:
    """Largest circular-arc fillet of ``work`` that clears ``mate``, in the frame ``work`` is drawn in.

    ``work_roll`` and ``mate_roll`` are the root form rolls that the modifications of the flanks
    in contact are resolved with (see :func:`fit_pair`); ``tangent``: see :func:`_arc`.

    Raises:
        FilletNotFound: If no arc clears the mating tooth.
        ValueError: If the allowance leaves no backlash (the teeth jam).
    """

    if allowance < 0:
        raise ValueError("The centre distance allowance must not be negative.")
    a_w = float(centre_distance)
    external = not (work.internal or mate.internal)
    rb1 = work.base_radius
    tight = "a_w - allowance" if external else "a_w + allowance"
    a = a_w - allowance if external else a_w + allowance
    if external and a <= mate.nearest(work):
        raise ValueError("The centre distance allowance is larger than the centre distance permits.")
    sap_radius, _ = mate.start_of_contact(work, a_w)
    sap_min, roll_min = mate.start_of_contact(work, a)
    if work.internal:
        if sap_min >= work.root_radius:
            raise FilletNotFound(f"the pinion tip reaches the ring root circle at {tight}")
        # The arc grows as it leaves the flank farther from the root circle.
        ends = float(np.sqrt((work.root_radius / rb1) ** 2 - 1.0)), roll_min / rb1
    else:
        if roll_min <= 0:
            raise FilletNotFound(f"the mating tip reaches the base circle at {tight}, so no involute is "
                                 "left for a fillet to join")
        ends = 0.0, roll_min / rb1
    none = _NO_ARC.replace("a_w - allowance", tight)

    fit = _Fit(work, mate, work_roll, mate_roll, a)
    fit.sweep(sap_min)
    tolerance = TOLERANCE * rb1

    def arc_at(x):
        return _arc(work, ends[0] + x * (ends[1] - ends[0]), tangent)

    def reached(x, near, spare):
        """Positions of the mating tooth that come closer than ``spare`` to the arc at ``x``."""
        arc = arc_at(x)
        return None if arc is None else near[arc.past(near, tolerance - spare)]

    def clears(x, near, spare):
        positions = reached(x, near, spare)
        return positions is not None and not positions.size

    def largest(spare):
        scan = np.linspace(0.0, 1.0, 41)
        good = [x for x in scan if clears(x, fit.near[::16], spare)]
        while good and not clears(good[-1], fit.near, spare):
            good.pop()
        if not good:
            raise FilletNotFound(none)
        lo = good[-1]
        if lo == scan[-1]:
            return float(lo)
        hi = scan[int(np.searchsorted(scan, lo)) + 1]
        # Of all positions those that the next arc of the scan meets can limit this one.
        near = reached(hi, fit.near, spare)
        near = fit.near if near is None else near
        for _ in range(45):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if clears(mid, near, spare) else (lo, mid)
        return float(lo)

    x = largest(0.0)
    arc = arc_at(x)
    sampled, exact = fit.clearance(arc)
    if exact < -tolerance:  # the tooth reaches farther between the positions looked at
        x = largest(sampled - exact)
        arc = arc_at(x)
        _, exact = fit.clearance(arc)

    def drawn(z):
        point = np.array([z.real, z.imag])
        return tuple(float(v) for v in (_reflect(point, work.teeth) if work.internal else point))

    result = MatingFilletResult(
        centre=drawn(arc.centre), radius=arc.radius,
        form_radius=float(rb1 * np.hypot(1.0, arc.roll)), form_roll=arc.roll,
        root_point=drawn(arc.root), full_root_radius=arc.full, root_radius=float(abs(arc.root)),
        sap_radius=sap_radius, sap_radius_min=sap_min, min_clearance=float(exact),
        centre_distance=a_w, allowance=float(allowance), form_point=drawn(arc.foot))
    result._rb, result._psi = rb1, work.start_angle
    relief = None if tangent else work.relief_at(arc.roll)
    if relief is not None:
        result.corner_angle = relief.corner(rb1 * arc.roll)
    return result


# Rounds and accuracy (mm of roll) of the two root form diameters in :func:`fit_pair`, and the
# rounds after which a gear without a fillet is taken to have none.
MAX_ROUNDS = 12
SETTLED_ROUNDS = 2
ROLL_ACCURACY = 1e-6


def fit_pair(gears: Dict[str, FitGear], rolls: Dict[str, Optional[float]], centre_distance: float,
             allowance: float) -> Dict[str, MatingFilletResult]:
    """Mating-optimised fillets of the gears whose root form roll is ``None`` in ``rolls`` (the
    others have another fillet, which ends there), each against the other gear as it is drawn.

    Raises:
        FilletNotFound: with the key of the gear as ``gear_type``.
    """

    fitted = [key for key, roll in rolls.items() if roll is None]
    now = {}
    for key, roll in rolls.items():
        # Start from a flank that ends where the root circle of its own would let it.
        gear = gears[key]
        start = np.sqrt(max((gear.root_radius / gear.base_radius) ** 2 - 1.0, 0.0))
        now[key] = float(start + 0.15 * (gear.tip_roll - start) if roll is None else roll)
    found: Dict[str, MatingFilletResult] = {}
    used: Dict[str, tuple] = {}
    tangent = dict.fromkeys(fitted, True)
    failed = dict.fromkeys(fitted, 0)
    for _ in range(MAX_ROUNDS):
        settled = True
        for key in fitted:
            other = next(k for k in gears if k != key)
            given = (now[key], now[other], tangent[key])
            if used.get(key) == given:
                continue
            try:
                found[key] = fit_fillet(gears[key], gears[other], now[key], now[other], centre_distance,
                                        allowance, tangent[key])
            except FilletNotFound as exc:
                settled = False
                failed[key] += 1
                if failed[key] < SETTLED_ROUNDS and len(fitted) > 1:
                    continue  # the other gear is not settled yet
                if tangent[key] and gears[key].relief_at(now[key]) is not None:
                    tangent[key], failed[key] = False, 0
                    continue
                exc.gear_type = key
                raise
            used[key] = given
            if abs(found[key].form_roll - now[key]) * gears[key].base_radius > ROLL_ACCURACY:
                settled = False
            now[key] = found[key].form_roll
        if settled:
            break
    return found
