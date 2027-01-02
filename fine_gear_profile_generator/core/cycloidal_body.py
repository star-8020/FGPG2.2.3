"""How the bodies of a cycloidal reducer give: housing, disc and output pins.

**Plane rings.**  Housing and disc are rings in plane strain, solved exactly for loads that go round as ``cos n theta``
(:class:`Ring`): for each ``n`` the displacement is a sum of the powers ``r^(n+1)``, ``r^(n-1)``, ``r^(-n+1)`` and
``r^(-n-1)`` that fulfil the equilibrium of the plane (Michell's solution), with the edges free or held.  What carries
the net force and torque of the load is the other edge: the outside of the housing, and the bore and the output
holes of the disc.

**FGPG's own corrections**, fitted to finite elements of housings with half round seats and of lobed discs with holes
(docs/cycloidal-load.md): the seats weaken the housing as if it began at ``R + r / sqrt(K2)``, ``K2`` being the spacing of the pins over
their diameter (:func:`housing_radius`), and the output holes add ``HOLES p^3`` times ``(1 - nu^2) / (pi E B)`` to
the give of the disc under a pin, ``p`` being the share of the holes in the ring they stand in.

**Output pins** are beams with shear, built in at one end or both.

Lengths in mm, forces in N.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Tuple

import numpy as np

# Waves round a ring that are summed; beyond them it is a half plane, whose sum is known.
WAVES = 60
# Half the load of a seat is spread over this many pin radii along the edge of the plain ring: the half circle.
SEAT_SPREAD = 1.5
# Give of a disc under a pin from its output holes, per cube of their share of the ring they stand in.
HOLES = 42.0
# The wave n = 1 is taken this far from 1, where two of the powers would be one.
NEXT_TO_ONE = 1e-6
# Shear of a round beam.
SHEAR = 10 / 9


@dataclass(frozen=True)
class Ring:
    """A ring in plane strain, 1 mm thick, loaded on the edge ``loaded``; the edge ``other`` is free for the waves from
    n = 2 on, unless ``held``; ``twist_at``: radius at which the torque is taken (default: the other edge)."""

    loaded: float
    other: float
    modulus: float
    poisson: float = 0.3
    held: bool = False
    twist_at: float = 0.0

    @property
    def _lame(self) -> Tuple[float, float]:
        E, nu = self.modulus, self.poisson
        return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

    @property
    def half_plane(self) -> float:
        """Displacement of the edge of a half plane under ``cos n theta``, times ``n``, per radius."""

        return 2 * (1 - self.poisson ** 2) / self.modulus

    def wave(self, n: float, held: bool) -> np.ndarray:
        """``[[u_p, u_q], [v_p, v_q]]``: displacement ``u cos n theta`` outwards and ``v sin n theta`` along the loaded edge, for the
        traction ``p cos n theta`` outwards and ``q sin n theta`` along it."""

        lam, mu = self._lame
        low, high = sorted((self.loaded, self.other))
        # Each power: amplitudes (a, b) of u and v, and of the stresses, at radius 1.
        found = []
        for s in (n + 1, n - 1, -n + 1, -n - 1):
            radial = np.array([(lam + 2 * mu) * s + lam, lam * n]) / mu
            around = np.array([lam + 2 * mu + lam * s, (lam + 2 * mu) * n]) / mu
            shear = np.array([-n, s - 1.0])
            balance = np.array([s * radial + n * shear - around, (s + 1) * shear - n * around])
            way = np.linalg.svd(balance)[2][-1]
            reference = high if s > 0 else low
            found.append((way, np.array([radial @ way, shear @ way]), s, reference))

        def moved(r):
            return np.array([way * (r / ref) ** s for way, _, s, ref in found]).T

        def traction(r):                                    # over mu, on a face that looks outwards
            return np.array([stress * (r / ref) ** s / r for _, stress, s, ref in found]).T
        out = 1.0 if self.loaded > self.other else -1.0
        rows = np.vstack([out * traction(self.loaded), moved(self.other) if held else traction(self.other)])
        given = np.vstack([np.eye(2) / mu, np.zeros((2, 2))])
        size = np.abs(rows).max(1, keepdims=True)
        return moved(self.loaded) @ np.linalg.solve(rows / size, given / size)

    @cached_property
    def even(self) -> Tuple[float, float]:
        """Displacement outwards under an even traction 1 outwards, and along the edge under 1 along it."""

        lam, mu = self._lame
        out = 1.0 if self.loaded > self.other else -1.0
        # u = A r + B / r
        rows = np.array([[2 * (lam + mu) * out, -2 * mu * out / self.loaded ** 2],
                         [self.other * mu, mu / self.other] if self.held else
                         [2 * (lam + mu), -2 * mu / self.other ** 2]])
        a, b = np.linalg.solve(rows, [1.0, 0.0])
        hold = self.twist_at or self.other
        return float(a * self.loaded + b / self.loaded), float(
            out * self.loaded * (self.loaded ** 2 / hold ** 2 - 1) / (2 * mu))

    @cached_property
    def waves(self) -> np.ndarray:
        """:meth:`wave` for n = 1 to ``WAVES``, for a force 1 at one place: over ``pi`` times the radius."""

        return np.array([self.wave(n + (NEXT_TO_ONE if n == 1 else 0), n == 1 or self.held)
                         for n in range(1, WAVES + 1)]) / (np.pi * self.loaded)

    def give(self, angle: np.ndarray, outwards: np.ndarray, along: np.ndarray, spread: float = 0.0) -> np.ndarray:
        """Displacement (mm per N/mm) of every place along its force when a force 1 acts at another: ``(..., place, place)``.

        The places stand at ``angle`` on the loaded edge and their forces have the parts ``outwards`` and ``along`` it.
        ``spread``: half angle over which each force is spread as a cosine.  With 0 the forces act on points, and a place's own
        displacement is without what a half plane gives there: ``half_plane / pi * sum(1 / n)`` is left out."""

        n = np.arange(1, WAVES + 1)
        share = np.ones(WAVES) if not spread else spread_share(n * spread)
        wave = np.multiply.outer(angle, n)
        c, s = np.cos(wave) * share, np.sin(wave) * share
        a, t = outwards[..., None], along[..., None]
        own = self.half_plane / (np.pi * n)
        # The waves without the half plane's part, which is added below as a whole.
        uu, vv = self.waves[:, 0, 0] - own, self.waves[:, 1, 1] - own
        uv = 0.5 * (self.waves[:, 0, 1] + self.waves[:, 1, 0])
        out = np.concatenate([a * c, a * s, t * c, t * s], axis=-1)
        back = np.concatenate([uu * a * c + uv * t * s, uu * a * s - uv * t * c, vv * t * c - uv * a * s,
                               vv * t * s + uv * a * c], axis=-1)
        found = out @ np.swapaxes(back, -1, -2)
        even = np.array(self.even) / (2 * np.pi * self.loaded)
        pairs = a * np.swapaxes(a, -1, -2), t * np.swapaxes(t, -1, -2)
        found += even[0] * pairs[0] + even[1] * pairs[1]
        apart = angle[..., :, None] - angle[..., None, :]
        if spread:
            many, size = self._near(spread)
            steps, where = np.unique(np.round(np.mod(apart, 2 * np.pi), 12), return_inverse=True)
            local = (np.cos(np.multiply.outer(steps, many)) @ size)[where.reshape(apart.shape)]
        else:
            with np.errstate(divide='ignore'):
                local = -self.half_plane / np.pi * np.log(2 * np.abs(np.sin(0.5 * apart)))
            local = np.where(np.eye(apart.shape[-1], dtype=bool), 0.0, local)
        return found + local * (pairs[0] + pairs[1])

    def _near(self, spread: float) -> Tuple[np.ndarray, np.ndarray]:
        many = np.arange(1, 1 + int(np.ceil(60 / spread)))
        return many, self.half_plane / np.pi * spread_share(many * spread) ** 2 / many

    def near(self, spread: float) -> float:
        """The half plane's part of what a place gives under its own force."""

        return float(self._near(spread)[1].sum())


def spread_share(x: np.ndarray) -> np.ndarray:
    """Part of the wave ``n`` left of a force spread as a cosine over the half angle ``x / n``."""

    x = np.asarray(x, dtype=float)
    near = np.abs(x - 0.5 * np.pi) < 1e-6
    return np.where(near, 0.25 * np.pi, np.cos(x) / np.where(near, 1.0, 1 - (2 * x / np.pi) ** 2))


def housing_radius(pins: int, circle: float, radius: float) -> float:
    """Inner radius (mm) of the plain ring that gives as the housing with half round seats does."""

    spacing = circle * np.sin(np.pi / pins) / radius
    return circle + radius / np.sqrt(spacing)


def holes_share(holes: int, circle: float, radius: float) -> float:
    """Share of the output holes in the area of the ring they stand in."""

    return holes * radius / (4 * circle) if holes else 0.0


@dataclass(frozen=True)
class Beam:
    """An output pin in the width of the discs, built in at the face of the first disc, and with ``both`` behind the last one too."""

    diameter: float
    length: float
    both: bool
    modulus: float = 206e3
    poisson: float = 0.3

    def under(self, start: float, width: float) -> Tuple[float, float]:
        """``(give, stress)`` for an even load of 1 N in all from ``start`` on over ``width``: the displacement averaged over
        the load (mm) and the largest bending stress (N/mm^2)."""

        s = (np.arange(2000) + 0.5) / 2000 * self.length
        covered = np.clip((start + width - s) / width, 0.0, 1.0)            # of the load, beyond s
        reach = start + width - np.minimum(np.maximum(s, start), start + width)
        shear, moment = covered, covered * (np.maximum(start - s, 0.0) + 0.5 * reach)
        inertia, area = np.pi * self.diameter ** 4 / 64, np.pi * self.diameter ** 2 / 4
        bend, slide = 1 / (self.modulus * inertia), SHEAR * 2 * (1 + self.poisson) / (self.modulus * area)
        if self.both:
            # Force and moment of the second end that hold it: least work.
            one, lever = np.ones_like(s), self.length - s
            work = np.array([[bend * lever @ lever + slide * one @ one, bend * lever @ one],
                             [bend * lever @ one, bend * one @ one]])
            hold = np.linalg.solve(work, [bend * lever @ moment + slide * one @ shear, bend * one @ moment])
            shear, moment = shear - hold[0], moment - hold[0] * lever - hold[1]
        step = self.length / len(s)
        ends = np.interp([0.0, self.length], s, moment) + np.array([1, -1]) * 0.5 * (
            moment[[0, -2]] - moment[[1, -1]])
        return float((bend * moment @ moment + slide * shear @ shear) * step), float(
            max(np.abs(moment).max(), np.abs(ends).max()) * 0.5 * self.diameter / inertia)


@dataclass(frozen=True)
class Bodies:
    """Sizes and materials of what gives besides the contacts (mm, N/mm^2)."""

    housing_radius: float                # outside
    length: float                        # of the housing: all discs and the gaps between them
    gap: float = 0.0                     # between two discs
    housing_modulus: float = 206e3
    housing_held: bool = False           # all round its outside; else only its net force and torque are taken there
    bore: float = 0.0                    # radius, of the discs; 0: solid, or not known
    output_pin_radius: float = 0.0
    output_both: bool = True             # output pins built in at both ends
    output_clearance: float = 0.0        # of the holes' diameter
