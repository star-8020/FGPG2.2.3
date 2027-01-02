"""Plane curves of a cutting tool's outline (lines, arcs, splines) and how they are joined.

A tool outline (:mod:`.tool_shapes`, :mod:`.skiving`) is a chain of :class:`ToolCurve`
running head to tail.  Lengths are in mm.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import root

# Points of a curve that is neither a line nor an arc, before it is written with fewer.
DENSE_POINTS = 401
# Curves shorter than this (mm) are left out of a chain.
LEAST_LENGTH = 1e-9


@dataclass(frozen=True)
class ToolCurve:
    """One curve of a tool outline, in the direction of travel.

    ``points``: two points are a line; an arc keeps its own ``arc`` (centre x, centre y,
    radius, start angle, end angle in rad; clockwise when the end angle is the smaller) and
    its two ends; anything else is a smooth curve given by many exact points, a parabola also by
    its three Bezier ``poles``.
    """

    role: str
    points: np.ndarray
    arc: Optional[Tuple[float, float, float, float, float]] = None
    poles: Optional[np.ndarray] = None

    @property
    def kind(self) -> str:
        return "arc" if self.arc is not None else "line" if len(self.points) == 2 else "spline"

    @property
    def start(self) -> np.ndarray:
        return self.points[0]

    @property
    def end(self) -> np.ndarray:
        return self.points[-1]

    def sample(self, count: int = 60) -> np.ndarray:
        """``count`` points along the curve (the given points for a smooth curve)."""

        if self.arc is not None:
            cx, cy, r, a0, a1 = self.arc
            t = np.linspace(a0, a1, max(int(count), 2))
            return np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
        if len(self.points) == 2:
            w = np.linspace(0.0, 1.0, max(int(count), 2))[:, None]
            return self.points[0] + w * (self.points[1] - self.points[0])
        if self.poles is not None:
            return _bezier(self.poles, np.linspace(0.0, 1.0, max(int(count), 3)))
        return self.points

    def moved(self, turn: float = 0.0, shift=(0.0, 0.0)) -> "ToolCurve":
        """The curve turned by ``turn`` (rad) about the origin, then shifted."""

        c, s = np.cos(turn), np.sin(turn)
        rot = np.array([[c, s], [-s, c]])
        points = self.points @ rot + np.asarray(shift, dtype=float)
        arc = self.arc
        if arc is not None:
            centre = np.array(arc[:2]) @ rot + np.asarray(shift, dtype=float)
            arc = (float(centre[0]), float(centre[1]), arc[2], arc[3] + turn, arc[4] + turn)
        poles = None if self.poles is None else self.poles @ rot + np.asarray(shift, dtype=float)
        return replace(self, points=points, arc=arc, poles=poles)

    def mirrored(self, axis: str) -> "ToolCurve":
        """The mirror image about the ``'x'`` or ``'y'`` axis, run backwards (so that a chain stays one)."""

        sign = np.array([1.0, -1.0]) if axis == "x" else np.array([-1.0, 1.0])
        arc = self.arc
        if arc is not None:
            turn = 0.0 if axis == "x" else np.pi
            arc = (arc[0] * sign[0], arc[1] * sign[1], arc[2], turn - arc[4], turn - arc[3])
        poles = None if self.poles is None else (self.poles * sign)[::-1]
        return replace(self, points=(self.points * sign)[::-1], arc=arc, poles=poles)


def turned(points: np.ndarray, angle: float) -> np.ndarray:
    """Points turned by ``angle`` (rad) about the origin."""

    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def line(role: str, start, end) -> ToolCurve:
    return ToolCurve(role, np.array([start, end], dtype=float))


def arc(role: str, centre, radius: float, start: float, end: float) -> ToolCurve:
    """An arc from the polar angle ``start`` to ``end`` (rad) about ``centre``."""

    c = np.asarray(centre, dtype=float)
    ends = np.array([c + radius * np.array([np.cos(a), np.sin(a)]) for a in (start, end)])
    return ToolCurve(role, ends, (float(c[0]), float(c[1]), float(radius), float(start), float(end)))


def _bezier(poles: np.ndarray, t) -> np.ndarray:
    t = np.asarray(t, dtype=float)[:, None]
    return (1 - t) ** 2 * poles[0] + 2 * t * (1 - t) * poles[1] + t ** 2 * poles[2]


def parabola(role: str, poles) -> ToolCurve:
    """A parabola by its three Bezier poles; a line when they lie on one (at even distances)."""

    poles = np.asarray(poles, dtype=float)
    if np.hypot(*(poles[1] - 0.5 * (poles[0] + poles[2]))) < 1e-12:
        return line(role, poles[0], poles[2])
    return ToolCurve(role, _bezier(poles, np.linspace(0.0, 1.0, DENSE_POINTS)), poles=poles)


def spline(role: str, points) -> ToolCurve:
    return ToolCurve(role, np.asarray(points, dtype=float))


def length(curve: ToolCurve) -> float:
    if curve.arc is not None:
        return abs(curve.arc[2] * (curve.arc[4] - curve.arc[3]))
    return float(np.sum(np.hypot(*np.diff(curve.points, axis=0).T)))


def chain(curves: Sequence[Optional[ToolCurve]]) -> List[ToolCurve]:
    """The curves that have a length."""

    return [c for c in curves if c is not None and length(c) > LEAST_LENGTH]


def outline_points(curves: Sequence[ToolCurve], count: int = 60) -> np.ndarray:
    """One polyline along a chain."""

    parts = [curves[0].sample(count)] + [c.sample(count)[1:] for c in curves[1:]]
    return np.vstack(parts)


def _smooth(points: np.ndarray):
    """Cubic spline through the points by chord length, and its parameters."""

    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    if len(points) < 4:
        return (lambda u: points[0] + (np.asarray(u) / s[-1])[..., None] * (points[-1] - points[0])), s
    return CubicSpline(s, points), s


def _smooth_near(points: np.ndarray, k: int, reach: int = 6):
    """:func:`_smooth` from the points near the span ``k`` alone (repeated points left out)."""

    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    lo, hi = max(k - reach, 0), min(k + 2 + reach, len(points))
    sound = np.concatenate([[True], np.diff(s[lo:hi]) > 1e-6])
    at, near = s[lo:hi][sound], points[lo:hi][sound]
    if len(at) < 4:
        return (lambda u: points[k] + (np.asarray(u) - s[k]) / (s[k + 1] - s[k]) * (points[k + 1] - points[k])), s
    return CubicSpline(at, near), s


def crossing(a: np.ndarray, b: np.ndarray) -> Optional[Tuple[np.ndarray, float, float, int, int]]:
    """Where the smooth curve ``a`` (many points) first crosses ``b``.

    Returns the point, its parameters (chord length) on both and the index of the span of each,
    or ``None`` when they do not cross.
    """

    p, r = a[:-1, None, :], np.diff(a, axis=0)[:, None, :]
    q, s = b[None, :-1, :], np.diff(b, axis=0)[None, :, :]
    den = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    d = q - p
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (d[..., 0] * s[..., 1] - d[..., 1] * s[..., 0]) / den
        u = (d[..., 0] * r[..., 1] - d[..., 1] * r[..., 0]) / den
    hit = np.argwhere((t >= -1e-9) & (t <= 1 + 1e-9) & (u >= -1e-9) & (u <= 1 + 1e-9))
    if not len(hit):
        return None
    i, j = (int(v) for v in hit[0])
    fa, sa = _smooth_near(a, i)
    fb, sb = _smooth_near(b, j)
    guess = [sa[i] + t[i, j] * (sa[i + 1] - sa[i]), sb[j] + u[i, j] * (sb[j + 1] - sb[j])]
    found = root(lambda v: np.asarray(fa(v[0])) - np.asarray(fb(v[1])), guess, tol=1e-13).x
    return np.asarray(fa(found[0]), dtype=float), float(found[0]), float(found[1]), i, j


def _resampled(points: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if len(points) == 2:
        f, _ = _smooth(points)
        return np.array([f(lo), f(hi)], dtype=float)
    f, _ = _smooth(points)
    return np.asarray(f(np.linspace(lo, hi, max(len(points), DENSE_POINTS))), dtype=float)


def trimmed(pieces: Sequence[np.ndarray], what: str) -> List[np.ndarray]:
    """Consecutive curves, each running on past its ends, cut where each crosses the next.

    Raises:
        ValueError: If two of them do not cross (``what`` names the outline).
    """

    bounds = []
    for points in pieces:
        total = float(np.sum(np.hypot(*np.diff(points, axis=0).T)))
        bounds.append([0.0, total])
    meets = {}
    for k in range(len(pieces) - 1):
        found = crossing(pieces[k], pieces[k + 1])
        if found is None:
            raise ValueError(f"{what}: two parts of the flank do not meet.")
        bounds[k][1], bounds[k + 1][0] = found[1], found[2]
        meets[k] = found[0]
    out = []
    for k, (points, (lo, hi)) in enumerate(zip(pieces, bounds, strict=True)):
        if not hi > lo:
            raise ValueError(f"{what}: a part of the flank has no length.")
        cut = _resampled(points, lo, hi)
        if k > 0:
            cut[0] = meets[k - 1]
        if k in meets:
            cut[-1] = meets[k]
        out.append(cut)
    return out
