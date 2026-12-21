"""The tooth outline as an oriented chain of curves, ready for 3D work.

:func:`.geometry_generator.generate_tooth_profile` draws one pitch of a gear as
``elements`` for the DXF.  For a solid model the outline is needed in another
form, which this module builds from the same curves:

* the root fillet and the flank are separate curves (the DXF draws them as one
  spline when they join tangentially), and a relieved flank is split where a
  relief starts, since the flank has a corner there (ISO 21771-1, 8.3.2);
* every curve runs head to tail, in the direction of increasing polar angle;
* every curve has its end tangents: exact for arcs and for the involute (or
  modified involute) flank, taken from the neighbouring curve where the two are
  tangent by construction, and from the points (a cubic spline through them)
  elsewhere;
* every curve has a role (``bottom_land``, ``root_fillet``, ``flank``,
  ``tip_chamfer``, ``tip_round``, ``top_land``) and a flank side.

Flank sides follow ISO 21771-1, 4.2.8.2, with the datum face (4.3.1) facing
+z, i.e. the outline seen as drawn: the flank on the clockwise side of a tooth
(of a ring tooth, its counter-clockwise side) is the right flank.

One pitch (:attr:`StructuredToothProfile.segments`) runs from the tooth centre
line at ``-pitch/2`` through the tooth space (centred on +x) to the tooth centre
line at ``+pitch/2``: the left flank of one tooth, the space, the right flank of
the next.  :func:`gear_outline` repeats it into the closed outline of the gear.

For an internal gear the curves are those of the drawn complement, but roles
and sides are the ring's: the complement's root is the ring's tip.  The ring's
material lies outside the tooth loop, up to its rim.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from itertools import pairwise
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline

from .models import Arc, ProfileSegment, Spline, StructuredToothProfile

ROLES = ("bottom_land", "root_fillet", "flank", "tip_chamfer", "tip_round", "top_land")
# A ring is drawn through its complement: the complement's root is the ring's tip.
_RING_ROLE = {"bottom_land": "top_land", "top_land": "bottom_land",
              "root_fillet": "tip_round", "tip_round": "root_fillet",
              "flank": "flank", "tip_chamfer": "tip_chamfer"}
# Two curves are taken as tangent-continuous when their tangents differ by less.
SMOOTH_ANGLE = 1e-4  # rad
# Ends closer than this (mm) are the same point.
JOIN_TOLERANCE = 1e-9

Vector = Tuple[float, float]


@dataclass
class Part:
    """One curve of the right half of a pitch, as the generator knows it.

    ``start_tangent`` / ``end_tangent``: exact tangents where known (in the
    direction from root to tip), else ``None``.  ``smooth_start``: the curve is
    tangent to the previous one by construction, so an unknown tangent at that
    join is taken from the other curve.
    """

    role: str
    curve: Optional[Union[Arc, Spline]]
    start_tangent: Optional[Vector] = None
    end_tangent: Optional[Vector] = None
    smooth_start: bool = False


@dataclass
class GearOutline:
    """Closed outline of a whole gear: the outer loop and the holes inside it.

    External gear: ``outer`` is the tooth loop.  Internal gear: ``outer`` is
    the rim circle and the tooth loop is the hole.
    """

    outer: List[ProfileSegment]
    holes: List[List[ProfileSegment]] = field(default_factory=list)

    @property
    def loops(self) -> List[List[ProfileSegment]]:
        return [self.outer] + list(self.holes)


def _unit(v) -> Vector:
    v = np.asarray(v, dtype=float)
    n = float(np.hypot(*v))
    if not n > 0:
        raise ValueError("A tangent of the outline has zero length.")
    return (float(v[0] / n), float(v[1] / n))


def involute_tangent(theta: float, start_angle: float) -> Vector:
    """Unit tangent (towards the tip) of the involute drawn by
    :func:`gear_math.get_involute_coords` at roll angle ``theta``."""

    phi = start_angle + theta - np.arctan(theta)
    # d(point)/d(theta) divided by r_b theta / sqrt(1 + theta^2) (> 0).
    return _unit((np.cos(phi) - theta * np.sin(phi), np.sin(phi) + theta * np.cos(phi)))


def relieved_tangent(relief, rho: float) -> Vector:
    """Unit tangent (towards the tip) of a modified flank (``ProfileRelief``) at roll length ``rho``."""

    n = relief.normal(rho)
    t = np.array([n[1], -n[0]])
    if np.dot(t, relief.point(rho)) < 0:  # outwards, i.e. towards the tip
        t = -t
    return _unit(t)


def points_tangents(vertices) -> Tuple[Vector, Vector]:
    """End tangents of the cubic spline (chord length, not-a-knot) through ``vertices``."""

    v = np.asarray(vertices, dtype=float)
    keep = np.concatenate([[True], np.hypot(*np.diff(v, axis=0).T) > 0])
    v = v[keep]
    if len(v) < 2:
        raise ValueError("A curve of the outline has fewer than two distinct points.")
    if len(v) == 2:
        t = _unit(v[1] - v[0])
        return t, t
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(v, axis=0).T))])
    d = CubicSpline(s, v, bc_type="not-a-knot")(s[[0, -1]], 1)
    return _unit(d[0]), _unit(d[1])


def _arc_point(arc: Arc, angle: float) -> np.ndarray:
    return np.array([arc.center[0] + arc.radius * np.cos(angle),
                     arc.center[1] + arc.radius * np.sin(angle)])


def _ends(curve, reverse: bool) -> Tuple[np.ndarray, np.ndarray]:
    if isinstance(curve, Spline):
        v = np.asarray(curve.vertices, dtype=float)
        return v[0], v[-1]
    a, b = _arc_point(curve, curve.start_angle), _arc_point(curve, curve.end_angle)
    return (b, a) if reverse else (a, b)


def _arc_tangents(arc: Arc, reverse: bool) -> Tuple[Vector, Vector]:
    def tangent(angle):
        return np.array([-np.sin(angle), np.cos(angle)])
    if reverse:
        return _unit(-tangent(arc.end_angle)), _unit(-tangent(arc.start_angle))
    return _unit(tangent(arc.start_angle)), _unit(tangent(arc.end_angle))


def _angle(a: Vector, b: Vector) -> float:
    return float(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0)))


def _mark_smooth(chain: List[ProfileSegment], closed: bool = False) -> List[ProfileSegment]:
    for i, seg in enumerate(chain):
        if i == 0 and not closed:
            seg.smooth = False
            continue
        seg.smooth = _angle(chain[i - 1].end_tangent, seg.start_tangent) < SMOOTH_ANGLE
    return chain


def half_pitch(parts: Sequence[Part]) -> List[ProfileSegment]:
    """Orient the right half of a pitch (space centre to tooth centre) and give
    every curve its end tangents."""

    parts = [p for p in parts if p.curve is not None]
    curves, known = [], []
    for i, part in enumerate(parts):
        curve, start_t, end_t = part.curve, part.start_tangent, part.end_tangent
        # Run head to tail: the end nearer to the previous curve comes first.
        a, b = _ends(curve, False)
        if i == 0:
            other = _ends(parts[1].curve, False) if len(parts) > 1 else (b, b)
            near = min(np.hypot(*(a - o)) for o in other)
            far = min(np.hypot(*(b - o)) for o in other)
            reverse = near < far
        else:
            prev_end = _ends(*curves[-1])[1]
            reverse = np.hypot(*(b - prev_end)) < np.hypot(*(a - prev_end))
        if isinstance(curve, Spline):
            if reverse:
                curve = Spline(vertices=list(reversed(curve.vertices)))
                start_t, end_t = ((None if end_t is None else (-end_t[0], -end_t[1])),
                                  (None if start_t is None else (-start_t[0], -start_t[1])))
            curve = Spline(vertices=[(float(x), float(y)) for x, y in curve.vertices])
            curves.append((curve, False))
            known.append([start_t, end_t])
        else:
            curves.append((curve, reverse))
            known.append(list(_arc_tangents(curve, reverse)))

    # A spline end tangent to its neighbour by construction takes the
    # neighbour's (exact) tangent; the first curve starts on the space centre
    # line, where a curve meeting its mirror image is tangent to the circle.
    for i, part in enumerate(parts):
        if known[i][0] is None:
            if i > 0 and part.smooth_start and known[i - 1][1] is not None:
                known[i][0] = known[i - 1][1]
            elif i == 0:
                start = _ends(*curves[0])[0]
                if abs(start[1]) < JOIN_TOLERANCE * max(1.0, abs(start[0])):
                    known[i][0] = _unit((-start[1], start[0])) if start[0] >= 0 else _unit((start[1], -start[0]))
        if known[i][1] is None and i + 1 < len(parts) and parts[i + 1].smooth_start \
                and known[i + 1][0] is not None:
            known[i][1] = known[i + 1][0]
    chain = []
    for (curve, reverse), (start_t, end_t), part in zip(curves, known, parts, strict=True):
        if start_t is None or end_t is None:
            fit = points_tangents(curve.vertices)
            start_t = fit[0] if start_t is None else start_t
            end_t = fit[1] if end_t is None else end_t
        chain.append(ProfileSegment(role=part.role, side="right", curve=curve,
                                    start_tangent=_unit(start_t), end_tangent=_unit(end_t),
                                    reverse=reverse))
    return _mark_smooth(chain)


def _mirrored(seg: ProfileSegment) -> ProfileSegment:
    """``seg`` reflected in the x axis and run the other way (so the chain stays head to tail)."""

    if isinstance(seg.curve, Spline):
        curve = Spline(vertices=[(x, -y) for x, y in reversed(seg.curve.vertices)])
    else:
        arc = seg.curve
        curve = Arc(center=(arc.center[0], -arc.center[1]), radius=arc.radius,
                    start_angle=-arc.end_angle, end_angle=-arc.start_angle)
    (sx, sy), (ex, ey) = seg.start_tangent, seg.end_tangent
    return ProfileSegment(role=seg.role, side="left", curve=curve,
                          start_tangent=(-ex, ey), end_tangent=(-sx, sy), reverse=seg.reverse)


def _same_circle(a: ProfileSegment, b: ProfileSegment) -> bool:
    if not (isinstance(a.curve, Arc) and isinstance(b.curve, Arc)) or a.reverse != b.reverse:
        return False
    tol = JOIN_TOLERANCE * max(1.0, a.curve.radius)
    return (abs(a.curve.radius - b.curve.radius) < tol
            and np.hypot(a.curve.center[0] - b.curve.center[0],
                         a.curve.center[1] - b.curve.center[1]) < tol
            and np.hypot(*(a.end - b.start)) < tol and a.role == b.role)


def _joined(a: ProfileSegment, b: ProfileSegment) -> ProfileSegment:
    """One arc for two touching arcs of the same circle (travelled the same way)."""

    first, second = a.curve, b.curve
    span = second.end_angle - second.start_angle
    if a.reverse:  # clockwise: the second arc continues below the first one's start
        start, end = first.start_angle - span, first.end_angle
    else:
        start, end = first.start_angle, first.end_angle + span
    arc = Arc(center=first.center, radius=first.radius, start_angle=float(start), end_angle=float(end))
    side = a.side if a.side == b.side else None
    return ProfileSegment(role=a.role, side=side, curve=arc, start_tangent=a.start_tangent,
                          end_tangent=b.end_tangent, reverse=a.reverse, smooth=a.smooth)


def _merge_arcs(chain: List[ProfileSegment], closed: bool) -> List[ProfileSegment]:
    out: List[ProfileSegment] = []
    for seg in chain:
        if out and _same_circle(out[-1], seg):
            out[-1] = _joined(out[-1], seg)
        else:
            out.append(seg)
    if closed and len(out) > 1 and _same_circle(out[-1], out[0]):
        out[0] = _joined(out.pop(), out[0])
    return out


def pitch_chain(parts: Sequence[Part], internal: bool = False) -> List[ProfileSegment]:
    """One pitch, from the tooth centre line at ``-pitch/2`` to the one at ``+pitch/2``.

    ``parts`` is the right half (space centre to tooth centre, as drawn); the
    left half is its mirror image.  For an internal gear the roles become the
    ring's; the sides stay as seen from the datum face (see the module notes).
    """

    right = half_pitch(parts)
    left = [_mirrored(seg) for seg in reversed(right)]
    chain = _mark_smooth(_merge_arcs(left + right, closed=False))
    if internal:
        chain = [replace(seg, role=_RING_ROLE[seg.role]) for seg in chain]
    return chain


def _rotated(seg: ProfileSegment, angle: float) -> ProfileSegment:
    c, s = np.cos(angle), np.sin(angle)

    def rot(v):
        return (float(c * v[0] - s * v[1]), float(s * v[0] + c * v[1]))

    if isinstance(seg.curve, Spline):
        curve = Spline(vertices=[rot(v) for v in seg.curve.vertices])
    else:
        arc = seg.curve
        curve = Arc(center=rot(arc.center), radius=arc.radius,
                    start_angle=float(arc.start_angle + angle), end_angle=float(arc.end_angle + angle))
    return replace(seg, curve=curve, start_tangent=rot(seg.start_tangent),
                   end_tangent=rot(seg.end_tangent))


def gear_outline(profile: StructuredToothProfile, teeth: int, pitch_angle: float,
                 rim_radius: Optional[float] = None) -> GearOutline:
    """Closed outline of the whole gear in its own frame (gear centre at the origin).

    The pitch of ``profile.segments`` is repeated ``teeth`` times, turned by
    ``pitch_angle`` each time (as the DXF draws the gear), and the top lands
    that meet on the tooth centre lines become single arcs.  The tooth loop runs
    counter-clockwise.  An internal gear needs ``rim_radius`` (mm): its material
    lies between the tooth loop and that circle.
    """

    if not profile.segments:
        raise ValueError("The profile has no outline chain.")
    teeth = int(abs(teeth))
    loop: List[ProfileSegment] = []
    for k in range(teeth):
        loop.extend(_rotated(seg, k * pitch_angle) for seg in profile.segments)
    loop = _mark_smooth(_merge_arcs(loop, closed=True), closed=True)
    if not profile.internal:
        return GearOutline(outer=loop)
    largest = max(float(np.max(np.hypot(*seg.points().T))) for seg in loop)
    if rim_radius is None or not rim_radius > largest:
        raise ValueError(f"An internal gear needs a rim radius above its root radius "
                         f"{largest:.4f} mm (got {rim_radius}).")
    rim = ProfileSegment(role="rim", side=None,
                         curve=Arc(center=(0.0, 0.0), radius=float(rim_radius), start_angle=0.0,
                                   end_angle=float(2 * np.pi)),
                         start_tangent=(0.0, 1.0), end_tangent=(0.0, 1.0), smooth=True)
    return GearOutline(outer=[rim], holes=[loop])


def chain_gap(chain: Sequence[ProfileSegment], closed: bool = False) -> float:
    """Largest distance (mm) between the end of a curve and the start of the next."""

    pairs = list(pairwise(chain)) + ([(chain[-1], chain[0])] if closed else [])
    return max((float(np.hypot(*(a.end - b.start))) for a, b in pairs), default=0.0)
