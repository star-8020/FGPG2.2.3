"""Mating-optimised roots of a pinion and its rack: each fitted to the path of the other's tip.

**The pinion's root** (:class:`RackTooth`).

:mod:`.mating_fit` finds the largest circular-arc root fillet (ISO 21771-1:2024, Annex A.2.3 and A.2.4)
that clears the mating tooth over the whole mesh.  Here the mate is a rack: while the pinion turns
by ``phi`` its teeth move by ``r phi`` along the pitch line, whatever the distance of the datum line
from the pinion's axis.  As with a gear, that distance is made smaller by the allowance
``delta_a``, and the rack tooth lies against the flank being checked; with modified
flanks the shift that lays it there is found for every position.

Frame of the rack tooth: first coordinate the height over the datum line, second the distance from
the middle of the tooth, both in the transverse section (mm).

**The rack's root** (:func:`fit_rack_root`).  The largest arc in the *normal* section, which is the section of
the form tool that cuts a rack, tangent to the flank (with its modifications) and to the root line; or a
full round root, whose bottom is higher.  It never goes below the root line.  The arc clears the pinion's whole
tooth (flanks with their modifications, chamfer, tip round, tip circle) at every position of the
mesh, with the axis nearer by the allowance and the tooth against the flank, and it ends below
the part of the flank that the pinion touches.  The teeth of a helical rack are straight, so
what the pinion reaches in the transverse section, ``cos(beta)`` narrower, is what it reaches in the
normal one.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

from .mating_fillet import FilletNotFound
from .mating_fit import FLANK_POINTS, FitGear
from .tool_curves import ToolCurve

# Points of each curve at the tip of the rack tooth.
TIP_POINTS = 300


@dataclass(frozen=True)
class _Taken:
    """How much a modification takes off the rack's flank at most (what :mod:`.mating_fit` asks of one)."""

    most: float
    root_end: float = 0.0
    tip_end: float = 1.0

    def amount(self, at) -> np.ndarray:
        return np.full(np.shape(at), self.most)


class _RackMotion:
    """The rack tooth in the frame of the pinion, whose tooth space is centred on +x."""

    external = True
    offset = 0.0

    def __init__(self, work: FitGear, mate: "RackTooth", a: float):
        self.a, self.radius = float(a), mate.pitch_radius

    def to_work(self, points: np.ndarray, phi: np.ndarray, theta) -> np.ndarray:
        """Complex positions (``len(phi) x len(points)``) of points of the rack tooth; ``theta`` is its
        shift along the pitch line beside the rolling, as an angle of the pinion."""

        return self.at(points[:, 0] + 1j * points[:, 1], np.asarray(phi)[:, None],
                       np.broadcast_to(theta, np.shape(phi))[:, None])

    def at(self, q: np.ndarray, phi: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """The same for points ``q`` (height + i across) at their own ``phi`` and ``theta``."""

        return (self.a - q + 1j * self.radius * (theta + phi)) * np.exp(-1j * phi)


@dataclass(repr=False)
class RackTooth(FitGear):
    """A rack tooth in mesh with a pinion (``teeth`` and ``base_radius`` are the pinion's).

    Attributes:
        pitch_radius: The pinion's reference circle, which rolls on the rack.
        alpha_t: Transverse pressure angle (rad).
        tip_form: Height over the datum line where the rack's flank ends at its tip.
        distance: Pinion axis to the rack's datum line.
        half: Points of one half of the tooth, from the root end of its flank to the middle of its tip.
        taken: The largest amount (mm) of its modifications.
    """

    pitch_radius: float = 0.0
    alpha_t: float = 0.0
    tip_form: float = 0.0
    distance: float = 0.0
    half: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    taken: float = 0.0

    def __repr__(self) -> str:      # the found fillets are kept by it
        points = hashlib.sha256(np.ascontiguousarray(self.half).tobytes()).hexdigest()
        return (f"RackTooth({self.teeth}, {self.base_radius!r}, {self.pitch_radius!r}, {self.alpha_t!r}, "
                f"{self.tip_form!r}, {self.distance!r}, {points})")

    def tooth(self, root_roll: float) -> np.ndarray:
        return self.half

    def motion_about(self, work: FitGear, a: float) -> _RackMotion:
        return _RackMotion(work, self, a)

    def nearest(self, work: FitGear) -> float:
        return 0.0

    def start_of_contact(self, work: FitGear, a: float) -> Tuple[float, float]:
        sine = float(np.sin(self.alpha_t))
        roll = self.pitch_radius * sine - (self.pitch_radius - a + self.tip_form) / sine
        return float(np.hypot(work.base_radius, max(roll, 0.0))), float(roll)


def rack_tooth(curves: Sequence[ToolCurve], teeth: int, pitch_radius: float, alpha_t: float, cos_beta: float,
               distance: float, taken: float = 0.0) -> RackTooth:
    """The mate for a pinion with ``teeth`` teeth from the half tooth ``curves`` of the rack in its
    normal section (from the middle of the tip to the middle of the space, :class:`.rack.RackPair`)."""

    flank = [curve for curve in curves if curve.role == "flank"]
    tip = [curve for curve in curves if curve.role in ("top_land", "tip_round", "tip_chamfer")]
    parts: List[np.ndarray] = []
    for curve in [*tip, *flank]:
        points = curve.sample(FLANK_POINTS if curve.role == "flank" else TIP_POINTS)
        parts.append(np.column_stack([points[:, 1], points[:, 0] / cos_beta]))
    return RackTooth(
        teeth=int(teeth), internal=False, base_radius=float(pitch_radius * np.cos(alpha_t)), start_angle=0.0,
        root_radius=0.0, tip_radius=float(tip[0].start[1]), tip_roll=0.0,
        relief_at=lambda roll: _Taken(float(taken)) if taken > 0 else None, tip_points=lambda roll: (None, 0.0),
        pitch_radius=float(pitch_radius), alpha_t=float(alpha_t), tip_form=float(flank[0].start[1]),
        distance=float(distance), half=np.vstack(parts)[::-1], taken=float(taken))


# --- The rack's own root, against the path of the pinion's tip ---------------------------------

# Positions of the mesh per pitch at which the contact of the flanks is found, and at which the
# pinion's tooth is set against the fillet.
CONTACT_STEPS, SWEEP_STEPS = 240, 2400
# How far (x m) the pinion's tooth may reach past the fillet: rounding error.
ROOT_TOLERANCE = 1e-7


@dataclass(frozen=True)
class RackSpace:
    """The tooth space of a rack whose root is fitted, in the normal section (mm).

    Attributes:
        flank: ``flank(y, low)``: distance of the flank from the middle of the rack tooth at the heights
            ``y`` over the datum line, and its angle to the height (rad), when it ends at the
            height ``low`` at its root (where its modifications have their full amount).
        middle: Half the normal pitch, the middle of the space.
        bottom: Height of the nominal root line (negative).
        tip_form: Height where the flank ends at the tip.
        cos_beta: Cosine of the helix angle: lengths of the transverse section are ``1 / cos_beta`` longer.
    """

    flank: Callable[[np.ndarray, float], Tuple[np.ndarray, np.ndarray]]
    middle: float
    bottom: float
    tip_form: float
    cos_beta: float


@dataclass(frozen=True)
class RackRoot:
    """The fitted root of a rack (mm, normal section; heights over the datum line).

    ``low``: where the arc joins the flank; ``contact_end``: where the contact with the pinion ends at the
    nominal distance and at the one made smaller by the allowance; ``clearance``: smallest
    distance to the pinion's tooth over the mesh, at the latter.
    """

    radius: float
    low: float
    bottom: float
    full: bool
    contact_end: Tuple[float, float]
    clearance: float
    allowance: float

    def to_dict(self) -> Dict[str, object]:
        """For the run record (depths below the datum line)."""
        return {
            "radius_mm": self.radius,
            "full_root_radius": self.full,
            "root_form_depth_mm": -self.low,
            "root_depth_mm": -self.bottom,
            "contact_depth_mm": -self.contact_end[0],
            "contact_depth_at_min_distance_mm": -self.contact_end[1],
            "least_clearance_mm": max(self.clearance, 0.0),
            "allowance_mm": self.allowance,
        }


def _pinion_path(space: RackSpace, pinion: FitGear, tooth: np.ndarray, pitch_radius: float, alpha_t: float,
                 distance: float, low: float, below: float) -> np.ndarray:
    """Points ``(x, y)`` (normal section) that the pinion's tooth reaches below the height ``below`` in the space,
    while it rolls along the rack against the flank at x < ``space.middle``.

    ``tooth``: one half of it (+y side), the tooth centred on +x.
    """

    half = np.vstack([tooth, tooth * np.array([1.0, -1.0])])
    q = half[:, 0] + 1j * half[:, 1]
    turn = 2.0 * np.pi / pinion.teeth

    def placed(points, phi, shift=0.0):
        """The tooth in the middle of the space at phi = 0, pointing down, then rolled by ``phi``."""
        centre = space.middle / space.cos_beta + pitch_radius * np.asarray(phi)[:, None] - np.reshape(shift, (-1, 1))
        z = centre + 1j * distance + points[None, :] * np.exp(1j * (-0.5 * np.pi - np.asarray(phi)[:, None]))
        return z.real * space.cos_beta, z.imag

    # How far the tooth can move towards the flank, for each angle, by the nearest of all tooth pairs.
    reach = float(np.arccos(np.clip((distance - space.tip_form) / pinion.tip_radius, -1.0, 1.0)))
    pairs = int(np.ceil(reach / turn)) + 1
    steps = (np.arange(CONTACT_STEPS) / CONTACT_STEPS - 0.5) * turn
    room = np.full((2 * pairs + 1, CONTACT_STEPS), np.inf)
    for k in range(-pairs, pairs + 1):
        x, y = placed(q, steps + k * turn)
        on = (y >= low) & (y <= space.tip_form)
        gap = np.full(x.shape, np.inf)
        gap[on] = x[on] - space.flank(y[on], low)[0]
        room[k + pairs] = gap.min(axis=1)
    room = room.min(axis=0) / space.cos_beta
    if not np.all(np.isfinite(room)):
        raise ValueError("The pinion does not touch the rack all the time (mating-optimised root of the rack).")
    # Against the other flank of the space there has to be room left.
    far = np.inf
    for k in range(-pairs, pairs + 1):
        x, y = placed(q, steps + k * turn, room)
        on = (y >= low) & (y <= space.tip_form)
        if on.any():
            far = min(far, float(np.min(2 * space.middle - x[on] - space.flank(y[on], low)[0])))
    if far < -1e-9 * space.middle:
        raise ValueError("The centre distance allowance of the mating-optimised fillet is too large: nearer by the "
                         "allowance the teeth of pinion and rack jam (no backlash left). Reduce the allowance.")

    def shift(phi):
        return np.interp(np.asarray(phi) / turn, np.append(steps, 0.5 * turn) / turn, np.append(room, room[0]),
                         period=1.0)

    wide = float(np.arccos(np.clip((distance - below) / pinion.tip_radius, -1.0, 1.0))) + 0.5 * turn
    phi = np.arange(-wide, wide, turn / SWEEP_STEPS)
    near = np.abs(q) > distance - below - 1e-9
    points = q[near]
    found = []
    for part in np.array_split(phi, max(1, len(phi) * len(points) // 400000)):
        x, y = placed(points, part, shift(part))
        on = y < below
        found.append(np.column_stack([x[on], y[on]]))
    return np.vstack(found)


def _root_arc(space: RackSpace, low: float) -> Tuple[float, np.ndarray, float, bool, float]:
    """The arc tangent to the flank at the height ``low`` and to the nominal root line, or, where it would pass
    the middle of the space, centred on it (a full round root, whose bottom is then higher):
    ``(radius, centre, bottom, full, angle of the flank)``."""

    x, lean = (float(v) for v in space.flank(np.array(low), low))
    radius = (low - space.bottom) / (1.0 - np.sin(lean))
    if x + radius * np.cos(lean) < space.middle:
        return radius, np.array([x + radius * np.cos(lean), space.bottom + radius]), space.bottom, False, lean
    radius = (space.middle - x) / np.cos(lean)
    centre = np.array([space.middle, low + radius * np.sin(lean)])
    return radius, centre, float(centre[1] - radius), True, lean


def _past_arc(points: np.ndarray, radius: float, centre: np.ndarray, lean: float, full: bool) -> np.ndarray:
    """How far each of ``points`` reaches past the arc into the rack (negative: it stays clear by that much;
    ``-inf``: it lies beside the arc)."""

    vx, vy = points[:, 0] - centre[0], points[:, 1] - centre[1]
    # The arc runs from the flank (direction pi + lean) to straight down; then the root line, if any.
    on = (vx <= 0) & (vx * np.sin(lean) - vy * np.cos(lean) >= -1e-12)
    out = np.full(len(points), -np.inf)
    out[on] = np.sqrt(vx[on] ** 2 + vy[on] ** 2) - radius
    if not full:
        flat = vx > 0
        out[flat] = -vy[flat] - radius
    return out


def fit_rack_root(space: RackSpace, pinion: FitGear, root_roll: float, pitch_radius: float, alpha_t: float,
                  distance: float, allowance: float, low: float) -> RackRoot:
    """The largest root arc of the rack that clears the pinion's tooth over the whole mesh.

    It is tangent to the flank and to the root line (or a full round root), ends below the part of the
    flank that the pinion touches, and clears the tooth with the pinion nearer by ``allowance`` and against
    the flank.  ``low``: the height where the flank ends for the amounts of its
    modifications while the path of the pinion is found (the one of the round before).

    Raises:
        FilletNotFound: No arc clears the tooth.
        ValueError: The allowance leaves no backlash.
    """

    sine = float(np.sin(alpha_t))
    roll = pinion.base_radius * pinion.tip_roll

    def contact_end(at):
        return float(at - pitch_radius + (pitch_radius * sine - roll) * sine)

    a = distance - allowance
    highest = contact_end(a)
    if highest <= space.bottom:
        raise FilletNotFound("the pinion's tip reaches the root line of the rack")
    tooth = pinion.tooth(root_roll)
    path = _pinion_path(space, pinion, tooth, pitch_radius, alpha_t, a, max(low, space.bottom), highest)
    tolerance = ROOT_TOLERANCE * space.middle

    def past(y, points):
        radius, centre, _, full, lean = _root_arc(space, y)
        return _past_arc(points, radius, centre, lean, full) if radius > 0 else np.full(len(points), np.inf)

    def clears(y, points):
        return not np.any(past(y, points) > tolerance)

    grid = np.linspace(space.bottom, highest, 61)[1:]
    good = [y for y in grid if clears(y, path[::16])]
    while good and not clears(good[-1], path):
        good.pop()
    if not good:
        raise FilletNotFound("no arc tangent to the rack's flank and root line clears the pinion's tip")
    best = good[-1]
    if best < grid[-1]:
        worse = grid[int(np.searchsorted(grid, best)) + 1]
        near = path[past(worse, path) > tolerance]      # the arcs grow: only these can stop a smaller one
        for _ in range(45):
            middle = 0.5 * (best + worse)
            best, worse = (middle, worse) if clears(middle, near) else (best, middle)
    radius, centre, bottom, full, lean = _root_arc(space, best)
    clearance = -float(past(best, path).max())
    return RackRoot(radius=float(radius), low=float(best), bottom=float(bottom), full=full,
                    contact_end=(contact_end(distance), highest),
                    clearance=clearance, allowance=float(allowance))
