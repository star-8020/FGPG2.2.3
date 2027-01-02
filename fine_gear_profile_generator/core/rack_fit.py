"""The rack tooth as the mate that a mating-optimised root fillet is fitted to.

:mod:`.mating_fit` finds the largest circular-arc root fillet (ISO 21771-1:2024, Annex A.2.3 and A.2.4)
that clears the mating tooth over the whole mesh.  Here the mate is a rack: while the pinion turns
by ``phi`` its teeth move by ``r phi`` along the pitch line, whatever the distance of the datum line
from the pinion's axis.  As with a gear, that distance is made smaller by the allowance
``delta_a``, and the rack tooth lies against the flank being checked; with modified
flanks the shift that lays it there is found for every position.

Frame of the rack tooth: first coordinate the height over the datum line, second the distance from
the middle of the tooth, both in the transverse section (mm).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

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
