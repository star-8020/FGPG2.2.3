"""Ring pins that give: hollow pins, and how much the pins of a cycloidal reducer should give.

With errors of the pins' places a few rigid pins carry most of the load, the more so the more pins there are.  Pins
that give by more than the errors share it again; the price is the turn of the output under load.  docs/cycloidal-load.md
has the sources and the checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .cycloidal_load import LoadResult

# Bore / diameter within which a pin is calculated as a ring: below it is nearly solid, above it is a foil.
LEAST_HOLLOW, MOST_HOLLOW = 0.3, 0.9
# Shape factor for the shear of a rectangle.
SHEAR = 1.2
# The bottom of a ring pressed in the middle leaves a seat that is wider by more than this times what the ring gives:
# the change of curvature there, M / (E I), over the give of a thin ring.
SEAT = (1 / np.pi) / (np.pi / 4 - 2 / np.pi)
# A thin ring pressed into a half round seat without clearance gives this many times less.
CLOSE_SEAT = 11
# The search: the first pins give this share of the error under the largest force, the next ones twice as much each time.
FIRST_GIVE = 0.25
# It ends where the output turns this many times as far as with rigid pins.
MOST_TURN = 4.0
# Sums of the shares up to this many times the least one count as equally good; rigid pins have 2.
AS_GOOD = 1.01


@dataclass(frozen=True)
class HollowPin:
    """A hollow pin between the disc and the bottom of its seat, free to widen sideways (N, mm).

    The ring under two opposite forces with its thick-wall terms (Roark's Formulas, 7th edition, table 9.2, case 1); as
    long as the disc is wide, so in plane strain.
    """

    radius: float
    bore: float             # radius
    width: float            # of one disc
    modulus: float = 206e3
    poisson: float = 0.3

    def __post_init__(self) -> None:
        if not LEAST_HOLLOW <= self.hollow <= MOST_HOLLOW:
            raise ValueError(f"The bore of hollow ring pins must be from {LEAST_HOLLOW:g} to {MOST_HOLLOW:g} of their diameter: "
                             f"{2 * LEAST_HOLLOW * self.radius:.4f} to {2 * MOST_HOLLOW * self.radius:.4f} mm "
                             f"(got {2 * self.bore:g}).")

    @property
    def hollow(self) -> float:
        return self.bore / self.radius

    @property
    def wall(self) -> float:
        return self.radius - self.bore

    def _ring(self) -> Tuple[float, float, float]:
        """Mean radius, distance of the neutral axis from it, and share of it."""

        mean = 0.5 * (self.radius + self.bore)
        off = mean - self.wall / np.log(self.radius / self.bore)
        return mean, off, off / mean

    @property
    def stiffness(self) -> float:
        """Force per change of the diameter along it (N/mm), without the flattening at the contacts."""

        mean, off, alpha = self._ring()
        beta = 2 * SHEAR * (1 + self.poisson) * alpha
        bending = self.modulus / (1 - self.poisson ** 2) * self.width * self.wall * off * mean
        k1, k2 = 1 - alpha + beta, 1 - alpha
        return bending / (mean ** 3 * (np.pi * k1 / 4 - 2 * k2 ** 2 / np.pi))

    def stresses(self, force: float) -> Tuple[float, float, float]:
        """Stress around the pin (N/mm^2) under ``force``: in the bore under the load, and a quarter turn from there
        in the bore and outside."""

        mean, off, alpha = self._ring()
        area, k2 = self.width * self.wall, 1 - alpha
        neutral = mean - off

        def bent(moment, normal, at):
            return force * (mean * moment * (neutral - at) / (area * off * at) + normal / area)
        beside = k2 / np.pi - 0.5
        return bent(k2 / np.pi, 0.0, self.bore), bent(beside, -0.5, self.bore), bent(beside, -0.5, self.radius)

    def seat_clearance(self, force: float) -> float:
        """Least radial clearance (mm) of the seat that leaves the pin free to widen under ``force``."""

        return SEAT * force / self.stiffness


def hollow_pin(radius: float, width: float, modulus: float, stiffness: float) -> Optional[HollowPin]:
    """The hollow pin of this stiffness (N/mm), or ``None`` when it would be too thick or too thin for one."""

    def of(hollow):
        return HollowPin(radius, hollow * radius, width, modulus)
    if not of(MOST_HOLLOW).stiffness <= stiffness <= of(LEAST_HOLLOW).stiffness:
        return None
    return of(brentq(lambda h: np.log(of(h).stiffness / stiffness), LEAST_HOLLOW, MOST_HOLLOW, xtol=1e-9))


@dataclass
class Tried:
    """Pins of one stiffness (N/mm; None: rigid) with the profile made for them."""

    stiffness: Optional[float]
    load: LoadResult
    preload: Optional[float] = None     # mm, where it was searched too
    stands: Optional[float] = None      # form error of the discs (mm, +/-) that this design stands

    def worth(self, rigid: LoadResult) -> float:
        """Largest pressure and turn under the torque, each as a share of that with rigid pins, added."""

        return self.load.peak_pressure / rigid.peak_pressure + self.load.turn / rigid.turn


def best_give(load_of: Callable[[Optional[float]], LoadResult], error: float, softest: float,
              limit: Optional[float] = None) -> Tuple[Tried, List[Tried]]:
    """How much the pins should give: the best one, and all that were tried, from rigid to soft.

    Without ``limit`` the sum of :meth:`Tried.worth` is made small, where nearly equal with the softer pins (FGPG's own
    choice); with it (N/mm^2) the stiffest
    pins are taken with which the largest pressure stays below it.

    Args:
        load_of: The load with pins of a stiffness (N/mm), the profile searched for them.
        error: Error of the pins' places (mm).
        softest: Least stiffness to try (N/mm).
    """

    rigid = Tried(None, load_of(None))
    tried = [rigid]

    def attempt(stiffness):
        tried.append(Tried(stiffness, load_of(stiffness)))
        return tried[-1]

    def good(one):
        return one.load.peak_pressure <= limit

    stiffness = rigid.load.peak_force / (FIRST_GIVE * error)
    if limit is not None and good(rigid):
        return rigid, tried
    best = rigid
    while stiffness > softest:
        one = attempt(stiffness)
        if one.load.turn > MOST_TURN * rigid.load.turn:
            break
        if limit is not None:
            if good(one):
                best = one
                break
        elif one.worth(rigid.load) < best.worth(rigid.load):
            best = one
        elif one.worth(rigid.load) > best.worth(rigid.load) + 0.15:
            break
        stiffness /= 2
    if limit is not None:
        if best is rigid:
            least = min(tried, key=lambda one: one.load.peak_pressure)
            raise ValueError(f"Pins that give bring the largest pressure down to {least.load.peak_pressure:.0f} N/mm^2, not to the limit "
                             f"of {limit:g}: a wider disc, more or thicker pins, smaller errors or less torque help.")
        low, high = np.log(best.stiffness), np.log(2 * best.stiffness)
        for _ in range(4):
            one = attempt(float(np.exp(0.5 * (low + high))))
            if good(one):
                best, low = one, np.log(one.stiffness)
            else:
                high = np.log(one.stiffness)
    elif best is not rigid:
        for factor in (np.sqrt(2), 1 / np.sqrt(2)):
            if best.stiffness * factor > softest:
                attempt(best.stiffness * factor)
        # The least is flat: of what is as good, the pins with the lower pressure.
        least = min(one.worth(rigid.load) for one in tried)
        best = rigid if AS_GOOD * least > 2 else min(
            (one for one in tried if one.worth(rigid.load) <= AS_GOOD * least), key=lambda one: one.load.peak_pressure)
    return best, sorted(tried, key=lambda one: -np.inf if one.stiffness is None else -one.stiffness)
