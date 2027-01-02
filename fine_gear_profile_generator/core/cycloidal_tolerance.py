"""How much a cycloidal disc may be off: random errors of its edge, and the tolerance a reducer stands.

**Errors of a disc** (:class:`DiscErrors`) are a random mixture of what machines leave: waves once to three times round the disc
(run-out, oval and three-cornered discs), lobes that stand too high or a little turned, a form that is the same on every
lobe, and roughness without any order.  Each disc is scaled so that it reaches its tolerance somewhere.  Its mean is
taken out: what a whole disc is too large or small is met by choosing the pins' diameter, and what is left of it is an error of
its own (``size_error``).
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.interpolate import PchipInterpolator

from .cycloidal_load import Mesh, Places, Setup, State, all_errors, places_of, play_of

# Every so many positions are of one reducer, with a disc of its own; each position looks at other lobes of it.
REDUCERS = 120
# Waves of the form that all lobes have in common, and waves round the disc.
FORM_WAVES, ROUND_WAVES = 4, 3
SEED_OF_DISCS = 1000


class DiscErrors:
    """The edges of ``count`` discs as made, as shares -1 to 1 of their tolerance, outwards positive."""

    def __init__(self, lobes: int, shortening: float, count: int, rng: np.random.Generator):
        self.lobes, self.shortening = lobes, shortening
        order = np.arange(1, FORM_WAVES + 1)
        self.parts = [
            rng.normal(size=(count, ROUND_WAVES, 2)),                     # round the disc
            rng.uniform(-1, 1, (count, lobes, 2)),                         # each lobe: height, turn
            rng.normal(size=(count, FORM_WAVES, 2)) / order[:, None]]      # the same form on all lobes
        self.weights = rng.dirichlet(np.ones(4), count)
        # Every part is brought to 1 at most, then their mixture.
        psi = np.tile(np.linspace(-np.pi, np.pi, 48, endpoint=False), lobes)
        lobe = np.repeat(np.arange(lobes), 48)
        every = np.broadcast_to(np.arange(count)[:, None], (count, psi.size))
        self.scale = np.ones((count, 3))
        self.mean, self.size = np.zeros(count), np.ones(count)
        self.scale = np.stack([1 / np.abs(one).max(1) for one in self._smooth(every, lobe, psi)], axis=-1)
        mixed = self._mixed(every, lobe, psi)
        self.mean = mixed.mean(1)
        self.size = np.abs(mixed - self.mean[:, None]).max(1) + self.weights[:, 3]

    def _smooth(self, disc, lobe, psi):
        round_it = (psi + 2 * np.pi * lobe) / self.lobes
        waves, each, form = self.parts
        one = sum(waves[disc, k, 0] * np.cos((k + 1) * round_it) + waves[disc, k, 1] * np.sin((k + 1) * round_it)
                  for k in range(ROUND_WAVES))
        # A lobe that is turned stands out on one flank as far as its normal leans.
        lean = self.shortening * np.sin(psi) / np.sqrt(1 + self.shortening ** 2 - 2 * self.shortening * np.cos(psi))
        two = each[disc, lobe, 0] + each[disc, lobe, 1] * lean
        three = sum(form[disc, k, 0] * np.cos((k + 1) * psi) + form[disc, k, 1] * np.sin((k + 1) * psi)
                    for k in range(FORM_WAVES))
        return [one * self.scale[disc, 0], two * self.scale[disc, 1], three * self.scale[disc, 2]]

    def _mixed(self, disc, lobe, psi):
        return sum(self.weights[disc, k] * one for k, one in enumerate(self._smooth(disc, lobe, psi)))

    def __call__(self, disc: np.ndarray, lobe: np.ndarray, psi: np.ndarray, rough: np.ndarray) -> np.ndarray:
        """Error at the place ``psi`` of a lobe of a disc; ``rough``: random numbers from -1 to 1."""

        return (self._mixed(disc, lobe, psi) - self.mean[disc] + self.weights[disc, 3] * rough) / self.size[disc]


def shares(setup: Setup, psi: np.ndarray, seed: int) -> np.ndarray:
    """Errors of the discs at the places ``psi`` ``(position, disc x pin)``, as shares of their tolerance."""

    rng = np.random.default_rng(SEED_OF_DISCS + seed)
    count, D, N, Z = len(psi), setup.together, setup.pins, setup.lobes
    made = DiscErrors(Z, setup.eccentricity * N / setup.pin_circle_radius, REDUCERS * D, rng)
    reducer = np.arange(count) % REDUCERS
    disc = np.repeat(reducer[:, None] * D + np.arange(D), N, axis=1)
    # A whole number of lobes lies between one pin and the next; which lobe is at the first pin is random.
    lobe = (np.tile(np.arange(N), D) + np.repeat(rng.integers(0, Z, (count, D)), N, axis=1)) % Z
    return made(disc, lobe, psi, rng.uniform(-1, 1, psi.shape))


def disc_errors(setup: Setup, psi: np.ndarray, seed: int) -> np.ndarray:
    """Errors (mm) of the discs' edges at the places ``psi``, outwards positive."""

    found = setup.disc_error * shares(setup, psi, seed) if setup.disc_error else np.zeros_like(psi)
    if setup.size_error:
        size = np.random.default_rng(SEED_OF_DISCS + seed + 500).uniform(-1, 1, (REDUCERS * setup.together,))
        reducer = np.arange(len(psi)) % REDUCERS
        found = found + setup.size_error * np.repeat(size.reshape(REDUCERS, -1)[reducer], setup.pins, axis=1)
    return found


# --- What a design stands ----------------------------------------------------------------------

# Without a limit of the pressure given: this many times that of the theoretical profile without clearance or errors, with
# nothing that gives but contacts and bearing.
PRESSURE_RISE = 1.25
# Most play (rad) in 95 of 100 positions: 0.1 arc minutes.
PLAY_LIMIT = np.deg2rad(0.1 / 60)
# The largest tolerance (mm) that is looked for, and how finely.
MOST_TOLERANCE, FINE = 0.05, 1e-4
SHARE = 0.95


# Positions of a trial, and the random numbers of those that a tolerance is found with, all of which have to keep the limits;
# with the last ones a band is checked.
TRIAL_POSITIONS, SEEDS, CHECK_SEED = 360, (3, 76), 77
# Positions without errors.
QUIET = 48


class Trial:
    """A design in the positions of an examination with errors, whose discs can be made larger or smaller at every place."""

    def __init__(self, setup: Setup, mesh_at: Callable[[Places, np.ndarray], Mesh], limit: float, positions: int = TRIAL_POSITIONS,
                 seed: int = 1):
        self.setup, self.limit = setup, limit
        self.places = places_of(setup, positions)
        others = replace(setup, disc_error=0.0)
        self.mesh = mesh_at(self.places, all_errors(others, self.places, seed))
        self.errors = shares(setup, self.places.psi, seed)
        self.torque = setup.torque / setup.discs
        self.start = self.mesh.balance(self.torque)

    def _loaded(self, added: np.ndarray) -> Tuple[Mesh, State]:
        mesh = copy(self.mesh)
        mesh.gap = self.mesh.gap - added
        state = mesh.balance(self.torque, start=self.start)
        return mesh, state if state.converged else mesh.balance(self.torque)

    def wander(self, added: np.ndarray) -> float:
        """Width (rad) of the range in which the turn of the output under the torque lies in ``SHARE`` of the positions."""

        low, high = np.quantile(self._loaded(added)[1].turn, [0.5 * (1 - SHARE), 0.5 * (1 + SHARE)])
        return float(high - low)

    def look(self, added: np.ndarray, share: float = SHARE) -> Tuple[float, float]:
        """Largest pressure and play that ``share`` of the positions stay below, with ``added`` mm on the discs."""

        mesh, state = self._loaded(added)
        return (float(np.quantile(mesh.pressure(state.force).max(1), share)), float(np.quantile(play_of(mesh), share)))

    def stands(self, added: np.ndarray, share: float = SHARE) -> bool:
        pressure, play = self.look(added, share)
        return pressure <= self.limit and play <= PLAY_LIMIT


class Trials:
    """A design with several sets of random errors: it stands what it stands with each of them."""

    def __init__(self, setup: Setup, mesh_at: Callable[[Places, np.ndarray], Mesh], limit: float):
        self.each = [Trial(setup, mesh_at, limit, seed=seed) for seed in SEEDS]

    def stands(self, added: Callable[[Trial], np.ndarray]) -> bool:
        return all(one.stands(added(one)) for one in self.each)

    def tolerance(self, unit: Callable[[Trial], np.ndarray] = lambda one: one.errors) -> float:
        """Form error (mm, +/-) of the discs up to which the design keeps its limits; 0: not even without any.  ``unit``: other
        errors, for +/-1."""

        return most(lambda t: self.stands(lambda one: t * unit(one))) if self.stands(lambda one: 0 * unit(one)) else 0.0

    def light_enough(self, error: float) -> bool:
        """Whether the pressure keeps its limit with discs off by up to ``error`` (mm), whatever the play."""

        return all(one.look(error * one.errors)[0] <= one.limit for one in self.each)


def most(stands: Callable[[float], bool], top: float = MOST_TOLERANCE, fine: float = FINE) -> float:
    """The largest value (mm) up to which ``stands`` holds, first in steps that grow, then halved."""

    low, step = 0.0, 5e-4
    while True:
        if low >= top:
            return top
        high = min(low + step, top)
        if not stands(high):
            break
        low, step = high, 1.5 * step
    while high - low > fine:
        middle = 0.5 * (low + high)
        low, high = (middle, high) if stands(middle) else (low, middle)
    return low


# --- The band by place -------------------------------------------------------------------------

# Places of a lobe that are looked at, half the width (rad) of a place that is off alone, and how far it may at most be (mm).
PLACES, BUMP, MOST_ALONE = 13, np.deg2rad(20), 0.02
# The zones of the band, by place: valley, lower flank, upper flank, tip.  It starts with this share of the tolerance that is the same
# everywhere; each zone is then given more in turn, outwards and inwards by itself, by this factor, up to so many times
# that tolerance, as long as the limits hold.
ZONES = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3])
FIRST_BAND, WIDER, WIDEST = 0.9, 1.15, 4.0


@dataclass
class Band:
    """How far the edge of the discs may be off by place on a lobe, in mm: ``psi`` (rad) from 0 in the valley to pi at the tip,
    alike on both flanks."""

    psi: np.ndarray
    outwards: np.ndarray        # all places at once, at random within the band
    inwards: np.ndarray         # a positive number
    alone: np.ndarray           # (outwards or inwards, place): that place of every lobe alone, all else exact

    def _curve(self, values: np.ndarray) -> PchipInterpolator:
        # Mirrored at both ends, so that it runs level there.
        return PchipInterpolator(np.concatenate([-self.psi[:0:-1], self.psi, 2 * np.pi - self.psi[-2::-1]]),
                                 np.concatenate([values[:0:-1], values, values[-2::-1]]))

    def edge(self, side: int) -> Callable[..., np.ndarray]:
        """The limit outwards (``side`` 1) or inwards (-1), or the middle between them (0), as a function of any ``psi`` and of the order
        of its derivative, outwards positive."""

        curve = self._curve(self.outwards if side > 0 else -self.inwards if side < 0 else 0.5 * (self.outwards - self.inwards))

        def value(psi, derivative: int = 0):
            return curve((np.asarray(psi, dtype=float) + np.pi) % (2 * np.pi) - np.pi, derivative)
        return value

    def filled(self, share: np.ndarray, psi: np.ndarray) -> np.ndarray:
        """Errors (mm) within the band, for shares -1 to 1 of it."""

        return np.where(share > 0, share * self.edge(1)(psi), -share * self.edge(-1)(psi))


def band(quiet: Trial, trials: Trials, check: Trial, even: float) -> Band:
    """The band in which the discs may be off at all places at once.

    ``quiet``: the design without any errors, for what each place stands alone; ``trials``: with errors, on which the band is
    widened; ``check``: with others, to which it is brought down again if it fits the first ones too well."""

    psi = np.linspace(0.0, np.pi, PLACES)
    at = np.abs(quiet.places.psi)
    alone = np.zeros((2, PLACES))
    for k, place in enumerate(psi):
        bump = np.where(np.abs(at - place) < BUMP, 0.5 * (1 + np.cos(np.pi * (at - place) / BUMP)), 0.0)
        for side, sign in enumerate((1, -1)):
            alone[side, k] = most(lambda h, way=sign * bump: quiet.stands(h * way, 1.0), MOST_ALONE, 2e-4)
    count = ZONES.max() + 1
    wide = np.full((2, count), FIRST_BAND * even)

    def made(wide):
        return Band(psi, wide[0][ZONES], wide[1][ZONES], alone)

    def holds(wide):
        one = made(wide)
        return trials.stands(lambda trial: one.filled(trial.errors, trial.places.psi))
    # The zones with the most room of their own first.
    room = np.array([[side[ZONES == zone].min() for zone in range(count)] for side in alone])
    left = [divmod(int(one), count) for one in np.argsort(-room, axis=None, kind="stable")] if even else []
    while left:
        again = []
        for one in left:
            more = wide.copy()
            more[one] *= WIDER
            if more[one] <= WIDEST * even and holds(more):
                wide = more
                again.append(one)
        left = again
    share = 1.0
    while even and share > 0.5 and not check.stands(made(share * wide).filled(check.errors, check.places.psi)):
        share -= 0.05
    return made(share * wide)


@dataclass
class Tolerances:
    """What a design stands (mm), with the limits it was judged by."""

    limit: float                    # of the pressure, N/mm^2
    even: float                     # form error of the discs, +/-
    both: float                     # form error of the discs and places of the ring pins, both up to +/- this
    loose: bool                     # whether the play ends the first, not the pressure
    wander: float                   # range (rad) of the output's turn under the torque with discs at that tolerance
    band: Optional[Band] = None
