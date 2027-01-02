"""Loaded contact of a cycloidal disc with its ring pins, and the lobe that carries the load best.

The eccentric is held, a torque turns the disc against the pins, and every pin that the disc reaches pushes
back.  With the clearance ``g`` of a pin (negative: interference), the lever ``l = P x n`` of its normal about
the disc's centre, the turn ``theta`` and the shift ``d`` of the disc on the bearing of its eccentric, the pin
is pressed in by ``delta = theta l + d n - g``, and where that is positive its force F follows from

    delta = F / (pi B) (1 - nu^2) / E (2 ln(4 r / b) - 1 + 2 ln(4 rho / b) - 1) + F / k_pin,
    b = sqrt(4 F / (pi B E' kappa)),      pressure  p = sqrt(F E' kappa / (pi B)),

the line contact of Hertz with the approach of two cylinders as in Machines 10 (2022) 672, Eq. 20 (``rho``: radius of
the disc at the contact, ``kappa = 1 / r + 1 / rho``, ``E' = E / (2 (1 - nu^2))``, ``B``: width of the disc).  Torque
and forces on the disc are in balance; the sum is the minimum of a convex energy, found by Newton's method.

**Friction** acts against the turn: while the torque rises ``T = sum F (l + mu m)``, while it falls
``T = sum F (l - mu m)``, with ``m = C n`` the lever of the friction at the contact C.  The turn between the two
at the same torque is the hysteresis.

**The lobe** is ``r + g(psi)`` inside the path of the pins' centres, ``g`` a sum of cosines of ``psi = (N - 1) phi``
(:class:`Relief`): any smooth curve that is the same on both flanks.  :func:`best_relief` searches its terms.

FGPG's own choices, not taken from a source: that ``rho`` counts as at most ``FLAT`` pin radii in the approach (a flat
or hollow place would have none), the random errors of the pins' places, and everything about the search.
Here the housing, the disc's body and the output pins are rigid; :mod:`.cycloidal_stack` lets them give too, and
:mod:`.cycloidal_tolerance` has the errors of the discs.  Left out: tilting, warmth, the oil film, and that a
contact first creeps before it slides (so the hysteresis is that of full sliding).
Lengths in mm, forces in N, angles in rad, torque in N mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .cycloidal_body import Bodies

# The disc's radius at a contact counts as at most this many pin radii in the approach of the two bodies.
FLAT = 2.0
# Positions of the eccentric from one pin to the next; with errors, this many places of pins with errors of their own.
POSITIONS, ERROR_POSITIONS, SEARCH_ERROR_POSITIONS = 24, 240, 48
ERROR_SEED = 1
# A pin counts as loaded from this share of the largest force at the time.
LOADED = 0.01
# Depth (mm) from which a pin is pressed in.
NOTHING = 1e-12
# Lost motion is read at this share of the torque, each way.
LOST_MOTION_AT = 0.03

# The search: number of cosine terms, and the power of the mean that stands for the largest force and pressure.
TERMS, POWER = 7, 12
# Where the lobe must touch to have no play, as shares of the angle psi with the greatest lever; the best one is taken.
TOUCHING = (0.5, 0.65, 0.8, 1.0)
# A relief may bring the relative curvature to between these shares of what it was: less would be a wide fit in a hollow,
# more an edge.
LEAST_CURVATURE, MOST_CURVATURE = 0.5, 1.5
# Weight of the clearance itself (its mean square over the wind-up at the torque, squared), so that what no pin needs
# is not taken off.
NEEDLESS = 2e-3
# What is made small, by aim: the largest pressure, the largest force, the lost motion at LOST_MOTION_AT of the
# torque, and the friction without torque and at the torque; each as a share of what the theoretical profile without
# clearance has (the lost motion of its turn, both frictions of its friction, all at the full torque).
AIMS: Dict[str, Tuple[float, float, float, float, float]] = {
    "balanced": (1.0, 2.0, 0.5, 0.5, 0.0), "even_force": (0.0, 3.0, 1.0, 0.5, 0.0),
    "low_pressure": (2.0, 0.3, 1.0, 0.5, 0.0), "low_friction": (0.5, 0.5, 1.0, 0.5, 1.0)}


@dataclass(frozen=True)
class Relief:
    """Clearance (mm) of a pin over a lobe: ``g(psi) = sum c_j cos(j psi)``, 0 in the valley and pi at the tip."""

    terms: Tuple[float, ...] = (0.0,)

    def __call__(self, psi, derivative: int = 0) -> np.ndarray:
        """``g`` or its first or second derivative by ``psi``."""

        psi = np.asarray(psi, dtype=float)
        order = np.arange(len(self.terms))
        inner = np.multiply.outer(psi, order)
        wave = (np.cos(inner), -order * np.sin(inner), -order ** 2 * np.cos(inner))[derivative]
        return wave @ np.asarray(self.terms, dtype=float)


@dataclass(frozen=True)
class Setup:
    """What carries the load: the sizes of the drive and what gives way."""

    pins: int
    pin_circle_radius: float
    pin_radius: float
    eccentricity: float
    width: float                                  # of one disc
    torque: float                                 # of all discs (N mm)
    discs: int = 1
    modulus: float = 206e3                        # of disc and pins (N/mm^2)
    poisson: float = 0.3
    friction: float = 0.05
    bearing_stiffness: Optional[float] = None     # of the eccentric's bearing in one disc (N/mm); None: rigid
    pin_stiffness: Optional[float] = None         # of a pin in the housing (N/mm); None: rigid
    pin_wall: Optional[float] = None              # of hollow pins (mm), whose give as a ring is in pin_stiffness
    output_pins: int = 0
    output_circle_radius: float = 0.0
    pin_error: float = 0.0                        # a pin stands up to this much (mm) nearer or farther
    disc_error: float = 0.0                       # the edge of a disc is up to this much (mm) off
    size_error: float = 0.0                       # and all of it by up to this much (mm)
    bodies: Optional[Bodies] = None               # housing, discs and output pins that give; None: they are rigid

    @property
    def uncertain(self) -> bool:
        """Whether there are errors, so that the largest values are those of 95 of 100 positions."""

        return bool(self.pin_error or self.disc_error or self.size_error)

    @property
    def together(self) -> int:
        """Discs that are calculated at once."""

        return 1 if self.bodies is None else self.discs

    @property
    def lobes(self) -> int:
        return self.pins - 1


class Places:
    """Where the pins touch a lobe, at evenly spaced positions of the eccentric: arrays ``(position, pin)``."""

    def __init__(self, setup: Setup, positions: int = POSITIONS, shift: float = 0.0):
        N, R, r, e = setup.pins, setup.pin_circle_radius, setup.pin_radius, setup.eccentricity
        Z, k1 = N - 1, e * N / R
        self.alpha = (np.arange(positions) + shift) / positions * 2 * np.pi / N
        phi = 2 * np.pi * np.arange(N) / N + self.alpha[:, None] / Z
        psi = Z * phi
        self.psi = (psi + np.pi) % (2 * np.pi) - np.pi
        cos, sin = np.cos(psi), np.sin(psi)
        s = np.sqrt(1 + k1 * k1 - 2 * k1 * cos)
        normal = (np.exp(1j * phi) - k1 * np.exp(1j * N * phi)) / s
        path = R * np.exp(1j * phi) - e * np.exp(1j * N * phi)
        self.nx, self.ny = normal.real, normal.imag
        self.lever = (np.conj(path) * normal).imag                   # of the normal force
        self.friction_lever = (np.conj(path) * normal).real - r      # of the friction at the contact
        self.eccentric = np.exp(1j * self.alpha * N / Z)             # direction of the eccentric, seen from the disc
        # Distance of the contact from the point about which the disc rolls: speed of sliding per turn of the disc.
        self.rolling_lever = np.abs(path - e * Z * self.eccentric[:, None]) - r
        bulge = (1 + N * k1 * k1 - (N + 1) * k1 * cos) / (R * s ** 3)
        self.curvature = bulge / (1 - r * bulge)                     # of the disc without relief
        # Length along the disc per psi, and its derivative.
        self.stretch = R * s / Z * (1 - r * bulge)
        ds = k1 * sin / s
        dbulge = ((N + 1) * k1 * sin - 3 * (1 + N * k1 * k1 - (N + 1) * k1 * cos) * ds / s) / (R * s ** 3)
        self.dstretch = R / Z * (ds * (1 - r * bulge) - s * r * dbulge)

    def bend(self, slope: np.ndarray, second: np.ndarray) -> np.ndarray:
        """What a relief with these derivatives by psi adds to the curvature of the disc."""

        return (second - slope * self.dstretch / self.stretch) / self.stretch ** 2


@dataclass
class State:
    """Balance at a torque, for every position: turn, shift, and force and stiffness of every pin."""

    turn: np.ndarray
    shift: np.ndarray       # (position, 2)
    force: np.ndarray
    stiffness: np.ndarray
    balanced: np.ndarray    # whether a balance was found

    @property
    def converged(self) -> bool:
        return bool(self.balanced.all())


class Mesh:
    """One disc against the ring pins."""

    def __init__(self, setup: Setup, places: Places, gap: np.ndarray, curvature: np.ndarray):
        self.setup, self.places = setup, places
        r, B, E, nu = setup.pin_radius, setup.width, setup.modulus, setup.poisson
        self.gap, self.curvature = gap, curvature
        self.relative = np.maximum(1 / r + curvature, 1e-3 / r)
        self.reduced = E / (2 * (1 - nu * nu))
        self._c = (1 - nu * nu) / (np.pi * E * B)
        flat = 1 / (FLAT * r)
        self._rounding = np.maximum(np.abs(curvature), flat)
        self._rounded = np.where(np.abs(curvature) > flat, np.sign(curvature), 0.0)
        # delta = F (a - 2 c ln F), from b^2 = F 4 / (pi B E' kappa).
        # A pin is pressed in against its centre, a hollow one against the middle of its wall.
        depth = r if setup.pin_wall is None else min(r, 0.5 * setup.pin_wall)
        self._a = self._c * (2 * np.log(16 * depth / self._rounding) - 2
                             - 2 * np.log(4 / (np.pi * B * self.reduced * self.relative)))
        if setup.pin_stiffness:
            self._a = self._a + 1 / setup.pin_stiffness
        # Largest force of the formula: half the width of the contact, b, is half the smaller of the two radii.
        self._most = (0.5 * np.minimum(r, 1 / self._rounding)) ** 2 * np.pi * B * self.reduced * self.relative / 4
        self._most_depth = self._most * (self._a - 2 * self._c * np.log(self._most))
        self._scale = setup.eccentricity * setup.lobes      # greatest lever: the turn is reckoned in mm there
        self._rows = np.stack([places.lever / self._scale, places.nx, places.ny], axis=-1)
        # Force of the output pins on the disc per torque, either way: they stand on the side of their holes
        # away from the eccentric and push the disc there.
        self.side = np.zeros((len(places.alpha), 2))
        if setup.output_pins:
            pins = setup.output_circle_radius * np.exp(2j * np.pi * np.arange(setup.output_pins) / setup.output_pins)
            arm = np.maximum(-(np.conj(pins) * places.eccentric[:, None]).imag, 0.0)
            push = -places.eccentric * arm.sum(1) / (arm ** 2).sum(1)
            self.side = np.stack([push.real, push.imag], axis=-1)

    def bearing_load(self, state: State, torque: float) -> np.ndarray:
        """Force of the eccentric's bearing on the disc, for every position."""

        pull = np.stack([(state.force * self.places.nx).sum(1), (state.force * self.places.ny).sum(1)], axis=-1)
        return np.hypot(*(pull - torque * self.side).T)

    def output_load(self, state: State) -> Tuple[float, float]:
        """Largest force of an output pin (N) and its bending stress (N/mm^2): only known where they give."""

        return 0.0, 0.0

    def pressure(self, force: np.ndarray) -> np.ndarray:
        return np.sqrt(force * self.reduced * self.relative / (np.pi * self.setup.width))

    def _contact(self, depth: np.ndarray, at=slice(None)) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Force, stiffness and energy of every pin pressed in by ``depth``, in the positions ``at``."""

        a, most, most_depth = self._a[at], self._most[at], self._most_depth[at]
        on = depth > NOTHING
        d, c2 = np.where(on, depth, NOTHING), 2 * self._c
        # Where the contact grows as wide as the pin the formula ends; the stiffness is held there.
        f = np.minimum(d / np.maximum(a - c2 * np.log(100.0), c2), 0.5 * most)
        for _ in range(5):
            q = a - c2 * np.log(f)
            f = np.clip(f - (f * q - d) / (q - c2), 1e-3 * f, most)
        over = np.maximum(d - most_depth, 0.0)
        log = np.log(f)
        stiffness = 1 / (a - c2 * log - c2)
        energy = np.where(over > 0, most * (most_depth + over) + 0.5 * stiffness * over ** 2, f * d) - (
            0.5 * f * f * (a - c2 * log + 0.5 * c2))
        f = f + stiffness * over
        return np.where(on, f, 0.0), np.where(on, stiffness, 0.0), np.where(on, energy, 0.0)

    def balance(self, torque: float, rubbing: float = 0.0, start: Optional[State] = None,
                rounds: int = 60) -> State:
        """Balance at ``torque`` (N mm on this disc), for every position.

        ``rubbing``: 0 without friction, +1 (or a share of it) while the torque rises, -1 while it falls."""

        s, rows, places = self.setup, self._rows, self.places
        count = len(places.alpha)
        T = np.broadcast_to(np.asarray(torque, dtype=float), (count,))
        free = 3 if s.bearing_stiffness else 1
        J = rows[..., :free]
        load = np.zeros((count, free))
        load[:, 0] = T / self._scale
        # A spring too weak to matter holds the disc in the middle of its play when nothing else does.
        own = np.zeros((free, free))
        own[0, 0] = 1e-3
        if free == 3:
            own[1, 1] = own[2, 2] = s.bearing_stiffness
            load[:, 1:] = np.abs(T)[:, None] * self.side
        if not T.any():
            x = np.zeros((count, free))               # the middle of the play
        elif start is None:
            x = np.zeros((count, free))
            low, high = np.full(count, -0.2), np.full(count, 0.2)
            for _ in range(18):                       # the turn with the disc's centre held
                x[:, 0] = 0.5 * (low + high)
                less = (self._contact(x[:, :1] * J[..., 0] - self.gap)[0] * J[..., 0]).sum(1) < load[:, 0]
                low, high = np.where(less, x[:, 0], low), np.where(less, high, x[:, 0])
            x[:, 0] = np.where(T >= 0, high, low)
        else:
            x = np.concatenate([start.turn[:, None] * self._scale, start.shift], axis=1)[:, :free]

        rub = rubbing * s.friction * places.friction_lever / self._scale
        small = 1e-7 * np.abs(load).sum(1) + 1e-8 * abs(s.torque) / self._scale

        def look(x):
            f, k, w = self._contact(np.einsum('ij,ikj->ik', x, J) - self.gap)
            rest = np.einsum('ik,ikj->ij', f, J) + x @ own - load
            rest[:, 0] += (f * rub).sum(1)
            energy = w.sum(1) + 0.5 * np.einsum('ij,jk,ik->i', x, own, x) - (load * x).sum(1)
            return f, k, rest, energy

        f, k, rest, energy = look(x)
        for _ in range(rounds):
            size = np.abs(rest).max(1)
            going = size > small
            if not going.any():
                break
            H = np.einsum('ik,ikj,ikl->ijl', k, J, J) + own
            H[:, 0, :] += np.einsum('ik,ikl->il', k * rub, J)
            step = -np.linalg.solve(H, rest[..., None])[..., 0] * going[:, None]
            down = (rest * step).sum(1)
            part = np.ones(count)
            for _ in range(8 if rubbing else 30):
                trial = look(x + part[:, None] * step)
                # Without friction the energy must fall; with it, what is left of the balance.
                bad = going & (np.abs(trial[2]).max(1) > 0.9 * size) & (
                    (trial[3] > energy + 1e-4 * part * down) if not rubbing else True)
                if not bad.any():
                    break
                part = np.where(bad, 0.5 * part, part)
            x = x + part[:, None] * step
            f, k, rest, energy = trial
        shift = x[:, 1:] if free == 3 else np.zeros((count, 2))
        return State(x[:, 0] / self._scale, shift, f, k, np.abs(rest).max(1) <= 100 * small)

    def sliding(self, torque: float, direction: int, start: State) -> State:
        """Balance with friction, while the torque rises (+1) or falls (-1), from the one without it.  A pin that alone
        touches near a tip or valley can hold the disc by friction; such a position keeps the turn without friction."""

        free, found = start, self.balance(torque, direction, start, rounds=20)
        if found.converged:
            return found
        for share in (0.2, 0.4, 0.6, 0.8, 1.0):      # little by little
            start = self.balance(torque, share * direction, start, rounds=20)
        start.turn = np.where(start.balanced, start.turn, free.turn)
        return start

    def change(self, state: State, waves: np.ndarray, bends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Derivatives of the forces ``(position, pin, term)`` and of the turn ``(position, term)`` in a balance
        without friction by the terms of a relief: ``waves`` its cosines, ``bends`` what they add to the curvature."""

        s = self.setup
        J = self._rows[..., :3 if s.bearing_stiffness else 1]
        own = np.zeros((J.shape[-1],) * 2)
        own[0, 0] = 1e-3
        if s.bearing_stiffness:
            own[1, 1] = own[2, 2] = s.bearing_stiffness
        softer = 2 * self._c * (1 / self.relative - self._rounded / self._rounding)[..., None] * bends
        away = waves + state.force[..., None] * softer
        H = np.einsum('ik,ikj,ikl->ijl', state.stiffness, J, J) + own
        moved = np.linalg.solve(H, np.einsum('ikj,ikc->ijc', state.stiffness[..., None] * J, away))
        return state.stiffness[..., None] * (np.matmul(J, moved) - away), moved[:, 0] / self._scale


def errors(setup: Setup, count: int, seed: int = ERROR_SEED) -> np.ndarray:
    """Errors (mm) of the pins' places along their normals, evenly spread and always the same for a seed."""

    if not setup.pin_error:
        return np.zeros((count, setup.pins))
    return np.random.default_rng(seed).uniform(-setup.pin_error, setup.pin_error, (count, setup.pins))


def all_errors(setup: Setup, places: Places, seed: int = ERROR_SEED) -> np.ndarray:
    """Clearance (mm) that the errors of pins and discs add at every place."""

    found = np.tile(errors(setup, len(places.alpha), seed), setup.together)
    if setup.disc_error or setup.size_error:
        from .cycloidal_tolerance import disc_errors

        found = found - disc_errors(setup, places.psi, seed)
    return found


def places_of(setup: Setup, positions: int) -> Places:
    """The places of the discs that are calculated at once."""

    if setup.bodies is None:
        return Places(setup, positions)
    from .cycloidal_stack import Stack

    return Stack(setup, positions)


def mesh_of(setup: Setup, places: Places, gap: np.ndarray, curvature: np.ndarray) -> Mesh:
    """What balances the load: a disc in a rigid drive, or the whole reducer."""

    if setup.bodies is None:
        return Mesh(setup, places, gap, curvature)
    from .cycloidal_stack import WholeMesh

    return WholeMesh(setup, places, gap, curvature)


def relieved_mesh(setup: Setup, places: Places, relief: Relief, error: np.ndarray) -> Mesh:
    return mesh_of(setup, places, relief(places.psi) + error,
                   places.curvature + places.bend(relief(places.psi, 1), relief(places.psi, 2)))


# --- The search --------------------------------------------------------------------------------

class _Search:
    def __init__(self, setup: Setup):
        self.setup = setup
        self.torque = setup.torque / setup.discs
        self.places = places_of(setup, SEARCH_ERROR_POSITIONS if setup.uncertain else POSITIONS // 2)
        self.error = all_errors(setup, self.places)
        order = np.arange(TERMS)
        inner = np.multiply.outer(self.places.psi, order)
        self.waves = np.cos(inner)
        self.bends = np.stack([self.places.bend(-j * np.sin(inner[..., j]), -j * j * np.cos(inner[..., j]))
                               for j in order], axis=-1)
        self.states: List[Optional[State]] = [None, None, None]
        values, _, turn = self.measure(np.zeros(TERMS))
        self.unit = np.array([values[0], values[1], turn, values[4], values[4]])

    def measure(self, terms: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """What the aims weigh, its derivatives by the terms, and the turn at the full torque."""

        mesh, arm = relieved_mesh(self.setup, self.places, Relief(tuple(terms)), self.error), self.places.friction_lever
        count = len(arm)

        def at(k, torque):
            state = mesh.balance(torque, start=self.states[k])
            if not state.converged:
                state = mesh.balance(torque)
            self.states[k] = state
            return (state, *mesh.change(state, self.waves, self.bends))

        full, df, _ = at(0, self.torque)
        force, pressure = full.force, mesh.pressure(full.force)
        on = force > 0
        dp = np.where(on[..., None], 0.5 * pressure[..., None] * (
            df / np.where(on, force, 1.0)[..., None] + self.bends / mesh.relative[..., None]), 0.0)
        out, slopes = [], []
        for value, slope in ((pressure, dp), (force, df)):
            top = value.max()
            mean = ((value / top) ** POWER).sum(1).mean()
            out.append(top * mean ** (1 / POWER))
            slopes.append(mean ** (1 / POWER - 1) * np.einsum('ik,ikc->c', (value / top) ** (POWER - 1), slope) / count)
        rubbing = (force * arm).sum(1).mean(), np.einsum('ik,ikc->c', arm, df) / count
        little, _, turned = at(1, LOST_MOTION_AT * self.torque)
        out.append(little.turn.mean())
        slopes.append(turned.mean(0))
        rest, df, _ = at(2, 0.0)
        out.append((rest.force * arm).sum(1).mean())
        slopes.append(np.einsum('ik,ikc->c', arm, df) / count)
        out.append(rubbing[0])
        slopes.append(rubbing[1])
        return np.array(out), np.array(slopes), float(full.turn.mean())


def best_relief(setup: Setup, aim: str = "balanced", least: float = 0.0, tip: float = 0.0,
                no_play: bool = False) -> Relief:
    """The relief that serves ``aim`` (a key of :data:`AIMS`) best.

    ``least``: smallest clearance (mm) anywhere, negative for an interference of at most this much; ``tip``: smallest
    one at the tips and in the valleys; ``no_play``: over one spacing of the pins on both flanks the lobe overlaps them
    by half of the interference allowed or more, so that some pin always holds the disc each way (``least < 0``)."""

    search, weight = _Search(setup), np.asarray(AIMS[aim])
    psi = np.linspace(0.0, np.pi, 73)
    grid = np.cos(np.multiply.outer(psi, np.arange(TERMS)))
    near = np.argsort(np.abs(search.places.psi), axis=None)[::max(1, search.places.psi.size // 90)]
    curvature = (1 / setup.pin_radius + search.places.curvature).ravel()[near]
    bends = search.bends.reshape(-1, TERMS)[near]
    wind_up = search.unit[2] * setup.eccentricity * setup.lobes     # mm at the greatest lever
    micro = 1e-3                       # the search runs in micrometres

    def worth(x):
        values, slopes, _ = search.measure(x * micro)
        clear = grid @ x * micro / wind_up
        return (float(weight @ (values / search.unit)) + NEEDLESS * float(np.mean(clear ** 2)),
                (weight / search.unit) @ slopes * micro + 2 * NEEDLESS * micro / wind_up * (clear @ grid) / len(clear))

    limits = [(grid, least), (grid[[0, -1]], max(tip, least))]
    conditions = [dict(type='ineq', fun=lambda x, a=a, low=low: a @ x - low / micro, jac=lambda x, a=a: a)
                  for a, low in limits]
    conditions.append(dict(type='ineq', fun=lambda x: 10 * ((1 - LEAST_CURVATURE) * curvature + bends @ x * micro),
                           jac=lambda x: 10 * micro * bends))
    conditions.append(dict(type='ineq', fun=lambda x: 10 * ((MOST_CURVATURE - 1) * curvature - bends @ x * micro),
                           jac=lambda x: -10 * micro * bends))
    steepest = float(np.arccos(setup.eccentricity * setup.pins / setup.pin_circle_radius))
    half = np.pi / setup.pins
    best = None
    for share in TOUCHING if no_play else (0.75, None):
        # Start: touching (or nearest) about one place of the flank, a few micrometres free towards the tip.
        centre = min(max((share or 1.0) * steepest, half), np.pi - half)
        wanted = max(least, 0.0) / micro + (3.0 * np.clip((psi - centre - half) / 0.5, 0.0, 1.0) if share
                                            else np.ones(len(psi)))
        own = list(conditions)
        if no_play:
            band = np.cos(np.multiply.outer(np.linspace(centre - half, centre + half, 9), np.arange(TERMS)))
            own.append(dict(type='ineq', fun=lambda x, a=band: 0.5 * least / micro - a @ x, jac=lambda x, a=band: -a))
            wanted = np.where(np.abs(psi - centre) <= half, 0.75 * least / micro, wanted)
        start = np.linalg.lstsq(grid, wanted, rcond=None)[0]
        found = minimize(worth, start, jac=True, method='SLSQP', constraints=own, options=dict(maxiter=60, ftol=1e-5))
        kept = min(float(np.min(c['fun'](found.x))) for c in own) > -1e-3
        if kept and np.isfinite(found.fun) and (best is None or found.fun < best.fun):
            best = found
    if best is None:
        raise ValueError("No profile of the lobes keeps these limits: allow more interference (--cycloid-preload) or "
                         "less clearance at tips and valleys (--cycloid-tip-clearance).")
    return Relief(tuple(float(round(v * micro, 9)) for v in best.x))


# --- What comes out ----------------------------------------------------------------------------

@dataclass
class LoadResult:
    """A disc under the torque; angles in rad, of the disc against the ring.  ``peak`` values: the largest over
    the positions, or with errors of the pins what 95 of 100 positions stay below."""

    setup: Setup
    psi: np.ndarray                 # (position, pin)
    gap: np.ndarray                 # mm, without load, the disc in the middle of its play
    force: np.ndarray               # N
    pressure: np.ndarray            # N/mm^2
    peak_force: float
    peak_pressure: float
    loaded: float                   # mean number of loaded pins
    fewest: int
    equal: float                    # number of evenly loaded pins that would be as even: (sum F)^2 / sum F^2
    force_over_mean: float          # largest over mean of the loaded pins, mean of the positions
    pressure_over_mean: float
    bearing_force: float            # mean, N
    turn: float                     # wind-up at the torque
    transmission_error: float       # its variation from position to position
    stiffness: float                # N mm/rad between half and full torque
    play: float                     # mean over the positions
    largest_play: float
    lost_motion: float              # between +3 % and -3 % of the torque
    hysteresis_at_zero: float       # between falling and rising torque, without torque, the play left out
    hysteresis_at_half: float       # the same at half the torque
    friction_share: float           # friction torque of the held eccentric / torque
    rest_pressure: float            # without torque
    width: float                    # largest half width of a contact / radius of the pins
    rest_drag: float                # friction at the eccentric without torque, all discs (N mm)
    converged: bool
    output_force: float = 0.0       # largest of an output pin on a disc, N; 0: not calculated
    output_stress: float = 0.0      # its largest bending stress, N/mm^2


def play_of(mesh: Mesh) -> np.ndarray:
    """Angle (rad) by which the output can turn without load in every position, from flank to flank, the discs' centres held."""

    lever = mesh.places.lever
    with np.errstate(divide='ignore'):
        reach = mesh.gap / np.maximum(np.abs(lever), 1e-12)
    away = np.where(lever > 0, reach, np.inf).min(1), np.where(lever < 0, reach, np.inf).min(1)
    return np.maximum(away[0], 0.0) + np.maximum(away[1], 0.0)


def examine(setup: Setup, mesh_at: Callable[[Places, np.ndarray], Mesh]) -> LoadResult:
    """Load a disc; ``mesh_at`` gives its mesh for places and errors of the pins."""

    places = places_of(setup, ERROR_POSITIONS if setup.uncertain else POSITIONS)
    mesh = mesh_at(places, all_errors(setup, places, ERROR_SEED + 1))
    torque = setup.torque / setup.discs
    full, half = mesh.balance(torque), mesh.balance(0.5 * torque)
    right, left = mesh.balance(LOST_MOTION_AT * torque), mesh.balance(-LOST_MOTION_AT * torque)
    none = mesh.balance(0.0)
    touch = 1e-5 * torque
    up, down = mesh.balance(touch), mesh.balance(-touch)
    falling, rising = mesh.sliding(touch, -1, up), mesh.sliding(-touch, 1, down)
    falling_half, rising_half = mesh.sliding(0.5 * torque, -1, half), mesh.sliding(0.5 * torque, 1, half)
    states = (full, half, right, left, none, up, down)

    force, pressure = full.force, mesh.pressure(full.force)
    each = force.reshape(-1, setup.pins), pressure.reshape(-1, setup.pins)          # (position and disc, pin)
    on = each[0] > LOADED * each[0].max(1, keepdims=True)
    count = on.sum(1)
    peak = (lambda v: float(np.quantile(v, 0.95))) if setup.uncertain else (lambda v: float(v.max()))
    over = [float((v.max(1) * count / np.where(on, v, 0.0).sum(1)).mean()) for v in each]
    play = play_of(mesh)
    # Discs whose eccentrics stand apart meet the pins at other phases, which evens out the turn.
    turns = full.turn
    if not setup.uncertain and setup.together == 1:
        step = [round(k * setup.pins / setup.discs % 1.0 * len(turns)) for k in range(setup.discs)]
        turns = np.mean([np.roll(turns, -k) for k in step], axis=0)
    output = mesh.output_load(full)
    return LoadResult(
        setup=setup, psi=places.psi, gap=mesh.gap, force=force, pressure=pressure,
        peak_force=peak(force.max(1)), peak_pressure=peak(pressure.max(1)), loaded=float(count.mean()),
        fewest=int(count.min()), equal=float((each[0].sum(1) ** 2 / (each[0] ** 2).sum(1)).mean()),
        force_over_mean=over[0], pressure_over_mean=over[1], bearing_force=float(mesh.bearing_load(full, torque).mean()),
        turn=float(full.turn.mean()), transmission_error=float(np.ptp(turns)),
        stiffness=0.5 * setup.torque / float((full.turn - half.turn).mean()),
        play=float(play.mean()), largest_play=float(play.max()),
        lost_motion=float((right.turn - left.turn).mean()),
        hysteresis_at_zero=max(float((falling.turn - rising.turn).mean() - (up.turn - down.turn).mean()), 0.0),
        hysteresis_at_half=float((falling_half.turn - rising_half.turn).mean()),
        friction_share=setup.friction * float((force * places.friction_lever).sum(1).mean()) / (torque * setup.together),
        rest_pressure=float(mesh.pressure(none.force).max(1).mean()),
        width=float(np.sqrt(force.max() and (4 * force / (np.pi * setup.width * mesh.reduced * mesh.relative)).max())
                    / setup.pin_radius),
        rest_drag=setup.discs / setup.together * setup.friction * float((none.force * places.rolling_lever).sum(1).mean())
        / setup.lobes,
        converged=all(one.converged for one in states), output_force=output[0], output_stress=output[1])
