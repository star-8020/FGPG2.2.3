"""All discs of a cycloidal reducer under load, with everything that gives: one balance for the whole reducer.

To what :mod:`.cycloidal_load` has (the contacts, a give of each ring pin, the bearing of the eccentric) it adds the
housing that all discs share, the bodies of the discs and the output pins (:mod:`.cycloidal_body`).  The output
carrier turns by ``phi`` under the torque and presses its pins into the holes of the discs; each disc turns by
``theta`` against it, shifts by ``d`` on its bearing, and presses its lobes against the ring pins.  A ring pin is
pressed in by ``delta = theta l + d n - g - v``, where ``v = C F`` is how far housing and disc have given way there under
all the forces ``F``; ``C`` is symmetric.  An output pin is pressed in by ``(phi - theta) a + d e - c / 2``: ``a`` its lever,
``e`` the direction of the eccentric and ``c`` the clearance of the hole.  The balance is the minimum of a convex
energy, found by Newton's method as there.  The discs need not carry alike: the stiffer one takes more.

FGPG's own choices: the give of an output pin against its hole is that of the contact at the largest force of an even
sharing, and straight; the housing is as long as the discs together and is loaded alike over its length.
Left out: that an output pin is pressed by two discs at once (never with one disc or two), the carrier, the
main bearings and the eccentric shaft themselves, tilting, and how the holes' own forces bend the discs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import cycloidal_body
from .cycloidal_body import Beam, Ring
from .cycloidal_load import FLAT, Mesh, Places, Setup, State


class Stack:
    """The places of all discs at the same positions of the eccentric shaft, side by side: arrays ``(position, disc x pin)``."""

    def __init__(self, setup: Setup, positions: int, shift: float = 0.0):
        # Each position is one pin further on, which only the output pins notice: so they are met at all angles.
        on = shift + positions * np.arange(positions)
        self.each: List[Places] = [Places(setup, positions, on + k * setup.pins * positions / setup.discs)
                                   for k in range(setup.discs)]
        self.alpha, self.eccentric = self.each[0].alpha, self.each[0].eccentric
        for name in ("psi", "nx", "ny", "lever", "friction_lever", "rolling_lever", "curvature", "stretch", "dstretch"):
            setattr(self, name, np.concatenate([getattr(one, name) for one in self.each], axis=1))
        self.give: Optional[np.ndarray] = None       # of housing and discs there, once it is known

    bend = Places.bend


@dataclass
class StackState(State):
    """``turn`` is that of the output; ``shift`` ``(position, disc, 2)``."""

    unknowns: np.ndarray = None          # all turns and shifts
    passed: np.ndarray = None            # forces on the ring pins that housing and discs give way to
    output: np.ndarray = None            # force of every output pin on every disc (position, disc, pin)


class WholeMesh(Mesh):
    """All discs against the ring pins, in a housing and with output pins that give."""

    def __init__(self, setup: Setup, places: Stack, gap: np.ndarray, curvature: np.ndarray):
        super().__init__(setup, places, gap, curvature)
        self.bodies, D, N = setup.bodies, setup.discs, setup.pins
        self._give = self._bodies_give()
        # The contact's formula counts some of the disc's depth; what C would lack for it goes over from the contact.
        least = np.linalg.eigvalsh(self._give)[:, 0]
        over = np.maximum(1e-3 * self._c - least, 0.0)[:, None]
        self._give = self._give + over[..., None] * np.eye(D * N)
        self._a = self._a - over
        self._most_depth = self._most * (self._a - 2 * self._c * np.log(self._most))
        # Unknowns: turn and shift of each disc (the turn only where the output pins give), then the output's turn.
        count, soft, loose = len(places.alpha), bool(setup.bearing_stiffness), bool(setup.output_pins)
        each = loose + 2 * soft
        size = D * each + 1
        J = np.zeros((count, D * N, size))
        own = np.zeros((size, size))
        own[-1, -1] = 1e-3
        disc = np.repeat(np.arange(D), N)
        row = np.arange(D * N)
        if loose:
            J[:, row, disc * each] = self._rows[..., 0]
            own[np.arange(D) * each, np.arange(D) * each] = 1e-3
        else:
            J[..., -1] = self._rows[..., 0]
        if soft:
            for k in (0, 1):
                at = np.arange(D) * each + loose + k
                J[:, row, disc * each + loose + k] = self._rows[..., 1 + k]
                own[at, at] = setup.bearing_stiffness
        self._J, self._own, self._turns = J, own, (disc * each if loose else np.full(D * N, size - 1))
        self._shifts = None if not soft else np.arange(D)[:, None] * each + loose + np.arange(2)
        # Output pins: rows (position, disc x pin, unknown), stiffness of each.
        self._out, self._stiff = np.zeros((count, 0, size)), np.zeros(0)
        if loose:
            M = setup.output_pins
            centres = setup.output_circle_radius * np.exp(2j * np.pi * np.arange(M) / M)
            self._out = np.zeros((count, D * M, size))
            stiff = []
            for m, place in enumerate(places.each):
                # The holes of the discs are in line, so they stand differently to the lobes.
                holes = centres * np.exp(2j * np.pi * m / (D * setup.lobes))
                arm = -(np.conj(holes) * place.eccentric[:, None]).imag / self._scale
                part = slice(m * M, (m + 1) * M)
                self._out[:, part, -1], self._out[:, part, m * each] = arm, -arm
                if soft:
                    self._out[:, part, self._shifts[m]] = np.stack(
                        [place.eccentric.real, place.eccentric.imag], axis=-1)[:, None, :]
                stiff.append(1 / (self.output_bending(m)[0] + self._hole_give()))
            self._stiff = np.repeat(stiff, M)

    # --- What gives ---

    def _bodies_give(self) -> np.ndarray:
        """``C``: how far housing and disc give way at each ring pin, along its normal, per force at each (mm/N)."""

        s, b = self.setup, self.bodies
        # All that the contact's formula does not count: of the ring under its own force, less twice the depth it counts.
        holes = cycloidal_body.holes_share(s.output_pins, s.output_circle_radius,
                                           b.output_pin_radius + s.eccentricity + 0.5 * b.output_clearance)
        own = self._c * (2 - 2 * np.log(2 / (self._rounding * (s.pin_circle_radius - s.pin_radius)))
                         + cycloidal_body.HOLES * holes ** 3)
        if self.places.give is None:
            self.places.give = self._rings_give()
        return self.places.give + own[..., None] * np.eye(own.shape[1])

    def _rings_give(self) -> np.ndarray:
        """Their part that only depends on where the pins stand."""

        s, b = self.setup, self.bodies
        D, N, Z = s.discs, s.pins, s.lobes
        pins = 2 * np.pi * np.arange(N) / N
        normals = self.places.nx + 1j * self.places.ny
        # Direction of every pin in the frame of its disc, in which its normal is known.
        phi = np.concatenate([pins + place.alpha[:, None] / Z for place in self.places.each], axis=1)
        seen = np.exp(-1j * phi) * normals
        housing = Ring(cycloidal_body.housing_radius(N, s.pin_circle_radius, s.pin_radius), b.housing_radius,
                       b.housing_modulus, s.poisson, b.housing_held)
        spread = cycloidal_body.SEAT_SPREAD * s.pin_radius / s.pin_circle_radius
        found = housing.give(np.tile(pins, D), seen.real, seen.imag, spread) / b.length
        # Close to a seat the force has only the width of its disc.
        found += housing.near(spread) * (1 / s.width - 1 / b.length) * np.eye(D * N)
        # The discs, each by itself, as rings of their mean radius.
        edge = s.pin_circle_radius - s.pin_radius
        ring = Ring(edge, b.bore, s.modulus, s.poisson, twist_at=s.output_circle_radius if s.output_pins else 0.0)
        for m, place in enumerate(self.places.each):
            part = slice(m * N, (m + 1) * N)
            contact = (s.pin_circle_radius * np.exp(1j * phi[:, part]) - s.eccentricity * place.eccentric[:, None]
                       - s.pin_radius * normals[:, part])
            turned = np.conj(contact / np.abs(contact)) * normals[:, part]
            found[:, part, part] += ring.give(np.angle(contact), turned.real, turned.imag) / s.width
        return 0.5 * (found + np.swapaxes(found, -1, -2))

    def output_bending(self, disc: int) -> Tuple[float, float]:
        """Give (mm/N) of an output pin under a disc, and its largest bending stress per force (N/mm^2 per N)."""

        s, b = self.setup, self.bodies
        beam = Beam(2 * b.output_pin_radius, b.length, b.output_both, s.modulus, s.poisson)
        return beam.under(disc * (s.width + b.gap), s.width)

    def _hole_give(self) -> float:
        """Give (mm/N) of the contact of an output pin in its hole at the largest force of an even sharing."""

        s, r = self.setup, self.bodies.output_pin_radius
        arm = np.maximum(np.sin(2 * np.pi * np.arange(s.output_pins) / s.output_pins), 0.0)
        force = s.torque / s.discs * arm.max() / (arm @ arm) / s.output_circle_radius
        hole = r + s.eccentricity + 0.5 * self.bodies.output_clearance
        b = np.sqrt(4 * force / (np.pi * s.width * self.reduced * (1 / r - 1 / hole)))
        return self._c * (2 * np.log(4 * r / b) + 2 * np.log(4 * min(hole, FLAT * r) / b) - 2)

    # --- The balance ---

    def _push(self, x: np.ndarray, gap: float, at) -> np.ndarray:
        """Force of every output pin for the unknowns in the positions ``at``."""

        return self._stiff * np.maximum((self._out[at] @ x[..., None])[..., 0] - gap, 0.0)

    def _as_far_as_a_touch(self, x: np.ndarray, dx: np.ndarray, out: np.ndarray, gap: float, load: float,
                           at) -> np.ndarray:
        """Share of a step to take first: where no output pin touches a disc, only to where one is pressed by the load."""

        part = np.ones(len(x))
        if not out.size:
            return part
        count, D = len(x), self.setup.discs
        free = ~(out.reshape(count, D, -1) > 0).any(-1, keepdims=True)
        depth, more = ((self._out[at] @ v[..., None]).reshape(count, D, -1) for v in (x, dx))
        enough = (load + 1e-3) / self._stiff.reshape(D, -1)
        with np.errstate(divide='ignore', invalid='ignore'):
            reach = np.where(free & (more > 0), (gap - depth + enough) / more, np.inf)
        return np.minimum(part, reach.min((1, 2)))

    def balance(self, torque: float, rubbing: float = 0.0, start: Optional[StackState] = None,
                rounds: int = 60) -> StackState:
        """Balance at ``torque`` (N mm on each disc in the mean), for every position."""

        s, J, C, size = self.setup, self._J, self._give, self._J.shape[-1]
        count, every = J.shape[:2]
        load = np.zeros(size)
        load[-1] = torque * s.discs / self._scale
        slack = 0.5 * self.bodies.output_clearance
        x, w = np.zeros((count, size)), np.zeros((count, every))
        if start is not None and torque:
            x, w = start.unknowns.copy(), start.passed.copy()
        elif torque:
            # All discs turned alike, their centres held.
            low, high = np.full(count, -0.2), np.full(count, 0.2)
            turns = self._rows[..., 0]
            for _ in range(18):
                middle = 0.5 * (low + high)
                less = (self._contact(middle[:, None] * turns - self.gap)[0] * turns).sum(1) < load[-1]
                low, high = np.where(less, middle, low), np.where(less, high, middle)
            x[:, np.unique(self._turns)] = x[:, -1:] = np.where(torque >= 0, high, low)[:, None]
        rub = np.zeros_like(J)
        if rubbing:
            rub[:, np.arange(every), self._turns] = rubbing * s.friction * self.places.friction_lever / self._scale
        JT = np.swapaxes(J + rub, -1, -2)
        small = 1e-7 * abs(load[-1]) * (1 + self._scale / max(s.output_circle_radius, self._scale)) + 1e-8 * abs(
            s.torque) / self._scale

        def look(x, w, at):
            away = (C[at] @ w[..., None])[..., 0]
            f, k, energy = self._contact((J[at] @ x[..., None])[..., 0] - self.gap[at] - away, at)
            out = self._push(x, slack, at)
            rest = (JT[at] @ w[..., None])[..., 0] + x @ self._own + (out[:, None] @ self._out[at])[:, 0] - load
            energy = energy.sum(1) + 0.5 * (w * away).sum(1) + 0.5 * ((x @ self._own) * x).sum(1) - x @ load
            if out.size:
                energy = energy + (0.5 * out ** 2 / self._stiff).sum(1)
            return f, k, rest, energy, out, f - w

        now = list(look(x, w, slice(None)))
        for _ in range(rounds):
            left = np.maximum(np.abs(now[2]).max(1), np.abs(now[5]).max(1))
            # Only the positions that are not in balance yet.
            at = np.flatnonzero(left > small)
            if not at.size:
                break
            left = left[at]
            f, k, rest, energy, out, lack = (one[at] for one in now)
            J_, T_, O_, x_, w_ = J[at], JT[at], self._out[at], x[at], w[at]
            solved = np.linalg.solve(k[..., None] * C[at] + np.eye(every),
                                     np.concatenate([k[..., None] * J_, lack[..., None]], axis=-1))
            H = T_ @ solved[..., :-1] + self._own + np.swapaxes(O_, -1, -2) @ ((self._stiff * (out > 0))[..., None] * O_)
            dx = -np.linalg.solve(H, rest[..., None] + T_ @ solved[..., -1:])[..., 0]
            dw = (solved[..., :-1] @ dx[..., None])[..., 0] + solved[..., -1]
            # Slope of the energy along the step.
            down = (dx * (rest + (np.swapaxes(J_, -1, -2) @ lack[..., None])[..., 0])).sum(1) - (
                dw * (C[at] @ lack[..., None])[..., 0]).sum(1)
            part = self._as_far_as_a_touch(x_, dx, out, slack, abs(load[-1]), at)
            todo = np.arange(len(at))
            for _ in range(8 if rubbing else 30):
                x_new, w_new = x_[todo] + part[todo, None] * dx[todo], w_[todo] + part[todo, None] * dw[todo]
                trial = look(x_new, w_new, at[todo])
                x[at[todo]], w[at[todo]] = x_new, w_new
                for whole, one in zip(now, trial, strict=True):
                    whole[at[todo]] = one
                bad = np.maximum(np.abs(trial[2]).max(1), np.abs(trial[5]).max(1)) > 0.9 * left[todo]
                if not rubbing:
                    bad &= trial[3] > energy[todo] + 1e-4 * part[todo] * down[todo]
                todo = todo[bad]
                if not todo.size:
                    break
                part[todo] *= 0.5
        f, k, rest, _, out, lack = now
        shift = np.zeros((count, s.discs, 2)) if self._shifts is None else x[:, self._shifts]
        found = np.maximum(np.abs(rest).max(1), np.abs(lack).max(1)) <= 100 * small
        return StackState(x[:, -1] / self._scale, shift, f, k, found, x, w,
                          out.reshape(count, s.discs, -1) if out.size else np.zeros((count, s.discs, 0)))

    def change(self, state: StackState, waves: np.ndarray, bends: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """As :meth:`.cycloidal_load.Mesh.change`, for the whole reducer."""

        J, k = self._J, state.stiffness[..., None]
        softer = 2 * self._c * (1 / self.relative - self._rounded / self._rounding)[..., None] * bends
        away = waves + state.force[..., None] * softer
        size = J.shape[-1]
        solved = np.linalg.solve(k * self._give + np.eye(J.shape[1]), np.concatenate([k * J, k * away], axis=-1))
        pressed = (self._stiff * (state.output.reshape(len(k), -1) > 0))[..., None] * self._out
        H = np.swapaxes(J, -1, -2) @ solved[..., :size] + self._own + np.swapaxes(self._out, -1, -2) @ pressed
        moved = np.linalg.solve(H, np.swapaxes(J, -1, -2) @ solved[..., size:])
        return solved[..., :size] @ moved - solved[..., size:], moved[:, -1] / self._scale

    def bearing_load(self, state: StackState, torque: float) -> np.ndarray:
        """Force of the eccentric's bearing on every disc (position, disc)."""

        D = self.setup.discs
        pull = np.stack([(state.force * n).reshape(len(state.force), D, -1).sum(-1)
                         for n in (self.places.nx, self.places.ny)], axis=-1)
        for m, place in enumerate(self.places.each):
            pull[:, m] += state.output[:, m].sum(-1)[:, None] * np.stack([place.eccentric.real, place.eccentric.imag], axis=-1)
        return np.hypot(pull[..., 0], pull[..., 1])

    def output_load(self, state: StackState) -> Tuple[float, float]:
        if not state.output.size:
            return 0.0, 0.0
        most = state.output.max((0, 2))
        return float(most.max()), float(max(force * self.output_bending(m)[1] for m, force in enumerate(most)))
