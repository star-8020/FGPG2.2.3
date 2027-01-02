"""Where a generated root fillet meets a flank with a profile modification (issue #146).

A modified flank is cut by a tool whose own flank carries the counterpart of the modification,
with the tip round tangent to it.  Such a tool cuts a fillet that runs into the modified flank
without a corner.  The tip round stands a little to the side of where it stands on the plain
tool, and a shift of the tool along its pitch line (of a shaper cutter, a turn of its tip
about its axis) only turns the curve that the round cuts about the gear's axis.  So no tool has
to be built: the fillet is the plain tool's curve, run on or cut short, and turned to the one
place where it touches the modified flank.

With ``rho`` the length of roll of the flank, ``C(rho)`` the material taken off and
``chi`` the angle of a curve to the radius, the flank has

    ``tan(chi) = (rho**2 + C'(rho) r**2) / (r_b rho)``,      ``r**2 = r_b**2 + rho**2``

and the fillet touches it where both have the same ``chi`` at the same ``r``
(:func:`join_fillet`).  The modification reaches its amounts at the root form diameter, which
is this point, so the two are found together.

Two cases need more:

* **No such point.**  Close to the base circle, a flank whose material comes off towards the tip
  (``C' > 0``) turns towards the circumference faster than the fillet: a flank defined by an amount
  over the length of roll is no shape a tool can cut there.  The tool's flank is then
  straight (of a cutter, a plain involute) below the point that cuts ``d_Ff``, and the gear gets
  the involute which that piece cuts, tangent to the modified flank and to the fillet.  Of all such
  pieces the shortest is taken.
* **An undercut tooth.**  Its fillet crosses the flank at a corner without a modification too; that
  corner stays, without the part that the modification would add to it.

Frame: as drawn, the space (for a ring its complement's) on +x, the flank at positive angles,
the tooth beyond it.  Lengths in mm, angles in rad.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from .profile_relief import ProfileRelief

# Steps in which the point of contact is looked for along the fillet.
STEPS = 240
# Shortest piece (mm) of the straight tool flank's involute that is drawn.
LEAST_BRIDGE = 1e-4
# Slope dC/d(rho) of a modification at d_Ff that counts as none.
NO_SLOPE = 1e-12


@dataclass(frozen=True)
class RoundEnvelope:
    """The curve that a tool's tip round cuts in the gear, by a parameter of the tool's round or roll.

    ``at(u)``: point and unit normal into the tooth (into the drawn tooth, also of a ring's
    complement).  It runs from the root circle (``start``) to where the round meets the plain
    tool's flank (``end``), and on beyond; ``joint`` is where the plain fillet ends: at ``end``, or
    before it where the tooth is undercut.
    """

    at: Callable[[float], Tuple[np.ndarray, np.ndarray]]
    start: float
    end: float
    joint: float

    @property
    def undercut(self) -> bool:
        return self.joint != self.end

    def state(self, u: float) -> Tuple[float, float, float]:
        """Radius, polar angle and angle to the radius of the curve at ``u``."""

        point, normal = self.at(u)
        radius = float(np.hypot(*point))
        along, across = point / radius, np.array([-point[1], point[0]]) / radius
        return (radius, float(np.arctan2(point[1], point[0])),
                float(np.arctan2(-(normal @ along), normal @ across)))


@dataclass(frozen=True)
class Bridge:
    """The involute that a straight piece of the tool's flank cuts between the fillet and the flank:
    its base radius, its polar angle on that circle, and its lengths of roll where the tool's round
    ends (``touch``, negative on an undercut tooth: on the involute's other branch), where the
    flank starts (``end``) and where it is drawn from (``drawn``)."""

    base: float
    start: float
    touch: float
    end: float
    drawn: float

    @property
    def length(self) -> float:
        """Length (mm) of the piece that is drawn."""

        return (self.end ** 2 - self.drawn ** 2) / (2 * self.base)


@dataclass
class FilletJoint:
    """A generated root fillet next to a modified flank.

    Attributes:
        relief: the modification, with the root form diameter of this joint.
        rho: length of roll where the flank starts (``d_Ff``).
        turn: how far the plain tool's fillet curve is turned about the gear's axis (rad,
            positive towards larger polar angles).
        envelope: the curve of the tool's tip round.
        first, last: its parameters where the drawn fillet starts and ends.
        touch: its parameter where the tool's round ends (beyond ``last`` on an undercut tooth).
        bridge: the piece between the fillet and the flank, or ``None``.
        corner: angle (rad) at which the fillet of an undercut tooth crosses the flank, else 0.
        short_of: of a root relief too steep to reach its amount on the flank: the amount (mm)
            at ``d_Ff`` and the one it would reach at the plain tool's.
    """

    relief: ProfileRelief
    rho: float
    turn: float
    envelope: RoundEnvelope
    first: float
    last: float
    touch: float
    bridge: Optional[Bridge] = None
    corner: float = 0.0
    short_of: Optional[Tuple[float, float]] = None

    def fillet(self, samples: int) -> np.ndarray:
        """Points of the turned fillet curve, from the root circle on, about evenly spaced along it."""

        def points(at):
            return np.array([self.envelope.at(u)[0] for u in at])

        even = np.linspace(self.first, self.last, STEPS + 1)
        length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points(even), axis=0).T))])
        # The ends stay what they are; the points between are on the curve whatever their spacing.
        at = np.interp(np.linspace(0.0, length[-1], max(samples, 2)), length, even)
        at[[0, -1]] = self.first, self.last
        return _turned(points(at), self.turn)

    def contact(self, u: float) -> Tuple[np.ndarray, np.ndarray]:
        """The point of the turned fillet curve at ``u`` and its unit normal into the tooth, one row each."""

        point, normal = self.envelope.at(u)
        return _turned(point[None], self.turn), _turned(normal[None], self.turn)

    def end_tangent(self) -> Tuple[float, float]:
        """Unit tangent of the drawn fillet where it ends, towards the flank."""

        normal = self.contact(self.last)[1][0]
        return float(normal[1]), float(-normal[0])

    def tool_flank(self, samples: int, drawn: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """Points of the gear cut from the end of the tool's round to the start of its curved flank,
        and unit normals into the tooth: one point, or the bridge (``drawn``: as far as it is drawn)."""

        if self.bridge is None:
            return self.contact(self.touch)
        bridge = self.bridge
        roll = np.linspace(bridge.drawn if drawn else bridge.touch, bridge.end, max(samples, 2))
        angle = bridge.start + roll / bridge.base
        normal = np.column_stack([-np.sin(angle), np.cos(angle)])
        return bridge.base * np.column_stack([np.cos(angle), np.sin(angle)]) - roll[:, None] * normal, normal


def _turned(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def sloped(relief: Optional[ProfileRelief]) -> bool:
    """Whether a modified flank has another tangent at the root form diameter than the involute."""

    return relief is not None and abs(float(relief.slope(relief.root_end))) >= NO_SLOPE


def flank_lean(relief: ProfileRelief, rho: float) -> float:
    """Angle ``chi`` of the modified flank to the radius at the length of roll ``rho``."""

    rb = relief.base_radius
    rate = relief.direction * float(relief.slope(rho))
    return float(np.arctan2(rho * rho + rate * (rb * rb + rho * rho), rb * rho))


class _Search:
    """The fillet curve against the flank whose modification ends where the fillet meets it."""

    def __init__(self, envelope: RoundEnvelope, law: Callable[[float], Optional[ProfileRelief]],
                 rho: float, base_radius: float):
        self.envelope, self.law, self.rho, self.rb = envelope, law, rho, base_radius

    def gap(self, u: float) -> Optional[float]:
        """``chi`` of the flank less that of the fillet at its point ``u``; ``None`` off the flank."""

        radius, _, lean = self.envelope.state(u)
        rho = self._roll(radius)
        relief = None if rho is None else self.law(rho)
        return None if relief is None else flank_lean(relief, rho) - lean

    def _roll(self, radius: float) -> Optional[float]:
        return float(np.sqrt(radius ** 2 - self.rb ** 2)) if radius > self.rb * (1 + 1e-12) else None

    def contact(self) -> Optional[float]:
        """Parameter of the point of contact nearest the plain joint, or ``None``."""

        env = self.envelope
        now, before = env.joint, self.gap(env.joint)
        if before is None:
            return None
        if before > 0 and env.undercut:
            return None
        # Where the flank leans less than the fillet they meet farther from the root circle.
        span = env.end - env.start
        step = np.sign(-before) * span / STEPS
        most = 2.0 * abs(span)
        # Short steps first: close to the base circle the flank turns within micrometres.
        move = 1e-3 * step
        while abs(now + move - env.joint) < (most if before < 0 else abs(env.joint - env.start)):
            there = now + move
            value = self.gap(there)
            if value is None:
                return None
            if value * before <= 0:
                return float(brentq(self.gap, *sorted((now, there)), xtol=1e-15, rtol=1e-15))
            now, before = there, value
            move = np.sign(step) * min(abs(step), 1.3 * abs(move))
        return None


def join_fillet(envelope: RoundEnvelope, law: Callable[[float], Optional[ProfileRelief]], rho: float,
                plain_relief: ProfileRelief, centre_line: float) -> Optional[FilletJoint]:
    """The fillet of a tool with the modification on its flank, or ``None`` where the fillet keeps
    the corner it has without this (see the module).

    Args:
        envelope: the curve cut by the tool's tip round.
        law: the modification with its root form diameter at a length of roll; ``None`` off the flank.
        rho: length of roll where the plain flank starts.
        plain_relief: the modification with the root form diameter there.
        centre_line: polar angle of the line on which the fillets of both flanks meet.
    """

    ring = plain_relief.direction < 0
    search = _Search(envelope, law, rho, plain_relief.base_radius)
    u = search.contact()
    short = False
    if u is None and float(plain_relief.slope(plain_relief.root_end)) < 0 and not ring:
        # A short, steep root relief gets steeper as the fillet shortens it and never meets the
        # fillet.  Keep its slope, as if it ran on to the plain root form diameter.
        fixed = _Search(envelope, lambda r: plain_relief if r < plain_relief.tip_end else None, rho,
                        plain_relief.base_radius)
        u = fixed.contact()
        short = u is not None
    if u is not None:
        radius, angle, _ = envelope.state(u)
        roll = float(np.sqrt(radius ** 2 - plain_relief.base_radius ** 2))
        relief = plain_relief if short else law(roll)
        joint = FilletJoint(relief, roll, float(relief.polar(roll)[1]) - angle, envelope, envelope.start, u, u)
        if short:
            joint.short_of = (float(relief.amount(roll)), float(relief.amount(relief.root_end)))
    elif not ring and float(plain_relief.slope(plain_relief.root_end)) > 0:
        joint = _bridged(envelope, law, rho, plain_relief)
    else:
        return None
    return joint if joint is None else _cut_at_centre(joint, centre_line)


def _cut_at_centre(joint: FilletJoint, centre_line: float) -> FilletJoint:
    """The fillet up to the line where that of the other flank meets it (a full round root that
    was turned towards the space)."""

    env = joint.envelope
    ring = centre_line > 0

    def past(u):
        angle = env.state(u)[1] + joint.turn - centre_line
        return angle if ring else -angle

    if past(env.start) > 1e-12:
        joint.first = float(brentq(past, env.start, joint.last, xtol=1e-15))
    return joint


def _bridged(envelope: RoundEnvelope, law: Callable[[float], Optional[ProfileRelief]], rho: float,
             plain_relief: ProfileRelief) -> Optional[FilletJoint]:
    """The joint over the shortest straight piece of the tool's flank (see the module)."""

    rb = plain_relief.base_radius

    def joint_at(form) -> Optional[FilletJoint]:
        """The joint of a flank that starts at the length of roll ``form``."""

        relief = law(form)
        if relief is None:
            return None
        lean, radius = flank_lean(relief, form), float(np.hypot(rb, form))
        base, end = radius * np.cos(lean), radius * np.sin(lean)
        # A straight tool flank cuts the involute of ``base``; the round meets it where the normal
        # of the fillet curve passes the axis at that distance.

        def off(u):
            r, _, chi = envelope.state(u)
            return r * np.cos(chi) - base

        if not off(envelope.start) < 0 < off(envelope.end):
            return None
        u = float(brentq(off, *sorted((envelope.start, envelope.end)), xtol=1e-15, rtol=1e-15))
        touch_radius, touch_angle, chi = envelope.state(u)
        touch = float(touch_radius * np.sin(chi))
        start = float(relief.polar(form)[1]) - end / base + np.arctan(end / base)
        turn = float(start + touch / base - np.arctan(touch / base) - touch_angle)
        return FilletJoint(relief, float(form), turn, envelope, envelope.start, u, u,
                           Bridge(float(base), float(start), touch, float(end), max(touch, 0.0)))

    def length(form):
        joint = joint_at(form)
        return np.inf if joint is None else joint.bridge.end - joint.bridge.touch

    most = max(3.0 * rho, 0.1 * plain_relief.tip_end)
    grid = np.linspace(0.02, 1.0, 50) ** 2 * most
    # The shortest piece on the way in from the outside: on the base circle itself the flank runs
    # along the circumference and the length falls again, to shapes that are no tooth.
    k = len(grid) - 1
    now = length(grid[k])
    while k > 0 and (there := length(grid[k - 1])) <= now:
        k, now = k - 1, there
    if k == 0 or not np.isfinite(now):
        return None
    form = float(minimize_scalar(length, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
                                 method="bounded", options={"xatol": 1e-9}).x)
    if length(form) <= 0:
        # The fillet just touches the flank, at two places closer together than the search looks.
        outer = next((x for x in grid if x > form and length(x) > 0), None)
        if outer is None:
            return None
        joint = joint_at(float(brentq(length, form, outer, xtol=1e-14)))
        joint.bridge = None
        return joint
    joint = joint_at(form)
    if joint.bridge.touch >= 0:
        return joint
    # An undercut tooth: the fillet crosses the involute of the straight piece.  Where it would cross
    # the flank above that, the flank starts there.
    above = _crossing(joint)
    if above is None:
        return None
    if above > joint.bridge.end:

        def beyond(x):
            there = joint_at(x)
            roll = None if there is None else _crossing(there)
            return -1.0 if roll is None else roll - there.bridge.end

        over = next((x for x in np.linspace(form, most, 40)[1:] if beyond(x) <= 0), None)
        if over is None:
            return None
        joint = joint_at(float(brentq(beyond, form, over, xtol=1e-13)))
        _crossing(joint)
    return joint


def _crossing(joint: FilletJoint) -> Optional[float]:
    """End the fillet of an undercut tooth where it last crosses the involute of the straight piece.

    Returns the length of roll on that involute, which may lie beyond its end, or ``None``."""

    env, bridge = joint.envelope, joint.bridge

    def involute(radius):
        roll = float(np.sqrt(max(radius ** 2 - bridge.base ** 2, 0.0)))
        return roll, bridge.start + roll / bridge.base - np.arctan(roll / bridge.base)

    def depth(u):
        radius, angle, _ = env.state(u)
        return 1.0 if radius <= bridge.base else angle + joint.turn - involute(radius)[1]

    # From where the round ends, on the other branch of the involute, so short of this one.
    grid = np.linspace(joint.touch, env.start, 4 * STEPS)
    values = np.array([depth(u) for u in grid])
    found = next((k for k, (a, b) in enumerate(pairwise(values)) if a <= 0 < b), None)
    if found is None:
        return None
    u = float(brentq(depth, *sorted(grid[found:found + 2]), xtol=1e-15))
    radius, _, lean = env.state(u)
    roll = involute(radius)[0]
    joint.last, joint.corner = u, float(abs(np.arctan2(roll, bridge.base) - lean))
    joint.bridge = replace(bridge, drawn=min(roll, bridge.end))
    return roll


def drawn_pieces(joint: FilletJoint, samples: int) -> List[np.ndarray]:
    """The fillet as it is drawn, from the root circle to the flank: one curve where it is smooth,
    or the fillet and the involute it crosses."""

    fillet = joint.fillet(samples)
    bridge = joint.bridge
    if bridge is None or bridge.length < LEAST_BRIDGE:
        fillet[-1] = joint.relief.point(joint.rho)
        return [fillet]
    if joint.corner:
        return [fillet, joint.tool_flank(samples, drawn=True)[0]]
    count = int(np.ceil(samples * bridge.length / float(np.hypot(*np.diff(fillet, axis=0).T).sum())))
    return [np.vstack([fillet, joint.tool_flank(max(4, count + 1), drawn=True)[0][1:]])]
