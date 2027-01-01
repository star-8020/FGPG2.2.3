"""Tip and root relief, profile slope and profile crowning of an involute flank
(ISO 21771-1, 8.3.2 to 8.3.4).

A relief is a continuously increasing removal of material from the transverse
profile, from a start diameter towards the tip (tip relief ``C_alpha_a``, from
``d_C_alpha_a``) or towards the root (root relief ``C_alpha_f``, from ``d_C_alpha_f``).  Here
it grows linearly along the line of action (the roll length
``rho = sqrt(r**2 - r_b**2)``) and reaches its amount where the involute flank
ends: at the tip form diameter ``d_Fa`` for the tip relief and at the root form
diameter ``d_Ff`` for the root relief.

Profile slope modification ``C_H_alpha`` (8.3.3) runs over the whole flank,
linear along the line of action: positive takes material off towards the tip
(0 at ``d_Ff``, ``C_H_alpha`` at ``d_Fa``), negative towards the root.  Profile
crowning ``C_alpha`` (8.3.4) is a parabola in the length of roll from its
centre (by default the middle of the flank's roll length), reaching
``C_alpha`` at the farther end of the flank.  All modifications add up.

The amount is measured normal to the involute, in the transverse plane.  Turning
an involute about the gear axis by ``delta / r_b`` moves it by ``delta`` along
its normal, so the relieved flank is the involute with each point turned by
``C(rho) / r_b`` into the tooth.

All angles follow the geometry generator's polar convention: the tooth space
centre is on the +x axis, the flank at positive angles, the tooth at larger
angles.  Lengths are in mm.

An internal gear is drawn through its complement: there the drawn space is a
tooth of the ring, and the ring's tip lies at the smaller diameter.  With
``direction = -1`` the values are the ring's (tip relief at the ring's tip,
``tip_end < root_end``) and the material comes off towards smaller angles.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq


class NoRound(ValueError):
    """No arc of the radius given joins the modified flank and the circle."""


@dataclass
class ProfileRelief:
    """Tip and root relief of one flank (transverse section)."""

    base_radius: float
    start_angle: float     # polar angle of the involute on the base circle
    tip_amount: float      # C_alpha_a [mm]
    tip_start: float       # roll length of d_C_alpha_a [mm]
    tip_end: float         # roll length of d_Fa, where C_alpha_a is reached [mm]
    root_amount: float     # C_alpha_f [mm]
    root_start: float      # roll length of d_C_alpha_f [mm]
    root_end: float        # roll length of d_Ff, where C_alpha_f is reached [mm]
    slope_amount: float = 0.0     # C_H_alpha [mm], signed (8.3.3)
    crowning_amount: float = 0.0  # C_alpha [mm] (8.3.4)
    crowning_centre: float = 0.0  # roll length of the crowning centre [mm]
    crowning_half: float = 1.0    # roll distance at which C_alpha is reached [mm]
    direction: float = 1.0        # +1 external gear; -1 ring (the roll falls towards the tip)

    @property
    def whole_flank(self) -> bool:
        """True when a slope or crowning changes the whole flank (no unmodified part)."""

        return self.slope_amount != 0 or self.crowning_amount > 0

    def amount(self, rho):
        """Relief at roll length ``rho`` [mm], normal to the involute."""

        rho = np.asarray(rho, dtype=float)
        out = np.zeros_like(rho)
        if self.tip_amount > 0:
            out = out + np.where(self._past(rho, self.tip_start), self.tip_amount * (rho - self.tip_start)
                                 / (self.tip_end - self.tip_start), 0.0)
        if self.root_amount > 0:
            out = out + np.where(self._past(self.root_start, rho), self.root_amount * (self.root_start - rho)
                                 / (self.root_start - self.root_end), 0.0)
        length = self.tip_end - self.root_end
        if self.slope_amount > 0:
            out = out + self.slope_amount * (rho - self.root_end) / length
        elif self.slope_amount < 0:
            out = out - self.slope_amount * (self.tip_end - rho) / length
        if self.crowning_amount > 0:
            out = out + self.crowning_amount * ((rho - self.crowning_centre) / self.crowning_half) ** 2
        return out

    def _past(self, a, b):
        """Whether the roll length ``a`` lies nearer the tip than ``b``."""

        return a > b if self.direction > 0 else a < b

    def slope(self, rho):
        """``d amount / d rho``."""

        rho = np.asarray(rho, dtype=float)
        out = np.zeros_like(rho)
        if self.tip_amount > 0:
            out = out + np.where(self._past(rho, self.tip_start),
                                 self.tip_amount / (self.tip_end - self.tip_start), 0.0)
        if self.root_amount > 0:
            out = out - np.where(self._past(self.root_start, rho),
                                 self.root_amount / (self.root_start - self.root_end), 0.0)
        if self.slope_amount != 0:
            out = out + self.slope_amount / (self.tip_end - self.root_end)
        if self.crowning_amount > 0:
            out = out + 2 * self.crowning_amount * (rho - self.crowning_centre) / self.crowning_half ** 2
        return out

    def turn(self, rho):
        """Turn [rad] of the flank point at ``rho`` that takes its material off (negative for a ring)."""

        return self.direction * self.amount(rho) / self.base_radius

    def polar(self, rho) -> Tuple[np.ndarray, np.ndarray]:
        """Radius and polar angle of the relieved flank at roll length ``rho``."""

        rho = np.asarray(rho, dtype=float)
        rb = self.base_radius
        t = rho / rb
        return (np.hypot(rb, rho),
                self.start_angle + t - np.arctan(t) + self.turn(rho))

    def point(self, rho) -> np.ndarray:
        radius, angle = self.polar(rho)
        return np.array([radius * np.cos(angle), radius * np.sin(angle)])

    def normal(self, rho) -> np.ndarray:
        """Unit normal of the relieved flank at ``rho``, pointing into the tooth
        (for a ring: into the complement's tooth, the ring's space)."""

        rb = self.base_radius
        radius, angle = self.polar(rho)
        d_radius = rho / radius
        d_angle = (rho * rho / (rb * rb + rho * rho) + self.direction * self.slope(rho)) / rb
        tangent = d_radius * np.array([np.cos(angle), np.sin(angle)]) \
            + radius * d_angle * np.array([-np.sin(angle), np.cos(angle)])
        length = np.hypot(*tangent)
        if np.any(length == 0):  # an involute starts radially on its base circle
            tangent = np.where(length == 0, np.array([np.cos(angle), np.sin(angle)]), tangent)
            length = np.where(length == 0, 1.0, length)
        tangent = tangent / length
        return np.array([-tangent[1], tangent[0]])

    def corner(self, rho: float) -> float:
        """Angle (rad) at ``rho`` between the modified flank and the involute turned with its
        amount there: 0 unless the modification has a slope."""

        angle = self.start_angle + float(self.turn(rho)) + rho / self.base_radius
        return float(np.arccos(np.clip(self.normal(rho) @ np.array([-np.sin(angle), np.cos(angle)]), -1.0, 1.0)))

    def corner_reach(self, rho: float, rho_end: float) -> float:
        """Distance (mm) along the flank from ``rho`` towards ``rho_end`` within which :meth:`corner`
        falls to half its value: close to the base circle it does so in a fraction of a micrometre."""

        rolls = rho + (rho_end - rho) * np.concatenate([[0.0], np.geomspace(1e-6, 1.0, 400)])
        half = 0.5 * self.corner(rho)
        below = [k for k, r in enumerate(rolls) if self.corner(r) <= half]
        last = below[0] if below else len(rolls) - 1
        points = np.column_stack([self.point(r) for r in rolls[:last + 1]])
        return float(np.hypot(*np.diff(points)).sum())

    def flank(self, rho_start: float, rho_end: float, samples: int) -> List[Tuple[float, float]]:
        """Relieved flank from ``rho_start`` to ``rho_end``, with the start of each
        relief as a vertex (the flank has a corner there)."""

        rolls = np.linspace(rho_start, rho_end, max(int(samples), 2))
        corners = [r for r, c in ((self.tip_start, self.tip_amount),
                                  (self.root_start, self.root_amount))
                   if c > 0 and rho_start < r < rho_end]
        rolls = np.unique(np.concatenate([rolls, corners]))
        radius, angle = self.polar(rolls)
        return list(zip(map(float, radius * np.cos(angle)), map(float, radius * np.sin(angle)), strict=True))

    def round_to_circle(self, rho_from: float, circle_radius: float, radius: float,
                        outer: bool = True) -> Tuple[float, Tuple[float, float]]:
        """Arc of ``radius`` tangent to the modified flank and to a circle about the gear axis.

        ``outer``: the circle bounds the drawn tooth (the tip circle, or the root circle of a
        ring, drawn through its complement); else the drawn space (the tip circle of a ring).
        Returns ``(rho, centre)``: the roll length where the arc leaves the flank and the arc's
        centre.  ``rho_from`` is a roll length on the flank from which the arc does not
        reach the circle.
        """

        side = 1.0 if outer else -1.0
        offset = side * radius
        rho_circle = float(np.sqrt(max(circle_radius ** 2 - self.base_radius ** 2, 0.0)))

        def centre_at(rho):
            return self.point(rho) + offset * self.normal(rho)

        def gap(rho):
            return side * float(np.hypot(*centre_at(rho)) - (circle_radius - offset))

        if not gap(rho_from) < 0 or not gap(rho_circle) >= 0:
            raise NoRound
        ends = sorted((rho_from, rho_circle))
        rho = float(brentq(gap, *ends, xtol=1e-14 * circle_radius))
        centre = centre_at(rho)
        return rho, (float(centre[0]), float(centre[1]))

    def tip_round(self, rho_from: float, tip_radius: float,
                  edge_radius: float) -> Tuple[float, Tuple[float, float]]:
        """Tip round tangent to the modified flank and the tip circle (:meth:`round_to_circle`)."""

        try:
            return self.round_to_circle(rho_from, tip_radius, edge_radius, outer=self.direction > 0)
        except NoRound:
            raise ValueError(
                f"The tip round (e = {edge_radius:g} mm) does not fit on the relieved flank: "
                "make it smaller or start the tip relief lower.") from None
