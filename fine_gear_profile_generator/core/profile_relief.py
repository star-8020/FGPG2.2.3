"""Tip and root relief of an involute flank (ISO 21771-1, 8.3.2).

A relief is a continuously increasing removal of material from the transverse
profile, from a start diameter towards the tip (tip relief ``C_alpha_a``, from
``d_Ca``) or towards the root (root relief ``C_alpha_f``, from ``d_Cf``).  Here
it grows linearly along the line of action (the roll length
``rho = sqrt(r**2 - r_b**2)``) and reaches its amount where the involute flank
ends: at the tip form diameter ``d_Fa`` for the tip relief and at the root form
diameter ``d_Ff`` for the root relief.

The amount is measured normal to the involute, in the transverse plane.  Turning
an involute about the gear axis by ``delta / r_b`` moves it by ``delta`` along
its normal, so the relieved flank is the involute with each point turned by
``C(rho) / r_b`` into the tooth.

All angles follow the geometry generator's polar convention: the tooth space
centre is on the +x axis, the flank at positive angles, the tooth at larger
angles.  Lengths are in mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy.optimize import brentq


@dataclass
class ProfileRelief:
    """Tip and root relief of one flank (transverse section)."""

    base_radius: float
    start_angle: float     # polar angle of the involute on the base circle
    tip_amount: float      # C_alpha_a [mm]
    tip_start: float       # roll length of d_Ca [mm]
    tip_end: float         # roll length of d_Fa, where C_alpha_a is reached [mm]
    root_amount: float     # C_alpha_f [mm]
    root_start: float      # roll length of d_Cf [mm]
    root_end: float        # roll length of d_Ff, where C_alpha_f is reached [mm]

    def amount(self, rho):
        """Relief at roll length ``rho`` [mm], normal to the involute."""

        rho = np.asarray(rho, dtype=float)
        out = np.zeros_like(rho)
        if self.tip_amount > 0:
            out = out + np.where(rho > self.tip_start, self.tip_amount * (rho - self.tip_start)
                                 / (self.tip_end - self.tip_start), 0.0)
        if self.root_amount > 0:
            out = out + np.where(rho < self.root_start, self.root_amount * (self.root_start - rho)
                                 / (self.root_start - self.root_end), 0.0)
        return out

    def slope(self, rho):
        """``d amount / d rho``."""

        rho = np.asarray(rho, dtype=float)
        out = np.zeros_like(rho)
        if self.tip_amount > 0:
            out = out + np.where(rho > self.tip_start,
                                 self.tip_amount / (self.tip_end - self.tip_start), 0.0)
        if self.root_amount > 0:
            out = out - np.where(rho < self.root_start,
                                 self.root_amount / (self.root_start - self.root_end), 0.0)
        return out

    def polar(self, rho) -> Tuple[np.ndarray, np.ndarray]:
        """Radius and polar angle of the relieved flank at roll length ``rho``."""

        rho = np.asarray(rho, dtype=float)
        rb = self.base_radius
        t = rho / rb
        return (np.hypot(rb, rho),
                self.start_angle + t - np.arctan(t) + self.amount(rho) / rb)

    def point(self, rho) -> np.ndarray:
        radius, angle = self.polar(rho)
        return np.array([radius * np.cos(angle), radius * np.sin(angle)])

    def normal(self, rho) -> np.ndarray:
        """Unit normal of the relieved flank at ``rho``, pointing into the tooth."""

        rb = self.base_radius
        radius, angle = self.polar(rho)
        d_radius = rho / radius
        d_angle = (rho * rho / (rb * rb + rho * rho) + self.slope(rho)) / rb
        tangent = d_radius * np.array([np.cos(angle), np.sin(angle)]) \
            + radius * d_angle * np.array([-np.sin(angle), np.cos(angle)])
        tangent = tangent / np.hypot(*tangent)
        return np.array([-tangent[1], tangent[0]])

    def flank(self, rho_start: float, rho_end: float, samples: int) -> List[Tuple[float, float]]:
        """Relieved flank from ``rho_start`` to ``rho_end``, with the start of each
        relief as a vertex (the flank has a corner there)."""

        rolls = np.linspace(rho_start, rho_end, max(int(samples), 2))
        corners = [r for r, c in ((self.tip_start, self.tip_amount),
                                  (self.root_start, self.root_amount))
                   if c > 0 and rho_start < r < rho_end]
        rolls = np.unique(np.concatenate([rolls, corners]))
        radius, angle = self.polar(rolls)
        return list(zip(map(float, radius * np.cos(angle)), map(float, radius * np.sin(angle))))

    def tip_round(self, rho_low: float, tip_radius: float,
                  edge_radius: float) -> Tuple[float, Tuple[float, float]]:
        """Tip round tangent to the relieved flank and the tip circle.

        Returns ``(rho, centre)``: the roll length where the round leaves the
        flank and the round's centre.
        """

        rho_tip = float(np.sqrt(tip_radius ** 2 - self.base_radius ** 2))

        def gap(rho):
            centre = self.point(rho) + edge_radius * self.normal(rho)
            return float(np.hypot(*centre) - (tip_radius - edge_radius))

        if not gap(rho_low) < 0:
            raise ValueError(
                f"The tip round (e = {edge_radius:g} mm) does not fit on the relieved flank: "
                "make it smaller or start the tip relief lower.")
        rho = float(brentq(gap, rho_low, rho_tip, xtol=1e-14 * tip_radius))
        centre = self.point(rho) + edge_radius * self.normal(rho)
        return rho, (float(centre[0]), float(centre[1]))
