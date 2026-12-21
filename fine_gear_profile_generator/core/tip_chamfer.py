"""Tip corner chamfer of an external gear (ISO 21771-1, 8.2.2).

The chamfer is generated with the involute flank by a semi-topping tool: a
secondary flank at the chamfering pressure angle ``alpha_KP0`` on the tool.  On
the gear it is a second involute, of the chamfering base circle
``d_bK = d cos(alpha_KP0t)`` (Formulas 239 and 240), that leaves the flank at the
tip form diameter ``d_Fa = d_a - 2 h_K`` (Formula 238) and runs to the tip.

All angles follow the geometry generator's polar convention: the tooth space
centre is on the +x axis, the flank at positive angles, the tooth at larger
angles.  Lengths are in mm; the values of a helical gear are transverse ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from .gear_math import involute as _inv


@dataclass
class TipChamfer:
    """A tip chamfer resolved for one tooth flank (transverse section)."""

    height: float            # h_K [mm]
    angle_t: float           # transverse chamfering pressure angle alpha_KP0t [rad]
    base_radius: float       # d_bK / 2
    form_radius: float       # d_Fa / 2, where the chamfer leaves the flank
    offset: float            # polar angle of the chamfer: offset + inv(arccos(r_bK / R))
    end_radius: float        # where the chamfer ends (tip circle or tip round)
    round_centre: Optional[Tuple[float, float]]  # centre of the tip round, if any
    edge_angle: float        # polar angle where the tip circle starts
    tip_thickness: float     # s_aK [mm], transverse, with a sharp chamfer corner
    tool_form_height: float  # h_FfP0 [mm] of the semi-topping tool

    def angle(self, radius):
        """Polar angle of the chamfer at ``radius``."""

        return self.offset + _inv(np.arccos(self.base_radius / np.asarray(radius, dtype=float)))

    def points(self, samples: int) -> List[Tuple[float, float]]:
        """Chamfer from the tip form circle to its end, ``samples`` points."""

        radii = np.linspace(self.form_radius, self.end_radius, max(int(samples), 2))
        angles = self.angle(radii)
        return list(zip(map(float, radii * np.cos(angles)), map(float, radii * np.sin(angles)), strict=True))


def resolve(height: float, angle_deg: float, helix_angle_deg: float, module: float,
            teeth: float, pressure_angle: float, involute_start_angle: float,
            mid_angle: float, tip_radius: float, edge_radius: float,
            generating_shift: float) -> TipChamfer:
    """Chamfer of a tooth flank.

    Args:
        height: ``h_K`` in mm (radial).
        angle_deg: normal chamfering pressure angle ``alpha_KP0`` in degrees.
        helix_angle_deg: helix angle (0 for spur gears).
        module, teeth, pressure_angle: transverse module, tooth number and
            pressure angle (radians) of the section drawn.
        involute_start_angle: polar angle of the flank on the base circle.
        mid_angle: polar angle of the tooth centre line.
        tip_radius: tip circle radius in mm.
        edge_radius: radius of the tip round in mm (0 for a sharp corner).
        generating_shift: ``x_E m_n`` in mm (the tool datum line above the
            generating pitch line).

    Raises:
        ValueError: if the chamfer does not fit the tooth.
    """

    r = 0.5 * module * teeth
    rb = r * np.cos(pressure_angle)
    alpha_kt = float(np.arctan(np.tan(np.deg2rad(angle_deg))
                               / np.cos(np.deg2rad(helix_angle_deg))))
    if not alpha_kt > pressure_angle:
        raise ValueError("The chamfering pressure angle must be above the pressure angle.")
    rbk = r * np.cos(alpha_kt)
    r_fa = tip_radius - height
    if not r_fa > max(rb, rbk):
        raise ValueError(
            f"The tip chamfer h_K = {height:g} mm reaches below the base circle.")
    alpha_fa = np.arccos(rb / r_fa)
    offset = involute_start_angle + _inv(alpha_fa) - _inv(np.arccos(rbk / r_fa))

    def angle(radius):
        return offset + _inv(np.arccos(rbk / radius))

    tip_angle = float(angle(tip_radius))
    tip_thickness = 2 * tip_radius * (mid_angle - tip_angle)
    if not tip_thickness > 0:
        raise ValueError(
            f"The tip chamfer makes the tooth pointed (h_K = {height:g} mm, alpha_KP0 = "
            f"{angle_deg:g} deg): reduce the chamfer height or the chamfering angle.")

    centre = None
    end_radius, edge_angle = float(tip_radius), tip_angle
    if edge_radius > 0:
        def round_centre(radius):
            phi = angle(radius)
            a = np.arccos(rbk / radius)
            # Unit normal into the tooth: -sin(a) e_r + cos(a) e_phi.
            return (radius * np.array([np.cos(phi), np.sin(phi)])
                    + edge_radius * (-np.sin(a) * np.array([np.cos(phi), np.sin(phi)])
                                     + np.cos(a) * np.array([-np.sin(phi), np.cos(phi)])))

        def gap(radius):
            return float(np.hypot(*round_centre(radius)) - (tip_radius - edge_radius))

        if gap(r_fa) >= 0:
            raise ValueError(
                f"The tip round (e = {edge_radius:g} mm) is larger than the tip chamfer "
                f"(h_K = {height:g} mm): make the chamfer higher or the tip round smaller.")
        end_radius = float(brentq(gap, r_fa, tip_radius, xtol=1e-14 * tip_radius))
        c = round_centre(end_radius)
        centre = (float(c[0]), float(c[1]))
        edge_angle = float(np.arctan2(c[1], c[0]))
        if edge_angle > mid_angle:
            raise ValueError(
                f"The tip round (e = {edge_radius:g} mm) does not fit on the chamfered tooth tip: "
                f"make it smaller or the chamfer lower.")

    # Height of the tool point that generates d_Fa above the generating pitch line,
    # measured from the tool datum line (ISO 21771-1, Formula 241).
    tool_form_height = float((r_fa * np.sin(alpha_fa) - r * np.sin(pressure_angle))
                             * np.sin(pressure_angle) - generating_shift)
    return TipChamfer(height=float(height), angle_t=alpha_kt, base_radius=float(rbk),
                      form_radius=float(r_fa), offset=float(offset), end_radius=end_radius,
                      round_centre=centre, edge_angle=edge_angle,
                      tip_thickness=float(tip_thickness), tool_form_height=tool_form_height)
