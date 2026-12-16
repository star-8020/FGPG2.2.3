# -*- coding: utf-8 -*-
"""Tooth root form and stress correction factors from a drawn profile.

An estimate after ISO 6336-3:2019, method B, taken from the outline itself
instead of the generating rack, so that any fillet shape can be compared:

* critical section where the fillet tangent makes 30 deg with the tooth
  centre line (``s_Fn``, ``rho_F`` there);
* load at the outer point of single tooth contact, applied along the line of
  action;
* ``Y_F = 6 (h_Fe/m) cos(alpha_Fen) / ((s_Fn/m)^2 cos(alpha_n))`` and
  ``Y_S = (1.2 + 0.13 L) q_s^(1/(1.21 + 2.3/L))`` with ``L = s_Fn/h_Fe`` and
  ``q_s = s_Fn/(2 rho_F)``.

The value is used to compare fillets of the same tooth (lower ``Y_F*Y_S`` =
lower root stress); it is not a substitute for a full rating.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np


@dataclass
class RootStrength:
    """Result of :func:`root_form_factors` (lengths in mm)."""

    form_factor: float
    stress_correction: float
    critical_thickness: float
    critical_radius: float
    bending_arm: float

    @property
    def product(self) -> float:
        """``Y_F * Y_S``."""
        return self.form_factor * self.stress_correction


def _rotate(p: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1]])


def root_form_factors(
    flank: Sequence[Tuple[float, float]],
    module: float,
    teeth: int,
    pressure_angle_rad: float,
    flank_base_angle: float,
    load_roll_length: float,
) -> Optional[RootStrength]:
    """Estimate ``Y_F`` and ``Y_S`` of an external tooth.

    Args:
        flank: Points of flank 1 (the flank on the +y side of the tooth space
            centred on +x), ordered from the root to the tip, densely sampled.
        module, teeth, pressure_angle_rad: Gear data.
        flank_base_angle: Polar angle of flank 1 on the base circle.
        load_roll_length: Roll length ``rb * tan(alpha)`` of the load point (outer
            point of single tooth contact).

    Returns:
        ``None`` if the 30 deg tangent point is not found on the given points.
    """

    pts = np.asarray(flank, dtype=float)
    if teeth <= 0 or len(pts) < 5:
        return None
    rot = -np.pi / teeth  # tooth centre line on +x, flank 1 below it
    p = _rotate(pts, rot)
    d = np.gradient(p, axis=0)
    ang = np.degrees(np.arctan2(np.abs(d[:, 1]), np.abs(d[:, 0])))
    crossings = np.where(np.diff(np.sign(ang - 30.0)) != 0)[0]
    if not len(crossings):
        return None
    k = int(crossings[0])
    w = (30.0 - ang[k]) / (ang[k + 1] - ang[k])
    f = p[k] + w * (p[k + 1] - p[k])
    a, b, c = p[max(k - 2, 0)], p[k], p[min(k + 3, len(p) - 1)]
    area = abs((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]) / 2
    if area <= 1e-15:
        return None
    rho_f = np.linalg.norm(b - c) * np.linalg.norm(a - c) * np.linalg.norm(a - b) / (4 * area)
    s_fn = 2 * abs(f[1])

    rb = module * teeth * np.cos(pressure_angle_rad) / 2
    u = load_roll_length / rb
    r_load = rb * np.hypot(1.0, u)
    a_load = flank_base_angle + u - np.arctan(u)
    load = _rotate(np.array([[r_load * np.cos(a_load), r_load * np.sin(a_load)]]), rot)[0]
    tangent = _rotate(np.array([[rb * np.cos(flank_base_angle + u), rb * np.sin(flank_base_angle + u)]]), rot)[0]
    direction = (tangent - load) / np.linalg.norm(tangent - load)
    if abs(direction[1]) < 1e-12:
        return None
    x_axis = load[0] - load[1] / direction[1] * direction[0]
    h_fe = x_axis - f[0]
    if h_fe <= 0 or s_fn <= 0:
        return None
    alpha_fen = np.arctan2(abs(direction[0]), abs(direction[1]))
    y_f = 6 * (h_fe / module) * np.cos(alpha_fen) / ((s_fn / module) ** 2 * np.cos(pressure_angle_rad))
    lever = s_fn / h_fe
    q_s = s_fn / (2 * rho_f)
    y_s = (1.2 + 0.13 * lever) * q_s ** (1 / (1.21 + 2.3 / lever))
    return RootStrength(float(y_f), float(y_s), float(s_fn), float(rho_f), float(h_fe))


def load_roll_length(module: float, pressure_angle_rad: float, sap_roll_length: float) -> float:
    """Roll length of the outer point of single tooth contact: SAP + one base pitch."""
    return sap_roll_length + np.pi * module * np.cos(pressure_angle_rad)
