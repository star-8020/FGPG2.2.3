"""Do the teeth of a bevel pair fit into each other?  Warnings for the report; no shape changes.

Two checks are closed formulas (:func:`.bevel_blank.tip_clearances`,
:func:`.bevel_blank.thickness_excess`).  The third looks at the generated teeth: a tip can
clear the mate's root cone and its corner still cut into the mate's root fillet, when the
tip reaches deeper than the straight part of the crown gear's tooth that cut the space.
A cylindrical pair has the same check in :func:`.gear_math.drawn_flank_contact`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple, Union

import numpy as np

from . import bevel, spiral_bevel
from .bevel import polar_azimuth
from .bevel_blank import GEARS, BevelGearPair, SpiralBevelPair, blank, thickness_excess, tip_clearances

Pair = Union[BevelGearPair, SpiralBevelPair]

# Depths (mm) up to this are not reported: the default shape tolerance of the drawn curves.
FILLET_TOLERANCE = 1e-4
_CURVE_POINTS = 400
_ROLLS = 1201
_LAND_POINTS = 5


class _Tooth:
    """Tooth 0 of a gear on the sphere ``radius``: both sides as (polar angle, azimuth) curves
    from the root to the tip."""

    def __init__(self, pair: Pair, gear: int, radius: float):
        self.radius = radius
        if isinstance(pair, SpiralBevelPair):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            section = model.section(radius)
            curves = [np.vstack([section.fillet_points(s, np.linspace(*s.fillet, _CURVE_POINTS)),
                                 section.flank_points(s, np.linspace(*s.flank, _CURVE_POINTS))])
                      for s in (section.lower, section.upper)]
            self.delta, self.teeth = model.delta, model.teeth
            self.start = spiral_bevel.gear_to_mesh(model, 0.0)
            turned = spiral_bevel.gear_to_mesh(model, 1e-3)
        else:
            b = blank(pair, gear)
            section = bevel.tooth_section(pair, gear, b.tip_polar(radius))
            right = np.vstack([section.fillet_points(np.linspace(*section.fillet_rolls, _CURVE_POINTS)),
                               section.flank_points(np.linspace(*section.flank_rolls, _CURVE_POINTS))])
            curves = [right, right * np.array([1.0, -1.0, 1.0])]
            self.delta, self.teeth = b.pitch_angle, b.teeth
            self.start = bevel.gear_to_mesh(pair, gear, 0.0)
            turned = bevel.gear_to_mesh(pair, gear, 1e-3)
        self.sides = [np.stack(polar_azimuth(c), -1) for c in curves]
        # The gear turns about its own axis in proportion to the crown gear's roll.
        turn = self.start.T @ turned
        self.rate = math.atan2(turn[1, 0], turn[0, 0]) / 1e-3

    def azimuth(self, side: int, polar) -> np.ndarray:
        return np.interp(polar, self.sides[side][:, 0], self.sides[side][:, 1])


def _path(tooth: _Tooth, mate: _Tooth, polar: float, azimuth: float, rolls: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Where a point of ``tooth`` is on the mate at the crown gear's ``rolls``: polar angle, and
    azimuth from the middle of the nearest tooth of the mate at its pitch cone."""

    phi = azimuth + tooth.rate * rolls
    own = np.stack([math.sin(polar) * np.cos(phi), math.sin(polar) * np.sin(phi), np.full_like(phi, math.cos(polar))], -1)
    theta, at = polar_azimuth(own @ (mate.start.T @ tooth.start).T)
    at = at - mate.rate * rolls
    middle = 0.5 * (mate.azimuth(0, mate.delta) + mate.azimuth(1, mate.delta))
    pitch = 2 * math.pi / mate.teeth
    return theta, middle + (at - middle + pitch / 2) % pitch - pitch / 2


def _rolls_near(tooth: _Tooth, mate: _Tooth, polar: float, azimuth: float) -> np.ndarray:
    """Rolls of about one tooth pitch either side of where the point is deepest in the mate."""

    pitch = 2 * math.pi / tooth.teeth / abs(tooth.rate)
    turn = math.pi / abs(tooth.rate)
    coarse = np.linspace(-turn, turn, 40 * tooth.teeth + 1)
    middle = coarse[np.argmin(_path(tooth, mate, polar, azimuth, coarse)[0])]
    return np.linspace(middle - pitch, middle + pitch, _ROLLS)


def _nearest_side(mate: _Tooth, theta: float, phi: float) -> int:
    return int(abs(phi - mate.azimuth(1, theta)) < abs(phi - mate.azimuth(0, theta)))


def _flank_gap(tooth: _Tooth, mate: _Tooth, side: int) -> Tuple[int, float]:
    """The mate's side that ``side`` works with, and how far (rad, towards the mate's tooth) the
    point moves until the flanks touch; both at the pitch point.  0 for a pair without backlash."""

    azimuth = float(tooth.azimuth(side, tooth.delta))
    rolls = _rolls_near(tooth, mate, tooth.delta, azimuth)
    theta, phi = _path(tooth, mate, tooth.delta, azimuth, rolls)
    k = int(np.argmin(theta))
    other = _nearest_side(mate, theta[k], phi[k])
    return other, float(mate.azimuth(other, theta[k]) - phi[k])


def _depth(tooth: _Tooth, mate: _Tooth, side: int, other: int, turn: float) -> float:
    """Largest depth (mm) of the tip in the mate's root fillets over a mesh, with the flanks of
    ``side`` in contact (the mate turned by ``turn``).  Looks at the tip corner of ``side`` and at
    the top land from there to its middle: the corner goes deepest, except where the mate's two
    root fillets meet above its root cone."""

    polar, corner = (float(v) for v in tooth.sides[side][-1])
    middle = 0.5 * (corner + float(tooth.sides[1 - side][-1, 1]))
    pitch = 2 * math.pi / mate.teeth
    fillets = [mate.sides[k][:_CURVE_POINTS] + [0.0, shift] for k in (0, 1) for shift in (-pitch, 0.0, pitch)]
    starts = fillets[1][0, 0], fillets[4][0, 0]
    ends = mate.sides[0][_CURVE_POINTS, 0], mate.sides[1][_CURVE_POINTS, 0]
    worst = 0.0
    for azimuth in np.linspace(corner, middle, _LAND_POINTS):
        theta, phi = _path(tooth, mate, polar, float(azimuth), _rolls_near(tooth, mate, polar, float(azimuth)))
        phi = phi + turn
        near = np.abs(phi - mate.azimuth(1, theta)) < np.abs(phi - mate.azimuth(0, theta))
        inside = (phi > mate.azimuth(0, theta)) & (phi < mate.azimuth(1, theta)) | (theta < np.where(near, *starts[::-1]))
        inside &= theta < np.where(near, *ends[::-1])
        for t, f in zip(theta[inside], phi[inside], strict=True):
            worst = max(worst, min(_distance(fillet, t, f) for fillet in fillets) * tooth.radius)
    return worst


def _distance(curve: np.ndarray, theta: float, phi: float) -> float:
    """Distance (rad) of a point on the unit sphere from a (polar angle, azimuth) curve near it."""

    points = (curve - [theta, phi]) * [1.0, math.sin(theta)]
    a, d = points[:-1], np.diff(points, axis=0)
    u = np.clip(-(a * d).sum(1) / np.maximum((d * d).sum(1), 1e-300), 0.0, 1.0)
    return float(np.sqrt(((a + u[:, None] * d) ** 2).sum(1).min()))


def tip_fillet_depths(pair: Pair) -> Dict[int, float]:
    """How deep (mm) each gear's tips cut into the mate's root fillets, at most, over a mesh
    at the toe, the mean point and the heel; 0 where it clears."""

    if isinstance(pair, SpiralBevelPair):
        outer, mean = pair.outer_cone_distance, pair.mean_cone_distance
    else:
        b = blank(pair, 1)
        outer, mean = b.outer_cone_distance, b.outer_cone_distance - 0.5 * pair.face_width
    teeth = [{gear: _Tooth(pair, gear, radius) for gear in GEARS} for radius in (mean, outer - pair.face_width, outer)]
    out = {}
    for gear in GEARS:
        mate = 3 - gear
        # The turn that brings the flanks into contact is that of the whole gear.
        contact = [_flank_gap(teeth[0][gear], teeth[0][mate], side) for side in (0, 1)]
        out[gear] = max(_depth(at[gear], at[mate], side, *contact[side]) for at in teeth for side in (0, 1))
    return out


def mesh_warnings(pair: Pair) -> List[str]:
    """Warnings for a pair whose teeth cannot mesh as drawn; the output is made all the same."""

    spiral = isinstance(pair, SpiralBevelPair)
    module = pair.mean_normal_module if spiral else pair.module
    limit = 1e-9 * module
    where = "at the mean point" if spiral else "at the heel"
    out = []
    clearances = tip_clearances(pair)
    if min(clearances) <= limit:
        along = where if pair.tip_cone == "apex" and not (spiral and pair.depth == "uniform") else \
            "along the whole face"
        values = ", ".join(f"gear {gear} tip {0.0 if abs(c) <= limit else c:.4f} mm"
                           for gear, c in zip(GEARS, clearances, strict=True))
        what = "Tip interference: the tips cut into" if min(clearances) < -limit else "No tip clearance: the tips touch"
        out.append(f"{what} the mate's root cone (clearance {along}: {values}). Reduce the addendum or x1 + x2, "
                   f"or increase the dedendum.")
    else:
        depths = {gear: depth for gear, depth in tip_fillet_depths(pair).items() if depth > FILLET_TOLERANCE}
        if depths:
            values = ", ".join(f"gear {gear} by up to {depth:.4f} mm" for gear, depth in depths.items())
            out.append(f"Tip interference: the tips clear the mate's root cone but cut into its root fillets "
                       f"({values}). Reduce the addendum or the edge radius, or increase the dedendum.")
    excess = thickness_excess(pair)
    if excess > limit:
        names = "s_mn1 + s_mn2 - pi m_mn" if spiral else "s_e1 + s_e2 - pi m"
        out.append(f"Flank interference: the tooth thicknesses add up to more than the pitch ({names} = "
                   f"{excess:.4f} mm {where}), so the flanks cut into each other. A bevel pair has no centre "
                   f"distance to take up the profile shifts: x2 = -x1 gives a pair without backlash.")
    return out
