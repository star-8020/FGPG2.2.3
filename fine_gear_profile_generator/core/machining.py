"""Machining-centre mode (issue #41): access of a ball end mill to the tooth space.

On a machining centre the tooth space is cut by a ball end mill of radius
``r_T`` on a neck (shank) of diameter ``d_N``.  Each point of the space
outline is cut by the ball with its centre ``r_T`` off the outline, along the
normal into the space; the neck runs from the ball centre along the tool
axis.  The space can be cut where the neck clears every point of the outline
(both flanks and the tips of the teeth beside the space).

Stage 2 checks this in the transverse section of a spur gear, with the tool
axis in that plane: along the radius through the ball centre (a 3-axis
machine with an indexing head), and tilted up to ``TILT_LIMIT`` either way
(a 4th or 5th axis).  The tool holder and the neck length are not checked.
Conventions are those of :mod:`.geometry_generator`: the tooth space is
centred on the +x axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .models import Arc, Spline

# Largest tilt of the tool axis from the radius, either way, in the transverse plane.
TILT_LIMIT = np.deg2rad(60.0)
_TILTS = np.linspace(-TILT_LIMIT, TILT_LIMIT, 61)


@dataclass
class ToolAccess:
    """Access of a ball end mill to the tooth space (issue #41, stage 2).

    Attributes:
        tool_radius: Ball radius ``r_T`` (mm).
        neck_diameter: Neck diameter ``d_N`` checked (mm).
        radial_neck_max: Largest neck diameter that reaches the whole flank
            with the tool axis along the radius (mm).
        tilted_neck_max: The same with the axis tilted as needed, up to
            ``TILT_LIMIT`` (mm).
        radial_reach_diameter: Lowest diameter of the flank (from the root
            upwards, as one band) that the neck ``d_N`` reaches with a radial
            axis; the root diameter when it reaches the whole flank.
        tilted_reach_diameter: The same with the axis tilted.
        gouge: ``True`` when the ball is larger than a concave part of the
            outline (it would cut into the tooth there).
    """

    tool_radius: float
    neck_diameter: float
    radial_neck_max: float
    tilted_neck_max: float
    radial_reach_diameter: float
    tilted_reach_diameter: float
    root_diameter: float
    gouge: bool = False

    def lines(self) -> List[str]:
        def reach(d):
            if d <= self.root_diameter + 1e-6:
                return "the whole flank"
            return f"the flank from d = {d:.4f} mm up only"

        out = [f"end mill access (transverse section, tool axis in it): ball r_T = "
               f"{self.tool_radius:.4f} mm, neck d_N = {self.neck_diameter:.4f} mm reaches "
               f"{reach(self.radial_reach_diameter)} with a radial axis and "
               f"{reach(self.tilted_reach_diameter)} with the axis tilted up to "
               f"{np.rad2deg(TILT_LIMIT):.0f} deg",
               f"largest neck for the whole flank: {self.radial_neck_max:.4f} mm radial, "
               f"{self.tilted_neck_max:.4f} mm tilted"]
        if self.gouge:
            out.append("the ball is larger than a concave part of the space outline and would "
                       "cut into the tooth there")
        return out


def outline_points(elements, step: float) -> List[np.ndarray]:
    """Points of each element of a drawn outline, about ``step`` apart."""

    parts = []
    for element in elements:
        if element is None:
            continue
        if isinstance(element, Arc):
            span = element.end_angle - element.start_angle
            n = max(int(np.ceil(abs(span) * element.radius / step)) + 1, 2)
            t = np.linspace(element.start_angle, element.end_angle, n)
            c = np.asarray(element.center, dtype=float)
            parts.append(c + element.radius * np.column_stack([np.cos(t), np.sin(t)]))
        elif isinstance(element, Spline):
            p = np.asarray(element.vertices, dtype=float)
            if len(p) < 2:
                continue
            seg = np.hypot(*np.diff(p, axis=0).T)
            s = np.concatenate([[0.0], np.cumsum(seg)])
            n = max(int(np.ceil(s[-1] / step)) + 1, 2)
            at = np.linspace(0.0, s[-1], n)
            parts.append(np.column_stack([np.interp(at, s, p[:, 0]), np.interp(at, s, p[:, 1])]))
    return parts


def _chain(parts: List[np.ndarray]) -> np.ndarray:
    """Join outline parts end to start, turning a part round where it runs the other way."""
    if not parts:
        return np.empty((0, 2))
    rest = list(parts)
    chain = [rest.pop(0)]
    if rest:  # orient the first part towards its nearest neighbour
        ends = np.array([[p[0], p[-1]] for p in rest]).reshape(-1, 2)
        if np.min(np.hypot(*(ends - chain[0][0]).T)) < np.min(np.hypot(*(ends - chain[0][-1]).T)):
            chain[0] = chain[0][::-1]
    while rest:
        end = chain[-1][-1]
        gaps = [min(np.hypot(*(p[0] - end)), np.hypot(*(p[-1] - end))) for p in rest]
        part = rest.pop(int(np.argmin(gaps)))
        if np.hypot(*(part[-1] - end)) < np.hypot(*(part[0] - end)):
            part = part[::-1]
        chain.append(part)
    return np.vstack(chain)


def tool_access(elements, tool_radius: float, neck_diameter: float, root_radius: float,
                tip_radius: float) -> Optional[ToolAccess]:
    """Access of a ball end mill to the space between the drawn teeth (see the module).

    ``elements`` is the drawn outline of one tooth space (both flanks, the
    space on +x); ``root_radius`` and ``tip_radius`` bound the flank checked.
    """

    if tool_radius <= 0:
        return None
    step = max(tool_radius / 40.0, 1e-4)
    parts = outline_points(elements, step)
    if not parts:
        return None
    boundary = np.vstack(parts)
    # The +y side of the space as one chain from the root upwards, inside the tip circle.
    side = _chain([p for p in parts if np.mean(p[:, 1]) > 0])
    if np.hypot(*side[0]) > np.hypot(*side[-1]):
        side = side[::-1]
    side = side[(side[:, 1] >= -1e-12) & (np.hypot(side[:, 0], side[:, 1]) < tip_radius * (1 - 1e-9))]
    keep = np.concatenate([[True], np.hypot(*np.diff(side, axis=0).T) > 1e-12])
    side = side[keep]
    if len(side) < 3:
        return None
    # Normals into the space (towards the +x axis), from neighbouring points.
    tangent = np.gradient(side, axis=0)
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    phi = np.arctan2(side[:, 1], side[:, 0])
    e_phi = np.column_stack([-np.sin(phi), np.cos(phi)])
    normal *= np.where(np.sum(normal * e_phi, axis=1) > 0, -1.0, 1.0)[:, None]
    centres = side + tool_radius * normal
    # The ball must not reach into the outline elsewhere (a too tight concave part).
    gap = np.full(len(centres), np.inf)
    for chunk in np.array_split(np.arange(len(centres)), max(1, len(centres) // 200)):
        d = np.hypot(*(centres[chunk][:, None, :] - boundary[None, :, :]).transpose(2, 0, 1))
        gap[chunk] = d.min(axis=1)
    # Points at a corner of the outline have no single normal: leave them out.
    seg = np.diff(side, axis=0)
    turn = np.abs(np.diff(np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))))
    smooth = np.ones(len(side), dtype=bool)
    for k in np.nonzero(turn > np.deg2rad(5.0))[0]:
        smooth[max(k - 1, 0):k + 4] = False
    # A ball centred off a point it cannot touch without cutting the outline
    # elsewhere does not cut that point; such points are left to the others.
    valid = gap >= tool_radius * (1 - 1e-2)
    gouge = bool(np.any(~valid & smooth))
    side, centres = side[valid], centres[valid]
    if not len(side):  # the ball fits nowhere
        return ToolAccess(tool_radius=float(tool_radius), neck_diameter=float(neck_diameter),
                          radial_neck_max=0.0, tilted_neck_max=0.0,
                          radial_reach_diameter=2 * float(tip_radius),
                          tilted_reach_diameter=2 * float(tip_radius),
                          root_diameter=2 * float(root_radius), gouge=True)

    radial = np.arctan2(centres[:, 1], centres[:, 0])
    best_radial = np.empty(len(centres))
    best_tilted = np.empty(len(centres))
    for i, c in enumerate(centres):
        rel = boundary - c
        angles = radial[i] + np.concatenate([[0.0], _TILTS])
        d = np.column_stack([np.cos(angles), np.sin(angles)])  # (k, 2)
        along = rel @ d.T  # (n, k)
        across = np.abs(rel[:, 0, None] * d[None, :, 1] - rel[:, 1, None] * d[None, :, 0])
        # Points beside the neck (beyond the ball centre); points within the ball are its own.
        width = np.where(along > 0, across, np.inf).min(axis=0)
        best_radial[i] = 2 * width[0]
        best_tilted[i] = 2 * width[1:].max()
    radii = np.hypot(side[:, 0], side[:, 1])

    def reach(limit):
        ok = limit >= neck_diameter
        if ok.all():
            return 2 * float(radii.min())
        # The band from the tip downwards that the neck reaches without a gap.
        bad = np.nonzero(~ok)[0]
        return 2 * float(radii[bad].max())

    return ToolAccess(tool_radius=float(tool_radius), neck_diameter=float(neck_diameter),
                      radial_neck_max=float(best_radial.min()),
                      tilted_neck_max=float(best_tilted.min()),
                      radial_reach_diameter=reach(best_radial),
                      tilted_reach_diameter=reach(best_tilted),
                      root_diameter=2 * float(root_radius), gouge=gouge)
