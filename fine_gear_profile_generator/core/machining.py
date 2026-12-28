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
(a 4th or 5th axis).  Helical gears, ring gears, other machine set-ups, an
entry from the face and the tool holder are checked in :mod:`.machining3d`.
Conventions are those of :mod:`.geometry_generator`: the tooth space is
centred on the +x axis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .models import Arc, InfoNote, Spline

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

        # Only what the tool cannot reach, tilted or not, is a problem.
        kind = InfoNote if self.tilted_reach_diameter <= self.root_diameter + 1e-6 else str
        out = [kind(f"end mill access (transverse section, tool axis in it): ball r_T = "
               f"{self.tool_radius:.4f} mm, neck d_N = {self.neck_diameter:.4f} mm reaches "
               f"{reach(self.radial_reach_diameter)} with a radial axis and "
               f"{reach(self.tilted_reach_diameter)} with the axis tilted up to "
               f"{np.rad2deg(TILT_LIMIT):.0f} deg"),
               InfoNote(f"largest neck for the whole flank: {self.radial_neck_max:.4f} mm radial, "
                        f"{self.tilted_neck_max:.4f} mm tilted")]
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


def _space_side(elements, tool_radius: float, step: float, tip_radius: float):
    """The +y side of the drawn space from the root up, with ball centres.

    Returns ``(boundary, side, centres, normals, valid, smooth)`` or ``None``:
    the outline points, the side points (inside the tip circle), the ball
    centres ``tool_radius`` off them along the normal into the space, those
    normals, which centres clear the rest of the outline, and which points
    are away from a corner.
    """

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
    return boundary, side, centres, normal, valid, smooth


def tool_access(elements, tool_radius: float, neck_diameter: float, root_radius: float,
                tip_radius: float) -> Optional[ToolAccess]:
    """Access of a ball end mill to the space between the drawn teeth (see the module).

    ``elements`` is the drawn outline of one tooth space (both flanks, the
    space on +x); ``root_radius`` and ``tip_radius`` bound the flank checked.
    """

    if tool_radius <= 0:
        return None
    found = _space_side(elements, tool_radius, max(tool_radius / 40.0, 1e-4), tip_radius)
    if found is None:
        return None
    boundary, side, centres, _, valid, smooth = found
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


@dataclass
class ToolPath:
    """Passes of a ball end mill across the tooth space (issue #41, stage 3).

    Each pass runs along the face width with the ball centre fixed in the
    transverse section; the passes step along the profile so that the
    material left between two neighbouring passes (the scallop, measured
    along the outline's normal) stays within ``scallop_limit``.

    Attributes:
        tool_radius: Ball radius ``r_T`` (mm).
        scallop_limit: Largest scallop height allowed (mm).
        contacts: Contact points on the outline, one row per pass, from the
            top of the -y flank through the root to the top of the +y flank
            (mm, the space centred on the +x axis).
        centres: Ball centres of the passes (mm).
        normals: Unit normals into the space at the contacts.
        scallops: Scallop height between each pass and the next (mm; one
            fewer than the passes).
    """

    tool_radius: float
    scallop_limit: float
    contacts: np.ndarray
    centres: np.ndarray
    normals: np.ndarray
    scallops: np.ndarray

    @property
    def passes(self) -> int:
        return len(self.contacts)

    def step_overs(self) -> np.ndarray:
        """Distance along the outline between neighbouring contacts (mm)."""
        return np.hypot(*np.diff(self.contacts, axis=0).T)

    def lines(self) -> List[str]:
        steps = self.step_overs()
        largest = float(self.scallops.max()) if len(self.scallops) else 0.0
        out = [InfoNote(f"end mill path: {self.passes} passes along the face width for a scallop of at "
                        f"most {self.scallop_limit:.4f} mm (largest {largest:.4f} mm)")]
        if len(steps):
            out.append(InfoNote(f"step-over between passes {steps.min():.4f} to {steps.max():.4f} mm "
                                "along the profile"))
        return out

    def rows(self) -> List[List[float]]:
        """Rows for the CSV file: pass, contact x/y/d, centre x/y, normal x/y, scallop to next."""
        out = []
        for i, (p, c, n) in enumerate(zip(self.contacts, self.centres, self.normals, strict=True)):
            h = float(self.scallops[i]) if i < len(self.scallops) else 0.0
            out.append([i + 1, p[0], p[1], 2 * float(np.hypot(*p)), c[0], c[1], n[0], n[1], h])
        return out


def _scallop(boundary: np.ndarray, c1: np.ndarray, c2: np.ndarray, r: float) -> float:
    """Height of the material left between two balls of radius ``r`` (mm).

    The cusp is where the two ball circles cross on the side of the outline;
    its height is its distance to the outline.
    """
    half = 0.5 * float(np.hypot(*(c2 - c1)))
    if half >= r:
        return np.inf
    mid = 0.5 * (c1 + c2)
    across = np.array([-(c2 - c1)[1], (c2 - c1)[0]]) / (2 * half) if half > 0 else np.zeros(2)
    off = np.sqrt(r * r - half * half)
    heights = []
    for cusp in (mid + off * across, mid - off * across):
        heights.append(_distance_to_polyline(boundary, cusp))
    return float(min(heights))


def _distance_to_polyline(points: np.ndarray, q: np.ndarray) -> float:
    a, b = points[:-1], points[1:]
    ab = b - a
    t = np.clip(np.sum((q - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-30), 0, 1)
    nearest = a + t[:, None] * ab
    return float(np.hypot(*(nearest - q).T).min())


def tool_path(elements, tool_radius: float, scallop: float, tip_radius: float) -> Optional[ToolPath]:
    """Passes of a ball end mill over one tooth space for a scallop height (see :class:`ToolPath`).

    The passes are placed from the space axis at the root up to the highest
    point the ball reaches below the tip circle, on the +y flank, and
    mirrored to the -y flank.  Each next pass is the farthest one whose
    scallop with the last stays within ``scallop``.
    """

    if tool_radius <= 0 or scallop <= 0:
        return None
    rough = float(np.sqrt(8.0 * tool_radius * scallop))
    step = max(min(tool_radius / 40.0, rough / 20.0), 1e-5)
    found = _space_side(elements, tool_radius, step, tip_radius)
    if found is None:
        return None
    _, side, centres, normals, valid, _ = found
    if not valid.any():
        return None
    # The side as cut: the points the ball can touch, from the root up.
    side, centres, normals = side[valid], centres[valid], normals[valid]
    # The whole space outline the cusps are measured to (both sides, in order).
    mirror = np.array([1.0, -1.0])
    outline = np.vstack([side[::-1] * mirror, side])
    chosen = [0]
    i = 0
    while i < len(side) - 1:
        j = i + 1
        while j + 1 < len(side) and _scallop(outline, centres[i], centres[j + 1], tool_radius) <= scallop:
            j += 1
        chosen.append(j)
        i = j
    chosen = np.array(chosen)
    c_side, p_side, n_side = centres[chosen], side[chosen], normals[chosen]
    # Both flanks: the -y flank from its top down, then the +y flank up.
    # A first pass on the space axis serves both flanks.
    on_axis = abs(p_side[0, 1]) < 1e-9
    contacts = np.vstack([p_side[::-1][:len(p_side) - on_axis] * mirror, p_side])
    centres_all = np.vstack([c_side[::-1][:len(c_side) - on_axis] * mirror, c_side])
    normals_all = np.vstack([n_side[::-1][:len(n_side) - on_axis] * mirror, n_side])
    heights = np.array([_scallop(outline, centres_all[k], centres_all[k + 1], tool_radius)
                        for k in range(len(centres_all) - 1)])
    return ToolPath(tool_radius=float(tool_radius), scallop_limit=float(scallop),
                    contacts=contacts, centres=centres_all, normals=normals_all, scallops=heights)
