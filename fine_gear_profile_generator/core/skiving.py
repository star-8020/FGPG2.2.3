"""Power skiving cutter that cuts a drawn gear (external or ring, spur or helical).

In power skiving the axes of the cutter (``z_0`` teeth) and of the gear cross at the shaft angle
``Sigma`` while both turn in the ratio of their tooth numbers; the speed along the teeth that
this leaves is the cutting speed.  The feed along the gear axis adds a turn that carries the
cutter along the gear's helix, so it moves every tooth flank in itself and drops out of the
meshing condition.

**Cutting edge.**  A point of the edge cuts the gear's surface where the relative velocity of
the turning cutter lies in that surface, ``n . v = 0`` with ``n`` the surface normal (the
condition of a conjugate curve, Guo et al., Machines 11(1), 2023, 87,
doi:10.3390/machines11010087).  The edge is the curve of the cutter's rake face on which this
holds for the whole drawn tooth space: the line where the rake face cuts the surface conjugate to
the gear (Olivoni, Vertechy and Parenti-Castelli, Mechanism and Machine Theory 175, 2022, 104955,
doi:10.1016/j.mechmachtheory.2022.104955).  Here each point of the gear's section, root fillet and
profile modifications included, is solved for its point of the edge:

* the gear's surface point at the height ``zeta`` and turned by ``theta`` in all is in contact
  when ``A cos(theta) + B sin(theta) = K`` (linear in ``zeta``), which gives ``theta(zeta)``;
* ``zeta`` follows from the point lying in the rake face.

So the cutter is made for the gear as drawn, whatever root fillet method drew it.  At a corner of
the gear's outline that points into the space the edge runs along the path of that corner; at a
hollow corner the two parts of the edge are cut where they cross.

**Cutter.**  FGPG's choices, where several are in use:

* ``Sigma = |beta_0 + beta|`` for an external gear and ``|beta_0 - beta|`` for a ring, angles with
  the sign of their hand (the review above gives the same).  ``Sigma`` is the input; the cutter's
  helix angle follows as ``beta_0 = Sigma - |beta|`` (external) or ``|beta| - Sigma`` (ring) in the
  hand of the gear, a negative value being the other hand.
* The centre distance puts the cutter's reference cylinder (``d_0 = m_n z_0 / cos(beta_0)``) on the
  gear's, moved by the cutter's profile shift ``x_0 m_n``.
* Each tooth has its own plane rake face (step grinding): square to the tooth line on the
  reference cylinder, then tilted by the top rake angle so that it falls back towards the
  cutter's axis.  The point of the rake face on the reference cylinder in the middle of the
  tooth passes through the common perpendicular of the axes (no cutter offset).
* The clearance comes from a conical cutter: ``relief`` is the angle between the generatrix of the
  tip cone and the axis.  After regrinding by ``d`` along the axis the cutter is set closer by
  ``d tan(relief)`` (a ring: further out), and the edge there is solved again, so a reground
  cutter still cuts the same gear.

Frames: the gear as in :mod:`.gear_space` (axis z, the space on +x at z = 0); the cutter's axis
passes through ``(a, 0, 0)`` and is turned about x; in the cutter's own frame its axis is z and
the tooth in question points to -x (external gear) or +x (ring).  The rake faces look to +z.
Lengths in mm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import make_lsq_spline
from scipy.spatial import cKDTree

from . import segmentation, tool_curves
from .gear_space import RUN_ON, GearSpace, gear_space
from .models import GearPairParameters, GearPairResult, Spline, SkivingCutterParameters
from .tool_shapes import ToolDimension, ToolShape

# Points of each part of the edge.
EDGE_POINTS = 241
# The same for the turn of a corner: at least this many, and one for each step (rad).
CORNER_POINTS = 33
CORNER_STEP = 2e-3
# Corners (rad) smaller than this are smooth joins.
LEAST_CORNER = 1e-7
# Material left in the drawn root (mm) above this is reported.
LEAST_LEFT = 1e-4
# Sections of the cutter's teeth from the new to the fully reground cutter.
SECTIONS = 5
# The solid's relief surfaces get more sections where they would leave the edge of a reground cutter by more
# than this (mm), up to this many.
RELIEF_TOLERANCE = 3e-4
MOST_SECTIONS = 17
# Width of the cutter's teeth (x m_n) when none is given.
DEFAULT_WIDTH = 3.0
# Turns (rad) of the edge where two stretches cross below this are smooth joins.
LEAST_TURN = 1e-3
# Turn (rad) of the edge above which a corner can be the one at the tip of the cutter's tooth.
TIP_CORNER = 0.01
# Folds (mm) of the edge below this come from two parts of the outline that do not quite meet on one tangent.
LEAST_FOLD = 1e-3
# Two stretches of the edge that come this near (x m_n) without crossing are one.
LEAST_GAP = 3e-3
# Points nearer than this (mm) are one: a smooth curve through both would swing.
LEAST_STEP = 1e-6
# Rounding (x m_n) of the drawn points of a fillet.
LEAST_ROUNDING = 2e-6
# Turn (rad) of the cutter to either side in which the end of its edge may still cut the gear's tip.
TIP_TURN = 0.3
# Cuts into the gear (mm) above this are reported.
LEAST_INTERFERENCE = 1e-3


@dataclass
class EdgePart:
    """One smooth part of the cutting edge: what it cuts, its points in the cutter's frame and, for each,
    the gear's normal (into the cutter) and the cutter's turn when it cuts."""

    role: str
    points: np.ndarray
    normals: np.ndarray
    turns: np.ndarray


@dataclass
class SkivingCutter:
    """The cutter of one gear (see the module)."""

    space: GearSpace
    given: SkivingCutterParameters
    teeth: int
    shaft_angle: float       # signed turn of the cutter's axis about x
    helix_angle: float       # signed, + right hand
    reference_radius: float
    centre_distance: float
    ratio: float             # gear turn per cutter turn
    width: float
    edges: List[List[EdgePart]] = field(default_factory=list)   # for each of ``depths``
    depths: np.ndarray = field(default_factory=lambda: np.zeros(1))
    clearance: Tuple[float, float] = (0.0, 0.0)   # least and largest working clearance angle (rad)
    rake: Tuple[float, float] = (0.0, 0.0)        # the same of the working rake angle
    interference: float = 0.0
    left_in_root: float = 0.0       # material (mm) left in the drawn root
    left_at_tip: float = 0.0        # the same at the gear's tip, past the end of the edge
    flank_radius: float = 0.0       # where the flank that is cut ends at the root
    merged: int = 0                 # how the edges are divided into parts (see _half_edge)

    # -- geometry of the cutter's frame ------------------------------------------

    @property
    def outward(self) -> np.ndarray:
        """From the cutter's axis to the tooth in question."""
        return np.array([1.0 if self.space.internal else -1.0, 0.0, 0.0])

    @property
    def screw(self) -> float:
        """Turn of the cutter's teeth per mm of its axis."""
        return float(np.tan(self.helix_angle) / self.reference_radius)

    @property
    def tooth_line(self) -> np.ndarray:
        """Unit tangent of the tooth line on the reference cylinder, towards the rake face."""
        across = np.cross([0.0, 0.0, 1.0], self.outward)
        return np.cos(self.helix_angle) * np.array([0.0, 0.0, 1.0]) + np.sin(self.helix_angle) * across

    def rake_frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Origin, the axes ``u`` (across) and ``v`` (outwards) in the rake face, and its normal."""

        g = np.deg2rad(self.given.rake_angle_deg)
        e, t = self.outward, self.tooth_line
        normal = np.cos(g) * t - np.sin(g) * e
        v = np.cos(g) * e + np.sin(g) * t
        return self.reference_radius * e, np.cross(v, normal), v, normal

    def centre_at(self, depth: float) -> float:
        """Centre distance of the cutter reground by ``depth`` along its axis."""

        change = depth * np.tan(np.deg2rad(self.given.relief_angle_deg))
        return self.centre_distance + (change if self.space.internal else -change)

    def in_body(self, points: np.ndarray, depth: float) -> np.ndarray:
        """Points of the edge of the cutter reground by ``depth``, in the new cutter's frame."""

        a = -self.screw * depth
        c, s = np.cos(a), np.sin(a)
        x, y = points[:, 0], points[:, 1]
        return np.column_stack([c * x - s * y, s * x + c * y, points[:, 2] - depth])

    def to_gear(self, points: np.ndarray, turn, centre: float) -> np.ndarray:
        """Cutter points at the cutter turn ``turn`` seen in the gear's section at z = 0, moved there along the helix."""

        c, s = np.cos(turn), np.sin(turn)
        x, y = c * points[..., 0] - s * points[..., 1], s * points[..., 0] + c * points[..., 1]
        z = points[..., 2]
        cs, ss = np.cos(self.shaft_angle), np.sin(self.shaft_angle)
        x, y, z = x + centre, cs * y - ss * z, ss * y + cs * z
        back = -(self.ratio * turn + self.space.screw * z)
        c, s = np.cos(back), np.sin(back)
        return np.stack([c * x - s * y, s * x + c * y], axis=-1)


# --- The gear's section ------------------------------------------------------------

@dataclass
class _Piece:
    role: str
    points: np.ndarray
    normals: np.ndarray


def _smoothed(points: np.ndarray, module: float):
    """A smooth curve through points that carry rounding, and its parameters.

    The direction of the curve decides where the edge cuts, so the rounding must not turn it: the
    quintic spline with the fewest knots that stays within it.
    """

    smooth, s = tool_curves._smooth(points)
    if len(points) < 200:
        return smooth, s

    def fitted(count: int):
        knots = np.concatenate([np.zeros(6), np.linspace(0.0, s[-1], count)[1:-1], np.full(6, s[-1])])
        curve = make_lsq_spline(s, points, knots, 5)
        return curve, float(np.abs(curve(s) - points).max())

    for count in (12, 20, 40, 80):
        curve, error = fitted(count)
        if error <= LEAST_ROUNDING * module:
            return curve, s
    return smooth, s


def _space_pieces(space: GearSpace) -> List[_Piece]:
    """The +y side of the drawn space from its middle to past the tip, with exact normals into the space."""

    reference = segmentation._reference(space.section, space.gear_type)
    inwards = []
    for seg in reference.segments:
        if seg.role not in ("bottom_land", "root_fillet"):
            continue
        if isinstance(seg.curve, Spline):
            points = np.asarray(seg.curve.vertices, dtype=float)
            points = points[np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 1e-10])]
            if len(points) < 4:
                continue
            smooth, s = _smoothed(points, space.normal_module)
            at = np.linspace(0.0, s[-1], EDGE_POINTS)
            points, tangent = np.asarray(smooth(at)), np.asarray(smooth(at, 1))
        else:
            arc = seg.curve
            t = np.linspace(arc.start_angle, arc.end_angle, 2 * EDGE_POINTS - 1)
            points = np.asarray(arc.center) + arc.radius * np.column_stack([np.cos(t), np.sin(t)])
            tangent = np.column_stack([-np.sin(t), np.cos(t)])
        if space.internal:
            # Centred on the ring tooth: turn the space at pi/z onto +x and mirror it to +y.
            a = -np.pi / space.teeth
            rot = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
            points, tangent = points @ rot * np.array([1.0, -1.0]), tangent @ rot * np.array([1.0, -1.0])
        polar = np.arctan2(points[:, 1], points[:, 0])
        keep = (polar >= -1e-12) & (polar <= np.pi / space.teeth)
        if keep.sum() < 2:
            continue
        points, tangent = points[keep], tangent[keep]
        if points[0, 1] > points[-1, 1]:
            points, tangent = points[::-1], tangent[::-1]
        normals = np.column_stack([tangent[:, 1], -tangent[:, 0]])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        inwards.append((seg.role, points, normals))
    pieces = []
    for role, points, normals in sorted(inwards, key=lambda found: found[1][0, 1]):
        # Into the space: towards the axis of a ring, away from the axis on an external root.
        towards = points[0] if not space.internal else -points[0]
        if normals[0] @ towards < 0:
            normals = -normals
        pieces.append(_Piece(role, points, normals))

    past = RUN_ON * space.normal_module
    if space.internal:
        # The ring's tip lies at the small roll lengths; its involute ends on the base circle.
        end = float(np.sqrt(max((space.tip_radius - past) ** 2 - space.base_radius ** 2, 0.0)))
        end = max(end, 1e-3 * space.roll_start)
        end = min(end, space.roll_end)
    else:
        end = float(np.sqrt((space.tip_radius + past) ** 2 - space.base_radius ** 2))
    chamfer = space.tooth.chamfer
    parts = space.flank_parts(space.roll_end if chamfer is not None else end)
    if chamfer is not None:
        end = float(np.sqrt(chamfer.form_radius ** 2 - space.base_radius ** 2))
    if parts:
        for part in parts:
            rolls = np.linspace(part.start, part.end if part is not parts[-1] else end, EDGE_POINTS)
            pieces.append(_Piece("flank", *space.flank(rolls, part)))
    else:
        pieces.append(_Piece("flank", *space.flank(np.linspace(space.roll_start, end, EDGE_POINTS))))
    if chamfer is not None:
        last = space.tip_radius + (-past if space.internal else past)
        pieces.append(_Piece("tip_chamfer", *space.chamfer_points(np.linspace(
            chamfer.form_radius, max(last, chamfer.base_radius * (1 + 1e-9)), EDGE_POINTS))))
    return pieces


def _with_corners(pieces: Sequence[_Piece], internal: bool) -> List[_Piece]:
    """The pieces with a fan of normals at each corner of the gear's material that points into the space."""

    out: List[_Piece] = []
    for k, piece in enumerate(pieces):
        out.append(piece)
        if k + 1 == len(pieces):
            break
        a = np.arctan2(*piece.normals[-1][::-1])
        turn = (np.arctan2(*pieces[k + 1].normals[0][::-1]) - a + np.pi) % (2 * np.pi) - np.pi
        if abs(turn) >= LEAST_CORNER and (turn > 0) != internal:
            count = max(CORNER_POINTS, int(np.ceil(abs(turn) / CORNER_STEP)) + 1)
            angles = a + np.linspace(0.0, turn, count)
            out.append(_Piece("corner", np.linspace(piece.points[-1], pieces[k + 1].points[0], count),
                              np.column_stack([np.cos(angles), np.sin(angles)])))
    return out


# --- The cutting edge -----------------------------------------------------------------

def _solve(cutter: SkivingCutter, points: np.ndarray, normals: np.ndarray, centre: float, branch: int):
    """Edge points for points of the gear's section and their normals: ``(points, normals, turns, found)``.

    ``found`` is false where the cutter meets no point of the space with that normal.
    The condition of contact has two roots at either side of its middle; ``branch`` (+1 or -1) says which.
    """

    w = cutter.space.screw
    c, s = np.cos(cutter.shaft_angle), np.sin(cutter.shaft_angle)
    k = cutter.ratio
    px, py = points.T
    nx, ny = normals.T
    q = ny * px - nx * py
    nz = -w * q
    origin, _, _, face = cutter.rake_frame()

    def at(zeta):
        # Contact: A cos(theta) + B sin(theta) = K.
        a_ = c * centre * ny + s * zeta * nx - s * nz * px
        b_ = c * centre * nx - s * zeta * ny + s * nz * py
        k_ = -(k - c) * q - s * nz * centre
        size = np.hypot(a_, b_)
        ratio = k_ / size
        middle, half = np.arctan2(b_, a_), np.arccos(np.clip(ratio, -1.0, 1.0))
        theta = (middle + branch * half + np.pi) % (2 * np.pi) - np.pi
        turn = (theta - w * zeta) / k
        ct, st = np.cos(theta), np.sin(theta)
        x, y = ct * px - st * py - centre, st * px + ct * py
        n = np.column_stack([ct * nx - st * ny, st * nx + ct * ny, nz])
        placed = np.column_stack([x, c * y + s * zeta, -s * y + c * zeta])
        n = np.column_stack([n[:, 0], c * n[:, 1] + s * n[:, 2], -s * n[:, 1] + c * n[:, 2]])
        cb, sb = np.cos(-turn), np.sin(-turn)

        def back(v):
            return np.column_stack([cb * v[:, 0] - sb * v[:, 1], sb * v[:, 0] + cb * v[:, 1], v[:, 2]])

        placed = back(placed)
        return placed, back(n), turn, (placed - origin) @ face, np.abs(ratio) <= 1

    zeta0 = np.zeros(len(points))
    f0 = at(zeta0)[3]
    zeta1 = zeta0 - f0
    for _ in range(60):
        placed, n, turn, f1, meets = at(zeta1)
        found = meets & (np.abs(f1) < 1e-12 * max(centre, 1.0))
        if np.all(found | ~meets):
            break
        slope = np.where(np.abs(zeta1 - zeta0) > 1e-14, (f1 - f0) / np.where(zeta1 == zeta0, 1.0, zeta1 - zeta0), 1.0)
        slope = np.where(np.abs(slope) < 1e-3, 1.0, slope)
        zeta0, f0, zeta1 = zeta1, f1, zeta1 - f1 / slope
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return placed, n, turn, found


def _branch(cutter: SkivingCutter, pieces: Sequence[_Piece], flip: np.ndarray, centre: float) -> int:
    """The root of the condition of contact that belongs to the cut: for the middle of the flank the one nearer
    the common perpendicular of the axes.  Along the outline it stays the same root."""

    flank = max((p for p in pieces if p.role == "flank"), key=lambda p: np.ptp(np.hypot(*p.points.T)))
    k = len(flank.points) // 2
    at = []
    for branch in (1, -1):
        placed, _, turn, _ = _solve(cutter, flank.points[k:k + 1] * flip, flank.normals[k:k + 1] * flip, centre, branch)
        x, y = placed[0, :2]
        at.append(float(np.cos(turn[0]) * x - np.sin(turn[0]) * y))
    return 1 if at[0] > at[1] else -1


@dataclass
class _Side:
    """The edge of one side, in parts from the middle of the tip to its end, and what it leaves."""

    parts: List[EdgePart]
    flank_radius: float     # radius from which (ring: up to which) the flank is cut
    left: float             # material (mm) left in the drawn root
    left_at_tip: float      # the same at the gear's tip, past the end of the edge


# Columns of the arrays below: edge point, normal, turn, gear point.
_POINT, _NORMAL, _TURN, _CUT = slice(0, 3), slice(3, 6), 6, slice(7, 9)


def _forward(table, flat, label, roles, face) -> np.ndarray:
    """Which steps between the rows go the way of a sound edge (the gear's material on its outer side)."""

    along = np.diff(table[:, _POINT], axis=0)
    normals = table[:, _NORMAL]
    side = np.cross(along, 0.5 * (normals[1:] + normals[:-1])) @ face
    want = np.sign(sum(side[i] for i in range(len(side)) if roles[label[i]] == "flank"))
    forward = side * want >= -1e-13
    # Steps between points that are the same to rounding error have no direction: they go as the one before.
    for k in np.nonzero(np.hypot(*np.diff(flat, axis=0).T) < 1e-7)[0]:
        forward[k] = forward[k - 1] if k else True
    # Single steps forward in a stretch that goes back are rounding errors near its cusps.
    edges = np.concatenate([[0], np.nonzero(np.diff(forward.astype(int)))[0] + 1, [len(forward)]])
    for i, j in zip(edges[1:-2], edges[2:-1], strict=True):
        if forward[i] and j - i < 3:
            forward[i:j] = False
    return forward


def _row_abreast(table, flat, label, row: int, at: np.ndarray, ahead: np.ndarray) -> Optional[np.ndarray]:
    """The row abreast of the point ``at`` of an edge that goes the way ``ahead``, where ``row`` is the first one past it.

    Between ``row`` and the one before it, if both are of one piece of the outline (else ``None``:
    the piece starts at ``row``).  Without it a part that ends at ``at`` would be drawn on to ``row``,
    which can be far off where the rows of a flank lie wide apart."""

    if row == 0 or label[row - 1] != label[row]:
        return None
    before, past = (flat[row - 1] - at) @ ahead, (flat[row] - at) @ ahead
    if before > 0 or not past > before:
        return None
    lo = row - 1
    while lo > 0 and label[lo - 1] == label[row] and row - lo < 8:
        lo -= 1
    hi = row + 1
    while hi < len(flat) and label[hi] == label[row] and hi - row < 8:
        hi += 1
    point = flat[row - 1] + before / (before - past) * (flat[row] - flat[row - 1])
    return _row_at(table[lo:hi], flat[lo:hi], row - 1 - lo, point)


def _small_folds(table: np.ndarray, flat: np.ndarray, label: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Rows to leave out where the edge goes back by less than :data:`LEAST_FOLD` and then on again.

    Two parts of the gear's outline that do not quite meet on the same tangent make such folds, and so
    does the corner of a cutter that is ground back to where the corner disappears.  The steps that
    reach into one are made forward in ``forward``; the last row before the edge goes on is moved on
    its piece to where the fold began (in ``table`` and ``flat``), so that no gap is left there.
    """

    out = np.zeros(len(flat), dtype=bool)
    k = 0
    while k < len(forward):
        if forward[k]:
            k += 1
            continue
        end = k
        while end < len(forward) and not forward[end]:
            end += 1
        size = float(np.sum(np.hypot(*np.diff(flat[k:end + 1], axis=0).T)))
        if size < LEAST_FOLD and k > 0 and end < len(forward):
            back = next((i for i in range(k - 1, -1, -1) if np.hypot(*(flat[k] - flat[i])) > 1e-7), None)
            ahead = flat[k] - flat[back] if back is not None else flat[end + 1] - flat[end]
            on = k + 1
            while on < len(flat) and (flat[on] - flat[k]) @ ahead <= 0:
                on += 1
            out[k + 1:on] = True
            forward[k:on] = True
            abreast = _row_abreast(table, flat, label, on, flat[k], ahead) if k + 1 < on < len(flat) else None
            if abreast is not None:
                point = flat[on - 1] + ((flat[k] - flat[on - 1]) @ ahead) / (
                    (flat[on] - flat[on - 1]) @ ahead) * (flat[on] - flat[on - 1])
                table[on - 1], flat[on - 1], out[on - 1] = abreast, point, False
            end = max(end, on)
        k = end
    return out


def _route(flat: np.ndarray, runs: Sequence[Tuple[int, int]], at_end, gap: float) -> Optional[List[Tuple[int, int]]]:
    """The sound stretches that make up the edge after the first one, each crossing the one before.

    Of several that cross a stretch the edge changes to the one that it meets first: that is the inner
    one.  ``None`` when they lead to no end of the edge (a row for which ``at_end`` is true).
    """

    def after(k: int, start: int) -> Optional[List[int]]:
        i, j = runs[k]
        met = []
        for later in range(k + 1, len(runs)):
            found = tool_curves.crossing(flat[start:j], flat[slice(*runs[later])])
            if found is not None:
                met.append((found[1], later, runs[later][0] + found[4] + 1))
            elif np.hypot(*(flat[runs[later][0]] - flat[j - 1])) < gap:
                met.append((np.inf, later, runs[later][0]))
        for _, later, row in sorted(met):
            rest = after(later, row)
            if rest is not None:
                return [later, *rest]
        return [] if at_end(j - 1) else None

    found = after(0, runs[0][0])
    return None if found is None else [runs[k] for k in found]


def _half_edge(cutter: SkivingCutter, pieces: Sequence[_Piece], centre: float, mirrored: bool,
               merged: int) -> _Side:
    """The edge of one side.

    Where the edge that would cut the drawn space folds back on itself (or runs over itself at a
    hollow corner), a cutter cannot have it: it ends up as the two sound stretches, cut where they cross.  That is
    the largest edge that does not cut into the drawn teeth; it leaves some material in the root.

    ``merged``: 1: the land and the rest of the root are one part; 2: there are only the root, up to the
    corner at the tip of the cutter's tooth, and the flank after it (with its own parts), which may both have corners of their own.
    """

    origin, u, v, face = cutter.rake_frame()
    flip = np.array([1.0, -1.0]) if mirrored else np.ones(2)
    tables, labels, met = [], [], []
    branch = _branch(cutter, pieces, flip, centre)
    for k, piece in enumerate(pieces):
        points, normals, turns, found = _solve(cutter, piece.points * flip, piece.normals * flip, centre, branch)
        tables.append(np.column_stack([points, normals, turns, piece.points]))
        labels.append(np.full(len(points), k))
        met.append(found)
    met = np.concatenate(met)
    if not met.any():
        raise ValueError("this cutter meets no point of the tooth space")
    table, label = np.vstack(tables)[met], np.concatenate(labels)[met]
    broken = np.diff(np.nonzero(met)[0]) > 1      # steps over points that the cutter does not meet
    roles = [piece.role for piece in pieces]
    flat = np.column_stack([(table[:, _POINT] - origin) @ u, (table[:, _POINT] - origin) @ v])
    forward = _forward(table, flat, label, roles, face) & ~broken
    sound = ~_small_folds(table, flat, label, forward)
    table, label, flat, forward = table[sound], label[sound], flat[sound], forward[sound[1:]]

    # Sound stretches: runs of points joined by steps that go forward.
    bounds = np.concatenate([[0], np.nonzero(~forward)[0] + 1, [len(table)]])
    runs = [(int(i), int(j)) for i, j in zip(bounds[:-1], bounds[1:], strict=True) if j - i >= 4]
    sign = -1.0 if cutter.space.internal else 1.0
    gear_radius = np.hypot(*table[:, _CUT].T)
    route = _route(flat, runs, lambda row: roles[label[row]] in ("flank", "tip_chamfer"),
                   LEAST_GAP * cutter.space.normal_module)
    if route is None:
        last = runs[0][1] - 1
        raise ValueError(f"its edge cannot cut the {_ROLE_TEXT.get(roles[label[last]], 'tooth')} near d = "
                         f"{2 * gear_radius[last]:.4f} mm (the edge folds back there)")
    kept, kept_label, kept_flat = (x[runs[0][0]:runs[0][1]] for x in (table, label, flat))
    at_row = np.arange(*runs[0])        # row of ``table`` of each kept one
    corners: List[int] = []
    left = 0.0
    for i, j in route:
        found = tool_curves.crossing(kept_flat, flat[i:j])
        if found is None:       # one goes on where the other ends
            ahead = kept_flat[-1] - kept_flat[-2]
            i += int(np.argmax((flat[i:j] - kept_flat[-1]) @ ahead > 0))
            kept, kept_flat = np.vstack([kept, table[i:j]]), np.vstack([kept_flat, flat[i:j]])
            kept_label, at_row = np.concatenate([kept_label, label[i:j]]), np.concatenate([at_row, np.arange(i, j)])
            continue
        point, _, _, m, n = found
        a, b = _row_at(kept, kept_flat, m, point), _row_at(table[i:j], flat[i:j], n, point)
        b[_POINT] = a[_POINT]
        # What the corner of the edge leaves of the stretch of the space it does not cut.
        missed = table[at_row[m] + 1:i + n + 1, _CUT]
        left = max(left, _left_by_corner(cutter, a[_POINT], centre, missed * flip, a[_TURN], b[_TURN]))
        corners = [c for c in corners if c <= m] + [m + 2]
        # The corner belongs to both stretches: two rows at the same point.
        kept = np.vstack([kept[:m + 1], a, b, table[i + n + 1:j]])
        kept_flat = np.vstack([kept_flat[:m + 1], point, point, flat[i + n + 1:j]])
        kept_label = np.concatenate([kept_label[:m + 1], [kept_label[m], label[i + n]], label[i + n + 1:j]])
        at_row = np.concatenate([at_row[:m + 1], [at_row[m], i + n], np.arange(i + n + 1, j)])

    # Where the edge ends before the gear's tip: what its end leaves there.
    missed = table[at_row[-1] + 1:, _CUT]
    missed = missed[sign * (np.hypot(*missed.T) - cutter.space.tip_radius) < 1e-9] if len(missed) else missed
    left_at_tip = _left_by_corner(cutter, kept[-1, _POINT], centre, missed * flip,
                                  *(kept[-1, _TURN] + np.array([-TIP_TURN, TIP_TURN])))

    # Parts: cut at the corners of the edge and where the gear's outline changes from one part to the next.
    role = np.array([roles[k] for k in kept_label], dtype=object)
    on_flank = role == "flank"
    turned = {c: _turn_at(kept_flat, c) for c in corners}
    sharp = {c for c, turn in turned.items() if turn > LEAST_TURN}
    # The corner at the tip of the cutter's tooth: the first one that is not slight beside the others.
    tip_corner = min((c for c in sharp if turned[c] > min(TIP_CORNER, max(turned.values()))), default=max(sharp, default=0))
    if merged == 2 and tip_corner:
        role[:tip_corner] = "root"
        kept_label[:tip_corner] = -1
        late_root = np.isin(role, ("bottom_land", "root_fillet"))
        role[late_root] = "flank"
        kept_label[late_root] = kept_label[tip_corner:][~late_root[tip_corner:]][0] if np.any(~late_root[tip_corner:]) else 0
    elif merged:
        in_root = np.isin(role, ("bottom_land", "root_fillet"))
        role[in_root], kept_label[in_root] = "root", -1
    groups: List[Tuple[str, np.ndarray, List[int]]] = []
    start = 0
    for k in range(1, len(kept) + 1):
        if k < len(kept) and (k not in sharp or merged == 2 and k != tip_corner) and (
                kept_label[k] == kept_label[k - 1]
                or role[k - 1] == "corner" and role[k] != "corner"):      # a fan belongs to the part after it
            continue
        names = [r for r in role[start:k] if r != "corner"]
        # A corner is a double point; elsewhere the next part starts where this one ends.
        end = k if k in sharp else k + 1
        groups.append((names[-1] if names else "flank", kept[start:end], [c - start for c in sharp if start < c < k]))
        start = k
    parts = [_evenly(name, rows, at) for name, rows, at in groups if _size(rows) > LEAST_STEP]
    flank_rows = kept[on_flank]
    start = float(np.hypot(*flank_rows[0, _CUT])) if len(flank_rows) else float(cutter.space.tip_radius)
    return _Side(parts, start, left, left_at_tip)


_ROLE_TEXT = {"flank": "flank", "root_fillet": "root fillet", "bottom_land": "root", "tip_chamfer": "tip chamfer",
              "corner": "corner of the tooth"}


def _turn_at(flat: np.ndarray, k: int) -> float:
    """Turn (rad) of the edge at its double point ``k - 1``, ``k``."""

    before = next((d for d in (flat[k - 1] - flat[i] for i in range(k - 2, -1, -1)) if np.hypot(*d) > 1e-7), None)
    after = next((d for d in (flat[i] - flat[k] for i in range(k + 1, len(flat))) if np.hypot(*d) > 1e-7), None)
    if before is None or after is None:
        return 0.0
    return float(abs(np.arctan2(before[0] * after[1] - before[1] * after[0], before @ after)))


def _size(rows: np.ndarray) -> float:
    return float(np.sum(np.linalg.norm(np.diff(rows[:, _POINT], axis=0), axis=1)))


def _row_at(rows: np.ndarray, flat: np.ndarray, k: int, point: np.ndarray) -> np.ndarray:
    """The row of a stretch at ``point``, which lies between its rows ``k`` and ``k + 1``."""

    lo, hi = max(k - 3, 0), min(k + 5, len(rows))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(flat[lo:hi], axis=0).T))])
    sound = np.concatenate([[True], np.diff(s) > LEAST_STEP])
    s, near = s[sound], rows[lo:hi][sound]
    step = flat[k + 1] - flat[k]
    w = float((point - flat[k]) @ step / (step @ step))
    base = float(np.sum(np.hypot(*np.diff(flat[lo:k + 1], axis=0).T))) if k > lo else 0.0
    row = np.asarray(tool_curves.CubicSpline(s, near)(base + w * np.hypot(*step)), dtype=float)
    row[_NORMAL] /= np.linalg.norm(row[_NORMAL])
    return row


def _left_by_corner(cutter: SkivingCutter, corner: np.ndarray, centre: float, missed: np.ndarray,
                    turn_a: float, turn_b: float) -> float:
    """Largest distance (mm) of the missed stretch of the drawn space from the path of the edge's corner."""

    lo, hi = sorted((turn_a, turn_b))
    more = 0.2 * (hi - lo) + 1e-3
    path = cutter.to_gear(np.repeat(corner[None, :], 4001, axis=0), np.linspace(lo - more, hi + more, 4001), centre)
    return float(_distance(path, cKDTree(path), missed).max()) if len(missed) else 0.0


def _evenly(role: str, rows: np.ndarray, corners: Sequence[int] = ()) -> EdgePart:
    """An edge part with :data:`EDGE_POINTS` points evenly along it (and one at each of its ``corners``)."""

    stretches = [rows[i:j] for i, j in zip([0, *sorted(corners)], [*sorted(corners), len(rows)], strict=True)]
    sizes = np.array([_size(rows_) for rows_ in stretches])
    stretches = [rows_ for rows_, size in zip(stretches, sizes, strict=True) if size > LEAST_STEP]
    sizes = sizes[sizes > LEAST_STEP]
    steps = np.maximum(4, np.floor((EDGE_POINTS - 1) * sizes / sizes.sum())).astype(int)
    steps[np.argmax(steps)] += EDGE_POINTS - 1 - steps.sum()
    found = []
    for rows_, count in zip(stretches, steps, strict=True):
        keep = np.concatenate([[True], np.linalg.norm(np.diff(rows_[:, _POINT], axis=0), axis=1) > LEAST_STEP])
        kept = rows_[keep]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(kept[:, _POINT], axis=0), axis=1))])
        at = np.linspace(0.0, s[-1], count + 1)
        values = (tool_curves.CubicSpline(s, kept)(at) if len(kept) > 3
                  else np.column_stack([np.interp(at, s, column) for column in kept.T]))
        values[[0, -1]] = rows_[[0, -1]]
        found.append(values if not found else values[1:])
    values = np.vstack(found)
    normals = values[:, _NORMAL] / np.linalg.norm(values[:, _NORMAL], axis=1, keepdims=True)
    return EdgePart(role, values[:, _POINT], normals, values[:, _TURN])


def _edge(cutter: SkivingCutter, pieces: Sequence[_Piece], depth: float,
          merged: int = 0) -> Tuple[List[EdgePart], _Side, _Side]:
    """The whole edge of one tooth of the cutter reground by ``depth``, from one side to the other."""

    centre = cutter.centre_at(depth)
    one = _half_edge(cutter, pieces, centre, True, merged)
    other = _half_edge(cutter, pieces, centre, False, merged)
    back = [EdgePart(p.role, p.points[::-1], p.normals[::-1], p.turns[::-1]) for p in reversed(one.parts)]
    ahead = list(other.parts)
    if back and ahead and back[-1].role == ahead[0].role in ("bottom_land", "root"):
        a, b = back.pop(), ahead.pop(0)  # one part across its middle
        back.append(EdgePart(a.role, *(np.concatenate([getattr(a, n), getattr(b, n)[1:]])
                                       for n in ("points", "normals", "turns"))))
    return back + ahead, one, other


# --- Checks --------------------------------------------------------------------------------

def _working_angles(cutter: SkivingCutter, edge: List[EdgePart], behind: List[EdgePart], depth: float):
    """Working clearance and rake angles (rad) along the edge at the moment each point cuts.

    Both in the plane square to the edge: the clearance between the tooth's relief surface and
    the gear's surface, the rake between the rake face and the normal of the gear's surface,
    positive when the face falls back from the cutting direction.
    """

    clear, rake = [], []
    _, _, _, face = cutter.rake_frame()
    cs, ss = np.cos(cutter.shaft_angle), np.sin(cutter.shaft_angle)
    axis_w = np.array([0.0, ss, cs])        # the gear's axis in the cutter's frame (not turned)
    to_w = np.array([-cutter.centre_distance, 0.0, 0.0])
    for part, back in zip(edge, behind, strict=True):
        p, n = part.points, part.normals
        if len(p) < 3 or len(back.points) != len(p):
            continue
        t = np.gradient(p, axis=0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        d = cutter.in_body(back.points, depth) - p
        d -= np.einsum("ij,ij->i", d, t)[:, None] * t
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        clear.append(np.arcsin(np.clip(np.einsum("ij,ij->i", d, n), -1, 1)))
        # Velocity of the cutter against the gear at contact, in the turned cutter's frame.
        cb, sb = np.cos(part.turns), np.sin(part.turns)
        fixed = np.column_stack([cb * p[:, 0] - sb * p[:, 1], sb * p[:, 0] + cb * p[:, 1], p[:, 2]])
        speed = np.cross([0.0, 0.0, 1.0], fixed) - cutter.ratio * np.cross(axis_w, fixed - to_w)
        cut = np.column_stack([cb * speed[:, 0] + sb * speed[:, 1], -sb * speed[:, 0] + cb * speed[:, 1],
                               speed[:, 2]])
        cut *= np.sign(np.sum(cut @ cutter.tooth_line))
        cut -= np.einsum("ij,ij->i", cut, t)[:, None] * t
        cut -= np.einsum("ij,ij->i", cut, n)[:, None] * n
        cut /= np.linalg.norm(cut, axis=1, keepdims=True)
        f = np.cross(t, face)
        f *= np.sign(np.einsum("ij,ij->i", f, n))[:, None]
        rake.append(-np.arcsin(np.clip(np.einsum("ij,ij->i", f, cut), -1, 1)))
    clear_all, rake_all = np.concatenate(clear), np.concatenate(rake)
    return ((float(clear_all.min()), float(clear_all.max())), (float(rake_all.min()), float(rake_all.max())))


def _spin(cutter: SkivingCutter) -> int:
    """Direction (+1 counter-clockwise seen from the rake side) in which the cutter cuts with its rake face."""

    e, r0 = cutter.outward, cutter.reference_radius
    cs, ss = np.cos(cutter.shaft_angle), np.sin(cutter.shaft_angle)
    point = r0 * e
    speed = (np.cross([0.0, 0.0, 1.0], point)
             - cutter.ratio * np.cross([0.0, ss, cs], point + np.array([cutter.centre_distance, 0.0, 0.0])))
    return 1 if speed @ cutter.tooth_line > 0 else -1


def _distance(outline: np.ndarray, tree: cKDTree, points: np.ndarray) -> np.ndarray:
    """Distance of points from a dense polyline whose vertices are in ``tree``."""

    k = tree.query(points)[1]
    best = np.full(len(points), np.inf)
    for i, j in ((np.maximum(k - 1, 0), k), (k, np.minimum(k + 1, len(outline) - 1))):
        p, d = outline[i], outline[j] - outline[i]
        w = np.einsum("ij,ij->i", points - p, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30)
        best = np.minimum(best, np.hypot(*(points - p - np.clip(w, 0.0, 1.0)[:, None] * d).T))
    return best


def cut_into_gear(cutter: SkivingCutter, count: int = 60, steps: int = 721) -> float:
    """How far (mm) any part of the cutter's teeth gets into the drawn teeth over the whole cut.

    The edge and the relief surface behind it are carried through the whole turn of the cutter at
    every height of the gear (a fully cut gear of any width, so on the safe side) and compared with the
    drawn section.
    """

    space = cutter.space
    side = np.vstack([piece.points for piece in _space_pieces(space)])
    radii, polar = np.hypot(*side.T), np.arctan2(side[:, 1], side[:, 0])
    order = np.argsort(radii)
    body = []
    for depth, edge in zip(cutter.depths, cutter.edges, strict=True):
        for part in edge:
            pick = np.unique(np.linspace(0, len(part.points) - 1, count).astype(int))
            body.append(cutter.in_body(part.points[pick], float(depth)))
    points = np.vstack(body)
    lo, hi = sorted((space.tip_radius, space.root_radius))
    pitch = 2 * np.pi / space.teeth
    # Angle on either side of the common perpendicular within which the cutter can reach the gear.
    reach = float(np.linalg.norm(points[:, :2], axis=1).max())
    a = cutter.centre_distance
    if space.internal:
        cosine = (lo ** 2 - a ** 2 - reach ** 2) / (2 * a * reach) if a > 0 else -1.0
        span = np.arccos(np.clip(cosine, -1.0, 1.0))
    else:
        span = np.arccos(np.clip((a ** 2 + reach ** 2 - hi ** 2) / (2 * a * reach), -1.0, 1.0))
    span = min(np.pi, 1.3 * span + 2 * np.pi / cutter.teeth)
    outline = np.vstack([side[::-1] * np.array([1.0, -1.0]), side])
    dense = np.vstack([np.linspace(p, q, 8, endpoint=False) for p, q in zip(outline[:-1], outline[1:], strict=True)])
    tree = cKDTree(dense)
    worst = 0.0
    for turns in np.array_split(np.linspace(-span, span, steps), max(1, steps // 90)):
        seen = cutter.to_gear(points[None, :, :], turns[:, None], a).reshape(-1, 2)
        r = np.hypot(*seen.T)
        phi = (np.arctan2(seen[:, 1], seen[:, 0]) + 0.5 * pitch) % pitch - 0.5 * pitch
        room = np.interp(r, radii[order], polar[order])
        past_root = (r - hi) if space.internal else (lo - r)
        inside = ((r > lo) & (r < hi) & (np.abs(phi) > room)) | (past_root > 0)
        if np.any(inside):
            near = np.column_stack([r[inside] * np.cos(phi[inside]), r[inside] * np.sin(phi[inside])])
            # A point deep in a tooth belongs to the nearest outline of the two spaces beside it.
            turned = near @ np.array([[np.cos(pitch), np.sin(pitch)], [-np.sin(pitch), np.cos(pitch)]])
            distance = np.min([_distance(dense, tree, q) for q in (near, turned, turned * [1.0, -1.0])], axis=0)
            worst = max(worst, float(distance.max()))
    return worst


# --- The cutter -------------------------------------------------------------------------------

def skiving_cutter(space: GearSpace, given: SkivingCutterParameters) -> SkivingCutter:
    """The skiving cutter that cuts ``space``.

    Raises:
        ValueError: With the reason, when this cutter cannot cut the gear.
    """

    m, beta = space.normal_module, space.helix_angle
    hand = -1.0 if space.hand == "left" else 1.0
    size = np.deg2rad(given.shaft_angle_deg)
    helix = hand * (beta - size if space.internal else size - beta)
    if abs(helix) > np.deg2rad(60.0):
        raise ValueError(f"the cutter's helix angle would be {np.rad2deg(abs(helix)):g} deg; use a shaft angle "
                         "nearer the gear's helix angle.")
    z0 = int(given.teeth)
    if space.internal and z0 >= space.teeth:
        raise ValueError(f"a {z0}-tooth cutter does not fit inside a {space.teeth}-tooth ring.")
    r0 = float(0.5 * m * z0 / np.cos(helix))
    signed = hand * beta
    r = space.reference_radius
    shift = given.profile_shift * m
    centre = r - r0 - shift if space.internal else r + r0 + shift
    if not centre > 0:
        raise ValueError("the cutter is larger than the ring: use fewer cutter teeth.")
    cutter = SkivingCutter(
        space=space, given=given, teeth=z0,
        shaft_angle=float(helix - signed if space.internal else -(signed + helix)),
        helix_angle=float(helix), reference_radius=r0, centre_distance=float(centre),
        ratio=float(z0 / space.teeth if space.internal else -z0 / space.teeth),
        width=float(given.width if given.width > 0 else DEFAULT_WIDTH * m))
    pieces = _with_corners(_space_pieces(space), space.internal)
    cutter.depths = np.linspace(0.0, cutter.width, SECTIONS)
    for merged in (0, 1, 2):
        found = [_edge(cutter, pieces, float(d), merged) for d in cutter.depths]
        if len({tuple(part.role for part in edge) for edge, _, _ in found}) == 1:
            break
    else:
        raise ValueError("the parts of its edge change as the cutter is reground: use a shorter width.")
    cutter.edges, cutter.merged = [edge for edge, _, _ in found], merged
    sides = [side for _, *both in found for side in both]
    cutter.left_in_root = max(side.left for side in sides)
    cutter.left_at_tip = max(side.left_at_tip for side in sides)
    radii = [side.flank_radius for side in sides]
    cutter.flank_radius = min(radii) if space.internal else max(radii)
    small = 0.01 * m
    for merged in (0, 1, 2):
        fresh, ground = (_edge(cutter, pieces, d, merged)[0] for d in (0.0, small))
        if [part.role for part in fresh] == [part.role for part in ground]:
            break
    cutter.clearance, cutter.rake = _working_angles(cutter, fresh, ground, small)
    cutter.interference = cut_into_gear(cutter)
    return cutter


def relief_sections(cutter: SkivingCutter) -> Tuple[np.ndarray, List[List[EdgePart]]]:
    """Depths of regrinding and the edges there, close enough together for smooth surfaces through them.

    Half way between two sections the surface is compared with the edge solved there; while it is off by
    more than :data:`RELIEF_TOLERANCE` the sections are doubled.  That happens where the corner at
    the tip of the edge disappears: the edge moves smoothly with the depth before and after that,
    but not across it.  The sections stay evenly spaced, which the CAD kernel needs for a good surface.
    """

    pieces = _with_corners(_space_pieces(cutter.space), cutter.space.internal)
    depths, edges = np.asarray(cutter.depths, dtype=float), list(cutter.edges)
    names = [part.role for part in edges[0]]
    while 2 * len(depths) - 1 <= MOST_SECTIONS:
        middles = 0.5 * (depths[1:] + depths[:-1])
        try:
            between = [_edge(cutter, pieces, float(d), cutter.merged)[0] for d in middles]
        except ValueError:
            break
        if any([part.role for part in edge] != names for edge in between):
            break       # the parts cannot be matched there: the sections that can be stay
        off = 0.0
        for k in range(len(names)):
            rows = np.array([cutter.in_body(edge[k].points, float(d)) for d, edge in zip(depths, edges, strict=True)])
            off = max(off, *(_off_surface(depths, rows, float(d), cutter.in_body(edge[k].points, float(d)))
                             for d, edge in zip(middles, between, strict=True)))
        if off <= RELIEF_TOLERANCE:
            break
        depths = np.linspace(depths[0], depths[-1], 2 * len(depths) - 1)
        edges = [edge for pair in zip(edges, [*between, None], strict=True) for edge in pair][:-1]
    return depths, edges


def _off_surface(depths: Sequence[float], rows: np.ndarray, at: float, points: np.ndarray) -> float:
    """Largest distance (mm) of ``points`` from the smooth surface through ``rows`` (at ``depths``) near the depth ``at``."""

    smooth = tool_curves.CubicSpline(depths, rows)
    there, down = smooth(at), smooth(at, 1)
    near = cKDTree(there).query(points)[1]
    along = np.gradient(there, axis=0)
    normal = np.cross(along, down)
    size = np.linalg.norm(normal, axis=1)
    sound = size[near] > 1e-12
    gap = np.abs(np.einsum("ij,ij->i", points - there[near], normal[near]))[sound] / size[near][sound]
    return float(gap.max()) if len(gap) else 0.0


def flat_edge(cutter: SkivingCutter, index: int = 0) -> List[Tuple[str, np.ndarray]]:
    """The edge in its rake face, true size: ``(role, (u, v))`` with v outwards, 0 at the reference cylinder."""

    origin, u, v, _ = cutter.rake_frame()
    return [(p.role, np.column_stack([(p.points - origin) @ u, (p.points - origin) @ v]))
            for p in cutter.edges[index]]


def tool_shape(space: GearSpace, given: SkivingCutterParameters) -> ToolShape:
    """:func:`skiving_cutter` as a :class:`.tool_shapes.ToolShape` with its main dimensions."""

    cutter = skiving_cutter(space, given)
    points = np.vstack([p.points for p in cutter.edges[0]])
    last = np.vstack([p.points for p in cutter.edges[-1]])
    flat = np.vstack([p for _, p in flat_edge(cutter)])
    at_reference = []
    for sign in (-1, 1):
        part = flat[flat[:, 0] * sign > 0]
        order = np.argsort(part[:, 1])
        at_reference.append(float(np.interp(0.0, part[order, 1], part[order, 0])))
    helix = float(np.rad2deg(cutter.helix_angle))
    sigma = float(given.shaft_angle_deg)
    hand = "none (straight)" if abs(helix) < 1e-9 else "right" if helix > 0 else "left"
    dims = [
        ToolDimension("teeth", "number of teeth z_0", cutter.teeth),
        ToolDimension("module_mm", "normal module m_n", space.normal_module, "mm"),
        ToolDimension("pressure_angle_deg", "normal pressure angle of the gear alpha_n",
                      float(np.rad2deg(space.normal_pressure_angle)), "deg"),
        ToolDimension("shaft_angle_deg", "shaft angle Sigma", sigma, "deg"),
        ToolDimension("helix_angle_deg", "helix angle beta_0", abs(helix), "deg"),
        ToolDimension("hand", "hand of helix", hand),
        ToolDimension("profile_shift", "profile shift coefficient x_0", float(given.profile_shift)),
        ToolDimension("rake_angle_deg", "top rake angle", float(given.rake_angle_deg), "deg"),
        ToolDimension("relief_angle_deg", "top relief angle (tip cone to axis)", float(given.relief_angle_deg), "deg"),
        ToolDimension("outside_diameter_mm", "outside diameter d_a0 (largest over the edge)",
                      float(2 * np.hypot(points[:, 0], points[:, 1]).max()), "mm"),
        ToolDimension("reference_diameter_mm", "reference diameter d_0", float(2 * cutter.reference_radius), "mm"),
        ToolDimension("edge_width_mm", "width of the edge in the rake face at d_0",
                      float(at_reference[1] - at_reference[0]), "mm"),
        ToolDimension("edge_width_left_mm", "the same left of the middle (seen on the rake face)",
                      float(-at_reference[0]), "mm"),
        ToolDimension("edge_height_mm", "height of the edge in the rake face above d_0", float(flat[:, 1].max()), "mm"),
        ToolDimension("centre_distance_mm", "centre distance", float(cutter.centre_distance), "mm"),
        ToolDimension("width_mm", "length of the teeth along the axis", float(cutter.width), "mm"),
        ToolDimension("outside_diameter_end_mm", "outside diameter when ground off over that length",
                      float(2 * np.hypot(last[:, 0], last[:, 1]).max()), "mm"),
        ToolDimension("centre_distance_end_mm", "centre distance then", float(cutter.centre_at(cutter.width)), "mm"),
        ToolDimension("speed_ratio", "cutting speed / circumferential speed of the cutter, sin(Sigma) / cos(beta)",
                      float(np.sin(abs(np.deg2rad(sigma))) / np.cos(space.helix_angle))),
        ToolDimension("rotation", "direction of rotation seen on the rake faces",
                      "counter-clockwise" if _spin(cutter) > 0 else "clockwise"),
        ToolDimension("clearance_min_deg", "least working clearance angle along the edge",
                      float(np.rad2deg(cutter.clearance[0])), "deg"),
        ToolDimension("rake_min_deg", "least working rake angle along the edge (final cut)",
                      float(np.rad2deg(cutter.rake[0])), "deg"),
        ToolDimension("form_diameter_mm", "root form diameter d_Ff that it cuts", float(2 * cutter.flank_radius), "mm"),
        ToolDimension("left_in_root_mm", "largest thickness of material left in the drawn root",
                      float(cutter.left_in_root), "mm"),
    ]
    notes = ["made for this gear as drawn, root fillet and profile modifications included."]
    if cutter.left_in_root > LEAST_LEFT:
        notes.append(f"a cutter with {cutter.teeth} teeth cannot cut the whole drawn root: it leaves up to "
                     f"{cutter.left_in_root:.4f} mm in the fillet, and the involute starts at d = "
                     f"{2 * cutter.flank_radius:.4f} mm.  A root drawn with shaper_trochoid and "
                     f"n0 = {cutter.teeth} is one that it cuts to within a few micrometres.")
    if cutter.left_at_tip > LEAST_LEFT:
        notes.append(f"the cutter's teeth end at their base circle before the gear's tip is cut: up to "
                     f"{cutter.left_at_tip:.4f} mm is left there.  Use more cutter teeth or a larger x_0.")
    if cutter.clearance[0] <= 0:
        notes.append("WARNING: the relief surface rubs: the working clearance angle is not above 0 everywhere; "
                     "use a larger relief angle.")
    if cutter.interference > LEAST_INTERFERENCE:
        notes.append(f"WARNING: the cutter gets up to {cutter.interference:.4f} mm into the drawn teeth outside its "
                     "place of cut; use another number of cutter teeth, x_0, relief angle or shaft angle.")
    return ToolShape("skiving", space, teeth=cutter.teeth, pitch=float(2 * np.pi / cutter.teeth),
                     screw=cutter.screw, length=cutter.width, dimensions=dims, notes=notes, cutter=cutter)


def pair_cutters(params: GearPairParameters, result: GearPairResult,
                 given: SkivingCutterParameters,
                 gears: Sequence[str] = ("driver", "driven")) -> Tuple[List[ToolShape], List[str]]:
    """Skiving cutters of both gears (or those in ``gears``) and the reasons for those that cannot be made."""

    tools, problems = [], []
    for gear_type in gears:
        space = gear_space(params, result, gear_type)
        try:
            tools.append(tool_shape(space, given))
        except ValueError as error:
            problems.append(f"{space.label}: skiving cutter: {error}")
    return tools, problems
