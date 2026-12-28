"""Machining-centre mode in 3D: helical gears, ring gears and machine set-ups (issue #41).

:mod:`.machining` checks a ball end mill on an external spur gear in the
transverse section.  This module does the same for the tooth space of any
cylindrical gear the drawn outline describes, as a surface in space, and for
several machine set-ups and directions of entry.

The tooth space as a surface
    The gear axis is the z axis (:mod:`.model3d`).  The transverse section at
    height ``z`` is the drawn section turned by ``omega z`` about the axis,
    ``omega = 1 / p_z2`` with the signed reduced lead ``p_z2`` (ISO 21771-1,
    E.1, E.2; ``omega = 0`` for a spur gear).  The space is therefore
    unchanged by the screw motion of that lead, and every result found for one
    section holds along the whole face width.  It is also unchanged by a half
    turn about the axis of the space (``(x, y, z) -> (x, -y, -z)``), which
    takes one flank to the other: only the +y flank is computed.

    The distance of a point ``(x, y, z)`` from the surface is
    ``min_h sqrt(d(R(-omega (z + h)) (x, y))^2 + h^2)`` with ``d`` the distance
    from the drawn section, taken over sections ``h`` above and below.

Ball end mill
    A ball of radius ``r_T`` cuts a point of the surface with its centre
    ``r_T`` off the point along the surface normal, which for a helical gear
    has a component along the axis.  It cuts there without touching the
    surface elsewhere when its centre is at least ``r_T`` from the whole
    surface (else it would cut into the tooth: a gouge).  The pass runs along
    the face width with the ball centre on the helix of the gear's lead
    through that point (a straight line for a spur gear).

Machine set-ups (FGPG's convention; ``TILT_LIMIT`` is the largest tilt)
    ``3+1``: a rotary axis along the gear axis is set before each pass and
    stands still during it; the spindle is square to the gear axis, so the
    tool axis lies in a transverse plane, along the radius or tilted in that
    plane.  On a helical gear the ball centre follows the helix with the
    linear axes, and the space turns under the fixed tool axis by
    ``omega b`` over the face width ``b``: the neck must clear the whole of
    that turn.

    ``3+2``: two rotary axes are set before each pass and stand still
    during it (positional 5 axes): the tool axis may also lean out of the
    transverse plane, up to the same total tilt, and as with ``3+1`` the
    space of a helical gear turns under it over the face width.

    ``4axis``: the rotary axis turns with the pass (simultaneous 4 axes), so
    the tool axis keeps its place relative to the space; it lies in the
    transverse plane.

    ``5axis``: the tool axis may also lean out of the transverse plane,
    towards the gear axis, up to the same total tilt.

Direction of entry
    ``radial``: from outside the tip circle towards the gear axis (external
    gears), or from the bore outwards for a ring gear, which needs an angle
    head; the space between the ball and the far side of the bore is given
    for the head and the holder.

    ``axial``: from the face, the tool axis along the gear axis (leaning, with
    ``3+2`` and 5 axes, as far as helps; a 3+2 axis is set again for each
    level, which is a pass of its own).  The neck has to reach down the face
    width.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.spatial import cKDTree

from .machining import TILT_LIMIT, ToolPath, _chain, outline_points
from .models import InfoNote
MACHINE_NAMES = {'3+1': '3+1 axes', '3+2': '3+2 axes', '4axis': 'simultaneous 4 axes',
                 '5axis': 'simultaneous 5 axes'}
# Set-ups whose tool axis stands still during a pass, and those whose axis may leave the
# transverse plane.
FIXED_AXIS = ('3+1', '3+2')
LEANING = ('3+2', '5axis')

_TILT_STEP = np.deg2rad(2.0)
_LEANS = np.deg2rad([-40.0, -20.0, 20.0, 40.0])


def _rot(points: np.ndarray, angle) -> np.ndarray:
    """Turn 2D points ``(..., 2)`` by ``angle`` (scalar or broadcastable to ``(...)``)."""
    c, s = np.cos(angle), np.sin(angle)
    x, y = points[..., 0], points[..., 1]
    return np.stack([c * x - s * y, s * x + c * y], axis=-1)


@dataclass
class ToolSetup:
    """The end mill and the machine (issue #41).

    Attributes:
        radius: Ball radius ``r_T`` (mm).
        neck: Neck diameter ``d_N`` (mm).
        machine: One of :data:`MACHINES`.
        entry: One of :data:`ENTRIES`.
        holder: Holder diameter ``d_H`` (mm; 0 = not checked).
        length: Neck length ``l_N`` from the ball centre to the holder (mm;
            0 = not checked).
        face_width: Face width ``b`` (mm; 0 = not given).
    """

    radius: float
    neck: float
    machine: str = '3+1'
    entry: str = 'radial'
    holder: float = 0.0
    length: float = 0.0
    face_width: float = 0.0


class Space:
    """One tooth space of a cylindrical gear as a surface (see the module).

    Args:
        parts: Point arrays of the drawn outline of the space, centred on +x
            (both flanks with their fillets and the teeth beside it).
        teeth: Number of teeth (positive).
        omega: Turn of the section per unit height (rad/mm, signed).
        internal: ``True`` for a ring gear (the root on the outside).
        tip_radius: Tip radius (external gears; a ring's is its smallest
            outline radius).
        step: Spacing of the outline points (mm).
    """

    def __init__(self, parts: List[np.ndarray], teeth: int, omega: float, internal: bool,
                 tip_radius: float, step: float, copies: int = 1):
        self.teeth, self.omega, self.internal, self.step = int(teeth), float(omega), bool(internal), float(step)
        self.parts = parts
        local = np.vstack(parts)
        radii = np.hypot(local[:, 0], local[:, 1])
        self.tip_radius = float(radii.min() if internal else tip_radius)
        self.local = local
        pitch = 2 * np.pi / self.teeth
        self.copies = int(copies)
        self.boundary = np.vstack([_rot(local, k * pitch) for k in range(-copies, copies + 1)])
        self.tree = cKDTree(self.boundary)
        # Whether boundary point i and i + 1 belong to one part (a segment of the outline).
        joined = np.concatenate([np.r_[np.ones(len(p) - 1, dtype=bool), False] for p in parts])
        self._joined = np.tile(joined, 2 * copies + 1)
        side = _chain([p for p in parts if np.mean(p[:, 1]) > 0])
        r = np.hypot(side[:, 0], side[:, 1])
        if (r[0] > r[-1]) != internal:  # from the root to the tip
            side = side[::-1]
            r = r[::-1]
        inside = (r > self.tip_radius * (1 + 1e-9)) if internal else (r < self.tip_radius * (1 - 1e-9))
        side = side[(side[:, 1] >= -1e-12) & inside]
        keep = np.concatenate([[True], np.hypot(*np.diff(side, axis=0).T) > 1e-12])
        self.side = side[keep]
        r = np.hypot(self.side[:, 0], self.side[:, 1])
        self.root_radius = float(r.max() if internal else r.min())

    @classmethod
    def from_elements(cls, elements, teeth: int, omega: float, internal: bool, tip_radius: float,
                      step: float, copies: int = 1) -> Optional["Space"]:
        """The space of a drawn tooth outline (FGPG's frames, see :mod:`.geometry_generator`).

        An external gear is drawn with the space on +x.  A ring gear is drawn
        through its complement, its tooth centred on +x: the half of the tooth
        on the +y side is turned by ``-pi/z`` to the -y side of the space on
        +x, and its mirror image is the +y side.
        """
        parts = [p for p in outline_points(elements, step) if len(p) >= 2]
        if not parts:
            return None
        if internal:
            half = [p for p in parts if np.mean(p[:, 1]) > 0]
            below = [_rot(p, -np.pi / abs(teeth)) for p in half]
            parts = below + [p * np.array([1.0, -1.0]) for p in below]
        try:
            space = cls(parts, abs(teeth), omega, internal, tip_radius, step, copies)
        except (ValueError, IndexError):
            return None
        return space if len(space.side) >= 3 else None

    # -- distances -------------------------------------------------------

    def _section_distance(self, q: np.ndarray) -> np.ndarray:
        """Distance of 2D points ``(..., 2)`` from the drawn outline (its segments)."""
        shape = q.shape[:-1]
        q = q.reshape(-1, 2)
        _, i = self.tree.query(q)
        best = np.full(len(q), np.inf)
        n = len(self.boundary)
        for j, ok in ((i - 1, (i > 0) & self._joined[np.maximum(i - 1, 0)]),
                      (i, (i < n - 1) & self._joined[np.minimum(i, n - 1)])):
            j = np.clip(j, 0, n - 2)
            a, b = self.boundary[j], self.boundary[j + 1]
            ab = b - a
            t = np.clip(np.sum((q - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-30), 0, 1)
            d = np.hypot(*(a + t[:, None] * ab - q).T)
            best = np.where(ok, np.minimum(best, d), best)
        point = np.hypot(*(self.boundary[i] - q).T)
        return np.minimum(best, point).reshape(shape)

    def surface_distance(self, points: np.ndarray) -> np.ndarray:
        """Distance of 3D points ``(m, 3)`` from the surface of the space (see the module)."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        xy, z = pts[:, :2], pts[:, 2]
        if self.omega == 0:
            return self._section_distance(xy)
        d0 = self._section_distance(_rot(xy, -self.omega * z))
        best = d0.copy()
        h_best = np.zeros_like(d0)
        rows = np.arange(len(pts))
        span, count = d0, 33
        for _ in range(3):
            grid = np.linspace(-1.0, 1.0, count)
            heights = h_best[:, None] + span[:, None] * grid[None, :]
            rotated = _rot(xy[:, None, :], -self.omega * (z[:, None] + heights))
            d = self._section_distance(rotated)
            total = np.hypot(d, heights)
            k = np.argmin(total, axis=1)
            better = total[rows, k] < best
            best = np.where(better, total[rows, k], best)
            h_best = np.where(better, heights[rows, k], h_best)
            span, count = 2.0 * span / (count - 1), 17
        return best

    # -- the flank and the balls -----------------------------------------

    def normals(self, side: Optional[np.ndarray] = None):
        """2D normals into the space and 3D surface normals at the side points."""
        side = self.side if side is None else side
        tangent = np.gradient(side, axis=0)
        if len(side) > 1 and abs(side[0, 1]) < 1e-9:
            # On the space axis: the -y flank is the mirror image, so the outline is square to the radius.
            tangent[0] = side[1] - side[1] * np.array([1.0, -1.0])
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
        phi = np.arctan2(side[:, 1], side[:, 0])
        e_phi = np.column_stack([-np.sin(phi), np.cos(phi)])
        sign = np.where(np.sum(normal * e_phi, axis=1) > 0, -1.0, 1.0)
        if len(side) > 1 and abs(side[0, 1]) < 1e-9:
            # On the space axis the space lies outwards (inwards for a ring).
            sign[0] = -1.0 if (normal[0] @ side[0] > 0) == self.internal else 1.0
        normal *= sign[:, None]
        # Surface tangents (t, 0) and (omega J p, 1): the normal is (n, s omega (p . t)).
        nz = sign * self.omega * np.sum(side * tangent, axis=1)
        n3 = np.column_stack([normal, nz])
        n3 /= np.linalg.norm(n3, axis=1, keepdims=True)
        return normal, n3

    def balls(self, radius: float, tolerance: float = 1e-2):
        """Ball centres for the side points, which of them clear the surface, and which are smooth.

        A centre clears when it is at least ``radius (1 - tolerance)`` from the surface.
        """
        _, n3 = self.normals()
        side3 = np.column_stack([self.side, np.zeros(len(self.side))])
        centres = side3 + radius * n3
        gap = self.surface_distance(centres)
        valid = gap >= radius * (1 - tolerance)
        seg = np.diff(self.side, axis=0)
        turn = np.abs(np.diff(np.unwrap(np.arctan2(seg[:, 1], seg[:, 0]))))
        smooth = np.ones(len(self.side), dtype=bool)
        for k in np.nonzero(turn > np.deg2rad(5.0))[0]:
            smooth[max(k - 1, 0):k + 4] = False
        return centres, n3, valid, smooth

    def largest_ball(self, upper: float) -> float:
        """Largest ball radius (up to ``upper``) that cuts every smooth point without a gouge."""
        def fits(r):
            _, _, valid, smooth = self.balls(r, tolerance=1e-4)
            return bool(np.all(valid | ~smooth))
        if fits(upper):
            return float(upper)
        lo, hi = 0.0, float(upper)
        if fits(0.5 * upper):
            lo = 0.5 * upper
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if fits(mid):
                lo = mid
            else:
                hi = mid
        return lo

    # -- the neck ----------------------------------------------------------

    def axis_travel(self, c_xy: np.ndarray, d_xy: np.ndarray, cap: float) -> float:
        """Length along an axis (projected direction ``d_xy``) to leave the tooth zone by ``cap``."""
        limit = self.tip_radius - cap if self.internal else self.tip_radius + cap
        a = float(d_xy @ d_xy)
        if a < 1e-12 or limit <= 0:
            return np.inf
        b = float(2 * c_xy @ d_xy)
        c = float(c_xy @ c_xy - limit * limit)
        disc = b * b - 4 * a * c
        if disc < 0:
            return np.inf
        roots = [(-b - np.sqrt(disc)) / (2 * a), (-b + np.sqrt(disc)) / (2 * a)]
        ahead = [t for t in roots if t > 0]
        return float(min(ahead)) if ahead else np.inf

    def neck(self, centre: np.ndarray, directions: np.ndarray, cap: float,
             depth: float = np.inf) -> "Neck":
        """The necks along ``directions`` from a ball centre (see :class:`Neck`)."""
        return Neck(self, centre, directions, cap, depth)


class Neck:
    """Widths of the necks along several directions from one ball centre.

    ``centre`` is 3D; ``directions`` ``(k, 3)`` are unit vectors from the ball
    centre towards the spindle.  The neck is the half-infinite cylinder beyond
    the plane through the ball centre square to its axis; its width is twice
    the smallest distance of the surface from the axis there, at most
    ``2 cap``.  ``depth`` (mm) is how far the gear reaches above the ball
    centre (an entry from the face); without it the gear is taken as long.

    :attr:`bound` holds widths found on the section through the ball centre
    alone, which are upper bounds; :meth:`half_width` gives the width over the
    whole surface, sampled in sections ``step`` apart (within about
    ``step**2 / (8 w)`` of the exact width; four times the step for an axis
    leaning out of the transverse plane).
    """

    def __init__(self, space: Space, centre, directions, cap: float, depth: float = np.inf):
        self.space, self.cap, self.depth = space, float(cap), float(depth)
        directions = np.atleast_2d(np.asarray(directions, dtype=float))
        turn = -space.omega * float(centre[2])  # unscrew the centre to z = 0
        self.c_xy = _rot(np.asarray(centre[:2], dtype=float), turn)
        self.dirs = np.column_stack([_rot(directions[:, :2], turn), directions[:, 2]])
        self.c3 = np.array([self.c_xy[0], self.c_xy[1], 0.0])
        travel = np.array([space.axis_travel(self.c_xy, d[:2], cap) for d in self.dirs])
        self.lean = np.abs(self.dirs[:, 2]) > 1e-12
        with np.errstate(divide='ignore', invalid='ignore'):
            travel = np.where(self.lean, np.minimum(travel, self.depth / np.abs(self.dirs[:, 2])), travel)
        finite = travel[np.isfinite(travel)]
        self.reach = (float(finite.max()) if len(finite) else 0.0) + 2 * cap + 2 * space.step
        ends = travel * self.dirs[:, 2]
        self.ends = np.where(np.isfinite(ends), ends, np.sign(self.dirs[:, 2]) * self.reach)
        self.near = space.boundary[np.hypot(*(space.boundary - self.c_xy).T) < self.reach]
        if len(self.near):
            self.bound = np.minimum(_widths(_sections(self.near, [0.0], 0.0) - self.c3, self.dirs), cap)
        else:
            self.bound = np.full(len(self.dirs), self.cap)
        self._exact = {}

    def half_width(self, k: int) -> float:
        """Half the width of the neck along direction ``k`` (mm)."""
        if k in self._exact:
            return self._exact[k]
        space, d, w = self.space, self.dirs[k:k + 1], float(self.bound[k])
        if not len(self.near) or (space.omega == 0 and not self.lean[k]):
            self._exact[k] = w
            return w
        if not self.lean[k]:
            # A point h above or below is at least |h| from an axis in the transverse plane.
            step = space.step
            n = int(np.ceil(w / step))
            heights = np.arange(-n, n + 1) * step
            # Only points near the axis can come closer than w: the sections
            # within w turn the outline by at most omega w.
            rel = self.near - self.c_xy
            dx = d[0, :2] / max(np.hypot(*d[0, :2]), 1e-300)
            slack = np.hypot(*self.near.T).max() * abs(space.omega) * (w + step) + step
            perp = np.abs(rel[:, 0] * dx[1] - rel[:, 1] * dx[0])
            keep = (perp < w + slack) & (rel @ dx > -slack)
            near = self.near[keep]
        else:
            step = 4 * space.step
            lo, hi = min(0.0, self.ends[k]), max(0.0, self.ends[k])
            heights = np.arange(np.floor((lo - w - step) / step), np.ceil((hi + w + step) / step) + 1) * step
            heights = heights[heights <= self.depth + 1e-12]
            # A point of the section at height h is at least |dz| times its distance
            # from where the axis crosses that section away from the axis: only the
            # points within w / |dz| of the crossing can come closer than w.
            dd = self.dirs[k]
            crossing = self.c_xy + (heights[:, None] / dd[2]) * dd[:2]
            found = space.tree.query_ball_point(_rot(crossing, -space.omega * heights),
                                                w / abs(dd[2]) + step)
            parts = [np.column_stack([_rot(space.boundary[ids], space.omega * h), np.full(len(ids), h)])
                     for ids, h in zip(found, heights, strict=True) if ids]
            if parts:
                cloud = np.vstack(parts) - self.c3
                w = min(w, float(_widths(cloud, d)[0]))
            self._exact[k] = w
            return w
        heights = heights[heights <= self.depth + 1e-12]
        if len(heights) and len(near):
            w = min(w, float(_widths(_sections(near, heights, space.omega) - self.c3, d)[0]))
        self._exact[k] = w
        return w

    def widest(self, ks) -> tuple:
        """``(half width, k)`` of the widest neck among directions ``ks``."""
        ks = np.asarray(ks, dtype=int)
        best, best_k = -1.0, int(ks[0])
        for k in ks[np.argsort(-self.bound[ks], kind='stable')]:
            if self.bound[k] <= best:
                break
            w = self.half_width(int(k))
            if w > best:
                best, best_k = w, int(k)
        return best, best_k

    def narrowest(self, ks, floor: float = -np.inf) -> float:
        """Half width of the narrowest neck among directions ``ks``.

        Stops as soon as one is found at or below ``floor`` (and returns it).
        """
        ks = np.asarray(list(ks), dtype=int)
        best = np.inf
        for k in ks[np.argsort(self.bound[ks], kind='stable')]:
            best = min(best, self.half_width(int(k)))
            if best <= floor:
                break
        return best


def _sections(points: np.ndarray, heights: np.ndarray, omega: float) -> np.ndarray:
    """Points of the outline turned to the sections at ``heights``, as 3D points."""
    heights = np.asarray(heights, dtype=float)
    if not len(heights):
        return np.empty((0, 3))
    turned = _rot(points[None, :, :], omega * heights[:, None])
    z = np.broadcast_to(heights[:, None], turned.shape[:2])
    return np.column_stack([turned.reshape(-1, 2), z.reshape(-1)])


def _widths(rel: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """Smallest distance from each axis of the points beyond the ball centre (``rel`` is relative)."""
    out = np.full(len(dirs), np.inf)
    if not len(rel):
        return out
    norm2 = np.sum(rel * rel, axis=1)
    chunk = max(1, int(2e7 // max(len(rel), 1)))
    for k in range(0, len(dirs), chunk):
        along = rel @ dirs[k:k + chunk].T
        across2 = np.maximum(norm2[:, None] - along * along, 0.0)
        across2 = np.where(along > 0, across2, np.inf)
        out[k:k + chunk] = np.sqrt(across2.min(axis=0))
    return out


# ---------------------------------------------------------------------------
# Access of the tool for a machine set-up and a direction of entry
# ---------------------------------------------------------------------------

# Most ball centres checked for the neck along one flank of a helical gear.
ACCESS_CENTRES = 40
# A neck as wide as the ball only grazes the flank beside it; the outline is sampled.
_GRAZE = 1e-3


@dataclass
class Access:
    """Access of a ball end mill to the tooth space for one set-up (issue #41).

    Radial entry: ``reference_neck_max`` and ``reference_reach_diameter`` are
    for the tool axis along the radius (towards the gear axis for a ring), as
    it stays during a 3+1 pass; ``best_neck_max`` and ``best_reach_diameter``
    for the tool axis tilted as the set-up allows.  ``holder_length`` is the
    shortest neck length (ball centre to holder) that keeps a holder of
    diameter ``setup.holder`` off the teeth over the reached flank, with the
    axes chosen for the passes; ``bore_room`` (ring gears) the least length
    along the tool axis from the ball centre to the far side of the bore.

    Axial entry: ``axial_depth`` is the deepest the ball centre can go below
    the face over the whole profile with the neck (and the holder) clear,
    ``axial_depth_reference`` the same with the axis along the gear axis.
    """

    setup: ToolSetup
    internal: bool
    helical: bool
    root_diameter: float
    tip_diameter: float
    largest_ball: float
    gouge: bool = False
    sweep: float = 0.0
    reference_neck_max: float = 0.0
    best_neck_max: float = 0.0
    reference_reach_diameter: float = 0.0
    best_reach_diameter: float = 0.0
    capped: bool = False
    holder_length: Optional[float] = None
    holder_reach_diameter: Optional[float] = None
    bore_room: Optional[float] = None
    axial_depth: Optional[float] = None
    axial_depth_reference: Optional[float] = None
    contact_points: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))
    axes: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    # Entry from the face: the axes of the +y flank entered from face II (pointing to -z).
    axes_down: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))

    # -- text --------------------------------------------------------------

    def _whole(self, d: float) -> bool:
        return (d >= self.root_diameter - 1e-6) if self.internal else (d <= self.root_diameter + 1e-6)

    def _reach(self, d: float) -> str:
        if self._whole(d):
            return "the whole flank"
        if self.internal:
            return f"the flank from the tip out to d = {d:.4f} mm only"
        return f"the flank from d = {d:.4f} mm up only"

    def _setup_text(self) -> str:
        s = self.setup
        text = MACHINE_NAMES[s.machine]
        if s.entry == 'axial':
            return f"{text}, entry from the face along the gear axis"
        if self.internal:
            return f"{text}, radial entry from the bore (angle head)"
        return f"{text}, radial entry"

    def _tilt_text(self) -> str:
        limit = f"{np.rad2deg(TILT_LIMIT):.0f} deg"
        if self.setup.machine in LEANING:
            return f"the axis tilted up to {limit} in any direction"
        return f"the axis tilted up to {limit} in the transverse plane"

    def lines(self) -> List[str]:
        """What was found; what keeps the tool from the tooth is a plain ``str`` (a warning),
        the rest :class:`.models.InfoNote`."""

        s = self.setup
        out = []
        if s.entry == 'radial':
            ref = "a radial axis"
            if self.helical and s.machine in FIXED_AXIS and self.sweep > 0:
                ref = (f"a radial axis set for the middle of the face (the space turns "
                       f"{np.rad2deg(2 * self.sweep):.2f} deg under it over b = {s.face_width:.4f} mm)")
            elif self.helical and s.machine in FIXED_AXIS:
                ref = "a radial axis (face width not given: one section checked)"
            kind = InfoNote if self._whole(self.best_reach_diameter) else str
            out.append(kind(
                f"end mill access ({self._setup_text()}): ball r_T = {s.radius:.4f} mm, neck "
                f"d_N = {s.neck:.4f} mm reaches {self._reach(self.reference_reach_diameter)} "
                f"with {ref} and {self._reach(self.best_reach_diameter)} with {self._tilt_text()}"))
            more = " (at least; wider was not checked)" if self.capped else ""
            out.append(InfoNote(f"largest neck for the whole flank: {self.reference_neck_max:.4f} mm radial, "
                                f"{self.best_neck_max:.4f} mm tilted{more}"))
            if self.holder_length is not None:
                text = (f"holder d_H = {s.holder:.4f} mm clears the teeth with a neck length of at "
                        f"least {self.holder_length:.4f} mm from the ball centre")
                kind = InfoNote
                if s.length > 0:
                    if self.holder_reach_diameter is None:
                        text += f"; l_N = {s.length:.4f} mm is enough"
                    else:
                        kind = str
                        text += (f"; with l_N = {s.length:.4f} mm the holder lets the tool reach "
                                 f"{self._reach(self.holder_reach_diameter)}")
                out.append(kind(text))
            if self.bore_room is not None:
                out.append(InfoNote(f"inside the bore the neck, the holder and the angle head have "
                                    f"{self.bore_room:.4f} mm along the tool axis from the ball centre to "
                                    "the tip circle on the far side"))
        else:
            b = s.face_width
            depth = self.axial_depth if self.axial_depth is not None else 0.0
            if not np.isfinite(depth):
                reach = "the whole face width" if b > 0 else "any depth checked"
            elif depth <= 0:
                reach = "no depth below the face (the neck meets the flank beside the ball)"
            else:
                reach = f"{depth:.4f} mm below the face"
            line = (f"end mill access ({self._setup_text()}): ball r_T = {s.radius:.4f} mm, neck "
                    f"d_N = {s.neck:.4f} mm, the ball centre reaches {reach} over the whole profile")
            if s.machine in LEANING and self.axial_depth_reference is not None:
                ref = self.axial_depth_reference
                ref_text = ("the whole face width" if not np.isfinite(ref) else
                            ("no depth" if ref <= 0 else f"{ref:.4f} mm"))
                line += f" (axis along the gear axis: {ref_text})"
            out.append(line if depth <= 0 or depth < b / 2 else InfoNote(line))
            if b > 0 and np.isfinite(depth):
                if depth >= b:
                    out.append(InfoNote(f"the face width b = {b:.4f} mm can be cut from one face"))
                elif depth >= b / 2:
                    out.append(InfoNote(f"the face width b = {b:.4f} mm can be cut from both faces, "
                                        f"{b / 2:.4f} mm from each"))
                else:
                    out.append(f"the face width b = {b:.4f} mm cannot be cut from the faces with "
                               "this neck")
            if s.length > 0 and np.isfinite(depth) and s.holder <= 0:
                out.append(InfoNote(f"a neck length l_N = {s.length:.4f} mm puts the holder above the face "
                                    f"for a ball centre down to {s.length * 1.0:.4f} mm below it"))
        if self.gouge:
            out.append("the ball is larger than a concave part of the space and would cut into "
                       "the tooth there")
        return out


def _sample(n_total: int, limit: int) -> np.ndarray:
    if n_total <= limit:
        return np.arange(n_total)
    return np.unique(np.linspace(0, n_total - 1, limit).round().astype(int))


def _frame(centre_xy: np.ndarray, internal: bool):
    """Unit vectors at a ball centre: towards the spindle along the radius, and across it."""
    e_r = centre_xy / np.hypot(*centre_xy)
    u0 = -e_r if internal else e_r
    return u0, np.array([-u0[1], u0[0]])


def _radial_directions(centre_xy, internal: bool, lean: bool, extra=()):
    """Directions for a radial entry.

    Returns ``(dirs, tau)``: ``dirs[0]`` is the radial axis; ``tau`` is the
    tilt in the transverse plane of each direction (nan for one leaning out of
    that plane, offered when ``lean``).  ``extra`` adds tilts in the plane.
    """
    u0, e_t = _frame(centre_xy, internal)
    tilts = np.arange(-TILT_LIMIT, TILT_LIMIT + 1e-9, _TILT_STEP)
    tilts = np.concatenate([[0.0], tilts[np.abs(tilts) > 1e-12], np.asarray(extra, dtype=float)])
    dirs = [np.r_[np.cos(t) * u0 + np.sin(t) * e_t, 0.0] for t in tilts]
    tau = list(tilts)
    if lean:
        for lam in _LEANS:
            for t in np.deg2rad(np.arange(-60.0, 60.1, 10.0)):
                if np.arccos(np.clip(np.cos(lam) * np.cos(t), -1, 1)) > TILT_LIMIT + 1e-9:
                    continue
                v = np.cos(lam) * (np.cos(t) * u0 + np.sin(t) * e_t)
                dirs.append(np.r_[v, np.sin(lam)])
                tau.append(np.nan)
    return np.array(dirs), np.array(tau)


def _turned(dirs: np.ndarray, angle: float) -> np.ndarray:
    return np.column_stack([_rot(dirs[:, :2], angle), dirs[:, 2]])


def _band_reach(ok: np.ndarray, radii: np.ndarray, internal: bool, root_radius: float) -> float:
    """Diameter down to which (out to, for a ring) the flank is reached from the tip without a gap."""
    if ok.all():
        return 2 * float(root_radius)
    bad = np.nonzero(~ok)[0]
    return 2 * float(radii[bad].min() if internal else radii[bad].max())


def access(space: Space, setup: ToolSetup, cap: Optional[float] = None) -> Optional[Access]:
    """Access of the end mill of ``setup`` to ``space`` (see :class:`Access`)."""
    r_t, neck_r = float(setup.radius), 0.5 * float(setup.neck)
    if r_t <= 0:
        return None
    cap = float(cap if cap is not None else 2 * max(2 * r_t, setup.neck))
    centres, _, valid, smooth = space.balls(r_t)
    gouge = bool(np.any(~valid & smooth))
    radii_all = np.hypot(space.side[:, 0], space.side[:, 1])
    result = Access(setup=setup, internal=space.internal, helical=space.omega != 0,
                    root_diameter=2 * space.root_radius, tip_diameter=2 * space.tip_radius,
                    largest_ball=float(r_t), gouge=gouge)
    idx = np.nonzero(valid)[0]
    if not len(idx):
        result.gouge = True
        result.reference_reach_diameter = result.best_reach_diameter = 2 * space.tip_radius
        return result
    every = idx
    if space.omega != 0:  # a spur gear is quick: every centre
        idx = idx[_sample(len(idx), ACCESS_CENTRES)]
    if setup.entry == 'axial':
        return _axial(space, setup, cap, centres, idx, result)
    sweep = 0.0
    if setup.machine in FIXED_AXIS and space.omega != 0 and setup.face_width > 0:
        sweep = abs(space.omega) * setup.face_width / 2
    result.sweep = sweep
    lean = setup.machine in LEANING
    offsets = np.linspace(-sweep, sweep, 5) if sweep > 0 else np.zeros(0)
    def at(i):
        """Reference and best half widths, the axis, holder length and bore room at centre i."""
        c = centres[i]
        base, tau = _radial_directions(c[:2], space.internal, lean, (-sweep, sweep) if sweep > 0 else ())
        n = len(base)
        flat = np.nonzero(~np.isnan(tau))[0]
        leaning = np.nonzero(np.isnan(tau))[0]
        dirs = base
        if sweep > 0 and len(leaning):
            # A leaning axis turned with the space under it (a tilt in the plane is another tilt).
            dirs = np.vstack([base] + [_turned(base[leaning], -o) for o in offsets])
        neck = space.neck(c, dirs, cap)

        def window(k):
            """Directions the fixed axis k takes relative to the space over the face width."""
            if sweep <= 0:
                return [int(k)]
            if not np.isnan(tau[k]):
                return list(flat[np.abs(tau[flat] - tau[k]) <= sweep + 1e-9])
            pos = int(np.searchsorted(leaning, k))
            return [int(k)] + [n + j * len(leaning) + pos for j in range(len(offsets))]

        ref = neck.narrowest(window(0))
        candidates = np.arange(n) if lean else flat
        bound = np.array([neck.bound[window(k)].min() for k in candidates])
        best, best_k = -1.0, 0
        for j in np.argsort(-bound, kind='stable'):
            if bound[j] <= best:
                break
            w = neck.narrowest(window(candidates[j]), floor=best)
            if w > best:
                best, best_k = w, int(candidates[j])
        k_axis = 0 if ref >= neck_r * (1 - 1e-9) else best_k
        axis = base[k_axis]
        if sweep > 0:  # a fixed axis is set for the middle of the face; give it at the drawn section
            axis = _turned(axis[None, :], -space.omega * setup.face_width / 2)[0]
        holder = None
        if setup.holder > 0:
            ks = window(k_axis)
            ks = sorted({ks[0], ks[len(ks) // 2], ks[-1]})  # the ends and the middle of the turn
            holder = max(_holder_length(space, c, dirs[k], 0.5 * setup.holder, cap) for k in ks)
        bore = _bore_room(space, c, base[k_axis], 0.5 * max(setup.holder, setup.neck)) \
            if space.internal else None
        return ref, max(best, ref), axis, holder, bore

    found = {int(i): at(i) for i in idx}
    if len(idx) < len(every):
        # The narrowest necks between the sampled centres: every centre next to the narrowest.
        for column in (0, 1):
            order = sorted(found)
            p = int(np.argmin([found[i][column] for i in order]))
            lo = order[max(p - 1, 0)]
            hi = order[min(p + 1, len(order) - 1)]
            for i in every[(every > lo) & (every < hi)]:
                if int(i) not in found:
                    found[int(i)] = at(i)
    idx = np.array(sorted(found))
    radii = radii_all[idx]
    ref_w = [found[i][0] for i in idx]
    best_w = [found[i][1] for i in idx]
    axes = [found[i][2] for i in idx]
    holder_len = [found[i][3] for i in idx] if setup.holder > 0 else []
    bore = [found[i][4] for i in idx] if space.internal else []
    ref_w, best_w = np.array(ref_w), np.array(best_w)
    result.reference_neck_max = 2 * float(ref_w.min())
    result.best_neck_max = 2 * float(best_w.min())
    result.capped = bool(best_w.min() >= cap * (1 - 1e-9))
    result.reference_reach_diameter = _band_reach(ref_w >= neck_r * (1 - 1e-9), radii, space.internal,
                                                  space.root_radius)
    result.best_reach_diameter = _band_reach(best_w >= neck_r * (1 - 1e-9), radii, space.internal,
                                             space.root_radius)
    result.contact_points = space.side[idx]
    result.axes = np.array(axes)
    if holder_len:
        lengths = np.array(holder_len)
        reached = best_w >= neck_r * (1 - 1e-9)
        result.holder_length = float(lengths[reached].max()) if reached.any() else float(lengths.max())
        if setup.length > 0 and np.any(lengths > setup.length + 1e-9):
            ok = (lengths <= setup.length + 1e-9) & reached
            result.holder_reach_diameter = _band_reach(ok, radii, space.internal, space.root_radius)
    if bore:
        result.bore_room = float(min(bore))
    return result


def _holder_length(space: Space, centre, direction, holder_r: float, cap: float) -> float:
    """Shortest distance from the ball centre to a holder of radius ``holder_r`` that clears the teeth."""
    turn = -space.omega * float(centre[2])
    c_xy = _rot(np.asarray(centre[:2], dtype=float), turn)
    d = np.r_[_rot(direction[:2], turn), direction[2]]
    reach = 4 * cap + 2 * holder_r + abs(space.tip_radius - space.root_radius) * 2
    rel = space.boundary - c_xy
    near = space.boundary[np.hypot(*rel.T) < reach]
    step = 4 * space.step
    if abs(d[2]) < 1e-12:
        # Only points near the axis can be within the holder: sections within
        # holder_r turn the outline by at most omega holder_r.
        dx = d[:2] / np.hypot(*d[:2])
        rel = near - c_xy
        slack = space.tip_radius * abs(space.omega) * (holder_r + step) + step
        near = near[(np.abs(rel[:, 0] * dx[1] - rel[:, 1] * dx[0]) < holder_r + slack) & (rel @ dx > -slack)]
    if not len(near):
        return 0.0
    if space.omega == 0 and abs(d[2]) < 1e-12:
        heights = np.array([0.0])
    else:
        n = int(np.ceil(holder_r / step))
        heights = np.arange(-n, n + 1) * step
    rel = _sections(near, heights, space.omega) - np.array([c_xy[0], c_xy[1], 0.0])
    along = rel @ d
    across2 = np.sum(rel * rel, axis=1) - along * along
    inside = (along > 0) & (across2 < holder_r * holder_r)
    return float(along[inside].max()) if inside.any() else 0.0


def _bore_room(space: Space, centre, direction, half_width: float) -> float:
    """Length along the axis (towards the ring axis) from the ball centre to the far tip circle."""
    turn = -space.omega * float(centre[2])
    c = _rot(np.asarray(centre[:2], dtype=float), turn)
    d = _rot(np.asarray(direction[:2], dtype=float), turn)
    d = d / np.hypot(*d)
    side = np.array([-d[1], d[0]])
    best = np.inf
    for off in (-half_width, 0.0, half_width):
        p = c + off * side
        b = float(2 * p @ d)
        cc = float(p @ p - space.tip_radius ** 2)
        disc = b * b - 4 * cc
        if disc < 0:
            return 0.0  # the holder does not fit across the bore at all
        best = min(best, (-b + np.sqrt(disc)) / 2)
    return float(best)


def _axial(space: Space, setup: ToolSetup, cap: float, centres, idx, result: Access) -> Access:
    """Entry from a face: how deep the neck lets the ball centre go below it.

    Only the +y flank is computed; the -y flank entered from face I is the
    +y flank entered from face II (the half turn about the space axis), so
    both entries are checked on it and the smaller depth counts.
    """
    neck_r = 0.5 * setup.neck
    depth_cap = setup.face_width if setup.face_width > 0 else 10 * abs(space.tip_radius - space.root_radius)
    if setup.machine in LEANING and len(idx) > ACCESS_CENTRES // 3:
        idx = idx[_sample(len(idx), ACCESS_CENTRES // 3)]
    depths, refs, axes, axes_down = [], [], [], []
    for i in idx:
        c = centres[i]
        e_r = c[:2] / np.hypot(*c[:2])
        e_t = np.array([-e_r[1], e_r[0]])
        per_face = []
        ref_face = []
        for up in (1.0, -1.0):
            dirs = [np.array([0.0, 0.0, up])]
            if setup.machine in LEANING:
                for lam in np.deg2rad(np.arange(10.0, 60.1, 10.0)):
                    for side in (e_t, -e_t, e_r, -e_r):
                        dirs.append(np.r_[np.sin(lam) * side, up * np.cos(lam)])
            reach = [_axial_depth(space, c, d, neck_r, setup, depth_cap) for d in dirs]
            k = int(np.argmax(reach))
            per_face.append((reach[k], dirs[k]))
            ref_face.append(reach[0])
        depths.append(min(per_face[0][0], per_face[1][0]))
        refs.append(min(ref_face))
        axes.append(per_face[0][1])
        axes_down.append(per_face[1][1])
    result.axial_depth = float(min(depths))
    result.axial_depth_reference = float(min(refs))
    result.contact_points = space.side[idx]
    result.axes = np.array(axes)
    result.axes_down = np.array(axes_down)
    return result


def _axial_depth(space: Space, centre, direction, neck_r: float, setup: ToolSetup, depth_cap: float) -> float:
    """Deepest the ball centre can go below the face with the neck (and holder) clear.

    ``direction`` points out of the face (+z for face I, -z for face II).  The
    gear lies on the other side of the face; a surface point ``h`` from the
    ball centre towards the face exists while the ball is deeper than ``h``.
    The depth is the nearest such point the neck (or the holder beyond
    ``l_N``) would meet; ``inf`` when none is met within ``depth_cap``.
    """
    turn = -space.omega * float(centre[2])
    c_xy = _rot(np.asarray(centre[:2], dtype=float), turn)
    d = np.r_[_rot(np.asarray(direction[:2], dtype=float), turn), direction[2]]
    up = 1.0 if d[2] > 0 else -1.0
    holder_r = 0.5 * setup.holder if (setup.holder > 0 and setup.length > 0) else 0.0
    vertical = bool(np.allclose(d[:2], 0.0))
    if vertical:
        if space.omega == 0:
            dist = float(space._section_distance(c_xy[None, :])[0])
            return np.inf if dist >= neck_r * (1 - _GRAZE) else 0.0
        heights = np.arange(space.step, depth_cap + space.step, space.step)
        turned = _rot(np.broadcast_to(c_xy, (len(heights), 2)), -space.omega * up * heights)
        dist = space._section_distance(turned)
        bad = dist < neck_r * (1 - _GRAZE)
        if holder_r > 0:
            bad |= (heights >= setup.length) & (dist < holder_r)
        hit = np.nonzero(bad)[0]
        return float(heights[hit[0]]) if len(hit) else np.inf
    step = 4 * space.step
    wide = max(neck_r, holder_r)
    c3 = np.array([c_xy[0], c_xy[1], 0.0])
    slope = d[:2] / abs(d[2])
    below = wide * np.hypot(*d[:2]) + step  # the neck's end plane is tilted below the ball centre
    heights = np.arange(-np.ceil(below / step), np.ceil(depth_cap / step) + 1) * step
    for start in range(0, len(heights), 16):
        chunk = heights[start:start + 16]
        # Points near where the axis passes these sections.
        lo = c_xy + slope * (max(chunk[0], 0.0) - step - wide)
        hi = c_xy + slope * (max(chunk[-1], 0.0) + step + wide)
        seg = hi - lo
        rel2 = space.boundary - lo
        t = np.clip(rel2 @ seg / max(seg @ seg, 1e-30), 0.0, 1.0)
        dist = np.hypot(*(rel2 - t[:, None] * seg).T)
        near = space.boundary[dist < wide + space.tip_radius * abs(space.omega) * (chunk[-1] + step)
                              + 2 * step + wide]
        if not len(near):
            continue
        rel = _sections(near, up * chunk, space.omega) - c3
        along = rel @ d
        across2 = np.sum(rel * rel, axis=1) - along * along
        bad = (along > 0) & (across2 < (neck_r * (1 - _GRAZE)) ** 2)
        if holder_r > 0:
            bad |= (along >= setup.length) & (across2 < holder_r * holder_r)
        if bad.any():
            return max(float((up * rel[bad, 2]).min()), 0.0)
    return np.inf


# ---------------------------------------------------------------------------
# Passes of the end mill (radial entry)
# ---------------------------------------------------------------------------


@dataclass
class ToolPath3D(ToolPath):
    """Passes of a ball end mill for any cylindrical gear and set-up (issue #41).

    As :class:`.machining.ToolPath`, with the ball centres and normals in 3D
    (at the drawn section, z = 0 at face I), the tool axis of each pass (a
    unit vector from the ball centre towards the spindle) and the turn of the
    section per unit height ``omega``: each pass follows the helix
    ``(R(omega h) (x, y), z + h)`` of its ball centre (a line along the face
    width for a spur gear).
    """

    centres3: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    normals3: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    axes: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))
    omega: float = 0.0
    machine: str = '3+1'

    def lines(self) -> List[str]:
        out = super().lines()
        if self.omega != 0:
            out.append(InfoNote(f"each pass follows the helix of its ball centre (the section turns "
                                f"{np.rad2deg(self.omega):.4f} deg per mm along the gear axis)"))
        return out

    def rows(self) -> List[List[float]]:
        out = super().rows()
        for row, c, n, a in zip(out, self.centres3, self.normals3, self.axes, strict=True):
            row.extend([c[2], n[2], a[0], a[1], a[2]])
        return out


def _helix_nearest(x: np.ndarray, c0: np.ndarray, omega: float, h0: float):
    """Nearest point to ``x`` (3D) of the helix ``(R(omega h) c0, h)``, from height ``h0``."""
    h = float(h0)
    xy, xz = x[:2], x[2]
    for _ in range(12):
        p = _rot(c0, omega * h)
        jp = np.array([-p[1], p[0]])
        f1 = -2 * omega * (xy @ jp) + 2 * (h - xz)
        f2 = 2 * omega * omega * (xy @ p) + 2
        dh = f1 / f2
        h -= dh
        if abs(dh) < 1e-14:
            break
    p = _rot(c0, omega * h)
    return np.array([p[0], p[1], h])


def _cusps3(c1: np.ndarray, c2: np.ndarray, r: float, omega: float):
    """Points of the section z = 0 where the tubes of two ball centre helices meet (two or none)."""
    # The helix through a centre (x, y, z) crosses z = 0 at R(-omega z) (x, y).
    a = _rot(c1[:2], -omega * c1[2])
    b = _rot(c2[:2], -omega * c2[2])
    half = 0.5 * float(np.hypot(*(b - a)))
    if half >= r or half == 0:
        return []
    mid = 0.5 * (a + b)
    across = np.array([-(b - a)[1], (b - a)[0]]) / (2 * half)
    off = np.sqrt(r * r - half * half)
    out = []
    for guess in (mid + off * across, mid - off * across):
        x = guess.copy()
        f = np.array([np.inf, np.inf])
        for _ in range(40):
            X = np.r_[x, 0.0]
            n1 = _helix_nearest(X, a, omega, 0.0)
            n2 = _helix_nearest(X, b, omega, 0.0)
            d1, d2 = float(np.linalg.norm(X - n1)), float(np.linalg.norm(X - n2))
            if d1 == 0 or d2 == 0:
                break
            f = np.array([d1 - r, d2 - r])
            if np.max(np.abs(f)) < 1e-13 * max(1.0, r):
                break
            jac = np.array([(X - n1)[:2] / d1, (X - n2)[:2] / d2])
            try:
                dx = np.linalg.solve(jac, -f)
            except np.linalg.LinAlgError:
                break
            if np.hypot(*dx) > r:  # keep the steps short
                dx *= r / np.hypot(*dx)
            x = x + dx
        if np.max(np.abs(f)) < 1e-9 * max(1.0, r):
            out.append(np.r_[x, 0.0])
    return out


def _scallop3(space: Space, c1, c2, r: float) -> float:
    cusps = _cusps3(c1, c2, r, space.omega)
    if not cusps:
        return np.inf
    return float(space.surface_distance(np.array(cusps)).min())


def tool_path(space: Space, setup: ToolSetup, scallop: float,
              access_result: Optional[Access] = None) -> Optional[ToolPath3D]:
    """Passes over one tooth space for a scallop height (radial entry; see :class:`ToolPath3D`).

    The passes are placed on the +y flank from the space axis at the root to
    the highest point the ball reaches, each the farthest whose scallop with
    the last stays within ``scallop``, and turned to the -y flank by the half
    turn about the space axis.  The scallop is the distance from the surface
    of the ridge where the two passes' swept balls meet.
    """
    from .machining import _scallop

    r = float(setup.radius)
    if r <= 0 or scallop <= 0 or setup.entry != 'radial':
        return None
    centres, n3, valid, _ = space.balls(r)
    if not valid.any():
        return None
    side, centres, n3 = space.side[valid], centres[valid], n3[valid]
    mirror2 = np.array([1.0, -1.0])
    mirror3 = np.array([1.0, -1.0, -1.0])
    if space.omega == 0:
        outline = np.vstack([side[::-1] * mirror2, side])

        def height(i, j):
            return _scallop(outline, centres[i, :2], centres[j, :2], r)
    else:
        def height(i, j):
            return _scallop3(space, centres[i], centres[j], r)
    chosen = [0]
    i = 0
    while i < len(side) - 1:
        j = i + 1
        while j + 1 < len(side) and height(i, j + 1) <= scallop:
            j += 1
        chosen.append(j)
        i = j
    chosen = np.array(chosen)
    p_side, c_side, n_side = side[chosen], centres[chosen], n3[chosen]
    a_side = axes_for(p_side, access_result, space.internal)
    on_axis = abs(p_side[0, 1]) < 1e-9
    keep = len(p_side) - on_axis
    contacts = np.vstack([p_side[::-1][:keep] * mirror2, p_side])
    centres3 = np.vstack([c_side[::-1][:keep] * mirror3, c_side])
    normals3 = np.vstack([n_side[::-1][:keep] * mirror3, n_side])
    axes = np.vstack([a_side[::-1][:keep] * mirror3, a_side])
    normals2 = normals3[:, :2] / np.linalg.norm(normals3[:, :2], axis=1, keepdims=True)
    if space.omega == 0:
        heights = np.array([_scallop(np.vstack([side[::-1] * mirror2, side]), centres3[k, :2],
                                     centres3[k + 1, :2], r) for k in range(len(centres3) - 1)])
    else:
        heights = np.array([_scallop3(space, centres3[k], centres3[k + 1], r)
                            for k in range(len(centres3) - 1)])
    return ToolPath3D(tool_radius=r, scallop_limit=float(scallop), contacts=contacts,
                      centres=centres3[:, :2], normals=normals2, scallops=heights,
                      centres3=centres3, normals3=normals3, axes=axes, omega=space.omega,
                      machine=setup.machine)


def axes_for(contacts: np.ndarray, access_result: Optional[Access], internal: bool) -> np.ndarray:
    """Tool axes for contact points of either flank, from those found for the +y flank.

    The -y flank is the +y flank turned half round the space axis
    (``(x, y, z) -> (x, -y, -z)``).  Without a result the axis is along the
    radius (towards the gear axis for a ring).
    """
    contacts = np.asarray(contacts, dtype=float)
    lower = contacts[:, 1] < 0
    upper = np.column_stack([contacts[:, 0], np.abs(contacts[:, 1])])
    if access_result is not None and len(access_result.axes):
        gaps = np.hypot(*(upper[:, None, :] - access_result.contact_points[None, :, :]).transpose(2, 0, 1))
        axes = access_result.axes[np.argmin(gaps, axis=1)].copy()
    else:
        u = upper / np.hypot(upper[:, 0], upper[:, 1])[:, None]
        axes = np.column_stack([-u if internal else u, np.zeros(len(u))])
    axes[lower] *= np.array([1.0, -1.0, -1.0])
    return axes


def from_transverse_path(path: ToolPath, access_result: Optional[Access]) -> ToolPath3D:
    """A spur gear's transverse tool path (:func:`.machining.tool_path`) with z values and tool axes."""
    zeros = np.zeros((len(path.contacts), 1))
    return ToolPath3D(tool_radius=path.tool_radius, scallop_limit=path.scallop_limit,
                      contacts=path.contacts, centres=path.centres, normals=path.normals,
                      scallops=path.scallops, centres3=np.hstack([path.centres, zeros]),
                      normals3=np.hstack([path.normals, zeros]),
                      axes=axes_for(path.contacts, access_result, False), omega=0.0,
                      machine=access_result.setup.machine if access_result is not None else '3+1')


# ---------------------------------------------------------------------------
# Passes of the end mill for an entry from the face (levels)
# ---------------------------------------------------------------------------


@dataclass
class LevelPath:
    """Passes of a ball end mill entering from the face: one level after another (issue #41).

    Each level is a closed run of the ball centre at one height along both
    flanks of the space, from the top of the -y flank through the root to the
    top of the +y flank (a waterline).  Because the space is unchanged by the
    screw motion of its lead, every level is the first one turned by
    ``omega dz`` about the gear axis and moved ``dz`` along it.  The levels
    are ``step`` apart, the largest step for which the material left between
    two levels (the scallop, from the ridge where the two runs' swept balls
    meet to the surface) stays within ``scallop_limit``.

    Attributes:
        tool_radius, scallop_limit, omega, machine: as their names say.
        step: Step-down between levels along the gear axis (mm).
        scallop: Largest scallop between two levels (mm).
        contacts, centres, normals: One level at z = 0 (3D; the centres at
            z = 0, the contacts and normals as they go with them).
        axes_down: Tool axes from face I (pointing to +z) for the points of
            that level; ``axes_up`` those from face II.
        depths_i, depths_ii: Depths of the ball centre below face I and
            above face II (mm) of the levels cut from each face.
        face_width: Face width ``b`` (mm).
        uncut: Band of the face width (mm) the neck lets no level reach.
    """

    tool_radius: float
    scallop_limit: float
    omega: float
    machine: str
    step: float
    scallop: float
    contacts: np.ndarray
    centres: np.ndarray
    normals: np.ndarray
    axes_from_i: np.ndarray
    axes_from_ii: np.ndarray
    depths_i: np.ndarray
    depths_ii: np.ndarray
    face_width: float
    uncut: float = 0.0

    header = ["level", "point", "face", "contact_x_mm", "contact_y_mm", "contact_z_mm", "centre_x_mm",
              "centre_y_mm", "centre_z_mm", "normal_x", "normal_y", "normal_z", "axis_x", "axis_y",
              "axis_z"]

    @property
    def passes(self) -> int:
        return len(self.depths_i) + len(self.depths_ii)

    def lines(self) -> List[str]:
        faces = "face I" if not len(self.depths_ii) else "both faces"
        out = [InfoNote(f"end mill path (entry from the face): {self.passes} levels from {faces}, "
                        f"{self.step:.4f} mm apart along the gear axis, for a scallop of at most "
                        f"{self.scallop_limit:.4f} mm (largest {self.scallop:.4f} mm); "
                        f"{len(self.centres)} points per level")]
        if self.uncut > 1e-9:
            out.append(f"the neck lets no level reach the middle {self.uncut:.4f} mm of the face width")
        return out

    def level(self, z: float, from_ii: bool):
        """The level with the ball centres at height ``z``: contacts, centres, normals, axes."""
        turn = self.omega * z

        def place(points, shift):
            return np.column_stack([_rot(points[:, :2], turn), points[:, 2] + shift])
        axes = self.axes_from_ii if from_ii else self.axes_from_i
        return (place(self.contacts, z), place(self.centres, z),
                np.column_stack([_rot(self.normals[:, :2], turn), self.normals[:, 2]]),
                np.column_stack([_rot(axes[:, :2], turn), axes[:, 2]]))

    def rows(self) -> List[List[object]]:
        out = []
        number = 0
        for face, depths in (("I", self.depths_i), ("II", self.depths_ii)):
            for depth in depths:
                number += 1
                z = -depth if face == "I" else -(self.face_width - depth)
                contacts, centres, normals, axes = self.level(z, face == "II")
                for k in range(len(centres)):
                    out.append([number, k + 1, face, *contacts[k], *centres[k], *normals[k], *axes[k]])
        return out


def _distance_to_curve(points: np.ndarray, curve: np.ndarray, tree: cKDTree) -> np.ndarray:
    """Distance of 3D points from a 3D polyline (its segments near the nearest vertex)."""
    _, i = tree.query(points)
    out = np.full(len(points), np.inf)
    n = len(curve)
    for j in (i - 1, i):
        j = np.clip(j, 0, n - 2)
        a, b = curve[j], curve[j + 1]
        ab = b - a
        t = np.clip(np.sum((points - a) * ab, axis=1) / np.maximum(np.sum(ab * ab, axis=1), 1e-30), 0, 1)
        out = np.minimum(out, np.linalg.norm(a + t[:, None] * ab - points, axis=1))
    return out


def _level_scallop(space: Space, curve: np.ndarray, normals: np.ndarray, r: float, step: float,
                   sample: np.ndarray) -> float:
    """Largest scallop between the level ``curve`` (z = 0) and the next one ``step`` lower."""
    below = np.column_stack([_rot(curve[:, :2], -space.omega * step), curve[:, 2] - step])
    trees = (cKDTree(curve), cKDTree(below))
    curves = (curve, below)
    c = curve[sample]
    # Unit vectors of the plane square to the run at each sample: towards the surface
    # (horizontal) and along the gear axis.
    toward = -normals[sample, :2]
    toward /= np.linalg.norm(toward, axis=1, keepdims=True)
    u = np.column_stack([toward, np.zeros(len(sample))])
    w = np.array([0.0, 0.0, 1.0])
    half = 0.5 * step
    if half >= r:
        return np.inf
    a = np.full(len(sample), np.sqrt(r * r - half * half))
    b = np.full(len(sample), -half)

    def residual(a_, b_):
        x = c + a_[:, None] * u + b_[:, None] * w
        return np.stack([_distance_to_curve(x, cv, tr) - r for cv, tr in zip(curves, trees, strict=True)])

    h = 1e-7 * max(r, 1.0)
    for _ in range(25):
        f = residual(a, b)
        fa = (residual(a + h, b) - f) / h
        fb = (residual(a, b + h) - f) / h
        det = fa[0] * fb[1] - fa[1] * fb[0]
        ok = np.abs(det) > 1e-14
        da = np.where(ok, (-f[0] * fb[1] + f[1] * fb[0]) / np.where(ok, det, 1.0), 0.0)
        db = np.where(ok, (-fa[0] * f[1] + fa[1] * f[0]) / np.where(ok, det, 1.0), 0.0)
        a, b = a + da, b + db
        if np.max(np.abs(da) + np.abs(db)) < 1e-12:
            break
    x = c + a[:, None] * u + b[:, None] * w
    return float(space.surface_distance(x).max())


def level_path(space: Space, setup: ToolSetup, scallop: float,
               access_result: Optional[Access]) -> Optional[LevelPath]:
    """Levels of a ball end mill entering from the face (see :class:`LevelPath`)."""
    r = float(setup.radius)
    if r <= 0 or scallop <= 0 or access_result is None or access_result.axial_depth is None:
        return None
    centres, n3, valid, _ = space.balls(r)
    if not valid.any():
        return None
    side, centres, n3 = space.side[valid], centres[valid], n3[valid]
    # Ball centres along the run about a twentieth of the ball apart (a run turning round a
    # corner of the outline keeps its points).
    keep = [0]
    for k in range(1, len(side)):
        if np.linalg.norm(centres[k] - centres[keep[-1]]) >= r / 20 or k == len(side) - 1:
            keep.append(k)
    side, centres, n3 = side[keep], centres[keep], n3[keep]
    mirror = np.array([1.0, -1.0, -1.0])
    on_axis = abs(side[0, 1]) < 1e-9
    n_low = len(side) - on_axis
    contacts3 = np.column_stack([side, np.zeros(len(side))])
    contacts = np.vstack([contacts3[::-1][:n_low] * mirror, contacts3])
    balls = np.vstack([centres[::-1][:n_low] * mirror, centres])
    normals = np.vstack([n3[::-1][:n_low] * mirror, n3])
    # Bring every ball centre to z = 0 along the screw (its contact and normal with it).
    turn = -space.omega * balls[:, 2]
    shift = -balls[:, 2]
    level_centres = np.column_stack([_rot(balls[:, :2], turn), np.zeros(len(balls))])
    level_contacts = np.column_stack([_rot(contacts[:, :2], turn), contacts[:, 2] + shift])
    level_normals = np.column_stack([_rot(normals[:, :2], turn), normals[:, 2]])
    # Tool axes: +y from face I goes up, -y from face I is the +y flank entered from face II.
    up = np.column_stack([np.zeros((len(side), 2)), np.ones(len(side))])
    down = up * np.array([1.0, 1.0, -1.0])
    if len(access_result.axes):
        nearest = np.argmin(np.hypot(*(side[:, None, :] - access_result.contact_points[None, :, :])
                                     .transpose(2, 0, 1)), axis=1)
        up, down = access_result.axes[nearest], access_result.axes_down[nearest]
    from_i = np.vstack([down[::-1][:n_low] * mirror, up])
    from_ii = np.vstack([up[::-1][:n_low] * mirror, down])
    from_i = np.column_stack([_rot(from_i[:, :2], turn), from_i[:, 2]])
    from_ii = np.column_stack([_rot(from_ii[:, :2], turn), from_ii[:, 2]])
    # The step-down: the largest whose scallop stays within the limit.
    # The scallop is measured along the run, away from its ends at the tips (where the
    # run stops, not where a next level meets it).
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(level_centres, axis=0), axis=1))])
    inner = np.nonzero((along >= r) & (along <= along[-1] - r))[0]
    if not len(inner):
        inner = np.arange(len(level_centres))
    sample = inner[np.unique(np.linspace(0, len(inner) - 1, min(len(inner), 120)).astype(int))]
    lo, hi = 0.0, 2 * r * (1 - 1e-9)
    if _level_scallop(space, level_centres, level_normals, r, hi, sample) <= scallop:
        lo = hi
    else:
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if _level_scallop(space, level_centres, level_normals, r, mid, sample) <= scallop:
                lo = mid
            else:
                hi = mid
    step = lo
    if step <= 0:
        return None
    height = _level_scallop(space, level_centres, level_normals, r, step, sample)
    b = float(setup.face_width)
    reach = float(access_result.axial_depth)
    if b <= 0:
        b = reach if np.isfinite(reach) else 0.0
    if b <= 0:
        return None
    # Levels from face I down to b (or as deep as the neck allows), the rest from face II.
    own = min(reach, b)
    depths_i = np.arange(0.0, own + 1e-9, step)
    if depths_i[-1] < own - 1e-9:
        depths_i = np.append(depths_i, own)
    depths_ii = np.empty(0)
    if own < b - 1e-9:
        other = min(reach, b - own) if reach < b else b - own
        depths_ii = np.arange(0.0, other + 1e-9, step)
        if depths_ii[-1] < other - 1e-9:
            depths_ii = np.append(depths_ii, other)
    uncut = max(0.0, b - own - (depths_ii[-1] if len(depths_ii) else 0.0))
    return LevelPath(tool_radius=r, scallop_limit=float(scallop), omega=space.omega,
                     machine=setup.machine, step=float(step), scallop=float(height),
                     contacts=level_contacts, centres=level_centres, normals=level_normals,
                     axes_from_i=from_i, axes_from_ii=from_ii, depths_i=depths_i,
                     depths_ii=depths_ii, face_width=b, uncut=uncut)
