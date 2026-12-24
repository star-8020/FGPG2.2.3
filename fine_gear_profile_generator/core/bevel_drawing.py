"""2D views of a bevel gear pair for drawings (DXF) and the preview image (issue #45).

A bevel tooth has no flat transverse section, so a drawing shows it on surfaces
that can be laid flat without stretching, and the blank in the plane of the axes:

* **Axial section** (plane through both axes, gears in mesh): the blank outlines,
  i.e. the face (tip), root, front and back cones, the front and back faces and the
  bore.  All are straight lines in this plane, so the view is exact.  The cut through
  a single tooth is not drawn (it is not a straight line for a spiral bevel gear).
* **Back cone, developed**: the tooth outline where the generated tooth surfaces meet
  a cone square to the pitch cone (the back cone at the heel, and for spiral bevel
  gears also at the mean point and the toe), developed (rolled out flat).  A cone
  develops without stretching, so lengths and angles on it are kept: the outline is
  exact, not the Tredgold (virtual spur gear) approximation.  The development's
  centre is the back cone's apex on the gear axis; its pitch circle has the virtual
  radius ``R tan(delta)``.  Seen from outside the back cone (from the heel), tooth
  tip up.
* **Normal section at the mean point**: the tooth where the generated tooth surfaces
  meet the plane through the middle of the tooth at the mean cone distance, square to
  the tooth's middle line there (the line halfway between the flanks on the pitch cone;
  for a straight bevel gear the pitch cone's generator).  Drawn in the plane itself, so
  it is exact, with the chordal tooth thickness on the pitch cone and the chordal
  addendum as dimensions (for a gear tooth caliper; FGPG's definitions, ISO 23509-1 not
  checked).
* **Pitch cone, developed**: where the flanks cross the pitch cone, from the toe to
  the heel (the tooth traces: straight lines through the apex for a straight bevel
  gear, curves for a spiral bevel gear), developed about the apex.  Seen from outside
  the pitch cone (from the tooth tips), heel up.

For a straight bevel gear every tooth surface is a cone through the apex, so the
back cone at any cone distance shows the heel outline scaled by ``R / R_e``; only
the heel is drawn.  For a spiral bevel gear the intersection with a back cone is
found point by point: each point of a blade's meridian generates a curve of gear
points over the spheres about the apex, and the one on the back cone is found by
a fixed-point iteration on the sphere radius (the trims where a fillet cuts an
undercut flank, or two fillets meet, are solved on the back cone as well).

Curves are returned as points (fit points of splines); lands on the back cone and
the cone outlines of the pitch cone development are circular arcs, returned as arcs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from . import bevel, spiral_bevel
from .bevel import polar_azimuth, rot_z
from .bevel_blank import GEARS, BevelGearPair, SpiralBevelPair

# The blank below the root cone, as in the solids (cad.bevel_solid / cad.spiral_bevel_solid):
# straight bevel gears in dedendum angles, spiral bevel gears in dedendums (both 0.5).
BELOW_ROOT = 0.5

# Points per part of a tooth outline (fit points of the splines).
FILLET_POINTS = 40
FLANK_POINTS = 80
# Cone distances at which the tooth traces are found on the pitch cone (spiral bevel).
TRACE_POINTS = 25
# Teeth drawn on each development (tooth 0 in the middle): the gear repeats them.
TEETH_SHOWN = 3


@dataclass
class Arc:
    """Circular arc, angles in radians counter-clockwise from +x, ``start`` to ``end``."""

    centre: Tuple[float, float]
    radius: float
    start: float
    end: float

    def points(self, count: int = 24) -> np.ndarray:
        a = np.linspace(self.start, self.end, count)
        return np.stack([self.centre[0] + self.radius * np.cos(a), self.centre[1] + self.radius * np.sin(a)], -1)


@dataclass
class Curve:
    """Smooth curve through ``points`` (N x 2); a spline in the DXF."""

    points: np.ndarray


@dataclass
class Line:
    start: Tuple[float, float]
    end: Tuple[float, float]

    def points(self) -> np.ndarray:
        return np.array([self.start, self.end], dtype=float)


@dataclass
class Dimension:
    """Aligned dimension between ``start`` and ``end``, its line ``offset`` to the left of the
    direction start -> end; ``text`` is the measurement as written."""

    start: Tuple[float, float]
    end: Tuple[float, float]
    offset: float
    text: str

    def points(self) -> np.ndarray:
        a, b = np.array(self.start, dtype=float), np.array(self.end, dtype=float)
        d = (b - a) / np.linalg.norm(b - a)
        left = np.array([-d[1], d[0]]) * self.offset
        return np.array([a, b, a + left, b + left])


Entity = Union[Arc, Curve, Line, Dimension]


@dataclass
class View:
    """One view: entities on named layers, with a title that says what it shows."""

    title: str
    layers: dict = field(default_factory=dict)  # layer name -> list of entities

    def add(self, layer: str, *entities: Entity) -> None:
        self.layers.setdefault(layer, []).extend(entities)

    def bounds(self) -> Tuple[float, float, float, float]:
        pts = [_entity_points(e) for group in self.layers.values() for e in group]
        allp = np.concatenate(pts)
        return float(allp[:, 0].min()), float(allp[:, 1].min()), float(allp[:, 0].max()), float(allp[:, 1].max())


def _entity_points(entity: Entity) -> np.ndarray:
    if isinstance(entity, Curve):
        return np.asarray(entity.points, dtype=float)
    return entity.points()


# ---------------------------------------------------------------------------------------
# One gear of a pair, straight or spiral, as the views need it.
# ---------------------------------------------------------------------------------------
class DrawingGear:
    """Gear 1 or 2 of a straight (:class:`BevelGearPair`) or spiral (:class:`SpiralBevelPair`) pair."""

    def __init__(self, pair: Union[BevelGearPair, SpiralBevelPair], gear: int):
        if gear not in GEARS:
            raise ValueError(f"gear must be 1 or 2 (got {gear!r}).")
        self.pair, self.gear = pair, gear
        self.spiral = isinstance(pair, SpiralBevelPair)
        if self.spiral:
            self.model = spiral_bevel.SpiralBevelGear(pair, gear)
            self.teeth, self.delta = self.model.teeth, self.model.delta
            self.outer = pair.outer_cone_distance
            self.addendum, self.dedendum = self.model.addendum, self.model.dedendum
        else:
            self.section = bevel.tooth_section(pair, gear)
            b = self.section.blank
            self.teeth, self.delta, self.outer = b.teeth, b.pitch_angle, b.outer_cone_distance
            self.blank = b
        self.inner = self.outer - pair.face_width
        self.mean = self.outer - 0.5 * pair.face_width

    # Offsets from the pitch cone (outwards positive) along a cone square to it -----------
    def tip_offset(self, cone_distance: float) -> float:
        if self.spiral:
            return self.model.addendum_at(cone_distance)
        return self.blank.tip_offset(cone_distance)

    def root_offset(self, cone_distance: float) -> float:
        if self.spiral:
            return -self.model.dedendum_at(cone_distance)
        return cone_distance * math.tan(self.blank.root_angle - self.delta)

    def low_offset(self, cone_distance: float) -> float:
        """Where the front and back cones of the blank end, below the root cone."""

        if self.spiral:
            return -(1 + BELOW_ROOT) * self.model.dedendum_at(cone_distance)
        polar = self.blank.root_angle - BELOW_ROOT * self.blank.dedendum_angle
        return cone_distance * math.tan(polar - self.delta)

    def axial(self, cone_distance: float, offset: float) -> Tuple[float, float]:
        """``(r, z)`` (radius, axial distance from the apex) of the point ``offset`` off the
        pitch cone on the cone square to it at ``cone_distance``."""

        d = self.delta
        return (cone_distance * math.sin(d) + offset * math.cos(d),
                cone_distance * math.cos(d) - offset * math.sin(d))

    def blank_outline(self, bore: float = 0.0) -> List[Tuple[float, float]]:
        """Axial half section of the gear: bore at the front face, front face, front cone,
        face cone, back cone, back face, bore at the back face (``(r, z)``)."""

        r_i, r_e = self.inner, self.outer
        front_low, back_low = self.axial(r_i, self.low_offset(r_i)), self.axial(r_e, self.low_offset(r_e))
        if not bore / 2 < front_low[0]:
            raise ValueError(f"Gear {self.gear}: the bore ({bore:g} mm) must be smaller than the front face "
                             f"(diameter {2 * front_low[0]:.4f} mm).")
        return [(bore / 2, front_low[1]), front_low, self.axial(r_i, self.tip_offset(r_i)),
                self.axial(r_e, self.tip_offset(r_e)), back_low, (bore / 2, back_low[1])]

    def root_line(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        return (self.axial(self.inner, self.root_offset(self.inner)),
                self.axial(self.outer, self.root_offset(self.outer)))

    def pitch_line(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """The pitch cone's generator from the apex to the back cone."""

        return (0.0, 0.0), self.axial(self.outer, 0.0)

    # Back cone ----------------------------------------------------------------------------
    def back_cone_tooth(self, cone_distance: float) -> "BackConeTooth":
        if self.spiral:
            return _spiral_back_cone(self, cone_distance)
        return _straight_back_cone(self, cone_distance)

    # Normal section -----------------------------------------------------------------------
    def normal_section(self) -> "NormalSection":
        """Tooth 0 in the plane square to its middle line at the mean point (see :class:`NormalSection`)."""

        return _spiral_normal_section(self) if self.spiral else _straight_normal_section(self)

    # Pitch cone ---------------------------------------------------------------------------
    def tooth_traces(self, count: int = TRACE_POINTS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cone distances and the azimuths of tooth 0's lower and upper flank on the pitch cone."""

        radii = np.linspace(self.inner, self.outer, count)
        if not self.spiral:
            half = self.section.half_thickness(self.delta)
            return radii, np.full(count, -half), np.full(count, half)
        low, high = [], []
        for radius in radii:
            lo, hi = self.model.section(float(radius)).half_widths(self.delta)
            low.append(lo)
            high.append(hi)
        return radii, np.array(low), np.array(high)


# ---------------------------------------------------------------------------------------
# The tooth on a back cone
# ---------------------------------------------------------------------------------------
@dataclass
class BackConeTooth:
    """Tooth 0 on the cone square to the pitch cone at ``cone_distance``, developed.

    ``parts``: ``[(role, side, points)]`` from the middle of the space below to the
    middle of the space above (rising azimuth), each ``points`` an array of
    ``(phi, t)``: azimuth about the gear axis and offset from the pitch cone along the
    back cone's generator (outwards positive).  ``virtual_radius`` ``= R tan(delta)``
    is the slant distance from the back cone's apex to the pitch circle.
    """

    gear: int
    teeth: int
    delta: float
    cone_distance: float
    parts: List[Tuple[str, Optional[str], np.ndarray]]

    @property
    def virtual_radius(self) -> float:
        return self.cone_distance * math.tan(self.delta)

    @property
    def developed_pitch(self) -> float:
        """Angle between neighbouring teeth on the development."""

        return 2 * math.pi * math.cos(self.delta) / self.teeth

    def _flanks_at_pitch(self) -> List[float]:
        """Azimuths where the two flanks of tooth 0 cross the pitch circle (``t = 0``)."""

        out = []
        for role, _, p in self.parts:
            if role == "flank":
                p = p[np.argsort(p[:, 1])]
                out.append(float(CubicSpline(p[:, 1], p[:, 0])(0.0)))
        return out

    @property
    def centre_azimuth(self) -> float:
        """Azimuth of the middle of tooth 0 on the pitch circle (``t = 0``) of this back cone."""

        return 0.5 * sum(self._flanks_at_pitch())

    @property
    def pitch_thickness(self) -> float:
        """Tooth thickness on the developed pitch circle, as an angle (times ``virtual_radius``: mm)."""

        low, high = self._flanks_at_pitch()
        return abs(high - low) * math.cos(self.delta)

    def developed(self, phi_t: np.ndarray, turn: float = 0.0) -> np.ndarray:
        """Development of ``(phi, t)`` points, the back cone's apex at the origin, tooth 0 up,
        seen from outside the back cone (positive azimuth to the left); ``turn`` adds a
        turn about the apex (developed angle)."""

        s = self.virtual_radius + phi_t[:, 1]
        psi = phi_t[:, 0] * math.cos(self.delta) + turn
        return np.stack([-s * np.sin(psi), s * np.cos(psi)], -1)

    def point_3d(self, phi_t: np.ndarray) -> np.ndarray:
        """Gear-frame points (apex at the origin, axis +z) of ``(phi, t)`` points."""

        r = np.hypot(self.cone_distance, phi_t[:, 1])
        theta = self.delta + np.arctan2(phi_t[:, 1], self.cone_distance)
        phi = phi_t[:, 0]
        return r[:, None] * np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi),
                                      np.cos(theta)], -1)


def _phi_t(points: np.ndarray, delta: float, cone_distance: float) -> np.ndarray:
    """``(phi, t)`` of gear points that lie on the back cone at ``cone_distance``."""

    theta, phi = polar_azimuth(points / np.linalg.norm(points, axis=-1)[..., None])
    r = np.linalg.norm(points, axis=-1)
    return np.stack([phi, r * np.sin(theta - delta)], -1)


def _straight_back_cone(gear: DrawingGear, cone_distance: float) -> BackConeTooth:
    # The tooth surfaces are cones through the apex: a unit-sphere point at polar angle
    # theta lies on the back cone at the distance R / cos(theta - delta) from the apex.
    out = []
    tooth = gear.section
    if gear.blank.tip_tilt is not None:  # the tip's polar angle changes along the face
        tooth = bevel.tooth_section(gear.pair, gear.gear, gear.blank.tip_polar_at(cone_distance))
    for role, side, units in tooth.outline(land_count=2, fillet_count=FILLET_POINTS,
                                                  flank_count=FLANK_POINTS):
        theta, _ = polar_azimuth(units)
        points = units * (cone_distance / np.cos(theta - gear.delta))[:, None]
        out.append((role, side, _phi_t(points, gear.delta, cone_distance)))
    return BackConeTooth(gear.gear, gear.teeth, gear.delta, cone_distance, out)


def _on_back_cone(model: spiral_bevel.SpiralBevelGear, blade, meridian, offset: float,
                  cone_distance: float) -> np.ndarray:
    """Gear points generated by ``meridian`` points of ``blade`` that lie on the back cone.

    Each meridian point generates one gear point per sphere radius ``R``; the back cone
    holds the one with ``R cos(theta - delta) = R_c``.  ``theta`` changes slowly with
    ``R``, so ``R <- R_c / cos(theta(R) - delta)`` converges in a few steps.
    ``meridian`` is the tuple of meridian arrays, or a function of the blade on a sphere
    (``blades_at``) that gives them, for the edge round of a tapered-depth tooth (it
    changes from sphere to sphere).
    """

    if callable(meridian):
        # One point at a time: each sphere has its own blade.
        index = [b.material for b in model.blades].index(blade.material)
        count = np.atleast_1d(meridian(blade)[0]).size
        out = []
        for k in range(count):
            radius = float(cone_distance)
            for _ in range(60):
                here = model.blades_at(radius)[index]
                point = model.generate(here, tuple(np.atleast_1d(v)[k:k + 1] for v in meridian(here)), radius)[0]
                theta, _ = polar_azimuth(point / radius)
                new = float(cone_distance / math.cos(float(theta) - model.delta))
                done = abs(new - radius) < 1e-13 * cone_distance
                radius = new
                if done:
                    break
            else:  # pragma: no cover - the step contracts by about (h/R)^2
                raise RuntimeError("the back cone point did not converge.")
            here = model.blades_at(radius)[index]
            out.append(model.generate(here, tuple(np.atleast_1d(v)[k:k + 1] for v in meridian(here)), radius)[0])
        return np.einsum("ij,...j->...i", rot_z(offset), np.array(out))
    count = np.atleast_1d(meridian[0]).size
    radius = np.full(count, float(cone_distance))
    for _ in range(60):
        points = model.generate(blade, meridian, radius)
        theta, _ = polar_azimuth(points / radius[:, None])
        new = cone_distance / np.cos(theta - model.delta)
        done = np.max(np.abs(new - radius)) < 1e-13 * cone_distance
        radius = new
        if done:
            break
    else:  # pragma: no cover - the step contracts by about (h/R)^2
        raise RuntimeError("the back cone point did not converge.")
    points = model.generate(blade, meridian, radius)
    return np.einsum("ij,...j->...i", rot_z(offset), points)


def _solve_on_back_cone(gear: DrawingGear, cone_distance: float, polar_of) -> float:
    """Sphere radius ``R`` where a point that ``polar_of(section)`` locates on each sphere
    lies on the back cone: ``R cos(theta(R) - delta) = R_c``."""

    model = gear.model
    reach = max(model.addendum_at(cone_distance), model.dedendum_at(cone_distance))
    top = math.hypot(cone_distance, 1.5 * reach)

    def gap(radius: float) -> float:
        return radius * math.cos(polar_of(model.section(radius)) - gear.delta) - cone_distance

    return brentq(gap, cone_distance, top, xtol=1e-12 * cone_distance)


def _spiral_back_cone(gear: DrawingGear, cone_distance: float) -> BackConeTooth:
    model, delta = gear.model, gear.delta
    tip_r = math.hypot(cone_distance, model.addendum_at(cone_distance))
    root_r = math.hypot(cone_distance, model.dedendum_at(cone_distance))
    at_tip = model.section(tip_r)
    probes = [model.section(r) for r in (cone_distance, root_r, tip_r)]

    def ranges(name: str):
        """Fillet and flank parameter ranges of side ``name`` on the back cone, and its offset
        (a flank start of ``None``: where the round ends on the back cone)."""

        tip_side = getattr(at_tip, name)
        fillet, flank_start = (0.0, 1.0), None
        if any(getattr(s, name).undercut for s in probes):
            # The crossing of fillet and flank, solved on the back cone.
            def crossing(section):
                side = getattr(section, name)
                return float(polar_azimuth(section.flank_points(side, side.flank[0]))[0][0])

            radius = _solve_on_back_cone(gear, cone_distance, crossing)
            side = getattr(model.section(radius), name)
            fillet, flank_start = (fillet[0], side.fillet[1]), side.flank[0]
        return tip_side, fillet, (flank_start, tip_side.flank[1])

    lower, low_fillet, low_flank = ranges("lower")
    upper, up_fillet, up_flank = ranges("upper")
    meet = any(s.fillets_meet for s in probes)
    if meet:
        # The two fillets of a space cross above the root cone: solve the crease on the back cone.
        def crease(section):
            if not section.fillets_meet:
                return section.root
            return float(polar_azimuth(section.fillet_points(section.lower, section.lower.fillet[0]))[0][0])

        radius = _solve_on_back_cone(gear, cone_distance, crease)
        section = model.section(radius)
        if section.fillets_meet:
            low_fillet = (section.lower.fillet[0], low_fillet[1])
            up_fillet = (section.upper.fillet[0], up_fillet[1])
        else:
            meet = False

    def side_points(side, fillet, flank) -> List[Tuple[str, np.ndarray]]:
        blade = side.blade
        out = []
        start = flank[0]
        if fillet[1] > fillet[0]:
            u = np.linspace(fillet[0], fillet[1], FILLET_POINTS)
            meridian = (lambda b, u=u: b.round_meridian(u)) if model.tapered else blade.round_meridian(u)
            fillet_points = _on_back_cone(model, blade, meridian, side.offset, cone_distance)
            out.append(("root_fillet", fillet_points))
            if start is None:
                # The flank starts where the round ends: its blade there (tapered depth: the
                # blade of the sphere through that point).
                end_radius = float(np.linalg.norm(fillet_points[-1]))
                index = [b.material for b in model.blades].index(blade.material)
                start = model.blades_at(end_radius)[index].flank_start
        if start is None:
            start = blade.flank_start
        meridian = blade.flank_meridian(np.linspace(start, flank[1], FLANK_POINTS))
        out.append(("flank", _on_back_cone(model, blade, meridian, side.offset, cone_distance)))
        return [(role, _phi_t(points, delta, cone_distance)) for role, points in out]

    low_parts = side_points(lower, low_fillet, low_flank)
    up_parts = side_points(upper, up_fillet, up_flank)
    name_low = spiral_bevel.SpiralBevelGear.side(lower.blade)
    name_up = spiral_bevel.SpiralBevelGear.side(upper.blade)
    z = gear.teeth
    pitch = 2 * math.pi / z
    low_root, up_root = float(low_parts[0][1][0, 0]), float(up_parts[0][1][0, 0])
    t_root = float(low_parts[0][1][0, 1])
    t_tip = model.addendum_at(cone_distance)
    out: List[Tuple[str, Optional[str], np.ndarray]] = []
    if not meet:
        middle = 0.5 * (low_root + up_root - pitch)
        out.append(("bottom_land", name_low, np.array([[middle, t_root], [low_root, t_root]])))
    out += [(role, name_low, pts) for role, pts in low_parts]
    out.append(("top_land", None, np.array([[low_parts[-1][1][-1, 0], t_tip], [up_parts[-1][1][-1, 0], t_tip]])))
    out += [(role, name_up, pts[::-1]) for role, pts in reversed(up_parts)]
    if not meet:
        out.append(("bottom_land", name_up, np.array([[up_root, t_root], [middle + pitch, t_root]])))
    return BackConeTooth(gear.gear, z, delta, cone_distance, out)


# ---------------------------------------------------------------------------------------
# The normal section at the mean point
# ---------------------------------------------------------------------------------------
@dataclass
class NormalSection:
    """Tooth 0 in the plane through its middle at the mean cone distance, square to its middle line.

    ``origin`` is the middle of the tooth on the pitch cone at ``cone_distance`` (gear frame),
    ``along`` the unit tangent of the tooth's middle line there (the plane's normal),
    ``height`` the outward normal of the pitch cone and ``across`` ``along x height``
    (towards rising azimuth).  ``parts`` as for :class:`BackConeTooth`, with points
    ``(w, h)``: ``w`` along ``across``, ``h`` along ``height`` from ``origin``.  ``chord``
    holds the two points where the flanks cross the pitch cone, ``tip`` the point of the top
    land on the perpendicular to the chord through its middle.

    The plane is turned by the spiral angle, so across the tooth it reaches cone distances
    up to about half a pitch times sin(beta) from ``cone_distance``: with a narrow face it
    leaves the face width (``inner`` to ``outer``, bounded by the front and back cones square
    to the pitch cone, where a point's cone distance is ``R cos(theta - delta)``).  The parts
    are the tooth surfaces continued there; :meth:`beyond_face` tells which points lie
    beyond the face, and the chordal values are :attr:`measurable` only if the chord's ends
    and the tip are on the face.
    """

    gear: int
    teeth: int
    cone_distance: float
    spiral_angle: float
    origin: np.ndarray
    along: np.ndarray
    across: np.ndarray
    height: np.ndarray
    parts: List[Tuple[str, Optional[str], np.ndarray]]
    chord: Tuple[np.ndarray, np.ndarray]
    tip: np.ndarray
    delta: float = 0.0          # pitch angle
    inner: float = 0.0          # cone distance of the toe (front cone)
    outer: float = math.inf     # cone distance of the heel (back cone)

    def face_distance(self, wh: np.ndarray) -> np.ndarray:
        """Cone distance ``R cos(theta - delta)`` of plane points: where the cone square to the
        pitch cone through each point meets the pitch cone."""

        points = self.point_3d(wh)
        radius = np.linalg.norm(points, axis=1)
        theta = np.arccos(np.clip(points[:, 2] / radius, -1.0, 1.0))
        return radius * np.cos(theta - self.delta)

    def beyond_face(self, wh: np.ndarray, tolerance: float = 1e-9) -> np.ndarray:
        """Which plane points lie beyond the face width (toe or heel side)."""

        c = self.face_distance(wh)
        return (c < self.inner - tolerance) | (c > self.outer + tolerance)

    @property
    def complete(self) -> bool:
        """Whether the whole outline lies on the face width."""

        return not any(self.beyond_face(wh).any() for _, _, wh in self.parts)

    @property
    def measurable(self) -> bool:
        """Whether the chord's ends and the tip lie on the face width, so that a caliper can
        take the chordal thickness at the chordal addendum in this plane."""

        return not self.beyond_face(np.array([self.chord[0], self.chord[1], self.tip])).any()

    def runs(self, wh: np.ndarray) -> List[Tuple[bool, np.ndarray]]:
        """``wh`` split where it crosses the front or back cone: ``(beyond, points)`` runs, the
        crossing points found on the segment between two outline points (the outline's spline
        differs from it there by well under 0.1 um at these point spacings) and shared by
        neighbouring runs."""

        wh = np.asarray(wh, dtype=float)
        out = self.beyond_face(wh, tolerance=0.0)
        runs, start = [], 0
        for i in range(1, len(wh)):
            if out[i] == out[i - 1]:
                continue
            a, b = wh[i - 1], wh[i]
            c = self.face_distance(np.array([a, b]))
            limit = self.inner if (c < self.inner).any() else self.outer

            def gap(t: float, a=a, b=b, limit=limit) -> float:
                return float(self.face_distance((a + t * (b - a))[None, :])[0] - limit)

            t = brentq(gap, 0.0, 1.0, xtol=1e-15)
            cross = a + t * (b - a)
            runs.append((bool(out[i - 1]), np.vstack([wh[start:i], cross])))
            wh = np.vstack([wh[:i], cross, wh[i:]])
            out = np.insert(out, i, out[i])
            start = i
        runs.append((bool(out[-1]), wh[start:]))
        return [(beyond, pts) for beyond, pts in runs if len(pts) >= 2]

    @property
    def chordal_thickness(self) -> float:
        """Chord between the two flanks on the pitch cone (mm)."""

        return float(np.linalg.norm(self.chord[1] - self.chord[0]))

    @property
    def chord_middle(self) -> np.ndarray:
        return 0.5 * (self.chord[0] + self.chord[1])

    @property
    def chordal_addendum(self) -> float:
        """From the middle of the chord to the top land, square to the chord (mm): the depth at
        which a gear tooth caliper measures :attr:`chordal_thickness`."""

        return float(np.linalg.norm(self.tip - self.chord_middle))

    @property
    def top_land(self) -> float:
        """Width of the top land in this plane (chord between its ends, mm)."""

        land = next(p for role, _, p in self.parts if role == "top_land")
        return float(np.linalg.norm(land[-1] - land[0]))

    def to_plane(self, points: np.ndarray) -> np.ndarray:
        d = np.asarray(points, dtype=float) - self.origin
        return np.stack([d @ self.across, d @ self.height], -1)

    def point_3d(self, wh: np.ndarray) -> np.ndarray:
        wh = np.atleast_2d(wh)
        return self.origin + wh[:, :1] * self.across + wh[:, 1:2] * self.height


def _normal_frame(gear: DrawingGear):
    """Origin, middle-line tangent, across and height directions and the spiral angle there."""

    r_m, d = gear.mean, gear.delta
    origin = r_m * np.array([math.sin(d), 0.0, math.cos(d)])
    generator = origin / r_m
    height = np.array([math.cos(d), 0.0, -math.sin(d)])
    if gear.spiral:
        eps = 1e-4 * r_m
        ends = spiral_bevel.tooth_line(gear.model, [r_m - eps, r_m + eps])
        along = ends[1] - ends[0]
        along = along - (along @ height) * height  # in the tangent plane (to rounding)
        along /= np.linalg.norm(along)
    else:
        along = generator
    across = np.cross(along, height)
    across /= np.linalg.norm(across)
    # atan2 rather than acos: exact for a straight tooth (0) and accurate for small angles.
    angle = math.atan2(float(np.linalg.norm(np.cross(along, generator))), abs(float(along @ generator)))
    return origin, along, across, height, angle


def _cone_point(origin, across, height, w: float, polar_of, start: float) -> np.ndarray:
    """The point ``origin + w across + h height`` on the cone ``polar = polar_of(|X|)`` (``h``
    near ``start``)."""

    def gap(h: float) -> float:
        x = origin + w * across + h * height
        r = float(np.linalg.norm(x))
        return float(polar_azimuth(x / r)[0]) - polar_of(r)

    step = 0.05 * max(abs(start), 1.0)
    lo, hi = start - step, start + step
    for _ in range(60):
        if gap(lo) * gap(hi) <= 0:
            break
        lo, hi = lo - step, hi + step
    else:  # pragma: no cover - the cone always crosses the plane near the tooth
        raise RuntimeError("no point of the cone in the normal section.")
    h = brentq(gap, lo, hi, xtol=1e-14)
    return origin + w * across + h * height


def _land(origin, across, height, start: np.ndarray, end: np.ndarray, polar_of, count: int = 24) -> np.ndarray:
    """Points of a land (on the cone ``polar_of``) in the normal section between two of its points."""

    first, last = (float((p - origin) @ across) for p in (start, end))
    near = float((start - origin) @ height)
    inside = [_cone_point(origin, across, height, float(w), polar_of, near)
              for w in np.linspace(first, last, count)[1:-1]]
    return np.array([start, *inside, end])


def _straight_normal_section(gear: DrawingGear) -> NormalSection:
    origin, along, across, height, beta = _normal_frame(gear)
    level = float(origin @ along)
    parts = []
    tooth, tip_polar = gear.section, gear.blank.tip_polar
    if gear.blank.tip_tilt is not None:
        # Where the flanks meet the tip cone in this plane: polar angle and distance from the
        # apex of that point depend on each other only slightly.
        polar = gear.blank.tip_polar_at(gear.mean)
        for _ in range(20):
            tooth = bevel.tooth_section(gear.pair, gear.gear, polar)
            end = tooth.flank_points(np.array([tooth.flank_rolls[1]]))[0]
            before, polar = polar, tip_polar(level / float(end @ along))
            if abs(polar - before) < 1e-15:
                break
    for role, side, units in tooth.outline(land_count=24, fillet_count=FILLET_POINTS,
                                                  flank_count=FLANK_POINTS):
        points = units * (level / (units @ along))[:, None]  # every tooth surface is a cone through the apex
        if role == "top_land" and gear.blank.tip_tilt is not None:
            points = _land(origin, across, height, points[0], points[-1], tip_polar)
        parts.append((role, side, np.stack([(points - origin) @ across, (points - origin) @ height], -1)))
    half = gear.section.half_thickness(gear.delta)
    chord = []
    for phi in (-half, half):
        unit = np.array([math.sin(gear.delta) * math.cos(phi), math.sin(gear.delta) * math.sin(phi),
                         math.cos(gear.delta)])
        point = unit * level / (unit @ along)
        chord.append(np.array([(point - origin) @ across, (point - origin) @ height]))
    section = NormalSection(gear.gear, gear.teeth, gear.mean, beta, origin, along, across, height, parts,
                            (chord[0], chord[1]), np.zeros(2), gear.delta, gear.inner, gear.outer)
    section.tip = _tip_on_centre_line(section, tip_polar)
    return section


def _tip_on_centre_line(section: NormalSection, face_polar) -> np.ndarray:
    """The top land's point on the perpendicular to the chord through its middle (2D)."""

    a, b = section.chord
    d = (b - a) / np.linalg.norm(b - a)
    up = np.array([-d[1], d[0]])
    if up[1] < 0:
        up = -up
    middle = section.chord_middle

    def gap(lam: float) -> float:
        x = section.point_3d(middle + lam * up)[0]
        r = float(np.linalg.norm(x))
        return float(polar_azimuth(x / r)[0]) - face_polar(r)

    hi = 0.1
    while gap(hi) < 0:
        hi *= 2
    return middle + brentq(gap, 0.0, hi, xtol=1e-14) * up


# Points per curve in the search for the crossing of a root fillet and an undercut flank.
JUNCTION_POINTS = 400


def _crossing_2d(fa, span_a, fb, span_b, skip: int = 0, count: int = 80, junction: bool = True,
                 guess: Optional[Tuple[float, float]] = None) -> Optional[Tuple[float, float]]:
    """First crossing of two plane curves (``f(params) -> points``), as parameters ``(u_a, u_b)``,
    or ``None``.  ``span_a`` runs towards a junction of the curves and ``span_b`` away from it;
    ``skip`` segments next to it are left out (the curves meet there by construction).  With
    a ``junction`` the points are closer together toward it: where undercut begins the crossing
    lies next to it."""

    if junction:
        s = np.linspace(0.0, 1.0, JUNCTION_POINTS) ** 2
        ua, ub = (span_a[1] - (span_a[1] - span_a[0]) * s)[::-1], span_b[0] + (span_b[1] - span_b[0]) * s
    else:
        ua, ub = np.linspace(*span_a, count), np.linspace(*span_b, count)
    a, b = fa(ua), fb(ub)
    hit = None
    for i in range(len(a) - 1 - skip):
        p, r = a[i], a[i + 1] - a[i]
        q, d = b[skip:-1], b[skip + 1:] - b[skip:-1]
        denom = r[0] * d[:, 1] - r[1] * d[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((q[:, 0] - p[0]) * d[:, 1] - (q[:, 1] - p[1]) * d[:, 0]) / denom
            u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / denom
        ok = (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
        if skip == 0 and junction and i == len(a) - 2:
            ok[0] = False  # the shared end itself is no crossing
        hits = np.nonzero(ok)[0]
        if len(hits):
            j = int(hits[0])
            hit = (ua[i] + t[j] * (ua[i + 1] - ua[i]), ub[skip + j] + u[j] * (ub[skip + j + 1] - ub[skip + j]))
            break
    if hit is None:
        if guess is None:
            return None
        hit = guess  # a crossing too near the junction for the polylines: start from a nearby one
    # Newton steps on both parameters (the curves are smooth).
    x = np.array(hit, dtype=float)
    h = 1e-7
    for _ in range(30):
        g = fa(x[0])[0] - fb(x[1])[0]
        jac = np.column_stack([(fa(x[0] + h)[0] - fa(x[0] - h)[0]) / (2 * h),
                               -(fb(x[1] + h)[0] - fb(x[1] - h)[0]) / (2 * h)])
        step = np.linalg.solve(jac, g)
        x -= step
        if np.max(np.abs(step)) < 1e-14:
            break
    return float(x[0]), float(x[1])


def _on_plane(model: spiral_bevel.SpiralBevelGear, blade, meridian, offset: float, origin: np.ndarray,
              along: np.ndarray, start: float) -> np.ndarray:
    """Gear points generated by ``meridian`` points of ``blade`` that lie on the plane through
    ``origin`` square to ``along``: each meridian point generates one gear point per sphere
    radius ``R``; the secant method finds the ``R`` on the plane.  ``meridian`` may be a
    function of the blade (tapered depth), as for :func:`_on_back_cone`."""

    turn = rot_z(offset)

    def points_at(radius, k=None):
        if callable(meridian):
            index = [b.material for b in model.blades].index(blade.material)
            here = model.blades_at(float(radius))[index]
            m = tuple(np.atleast_1d(v)[k:k + 1] for v in meridian(here))
            return np.einsum("ij,...j->...i", turn, model.generate(here, m, float(radius)))[0]
        return np.einsum("ij,...j->...i", turn, model.generate(blade, meridian, radius))

    def solve(level_of, r0):
        r1 = r0 + 0.01 * start
        f0, f1 = level_of(r0), level_of(r1)
        for _ in range(100):
            with np.errstate(divide="ignore", invalid="ignore"):
                step = np.where(f1 != f0, f1 * (r1 - r0) / (f1 - f0), 0.0)
            r0, f0 = r1, f1
            r1 = r1 - step
            f1 = level_of(r1)
            if np.max(np.abs(step)) < 1e-13 * start:
                return r1
        raise RuntimeError("the normal section point did not converge.")  # pragma: no cover

    if callable(meridian):
        count = np.atleast_1d(meridian(blade)[0]).size
        out = []
        for k in range(count):
            radius = solve(lambda r, k=k: float((points_at(r, k) - origin) @ along), float(start))
            out.append(points_at(radius, k))
        return np.array(out)
    count = np.atleast_1d(meridian[0]).size
    radius = solve(lambda r: (points_at(r) - origin) @ along, np.full(count, float(start)))
    return points_at(radius)


def _spiral_normal_section(gear: DrawingGear) -> NormalSection:
    model, delta, r_m = gear.model, gear.delta, gear.mean
    origin, along, across, height, beta = _normal_frame(gear)
    reach = 0.45 * gear.pair.face_width

    def plane_radius(point_of) -> float:
        """Sphere radius where a point that ``point_of(section)`` locates (unit vector) lies on the plane."""

        def gap(radius: float) -> float:
            return float((radius * point_of(model.section(radius)) - origin) @ along)

        # The plane is turned by the spiral angle, so across the tooth it reaches spheres up to
        # about half a pitch times sin(beta) from R_m, whatever the face width: widen the
        # bracket until it holds the root (the tooth surfaces continue beyond the face width).
        span = reach
        while True:
            low, high = r_m - span, r_m + span
            if gap(low) * gap(high) <= 0.0:
                return brentq(gap, low, high, xtol=1e-12 * r_m)
            if span >= 0.5 * r_m:
                raise RuntimeError("the normal section does not reach the tooth.")  # pragma: no cover
            span = min(2.0 * span, 0.5 * r_m)

    def to_plane(points):
        d = points - origin
        return np.stack([d @ across, d @ height], -1)

    pitch = 2 * math.pi / gear.teeth
    index_of = {b.material: k for k, b in enumerate(model.blades)}

    def fillet_curve(side, offset):
        """``t -> plane points`` of the side's edge round (tapered depth: each sphere's round)."""

        blade = side.blade

        def f(t):
            t = np.atleast_1d(np.asarray(t, dtype=float))
            meridian = (lambda b, t=t: b.round_meridian(t)) if model.tapered else blade.round_meridian(t)
            return to_plane(_on_plane(model, blade, meridian, offset, origin, along, r_m))
        return f

    def flank_curve(side):
        blade = side.blade

        def f(z):
            z = np.atleast_1d(np.asarray(z, dtype=float))
            return to_plane(_on_plane(model, blade, blade.flank_meridian(z), side.offset, origin, along, r_m))
        return f

    def flank_start(side):
        """Where the flank starts in the plane if nothing trims it: the end of the round."""

        if not model.tapered:
            return side.blade.flank_start
        end = fillet_curve(side, side.offset)(1.0)[0]
        radius = float(np.linalg.norm(origin + end[0] * across + end[1] * height))
        return model.blades_at(radius)[index_of[side.blade.material]].flank_start

    def ranges(name: str):
        def tip_point(section):
            side = getattr(section, name)
            return section.flank_points(side, side.flank[1])[0]

        side = getattr(model.section(plane_radius(tip_point)), name)
        top, start = side.flank[1], flank_start(side)
        # An undercut flank: the round's surface cuts the flank's, so their curves in the plane
        # cross.  Near the junction the polylines cannot show it: the sphere through the
        # junction's point tells, and its crossing starts the Newton steps.
        end = flank_curve(side)(start)[0]
        near = getattr(model.section(float(np.linalg.norm(origin + end[0] * across + end[1] * height))), name)
        guess = (near.fillet[1], near.flank[0]) if near.undercut else None
        hit = _crossing_2d(fillet_curve(side, side.offset), (0.0, 1.0), flank_curve(side), (start, top), guess=guess)
        if hit is not None:
            return side, (0.0, hit[0]), (hit[1], top)
        return side, (0.0, 1.0), (start, top)

    lower, low_fillet, low_flank = ranges("lower")
    upper, up_fillet, up_flank = ranges("upper")
    # The space's two fillets may cross above the root cone (no bottom land): the crease.
    below = fillet_curve(upper, upper.offset - pitch)
    hit = _crossing_2d(fillet_curve(lower, lower.offset), (0.0, low_fillet[1]), below, (0.0, up_fillet[1]),
                       junction=False)
    meet = hit is not None
    if meet:
        low_fillet, up_fillet = (hit[0], low_fillet[1]), (hit[1], up_fillet[1])

    def side_points(side, fillet, flank):
        out = []
        if fillet[1] > fillet[0]:
            out.append(("root_fillet", fillet_curve(side, side.offset)(np.linspace(fillet[0], fillet[1], FILLET_POINTS))))
        out.append(("flank", flank_curve(side)(np.linspace(flank[0], flank[1], FLANK_POINTS))))
        return [(role, origin + pts[:, :1] * across + pts[:, 1:2] * height) for role, pts in out]

    low_parts, up_parts = side_points(lower, low_fillet, low_flank), side_points(upper, up_fillet, up_flank)
    name_low = spiral_bevel.SpiralBevelGear.side(lower.blade)
    name_up = spiral_bevel.SpiralBevelGear.side(upper.blade)

    def land(a3, b3, polar_of):
        return _land(origin, across, height, a3, b3, polar_of)

    def bottom(fillet_start, toward):
        """The bottom land from the fillet's start to the middle of the space (as on the sphere
        through the fillet's start)."""

        radius = float(np.linalg.norm(fillet_start))
        section = model.section(radius)
        low_root, up_root = section._root_azimuths()
        middle = 0.5 * (low_root + up_root) + (0.0 if toward < 0 else pitch)
        w0 = float((fillet_start - origin) @ across)
        h0 = float((fillet_start - origin) @ height)

        def azimuth_gap(w: float) -> float:
            x = _cone_point(origin, across, height, w, model.root_polar, h0)
            return float(polar_azimuth(x / np.linalg.norm(x))[1]) - middle

        w1 = w0 + toward * 0.5 * radius * math.sin(delta) * pitch
        w_end = brentq(azimuth_gap, w0, w1, xtol=1e-13) if azimuth_gap(w0) * azimuth_gap(w1) < 0 else w1
        w_end = float(w_end)
        return land(_cone_point(origin, across, height, w_end, model.root_polar, h0), fillet_start, model.root_polar)

    parts: List[Tuple[str, Optional[str], np.ndarray]] = []
    if not meet:
        parts.append(("bottom_land", name_low, to_plane(bottom(low_parts[0][1][0], -1.0))))
    parts += [(role, name_low, to_plane(pts)) for role, pts in low_parts]
    parts.append(("top_land", None, to_plane(land(low_parts[-1][1][-1], up_parts[-1][1][-1], model.face_polar))))
    parts += [(role, name_up, to_plane(pts)[::-1]) for role, pts in reversed(up_parts)]
    if not meet:
        parts.append(("bottom_land", name_up, to_plane(bottom(up_parts[0][1][0], 1.0))[::-1]))

    chord = []
    for name in ("lower", "upper"):
        def on_pitch(section, name=name):
            phi = section.azimuth(getattr(section, name), delta)
            return np.array([math.sin(delta) * math.cos(phi), math.sin(delta) * math.sin(phi), math.cos(delta)])

        radius = plane_radius(on_pitch)
        point = radius * on_pitch(model.section(radius))
        chord.append(to_plane(point))
    section = NormalSection(gear.gear, gear.teeth, r_m, beta, origin, along, across, height, parts,
                            (chord[0], chord[1]), np.zeros(2), delta, gear.inner, gear.outer)
    section.tip = _tip_on_centre_line(section, model.face_polar)
    return section


# ---------------------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------------------
GEAR_LAYER = "BEVEL_{}"           # outlines of gear n
ROOT_LAYER = "BEVEL_ROOT_{}"      # root cone lines in the axial section
REFERENCE_LAYER = "REFERENCE"     # axes, pitch cones, pitch circles of the developments
TEXT_LAYER = "TEXT"


def _rotate(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def axial_view(gears: Sequence[DrawingGear], bores: Sequence[float] = (0.0, 0.0)) -> View:
    """Both gears in mesh in the plane of their axes, apex at the origin: gear 1's axis along
    +x (its body to the right of the apex), gear 2's at the shaft angle from it."""

    g1, g2 = gears
    sigma = g1.delta + g2.delta
    a1, n1 = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    a2 = np.array([math.cos(sigma), math.sin(sigma)])
    n2 = np.array([math.sin(sigma), -math.cos(sigma)])
    view = View("Axial section through both axes, gears in mesh: blank outlines (face, root, front "
                "and back cones, faces, bore) - exact")
    for gear, axis, normal, bore in ((g1, a1, n1, bores[0]), (g2, a2, n2, bores[1])):
        outline = gear.blank_outline(bore)
        layer, root_layer = GEAR_LAYER.format(gear.gear), ROOT_LAYER.format(gear.gear)
        for sign in (1.0, -1.0):
            def place(rz, sign=sign, axis=axis, normal=normal):
                return tuple(rz[1] * axis + sign * rz[0] * normal)

            pts = [place(p) for p in outline]
            segments = list(zip(pts[:-1], pts[1:], strict=True))
            if bore > 0:
                segments.append((pts[-1], pts[0]))
            view.add(layer, *(Line(p, q) for p, q in segments))
            root = gear.root_line()
            view.add(root_layer, Line(place(root[0]), place(root[1])))
            pitch = gear.pitch_line()
            view.add(REFERENCE_LAYER, Line(place(pitch[0]), place(pitch[1])))
        far = max(p[1] for p in outline) * 1.1
        view.add(REFERENCE_LAYER, Line((0.0, 0.0), tuple(far * axis)))
    return view


def back_cone_view(gear: DrawingGear, cone_distance: float, name: str, teeth: int = TEETH_SHOWN) -> View:
    """``teeth`` teeth of ``gear`` (tooth 0 in the middle) on the back cone at ``cone_distance``,
    developed (see the module's description)."""

    tooth = gear.back_cone_tooth(cone_distance)
    layer = GEAR_LAYER.format(gear.gear)
    view = View(f"Gear {gear.gear}, {name}: tooth outline on the back cone at R = {cone_distance:.4f} mm "
                f"(square to the pitch cone), developed - exact; virtual pitch radius "
                f"{tooth.virtual_radius:.4f} mm, seen from outside, tip up")
    step = tooth.developed_pitch
    shown = [k - (teeth - 1) // 2 for k in range(min(teeth, gear.teeth))]
    # Tooth 0's middle up: on a spiral bevel gear it lies off azimuth 0 away from the mean point.
    centre = -tooth.centre_azimuth * math.cos(gear.delta)
    for k in shown:
        turn = centre + k * step
        for role, _side, phi_t in tooth.parts:
            if role in ("bottom_land", "top_land"):
                # A developed angle psi lies at pi/2 + psi counter-clockwise from +x.
                angles = 0.5 * math.pi + phi_t[:, 0] * math.cos(gear.delta) + turn
                s = tooth.virtual_radius + float(phi_t[0, 1])
                view.add(layer, Arc((0.0, 0.0), s, float(angles.min()), float(angles.max())))
            else:
                view.add(layer, Curve(tooth.developed(phi_t, turn)))
    r_v = tooth.virtual_radius
    first = 0.5 * math.pi + (shown[0] - 0.5) * step
    view.add(REFERENCE_LAYER, Arc((0.0, 0.0), r_v, first, first + len(shown) * step),
             # Centre line of tooth 0 (towards the back cone's apex, which lies far below).
             Line((0.0, r_v + 1.2 * min(p[:, 1].min() for _, _, p in tooth.parts)),
                  (0.0, r_v + 1.2 * max(p[:, 1].max() for _, _, p in tooth.parts))))
    return view


DIMENSION_LAYER = "DIMENSION"     # dimensions of the normal sections
BEYOND_LAYER = "BEVEL_BEYOND_{}"  # normal section of gear n beyond the face width (dashed)


def normal_section_view(gear: DrawingGear, section: Optional[NormalSection] = None) -> View:
    """Tooth 0 in its normal section at the mean point, with the chordal thickness and addendum.

    Parts beyond the face width (narrow faces) go on :data:`BEYOND_LAYER` (dashed); the
    dimensions are left out, and the title says so, when the chord or the tip lies there."""

    section = section or gear.normal_section()
    layer = GEAR_LAYER.format(gear.gear)
    s_c, h_c = section.chordal_thickness, section.chordal_addendum
    title = (f"Gear {gear.gear}: normal section at the mean point R = {section.cone_distance:.4f} mm, square "
             f"to the tooth's middle line (at {math.degrees(section.spiral_angle):.4f} deg to the pitch cone's "
             f"generator) - exact; ")
    if section.measurable:
        title += f"chordal thickness on the pitch cone {s_c:.4f} mm at chordal addendum {h_c:.4f} mm, tip up"
    else:
        title += ("chordal thickness and addendum not measurable here: the chord or the tip lies beyond the "
                  "face width; tip up")
    if not section.complete:
        title += "; dashed: beyond the face width (the tooth surfaces continued)"
    view = View(title)
    for _role, _side, pts in section.parts:
        for beyond, run in section.runs(pts):
            view.add(BEYOND_LAYER.format(gear.gear) if beyond else layer, Curve(run))
    if section.measurable:
        a, b = section.chord
        middle, tip = section.chord_middle, section.tip
        view.add(DIMENSION_LAYER, Dimension(tuple(a), tuple(b), -0.9 * s_c, f"{s_c:.4f}"),
                 Dimension(tuple(middle), tuple(tip), -0.9 * s_c, f"{h_c:.4f}"))
        view.add(REFERENCE_LAYER, Line(tuple(a), tuple(b)), Line(tuple(middle), tuple(tip)))
    return view


def pitch_cone_view(gear: DrawingGear, count: int = TRACE_POINTS, teeth: int = TEETH_SHOWN) -> View:
    """The tooth traces of ``teeth`` teeth on the pitch cone (toe to heel), developed about the apex."""

    radii, low, high = gear.tooth_traces(count)
    sd = math.sin(gear.delta)
    layer = GEAR_LAYER.format(gear.gear)
    view = View(f"Gear {gear.gear}: tooth traces on the pitch cone from the toe (R = {gear.inner:.4f} mm) "
                f"to the heel (R = {gear.outer:.4f} mm), developed about the apex - exact; seen from "
                f"outside, heel up")
    step = 2 * math.pi * sd / gear.teeth

    def developed(r, phi, turn):
        psi = phi * sd + turn
        return np.stack([r * np.sin(psi), r * np.cos(psi)], -1)

    psi_all = []
    for k in range(min(teeth, gear.teeth)):
        turn = -(k - (teeth - 1) // 2) * step
        for phi in (low, high):
            pts = developed(radii, phi, turn)
            view.add(layer, Curve(pts) if gear.spiral else Line(tuple(pts[0]), tuple(pts[-1])))
            psi_all.append(phi * sd + turn)
    psi_all = np.concatenate(psi_all)
    # Counter-clockwise from +x, the development's angle psi sits at pi/2 + psi (x = r sin psi).
    start, end = 0.5 * math.pi - float(psi_all.max()), 0.5 * math.pi - float(psi_all.min())
    view.add(REFERENCE_LAYER, Arc((0.0, 0.0), gear.inner, start, end), Arc((0.0, 0.0), gear.outer, start, end))
    return view


def views(pair: Union[BevelGearPair, SpiralBevelPair], bores: Sequence[float] = (0.0, 0.0)
          ) -> List[List[View]]:
    """The views of a pair in rows: axial section; back cones (heel; for spiral bevel gears
    also mean point and toe) of gear 1 and 2; normal sections at the mean point of gear 1
    and 2; pitch cones of gear 1 and 2."""

    gears = [DrawingGear(pair, g) for g in GEARS]
    rows = [[axial_view(gears, bores)]]
    places = [("heel", lambda g: g.outer)]
    if isinstance(pair, SpiralBevelPair):
        places += [("mean point", lambda g: g.mean), ("toe", lambda g: g.inner)]
    for name, where in places:
        rows.append([back_cone_view(g, where(g), name) for g in gears])
    rows.append([normal_section_view(g) for g in gears])
    rows.append([pitch_cone_view(g) for g in gears])
    return rows


def layout(rows: List[List[View]], gap_factor: float = 0.08) -> List[Tuple[View, Tuple[float, float]]]:
    """Offsets that put the views in rows (first row on top) without overlap."""

    placed = []
    sizes = [[v.bounds() for v in row] for row in rows]
    widest = max(b[2] - b[0] for row in sizes for b in row)
    gap = gap_factor * widest
    y_top = 0.0
    for row, bounds in zip(rows, sizes, strict=True):
        height = max(b[3] - b[1] for b in bounds)
        x = 0.0
        for view, b in zip(row, bounds, strict=True):
            placed.append((view, (x - b[0], y_top - b[3])))
            x += (b[2] - b[0]) + gap
        y_top -= height + 2 * gap
    return placed
