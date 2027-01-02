"""Load in a planetary set: how the planets share it, the contact pressure and the transmission error (issue #157).

The sun turns against the carrier, which stands in this view as the ring does; the torque of the sun goes
through every planet to the ring.  At each position of the mesh the balance of all parts is solved with the teeth
as springs that only push.

**Teeth.**  Each slice of the face width of each pair of teeth in contact is one spring on the line of action,
free until its clearance is closed.  The clearance is what the modifications take off both flanks there,
read from the drawn sections (:func:`.model3d.modified_pitch`), so it holds for every modification FGPG draws.  A
pair is in contact only where both drawn flanks have a point; the edges beyond them do not carry.

**Stiffness.**  The deflection of a tooth under a load at a height of its flank follows Weber and Banaschek (1953):
bending, shear and compression of the tooth as drawn, the give of the body at its foot, and the flattening of the
contact (at the mean load).  The foot is taken where the whole deflection comes out largest.  Rims and the
neighbouring teeth are rigid.  For helical gears the normal section of the tooth counts, as in ISO 6336-1
(``cos(beta)``).

**Parts.**  The sun, or the ring, can float.  A planet turns freely on its pin; the pin gives by the stiffness asked
for, or not at all.  An error of place of a pin along the circle of the planets makes its planet carry more or less.

**What comes out** (:class:`PlanetaryLoad`).  The share of every planet, ``K_gamma`` = largest force of a planet over the
mean, the pressure along each flank (Hertz, from the curvature of the involutes at the point and the load of
the slice), the transmission error of the sun, and how much a tip should be relieved for the
next pair to come in without load.  No load factors, no life and no root stress: those are ISO 6336's.

Lengths in mm, forces in N, torque in N m.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from itertools import product
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import model3d

if TYPE_CHECKING:
    from .planetary import PlanetarySet

# Slices of the face width where the flank or the helix changes along it, positions per pitch.
SLICES, POSITIONS = 21, 48
# Places along a flank where the deflection of a tooth is worked out; points of a tooth's shape.
PLACES, SHAPE_POINTS = 25, 400
# Most planets for which every combination of errors is tried.
ALL_COMBINATIONS = 8
MESHES = ("sun", "ring")
PARTS_OF = {"sun": ("sun", "planet"), "ring": ("planet", "ring")}
# The flanks in contact: mesh, part, and the side of the space it is on in the part's frame.
FLANKS = (("sun", "sun", -1), ("sun", "planet", -1), ("ring", "planet", 1), ("ring", "ring", 1))


@dataclass
class _Flank:
    """One loaded flank by the length of roll ``rho``, slice by slice."""

    base_radius: float
    start_angle: float                                   # of the involute on the base circle, from the space's middle
    rolls: List[np.ndarray]
    amounts: List[np.ndarray]                            # material off, mm, at them
    places: np.ndarray = field(default_factory=lambda: np.zeros(0))
    give: np.ndarray = field(default_factory=lambda: np.zeros(0))   # deflection x width / force, mm^2/N
    depth: np.ndarray = field(default_factory=lambda: np.zeros(0))  # to the tooth's middle along the load, mm
    internal: bool = False

    def taken(self, k: int, rho: np.ndarray) -> np.ndarray:
        """What is off the involute at ``rho`` in the slice ``k``; inf beyond the drawn flank."""

        rolls = self.rolls[k]
        out = np.interp(rho, rolls, self.amounts[k])
        return np.where((rho < rolls[0] - 1e-9) | (rho > rolls[-1] + 1e-9), np.inf, out)


@dataclass
class MeshLoad:
    """One mesh over a pitch: arrays over positions x planets, or over the contacts."""

    force: np.ndarray                 # of each planet, N (along the line of action, transverse)
    position: np.ndarray              # of every contact point, pitches
    planet: np.ndarray                # its planet
    places: Dict[str, np.ndarray]     # diameter of every contact point by part, mm
    pressure: np.ndarray              # there, MPa
    line_load: np.ndarray             # there, N/mm
    stiffness: Tuple[float, float]    # of one pair: smallest and largest on its way, N/(mm um)
    entry: Dict[str, float]           # relief (mm) with which the tip of a part comes in, or leaves, without load
    width: float

    @property
    def peak(self) -> int:
        return int(np.argmax(self.pressure))


@dataclass
class PlanetaryLoad:
    """What :func:`solve` found."""

    torque: float                     # of the sun, N m
    base_force: float                 # of all planets together, N
    meshes: Dict[str, MeshLoad]
    shares: np.ndarray                # mean share of each planet x number of planets
    highest_share: float              # K_gamma: largest force of a planet over the mean, over the pitch
    error: np.ndarray                 # transmission error of the sun by position, mm along the line of action
    sun_path: np.ndarray              # place of the floating part by position, mm
    pin_force: float                  # largest, N
    position_errors: Tuple[float, ...] = ()
    ideal: Optional["PlanetaryLoad"] = None   # the same without errors of place

    @property
    def transmission_error(self) -> float:
        """Peak to peak, mm along the line of action."""

        return float(np.ptp(self.error))


# --- The teeth as drawn ------------------------------------------------------------------------

def _polar(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    return np.hypot(*points.T), np.arctan2(points[:, 1], points[:, 0])


def _flank_points(segments, side: int) -> np.ndarray:
    """Points of the flank at positive (``side`` 1) or negative angles from the middle of the drawn space."""

    found = [seg.points(60) for seg in segments if seg.role == "flank"]
    return np.vstack([p for p in found if side * np.mean(np.arctan2(p[:, 1], p[:, 0])) > 0])


def _flank(made: PlanetarySet, part: str, side: int, depths: Sequence[float]) -> _Flank:
    """The flank of a part with its modifications at the ``depths`` from its face I."""

    params, gear_type, _ = made.side(part)
    profile = made.gear(part).profile
    rb = model3d.base_radius(params, gear_type)
    off = -1.0 if profile.internal else 1.0

    def read(segments):
        radius, angle = _polar(_flank_points(segments, side))
        rho = np.sqrt(np.maximum(radius ** 2 - rb ** 2, 0.0))
        order = np.argsort(rho)
        return rho[order], (side * angle - rho / rb + np.arctan(rho / rb))[order]

    if profile.flank_modification is not None:
        start = float(profile.flank_modification.start_angle)
    else:
        start = float(np.median(read(profile.segments)[1]))
    rolls, amounts = [], []
    for depth in depths:
        rho, angle = read(model3d.modified_pitch(params, gear_type, profile, float(depth)))
        rolls.append(rho)
        amounts.append(off * (angle - start) * rb)
    return _Flank(rb, start, rolls, amounts, internal=bool(profile.internal))


def _tooth_shape(made: PlanetarySet, part: str) -> Tuple[np.ndarray, np.ndarray]:
    """Height (distance from the axis) and half thickness along the middle of a tooth, from the drawn
    outline with its fillet; the tip first."""

    gear = made.gear(part)
    points = np.vstack([seg.points(120) for seg in gear.profile.segments if seg.role not in ("tip_land", "root_land")
                        and seg.side is not None])
    radius, angle = _polar(points)
    half = np.abs(angle) if gear.profile.internal else np.pi / gear.teeth - np.abs(angle)
    keep = half > 0
    height, thick = (radius * np.cos(half))[keep], (radius * np.sin(half))[keep]
    order = np.argsort(height if gear.profile.internal else -height)
    height, thick = height[order], np.maximum.accumulate(thick[order])
    first = np.concatenate([[True], np.diff(height) != 0])
    return height[first], thick[first]


def _deflection(shape: Tuple[np.ndarray, np.ndarray], at: np.ndarray, lean: np.ndarray, elastic: float,
                poisson: float) -> np.ndarray:
    """Deflection x width / force (mm^2/N) of a tooth for loads that cross its middle at the heights ``at``
    under the angles ``lean`` to the normal of the middle line (Weber and Banaschek)."""

    height, half = shape
    down = np.linspace(height[0], height[-1], SHAPE_POINTS)
    wide = 2 * np.interp(down, height, half) if height[-1] > height[0] else 2 * np.interp(-down, -height, half)
    step = abs(down[1] - down[0])
    plane, tangent = 1 - poisson ** 2, np.tan(lean) ** 2
    found = []
    for where, t2, c2 in zip(at, tangent, np.cos(lean) ** 2, strict=True):
        arm = np.abs(down - where) * (np.sign(height[-1] - height[0]) * (down - where) > 0)
        loaded = arm > 0
        bend = np.cumsum(np.where(loaded, 12 * plane * arm ** 2 / wide ** 3
                                  + (2.4 * (1 + poisson) + plane * t2) / wide, 0.0)) * step
        ratio = arm / wide
        foot = (plane * 18 / np.pi * ratio ** 2 + 2 * (1 + poisson) * (1 - 2 * poisson) * ratio
                + plane * 4.8 / np.pi * (1 + (1 - poisson) / 2.4 * t2))
        found.append(float(np.max(bend + foot)) * c2 / elastic)     # above the load only the foot's least
    return np.array(found)


def _bend(made: PlanetarySet, part: str, flank: _Flank, elastic: float, poisson: float) -> None:
    """Work out :attr:`_Flank.give` and :attr:`_Flank.depth`."""

    params, _, _ = made.side(part)
    gear = made.gear(part)
    cos_beta = float(np.cos(np.deg2rad(params.helix_angle_deg)))
    low, high = min(r[0] for r in flank.rolls), max(r[-1] for r in flank.rolls)
    rho = np.linspace(low, high, PLACES)
    roll = rho / flank.base_radius
    half = flank.start_angle if flank.internal else np.pi / gear.teeth - flank.start_angle   # on the base circle
    lean = roll + half if flank.internal else roll - half
    height, thick = _tooth_shape(made, part)
    flank.places = rho
    flank.give = _deflection((height, thick * cos_beta), flank.base_radius / np.cos(lean), lean, elastic, poisson
                             ) / cos_beta
    radius = np.hypot(rho, flank.base_radius)
    angle = half + (roll - np.arctan(roll)) * (1 if flank.internal else -1)
    flank.depth = radius * np.sin(angle) * cos_beta / np.cos(lean)


# --- The set as springs -------------------------------------------------------------------------

@dataclass
class _Contacts:
    """The springs at one position: rows of ``pull`` (penetration by the unknowns) and what belongs to them."""

    pull: np.ndarray
    clearance: np.ndarray
    stiffness: np.ndarray
    mesh: np.ndarray                  # 0 sun, 1 ring
    planet: np.ndarray
    rho: np.ndarray                   # lengths of roll on the two flanks (n, 2)
    width: np.ndarray


class _Model:
    """The set for one torque: geometry, springs and the unknown movements."""

    def __init__(self, made: PlanetarySet, torque: float):
        asked, given = made.asked, made.given or made.sun_pair
        self.made, self.count = made, len(made.angles)
        zs, _, _ = made.teeth
        p, r = made.sun_pair, made.ring_pair
        self.base = {"sun": model3d.base_radius(p, "driver"), "planet": model3d.base_radius(p, "driven"),
                     "ring": model3d.base_radius(r, "driven")}
        self.pitch = 2 * np.pi * self.base["sun"] / zs
        self.force = 1000.0 * torque / self.base["sun"]
        a = made.centre_distance
        cosine = {"sun": (self.base["sun"] + self.base["planet"]) / a, "ring": (self.base["ring"] - self.base["planet"]) / a}
        self.alpha = {name: float(np.arccos(c)) for name, c in cosine.items()}
        self.reach = {name: a * float(np.sin(angle)) for name, angle in self.alpha.items()}
        self._slices()
        self.cos_base = float(np.sqrt(1 - (np.sin(np.deg2rad(p.helix_angle_deg))
                                           * np.cos(np.deg2rad(p.pressure_angle_deg))) ** 2))
        sun = given.material("driver")
        elastic = self.elastic = {
            "sun": sun, "planet": given.material("driven"),
            "ring": (asked.elastic_modulus or sun[0], sun[1] if asked.poisson_ratio is None else asked.poisson_ratio)}
        self.flanks: Dict[Tuple[str, str], _Flank] = {}
        for mesh, part, side in FLANKS:
            depths = [made.face_one(part) - z for z in self.middles[mesh]]
            flank = _flank(made, part, side, depths)
            _bend(made, part, flank, *elastic[part])
            self.flanks[mesh, part] = flank
        # Unknowns: turn of the sun and of each planet (mm on the base circle), the floating part, the pins.
        self.floats = asked.floating != "none"
        self.pins = asked.pin_stiffness
        self.size = 1 + self.count + 2 * self.floats + (2 * self.count if self.pins else 0)

    def _slices(self) -> None:
        """Middles (z) and widths of the slices of each mesh; the gap of a herringbone set carries nothing."""

        made = self.made
        self.middles, self.widths = {}, {}
        p = made.sun_pair
        for mesh, parts in PARTS_OF.items():
            tops, ends, plain = [], [], not p.helix_angle_deg
            for part in parts:
                params, gear_type, _ = made.side(part)
                tops.append(made.face_one(part))
                ends.append(made.face_one(part) - params.gear_face_width(gear_type))
                plain = plain and not model3d.has_flank_line_modifications(params, gear_type)
            top, end = min(tops), max(ends)
            if not top > end:
                raise ValueError("The load of the set needs face widths that overlap in both meshes.")
            pieces = [(top, end)]
            if p.herringbone:
                middle = made.face_one("sun") - 0.5 * p.gear_face_width("driver")
                half = 0.5 * float(p.herringbone_gap)
                pieces = [(top, middle + half), (middle - half, end)]
            count = 1 if plain else SLICES
            edges = [np.linspace(*piece, count + 1) for piece in pieces]
            self.middles[mesh] = np.concatenate([0.5 * (e[1:] + e[:-1]) for e in edges])
            self.widths[mesh] = np.concatenate([e[:-1] - e[1:] for e in edges])

    def directions(self, planet: int) -> Tuple[np.ndarray, np.ndarray]:
        """Unit vectors of the forces on a planet from the sun and from the ring (the sun turns
        counter-clockwise against the carrier)."""

        t = self.made.angles[planet]
        out, along = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        sun, ring = self.alpha["sun"], self.alpha["ring"]
        return np.sin(sun) * out + np.cos(sun) * along, -np.sin(ring) * out + np.cos(ring) * along

    def _hertz(self, mesh: str, rho: np.ndarray, load: float) -> np.ndarray:
        """Flattening x width / force (mm^2/N) of the contacts at the line load ``load`` (N/mm)."""

        first, second = PARTS_OF[mesh]
        bodies = [(1 - nu ** 2) / e for e, nu in (self.elastic[first], self.elastic[second])]
        curvature = self._curvature(mesh, rho)
        half = np.sqrt(4 * load * sum(bodies) / (np.pi * np.maximum(curvature, 1e-9)))
        out = np.zeros(len(rho))
        for k, part in enumerate((first, second)):
            flank, nu = self.flanks[mesh, part], self.elastic[part][1]
            depth = np.maximum(np.interp(rho[:, k], flank.places, flank.depth), half)
            out += 2 / np.pi * bodies[k] * (np.log(2 * depth / half) - nu / (2 * (1 - nu)))
        return out

    def _curvature(self, mesh: str, rho: np.ndarray) -> np.ndarray:
        """Relative curvature (1/mm) in the normal section."""

        with np.errstate(divide="ignore"):
            one, two = 1 / np.maximum(rho[:, 0], 1e-6), 1 / np.maximum(rho[:, 1], 1e-6)
        return (one + two if mesh == "sun" else one - two) * self.cos_base

    def contacts(self, position: float) -> _Contacts:
        """The springs when the sun is ``position`` pitches on."""

        rows: List[Tuple[np.ndarray, ...]] = []
        made, base = self.made, self.base
        planet_angle = 2 * np.pi / made.teeth[1] - 2 * self.flanks["sun", "planet"].start_angle    # of a tooth at its base
        for i, t in enumerate(made.angles):
            to_sun, to_ring = self.directions(i)
            for m, mesh in enumerate(MESHES):
                parts = PARTS_OF[mesh]
                one, two = self.flanks[mesh, parts[0]], self.flanks[mesh, parts[1]]
                turns = [float(model3d.section_turn(made.sun_pair, "driver", made.face_one("sun") - z))
                         for z in self.middles[mesh]]
                for k, (turn, width) in enumerate(zip(turns, self.widths[mesh], strict=True)):
                    # Roll on the sun of the flank that leaves its base circle at -start_angle + turn.
                    rho = base["sun"] * (-self.flanks["sun", "sun"].start_angle + turn - t + self.alpha["sun"])
                    rho += position * self.pitch
                    if mesh == "ring":       # the other flank of the same planet tooth
                        rho = (base["planet"] * (self.alpha["sun"] + self.alpha["ring"] - np.pi + planet_angle)
                               - (self.reach["sun"] - rho))
                    low, high = one.rolls[k][0], one.rolls[k][-1]
                    first = rho + np.arange(np.ceil((low - rho) / self.pitch), np.floor((high - rho) / self.pitch) + 1
                                            ) * self.pitch
                    second = self.reach["sun"] - first if mesh == "sun" else self.reach["ring"] + first
                    clearance = one.taken(k, first) + two.taken(k, second)
                    for a, b, gap in zip(first, second, clearance, strict=True):
                        if np.isfinite(gap):
                            pull = np.zeros(self.size)
                            if mesh == "sun":
                                pull[0], pull[1 + i], force = 1.0, 1.0, to_sun
                            else:
                                pull[1 + i], force = -1.0, to_ring
                            if self.floats and made.asked.floating == mesh:
                                pull[1 + self.count:3 + self.count] = force
                            if self.pins:
                                pull[self.size - 2 * (self.count - i):][:2] = -force
                            rows.append((pull, gap, m, i, (a, b), width))
        pull, gap, mesh, planet, rho, width = (np.array(v) for v in zip(*rows, strict=True))
        give = np.zeros(len(gap))
        for m, name in enumerate(MESHES):
            on = mesh == m
            mean = self.force / self.count / float(width[on & (planet == planet[0])].sum())    # N/mm
            give[on] = self._hertz(name, rho[on], mean)
            for k, part in enumerate(PARTS_OF[name]):
                flank = self.flanks[name, part]
                give[on] += np.interp(rho[on, k], flank.places, flank.give)
        return _Contacts(pull, gap, width / give, mesh, planet, rho, width)

    def moved(self, errors: Sequence[float]) -> np.ndarray:
        """By planet and mesh, how much nearer errors of place of the pins along their circle bring the flanks."""

        out = np.zeros((self.count, 2))
        for i, error in enumerate(errors):
            t = self.made.angles[i]
            step = error * np.array([-np.sin(t), np.cos(t)])
            out[i] = [-step @ direction for direction in self.directions(i)]
        return out

    def balance(self, found: _Contacts, moved: np.ndarray, start: Optional[np.ndarray] = None
                ) -> Tuple[np.ndarray, np.ndarray]:
        """The movements with which every part is in balance, and the forces of the springs."""

        gap = found.clearance - moved[found.planet, found.mesh]
        load = np.zeros(self.size)
        load[0] = self.force
        soft = np.zeros(self.size)
        if self.pins:
            soft[self.size - 2 * self.count:] = 1000.0 * self.pins
        tiny = 1e-9 * float(found.stiffness.max())
        at = np.zeros(self.size) if start is None else start
        active = found.pull @ at > gap if start is not None else np.ones(len(gap), bool)
        for _ in range(60):
            part = found.pull[active]
            weight = found.stiffness[active, None] * part
            matrix = part.T @ weight + np.diag(soft + tiny)
            at = np.linalg.solve(matrix, load + weight.T @ gap[active])
            now = found.pull @ at > gap
            if np.array_equal(now, active):
                break
            # One at a time would be safe but slow; the switch of all nearly always settles.
            active = now
        else:
            at = self._slowly(found, gap, load, soft + tiny, at)
        if np.abs(at).max() > self.pitch:
            raise ValueError("The load of the set: at some position no pair of teeth holds a planet. The drawn flanks "
                             "need a contact ratio of 1 or more in both meshes, and a planet must not lose its load.")
        return at, found.stiffness * np.maximum(found.pull @ at - gap, 0.0)

    def _slowly(self, found: _Contacts, gap: np.ndarray, load: np.ndarray, soft: np.ndarray, at: np.ndarray
                ) -> np.ndarray:
        """Newton's method with a line search on the energy, which has one minimum."""

        def energy(x):
            deep = np.maximum(found.pull @ x - gap, 0.0)
            return 0.5 * float(found.stiffness @ deep ** 2) + 0.5 * float(soft @ x ** 2) - float(load @ x)

        for _ in range(200):
            deep = found.pull @ at - gap
            on = deep > 0
            weight = found.stiffness[on, None] * found.pull[on]
            slope = weight.T @ deep[on] + soft * at - load
            if np.abs(slope).max() < 1e-9 * self.force:
                break
            step = -np.linalg.solve(found.pull[on].T @ weight + np.diag(soft), slope)
            size, now = 1.0, energy(at)
            while energy(at + size * step) > now + 1e-4 * size * float(slope @ step) and size > 1e-10:
                size *= 0.5
            at = at + size * step
        return at


def _worst_errors(model: _Model, tolerance: float) -> Tuple[float, ...]:
    """The errors of place within ``+-tolerance`` with which one planet carries most."""

    count = model.count
    if count <= ALL_COMBINATIONS:
        tried = [signs for signs in product((1.0, -1.0), repeat=count)]
    else:
        tried = [tuple(s if k == i else -s for k in range(count)) for i in range(count) for s in (1.0, -1.0)]
        tried += [tuple((-1.0) ** k for k in range(count))]
    found = model.contacts(0.0)
    best, worst = (0.0,) * count, 0.0
    for signs in tried:
        errors = tuple(tolerance * s for s in signs)
        _, forces = model.balance(found, model.moved(errors))
        most = np.bincount(found.planet[found.mesh == 0], forces[found.mesh == 0], count).max()
        if most > worst * (1 + 1e-9):
            best, worst = errors, most
    return best


def _entry(model: _Model, found: _Contacts, moved: np.ndarray, at: np.ndarray, needed: Dict[Tuple[str, str], float]
           ) -> None:
    """Raise ``needed`` to what has to be off each tip that is about to come in or to leave: how far the flanks
    of that pair would be into each other when the other pairs carry everything."""

    near = {}
    for m, mesh in enumerate(MESHES):
        for k, part in enumerate(PARTS_OF[mesh]):
            flank = model.flanks[mesh, part]
            tip = flank.rolls[0][0] if flank.internal else flank.rolls[0][-1]
            near[mesh, part] = (found.mesh == m) & (np.abs(found.rho[:, k] - tip) < model.pitch / POSITIONS)
    rest = ~np.any(list(near.values()), axis=0)
    if rest.all():
        return
    others = _Contacts(*(getattr(found, f.name)[rest] for f in fields(_Contacts)))
    if len(set(zip(others.mesh, others.planet, strict=True))) < 2 * model.count:
        return          # no other pair to carry the load
    at, _ = model.balance(others, moved, at)
    deep = found.pull @ at + moved[found.planet, found.mesh]         # without the clearances
    for key, here in near.items():
        if here.any():
            needed[key] = max(needed[key], float(deep[here].max()))


def _run(model: _Model, errors: Sequence[float]) -> PlanetaryLoad:
    """The set over one pitch with these errors of place."""

    count = model.count
    moved = model.moved(errors)
    error, path, planets, pins = [], [], {m: [] for m in MESHES}, 0.0
    rows: Dict[str, List[np.ndarray]] = {m: [] for m in MESHES}
    stiff: Dict[str, List[np.ndarray]] = {m: [] for m in MESHES}
    at = None
    needed = {("sun", "sun"): 0.0, ("sun", "planet"): 0.0, ("ring", "planet"): 0.0, ("ring", "ring"): 0.0}
    for position in np.arange(POSITIONS) / POSITIONS:
        found = model.contacts(float(position))
        at, forces = model.balance(found, moved, at)
        error.append(at[0])
        path.append(at[1 + count:3 + count] if model.floats else np.zeros(2))
        pull = np.zeros((count, 2))
        _entry(model, found, moved, at, needed)
        for m, mesh in enumerate(MESHES):
            on = found.mesh == m
            by_planet = np.bincount(found.planet[on], forces[on], count)
            planets[mesh].append(by_planet)
            for i in range(count):
                pull[i] += by_planet[i] * model.directions(i)[m]
            line = forces[on] / found.width[on]
            curvature = model._curvature(mesh, found.rho[on])
            first, second = PARTS_OF[mesh]
            bodies = sum((1 - nu ** 2) / e for e, nu in (model.elastic[first], model.elastic[second]))
            pressure = np.sqrt(line * np.maximum(curvature, 0.0) / (np.pi * bodies))
            rows[mesh].append(np.column_stack([found.rho[on], line, pressure, np.full(on.sum(), position),
                                               found.planet[on]]))
            stiff[mesh].append(found.stiffness[on] / found.width[on] / 1000.0)
        pins = max(pins, float(np.hypot(*pull.T).max()))
    meshes = {}
    mean = model.force / count
    for mesh in MESHES:
        first, second = PARTS_OF[mesh]
        data = np.vstack(rows[mesh])
        places = {part: 2 * np.hypot(data[:, k], model.base[part]) for k, part in enumerate((first, second))}
        all_stiff = np.concatenate(stiff[mesh])
        meshes[mesh] = MeshLoad(
            force=np.array(planets[mesh]), position=data[:, 4], planet=data[:, 5].astype(int), places=places, pressure=data[:, 3], line_load=data[:, 2],
            stiffness=(float(all_stiff.min()), float(all_stiff.max())),
            entry={part: needed[mesh, part] for part in (first, second)}, width=float(model.widths[mesh].sum()))
    sun = meshes["sun"].force
    return PlanetaryLoad(
        torque=model.force * model.base["sun"] / 1000.0, base_force=model.force, meshes=meshes,
        shares=sun.mean(axis=0) / mean, highest_share=float(sun.max() / mean), error=np.array(error),
        sun_path=np.array(path), pin_force=pins, position_errors=tuple(float(e) for e in errors))


def solve(made: PlanetarySet, torque: float) -> PlanetaryLoad:
    """The load of ``made`` for the torque (N m) of the sun.

    Raises:
        ValueError: Without face widths, or when the set cannot stand in balance as asked.
    """

    for part in ("sun", "planet", "ring"):
        params, gear_type, _ = made.side(part)
        if not params.gear_face_width(gear_type) > 0:
            raise ValueError("The load of the set needs the face width.")
    if made.asked.floating != "none" and len(made.angles) < 3:
        raise ValueError(f"A floating {made.asked.floating} needs three planets or more to hold it.")
    model = _Model(made, torque)
    found = _run(model, (0.0,) * model.count)
    tolerance = float(made.asked.position_tolerance)
    if tolerance > 0 and model.count > 1:
        found = replace(_run(model, _worst_errors(model, tolerance)), ideal=found)
    return found


# --- Report ------------------------------------------------------------------------------------

def _peaks(load: PlanetaryLoad) -> List[str]:
    out = []
    for mesh, what in zip(MESHES, ("sun and planet", "planet and ring"), strict=True):
        found = load.meshes[mesh]
        k = found.peak
        at = ", ".join(f"d = {found.places[part][k]:.3f} mm on the {part}" for part in PARTS_OF[mesh])
        out.append(f"{what}: largest contact pressure {found.pressure[k]:.0f} MPa (Hertz) at {at}; line load there "
                   f"{found.line_load[k]:.1f} N/mm")
    return out


def report_lines(made: PlanetarySet) -> List[str]:
    """The load in words."""

    load, asked = made.load, made.asked
    if load is None:
        return []
    zs, _, zr = made.teeth
    count = len(made.angles)
    first = load.ideal or load
    out = [f"{load.torque:g} N m on the sun with the ring standing, {load.torque * (1 + zr / zs):g} N m on the carrier; "
           f"force along the line of action {load.base_force:.1f} N, {load.base_force / count:.1f} N for each of {count} "
           "planets when they share it equally",
           f"floating part: {asked.floating}; planet pins "
           + (f"{asked.pin_stiffness:g} N/um" if asked.pin_stiffness else "rigid") + "; teeth as springs from their drawn "
           "shape (Weber and Banaschek), one pair "
           + ", ".join("{:.1f} to {:.1f}".format(*first.meshes[m].stiffness) + f" N/(mm um) ({what})"
                       for m, what in zip(MESHES, ("sun and planet", "planet and ring"), strict=True))]

    def told(found: PlanetaryLoad) -> List[str]:
        sharing = [] if count < 2 else [
            f"load sharing K_gamma = {found.highest_share:.3f} (largest force of a planet over the mean); mean shares "
            + ", ".join(f"{v:.3f}" for v in found.shares)]
        return [*sharing, *_peaks(found),
                f"transmission error of the sun {1000 * found.transmission_error:.2f} um peak to peak along the line of action; "
                f"largest force on a planet pin {found.pin_force:.0f} N"]

    out += told(first)
    if load.ideal is not None:
        out.append(f"with the planets off their places by up to +-{asked.position_tolerance:g} mm, the worst way ("
                   + ", ".join(f"{1000 * e:+g}" for e in load.position_errors) + " um):")
        out += told(load)
    for mesh, what in zip(MESHES, ("sun and planet", "planet and ring"), strict=True):
        entry = first.meshes[mesh].entry
        out.append(f"{what}: a pair comes in and leaves without load from a tip relief of "
                   + " and ".join(f"{1000 * entry[part]:.1f} um on the {part}" for part in PARTS_OF[mesh])
                   + " (errors of pitch and profile come on top)")
    return [f"Load            : {line}" for line in out]


def notes(made: PlanetarySet) -> List[str]:
    """What to know about the result."""

    load = made.load
    if load is None:
        return []
    out = []
    if load.shares.min() < 1e-6:
        out.append("Load: with these errors of place a planet carries nothing; the others take its share.")
    sides = [(params.flank_line(g, "left"), params.flank_line(g, "right")) for params, g, _ in map(made.side, (
        "sun", "planet", "ring"))]
    if any(left != right for left, right in sides):
        out.append("Load: worked out for the sun turning counter-clockwise (seen from +z) against the carrier; the "
                   "flanks differ, so the other way round it is another.")
    return out


def to_dict(load: PlanetaryLoad) -> Dict[str, object]:
    """For the record."""

    def one(found: PlanetaryLoad) -> Dict[str, object]:
        meshes = {}
        for mesh, key in zip(MESHES, ("sun_planet", "planet_ring"), strict=True):
            m = found.meshes[mesh]
            meshes[key] = {"pressure_max_MPa": float(m.pressure[m.peak]), "line_load_there_N_mm": float(m.line_load[m.peak]),
                           "at_diameter_mm": {part: float(d[m.peak]) for part, d in m.places.items()},
                           "pair_stiffness_N_mm_um": list(m.stiffness), "face_width_mm": m.width,
                           "tip_relief_for_no_load_mm": m.entry}
        return {"meshes": meshes, "transmission_error_um": 1000 * found.transmission_error,
                "pin_force_max_N": found.pin_force, "mean_shares": found.shares.tolist(),
                "K_gamma": found.highest_share, "planet_position_errors_mm": list(found.position_errors)}
    return {"torque_sun_Nm": load.torque, "base_force_N": load.base_force, **one(load),
            "without_position_errors": None if load.ideal is None else one(load.ideal)}
