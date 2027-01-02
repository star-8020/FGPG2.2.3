"""Planetary gear sets: a sun, planets and a ring designed as one (issue #123).

Gear 1 is the sun and gear 2 the planet, with the inputs they have in a gear pair; the ring has inputs of
its own (:class:`PlanetaryParameters`), blank = those of the sun.  The set is made of the two pairs FGPG
already draws, sun and planet (external) and planet and ring (internal), with what makes them one set:

* **One planet.**  Both pairs take the same planet.  A root fillet cut by a rack or a shaper cutter does not
  depend on the mate.  A ``mating_optimized`` fillet does: the sun's tip and the ring's tip allow
  different arcs.  The arcs tangent to the flank are one family, which grows with the roll angle where it
  leaves the flank, so the planet gets the smaller of the two, which clears both mates.
* **One centre distance.**  The sun and the planet set it, by their profile shifts or as given; the ring's
  profile shift follows from it (ISO 21771-1, 5.4).
* **Assembly.**  Planets can sit only where both meshes fit: at multiples of ``360 deg / (z_s + z_r)`` from
  the first one (``z`` = numbers of teeth, positive).  Equal spacing needs ``(z_s + z_r) / N`` to be a whole
  number.  With the spacing ``nearest`` each planet takes the multiple nearest to its equal place.
* **Room.**  The tip circles of neighbouring planets must not touch:
  ``2 a_w sin(theta / 2) > d_a`` for the smallest angle ``theta`` between two planets.

The flanks are spaced as in a gear pair: each planet stands in the middle of its play against the sun and
against the ring.  Frames (mm): the set about ``(center_x, center_y)``, the first planet on +x, its tooth
pointing at the sun there.  Each part's own frame is that of a gear: a space on +x, face I at z = 0, the gear
towards -z.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree

from . import (gear_core, gear_math, helical, inspection, model3d, outline, planetary_load, segmentation,
               transformations)
from .models import (FILLET_METHODS, PAIR_OPTIONS, GearPairParameters, GearPairResult, GearProfileGeometry, GearSpec,
                     InfoNote, ShaperCutterParameters, labelled_notes)
from .options import check_limits, option

SPACINGS = ("equal", "nearest")
FLOATING = ("none", "sun", "ring")
MOST_PLANETS = 60
# Interference (mm) of the rolled check that is reported, and its positions per pitch.
TOUCH = 5e-4
ROLL_STEPS = 48
# Share of the play that is used up there: the flanks are just short of touching.
NEAR_CONTACT = 0.999
# The parts: name, and the layer and colour of the drawings.
PARTS = ("sun", "planet", "ring")
# Inputs of a pair that a set does not use, by what they are called in a note.
_GROUPS_LEFT_OUT = {"rating": "load capacity", "end_mill": "end mill"}
NOT_USED = {**{one.key: _GROUPS_LEFT_OUT[one.group] for one in PAIR_OPTIONS if one.group in _GROUPS_LEFT_OUT},
            "speed_n1": "speed",
            "rim_diameter": "ring rim diameter (the set has its own, ring_rim_diameter)"}


def _ring(like: str, key: str, label: str, **changes):
    """An input of the ring that is defined as the one of gear 2 in the field ``like``."""

    one = next(o for o in PAIR_OPTIONS if o.name_of_field == like)
    definition = dict(key=key, label=label, unit=one.unit, flag="--" + key.replace("_", "-"), section="ring",
                      group="planetary", choices=one.choices, blank_words=one.blank_words, limit=one.limit,
                      place=one.place, name=label)
    return option(one.default, **{**definition, **changes})


@dataclass(frozen=True, kw_only=True)
class PlanetaryParameters:
    """What is asked of a planetary set beyond its sun (gear 1) and planet (gear 2)."""

    planets: int = option(
        3, key="planets", section="planetary", label="Planets, N", unit="[ea] (blank = 3)", flag="--planets", group="planetary",
        whole=True, name="The number of planets", help="number of planets (default 3).")
    ring_teeth: Optional[int] = option(
        None, key="ring_teeth", section="planetary", label="Ring Teeth, z_r", unit="[ea] (blank = z1 + 2 z2)",
        flag="--ring-teeth", group="planetary", whole=True, name="The number of teeth of the ring",
        help="number of teeth of the ring, positive (default: z1 + 2 z2).")
    spacing: str = option(
        "equal", key="planet_spacing", section="planetary", label="Planet Spacing", choices=SPACINGS,
        flag="--planet-spacing", group="planetary", name="Planet spacing",
        help="equal (default): an error when the planets do not fit at equal angles; nearest: each at the "
             "angle nearest to its equal place where both meshes fit.")
    # The ring: as gear 2 of a pair (None: the value of gear 1).
    fillet_method: Optional[str] = _ring(
        "driven_fillet_method", "ring_fillet_method", "Ring Fillet Method", choices=FILLET_METHODS,
        blank_words=("default",),
        help="root fillet method of the ring (default: shaper_trochoid, which is how a ring is cut; with a "
             "mating_optimized sun, mating_optimized).")
    cutter_teeth: Optional[int] = option(
        None, key="ring_cutter_teeth", section="ring", label="Ring Cutter Teeth, n0", unit="[ea] (blank = default)",
        flag="--ring-cutter-teeth", group="planetary", whole=True, name="Ring cutter teeth", limit="> 0",
        help="teeth of the shaper cutter that cuts the ring (default: as --cutter-teeth, at most half the ring's).")
    addendum_factor: Optional[float] = _ring(
        "driven_addendum_factor", "ring_addendum", "Ring Addendum, a_r",
        help="addendum factor of the ring (default: as gear 1).")
    dedendum_factor: Optional[float] = _ring(
        "driven_dedendum_factor", "ring_dedendum", "Ring Dedendum, d_r",
        help="dedendum factor of the ring (default: as gear 1).")
    hob_edge_radius: Optional[float] = _ring(
        "driven_hob_edge_radius", "ring_tool_edge", "Ring Tool Edge Radius, c_r",
        help="tool edge radius factor of the ring (default: as gear 1).")
    tooth_edge_radius: Optional[float] = _ring(
        "driven_tooth_edge_radius", "ring_tooth_edge", "Ring Tooth Edge Radius, e_r",
        help="tooth edge radius factor of the ring (default: as gear 1).")
    face_width: Optional[float] = _ring(
        "driven_face_width", "ring_face_width", "Ring Face Width", help="face width of the ring [mm] (default: gear 1).")
    axial_offset: float = option(
        0.0, key="ring_axial_offset", section="ring", label="Ring Axial Offset", unit="[mm] face I (3D)",
        flag="--ring-axial-offset", group="planetary",
        help="axial offset [mm] of the datum face of the ring from that of the sun, towards face II.")
    rim_diameter: Optional[float] = option(
        None, key="ring_rim_diameter", section="ring", label="Ring Outside Diameter",
        unit="[mm] (blank = root + 6 m)", flag="--ring-rim-diameter", group="planetary", limit="> 0",
        name="Ring outside diameter", help="outside diameter of the ring [mm] (default: root diameter + 6 m).")
    pin_diameter: Optional[float] = option(
        None, key="ring_pin_diameter", section="ring", label="Ring Pin/Ball Dia.", unit="[mm] (blank = ideal)",
        flag="--ring-pin-diameter", group="planetary", limit="> 0", name="Ring pin diameter",
        help="pin or ball diameter [mm] for the measurement of the ring (default: ideal pin).")
    thickness_upper: Optional[float] = _ring(
        "driven_thickness_upper", "ring_thickness_upper", "Ring Thickness Dev., E_sns",
        help="upper tooth thickness deviation E_sns of the ring [mm].")
    thickness_lower: Optional[float] = _ring(
        "driven_thickness_lower", "ring_thickness_lower", "Ring Thickness Dev., E_sni",
        help="lower tooth thickness deviation E_sni of the ring [mm].")
    tip_chamfer: Optional[float] = _ring(
        "driven_tip_chamfer_height", "ring_tip_chamfer", "Ring Tip Chamfer, h_K", unit="[mm] (blank = none)",
        help="tip chamfer height h_K of the ring [mm] (default: none).")
    tip_chamfer_angle: Optional[float] = _ring(
        "driven_tip_chamfer_angle_deg", "ring_tip_chamfer_angle", "Ring Chamfer Angle", place=True,
        needs="tip_chamfer", help="chamfering pressure angle alpha_KP0 of the ring [deg] (default: as gear 1).")
    tip_relief: float = _ring(
        "driven_tip_relief", "ring_tip_relief", "Ring Tip Relief", help="tip relief C_alpha_a of the ring [mm].")
    tip_relief_diameter: float = _ring(
        "driven_tip_relief_diameter", "ring_tip_relief_diameter", "Ring Tip Relief Start",
        needs="tip_relief", help="diameter d_C_alpha_a [mm] where it starts.")
    root_relief: float = _ring(
        "driven_root_relief", "ring_root_relief", "Ring Root Relief", help="root relief C_alpha_f of the ring [mm].")
    root_relief_diameter: float = _ring(
        "driven_root_relief_diameter", "ring_root_relief_diameter", "Ring Root Relief Start",
        needs="root_relief", help="diameter d_C_alpha_f [mm] where it starts.")
    profile_slope: float = _ring(
        "driven_profile_slope", "ring_profile_slope", "Ring Profile Slope",
        help="profile slope C_H_alpha of the ring [mm] (> 0 towards the tip, < 0 towards the root).")
    profile_crowning: float = _ring(
        "driven_profile_crowning", "ring_profile_crowning", "Ring Profile Crowning",
        help="profile crowning C_alpha of the ring [mm].")
    profile_crowning_diameter: float = _ring(
        "driven_profile_crowning_diameter", "ring_profile_crowning_diameter", "Ring Crowning Centre, d",
        needs="profile_crowning", help="diameter [mm] of its centre (0: middle of the flank).")

    # Load (core.planetary_load), with the torque of the sun and the materials of the pair's own inputs.
    floating: str = option(
        "none", key="planetary_floating", section="planetary_load", label="Floating Part", choices=FLOATING,
        flag="--planetary-floating", group="planetary", name="The floating part",
        help="with --torque: the part that finds its own centre between the planets, none (default), sun or ring.")
    position_tolerance: float = option(
        0.0, key="planet_position_tolerance", section="planetary_load", label="Planet Position Tol.", unit="[mm] +- along the circle",
        flag="--planet-position-tolerance", group="planetary", limit=">= 0", name="Planet position tolerance",
        help="with --torque: how far a planet's axis may be off its place along the circle of the planets, +- [mm]; the "
             "worst combination is worked out.")
    pin_stiffness: float = option(
        0.0, key="planet_pin_stiffness", section="planetary_load", label="Planet Pin Stiffness", unit="[N/um] (0 = rigid)",
        flag="--planet-pin-stiffness", group="planetary", limit=">= 0", name="Planet pin stiffness",
        help="with --torque: stiffness of a planet's pin with its bearing and the carrier [N/um] (0 = rigid).")
    elastic_modulus: Optional[float] = _ring(
        "driven_elastic_modulus", "ring_elastic_modulus", "Ring Modulus of Elasticity",
        help="modulus of elasticity of the ring [MPa] (default: as gear 1).")
    poisson_ratio: Optional[float] = _ring(
        "driven_poisson_ratio", "ring_poisson_ratio", "Ring Poisson's Ratio",
        help="Poisson's ratio of the ring (default: as gear 1).")

    def __post_init__(self) -> None:
        check_limits(self)
        if self.floating not in FLOATING:
            raise ValueError(f"The floating part must be one of {', '.join(FLOATING)} (got {self.floating!r}).")
        if self.poisson_ratio is not None and not 0 <= self.poisson_ratio < 0.5:
            raise ValueError(f"Poisson's ratio of the ring must be at least 0 and below 0.5 (got {self.poisson_ratio:g}).")
        if not 1 <= self.planets <= MOST_PLANETS:
            raise ValueError(f"The number of planets must be from 1 to {MOST_PLANETS} (got {self.planets}).")
        if self.ring_teeth is not None and self.ring_teeth < 0:
            raise ValueError(f"Give the ring's number of teeth as a positive number (got {self.ring_teeth}).")


@dataclass
class PlanetarySet:
    """A planetary set: its two pairs, the places of the planets and what was found."""

    asked: PlanetaryParameters
    sun_pair: GearPairParameters      # sun = driver, planet = driven
    ring_pair: GearPairParameters     # planet = driver, ring = driven (negative teeth)
    sun_mesh: GearPairResult
    ring_mesh: GearPairResult
    angles: List[float] = field(default_factory=list)   # of the planets about the sun (rad)
    tip_shortening: float = 0.0
    overlaps: Dict[str, float] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    given: Optional[GearPairParameters] = None     # with the torque and the materials, which the pairs are without
    load: Optional[planetary_load.PlanetaryLoad] = None         # with a torque (core.planetary_load)

    @property
    def teeth(self) -> Tuple[int, int, int]:
        """Teeth of the sun, a planet and the ring, all positive."""

        return self.sun_pair.driver.teeth, self.sun_pair.driven.teeth, -self.ring_pair.driven.teeth

    @property
    def centre_distance(self) -> float:
        return abs(float(self.sun_mesh.analysis.center_distance))

    def side(self, part: str) -> Tuple[GearPairParameters, str, GearPairResult]:
        """``(parameters, gear type, result)`` of the pair that draws a part."""

        return {"sun": (self.sun_pair, "driver", self.sun_mesh), "planet": (self.sun_pair, "driven", self.sun_mesh),
                "ring": (self.ring_pair, "driven", self.ring_mesh)}[part]

    def gear(self, part: str) -> GearProfileGeometry:
        _, gear_type, mesh = self.side(part)
        return mesh.gear2 if gear_type == "driven" else mesh.gear1

    def face_one(self, part: str) -> float:
        """z (mm) of the part's face I in the set; the sun's is 0."""

        return -{"sun": 0.0, "planet": float(self.sun_pair.axial_offset), "ring": float(self.asked.axial_offset)}[part]

    def places(self, part: str) -> List[Tuple[Tuple[float, float], float]]:
        """``[(centre, turn)]`` of each copy of a part in the set, in the plane z = 0."""

        x0, y0 = float(self.sun_pair.center_x), float(self.sun_pair.center_y)
        zs, zp, zr = self.teeth
        a = self.centre_distance
        first = transformations.mating_gear_rotation(zp, a)   # a tooth points at the sun
        if part == "sun":
            return [((x0, y0), 0.0)]
        if part == "ring":
            # The first planet, drawn with a space on +x, meshes with the ring at turn 0; they roll together.
            return [((x0, y0), float(np.mod(first * zp / zr, 2 * np.pi / zr)))]
        # A planet carried round the standing sun rolls on it.
        return [((x0 + a * float(np.cos(t)), y0 + a * float(np.sin(t))), float(first + t * (1 + zs / zp)))
                for t in self.angles]

    def solid_turn(self, part: str, turn: float) -> float:
        """The turn of the part's face I section where the section at z = 0 has ``turn``."""

        params, gear_type, _ = self.side(part)
        return turn - float(model3d.helix_turn(params, gear_type, self.face_one(part)))

    def planet_gap(self) -> float:
        """Smallest distance (mm) between the tip circles of two planets; inf for one planet."""

        if len(self.angles) < 2:
            return float("inf")
        return float(2 * self.centre_distance * np.sin(0.5 * self.smallest_angle())
                     - 2 * self.gear("planet").profile.tip_radius)

    def smallest_angle(self) -> float:
        steps = np.diff([*self.angles, self.angles[0] + 2 * np.pi])
        return float(min(steps))

    def ratios(self) -> Dict[str, float]:
        """Speed ratio input / output with one member standing, negative when they turn opposite ways."""

        zs, _, zr = self.teeth
        return {"ring": 1 + zr / zs, "sun": 1 + zs / zr, "carrier": -zr / zs}

    def phases(self) -> Tuple[List[float], List[float]]:
        """Where each planet's mesh with the sun and with the ring stands within a pitch (0 to 1)."""

        zs, _, zr = self.teeth

        def parts(teeth):
            found = [float(np.mod(teeth * t / (2 * np.pi), 1.0)) for t in self.angles]
            return [0.0 if 1 - p < 1e-9 or p < 1e-9 else p for p in found]
        return parts(zs), parts(zr)


def prepare(params: GearPairParameters) -> Tuple[GearPairParameters, List[str]]:
    """Parameters with only what a set uses, and what was given and left out."""

    for gear, spec in (("sun (gear 1)", params.driver), ("planet (gear 2)", params.driven)):
        if spec.teeth < 0:
            raise ValueError(f"The {gear} of a planetary set is an external gear: give a positive number of teeth; "
                             "the ring has its own (ring_teeth).")
    unused, changes = [], {}
    for one in PAIR_OPTIONS:
        if one.key in NOT_USED and one.value_in(params) != one.default:
            changes[one.name_of_field] = one.default
            if NOT_USED[one.key] not in unused:
                unused.append(NOT_USED[one.key])
        elif one.group == "load":      # for the load of the whole set
            changes[one.name_of_field] = one.default
    return replace(params, **changes), unused


def resolve_tips(params: GearPairParameters) -> Tuple[GearPairParameters, float]:
    """The pair with its centre distance resolved and the tip shortening ``k`` put into both addendum
    factors, so that the planet has the same tip in the ring; and ``k`` (x m_n)."""

    p = gear_core.resolve_center_distance(params)
    if not p.tip_shortening:
        return p, 0.0
    t = helical.transverse_parameters(p)
    k = gear_math.tip_shortening_factor(t.driver.teeth, t.driven.teeth, t.driver.profile_shift,
                                        t.driven.profile_shift, t.pressure_angle_deg) * t.module / p.module
    a1, a2 = p.rack_factors("driver")[0] - k, p.rack_factors("driven")[0] - k
    return replace(p, tip_shortening=False, addendum_factor=a1, driven_addendum_factor=a2), float(k)


def ring_method(params: GearPairParameters, asked: PlanetaryParameters) -> str:
    """Root fillet method of the ring: its own, or the shaper cutter's, since no rack cuts a ring."""

    if asked.fillet_method is not None:
        return asked.fillet_method
    return "mating_optimized" if params.root_fillet_method == "mating_optimized" else "shaper_trochoid"


def ring_pair(params: GearPairParameters, asked: PlanetaryParameters, teeth: int,
              centre_distance: float, given: GearPairParameters) -> GearPairParameters:
    """The planet of ``params`` (gear 2 there) as gear 1, with the ring of ``asked``.

    ``given`` has the sun's values as they were given, which the ring takes where it has none of its own."""

    p = params
    a, d, c, e = p.rack_factors("driven")
    own = (asked.addendum_factor, asked.dedendum_factor, asked.hob_edge_radius, asked.tooth_edge_radius)
    ring = [float(mine if mine is not None else sun)
            for mine, sun in zip(own, given.rack_factors("driver"), strict=True)]
    chamfer = p.tip_chamfer("driven")
    tip, tip_start, root, root_start = p.profile_relief("driven")
    slope, crowning, centre = p.profile_modification("driven")
    pr, pr_angle, q = p.protuberance("driven")
    method, cutter = ring_method(p, asked), p.shaper_cutter
    if method == "shaper_trochoid":
        cutter = cutter or ShaperCutterParameters()
        # Half the ring's teeth: FGPG's choice, which keeps a cutter clear of the ring's tips.
        own_teeth = min(cutter.teeth, max(teeth // 2, 5)) if asked.cutter_teeth is None else asked.cutter_teeth
        cutter = replace(cutter, teeth=own_teeth)
    planet_hand = ("left" if p.helix_hand == "right" else "right")
    flank_lines = {new: p.flank_lines[old] for old, new in (("gear2", "gear1"), ("ring", "gear2"))
                   if old in p.flank_lines}
    return replace(
        p, driver=p.driven, driven=GearSpec(teeth=-teeth, profile_shift=0.0), center_distance=centre_distance,
        helix_hand=planet_hand,
        root_fillet_method=p.fillet_method_for("driven"), driven_fillet_method=method, shaper_cutter=cutter,
        addendum_factor=a, dedendum_factor=d, hob_edge_radius=c, tooth_edge_radius=e,
        driven_addendum_factor=ring[0], driven_dedendum_factor=ring[1], driven_hob_edge_radius=ring[2],
        driven_tooth_edge_radius=ring[3],
        face_width=p.gear_face_width("driven"),
        driven_face_width=float(p.face_width if asked.face_width is None else asked.face_width),
        axial_offset=float(asked.axial_offset - p.axial_offset),
        driver_bore_diameter=p.driven_bore_diameter, driven_bore_diameter=0.0, rim_diameter=asked.rim_diameter,
        flank_lines=flank_lines,
        driver_thickness_upper=p.driven_thickness_upper, driver_thickness_lower=p.driven_thickness_lower,
        driven_thickness_upper=asked.thickness_upper, driven_thickness_lower=asked.thickness_lower,
        hob_protuberance=pr, hob_protuberance_angle_deg=pr_angle, hob_allowance=q,
        driven_hob_protuberance=0.0, driven_hob_protuberance_angle_deg=None, driven_hob_allowance=0.0,
        tip_chamfer_height=chamfer[0], tip_chamfer_angle_deg=chamfer[1],
        driven_tip_chamfer_height=float(asked.tip_chamfer or 0.0),
        driven_tip_chamfer_angle_deg=float(p.tip_chamfer_angle_deg if asked.tip_chamfer_angle is None
                                           else asked.tip_chamfer_angle),
        tip_relief=tip, tip_relief_diameter=tip_start, root_relief=root, root_relief_diameter=root_start,
        profile_slope=slope, profile_crowning=crowning, profile_crowning_diameter=centre,
        driven_tip_relief=asked.tip_relief, driven_tip_relief_diameter=asked.tip_relief_diameter,
        driven_root_relief=asked.root_relief, driven_root_relief_diameter=asked.root_relief_diameter,
        driven_profile_slope=asked.profile_slope, driven_profile_crowning=asked.profile_crowning,
        driven_profile_crowning_diameter=asked.profile_crowning_diameter)


def planet_angles(sun: int, ring: int, planets: int, spacing: str = "equal") -> List[float]:
    """Angles (rad) of the planets about the sun where both meshes fit; the first is 0.

    Raises:
        ValueError: The planets do not fit at equal angles, or two would take the same place.
    """

    places = sun + ring
    if places % planets and spacing == "equal":
        fits = [n for n in range(2, 13) if places % n == 0]
        near = [z for step in range(1, planets) for z in (ring - step, ring + step) if (sun + z) % planets == 0][:2]
        raise ValueError(
            f"{planets} planets at equal angles do not fit both meshes: (z_sun + z_ring) / N = {places} / {planets} "
            f"must be a whole number. With these teeth it is for N = {', '.join(map(str, fits)) or 'none up to 12'}; "
            f"with {planets} planets for a ring of {' or '.join(map(str, sorted(near)))} teeth. Or give the planet "
            "spacing 'nearest' for unequal angles.")
    steps = [(2 * k * places + planets) // (2 * planets) for k in range(planets)]
    if len(set(steps)) < planets:
        raise ValueError(f"There are only {places} places for {planets} planets.")
    return [2 * np.pi * step / places for step in steps]


def make_set(params: GearPairParameters, asked: Optional[PlanetaryParameters] = None) -> PlanetarySet:
    """The planetary set with the sun (gear 1) and planet (gear 2) of ``params``.

    Raises:
        ValueError: With the reason, when the set cannot be assembled or a part cannot be made.
    """

    asked = asked or PlanetaryParameters()
    given, unused = prepare(params)
    zs, zp = given.driver.teeth, given.driven.teeth
    zr = zs + 2 * zp if asked.ring_teeth is None else int(asked.ring_teeth)
    if not zr > zp:
        raise ValueError(f"The ring needs more teeth than a planet ({zp}); got {zr}.")
    angles = planet_angles(zs, zr, asked.planets, asked.spacing)
    sun_pair, k = resolve_tips(given)
    t = helical.transverse_parameters(sun_pair)
    _, a = gear_math.calculate_contact_ratio(t.module, zs, zp, t.driver.profile_shift, t.driven.profile_shift,
                                             t.pressure_angle_deg, t.addendum_factor)
    a = abs(float(a))
    try:
        ringed = gear_core.resolve_center_distance(ring_pair(sun_pair, asked, zr, a, given))
    except ValueError as exc:
        raise ValueError(f"A ring of {zr} teeth does not fit the centre distance {a:.4f} mm of sun and planet: "
                         f"{exc}") from None
    shift = round(ringed.driven.profile_shift, 12) + 0.0  # no -0.0, no rounding error of the involute functions
    ringed = replace(ringed, center_distance=None, driven=GearSpec(teeth=-zr, profile_shift=shift))
    sun_mesh, ring_mesh = _meshes(sun_pair, ringed)
    made = PlanetarySet(asked=asked, sun_pair=sun_pair, ring_pair=ringed, sun_mesh=sun_mesh, ring_mesh=ring_mesh,
                        angles=angles, tip_shortening=k, given=params)
    _check(made)
    if unused:
        made.notes.append(f"Not used by a planetary set: {', '.join(unused)}.")
    if params.torque_t1 > 0:
        made.load = planetary_load.solve(made, params.torque_t1)
        made.notes += planetary_load.notes(made)
    return made


def _meshes(sun_pair: GearPairParameters, ringed: GearPairParameters) -> Tuple[GearPairResult, GearPairResult]:
    """Both pairs with one and the same planet."""

    sun_mesh = gear_core.generate_gear_pair(sun_pair)
    planet = sun_mesh.gear2
    if sun_pair.fillet_method_for("driven") != "mating_optimized":
        return sun_mesh, gear_core.generate_gear_pair(ringed, {"driver": planet})
    ring_mesh = gear_core.generate_gear_pair(ringed)
    other = ring_mesh.gear1
    if planet.fillet_info is not None and other.fillet_info is not None:
        # The smaller arc of the family leaves the flank nearer the root.
        keep_other = other.profile.involute_radii[0] < planet.profile.involute_radii[0]
    else:
        keep_other = planet.fillet_info is not None  # one without an arc that clears its mate has the rack's root
    if keep_other:
        return gear_core.generate_gear_pair(sun_pair, {"driven": other}), ring_mesh
    return sun_mesh, gear_core.generate_gear_pair(ringed, {"driver": planet})


# --- Checks ------------------------------------------------------------------------------------

def outline_points(gear: GearProfileGeometry, count: int = 40) -> np.ndarray:
    """The closed outline of a gear in its own frame as points: of a ring that of its tooth spaces."""

    # ``internal=False``: the loop of the teeth without the rim.
    shape = outline.gear_outline(replace(gear.profile, internal=False), gear.teeth, gear.pitch_angle)
    return np.vstack([outline.curve_points(seg, count)[:-1] for seg in shape.outer])


class _Loop:
    """A closed outline as a polyline: what lies inside it, and how far from it."""

    def __init__(self, points: np.ndarray):
        self.points, self.path, self.tree = points, Path(points, closed=True), cKDTree(points)
        self.reach = np.hypot(*points.T).max()
        self.least = np.hypot(*points.T).min()

    def depth(self, points: np.ndarray, outside: bool = False) -> float:
        """How deep (mm) ``points`` lie in the loop (``outside``: beyond it); 0 when none does."""

        within = self.path.contains_points(points)
        wrong = points[~within if outside else within]
        if not len(wrong):
            return 0.0
        k = self.tree.query(wrong)[1]
        count = len(self.points)
        nearest = np.full(len(wrong), np.inf)
        for other in ((k - 1) % count, (k + 1) % count):   # the two sides that meet in the nearest corner
            start, along = self.points[k], self.points[other] - self.points[k]
            t = np.clip(np.sum((wrong - start) * along, axis=1) / np.maximum(np.sum(along * along, axis=1), 1e-30),
                        0.0, 1.0)
            nearest = np.minimum(nearest, np.hypot(*(wrong - start - t[:, None] * along).T))
        return float(nearest.max())


def rolled_overlap(mesh: GearPairResult, teeth1: int, teeth2: int) -> float:
    """Deepest overlap (mm) of the gears of a pair while they roll through a pitch, held by turns near
    either end of their play; 0 when nothing overlaps.  ``teeth2`` < 0: gear 2 is the ring."""

    one, two = _Loop(outline_points(mesh.gear1)), _Loop(outline_points(mesh.gear2))
    a, ring = float(mesh.analysis.center_distance), teeth2 < 0
    play = 0.5 * float(np.deg2rad(mesh.basic.mesh.angular_backlash_deg[1]))
    first = transformations.mating_gear_rotation(mesh.gear2.teeth, a)
    deepest = 0.0
    for turn in np.arange(ROLL_STEPS) / ROLL_STEPS * 2 * np.pi / teeth1:
        for side in (-NEAR_CONTACT, NEAR_CONTACT):
            angle = first - turn * teeth1 / teeth2 + side * play
            # Gear 1 in the frame of gear 2: in its teeth, or beyond the spaces of the ring.
            moved = _turn(_turn(one.points, turn) - [a, 0.0], -angle)
            radius = np.hypot(*moved.T)
            deepest = max(deepest, two.depth(moved[radius > two.least] if ring else moved[radius < two.reach], ring))
            if not ring:
                moved = _turn(_turn(two.points, angle) + [a, 0.0], -turn)
                deepest = max(deepest, one.depth(moved[np.hypot(*moved.T) < one.reach]))
    return deepest


def _turn(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def _check(made: PlanetarySet) -> None:
    """Add what is wrong with the set to its warnings, and what one should know to its notes."""

    zs, zp, zr = made.teeth
    gap = made.planet_gap()
    if not gap > 0:
        angle = 2 * np.arcsin(min(1.0, 2 * made.gear("planet").profile.tip_radius / (2 * made.centre_distance)))
        raise ValueError(f"Neighbouring planets overlap: their tip circles reach {-gap:.4f} mm into each other. At most "
                         f"{int(2 * np.pi / angle - 1e-9)} of these planets have room around the sun.")
    if gap < made.sun_pair.module:
        made.warnings.append(f"The tip circles of neighbouring planets are only {gap:.4f} mm apart (less than one "
                             "module): check the room for the carrier and the lubricant.")
    for what, mesh, first, second in (("sun and planet", made.sun_mesh, zs, zp),
                                      ("planet and ring", made.ring_mesh, zp, -zr)):
        found = made.overlaps[what] = rolled_overlap(mesh, first, second)
        if found > TOUCH:
            made.warnings.append(f"Interference ({what}): the teeth as drawn overlap by up to {found:.4f} mm while "
                                 "they roll. A shorter addendum, a larger tip round or other profile shifts help.")
    if made.asked.spacing == "nearest" and (zs + zr) % made.asked.planets:
        off = [np.rad2deg(t) - 360.0 * k / made.asked.planets for k, t in enumerate(made.angles)]
        made.notes.append("The planets are not equally spaced (off their equal places by up to "
                          f"{max(map(abs, off)):.4f} deg): the forces on the sun do not cancel.")
    if made.asked.planets == 1:
        made.notes.append("One planet: the forces on the sun and the ring do not cancel.")


# --- Report ------------------------------------------------------------------------------------

def in_set(text: str, mesh: str) -> str:
    """A note or line of a pair with the names that its gears have in the set; ``mesh``: 'sun' or 'ring'."""

    names = ("sun", "planet") if mesh == "sun" else ("planet", "ring")

    def name(match):
        word = names[int(match.group(2)) - 1]
        return word.capitalize() if match.group(1) == "G" else f"the {word}"
    told = re.sub(r"\b(G|g)ear ([12])\b", name, text)
    return InfoNote(told) if isinstance(text, InfoNote) else told


def set_data(made: PlanetarySet) -> Dict[str, object]:
    """The main dimensions (mm, degrees), for the record."""

    zs, zp, zr = made.teeth
    p = made.sun_pair
    gap = made.planet_gap()
    sun, ring = made.sun_mesh, made.ring_mesh
    parts = {"sun": sun.basic.gear1, "planet": sun.basic.gear2, "ring": ring.basic.gear2}
    return {
        "teeth_sun_planet_ring": [zs, zp, zr], "planets": len(made.angles),
        "planet_angles_deg": [float(np.rad2deg(t)) for t in made.angles],
        "normal_module_mm": p.module, "normal_pressure_angle_deg": p.pressure_angle_deg,
        "helix_angle_deg": p.helix_angle_deg,
        "hands_sun_planet_ring": ([p.helix_hand, made.ring_pair.helix_hand, made.ring_pair.helix_hand]
                                  if p.helix_angle_deg else None),
        "profile_shifts_sun_planet_ring": [p.driver.profile_shift, p.driven.profile_shift,
                                           made.ring_pair.driven.profile_shift],
        "tip_shortening_k": made.tip_shortening,
        "centre_distance_mm": made.centre_distance,
        "assembly_quotient": (zs + zr) / made.asked.planets,
        "planet_gap_mm": None if np.isinf(gap) else gap,
        "ratio_ring_standing": made.ratios()["ring"], "ratio_sun_standing": made.ratios()["sun"],
        "ratio_carrier_standing": made.ratios()["carrier"],
        "mesh_phases_sun": made.phases()[0], "mesh_phases_ring": made.phases()[1],
        "overlap_found_mm": dict(made.overlaps),
        "contact_ratio": {"sun_planet": sun.analysis.contact_ratio, "planet_ring": ring.analysis.contact_ratio},
        "contact_ratio_drawn": {"sun_planet": sun.analysis.contact_ratio_drawn,
                                "planet_ring": ring.analysis.contact_ratio_drawn},
        "overlap_ratio": {"sun_planet": sun.analysis.overlap_ratio, "planet_ring": ring.analysis.overlap_ratio},
        "parts": {name: data.to_dict() for name, data in parts.items()},
        "mesh": {"sun_planet": sun.basic.mesh.to_dict(), "planet_ring": ring.basic.mesh.to_dict()},
        "load": None if made.load is None else planetary_load.to_dict(made.load),
    }


def set_inspection(made: PlanetarySet, pins: Sequence[Optional[float]] = (None, None)
                   ) -> Dict[str, inspection.InspectionDimensions]:
    """Span and pin dimensions of the three gears; ``pins``: of the sun and the planet."""

    sizes = {"sun": pins[0], "planet": pins[1], "ring": made.asked.pin_diameter}
    return {part: inspection.inspect_gear(made.side(part)[0], made.side(part)[1], made.gear(part), sizes[part])
            for part in PARTS}


def notes_of(made: PlanetarySet) -> List[Tuple[str, str]]:
    """``[(Note or Warning, text)]`` of the gears and both meshes, each once, in the set's names."""

    found: List[Tuple[str, str]] = []

    def add(kind, text):
        if (kind, text) not in found:
            found.append((kind, text))
    for name, mesh in (("sun", made.sun_mesh), ("ring", made.ring_mesh)):
        what = "sun and planet" if name == "sun" else "planet and ring"
        # The planet is the same in both pairs: its notes come from the first.
        gears = (mesh.gear1, mesh.gear2) if name == "sun" else (mesh.gear2,)
        for gear in gears:
            for kind, note in labelled_notes(gear.notes):
                add(kind, in_set(note, name))
        for data in (mesh.basic.gear1, mesh.basic.gear2):
            for kind, note in labelled_notes(data.notes):
                add(kind, f"({what}) {in_set(note, name)}")
        for text in mesh.analysis.mesh_warnings + mesh.analysis.contact_warnings:
            add("Warning", f"({what}) {in_set(text, name)}")
        if name == "ring":
            # A planet goes into the ring along the axis, so radial assembly only informs.
            for text in mesh.analysis.assembly_warnings:
                add("Note", f"({what}) {in_set(text, name)}")
    return found


def report_lines(made: PlanetarySet, pins: Sequence[Optional[float]] = (None, None)) -> List[str]:
    """The set in words."""

    d = set_data(made)
    zs, zp, zr = made.teeth
    p, count = made.sun_pair, len(made.angles)
    helical_set = bool(p.helix_angle_deg)
    out = [
        f"Planetary set   : sun {zs}, {count} planet{'s' if count > 1 else ''} {zp}, ring {zr} teeth; m_n = "
        f"{p.module:g} mm, alpha_n = {p.pressure_angle_deg:g} deg"
        + (f", beta = {p.helix_angle_deg:g} deg (sun {p.helix_hand}, planets and ring {made.ring_pair.helix_hand} hand)"
           if helical_set else ""),
        "Ratio           : " + ", ".join(
            f"{value:.6g} {text}" for value, text in (
                (d["ratio_ring_standing"], "sun to carrier with the ring standing"),
                (d["ratio_sun_standing"], "ring to carrier with the sun standing"),
                (d["ratio_carrier_standing"], "sun to ring with the carrier standing"))),
        f"Centre distance : a_w = {made.centre_distance:.6f} mm; profile shifts sun {p.driver.profile_shift:g}, planet "
        f"{p.driven.profile_shift:.6g}, ring {made.ring_pair.driven.profile_shift:.6f} (from the centre distance)",
        f"Assembly        : (z_sun + z_ring) / N = {zs + zr} / {made.asked.planets} = {d['assembly_quotient']:g}; planets "
        "at " + ", ".join(f"{np.rad2deg(t):.4f}".rstrip("0").rstrip(".") for t in made.angles) + " deg",
    ]
    if made.tip_shortening:
        out.append(f"Tip shortening  : k = {made.tip_shortening:.4f} (x m_n), sun and planet")
    if d["planet_gap_mm"] is not None:
        out.append(f"Planets         : {d['planet_gap_mm']:.4f} mm between the tip circles of neighbours")
    sun_phase, ring_phase = made.phases()
    if count > 1:
        out.append("Mesh phases     : sun " + ", ".join(f"{v:.4g}" for v in sun_phase) + "; ring "
                   + ", ".join(f"{v:.4g}" for v in ring_phase) + " of a pitch")
    for what, mesh in (("sun and planet", made.sun_mesh), ("planet and ring", made.ring_mesh)):
        found = mesh.analysis
        out.append(f"Mesh            : {what}: contact ratio {found.contact_ratio:.4f} (nominal, tip to tip), "
                   f"{found.contact_ratio_drawn:.4f} (over the drawn flanks)"
                   + ("" if not helical_set or found.overlap_ratio is None
                      else f", overlap ratio {found.overlap_ratio:.4f}")
                   + f"; overlap found while rolling {made.overlaps[what]:.5f} mm")
        out += [f"Mesh            : {what}: {line}" for line in mesh.basic.mesh.lines()]
    for part, data in (("Sun", made.sun_mesh.basic.gear1), ("Planet", made.sun_mesh.basic.gear2),
                       ("Planet (ring)", made.ring_mesh.basic.gear1), ("Ring", made.ring_mesh.basic.gear2)):
        lines = data.lines(p.module, helical_set)
        # In the mesh with the ring the planet differs only in its working and active diameters and sliding.
        if part == "Planet (ring)":
            lines = [line for k, line in enumerate(lines) if k in (0, 1, 5)]
        out += [f"{part:<16}: {line}" for line in lines]
    for part in PARTS:
        gear = made.gear(part)
        label = part.capitalize()
        out.append(f"{label:<16}: undercut: {gear.undercut_status}")
        for what, info in (("fillet", gear.fillet_info), ("root strength", gear.root_strength)):
            if info is not None:
                out += [f"{label:<16}: {what}: {line}" for line in info.lines(p.module)]
        if gear.shape_accuracy is not None:
            out += [f"{label:<16}: shape: {line}" for line in gear.shape_accuracy.lines()]
    for part, found in set_inspection(made, pins).items():
        out += found.summary_lines(part.capitalize())
        out += [f"{kind} ({part} inspection): {note}" for kind, note in labelled_notes(found.notes)]
    out += [f"Herringbone     : {in_set(line, 'sun')}" for line in model3d.herringbone_lines(p, made.sun_mesh)]
    out += [f"{kind}: {text}" for kind, text in notes_of(made)]
    out += planetary_load.report_lines(made)
    return out + [f"Warning: {text}" for text in made.warnings] + [f"Note: {text}" for text in made.notes]


def shape_accuracy(made: PlanetarySet) -> None:
    """Measure the shape error of the drawn splines where no tolerance chose their points."""

    for mesh in (made.sun_mesh, made.ring_mesh):
        segmentation.pair_accuracy(mesh)
