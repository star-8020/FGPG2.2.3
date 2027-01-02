"""Cycloidal reducers: a disc with cycloidal lobes rolling inside a ring of round pins.

``N`` ring pins of radius ``r`` stand on a circle of radius ``R``; the disc has ``Z = N - 1`` lobes and its
centre runs round on the eccentricity ``e``.  While the eccentric turns by ``alpha`` the disc turns by
``-alpha / Z``.  Seen from the disc, every pin centre runs along the shortened epitrochoid

    P(phi) = R (cos phi, sin phi) - e (cos N phi, sin N phi)

and the disc is what the pins leave of it: the parallel curve of P at the distance ``r`` inside.  With
``K1 = e N / R`` (shortening coefficient, below 1), ``psi = Z phi`` and ``S = sqrt(1 + K1^2 - 2 K1 cos psi)`` the
outward normal is ``((cos phi, sin phi) - K1 (cos N phi, sin N phi)) / S`` and P has the curvature
``(1 + N K1^2 - (N + 1) K1 cos psi) / (R S^3)``, positive where it bulges outwards.  There ``r`` must be smaller
than the radius of curvature, or the disc is undercut.  (The same profile: Applied Sciences 10 (2020) 1266,
Eq. 2, and Machines 10 (2022) 672, Eq. 1 and 4.)

**Clearance.**  The disc is made as if the pins had the radius ``r + dr`` and stood on the circle ``R + dR``
(Machines 10 (2022) 672, Eq. 3): ``dr > 0`` takes the same amount off everywhere, ``dR < 0`` takes ``|dR|`` off at the
tips and valleys of the lobes and less on the flanks, least ``|dR| sqrt(1 - K1^2)`` where ``cos psi = K1``.  They
are given directly, or found for the clearance wanted at tips and valleys and the least one on the flanks.

**Load.**  With a torque the disc's contact with the pins is calculated (:mod:`.cycloidal_load`), and the profile can
be searched for it: the disc then lies ``r + g(psi)`` inside the path, ``g`` a smooth free curve
(:class:`.cycloidal_load.Relief`), in place of ``dr`` and ``dR``.

**Ring pins that give.**  Hollow pins give as rings (:mod:`.cycloidal_pins`) if their seats are wider than they are by
the radius ``c``.  The disc presses a pin against the bottom of its seat, so the pin's centre runs on a circle of the
radius ``c`` about the seat's, away from the disc: as if a pin of the radius ``r - c`` stood in the seat's centre.
The disc is made for that one, so the clearance costs no play.

**Whole elasticity and tolerances.**  On request housing, discs and output pins give too (:mod:`.cycloidal_stack`), the discs may
be off by a tolerance that profile, preload and give of the pins are searched for, and the tolerance that a design stands is
found, also by place on the lobes (:mod:`.cycloidal_tolerance`).

FGPG's own choices: the order of the discs and where their holes stand (:meth:`CycloidalDrive.disc_turn`), the
sizes of the housing when none are given, and the play (:meth:`CycloidalDrive.play`).

Frames (mm).  *Disc*: centre at the origin, the first output hole on +x, face at z = 0, the disc towards -z;
a valley of the first disc is on +x too.  *Drive*: the ring about the origin with a pin on +x, the eccentric of
the first disc towards +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from . import cycloidal_load, cycloidal_pins, cycloidal_tolerance, segmentation
from .cycloidal_body import Bodies
from .cycloidal_load import LoadResult, Mesh, Places, Relief, Setup
from .cycloidal_pins import HollowPin, Tried
from .cycloidal_tolerance import Tolerances, Trial, Trials
from .models import Arc, ProfileSegment, Spline
from .options import check_limits, option
from .outline import GearOutline

MOST_PINS = 400
MOST_DISCS = 3
# Sizes that are not given: outside of the housing beyond the pin circle (x pin radius), and the
# clearance between the lobes and the bore of the housing (x pin radius).
HOUSING_WALL, HOUSING_CLEARANCE = 3.0, 0.1
# Points of one lobe that stand for the exact curve, and input angles at which the play is looked at.
LOBE_POINTS, PLAY_STEPS = 1601, 48
# Overlap (mm) that is reported: rounding error below it.
TOUCH = 1e-6
# How the profile is found: as the clearances say, or searched for the torque (cycloidal_load.AIMS).
PROFILES = ("given", *cycloidal_load.AIMS)
# Greatest interference (mm) of a searched profile when none is given, and those that are tried where it is searched too.
PRELOAD = 0.001
PRELOADS = (0.001, 0.002, 0.003, 0.005, 0.008, 0.012)
# What is left of the size of the discs (mm) when nothing is given: half a step of pins sorted to 1 um.
SIZE_LEFT = 0.0005


def _input(default, key: str, label: str, unit: str, help: str, **changes):
    return option(default, key="cycloid_" + key, flag="--cycloid-" + key.replace("_", "-"), label=label, unit=unit,
                  help=help, **{"section": "cycloid", "group": "cycloid", "name": label.split(",")[0], **changes})


def _load_input(default, key: str, label: str, unit: str, help: str, **changes):
    """An input that needs the torque; folded in the window."""

    return _input(default, key, label, unit, help, **{"section": "cycloid_load", "needs": "torque", **changes})


def _give_input(default, key: str, label: str, unit: str, help: str, **changes):
    """The same, folded in a part of its own."""

    return _load_input(default, key, label, unit, help, **{"section": "cycloid_give", **changes})


@dataclass(frozen=True, kw_only=True)
class CycloidalParameters:
    """The inputs of a cycloidal reducer (mm)."""

    pins: Optional[int] = _input(
        None, "pins", "Ring Pins, N", "[ea]", "number of ring pins N; the disc has N - 1 lobes and the ratio is N - 1.",
        whole=True)
    pin_circle: Optional[float] = _input(
        None, "pin_circle", "Pin Circle Diameter, 2R", "[mm]", "diameter of the circle through the ring pins' centres [mm].",
        limit="> 0")
    pin_diameter: Optional[float] = _input(
        None, "pin_diameter", "Ring Pin Diameter, 2r", "[mm]", "diameter of the ring pins (with their sleeves) [mm].",
        limit="> 0")
    eccentricity: Optional[float] = _input(
        None, "eccentricity", "Eccentricity, e", "[mm]", "eccentricity e [mm].", limit="> 0")
    # The clearance of the disc: either the two clearances, or the two modifications.
    flank_clearance: Optional[float] = _input(
        None, "flank_clearance", "Flank Clearance", "[mm] (blank = 0)",
        "least clearance between the lobes' flanks and the ring pins, normal to the flank [mm].", limit=">= 0")
    tip_clearance: Optional[float] = _input(
        None, "tip_clearance", "Tip/Valley Clearance", "[mm] (blank = flank)",
        "clearance between the ring pins and the tips and valleys of the lobes [mm] (default: as the flanks).",
        limit=">= 0")
    pin_radius_change: Optional[float] = _input(
        None, "pin_radius_change", "Pin Radius Change, dr", "[mm] (instead)",
        "instead of the clearances: the disc is made for pins of the radius r + dr [mm].")
    pin_circle_change: Optional[float] = _input(
        None, "pin_circle_change", "Pin Circle Change, dR", "[mm] of its radius",
        "and for a pin circle of the radius R + dR [mm]; negative makes the disc smaller.")
    discs: int = _input(
        1, "discs", "Discs", "[ea] (1 to 3, blank = 1)", "number of discs, set at equal angles of the eccentric (default 1).",
        whole=True)
    disc_width: float = _input(
        0.0, "disc_width", "Disc Width", "[mm] (0 = not given)", "width of a disc [mm], for the solids.", limit=">= 0")
    disc_gap: float = _input(
        0.0, "disc_gap", "Gap Between Discs", "[mm]", "axial gap between two discs [mm] (default 0).", limit=">= 0")
    bore: float = _input(
        0.0, "bore", "Disc Bore", "[mm] (0 = none)", "bore of the disc for the bearing of the eccentric [mm].",
        limit=">= 0")
    output_pins: int = _input(
        0, "output_pins", "Output Pins", "[ea] (0 = none)", "number of output pins (0 = none).", whole=True,
        limit=">= 0")
    output_circle: Optional[float] = _input(
        None, "output_circle", "Output Pin Circle", "[mm]", "diameter of the circle through the output pins' centres [mm].",
        limit="> 0", needs="output_pins")
    output_pin_diameter: Optional[float] = _input(
        None, "output_pin_diameter", "Output Pin Diameter", "[mm]",
        "diameter of the output pins (with their sleeves) [mm]; the holes are 2 e larger, plus the clearance.",
        limit="> 0", needs="output_pins")
    output_clearance: float = _input(
        0.0, "output_clearance", "Output Hole Clearance", "[mm] of the diameter",
        "clearance of the output holes [mm], added to their diameter (default 0).", limit=">= 0", needs="output_pins")
    housing_diameter: Optional[float] = _input(
        None, "housing_diameter", "Housing Diameter", "[mm] (blank = 2R + 6r)",
        "outside diameter of the housing that holds the ring pins [mm] (default: 2 R + 6 r).", limit="> 0")
    housing_bore: Optional[float] = _input(
        None, "housing_bore", "Housing Bore", "[mm] (blank = default)",
        "bore of the housing between the ring pins [mm] (default: the pin circle, so that the pins sit in half "
        "round seats, or larger where the lobes need it).", limit="> 0")
    # Load (core.cycloidal_load).
    torque: Optional[float] = _load_input(
        None, "torque", "Output Torque, T", "[N m] (blank = no load)",
        "output torque [N m], shared by all discs: reports the force and pressure on every ring pin, the pins that "
        "really carry, lost motion, stiffness and hysteresis.", limit="> 0", needs="")
    profile: str = _load_input(
        "given", "profile", "Lobe Profile", "(searched for the torque)",
        "the lobes as the clearances say (given), or searched for the torque without play: balanced, even_force (the "
        "load shared most evenly), low_pressure or low_friction (least hysteresis, fewer pins carry) (default given).", choices=PROFILES)
    preload: Optional[float] = _load_input(
        None, "preload", "Preload of the Profile", "[mm] (blank = 0.001)",
        "interference [mm] of a searched profile where it touches the pins without load, which leaves no play; 0: "
        "no interference, and the least clearance is the flank clearance (default 0.001).", limit=">= 0")
    friction: float = _load_input(
        0.05, "friction", "Friction Coefficient", "(rolling sleeves: about 0.003)",
        "coefficient of friction between disc and ring pins (default 0.05, for pins that slide with little oil; about "
        "0.003 for pins on needle rollers).", limit=">= 0")
    bearing_stiffness: Optional[float] = _load_input(
        None, "bearing_stiffness", "Bearing Stiffness", "[N/um] (blank = rigid)",
        "radial stiffness of the eccentric's bearing in one disc [N/um] (default: rigid).", limit="> 0")
    pin_stiffness: Optional[float] = _load_input(
        None, "pin_stiffness", "Pin Stiffness", "[N/um] (blank = rigid)",
        "stiffness of one ring pin in the housing, its bending and seat [N/um] (default: rigid).", limit="> 0")
    pin_bore: Optional[float] = _load_input(
        None, "pin_bore", "Ring Pin Bore", "[mm] (blank = solid)",
        "bore of hollow ring pins [mm], 0.3 to 0.9 of their diameter: they give as rings, and a pin stiffness is then that "
        "of the seats alone (default: solid).", limit="> 0")
    pin_give: str = _load_input(
        "given", "pin_give", "Give of the Ring Pins", "(searched for the pin error)",
        "the give of the ring pins as entered (given), or searched for the pin error with the profile (searched): finds "
        "the bore of hollow pins (default given).", choices=("given", "searched"))
    pressure_limit: Optional[float] = _load_input(
        None, "pressure_limit", "Pressure Limit for It", "[N/mm^2] (blank = balanced)",
        "with searched: the stiffest pins that keep the largest contact pressure below this [N/mm^2] (default: weighs the "
        "pressure against the turn under load).", limit="> 0")
    seat_clearance: Optional[float] = _load_input(
        None, "seat_clearance", "Seat Clearance, radial", "[mm] (blank = 0, or for hollow pins)",
        "the seats of the ring pins are larger by this radius [mm]; the disc is made for the pins as it presses them "
        "back (default 0; for hollow pins as much as they need to widen freely).", limit=">= 0")
    pin_error: float = _load_input(
        0.0, "pin_error", "Pin Position Error, +/-", "[mm]",
        "each ring pin stands up to this much [mm] nearer or farther, at random (default 0).", limit=">= 0")
    modulus: float = _load_input(
        206.0, "modulus", "Elastic Modulus, E", "[GPa]",
        "elastic modulus of disc and pins [GPa] (default 206, steel; Poisson's ratio is 0.3).", limit="> 0")
    # Tolerances (core.cycloidal_tolerance), and all that gives (core.cycloidal_stack).
    disc_error: float = _give_input(
        0.0, "disc_error", "Disc Edge Tolerance, +/-", "[mm]",
        "the edges of the discs are off by up to this much [mm], at random: run-out, lobe to lobe, form and roughness mixed, "
        "their size apart (default 0). A searched profile, and with it a searched give of the ring pins and the preload, are "
        "then made to stand it.", limit=">= 0")
    size_error: Optional[float] = _give_input(
        None, "size_error", "Size Left Over, +/-", "[mm] (blank = 0.0005 with it)",
        "what is left of the discs' size [mm] once the ring pins are chosen for it, with a disc edge tolerance or where the "
        "tolerance is found (default 0.0005).", limit=">= 0")
    tolerance_band: bool = _give_input(
        False, "tolerance_band", "Find the tolerance it stands", "",
        "find how far the discs and ring pins may be off, and the band for the disc's edge by place on the lobe, as graph, table "
        "and DXF limit curves.")
    elasticity: str = _give_input(
        "contact", "elasticity", "What Gives", "(whole: housing, discs, output pins too)",
        "what gives under the load: contact (the contacts, the eccentric's bearing and the ring pins' own give), or whole: the "
        "housing, the discs' bodies and the output pins too, all discs together (default contact).", choices=("contact", "whole"))
    housing_outside: str = _give_input(
        "free", "housing_outside", "Housing Outside", "(held: in a stiff frame)",
        "with whole elasticity: the housing is free to go out of round (free), or held all round its outside (held) "
        "(default free).", choices=("free", "held"))
    housing_modulus: Optional[float] = _give_input(
        None, "housing_modulus", "Housing Modulus", "[GPa] (blank = as the discs)",
        "with whole elasticity: elastic modulus of the housing [GPa], about 70 for aluminium (default: as disc and pins).", limit="> 0")
    output_pin_ends: str = _give_input(
        "both", "output_pin_ends", "Output Pins Built In", "(at both ends, or one)",
        "with whole elasticity: the output pins are built in at both ends or only at one, at the faces of the discs "
        "(default both).", choices=("both", "one"))

    def __post_init__(self) -> None:
        check_limits(self)
        missing = [name for name, value in (("number of ring pins", self.pins), ("pin circle diameter", self.pin_circle),
                                            ("ring pin diameter", self.pin_diameter),
                                            ("eccentricity", self.eccentricity)) if value is None]
        if missing:
            raise ValueError(f"A cycloidal reducer needs: {', '.join(missing)}.")
        if not 4 <= self.pins <= MOST_PINS:
            raise ValueError(f"The number of ring pins must be from 4 to {MOST_PINS} (got {self.pins}).")
        if not 1 <= self.discs <= MOST_DISCS:
            raise ValueError(f"The number of discs must be from 1 to {MOST_DISCS} (got {self.discs}).")
        if ((self.flank_clearance is not None or self.tip_clearance is not None)
                and (self.pin_radius_change is not None or self.pin_circle_change is not None)):
            raise ValueError("Give the clearances (flank, tip and valley) or the changes of the pin radius and pin "
                             "circle that make them, not both.")
        if self.output_pins:
            if self.output_pins < 3:
                raise ValueError(f"Give at least 3 output pins, or 0 for none (got {self.output_pins}).")
            if self.output_circle is None or self.output_pin_diameter is None:
                raise ValueError("The output pins need the diameter of their circle and their own diameter.")
        if self.torque is not None and not self.disc_width > 0:
            raise ValueError("The load needs the width of a disc (--cycloid-disc-width).")
        if self.searched:
            if self.torque is None:
                raise ValueError("A searched profile needs the output torque (--cycloid-torque).")
            if self.pin_radius_change is not None or self.pin_circle_change is not None:
                raise ValueError("A searched profile takes the place of the changes of the pin radius and pin circle: "
                                 "leave them out.")
            if self.flank_clearance and self.preload:
                raise ValueError("Give a searched profile a preload or a flank clearance, not both.")
        if self.pin_give == "searched":
            if self.torque is None:
                raise ValueError("A searched give of the ring pins needs the output torque (--cycloid-torque).")
            if not self.pin_error and not self.disc_error:
                raise ValueError("The give of the ring pins is searched for the error of their places: give "
                                 "--cycloid-pin-error (or --cycloid-disc-error).")
            if self.pin_bore is not None or self.pin_stiffness is not None:
                raise ValueError("A searched give of the ring pins takes the place of their bore and stiffness: leave them out.")
        elif self.pressure_limit is not None and not (self.disc_error or self.tolerance_band):
            raise ValueError("The pressure limit is for --cycloid-pin-give searched, --cycloid-disc-error or --cycloid-tolerance-band.")
        if self.whole:
            if self.torque is None:
                raise ValueError("Whole elasticity needs the output torque (--cycloid-torque).")
            if not self.bore:
                raise ValueError("Whole elasticity needs the bore of the discs (--cycloid-bore).")
        else:
            for value, flag in ((self.housing_outside != "free", "housing-outside"), (self.housing_modulus is not None, "housing-modulus"),
                                (self.output_pin_ends != "both", "output-pin-ends")):
                if value:
                    raise ValueError(f"--cycloid-{flag} has no effect without --cycloid-elasticity whole.")
        if self.pin_bore is not None:
            HollowPin(0.5 * self.pin_diameter, 0.5 * self.pin_bore, 1.0)       # raises outside its limits
        if not self.searched and self.preload is not None:
            raise ValueError("The preload is of a searched profile: give --cycloid-profile balanced, even_force, "
                             "low_pressure or low_friction.")

    @property
    def searched(self) -> bool:
        return self.profile != "given"

    @property
    def whole(self) -> bool:
        return self.elasticity == "whole"

    @property
    def interference(self) -> float:
        """The preload (mm) of a searched profile."""

        if self.preload is None:
            return 0.0 if self.flank_clearance else PRELOAD
        return float(self.preload)


class Trochoid:
    """The path of the ring pins' centres seen from the disc, and curves parallel to it."""

    def __init__(self, pins: int, radius: float, eccentricity: float):
        self.pins, self.radius, self.eccentricity = int(pins), float(radius), float(eccentricity)
        self.shortening = self.eccentricity * self.pins / self.radius

    def point(self, phi, inside: float = 0.0) -> np.ndarray:
        """Points ``inside`` (mm) of the curve, along its normal; an array ``(..., 2)``."""

        one, many = np.exp(1j * np.asarray(phi, dtype=float)), np.exp(1j * self.pins * np.asarray(phi, dtype=float))
        found = self.radius * one - self.eccentricity * many - inside * self._normal(one, many)
        return np.stack([found.real, found.imag], axis=-1)

    def _normal(self, one, many):
        n = one - self.shortening * many
        return n / np.abs(n)

    def normal(self, phi) -> np.ndarray:
        """Unit normal, outwards."""

        n = self._normal(np.exp(1j * np.asarray(phi, dtype=float)), np.exp(1j * self.pins * np.asarray(phi, dtype=float)))
        return np.stack([n.real, n.imag], axis=-1)

    def curvature(self, cos_psi) -> np.ndarray:
        """Curvature (1/mm) where ``cos((N - 1) phi) = cos_psi``, positive where the curve bulges outwards."""

        k, n = self.shortening, self.pins
        cos_psi = np.asarray(cos_psi, dtype=float)
        return (1 + n * k * k - (n + 1) * k * cos_psi) / (self.radius * (1 + k * k - 2 * k * cos_psi) ** 1.5)

    def curvature_extremes(self) -> List[float]:
        """The curvature at the valley, at the tip and, where there is one, at its extreme between them."""

        k, n = self.shortening, self.pins
        places = [1.0, -1.0]
        middle = (3 * (1 + n * k * k) - (n + 1) * (1 + k * k)) / ((n + 1) * k)
        if -1 < middle < 1:
            places.append(middle)
        return [float(v) for v in self.curvature(places)]

    def smallest_outward_radius(self) -> float:
        """Smallest radius of curvature (mm) where the curve bulges outwards."""

        return 1.0 / max(self.curvature_extremes())

    def height(self, points: np.ndarray, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(distance, phi)``: signed distance (mm) of points from the curve, positive outside, and the
        parameter of their foot, searched from ``phi`` (near it) on."""

        phi = np.array(phi, dtype=float)
        k, n = self.shortening, self.pins
        for _ in range(30):
            away = points - self.point(phi)
            normal = self.normal(phi)
            tangent = np.stack([-normal[..., 1], normal[..., 0]], axis=-1)
            speed = self.radius * np.sqrt(1 + k * k - 2 * k * np.cos((n - 1) * phi))
            along = np.sum(away * tangent, axis=-1)
            # Newton: the foot moves along / (1 + curvature * distance) on the curve.
            bend = 1 + self.curvature(np.cos((n - 1) * phi)) * np.sum(away * normal, axis=-1)
            step = along / (speed * np.maximum(bend, 0.1))
            phi += step
            if np.max(np.abs(step), initial=0.0) < 1e-15:
                break
        return np.sum((points - self.point(phi)) * self.normal(phi), axis=-1), phi


class DiscCurve:
    """The edge of the disc: ``inside`` (mm) of the path of the pins it is made for, and the relief more."""

    def __init__(self, path: Trochoid, inside: float, relief: Optional[Callable[..., np.ndarray]] = None):
        self.path, self.inside, self.relief = path, float(inside), relief

    def _place(self, phi) -> Tuple[np.ndarray, np.ndarray]:
        """Points and outward normals with a relief: the line that circles of the radius ``inside + g`` about the
        points of the path all touch, so that a pin there has exactly the clearance ``g``."""

        path, psi = self.path, (self.path.pins - 1) * np.asarray(phi, dtype=float)
        normal = path.normal(phi)
        speed = path.radius * np.sqrt(1 + path.shortening ** 2 - 2 * path.shortening * np.cos(psi))
        slope = (self.relief(psi, 1) * (path.pins - 1) / speed)[..., None]
        tangent = np.stack([-normal[..., 1], normal[..., 0]], axis=-1)
        out = np.sqrt(1 - slope ** 2) * normal + slope * tangent
        return path.point(phi) - (self.inside + self.relief(psi))[..., None] * out, out

    def point(self, phi) -> np.ndarray:
        return self.path.point(phi, self.inside) if self.relief is None else self._place(phi)[0]

    def height(self, points: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Distance (mm) of points from the edge, positive outside, searched from ``phi`` on."""

        if self.relief is None:
            return self.path.height(points, phi)[0] + self.inside
        phi = np.array(phi, dtype=float)
        for _ in range(60):
            edge, normal = self._place(phi)
            away = points - edge
            along = away[..., 1] * normal[..., 0] - away[..., 0] * normal[..., 1]
            psi = (self.path.pins - 1) * phi
            speed = self.path.radius * np.sqrt(1 + self.path.shortening ** 2 - 2 * self.path.shortening * np.cos(psi))
            # Foot of the point: nearly Newton's step, the relief left out of the slope.
            bend = self.path.curvature(np.cos(psi))
            step = along / (speed * np.maximum(1 - self.inside * bend + bend * np.sum(away * normal, axis=-1), 0.05))
            phi += step
            if np.max(np.abs(step), initial=0.0) < 1e-14:
                break
        edge, normal = self._place(phi)
        return np.sum((points - edge) * normal, axis=-1)

    def curvature(self, psi) -> np.ndarray:
        """Curvature (1/mm) of the edge, positive where it bulges outwards."""

        bulge = self.path.curvature(np.cos(psi))
        found = bulge / (1 - self.inside * bulge)
        if self.relief is not None:
            k, n, psi = self.path.shortening, self.path.pins, np.asarray(psi, dtype=float)

            def stretch(at):
                c = np.cos(at)
                return self.path.radius * np.sqrt(1 + k * k - 2 * k * c) / (n - 1) * (1 - self.inside * self.path.curvature(c))
            one, h = stretch(psi), 1e-5
            found = found + (self.relief(psi, 2) - self.relief(psi, 1) * (stretch(psi + h) - stretch(psi - h)) / (2 * h)
                             / one) / one ** 2
        return found


@dataclass
class CycloidalDrive:
    """A cycloidal reducer as made."""

    asked: CycloidalParameters
    pin_radius_change: float          # dr (mm)
    pin_circle_change: float          # dR (mm)
    lobe: ProfileSegment              # one lobe of the disc, from valley to valley about the first tip
    shape_tolerance: float
    shape_error: float
    housing_bore: float               # radius (mm)
    housing_radius: float
    relief: Optional[Relief] = None   # clearance of a searched profile, in place of dr and dR
    load: Optional[LoadResult] = None
    load_theoretical: Optional[LoadResult] = None    # the same with the theoretical profile without clearance
    pins_tried: List[Tried] = field(default_factory=list)    # of a searched give of the ring pins, from rigid to soft
    tolerances: Optional[Tolerances] = None                  # what it stands, if asked for
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def pins(self) -> int:
        return int(self.asked.pins)

    @property
    def lobes(self) -> int:
        return self.pins - 1

    @property
    def pin_circle_radius(self) -> float:
        return 0.5 * float(self.asked.pin_circle)

    @property
    def pin_radius(self) -> float:
        return 0.5 * float(self.asked.pin_diameter)

    @property
    def seat_clearance(self) -> float:
        """By how much (mm) the radius of the seats is larger than that of the ring pins."""

        return float(self.asked.seat_clearance or 0.0)

    @property
    def held_radius(self) -> float:
        """Radius (mm) of a pin in the centre of its seat that stands for the real one pressed back in it."""

        return self.pin_radius - self.seat_clearance

    @property
    def hollow_pin(self) -> Optional[HollowPin]:
        return hollow_ring_pin(self.asked)

    @property
    def eccentricity(self) -> float:
        return float(self.asked.eccentricity)

    @property
    def path(self) -> Trochoid:
        """Path of the real pins' centres."""

        return Trochoid(self.pins, self.pin_circle_radius, self.eccentricity)

    @property
    def made_path(self) -> Trochoid:
        """Path of the pins that the disc is made for; the disc is ``made_radius`` inside it."""

        return Trochoid(self.pins, self.pin_circle_radius + self.pin_circle_change, self.eccentricity)

    @property
    def made_radius(self) -> float:
        return self.held_radius + self.pin_radius_change

    @property
    def edge(self) -> DiscCurve:
        """The edge of the disc."""

        return DiscCurve(self.made_path, self.made_radius, self.relief)

    def _relieved(self, psi: float) -> float:
        return 0.0 if self.relief is None else float(self.relief(psi))

    @property
    def tip_radius(self) -> float:
        """Radius (mm) of the disc at the tips of the lobes."""

        return self.made_path.radius + self.eccentricity - self.made_radius - self._relieved(np.pi)

    @property
    def valley_radius(self) -> float:
        return self.made_path.radius - self.eccentricity - self.made_radius - self._relieved(0.0)

    @property
    def tip_clearance(self) -> float:
        """Clearance (mm) of a pin at the tip of a lobe."""

        return self.pin_radius_change - self.pin_circle_change + self._relieved(np.pi)

    @property
    def valley_clearance(self) -> float:
        return self.pin_radius_change - self.pin_circle_change + self._relieved(0.0)

    @property
    def hole_radius(self) -> float:
        """Radius (mm) of the output holes; 0 without output pins."""

        if not self.asked.output_pins:
            return 0.0
        return 0.5 * (float(self.asked.output_pin_diameter) + float(self.asked.output_clearance)) + self.eccentricity

    @property
    def stack_width(self) -> float:
        """Width (mm) of all discs with the gaps between them."""

        return self.asked.discs * self.asked.disc_width + (self.asked.discs - 1) * self.asked.disc_gap

    def disc_turn(self, disc: int) -> float:
        """Turn (rad) of the lobes of a disc (0, 1, ...) against its output holes, in its own frame.

        The eccentrics stand at equal angles, ``2 pi disc / discs``, and all output holes are in line, so the
        lobes of the other discs stand ``1 / discs`` of a lobe pitch apart from hole to lobe."""

        return -2 * np.pi * disc / (self.asked.discs * self.lobes)

    def same_part(self, disc: int) -> int:
        """The first disc that is the same part, as it is or turned over."""

        holes, count = self.asked.output_pins, self.asked.discs
        for other in range(disc):
            for side in (1, -1):
                # Turned by a pitch of the holes the lobes must match: difference = j * Z / holes (mod 1).
                away = (disc - side * other) / count
                turns = np.arange(holes) * self.lobes / holes if holes else [away]
                if any(abs((away - t + 0.5) % 1.0 - 0.5) < 1e-9 for t in turns):
                    return other
        return disc

    def discs_to_make(self) -> List[int]:
        """The discs that are different parts."""

        return [disc for disc in range(self.asked.discs) if self.same_part(disc) == disc]

    def disc_outline(self, disc: int = 0) -> GearOutline:
        """A disc in its own frame with its bore and output holes."""

        turn, step = self.disc_turn(disc), 2 * np.pi / self.lobes
        outer = [turned(self.lobe, turn + k * step) for k in range(self.lobes)]
        holes = []
        if self.asked.bore > 0:
            holes.append([circle("bore", (0.0, 0.0), 0.5 * self.asked.bore)])
        for x, y in self.output_centres():
            holes.append([circle("output hole", (x, y), self.hole_radius)])
        return GearOutline(outer=outer, holes=holes)

    def limit_outline(self, disc: int, side: int) -> List[ProfileSegment]:
        """The edge of a disc at its limit outwards (``side`` 1) or inwards (-1), or in the middle of its band (0)."""

        off = self.tolerances.band.edge(side)

        def relief(psi, derivative: int = 0):
            return (0.0 if self.relief is None else self.relief(psi, derivative)) - off(psi, derivative)
        lobe = _lobe(DiscCurve(self.made_path, self.made_radius, relief), self.shape_tolerance)[0]
        return [turned(lobe, self.disc_turn(disc) + k * 2 * np.pi / self.lobes) for k in range(self.lobes)]

    def height_share(self, psi) -> np.ndarray:
        """Height of a place on a lobe over the valley, as a share of the height of the tip."""

        reach = np.hypot(*np.moveaxis(self.edge.point(np.asarray(psi, dtype=float) / self.lobes), -1, 0))
        return (reach - self.valley_radius) / (self.tip_radius - self.valley_radius)

    def output_centres(self) -> np.ndarray:
        """Centres of the output pins, and of the holes in the frame of a disc."""

        count = self.asked.output_pins
        if not count:
            return np.zeros((0, 2))
        angles = 2 * np.pi * np.arange(count) / count
        return 0.5 * float(self.asked.output_circle) * np.column_stack([np.cos(angles), np.sin(angles)])

    def pin_centres(self, disc: int = 0) -> np.ndarray:
        """Centres of the ring pins; in larger seats as a disc presses them back, the first eccentric towards +x."""

        angles = 2 * np.pi * np.arange(self.pins) / self.pins
        ways = np.column_stack([np.cos(angles), np.sin(angles)])
        if not self.seat_clearance:
            return self.pin_circle_radius * ways
        eccentric = 2 * np.pi * disc / self.asked.discs
        away = ways - self.path.shortening * np.array([np.cos(eccentric), np.sin(eccentric)])
        return self.pin_circle_radius * ways + self.seat_clearance * away / np.hypot(*away.T)[:, None]

    def disc_place(self, disc: int = 0, alpha: float = 0.0) -> Tuple[Tuple[float, float], float]:
        """Centre and turn of a disc's own frame in the drive at the angle ``alpha`` (rad) of the eccentric."""

        angle = alpha + 2 * np.pi * disc / self.asked.discs
        return ((self.eccentricity * float(np.cos(angle)), self.eccentricity * float(np.sin(angle))),
                -alpha / self.lobes)

    def has_housing(self) -> bool:
        """Whether the housing reaches the pins, to hold them in seats."""

        return abs(self.housing_bore - self.pin_circle_radius) < self.pin_radius and (
            self.housing_radius > self.pin_circle_radius + self.pin_radius)

    def housing_outline(self) -> Optional[GearOutline]:
        """The housing with a seat for each ring pin, or ``None`` when its bore clears the pins."""

        if not self.has_housing():
            return None
        R, r, h = self.pin_circle_radius, self.pin_radius + self.seat_clearance, self.housing_bore
        # The corner between bore and seat: at h from the axis and r from the seat's centre.
        half = float(np.arccos((h * h + R * R - r * r) / (2 * h * R)))
        corner = np.array([h * np.cos(half), h * np.sin(half)])
        opening = float(np.arctan2(corner[1], corner[0] - R))      # of the corner, seen from the seat's centre
        pitch = 2 * np.pi / self.pins
        seat = arc("seat", (R, 0.0), r, -opening, opening)
        land = arc("bore", (0.0, 0.0), h, half, pitch - half)
        loop = [turned(one, k * pitch) for k in range(self.pins) for one in (seat, land)]
        return GearOutline(outer=[circle("housing", (0.0, 0.0), self.housing_radius)], holes=[loop])

    def gaps(self, alpha: float, turn: float = 0.0) -> np.ndarray:
        """Clearance (mm) of each ring pin to a disc with the eccentric at ``alpha``, the disc turned by
        ``turn`` (rad) from its place in the middle of the play; negative: they overlap."""

        angles = 2 * np.pi * np.arange(self.pins) / self.pins
        beta = -alpha / self.lobes + turn
        centre = self.eccentricity * np.exp(1j * alpha)
        seen = (self.pin_circle_radius * np.exp(1j * angles) - centre) * np.exp(-1j * beta)
        return self.edge.height(np.stack([seen.real, seen.imag], axis=-1), angles + alpha / self.lobes) - self.held_radius

    def least_gap(self) -> float:
        """Smallest clearance (mm) of a pin in the middle of the play, over a whole turn of a lobe past it."""

        phi = np.linspace(0.0, np.pi / self.lobes, 721)
        height = self.edge.height(self.path.point(phi), phi)
        return float(height.min() - self.held_radius)

    def play(self, alpha: float) -> float:
        """Angle (rad) by which a disc can turn with the eccentric held at ``alpha``, from flank to flank."""

        largest = 0.25 * np.pi / self.lobes

        def first_touch(side):
            if self.gaps(alpha).min() <= 0:
                return 0.0
            far = largest * 1e-3
            while self.gaps(alpha, side * far).min() > 0:
                far *= 2
                if far > largest:
                    return largest
            return brentq(lambda t: self.gaps(alpha, side * t).min(), 0.0, far, xtol=1e-13)
        return first_touch(1.0) + first_touch(-1.0)

    def play_range(self) -> Tuple[float, float]:
        """Least and greatest :meth:`play` (rad) while the eccentric turns."""

        # It repeats each time the eccentric has passed from one pin to the next.
        found = [self.play(a) for a in np.arange(PLAY_STEPS) / PLAY_STEPS * 2 * np.pi / self.pins]
        return min(found), max(found)

    def output_play(self) -> float:
        """Angle (rad) by which the clearance of the output holes lets a disc turn, mean over a turn of the eccentric."""

        angles = np.linspace(0.0, 2 * np.pi / self.asked.output_pins, 361)[:, None]
        arm = np.sin(angles - 2 * np.pi * np.arange(self.asked.output_pins) / self.asked.output_pins)
        each = self.asked.output_clearance / self.asked.output_circle
        return float(np.mean(each / arm.max(1) - each / arm.min(1)))

    def load_setup(self) -> Setup:
        """What the calculation of the load needs."""

        return load_setup(self.asked)

    def load_mesh(self, places: Places, error: np.ndarray) -> Mesh:
        """The disc against the pins at ``places``, which stand ``error`` (mm) farther away."""

        phi = places.psi / self.lobes
        gap = self.edge.height(self.path.point(phi), phi) - self.held_radius
        return cycloidal_load.mesh_of(self.load_setup(), places, gap + error, self.edge.curvature(places.psi))

    def webs(self) -> Dict[str, float]:
        """Thinnest material (mm) between the lobes, the output holes and the bore, over all discs."""

        found: Dict[str, float] = {}
        bore = 0.5 * float(self.asked.bore)
        if bore > 0:
            found["bore to valley"] = self.valley_radius - bore
        centres = self.output_centres()
        if len(centres):
            circle_radius, hole = 0.5 * float(self.asked.output_circle), self.hole_radius
            phi = np.linspace(0.0, 2 * np.pi, 40 * self.lobes + 1)
            edge = self.edge.point(phi)
            near = np.inf
            for disc in range(self.asked.discs):
                c, s = np.cos(self.disc_turn(disc)), np.sin(self.disc_turn(disc))
                shown = edge @ np.array([[c, s], [-s, c]])
                near = min(near, *(float(np.hypot(*(shown - centre).T).min()) for centre in centres))
            found["output hole to lobes"] = near - hole if circle_radius < self.valley_radius else -hole
            found["between output holes"] = 2 * (circle_radius * np.sin(np.pi / len(centres)) - hole)
            if bore > 0:
                found["bore to output hole"] = circle_radius - hole - bore
        return found


# --- Curves ------------------------------------------------------------------------------------

def circle(role: str, centre: Tuple[float, float], radius: float) -> ProfileSegment:
    return arc(role, centre, radius, 0.0, 2 * np.pi)


def arc(role: str, centre: Tuple[float, float], radius: float, start: float, end: float) -> ProfileSegment:
    """A counter-clockwise arc."""

    def tangent(angle):
        return (-float(np.sin(angle)), float(np.cos(angle)))
    return ProfileSegment(role=role, side=None, curve=Arc(center=(float(centre[0]), float(centre[1])), radius=float(radius),
                                                          start_angle=float(start), end_angle=float(end)),
                          start_tangent=tangent(start), end_tangent=tangent(end))


def turned(seg: ProfileSegment, angle: float) -> ProfileSegment:
    """A curve turned about the origin."""

    c, s = float(np.cos(angle)), float(np.sin(angle))

    def rot(v):
        return (c * v[0] - s * v[1], s * v[0] + c * v[1])
    if isinstance(seg.curve, Arc):
        curve = Arc(center=rot(seg.curve.center), radius=seg.curve.radius, start_angle=seg.curve.start_angle + angle,
                    end_angle=seg.curve.end_angle + angle)
    else:
        curve = Spline(vertices=[rot(v) for v in seg.curve.vertices], start_tangent=rot(seg.curve.start_tangent),
                       end_tangent=rot(seg.curve.end_tangent))
    return ProfileSegment(role=seg.role, side=seg.side, curve=curve, start_tangent=rot(seg.start_tangent),
                          end_tangent=rot(seg.end_tangent), smooth=seg.smooth)


def _lobe(edge: DiscCurve, tolerance: float) -> Tuple[ProfileSegment, float]:
    """One lobe, from the valley on +x to the next, as a spline within ``tolerance``, and how far it is off."""

    end = 2 * np.pi / (edge.path.pins - 1)
    points, tangents = segmentation.fit_curve(edge.point(np.linspace(0.0, end, LOBE_POINTS)), tolerance)
    # In the valleys the curve is square to the radius.
    tangents = ((0.0, 1.0), (-float(np.sin(end)), float(np.cos(end))))
    drawn = segmentation.dxf_reading(points, tangents)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(drawn, axis=0).T))])
    exact = edge.point(np.linspace(0.0, end, LOBE_POINTS))
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(exact, axis=0).T))])
    guess = np.interp(along / along[-1], length / length[-1], np.linspace(0.0, end, LOBE_POINTS))
    curve = Spline(vertices=[(float(x), float(y)) for x, y in points], start_tangent=tangents[0], end_tangent=tangents[1])
    return (ProfileSegment(role="lobe", side=None, curve=curve, start_tangent=tangents[0], end_tangent=tangents[1],
                           smooth=True), float(np.abs(edge.height(drawn, guess)).max()))


# --- Making it ---------------------------------------------------------------------------------

def changes_for(asked: CycloidalParameters) -> Tuple[float, float]:
    """``(dr, dR)``: as given, or for the clearances given."""

    if asked.pin_radius_change is not None or asked.pin_circle_change is not None:
        return float(asked.pin_radius_change or 0.0), float(asked.pin_circle_change or 0.0)
    flank = float(asked.flank_clearance or 0.0)
    tip = flank if asked.tip_clearance is None else float(asked.tip_clearance)
    if tip == flank:
        return flank, 0.0
    R, e = 0.5 * asked.pin_circle, asked.eccentricity
    path = Trochoid(asked.pins, R, e)
    phi = np.linspace(0.0, np.pi / (asked.pins - 1), 721)
    real = path.point(phi)

    def least(dR):
        # Tip and valley lie on the radius: their clearance is exactly dr - dR.
        height, _ = Trochoid(asked.pins, R + dR, e).height(real, phi)
        return float(height.min()) + tip + dR
    if tip < flank:
        raise ValueError(f"The clearance at tips and valleys ({tip:g} mm) must not be smaller than on the flanks "
                         f"({flank:g} mm): a pin circle change takes more off at the tips.")
    first = -(tip - flank) / (1 - np.sqrt(1 - path.shortening ** 2))
    low, high = 1.5 * first, 0.5 * first
    if not R + low > e * asked.pins or not (least(low) - flank) * (least(high) - flank) < 0:
        raise ValueError(f"No disc has {flank:g} mm of clearance on the flanks and {tip:g} mm at tips and valleys with "
                         "this pin circle and eccentricity: bring the two closer together.")
    dR = float(brentq(lambda value: least(value) - flank, low, high, xtol=1e-14))
    return tip + dR, dR


def hollow_ring_pin(asked: CycloidalParameters) -> Optional[HollowPin]:
    """The ring pins as rings, if they are hollow."""

    if asked.pin_bore is None or not asked.disc_width > 0:
        return None
    return HollowPin(0.5 * asked.pin_diameter, 0.5 * asked.pin_bore, float(asked.disc_width), 1e3 * asked.modulus)


def load_setup(asked: CycloidalParameters) -> Setup:
    """The inputs of :mod:`.cycloidal_load` (N, mm)."""

    def per_mm(value):
        return None if value is None else 1e3 * float(value)
    hollow, give = hollow_ring_pin(asked), per_mm(asked.pin_stiffness)
    if hollow is not None:
        give = 1 / (1 / hollow.stiffness + (0.0 if give is None else 1 / give))
    bodies = None
    if asked.whole:
        bodies = Bodies(
            housing_radius=housing_radius(asked), length=asked.discs * asked.disc_width + (asked.discs - 1) * asked.disc_gap,
            gap=float(asked.disc_gap), housing_modulus=1e3 * float(asked.housing_modulus or asked.modulus),
            housing_held=asked.housing_outside == "held", bore=0.5 * float(asked.bore),
            output_pin_radius=0.5 * float(asked.output_pin_diameter or 0.0), output_both=asked.output_pin_ends == "both",
            output_clearance=float(asked.output_clearance))
    return Setup(pins=asked.pins, pin_circle_radius=0.5 * asked.pin_circle, pin_radius=0.5 * asked.pin_diameter,
                 eccentricity=float(asked.eccentricity), width=float(asked.disc_width), torque=1e3 * float(asked.torque),
                 discs=asked.discs, modulus=1e3 * asked.modulus, friction=float(asked.friction),
                 bearing_stiffness=per_mm(asked.bearing_stiffness), pin_stiffness=give,
                 pin_wall=None if hollow is None else hollow.wall,
                 output_pins=asked.output_pins, output_circle_radius=0.5 * float(asked.output_circle or 0.0),
                 pin_error=float(asked.pin_error), disc_error=float(asked.disc_error),
                 size_error=size_left(asked) if asked.disc_error else 0.0, bodies=bodies)


def size_left(asked: CycloidalParameters) -> float:
    """What is left of the discs' size (mm) once the pins are chosen for it."""

    return SIZE_LEFT if asked.size_error is None else float(asked.size_error)


def housing_radius(asked: CycloidalParameters) -> float:
    """Outside of the housing (mm)."""

    return (0.5 * asked.pin_circle + HOUSING_WALL * 0.5 * asked.pin_diameter if asked.housing_diameter is None
            else 0.5 * float(asked.housing_diameter))


def searched_relief(asked: CycloidalParameters) -> Relief:
    """The profile that the torque and the aim ask for."""

    if not asked.eccentricity * asked.pins < 0.5 * asked.pin_circle:
        raise ValueError("The eccentricity must be below R / N.")
    least = -asked.interference if asked.interference else float(asked.flank_clearance or 0.0)

    def made(setup: Setup) -> Relief:
        return cycloidal_load.best_relief(setup, asked.profile, least=least, tip=float(asked.tip_clearance or 0.0),
                                          no_play=asked.interference > 0)
    setup = load_setup(asked)
    exact = made(replace(setup, disc_error=0.0, size_error=0.0))
    if not asked.disc_error:
        return exact
    # Made for exact discs, or for discs with these errors: whichever stands more of them.
    limit = pressure_limit(asked)
    if _stands(asked, exact, limit).tolerance() >= asked.disc_error:
        return exact
    try:
        other = made(setup)
    except ValueError:
        return exact
    return max((exact, other), key=lambda one: _stands(asked, one, limit).tolerance())


def pressure_limit(asked: CycloidalParameters) -> float:
    """What the largest pressure (N/mm^2) may be with errors: as given, or a share above that of the theoretical profile."""

    if asked.pressure_limit is not None:
        return float(asked.pressure_limit)
    setup = replace(load_setup(asked), pin_error=0.0, disc_error=0.0, size_error=0.0, pin_stiffness=None, pin_wall=None,
                    bodies=None)
    plain = cycloidal_load.examine(setup, lambda places, error: cycloidal_load.relieved_mesh(setup, places, Relief(), error))
    return cycloidal_tolerance.PRESSURE_RISE * plain.peak_pressure


def _stands(asked: CycloidalParameters, relief: Optional[Relief], limit: float) -> Trials:
    """The design in many positions with random errors."""

    drive = _sketch(asked, relief)
    return Trials(drive.load_setup(), drive.load_mesh, limit)


def _made_for(asked: CycloidalParameters) -> Tuple[float, float]:
    """``(dr, dR)`` of the disc, after the limits of the sizes."""

    N, R, r, e = asked.pins, 0.5 * asked.pin_circle, 0.5 * asked.pin_diameter, asked.eccentricity
    c = float(asked.seat_clearance or 0.0)
    if not e * N < R:
        raise ValueError(f"The eccentricity must be below R / N = {R / N:.4f} mm (got {e:g}): from there on the lobes "
                         "have loops (shortening coefficient K1 = e N / R not below 1).")
    if not r < R * np.sin(np.pi / N):
        raise ValueError(f"The ring pins overlap: {N} pins on a circle of {2 * R:g} mm must be thinner than "
                         f"{2 * R * np.sin(np.pi / N):.4f} mm (got {2 * r:g}).")
    if c and not (r + c < R * np.sin(np.pi / N) and c < 0.1 * r):
        raise ValueError(f"The seat clearance must be below a tenth of the ring pins' radius ({0.1 * r:.4f} mm) and leave material "
                         f"between the seats (got {c:g} mm).")
    dr, dR = (0.0, 0.0) if asked.searched else changes_for(asked)
    made = Trochoid(N, R + dR, e)
    if not made.shortening < 1:
        raise ValueError(f"The pin circle change {dR:g} mm leaves a radius of {R + dR:.4f} mm, which must stay above "
                         f"e N = {e * N:.4f} mm.")
    if not r - c + dr > 0:
        raise ValueError(f"The pin radius change {dr:g} mm must leave a radius above 0 (the pins have {r:g} mm).")
    if not r - c + dr < made.smallest_outward_radius():
        raise ValueError(f"The disc would be undercut: its lobes allow pins of less than "
                         f"{2 * (made.smallest_outward_radius() - dr):.4f} mm in diameter (got {2 * r:g}). Thinner pins, "
                         "a smaller eccentricity or a larger pin circle help.")
    return dr, dR


def _sketch(asked: CycloidalParameters, relief: Optional[Relief]) -> CycloidalDrive:
    """The reducer for the load alone, without drawing it."""

    dr, dR = _made_for(asked)
    none = ProfileSegment(role="lobe", side=None, curve=Spline(vertices=[], start_tangent=(0, 1), end_tangent=(0, 1)),
                          start_tangent=(0, 1), end_tangent=(0, 1))
    return CycloidalDrive(asked=asked, pin_radius_change=dr, pin_circle_change=dR, lobe=none, shape_tolerance=0.0,
                          shape_error=0.0, housing_bore=0.0, housing_radius=0.0, relief=relief)


def _load_of(asked: CycloidalParameters, relief: Optional[Relief] = None) -> LoadResult:
    """The load alone, without drawing the disc."""

    if asked.searched and relief is None:
        relief = searched_relief(asked)
    drive = _sketch(asked, relief)
    return cycloidal_load.examine(drive.load_setup(), drive.load_mesh)


def _find_pins(asked: CycloidalParameters) -> Tuple[CycloidalParameters, List[Tried], Optional[Relief]]:
    """The inputs with the give of the ring pins that their errors ask for, and all that was tried."""

    plain = replace(asked, pin_give="given", pressure_limit=asked.pressure_limit if asked.disc_error else None)
    radius, width, modulus = 0.5 * asked.pin_diameter, float(asked.disc_width), 1e3 * asked.modulus
    foil = HollowPin(radius, cycloidal_pins.MOST_HOLLOW * radius, width, modulus)

    def with_give(stiffness: Optional[float]) -> CycloidalParameters:
        if stiffness is None:
            return plain
        pin = cycloidal_pins.hollow_pin(radius, width, modulus, stiffness)
        return replace(plain, pin_stiffness=1e-3 * stiffness) if pin is None else replace(
            plain, pin_bore=float(np.round(2 * pin.bore, 2)))
    if asked.disc_error:
        return _find_tolerant(asked, with_give, 1.01 * foil.stiffness)
    best, tried = cycloidal_pins.best_give(lambda k: _load_of(with_give(k)), asked.pin_error, 1.01 * foil.stiffness,
                                           asked.pressure_limit)
    return with_give(best.stiffness), tried, None


def _find_tolerant(asked: CycloidalParameters, with_give: Callable[[Optional[float]], CycloidalParameters], softest: float
                   ) -> Tuple[CycloidalParameters, List[Tried], Optional[Relief]]:
    """The stiffest ring pins, and for them the lightest preload, with which the discs may be off as much as asked."""

    limit = pressure_limit(asked)
    preloads = PRELOADS if asked.searched and asked.preload is None and not asked.flank_clearance else (asked.preload,)
    tried: List[Tuple[Tried, CycloidalParameters, Optional[Relief]]] = []

    def attempt(stiffness: Optional[float]) -> bool:
        for preload in preloads:
            made = with_give(stiffness)
            if preload is not None and made.searched:
                made = replace(made, preload=preload)
            try:
                relief = searched_relief(made) if made.searched else None
            except ValueError:
                if tried:
                    return False
                raise
            trial = _stands(made, relief, limit)
            stands = trial.tolerance()
            tried.append((Tried(stiffness, _load_of(made, relief), made.interference if made.searched else None, stands), made, relief))
            if stands >= asked.disc_error:
                return True
            if not trial.light_enough(asked.disc_error):        # more preload would not help
                return False
        return False
    good = None
    if not attempt(None):
        first = stiffness = tried[0][0].load.peak_force / (cycloidal_pins.FIRST_GIVE * (asked.disc_error + asked.pin_error))
        while stiffness > softest and tried[-1][0].load.turn < cycloidal_pins.MOST_TURN * tried[0][0].load.turn:
            if attempt(stiffness):
                good = stiffness
                break
            stiffness /= 2
        if good is not None and good < first:
            low, high = np.log(good), np.log(2 * good)
            for _ in range(3):
                middle = 0.5 * (low + high)
                low, high = (middle, high) if attempt(float(np.exp(middle))) else (low, middle)
    enough = [one for one in tried if one[0].stands >= asked.disc_error]
    # The stiffest that stand it, or else what stands most.
    best = (max(enough, key=lambda one: np.inf if one[0].stiffness is None else one[0].stiffness) if enough else
            max(tried, key=lambda one: one[0].stands))
    order = sorted(tried, key=lambda one: -np.inf if one[0].stiffness is None else -one[0].stiffness)
    return best[1], [one[0] for one in order], best[2]


def make_drive(asked: CycloidalParameters, shape_tolerance: Optional[float] = None) -> CycloidalDrive:
    """The reducer for the inputs.

    Raises:
        ValueError: With the reason and the limit, when the disc or a part cannot be made.
    """

    _check_whole(asked)
    tried: List[Tried] = []
    relief: Optional[Relief] = None
    if asked.pin_give == "searched":
        asked, tried, relief = _find_pins(asked)
    if asked.torque is not None and asked.pin_bore is not None and asked.seat_clearance is None:
        # Whole micrometres, for the largest force; it moves the disc's edge and hardly changes the load.
        needed = hollow_ring_pin(asked).seat_clearance(_load_of(asked, relief).peak_force)
        asked = replace(asked, seat_clearance=float(np.ceil(1e3 * needed - 1e-9) / 1e3))
    dr, dR = _made_for(asked)
    N, R, r, e = asked.pins, 0.5 * asked.pin_circle, 0.5 * asked.pin_diameter, asked.eccentricity
    tolerance = 1e-4 if shape_tolerance is None else float(shape_tolerance)
    made, inside = Trochoid(N, R + dR, e), r - float(asked.seat_clearance or 0.0) + dr
    if relief is None and asked.searched:
        relief = searched_relief(asked)
    lobe, error = _lobe(DiscCurve(made, inside, relief), tolerance)
    if relief is not None and error > tolerance:       # measured a little more finely than it was fitted
        lobe, error = _lobe(DiscCurve(made, inside, relief), 0.7 * tolerance)
    reach = R + dR + 2 * e - inside        # of the lobes from the axis of the drive
    bore = max(R, reach + HOUSING_CLEARANCE * r) if asked.housing_bore is None else 0.5 * float(asked.housing_bore)
    outside = housing_radius(asked)
    drive = CycloidalDrive(asked=asked, pin_radius_change=dr, pin_circle_change=dR, lobe=lobe, shape_tolerance=tolerance,
                           shape_error=error, housing_bore=bore, housing_radius=outside, relief=relief, pins_tried=tried)
    _check(drive, reach)
    if asked.torque is not None:
        _load(drive)
        _check_pins(drive)
        _tolerances(drive)
    return drive


def _check_whole(asked: CycloidalParameters) -> None:
    """Limits of what gives as a whole."""

    if not asked.whole:
        return
    behind = housing_radius(asked) - 0.5 * asked.pin_circle - 0.5 * asked.pin_diameter - float(asked.seat_clearance or 0.0)
    if not behind > 0.1 * asked.pin_diameter:
        raise ValueError(f"The housing has {behind:.4f} mm of material behind the seats of the ring pins: whole elasticity needs more "
                         f"than {0.1 * asked.pin_diameter:g} mm (--cycloid-housing-diameter).")


def _tolerances(drive: CycloidalDrive) -> None:
    """What the discs and ring pins may be off, and the band by place on the lobes."""

    asked = drive.asked
    if not asked.disc_error and not asked.tolerance_band:
        return
    limit, setup = pressure_limit(asked), replace(drive.load_setup(), size_error=size_left(asked))
    trials = Trials(setup, drive.load_mesh, limit)
    even = trials.tolerance()
    found = Tolerances(limit=limit, even=even, both=_both_stand(drive, limit), loose=trials.light_enough(even + 3 * cycloidal_tolerance.FINE),
                       wander=max(one.wander(even * one.errors) for one in trials.each))
    if asked.tolerance_band:
        exact = replace(setup, pin_error=0.0, disc_error=0.0, size_error=0.0)
        quiet = Trial(exact, drive.load_mesh, limit, positions=cycloidal_tolerance.QUIET)
        check = Trial(setup, drive.load_mesh, limit, seed=cycloidal_tolerance.CHECK_SEED)
        found.band = cycloidal_tolerance.band(quiet, trials, check, even)
    drive.tolerances = found
    if asked.disc_error > even:
        drive.warnings.append(f"Tolerance: the discs are to be off by up to +/-{asked.disc_error:g} mm, but this design keeps its limits only "
                              f"up to +/-{even:.4f} mm. " + (
                                  "More preload helps (--cycloid-preload)." if found.loose else
                                  "Ring pins that give (--cycloid-pin-give searched), fewer pins, wider discs or less torque help."))
    if not even and not asked.disc_error:
        drive.notes.append("Tolerance: this design does not keep the limits even with exact discs.")


def _both_stand(drive: CycloidalDrive, limit: float) -> float:
    """Error (mm, +/-) that the discs' edges and the ring pins' places may both have."""

    setup = replace(drive.load_setup(), pin_error=0.0, size_error=size_left(drive.asked))
    pins = cycloidal_load.errors(replace(setup, pin_error=1.0), cycloidal_tolerance.TRIAL_POSITIONS, 5)
    return Trials(setup, drive.load_mesh, limit).tolerance(lambda one: one.errors - np.tile(pins, setup.together))


def _check_pins(drive: CycloidalDrive) -> None:
    """What one should know of ring pins that give."""

    asked, pin = drive.asked, drive.hollow_pin
    if drive.pins_tried and pin is None:
        if asked.pin_stiffness is None and asked.disc_error:
            if drive.pins_tried[0].stands is not None and any(one.stiffness is None and one.stands >= asked.disc_error
                                                              for one in drive.pins_tried):
                drive.notes.append("Ring pins: solid ones in close seats stand the tolerance asked for.")
        elif asked.pin_stiffness is None:
            drive.notes.append("Ring pins: solid ones in close seats are best here; pins that give would turn the output further under "
                               "load than they lower the pressure, or the limit is kept without them.")
        else:
            drive.notes.append(f"Ring pins: the give found, {asked.pin_stiffness:.0f} N/um, is less than that of a hollow pin; it has to "
                               "come from the seats or from the bending of the pins.")
    if pin is None:
        return
    needed = pin.seat_clearance(drive.load.peak_force)
    if drive.seat_clearance < needed - 1e-3:
        drive.warnings.append(f"Ring pins: in seats with {drive.seat_clearance:g} mm of radial clearance the hollow pins cannot widen "
                              f"freely under the largest force; they give less than calculated, without clearance "
                              f"{cycloidal_pins.CLOSE_SEAT} times less. Give the seats {needed:.4f} mm.")
    if asked.discs > 1:
        drive.notes.append("Ring pins: each disc needs pins of its own, as long as it is wide: the discs press them back in "
                           "different directions, and a pin through all discs would be stiffer.")


def _load(drive: CycloidalDrive) -> None:
    """Calculate the load of the disc, and of the theoretical one to compare with."""

    setup = drive.load_setup()
    drive.load = cycloidal_load.examine(setup, drive.load_mesh)
    plain = replace(drive, pin_radius_change=0.0, pin_circle_change=0.0, relief=None)
    drive.load_theoretical = cycloidal_load.examine(setup, plain.load_mesh)
    if not drive.load.converged:
        drive.warnings.append("Load: no balance was found in some positions; take its values as rough ones.")
    if drive.load.width > 0.3:
        drive.warnings.append(f"Load: the widest contact is {2 * drive.load.width:.2f} pin radii wide; Hertz's formulas are for "
                              "narrow contacts, so the torque is too high for them or a hollow fits the pin too closely.")
    if drive.load.fewest < 2:
        drive.notes.append("Load: in some positions a single ring pin carries the torque of a disc.")
    if setup.bearing_stiffness is None:
        drive.notes.append("Load: the eccentric's bearing counts as rigid (--cycloid-bearing-stiffness). A real one gives "
                           "way by more than the clearances at stake, which changes the sharing of the load and lowers "
                           "the stiffness several times.")
    elif not setup.output_pins:
        drive.notes.append("Load: without output pins the side force of the output on the discs is left out.")
    if drive.asked.output_clearance and drive.load.play < np.deg2rad(1 / 60):
        drive.notes.append(f"The clearance of the output holes ({drive.asked.output_clearance:g} mm) alone lets the disc turn "
                           f"by {60 * np.rad2deg(drive.output_play()):.3f} arc minutes: without play there, the drive "
                           "has none only if the output pins fit without clearance too.")


def _check(drive: CycloidalDrive, reach: float) -> None:
    """Refuse what cannot be made; add what one should know."""

    asked = drive.asked
    for what, web in drive.webs().items():
        if not web > 0:
            raise ValueError(f"No material is left in the disc, {what} ({web:.4f} mm). Change the bore, the output pins "
                             "or their circle.")
        if web < 0.1 * drive.pin_circle_radius / np.sqrt(drive.pins):
            drive.notes.append(f"Only {web:.4f} mm of material in the disc, {what}.")
    if asked.output_pins and not asked.output_circle > asked.output_pin_diameter:
        raise ValueError("The output pins overlap in the middle: give them a larger circle.")
    least = drive.least_gap()
    if drive.relief is not None:
        if least < -TOUCH:
            drive.notes.append(f"The lobes overlap the ring pins by up to {-least:.4f} mm on purpose (preload): the drive has "
                               "to be assembled with force or warmth, and a temperature difference between disc and "
                               "ring of 1 K changes the fit by about "
                               f"{1000 * 11.5e-6 * drive.pin_circle_radius:.2f} um at the pin circle (steel).")
    elif least < -TOUCH:
        drive.warnings.append(f"Interference: the disc overlaps the ring pins by up to {-least:.4f} mm in the middle of "
                              "its play. A larger pin radius change or a smaller (more negative) pin circle change "
                              "gives clearance.")
    elif least < TOUCH and drive.pin_radius_change - drive.pin_circle_change < TOUCH:
        drive.notes.append("The disc has the theoretical profile without clearance: every ring pin touches it. A disc "
                           "to be made needs a clearance (--cycloid-flank-clearance, --cycloid-tip-clearance).")
    if not drive.housing_bore > reach:
        drive.warnings.append(f"Interference: the lobes reach {reach:.4f} mm from the axis, past the housing's bore radius "
                              f"{drive.housing_bore:.4f} mm.")
    if not drive.has_housing():
        drive.notes.append("No housing is drawn: its bore and outside leave no seats for the ring pins.")
    elif drive.housing_bore > drive.pin_circle_radius + 1e-9:
        drive.notes.append(f"The seats hold less than half of the ring pins (housing bore {2 * drive.housing_bore:.4f} mm, pin "
                           f"circle {asked.pin_circle:g} mm), because the lobes pass the pin circle: the pins need something "
                           "else to keep them in.")
    parts = drive.discs_to_make()
    if len(parts) > 1:
        drive.notes.append(f"The {asked.discs} discs are not the same part: with {drive.lobes} lobes and {asked.output_pins} "
                           "output holes the lobes stand differently to the holes. Discs to make: "
                           + ", ".join(str(k + 1) for k in parts) + ".")


# --- Report ------------------------------------------------------------------------------------

def drive_data(drive: CycloidalDrive) -> Dict[str, object]:
    """The main dimensions (mm, degrees), for the record."""

    asked, path, made = drive.asked, drive.path, drive.made_path
    curvatures = made.curvature_extremes()
    # Of the edge: its smallest radii, outwards and in the hollows.
    outward, hollow = made.smallest_outward_radius() - drive.made_radius, (
        float(-1 / min(curvatures) + drive.made_radius) if min(curvatures) < 0 else None)
    if drive.relief is not None:
        bend = drive.edge.curvature(np.linspace(0.0, np.pi, 1801))
        outward, hollow = float(1 / bend.max()), float(-1 / bend.min()) if bend.min() < 0 else None
    play = drive.play_range()
    return {
        "ring_pins": drive.pins, "lobes": drive.lobes, "pin_circle_diameter_mm": float(asked.pin_circle),
        "ring_pin_diameter_mm": float(asked.pin_diameter), "eccentricity_mm": drive.eccentricity,
        "ratio_ring_standing": -float(drive.lobes), "ratio_disc_not_turning": float(drive.pins),
        "shortening_coefficient_K1": path.shortening,
        "pin_pitch_over_diameter_K2": 2 * drive.pin_circle_radius * float(np.sin(np.pi / drive.pins)) / asked.pin_diameter,
        "pin_radius_change_dr_mm": drive.pin_radius_change, "pin_circle_change_dR_mm": drive.pin_circle_change,
        "clearance_tip_and_valley_mm": min(drive.tip_clearance, drive.valley_clearance),
        "clearance_least_mm": drive.least_gap(),
        "play_deg": [float(np.rad2deg(v)) for v in play],
        "disc_tip_diameter_mm": 2 * drive.tip_radius, "disc_valley_diameter_mm": 2 * drive.valley_radius,
        "lobe_height_mm": drive.tip_radius - drive.valley_radius,
        "smallest_outward_radius_mm": outward,
        "smallest_hollow_radius_mm": hollow,
        "largest_pin_diameter_mm": 2 * min(made.smallest_outward_radius() - drive.pin_radius_change,
                                           drive.pin_circle_radius * float(np.sin(np.pi / drive.pins))),
        "discs": asked.discs, "disc_parts": [k + 1 for k in drive.discs_to_make()],
        "disc_lobe_turn_deg": [float(np.rad2deg(drive.disc_turn(k))) for k in range(asked.discs)],
        "disc_width_mm": asked.disc_width, "stack_width_mm": drive.stack_width,
        "output_hole_diameter_mm": 2 * drive.hole_radius if asked.output_pins else None,
        "webs_mm": drive.webs(),
        "housing_bore_mm": 2 * drive.housing_bore if drive.has_housing() else None,
        "housing_diameter_mm": 2 * drive.housing_radius if drive.has_housing() else None,
        **_pin_data(drive),
        "shape_error_mm": drive.shape_error, "points_per_lobe": len(drive.lobe.curve.vertices),
        **({} if drive.relief is None else {
            "relief_cosine_terms_mm": list(drive.relief.terms),
            "clearance_valley_mm": drive.valley_clearance, "clearance_tip_mm": drive.tip_clearance}),
        **({} if drive.load is None else {"load": {
            "torque_Nm": float(asked.torque), "this_disc": load_data(drive.load),
            "theoretical_without_clearance": load_data(drive.load_theoretical)}}),
        **({} if drive.tolerances is None else {"tolerance": _tolerance_data(drive)}),
    }


def _tolerance_data(drive: CycloidalDrive) -> Dict[str, object]:
    """What the discs and ring pins may be off, for the record (um)."""

    t = drive.tolerances
    out: Dict[str, object] = {
        "pressure_limit_MPa": t.limit, "play_limit_arcmin": float(np.rad2deg(60 * cycloidal_tolerance.PLAY_LIMIT)),
        "disc_edge_plus_minus_um": 1e3 * t.even, "ended_by": "play" if t.loose else "pressure", "disc_edge_and_ring_pins_both_plus_minus_um": 1e3 * t.both,
        "turn_varies_by_arcsec": float(np.rad2deg(3600 * t.wander)), "size_left_plus_minus_um": 1e3 * size_left(drive.asked)}
    if t.band is not None:
        out["band"] = [dict(zip(TOLERANCE_COLUMNS, row, strict=True)) for row in tolerance_rows(drive)]
    return out


TOLERANCE_COLUMNS = ("psi_deg", "height_percent", "outwards_um", "inwards_um", "alone_outwards_um", "alone_inwards_um")


def tolerance_rows(drive: CycloidalDrive) -> List[List[float]]:
    """The band by place, from valley to tip (:data:`TOLERANCE_COLUMNS`), outwards positive."""

    band = drive.tolerances.band
    return [[float(v) for v in row] for row in zip(
        np.rad2deg(band.psi), 100 * drive.height_share(band.psi), 1e3 * band.outwards, -1e3 * band.inwards,
        1e3 * band.alone[0], -1e3 * band.alone[1], strict=True)]


def _pin_data(drive: CycloidalDrive) -> Dict[str, object]:
    """Ring pins that give, for the record (mm, N/um, N/mm^2, arc minutes)."""

    asked, pin = drive.asked, drive.hollow_pin
    out: Dict[str, object] = {}
    if drive.seat_clearance:
        out["seat_radial_clearance_mm"] = drive.seat_clearance
    if pin is not None:
        under, beside, outside = pin.stresses(drive.load.peak_force) if drive.load else (None, None, None)
        out["hollow_ring_pins"] = {
            "bore_mm": 2 * pin.bore, "wall_mm": pin.wall, "stiffness_N_per_um": 1e-3 * pin.stiffness,
            "stress_bore_under_load_MPa": under, "stress_bore_beside_MPa": beside, "stress_outside_beside_MPa": outside,
            "seat_radial_clearance_needed_mm": pin.seat_clearance(drive.load.peak_force) if drive.load else None}
    if drive.pins_tried:
        out["ring_pins_tried"] = [
            {"stiffness_N_per_um": None if one.stiffness is None else 1e-3 * one.stiffness,
             "bore_mm": _bore_for(asked, one.stiffness),
             **({} if one.stands is None else {"preload_mm": one.preload, "disc_edge_plus_minus_um": 1e3 * one.stands}),
             **load_data(one.load)} for one in drive.pins_tried]
    return out


def _bore_for(asked: CycloidalParameters, stiffness: Optional[float]) -> Optional[float]:
    """Bore (mm) of hollow pins of this stiffness (N/mm), if there are such."""

    pin = None if stiffness is None else cycloidal_pins.hollow_pin(0.5 * asked.pin_diameter, float(asked.disc_width),
                                                                   1e3 * asked.modulus, stiffness)
    return None if pin is None else float(np.round(2 * pin.bore, 2))


def load_data(load: LoadResult) -> Dict[str, object]:
    """A disc under load, for the record (N, N/mm^2, arc minutes of the disc against the ring, N m)."""

    minute = float(np.rad2deg(60.0))
    return {
        "largest_pressure_MPa": load.peak_pressure, "largest_force_N": load.peak_force,
        "loaded_pins_mean": load.loaded, "loaded_pins_fewest": load.fewest, "evenly_loaded_pins": load.equal,
        "largest_force_over_mean": load.force_over_mean, "largest_pressure_over_mean": load.pressure_over_mean,
        "play_arcmin": minute * load.play, "play_largest_arcmin": minute * load.largest_play,
        "lost_motion_arcmin": minute * load.lost_motion,
        "hysteresis_without_torque_arcmin": minute * load.hysteresis_at_zero,
        "hysteresis_at_half_torque_arcmin": minute * load.hysteresis_at_half,
        "wind_up_arcmin": minute * load.turn, "stiffness_Nm_per_arcmin": load.stiffness / (1e3 * minute),
        "transmission_error_arcsec": 60 * minute * load.transmission_error,
        "friction_torque_share": load.friction_share, "drag_at_rest_Nm": 1e-3 * load.rest_drag,
        "pressure_at_rest_MPa": load.rest_pressure, "bearing_force_N": load.bearing_force,
        **({"output_pin_force_N": load.output_force, "output_pin_bending_stress_MPa": load.output_stress}
           if load.output_force else {})}


def _pin_lines(drive: CycloidalDrive) -> List[str]:
    """Ring pins that give: what was tried, and the hollow pins."""

    out, pin, asked = [], drive.hollow_pin, drive.asked
    if drive.pins_tried and drive.pins_tried[0].stands is not None:
        out.append("Ring pins       : give and preload searched for the tolerance of the discs, with the profile for each of them")
        out.append("Ring pins       :   stiffness    bore   preload    stands   pressure    force   wind-up   lost motion   hysteresis at half")
        out.append("Ring pins       :      N/um        mm        um    +/- um        MPa        N    arc min     arc min       arc min")
        for one in drive.pins_tried:
            d, bore = load_data(one.load), _bore_for(asked, one.stiffness)
            out.append(f"Ring pins       : {'rigid' if one.stiffness is None else format(1e-3 * one.stiffness, '.0f'):>9} "
                       f"{'-' if bore is None else format(bore, '.2f'):>9} {'-' if one.preload is None else format(1e3 * one.preload, '.1f'):>9} "
                       f"{1e3 * one.stands:>9.1f} {d['largest_pressure_MPa']:>10.0f} {d['largest_force_N']:>8.0f} {d['wind_up_arcmin']:>10.3f} "
                       f"{d['lost_motion_arcmin']:>11.3f} {d['hysteresis_at_half_torque_arcmin']:>13.3f}")
    elif drive.pins_tried:
        out.append("Ring pins       : give searched for the error of their places, for each of them anew with the profile")
        out.append("Ring pins       :   stiffness    bore   pressure    force   wind-up   lost motion   hysteresis at half")
        out.append("Ring pins       :      N/um        mm        MPa        N    arc min     arc min       arc min")
        for one in drive.pins_tried:
            d, bore = load_data(one.load), _bore_for(asked, one.stiffness)
            out.append(f"Ring pins       : {'rigid' if one.stiffness is None else format(1e-3 * one.stiffness, '.0f'):>9} "
                       f"{'-' if bore is None else format(bore, '.2f'):>9} {d['largest_pressure_MPa']:>10.0f} "
                       f"{d['largest_force_N']:>8.0f} {d['wind_up_arcmin']:>10.3f} {d['lost_motion_arcmin']:>11.3f} "
                       f"{d['hysteresis_at_half_torque_arcmin']:>13.3f}")
    if pin is not None:
        under, beside, outside = pin.stresses(drive.load.peak_force)
        out.append(f"Ring pins       : hollow, bore {2 * pin.bore:g} mm ({pin.hollow:.0%} of the diameter), wall {pin.wall:.4f} mm, each gives "
                   f"1 um per {1e-3 * pin.stiffness:.1f} N on the width of a disc")
        out.append(f"Ring pins       : bending under the largest force, {drive.load.peak_force:.0f} N: {under:+.0f} MPa in the bore under the disc, "
                   f"{beside:+.0f} in the bore and {outside:+.0f} outside a quarter turn from there")
    if drive.seat_clearance:
        out.append(f"Ring pins       : seats larger by {drive.seat_clearance:g} mm of radius; the disc is made for pins pressed back by that "
                   "much, and drawn with them there")
    return out


def _relief_lines(drive: CycloidalDrive) -> List[str]:
    """The clearance of a searched profile."""

    psi = np.linspace(0.0, 180.0, 13)
    least = drive.least_gap()
    terms = ", ".join(f"{1000 * v:.4f}" for v in drive.relief.terms)
    return [
        f"Profile         : searched for the torque ({drive.asked.profile}); its clearance to a pin goes from {1000 * least:+.3f} um"
        f"{' (overlap)' if least < 0 else ''} at the flank to {1000 * drive.valley_clearance:+.3f} um in the valleys and "
        f"{1000 * drive.tip_clearance:+.3f} um at the tips",
        "Profile         : clearance from valley (0 deg) to tip (180 deg), every 15 deg of psi, in um: "
        + " ".join(f"{1000 * float(drive.relief(np.deg2rad(a))):+.2f}" for a in psi),
        f"Profile         : g(psi) = sum of c_j cos(j psi), j = 0 to {len(drive.relief.terms) - 1}, c_j in um: {terms}"]


def _load_lines(drive: CycloidalDrive) -> List[str]:
    """The disc under load beside the theoretical one without clearance."""

    if drive.load is None:
        return []
    asked, made, plain = drive.asked, load_data(drive.load), load_data(drive.load_theoretical)
    given = [f"E = {asked.modulus:g} GPa", f"friction {asked.friction:g}"]
    give = drive.load_setup().pin_stiffness
    for name, value in (("bearing", asked.bearing_stiffness), ("ring pin", None if give is None else 1e-3 * give)):
        given.append(f"{name} rigid" if value is None else f"{name} {value:.4g} N/um")
    if asked.pin_error:
        given.append(f"pins +/-{asked.pin_error:g} mm at random (largest values: 95 of 100 positions stay below)")
    if asked.disc_error:
        given.append(f"edges of the discs +/-{asked.disc_error:g} mm and their size +/-{size_left(asked):g} mm at random (largest values: 95 of "
                     "100 positions stay below)")
    out = [f"Load            : {asked.torque:g} N m on {asked.discs} disc{'s' if asked.discs > 1 else ''} of {asked.disc_width:g} mm, "
           + ", ".join(given),
           f"Load            : {'':<46}{'this disc':>12}{'theoretical, no clearance':>28}"]
    for what, key, form in (
            ("largest contact pressure (MPa)", "largest_pressure_MPa", ".0f"),
            ("largest force on a pin (N)", "largest_force_N", ".0f"),
            ("loaded pins of a disc, mean", "loaded_pins_mean", ".1f"),
            ("loaded pins of a disc, fewest", "loaded_pins_fewest", "d"),
            ("as even as this many pins loaded alike", "evenly_loaded_pins", ".1f"),
            ("largest force / mean of the loaded pins", "largest_force_over_mean", ".2f"),
            ("largest pressure / mean of the loaded pins", "largest_pressure_over_mean", ".2f"),
            ("play without load (arc min)", "play_arcmin", ".3f"),
            ("lost motion at +/-3 % torque (arc min)", "lost_motion_arcmin", ".3f"),
            ("hysteresis without torque (arc min)", "hysteresis_without_torque_arcmin", ".3f"),
            ("hysteresis at half the torque (arc min)", "hysteresis_at_half_torque_arcmin", ".3f"),
            ("stiffness, half to full torque (N m/arc min)", "stiffness_Nm_per_arcmin", ".1f"),
            ("transmission error (arc sec)", "transmission_error_arcsec", ".2f"),
            ("friction torque / torque (%)", "friction_torque_share", ".2%"),
            ("drag at the eccentric without load (N m)", "drag_at_rest_Nm", ".4f"),
            ("largest pressure without load (MPa)", "pressure_at_rest_MPa", ".0f"),
            ("force on the eccentric's bearing (N)", "bearing_force_N", ".0f"),
            *((("largest force of an output pin on a disc (N)", "output_pin_force_N", ".0f"),
               ("bending stress of an output pin (MPa)", "output_pin_bending_stress_MPa", ".0f")) if drive.load.output_force else ()),
            *((("wind-up at the torque (arc min)", "wind_up_arcmin", ".3f"),) if asked.whole else ())):
        values = [format(one[key], form).rstrip("%") for one in (made, plain)]
        out.append(f"Load            : {what:<46}{values[0]:>12}{values[1]:>28}")
    return out


def _whole_lines(drive: CycloidalDrive) -> List[str]:
    """What gives besides the contacts."""

    asked = drive.asked
    if drive.load is None or not asked.whole:
        return []
    bodies = drive.load_setup().bodies
    text = (f"What gives      : also the housing ({2 * bodies.housing_radius:g} mm outside, {bodies.length:g} mm long, E = "
            f"{1e-3 * bodies.housing_modulus:g} GPa, {'held all round' if bodies.housing_held else 'free to go out of round'}), the discs")
    if asked.output_pins:
        text += f" and the output pins (built in at {'both ends' if bodies.output_both else 'one end'})"
    return [text + "; all discs are calculated together, and the turns are those of the output"]


def _tolerance_lines(drive: CycloidalDrive) -> List[str]:
    """What the discs and ring pins may be off."""

    t = drive.tolerances
    if t is None:
        return []
    out = [
        f"Tolerance       : limits {t.limit:.0f} MPa and {60 * np.rad2deg(cycloidal_tolerance.PLAY_LIMIT):g} arc minutes of play, kept in 95 of 100 "
        "positions of reducers made at random",
        f"Tolerance       : edge of the discs +/-{1e3 * t.even:.1f} um everywhere (beyond it {'play' if t.loose else 'the pressure'} passes its "
        f"limit), with pins +/-{1e3 * drive.asked.pin_error:g} um and a size +/-{1e3 * size_left(drive.asked):g} um",
        f"Tolerance       : or +/-{1e3 * t.both:.1f} um for both, the edge of the discs and the places of the ring pins",
        f"Tolerance       : with the discs off as far as that, the output's turn under the torque varies by {np.rad2deg(3600 * t.wander):.0f} arc "
        "seconds (the limits do not look at it)"]
    if t.band is not None:
        out.append("Tolerance       : band of the edge by place; 'at once': all places of all lobes off at random within it, in 95 of 100 "
                   "positions; 'alone': that place off alike on every lobe, all else exact, in every position")
        out.append("Tolerance       :   psi    height        at once (um)            alone (um)")
        for psi, height, up, down, alone_up, alone_down in tolerance_rows(drive):
            far = 1e3 * cycloidal_tolerance.MOST_ALONE - 1e-6
            alone = [f"{'>' if abs(v) >= far else ''}{v:+.1f}" for v in (alone_up, alone_down)]
            out.append(f"Tolerance       : {psi:>5.0f} {height:>7.0f} % {up:>+10.1f} {down:>+9.1f} {alone[0]:>12} {alone[1]:>9}")
    return out


def report_lines(drive: CycloidalDrive) -> List[str]:
    """The reducer in words."""

    d, asked = drive_data(drive), drive.asked
    low, high = d["play_deg"]
    out = [
        f"Cycloidal drive : {drive.pins} ring pins of {asked.pin_diameter:g} mm on a circle of {asked.pin_circle:g} mm, "
        f"eccentricity e = {drive.eccentricity:g} mm, disc with {drive.lobes} lobes",
        f"Ratio           : {d['ratio_ring_standing']:g} eccentric to disc with the ring standing (they turn opposite ways); "
        f"{d['ratio_disc_not_turning']:g} eccentric to ring with the disc kept from turning",
        f"Coefficients    : K1 = e N / R = {d['shortening_coefficient_K1']:.4f} (below 1), K2 = pin spacing / pin diameter = "
        f"{d['pin_pitch_over_diameter_K2']:.4f} (above 1)",
        f"Disc            : d over the tips {2 * drive.tip_radius:.4f}, in the valleys {2 * drive.valley_radius:.4f}, lobe height "
        f"{d['lobe_height_mm']:.4f} mm",
        f"Disc            : smallest radius of curvature outwards {d['smallest_outward_radius_mm']:.4f} mm"
        + ("" if d["smallest_hollow_radius_mm"] is None else
           f", in the hollows {d['smallest_hollow_radius_mm']:.4f} mm (the largest cutter radius)")
        + f"; ring pins up to {d['largest_pin_diameter_mm']:.4f} mm possible",
        *([f"Clearance       : made for pins of r {'- c ' if drive.seat_clearance else ''}+ dr = {drive.made_radius:.4f} mm (dr = {drive.pin_radius_change:+.6f}) on a circle of "
        f"R + dR = {drive.made_path.radius:.4f} mm (dR = {drive.pin_circle_change:+.6f})"] if drive.relief is None else
          _relief_lines(drive)),
        f"Clearance       : {d['clearance_tip_and_valley_mm']:.4f} mm at the tips and valleys, least {d['clearance_least_mm']:.4f} mm "
        "on the flanks, normal to the disc",
        f"Play            : the disc turns by {60 * low:.3f} to {60 * high:.3f} arc minutes from flank to flank with the "
        "eccentric held (the play of the output holes not counted)",
    ]
    out += _load_lines(drive) + _whole_lines(drive) + _pin_lines(drive) + _tolerance_lines(drive)
    if asked.discs > 1:
        out.append(f"Discs           : {asked.discs}, their eccentrics {360 / asked.discs:g} deg apart; "
                   + ("all the same part (turned over where needed)" if len(d["disc_parts"]) == 1 else
                      "different parts: " + ", ".join(
                          f"disc {k} has its lobes {abs(d['disc_lobe_turn_deg'][k - 1]):.6f} deg behind disc 1" for k in
                          d["disc_parts"] if k > 1)))
    if asked.output_pins:
        out.append(f"Output          : {asked.output_pins} pins of {asked.output_pin_diameter:g} mm on a circle of "
                   f"{asked.output_circle:g} mm, holes of {2 * drive.hole_radius:.4f} mm (pin + 2 e + {asked.output_clearance:g})")
    if d["webs_mm"]:
        out.append("Material        : " + ", ".join(f"{what} {web:.4f} mm" for what, web in d["webs_mm"].items()))
    if drive.has_housing():
        out.append(f"Housing         : bore {2 * drive.housing_bore:.4f}, outside {2 * drive.housing_radius:.4f} mm, {drive.pins} "
                   f"seats of {asked.pin_diameter + 2 * drive.seat_clearance:g} mm")
    out.append(f"Shape           : {d['points_per_lobe']} points per lobe, the splines within {drive.shape_error:.6f} mm of the exact "
               f"curve (asked for {drive.shape_tolerance:g} mm)")
    return out + [f"Warning: {text}" for text in drive.warnings] + [f"Note: {text}" for text in drive.notes]
