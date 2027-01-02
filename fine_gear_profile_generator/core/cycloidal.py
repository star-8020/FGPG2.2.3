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

FGPG's own choices: the order of the discs and where their holes stand (:meth:`CycloidalDrive.disc_turn`), the
sizes of the housing when none are given, and the play (:meth:`CycloidalDrive.play`).

Frames (mm).  *Disc*: centre at the origin, the first output hole on +x, face at z = 0, the disc towards -z;
a valley of the first disc is on +x too.  *Drive*: the ring about the origin with a pin on +x, the eccentric of
the first disc towards +x.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import brentq

from . import segmentation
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


def _input(default, key: str, label: str, unit: str, help: str, **changes):
    return option(default, key="cycloid_" + key, flag="--cycloid-" + key.replace("_", "-"), label=label, unit=unit,
                  help=help, **{"section": "cycloid", "group": "cycloid", "name": label.split(",")[0], **changes})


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
        return self.pin_radius + self.pin_radius_change

    @property
    def tip_radius(self) -> float:
        """Radius (mm) of the disc at the tips of the lobes."""

        return self.made_path.radius + self.eccentricity - self.made_radius

    @property
    def valley_radius(self) -> float:
        return self.made_path.radius - self.eccentricity - self.made_radius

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

    def output_centres(self) -> np.ndarray:
        """Centres of the output pins, and of the holes in the frame of a disc."""

        count = self.asked.output_pins
        if not count:
            return np.zeros((0, 2))
        angles = 2 * np.pi * np.arange(count) / count
        return 0.5 * float(self.asked.output_circle) * np.column_stack([np.cos(angles), np.sin(angles)])

    def pin_centres(self) -> np.ndarray:
        angles = 2 * np.pi * np.arange(self.pins) / self.pins
        return self.pin_circle_radius * np.column_stack([np.cos(angles), np.sin(angles)])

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
        R, r, h = self.pin_circle_radius, self.pin_radius, self.housing_bore
        # The corner between bore and seat: at h from the axis and r from the pin's centre.
        half = float(np.arccos((h * h + R * R - r * r) / (2 * h * R)))
        corner = np.array([h * np.cos(half), h * np.sin(half)])
        opening = float(np.arctan2(corner[1], corner[0] - R))      # of the corner, seen from the pin's centre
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
        height, _ = self.made_path.height(np.stack([seen.real, seen.imag], axis=-1), angles + alpha / self.lobes)
        return height + self.made_radius - self.pin_radius

    def least_gap(self) -> float:
        """Smallest clearance (mm) of a pin in the middle of the play, over a whole turn of a lobe past it."""

        phi = np.linspace(0.0, np.pi / self.lobes, 721)
        height, _ = self.made_path.height(self.path.point(phi), phi)
        return float(height.min() + self.made_radius - self.pin_radius)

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
            edge = self.made_path.point(phi, self.made_radius)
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


def _lobe(path: Trochoid, inside: float, tolerance: float) -> Tuple[ProfileSegment, float]:
    """One lobe, from the valley on +x to the next, as a spline within ``tolerance``, and how far it is off."""

    end = 2 * np.pi / (path.pins - 1)
    points, tangents = segmentation.fit_curve(path.point(np.linspace(0.0, end, LOBE_POINTS), inside), tolerance)
    # In the valleys the curve is square to the radius.
    tangents = ((0.0, 1.0), (-float(np.sin(end)), float(np.cos(end))))
    drawn = segmentation.dxf_reading(points, tangents)
    along = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(drawn, axis=0).T))])
    exact = path.point(np.linspace(0.0, end, LOBE_POINTS), inside)
    length = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(exact, axis=0).T))])
    guess = np.interp(along / along[-1], length / length[-1], np.linspace(0.0, end, LOBE_POINTS))
    height, _ = path.height(drawn, guess)
    curve = Spline(vertices=[(float(x), float(y)) for x, y in points], start_tangent=tangents[0], end_tangent=tangents[1])
    return (ProfileSegment(role="lobe", side=None, curve=curve, start_tangent=tangents[0], end_tangent=tangents[1],
                           smooth=True), float(np.abs(height + inside).max()))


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


def make_drive(asked: CycloidalParameters, shape_tolerance: Optional[float] = None) -> CycloidalDrive:
    """The reducer for the inputs.

    Raises:
        ValueError: With the reason and the limit, when the disc or a part cannot be made.
    """

    N, R, r, e = asked.pins, 0.5 * asked.pin_circle, 0.5 * asked.pin_diameter, asked.eccentricity
    tolerance = 1e-4 if shape_tolerance is None else float(shape_tolerance)
    if not e * N < R:
        raise ValueError(f"The eccentricity must be below R / N = {R / N:.4f} mm (got {e:g}): from there on the lobes "
                         "have loops (shortening coefficient K1 = e N / R not below 1).")
    if not r < R * np.sin(np.pi / N):
        raise ValueError(f"The ring pins overlap: {N} pins on a circle of {2 * R:g} mm must be thinner than "
                         f"{2 * R * np.sin(np.pi / N):.4f} mm (got {2 * r:g}).")
    dr, dR = changes_for(asked)
    made = Trochoid(N, R + dR, e)
    if not made.shortening < 1:
        raise ValueError(f"The pin circle change {dR:g} mm leaves a radius of {R + dR:.4f} mm, which must stay above "
                         f"e N = {e * N:.4f} mm.")
    if not r + dr > 0:
        raise ValueError(f"The pin radius change {dr:g} mm must leave a radius above 0 (the pins have {r:g} mm).")
    if not r + dr < made.smallest_outward_radius():
        raise ValueError(f"The disc would be undercut: its lobes allow pins of less than "
                         f"{2 * (made.smallest_outward_radius() - dr):.4f} mm in diameter (got {2 * r:g}). Thinner pins, "
                         "a smaller eccentricity or a larger pin circle help.")
    lobe, error = _lobe(made, r + dr, tolerance)
    reach = R + dR + 2 * e - (r + dr)      # of the lobes from the axis of the drive
    bore = max(R, reach + HOUSING_CLEARANCE * r) if asked.housing_bore is None else 0.5 * float(asked.housing_bore)
    outside = R + HOUSING_WALL * r if asked.housing_diameter is None else 0.5 * float(asked.housing_diameter)
    drive = CycloidalDrive(asked=asked, pin_radius_change=dr, pin_circle_change=dR, lobe=lobe, shape_tolerance=tolerance,
                           shape_error=error, housing_bore=bore, housing_radius=outside)
    _check(drive, reach)
    return drive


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
    if least < -TOUCH:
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
    play = drive.play_range()
    return {
        "ring_pins": drive.pins, "lobes": drive.lobes, "pin_circle_diameter_mm": float(asked.pin_circle),
        "ring_pin_diameter_mm": float(asked.pin_diameter), "eccentricity_mm": drive.eccentricity,
        "ratio_ring_standing": -float(drive.lobes), "ratio_disc_not_turning": float(drive.pins),
        "shortening_coefficient_K1": path.shortening,
        "pin_pitch_over_diameter_K2": 2 * drive.pin_circle_radius * float(np.sin(np.pi / drive.pins)) / asked.pin_diameter,
        "pin_radius_change_dr_mm": drive.pin_radius_change, "pin_circle_change_dR_mm": drive.pin_circle_change,
        "clearance_tip_and_valley_mm": drive.pin_radius_change - drive.pin_circle_change,
        "clearance_least_mm": drive.least_gap(),
        "play_deg": [float(np.rad2deg(v)) for v in play],
        "disc_tip_diameter_mm": 2 * drive.tip_radius, "disc_valley_diameter_mm": 2 * drive.valley_radius,
        "lobe_height_mm": drive.tip_radius - drive.valley_radius,
        "smallest_outward_radius_mm": made.smallest_outward_radius() - drive.made_radius,
        "smallest_hollow_radius_mm": (float(-1 / min(curvatures) + drive.made_radius) if min(curvatures) < 0 else None),
        "largest_pin_diameter_mm": 2 * min(made.smallest_outward_radius() - drive.pin_radius_change,
                                           drive.pin_circle_radius * float(np.sin(np.pi / drive.pins))),
        "discs": asked.discs, "disc_parts": [k + 1 for k in drive.discs_to_make()],
        "disc_lobe_turn_deg": [float(np.rad2deg(drive.disc_turn(k))) for k in range(asked.discs)],
        "disc_width_mm": asked.disc_width, "stack_width_mm": drive.stack_width,
        "output_hole_diameter_mm": 2 * drive.hole_radius if asked.output_pins else None,
        "webs_mm": drive.webs(),
        "housing_bore_mm": 2 * drive.housing_bore if drive.has_housing() else None,
        "housing_diameter_mm": 2 * drive.housing_radius if drive.has_housing() else None,
        "shape_error_mm": drive.shape_error, "points_per_lobe": len(drive.lobe.curve.vertices),
    }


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
        f"Clearance       : made for pins of r + dr = {drive.made_radius:.4f} mm (dr = {drive.pin_radius_change:+.6f}) on a circle of "
        f"R + dR = {drive.made_path.radius:.4f} mm (dR = {drive.pin_circle_change:+.6f})",
        f"Clearance       : {d['clearance_tip_and_valley_mm']:.4f} mm at the tips and valleys, least {d['clearance_least_mm']:.4f} mm "
        "on the flanks, normal to the disc",
        f"Play            : the disc turns by {60 * low:.3f} to {60 * high:.3f} arc minutes from flank to flank with the "
        "eccentric held (the play of the output holes not counted)",
    ]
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
                   f"seats of {asked.pin_diameter:g} mm")
    out.append(f"Shape           : {d['points_per_lobe']} points per lobe, the splines within {drive.shape_error:.6f} mm of the exact "
               f"curve (asked for {drive.shape_tolerance:g} mm)")
    return out + [f"Warning: {text}" for text in drive.warnings] + [f"Note: {text}" for text in drive.notes]
