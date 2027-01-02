"""Racks as machine parts: a spur or helical rack in mesh with gear 1 (the pinion).

The rack is the gear of infinite diameter that meshes with the pinion (ISO 21771-1, 5.1: the
same basic rack tooth profile and the same helix angle).  Its tooth is the basic rack tooth
profile itself (4.3.3) in the normal section: straight flanks at the pressure angle, a root
fillet that is an arc, and a tip line with a round or a chamfer.  It takes the values that gear 2
would have: its own rack factors ``a, d, c, e``, tip chamfer, face width and axial offset, blank =
those of gear 1.

Sizes that are FGPG's choice:

* **Place**: the datum line of the rack stands ``r + x1 m_n`` from the pinion's axis, where the
  teeth without backlash would touch on both flanks (the limit of the centre distance of a
  pair).  A profile shift of the pinion moves the whole rack; the rack itself has none.
* **Backlash**: as on a gear (``b``, see docs/inputs.md): each flank moves in by ``b m_n / 2``
  normal to itself because the tool cuts ``b m_n / (2 sin alpha_n)`` deeper, so the root line is
  deeper by that and the tip line stays.  With the pinion thinned alike ``j_bn = 2 b m_n``.
* **Length**: a number of teeth ``N`` gives ``L = N p_t`` with both ends in the middle of a tooth
  space at the datum face I, so that racks can be set end to end; or a length, with the teeth laid
  out from its middle.  The ends are square to the length.  Default: as many teeth as the pinion,
  one turn of it.
* **Profile modifications** (ISO 21771-1, 8.3): amounts normal to the flank in the transverse section, as
  on a gear, over the height above the datum line: on a rack the length of roll is proportional to it.
  They start at a height where those of a gear start at a diameter, and reach their amount where the
  straight flank without them ends (tip form and root form height).  The root fillet and the tip round
  keep their radii and are tangent to the modified flank; a chamfer moves with the end of the flank.
* **Flank line modifications** (8.4, 8.5.3): those given for gear 2, over the rack's face width, added
  to the others (8.6).  A rack has no diameters and no roll angles, so no grid (8.5.1) and no triangular
  end relief (8.5.2).
* **Height**: from the back to the tip line; default ``DEFAULT_BODY`` x m_n below the root line.

Frames (mm).  *Rack*: the datum line is the x axis, a tooth is centred on x = 0 at face I, the
teeth point to +y and the back is at -y; face I lies at z = 0 and the rack extends to z = -b, as
a gear does (:mod:`.model3d`).  *Mesh*: gear 1 about ``(center_x, center_y)``, turned so that a
space of it points to -y, and the rack below it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq

from . import (gear_math, geometry_generator, helical, inspection, model3d, rack_fit, segmentation, tool_curves,
               tooth_setup)
from .gear_core import _describe_undercut
from .mating_fillet import FilletNotFound
from .models import (FLANK_SIDES, PAIR_OPTIONS, GearPairAnalysis, GearPairParameters, GearPairResult,
                     GearProfileGeometry, GearSpec, InfoNote)
from .options import option
from .tool_curves import ToolCurve

# Body (x m_n) between the root line and the back when no height is given (as a ring's rim).
DEFAULT_BODY = 3.0
MOST_TEETH = 2000
# How the root of the rack is made.
RACK_ROOTS = ('form_tool', 'mating_optimized')
# Rounds and accuracy (mm) of the two roots that are fitted to each other's teeth: with modified flanks the
# amounts depend on where the flank ends.
FIT_ROUNDS, FIT_ACCURACY = 8, 1e-6
# Interference (mm) of the rolling check that is reported.
TOUCH = 5e-4
# Points and positions of the rolling check.
ROLL_POINTS, ROLL_STEPS = 60, 241


@dataclass(frozen=True)
class RackParameters:
    """What is asked of the rack beyond the values it shares with gear 2."""

    # Its size: a number of teeth or a length; without both, as many teeth as the pinion has.
    teeth: Optional[int] = option(
        None, key='rack_teeth', section='rack', label="Rack Teeth", unit="[ea] (blank = z1)", flag='--rack-teeth',
        group='rack', whole=True, name="The number of teeth of the rack",
        help="number of teeth of the rack (default: as many as the pinion).")
    length: Optional[float] = option(
        None, key='rack_length', section='rack', label="Rack Length, L", unit="[mm] (instead of teeth)",
        flag='--rack-length', group='rack', help="length of the rack [mm], instead of a number of teeth.")
    # Back to tip line; None: DEFAULT_BODY below the root line.
    height: Optional[float] = option(
        None, key='rack_height', section='rack', label="Rack Height", unit="[mm] back to tip (blank = body 3 m_n)",
        flag='--rack-height', group='rack',
        help="height of the rack [mm], back to tip line (default: 3 m_n of body below the root line).")
    # Its root: the arc of the form tool (root radius c, like gear 2's), or fitted to the pinion's tip.
    root_method: str = option(
        'form_tool', key='rack_fillet_method', section='rack', label="Rack Root Fillet", choices=RACK_ROOTS,
        flag='--rack-fillet-method', group='rack', name="The root fillet method of the rack",
        help="root fillet of the rack: form_tool (default), an arc of the root radius c; or mating_optimized, the "
             "largest arc that clears the pinion's tip over the whole mesh.")
    # Profile modifications (mm): amounts as of a gear (slope > 0 towards the tip, < 0 towards the
    # root), starts as heights over the datum line (negative below it, towards the root).
    tip_relief: float = option(
        0.0, key='rack_tip_relief', section='rack', label="Rack Tip Relief", unit="[mm] (blank = none)",
        flag='--rack-tip-relief', group='rack', help="tip relief of the rack [mm] (0 = none).")
    tip_relief_start: Optional[float] = option(
        None, key='rack_tip_relief_start', section='rack', label="Tip Relief Start",
        unit="[mm] height over datum line", flag='--rack-tip-relief-start', group='rack', needs='tip_relief',
        help="where it starts: height over the datum line [mm], negative below it.")
    root_relief: float = option(
        0.0, key='rack_root_relief', section='rack', label="Rack Root Relief", unit="[mm] (blank = none)",
        flag='--rack-root-relief', group='rack', help="root relief of the rack [mm] (0 = none).")
    root_relief_start: Optional[float] = option(
        None, key='rack_root_relief_start', section='rack', label="Root Relief Start",
        unit="[mm] (negative = below it)", flag='--rack-root-relief-start', group='rack', needs='root_relief',
        help="where it starts: height over the datum line [mm], negative below it.")
    profile_slope: float = option(
        0.0, key='rack_profile_slope', section='rack', label="Rack Profile Slope", unit="[mm] (+ = tip, blank = none)",
        flag='--rack-profile-slope', group='rack',
        help="profile slope of the rack [mm] (> 0 towards the tip, < 0 towards the root).")
    profile_crowning: float = option(
        0.0, key='rack_profile_crowning', section='rack', label="Rack Profile Crowning", unit="[mm] (blank = none)",
        flag='--rack-profile-crowning', group='rack', help="profile crowning of the rack [mm] (0 = none).")
    # None: the middle of the flank.
    crowning_centre: Optional[float] = option(
        None, key='rack_crowning_centre', section='rack', label="Crowning Centre", unit="[mm] height (blank = middle)",
        flag='--rack-crowning-centre', group='rack', needs='profile_crowning',
        help="its centre: height over the datum line [mm] (default: middle of the flank).")

    def __post_init__(self) -> None:
        if self.teeth is not None and self.length is not None:
            raise ValueError("Give the rack's number of teeth or its length, not both.")
        if self.teeth is not None and not 1 <= self.teeth <= MOST_TEETH:
            raise ValueError(f"The number of teeth of the rack must be from 1 to {MOST_TEETH} (got {self.teeth}).")
        for name, value in (("length", self.length), ("height", self.height)):
            if value is not None and not value > 0:
                raise ValueError(f"The {name} of the rack must be positive (got {value:g} mm); "
                                 "leave it blank for the default.")
        for name, value, start in (("tip relief", self.tip_relief, self.tip_relief_start),
                                   ("root relief", self.root_relief, self.root_relief_start)):
            if not value >= 0:
                raise ValueError(f"The {name} of the rack must not be negative (got {value:g} mm).")
            if value > 0 and start is None:
                raise ValueError(f"Give the height over the datum line where the {name} of the rack starts "
                                 "(mm, negative below the datum line).")
        if self.root_method not in RACK_ROOTS:
            raise ValueError(f"The root fillet method of the rack must be one of {', '.join(RACK_ROOTS)} "
                             f"(got {self.root_method!r}).")
        if not self.profile_crowning >= 0:
            raise ValueError(f"The profile crowning of the rack must not be negative (got {self.profile_crowning:g} mm).")

    @property
    def modified(self) -> bool:
        return bool(self.tip_relief or self.root_relief or self.profile_slope or self.profile_crowning)


@dataclass
class RackPair:
    """A pinion and its rack (see the module for the frames)."""

    params: GearPairParameters       # as given, without what a rack does not use
    section: GearPairParameters      # transverse values
    pinion: GearProfileGeometry
    half_tooth: List[ToolCurve]      # normal section: middle of the tip to the middle of the space, x >= 0
    addendum: float
    dedendum: float                  # as cut, with the infeed of the backlash
    tip_round: float
    root_round: float
    tip_form: float                  # heights over the datum line where the straight flank ends
    root_form: float
    teeth: int                       # whole teeth in the length at face I
    length: float
    first_end: float                 # x of the left end, rack frame
    height: float
    face_width: float
    asked: RackParameters = RackParameters()
    sizes: Optional["_Sizes"] = None
    root_fit: Optional[rack_fit.RackRoot] = None    # of a mating-optimised root
    warnings: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    # -- sizes ------------------------------------------------------------------------

    @property
    def module(self) -> float:
        return float(self.params.module)

    @property
    def alpha(self) -> float:
        return float(np.deg2rad(self.params.pressure_angle_deg))

    @property
    def alpha_t(self) -> float:
        return float(np.deg2rad(self.section.pressure_angle_deg))

    @property
    def beta(self) -> float:
        return float(np.deg2rad(self.params.helix_angle_deg))

    @property
    def normal_pitch(self) -> float:
        return float(np.pi * self.module)

    @property
    def pitch(self) -> float:
        """Transverse pitch, along the length."""
        return float(self.normal_pitch / np.cos(self.beta))

    @property
    def reference_radius(self) -> float:
        return float(0.5 * self.section.module * self.params.driver.teeth)

    @property
    def shift(self) -> float:
        """Distance of the datum line from the pitch line of the mesh, x1 m_n."""
        return float(self.params.driver.profile_shift * self.module)

    @property
    def distance(self) -> float:
        """Pinion axis to the rack's datum line."""
        return self.reference_radius + self.shift

    @property
    def tooth_thickness(self) -> float:
        """Normal tooth thickness on the datum line."""
        return float(0.5 * self.normal_pitch - self.params.backlash_factor * self.module / np.cos(self.alpha))

    @property
    def pitch_line_height(self) -> float:
        """Back of the rack to its datum line."""
        return self.height - self.addendum

    @property
    def hand(self) -> Optional[str]:
        return model3d.helix_hand(self.params, "driven")

    @property
    def lean(self) -> float:
        """Shift of the teeth along x per mm of z (tan of the signed helix angle)."""

        if not self.params.helix_angle_deg:
            return 0.0
        return float(np.tan(self.beta) * (1.0 if self.hand == "left" else -1.0))

    # -- outline ----------------------------------------------------------------------

    def normal_teeth(self, first: int, last: int) -> List[ToolCurve]:
        """The teeth ``first`` to ``last`` in the normal section, left to right, one chain
        (without the flank line modifications)."""

        tooth = [c.mirrored("y") for c in reversed(self.half_tooth)] + list(self.half_tooth)
        return self._row(tooth, first, last)

    def teeth_at(self, depth: float, first: int, last: int) -> List[ToolCurve]:
        """:meth:`normal_teeth` with the flank line modifications at ``depth`` (mm from face I)."""

        if not self.lead_modified:
            return self.normal_teeth(first, last)
        left, right = (self.lead_amount(side, depth) for side in FLANK_SIDES)
        left, right = (_half_tooth(self.sizes, self.asked, *leads) for leads in ((left, right), (right, left)))
        return self._row([c.mirrored("y") for c in reversed(left)] + right, first, last)

    def _row(self, tooth: Sequence[ToolCurve], first: int, last: int) -> List[ToolCurve]:
        return [c.moved(shift=(k * self.normal_pitch, 0.0)) for k in range(first, last + 1) for c in tooth]

    @property
    def lead_modified(self) -> bool:
        """Whether the flanks have flank line modifications."""
        return self.face_width > 0 and model3d.has_flank_line_modifications(self.params, "driven")

    def lead_amount(self, side: str, depth: float):
        """Flank line modification of the flank ``side`` at ``depth`` by the position on the
        profile (0 at the root form, 1 at the tip form height): linear in it."""

        mod, at = self.params.flank_line("driven", side), float(np.clip(depth, 0.0, self.face_width))
        relief = float(model3d.herringbone_relief_amount(self.params, "driven", at))
        low, high = (float(model3d.flank_line_amount(self.params, "driven", mod, at, u, None)) + relief
                     for u in (0.0, 1.0))
        return low, high - low

    def side_step(self, depth: float) -> float:
        """How far the teeth at ``depth`` (mm from face I) stand along x from those at face I: the two
        helices of a herringbone rack go out and back (:func:`.model3d.herringbone_depth`)."""

        return -self.lean * float(model3d.herringbone_depth(self.params, "driven", depth))

    def outline(self, z: float = 0.0) -> List[ToolCurve]:
        """The teeth at ``z`` (face I at 0, face II at -b), cut at both ends, as one chain.

        With the lengths along x those of the normal section: a transverse section has them
        ``1 / cos(beta)`` longer, which makes the arcs ellipses (see :meth:`transverse`).
        """

        squeeze = np.cos(self.beta)
        offset = self.side_step(-z) * squeeze
        low, high = self.first_end * squeeze, (self.first_end + self.length) * squeeze
        first = int(np.floor((low - offset) / self.normal_pitch)) - 1
        last = int(np.ceil((high - offset) / self.normal_pitch)) + 1
        chain = []
        for curve in self.teeth_at(-z, first, last):
            cut = _between(curve.moved(shift=(offset, 0.0)), low, high)
            if cut is not None:
                chain.append(cut)
        return chain

    def transverse(self, curve: ToolCurve, count: int = 60) -> np.ndarray:
        """Points of a curve of :meth:`outline` in the transverse section."""

        return curve.sample(count) * np.array([1.0 / np.cos(self.beta), 1.0])

    def body(self) -> np.ndarray:
        """Lower corners of the rack, right and left."""

        back = -self.pitch_line_height
        return np.array([[self.first_end + self.length, back], [self.first_end, back]])

    def as_result(self) -> GearPairResult:
        """The pinion as gear 1 of a result, for what is made of gear pairs (solids, cutting tools); there
        is no gear 2 in it."""

        return GearPairResult(analysis=GearPairAnalysis(contact_ratio=0.0, center_distance=0.0),
                              gear1=self.pinion, gear2=self.pinion, section=self.section)

    def mesh_place(self) -> Tuple[float, float]:
        """Where the origin of the rack frame lies in mesh, so that in the plane of the pinion's
        face I a tooth of the rack stands on the line of centres (also with an axial offset)."""

        p = self.params
        return (float(p.center_x - self.lean * p.axial_offset), float(p.center_y - self.distance))

    def half_width(self, y) -> np.ndarray:
        """Half thickness of the tooth in the normal section at the heights ``y`` over the datum
        line; ``inf`` below the root line and ``-inf`` above the tip line."""

        y = np.asarray(y, dtype=float)
        points = tool_curves.outline_points(self.half_tooth, 400)
        points = points[(points[:, 0] >= 0)]
        found = np.interp(-y, -points[:, 1], points[:, 0])
        return np.where(y > self.addendum, -np.inf, np.where(y < -self.dedendum, np.inf, found))

    # -- mesh ---------------------------------------------------------------------------

    def roll_length(self, y: float) -> float:
        """Length of roll of the pinion flank point that meets the rack flank at the height ``y``."""

        return float(self.reference_radius * np.sin(self.alpha_t) - (y - self.shift) / np.sin(self.alpha_t))

    def mesh_data(self) -> Dict[str, Optional[float]]:
        """Main dimensions of the rack and of the mesh (mm, deg)."""

        m, sin_a = self.module, float(np.sin(self.alpha))
        profile = self.pinion.profile
        r, rb = self.reference_radius, self.reference_radius * float(np.cos(self.alpha_t))
        beta_b = float(np.arctan(np.tan(self.beta) * np.cos(self.alpha_t)))
        base_pitch = self.pitch * float(np.cos(self.alpha_t))
        tip, root = _pinion_circles(self)

        def roll(radius):
            return float(np.sqrt(max(radius * radius - rb * rb, 0.0)))

        form_low, form_high = (roll(v) for v in sorted(profile.involute_radii))
        start_rack, end_rack = self.roll_length(self.tip_form), self.roll_length(self.root_form)
        start, end = max(form_low, start_rack), min(form_high, end_rack)
        nominal = (roll(tip) - self.roll_length(self.addendum)) / base_pitch
        width = model3d.overlap_face_width(self.params)
        overlap = helical.overlap_ratio(width, self.params.helix_angle_deg, m)
        j_n = 2 * self.params.backlash_factor * m
        pin = self.pin()
        return {
            "normal_module_mm": m,
            "normal_pressure_angle_deg": float(self.params.pressure_angle_deg),
            "transverse_pressure_angle_deg": float(np.rad2deg(self.alpha_t)),
            "helix_angle_deg": float(self.params.helix_angle_deg),
            "rack_hand": self.hand,
            "rack_teeth": self.teeth,
            "rack_length_mm": self.length,
            "rack_face_width_mm": self.face_width or None,
            "rack_height_mm": self.height,
            "rack_datum_line_height_mm": self.pitch_line_height,
            "rack_body_mm": self.height - self.addendum - self.dedendum,
            "normal_pitch_mm": self.normal_pitch,
            "transverse_pitch_mm": self.pitch,
            "rack_addendum_mm": self.addendum,
            "rack_dedendum_mm": self.dedendum,
            "rack_tooth_depth_mm": self.addendum + self.dedendum,
            "rack_normal_tooth_thickness_mm": self.tooth_thickness,
            "rack_transverse_tooth_thickness_mm": self.tooth_thickness / float(np.cos(self.beta)),
            "rack_tip_round_mm": self.tip_round,
            "rack_root_round_mm": self.root_round,
            "rack_tip_form_height_mm": self.tip_form,
            "rack_root_form_depth_mm": -self.root_form,
            "rack_pin_diameter_mm": pin[0],
            "rack_over_pin_from_back_mm": pin[1],
            "pinion_reference_diameter_mm": 2 * r,
            "pinion_base_diameter_mm": 2 * rb,
            "pinion_tip_diameter_mm": 2 * tip,
            "pinion_root_diameter_mm": 2 * root,
            "pinion_tip_form_diameter_mm": 2 * float(max(profile.involute_radii)),
            "pinion_root_form_diameter_mm": 2 * float(min(profile.involute_radii)),
            "pinion_active_root_diameter_mm": 2 * float(np.hypot(rb, start)),
            "axis_to_datum_line_mm": self.distance,
            "axis_to_back_mm": self.distance + self.pitch_line_height,
            "pinion_tip_to_rack_root_mm": self.distance + self.dedendum - tip,
            "rack_tip_to_pinion_root_mm": self.distance - self.addendum - root,
            "contact_ratio_nominal": float(nominal),
            "contact_ratio_drawn": float(max(end - start, 0.0) / base_pitch),
            "overlap_ratio": None if overlap is None else float(overlap),
            "path_of_contact_mm": float(max(end - start, 0.0)),
            "rack_tip_past_pinion_involute_mm": float(max(form_low - start_rack, 0.0)),
            "normal_backlash_mm": j_n,
            "backlash_along_rack_mm": j_n / float(np.cos(self.alpha_t) * np.cos(beta_b)),
            "radial_backlash_mm": j_n / (2 * sin_a),
            "travel_per_turn_mm": float(2 * np.pi * r),
        }

    def pin(self) -> Tuple[float, Optional[float]]:
        """Diameter of the pin that touches both flanks of a space at the datum line, and the
        height of its top over the back of the rack (the space is measured with a pin along it)."""

        space = self.normal_pitch - self.tooth_thickness
        diameter = float(space / np.cos(self.alpha))
        top = 0.5 * diameter * np.sin(self.alpha) + 0.5 * diameter
        if self.asked.modified:
            # The pin sinks deeper between the modified flanks until it touches them again.
            flank = np.vstack([c.sample(20001) for c in self.half_tooth if c.role == "flank"])

            def room(y):
                return float(np.hypot(0.5 * self.normal_pitch - flank[:, 0], y - flank[:, 1]).min() - 0.5 * diameter)

            centre = 0.5 * diameter * np.sin(self.alpha)
            if room(centre - 0.5 * self.module) < 0:
                top = 0.5 * diameter + float(brentq(room, centre - 0.5 * self.module, centre + 0.1 * self.module))
        return diameter, (float(self.pitch_line_height + top) if top > self.addendum else None)


def _pinion_circles(pair: RackPair) -> Tuple[float, float]:
    """Tip and root radius of the pinion as drawn."""

    smallest, largest = model3d._outline_radii(pair.pinion.profile)
    drawn, root = pair.pinion.profile.tip_radius, pair.pinion.profile.root_radius
    return float(largest if drawn is None else drawn), float(smallest if root is None else root)


# --- Curves ---------------------------------------------------------------------------------

def _between(curve: ToolCurve, low: float, high: float) -> Optional[ToolCurve]:
    """The part of a curve of the teeth (x grows along it) between two abscissae, or ``None``."""

    x0, x1 = float(curve.start[0]), float(curve.end[0])
    if x1 <= low + tool_curves.LEAST_LENGTH or x0 >= high - tool_curves.LEAST_LENGTH:
        return None
    if x0 >= low - tool_curves.LEAST_LENGTH and x1 <= high + tool_curves.LEAST_LENGTH:
        return curve
    a, b = max(x0, low), min(x1, high)
    if curve.arc is not None:
        cx, cy, radius, start, end = curve.arc
        sign = 1.0 if np.sin(0.5 * (start + end)) > 0 else -1.0  # upper or lower half of the circle

        def angle(x, given):
            found = sign * np.arccos(np.clip((x - cx) / radius, -1.0, 1.0))
            return float(found + 2 * np.pi * round((given - found) / (2 * np.pi)))

        return tool_curves.arc(curve.role, (cx, cy), radius, angle(a, start), angle(b, end))

    if curve.poles is not None:
        q0, q1, q2 = curve.poles

        def place(x):  # the parameter at the abscissa x, which grows along the curve
            return float(brentq(lambda t: ((1 - t) ** 2 * q0 + 2 * t * (1 - t) * q1 + t * t * q2)[0] - x, 0.0, 1.0,
                                xtol=1e-15)) if x0 < x < x1 else float(x >= x1)

        t0, t1 = place(a), place(b)

        def blossom(s, t):
            return (1 - s) * (1 - t) * q0 + (s * (1 - t) + t * (1 - s)) * q1 + s * t * q2

        return tool_curves.parabola(curve.role, (blossom(t0, t0), blossom(t0, t1), blossom(t1, t1)))

    def at(x):
        return curve.start + (x - x0) / (x1 - x0) * (curve.end - curve.start)

    return tool_curves.line(curve.role, at(a), at(b))


def _tooth(params: GearPairParameters):
    """The rack's half tooth in the normal section without modifications, its sizes and notes."""

    m, alpha = float(params.module), float(np.deg2rad(params.pressure_angle_deg))
    a, d, c, e = params.rack_factors("driven")
    b = float(params.backlash_factor)
    notes: List[str] = []
    sin_a, cos_a, tan_a = np.sin(alpha), np.cos(alpha), np.tan(alpha)
    limit = gear_math.max_rack_tip_radius(params.pressure_angle_deg, 0.0, d)
    if limit < 0:
        raise ValueError(f"The flanks of the rack's tooth space meet above its root line: the dedendum d = {d:g} is "
                         f"too large for a pressure angle of {params.pressure_angle_deg:g} degrees.")
    if c > limit:
        notes.append(f"Rack: the root radius c is reduced from {c:g} to {limit:.4f} (x m), a full round root "
                     "(ISO 21771-1, 4.3.3).")
        c = float(limit)
    addendum = a * m
    dedendum = d * m + gear_math.tool_infeed(b, params.pressure_angle_deg) * m
    rho, round_ = c * m, e * m
    half = 0.25 * np.pi * m - 0.5 * b * m / cos_a      # half thickness on the datum line

    def flank(y):
        return half - y * tan_a

    height, chamfer_deg = params.tip_chamfer("driven", rack=True)
    if not flank(addendum) > 0:
        raise ValueError(f"The rack tooth is pointed below its tip line: reduce its addendum factor a = {a:g}.")
    middle = 0.5 * np.pi * m
    # From the tip down: tip line, tip round, chamfer, flank, root fillet, root line.
    last = alpha                                        # angle of the line that meets the tip
    corner = np.array([flank(addendum), addendum])      # where it meets the tip line
    foot = None
    if height > 0:
        last = float(np.deg2rad(chamfer_deg))
        foot = np.array([flank(addendum - height), addendum - height])
        corner = np.array([foot[0] - height * np.tan(last), addendum])
        if corner[0] < 0:
            raise ValueError(f"The tip chamfer h_K = {height:g} mm makes the rack tooth pointed.")
    widest = float(corner[0] * np.cos(last) / (1 - np.sin(last)))
    if round_ > widest:
        notes.append(f"Rack: the tip round e is reduced from {e:g} to {widest / m:.4f} (x m), the largest that fits "
                     "on the tip.")
        round_ = widest
    reach = round_ * (1 - np.sin(last))                 # height of the round
    if foot is not None and not reach < height:
        raise ValueError(f"The tip chamfer of the rack (h_K = {height:g} mm) must be higher than its tip round "
                         f"({reach:.4f} mm).")
    centre = np.array([corner[0] - round_ * (1 - np.sin(last)) / np.cos(last), addendum - round_])
    curves = [tool_curves.line("top_land", (0.0, addendum), (centre[0], addendum))]
    if round_ > 0:
        curves.append(tool_curves.arc("tip_round", centre, round_, 0.5 * np.pi, last))
    upper = centre + round_ * np.array([np.cos(last), np.sin(last)])
    if foot is not None:
        curves.append(tool_curves.line("tip_chamfer", upper, foot))
        upper = foot
    root_y = -dedendum + rho * (1 - sin_a)
    lower = np.array([flank(root_y), root_y])
    if not upper[1] > lower[1]:
        raise ValueError("No straight flank is left on the rack between its tip and its root fillet.")
    curves.append(tool_curves.line("flank", upper, lower))
    fillet = lower + rho * np.array([cos_a, sin_a])
    if rho > 0:
        curves.append(tool_curves.arc("root_fillet", fillet, rho, np.pi + alpha, 1.5 * np.pi))
    if c == limit:
        fillet[0] = middle
        curves[-1] = tool_curves.arc("root_fillet", fillet, rho, np.pi + alpha, 1.5 * np.pi)
    curves.append(tool_curves.line("bottom_land", (fillet[0], -dedendum), (middle, -dedendum)))
    cos_b = np.cos(np.deg2rad(params.helix_angle_deg))
    return tool_curves.chain(curves), _Sizes(
        half=float(half), tan_a=float(tan_a), addendum=float(addendum), dedendum=float(dedendum),
        tip_round=float(round_), root_round=float(rho), chamfer=float(height), chamfer_angle=float(last),
        tip_form=float(upper[1]), root_form=float(root_y), middle=float(middle),
        # An amount normal to the flank in the transverse section, along x of the normal section.
        along=float(cos_b * np.hypot(1.0, tan_a / cos_b)), nominal_dedendum=float(dedendum),
        full_root=c == limit), notes


@dataclass(frozen=True)
class _Sizes:
    """The half tooth of the rack without modifications, in the normal section (mm, rad)."""

    half: float            # half thickness on the datum line
    tan_a: float
    addendum: float
    dedendum: float
    tip_round: float
    root_round: float
    chamfer: float         # height h_K, 0 = none
    chamfer_angle: float
    tip_form: float        # heights over the datum line where the straight flank ends
    root_form: float
    middle: float          # half the normal pitch
    along: float           # shift along x of a flank by 1 mm of modification
    nominal_dedendum: float     # of the root line that is not raised by a full round root
    full_root: bool             # one arc over the whole root of a tooth space


def _check_starts(sizes: _Sizes, asked: RackParameters) -> None:
    """Raise ``ValueError`` when a modification does not start on the straight flank."""

    low, high = sizes.root_form, sizes.tip_form
    for name, used, start in (("tip relief", asked.tip_relief > 0, asked.tip_relief_start),
                              ("root relief", asked.root_relief > 0, asked.root_relief_start),
                              ("profile crowning", asked.profile_crowning > 0, asked.crowning_centre)):
        if used and start is not None and not low < start < high:
            what = "have its centre" if name == "profile crowning" else "start"
            raise ValueError(f"Rack: the {name} must {what} on the flank, {low:.4f} to {high:.4f} mm over the "
                             f"datum line (got {start:g}).")
    if asked.tip_relief > 0 and asked.root_relief > 0 and not asked.tip_relief_start >= asked.root_relief_start:
        raise ValueError("Rack: the tip and the root relief overlap: the tip relief must start above the root relief.")


def _joint(past, low: float, high: float, what: str) -> float:
    """Height between ``low`` and ``high`` where an arc is tangent to the modified flank."""

    if not past(low) < 0 < past(high):
        raise ValueError(f"Rack: there is no room for the {what} on the modified flank: make the modification or the "
                         "radius smaller.")
    return float(brentq(past, low, high, xtol=1e-14))


def _flank_law(sizes: _Sizes, asked: RackParameters, lead: Tuple[float, float] = (0.0, 0.0)):
    """The flank of :func:`_half_tooth` as two functions of the height: distance from the middle of the tooth,
    and angle to the height (rad)."""

    low, high = sizes.root_form, sizes.tip_form
    height = high - low
    tip, root = asked.tip_relief_start, asked.root_relief_start
    centre = 0.5 * (low + high) if asked.crowning_centre is None else float(asked.crowning_centre)
    reach = max(high - centre, centre - low)
    slope, crowning = asked.profile_slope, asked.profile_crowning

    def amount(y):
        """Modification and its derivative by the height."""
        u = (y - low) / height
        value, rate = lead[0] + lead[1] * u, lead[1] / height
        value += slope * u if slope > 0 else -slope * (1 - u)
        rate += slope / height
        value += crowning * ((y - centre) / reach) ** 2
        rate += 2 * crowning * (y - centre) / reach ** 2
        if asked.tip_relief > 0:
            value = value + asked.tip_relief * np.maximum(y - tip, 0.0) / (high - tip)
            rate = rate + np.where(y > tip, asked.tip_relief / (high - tip), 0.0)
        if asked.root_relief > 0:
            value = value + asked.root_relief * np.maximum(root - y, 0.0) / (root - low)
            rate = rate - np.where(y < root, asked.root_relief / (root - low), 0.0)
        return value, rate

    def x(y):
        return sizes.half - y * sizes.tan_a - sizes.along * amount(y)[0]

    def lean(y):
        """Angle of the flank to the height."""
        return np.arctan(sizes.tan_a + sizes.along * amount(y)[1])

    return x, lean


def _full_root(sizes: _Sizes, flanks) -> Tuple[float, float]:
    """Radius of the arc that is tangent to both flanks of a tooth space (:func:`_flank_law`) and to the
    root line, and the distance of its centre from the middle of the first flank's tooth."""

    low, bottom, usual = sizes.root_form, -sizes.dedendum, sizes.root_round

    def centre(flank, radius):
        x, lean = flank
        y = _joint(lambda y: y + radius * np.sin(lean(y)) - (bottom + radius), max(bottom, low - 0.5 * usual),
                   low + 0.5 * usual, "root fillet")
        return x(y) + radius * np.cos(lean(y))

    def past(radius):
        return sum(centre(flank, radius) for flank in flanks) - 2 * sizes.middle

    if not past(0.8 * usual) < 0 < past(1.2 * usual):
        raise ValueError("Rack: there is no full round root between the modified flanks: make the modification smaller.")
    radius = float(brentq(past, 0.8 * usual, 1.2 * usual, xtol=1e-14))
    return radius, float(centre(flanks[0], radius))


def _half_tooth(sizes: _Sizes, asked: RackParameters, lead: Tuple[float, float] = (0.0, 0.0),
                across: Tuple[float, float] = (0.0, 0.0)) -> List[ToolCurve]:
    """The half tooth x >= 0 in the normal section with the modifications ``asked`` and the amount
    ``lead[0] + lead[1] u`` of the flank line at this depth (``u``: :meth:`RackPair.lead_amount`);
    ``across`` is that of the other flank of the tooth space, which a full round root touches too.

    Every piece of the flank between two starts is a parabola of the height (or a line).
    """

    low, high = sizes.root_form, sizes.tip_form
    tip, root = asked.tip_relief_start, asked.root_relief_start
    x, lean = _flank_law(sizes, asked, lead)

    # Tip: the round (radius kept) tangent to the tip line and to the flank or the chamfer.
    e, top = sizes.tip_round, sizes.addendum
    curves = []
    if sizes.chamfer > 0:
        foot, last = high, sizes.chamfer_angle
        corner = x(high) - sizes.chamfer * np.tan(last)
        middle = np.array([corner - e * (1 - np.sin(last)) / np.cos(last), top - e])
    else:
        foot = top
        if e > 0:
            def over(y):
                return y - e * np.sin(lean(y)) - (top - e)

            foot = _joint(over, max(low, high - 0.5 * e), min(top, high + 0.5 * e), "tip round")
        last = lean(foot)
        middle = np.array([x(foot) - e * np.cos(last), top - e])
    if middle[0] < -1e-12:
        raise ValueError("Rack: there is no room for the tip round on the modified tip: make the modification or the "
                         "tip round smaller.")
    curves.append(tool_curves.line("top_land", (0.0, top), (middle[0], top)))
    if e > 0:
        curves.append(tool_curves.arc("tip_round", middle, e, 0.5 * np.pi, last))
    if sizes.chamfer > 0:
        curves.append(tool_curves.line("tip_chamfer", middle + e * np.array([np.cos(last), np.sin(last)]),
                                       (x(high), high)))
    # Root: the fillet (radius kept) tangent to the flank and the root line; a full round root stays one.
    rho, bottom = sizes.root_round, -sizes.dedendum
    if sizes.full_root:
        rho, seat = _full_root(sizes, ((x, lean), _flank_law(sizes, asked, across)))
    end = low
    if rho > 0:
        def under(y):
            return y + rho * np.sin(lean(y)) - (bottom + rho)

        end = _joint(under, max(bottom, low - 0.5 * rho), min(foot, low + 0.5 * rho), "root fillet")
    corners = sorted((y for y, used in ((tip, asked.tip_relief > 0), (root, asked.root_relief > 0)) if used),
                     reverse=True)
    corners = [y for k, y in enumerate(corners) if end < y < foot and y not in corners[:k]]
    for a, b in zip([foot, *corners], [*corners, end], strict=True):
        m = 0.5 * (a + b)
        curves.append(tool_curves.parabola("flank", ((x(a), a), (2 * x(m) - 0.5 * (x(a) + x(b)), m), (x(b), b))))
    fillet = np.array([x(end), end])
    if rho > 0:
        angle = lean(end)
        fillet = fillet + rho * np.array([np.cos(angle), np.sin(angle)])
        if sizes.full_root:
            fillet[0] = seat
        curves.append(tool_curves.arc("root_fillet", fillet, rho, np.pi + angle, 1.5 * np.pi))
    if sizes.full_root:
        return tool_curves.chain(curves)
    if fillet[0] > sizes.middle + 1e-9:
        raise ValueError("Rack: the root fillets of a tooth space meet before the root line with this modification: "
                         "make the root radius smaller.")
    curves.append(tool_curves.line("bottom_land", (fillet[0], bottom), (sizes.middle, bottom)))
    return tool_curves.chain(curves)


# --- Inputs ------------------------------------------------------------------------------------

# Inputs of a gear pair that a rack does not use, with what they are in the note that names them.
UNUSED = tuple(one for one in PAIR_OPTIONS if isinstance(one.rack, str))


def prepare(params: GearPairParameters) -> Tuple[GearPairParameters, List[str]]:
    """Parameters with only what a rack and its pinion use, and what was given and left out.

    Raises:
        ValueError: For an input that changes the pinion but cannot be used with a rack yet.
    """

    if params.driver.teeth < 0:
        raise ValueError("A rack meshes with an external gear: give gear 1 a positive number of teeth.")
    unused, changes = [], {"mating_tool_radius": 0.0}   # the end mill check is made for gear pairs only
    if params.root_fillet_method == "mating_optimized" and params.mating_tool_radius > 0:
        unused.append("end mill")
    for one in UNUSED:
        if one.value_in(params) != one.default:
            changes[one.name_of_field] = one.default
            if one.rack not in unused:
                unused.append(one.rack)
    for side in FLANK_SIDES:
        mod = params.flank_line("driven", side)
        if mod.triangular_tip or mod.triangular_root:
            raise ValueError("A triangular end relief is placed by roll angles, which a rack does not have: leave out "
                             "C_Ta and C_Tf of gear 2, or use end reliefs.")
        if mod.topography is not None and not mod.topography.is_zero:
            raise ValueError("A topographical modification is given by diameters, which a rack does not have: leave "
                             "out the one of gear 2.")
    # Gear 2 is only a place holder: nothing of the pinion depends on it.
    return replace(params, driven=GearSpec(teeth=params.driver.teeth, profile_shift=0.0), **changes), unused


def _fitted_teeth(given: GearPairParameters, section: GearPairParameters, rack: RackParameters):
    """The rack's half tooth, and ``section`` ready to draw the pinion, with the mating-optimised roots that are
    asked for: ``(section, curves, sizes, fit of the rack's root, notes)``.

    The pinion's root is fitted to the rack's tip and the rack's root to the pinion's tip.  With
    modified flanks each depends a little on where the other's flank ends, so they are solved in turn.
    """

    curves, sizes, notes = _tooth(given)
    if rack.modified:
        _check_starts(sizes, rack)
        curves = _half_tooth(sizes, rack)
    fit_pinion, fit_rack = (method == "mating_optimized" for method in (section.root_fillet_method, rack.root_method))
    if fit_rack:
        notes = [note for note in notes if "the root radius c" not in note]
    radius, alpha_t = 0.5 * section.module * given.driver.teeth, float(np.deg2rad(section.pressure_angle_deg))
    cos_beta = float(np.cos(np.deg2rad(given.helix_angle_deg)))
    distance = radius + given.driver.profile_shift * given.module
    taken = rack.tip_relief + rack.root_relief + abs(rack.profile_slope) + rack.profile_crowning
    form_tool, found, roll = (curves, sizes), None, None
    for _ in range(FIT_ROUNDS if fit_rack else 1):
        if fit_pinion:
            section = replace(section, mate_rack=rack_fit.rack_tooth(
                curves, given.driver.teeth, radius, alpha_t, cos_beta, distance, taken))
        if not fit_rack:
            break
        before = (sizes.root_form, roll)
        pinion = tooth_setup.fit_gear(section, "driver")
        radii = geometry_generator.generate_tooth_profile(section, "driver", end_mill=False)[0].involute_radii
        roll = float(np.sqrt(max((min(radii) / pinion.base_radius) ** 2 - 1.0, 0.0)))

        def flank(y, low, sizes=sizes):
            x, lean = _flank_law(replace(sizes, root_form=float(low)), rack)
            return x(y), lean(y)

        space = rack_fit.RackSpace(flank=flank, middle=sizes.middle, bottom=-sizes.nominal_dedendum,
                                   tip_form=sizes.tip_form, cos_beta=cos_beta)
        try:
            found = rack_fit.fit_rack_root(space, pinion, roll, radius, alpha_t, distance,
                                           given.mating_allowance * given.module, sizes.root_form)
        except FilletNotFound as reason:
            curves, sizes = form_tool
            notes.append(f"Rack: no mating-optimised root: {reason}. The root of the form tool is drawn.")
            found, fit_rack = None, False
            if not fit_pinion:
                break
            continue
        sizes = replace(sizes, root_round=found.radius, root_form=found.low, dedendum=-found.bottom,
                        full_root=found.full)
        if rack.modified:
            _check_starts(sizes, rack)
        curves = _half_tooth(sizes, rack)
        if not (rack.modified or pinion.relief_at(roll) is not None) or (
                before[1] is not None and abs(found.low - before[0]) < FIT_ACCURACY
                and abs(roll - before[1]) * pinion.base_radius < FIT_ACCURACY):
            break
    return section, curves, sizes, found, notes


def make_rack_pair(params: GearPairParameters, rack: Optional[RackParameters] = None) -> RackPair:
    """The pinion (gear 1 of ``params``) as it is always drawn, and its rack.

    Raises:
        ValueError: With the reason, when the teeth or the body cannot be made.
    """

    rack = rack or RackParameters()
    given, unused = prepare(params)
    section = helical.transverse_parameters(given)
    section, curves, sizes, root_fit, notes = _fitted_teeth(given, section, rack)
    tip_form, root_form = sizes.tip_form, sizes.root_form
    if rack.modified:
        flank = [c for c in curves if c.role == "flank"]
        tip_form, root_form = float(flank[0].start[1]), float(flank[-1].end[1])
    draw = (geometry_generator.generate_tooth_profile if section.segmentation.tolerance is None
            else segmentation.fit)
    profile, teeth, pitch, align, status = draw(section, "driver")
    if profile.shape_accuracy is None:
        profile.shape_accuracy = segmentation.measure(section, "driver", profile)
    model3d.check_body(given, "driver", profile)
    pinion = GearProfileGeometry(profile=profile, teeth=int(teeth), pitch_angle=float(pitch),
                                 alignment_angle=float(align), undercut_status=_describe_undercut(status),
                                 notes=list(profile.notes))
    depth = sizes.addendum + sizes.dedendum
    height = (sizes.addendum + sizes.nominal_dedendum + DEFAULT_BODY * given.module if rack.height is None
              else float(rack.height))
    if not height > depth:
        raise ValueError(f"The rack height {height:g} mm must be above its tooth depth {depth:.4f} mm.")
    p_t = np.pi * given.module / np.cos(np.deg2rad(given.helix_angle_deg))
    if rack.length is not None:
        length, count = float(rack.length), 0
        if not p_t <= length <= MOST_TEETH * p_t:
            raise ValueError(f"The rack length must be from one pitch ({p_t:.4f} mm) to {MOST_TEETH} pitches "
                             f"(got {length:g} mm).")
        start = -0.5 * length
    else:
        count = given.driver.teeth if rack.teeth is None else int(rack.teeth)
        length = float(count * p_t)
        start = float((-(count // 2) - 0.5) * p_t)
    pair = RackPair(params=given, section=section, pinion=pinion, half_tooth=curves,
                    addendum=sizes.addendum, dedendum=sizes.dedendum, tip_round=sizes.tip_round,
                    root_round=sizes.root_round, tip_form=tip_form, asked=rack, sizes=sizes,
                    root_form=root_form, teeth=count, length=length, first_end=start, height=height,
                    face_width=float(given.gear_face_width("driven")), root_fit=root_fit, warnings=notes)
    if rack.length is not None:
        half = 0.5 * length - (0.5 * p_t)
        pair.teeth = int(2 * np.floor(half / p_t + 1e-9) + 1)
        over = abs(length / p_t - round(length / p_t)) * p_t
        if over > 1e-6 * p_t:
            pair.notes.append(f"Rack: the length {length:g} mm is {length / p_t:.4f} pitches, so the ends are not in "
                              f"the middle of a tooth space; racks to be set end to end need a multiple of "
                              f"p_t = {p_t:.6f} mm.")
        elif round(length / p_t) % 2 == 0:
            pair.notes.append("Rack: the length is an even number of pitches laid out from a tooth in the middle, so "
                              "both ends cut through the middle of a tooth; give the number of teeth instead for "
                              "ends in the tooth spaces.")
    if unused:
        pair.notes.append(f"Not used by a rack and its pinion: {', '.join(unused)}.")
    if profile.fillet_info is not None:
        profile.fillet_info.distance_name = "the axis distance"
        profile.fillet_info.tip_clearance = pair.mesh_data()["rack_tip_to_pinion_root_mm"]
    _check_mesh(pair)
    return pair


# --- Checks ------------------------------------------------------------------------------------

def rolling_overlap(pair: RackPair) -> float:
    """Deepest overlap (mm, normal to the rack's flank) of pinion and rack found while the pinion
    rolls along the rack with its flank on the rack's: about 0 when nothing but the flanks touch."""

    points = np.vstack([seg.points(ROLL_POINTS) for seg in pair.pinion.profile.segments])
    points = np.column_stack([points[:, 1], -points[:, 0]])      # the space on +x is turned to -y
    r, cos_b = pair.reference_radius, float(np.cos(pair.beta))
    play = pair.params.backlash_factor * pair.module / (np.cos(pair.alpha) * cos_b)
    tip = _pinion_circles(pair)[0]

    def depth(turn: float) -> float:
        c, s = np.cos(turn), np.sin(turn)
        x = points[:, 0] * c - points[:, 1] * s - r * turn       # the rack moves with the pitch circle
        y = points[:, 0] * s + points[:, 1] * c + pair.distance
        inside = y < pair.addendum
        if not inside.any():
            return -np.inf
        x, y = x[inside], y[inside]
        half = np.minimum(pair.half_width(y), 1e9)
        deepest = -np.inf
        for side in (1.0, -1.0):
            across = (x + side * play) * cos_b
            away = np.abs((across + 0.5 * pair.normal_pitch) % pair.normal_pitch - 0.5 * pair.normal_pitch)
            found = np.minimum((half - away) * np.cos(pair.alpha), pair.addendum - y)
            deepest = max(deepest, float(found.max()))
        return deepest

    # Turns at which the drawn pitch can meet the rack; then closer around the deepest one.
    wide = float(np.arccos(np.clip((pair.distance - pair.addendum) / tip, -1.0, 1.0))) + 2 * np.pi / pair.pinion.teeth
    turns = np.linspace(-wide, wide, ROLL_STEPS)
    found = [depth(turn) for turn in turns]
    step = turns[1] - turns[0]
    middle = turns[int(np.argmax(found))]
    return max(max(found), *(depth(turn) for turn in np.linspace(middle - step, middle + step, 41)))


def _check_mesh(pair: RackPair) -> None:
    """Add what is wrong with the mesh to ``pair.warnings``."""

    data = pair.mesh_data()
    for what, key in (("the pinion's tip and the rack's root line", "pinion_tip_to_rack_root_mm"),
                      ("the rack's tip line and the pinion's root circle", "rack_tip_to_pinion_root_mm")):
        if not data[key] > 0:
            pair.warnings.append(f"No clearance between {what} ({data[key]:.4f} mm).")
    overlap = rolling_overlap(pair)
    if overlap > TOUCH:
        pair.warnings.append(f"Interference (mesh): the teeth overlap by up to {overlap:.4f} mm while the pinion rolls "
                             "along the rack, where the tip of one meets the root fillet of the other. A shorter "
                             "addendum, a larger tip round, a smaller root radius or a shaper cutter with more teeth "
                             "helps.")
    past = data["rack_tip_past_pinion_involute_mm"]
    if past > 1e-6 * pair.module:
        pair.notes.append(f"The rack's tip passes the start of the pinion's involute (d_Ff) by {past:.4f} mm along the "
                          "line of action: the rack flank near its tip has no involute to touch.")
    if data["contact_ratio_drawn"] < 1:
        pair.warnings.append(f"The contact ratio {data['contact_ratio_drawn']:.4f} over the drawn flanks is below 1.")
    if pair.length < 2 * pair.pitch:
        pair.notes.append("The rack is shorter than two pitches.")


def pinion_inspection(pair: RackPair, pin_diameter: Optional[float] = None) -> inspection.InspectionDimensions:
    """Span and pin dimensions of the pinion, as for gear 1 of a pair."""

    return inspection.inspect_gear(pair.params, "driver", pair.pinion, pin_diameter)


def report_lines(pair: RackPair) -> List[str]:
    """The main dimensions in words."""

    d = pair.mesh_data()
    helical_pair = bool(pair.params.helix_angle_deg)
    p = pair.params
    out = [
        f"Rack            : m_n = {d['normal_module_mm']:g} mm, alpha_n = {d['normal_pressure_angle_deg']:g} deg"
        + (f", beta = {d['helix_angle_deg']:g} deg, {d['rack_hand']} hand (the pinion {p.helix_hand} hand)"
           if helical_pair else ", straight teeth"),
        f"Rack            : {d['rack_teeth']} whole teeth, length L = {pair.length:.4f} mm"
        + (f", face width b = {pair.face_width:g} mm" if pair.face_width > 0 else ", no face width given"),
        f"Rack            : height {pair.height:.4f} mm (back to tip line), back to datum line "
        f"{pair.pitch_line_height:.4f} mm, body below the teeth {d['rack_body_mm']:.4f} mm",
        *_herringbone_lines(pair),
        "Rack tooth      : " + (f"normal pitch p_n = {d['normal_pitch_mm']:.6f}, pitch along the length "
                                f"p_t = {d['transverse_pitch_mm']:.6f} mm" if helical_pair
                                else f"pitch p = {d['normal_pitch_mm']:.6f} mm"),
        f"Rack tooth      : addendum {pair.addendum:.4f}, dedendum {pair.dedendum:.4f}, depth "
        f"{d['rack_tooth_depth_mm']:.4f} mm; normal tooth thickness on the datum line {pair.tooth_thickness:.4f} mm"
        + (" before modification" if pair.asked.modified or pair.lead_modified else ""),
        *_root_fit_lines(pair),
        f"Rack tooth      : tip round {pair.tip_round:.4f}, root fillet {pair.root_round:.4f} mm; "
        f"{'flank' if pair.asked.modified else 'straight flank'} from "
        f"{pair.tip_form:.4f} above to {-pair.root_form:.4f} mm below the datum line",
    ]
    out += _modification_lines(pair)
    if d["rack_over_pin_from_back_mm"] is not None:
        out.append(f"Rack inspection : over a pin of {d['rack_pin_diameter_mm']:.4f} mm in a tooth space, from the back "
                   f"{d['rack_over_pin_from_back_mm']:.4f} mm")
    out += [
        f"Pinion          : z = {p.driver.teeth}, x = {p.driver.profile_shift:g}, d = "
        f"{d['pinion_reference_diameter_mm']:.4f}, d_b = {d['pinion_base_diameter_mm']:.4f}, d_a = "
        f"{d['pinion_tip_diameter_mm']:.4f}, d_f = {d['pinion_root_diameter_mm']:.4f} mm",
        f"Pinion          : d_Fa = {d['pinion_tip_form_diameter_mm']:.4f}, d_Nf = "
        f"{d['pinion_active_root_diameter_mm']:.4f}, d_Ff = {d['pinion_root_form_diameter_mm']:.4f} mm",
        f"Pinion undercut : {pair.pinion.undercut_status}",
        *(f"Pinion fillet   : {line}" for line in
          (pair.pinion.fillet_info.lines(pair.section.module) if pair.pinion.fillet_info is not None else ())),
        f"Mounting        : pinion axis to the rack's datum line {pair.distance:.4f} mm, to its back "
        f"{d['axis_to_back_mm']:.4f} mm",
        f"Clearance       : pinion tip to rack root {d['pinion_tip_to_rack_root_mm']:.4f} mm, rack tip to pinion root "
        f"{d['rack_tip_to_pinion_root_mm']:.4f} mm",
        f"Backlash        : normal j_bn = {d['normal_backlash_mm']:.4f} mm, along the rack "
        f"{d['backlash_along_rack_mm']:.4f} mm, radial j_r = {d['radial_backlash_mm']:.4f} mm (nearer by that "
        "the teeth touch on both flanks)",
        f"Contact ratio   : {d['contact_ratio_nominal']:.4f} (nominal{' transverse' if helical_pair else ''}, tip to "
        f"tip), {d['contact_ratio_drawn']:.4f} (over the drawn flanks)",
    ]
    if helical_pair:
        out.append("Overlap ratio   : " + ("not computed (give the face width)" if d["overlap_ratio"] is None
                                           else f"{d['overlap_ratio']:.4f} (total contact ratio "
                                                f"{d['contact_ratio_nominal'] + d['overlap_ratio']:.4f})"))
    travel = f"Travel          : {d['travel_per_turn_mm']:.6f} mm per turn of the pinion"
    if p.speed_n1 > 0:
        travel += f", {d['travel_per_turn_mm'] * p.speed_n1 / 60000:.4f} m/s at {p.speed_n1:g} rpm"
    out.append(travel)
    for note in pair.pinion.notes:
        out.append(f"{'Note' if isinstance(note, InfoNote) else 'Warning'} (pinion): {note}")
    if pair.pinion.profile.shape_accuracy is not None:
        out += [f"Shape (pinion)  : {line}" for line in pair.pinion.profile.shape_accuracy.lines()]
    out += [f"Warning: {text}" for text in pair.warnings]
    return out + [f"Note: {text}" for text in pair.notes]


def _root_fit_lines(pair: RackPair) -> List[str]:
    """The mating-optimised root of the rack in words."""

    fit = pair.root_fit
    if fit is None:
        return []
    nominal, near = (-y for y in fit.contact_end)
    out = [f"Rack root       : mating-optimised, rho_f = {fit.radius:.4f} mm ({fit.radius / pair.module:.3f} m, "
           f"{'full root radius' if fit.full else 'arc tangent to the root line'}), from {-fit.low:.4f} mm below the datum line",
           f"Rack root       : the pinion touches the rack down to {nominal:.4f} mm below the datum line "
           f"({near:.4f} mm with the axis {fit.allowance:g} mm nearer); its tooth then clears the root by "
           f"{max(fit.clearance, 0.0):.4f} mm or more"]
    raised = pair.sizes.nominal_dedendum - pair.dedendum
    if raised > 1e-9:
        out.append(f"Rack root       : dedendum {pair.sizes.nominal_dedendum:.4f} -> {pair.dedendum:.4f} mm (the full "
                   "root radius makes the tooth space shallower)")
    return out


def groove_depth(pair: RackPair) -> float:
    """How deep the gap of a herringbone rack is below its root line (mm), as on a gear."""

    given = pair.params.herringbone_groove_depth
    return 0.25 * pair.module if given is None else float(given)


def _herringbone_lines(pair: RackPair) -> List[str]:
    """The two helices of a herringbone pinion and rack in words."""

    p = pair.params
    if not p.herringbone:
        return []
    out = ["Herringbone     : two helices of opposite hand, symmetric about the middle plane of the face width; the "
           "middle planes of pinion and rack coincide"]
    if not pair.face_width > 0:
        return out
    gap, rounding = float(p.herringbone_gap), float(p.herringbone_round)
    text = (f"gap {gap:g} mm, {groove_depth(pair):.4f} mm below the root line" if gap else
            f"no gap, rounded over {rounding:g} mm either side of the middle plane" if rounding else
            "no gap, sharp middle")
    if p.herringbone_relief > 0:
        text += (f"; middle relief {p.herringbone_relief:g} mm off all flanks, ending {p.herringbone_relief_zone:g} mm "
                 "either side")
    return [*out, f"Herringbone     : one helix b_B = {p.herringbone_half_width('driven'):g} mm on the rack, {text}"]


def _modification_lines(pair: RackPair) -> List[str]:
    """The modifications of the rack in words."""

    asked, out = pair.asked, []
    if asked.modified:
        parts = []
        if asked.tip_relief:
            parts.append(f"tip relief C_alpha_a = {asked.tip_relief:.4f} mm from {asked.tip_relief_start:+.4f} mm")
        if asked.root_relief:
            parts.append(f"root relief C_alpha_f = {asked.root_relief:.4f} mm from {asked.root_relief_start:+.4f} mm")
        if asked.profile_slope:
            parts.append(f"profile slope C_H_alpha = {asked.profile_slope:+.4f} mm")
        if asked.profile_crowning:
            centre = asked.crowning_centre
            centre = 0.5 * (pair.sizes.tip_form + pair.sizes.root_form) if centre is None else centre
            parts.append(f"profile crowning C_alpha = {asked.profile_crowning:.4f} mm about {centre:+.4f} mm")
        out.append("Rack flank      : " + ", ".join(parts) + " (heights over the datum line; full amounts at "
                   f"{pair.sizes.tip_form:+.4f} and {pair.sizes.root_form:+.4f} mm)")
    if pair.lead_modified:
        for side in FLANK_SIDES:
            values = pair.params.flank_line("driven", side).to_dict()
            if values:
                out.append(f"Rack flank      : {side} flank line " + ", ".join(
                    f"{key} = {value:g}" if isinstance(value, (int, float)) else f"{key} {value}"
                    for key, value in values.items()) + " (mm; in the STEP file and the section in mesh)")
    return out


def chain_gap(curves: Sequence[ToolCurve]) -> float:
    """Largest distance between the end of a curve and the start of the next."""

    return max((float(np.hypot(*(b.start - a.end))) for a, b in zip(curves[:-1], curves[1:], strict=True)),
               default=0.0)
