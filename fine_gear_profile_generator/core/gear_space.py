"""The tooth space of a drawn gear, as the tool that cuts it sees it.

:class:`GearSpace` gathers what the tool shapes (:mod:`.tool_shapes`, :mod:`.skiving`) need
from a generated gear: its section, its circles and its flanks with their modifications.

Frame: transverse plane, gear centre at the origin, one tooth *space* centred on +x (also
for a ring gear, which FGPG draws through its complement).  Only the +y side is described;
the other is its mirror image.  Lengths in mm, angles in rad.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, List, Optional, Tuple

import numpy as np

from . import fillet_join, model3d, tooth_setup
from .models import GearPairParameters, GearPairResult, StructuredToothProfile

# How far (x m) a part of a flank is carried on past its ends, for the crossing with the next.
RUN_ON = 0.3
FLANK_POINTS = 401


@dataclass
class FlankPart:
    """A part of the flank with one law: the material taken off (mm, normal to the involute)
    and its slope, as functions of the roll length ``rho``, between two roll lengths."""

    role: str
    start: float
    end: float
    amount: Callable[[np.ndarray], np.ndarray]
    slope: Callable[[np.ndarray], np.ndarray]


@dataclass
class GearSpace:
    """The tooth space of one gear (see the module)."""

    label: str
    gear_type: str
    params: GearPairParameters      # as given (normal values)
    section: GearPairParameters     # transverse values
    profile: StructuredToothProfile
    tooth: tooth_setup.ResolvedTooth
    method: str                     # the fillet method that was drawn
    teeth: int
    internal: bool
    reference_radius: float
    base_radius: float
    tip_radius: float
    root_radius: float              # of the drawn space
    generating_shift: float         # x_E m_n (mm); for a ring as of its complement
    half_space: float               # half angle of the space on the base circle
    roll_start: float               # roll lengths of the drawn involute, root side first
    roll_end: float
    screw: float                    # turn of the section per mm of height (+z), rad/mm

    @property
    def normal_module(self) -> float:
        return float(self.params.module)

    @property
    def normal_pressure_angle(self) -> float:
        return float(np.deg2rad(self.params.pressure_angle_deg))

    @property
    def pressure_angle(self) -> float:
        """Transverse pressure angle (rad)."""
        return float(np.deg2rad(self.section.pressure_angle_deg))

    @property
    def helix_angle(self) -> float:
        return float(np.deg2rad(self.params.helix_angle_deg))

    @property
    def hand(self) -> Optional[str]:
        return model3d.helix_hand(self.params, self.gear_type)

    def operating_radius(self, centre_distance: float, tool_teeth: int) -> float:
        """Radius of the gear's pitch circle in the generating mesh with a cutter."""

        teeth = self.teeth - tool_teeth if self.internal else self.teeth + tool_teeth
        return float(centre_distance * self.teeth / teeth)

    # -- the flank --------------------------------------------------------

    def _angle(self, rho, turn=0.0):
        """Polar angle of the +y flank at roll length ``rho``, ``turn`` rad into the tooth."""
        t = np.asarray(rho, dtype=float) / self.base_radius
        sign = -1.0 if self.internal else 1.0
        return self.half_space + sign * (t - np.arctan(t)) + turn

    def flank(self, rho, part: Optional[FlankPart] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Points of the +y flank at roll lengths ``rho`` and unit normals into the space."""

        rho = np.asarray(rho, dtype=float)
        rb = self.base_radius
        amount = np.zeros_like(rho) if part is None else part.amount(rho)
        slope = np.zeros_like(rho) if part is None else part.slope(rho)
        radius = np.hypot(rb, rho)
        angle = self._angle(rho, amount / rb)
        sign = -1.0 if self.internal else 1.0
        e_r = np.column_stack([np.cos(angle), np.sin(angle)])
        e_t = np.column_stack([-np.sin(angle), np.cos(angle)])
        # d(radius)/d(rho) and radius d(angle)/d(rho); the normal is square to them, towards -e_t.
        d_r = rho / radius
        d_t = radius * (sign * rho * rho / (rb * (rb * rb + rho * rho)) + slope / rb)
        normal = d_t[:, None] * e_r - d_r[:, None] * e_t
        return radius[:, None] * e_r, normal / np.linalg.norm(normal, axis=1, keepdims=True)

    def flank_parts(self, tip_roll: float) -> List[FlankPart]:
        """The modified flank from the root form diameter to ``tip_roll`` (beyond the tip form
        diameter; of a ring, whose tip lies at the smaller roll lengths, below it).

        One part for each law between the corners where a relief starts; the last runs on to
        ``tip_roll`` under its own law.  Empty for an unmodified flank.
        """

        relief = self.profile.flank_modification
        if relief is None:
            return []
        low, high = sorted((relief.root_end, relief.tip_end))
        corners = sorted((r for r, c in ((relief.tip_start, relief.tip_amount),
                                         (relief.root_start, relief.root_amount))
                          if c > 0 and low < r < high), reverse=self.internal)
        farther = min if self.internal else max
        root_end = relief.root_end if self.joint is None else self.joint.rho
        bounds = [root_end, *corners, farther(tip_roll, relief.tip_end)]
        parts = []
        for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
            middle = 0.5 * (lo + (max(hi, relief.tip_end) if self.internal else min(hi, relief.tip_end)))
            towards_tip = -1.0 if self.internal else 1.0
            tip_on = relief.tip_amount > 0 and towards_tip * (middle - relief.tip_start) > 0
            root_on = relief.root_amount > 0 and towards_tip * (relief.root_start - middle) > 0
            parts.append(FlankPart("flank", lo, hi, *_law(relief, tip_on, root_on)))
        return parts

    def chamfer_points(self, radii: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Points of the +y tip chamfer (an involute of ``d_bK``) at ``radii`` and unit normals into the space."""

        chamfer = self.tooth.chamfer
        angles = chamfer.angle(radii)
        if self.internal:  # drawn with the ring tooth on +x
            angles = np.pi / self.teeth - angles
        e_r = np.column_stack([np.cos(angles), np.sin(angles)])
        a = np.arccos(chamfer.base_radius / radii)
        # Into the space: sin(a) e_r - cos(a) e_phi; of a ring, towards the axis.
        outward = -np.sin(a) if self.internal else np.sin(a)
        return radii[:, None] * e_r, (outward[:, None] * e_r
                                      - np.cos(a)[:, None] * np.column_stack([-e_r[:, 1], e_r[:, 0]]))

    @property
    def joint(self) -> Optional[fillet_join.FilletJoint]:
        """How the generated fillet meets a flank modified at ``d_Ff``, or ``None``."""

        return self.profile.fillet_joint

    def joint_points(self, count: int) -> Tuple[np.ndarray, np.ndarray]:
        """Points of the +y side cut by the tool between its round and its curved flank
        (:meth:`.fillet_join.FilletJoint.tool_flank`), and unit normals into the space."""

        return self._into_space(*self.joint.tool_flank(count))

    def fillet_contact(self, u: float) -> Tuple[np.ndarray, np.ndarray]:
        """The point of the joint's fillet curve at its parameter ``u`` (one row) and its normal into the space."""

        return self._into_space(*self.joint.contact(u))

    def _into_space(self, points: np.ndarray, normals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Points as drawn with normals into the tooth, in this frame with normals into the space."""

        if not self.internal:
            return points, -normals
        # Drawn with the ring tooth on +x: turn its space there, seen from the other side.
        a = np.pi / self.teeth
        flip = np.array([[np.cos(a), np.sin(a)], [np.sin(a), -np.cos(a)]])
        return points @ flip, normals @ flip

    @property
    def root_turn(self) -> float:
        """Turn (rad) of the root fillet into the tooth, which brings it to the modified flank."""

        relief = self.profile.flank_modification
        joint = self.joint
        if joint is not None:
            return float(joint.turn * relief.direction)
        return 0.0 if relief is None else float(relief.amount(relief.root_end)) / self.base_radius


def _law(relief, tip_on: bool, root_on: bool):
    """Amount and slope of a modification with the tip / root relief on or off, without its kinks."""

    plain = replace(relief, tip_amount=0.0, root_amount=0.0)
    tip_rate = relief.tip_amount / (relief.tip_end - relief.tip_start) if tip_on else 0.0
    root_rate = relief.root_amount / (relief.root_start - relief.root_end) if root_on else 0.0

    def amount(rho):
        return (plain.amount(rho) + tip_rate * (rho - relief.tip_start)
                + root_rate * (relief.root_start - rho))

    def slope(rho):
        return plain.slope(rho) + tip_rate - root_rate

    return amount, slope


def gear_space(params: GearPairParameters, result: GearPairResult, gear_type: str) -> GearSpace:
    """The tooth space of ``gear_type`` (``'driver'`` or ``'driven'``) as drawn in ``result``.

    ``params`` are the inputs (with a given centre distance already resolved).
    """

    section = result.section if result.section is not None else params
    geometry = result.gear2 if gear_type == "driven" else result.gear1
    profile = geometry.profile
    internal = bool(profile.internal)
    method = ("shaper_trochoid" if profile.shaper_cutter is not None
              else "mating_optimized" if profile.fillet_info is not None else "rack_trochoid")
    # A fillet that was not possible was drawn with the rack: resolve the tooth the same way.
    first, second = section.fillet_method_for("driver"), section.fillet_method_for("driven")
    first, second = (method, second) if gear_type == "driver" else (first, method)
    tooth = tooth_setup.resolve_tooth(
        replace(section, root_fillet_method=first, driven_fillet_method=second), gear_type)
    relief = profile.flank_modification
    if tooth.chamfer is not None and relief is not None:  # as drawn: turned with the flank's tip
        tooth.chamfer = tooth.chamfer.turned(float(relief.turn(relief.tip_end)))
    m, z = section.module, tooth.teeth
    rb = float(0.5 * m * z * np.cos(tooth.base_angle))
    inner = float(m * (z / 2 - tooth.dedendum + tooth.shift))
    outer = float(m * (z / 2 + tooth.shift + tooth.addendum))
    r_root, r_tip = (outer, inner) if internal else (inner, outer)
    if profile.root_radius is not None:
        r_root = float(profile.root_radius)
    rolls = [float(np.sqrt(max(r * r - rb * rb, 0.0))) for r in profile.involute_radii]
    if internal:
        rolls = rolls[::-1]
    return GearSpace(
        label="Gear 2" if gear_type == "driven" else "Gear 1", gear_type=gear_type, params=params,
        section=section, profile=profile, tooth=tooth, method=method, teeth=int(z), internal=internal,
        reference_radius=float(0.5 * m * z), base_radius=rb, tip_radius=r_tip, root_radius=r_root,
        generating_shift=float(tooth.shift * m),
        half_space=float(np.pi / z - tooth.involute_start_angle if internal else tooth.involute_start_angle),
        roll_start=rolls[0], roll_end=rolls[1],
        # The section at height z (face I at z = 0) is at the depth -z.
        screw=float(model3d.helix_turn(params, gear_type, -1.0)),
    )
