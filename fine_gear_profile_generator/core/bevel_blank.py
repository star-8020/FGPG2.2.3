"""Inputs and blank dimensions of a straight bevel gear pair (issue #45).

Everything that ISO 23509-1 (bevel gear geometry) would settle is kept in this
module, so that it can be aligned with the standard once its text is at hand:
the names of the inputs, the pitch cone, the tooth depth and the blank angles.
The tooth surfaces themselves (:mod:`.bevel`) follow from the generating crown
gear defined here and do not depend on these conventions beyond its inputs.

FGPG conventions (not taken from ISO 23509-1; marked "ISO 23509-1" where the
standard may define them otherwise):

* Sizes are given at the heel (outer end): the outer transverse module
  ``m = m_et``, the outer pitch diameter ``d_e = m z`` and the outer cone
  distance ``R_e``.  ISO 23509-1 works with the mean point (``m_mn``,
  ``R_m``) for most quantities.
* Tapered tooth depth: addendum, dedendum, tooth thickness and the tool's edge
  radius all grow in proportion to the cone distance, so the face cone, root
  cone and pitch cone share the apex.  Every tooth surface is then a cone
  through the apex and the coefficients below have the same value at any cone
  distance (heel, mean point or toe).  ISO 23509-1 also covers uniform
  clearance and uniform depth, where the face cone of one gear is parallel to
  the root cone of its mate; those are not implemented.
* ``h_ae = m (h_a* + x)``, ``h_fe = m (h_f* - x)`` with the profile shift
  coefficient ``x`` (ISO 23509-1: ``x_hm``).
* Tooth thickness at the heel, as an arc of the pitch circle ``d_e``:
  ``s_e = m (pi/2 + 2 x tan(alpha) + x_s)`` with the thickness modification
  coefficient ``x_s`` (ISO 23509-1: ``x_smn``, defined in the normal
  section at the mean point).  The term ``2 x tan(alpha)`` is a definition
  here: on the sphere the flank of the generating crown gear is not a straight
  line, so the shift is expressed through the crown gear's tooth thickness on
  its pitch plane (see :attr:`BevelBlank.crown_half_angle`).
* The pressure angle ``alpha`` is the angle between a flank of the generating
  crown gear and the crown gear's axis.

Lengths in mm, angles in radians unless the name ends in ``_deg``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Tuple

GEARS = (1, 2)


@dataclass(frozen=True)
class BevelGearPair:
    """Inputs of a straight bevel gear pair.

    Attributes:
        teeth1, teeth2: Numbers of teeth ``z1``, ``z2``.
        module: Outer transverse module ``m_et`` (mm), at the heel.
        face_width: Face width ``b`` (mm), along the pitch cone from the heel.
        shaft_angle_deg: Shaft angle ``Sigma``; 90 for a right-angle pair.
        pressure_angle_deg: Pressure angle ``alpha`` of the generating crown gear.
        addendum_factor: ``h_a*`` (crown gear dedendum / m).
        dedendum_factor: ``h_f*`` (crown gear addendum / m).
        edge_radius_factor: Edge radius of the crown gear's teeth at the heel / m
            (``rho_a0*``); it grows with the cone distance like the teeth.
        profile_shift1, profile_shift2: ``x``; ``None`` for gear 2 is ``-x1``.
        thickness_modification1, thickness_modification2: ``x_s``; ``None`` for
            gear 2 is ``-x_s1``.
    """

    teeth1: int
    teeth2: int
    module: float
    face_width: float
    shaft_angle_deg: float = 90.0
    pressure_angle_deg: float = 20.0
    addendum_factor: float = 1.0
    dedendum_factor: float = 1.25
    edge_radius_factor: float = 0.2
    profile_shift1: float = 0.0
    profile_shift2: Optional[float] = None
    thickness_modification1: float = 0.0
    thickness_modification2: Optional[float] = None

    def teeth(self, gear: int) -> int:
        return self.teeth1 if gear == 1 else self.teeth2

    def profile_shift(self, gear: int) -> float:
        if gear == 1:
            return self.profile_shift1
        return -self.profile_shift1 + 0.0 if self.profile_shift2 is None else self.profile_shift2

    def thickness_modification(self, gear: int) -> float:
        if gear == 1:
            return self.thickness_modification1
        if self.thickness_modification2 is None:
            return -self.thickness_modification1 + 0.0
        return self.thickness_modification2

    @property
    def shaft_angle(self) -> float:
        return math.radians(self.shaft_angle_deg)

    @property
    def pressure_angle(self) -> float:
        return math.radians(self.pressure_angle_deg)

    def validate(self) -> None:
        for label, z in (("Teeth z1", self.teeth1), ("Teeth z2", self.teeth2)):
            if int(z) != z or z < 3:
                raise ValueError(f"{label} must be a whole number of at least 3 (got {z}).")
        if not self.module > 0:
            raise ValueError(f"Module m must be positive (got {self.module}).")
        if not 0 < self.shaft_angle_deg < 180:
            raise ValueError(f"Shaft angle must lie between 0 and 180 deg (got {self.shaft_angle_deg:g}).")
        if not 0 < self.pressure_angle_deg < 45:
            raise ValueError(f"Pressure angle must lie between 0 and 45 deg (got {self.pressure_angle_deg:g}).")
        if not self.addendum_factor > 0 or not self.dedendum_factor > 0:
            raise ValueError("Addendum and dedendum factors must be positive.")
        if self.edge_radius_factor < 0:
            raise ValueError(f"Edge radius factor must not be negative (got {self.edge_radius_factor}).")
        for gear in GEARS:
            delta = pitch_angles(self)[gear - 1]
            if not 0 < delta < math.pi / 2:
                raise ValueError(
                    f"Gear {gear} has a pitch angle of {math.degrees(delta):.3f} deg; only pitch angles below "
                    f"90 deg are supported (no crown gears or internal bevel gears).")
            x = self.profile_shift(gear)
            if not self.dedendum_factor - x > 0 or not self.addendum_factor + x > 0:
                raise ValueError(f"Gear {gear}: profile shift x = {x:g} leaves no addendum or no dedendum.")
        cone = outer_cone_distance(self)
        if not 0 < self.face_width < cone:
            raise ValueError(f"Face width b must be positive and below the outer cone distance "
                             f"R_e = {cone:.4f} mm (got {self.face_width}).")


def pitch_angles(pair: BevelGearPair) -> Tuple[float, float]:
    """Pitch angles ``delta1``, ``delta2`` of two cones that roll on each other."""

    sigma = pair.shaft_angle
    delta1 = math.atan2(math.sin(sigma), pair.teeth2 / pair.teeth1 + math.cos(sigma))
    return delta1, sigma - delta1


def outer_cone_distance(pair: BevelGearPair) -> float:
    """``R_e = d_e1 / (2 sin delta1)``."""

    return pair.module * pair.teeth1 / (2.0 * math.sin(pitch_angles(pair)[0]))


@dataclass(frozen=True)
class BevelBlank:
    """Blank and generating crown gear of one gear of a pair.

    The tooth surfaces are cones through the apex, so the generating crown gear
    is described on the unit sphere about the apex (angles in radians):

    Attributes:
        crown_teeth: ``z_c = z / sin(delta)`` (not a whole number in general).
        crown_half_angle: Half the angle that a tooth of the crown gear spans on
            its pitch plane, ``s_c / (2 R_e)`` with the crown gear's tooth
            thickness ``s_c = m (pi/2 - 2 x tan(alpha) - x_s)``.
        edge_radius_angle: Edge radius of the crown gear's tooth as an angle
            (geodesic radius on the unit sphere), ``rho_a0* m / R_e``.
    """

    gear: int
    teeth: int
    module: float
    face_width: float
    pressure_angle: float
    pitch_angle: float
    outer_cone_distance: float
    addendum: float
    dedendum: float
    profile_shift: float
    thickness_modification: float
    edge_radius_factor: float
    addendum_angle: float = field(init=False)
    dedendum_angle: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "addendum_angle", math.atan2(self.addendum, self.outer_cone_distance))
        object.__setattr__(self, "dedendum_angle", math.atan2(self.dedendum, self.outer_cone_distance))

    @property
    def face_angle(self) -> float:
        """Tip cone angle ``delta_a = delta + theta_a`` (tapered depth; ISO 23509-1)."""

        return self.pitch_angle + self.addendum_angle

    @property
    def root_angle(self) -> float:
        """Root cone angle ``delta_f = delta - theta_f``."""

        return self.pitch_angle - self.dedendum_angle

    @property
    def inner_cone_distance(self) -> float:
        return self.outer_cone_distance - self.face_width

    @property
    def mean_cone_distance(self) -> float:
        return self.outer_cone_distance - 0.5 * self.face_width

    @property
    def outer_pitch_diameter(self) -> float:
        return self.module * self.teeth

    @property
    def outer_tip_diameter(self) -> float:
        """``d_ae = d_e + 2 h_ae cos(delta)``."""

        return self.outer_pitch_diameter + 2.0 * self.addendum * math.cos(self.pitch_angle)

    @property
    def crown_teeth(self) -> float:
        return self.teeth / math.sin(self.pitch_angle)

    @property
    def virtual_teeth(self) -> float:
        """Teeth of the virtual cylindrical gear on the back cone, ``z_v = z / cos(delta)``."""

        return self.teeth / math.cos(self.pitch_angle)

    @property
    def outer_tooth_thickness(self) -> float:
        """``s_e``: tooth thickness at the heel as an arc of the pitch circle ``d_e``."""

        return self.module * (math.pi / 2 + 2 * self.profile_shift * math.tan(self.pressure_angle)
                              + self.thickness_modification)

    @property
    def crown_half_angle(self) -> float:
        crown_thickness = math.pi * self.module - self.outer_tooth_thickness
        return crown_thickness / (2.0 * self.outer_cone_distance)

    @property
    def edge_radius_angle(self) -> float:
        return self.edge_radius_factor * self.module / self.outer_cone_distance

    def scale(self, cone_distance: float) -> float:
        """How much larger the tooth is at ``cone_distance`` than at the heel."""

        return cone_distance / self.outer_cone_distance

    def report(self) -> str:
        deg = math.degrees
        return "\n".join([
            f"Gear {self.gear}: z = {self.teeth}, delta = {deg(self.pitch_angle):.4f} deg, "
            f"d_e = {self.outer_pitch_diameter:.4f} mm, d_ae = {self.outer_tip_diameter:.4f} mm",
            f"  R_e = {self.outer_cone_distance:.4f} mm, R_m = {self.mean_cone_distance:.4f} mm, "
            f"R_i = {self.inner_cone_distance:.4f} mm, b = {self.face_width:.4f} mm",
            f"  h_ae = {self.addendum:.4f} mm, h_fe = {self.dedendum:.4f} mm, x = {self.profile_shift:g}, "
            f"x_s = {self.thickness_modification:g}, s_e = {self.outer_tooth_thickness:.4f} mm",
            f"  theta_a = {deg(self.addendum_angle):.4f} deg, theta_f = {deg(self.dedendum_angle):.4f} deg, "
            f"delta_a = {deg(self.face_angle):.4f} deg, delta_f = {deg(self.root_angle):.4f} deg",
            f"  crown gear z_c = {self.crown_teeth:.4f}, virtual teeth z_v = {self.virtual_teeth:.4f}",
        ])


def blank(pair: BevelGearPair, gear: int) -> BevelBlank:
    """The blank of gear 1 or 2 (tapered depth, sizes at the heel)."""

    if gear not in GEARS:
        raise ValueError(f"gear must be 1 or 2 (got {gear!r}).")
    pair.validate()
    x = pair.profile_shift(gear)
    return BevelBlank(
        gear=gear,
        teeth=pair.teeth(gear),
        module=pair.module,
        face_width=pair.face_width,
        pressure_angle=pair.pressure_angle,
        pitch_angle=pitch_angles(pair)[gear - 1],
        outer_cone_distance=outer_cone_distance(pair),
        addendum=pair.module * (pair.addendum_factor + x),
        dedendum=pair.module * (pair.dedendum_factor - x),
        profile_shift=x,
        thickness_modification=pair.thickness_modification(gear),
        edge_radius_factor=pair.edge_radius_factor,
    )


def blanks(pair: BevelGearPair) -> Tuple[BevelBlank, BevelBlank]:
    return blank(pair, 1), blank(pair, 2)
