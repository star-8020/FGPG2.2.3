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
  distance (heel, mean point or toe).
* On request (``tip_cone = 'parallel'``) the tip cone runs parallel to the root
  cone of the mate instead of through the apex, as Gleason's does (KHK, *Gear
  Technical Reference*, tables 4.16 and 4.20: ``delta_a1 = delta_1 +
  theta_f2``): the clearance is the same along the face.  The addendum at the
  heel (spiral bevel gears: at the mean point), the flanks and the root are the
  same; only the height of the tips along the face changes.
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
from typing import Dict, Optional, Tuple, Union

from .options import Option, option, options_of

GEARS = (1, 2)
# Tip cone of tapered teeth: through the apex (FGPG's default) or parallel to the mate's root cone.
TIP_CONES = ("apex", "parallel")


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
        tip_cone: ``'apex'`` (the default: tip cone through the apex, so the clearance
            shrinks toward the toe) or ``'parallel'`` (parallel to the mate's root cone,
            Gleason's convention: the same clearance along the face).
    """

    teeth1: int
    teeth2: int
    module: float
    face_width: float
    shaft_angle_deg: float = option(
        90.0, key='bevel_shaft_angle', section='bevel', label="Shaft Angle, Sigma", unit="[deg] (blank = 90)",
        flag='--shaft-angle', group='bevel', help="shaft angle Sigma [deg] (default 90).")
    pressure_angle_deg: float = 20.0
    addendum_factor: float = 1.0
    dedendum_factor: float = 1.25
    edge_radius_factor: float = option(
        0.2, key='bevel_edge_radius', section='bevel', label="Edge Radius, rho_a0*", unit="x m (blank = 0.2)")
    profile_shift1: float = 0.0
    profile_shift2: Optional[float] = option(
        None, key='bevel_x2', section='bevel', label="Offset Factor, x2 (bevel)", unit="(blank = -x1)")
    thickness_modification1: float = 0.0
    thickness_modification2: Optional[float] = None
    tip_cone: str = option(
        'apex', key='bevel_tip_cone', flag='--bevel-tip-cone', group='bevel', section='bevel',
        label="Tip Cone (straight, tapered)", unit="(parallel to mate's root: Gleason)", choices=TIP_CONES,
        help="tip cone of tapered teeth, through the apex (default) or parallel to the mate's root cone "
             "(Gleason's convention: the same clearance along the face). A spiral bevel pair needs "
             "--bevel-depth tapered for it.")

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
        if self.tip_cone not in TIP_CONES:
            raise ValueError(f"Tip cone must be 'apex' or 'parallel' (got {self.tip_cone!r}).")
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
        tip_tilt: Angle between tip cone and pitch cone when the tip cone does not run
            through the apex (``theta_f`` of the mate, tip cone parallel to its root cone).
        addendum_angle: ``theta_a = atan(h_ae / R_e)``, the angle of the tip at the heel.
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
    tip_tilt: Optional[float] = None
    addendum_angle: float = field(init=False)
    dedendum_angle: float = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "addendum_angle", math.atan2(self.addendum, self.outer_cone_distance))
        object.__setattr__(self, "dedendum_angle", math.atan2(self.dedendum, self.outer_cone_distance))

    @property
    def face_angle(self) -> float:
        """Tip cone angle ``delta_a``: ``delta + theta_a`` (through the apex), or ``delta``
        plus the mate's ``theta_f`` (parallel to the mate's root cone)."""

        return self.pitch_angle + (self.addendum_angle if self.tip_tilt is None else self.tip_tilt)

    @property
    def tip_clearance(self) -> Optional[float]:
        """Clearance (mm) to the mate's root cone, square to it, when the two cones are parallel."""

        if self.tip_tilt is None:
            return None
        return self.outer_cone_distance * math.sin(self.tip_tilt) - self.addendum * math.cos(self.tip_tilt)

    def tip_offset(self, cone_distance: float) -> float:
        """Addendum at ``cone_distance``, square to the pitch cone (mm)."""

        if self.tip_tilt is None:
            return self.addendum * cone_distance / self.outer_cone_distance
        return self.addendum - (self.outer_cone_distance - cone_distance) * math.tan(self.tip_tilt)

    def tip_polar_at(self, cone_distance: float) -> float:
        """Polar angle of the tip where the cone square to the pitch cone at ``cone_distance``
        meets the tip cone."""

        if self.tip_tilt is None:
            return self.face_angle
        return self.pitch_angle + math.atan2(self.tip_offset(cone_distance), cone_distance)

    def tip_polar(self, radius: float) -> float:
        """Polar angle of the tip cone on the sphere ``radius`` about the apex."""

        if self.tip_tilt is None:
            return self.face_angle
        return self.face_angle - math.asin(self.tip_clearance / radius)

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
            f"  theta_a = {deg(self.face_angle - self.pitch_angle):.4f} deg, theta_f = {deg(self.dedendum_angle):.4f} deg, "
            f"delta_a = {deg(self.face_angle):.4f} deg, delta_f = {deg(self.root_angle):.4f} deg",
            f"  crown gear z_c = {self.crown_teeth:.4f}, virtual teeth z_v = {self.virtual_teeth:.4f}",
        ] + ([] if self.tip_tilt is None else [
            f"  Tip cone parallel to the mate's root cone (Gleason): addendum at the toe "
            f"{self.tip_offset(self.inner_cone_distance):.4f} mm, clearance {self.tip_clearance:.4f} mm along the "
            f"whole face"]))


def blank(pair: BevelGearPair, gear: int) -> BevelBlank:
    """The blank of gear 1 or 2 (tapered depth, sizes at the heel)."""

    if gear not in GEARS:
        raise ValueError(f"gear must be 1 or 2 (got {gear!r}).")
    pair.validate()
    x = pair.profile_shift(gear)
    out = BevelBlank(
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
        tip_tilt=(None if pair.tip_cone == "apex" else math.atan2(
            pair.module * (pair.dedendum_factor - pair.profile_shift(3 - gear)), outer_cone_distance(pair))),
    )
    if not out.tip_offset(out.inner_cone_distance) > 0:
        raise ValueError(f"Gear {gear}: with the tip cone parallel to the mate's root cone no addendum is left at "
                         f"the toe; reduce the face width.")
    return out


def blanks(pair: BevelGearPair) -> Tuple[BevelBlank, BevelBlank]:
    return blank(pair, 1), blank(pair, 2)


# --- Spiral bevel gears (face-milled, uniform depth) -------------------------------------------
#
# FGPG conventions (ISO 23509-1 may differ; to be checked):
#
# * The mean spiral angle ``beta_m`` and the cutter radius ``r_c`` set the tooth line: on the
#   pitch plane of the generating crown gear it is the circle of radius ``r_c`` about the cutter
#   centre, through the mean point at ``beta_m`` to the radial direction.
# * Uniform depth: the cutter's axis is parallel to the crown gear's axis, so addendum and
#   dedendum are the same along the face; the face and root cones are parallel to the pitch
#   cone (their apexes lie off the pitch apex).  ISO 23509-1 also has tapered and duplex depth.
# * Depths and thickness at the mean normal module ``m_mn = m_et (R_m / R_e) cos(beta_m)``:
#   ``h_a = m_mn (h_a* + x)``, ``h_f = m_mn (h_f* - x)``; the crown gear's tooth (the cutter's
#   point width) is ``W = m_mn (pi/2 - 2 x tan(alpha_n) - x_s)`` for gear 1; gear 2 is cut by
#   the tooth space of gear 1's crown gear, narrowed on each side by
#   ``(s_1 + s_2 - pi m_mn) / 2`` with ``s = m_mn (pi/2 + 2 x tan(alpha_n) + x_s)``.
# * The edge radius of the cutter's blades is ``rho_a0* m_mn`` (constant, as on a real cutter).

HANDS = ("right", "left")
DEPTHS = ("uniform", "tapered")
CUTTINGS = ("face_milling", "face_hobbing")


@dataclass(frozen=True)
class SpiralBevelPair:
    """Inputs of a face-milled or face-hobbed spiral bevel gear pair (uniform or tapered depth).

    Attributes as :class:`BevelGearPair`, and:
        spiral_angle_deg: Mean spiral angle ``beta_m``.
        hand: Hand of spiral of gear 1, ``'right'`` or ``'left'`` (gear 2 has the other).
        cutter_radius: Cutter radius ``r_c`` (mm) at the middle of the crown gear's tooth;
            ``None`` takes the mean cone distance ``R_m`` (FGPG's default).
        edge_radius_factor: Edge radius of the cutter's blades / ``m_mn``.
        lengthwise_crowning1, lengthwise_crowning2: Lengthwise crowning (mm) of each
            gear's flanks for contact localisation: nominal relief, normal to the flank,
            at both ends of the tooth (a tooth-line length ``b / (2 cos beta_m)`` from the
            mean point).  Made as on a cutting machine: each blade circle is replaced by
            one with another radius, tangent to it at the mean point (cutter radius
            mismatch); 0 (the default) keeps the exact conjugate tooth.
        profile_crowning1, profile_crowning2: Profile crowning (mm): relief, normal to the
            flank, at the gear's tip on the sphere of the mean cone distance (more toward
            the root, where the arc keeps bending).  Made with blades whose profile is a
            circular arc tangent to the straight blade at the pitch plane; 0 (the default)
            keeps the straight blades.
        bias1, bias2: Flank twist (bias, mm): relief, normal to the flank, at the heel end
            of the tooth at the tip on the mean-sphere scale, the same at the toe end
            toward the root, and as much added at the other two corners; the pressure angle
            changes linearly along the tooth.  Made by twisting the crown tooth's flanks
            (their offset from the blade cone grows with the distance along the tooth and
            from the pitch plane); 0 (the default) keeps the blade cones.
        depth: ``'uniform'`` (the default: face and root cones parallel to the pitch cone,
            ``h_a`` and ``h_f`` along the whole face) or ``'tapered'`` (face and root cones
            through the apex, at the angles of ``h_a`` and ``h_f`` at the mean cone distance:
            the depth grows in proportion to the cone distance; FGPG's convention, ISO
            23509-1 not checked).  The flanks are the same for both, so a tapered pair is as
            exactly conjugate as a uniform-depth one.
        blade_angle_relief1, blade_angle_relief2: Blade angle change (mm): relief, normal to
            the flank, at the gear's tip on the sphere of the mean cone distance (positive),
            or at its root (negative), with about as much added on the other side of the pitch
            cone: the profile slope of the flank changes, and the contact moves toward the
            root (positive) or the tip.  Made by turning both blades of the gear's crown tooth
            about their points on the pitch plane (a change of blade angle, as with a blade
            angle mismatch between the members' cutters); 0 (the default) keeps the blades.
        tip_cone: Tip cone of tapered teeth, as :class:`BevelGearPair` (``'parallel'``: ``h_a``
            at the mean cone distance, the tip cone parallel to the mate's root cone).  With
            uniform depth all cones of a pair are parallel anyway.
        cutting: ``'face_milling'`` (the default: single indexing, the tooth line on the
            crown gear's pitch plane is a circle of radius ``r_c``) or ``'face_hobbing'``
            (continuous indexing: cutter and crown gear turn together, one crown pitch per
            blade group, and the tooth line is an extended epicycloid through the mean point
            at ``beta_m``, ``r_c`` from the cutter centre; inner and outer blades equally
            spaced, as in Stadtfeld's worked example).  See :meth:`cutter_centre` and
            :mod:`.spiral_bevel`.
        blade_groups: Number of blade groups (starts) ``z_0`` of the face-hobbing cutter
            (FGPG's default 5; not used for face milling).
    """

    teeth1: int
    teeth2: int
    module: float
    face_width: float
    spiral_angle_deg: float = option(
        35.0, key='bevel_spiral_angle', section='bevel', label="Spiral Angle, beta_m",
        unit="[deg] (blank = straight bevel)", flag='--spiral-angle', group='bevel',
        help="mean spiral angle beta_m [deg]; makes a face-milled spiral bevel pair instead of a straight one.")
    hand: str = option(
        'right', key='bevel_spiral_hand', flag='--spiral-hand', group='spiral', section='bevel',
        label="Spiral Hand (gear 1)", choices=HANDS, name="spiral hand",
        help="hand of spiral of gear 1 (default right).")
    cutter_radius: Optional[float] = option(
        None, key='bevel_cutter_radius', section='bevel', label="Cutter Radius, r_c", unit="[mm] (blank = R_m)",
        flag='--cutter-radius', group='spiral', help="cutter radius r_c [mm] (default R_m).")
    shaft_angle_deg: float = 90.0
    pressure_angle_deg: float = 20.0
    addendum_factor: float = 1.0
    dedendum_factor: float = 1.25
    edge_radius_factor: float = 0.2
    profile_shift1: float = 0.0
    profile_shift2: Optional[float] = None
    thickness_modification1: float = 0.0
    thickness_modification2: Optional[float] = None
    lengthwise_crowning1: float = option(
        0.0, key='bevel_lengthwise_crowning1', section='bevel_localisation', label="Lengthwise Crowning, gear 1",
        unit="[mm] at toe and heel (0 = none)", flag='--lengthwise-crowning', dest='lengthwise_crowning1',
        group='spiral',
        help="lengthwise crowning of gear 1 [mm], nominal relief at toe and heel by a cutter radius mismatch "
             "(default 0: exact conjugate teeth).")
    lengthwise_crowning2: float = option(
        0.0, key='bevel_lengthwise_crowning2', section='bevel_localisation', label="Lengthwise Crowning, gear 2",
        unit="[mm] at toe and heel (0 = none)", flag='--lengthwise-crowning-2', dest='lengthwise_crowning2',
        group='spiral',
        help="lengthwise crowning of gear 2 [mm], nominal relief at toe and heel by a cutter radius mismatch "
             "(default 0: exact conjugate teeth).")
    profile_crowning1: float = option(
        0.0, key='bevel_profile_crowning1', section='bevel_localisation', label="Profile Crowning, gear 1",
        unit="[mm] at the tip (0 = none)", flag='--bevel-profile-crowning', dest='bevel_profile_crowning1',
        group='spiral',
        help="profile crowning of gear 1 [mm], relief at its tip on the mean sphere by circular-arc blades "
             "(default 0).")
    profile_crowning2: float = option(
        0.0, key='bevel_profile_crowning2', section='bevel_localisation', label="Profile Crowning, gear 2",
        unit="[mm] at the tip (0 = none)", flag='--bevel-profile-crowning-2', dest='bevel_profile_crowning2',
        group='spiral',
        help="profile crowning of gear 2 [mm], relief at its tip on the mean sphere by circular-arc blades "
             "(default 0).")
    bias1: float = option(
        0.0, key='bevel_bias1', section='bevel_localisation', label="Bias (flank twist), gear 1",
        unit="[mm] (0 = none)", flag='--bevel-bias', dest='bevel_bias1', group='spiral',
        help="bias (flank twist) of gear 1 [mm], relief at heel tip and toe root, added at heel root and toe "
             "tip (default 0).")
    bias2: float = option(
        0.0, key='bevel_bias2', section='bevel_localisation', label="Bias (flank twist), gear 2",
        unit="[mm] (0 = none)", flag='--bevel-bias-2', dest='bevel_bias2', group='spiral',
        help="bias (flank twist) of gear 2 [mm], relief at heel tip and toe root, added at heel root and toe "
             "tip (default 0).")
    depth: str = option(
        'uniform', key='bevel_depth', flag='--bevel-depth', group='spiral', section='bevel',
        label="Tooth Depth (spiral)", unit="(tapered: cones through the apex)", choices=DEPTHS, name="tooth depth",
        help="tooth depth of the spiral bevel pair, uniform (default: face and root cones parallel to the "
             "pitch cone) or tapered (through the apex; the same flanks).")
    blade_angle_relief1: float = option(
        0.0, key='bevel_blade_angle_relief1', section='bevel_localisation', label="Blade Angle Change, gear 1",
        unit="[mm] at the tip (- root; 0 = none)", flag='--blade-angle-relief', dest='blade_angle_relief1',
        group='spiral',
        help="blade angle change of gear 1 [mm], relief at its tip on the mean sphere (negative: at its "
             "root), about as much added on the other side of the pitch cone (default 0).")
    blade_angle_relief2: float = option(
        0.0, key='bevel_blade_angle_relief2', section='bevel_localisation', label="Blade Angle Change, gear 2",
        unit="[mm] at the tip (- root; 0 = none)", flag='--blade-angle-relief-2', dest='blade_angle_relief2',
        group='spiral',
        help="blade angle change of gear 2 [mm], relief at its tip on the mean sphere (negative: at its "
             "root), about as much added on the other side of the pitch cone (default 0).")
    cutting: str = option(
        'face_milling', key='bevel_cutting', flag='--bevel-cutting', group='spiral', section='bevel',
        label="Cutting (spiral)", unit="(hobbing: continuous indexing)", choices=CUTTINGS, dashed=True, name="cutting",
        help="face milling (default: single indexing, circular tooth line) or face hobbing (continuous "
             "indexing, extended-epicycloid tooth line).")
    blade_groups: int = option(
        5, key='bevel_blade_groups', section='bevel', label="Blade Groups, z0", unit="(face hobbing; blank = 5)",
        flag='--blade-groups', group='spiral', whole=True,
        help="with --bevel-cutting face-hobbing: number of blade groups z_0 of the cutter (default 5).")
    tip_cone: str = "apex"

    def as_straight(self) -> BevelGearPair:
        """The same pitch cones, sizes and depths as inputs of :class:`BevelGearPair`."""

        return BevelGearPair(
            teeth1=self.teeth1, teeth2=self.teeth2, module=self.module, face_width=self.face_width,
            shaft_angle_deg=self.shaft_angle_deg, pressure_angle_deg=self.pressure_angle_deg,
            addendum_factor=self.addendum_factor, dedendum_factor=self.dedendum_factor,
            edge_radius_factor=self.edge_radius_factor, profile_shift1=self.profile_shift1,
            profile_shift2=self.profile_shift2, thickness_modification1=self.thickness_modification1,
            thickness_modification2=self.thickness_modification2)

    @property
    def spiral_angle(self) -> float:
        return math.radians(self.spiral_angle_deg)

    @property
    def outer_cone_distance(self) -> float:
        return outer_cone_distance(self.as_straight())

    @property
    def mean_cone_distance(self) -> float:
        return self.outer_cone_distance - 0.5 * self.face_width

    @property
    def mean_normal_module(self) -> float:
        return self.module * self.mean_cone_distance / self.outer_cone_distance * math.cos(self.spiral_angle)

    @property
    def cutter(self) -> float:
        return self.mean_cone_distance if self.cutter_radius is None else self.cutter_radius

    @property
    def crown_teeth(self) -> float:
        """Number of teeth ``z_p = z_1 / sin(delta_1)`` of the generating crown gear (not a whole number)."""

        return self.teeth1 / math.sin(pitch_angles(self.as_straight())[0])

    @property
    def hob_ratio(self) -> float:
        """``k = z_0 / z_p``: turn of the crown gear per turn of the cutter in continuous
        indexing (face hobbing); 0 for face milling."""

        return self.blade_groups / self.crown_teeth if self.cutting == "face_hobbing" else 0.0

    def cutter_centre(self) -> Tuple[float, float]:
        """Cutter centre ``(x, y)`` on the crown gear's pitch plane at the mean point's cut
        (the generating frame of :mod:`.spiral_bevel`: mean point ``M = (R_m, 0)``).

        Face hobbing (FGPG's construction from the kinematics, ISO 23509-1 not checked):
        relative to the crown gear the cutter centre turns about the apex by ``k tau`` while
        the cutter turns by ``(1 + k) tau``, so a circle of radius ``k E / (1 + k)`` on the
        cutter rolls on one of radius ``E / (1 + k)`` about the apex (``E`` the distance from
        the apex to the cutter centre) and every blade point traces an extended epicycloid.
        Its normal at the mean point passes through the rolling point ``I = C / (1 + k)``;
        with the normal ``n`` set by ``beta_m`` and ``|C - M| = r_c``:
        ``C = (1 + k) (M - lambda n)``, ``lambda = (k R_m sin(beta_m) + sqrt(r_c^2 -
        (k R_m cos(beta_m))^2)) / (1 + k)``.  For ``k = 0`` (face milling) this is the centre
        ``M - r_c n`` of the blade circle."""

        k, beta, r_c, r_m = self.hob_ratio, self.spiral_angle, self.cutter, self.mean_cone_distance
        hand = -1.0 if self.hand == "right" else 1.0
        n = (math.sin(beta), -hand * math.cos(beta))
        reach = r_c ** 2 - (k * r_m * math.cos(beta)) ** 2
        if not reach > 0:
            raise ValueError(f"Face hobbing: the cutter radius must be larger than k R_m cos(beta_m) = "
                             f"{k * r_m * math.cos(beta):.4f} mm (got {r_c:g} mm).")
        lam = (k * r_m * math.sin(beta) + math.sqrt(reach)) / (1 + k)
        return (1 + k) * (r_m - lam * n[0]), (1 + k) * (-lam * n[1])

    def tooth_line_curvature_radius(self) -> float:
        """Radius of curvature of the middle of the crown gear's tooth line at the mean point:
        ``r_c`` for face milling; for face hobbing that of the extended epicycloid traced by
        the cutter point ``r_c`` from the centre."""

        k = self.hob_ratio
        cx, cy = self.cutter_centre()
        yx, yy = self.mean_cone_distance - cx, -cy
        d1 = (-k * cy - (1 + k) * yy, k * cx + (1 + k) * yx)
        d2 = (-k ** 2 * cx - (1 + k) ** 2 * yx, -k ** 2 * cy - (1 + k) ** 2 * yy)
        return math.hypot(*d1) ** 3 / (d1[0] * d2[1] - d1[1] * d2[0])

    def validate(self) -> None:
        self.as_straight().validate()
        if not 0 <= self.spiral_angle_deg < 60:
            raise ValueError(f"Spiral angle must lie between 0 and 60 deg (got {self.spiral_angle_deg:g}).")
        if self.hand not in HANDS:
            raise ValueError(f"Hand must be 'right' or 'left' (got {self.hand!r}).")
        if self.depth not in DEPTHS:
            raise ValueError(f"Depth must be 'uniform' or 'tapered' (got {self.depth!r}).")
        if self.tip_cone not in TIP_CONES:
            raise ValueError(f"Tip cone must be 'apex' or 'parallel' (got {self.tip_cone!r}).")
        if self.tip_cone == "parallel":
            if self.depth != "tapered":
                raise ValueError("The tip cone option is for tapered depth: with uniform depth the tip cone is "
                                 "always parallel to the mate's root cone.")
            for gear in GEARS:
                if not self.depths(gear)[0] - 0.5 * self.face_width * math.tan(self.tip_tilt(gear)) > 0:
                    raise ValueError(f"Gear {gear}: with the tip cone parallel to the mate's root cone no addendum "
                                     f"is left at the toe; reduce the face width.")
        if self.cutting not in CUTTINGS:
            raise ValueError(f"Cutting must be 'face_milling' or 'face_hobbing' (got {self.cutting!r}).")
        if self.cutting == "face_hobbing":
            if not (isinstance(self.blade_groups, int) and 1 <= self.blade_groups <= 50):
                raise ValueError(f"Blade groups must be a whole number from 1 to 50 (got {self.blade_groups!r}).")
            self.cutter_centre()
        if not self.cutter > 0.5 * self.face_width:
            raise ValueError(f"Cutter radius must be larger than half the face width (got {self.cutter:g} mm).")
        for gear in GEARS:
            amount = self.lengthwise_crowning(gear)
            if not 0 <= amount < 0.05 * self.face_width:
                raise ValueError(f"Gear {gear}: the lengthwise crowning must lie between 0 and 5 % of the "
                                 f"face width (got {amount:g} mm).")

        for gear in GEARS:
            amount = self.profile_crowning(gear)
            if not 0 <= amount < 0.05 * self.depths(gear)[0]:
                raise ValueError(f"Gear {gear}: the profile crowning must lie between 0 and 5 % of the "
                                 f"addendum (got {amount:g} mm).")
            if not abs(self.bias(gear)) < 0.05 * self.depths(gear)[0]:
                raise ValueError(f"Gear {gear}: the bias must be smaller than 5 % of the addendum "
                                 f"(got {self.bias(gear):g} mm).")
            if not abs(self.blade_angle_relief(gear)) < 0.05 * self.depths(gear)[0]:
                raise ValueError(f"Gear {gear}: the blade angle relief must be smaller than 5 % of the "
                                 f"addendum (got {self.blade_angle_relief(gear):g} mm).")

    def lengthwise_crowning(self, gear: int) -> float:
        return self.lengthwise_crowning1 if gear == 1 else self.lengthwise_crowning2

    def profile_crowning(self, gear: int) -> float:
        return self.profile_crowning1 if gear == 1 else self.profile_crowning2

    def bias(self, gear: int) -> float:
        return self.bias1 if gear == 1 else self.bias2

    def blade_angle_relief(self, gear: int) -> float:
        return self.blade_angle_relief1 if gear == 1 else self.blade_angle_relief2

    def tooth_thickness(self, gear: int) -> float:
        """``s_mn = m_mn (pi/2 + 2 x tan(alpha_n) + x_s)`` (FGPG's definition, see above)."""

        pair = self.as_straight()
        return self.mean_normal_module * (math.pi / 2 + 2 * pair.profile_shift(gear) * math.tan(pair.pressure_angle)
                                          + pair.thickness_modification(gear))

    def depths(self, gear: int) -> Tuple[float, float]:
        """Addendum and dedendum ``(h_a, h_f)`` at the mean cone distance (uniform depth: along
        the whole face; tapered depth: in proportion to the cone distance)."""

        x = self.as_straight().profile_shift(gear)
        m = self.mean_normal_module
        return m * (self.addendum_factor + x), m * (self.dedendum_factor - x)

    def tip_tilt(self, gear: int) -> Optional[float]:
        """Angle between tip cone and pitch cone of tapered teeth whose tip cone is parallel to
        the mate's root cone (the mate's ``theta_f``); ``None`` for a tip cone through the
        apex or uniform depth."""

        if self.tip_cone != "parallel" or self.depth != "tapered":
            return None
        return math.atan2(self.depths(3 - gear)[1], self.mean_cone_distance)

    def report(self) -> str:
        pair = self.as_straight()
        deg = math.degrees
        method = "face-hobbed" if self.cutting == "face_hobbing" else "face-milled"
        lines = [f"Spiral bevel pair ({method}, {self.depth} depth): beta_m = {self.spiral_angle_deg:g} deg, "
                 f"gear 1 {self.hand} hand, cutter radius r_c = {self.cutter:.4f} mm, "
                 f"m_mn = {self.mean_normal_module:.4f} mm"]
        for gear, delta in zip(GEARS, pitch_angles(pair), strict=True):
            h_a, h_f = self.depths(gear)
            lines.append(f"Gear {gear}: z = {pair.teeth(gear)}, delta = {deg(delta):.4f} deg, "
                         f"d_e = {self.module * pair.teeth(gear):.4f} mm, h_a = {h_a:.4f} mm, h_f = {h_f:.4f} mm, "
                         f"s_mn = {self.tooth_thickness(gear):.4f} mm")
        lines.append(f"  R_e = {self.outer_cone_distance:.4f} mm, R_m = {self.mean_cone_distance:.4f} mm, "
                     f"b = {self.face_width:.4f} mm")
        if self.cutting == "face_hobbing":
            k = self.hob_ratio
            e = math.hypot(*self.cutter_centre())
            lines.append(f"  Face hobbing (continuous indexing, extended-epicycloid tooth line): z_0 = {self.blade_groups} "
                         f"blade groups, crown gear z_p = {self.crown_teeth:.4f}, k = z_0/z_p = {k:.6f}, "
                         f"cutter centre at E = {e:.4f} mm from the apex, rolling circles {e / (1 + k):.4f} mm "
                         f"(crown gear) and {k * e / (1 + k):.4f} mm (cutter), tooth line radius of curvature "
                         f"at the mean point {self.tooth_line_curvature_radius():.4f} mm")
        if self.depth == "tapered":
            r_m = self.mean_cone_distance
            def theta_a(g):
                tilt = self.tip_tilt(g)
                return math.atan2(self.depths(g)[0], r_m) if tilt is None else tilt

            angles = ", ".join(
                f"gear {g} theta_a = {deg(theta_a(g)):.4f} deg, "
                f"theta_f = {deg(math.atan2(self.depths(g)[1], r_m)):.4f} deg" for g in GEARS)
            cones = ("face and root cones through the apex" if self.tip_cone == "apex" else
                     "root cones through the apex, tip cones parallel to the mate's root cone (Gleason)")
            lines.append(f"  Tapered depth ({cones}; h_a, h_f at the mean point): " + angles)
            if self.tip_cone == "parallel":
                lines.append("  Clearance along the whole face: " + ", ".join(
                    f"gear {g} tip {r_m * math.sin(theta_a(g)) - self.depths(g)[0] * math.cos(theta_a(g)):.4f} mm"
                    for g in GEARS))
        crowned = [g for g in GEARS if self.lengthwise_crowning(g)]
        if crowned:
            lines.append("  Lengthwise crowning (nominal, at toe and heel): " + ", ".join(
                f"gear {g} {self.lengthwise_crowning(g) * 1000:.1f} um" for g in crowned))
        crowned = [g for g in GEARS if self.profile_crowning(g)]
        if crowned:
            lines.append("  Profile crowning (at the tip on the mean sphere): " + ", ".join(
                f"gear {g} {self.profile_crowning(g) * 1000:.1f} um" for g in crowned))
        turned = [g for g in GEARS if self.blade_angle_relief(g)]
        if turned:
            lines.append("  Blade angle change (relief at the tip on the mean sphere, + tip / - root): " + ", ".join(
                f"gear {g} {self.blade_angle_relief(g) * 1000:.1f} um" for g in turned))
        twisted = [g for g in GEARS if self.bias(g)]
        if twisted:
            lines.append("  Bias (relief at heel tip and toe root, nominal): " + ", ".join(
                f"gear {g} {self.bias(g) * 1000:.1f} um" for g in twisted))
        return "\n".join(lines)


# The backlash factor is no field of a pair: backlash_thickness makes thickness modifications of it.
BACKLASH = Option('', 0.0, key='bevel_backlash', section='bevel', label="Backlash Factor, b (bevel)",
                  unit="x m (blank or 0 = none)")
# The inputs that only a bevel gear pair has; the others are those of a cylindrical pair with ``bevel=True``.
BEVEL_OPTIONS = (*options_of(BevelGearPair), *options_of(SpiralBevelPair))


def tip_clearances(pair: Union[BevelGearPair, SpiralBevelPair]) -> Tuple[float, float]:
    """Clearance (mm) of each gear's tip to the mate's root cone, square to the pitch cone at the
    heel (straight teeth) or the mean point (spiral teeth): ``h_f`` of the mate less ``h_a``.
    Where the two cones are parallel (``tip_cone = 'parallel'``) it is their distance, the same
    along the whole face.  Its sign is the same at every cone distance."""

    if isinstance(pair, SpiralBevelPair):
        depths = [pair.depths(gear) for gear in GEARS]
        tilts = [pair.tip_tilt(gear) for gear in GEARS]
    else:
        gears = blanks(pair)
        depths = [(b.addendum, b.dedendum) for b in gears]
        tilts = [b.tip_tilt for b in gears]
    values = [(depths[1 - i][1] - depths[i][0]) * math.cos(tilts[i] or 0.0) for i in (0, 1)]
    return values[0], values[1]


def backlash_thickness(factor: float, pressure_angle_deg: Optional[float] = None) -> Dict[str, float]:
    """The thickness modifications ``x_s`` of both gears for the backlash factor ``b``.

    The definition of the cylindrical gears: each flank moves in by ``b m / 2`` along its
    normal, so each tooth is ``b m / cos(alpha)`` thinner on the pitch cone, with the
    module ``m`` at the heel or, for spiral teeth, the mean normal module (FGPG's choice)."""

    if not factor >= 0:
        raise ValueError(f"The backlash factor b must not be negative (got {factor:g}).")
    alpha = BevelGearPair.pressure_angle_deg if pressure_angle_deg is None else pressure_angle_deg
    x_s = -factor / math.cos(math.radians(alpha)) + 0.0
    return {'thickness_modification1': x_s, 'thickness_modification2': x_s}


def backlash_line(pair: Union[BevelGearPair, SpiralBevelPair]) -> str:
    """The pair's backlash on the pitch cone, for the report."""

    spiral = isinstance(pair, SpiralBevelPair)
    module = pair.mean_normal_module if spiral else pair.module
    backlash = -thickness_excess(pair)
    if backlash <= 1e-9 * module:
        return ("Backlash: none; both flanks touch when the pair meshes as drawn (a backlash factor b "
                "makes the teeth thinner)")
    where = "at the mean point, in the normal section" if spiral else "at the heel, along the pitch circle"
    return (f"Backlash: {backlash:.4f} mm on the pitch cone {where}; normal to the flanks "
            f"{backlash * math.cos(math.radians(pair.pressure_angle_deg)):.4f} mm")


def thickness_excess(pair: Union[BevelGearPair, SpiralBevelPair]) -> float:
    """How much the tooth thicknesses of both gears on the pitch cone add up to more than the
    pitch (mm; at the heel, or normal at the mean point for spiral teeth); negative: backlash.

    The apexes fix a bevel pair, so unlike a cylindrical pair it has no centre distance that
    takes up profile shifts: with a positive excess the flanks cut into each other."""

    if isinstance(pair, SpiralBevelPair):
        return pair.tooth_thickness(1) + pair.tooth_thickness(2) - math.pi * pair.mean_normal_module
    return sum(b.outer_tooth_thickness for b in blanks(pair)) - math.pi * pair.module
