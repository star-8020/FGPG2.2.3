"""Data models for the Fine Gear Profile Generator core layer."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

_unchecked: ContextVar[bool] = ContextVar("unchecked", default=False)


@contextmanager
def unchecked_parameters() -> Iterator[None]:
    """Inside this block :class:`GearPairParameters` are not checked, so that values of several
    sources can be put together one after the other (a file's values may fit only with those of
    the command line, issue #128).  ``dataclasses.replace(params)`` after it checks the result."""

    token = _unchecked.set(True)
    try:
        yield
    finally:
        _unchecked.reset(token)


@dataclass
class Arc:
    """Represents a circular arc segment."""

    center: Tuple[float, float]
    radius: float
    start_angle: float
    end_angle: float


@dataclass
class Spline:
    """Represents a spline curve defined by its vertices.

    ``start_tangent`` / ``end_tangent``: unit tangents at the first and last
    vertex in the order of the vertices, written in the DXF when given (a
    shape tolerance gives them, see :mod:`.segmentation`); else a CAD program
    estimates them from the points.
    """

    vertices: List[Tuple[float, float]]
    start_tangent: Optional[Tuple[float, float]] = None
    end_tangent: Optional[Tuple[float, float]] = None


@dataclass
class ProfileSegment:
    """One curve of the tooth outline as a chain, in the order and direction of travel.

    Built by :mod:`.outline` for 3D work: the outline is the same as
    :attr:`StructuredToothProfile.elements`, but the root fillet and the flank are
    separate curves, every curve runs head to tail and has its end tangents.

    Attributes:
        role: What the curve is on the gear (ISO 21771-1 terms): ``bottom_land``,
            ``root_fillet``, ``flank``, ``tip_chamfer``, ``tip_round``,
            ``top_land`` (``rim`` for the outer circle of a ring).  For an internal
            gear the role is the ring's, not the drawn complement's.
        side: ``'left'`` or ``'right'`` flank side (ISO 21771-1, 4.2.8.2, seen
            from the datum face on +z), ``None`` for a land that spans both.
        curve: The geometry; a spline's vertices are in the direction of travel.
        start_tangent, end_tangent: Unit tangents in the direction of travel.
        reverse: Arc only: travel from ``end_angle`` to ``start_angle`` (clockwise).
        smooth: The curve is tangent-continuous (G1) with the previous one.
        parameters: Spline only: the parameter of each vertex, for a curve that shares
            its knots with the same curve of other sections
            (:func:`.outline.with_common_parameters`); ``None``: chord length.
    """

    role: str
    side: Optional[str]
    curve: Union[Arc, Spline]
    start_tangent: Tuple[float, float]
    end_tangent: Tuple[float, float]
    reverse: bool = False
    smooth: bool = False
    parameters: Optional[Tuple[float, ...]] = None

    def points(self, arc_points: int = 24) -> np.ndarray:
        """The curve as an ``(n, 2)`` array in the direction of travel."""

        if isinstance(self.curve, Spline):
            return np.asarray(self.curve.vertices, dtype=float)
        arc = self.curve
        t = np.linspace(arc.start_angle, arc.end_angle, max(int(arc_points), 2))
        if self.reverse:
            t = t[::-1]
        return np.column_stack([arc.center[0] + arc.radius * np.cos(t),
                                arc.center[1] + arc.radius * np.sin(t)])

    @property
    def start(self) -> np.ndarray:
        return self.points(2)[0]

    @property
    def end(self) -> np.ndarray:
        return self.points(2)[-1]


class InfoNote(str):
    """A note that only informs: a value, a result or a check that passed.

    The ``notes`` lists of a run hold both kinds in the order they came up.  A plain ``str``
    there is a warning, so a note whose kind nobody thought about is not played down."""


def warning_notes(notes: Sequence[str]) -> List[str]:
    """The warnings among ``notes``: everything that is not an :class:`InfoNote`."""

    return [note for note in notes if not isinstance(note, InfoNote)]


def labelled_notes(notes: Sequence[str]) -> List[Tuple[str, str]]:
    """``[("Warning" or "Note", text)]`` in the order of ``notes``, for the reports."""

    return [("Note" if isinstance(note, InfoNote) else "Warning", str(note)) for note in notes]


@dataclass
class StructuredToothProfile:
    """A structured representation of a single tooth profile using geometric primitives."""

    elements: List[Union[Arc, Spline]]
    notes: List[str] = field(default_factory=list)
    tip_radius: Optional[float] = None
    # Radii (start, end) of the involute flank as drawn: from the start of the
    # involute (SOI) to the tangent point of the tip round.  For an internal gear
    # these are the radii of its complement (the same circles).
    involute_radii: Optional[Tuple[float, float]] = None
    # Radius of the bottom of the tooth space as drawn (set by the
    # mating-optimised fillet, which can raise it above the nominal root circle).
    root_radius: Optional[float] = None
    # Report of the mating-optimised fillet (``None`` for the other methods).
    fillet_info: Optional["FilletReport"] = None
    # Root strength estimate (Y_F, Y_S) of the fillet as drawn, set for every
    # fillet method by :func:`gear_core.generate_gear_pair`.
    root_strength: Optional["RootStrengthReport"] = None
    # Transverse tip thickness s_aK left by a tip chamfer (ISO 21771-1, 8.2.2),
    # with a sharp chamfer corner; None without a chamfer.
    tip_chamfer_thickness: Optional[float] = None
    # (rho, d): smallest radius of curvature of the generated root fillet
    # (trochoid, ISO 21771-1, 10.4 and 11.4.5) and the diameter there; None for a
    # sharp tool tip, a protuberance hob, a mating-optimised or an internal root.
    fillet_curvature: Optional[Tuple[float, float]] = None
    # (z_0, d_a0): teeth and outside diameter (mm) of the shaper cutter that cuts the
    # root as drawn; None for a root not cut by a shaper cutter.
    shaper_cutter: Optional[Tuple[int, float]] = None
    # Access of the machining centre's end mill to the space (issue #41), or None.
    tool_access: Optional[object] = None
    # Passes of that end mill for the scallop height asked (issue #41), or None.
    tool_path: Optional[object] = None
    # Profile modification of the flank (core.profile_relief.ProfileRelief:
    # relief, slope, crowning), None without one.
    flank_modification: Optional[object] = None
    # How the generated root fillet meets a flank modified at its root form diameter
    # (core.fillet_join.FilletJoint), None without such a modification.
    fillet_joint: Optional[object] = None
    # The outline of one pitch as an oriented chain of curves with roles, sides
    # and end tangents (see core.outline); the DXF still draws ``elements``.
    segments: List["ProfileSegment"] = field(default_factory=list)
    # True for an internal gear: the outline drawn is the complement of the ring.
    internal: bool = False
    # Radius (mm) of the tip circle asked for when the flanks meet before it (a pointed tip,
    # with ``tip_radius`` where they meet; for an internal gear the root circle), else None.
    uncut_tip_radius: Optional[float] = None
    # Shape error of the drawn splines and the point counts chosen for them when
    # a shape tolerance is given (core.segmentation.ShapeAccuracy), else None.
    shape_accuracy: Optional[object] = None


@dataclass
class FilletReport:
    """Values of a mating-optimised root fillet (ISO 21771-1 terms, lengths in mm).

    ``strength`` and ``rack_strength`` hold the ISO 6336-3 method B product
    ``Y_F * Y_S`` (form factor x stress correction factor) of this fillet and
    of the rack fillet with the same tooth data, when it could be estimated.
    """

    fillet_radius: float
    full_root_radius: bool
    form_diameter: float
    sap_diameter: float
    sap_diameter_min: float
    root_diameter: float
    nominal_root_diameter: float
    allowance: float
    min_clearance: float
    strength: Optional[float] = None
    rack_strength: Optional[float] = None
    tip_clearance: Optional[float] = None  # mate tip to this root, at a_w (ISO 21771-1, 5.3.8)
    # Internal pair: the clearance is checked at a_w + allowance (deeper mesh).
    internal_pair: bool = False
    # The work gear is the ring: its root and fillet lie on the outer side.
    ring: bool = False

    @property
    def form_over_dimension(self) -> float:
        """``c_F = (d_Nf - d_Ff) / 2`` at the operating centre distance.

        For a ring the active profile ends towards the root at the larger
        diameter, so ``c_F = (d_Ff - d_Nf) / 2``.
        """
        if self.ring:
            return (self.form_diameter - self.sap_diameter) / 2
        return (self.sap_diameter - self.form_diameter) / 2

    def lines(self, module: float) -> List[str]:
        """Human readable summary lines."""
        kind = "full root radius" if self.full_root_radius else "arc tangent to root circle"
        out = [
            f"rho_f = {self.fillet_radius:.4f} mm ({self.fillet_radius / module:.3f} m, {kind})",
            f"d_Ff = {self.form_diameter:.4f} mm, d_Nf = {self.sap_diameter:.4f} mm "
            f"({self.sap_diameter_min:.4f} mm at a_w {'+' if self.internal_pair else '-'} "
            f"{self.allowance:.4g} mm), "
            f"c_F = {self.form_over_dimension:.4f} mm",
        ]
        if self.ring and self.root_diameter < self.nominal_root_diameter - 1e-9:
            out.append(f"root diameter {self.nominal_root_diameter:.4f} -> {self.root_diameter:.4f} mm "
                       f"(full root radius makes the tooth space shallower)")
        elif not self.ring and self.root_diameter > self.nominal_root_diameter + 1e-9:
            out.append(f"root diameter {self.nominal_root_diameter:.4f} -> {self.root_diameter:.4f} mm "
                       f"(full root radius raises the space bottom)")
        if self.tip_clearance is not None:
            out.append(f"tip clearance c = {self.tip_clearance:.4f} mm "
                       f"({self.tip_clearance / module:.3f} m) at this root")
        if self.strength is not None:
            text = f"Y_F*Y_S = {self.strength:.3f} (ISO 6336-3 method B estimate"
            if self.rack_strength is not None:
                change = (self.strength / self.rack_strength - 1) * 100
                text += f"; rack fillet {self.rack_strength:.3f}, {change:+.1f}%"
            out.append(text + ")")
        return out


FILLET_METHOD_LABELS = {
    "rack_trochoid": "rack fillet",
    "shaper_trochoid": "shaper-cutter fillet",
    "mating_optimized": "mating-optimised fillet",
}


@dataclass
class RootStrengthReport:
    """ISO 6336-3 method B estimate of ``Y_F`` and ``Y_S`` for the fillet as drawn.

    Given for every fillet method so that methods can be compared on the same
    tooth (lower ``Y_F * Y_S`` = lower root stress).  The load is applied at the
    outer point of single tooth contact with the mating gear.  ``rack_product``
    is ``Y_F * Y_S`` of the rack fillet with the same tooth data (``None`` when
    this fillet is the rack fillet).  When no estimate is made the factors are
    ``None`` and ``note`` says why (for example an internal gear).
    Lengths in mm.
    """

    method: str
    form_factor: Optional[float] = None
    stress_correction: Optional[float] = None
    critical_thickness: Optional[float] = None  # s_Fn
    critical_radius: Optional[float] = None  # rho_F
    bending_arm: Optional[float] = None  # h_Fe
    load_diameter: Optional[float] = None  # outer point of single tooth contact
    rack_product: Optional[float] = None
    note: Optional[str] = None

    @property
    def product(self) -> Optional[float]:
        """``Y_F * Y_S``, or ``None`` when not estimated."""
        if self.form_factor is None or self.stress_correction is None:
            return None
        return self.form_factor * self.stress_correction

    @property
    def method_label(self) -> str:
        return FILLET_METHOD_LABELS.get(self.method, self.method)

    def lines(self, module: float) -> List[str]:
        """Human readable summary lines."""
        product = self.product
        if product is None:
            return [f"Y_F*Y_S not estimated ({self.method_label}): {self.note}"]
        text = (f"Y_F*Y_S = {product:.3f} (Y_F = {self.form_factor:.3f}, "
                f"Y_S = {self.stress_correction:.3f}; {self.method_label}, "
                f"ISO 6336-3 method B estimate")
        if self.rack_product is not None:
            change = (product / self.rack_product - 1) * 100
            text += f"; rack fillet {self.rack_product:.3f}, {change:+.1f}%"
        out = [text + ")"]
        out.append(f"s_Fn = {self.critical_thickness:.4f} mm, rho_F = {self.critical_radius:.4f} mm "
                   f"({self.critical_radius / module:.3f} m), h_Fe = {self.bending_arm:.4f} mm, "
                   f"load at d = {self.load_diameter:.4f} mm")
        if self.note:
            out.append(f"Note: {self.note}")
        return out

    def to_dict(self) -> Dict[str, object]:
        """Plain values for the result record."""
        return {
            "fillet_method": self.method,
            "YF": self.form_factor,
            "YS": self.stress_correction,
            "YF_YS": self.product,
            "YF_YS_rack_fillet": self.rack_product,
            "critical_section_thickness_s_Fn_mm": self.critical_thickness,
            "critical_section_fillet_radius_rho_F_mm": self.critical_radius,
            "bending_moment_arm_h_Fe_mm": self.bending_arm,
            "load_diameter_mm": self.load_diameter,
            "note": self.note,
        }


# Smallest tooth number accepted for a gear (absolute value for an internal gear).
MIN_TEETH = 3


@dataclass
class GearSpec:
    """Specification for a single gear.

    Attributes:
        teeth: Number of teeth on the gear. The value must be non-zero so the
            pitch angle can be derived.
        profile_shift: Profile shift coefficient for the gear.
    """

    teeth: int
    profile_shift: float

    def __post_init__(self) -> None:
        """Validate that the gear specification is internally consistent."""

        if int(self.teeth) != self.teeth:
            raise ValueError(f"Number of teeth must be a whole number, got {self.teeth!r}.")
        if abs(self.teeth) < MIN_TEETH:
            raise ValueError(
                f"Number of teeth z = {self.teeth} is too small: use at least {MIN_TEETH} "
                f"(or -{MIN_TEETH} or fewer for an internal gear)."
            )


# Smallest allowed shape tolerance (mm) of SegmentationSettings.tolerance.
MIN_SHAPE_TOLERANCE = 1e-5


@dataclass
class SegmentationSettings:
    """Rendering segmentation resolution for generated tooth geometry.

    ``involute``, ``root_round`` and ``edge`` are the numbers of points of the
    flank, of the root fillet (and of a ring's generated root) and of a tip
    chamfer; the curves are written as splines through them.  ``tolerance``
    (mm), when given, is the largest shape error allowed instead: the counts
    are then chosen for each gear so that every spline stays within it of the
    exact curve (see :mod:`.segmentation`), and the counts given here are
    not used for those curves.
    """

    involute: int
    edge: int
    root_round: int
    tolerance: Optional[float] = None

    def __post_init__(self) -> None:
        """Ensure that the segmentation counts are strictly positive integers."""

        if self.tolerance is not None:
            if not (np.isfinite(self.tolerance) and self.tolerance >= MIN_SHAPE_TOLERANCE):
                raise ValueError(
                    f"The shape tolerance must be at least {MIN_SHAPE_TOLERANCE:g} mm "
                    f"(got {self.tolerance}); leave it blank to use the segment counts.")

        for name, value in (
            ("involute", self.involute),
            ("edge", self.edge),
            ("root_round", self.root_round),
        ):
            if value < 2:
                raise ValueError(
                    f"Segment count '{name}' must be at least 2 (got {value}); "
                    f"15 or more is recommended."
                )


FILLET_METHODS = ("rack_trochoid", "shaper_trochoid", "mating_optimized")

# Default centre distance allowance (x m) of the mating-optimised fillet.
DEFAULT_MATING_ALLOWANCE = 0.05
# Protuberance angle of the rack tool (deg) when only the protuberance is given.
DEFAULT_PROTUBERANCE_ANGLE = 10.0
# Chamfering pressure angle alpha_KP0 of the semi-topping tool (deg) when only the
# chamfer height is given.
DEFAULT_CHAMFER_ANGLE = 30.0
HELIX_HANDS = ("right", "left")
# Machine set-ups and directions of entry of the machining-centre mode (issue #41;
# see core.machining3d).
TOOL_MACHINES = ("3+1", "3+2", "4axis", "5axis")
TOOL_ENTRIES = ("radial", "axial")


@dataclass(frozen=True)
class RatingField:
    """One optional input of the ISO 6336 load capacity report (issue #44).

    ``attr`` is the :class:`GearPairParameters` field, ``params_key`` its key in
    parameter files, ``config_key`` its key in ``config.json`` and the run
    record, ``option`` the command-line option (without ``--``).  ``kind`` is
    ``'factor'`` (a positive factor), ``'stress'`` (a positive stress in MPa) or
    ``'micron'`` (a deviation in um, zero or more).  For a ``driven_`` field
    ``None`` means the gear 1 value.
    """

    attr: str
    params_key: str
    config_key: str
    option: str
    label: str
    unit: str
    kind: str


# Inputs of the ISO 6336 load capacity report; all ``None`` (not given) by
# default, and the report is made only when one of them is given.
RATING_FIELDS = (
    RatingField('application_factor', 'KA', 'application_factor_ka', 'ka',
                "Application Factor, K_A", "(blank = 1)", 'factor'),
    RatingField('dynamic_factor', 'KV', 'dynamic_factor_kv', 'kv',
                "Dynamic Factor, K_v", "(blank = 1)", 'factor'),
    RatingField('face_load_factor', 'KHB', 'face_load_factor_khb', 'khb',
                "Face Load Factor, K_H_beta", "(blank = from F_beta_y, or 1)", 'factor'),
    RatingField('mesh_misalignment', 'FBY', 'mesh_misalignment_fby', 'fby',
                "Mesh Misalignment, F_beta_y", "[um] (blank = none)", 'micron'),
    RatingField('transverse_load_factor', 'KHA', 'transverse_load_factor_kha', 'kha',
                "Transverse Load Factor, K_H_alpha", "(blank = from f_pb, or 1)", 'factor'),
    RatingField('base_pitch_deviation', 'FPB', 'base_pitch_deviation_fpb', 'fpb',
                "Base Pitch Deviation, f_pb", "[um] (blank = none)", 'micron'),
    RatingField('running_in_allowance', 'YA', 'running_in_allowance_ya', 'ya',
                "Running-in Allowance, y_alpha", "[um] (blank = 0)", 'micron'),
    RatingField('contact_limit', 'SHLIM', 'contact_limit_shlim', 'sigma-hlim',
                "Contact Limit, sigma_Hlim1", "[MPa] (blank = none)", 'stress'),
    RatingField('driven_contact_limit', 'SHLIM2', 'contact_limit_shlim2', 'sigma-hlim-2',
                "Contact Limit, sigma_Hlim2", "[MPa] (blank = gear 1)", 'stress'),
    RatingField('bending_limit', 'SFLIM', 'bending_limit_sflim', 'sigma-flim',
                "Bending Limit, sigma_Flim1", "[MPa] (blank = none)", 'stress'),
    RatingField('driven_bending_limit', 'SFLIM2', 'bending_limit_sflim2', 'sigma-flim-2',
                "Bending Limit, sigma_Flim2", "[MPa] (blank = gear 1)", 'stress'),
    RatingField('contact_life_factor', 'ZNT', 'life_factor_znt', 'znt',
                "Life Factor, Z_NT1", "(blank = 1)", 'factor'),
    RatingField('driven_contact_life_factor', 'ZNT2', 'life_factor_znt2', 'znt-2',
                "Life Factor, Z_NT2", "(blank = gear 1)", 'factor'),
    RatingField('bending_life_factor', 'YNT', 'life_factor_ynt', 'ynt',
                "Life Factor, Y_NT1", "(blank = 1)", 'factor'),
    RatingField('driven_bending_life_factor', 'YNT2', 'life_factor_ynt2', 'ynt-2',
                "Life Factor, Y_NT2", "(blank = gear 1)", 'factor'),
    RatingField('contact_other_factors', 'ZOTHER', 'other_factors_z', 'z-other',
                "Z_L Z_v Z_R Z_W Z_X", "(product, blank = 1)", 'factor'),
    RatingField('bending_other_factors', 'YOTHER', 'other_factors_y', 'y-other',
                "Y_delta_relT Y_R_relT Y_X", "(product, blank = 1)", 'factor'),
    RatingField('min_safety_contact', 'SHMIN', 'min_safety_shmin', 'sh-min',
                "Min. Safety, S_Hmin", "(blank = not checked)", 'factor'),
    RatingField('min_safety_bending', 'SFMIN', 'min_safety_sfmin', 'sf-min',
                "Min. Safety, S_Fmin", "(blank = not checked)", 'factor'),
)


def parse_flag(value: object) -> bool:
    """Read an on/off setting from config, GUI or parameter files.

    Accepts booleans and the strings ``on``/``off``, ``true``/``false``,
    ``yes``/``no`` and ``1``/``0`` (any case).  ``None`` and ``""`` are off.
    """

    if isinstance(value, bool):
        return value
    if value is None:
        return False
    text = str(value).strip().lower()
    if text in ("on", "true", "yes", "1"):
        return True
    if text in ("off", "false", "no", "0", ""):
        return False
    raise ValueError(f"Expected on or off, got {value!r}.")


def optional_float(value: object) -> Optional[float]:
    """A number from config, GUI or parameter files; ``None`` and blank give ``None``."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


@dataclass
class ShaperCutterParameters:
    """Pinion-type shaper cutter used by the ``shaper_trochoid`` fillet method.

    The cutter shares the module and pressure angle of the work gear.  Its
    outside diameter is derived so that it cuts the gear's root circle
    ``m * (z/2 + x - d)``; lengths are expressed as factors of the module.

    Attributes:
        teeth: Number of cutter teeth ``n0`` (>= 5).
        tip_radius_factor: Tip-round radius ``rho0 / m``.  ``None`` uses the
            gear's hob edge radius factor ``c`` so that the result is directly
            comparable with the rack method.
        protuberance_factor: Protuberance ``delta0 / m`` (0 for a plain cutter).
        profile_shift: Profile shift coefficient ``x0`` of the cutter.
        protuberance_angle_deg: Normal pressure angle ``alpha_pr0`` of the
            protuberance flank, a secondary involute (ISO 21771-1, 11.1.3,
            B.3.2), in degrees; ``None`` keeps the tip round running into the
            main flank offset by ``delta0`` (no secondary involute).
    """

    teeth: int = 50
    tip_radius_factor: Optional[float] = None
    protuberance_factor: float = 0.0
    profile_shift: float = 0.0
    protuberance_angle_deg: Optional[float] = None

    def __post_init__(self) -> None:
        if int(self.teeth) != self.teeth or self.teeth < 5:
            raise ValueError("Shaper cutter teeth must be an integer >= 5.")
        self.teeth = int(self.teeth)
        if self.tip_radius_factor is not None and self.tip_radius_factor < 0:
            raise ValueError("Shaper cutter tip radius factor must be non-negative.")
        if self.protuberance_factor < 0:
            raise ValueError("Shaper cutter protuberance factor must be non-negative.")
        if self.protuberance_angle_deg is not None and not 0 < self.protuberance_angle_deg < 90:
            raise ValueError("Shaper cutter protuberance angle must be above 0 deg "
                             "(and below the pressure angle).")


@dataclass
class SkivingCutterParameters:
    """Power skiving cutter asked for as a tool shape (see core.skiving); it does not change the gears.

    Attributes:
        teeth: Number of cutter teeth ``z_0`` (>= 5; for a ring gear fewer than the ring's).
        shaft_angle_deg: Shaft angle ``Sigma`` between the axes of cutter and gear (deg); the
            cutter's helix angle follows from it.
        rake_angle_deg: Top rake angle of the rake faces (deg).
        relief_angle_deg: Top relief angle: tip cone against the cutter's axis (deg).
        profile_shift: Profile shift coefficient ``x_0`` of the new cutter.
        width: Length of the cutter's teeth along its axis in mm (0 = 3 m_n).
    """

    teeth: int = 20
    shaft_angle_deg: float = 20.0
    rake_angle_deg: float = 0.0
    relief_angle_deg: float = 5.0
    profile_shift: float = 0.0
    width: float = 0.0

    def __post_init__(self) -> None:
        if int(self.teeth) != self.teeth or self.teeth < 5:
            raise ValueError("Skiving cutter teeth must be an integer >= 5.")
        self.teeth = int(self.teeth)
        for name, value, low, high in (("shaft angle", self.shaft_angle_deg, 1.0, 45.0),
                                       ("rake angle", self.rake_angle_deg, -20.0, 30.0),
                                       ("relief angle", self.relief_angle_deg, 0.0, 30.0)):
            if not low <= value <= high:
                raise ValueError(f"The skiving cutter's {name} must be between {low:g} and {high:g} deg "
                                 f"(got {value:g}).")
        if not -2 <= self.profile_shift <= 2:
            raise ValueError("The skiving cutter's profile shift must be between -2 and 2.")
        if not self.width >= 0:
            raise ValueError("The width of the skiving cutter must not be negative.")


FLANK_SIDES = ("left", "right")


@dataclass(frozen=True)
class TopographicModification:
    """Topographical modification of one flank (ISO 21771-1, 8.5.1): amounts on a grid.

    ``amounts[i][j]`` (mm, normal to the involute, material off; ``C_i,j``) is the
    modification at the transverse section ``i``, at ``positions[i]`` mm from
    face I, and the flank line ``j``, at the diameter ``diameters[j]`` (mm).
    Between the grid points the amount is interpolated (8.5.1, NOTE) by a cubic
    spline in both directions (linear or quadratic with fewer than 4 points);
    beyond the grid the nearest edge value holds (FGPG's choice).
    """

    positions: Tuple[float, ...]
    diameters: Tuple[float, ...]
    amounts: Tuple[Tuple[float, ...], ...]

    def __post_init__(self) -> None:
        positions = tuple(float(v) for v in self.positions)
        diameters = tuple(float(v) for v in self.diameters)
        amounts = tuple(tuple(float(v) for v in row) for row in self.amounts)
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "diameters", diameters)
        object.__setattr__(self, "amounts", amounts)
        for name, values in (("b_y", positions), ("d_y", diameters)):
            if len(values) < 2 or not all(b > a for a, b in pairwise(values)):
                raise ValueError(f"Topographical modification: give at least two increasing {name} values.")
        if len(amounts) != len(positions) or any(len(row) != len(diameters) for row in amounts):
            raise ValueError(f"Topographical modification: C needs {len(positions)} rows (one per b_y) "
                             f"of {len(diameters)} values (one per d_y).")
        if min(diameters) <= 0:
            raise ValueError("Topographical modification: the diameters d_y must be positive.")

    @property
    def is_zero(self) -> bool:
        return not any(v for row in self.amounts for v in row)

    def amount(self, y, diameter):
        """Amount (mm) at ``y`` mm from face I and the diameter ``diameter`` (mm)."""

        from scipy.interpolate import RectBivariateSpline

        y = np.clip(np.asarray(y, dtype=float), self.positions[0], self.positions[-1])
        d = np.clip(np.asarray(diameter, dtype=float), self.diameters[0], self.diameters[-1])
        y, d = np.broadcast_arrays(y, d)
        spline = RectBivariateSpline(self.positions, self.diameters, np.array(self.amounts),
                                     kx=min(3, len(self.positions) - 1),
                                     ky=min(3, len(self.diameters) - 1), s=0)
        return spline.ev(y.ravel(), d.ravel()).reshape(y.shape)

    def to_dict(self) -> Dict[str, object]:
        return {"b_y": list(self.positions), "d_y": list(self.diameters),
                "C": [list(row) for row in self.amounts]}

    @classmethod
    def from_dict(cls, values: Dict[str, object]) -> "TopographicModification":
        if not isinstance(values, dict) or set(values) != {"b_y", "d_y", "C"}:
            raise ValueError("A topographical modification needs b_y (mm from face I), d_y (mm) and "
                             "C (one row per b_y, one value per d_y).")
        return cls(positions=tuple(values["b_y"]), diameters=tuple(values["d_y"]),
                   amounts=tuple(tuple(row) for row in values["C"]))


@dataclass
class FlankLineModification:
    """Flank line (helix) modifications and twist of one flank (ISO 21771-1, 8.4, 8.5.3).

    Amounts in mm, normal to the involute; lengths along the facewidth in mm
    from the datum face I (4.3.1).  They belong to the 3D model: the 2D
    transverse section is the one at the datum face and is not changed by them.

    Attributes:
        helix_slope: Helix angle modification ``C_H_beta`` (8.4.2), linear over
            the facewidth: 0 at face I, ``C_H_beta`` at face II (positive takes
            material off towards face II, negative towards face I; FGPG's sign).
        crowning: Flank line crowning ``C_beta`` (8.4.3), parabolic from its
            centre, ``C_beta`` at the farther face.
        crowning_centre: Distance of the crowning centre from face I; ``None``
            is the middle of the facewidth.
        crowning_shape: ``'parabolic'`` (default) or ``'arc'``: the crowning is
            "arc-shaped or parabolic" (8.4.3); the arc passes through the centre
            and ``C_beta`` at the farther face.
        end_relief_I, end_relief_length_I: End relief ``C_beta_I`` over the
            length ``L_C_beta_I`` from face I (8.4.1).
        end_relief_II, end_relief_length_II: The same at face II.
        end_relief_shape: ``'linear'`` (default) or ``'parabolic'``: end reliefs
            are "linear or parabolic" (8.4.1); the parabola starts tangent to the
            flank line at ``L_C_beta`` and reaches ``C_beta_I``/``C_beta_II`` at the face.
        profile_twist: Twist of the transverse profile ``S_alpha = C_H_alpha_I -
            C_H_alpha_II`` (8.5.3): the profile slope changes linearly over the
            facewidth, by ``+S_alpha/2`` at face I and ``-S_alpha/2`` at face II
            around the profile slope of the gear (ISO leaves the sign open).
        flank_line_twist: Twist around a flank line ``S_beta = C_H_beta_Na -
            C_H_beta_Nf`` (8.5.3): the helix slope changes linearly from the root
            form to the tip form diameter, by ``-S_beta/2`` and ``+S_beta/2``.
        topography: Topographical modification (8.5.1) added to the others
            (8.6: the modifications of the flank surface combine), or ``None``.
        triangular_tip, triangular_tip_angle: Triangular end relief (8.5.2)
            ``C_Ta`` towards the end of roll (the tip): constant along the lines
            of contact, it starts at the line of contact through the roll angle
            ``xi_Ta`` (deg, at face I) and grows linearly with the roll angle of
            the lines of contact to ``C_Ta`` at the corner of the usable flank
            that the last line reaches (FGPG's choice of the linear growth and
            of where ``C_Ta`` is given).  ISO 21771-1 (Figure 44) names the
            amount at the corner ``C_Ea`` and places it by diameter, length and
            facewidth; the roll angle ``xi_Ta`` is FGPG's own input.
        triangular_root, triangular_root_angle: The same, ``C_Tf`` from
            ``xi_Tf`` towards the start of roll (the root; ``C_Ef`` in ISO).

    For a herringbone gear they belong to the helix that starts at face I, over its
    width b_B; the other helix is its mirror image.
    """

    helix_slope: float = 0.0
    crowning: float = 0.0
    crowning_centre: Optional[float] = None
    end_relief_I: float = 0.0
    end_relief_length_I: float = 0.0
    end_relief_II: float = 0.0
    end_relief_length_II: float = 0.0
    profile_twist: float = 0.0
    flank_line_twist: float = 0.0
    crowning_shape: str = "parabolic"
    end_relief_shape: str = "linear"
    topography: Optional[TopographicModification] = None
    triangular_tip: float = 0.0
    triangular_tip_angle: Optional[float] = None
    triangular_root: float = 0.0
    triangular_root_angle: Optional[float] = None

    # Shapes that ISO 21771-1 allows (8.4.3 crowning, 8.4.1 end relief); the first is the default.
    CROWNING_SHAPES = ("parabolic", "arc")
    END_RELIEF_SHAPES = ("linear", "parabolic")
    # Keys of the parameter files: symbols for the amounts, plain names for the shapes.
    SHAPE_KEYS = (("crowning_shape", "crowning_shape"), ("end_relief_shape", "end_relief_shape"))
    # Keys of the parameter files: ISO symbols, except the triangular end reliefs
    # (C_Ta, C_Tf are C_Ea, C_Ef in ISO 21771-1; xi_Ta, xi_Tf are FGPG's own).
    KEYS = (("helix_slope", "C_H_beta"), ("crowning", "C_beta"),
            ("crowning_centre", "b_C_beta"), ("end_relief_I", "C_beta_I"),
            ("end_relief_length_I", "L_C_beta_I"), ("end_relief_II", "C_beta_II"),
            ("end_relief_length_II", "L_C_beta_II"), ("profile_twist", "S_alpha"),
            ("flank_line_twist", "S_beta"), ("triangular_tip", "C_Ta"), ("triangular_tip_angle", "xi_Ta"),
            ("triangular_root", "C_Tf"), ("triangular_root_angle", "xi_Tf"))

    @property
    def is_zero(self) -> bool:
        return not any((self.helix_slope, self.crowning, self.end_relief_I, self.end_relief_II,
                        self.profile_twist, self.flank_line_twist, self.triangular_tip,
                        self.triangular_root)) and (
            self.topography is None or self.topography.is_zero)

    @property
    def varies_along_profile(self) -> bool:
        """True when the amount changes with the profile position (twists, topography)."""

        return bool(self.profile_twist or self.flank_line_twist or self.triangular_tip
                    or self.triangular_root
                    or (self.topography is not None and not self.topography.is_zero))

    def check(self, face_width: float, label: str) -> None:
        """Raise ``ValueError`` when the values do not fit a facewidth ``face_width`` (mm)."""

        for name, allowed in (("crowning_shape", self.CROWNING_SHAPES),
                              ("end_relief_shape", self.END_RELIEF_SHAPES)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{label}: flank line {name} must be one of {', '.join(allowed)} "
                                 f"(got {getattr(self, name)!r}).")

        for name, value in (("crowning C_beta", self.crowning),
                            ("end relief C_beta_I", self.end_relief_I),
                            ("end relief C_beta_II", self.end_relief_II),
                            ("end relief length L_C_beta_I", self.end_relief_length_I),
                            ("end relief length L_C_beta_II", self.end_relief_length_II),
                            ("triangular end relief C_Ta", self.triangular_tip),
                            ("triangular end relief C_Tf", self.triangular_root)):
            if not value >= 0:
                raise ValueError(f"{label}: flank line {name} must not be negative (got {value:g}).")
        for amount, angle, key in ((self.triangular_tip, self.triangular_tip_angle, "a"),
                                   (self.triangular_root, self.triangular_root_angle, "f")):
            if amount > 0 and (angle is None or not angle >= 0):
                raise ValueError(f"{label}: give the start roll angle xi_T{key} (deg, at face I) of the "
                                 f"triangular end relief C_T{key}.")
        for amount, length, face in ((self.end_relief_I, self.end_relief_length_I, "I"),
                                     (self.end_relief_II, self.end_relief_length_II, "II")):
            if amount > 0 and not length > 0:
                raise ValueError(f"{label}: give the length L_C_beta_{face} of the end relief "
                                 f"C_beta_{face}.")
        if self.is_zero:
            return
        if not face_width > 0:
            raise ValueError(f"{label}: flank line modifications need the face width.")
        if self.end_relief_length_I + self.end_relief_length_II > face_width + 1e-12:
            raise ValueError(f"{label}: the end relief lengths L_C_beta_I + L_C_beta_II "
                             f"({self.end_relief_length_I + self.end_relief_length_II:g} mm) "
                             f"exceed the face width {face_width:g} mm.")
        if self.topography is not None and (self.topography.positions[0] < -1e-12
                                            or self.topography.positions[-1] > face_width + 1e-12):
            raise ValueError(f"{label}: the topographical modification's b_y must lie on the face width "
                             f"0 to {face_width:g} mm.")
        if self.crowning_centre is not None and not 0 <= self.crowning_centre <= face_width:
            raise ValueError(f"{label}: the flank line crowning centre ({self.crowning_centre:g} mm "
                             f"from face I) must lie on the face width 0 to {face_width:g} mm.")

    def amount(self, y, face_width: float, u=0.5, diameter=None):
        """Modification (mm, normal to the involute, material off) at the distance
        ``y`` (mm) from face I and the profile position ``u`` (0 at the root form,
        1 at the tip form diameter, along the length of roll).

        A topographical modification needs the ``diameter`` (mm) of the point too.
        """

        y = np.asarray(y, dtype=float)
        u = np.asarray(u, dtype=float)
        b = float(face_width)
        if not b > 0:
            return np.zeros(np.broadcast(y, u).shape)
        topo = 0.0
        if self.topography is not None and not self.topography.is_zero:
            if diameter is None:
                raise ValueError("A topographical modification needs the diameter of the point.")
            topo = self.topography.amount(y, diameter)
        out = self.helix_slope * y / b
        if self.crowning:
            centre = 0.5 * b if self.crowning_centre is None else self.crowning_centre
            half = max(centre, b - centre)
            if self.crowning_shape == "arc":
                # The circle through (centre, 0) and (centre +- half, C_beta):
                # R - sqrt(R^2 - d^2), written without the cancellation.
                radius = (half ** 2 + self.crowning ** 2) / (2 * self.crowning)
                d2 = (y - centre) ** 2
                out = out + d2 / (radius + np.sqrt(np.maximum(radius ** 2 - d2, 0.0)))
            else:
                out = out + self.crowning * ((y - centre) / half) ** 2
        power = 2 if self.end_relief_shape == "parabolic" else 1
        if self.end_relief_I:
            length = self.end_relief_length_I
            out = out + self.end_relief_I * np.clip(1 - y / length, 0, None) ** power
        if self.end_relief_II:
            length = self.end_relief_length_II
            out = out + self.end_relief_II * np.clip(1 - (b - y) / length, 0, None) ** power
        # Twists: a profile slope changing over the facewidth (S_alpha) and a
        # helix slope changing over the profile (S_beta).
        out = out + self.profile_twist * (0.5 - y / b) * u
        out = out + self.flank_line_twist * (u - 0.5) * y / b
        return out + topo

    def triangular_amount(self, zeta, tip_end: float, root_end: float, direction: float = 1.0):
        """Triangular end relief (mm, 8.5.2) at the line of contact of roll angle ``zeta``
        (rad); ``tip_end``/``root_end`` are the roll angles of the last lines of contact
        on the usable flank towards the tip and the root.  ``direction`` is +1 when the
        roll angle grows towards the tip (external gear), -1 when it falls (ring)."""

        zeta = direction * np.asarray(zeta, dtype=float)
        tip_end, root_end = direction * tip_end, direction * root_end
        out = np.zeros(zeta.shape)
        if self.triangular_tip:
            start = direction * np.deg2rad(self.triangular_tip_angle)
            if tip_end > start:
                out = out + self.triangular_tip * np.clip((zeta - start) / (tip_end - start), 0.0, None)
        if self.triangular_root:
            start = direction * np.deg2rad(self.triangular_root_angle)
            if start > root_end:
                out = out + self.triangular_root * np.clip((start - zeta) / (start - root_end), 0.0, None)
        return out

    def to_dict(self) -> Dict[str, object]:
        """The values that are set, under their ISO keys (shapes only when not the default)."""

        out = {key: getattr(self, name) for name, key in self.KEYS
               if getattr(self, name) not in (None, 0, 0.0)}
        for name, key in self.SHAPE_KEYS:
            if getattr(self, name) != getattr(type(self), name):
                out[key] = getattr(self, name)
        if self.topography is not None:
            out["topography"] = self.topography.to_dict()
        return out

    @classmethod
    def from_dict(cls, values: Dict[str, object]) -> "FlankLineModification":
        known = dict(cls.KEYS)
        names = {key: name for name, key in cls.KEYS}
        shapes = {key: name for name, key in cls.SHAPE_KEYS}
        out = {}
        for key, value in (values or {}).items():
            if value is None or (isinstance(value, str) and not value.strip()):
                continue
            if key in shapes:
                out[shapes[key]] = str(value).strip().lower()
                continue
            if key == "topography":
                out["topography"] = (value if isinstance(value, TopographicModification)
                                     else TopographicModification.from_dict(value))
                continue
            name = names.get(key, key if key in known else None)
            if name is None:
                raise ValueError(f"Unknown flank line modification '{key}'; expected one of "
                                 f"{', '.join([k for _, k in cls.KEYS] + [k for _, k in cls.SHAPE_KEYS] + ['topography'])}.")
            out[name] = float(value)
        return cls(**out)


def parse_flank_lines(values: object) -> Dict[str, Dict[str, "FlankLineModification"]]:
    """Flank line modifications from a parameter file.

    ``values`` maps ``gear1`` / ``gear2`` to a mapping of ``left`` / ``right`` /
    ``both`` to the values of one flank (ISO keys, see
    :attr:`FlankLineModification.KEYS`); ``both`` applies to the two flanks, and a
    side given as well replaces ``both`` for that side.
    """

    out: Dict[str, Dict[str, FlankLineModification]] = {}
    if not values:
        return out
    if not isinstance(values, dict):
        raise ValueError("Flank line modifications must be a mapping of gear1/gear2 to flanks.")
    for gear, sides in values.items():
        if gear not in ("gear1", "gear2"):
            raise ValueError(f"Flank line modifications: unknown gear '{gear}' (gear1 or gear2).")
        if not isinstance(sides, dict):
            raise ValueError(f"Flank line modifications of {gear} must map left/right/both to values.")
        both = sides.get("both")
        flanks = {}
        for side in FLANK_SIDES:
            given = sides.get(side, both)
            if given:
                flanks[side] = FlankLineModification.from_dict(given)
        unknown = set(sides) - set(FLANK_SIDES) - {"both"}
        if unknown:
            raise ValueError(f"Flank line modifications of {gear}: unknown flank "
                             f"{', '.join(sorted(unknown))} (left, right or both).")
        out[gear] = flanks
    return out


@dataclass
class GearPairParameters:
    """Aggregate configuration required to generate a meshing gear pair."""

    module: float
    pressure_angle_deg: float
    backlash_factor: float
    addendum_factor: float
    dedendum_factor: float
    hob_edge_radius: float
    tooth_edge_radius: float
    driver: GearSpec
    driven: GearSpec
    segmentation: SegmentationSettings
    root_fillet_method: str = "rack_trochoid"
    shaper_cutter: Optional[ShaperCutterParameters] = None
    driven_fillet_method: Optional[str] = None  # None = same as root_fillet_method
    # Shorten the tips of a profile-shifted external pair so that the clearance
    # stays (d - a) * m (KHK / ISO 21771 "tip shortening").  Off by default, so
    # existing results are unchanged.
    tip_shortening: bool = False
    center_x: float = 0.0
    center_y: float = 0.0
    # Centre distance allowance (x m) of the "mating_optimized" fillet: the
    # fillet must clear the mating tooth with the pair this much closer.
    mating_allowance: float = DEFAULT_MATING_ALLOWANCE
    # Ball end mill radius (mm) the "mating_optimized" fillet has to fit, for hard
    # milling on a machining centre (issue #41; external spur pairs); 0 = no limit.
    mating_tool_radius: float = 0.0
    # Neck (shank) diameter (mm) of that end mill, checked for access to the
    # tooth space; 0 = twice the tool radius.
    mating_tool_neck: float = 0.0
    # Largest scallop height (mm) left between the end mill's passes; the tool
    # path is laid out for it (issue #41, stage 3); 0 = no tool path.
    mating_tool_scallop: float = 0.0
    # Machine set-up and direction of entry of the end mill (issue #41, see
    # core.machining3d): '3+1' (default), '3+2', '4axis' or '5axis'; 'radial'
    # (default) or 'axial' (from the face).
    mating_tool_machine: str = "3+1"
    mating_tool_entry: str = "radial"
    # Tool holder diameter (mm; 0 = not checked) and the neck length from the
    # ball centre to the holder (mm; 0 = not checked).
    mating_tool_holder: float = 0.0
    mating_tool_length: float = 0.0
    # Helical gears: helix angle at the reference circle (0 = spur gears) and
    # the hand of gear 1 (an external mate has the other hand).  With a helix
    # angle the module, pressure angle, profile shifts and rack factors are
    # normal-plane values, and FGPG draws the transverse section.
    helix_angle_deg: float = 0.0
    helix_hand: str = "right"
    face_width: float = 0.0  # mm, of gear 1 (and the overlap ratio); 0 = not given
    # 3D model (see core.model3d).  Face width b2 of gear 2 (None = b1); the
    # axial offset (mm) of gear 2's datum face from gear 1's, towards face II
    # (ISO 21771-1, 4.3.1; both datum faces face the same way); bore diameters
    # (0 = solid); outer (rim) diameter of an internal gear (None = default).
    driven_face_width: Optional[float] = None
    axial_offset: float = 0.0
    driver_bore_diameter: float = 0.0
    driven_bore_diameter: float = 0.0
    rim_diameter: Optional[float] = None
    # Herringbone (double helical) gears, for the 3D model (see core.model3d):
    # each gear is two helical halves of opposite hand, mirror images of each
    # other about the middle plane of its face width.  ``face_width`` is then the
    # total width B (ISO 6336-1) including the gap; each helix is b_B = (B - gap) / 2
    # wide.  gap > 0: a groove (for the hob's run-out) of that width in the
    # middle, cut ``herringbone_groove_depth`` mm below the root circle (None =
    # 0.25 m_n, FGPG's choice).  gap = 0: the halves meet in the middle; the
    # helix turns back along a smooth curve over ``herringbone_round`` mm either
    # side of the middle plane (0 = a sharp apex).  Off by default.
    herringbone: bool = False
    herringbone_gap: float = 0.0
    herringbone_round: float = 0.0
    herringbone_groove_depth: Optional[float] = None
    # Backlash at the middle of a herringbone pair without a gap: both flanks of both
    # gears are relieved by ``herringbone_relief`` mm (normal to the involute in the
    # transverse plane) at the middle plane, falling smoothly to 0 at
    # ``herringbone_relief_length`` mm either side of it (None = the rounding).  0
    # (the default): the exact shape, in contact up to the middle.
    herringbone_relief: float = 0.0
    herringbone_relief_length: Optional[float] = None
    # Flank line modifications and twist of each flank (ISO 21771-1, 8.4, 8.5.3),
    # {'gear1' | 'gear2': {'left' | 'right': FlankLineModification}}; for the 3D model.
    flank_lines: Dict[str, Dict[str, FlankLineModification]] = field(default_factory=dict)
    # Rotational speed n1 of gear 1 in rpm (ISO 21771-1, 5.7.1), for the
    # velocities of the mesh (report only); 0 = not given.
    speed_n1: float = 0.0
    # Torque T1 on gear 1 in N m, for the contact stress (Hertz) along the path
    # of contact (report only); 0 = not given.  The contact stress also needs
    # the face width.  Material of each gear: modulus of elasticity E (MPa) and
    # Poisson's ratio (steel by default; None for gear 2 = the gear 1 value).
    torque_t1: float = 0.0
    elastic_modulus: float = 206000.0
    poisson_ratio: float = 0.3
    driven_elastic_modulus: Optional[float] = None
    driven_poisson_ratio: Optional[float] = None
    # ISO 6336 load capacity (issue #44, report only; see core/load_capacity.py
    # and RATING_FIELDS): load factors, material limits, life and other factors
    # and minimum safety factors.  All ``None`` (not given) by default; the
    # report is made only when one of them is given, and needs T1 and the face
    # width.  A ``driven_`` value of ``None`` is the gear 1 value.
    application_factor: Optional[float] = None
    dynamic_factor: Optional[float] = None
    face_load_factor: Optional[float] = None
    mesh_misalignment: Optional[float] = None
    transverse_load_factor: Optional[float] = None
    base_pitch_deviation: Optional[float] = None
    running_in_allowance: Optional[float] = None
    contact_limit: Optional[float] = None
    driven_contact_limit: Optional[float] = None
    bending_limit: Optional[float] = None
    driven_bending_limit: Optional[float] = None
    contact_life_factor: Optional[float] = None
    driven_contact_life_factor: Optional[float] = None
    bending_life_factor: Optional[float] = None
    driven_bending_life_factor: Optional[float] = None
    contact_other_factors: Optional[float] = None
    bending_other_factors: Optional[float] = None
    min_safety_contact: Optional[float] = None
    min_safety_bending: Optional[float] = None
    # Given centre distance a_w (mm, magnitude; ISO 21771-1, 5.4).  When set,
    # the profile shift of gear 2 is derived from it (the sum of the shifts
    # follows from a_w), and the gear 2 shift given above is not used.  ``None``
    # (the default) keeps both shifts as given.
    center_distance: Optional[float] = None
    # Basic rack of gear 2 (ISO 21771-1, 9.2): its own addendum, dedendum, hob
    # edge radius and tooth edge radius factors.  ``None`` (the default) uses
    # the gear 1 values above; the pressure angle and module are shared.
    driven_addendum_factor: Optional[float] = None
    driven_dedendum_factor: Optional[float] = None
    driven_hob_edge_radius: Optional[float] = None
    driven_tooth_edge_radius: Optional[float] = None
    # Limit deviations of the normal tooth thickness on the reference cylinder
    # (ISO 21771-1, 9.4), mm: upper E_sns and lower E_sni of each gear.  They
    # give the ranges of the inspection dimensions; the drawn tooth still
    # follows the backlash factor.  ``None`` (the default): no ranges.
    driver_thickness_upper: Optional[float] = None
    driver_thickness_lower: Optional[float] = None
    driven_thickness_upper: Optional[float] = None
    driven_thickness_lower: Optional[float] = None
    # Protuberance hob (ISO 21771-1, 8.2.1 and 9.2.1): protuberance pr and
    # machining allowance q (mm, normal to the flank) and the protuberance angle alpha_pr (deg)
    # of the rack tool.  The tool leaves pr - q of controlled undercut in the
    # root of an external rack-cut gear.  pr = 0 (the default): plain hob.  The
    # gear 2 values are ``None`` to use the gear 1 values.
    hob_protuberance: float = 0.0
    hob_protuberance_angle_deg: float = DEFAULT_PROTUBERANCE_ANGLE
    hob_allowance: float = 0.0
    driven_hob_protuberance: Optional[float] = None
    driven_hob_protuberance_angle_deg: Optional[float] = None
    driven_hob_allowance: Optional[float] = None
    # Tip corner chamfer (ISO 21771-1, 8.2.2): height h_K (mm, radial, so the tip
    # form diameter is d_a - 2 h_K) and the normal chamfering pressure angle
    # alpha_KP0 (deg) of the semi-topping tool that generates it.  h_K = 0 (the
    # default): no chamfer.  Gear 2 ``None`` uses the gear 1 values.
    tip_chamfer_height: float = 0.0
    tip_chamfer_angle_deg: float = DEFAULT_CHAMFER_ANGLE
    driven_tip_chamfer_height: Optional[float] = None
    driven_tip_chamfer_angle_deg: Optional[float] = None
    # Tip and root relief (ISO 21771-1, 8.3.2): amounts C_alpha_a, C_alpha_f in mm,
    # normal to the involute in the transverse plane, growing linearly along the
    # line of action from the start diameters d_C_alpha_a, d_C_alpha_f (mm) to the tip and root
    # form diameters.  0 (the default): no relief.  Each gear has its own values,
    # since the diameters belong to one gear.
    tip_relief: float = 0.0
    tip_relief_diameter: float = 0.0
    root_relief: float = 0.0
    root_relief_diameter: float = 0.0
    driven_tip_relief: float = 0.0
    driven_tip_relief_diameter: float = 0.0
    driven_root_relief: float = 0.0
    driven_root_relief_diameter: float = 0.0
    # Profile slope modification C_H_alpha (ISO 21771-1, 8.3.3) and profile crowning
    # C_alpha (8.3.4), mm, normal to the involute in the transverse plane, over the
    # whole drawn flank.  Slope: positive takes material off towards the tip (0 at
    # d_Ff, C_H_alpha at d_Fa), negative towards the root.  Crowning: parabolic in
    # the length of roll from its centre d_C_alpha (0 = middle of the flank's roll
    # length), C_alpha at the farther end.  0 (the default): no modification.  Each
    # gear has its own values.
    profile_slope: float = 0.0
    profile_crowning: float = 0.0
    profile_crowning_diameter: float = 0.0
    driven_profile_slope: float = 0.0
    driven_profile_crowning: float = 0.0
    driven_profile_crowning_diameter: float = 0.0
    # Set by helical.transverse_parameters(): the values above are the
    # transverse section's (spur-equivalent) values.  Not an input.
    transverse: bool = False

    def __post_init__(self) -> None:
        """Validate scalar configuration values (not inside :func:`unchecked_parameters`)."""

        if _unchecked.get():
            return
        if self.module <= 0:
            raise ValueError("Module must be positive.")
        if not 0 < self.pressure_angle_deg < 90:
            raise ValueError("Pressure angle must be between 0 and 90 degrees.")
        for label, value in (("Addendum factor a", self.addendum_factor),
                             ("Dedendum factor d", self.dedendum_factor)):
            if not value > 0:
                raise ValueError(f"{label} must be positive (got {value:g}).")
        for label, value in (("Backlash factor b", self.backlash_factor),
                             ("Hob edge radius factor c", self.hob_edge_radius),
                             ("Tooth edge radius factor e", self.tooth_edge_radius)):
            if not value >= 0:
                raise ValueError(f"{label} must not be negative (got {value:g}).")
        for label, value in (("Gear 2 addendum factor a", self.driven_addendum_factor),
                             ("Gear 2 dedendum factor d", self.driven_dedendum_factor)):
            if value is not None and not value > 0:
                raise ValueError(f"{label} must be positive (got {value:g}); "
                                 "leave it blank to use the gear 1 value.")
        for label, value in (("Gear 2 hob edge radius factor c", self.driven_hob_edge_radius),
                             ("Gear 2 tooth edge radius factor e", self.driven_tooth_edge_radius)):
            if value is not None and not value >= 0:
                raise ValueError(f"{label} must not be negative (got {value:g}); "
                                 "leave it blank to use the gear 1 value.")
        for gear, upper, lower in (
                ("gear 1", self.driver_thickness_upper, self.driver_thickness_lower),
                ("gear 2", self.driven_thickness_upper, self.driven_thickness_lower)):
            if (upper is None) != (lower is None):
                raise ValueError(
                    f"Give both tooth thickness limit deviations of {gear} (upper E_sns and "
                    f"lower E_sni), or leave both blank.")
            if upper is not None and not lower <= upper:
                raise ValueError(
                    f"The lower tooth thickness limit deviation E_sni of {gear} ({lower:g} mm) "
                    f"must not be above the upper one E_sns ({upper:g} mm).")
        self._check_protuberance("gear 1", self.hob_protuberance, self.hob_protuberance_angle_deg,
                                 self.hob_allowance)
        if any(v is not None for v in (self.driven_hob_protuberance,
                                       self.driven_hob_protuberance_angle_deg,
                                       self.driven_hob_allowance)):
            self._check_protuberance("gear 2", *self.protuberance('driven'))
        self._check_chamfer("gear 1", *self.tip_chamfer('driver'))
        if (self.driven_tip_chamfer_height is not None
                or self.driven_tip_chamfer_angle_deg is not None):
            self._check_chamfer("gear 2", *self.tip_chamfer('driven'))
        self._check_relief("gear 1", *self.profile_relief('driver'))
        self._check_relief("gear 2", *self.profile_relief('driven'))
        for gear, (_, crowning, centre) in (("gear 1", self.profile_modification('driver')),
                                            ("gear 2", self.profile_modification('driven'))):
            if not crowning >= 0:
                raise ValueError(f"Profile crowning C_alpha of {gear} must not be negative "
                                 f"(got {crowning:g}).")
            if not centre >= 0:
                raise ValueError(f"Profile crowning centre diameter of {gear} must not be "
                                 f"negative (got {centre:g}; 0 = middle of the flank).")
        if not self.mating_allowance >= 0:
            raise ValueError(
                f"Mating fillet allowance must not be negative (got {self.mating_allowance:g})."
            )
        if not self.mating_tool_radius >= 0:
            raise ValueError(
                f"End mill radius must not be negative (got {self.mating_tool_radius:g}).")
        if not self.mating_tool_neck >= 0:
            raise ValueError(
                f"End mill neck diameter must not be negative (got {self.mating_tool_neck:g}).")
        if not self.mating_tool_scallop >= 0:
            raise ValueError(
                f"End mill scallop height must not be negative (got {self.mating_tool_scallop:g}).")
        if self.mating_tool_machine not in TOOL_MACHINES:
            raise ValueError(f"Machine set-up must be one of {', '.join(TOOL_MACHINES)} "
                             f"(got '{self.mating_tool_machine}').")
        if self.mating_tool_entry not in TOOL_ENTRIES:
            raise ValueError(f"End mill entry must be one of {', '.join(TOOL_ENTRIES)} "
                             f"(got '{self.mating_tool_entry}').")
        if not self.mating_tool_holder >= 0:
            raise ValueError(
                f"Tool holder diameter must not be negative (got {self.mating_tool_holder:g}).")
        if not self.mating_tool_length >= 0:
            raise ValueError(
                f"End mill neck length must not be negative (got {self.mating_tool_length:g}).")
        if not 0 <= self.helix_angle_deg < 45:
            raise ValueError(
                f"Helix angle must be at least 0 and less than 45 degrees (got {self.helix_angle_deg:g}); "
                "choose the hand with the helix hand."
            )
        if self.helix_hand not in HELIX_HANDS:
            raise ValueError(f"Helix hand must be one of {', '.join(HELIX_HANDS)} (got '{self.helix_hand}').")
        if not self.face_width >= 0:
            raise ValueError(f"Face width must not be negative (got {self.face_width:g}).")
        if self.driven_face_width is not None and not self.driven_face_width >= 0:
            raise ValueError(f"Face width of gear 2 must not be negative (got {self.driven_face_width:g}); "
                             "leave it blank to use the face width of gear 1.")
        for gear, bore in (("gear 1", self.driver_bore_diameter), ("gear 2", self.driven_bore_diameter)):
            if not bore >= 0:
                raise ValueError(f"Bore diameter of {gear} must not be negative (got {bore:g}; 0 = none).")
        if self.rim_diameter is not None and not self.rim_diameter > 0:
            raise ValueError(f"Rim diameter must be positive (got {self.rim_diameter:g}); "
                             "leave it blank for the default.")
        if isinstance(self.flank_lines, dict) and self.flank_lines and not all(
                isinstance(f, FlankLineModification)
                for sides in self.flank_lines.values() for f in sides.values()):
            self.flank_lines = parse_flank_lines(self.flank_lines)
        self._check_herringbone()
        for gear_type, label in (("driver", "Gear 1"), ("driven", "Gear 2")):
            for side in FLANK_SIDES:
                # A herringbone gear's flank line modifications are those of one helix.
                self.flank_line(gear_type, side).check(self.flank_line_width(gear_type),
                                                       f"{label} {side} flank")
        if not self.speed_n1 >= 0:
            raise ValueError(f"Speed n1 must not be negative (got {self.speed_n1:g}; 0 = not given).")
        if not self.torque_t1 >= 0:
            raise ValueError(f"Torque T1 must not be negative (got {self.torque_t1:g}; 0 = not given).")
        for label, modulus, ratio in (("gear 1", self.elastic_modulus, self.poisson_ratio),
                                      ("gear 2", self.driven_elastic_modulus, self.driven_poisson_ratio)):
            if modulus is not None and not modulus > 0:
                raise ValueError(f"Modulus of elasticity of {label} must be positive (got {modulus:g} MPa).")
            if ratio is not None and not 0 <= ratio < 0.5:
                raise ValueError(f"Poisson's ratio of {label} must be at least 0 and below 0.5 (got {ratio:g}).")
        for rating in RATING_FIELDS:
            value = getattr(self, rating.attr)
            if value is None:
                continue
            ok = value >= 0 if rating.kind == 'micron' else value > 0
            if not ok:
                need = "zero or more" if rating.kind == 'micron' else "positive"
                raise ValueError(f"{rating.label} must be {need} (got {value:g}); "
                                 "leave it blank when not given.")
        if self.center_distance is not None and not self.center_distance > 0:
            raise ValueError(
                f"Centre distance must be positive (got {self.center_distance:g}); "
                "leave it blank to use the profile shift of gear 2."
            )
        if self.driven_fillet_method is not None and self.driven_fillet_method not in FILLET_METHODS:
            raise ValueError(
                f"Unknown root fillet method '{self.driven_fillet_method}' for gear 2. "
                f"Expected one of {', '.join(FILLET_METHODS)}."
            )
        if self.root_fillet_method not in FILLET_METHODS:
            raise ValueError(
                f"Unknown root fillet method '{self.root_fillet_method}'. "
                f"Expected one of {', '.join(FILLET_METHODS)}."
            )

    def _check_herringbone(self) -> None:
        """Raise ``ValueError`` when the herringbone inputs do not fit together."""

        for label, value in (("Herringbone gap", self.herringbone_gap),
                             ("Herringbone rounding", self.herringbone_round)):
            if not value >= 0:
                raise ValueError(f"{label} must not be negative (got {value:g} mm).")
        if not self.herringbone_relief >= 0:
            raise ValueError(f"Herringbone middle relief must not be negative (got {self.herringbone_relief:g} mm).")
        if self.herringbone_relief_length is not None and not self.herringbone_relief_length > 0:
            raise ValueError(f"Herringbone relief length must be positive (got {self.herringbone_relief_length:g} "
                             "mm); leave it blank to use the rounding.")
        if self.herringbone_groove_depth is not None and not self.herringbone_groove_depth >= 0:
            raise ValueError(f"Herringbone groove depth must not be negative "
                             f"(got {self.herringbone_groove_depth:g} mm); leave it blank for the default.")
        if not self.herringbone:
            return
        if not self.helix_angle_deg > 0:
            raise ValueError("A herringbone gear needs a helix angle.")
        if self.herringbone_gap > 0 and self.herringbone_round > 0:
            raise ValueError("The herringbone rounding is for halves that meet in the middle (gap 0); "
                             "with a gap, leave the rounding at 0.")
        if self.herringbone_relief > 0:
            if self.herringbone_gap > 0:
                raise ValueError("The herringbone middle relief is for halves that meet in the middle (gap 0).")
            if not self.herringbone_relief_zone > 0:
                raise ValueError("The herringbone middle relief needs its length (or a rounding).")
        widths = {g: self.gear_face_width(g) for g in ("driver", "driven")}
        for gear_type, label in (("driver", "Gear 1"), ("driven", "Gear 2")):
            width = widths[gear_type]
            if not width > 0:
                continue
            half = self.herringbone_half_width(gear_type)
            if not half > 0:
                raise ValueError(f"The herringbone gap {self.herringbone_gap:g} mm leaves no teeth on "
                                 f"{label.lower()} (face width {width:g} mm).")
            if self.herringbone_relief > 0 and self.herringbone_relief_zone > half + 1e-12:
                raise ValueError(f"The herringbone relief length {self.herringbone_relief_zone:g} mm must not "
                                 f"exceed the width of one helix b_B = {half:g} mm of {label.lower()}.")
            if self.herringbone_round > half + 1e-12:
                raise ValueError(f"The herringbone rounding {self.herringbone_round:g} mm must not exceed "
                                 f"the width of one helix b_B = {half:g} mm of {label.lower()}.")
        if widths["driver"] > 0 and widths["driven"] > 0:
            # The two halves of each gear mesh only when the middle planes coincide.
            offset = 0.5 * (widths["driver"] - widths["driven"])
            if abs(self.axial_offset - offset) > 1e-9:
                raise ValueError(f"The middle planes of herringbone gears must coincide: with face widths "
                                 f"{widths['driver']:g} and {widths['driven']:g} mm the axial offset of "
                                 f"gear 2 is {offset:g} mm (got {self.axial_offset:g}).")

    @property
    def herringbone_relief_zone(self) -> float:
        """Length (mm) either side of the middle plane over which the middle relief acts."""

        if self.herringbone_relief_length is not None:
            return float(self.herringbone_relief_length)
        return float(self.herringbone_round)

    def flank_line_width(self, gear_type: str) -> float:
        """Face width (mm) over which the flank line modifications of a gear are given:
        its face width, or one helix b_B of a herringbone gear (mirrored to the other)."""

        if self.herringbone and self.gear_face_width(gear_type) > 0:
            return self.herringbone_half_width(gear_type)
        return self.gear_face_width(gear_type)

    def herringbone_half_width(self, gear_type: str) -> float:
        """Width b_B (mm) of one helix of a herringbone gear: (B - gap) / 2."""

        return 0.5 * (self.gear_face_width(gear_type) - float(self.herringbone_gap))

    def material(self, gear_type: str) -> Tuple[float, float]:
        """Modulus of elasticity (MPa) and Poisson's ratio of ``'driver'`` or ``'driven'``."""

        if gear_type == 'driven':
            return (float(self.elastic_modulus if self.driven_elastic_modulus is None
                          else self.driven_elastic_modulus),
                    float(self.poisson_ratio if self.driven_poisson_ratio is None
                          else self.driven_poisson_ratio))
        return float(self.elastic_modulus), float(self.poisson_ratio)

    def rating_input(self, attr: str, gear_type: str = 'driver') -> Optional[float]:
        """An ISO 6336 input of ``gear_type``: the ``driven_`` value of gear 2, or gear 1's."""

        if gear_type == 'driven':
            value = getattr(self, 'driven_' + attr, None)
            if value is not None:
                return float(value)
        value = getattr(self, attr)
        return None if value is None else float(value)

    def rating_requested(self) -> bool:
        """Whether any ISO 6336 load capacity input is given."""

        return any(getattr(self, f.attr) is not None for f in RATING_FIELDS)

    def gear_face_width(self, gear_type: str) -> float:
        """Face width (mm) of ``'driver'`` or ``'driven'``; 0 = not given."""

        if gear_type == 'driven' and self.driven_face_width is not None:
            return float(self.driven_face_width)
        return float(self.face_width)

    def bore_diameter(self, gear_type: str) -> float:
        """Bore diameter (mm) of ``'driver'`` or ``'driven'``; 0 = solid."""

        return float(self.driven_bore_diameter if gear_type == 'driven' else self.driver_bore_diameter)

    def flank_line(self, gear_type: str, side: str) -> FlankLineModification:
        """Flank line modifications of the ``side`` (``'left'``/``'right'``) flank of a gear."""

        gear = 'gear2' if gear_type == 'driven' else 'gear1'
        return self.flank_lines.get(gear, {}).get(side) or FlankLineModification()

    def flank_lines_dict(self) -> Dict[str, Dict[str, Dict[str, float]]]:
        """Flank line modifications as plain values (for parameter files)."""

        out = {}
        for gear, sides in self.flank_lines.items():
            flanks = {side: f.to_dict() for side, f in sides.items() if f.to_dict()}
            if flanks:
                out[gear] = flanks
        return out

    def rack_factors(self, gear_type: str) -> Tuple[float, float, float, float]:
        """Basic rack ``(a, d, c, e)`` of ``'driver'`` (gear 1) or ``'driven'`` (gear 2).

        Gear 2 uses its own values where given and the gear 1 values otherwise.
        """

        own = (self.addendum_factor, self.dedendum_factor, self.hob_edge_radius,
               self.tooth_edge_radius)
        if gear_type != 'driven':
            return own
        given = (self.driven_addendum_factor, self.driven_dedendum_factor,
                 self.driven_hob_edge_radius, self.driven_tooth_edge_radius)
        return tuple(float(o) if g is None else float(g) for o, g in zip(own, given, strict=True))

    def _check_protuberance(self, gear: str, pr: float, angle: float, q: float) -> None:
        if not pr >= 0:
            raise ValueError(f"Hob protuberance pr of {gear} must not be negative (got {pr:g}).")
        if not q >= 0:
            raise ValueError(f"Machining allowance q of {gear} must not be negative (got {q:g}).")
        if q > pr:
            raise ValueError(
                f"Machining allowance q of {gear} ({q:g}) must not exceed the hob protuberance "
                f"pr ({pr:g}): the finishing tool would cut into the root fillet.")
        if pr > 0 and not 0 < angle < self.pressure_angle_deg:
            raise ValueError(
                f"Protuberance angle of {gear} must be above 0 and below the pressure angle "
                f"{self.pressure_angle_deg:g} deg (got {angle:g} deg).")

    def _check_chamfer(self, gear: str, height: float, angle: float) -> None:
        if not height >= 0:
            raise ValueError(f"Tip chamfer height h_K of {gear} must not be negative "
                             f"(got {height:g}).")
        # Transverse parameters carry the transverse pressure angle; the chamfering
        # angle stays a normal value, so it is checked on the given parameters only.
        if height > 0 and not self.transverse and not self.pressure_angle_deg < angle < 90:
            raise ValueError(
                f"Chamfering pressure angle alpha_KP0 of {gear} must be above the pressure "
                f"angle {self.pressure_angle_deg:g} deg and below 90 deg (got {angle:g} deg).")

    @staticmethod
    def _check_relief(gear: str, tip: float, tip_diameter: float, root: float,
                      root_diameter: float) -> None:
        for name, amount, diameter, symbols in (("Tip", tip, tip_diameter, ("C_alpha_a", "d_C_alpha_a")),
                                                ("Root", root, root_diameter,
                                                 ("C_alpha_f", "d_C_alpha_f"))):
            if not amount >= 0:
                raise ValueError(f"{name} relief {symbols[0]} of {gear} must not be negative "
                                 f"(got {amount:g}).")
            if amount > 0 and not diameter > 0:
                raise ValueError(f"{name} relief of {gear}: give the start diameter {symbols[1]} "
                                 f"in mm (got {diameter:g}).")

    def profile_relief(self, gear_type: str) -> Tuple[float, float, float, float]:
        """Relief ``(C_alpha_a, d_C_alpha_a, C_alpha_f, d_C_alpha_f)`` in mm of ``'driver'`` or ``'driven'``."""

        if gear_type == 'driven':
            values = (self.driven_tip_relief, self.driven_tip_relief_diameter,
                      self.driven_root_relief, self.driven_root_relief_diameter)
        else:
            values = (self.tip_relief, self.tip_relief_diameter, self.root_relief,
                      self.root_relief_diameter)
        return tuple(float(v) for v in values)

    def profile_modification(self, gear_type: str) -> Tuple[float, float, float]:
        """``(C_H_alpha, C_alpha, d_C_alpha)`` in mm of ``'driver'`` or ``'driven'`` (8.3.3, 8.3.4)."""

        if gear_type == 'driven':
            values = (self.driven_profile_slope, self.driven_profile_crowning,
                      self.driven_profile_crowning_diameter)
        else:
            values = (self.profile_slope, self.profile_crowning, self.profile_crowning_diameter)
        return tuple(float(v) for v in values)

    def tip_chamfer(self, gear_type: str, rack: bool = False) -> Tuple[float, float]:
        """Tip chamfer ``(h_K [mm], alpha_KP0 [deg])`` of ``'driver'`` or ``'driven'``.

        Gear 2 uses its own values where given and the gear 1 values otherwise; only the
        height of an internal gear 2 is not taken from gear 1 (0 unless given).  ``rack``:
        the values are for a rack in place of gear 2.
        """

        own = (self.tip_chamfer_height, self.tip_chamfer_angle_deg)
        if gear_type != 'driven':
            return tuple(float(v) for v in own)
        if self.driven.teeth < 0 and not rack:
            own = (0.0, self.tip_chamfer_angle_deg)
        given = (self.driven_tip_chamfer_height, self.driven_tip_chamfer_angle_deg)
        return tuple(float(o) if g is None else float(g) for o, g in zip(own, given, strict=True))

    def protuberance(self, gear_type: str) -> Tuple[float, float, float]:
        """Protuberance hob ``(pr, alpha_pr [deg], q)`` of ``'driver'`` or ``'driven'``.

        Gear 2 uses its own values where given and the gear 1 values otherwise.
        """

        own = (self.hob_protuberance, self.hob_protuberance_angle_deg, self.hob_allowance)
        if gear_type != 'driven':
            return tuple(float(v) for v in own)
        given = (self.driven_hob_protuberance, self.driven_hob_protuberance_angle_deg,
                 self.driven_hob_allowance)
        return tuple(float(o) if g is None else float(g) for o, g in zip(own, given, strict=True))

    def thickness_deviations(self, gear_type: str) -> Optional[Tuple[float, float]]:
        """``(E_sns, E_sni)`` of ``'driver'`` or ``'driven'`` in mm, or ``None`` when not given."""

        if gear_type == 'driven':
            upper, lower = self.driven_thickness_upper, self.driven_thickness_lower
        else:
            upper, lower = self.driver_thickness_upper, self.driver_thickness_lower
        if upper is None or lower is None:
            return None
        return float(upper), float(lower)

    @property
    def has_driven_rack(self) -> bool:
        """True when any basic rack value of gear 2 is given."""
        return any(v is not None for v in (
            self.driven_addendum_factor, self.driven_dedendum_factor,
            self.driven_hob_edge_radius, self.driven_tooth_edge_radius))

    def fillet_method_for(self, gear_type: str) -> str:
        """Fillet method requested for ``'driver'`` (gear 1) or ``'driven'`` (gear 2)."""

        if gear_type == 'driven' and self.driven_fillet_method is not None:
            return self.driven_fillet_method
        return self.root_fillet_method

    def to_calculation_dict(self) -> Dict[str, object]:
        """Translate the dataclass into the dictionary form used by the engine."""

        return {
            "M": self.module,
            "Z": self.driver.teeth,
            "ALPHA": self.pressure_angle_deg,
            "X": self.driver.profile_shift,
            "B": self.backlash_factor,
            "A": self.addendum_factor,
            "D": self.dedendum_factor,
            "C": self.hob_edge_radius,
            "E": self.tooth_edge_radius,
            "SEG_INVOLUTE": self.segmentation.involute,
            "SEG_EDGE_R": self.segmentation.edge,
            "SEG_ROOT_R": self.segmentation.root_round,
            "SHAPE_TOLERANCE": self.segmentation.tolerance,
            "z2": self.driven.teeth,
            "x2": self.driven.profile_shift,
            "X_0": self.center_x,
            "Y_0": self.center_y,
            "FILLET_METHOD": self.root_fillet_method,
            "FILLET_METHOD_2": self.driven_fillet_method,
            "TIP_SHORTENING": self.tip_shortening,
            "MATING_ALLOWANCE": self.mating_allowance,
            "MATING_TOOL_RADIUS": self.mating_tool_radius,
            "MATING_TOOL_NECK": self.mating_tool_neck,
            "MATING_TOOL_SCALLOP": self.mating_tool_scallop,
            "MATING_TOOL_MACHINE": self.mating_tool_machine,
            "MATING_TOOL_ENTRY": self.mating_tool_entry,
            "MATING_TOOL_HOLDER": self.mating_tool_holder,
            "MATING_TOOL_LENGTH": self.mating_tool_length,
            "HELIX_ANGLE": self.helix_angle_deg,
            "HELIX_HAND": self.helix_hand,
            "FACE_WIDTH": self.face_width,
            "FACE_WIDTH2": self.driven_face_width,
            "AXIAL_OFFSET": self.axial_offset,
            "BORE": self.driver_bore_diameter,
            "BORE2": self.driven_bore_diameter,
            "RIM_DIAMETER": self.rim_diameter,
            "HERRINGBONE": self.herringbone,
            "HB_GAP": self.herringbone_gap,
            "HB_ROUND": self.herringbone_round,
            "HB_GROOVE_DEPTH": self.herringbone_groove_depth,
            "HB_RELIEF": self.herringbone_relief,
            "HB_RELIEF_LENGTH": self.herringbone_relief_length,
            "FLANK_LINES": self.flank_lines_dict(),
            "N1": self.speed_n1,
            "T1": self.torque_t1,
            "YOUNG": self.elastic_modulus,
            "POISSON": self.poisson_ratio,
            "YOUNG2": self.driven_elastic_modulus,
            "POISSON2": self.driven_poisson_ratio,
            **{f.params_key: getattr(self, f.attr) for f in RATING_FIELDS},
            "CENTER_DISTANCE": self.center_distance,
            "A2": self.driven_addendum_factor,
            "D2": self.driven_dedendum_factor,
            "C2": self.driven_hob_edge_radius,
            "E2": self.driven_tooth_edge_radius,
            "ESNS": self.driver_thickness_upper,
            "ESNI": self.driver_thickness_lower,
            "ESNS2": self.driven_thickness_upper,
            "ESNI2": self.driven_thickness_lower,
            "PR": self.hob_protuberance,
            "ALPHA_PR": self.hob_protuberance_angle_deg,
            "Q": self.hob_allowance,
            "PR2": self.driven_hob_protuberance,
            "ALPHA_PR2": self.driven_hob_protuberance_angle_deg,
            "Q2": self.driven_hob_allowance,
            "HK": self.tip_chamfer_height,
            "ALPHA_K": self.tip_chamfer_angle_deg,
            "HK2": self.driven_tip_chamfer_height,
            "ALPHA_K2": self.driven_tip_chamfer_angle_deg,
            "CAA": self.tip_relief,
            "DCA": self.tip_relief_diameter,
            "CAF": self.root_relief,
            "DCF": self.root_relief_diameter,
            "CAA2": self.driven_tip_relief,
            "DCA2": self.driven_tip_relief_diameter,
            "CAF2": self.driven_root_relief,
            "DCF2": self.driven_root_relief_diameter,
            "CHA": self.profile_slope,
            "CALPHA": self.profile_crowning,
            "DCALPHA": self.profile_crowning_diameter,
            "CHA2": self.driven_profile_slope,
            "CALPHA2": self.driven_profile_crowning,
            "DCALPHA2": self.driven_profile_crowning_diameter,
        }

    @classmethod
    def from_dict(cls, params: Dict[str, object]) -> "GearPairParameters":
        """Build an instance from the legacy dictionary representation.

        ``FILLET_METHOD`` is optional and defaults to ``rack_trochoid``.
        """

        segmentation = SegmentationSettings(
            involute=int(params["SEG_INVOLUTE"]),
            edge=int(params["SEG_EDGE_R"]),
            root_round=int(params["SEG_ROOT_R"]),
            tolerance=optional_float(params.get("SHAPE_TOLERANCE")) or None,
        )
        return cls(
            module=float(params["M"]),
            pressure_angle_deg=float(params["ALPHA"]),
            backlash_factor=float(params["B"]),
            addendum_factor=float(params["A"]),
            dedendum_factor=float(params["D"]),
            hob_edge_radius=float(params["C"]),
            tooth_edge_radius=float(params["E"]),
            driver=GearSpec(teeth=int(params["Z"]), profile_shift=float(params["X"])),
            driven=GearSpec(teeth=int(params["z2"]), profile_shift=float(params["x2"])),
            segmentation=segmentation,
            root_fillet_method=str(params.get("FILLET_METHOD", "rack_trochoid")),
            driven_fillet_method=params.get("FILLET_METHOD_2"),
            tip_shortening=parse_flag(params.get("TIP_SHORTENING", False)),
            center_x=float(params.get("X_0", 0.0)),
            center_y=float(params.get("Y_0", 0.0)),
            mating_allowance=float(params.get("MATING_ALLOWANCE", DEFAULT_MATING_ALLOWANCE)),
            mating_tool_radius=float(params.get("MATING_TOOL_RADIUS", 0.0) or 0.0),
            mating_tool_neck=float(params.get("MATING_TOOL_NECK", 0.0) or 0.0),
            mating_tool_scallop=float(params.get("MATING_TOOL_SCALLOP", 0.0) or 0.0),
            mating_tool_machine=str(params.get("MATING_TOOL_MACHINE") or "3+1"),
            mating_tool_entry=str(params.get("MATING_TOOL_ENTRY") or "radial"),
            mating_tool_holder=float(params.get("MATING_TOOL_HOLDER", 0.0) or 0.0),
            mating_tool_length=float(params.get("MATING_TOOL_LENGTH", 0.0) or 0.0),
            helix_angle_deg=float(params.get("HELIX_ANGLE", 0.0)),
            helix_hand=str(params.get("HELIX_HAND", "right")),
            face_width=float(params.get("FACE_WIDTH", 0.0)),
            driven_face_width=optional_float(params.get("FACE_WIDTH2")),
            axial_offset=float(params.get("AXIAL_OFFSET") or 0.0),
            driver_bore_diameter=float(params.get("BORE") or 0.0),
            driven_bore_diameter=float(params.get("BORE2") or 0.0),
            rim_diameter=optional_float(params.get("RIM_DIAMETER")),
            herringbone=parse_flag(params.get("HERRINGBONE", False)),
            herringbone_gap=float(params.get("HB_GAP") or 0.0),
            herringbone_round=float(params.get("HB_ROUND") or 0.0),
            herringbone_groove_depth=optional_float(params.get("HB_GROOVE_DEPTH")),
            herringbone_relief=float(params.get("HB_RELIEF") or 0.0),
            herringbone_relief_length=optional_float(params.get("HB_RELIEF_LENGTH")),
            flank_lines=parse_flank_lines(params.get("FLANK_LINES")),
            speed_n1=float(params.get("N1") or 0.0),
            torque_t1=float(params.get("T1") or 0.0),
            elastic_modulus=float(params.get("YOUNG") or 206000.0),
            poisson_ratio=float(optional_float(params.get("POISSON")) if optional_float(params.get("POISSON"))
                                is not None else 0.3),
            driven_elastic_modulus=optional_float(params.get("YOUNG2")),
            driven_poisson_ratio=optional_float(params.get("POISSON2")),
            **{f.attr: optional_float(params.get(f.params_key)) for f in RATING_FIELDS},
            center_distance=optional_float(params.get("CENTER_DISTANCE")),
            driven_addendum_factor=optional_float(params.get("A2")),
            driven_dedendum_factor=optional_float(params.get("D2")),
            driven_hob_edge_radius=optional_float(params.get("C2")),
            driven_tooth_edge_radius=optional_float(params.get("E2")),
            driver_thickness_upper=optional_float(params.get("ESNS")),
            driver_thickness_lower=optional_float(params.get("ESNI")),
            driven_thickness_upper=optional_float(params.get("ESNS2")),
            driven_thickness_lower=optional_float(params.get("ESNI2")),
            hob_protuberance=float(params.get("PR") or 0.0),
            hob_protuberance_angle_deg=float(
                params.get("ALPHA_PR") or DEFAULT_PROTUBERANCE_ANGLE),
            hob_allowance=float(params.get("Q") or 0.0),
            driven_hob_protuberance=optional_float(params.get("PR2")),
            driven_hob_protuberance_angle_deg=optional_float(params.get("ALPHA_PR2")),
            driven_hob_allowance=optional_float(params.get("Q2")),
            tip_chamfer_height=float(params.get("HK") or 0.0),
            tip_chamfer_angle_deg=float(params.get("ALPHA_K") or DEFAULT_CHAMFER_ANGLE),
            driven_tip_chamfer_height=optional_float(params.get("HK2")),
            driven_tip_chamfer_angle_deg=optional_float(params.get("ALPHA_K2")),
            tip_relief=float(params.get("CAA") or 0.0),
            tip_relief_diameter=float(params.get("DCA") or 0.0),
            root_relief=float(params.get("CAF") or 0.0),
            root_relief_diameter=float(params.get("DCF") or 0.0),
            driven_tip_relief=float(params.get("CAA2") or 0.0),
            driven_tip_relief_diameter=float(params.get("DCA2") or 0.0),
            driven_root_relief=float(params.get("CAF2") or 0.0),
            driven_root_relief_diameter=float(params.get("DCF2") or 0.0),
            profile_slope=float(params.get("CHA") or 0.0),
            profile_crowning=float(params.get("CALPHA") or 0.0),
            profile_crowning_diameter=float(params.get("DCALPHA") or 0.0),
            driven_profile_slope=float(params.get("CHA2") or 0.0),
            driven_profile_crowning=float(params.get("CALPHA2") or 0.0),
            driven_profile_crowning_diameter=float(params.get("DCALPHA2") or 0.0),
        )


@dataclass
class GearPairAnalysis:
    """Calculated metrics that describe a gear pair's performance."""

    contact_ratio: float
    center_distance: float  # signed: negative for an internal pair (ISO 21771)
    mesh_warnings: List[str] = field(default_factory=list)
    tip_shortening: float = 0.0  # k (x m) taken off both tips; 0 when not applied
    # Contact ratio over the involute flanks as drawn (None when not computed),
    # and cautions when a tip meets the mate outside its drawn involute.
    contact_ratio_drawn: Optional[float] = None
    contact_warnings: List[str] = field(default_factory=list)
    # Internal pairs: trimming interference, i.e. the pinion cannot be put into
    # the ring radially.  A caution about assembly; it does not change mesh_status.
    assembly_warnings: List[str] = field(default_factory=list)
    # Helical pairs (None for spur gears): the contact ratio above is the
    # transverse contact ratio eps_alpha; the overlap ratio eps_beta needs the
    # face width.
    helix_angle_deg: float = 0.0
    overlap_ratio: Optional[float] = None
    total_contact_ratio: Optional[float] = None
    # Profile shift of gear 2 derived from a given centre distance (None when
    # the centre distance was not given; ISO 21771-1, 5.4).
    driven_shift_from_center_distance: Optional[float] = None

    @property
    def mesh_status(self) -> str:
        """``"OK"``, or ``"Interference"`` when a mesh check found a problem."""
        return "OK" if not self.mesh_warnings else "Interference"

    @property
    def is_internal(self) -> bool:
        """True for a pinion meshing with an internal (ring) gear."""
        return self.center_distance < 0


@dataclass
class GearProfileGeometry:
    """Generated geometric information for a single gear."""

    profile: Union[StructuredToothProfile, Tuple[np.ndarray, np.ndarray]]
    teeth: int
    pitch_angle: float
    alignment_angle: float
    undercut_status: str
    notes: List[str] = field(default_factory=list)

    @property
    def fillet_info(self) -> Optional[FilletReport]:
        """Report of a mating-optimised fillet, if this gear has one."""
        return getattr(self.profile, "fillet_info", None)

    @property
    def root_strength(self) -> Optional[RootStrengthReport]:
        """Root strength estimate (Y_F, Y_S) of the fillet as drawn."""
        return getattr(self.profile, "root_strength", None)

    @property
    def shape_accuracy(self):
        """Shape error and point counts of the drawn tooth (core.segmentation), when
        a shape tolerance chose the counts; see :func:`.segmentation.measure` otherwise."""
        return getattr(self.profile, "shape_accuracy", None)


@dataclass
class GearPairResult:
    """Container bundling the geometry and analysis for a gear pair."""

    analysis: GearPairAnalysis
    gear1: GearProfileGeometry
    gear2: GearProfileGeometry
    # The spur-equivalent values of the transverse section that was drawn (the
    # input parameters themselves for spur gears).
    section: Optional["GearPairParameters"] = None
    # Basic gear data in ISO 21771-1 terms (diameters, tip thickness,
    # clearances, backlash, sliding); report only, see core/basic_data.py.
    basic: Optional[object] = None
    # Hertz contact stress along the path of contact when a torque is given;
    # report only, see core/contact_stress.py.
    contact: Optional[object] = None
    # ISO 6336 load capacity (safety factors) when one of its inputs is given;
    # report only, see core/load_capacity.py.
    rating: Optional[object] = None

    def to_dict(self) -> Dict[str, Dict[str, object]]:
        """Expose the result as a dictionary for backward compatibility."""

        return {
            "analysis": {
                "contact_ratio": self.analysis.contact_ratio,
                "center_distance": self.analysis.center_distance,
                "mesh_status": self.analysis.mesh_status,
                "mesh_warnings": list(self.analysis.mesh_warnings),
                "tip_shortening": self.analysis.tip_shortening,
                "contact_ratio_drawn": self.analysis.contact_ratio_drawn,
                "contact_warnings": list(self.analysis.contact_warnings),
                "assembly_warnings": list(self.analysis.assembly_warnings),
                "helix_angle_deg": self.analysis.helix_angle_deg,
                "overlap_ratio": self.analysis.overlap_ratio,
                "total_contact_ratio": self.analysis.total_contact_ratio,
                "x2_from_center_distance": self.analysis.driven_shift_from_center_distance,
            },
            "gear1": {"undercut_status": self.gear1.undercut_status},
            "gear2": {"undercut_status": self.gear2.undercut_status},
        }

