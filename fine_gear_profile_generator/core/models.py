"""Data models for the Fine Gear Profile Generator core layer."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .options import Option, check_limits, is_blank, item, nested, option, optional_float, options_of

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
    # The centre distance the clearance is checked from: of a rack, pinion axis to datum line.
    distance_name: str = "a_w"

    def to_dict(self) -> Dict[str, object]:
        """For the run record."""
        return {
            "fillet_radius_mm": self.fillet_radius,
            "full_root_radius": self.full_root_radius,
            "root_form_diameter_mm": self.form_diameter,
            "sap_diameter_mm": self.sap_diameter,
            "sap_diameter_at_min_centre_distance_mm": self.sap_diameter_min,
            "form_over_dimension_mm": self.form_over_dimension,
            "root_diameter_mm": self.root_diameter,
            "nominal_root_diameter_mm": self.nominal_root_diameter,
            "centre_distance_allowance_mm": self.allowance,
            "tip_clearance_mm": self.tip_clearance,
            "YF_YS": self.strength,
            "YF_YS_rack_fillet": self.rack_strength,
        }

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
            f"({self.sap_diameter_min:.4f} mm at {self.distance_name} {'+' if self.internal_pair else '-'} "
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

HELIX_HANDS = ("right", "left")
# Machine set-ups and directions of entry of the machining-centre mode (issue #41;
# see core.machining3d).
TOOL_MACHINES = ("3+1", "3+2", "4axis", "5axis")
TOOL_ENTRIES = ("radial", "axial")


def shape_tolerance(value: object) -> Optional[float]:
    """The shape tolerance (mm) from config, GUI or a parameter file; blank, None
    and 0 give None (draw with the segment counts)."""

    tolerance = optional_float(value)
    return tolerance if tolerance else None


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

    teeth: int = option(
        20, key='skiving_teeth', section='skiving', label="Skiving Cutter Teeth, z_0", unit="[ea] (blank = 20)",
        flag='--skiving-teeth', group='tools', whole=True,
        help="number of teeth z_0 (default 20) of the skiving cutter.")
    shaft_angle_deg: float = option(
        20.0, key='skiving_shaft_angle', section='skiving', label="Shaft Angle, Sigma", unit="[deg] (blank = 20)",
        flag='--skiving-shaft-angle', group='tools',
        help="shaft angle Sigma [deg] (default 20) of the skiving cutter.")
    rake_angle_deg: float = option(
        0.0, key='skiving_rake_angle', section='skiving', label="Top Rake Angle", unit="[deg] (blank = 0)",
        flag='--skiving-rake-angle', group='tools', help="top rake angle [deg] (default 0) of the skiving cutter.")
    relief_angle_deg: float = option(
        5.0, key='skiving_relief_angle', section='skiving', label="Top Relief Angle", unit="[deg] (blank = 5)",
        flag='--skiving-relief-angle', group='tools',
        help="top relief angle, tip cone to axis [deg] (default 5) of the skiving cutter.")
    profile_shift: float = option(
        0.0, key='skiving_profile_shift', section='skiving', label="Cutter Shift, x_0", unit="(blank = 0)",
        flag='--skiving-profile-shift', group='tools',
        help="profile shift coefficient x_0 (default 0) of the skiving cutter.")
    width: float = option(
        0.0, key='skiving_width', section='skiving', label="Cutter Tooth Length", unit="[mm] (blank = 3 m_n)",
        flag='--skiving-width', group='tools',
        help="length of the teeth along the axis [mm] (default 3 m_n) of the skiving cutter.")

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


def _shape_word(value: object) -> str:
    return str(value).strip().lower()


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

    # Keys of the parameter files: ISO symbols for the amounts, except the triangular end
    # reliefs (C_Ta, C_Tf are C_Ea, C_Ef in ISO 21771-1; xi_Ta, xi_Tf are FGPG's own), and
    # plain names for the shapes that ISO 21771-1 allows (8.4.3 crowning, 8.4.1 end relief).
    helix_slope: float = option(0.0, key='C_H_beta', label="Helix Slope, C_H_beta", unit="[mm] (at face II, 0 = none)")
    crowning: float = option(
        0.0, key='C_beta', label="Lead Crowning, C_beta", unit="[mm] (0 = none)", limit='>= 0', name="crowning C_beta")
    crowning_centre: Optional[float] = option(
        None, key='b_C_beta', label="Crowning Centre, b_C_beta", unit="[mm] from face I (blank = middle)")
    crowning_shape: str = option(
        'parabolic', key='crowning_shape', label="Crowning Shape", unit="parabolic / arc",
        choices=('parabolic', 'arc'), read=_shape_word)
    end_relief_I: float = option(
        0.0, key='C_beta_I', label="End Relief I, C_beta_I", unit="[mm] (0 = none)",
        limit='>= 0', name="end relief C_beta_I")
    end_relief_length_I: float = option(
        0.0, key='L_C_beta_I', label="End Relief Length, L_I", unit="[mm] from face I",
        limit='>= 0', name="end relief length L_C_beta_I")
    end_relief_II: float = option(
        0.0, key='C_beta_II', label="End Relief II, C_beta_II", unit="[mm] (0 = none)",
        limit='>= 0', name="end relief C_beta_II")
    end_relief_length_II: float = option(
        0.0, key='L_C_beta_II', label="End Relief Length, L_II", unit="[mm] from face II",
        limit='>= 0', name="end relief length L_C_beta_II")
    end_relief_shape: str = option(
        'linear', key='end_relief_shape', label="End Relief Shape", unit="linear / parabolic",
        choices=('linear', 'parabolic'), read=_shape_word)
    triangular_tip: float = option(
        0.0, key='C_Ta', label="Triangular Relief, C_Ta", unit="[mm] towards the tip (0 = none)",
        limit='>= 0', name="triangular end relief C_Ta")
    triangular_tip_angle: Optional[float] = option(
        None, key='xi_Ta', label="Triangular Start, xi_Ta", unit="[deg] roll angle at face I")
    triangular_root: float = option(
        0.0, key='C_Tf', label="Triangular Relief, C_Tf", unit="[mm] towards the root (0 = none)",
        limit='>= 0', name="triangular end relief C_Tf")
    triangular_root_angle: Optional[float] = option(
        None, key='xi_Tf', label="Triangular Start, xi_Tf", unit="[deg] roll angle at face I")
    profile_twist: float = option(0.0, key='S_alpha', label="Profile Twist, S_alpha", unit="[mm] (0 = none)")
    flank_line_twist: float = option(0.0, key='S_beta', label="Flank Line Twist, S_beta", unit="[mm] (0 = none)")
    topography: Optional[TopographicModification] = None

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

        for one in options_of(type(self)):
            value = one.value_in(self)
            if one.choices and value not in one.choices:
                raise ValueError(f"{label}: flank line {one.key} must be one of {', '.join(one.choices)} "
                                 f"(got {value!r}).")
            if one.limit and not value >= 0:
                raise ValueError(f"{label}: flank line {one.name} must not be negative (got {value:g}).")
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

        out = {one.key: one.value_in(self) for one in options_of(type(self))
               if one.value_in(self) not in (one.default, None, 0)}
        if self.topography is not None:
            out["topography"] = self.topography.to_dict()
        return out

    @classmethod
    def from_dict(cls, values: Dict[str, object]) -> "FlankLineModification":
        known = {name: one for one in options_of(cls) for name in (one.name_of_field, one.key)}
        out = {}
        for key, value in (values or {}).items():
            if is_blank(value):
                continue
            if key == "topography":
                out["topography"] = (value if isinstance(value, TopographicModification)
                                     else TopographicModification.from_dict(value))
            elif key in known:
                out[known[key].name_of_field] = known[key].value_from(value)
            else:
                raise ValueError(f"Unknown flank line modification '{key}'; expected one of "
                                 f"{', '.join([one.key for one in options_of(cls)] + ['topography'])}.")
        return cls(**out)


def parse_flank_lines(values: object) -> Dict[str, Dict[str, "FlankLineModification"]]:
    """Flank line modifications from a parameter file.

    ``values`` maps ``gear1`` / ``gear2`` (and ``ring``, the ring of a planetary set:
    :mod:`.planetary`) to a mapping of ``left`` / ``right`` / ``both`` to the values of one flank, by the keys (ISO symbols) of
    :class:`FlankLineModification`; ``both`` applies to the two flanks, and a
    side given as well replaces ``both`` for that side.
    """

    out: Dict[str, Dict[str, FlankLineModification]] = {}
    if not values:
        return out
    if not isinstance(values, dict):
        raise ValueError("Flank line modifications must be a mapping of gear1/gear2 to flanks.")
    for gear, sides in values.items():
        if gear not in ("gear1", "gear2", "ring"):
            raise ValueError(f"Flank line modifications: unknown gear '{gear}' (gear1 or gear2; ring for the ring "
                             "of a planetary set).")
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


def flank_lines_as_values(
        flank_lines: Dict[str, Dict[str, FlankLineModification]]) -> Dict[str, Dict[str, Dict[str, object]]]:
    """The inverse of :func:`parse_flank_lines`, without the flanks that have no modification."""

    out = {}
    for gear, sides in flank_lines.items():
        flanks = {side: f.to_dict() for side, f in sides.items() if f.to_dict()}
        if flanks:
            out[gear] = flanks
    return out


@dataclass(kw_only=True)
class GearPairParameters:
    """The inputs of a meshing gear pair.

    Every field but ``transverse`` is the one definition of its input (see :mod:`.options`):
    a new input is added here, and the settings files, the command line and the window take it
    from here.  They list the inputs of a section or group in the order of these fields.
    """

    module: float = option(
        1.0, key='module_m', symbol='M', section='gear1', label="Module, m", unit="[mm], (>0)", flag='--module',
        group='pair', required=True, bevel=True, limit='> 0', name="Module", help="module m [mm].")
    # A negative number of teeth of gear 2 makes an internal gear (a ring).
    driver: GearSpec = nested(
        item('teeth', 18, key='teeth_number_z', symbol='Z', section='gear1', label="Teeth Number, z1",
            unit="[ea], (+/-)", flag='--z1', group='pair', whole=True, required=True, bevel=True,
            help="teeth of gear 1."),
        item('profile_shift', 0.2, key='offset_factor_x', symbol='X', section='gear1', label="Offset Factor, x1",
            unit="(-1~+1)", flag='--x1', group='pair', required=True, bevel=True,
            help="profile shift factor of gear 1."),
    )
    driven: GearSpec = nested(
        item('teeth', 36, key='teeth_number_z2', symbol='z2', section='gear2', label="Teeth Number, z2", unit="[ea]",
            flag='--z2', group='pair', whole=True, required=True, bevel=True, rack=False,
            help="teeth of gear 2 (negative for an internal gear)."),
        item('profile_shift', 0.0, key='offset_factor_x2', symbol='x2', section='gear2', label="Offset Factor, x2",
            flag='--x2', group='pair', required=True, bevel=True, rack=False, help="profile shift factor of gear 2."),
    )
    pressure_angle_deg: float = option(
        20.0, key='pressure_angle_alpha', symbol='ALPHA', section='gear1', label="Pressure Angle, alpha", unit="[deg]",
        flag='--pressure-angle', group='pair', required=True, bevel=True,
        help="pressure angle alpha [deg] (normal for helical gears).")
    backlash_factor: float = option(
        0.05, key='backlash_factor_b', symbol='B', section='gear1', label="Backlash Factor, b", unit="(0~1)",
        flag='--backlash', group='pair', required=True, bevel=True, limit='>= 0', name="Backlash factor b",
        help="backlash factor b: each flank of both gears moves in by b m / 2 normal to itself (bevel gears: "
             "default 0; with the module at the heel, for spiral teeth the mean normal module).")
    addendum_factor: float = option(
        1.0, key='addendum_factor_a', symbol='A', section='gear1', label="Addendum Factor, a", unit="(e.g. 1.0)",
        flag='--addendum', dest='a', group='tooth', required=True, bevel=True, limit='> 0', name="Addendum factor a",
        help="addendum factor a (gear 1, and gear 2 unless given for it).")
    dedendum_factor: float = option(
        1.25, key='dedendum_factor_d', symbol='D', section='gear1', label="Dedendum Factor, d", unit="(e.g. 1.25)",
        flag='--dedendum', dest='d', group='tooth', required=True, bevel=True, limit='> 0', name="Dedendum factor d",
        help="dedendum factor d (gear 1, and gear 2 unless given for it).")
    hob_edge_radius: float = option(
        0.2, key='hob_edge_radius_c', symbol='C', section='gear1', label="Hob Edge Radius, c", flag='--hob-edge',
        dest='c', group='tooth', required=True, bevel=True, limit='>= 0', name="Hob edge radius factor c",
        help="hob edge radius factor c (gear 1, and gear 2 unless given for it).")
    tooth_edge_radius: float = option(
        0.1, key='tooth_edge_radius_e', symbol='E', section='gear1', label="Tooth Edge Radius, e", flag='--tooth-edge',
        dest='e', group='tooth', required=True, limit='>= 0', name="Tooth edge radius factor e",
        help="tooth edge radius factor e (gear 1, and gear 2 unless given for it).")
    # Helical gears: helix angle at the reference circle (0 = spur gears) and
    # the hand of gear 1 (an external mate has the other hand).  With a helix
    # angle the module, pressure angle, profile shifts and rack factors are
    # normal-plane values, and FGPG draws the transverse section.
    helix_angle_deg: float = option(
        0.0, key='helix_angle_beta', symbol='HELIX_ANGLE', section='gear1', label="Helix Angle, beta",
        unit="[deg] (0 = spur)", flag='--helix-angle', group='pair',
        help="helix angle beta [deg] (0 = spur). With a helix angle the module, pressure angle and profile "
             "shifts are normal-plane values.")
    helix_hand: str = option(
        'right', key='helix_hand', symbol='HELIX_HAND', flag='--helix-hand', group='pair', section='gear1',
        label="Helix Hand (gear 1)", choices=HELIX_HANDS, needs='helix_angle_deg', name="Helix hand",
        help="helix hand of gear 1 (an external mate has the other hand).")
    # Given centre distance a_w (mm, magnitude; ISO 21771-1, 5.4).  When set,
    # the profile shift of gear 2 is derived from it (the sum of the shifts
    # follows from a_w), and the gear 2 shift given above is not used.  ``None``
    # (the default) keeps both shifts as given.
    center_distance: Optional[float] = option(
        None, key='center_distance_aw', symbol='CENTER_DISTANCE', section='gear2', label="Centre Distance, a_w",
        unit="[mm] (blank = from x2)", flag='--center-distance', group='pair', rack="centre distance a_w", limit='> 0',
        name="Centre distance", hint="leave it blank to use the profile shift of gear 2",
        help="given centre distance a_w [mm]; sets the profile shift of gear 2 (x2 is then not used). ISO "
             "21771-1, 5.4.")
    # Shorten the tips of a profile-shifted external pair so that the clearance
    # stays (d - a) * m (KHK / ISO 21771 "tip shortening").  Off by default, so
    # existing results are unchanged.
    tip_shortening: bool = option(
        False, key='tip_shortening', symbol='TIP_SHORTENING', flag='--tip-shortening', group='pair', section='gear2',
        label="Tip Shortening (keep clearance (d-a)·m)", negatable=True, rack="tip shortening",
        help="shorten the tips of a profile-shifted external pair so the clearance stays (d - a)*m (overrides"
             " config.json).")
    root_fillet_method: str = option(
        'rack_trochoid', key='root_fillet_method', symbol='FILLET_METHOD', flag='--fillet-method', group='root',
        section='gear1', label="Fillet Method", choices=FILLET_METHODS, strict=True, name="Root fillet method",
        help="root fillet method (overrides config.json).")
    # None = same as root_fillet_method.
    driven_fillet_method: Optional[str] = option(
        None, key='root_fillet_method_2', symbol='FILLET_METHOD_2', flag='--fillet-method-2', group='root',
        section='gear2', label="Fillet Method", choices=FILLET_METHODS, blank_words=('same as gear 1', 'same'),
        rack="fillet method of gear 2", name="Root fillet method of gear 2",
        help="root fillet method of gear 2 (default: as gear 1).")
    # Only for a shaper_trochoid fillet.  Its keys without ``shaper_`` are those of
    # ``shaper_cutter_defaults`` in config.json.
    shaper_cutter: Optional[ShaperCutterParameters] = nested(
        item('teeth', 50, key='shaper_n0', section='shaper', label="Shaper Teeth, n0", unit="[ea], (>=5)",
            flag='--cutter-teeth', group='root', whole=True, strict=True, needs='shaper_trochoid',
            help="shaper cutter tooth count (overrides config.json)."),
        item('tip_radius_factor', None, key='shaper_tip_radius_factor', section='shaper', label="Tip Radius, rho0/m",
            unit="(blank = c)", flag='--cutter-tip-radius', group='root', needs='shaper_trochoid',
            help="shaper cutter tip radius rho0/m (default: c)."),
        item('protuberance_factor', 0.0, key='shaper_protuberance_factor', section='shaper',
            label="Protuberance, delta0/m", unit="(0 = none)", flag='--cutter-protuberance', group='root',
            needs='shaper_trochoid', help="shaper cutter protuberance delta0/m."),
        item('profile_shift', 0.0, key='shaper_profile_shift_x0', section='shaper', label="Cutter Offset, x0",
            flag='--cutter-shift', group='root', needs='shaper_trochoid', help="shaper cutter profile shift x0."),
        item('protuberance_angle_deg', None, key='shaper_protuberance_angle', section='shaper',
            label="Protuberance Angle, alpha_pr0", unit="[deg] (blank = offset flank)",
            flag='--cutter-protuberance-angle', group='root', needs='shaper_trochoid',
            help="normal pressure angle alpha_pr0 (deg) of the shaper cutter's protuberance flank, a "
                 "secondary involute (ISO 21771-1, 11.1.3); default: the tip round runs into the offset main "
                 "flank."),
        default=None)
    # Centre distance allowance (x m) of the "mating_optimized" fillet: the
    # fillet must clear the mating tooth with the pair this much closer.
    mating_allowance: float = option(
        0.05, key='mating_allowance', symbol='MATING_ALLOWANCE', flag='--mating-allowance', group='root',
        section='mating', label="Mating Fillet \u0394a", unit="x m", strict=True, needs='mating_optimized',
        limit='>= 0', name="Mating fillet allowance",
        help="centre distance allowance of the mating-optimised fillet (x m).")
    # Ball end mill radius (mm) the "mating_optimized" fillet has to fit, for hard
    # milling on a machining centre (issue #41; external spur pairs); 0 = no limit.
    mating_tool_radius: float = option(
        0.0, key='mating_tool_radius', symbol='MATING_TOOL_RADIUS', flag='--tool-radius', group='end_mill',
        section='mating', label="End Mill Radius, r_T", unit="[mm] (0 = no limit)", needs='mating_optimized',
        rack=False, limit='>= 0', name="End mill radius",
        help="radius (mm) of the ball end mill the mating-optimised fillet has to fit (issue #41, external "
             "spur pairs; 0 = no limit).")
    # Neck (shank) diameter (mm) of that end mill, checked for access to the
    # tooth space; 0 = twice the tool radius.
    mating_tool_neck: float = option(
        0.0, key='mating_tool_neck', symbol='MATING_TOOL_NECK', flag='--tool-neck', group='end_mill', section='mating',
        label="End Mill Neck, d_N", unit="[mm] (0 = 2 r_T)", needs='end_mill', rack=False, limit='>= 0',
        name="End mill neck diameter",
        help="neck diameter (mm) of that end mill, checked for access to the tooth space (default: twice the "
             "tool radius).")
    # Largest scallop height (mm) left between the end mill's passes; the tool
    # path is laid out for it (issue #41, stage 3); 0 = no tool path.
    mating_tool_scallop: float = option(
        0.0, key='mating_tool_scallop', symbol='MATING_TOOL_SCALLOP', flag='--tool-scallop', group='end_mill',
        section='mating', label="End Mill Scallop, h", unit="[mm] (0 = no tool path)", needs='end_mill', rack=False,
        limit='>= 0', name="End mill scallop height",
        help="largest scallop height (mm) between the end mill passes; writes the tool path as "
             "<name>_gear1_toolpath.csv and <name>_gear2_toolpath.csv (issue #41).")
    # Machine set-up and direction of entry of the end mill (issue #41, see
    # core.machining3d): '3+1' (default), '3+2', '4axis' or '5axis'; 'radial'
    # (default) or 'axial' (from the face).
    mating_tool_machine: str = option(
        '3+1', key='mating_tool_machine', symbol='MATING_TOOL_MACHINE', flag='--tool-machine', group='end_mill',
        section='mating', label="Machine Set-up", unit="(3+1 / 3+2 / 4axis / 5axis)", choices=TOOL_MACHINES,
        needs='end_mill', rack=False, name="Machine set-up",
        help="machine set-up of the end mill (issue #41): 3+1 (default), 3+2, 4axis or 5axis.")
    mating_tool_entry: str = option(
        'radial', key='mating_tool_entry', symbol='MATING_TOOL_ENTRY', flag='--tool-entry', group='end_mill',
        section='mating', label="End Mill Entry", unit="(radial / axial from the face)", choices=TOOL_ENTRIES,
        needs='end_mill', rack=False, name="End mill entry",
        help="direction of entry of the end mill: radial (default; a ring gear from the bore with an angle "
             "head) or axial (from the face).")
    # Tool holder diameter (mm; 0 = not checked) and the neck length from the
    # ball centre to the holder (mm; 0 = not checked).
    mating_tool_holder: float = option(
        0.0, key='mating_tool_holder', symbol='MATING_TOOL_HOLDER', flag='--tool-holder', group='end_mill',
        section='mating', label="Holder Diameter, d_H", unit="[mm] (0 = not checked)", needs='end_mill', rack=False,
        limit='>= 0', name="Tool holder diameter",
        help="tool holder diameter (mm) checked against the teeth (0 = not checked).")
    mating_tool_length: float = option(
        0.0, key='mating_tool_length', symbol='MATING_TOOL_LENGTH', flag='--tool-length', group='end_mill',
        section='mating', label="Neck Length, l_N", unit="[mm] (0 = not checked)", needs='end_mill', rack=False,
        limit='>= 0', name="End mill neck length",
        help="neck length (mm) from the ball centre to the holder (0 = not checked).")
    # Face width (mm) of gear 1, also for the overlap ratio; 0 = not given.
    face_width: float = option(
        0.0, key='face_width', symbol='FACE_WIDTH', section='gear1', label="Face Width", unit="[mm] (0 = not given)",
        flag='--face-width', group='body', bevel=True, limit='>= 0', name="Face width",
        help="face width [mm], for the overlap ratio, the contact stress and the solids.")
    # 3D model (see core.model3d).  Face width b2 of gear 2 (None = b1); the
    # axial offset (mm) of gear 2's datum face from gear 1's, towards face II
    # (ISO 21771-1, 4.3.1; both datum faces face the same way); bore diameters
    # (0 = solid); outer (rim) diameter of an internal gear (None = default).
    driven_face_width: Optional[float] = option(
        None, key='face_width2', symbol='FACE_WIDTH2', section='gear2', label="Face Width 2",
        unit="[mm] (blank = gear 1)", flag='--face-width-2', dest='face_width2', group='body', limit='>= 0',
        name="Face width of gear 2", hint="leave it blank to use the face width of gear 1",
        help="face width of gear 2 [mm] (default: that of gear 1).")
    axial_offset: float = option(
        0.0, key='axial_offset', symbol='AXIAL_OFFSET', section='gear2', label="Axial Offset, gear 2",
        unit="[mm] face I (3D)", flag='--axial-offset', group='body',
        help="axial offset [mm] of the datum face of gear 2 from that of gear 1, towards face II (3D model).")
    driver_bore_diameter: float = option(
        0.0, key='bore_diameter', symbol='BORE', section='gear1', label="Bore Diameter", unit="[mm] (0 = none, 3D)",
        flag='--bore', group='body', bevel=True, limit='>= 0', name="Bore diameter of gear 1", hint="0 = none",
        help="bore diameter of gear 1 [mm] (0 = none).")
    driven_bore_diameter: float = option(
        0.0, key='bore_diameter2', symbol='BORE2', section='gear2', label="Bore Diameter 2",
        unit="[mm] (0 = none, 3D)", flag='--bore-2', dest='bore2', group='body', bevel=True, rack="bore diameter 2",
        limit='>= 0', name="Bore diameter of gear 2", hint="0 = none", help="bore diameter of gear 2 [mm] (0 = none).")
    rim_diameter: Optional[float] = option(
        None, key='rim_diameter', symbol='RIM_DIAMETER', section='gear2', label="Ring Rim Diameter",
        unit="[mm] (blank = default, 3D)", flag='--rim-diameter', group='body', needs='internal',
        rack="ring rim diameter", limit='> 0', name="Rim diameter", hint="leave it blank for the default",
        help="outer (rim) diameter of an internal gear [mm] (default: root diameter + 6 m).")
    # Herringbone (double helical) gears, for the 3D model (see core.model3d):
    # each gear is two helical halves of opposite hand, mirror images of each
    # other about the middle plane of its face width.  ``face_width`` is then the
    # total width B (ISO 6336-1) including the gap; each helix is b_B = (B - gap) / 2
    # wide.  gap > 0: a groove (for the hob's run-out) of that width in the
    # middle, cut ``herringbone_groove_depth`` mm below the root circle (None =
    # 0.25 m_n, FGPG's choice).  gap = 0: the halves meet in the middle; the
    # helix turns back along a smooth curve over ``herringbone_round`` mm either
    # side of the middle plane (0 = a sharp apex).  Off by default.
    herringbone: bool = option(
        False, key='herringbone', symbol='HERRINGBONE', flag='--herringbone', group='herringbone',
        section='herringbone', label="Herringbone (two helices of opposite hand)", write=bool, rack=False,
        help="herringbone (double helical) gears: two helices of opposite hand, symmetric about the middle "
             "plane; --face-width is the total width B.")
    herringbone_gap: float = option(
        0.0, key='herringbone_gap', symbol='HB_GAP', section='herringbone', label="Herringbone Gap",
        unit="[mm] (0 = halves meet)", flag='--herringbone-gap', group='herringbone', needs='herringbone', rack=False,
        limit='>= 0', name="Herringbone gap", help="width of the gap between the two helices [mm] (0 = they meet).")
    herringbone_round: float = option(
        0.0, key='herringbone_round', symbol='HB_ROUND', section='herringbone', label="Middle Rounding, L",
        unit="[mm] either side (gap 0; 0 = sharp)", flag='--herringbone-round', group='herringbone',
        needs='herringbone', rack=False, limit='>= 0', name="Herringbone rounding",
        help="rounding of the middle zone [mm] either side of the middle plane, for halves that meet (0 = "
             "sharp apex).")
    herringbone_groove_depth: Optional[float] = option(
        None, key='herringbone_groove_depth', symbol='HB_GROOVE_DEPTH', section='herringbone', label="Gap Depth",
        unit="[mm] below root (blank = 0.25 m)", flag='--herringbone-groove-depth', group='herringbone',
        needs='herringbone', rack=False, limit='>= 0', name="Herringbone groove depth",
        hint="leave it blank for the default", help="depth of the gap below the root circle [mm] (default 0.25 m).")
    # Backlash at the middle of a herringbone pair without a gap: both flanks of both
    # gears are relieved by ``herringbone_relief`` mm (normal to the involute in the
    # transverse plane) at the middle plane, falling smoothly to 0 at
    # ``herringbone_relief_length`` mm either side of it (None = the rounding).  0
    # (the default): the exact shape, in contact up to the middle.
    herringbone_relief: float = option(
        0.0, key='herringbone_relief', symbol='HB_RELIEF', section='herringbone', label="Middle Relief, C",
        unit="[mm] both flanks (gap 0; 0 = none)", flag='--herringbone-relief', group='herringbone',
        needs='herringbone', rack=False, limit='>= 0', name="Herringbone middle relief",
        help="backlash at the middle of halves that meet: relief [mm] of both flanks of both gears at the "
             "middle plane (0 = exact shape).")
    herringbone_relief_length: Optional[float] = option(
        None, key='herringbone_relief_length', symbol='HB_RELIEF_LENGTH', section='herringbone',
        label="Middle Relief Length", unit="[mm] either side (blank = L)", flag='--herringbone-relief-length',
        group='herringbone', needs='herringbone', rack=False, limit='> 0', name="Herringbone relief length",
        hint="leave it blank to use the rounding",
        help="length [mm] of the middle relief either side of the middle plane (default: the rounding).")
    # Flank line modifications and twist of each flank (ISO 21771-1, 8.4, 8.5.3),
    # {'gear1' | 'gear2': {'left' | 'right': FlankLineModification}}; for the 3D model.
    # The GUI has sections of its own for them, from FlankLineModification.
    flank_lines: Dict[str, Dict[str, FlankLineModification]] = option(
        None, key='flank_line_modifications', symbol='FLANK_LINES', factory=dict, read=parse_flank_lines,
        write=lambda lines: flank_lines_as_values(lines) or None)
    # Basic rack of gear 2 (ISO 21771-1, 9.2): its own addendum, dedendum, hob
    # edge radius and tooth edge radius factors.  ``None`` (the default) uses
    # the gear 1 values above; the pressure angle and module are shared.
    driven_addendum_factor: Optional[float] = option(
        None, key='addendum_factor_a2', symbol='A2', section='gear2', label="Addendum Factor, a2",
        unit="(blank = gear 1)", flag='--addendum-2', dest='a2', group='tooth', limit='> 0',
        name="Gear 2 addendum factor a", hint="leave it blank to use the gear 1 value",
        help="addendum factor a of the basic rack of gear 2 (default: the gear 1 value). ISO 21771-1, 9.2.")
    driven_dedendum_factor: Optional[float] = option(
        None, key='dedendum_factor_d2', symbol='D2', section='gear2', label="Dedendum Factor, d2",
        unit="(blank = gear 1)", flag='--dedendum-2', dest='d2', group='tooth', limit='> 0',
        name="Gear 2 dedendum factor d", hint="leave it blank to use the gear 1 value",
        help="dedendum factor d of the basic rack of gear 2 (default: the gear 1 value). ISO 21771-1, 9.2.")
    driven_hob_edge_radius: Optional[float] = option(
        None, key='hob_edge_radius_c2', symbol='C2', section='gear2', label="Hob Edge Radius, c2",
        unit="(blank = gear 1)", flag='--hob-edge-2', dest='c2', group='tooth', limit='>= 0',
        name="Gear 2 hob edge radius factor c", hint="leave it blank to use the gear 1 value",
        help="hob edge radius factor c of the basic rack of gear 2 (default: the gear 1 value). ISO 21771-1, 9.2.")
    driven_tooth_edge_radius: Optional[float] = option(
        None, key='tooth_edge_radius_e2', symbol='E2', section='gear2', label="Tooth Edge Radius, e2",
        unit="(blank = gear 1)", flag='--tooth-edge-2', dest='e2', group='tooth', limit='>= 0',
        name="Gear 2 tooth edge radius factor e", hint="leave it blank to use the gear 1 value",
        help="tooth edge radius factor e of the basic rack of gear 2 (default: the gear 1 value). ISO 21771-1, 9.2.")
    # Limit deviations of the normal tooth thickness on the reference cylinder
    # (ISO 21771-1, 9.4), mm: upper E_sns and lower E_sni of each gear.  They
    # give the ranges of the inspection dimensions; the drawn tooth still
    # follows the backlash factor.  ``None`` (the default): no ranges.
    driver_thickness_upper: Optional[float] = option(
        None, key='thickness_upper_esns', symbol='ESNS', section='gear1_more', label="Thickness Dev., E_sns",
        unit="[mm] (blank = none)", flag='--thickness-upper', dest='esns', group='measure',
        help="upper limit deviation E_sns of the normal tooth thickness of gear 1 [mm]; gives the W and M "
             "ranges (give both limits). ISO 21771-1, 9.4.")
    driver_thickness_lower: Optional[float] = option(
        None, key='thickness_lower_esni', symbol='ESNI', section='gear1_more', label="Thickness Dev., E_sni",
        unit="[mm] (blank = none)", flag='--thickness-lower', dest='esni', group='measure',
        help="lower limit deviation E_sni of the normal tooth thickness of gear 1 [mm]; gives the W and M "
             "ranges (give both limits). ISO 21771-1, 9.4.")
    driven_thickness_upper: Optional[float] = option(
        None, key='thickness_upper_esns2', symbol='ESNS2', section='gear2_more', label="Thickness Dev., E_sns2",
        unit="[mm] (blank = none)", flag='--thickness-upper-2', dest='esns2', group='measure',
        rack="thickness deviations of gear 2",
        help="upper limit deviation E_sns of the normal tooth thickness of gear 2 [mm]; gives the W and M "
             "ranges (give both limits). ISO 21771-1, 9.4.")
    driven_thickness_lower: Optional[float] = option(
        None, key='thickness_lower_esni2', symbol='ESNI2', section='gear2_more', label="Thickness Dev., E_sni2",
        unit="[mm] (blank = none)", flag='--thickness-lower-2', dest='esni2', group='measure',
        rack="thickness deviations of gear 2",
        help="lower limit deviation E_sni of the normal tooth thickness of gear 2 [mm]; gives the W and M "
             "ranges (give both limits). ISO 21771-1, 9.4.")
    # Protuberance hob (ISO 21771-1, 8.2.1 and 9.2.1): protuberance pr and
    # machining allowance q (mm, normal to the flank) and the protuberance angle alpha_pr (deg)
    # of the rack tool.  The tool leaves pr - q of controlled undercut in the
    # root of an external rack-cut gear.  pr = 0 (the default): plain hob.  The
    # gear 2 values are ``None`` to use the gear 1 values.
    hob_protuberance: float = option(
        0.0, key='hob_protuberance_pr', symbol='PR', section='gear1_more', label="Hob Protuberance, pr",
        unit="[mm] (0 = none)", flag='--protuberance', group='hob', limit='>= 0', name="Hob protuberance pr of gear 1",
        help="protuberance pr [mm] of gear 1. ISO 21771-1, 8.2.1 and 9.2.1.")
    hob_protuberance_angle_deg: float = option(
        10.0, key='hob_protuberance_angle', symbol='ALPHA_PR', section='gear1_more', label="Protuberance Angle",
        unit="[deg] (< alpha)", flag='--protuberance-angle', group='hob', zero_is_blank=True, place=True, needs='hob',
        help="protuberance angle alpha_pr [deg] of gear 1. ISO 21771-1, 8.2.1 and 9.2.1.")
    hob_allowance: float = option(
        0.0, key='hob_allowance_q', symbol='Q', section='gear1_more', label="Grinding Allowance, q",
        unit="[mm] (<= pr)", flag='--allowance', group='hob', limit='>= 0', name="Machining allowance q of gear 1",
        help="grinding allowance q [mm] of gear 1. ISO 21771-1, 8.2.1 and 9.2.1.")
    driven_hob_protuberance: Optional[float] = option(
        None, key='hob_protuberance_pr2', symbol='PR2', section='gear2_more', label="Hob Protuberance, pr2",
        unit="(blank = gear 1)", flag='--protuberance-2', dest='protuberance2', group='hob',
        rack="hob protuberance of gear 2", limit='>= 0', name="Hob protuberance pr of gear 2",
        help="protuberance pr [mm] of gear 2 (default: the gear 1 value). ISO 21771-1, 8.2.1 and 9.2.1.")
    driven_hob_protuberance_angle_deg: Optional[float] = option(
        None, key='hob_protuberance_angle2', symbol='ALPHA_PR2', section='gear2_more', label="Protuberance Angle 2",
        unit="(blank = gear 1)", flag='--protuberance-angle-2', dest='protuberance_angle2', group='hob', place=True,
        needs='hob2', rack="hob protuberance of gear 2",
        help="protuberance angle alpha_pr [deg] of gear 2 (default: the gear 1 value). ISO 21771-1, 8.2.1 and 9.2.1.")
    driven_hob_allowance: Optional[float] = option(
        None, key='hob_allowance_q2', symbol='Q2', section='gear2_more', label="Grinding Allowance, q2",
        unit="(blank = gear 1)", flag='--allowance-2', dest='allowance2', group='hob',
        rack="hob protuberance of gear 2", limit='>= 0', name="Machining allowance q of gear 2",
        help="grinding allowance q [mm] of gear 2 (default: the gear 1 value). ISO 21771-1, 8.2.1 and 9.2.1.")
    # Tip corner chamfer (ISO 21771-1, 8.2.2): height h_K (mm, radial, so the tip
    # form diameter is d_a - 2 h_K) and the normal chamfering pressure angle
    # alpha_KP0 (deg) of the semi-topping tool that generates it.  h_K = 0 (the
    # default): no chamfer.  Gear 2 ``None`` uses the gear 1 values.
    tip_chamfer_height: float = option(
        0.0, key='tip_chamfer_hk', symbol='HK', section='gear1_more', label="Tip Chamfer, h_K", unit="[mm] (0 = none)",
        flag='--tip-chamfer', dest='chamfer', group='hob', limit='>= 0', name="Tip chamfer height h_K of gear 1",
        help="tip chamfer height h_K [mm] of gear 1. ISO 21771-1, 8.2.2.")
    tip_chamfer_angle_deg: float = option(
        30.0, key='tip_chamfer_angle', symbol='ALPHA_K', section='gear1_more', label="Chamfer Angle, alpha_KP0",
        unit="[deg] (> alpha)", flag='--tip-chamfer-angle', dest='chamfer_angle', group='hob', zero_is_blank=True,
        place=True, needs='chamfer', help="chamfering pressure angle alpha_KP0 [deg] of gear 1. ISO 21771-1, 8.2.2.")
    driven_tip_chamfer_height: Optional[float] = option(
        None, key='tip_chamfer_hk2', symbol='HK2', section='gear2_more', label="Tip Chamfer, h_K2",
        unit="(blank = gear 1)", flag='--tip-chamfer-2', dest='chamfer2', group='hob', limit='>= 0',
        name="Tip chamfer height h_K of gear 2",
        help="tip chamfer height h_K [mm] of gear 2 (default: the gear 1 value). ISO 21771-1, 8.2.2.")
    driven_tip_chamfer_angle_deg: Optional[float] = option(
        None, key='tip_chamfer_angle2', symbol='ALPHA_K2', section='gear2_more', label="Chamfer Angle 2",
        unit="(blank = gear 1)", flag='--tip-chamfer-angle-2', dest='chamfer_angle2', group='hob', place=True,
        needs='chamfer2',
        help="chamfering pressure angle alpha_KP0 [deg] of gear 2 (default: the gear 1 value). ISO 21771-1, 8.2.2.")
    # Tip and root relief (ISO 21771-1, 8.3.2): amounts C_alpha_a, C_alpha_f in mm,
    # normal to the involute in the transverse plane, growing linearly along the
    # line of action from the start diameters d_C_alpha_a, d_C_alpha_f (mm) to the tip and root
    # form diameters.  0 (the default): no relief.  Each gear has its own values,
    # since the diameters belong to one gear.
    tip_relief: float = option(
        0.0, key='tip_relief_caa', symbol='CAA', section='gear1_more', label="Tip Relief, C_alpha_a",
        unit="[mm] (0 = none)", flag='--tip-relief', group='profile', limit='>= 0',
        name="Tip relief C_alpha_a of gear 1", help="tip relief C_alpha_a [mm] of gear 1. ISO 21771-1, 8.3.2.")
    driven_tip_relief: float = option(
        0.0, key='tip_relief_caa2', symbol='CAA2', section='gear2_more', label="Tip Relief, C_alpha_a2",
        unit="[mm] (0 = none)", flag='--tip-relief-2', dest='tip_relief2', group='profile',
        rack="profile modifications of gear 2 (the rack has its own)", limit='>= 0',
        name="Tip relief C_alpha_a of gear 2", help="tip relief C_alpha_a [mm] of gear 2. ISO 21771-1, 8.3.2.")
    tip_relief_diameter: float = option(
        0.0, key='tip_relief_dca', symbol='DCA', section='gear1_more', label="Tip Relief Start, d_C_alpha_a",
        unit="[mm] diameter", flag='--tip-relief-diameter', dest='tip_relief_d', group='profile', place=True,
        needs='tip_relief', help="tip relief start diameter d_C_alpha_a [mm] of gear 1. ISO 21771-1, 8.3.2.")
    driven_tip_relief_diameter: float = option(
        0.0, key='tip_relief_dca2', symbol='DCA2', section='gear2_more', label="Tip Relief Start, d_Ca2",
        unit="[mm] diameter", flag='--tip-relief-diameter-2', dest='tip_relief_d2', group='profile', place=True,
        needs='driven_tip_relief', rack=False,
        help="tip relief start diameter d_C_alpha_a [mm] of gear 2. ISO 21771-1, 8.3.2.")
    root_relief: float = option(
        0.0, key='root_relief_caf', symbol='CAF', section='gear1_more', label="Root Relief, C_alpha_f",
        unit="[mm] (0 = none)", flag='--root-relief', group='profile', limit='>= 0',
        name="Root relief C_alpha_f of gear 1", help="root relief C_alpha_f [mm] of gear 1. ISO 21771-1, 8.3.2.")
    driven_root_relief: float = option(
        0.0, key='root_relief_caf2', symbol='CAF2', section='gear2_more', label="Root Relief, C_alpha_f2",
        unit="[mm] (0 = none)", flag='--root-relief-2', dest='root_relief2', group='profile',
        rack="profile modifications of gear 2 (the rack has its own)", limit='>= 0',
        name="Root relief C_alpha_f of gear 2", help="root relief C_alpha_f [mm] of gear 2. ISO 21771-1, 8.3.2.")
    root_relief_diameter: float = option(
        0.0, key='root_relief_dcf', symbol='DCF', section='gear1_more', label="Root Relief Start, d_C_alpha_f",
        unit="[mm] diameter", flag='--root-relief-diameter', dest='root_relief_d', group='profile', place=True,
        needs='root_relief', help="root relief start diameter d_C_alpha_f [mm] of gear 1. ISO 21771-1, 8.3.2.")
    driven_root_relief_diameter: float = option(
        0.0, key='root_relief_dcf2', symbol='DCF2', section='gear2_more', label="Root Relief Start, d_Cf2",
        unit="[mm] diameter", flag='--root-relief-diameter-2', dest='root_relief_d2', group='profile', place=True,
        needs='driven_root_relief', rack=False,
        help="root relief start diameter d_C_alpha_f [mm] of gear 2. ISO 21771-1, 8.3.2.")
    # Profile slope modification C_H_alpha (ISO 21771-1, 8.3.3) and profile crowning
    # C_alpha (8.3.4), mm, normal to the involute in the transverse plane, over the
    # whole drawn flank.  Slope: positive takes material off towards the tip (0 at
    # d_Ff, C_H_alpha at d_Fa), negative towards the root.  Crowning: parabolic in
    # the length of roll from its centre d_C_alpha (0 = middle of the flank's roll
    # length), C_alpha at the farther end.  0 (the default): no modification.  Each
    # gear has its own values.
    profile_slope: float = option(
        0.0, key='profile_slope_cha', symbol='CHA', section='gear1_more', label="Profile Slope, C_H_alpha",
        unit="[mm] (+ = tip, 0 = none)", flag='--profile-slope', group='profile',
        help="profile slope modification C_H_alpha [mm] (+ = less material towards the tip, 8.3.3) of gear 1."
             " ISO 21771-1.")
    driven_profile_slope: float = option(
        0.0, key='profile_slope_cha2', symbol='CHA2', section='gear2_more', label="Profile Slope, C_H_alpha2",
        unit="[mm] (+ = tip, 0 = none)", flag='--profile-slope-2', dest='profile_slope2', group='profile',
        rack="profile modifications of gear 2 (the rack has its own)",
        help="profile slope modification C_H_alpha [mm] (+ = less material towards the tip, 8.3.3) of gear 2."
             " ISO 21771-1.")
    profile_crowning: float = option(
        0.0, key='profile_crowning_ca', symbol='CALPHA', section='gear1_more', label="Profile Crowning, C_alpha",
        unit="[mm] (0 = none)", flag='--profile-crowning', group='profile', limit='>= 0',
        name="Profile crowning C_alpha of gear 1",
        help="profile crowning C_alpha [mm] (8.3.4) of gear 1. ISO 21771-1.")
    driven_profile_crowning: float = option(
        0.0, key='profile_crowning_ca2', symbol='CALPHA2', section='gear2_more', label="Profile Crowning, C_alpha2",
        unit="[mm] (0 = none)", flag='--profile-crowning-2', dest='profile_crowning2', group='profile',
        rack="profile modifications of gear 2 (the rack has its own)", limit='>= 0',
        name="Profile crowning C_alpha of gear 2",
        help="profile crowning C_alpha [mm] (8.3.4) of gear 2. ISO 21771-1.")
    profile_crowning_diameter: float = option(
        0.0, key='profile_crowning_dca', symbol='DCALPHA', section='gear1_more', label="Crowning Centre, d",
        unit="[mm] (0 = middle)", flag='--profile-crowning-diameter', dest='profile_crowning_d', group='profile',
        place=True, needs='profile_crowning', limit='>= 0', name="Profile crowning centre diameter of gear 1",
        hint="0 = middle of the flank",
        help="diameter of the crowning centre [mm] (0 = middle of the flank) of gear 1. ISO 21771-1.")
    driven_profile_crowning_diameter: float = option(
        0.0, key='profile_crowning_dca2', symbol='DCALPHA2', section='gear2_more', label="Crowning Centre 2, d",
        unit="[mm] (0 = middle)", flag='--profile-crowning-diameter-2', dest='profile_crowning_d2', group='profile',
        place=True, needs='driven_profile_crowning', rack=False, limit='>= 0',
        name="Profile crowning centre diameter of gear 2", hint="0 = middle of the flank",
        help="diameter of the crowning centre [mm] (0 = middle of the flank) of gear 2. ISO 21771-1.")
    # Rotational speed n1 of gear 1 in rpm (ISO 21771-1, 5.7.1), for the
    # velocities of the mesh (report only); 0 = not given.
    speed_n1: float = option(
        0.0, key='speed_n1', symbol='N1', section='gear1', label="Speed, n1", unit="[rpm] (0 = not given)",
        flag='--speed', dest='speed_n1', group='load', limit='>= 0', name="Speed n1", hint="0 = not given",
        help="rotational speed n1 of gear 1 [rpm], for the mesh velocities (ISO 21771-1, 5.7).")
    # Torque T1 on gear 1 in N m, for the contact stress (Hertz) along the path
    # of contact (report only); 0 = not given.  The contact stress also needs
    # the face width.  Material of each gear: modulus of elasticity E (MPa) and
    # Poisson's ratio (steel by default; None for gear 2 = the gear 1 value).
    torque_t1: float = option(
        0.0, key='torque_t1', symbol='T1', section='gear1', label="Torque, T1", unit="[N m] (0 = not given)",
        flag='--torque', dest='torque_t1', group='load', rack="torque (contact stress and load capacity)",
        limit='>= 0', name="Torque T1", hint="0 = not given",
        help="torque T1 on gear 1 [N m], for the Hertz contact stress along the path of contact (needs --face-width).")
    elastic_modulus: float = option(
        206000.0, key='elastic_modulus_e', symbol='YOUNG', section='gear1_more', label="Modulus of Elasticity, E",
        unit="[MPa] (steel 206000)", flag='--elastic-modulus', group='load', rack=False, zero_is_blank=True,
        place=True, limit='> 0', name="Modulus of elasticity of gear 1",
        help="modulus of elasticity of gear 1 [MPa] (default 206000, steel).")
    driven_elastic_modulus: Optional[float] = option(
        None, key='elastic_modulus_e2', symbol='YOUNG2', section='gear2_more', label="Modulus of Elasticity, E2",
        unit="[MPa] (blank = gear 1)", flag='--elastic-modulus-2', dest='elastic_modulus2', group='load', rack=False,
        place=True, limit='> 0', name="Modulus of elasticity of gear 2",
        help="modulus of elasticity of gear 2 [MPa] (default: gear 1).")
    poisson_ratio: float = option(
        0.3, key='poisson_ratio_nu', symbol='POISSON', section='gear1_more', label="Poisson's Ratio, nu",
        unit="(steel 0.3)", flag='--poisson', dest='poisson_ratio', group='load', rack=False, place=True,
        help="Poisson's ratio of gear 1 (default 0.3, steel).")
    driven_poisson_ratio: Optional[float] = option(
        None, key='poisson_ratio_nu2', symbol='POISSON2', section='gear2_more', label="Poisson's Ratio, nu2",
        unit="(blank = gear 1)", flag='--poisson-2', dest='poisson_ratio2', group='load', rack=False, place=True,
        help="Poisson's ratio of gear 2 (default: gear 1).")
    # ISO 6336 load capacity (issue #44, report only; see core/load_capacity.py):
    # load factors, material limits, life and other factors and minimum safety
    # factors.  All ``None`` (not given) by default; the report is made only when
    # one of them is given, and needs T1 and the face width.  A ``driven_`` value
    # of ``None`` is the gear 1 value.
    application_factor: Optional[float] = option(
        None, key='application_factor_ka', symbol='KA', section='rating', label="Application Factor, K_A",
        unit="(blank = 1)", flag='--ka', dest='application_factor', group='rating', limit='> 0',
        rack="load capacity values")
    dynamic_factor: Optional[float] = option(
        None, key='dynamic_factor_kv', symbol='KV', section='rating', label="Dynamic Factor, K_v", unit="(blank = 1)",
        flag='--kv', dest='dynamic_factor', group='rating', limit='> 0', rack="load capacity values")
    face_load_factor: Optional[float] = option(
        None, key='face_load_factor_khb', symbol='KHB', section='rating', label="Face Load Factor, K_H_beta",
        unit="(blank = from F_beta_y, or 1)", flag='--khb', dest='face_load_factor', group='rating', limit='> 0',
        rack="load capacity values")
    mesh_misalignment: Optional[float] = option(
        None, key='mesh_misalignment_fby', symbol='FBY', section='rating', label="Mesh Misalignment, F_beta_y",
        unit="[um] (blank = none)", flag='--fby', dest='mesh_misalignment', group='rating', limit='>= 0',
        rack="load capacity values")
    transverse_load_factor: Optional[float] = option(
        None, key='transverse_load_factor_kha', symbol='KHA', section='rating',
        label="Transverse Load Factor, K_H_alpha", unit="(blank = from f_pb, or 1)", flag='--kha',
        dest='transverse_load_factor', group='rating', limit='> 0', rack="load capacity values")
    base_pitch_deviation: Optional[float] = option(
        None, key='base_pitch_deviation_fpb', symbol='FPB', section='rating', label="Base Pitch Deviation, f_pb",
        unit="[um] (blank = none)", flag='--fpb', dest='base_pitch_deviation', group='rating', limit='>= 0',
        rack="load capacity values")
    running_in_allowance: Optional[float] = option(
        None, key='running_in_allowance_ya', symbol='YA', section='rating', label="Running-in Allowance, y_alpha",
        unit="[um] (blank = 0)", flag='--ya', dest='running_in_allowance', group='rating', limit='>= 0',
        rack="load capacity values")
    contact_limit: Optional[float] = option(
        None, key='contact_limit_shlim', symbol='SHLIM', section='rating', label="Contact Limit, sigma_Hlim1",
        unit="[MPa] (blank = none)", flag='--sigma-hlim', dest='contact_limit', group='rating', limit='> 0',
        rack="load capacity values")
    driven_contact_limit: Optional[float] = option(
        None, key='contact_limit_shlim2', symbol='SHLIM2', section='rating', label="Contact Limit, sigma_Hlim2",
        unit="[MPa] (blank = gear 1)", flag='--sigma-hlim-2', dest='driven_contact_limit', group='rating', limit='> 0',
        rack="load capacity values")
    bending_limit: Optional[float] = option(
        None, key='bending_limit_sflim', symbol='SFLIM', section='rating', label="Bending Limit, sigma_Flim1",
        unit="[MPa] (blank = none)", flag='--sigma-flim', dest='bending_limit', group='rating', limit='> 0',
        rack="load capacity values")
    driven_bending_limit: Optional[float] = option(
        None, key='bending_limit_sflim2', symbol='SFLIM2', section='rating', label="Bending Limit, sigma_Flim2",
        unit="[MPa] (blank = gear 1)", flag='--sigma-flim-2', dest='driven_bending_limit', group='rating', limit='> 0',
        rack="load capacity values")
    contact_life_factor: Optional[float] = option(
        None, key='life_factor_znt', symbol='ZNT', section='rating', label="Life Factor, Z_NT1", unit="(blank = 1)",
        flag='--znt', dest='contact_life_factor', group='rating', limit='> 0', rack="load capacity values")
    driven_contact_life_factor: Optional[float] = option(
        None, key='life_factor_znt2', symbol='ZNT2', section='rating', label="Life Factor, Z_NT2",
        unit="(blank = gear 1)", flag='--znt-2', dest='driven_contact_life_factor', group='rating', limit='> 0',
        rack="load capacity values")
    bending_life_factor: Optional[float] = option(
        None, key='life_factor_ynt', symbol='YNT', section='rating', label="Life Factor, Y_NT1", unit="(blank = 1)",
        flag='--ynt', dest='bending_life_factor', group='rating', limit='> 0', rack="load capacity values")
    driven_bending_life_factor: Optional[float] = option(
        None, key='life_factor_ynt2', symbol='YNT2', section='rating', label="Life Factor, Y_NT2",
        unit="(blank = gear 1)", flag='--ynt-2', dest='driven_bending_life_factor', group='rating', limit='> 0',
        rack="load capacity values")
    contact_other_factors: Optional[float] = option(
        None, key='other_factors_z', symbol='ZOTHER', section='rating', label="Z_L Z_v Z_R Z_W Z_X",
        unit="(product, blank = 1)", flag='--z-other', dest='contact_other_factors', group='rating', limit='> 0',
        rack="load capacity values")
    bending_other_factors: Optional[float] = option(
        None, key='other_factors_y', symbol='YOTHER', section='rating', label="Y_delta_relT Y_R_relT Y_X",
        unit="(product, blank = 1)", flag='--y-other', dest='bending_other_factors', group='rating', limit='> 0',
        rack="load capacity values")
    min_safety_contact: Optional[float] = option(
        None, key='min_safety_shmin', symbol='SHMIN', section='rating', label="Min. Safety, S_Hmin",
        unit="(blank = not checked)", flag='--sh-min', dest='min_safety_contact', group='rating', limit='> 0',
        rack="load capacity values")
    min_safety_bending: Optional[float] = option(
        None, key='min_safety_sfmin', symbol='SFMIN', section='rating', label="Min. Safety, S_Fmin",
        unit="(blank = not checked)", flag='--sf-min', dest='min_safety_bending', group='rating', limit='> 0',
        rack="load capacity values")
    # Position of gear 1 in the drawing (mm).
    center_x: float = option(
        0.0, key='x_0', symbol='X_0', section='graphics', label="Center, x_0", unit="[mm]", strict=True)
    center_y: float = option(
        0.0, key='y_0', symbol='Y_0', section='graphics', label="Center, y_0", unit="[mm]", strict=True)
    # How finely the curves are drawn: the shape tolerance, or without one the numbers of points.
    segmentation: SegmentationSettings = nested(
        item('tolerance', 0.0001, key='shape_tolerance', symbol='SHAPE_TOLERANCE', section='graphics',
            label="Shape Tolerance", unit="[mm] (blank = Seg counts)", flag='--shape-tolerance', group='output',
            read=shape_tolerance,
            help="largest shape error allowed [mm] (config.json: 0.0001); the points of every flank, root "
                 "fillet and tip chamfer are then chosen for each gear so that its spline stays within it (0 "
                 "= use the segment counts)."),
        item('involute', 15, key='seg_involute', symbol='SEG_INVOLUTE', section='graphics', label="Seg, involute",
            unit="[ea] (tolerance blank)", whole=True, required=True),
        item('edge', 15, key='seg_edge_r', symbol='SEG_EDGE_R', whole=True, required=True),
        item('root_round', 15, key='seg_root_r', symbol='SEG_ROOT_R', section='graphics', label="Seg, root_r",
            unit="[ea] (tolerance blank)", whole=True, required=True),
    )
    # Set by helical.transverse_parameters(): the values above are the
    # transverse section's (spur-equivalent) values.  Not an input.
    transverse: bool = False
    # Set by rack.make_rack_pair(): the rack tooth (rack_fit.RackTooth) that the mating-optimised root
    # of gear 1 is fitted to, in place of gear 2.  Not an input.
    mate_rack: Optional[object] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        """Validate scalar configuration values (not inside :func:`unchecked_parameters`)."""

        if _unchecked.get():
            return
        check_limits(self)
        if not 0 < self.pressure_angle_deg < 90:
            raise ValueError("Pressure angle must be between 0 and 90 degrees.")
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
        if not 0 <= self.helix_angle_deg < 45:
            raise ValueError(
                f"Helix angle must be at least 0 and less than 45 degrees (got {self.helix_angle_deg:g}); "
                "choose the hand with the helix hand."
            )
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
        for label, ratio in (("gear 1", self.poisson_ratio), ("gear 2", self.driven_poisson_ratio)):
            if ratio is not None and not 0 <= ratio < 0.5:
                raise ValueError(f"Poisson's ratio of {label} must be at least 0 and below 0.5 (got {ratio:g}).")

    def _check_herringbone(self) -> None:
        """Raise ``ValueError`` when the herringbone inputs do not fit together."""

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

        return any(one.value_in(self) is not None for one in options_of(type(self))
                   if one.group == 'rating')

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

        return flank_lines_as_values(self.flank_lines)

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
        if q > pr:
            raise ValueError(
                f"Machining allowance q of {gear} ({q:g}) must not exceed the hob protuberance "
                f"pr ({pr:g}): the finishing tool would cut into the root fillet.")
        if pr > 0 and not 0 < angle < self.pressure_angle_deg:
            raise ValueError(
                f"Protuberance angle of {gear} must be above 0 and below the pressure angle "
                f"{self.pressure_angle_deg:g} deg (got {angle:g} deg).")

    def _check_chamfer(self, gear: str, height: float, angle: float) -> None:
        # Transverse parameters carry the transverse pressure angle; the chamfering
        # angle stays a normal value, so it is checked on the given parameters only.
        if height > 0 and not self.transverse and not self.pressure_angle_deg < angle < 90:
            raise ValueError(
                f"Chamfering pressure angle alpha_KP0 of {gear} must be above the pressure "
                f"angle {self.pressure_angle_deg:g} deg and below 90 deg (got {angle:g} deg).")

    @staticmethod
    def _check_relief(gear: str, tip: float, tip_diameter: float, root: float,
                      root_diameter: float) -> None:
        for name, amount, diameter, symbol in (("Tip", tip, tip_diameter, "d_C_alpha_a"),
                                               ("Root", root, root_diameter, "d_C_alpha_f")):
            if amount > 0 and not diameter > 0:
                raise ValueError(f"{name} relief of {gear}: give the start diameter {symbol} "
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

        values = {one.symbol: one.value_in(self) for one in options_of(type(self)) if one.owner != 'shaper_cutter'}
        return {**values, "FLANK_LINES": self.flank_lines_dict()}

    @classmethod
    def from_dict(cls, params: Dict[str, object]) -> "GearPairParameters":
        """Build an instance from the legacy dictionary representation.

        The values that older dictionaries do not hold have their defaults; without a
        ``SHAPE_TOLERANCE`` the segment counts are used.
        """

        def given(one: Option) -> object:
            if one.symbol == "SHAPE_TOLERANCE":
                return params.get(one.symbol)
            return params[one.symbol] if one.required else params.get(one.symbol, one.default)

        return cls.from_options(given, cutter=False)

    @classmethod
    def from_options(cls, given: Callable[[Option], object], cutter: bool = True) -> "GearPairParameters":
        """Build an instance from what ``given(option)`` returns for every input, as a settings file,
        ``config.json`` or the window holds it.

        The shaper cutter is read (``cutter``) only when a root fillet needs it.

        Raises:
            ValueError: For a value that cannot be read or is refused.
        """

        values: Dict[str, object] = {}
        parts: Dict[str, Dict[str, object]] = {}

        def read(chosen: Callable[[Option], bool]) -> None:
            for one in filter(chosen, options_of(cls)):
                into = parts.setdefault(one.owner, {}) if one.owner else values
                into[one.name_of_field] = one.value_from(given(one))

        read(lambda one: one.owner != 'shaper_cutter')
        if cutter and 'shaper_trochoid' in (values['root_fillet_method'], values['driven_fillet_method']):
            read(lambda one: one.owner == 'shaper_cutter')
        return cls(**values, **{name: PARTS[name](**own) for name, own in parts.items()})


# The dataclasses inside GearPairParameters, by their field.
PARTS = {'driver': GearSpec, 'driven': GearSpec, 'segmentation': SegmentationSettings,
         'shaper_cutter': ShaperCutterParameters}
PAIR_OPTIONS = options_of(GearPairParameters)
# Inputs of the ISO 6336 load capacity report; all ``None`` (not given) by
# default, and the report is made only when one of them is given.
RATING_OPTIONS = tuple(one for one in PAIR_OPTIONS if one.group == 'rating')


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

