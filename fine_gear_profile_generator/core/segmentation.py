"""Shape error of the drawn tooth, and point counts chosen from an allowed error.

The flank, the root fillet and a tip chamfer are written as splines through a
number of points of the exact curve (:class:`.models.SegmentationSettings`);
arcs (tip round, root circle, a mating-optimised fillet) are exact.  How far a
spline strays from the exact curve between its points depends on the number of
points, on the length of the curve and on how fast its curvature changes, so a
fixed count gives a large gear a larger error than a small one.

This module measures that error and, given an allowed shape error
(``SegmentationSettings.tolerance``, mm), picks for each gear the smallest
counts that keep every spline within it.

How the error is measured (FGPG's choice, no standard covers it): the exact
curve is the same curve drawn with :data:`REFERENCE_POINTS` points (its
points lie on the exact curve; the chords between them leave it by much less
than :data:`~.models.MIN_SHAPE_TOLERANCE`).  The spline is read the way the
output files are read:

* DXF: a spline through fit points, its control points as CAD builds them
  (``ezdxf.math.fit_points_to_cad_cv``, with the end tangents written in the file,
  or estimated when it holds none, as with the segment counts);
* STEP: a cubic spline through the points by chord length with the exact end
  tangents, as :func:`.cad.occ_outline.segment_edge` builds it
  (``GeomAPI_Interpolate``).

The error of a curve is the larger of the two readings: the largest distance
from the spline to the exact outline.  With a tolerance the DXF draws the same
curves as the STEP model (:func:`use_outline_curves`), and the error falls with
about the fourth power of the number of points.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from .models import GearPairParameters, SegmentationSettings, Spline

# Points of the curves the drawn ones are measured against, and the points the
# exact curve is followed by between two of them.
REFERENCE_POINTS = 1000
REFERENCE_REFINE = 8
# Fewest and most points the counts are chosen from.
MIN_POINTS = 5
MAX_POINTS = 2000
# Counts are aimed at this fraction of the tolerance, so that one more round is
# rarely needed; then raised until every curve is within the tolerance.
AIM = 0.7
MAX_ROUNDS = 8
# Points evaluated on each span of a spline when it is measured (at least MIN_SAMPLES).
SAMPLES_PER_SPAN = 32
MIN_SAMPLES = 400

# Which count draws a curve of each role (ISO 21771-1 terms, see core.outline).
# A ring is drawn through its complement: its root ("root_fillet") and the
# complement's fillet ("tip_round") both come from the fillet count.
ROLE_COUNT = {"flank": "involute", "root_fillet": "root_round", "tip_round": "root_round",
              "tip_chamfer": "edge"}
COUNT_LABELS = {"involute": "flank", "root_round": "root fillet", "edge": "tip chamfer"}
ROLE_LABELS = {"flank": "flank", "root_fillet": "root fillet", "tip_round": "tip curve",
               "tip_chamfer": "tip chamfer"}


@dataclass
class ShapeAccuracy:
    """Largest shape error (mm) of the drawn tooth of one gear.

    Attributes:
        counts: The point counts the tooth was drawn with.
        deviation: Largest error by role of the curve (``flank``,
            ``root_fillet``, ``tip_round``, ``tip_chamfer``); arcs are exact
            and are not listed.
        tolerance: The allowed error, if the counts were chosen from it.
        met: Every curve is within the tolerance (always True without one).
    """

    counts: SegmentationSettings
    deviation: Dict[str, float] = field(default_factory=dict)
    tolerance: Optional[float] = None
    met: bool = True

    @property
    def max_deviation(self) -> float:
        return max(self.deviation.values(), default=0.0)

    def used_counts(self) -> Dict[str, int]:
        """The counts that drew a curve of this tooth, by count name."""
        used = {ROLE_COUNT[role] for role in self.deviation}
        return {name: getattr(self.counts, name) for name in COUNT_LABELS if name in used}

    def lines(self) -> List[str]:
        """Report lines (English, like the rest of the report)."""
        counts = ", ".join(f"{COUNT_LABELS[name]} {n}" for name, n in self.used_counts().items())
        roles = ", ".join(f"{ROLE_LABELS.get(role, role)} {value:.6f}"
                          for role, value in self.deviation.items())
        if self.tolerance is None:
            head = f"shape error max {self.max_deviation:.6f} mm with the segment counts"
        else:
            verdict = "within" if self.met else "NOT within"
            head = (f"shape error max {self.max_deviation:.6f} mm, {verdict} the tolerance "
                    f"{self.tolerance:g} mm")
        lines = [head + (f" ({roles})" if roles else " (all curves are exact arcs)")]
        if counts:
            lines.append(f"points per curve: {counts}")
        if not self.met:
            lines.append(f"the tolerance needs more than {MAX_POINTS} points on a curve; "
                         "the curve is drawn with that many")
        return lines

    def to_dict(self) -> Dict[str, object]:
        return {
            "tolerance_mm": self.tolerance,
            "max_deviation_mm": self.max_deviation,
            "deviation_mm": dict(self.deviation),
            "points": self.used_counts(),
            "within_tolerance": self.met,
        }


# --- distances --------------------------------------------------------------

class _Exact:
    """The outline of one pitch drawn with :data:`REFERENCE_POINTS` points per
    curve, as polylines by role, for distances to the exact outline (``right_only``: of
    its right half, whose mirror image the left half is)."""

    def __init__(self, profile, right_only: bool = False) -> None:
        self.roles: List[Optional[str]] = []
        points, owner = [], []
        for seg in profile.segments:
            if right_only and seg.side == "left":
                continue
            curve = _distinct(seg.points(REFERENCE_POINTS * REFERENCE_REFINE))
            if isinstance(seg.curve, Spline) and len(curve) >= 4:
                # Between its many points the curve is followed by the cubic spline
                # through them (its own error is far below MIN_SHAPE_TOLERANCE).
                s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(curve, axis=0).T))])
                curve = CubicSpline(s, curve)(np.linspace(0.0, s[-1], REFERENCE_REFINE * (len(curve) - 1) + 1))
            if len(curve) < 2:
                continue
            # Only the curves drawn as splines take a share of the error.
            counted = seg.role in ROLE_COUNT and isinstance(seg.curve, Spline)
            self.roles.append(seg.role if counted else None)
            points.append(curve)
            owner.append(np.full(len(curve), len(self.roles) - 1))
        self.points = np.vstack(points)
        self.owner = np.concatenate(owner)
        self.tree = cKDTree(self.points)
        counted = np.array([self.roles[k] is not None for k in self.owner])
        self.counted_index = np.flatnonzero(counted)
        self.counted_tree = cKDTree(self.points[counted]) if counted.any() else None

    @classmethod
    def of_points(cls, points: np.ndarray) -> "_Exact":
        """One curve given by many points."""
        out = cls.__new__(cls)
        out.points, out.tree = points, cKDTree(points)
        return out

    def _distance(self, points: np.ndarray, nearest: np.ndarray) -> np.ndarray:
        """Distance to the outline next to its vertex ``nearest``.  The curves run head to
        tail, so two spans either side also cover a join (one point held by both curves)."""
        best = np.full(len(points), np.inf)
        for offset in (-2, -1, 0, 1):
            i = np.clip(nearest + offset, 0, len(self.points) - 2)
            a, b = self.points[i], self.points[i + 1]
            ab = b - a
            t = np.clip(np.einsum("ij,ij->i", points - a, ab)
                        / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300), 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(a + t[:, None] * ab - points).T))
        return best

    def distance(self, points: np.ndarray) -> np.ndarray:
        """Distance of each of ``points`` to the exact outline."""
        return self._distance(points, self.tree.query(points)[1])

    def distances(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Distance of each of ``points`` to the exact outline, and the index (in
        ``roles``) of the nearest curve drawn as a spline (-1 if none)."""
        _, nearest = self.tree.query(points)
        d = self._distance(points, nearest)
        if self.counted_tree is None:
            return d, np.full(len(points), -1)
        _, k = self.counted_tree.query(points)
        return d, self.owner[self.counted_index[k]]


def _distinct(points: np.ndarray) -> np.ndarray:
    keep = np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 1e-12])
    return points[keep]


def _samples(count: int) -> int:
    return max(SAMPLES_PER_SPAN * (count - 1), MIN_SAMPLES)


def dxf_reading(points: np.ndarray, tangents=None) -> np.ndarray:
    """Points along the spline a CAD program draws through the DXF fit points
    (with the end tangents written in the file, if any).  Two points with their end
    tangents are a cubic curve too, two points alone a straight line."""
    from ezdxf.math import fit_points_to_cad_cv

    if len(points) < (3 if tangents is None else 2):
        return points
    spline = fit_points_to_cad_cv([(float(x), float(y), 0.0) for x, y in points],
                                  tangents=None if tangents is None else
                                  [(float(t[0]), float(t[1]), 0.0) for t in tangents])
    return np.array([(v.x, v.y) for v in spline.approximate(_samples(len(points)))])


def step_reading(points: np.ndarray, start_tangent, end_tangent) -> np.ndarray:
    """Points along the interpolating spline of the STEP model (chord length, exact end tangents);
    through two points it is one cubic curve."""
    if len(points) < 2:
        return points
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    spline = CubicSpline(s, points, bc_type=((1, np.asarray(start_tangent, dtype=float)),
                                             (1, np.asarray(end_tangent, dtype=float))))
    return spline(np.linspace(0.0, s[-1], _samples(len(points))))


def use_outline_curves(profile) -> None:
    """Draw the DXF ``elements`` of ``profile`` from its outline chain (``segments``), as the
    STEP model does: the root fillet and the flank as splines of their own, a relieved
    flank split where its relief starts, each spline with its exact end tangents.

    One spline through the fillet and the flank cannot follow the jump of the curvature
    where they join, nor the corner where a relief starts: its error there falls only
    with the second or first power of the number of points.  Curves drawn on their own
    still meet tangentially, since both have the exact tangent there."""
    for seg in profile.segments:
        if isinstance(seg.curve, Spline):
            seg.curve.start_tangent = (float(seg.start_tangent[0]), float(seg.start_tangent[1]))
            seg.curve.end_tangent = (float(seg.end_tangent[0]), float(seg.end_tangent[1]))
    profile.elements = [seg.curve for seg in profile.segments]


def profile_deviation(profile, exact) -> Dict[str, float]:
    """Largest distance (mm) from the splines of ``profile`` to the exact outline, by
    role of the nearest curve (:data:`ROLE_COUNT`), as read from the DXF (its
    ``elements``) and from the STEP model (its ``segments``).  ``exact`` is the
    same tooth drawn with :data:`REFERENCE_POINTS` points (or an :class:`_Exact`)."""
    exact = exact if isinstance(exact, _Exact) else _Exact(exact)
    out: Dict[str, float] = {}

    def note(role, distance):
        out[role] = max(out.get(role, 0.0), float(distance.max()))

    # Curves of the outline chain: the left half is the mirror image of the right one.
    chain = {id(seg.curve) for seg in profile.segments}
    for seg in profile.segments:
        if not isinstance(seg.curve, Spline) or seg.side == "left" or seg.role not in ROLE_COUNT:
            continue
        points = _distinct(np.asarray(seg.curve.vertices, dtype=float))
        ends = (seg.start_tangent, seg.end_tangent)
        note(seg.role, exact.distance(step_reading(points, *ends)))
        if any(element is seg.curve for element in profile.elements):
            note(seg.role, exact.distance(dxf_reading(points, ends)))
    # Splines through several curves of the chain: their points take the role of the
    # nearest exact curve.
    for element in profile.elements:
        if isinstance(element, Spline) and id(element) not in chain:
            points = dxf_reading(_distinct(np.asarray(element.vertices, dtype=float)))
            d, index = exact.distances(points)
            for k in np.unique(index[index >= 0]):
                note(exact.roles[k], d[index == k])
    return {role: out[role] for role in ROLE_LABELS if role in out}


# --- choosing the counts ----------------------------------------------------

def _counts(params: GearPairParameters, **counts) -> GearPairParameters:
    seg = params.segmentation
    return replace(params, segmentation=SegmentationSettings(
        involute=counts.get("involute", seg.involute), edge=counts.get("edge", seg.edge),
        root_round=counts.get("root_round", seg.root_round), tolerance=seg.tolerance))


def _by_count(deviation: Dict[str, float]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for role, value in deviation.items():
        name = ROLE_COUNT[role]
        out[name] = max(out.get(name, 0.0), value)
    return out


def _reference(params: GearPairParameters, gear_type: str, end_mill: bool = False):
    """The tooth drawn with many points (``end_mill``: with the check of the end mill, which takes long)."""
    from .geometry_generator import generate_tooth_profile
    from .tooth_setup import resolve_tooth

    # The edge count draws only a tip chamfer (and, at 100 points or more, the
    # ring a pinion's mating-optimised fillet is fitted to): keep it otherwise.
    chamfer = resolve_tooth(params, gear_type).chamfer is not None
    return generate_tooth_profile(_counts(params, involute=REFERENCE_POINTS, root_round=REFERENCE_POINTS,
                                          **({"edge": REFERENCE_POINTS} if chamfer else {})), gear_type,
                                  end_mill=end_mill)[0]


def measure(params: GearPairParameters, gear_type: str, profile) -> ShapeAccuracy:
    """Shape error of ``profile``, drawn for ``gear_type`` with ``params``' counts."""
    from .tooth_setup import reuse_mating_fillets

    with reuse_mating_fillets():
        deviation = profile_deviation(profile, _reference(params, gear_type))
    return ShapeAccuracy(counts=replace(params.segmentation, tolerance=None), deviation=deviation)


def fit(params: GearPairParameters, gear_type: str):
    """Draw ``gear_type`` with the fewest points that keep every spline within
    ``params.segmentation.tolerance`` of the exact curve.

    Returns the result of :func:`.geometry_generator.generate_tooth_profile`;
    the profile's ``shape_accuracy`` holds the counts and the errors.
    """
    from .geometry_generator import generate_tooth_profile
    from .tooth_setup import reuse_mating_fillets

    tolerance = params.segmentation.tolerance
    if tolerance is None:
        raise ValueError("No shape tolerance is given.")
    counts = {"involute": 16, "root_round": 16, "edge": max(params.segmentation.edge, MIN_POINTS)}
    def draw():
        drawn = generate_tooth_profile(_counts(params, **counts), gear_type, end_mill=False)
        use_outline_curves(drawn[0])
        return drawn, profile_deviation(drawn[0], exact)

    with reuse_mating_fillets():
        reference = _reference(params, gear_type, end_mill=True)
        exact = _Exact(reference, right_only=True)
        for round_ in range(MAX_ROUNDS):
            drawn, deviation = draw()
            errors = _by_count(deviation)
            changed = False
            for name, error in errors.items():
                if round_ > 0 and error <= tolerance:
                    continue  # after the first estimate, only raise
                n = counts[name]
                ratio = max(error, 1e-300) / (AIM * tolerance)
                wanted = math.ceil(n * ratio ** 0.25)
                if round_ > 0:
                    wanted = max(wanted, n + 1)
                wanted = int(min(MAX_POINTS, max(MIN_POINTS, wanted)))
                if wanted != n:
                    counts[name], changed = wanted, True
            if not changed:
                break
        else:
            drawn, deviation = draw()
    if params.mating_tool_radius > 0:
        # The end mill's check and passes follow the drawn points by straight chords, so
        # they are those of the tooth drawn with many points.
        drawn[0].tool_access, drawn[0].tool_path = reference.tool_access, reference.tool_path
        drawn[0].notes = list(reference.notes)
    met = all(value <= tolerance for value in deviation.values())
    drawn[0].shape_accuracy = ShapeAccuracy(
        counts=SegmentationSettings(involute=counts["involute"], edge=counts["edge"],
                                    root_round=counts["root_round"]),
        deviation=deviation, tolerance=tolerance, met=met)
    return drawn


def exact_curves(params: GearPairParameters, gear_type: str, count: int = 400) -> List[np.ndarray]:
    """The curves of one pitch of ``gear_type`` (the outline chain), ``count`` points each,
    evenly along each curve, from the tooth drawn with :data:`REFERENCE_POINTS` points."""
    from .tooth_setup import reuse_mating_fillets

    with reuse_mating_fillets():
        profile = _reference(params, gear_type)
    curves = []
    for seg in profile.segments:
        points = _distinct(seg.points(count))
        if isinstance(seg.curve, Spline) and len(points) > 3:
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
            points = CubicSpline(s, points)(np.linspace(0.0, s[-1], count))
        if len(points) > 1:
            curves.append(points)
    return curves


def fit_curve(points: np.ndarray, tolerance: float
              ) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """The fewest points of a smooth curve whose DXF spline stays within ``tolerance`` (mm).

    ``points``: many points along the exact curve.  Returns the points chosen, evenly along
    its length, and its unit tangents at both ends.
    """
    points = _distinct(np.asarray(points, dtype=float))
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
    curve = CubicSpline(s, points)
    ends = curve(s[[0, -1]], 1)
    tangents = (ends[0] / np.hypot(*ends[0]), ends[1] / np.hypot(*ends[1]))
    fine = curve(np.linspace(0.0, s[-1], REFERENCE_REFINE * REFERENCE_POINTS))
    exact = _Exact.of_points(fine)
    n = MIN_POINTS
    while True:
        chosen = curve(np.linspace(0.0, s[-1], n))
        chosen[0], chosen[-1] = points[0], points[-1]
        error = float(exact.distance(dxf_reading(chosen, tangents)).max())
        if error <= tolerance or n >= MAX_POINTS:
            return chosen, tangents
        n = min(MAX_POINTS, max(n + 1, math.ceil(n * (error / (AIM * tolerance)) ** 0.25)))


def pair_accuracy(result) -> Tuple[Optional[ShapeAccuracy], Optional[ShapeAccuracy]]:
    """Shape error of both gears of a generated pair (``gear_core.generate_gear_pair``).

    With a shape tolerance the counts were chosen for it and the errors are
    already known; else they are measured now (the tooth is drawn once more
    with many points) and kept on the profile.
    """
    from .models import StructuredToothProfile

    out = []
    for gear_type, gear in (("driver", result.gear1), ("driven", result.gear2)):
        if (gear.shape_accuracy is None and isinstance(gear.profile, StructuredToothProfile)
                and result.section is not None):
            gear.profile.shape_accuracy = measure(result.section, gear_type, gear.profile)
        out.append(gear.shape_accuracy)
    return out[0], out[1]
