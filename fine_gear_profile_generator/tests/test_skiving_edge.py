"""The skiving cutter's edge is the largest one that does not cut too deep (issue #141).

``test_tool_shapes`` rolls the drawn gear over the edge: nothing is cut away, and the flanks are
cut.  An edge trimmed back further than it must be passes that.  Here it is the other way round: each
point of the edge in the exported DXF file is carried through the whole cut and compared with the drawn
tooth space.  It must not get into the drawn teeth, and it must touch them once; a point
that stays clear of them could stand out further.  Nothing of the product's own solution is used: only the
DXF file, the dimensions printed with it and the motion of the two axes.
"""

import os
import tempfile
import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from fine_gear_profile_generator.core.models import (GearSpec, ShaperCutterParameters, SkivingCutterParameters,
                                                     Spline)
from fine_gear_profile_generator.io import tool_exporter
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.tests.test_tool_shapes import (HELICAL, RING_MODS, SHAPE, Region, joined, pair,
                                                                read_chain, turned)

# The cutter turns by this much (rad) to either side of the common perpendicular.
SPAN = 0.6


def drawn_edge(path, tool):
    """The edge ``(u, v)`` of the DXF file in its rake face, from one end to the other."""

    parts = [p for p in read_chain(path, ("TOOL_CUTTING",)) if p[:, 0].max() < tool.value("edge_width_mm")]
    return joined(parts, (-1e3, 0))


def drawn_side(gear, count=200):
    """One side (+y) of the drawn tooth space from its middle to the tip round: each curve of the drawn
    tooth as the DXF and STEP files hold it, a spline as the cubic through its points with its end tangents."""

    parts = []
    for seg in gear.profile.segments:
        if seg.role not in ("bottom_land", "root_fillet", "flank", "tip_chamfer"):
            continue
        points = np.asarray(seg.points(count), dtype=float)
        if isinstance(seg.curve, Spline):
            s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(points, axis=0).T))])
            points = CubicSpline(s, points, bc_type=((1, np.asarray(seg.start_tangent, dtype=float)),
                                                     (1, np.asarray(seg.end_tangent, dtype=float))))(
                np.linspace(0.0, s[-1], count))
        if gear.internal:    # drawn about the middle of a ring tooth: about the middle of a space
            points = turned(points, np.pi / gear.teeth)
        points = points[points[:, 1] >= -1e-12]
        angle = np.arctan2(points[:, 1], points[:, 0])
        points = points[angle <= np.pi / gear.teeth + 1e-12]
        if len(points) > 1:
            parts.append(points if points[0, 1] < points[-1, 1] else points[::-1])
    return np.vstack(sorted(parts, key=lambda part: part[0, 1]))


class DrawnSpace:
    """The drawn tooth space, without the tip round (which no cutter makes), closed outside the gear."""

    def __init__(self, gear):
        points = drawn_side(gear)
        self.way = -1.0 if gear.internal else 1.0
        self.end = float(np.max(self.way * np.hypot(*points.T)))
        # The outline runs on straight to the gear's outside.
        side = np.vstack([points, points[-1] + [self.way * 3.0, 0.0]])
        self.region = Region(np.vstack([side[::-1] * [1, -1], side]), step=0.02)

    def height(self, at):
        """Distance (mm) below the end of the drawn flank (or chamfer) at the gear's tip."""

        return self.end - self.way * np.hypot(*at.T)

    def material(self, at):
        """How far (mm) points are in the drawn teeth (< 0: clear of them); beyond the tip there is nothing to cut."""

        return np.where(self.height(at) > 0, -self.region.depth(at), -1.0)


def motion(tool):
    """``f(edge, turn)``: points ``(u, v)`` of the rake face, each at its turn of the cutter, in the gear's section.

    The feed carries the cutter along the gear's helix, so a point at the height z cuts what the point
    turned back along the helix cuts in the section z = 0.
    """

    value, gear = tool.value, tool.gear
    ring = gear.internal
    r0 = value("reference_diameter_mm") / 2
    beta0 = np.deg2rad(value("helix_angle_deg")) * (-1 if value("hand") == "left" else 1)
    beta = gear.helix_angle * (-1 if gear.hand == "left" else 1)
    out = np.array([1.0 if ring else -1.0, 0.0, 0.0])
    line = np.cos(beta0) * np.array([0, 0, 1.0]) + np.sin(beta0) * np.cross([0, 0, 1.0], out)
    rake = np.deg2rad(value("rake_angle_deg"))
    up = np.cos(rake) * out + np.sin(rake) * line
    across = np.cross(up, np.cos(rake) * line - np.sin(rake) * out)
    cross = beta0 - beta if ring else -(beta0 + beta)
    c, s = np.cos(cross), np.sin(cross)
    lead = np.tan(beta) / gear.reference_radius
    ratio = tool.teeth / gear.teeth * (1 if ring else -1)

    def to_gear(edge, turn):
        p = r0 * out + edge[:, :1] * across + edge[:, 1:] * up
        p[:, :2] = turned(p[:, :2], turn)
        x, y, z = p[:, 0] + value("centre_distance_mm"), c * p[:, 1] - s * p[:, 2], s * p[:, 1] + c * p[:, 2]
        return turned(np.column_stack([x, y]), -(ratio * turn + lead * z))

    return to_gear


def deepest(space, to_gear, edge, count=481):
    """For each point of the edge how far (mm) it gets into the drawn teeth over the cut (< 0: it stays
    clear by that much), and its place in the gear's section then."""

    best, at = np.full(len(edge), -np.inf), np.zeros(len(edge))
    step = 2 * SPAN / (count - 1)
    for turn in np.linspace(-SPAN, SPAN, count):
        found = space.material(to_gear(edge, np.full(len(edge), turn)))
        better = found > best
        best[better], at[better] = found[better], turn
    for _ in range(5):
        middle = at.copy()
        for k in np.linspace(-1, 1, 21):
            turns = middle + k * step
            found = space.material(to_gear(edge, turns))
            better = found > best
            best[better], at[better] = found[better], turns[better]
        step /= 8
    return best, to_gear(edge, at)


@split_cases
class TheEdgeIsTheLargestSoundOne(unittest.TestCase):

    RING = {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(25),
            "driven": GearSpec(-60, 0.0)}
    SHAPER = {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(20)}
    CASES = {
        # The gear of issue #141: another program's edge was trimmed back up to 2 um too far near its tip.
        "issue_141": ({"backlash_factor": 0.0, **HELICAL}, None),
        "spur": ({}, None),
        "undercut": ({"driver": GearSpec(10, 0.0), "driven": GearSpec(25, 0.3)}, None),
        "chamfer": ({"tip_chamfer_height": 0.2, "hob_protuberance": 0.1}, None),
        "helical_ring_rake": ({**RING, **HELICAL}, SkivingCutterParameters(25, 25.0, 8.0, 6.0, 0.1)),
        "modified_ring": ({**RING, **RING_MODS, "driven_tip_chamfer_height": 0.2}, None),
        # The corner at the tip of the edge is just about to disappear: the edge of one gear swung there
        # by 5 to 11 um (found with issue #140).
        "corner_goes_spur": (SHAPER, SkivingCutterParameters(20, profile_shift=0.03)),
        "corner_goes_helical": ({**SHAPER, **HELICAL}, SkivingCutterParameters(20, profile_shift=-0.09)),
        "corner_goes_ring": (RING, SkivingCutterParameters(20, profile_shift=-0.03)),
    }

    def cutters(self, case):
        """Each skiving cutter of the pair: its drawn space, its motion and its edge as exported."""

        values, given = self.CASES[case]
        params, result = pair(**values)
        with tempfile.TemporaryDirectory() as folder:
            found = tool_exporter.export_tools(folder, params, result, "t", given)
            for tool in found.tools:
                if tool.kind == "skiving":
                    number = 1 if tool.gear.label == "Gear 1" else 2
                    edge = drawn_edge(os.path.join(folder, f"t_gear{number}_skiving.dxf"), tool)
                    yield number, DrawnSpace(tool.gear), motion(tool), edge[::3]

    @for_cases(*CASES)
    def test_every_point_touches_the_drawn_gear_and_none_cuts_into_it(self, case):
        gears = []
        for number, space, to_gear, edge in self.cutters(case):
            gears.append(number)
            with self.subTest(gear=number):
                into, at = deepest(space, to_gear, edge)
                self.assertLess(into.max(), SHAPE)
                # Past the gear's tip the edge cuts air.
                cuts = space.height(at) > 1e-3
                self.assertGreater(np.count_nonzero(cuts), 0.7 * len(edge))
                self.assertGreater(into[cuts].min(), -SHAPE)
        self.assertEqual(gears, [1, 2])

    def test_an_edge_trimmed_too_far_or_too_little_is_noticed(self):
        """The same comparison with the corner at the tip of the edge moved by 0.5 um."""

        _, space, to_gear, edge = next(self.cutters("issue_141"))
        corner = edge[:, 1] > edge[:, 1].max() - 0.05
        self.assertGreater(np.count_nonzero(corner), 5)
        for moved in (-5e-4, 5e-4):
            into = deepest(space, to_gear, edge[corner] + [0.0, moved])[0]
            self.assertAlmostEqual(into.max() if moved > 0 else into.min(), moved, delta=SHAPE)
