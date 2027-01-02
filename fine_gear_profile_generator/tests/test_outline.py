"""The tooth outline as an oriented chain of curves (core.outline), for 3D work."""

import unittest
from dataclasses import replace

import numpy as np

from fine_gear_profile_generator.core import gear_core, outline
from fine_gear_profile_generator.core.models import (Arc, SegmentationSettings, ShaperCutterParameters,
                                                     Spline)
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = with_counts(get_default_gear_pair_parameters())
SHAPER = ShaperCutterParameters()


def _internal(params):
    return replace(params, driven=replace(params.driven, teeth=-60))


CASES = {
    "rack": BASE,
    "shaper": replace(BASE, root_fillet_method="shaper_trochoid", shaper_cutter=SHAPER),
    "mating": replace(BASE, root_fillet_method="mating_optimized"),
    "helical": replace(BASE, helix_angle_deg=15, face_width=10),
    "internal rack": _internal(BASE),
    "internal shaper": _internal(replace(BASE, root_fillet_method="shaper_trochoid",
                                         shaper_cutter=SHAPER)),
    "internal mating": _internal(replace(BASE, root_fillet_method="mating_optimized")),
    "tip and root relief": replace(BASE, tip_relief=0.01, tip_relief_diameter=19.6,
                                   root_relief=0.01, root_relief_diameter=17.4),
    "tip relief": replace(BASE, tip_relief=0.01, tip_relief_diameter=19.6),
    "slope and crowning": replace(BASE, profile_slope=0.003, profile_crowning=0.005),
    "protuberance": replace(BASE, hob_protuberance=0.05, hob_allowance=0.02),
    "tip chamfer": replace(BASE, tip_chamfer_height=0.1),
    "undercut z8": replace(BASE, driver=replace(BASE.driver, teeth=8, profile_shift=0.0)),
    "sharp tip edge": replace(BASE, tooth_edge_radius=0.0),
}


def _angle_deg(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def _polar(point):
    return float(np.arctan2(point[1], point[0]))


class PitchChainTests(unittest.TestCase):

    def setUp(self):
        self.results = {name: gear_core.generate_gear_pair(p) for name, p in CASES.items()}

    def gears(self):
        for name, result in self.results.items():
            for gear in (result.gear1, result.gear2):
                yield name, gear

    def test_head_to_tail_over_one_pitch(self):
        for name, gear in self.gears():
            with self.subTest(name, teeth=gear.teeth):
                chain = gear.profile.segments
                self.assertLess(outline.chain_gap(chain), 1e-9)
                half = gear.pitch_angle / 2
                self.assertAlmostEqual(_polar(chain[0].start), -half, places=9)
                self.assertAlmostEqual(_polar(chain[-1].end), half, places=9)

    def test_same_outline_as_the_dxf_elements(self):
        # Every point of the chain lies on the outline drawn for the DXF.
        for name, gear in self.gears():
            with self.subTest(name, teeth=gear.teeth):
                drawn = np.vstack([np.asarray(e.vertices) for e in gear.profile.elements
                                   if isinstance(e, Spline)])
                for seg in gear.profile.segments:
                    if isinstance(seg.curve, Spline):
                        pts = seg.points()
                        dist = np.min(np.hypot(pts[:, None, 0] - drawn[None, :, 0],
                                               pts[:, None, 1] - drawn[None, :, 1]), axis=1)
                        self.assertLess(float(dist.max()), 1e-9)

    def test_left_half_mirrors_right_half(self):
        for name, gear in self.gears():
            with self.subTest(name, teeth=gear.teeth):
                chain = gear.profile.segments
                lefts = [s for s in chain if s.side == "left"]
                rights = [s for s in chain if s.side == "right"]
                self.assertEqual([s.role for s in lefts], [s.role for s in reversed(rights)])
                for left, right in zip(lefts, reversed(rights), strict=True):
                    np.testing.assert_allclose(left.start * [1, -1], right.end, atol=1e-12)

    def test_roles_from_root_to_tip(self):
        order = {role: k for k, role in enumerate(outline.ROLES)}
        for name, gear in self.gears():
            with self.subTest(name, teeth=gear.teeth):
                right = [s.role for s in gear.profile.segments if s.side != "left"]
                self.assertIn("flank", right)
                ranks = [order[r] for r in right]
                if gear.profile.internal:
                    # The ring's tip is where the drawn complement has its root.
                    ranks = [-k for k in ranks]
                self.assertEqual(ranks, sorted(ranks))

    def test_internal_gear_roles_are_the_rings(self):
        ring = self.results["internal rack"].gear2.profile
        self.assertTrue(ring.internal)
        radius = {s.role: float(np.hypot(*s.start)) for s in ring.segments}
        self.assertLess(radius["top_land"], radius["bottom_land"])  # ring tip is inside
        pinion = self.results["internal rack"].gear1.profile
        self.assertFalse(pinion.internal)

    def test_tangents_match_the_curves(self):
        # With many points the cubic through them gives the tangents closely, so
        # the exact and inherited tangents can be checked against it.
        dense = SegmentationSettings(400, 400, 400)
        for name, params in CASES.items():
            result = gear_core.generate_gear_pair(replace(params, segmentation=dense))
            for gear in (result.gear1, result.gear2):
                for seg in gear.profile.segments:
                    if not isinstance(seg.curve, Spline):
                        continue
                    with self.subTest(name, teeth=gear.teeth, role=seg.role, side=seg.side):
                        start, end = outline.points_tangents(seg.curve.vertices)
                        self.assertLess(_angle_deg(start, seg.start_tangent), 0.05)
                        self.assertLess(_angle_deg(end, seg.end_tangent), 0.05)

    def _flags(self, name, gear=1):
        result = self.results[name]
        chain = (result.gear1 if gear == 1 else result.gear2).profile.segments
        right = [s for s in chain if s.side == "right"]
        return {s.role: s.smooth for s in right}, right

    def test_smooth_joins(self):
        flags, _ = self._flags("rack")
        self.assertEqual(flags, {"root_fillet": True, "flank": True, "tip_round": True, "top_land": True})
        flags, _ = self._flags("mating")
        self.assertTrue(flags["flank"])  # the fillet arc is tangent to the involute
        flags, _ = self._flags("tip relief")
        self.assertTrue(flags["root_fillet"])

    def test_corners(self):
        for name in ("undercut z8", "protuberance"):
            flags, _ = self._flags(name)
            self.assertFalse(flags["flank"], name)  # the fillet cuts into the involute
        flags, right = self._flags("tip chamfer")
        self.assertFalse(flags["tip_chamfer"])
        flags, right = self._flags("sharp tip edge")
        self.assertFalse(flags["top_land"])
        # A relief starts with a corner in the flank; the fillet is tangent to the modified flank.
        _, right = self._flags("tip and root relief")
        flanks = [s for s in right if s.role == "flank"]
        self.assertEqual(len(flanks), 3)
        self.assertEqual([s.smooth for s in flanks], [True, False, False])
        _, right = self._flags("slope and crowning")
        self.assertTrue([s for s in right if s.role == "flank"][0].smooth)


class GearOutlineTests(unittest.TestCase):

    def test_external_gear_is_one_closed_loop(self):
        result = gear_core.generate_gear_pair(BASE)
        for gear in (result.gear1, result.gear2):
            shape = outline.gear_outline(gear.profile, gear.teeth, gear.pitch_angle)
            self.assertEqual(shape.holes, [])
            loop = shape.outer
            self.assertLess(outline.chain_gap(loop, closed=True), 1e-9)
            # The top lands of neighbouring pitches are one arc each.
            self.assertEqual(sum(s.role == "top_land" for s in loop), gear.teeth)
            self.assertEqual(sum(s.role == "bottom_land" for s in loop), gear.teeth)
            self.assertTrue(all(s.smooth for s in loop))
            pts = np.vstack([s.points(64)[:-1] for s in loop])
            area = 0.5 * (pts[:, 0] @ np.roll(pts[:, 1], -1) - pts[:, 1] @ np.roll(pts[:, 0], -1))
            radii = np.hypot(pts[:, 0], pts[:, 1])
            self.assertGreater(area, np.pi * radii.min() ** 2)  # counter-clockwise
            self.assertLess(area, np.pi * radii.max() ** 2)
            polar = np.unwrap(np.arctan2(pts[:, 1], pts[:, 0]))
            self.assertTrue(np.all(np.diff(polar) > -1e-9))  # one turn, no fold back

    def test_merged_top_land_spans_the_tooth_centre(self):
        gear = gear_core.generate_gear_pair(BASE).gear1
        loop = outline.gear_outline(gear.profile, gear.teeth, gear.pitch_angle).outer
        land = next(s for s in loop if s.role == "top_land")
        self.assertIsInstance(land.curve, Arc)
        self.assertIsNone(land.side)
        middle = 0.5 * (land.curve.start_angle + land.curve.end_angle)
        self.assertAlmostEqual(np.cos(gear.teeth * middle), -1.0, places=9)  # on a tooth centre line

    def test_internal_gear_has_a_rim(self):
        ring = gear_core.generate_gear_pair(CASES["internal shaper"]).gear2
        with self.assertRaises(ValueError):
            outline.gear_outline(ring.profile, ring.teeth, ring.pitch_angle)
        with self.assertRaises(ValueError):
            outline.gear_outline(ring.profile, ring.teeth, ring.pitch_angle, rim_radius=30.0)
        shape = outline.gear_outline(ring.profile, ring.teeth, ring.pitch_angle, rim_radius=40.0)
        self.assertEqual([s.role for s in shape.outer], ["rim"])
        self.assertEqual(len(shape.holes), 1)
        self.assertLess(outline.chain_gap(shape.holes[0], closed=True), 1e-9)

    def test_dxf_elements_unchanged(self):
        # The DXF still draws the same elements: the chain is an addition.
        gear = gear_core.generate_gear_pair(BASE).gear1
        kinds = [type(e).__name__ for e in gear.profile.elements]
        self.assertEqual(kinds, ["Arc", "Arc", "Spline", "Arc", "Arc", "Spline", "Arc", "Arc"])


if __name__ == "__main__":
    unittest.main()
