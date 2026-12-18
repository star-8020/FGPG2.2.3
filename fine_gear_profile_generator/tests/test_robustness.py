"""Small gears, contact ratios outside 1 to 2 and rack-cut rings (spur stage 5)."""

from __future__ import annotations

import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, gear_math
from fine_gear_profile_generator.core.models import (GearPairParameters, GearSpec,
                                                     SegmentationSettings, Spline)


def make_params(z1=20, x1=0.0, z2=40, x2=0.0, a=1.0, d=1.25, c=0.38, alpha=20.0, **extra):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=alpha, backlash_factor=0.0, addendum_factor=a,
        dedendum_factor=d, hob_edge_radius=c, tooth_edge_radius=0.0,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=30, edge=10, root_round=30), **extra)


def centre_line_overlap(profile, mid):
    """How far (mm) outline points lie past the tooth centre lines at +-mid."""
    largest = 0.0
    for element in profile.elements:
        if isinstance(element, Spline):
            pts = np.asarray(element.vertices)
        else:
            t = np.linspace(element.start_angle, element.end_angle, 33)
            pts = np.column_stack([element.center[0] + element.radius * np.cos(t),
                                   element.center[1] + element.radius * np.sin(t)])
        angle = np.abs(np.arctan2(pts[:, 1], pts[:, 0]))
        largest = max(largest, float(np.max(np.hypot(pts[:, 0], pts[:, 1])
                                            * np.sin(angle - mid))))
    return largest


class TestSmallGears(unittest.TestCase):
    def test_outline_stays_within_one_pitch(self):
        # Up to 0.01 m past the centre line is let through (the smallest pinions).
        for z in range(3, 13):
            for x in np.arange(-0.8, 0.61, 0.2):
                for method in ('rack_trochoid', 'shaper_trochoid'):
                    with self.subTest(z=z, x=round(x, 1), method=method):
                        try:
                            result = gear_core.generate_gear_pair(
                                make_params(z1=z, x1=float(x), root_fillet_method=method))
                        except ValueError:
                            continue
                        self.assertLessEqual(
                            centre_line_overlap(result.gear1.profile, np.pi / z), 0.01)

    def test_refused_with_a_reason(self):
        cases = ((3, -0.4, "root circle diameter d_f = -0.3000 mm"),
                 (4, -0.4, "loops past the tooth centre line"),
                 (5, -0.6, "loops past the tooth centre line"),
                 (6, -0.8, "loops past the tooth centre line"))
        for z, x, message in cases:
            with self.subTest(z=z, x=x):
                with self.assertRaisesRegex(ValueError, message):
                    gear_core.generate_gear_pair(make_params(z1=z, x1=x))

    def test_small_gears_that_fit_still_work(self):
        for z, x in ((5, 0.0), (6, -0.2), (7, -0.8), (3, 0.0), (3, 0.3)):
            with self.subTest(z=z, x=x):
                gear_core.generate_gear_pair(make_params(z1=z, x1=x))


class TestContactRatio(unittest.TestCase):
    def test_high_contact_ratio_is_noted(self):
        high = gear_core.generate_gear_pair(make_params(40, 0.0, 80, 0.0, a=1.3, d=1.6, c=0.2,
                                                        alpha=15.0))
        self.assertGreater(high.analysis.contact_ratio_drawn, 2)
        report = high.gear1.profile.root_strength
        self.assertIsNotNone(report.form_factor)
        self.assertIn("2 or more", report.note)
        self.assertIn("Y_DT", report.note)
        normal = gear_core.generate_gear_pair(make_params(40, 0.0, 80, 0.0, c=0.2))
        self.assertLess(normal.analysis.contact_ratio_drawn, 2)
        self.assertIsNone(normal.gear1.profile.root_strength.note)

    def test_contact_ratio_below_one_gives_no_estimate(self):
        low = gear_core.generate_gear_pair(make_params(a=0.45, d=0.8, c=0.1))
        self.assertLess(low.analysis.contact_ratio_drawn, 1)
        report = low.gear1.profile.root_strength
        self.assertIsNone(report.form_factor)
        self.assertIn("below 1", report.note)


class TestRackCutRing(unittest.TestCase):
    def test_rack_root_of_a_ring_is_noted(self):
        rack = gear_core.generate_gear_pair(make_params(z2=-60))
        self.assertTrue(any("cut by a shaper cutter, not a rack" in n
                            for n in rack.gear2.profile.notes))
        self.assertFalse(any("cut by a shaper cutter, not a rack" in n
                             for n in rack.gear1.profile.notes))
        shaper = gear_core.generate_gear_pair(make_params(z2=-60,
                                                          driven_fillet_method='shaper_trochoid'))
        self.assertFalse(any("cut by a shaper cutter, not a rack" in n
                             for n in shaper.gear2.profile.notes))

    def test_unused_undercut_rule_is_gone(self):
        self.assertFalse(hasattr(gear_math, "check_undercut"))


if __name__ == "__main__":
    unittest.main()
