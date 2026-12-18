"""Tip-to-root clearance and contact ratio below 1 (issue #15)."""

from __future__ import annotations

import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, gear_math
from fine_gear_profile_generator.core.models import GearPairParameters, GearSpec, SegmentationSettings


def make_params(z1=18, z2=36, x1=0.2, x2=0.0, alpha=20.0, a=1.0, d=1.25, ts=False):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=alpha, backlash_factor=0.05, addendum_factor=a,
        dedendum_factor=d, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(15, 15, 15), tip_shortening=ts,
    )


class TestTipRootClearance(unittest.TestCase):
    def test_no_shift_gives_nominal_clearance(self):
        # (d - a) * m on both sides, external and internal.
        for z2 in (36, -60):
            (c1, c2), warnings = gear_math.tip_root_clearance(1.0, 18, z2, 0.0, 0.0, 20.0, 1.0, 1.25)
            self.assertAlmostEqual(c1, 0.25, places=12)
            self.assertAlmostEqual(c2, 0.25, places=12)
            self.assertEqual(warnings, [])

    def test_backlash_deepens_the_root(self):
        # ISO 21771-1 9.6: the root circles follow x_E = x - b / (2 sin alpha).
        delta = 0.05 / (2 * np.sin(np.deg2rad(20.0)))
        (c1, c2), _ = gear_math.tip_root_clearance(1.0, 18, 36, 0.0, 0.0, 20.0, 1.0, 1.25,
                                                   backlash_factor=0.05)
        self.assertAlmostEqual(c1, 0.25 + delta, places=12)
        self.assertAlmostEqual(c2, 0.25 + delta, places=12)
        self.assertAlmostEqual(gear_math.generating_shift(0.2, 0.05, 20.0), 0.2 - delta, places=12)

    def test_clearance_shrinks_by_k(self):
        # KHK table 4.3: z = 12 / 24, x = 0.6 / 0.36, k = 0.1267.
        k = gear_math.tip_shortening_factor(12, 24, 0.6, 0.36, 20.0)
        (c1, c2), warnings = gear_math.tip_root_clearance(1.0, 12, 24, 0.6, 0.36, 20.0, 1.0, 1.25)
        self.assertAlmostEqual(c1, 0.25 - k, places=12)
        self.assertAlmostEqual(c2, 0.25 - k, places=12)
        self.assertEqual(warnings, [])

    def test_large_shifts_are_interference(self):
        # With b = 0.05 the root is cut 0.073 m deeper (tool infeed), so the shifts
        # are larger than the ones that just interfere without backlash.
        for z1, z2, x in ((12, 24, 1.0), (20, 40, 1.2)):
            with self.subTest(z1=z1, z2=z2):
                result = gear_core.generate_gear_pair(make_params(z1, z2, x, x))
                self.assertEqual(result.analysis.mesh_status, "Interference")
                self.assertTrue(any("Tip interference" in w and "tip shortening" in w
                                    for w in result.analysis.mesh_warnings))
                # Tip shortening restores the clearance (d - a) * m.
                fixed = gear_core.generate_gear_pair(make_params(z1, z2, x, x, ts=True))
                self.assertEqual(fixed.analysis.mesh_warnings, [])

    def test_dedendum_smaller_than_addendum(self):
        result = gear_core.generate_gear_pair(make_params(d=0.9))
        self.assertEqual(sum("Tip interference" in w for w in result.analysis.mesh_warnings), 2)

    def test_default_pair_clear(self):
        result = gear_core.generate_gear_pair(make_params())
        self.assertEqual(result.analysis.mesh_status, "OK")


class TestContactRatioBelowOne(unittest.TestCase):
    def test_nominal_below_one(self):
        result = gear_core.generate_gear_pair(make_params(z1=5, z2=30, x1=1.0))
        self.assertLess(result.analysis.contact_ratio, 1.0)
        self.assertTrue(any("below 1" in w for w in result.analysis.contact_warnings))

    def test_drawn_below_one(self):
        result = gear_core.generate_gear_pair(make_params(z1=8, z2=30, x1=0.0))
        self.assertGreater(result.analysis.contact_ratio, 1.0)
        self.assertLess(result.analysis.contact_ratio_drawn, 1.0)
        self.assertTrue(any("drawn involute flanks is" in w for w in result.analysis.contact_warnings))

    def test_default_pair_no_caution(self):
        result = gear_core.generate_gear_pair(make_params())
        self.assertFalse(any("below 1" in w for w in result.analysis.contact_warnings))


if __name__ == '__main__':
    unittest.main()
