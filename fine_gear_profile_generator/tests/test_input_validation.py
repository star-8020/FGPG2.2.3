"""Out-of-range inputs are rejected with a clear message (issue #16)."""

from __future__ import annotations

import io
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, inspection
from fine_gear_profile_generator.core.models import (
    MIN_TEETH, GearPairParameters, GearSpec, SegmentationSettings,
)
from fine_gear_profile_generator.utils import config_manager


def make_params(**overrides):
    values = dict(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(18, 0.2), driven=GearSpec(36, 0.0),
        segmentation=SegmentationSettings(15, 15, 15),
    )
    values.update(overrides)
    return GearPairParameters(**values)


class TestToothFactors(unittest.TestCase):
    def test_non_positive_addendum_and_dedendum(self):
        for field, label in (("addendum_factor", "Addendum factor a"),
                             ("dedendum_factor", "Dedendum factor d")):
            for value in (0.0, -0.5, float("nan")):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, label + " must be positive"):
                        make_params(**{field: value})

    def test_negative_radii_and_backlash(self):
        for field, label in (("backlash_factor", "Backlash factor b"),
                             ("hob_edge_radius", "Hob edge radius factor c"),
                             ("tooth_edge_radius", "Tooth edge radius factor e")):
            for value in (-0.05, float("nan")):
                with self.subTest(field=field, value=value):
                    with self.assertRaisesRegex(ValueError, label + " must not be negative"):
                        make_params(**{field: value})

    def test_zero_is_allowed(self):
        # b = 0 (no backlash) and sharp corners c = e = 0 are valid inputs.
        params = make_params(backlash_factor=0.0, hob_edge_radius=0.0, tooth_edge_radius=0.0)
        result = gear_core.generate_gear_pair(params)
        self.assertEqual(result.analysis.mesh_status, "OK")

    def test_replace_revalidates(self):
        with self.assertRaises(ValueError):
            replace(make_params(), backlash_factor=-0.05)


class TestTeethNumber(unittest.TestCase):
    def test_too_few_teeth(self):
        for teeth in (1, 2, -1, -2, 0):
            with self.subTest(teeth=teeth):
                with self.assertRaises(ValueError):
                    GearSpec(teeth, 0.0)
        with self.assertRaisesRegex(ValueError, "z = 2 is too small: use at least 3"):
            GearSpec(2, 0.0)

    def test_fractional_teeth(self):
        with self.assertRaisesRegex(ValueError, "whole number"):
            GearSpec(18.5, 0.0)

    def test_smallest_pinion_runs_end_to_end(self):
        # The geometry and the inspection dimensions work down to the limit.
        for z1, x1 in ((MIN_TEETH, 0.0), (MIN_TEETH, 0.8), (4, 0.6)):
            with self.subTest(z1=z1, x1=x1):
                params = make_params(driver=GearSpec(z1, x1), driven=GearSpec(30, 0.0))
                result = gear_core.generate_gear_pair(params)
                inspection.inspect_gear_pair(params, result)


class TestSegmentation(unittest.TestCase):
    def test_fewer_than_two_segments(self):
        for value in (1, 0, -3):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be at least 2"):
                    SegmentationSettings(15, value, 15)

    def test_two_segments_run_end_to_end(self):
        for z2 in (36, -36):
            with self.subTest(z2=z2):
                params = make_params(driven=GearSpec(z2, 0.0), segmentation=SegmentationSettings(2, 2, 2))
                result = gear_core.generate_gear_pair(params)
                inspection.inspect_gear_pair(params, result)


class TestHeadlessBadConfig(unittest.TestCase):
    def test_bad_config_value_gives_exit_code_1(self):
        config = {"defaults": {"backlash_factor_b": -0.05}}
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(config_manager, "load_app_config", return_value=config), \
                mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
            code = fgpg_main.run_headless_mode(tmp)
        self.assertEqual(code, 1)
        self.assertIn("Backlash factor b must not be negative", out.getvalue())


if __name__ == "__main__":
    unittest.main()
