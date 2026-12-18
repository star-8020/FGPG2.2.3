"""A given centre distance a_w sets the profile shift of gear 2 (ISO 21771-1, 5.3.4)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, gear_math, inspection
from fine_gear_profile_generator.core.models import GearPairParameters, GearSpec, SegmentationSettings
from fine_gear_profile_generator.utils import config_manager


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, beta=0.0, method="rack_trochoid", a_w=None):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=0.05,
        addendum_factor=1.0, dedendum_factor=1.25,
        hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=15, edge=15, root_round=15),
        root_fillet_method=method, helix_angle_deg=beta, center_distance=a_w,
    )


PAIRS = {
    "external": dict(z1=18, x1=0.2, z2=36, x2=0.15),
    "negative_sum": dict(z1=25, x1=-0.1, z2=40, x2=-0.2),
    "internal": dict(z1=16, x1=0.0, z2=-24, x2=-0.516),
    "helical": dict(z1=18, x1=0.2, z2=36, x2=0.3, beta=20.0),
    "helical_internal": dict(z1=28, x1=0.3, z2=-85, x2=-0.4, beta=15.0),
}


class TestShiftSum(unittest.TestCase):
    def test_reference_centre_distance_gives_zero_sum(self):
        for z2 in (36, -60):
            a_d = abs(18 + z2) / 2 * 2.0
            self.assertAlmostEqual(
                gear_math.shift_sum_for_center_distance(2.0, 18, z2, 20.0, a_d), 0.0, places=12)

    def test_inverse_of_the_operating_pressure_angle(self):
        # Sum of shifts from a_w, then a_w from the shifts (5.3.4), back to the start.
        for z1, z2, a_w in ((18, 36, 27.5), (12, 24, 17.6), (16, -24, 4.2), (20, -60, 19.3)):
            total = gear_math.shift_sum_for_center_distance(1.0, z1, z2, 20.0, a_w)
            alpha_w = gear_math.calculate_operating_pressure_angle(z1, z2, total, 0.0, 20.0)
            a = (z1 + z2) / 2 * np.cos(np.deg2rad(20.0)) / np.cos(alpha_w)
            self.assertAlmostEqual(abs(a), a_w, places=10)

    def test_too_small_centre_distance_is_refused(self):
        with self.assertRaisesRegex(ValueError, "too small"):
            gear_math.shift_sum_for_center_distance(1.0, 18, 36, 20.0, 25.0)

    def test_non_positive_centre_distance_is_refused(self):
        for value in (0.0, -27.0):
            with self.assertRaisesRegex(ValueError, "Centre distance must be positive"):
                make_params(a_w=value)


class TestGivenCentreDistance(unittest.TestCase):
    def test_round_trip_gives_the_same_pair(self):
        # Take a_w of a pair with known shifts; giving that a_w (and a wrong x2)
        # must rebuild the same x2 and the same drawing.
        for name, kw in PAIRS.items():
            with self.subTest(pair=name):
                plain = make_params(**kw)
                ref = gear_core.generate_gear_pair(plain)
                a_w = abs(ref.analysis.center_distance)
                given = replace(plain, center_distance=a_w, driven=replace(plain.driven, profile_shift=9.0))
                result = gear_core.generate_gear_pair(given)
                self.assertAlmostEqual(result.analysis.driven_shift_from_center_distance,
                                       kw["x2"], places=10)
                self.assertAlmostEqual(abs(result.analysis.center_distance), a_w, places=10)
                self.assertAlmostEqual(result.analysis.contact_ratio, ref.analysis.contact_ratio, places=9)
                self.assertAlmostEqual(result.gear2.profile.tip_radius, ref.gear2.profile.tip_radius,
                                       places=9)
                self.assertIsNone(ref.analysis.driven_shift_from_center_distance)

    def test_resolve_is_idempotent_and_keeps_none(self):
        plain = make_params()
        self.assertIs(gear_core.resolve_center_distance(plain), plain)
        once = gear_core.resolve_center_distance(make_params(a_w=27.5))
        twice = gear_core.resolve_center_distance(once)
        self.assertEqual(once.driven.profile_shift, twice.driven.profile_shift)
        self.assertEqual(once.center_distance, 27.5)

    def test_inspection_uses_the_derived_shift(self):
        given = make_params(a_w=27.5, x2=9.0)
        resolved = gear_core.resolve_center_distance(given)
        result = gear_core.generate_gear_pair(given)
        a = inspection.inspect_gear(given, 'driven', result.gear2)
        b = inspection.inspect_gear(resolved, 'driven', result.gear2)
        self.assertEqual(a.to_dict(), b.to_dict())

    def test_dictionary_and_config_values(self):
        params = make_params(a_w=27.5)
        self.assertEqual(GearPairParameters.from_dict(params.to_calculation_dict()).center_distance, 27.5)
        data = make_params().to_calculation_dict()
        for blank in (None, "", "  "):
            data["CENTER_DISTANCE"] = blank
            self.assertIsNone(GearPairParameters.from_dict(data).center_distance)
        config = config_manager.config_with_inputs({}, {"center_distance_aw": "27.5"})
        self.assertEqual(config_manager.get_default_gear_pair_parameters(config).center_distance, 27.5)
        self.assertIsNone(config_manager.get_default_gear_pair_parameters({}).center_distance)


class TestHeadlessCentreDistance(unittest.TestCase):
    def test_flag_sets_x2_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
                code = fgpg_main.run_headless_mode(tmp, name="aw", overrides={"center_distance": 27.5})
            self.assertEqual(code, 0, out.getvalue())
            self.assertIn("Center distance : 27.5000 mm", out.getvalue())
            self.assertIn("from the given centre distance", out.getvalue())
            with open(os.path.join(tmp, "aw.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            x2 = record["results"]["x2_from_center_distance"]
            self.assertEqual(record["inputs"]["center_distance_aw"], 27.5)
            self.assertEqual(record["inputs"]["offset_factor_x2"], x2)
            self.assertAlmostEqual(record["results"]["center_distance_mm"], 27.5, places=10)

            # The record loads back to the same pair.
            out = io.StringIO()
            with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
                code = fgpg_main.run_headless_mode(tmp, name="again",
                                                   params_file=os.path.join(tmp, "aw.json"))
            self.assertEqual(code, 0, out.getvalue())
            with open(os.path.join(tmp, "again.json"), encoding="utf-8") as handle:
                again = json.load(handle)
            self.assertAlmostEqual(again["results"]["x2_from_center_distance"], x2, places=12)


if __name__ == "__main__":
    unittest.main()
