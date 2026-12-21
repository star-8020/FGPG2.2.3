"""Shaper cutter protuberance as a secondary involute (ISO 21771-1, 11.1.3, B.3.2, Figure 53)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, helical
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.utils import config_manager

BASE = replace(config_manager.get_default_gear_pair_parameters(), backlash_factor=0.0)


def shaper(teeth=50, delta=0.05, angle=10.0, beta=0.0, **extra):
    cutter = ShaperCutterParameters(teeth=teeth, protuberance_factor=delta,
                                    protuberance_angle_deg=angle)
    return replace(BASE, root_fillet_method='shaper_trochoid', shaper_cutter=cutter,
                   helix_angle_deg=beta, **extra)


def fillet_points(profile):
    return [v for e in profile.elements if hasattr(e, "vertices") for v in e.vertices]


class TestSecondaryInvolute(unittest.TestCase):
    def test_large_cutter_approaches_the_protuberance_hob(self):
        # A cutter with many teeth is a rack: the fillet tends to that of the
        # protuberance hob with the same pr, alpha_pr and tip radius.
        for beta in (0.0, 15.0):
            with self.subTest(beta=beta):
                hob = gear_core.generate_gear_pair(replace(
                    BASE, hob_protuberance=0.05, hob_protuberance_angle_deg=10.0,
                    helix_angle_deg=beta)).basic.gear1.root_form_diameter
                gaps = [abs(gear_core.generate_gear_pair(shaper(teeth=n, beta=beta))
                            .basic.gear1.root_form_diameter - hob) for n in (200, 2000)]
                self.assertLess(gaps[1], 0.004)
                self.assertLess(gaps[1], 0.2 * gaps[0])

    def test_undercut_is_the_protuberance(self):
        for angle in (10.0, 15.0):
            with self.subTest(angle=angle):
                params = shaper(angle=angle)
                result = gear_core.generate_gear_pair(params)
                tooth = gg.resolve_tooth(params, 'driver')
                rb = 0.5 * params.module * tooth.teeth * np.cos(tooth.base_angle)
                depth = helical.fillet_undercut(fillet_points(result.gear1.profile), rb,
                                                tooth.involute_start_angle)
                self.assertAlmostEqual(depth, 0.05, delta=0.002)
                self.assertIn("corrected", result.gear1.undercut_status)
                # The secondary involute is not used for the fillet's radius of curvature.
                self.assertIsNone(result.basic.gear1.fillet_curvature_min)

    def test_steeper_protuberance_flank_relieves_higher(self):
        low, high = (gear_core.generate_gear_pair(shaper(angle=a)).basic.gear1.root_form_diameter
                     for a in (10.0, 15.0))
        self.assertGreater(high, low + 0.05)

    def test_without_protuberance_or_angle_nothing_changes(self):
        plain = gear_core.generate_gear_pair(shaper(delta=0.0, angle=None))
        same = gear_core.generate_gear_pair(shaper(delta=0.0, angle=10.0))
        np.testing.assert_array_equal(fillet_points(plain.gear1.profile),
                                      fillet_points(same.gear1.profile))
        offset = gear_core.generate_gear_pair(shaper(angle=None))
        self.assertFalse(np.array_equal(fillet_points(offset.gear1.profile),
                                        fillet_points(gear_core.generate_gear_pair(
                                            shaper()).gear1.profile)))

    def test_refused_values(self):
        with self.assertRaisesRegex(ValueError, "below the pressure angle"):
            gear_core.generate_gear_pair(shaper(angle=25.0))
        with self.assertRaisesRegex(ValueError, "protuberance angle"):
            ShaperCutterParameters(protuberance_angle_deg=0.0)

    def test_ring_note(self):
        params = replace(shaper(teeth=30), driven=replace(BASE.driven, teeth=-60))
        result = gear_core.generate_gear_pair(params)
        self.assertTrue(any("used for external gears only" in n
                            for n in result.gear2.profile.notes))


class TestInputs(unittest.TestCase):
    def test_config_and_record(self):
        cutter = config_manager.build_shaper_cutter_parameters(
            {"n0": 40, "protuberance_factor": 0.05, "protuberance_angle": "12"})
        self.assertEqual(cutter.protuberance_angle_deg, 12.0)
        self.assertIsNone(config_manager.build_shaper_cutter_parameters(
            {"protuberance_angle": ""}).protuberance_angle_deg)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = fgpg_main.run_headless_mode(
                tmp, 'shaper_trochoid', 40, 'p', overrides={
                    'cutter_protuberance': 0.05, 'cutter_protuberance_angle': 12.0})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'p.json'), encoding='utf-8') as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["shaper_protuberance_angle"], 12.0)
        self.assertEqual(inputs["shaper_protuberance_factor"], 0.05)
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--cutter-protuberance-angle', '12'])
        self.assertEqual(headless.call_args[0][7]['cutter_protuberance_angle'], 12.0)


if __name__ == "__main__":
    unittest.main()
