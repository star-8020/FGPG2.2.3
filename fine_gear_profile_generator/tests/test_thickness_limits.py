"""Tooth thickness limit deviations give the W and M ranges (ISO 21771-1, 9.4 and 9.5).

Also covers the headless options that set the other gear inputs directly.
"""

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
from fine_gear_profile_generator.core import gear_core, inspection
from fine_gear_profile_generator.core.models import GearPairParameters, GearSpec, SegmentationSettings
from fine_gear_profile_generator.utils import config_manager


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, beta=0.0, backlash=0.05, limits1=None,
                limits2=None):
    upper1, lower1 = limits1 or (None, None)
    upper2, lower2 = limits2 or (None, None)
    return GearPairParameters(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25,
        hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=15, edge=15, root_round=15),
        helix_angle_deg=beta,
        driver_thickness_upper=upper1, driver_thickness_lower=lower1,
        driven_thickness_upper=upper2, driven_thickness_lower=lower2,
    )


def inspect(params):
    result = gear_core.generate_gear_pair(params)
    return inspection.inspect_gear_pair(params, result)


COS = np.cos(np.deg2rad(20.0))
TAN = np.tan(np.deg2rad(20.0))


class TestLimits(unittest.TestCase):
    def test_no_limits_by_default(self):
        dims = inspect(make_params())
        self.assertIsNone(dims[0].limits)
        self.assertNotIn("thickness_limits", dims[0].to_dict())

    def test_span_and_thickness_follow_the_deviation(self):
        # W(E) = W(b = 0) + E cos(alpha), s(E) = s_n + E (normal values).
        for beta in (0.0, 15.0):
            with self.subTest(beta=beta):
                params = make_params(beta=beta, limits1=(-0.04, -0.11))
                gear1 = inspect(params)[0]
                k = gear1.span.teeth_spanned
                w0 = inspection.span_measurement(2.0, 18, 20.0, 0.2, 0.0, k, beta)
                s0 = inspection.tooth_thickness(2.0, 18, 20.0, 0.2, 0.0)
                limits = gear1.limits
                self.assertAlmostEqual(limits.span_upper, w0 - 0.04 * COS, places=12)
                self.assertAlmostEqual(limits.span_lower, w0 - 0.11 * COS, places=12)
                self.assertAlmostEqual(limits.thickness_upper, s0 - 0.04, places=12)
                self.assertAlmostEqual(limits.thickness_lower, s0 - 0.11, places=12)

    def test_generating_shift(self):
        # ISO 21771-1, 9.5: x_E = x + E_sn / (2 m_n tan(alpha_n)).
        limits = inspect(make_params(limits1=(-0.04, -0.11)))[0].limits
        self.assertAlmostEqual(limits.shift_upper, 0.2 - 0.04 / (4 * TAN), places=12)
        self.assertAlmostEqual(limits.shift_lower, 0.2 - 0.11 / (4 * TAN), places=12)

    def test_deviation_of_the_drawn_tooth_gives_the_nominal_values(self):
        # The drawn tooth (b = 0.05) has E_sn = -b m / cos(alpha).
        drawn = -0.05 * 2.0 / COS
        for z2, x2 in ((36, 0.0), (-60, 0.0)):
            with self.subTest(z2=z2):
                dims = inspect(make_params(z2=z2, x2=x2, limits1=(drawn, drawn),
                                           limits2=(drawn, drawn)))
                for gear in dims:
                    self.assertAlmostEqual(gear.limits.drawn, drawn, places=14)
                    self.assertAlmostEqual(gear.limits.pin_upper, gear.pins.measurement, places=10)
                    self.assertAlmostEqual(gear.limits.pin_lower, gear.pins.measurement, places=10)
                    self.assertAlmostEqual(gear.limits.thickness_upper, gear.tooth_thickness,
                                           places=12)
                    if gear.span is not None:
                        self.assertAlmostEqual(gear.limits.span_upper, gear.span.span, places=12)
                    self.assertFalse(any("outside the thickness limits" in n for n in gear.notes))

    def test_thicker_tooth_gives_larger_external_m(self):
        limits = inspect(make_params(limits1=(-0.02, -0.15)))[0].limits
        self.assertGreater(limits.pin_upper, limits.pin_lower)
        self.assertGreater(limits.span_upper, limits.span_lower)

    def test_ring_limits_between_pins(self):
        ring = inspect(make_params(z1=20, z2=-60, limits2=(-0.02, -0.15)))[1]
        self.assertIsNone(ring.span)
        self.assertIsNotNone(ring.limits.pin_upper)
        # A thicker ring tooth narrows the space: the pins sit further in.
        self.assertLess(ring.limits.pin_upper, ring.limits.pin_lower)

    def test_drawn_tooth_outside_the_limits_is_noted(self):
        gear1 = inspect(make_params(limits1=(-0.2, -0.3)))[0]
        note = [n for n in gear1.notes if "outside the thickness limits" in n]
        self.assertEqual(len(note), 1)
        # The suggested backlash factors are -E cos(alpha) / m.
        self.assertIn(f"{0.2 * COS / 2:.4f}", note[0])
        self.assertIn(f"{0.3 * COS / 2:.4f}", note[0])

    def test_record_and_summary(self):
        gear1 = inspect(make_params(limits1=(-0.04, -0.11)))[0]
        values = gear1.to_dict()["thickness_limits"]
        self.assertEqual(values["E_sns_mm"], -0.04)
        self.assertEqual(values["E_sni_mm"], -0.11)
        self.assertIsNotNone(values["span_W_upper_mm"])
        lines = gear1.summary_lines("Gear 1")
        self.assertTrue(any(line.startswith("Gear 1 span W limits") for line in lines))
        self.assertTrue(any(line.startswith("Gear 1 M limits") for line in lines))


class TestInputs(unittest.TestCase):
    def test_both_limits_are_needed(self):
        with self.assertRaisesRegex(ValueError, "both tooth thickness"):
            make_params(limits1=(-0.04, None))
        with self.assertRaisesRegex(ValueError, "both tooth thickness"):
            make_params(limits2=(None, -0.1))

    def test_lower_above_upper_is_refused(self):
        with self.assertRaisesRegex(ValueError, "must not be above"):
            make_params(limits2=(-0.1, -0.04))

    def test_dictionary_config_and_record_inputs(self):
        params = make_params(limits1=(-0.04, -0.11), limits2=(0.0, -0.08))
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.thickness_deviations('driver'), (-0.04, -0.11))
        self.assertEqual(again.thickness_deviations('driven'), (0.0, -0.08))
        config = {"defaults": {"thickness_upper_esns2": -0.05, "thickness_lower_esni2": -0.1,
                               "thickness_upper_esns": "", "thickness_lower_esni": ""}}
        loaded = config_manager.get_default_gear_pair_parameters(config)
        self.assertIsNone(loaded.thickness_deviations('driver'))
        self.assertEqual(loaded.thickness_deviations('driven'), (-0.05, -0.1))


def run(tmp, **kwargs):
    out = io.StringIO()
    with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
        code = fgpg_main.run_headless_mode(tmp, name="run", **kwargs)
    return code, out.getvalue()


def record(tmp):
    with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
        return json.load(handle)


class TestHeadlessOptions(unittest.TestCase):
    def test_thickness_limits_headless(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, overrides={'esns': -0.05, 'esni': -0.12})
            self.assertEqual(code, 0, out)
            self.assertIn("Gear 1 span W limits", out)
            data = record(tmp)
            self.assertEqual(data["inputs"]["thickness_upper_esns"], -0.05)
            self.assertEqual(data["inputs"]["thickness_upper_esns2"], '')
            limits = data["results"]["gear1_inspection"]["thickness_limits"]
            self.assertEqual(limits["E_sni_mm"], -0.12)
            self.assertNotIn("thickness_limits", data["results"]["gear2_inspection"])

    def test_gear_input_options(self):
        overrides = {'pressure_angle': 22.5, 'backlash': 0.03, 'a': 1.1, 'd': 1.3, 'c': 0.25,
                     'e': 0.05, 'mating_allowance': 0.02, 'fillet_method_2': 'shaper_trochoid',
                     'cutter_tip_radius': 0.2, 'cutter_protuberance': 0.01, 'cutter_shift': 0.1}
        with tempfile.TemporaryDirectory() as tmp:
            # Gear 1 uses the mating allowance, gear 2 the cutter values.
            code, out = run(tmp, fillet_method='mating_optimized', overrides=overrides)
            self.assertEqual(code, 0, out)
            inputs = record(tmp)["inputs"]
        self.assertEqual(inputs["pressure_angle_alpha"], 22.5)
        self.assertEqual(inputs["backlash_factor_b"], 0.03)
        self.assertEqual(inputs["addendum_factor_a"], 1.1)
        self.assertEqual(inputs["dedendum_factor_d"], 1.3)
        self.assertEqual(inputs["hob_edge_radius_c"], 0.25)
        self.assertEqual(inputs["tooth_edge_radius_e"], 0.05)
        self.assertEqual(inputs["mating_allowance"], 0.02)
        self.assertEqual(inputs["root_fillet_method_2"], "shaper_trochoid")
        self.assertEqual(inputs["shaper_tip_radius_factor"], 0.2)
        self.assertEqual(inputs["shaper_protuberance_factor"], 0.01)
        self.assertEqual(inputs["shaper_profile_shift_x0"], 0.1)

    def test_out_of_range_options_are_refused(self):
        for overrides in ({'backlash': -0.1}, {'a': 0.0}, {'pressure_angle': 95.0},
                          {'esns': -0.1}, {'esns': -0.2, 'esni': -0.1},
                          {'cutter_protuberance': -0.1}, {'mating_allowance': -1.0}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                code, _ = run(tmp, overrides=overrides)
                self.assertEqual(code, 1)

    def test_command_line_flags_reach_the_overrides(self):
        argv = ['--headless', '--pressure-angle', '25', '--backlash', '0.02', '--addendum', '0.9',
                '--dedendum', '1.3', '--hob-edge', '0.3', '--tooth-edge', '0.0',
                '--mating-allowance', '0.1', '--fillet-method-2', 'mating_optimized',
                '--cutter-tip-radius', '0.2', '--cutter-protuberance', '0.01', '--cutter-shift',
                '-0.1', '--thickness-upper', '-0.03', '--thickness-lower', '-0.09',
                '--thickness-upper-2', '-0.04', '--thickness-lower-2', '-0.1']
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(argv)
        overrides = headless.call_args[0][7]
        expected = {'pressure_angle': 25.0, 'backlash': 0.02, 'a': 0.9, 'd': 1.3, 'c': 0.3,
                    'e': 0.0, 'mating_allowance': 0.1, 'fillet_method_2': 'mating_optimized',
                    'cutter_tip_radius': 0.2, 'cutter_protuberance': 0.01, 'cutter_shift': -0.1,
                    'esns': -0.03, 'esni': -0.09, 'esns2': -0.04, 'esni2': -0.1}
        for key, value in expected.items():
            self.assertEqual(overrides[key], value, key)

    def test_apply_overrides_keeps_unset_values(self):
        params = make_params()
        self.assertIs(fgpg_main._apply_overrides(params, {'a': None, 'esns': None}), params)
        changed = fgpg_main._apply_overrides(params, {'e': 0.0})
        self.assertEqual(changed, replace(params, tooth_edge_radius=0.0))


if __name__ == "__main__":
    unittest.main()
