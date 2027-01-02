"""ISO 6336 load capacity report (``core/load_capacity.py``, issue #44).

The formulas are the generally known forms of ISO 6336-1, -2 and -3 (reference
values until they are checked against the standard texts; clause numbers are
not cited because the texts were not at hand).  These tests check that the
report puts the pieces together as written: the load factors worked out by
hand, the stresses rebuilt from the contact stress report and the root form
factors, the safety factors, and that nothing changes without an ISO 6336 input.
"""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, load_capacity
from fine_gear_profile_generator.core.models import RATING_OPTIONS, GearPairParameters
from fine_gear_profile_generator.tests.test_basic_data import make_params
from fine_gear_profile_generator.utils import config_manager, output_naming

DOCS = Path(__file__).resolve().parents[2] / "docs" / "iso6336-check.md"

LIMITS = dict(contact_limit=1500.0, bending_limit=430.0)


def run(**kwargs):
    return gear_core.generate_gear_pair(make_params(**kwargs))


class InputsTest(unittest.TestCase):

    def test_nothing_without_an_iso_input(self):
        self.assertIsNone(run().rating)
        # The contact stress alone (issue #40) makes no rating.
        result = run(torque_t1=2.0, face_width=10.0)
        self.assertIsNotNone(result.contact)
        self.assertIsNone(result.rating)

    def test_rating_needs_torque_and_face_width(self):
        report = run(application_factor=1.25).rating
        self.assertIn("torque", report.note)
        self.assertEqual(report.gears, [])
        report = run(torque_t1=2.0, **LIMITS).rating
        self.assertIn("face width", report.note)
        self.assertIn("face width", report.lines()[0])

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "Application Factor"):
            make_params(application_factor=0.0)
        with self.assertRaisesRegex(ValueError, "Contact Limit"):
            make_params(contact_limit=-1.0)
        with self.assertRaisesRegex(ValueError, "Base Pitch Deviation"):
            make_params(base_pitch_deviation=-2.0)
        make_params(base_pitch_deviation=0.0, mesh_misalignment=0.0)  # zero is allowed

    def test_parameter_file_round_trip(self):
        values = {f.name_of_field: 1.0 + i / 10 for i, f in enumerate(RATING_OPTIONS)}
        params = make_params(**values)
        back = GearPairParameters.from_dict(params.to_calculation_dict())
        for f in RATING_OPTIONS:
            self.assertEqual(getattr(back, f.name_of_field), values[f.name_of_field], f.name_of_field)
        old = {k: v for k, v in params.to_calculation_dict().items()
               if k not in {f.symbol for f in RATING_OPTIONS}}
        older = GearPairParameters.from_dict(old)  # files written before issue #44
        self.assertFalse(older.rating_requested())

    def test_run_record_inputs_round_trip(self):
        params = make_params(torque_t1=2.0, face_width=10.0, application_factor=1.25,
                             driven_contact_limit=900.0)
        inputs = output_naming.inputs_from_parameters(params)
        self.assertEqual(inputs["application_factor_ka"], 1.25)
        self.assertEqual(inputs["contact_limit_shlim"], "")
        back = config_manager.get_default_gear_pair_parameters(
            config_manager.config_with_inputs(config_manager.load_app_config(), inputs))
        self.assertEqual((back.application_factor, back.contact_limit, back.driven_contact_limit),
                         (1.25, None, 900.0))

    def test_config_defaults_are_blank(self):
        defaults = config_manager.get_defaults(config_manager.load_app_config())
        for f in RATING_OPTIONS:
            self.assertIn(f.key, defaults)
            self.assertIsNone(defaults[f.key], f.key)
        self.assertFalse(config_manager.get_default_gear_pair_parameters().rating_requested())

    def test_gear_2_values_default_to_gear_1(self):
        params = make_params(contact_limit=1500.0, bending_life_factor=0.9)
        self.assertEqual(params.rating_input('contact_limit', 'driven'), 1500.0)
        self.assertEqual(params.rating_input('bending_life_factor', 'driven'), 0.9)
        params = replace(params, driven_contact_limit=600.0)
        self.assertEqual(params.rating_input('contact_limit', 'driven'), 600.0)
        self.assertEqual(params.rating_input('contact_limit', 'driver'), 1500.0)


class FactorFormulaTest(unittest.TestCase):

    def test_face_load_factor_both_branches(self):
        # F_beta_y c_gamma_beta / (2 F_m/b) = 10 * 0.85 * 20 / (2 * 200) = 0.425 < 1
        self.assertAlmostEqual(load_capacity.face_load_factor(10.0, 20.0, 200.0), 1.425)
        # ratio 40 * 17 / 200 = 3.4 >= 1: sqrt(2 * 40 * 17 / 100)
        self.assertAlmostEqual(load_capacity.face_load_factor(40.0, 20.0, 100.0), np.sqrt(13.6))
        # the branches meet at a ratio of 1 (K_H_beta = 2)
        line = 0.85 * 20.0 * 10.0 / 2
        self.assertAlmostEqual(load_capacity.face_load_factor(10.0, 20.0, line), 2.0)
        self.assertAlmostEqual(load_capacity.face_load_factor(10.0 + 1e-9, 20.0, line), 2.0, places=6)

    def test_face_load_exponent(self):
        self.assertAlmostEqual(load_capacity.face_load_exponent(10.0), 100 / 111)
        self.assertAlmostEqual(load_capacity.face_load_exponent(1.0), 9 / 13)  # b/h at least 3

    def test_transverse_load_factors(self):
        # eps_gamma <= 2: K = eps_gamma / 2 (0.9 + 0.4 c (f_pb - y_a) / (F_tH/b))
        k = 1.5 / 2 * (0.9 + 0.4 * 20 * (10 - 2) / 300)
        kh, kf = load_capacity.transverse_load_factors(10, 2, 20, 300, 1.5, 1.5, np.sqrt((4 - 1.5) / 3))
        self.assertAlmostEqual(kh, max(k, 1.0))
        self.assertAlmostEqual(kf, max(k, 1.0))
        # Upper limits: K_H_alpha <= eps_gamma / (eps_alpha Z_eps^2), K_F_alpha <= eps_gamma / (0.25 eps_alpha + 0.75)
        z_eps = np.sqrt((4 - 1.5) / 3)
        kh, kf = load_capacity.transverse_load_factors(50, 0, 20, 20, 1.5, 1.5, z_eps)
        self.assertAlmostEqual(kh, 1.5 / (1.5 * z_eps ** 2))
        self.assertAlmostEqual(kf, 1.5 / (0.25 * 1.5 + 0.75))
        # Lower limit 1; the eps_gamma > 2 branch
        self.assertEqual(load_capacity.transverse_load_factors(0, 5, 20, 300, 1.5, 1.5, z_eps), (1.0, 1.0))
        k = 0.9 + 0.4 * np.sqrt(2 * 2 / 3) * 20 * 10 / 100
        kh, _ = load_capacity.transverse_load_factors(10, 0, 20, 100, 1.4, 3.0, np.sqrt(1 / 1.4))
        self.assertAlmostEqual(kh, k)

    def test_helix_factor_root(self):
        self.assertEqual(load_capacity.helix_factor_root(0.0, 0.0), 1.0)
        self.assertAlmostEqual(load_capacity.helix_factor_root(0.5, 20.0), 1 - 0.5 * 20 / 120)
        self.assertAlmostEqual(load_capacity.helix_factor_root(2.0, 40.0), 0.75)  # capped at 1 and 30 deg


class SpurRatingTest(unittest.TestCase):

    def test_all_factors_one(self):
        result = run(torque_t1=2.0, face_width=10.0, **LIMITS)
        report, contact = result.rating, result.contact
        self.assertIsNone(report.note)
        self.assertTrue(all(f.value == 1.0 for name, f in report.factors.items()))
        self.assertIn("K_A", report.assumed)
        g1, g2 = report.gears
        # sigma_H = Z_B,D sigma_H0 with all K = 1
        self.assertAlmostEqual(g1.contact_stress, contact.iso.single_pair_factor_pinion * contact.iso.nominal_stress)
        self.assertAlmostEqual(g2.contact_stress, contact.iso.single_pair_factor_wheel * contact.iso.nominal_stress)
        self.assertEqual((g1.single_pair_symbol, g2.single_pair_symbol), ("Z_B", "Z_D"))
        # S_H = sigma_Hlim / sigma_H
        self.assertAlmostEqual(g1.contact_safety, 1500.0 / g1.contact_stress)
        # sigma_F = F_t / (b m) Y_F Y_S (spur: Y_beta = 1), from the drawn fillet's factors
        for gear, strength in ((g1, result.gear1.profile.root_strength), (g2, result.gear2.profile.root_strength)):
            expected = contact.iso.tangential_force / (10.0 * 1.0) * strength.product
            self.assertAlmostEqual(gear.root_stress, expected)
            self.assertAlmostEqual(gear.bending_safety, 2 * 430.0 / expected)
            self.assertIsNone(gear.bending_permissible)

    def test_factors_scale_the_stresses(self):
        base = run(torque_t1=2.0, face_width=10.0, **LIMITS).rating
        report = run(torque_t1=2.0, face_width=10.0, application_factor=1.25, dynamic_factor=1.1,
                     face_load_factor=1.2, transverse_load_factor=1.05, **LIMITS).rating
        k_h = 1.25 * 1.1 * 1.2 * 1.05
        n_f = report.values["N_F"]
        k_f = 1.25 * 1.1 * 1.2 ** n_f * 1.05
        self.assertAlmostEqual(report.factors["K_F_beta"].value, 1.2 ** n_f)
        self.assertEqual(report.factors["K_F_alpha"].value, 1.05)
        for b, g in zip(base.gears, report.gears, strict=True):
            self.assertAlmostEqual(g.contact_stress, b.contact_stress * np.sqrt(k_h))
            self.assertAlmostEqual(g.root_stress, b.root_stress * k_f)
        self.assertNotIn("K_A", report.assumed)

    def test_worked_out_factors(self):
        result = run(torque_t1=2.0, face_width=10.0, application_factor=1.25, mesh_misalignment=10.0,
                     base_pitch_deviation=8.0, running_in_allowance=1.0, **LIMITS)
        report, contact = result.rating, result.contact
        width, f_t = 10.0, contact.iso.tangential_force
        c_gamma = contact.relief.mesh_stiffness
        line = f_t * 1.25 / width
        k_hb = load_capacity.face_load_factor(10.0, c_gamma, line)
        self.assertAlmostEqual(report.factors["K_H_beta"].value, k_hb)
        self.assertIn("F_beta_y", report.factors["K_H_beta"].source)
        h = max(result.basic.gear1.tooth_depth, result.basic.gear2.tooth_depth)
        self.assertAlmostEqual(report.values["b_over_h"], width / h)
        eps_alpha = result.basic.mesh.path_of_contact / result.basic.mesh.base_pitch
        kh, kf = load_capacity.transverse_load_factors(8.0, 1.0, c_gamma, line * k_hb, eps_alpha, eps_alpha,
                                                       contact.iso.contact_ratio_factor)
        self.assertAlmostEqual(report.factors["K_H_alpha"].value, kh)
        self.assertAlmostEqual(report.factors["K_F_alpha"].value, kf)

    def test_life_other_factors_and_minimum_safety(self):
        report = run(torque_t1=2.0, face_width=10.0, contact_life_factor=1.1, driven_contact_life_factor=1.2,
                     bending_life_factor=0.9, contact_other_factors=0.95, bending_other_factors=0.98,
                     min_safety_contact=1.0, min_safety_bending=1.4, **LIMITS).rating
        g1, g2 = report.gears
        self.assertAlmostEqual(g1.contact_strength, 1500 * 1.1 * 0.95)
        self.assertAlmostEqual(g2.contact_strength, 1500 * 1.2 * 0.95)
        self.assertAlmostEqual(g1.bending_strength, 430 * 2 * 0.9 * 0.98)
        self.assertAlmostEqual(g2.bending_strength, 430 * 2 * 0.9 * 0.98)  # Y_NT2 = gear 1
        self.assertAlmostEqual(g1.contact_permissible, g1.contact_strength / 1.0)
        self.assertAlmostEqual(g1.bending_permissible, g1.bending_strength / 1.4)
        text = "\n".join(report.lines())
        self.assertIn("(at least 1.4)", text)
        # a high load: below the minimum
        low = run(torque_t1=40.0, face_width=10.0, min_safety_contact=1.0, **LIMITS).rating
        self.assertIn("BELOW 1", "\n".join(low.lines()))

    def test_stresses_without_limits(self):
        report = run(torque_t1=2.0, face_width=10.0, application_factor=1.0).rating
        g1 = report.gears[0]
        self.assertGreater(g1.contact_stress, 0)
        self.assertGreater(g1.root_stress, 0)
        self.assertIsNone(g1.contact_safety)
        self.assertIsNone(g1.bending_safety)
        text = "\n".join(report.lines())
        self.assertIn("S_H needs sigma_Hlim", text)
        self.assertIn("S_F needs sigma_Flim", text)

    def test_report_says_reference_values(self):
        report = run(torque_t1=2.0, face_width=10.0, **LIMITS).rating
        self.assertIn("not yet checked against the standard", report.lines()[0])
        self.assertIn("not yet checked", report.to_dict()["reference_only"])


class HelicalAndInternalTest(unittest.TestCase):

    def test_helical_y_beta_and_root_face_width(self):
        result = run(beta=20.0, torque_t1=5.0, face_width=20.0, driven_face_width=26.0, **LIMITS)
        report = result.rating
        eps_beta = 20.0 * np.sin(np.deg2rad(20.0)) / np.pi
        self.assertAlmostEqual(report.values["eps_beta"], eps_beta)
        self.assertAlmostEqual(report.values["Y_beta"], 1 - min(eps_beta, 1) * 20 / 120)
        g1, g2 = report.gears
        self.assertEqual(g1.root_face_width, 20.0)
        self.assertEqual(g2.root_face_width, 22.0)  # common width plus one module each side
        strength = result.gear2.profile.root_strength
        expected = (result.contact.iso.tangential_force / (22.0 * 1.0) * strength.product
                    * report.values["Y_beta"])
        self.assertAlmostEqual(g2.root_stress, expected)
        # eps_beta >= 1: Z_B = Z_D = 1
        self.assertEqual((g1.single_pair_factor, g2.single_pair_factor), (1.0, 1.0))

    def test_internal_pair(self):
        result = run(z1=28, x1=0.4098, z2=-85, x2=-0.6678, backlash=0.065, torque_t1=5.0,
                     face_width=20.0, **LIMITS)
        g1, g2 = result.rating.gears
        self.assertIsNotNone(g1.root_stress)
        self.assertIsNone(g2.root_stress)
        self.assertTrue(any("ring gear" in n for n in g2.notes))
        self.assertTrue(any("taken as 1" in n for n in g1.notes))
        self.assertAlmostEqual(g2.contact_stress, result.contact.iso.nominal_stress)


class OutputTest(unittest.TestCase):

    def test_headless_output_and_run_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out):
                with self.assertRaises(SystemExit) as stop:
                    fgpg_main.main(['--headless', '--output-dir', tmp, '--name', 'rating',
                                    '--torque', '2', '--face-width', '10', '--ka', '1.25',
                                    '--sigma-hlim', '1500', '--sigma-flim', '430', '--sf-min', '1.4'])
            self.assertEqual(stop.exception.code, 0)
            text = out.getvalue()
            self.assertIn("Load capacity   : ISO 6336 rating, reference values", text)
            self.assertRegex(text, r"Gear 1 root: sigma_F = [\d.]+ MPa")
            with open(os.path.join(tmp, 'rating.json'), encoding='utf-8') as fh:
                record = json.load(fh)
            rating = record["results"]["load_capacity"]
            self.assertEqual(rating["factors"]["K_A"], {"value": 1.25, "source": "given"})
            self.assertEqual(rating["S_Fmin"], 1.4)
            self.assertEqual(record["inputs"]["application_factor_ka"], 1.25)

    def test_headless_without_inputs_prints_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with redirect_stdout(out):
                with self.assertRaises(SystemExit):
                    fgpg_main.main(['--headless', '--output-dir', tmp, '--name', 'plain',
                                    '--torque', '2', '--face-width', '10'])
            self.assertNotIn("Load capacity", out.getvalue())
            with open(os.path.join(tmp, 'plain.json'), encoding='utf-8') as fh:
                self.assertNotIn("load_capacity", json.load(fh)["results"])


class ChecklistTest(unittest.TestCase):

    def test_docs_list_every_item(self):
        text = DOCS.read_text(encoding="utf-8")
        rows = re.findall(r"^\| ISO (6336-\d) \| `([^`]+)` \|", text, flags=re.MULTILINE)
        self.assertEqual(sorted(rows), sorted((part, key) for part, key, _ in load_capacity.CHECK_AGAINST_STANDARD))


if __name__ == "__main__":
    unittest.main()
