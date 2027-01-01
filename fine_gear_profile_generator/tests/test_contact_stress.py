"""Hertz contact stress along the path of contact (``core/contact_stress.py``, issue #40).

Checked against closed formulas: the Hertz pressure of two cylinders in line
contact, the equivalent radius of curvature of ISO 21771-1 (7.4) at the pitch
point, and the nominal flank stress of ISO 6336-2 (zone factor Z_H, elasticity
factor Z_E; for a spur pair in single contact at C the two must agree, and the
ratio of the pressures at B and C is M_1).  Clause numbers only.

The relief recommendation (second half of issue #40) is checked against the
ISO 6336-1 method B single stiffness worked out by hand, the single tooth
contact points of the basic data, and by drawing the suggested relief.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import contact_stress, gear_core
from fine_gear_profile_generator.core.models import GearPairParameters
from fine_gear_profile_generator.tests.test_basic_data import PAIRS, make_params


def run(**kwargs):
    return gear_core.generate_gear_pair(make_params(**kwargs))


class InputsTest(unittest.TestCase):

    def test_nothing_without_a_torque(self):
        self.assertIsNone(run(face_width=10.0).contact)
        self.assertIsNone(run().contact)

    def test_torque_needs_the_face_width(self):
        report = run(torque_t1=2.0).contact
        self.assertIsNotNone(report.note)
        self.assertIn("face width", report.lines()[0])
        self.assertIsNone(report.maximum)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "Torque T1"):
            make_params(torque_t1=-1.0)
        with self.assertRaisesRegex(ValueError, "Modulus of elasticity of gear 1"):
            make_params(elastic_modulus=0.0)
        with self.assertRaisesRegex(ValueError, "Poisson's ratio of gear 2"):
            make_params(driven_poisson_ratio=0.5)

    def test_parameter_file_round_trip(self):
        params = make_params(torque_t1=3.5, face_width=8.0, driven_elastic_modulus=110000.0,
                             driven_poisson_ratio=0.34)
        back = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(back.torque_t1, 3.5)
        self.assertEqual(back.material('driver'), (206000.0, 0.3))
        self.assertEqual(back.material('driven'), (110000.0, 0.34))
        old = {k: v for k, v in params.to_calculation_dict().items()
               if k not in ("T1", "YOUNG", "POISSON", "YOUNG2", "POISSON2")}
        older = GearPairParameters.from_dict(old)  # files written before the torque existed
        self.assertEqual((older.torque_t1, older.material('driven')), (0.0, (206000.0, 0.3)))


class FormulaTest(unittest.TestCase):

    def test_elasticity_factor_of_steel(self):
        # ISO 6336-2 tabulates Z_E = 189.8 sqrt(N/mm^2) for steel on steel.
        self.assertAlmostEqual(contact_stress.elasticity_factor(206000, 0.3, 206000, 0.3), 189.8, places=1)

    def test_spur_pitch_point_against_hertz(self):
        torque, width = 2.0, 10.0
        result = run(torque_t1=torque, face_width=width)
        report, b = result.contact, result.basic
        alpha_wt = np.deg2rad(b.mesh.working_pressure_angle_deg)
        rb1, rb2 = b.gear1.base_diameter / 2, b.gear2.base_diameter / 2
        rho1, rho2 = rb1 * np.tan(alpha_wt), rb2 * np.tan(alpha_wt)
        rho = rho1 * rho2 / (rho1 + rho2)
        w = 2000 * torque / b.gear1.base_diameter / width  # C lies in single contact
        e_star = 1 / ((1 - 0.3 ** 2) / 206000 * 2)  # plane strain modulus of the pair
        self.assertEqual(report.pairs["C"], 1)
        self.assertAlmostEqual(report.points["C"], np.sqrt(w * e_star / (np.pi * rho)), places=9)

    def test_spur_single_contact_agrees_with_iso_6336(self):
        for case in PAIRS:
            if case.get("beta"):
                continue
            with self.subTest(**case):
                report = run(torque_t1=5.0, face_width=12.0, **case).contact
                iso = report.iso
                # sigma_H0 / Z_eps is the Hertz pressure at C carried by one pair alone.
                single_c = report.points["C"] * np.sqrt(report.pairs["C"])
                self.assertAlmostEqual(single_c, iso.nominal_stress / iso.contact_ratio_factor, places=6)
                if iso.m1 is not None:
                    self.assertEqual(report.pairs["B"], 1)
                    self.assertAlmostEqual(report.points["B"] / single_c, iso.m1, places=9)
                    self.assertAlmostEqual(iso.single_pair_factor_pinion, max(1.0, iso.m1), places=12)

    def test_load_sharing_and_scaling(self):
        base = run(torque_t1=2.0, face_width=10.0).contact
        self.assertEqual([base.pairs[k] for k in "ABCDE"], [2, 1, 1, 1, 2])
        self.assertAlmostEqual(base.line_load["A"] * 2, base.line_load["B"], places=9)
        more = run(torque_t1=8.0, face_width=10.0).contact
        wider = run(torque_t1=2.0, face_width=40.0).contact
        for key in "ABCDE":
            self.assertAlmostEqual(more.points[key], 2 * base.points[key], places=6)
            self.assertAlmostEqual(wider.points[key], base.points[key] / 2, places=6)
        self.assertEqual(base.maximum, max(s for _, _, s in base.curve))
        self.assertGreaterEqual(base.maximum, max(v for v in base.points.values()))

    def test_softer_mate_lowers_the_stress(self):
        steel = run(torque_t1=2.0, face_width=10.0).contact
        bronze = run(torque_t1=2.0, face_width=10.0, driven_elastic_modulus=110000.0,
                     driven_poisson_ratio=0.34).contact
        z_e = contact_stress.elasticity_factor(206000, 0.3, 110000, 0.34)
        self.assertAlmostEqual(bronze.elasticity_factor, z_e, places=12)
        self.assertAlmostEqual(bronze.points["C"] / steel.points["C"], z_e / steel.elasticity_factor,
                               places=12)

    def test_helical_uses_the_least_contact_line_sum(self):
        result = run(torque_t1=5.0, face_width=20.0, beta=20.0)
        report, mesh = result.contact, result.basic.mesh
        self.assertTrue(report.helical)
        self.assertAlmostEqual(report.contact_lines_min, mesh.contact_lines_sum[0], places=12)
        w = report.normal_force / mesh.contact_lines_sum[0]
        rho = mesh.equivalent_curvature["C"]  # normal plane
        self.assertAlmostEqual(report.points["C"], report.elasticity_factor * np.sqrt(w / rho), places=9)
        beta_b = np.deg2rad(mesh.base_helix_angle_deg)
        self.assertAlmostEqual(report.normal_force, report.base_force / np.cos(beta_b), places=9)
        self.assertGreater(report.iso.helix_angle_factor, 1.0)

    def test_internal_pair(self):
        report = run(torque_t1=5.0, face_width=20.0, z1=28, x1=0.4098, z2=-85, x2=-0.6678,
                     backlash=0.065).contact
        self.assertIsNone(report.iso.single_pair_factor_pinion)
        self.assertEqual(report.iso.pinion, 1)
        # A concave ring flank: lower stress than the same pinion on an external mate at C.
        external = run(torque_t1=5.0, face_width=20.0, z1=28, x1=0.4098, z2=85, x2=0.0).contact
        self.assertLess(report.points["C"], external.points["C"])


class ReliefTest(unittest.TestCase):

    def test_single_stiffness_by_hand(self):
        # Default pair: z = 18/36, x = 0.2/0, h_fP = 1.25 m, alpha = 20 deg (ISO 6336-1 method B).
        q = (0.04723 + 0.15551 / 18 + 0.25791 / 36 - 0.00635 * 0.2 - 0.11654 * 0.2 / 18
             + 0.00529 * 0.2 ** 2)
        c_b = 1 + 0.5 * (1.2 - 1.25)
        self.assertAlmostEqual(contact_stress.single_stiffness(make_params()), 0.8 * c_b / q, places=12)
        # A shorter dedendum, a ring and a helix angle change it as the method says.
        self.assertGreater(contact_stress.single_stiffness(make_params(dedendum=1.1)),
                           contact_stress.single_stiffness(make_params()))
        ring = make_params(z1=20, x1=0.0, z2=-60, x2=0.0)
        q_ring = 0.04723 + 0.15551 / 20
        self.assertAlmostEqual(contact_stress.single_stiffness(ring), 0.8 * c_b / q_ring, places=12)
        self.assertLess(contact_stress.single_stiffness(make_params(beta=20.0)),
                        contact_stress.single_stiffness(make_params()))

    def test_amount_and_start_diameters(self):
        result = run(torque_t1=2.0, face_width=10.0)
        report, b = result.contact, result.basic
        rec = report.relief
        eps = b.mesh.path_of_contact / b.mesh.base_pitch
        self.assertAlmostEqual(rec.mesh_stiffness, rec.single_stiffness * (0.75 * eps + 0.25), places=12)
        self.assertAlmostEqual(rec.deflection, report.iso.tangential_force / (10.0 * rec.single_stiffness) / 1000,
                               places=15)
        tip1, tip2 = rec.reliefs
        self.assertEqual((tip1.gear, tip1.kind, tip2.gear, tip2.kind), (1, "tip", 2, "tip"))
        for relief, gear in ((tip1, b.gear1), (tip2, b.gear2)):
            self.assertEqual(relief.amount, rec.deflection)
            # Long relief from the point of single contact next to the tip, to the active tip.
            self.assertAlmostEqual(relief.long_start, gear.single_contact_high, places=9)
            self.assertAlmostEqual(relief.end_diameter, gear.active_tip_diameter, places=9)
            self.assertLess(relief.long_start, relief.short_start)
            self.assertLess(relief.short_start, relief.end_diameter)
            self.assertIsNone(relief.given)
        double = run(torque_t1=4.0, face_width=10.0).contact.relief
        self.assertAlmostEqual(double.deflection, 2 * rec.deflection, places=15)

    def test_suggested_relief_can_be_drawn(self):
        for extra in (dict(), dict(beta=20.0), dict(z1=24, x1=0.0, z2=30, x2=0.3)):
            with self.subTest(**extra):
                rec = run(torque_t1=20.0, face_width=10.0, **extra).contact.relief
                tip1, tip2 = rec.reliefs
                for start in ("long_start", "short_start"):
                    drawn = run(torque_t1=20.0, face_width=10.0, tip_relief=tip1.amount,
                                tip_relief_diameter=getattr(tip1, start), driven_tip_relief=tip2.amount,
                                driven_tip_relief_diameter=getattr(tip2, start), **extra)
                    self.assertTrue(any("tip relief" in n for n in drawn.gear1.notes))
                    given = drawn.contact.relief.reliefs[0].given
                    self.assertEqual(given, (tip1.amount, getattr(tip1, start)))

    def test_internal_pair_gets_a_pinion_root_relief(self):
        result = run(torque_t1=5.0, face_width=20.0, z1=28, x1=0.4098, z2=-85, x2=-0.6678, backlash=0.065)
        rec, g1 = result.contact.relief, result.basic.gear1
        self.assertEqual([(r.gear, r.kind) for r in rec.reliefs], [(1, "tip"), (1, "root")])
        root = rec.reliefs[1]
        self.assertAlmostEqual(root.long_start, g1.single_contact_low, places=9)
        self.assertGreater(root.long_start, root.short_start)
        self.assertGreater(root.short_start, root.end_diameter)
        self.assertIn("given as a root relief of the pinion", rec.note)
        self.assertTrue(any(line.startswith("Relief suggestion gear 1 root") for line in result.contact.lines()))


class OutputTest(unittest.TestCase):

    def test_headless_prints_and_records(self):
        with tempfile.TemporaryDirectory() as out:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = fgpg_main.run_headless_mode(output_dir=out, name="hertz",
                                                   overrides={'torque_t1': 2.0, 'face_width': 10.0})
            self.assertEqual(code, 0)
            text = buffer.getvalue()
            self.assertIn("Contact stress  : T1 = 2 N m, b = 10.0000 mm", text)
            self.assertIn("ISO 6336-2 nominal (K = 1)", text)
            self.assertIn("Relief suggestion gear 2 tip", text)
            with open(os.path.join(out, "hertz.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        self.assertEqual(record["inputs"]["torque_t1"], 2.0)
        contact = record["results"]["contact_stress"]
        self.assertAlmostEqual(contact["sigma_H_at_points_MPa"]["C"], 625.819, places=2)
        self.assertEqual(len(contact["curve_d1_d2_sigma_H"]), contact_stress.SAMPLES + 2)

    def test_default_run_has_no_contact_stress(self):
        with tempfile.TemporaryDirectory() as out:
            with redirect_stdout(io.StringIO()) as buffer:
                fgpg_main.run_headless_mode(output_dir=out, name="plain")
            with open(os.path.join(out, "plain.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        self.assertNotIn("contact_stress", record["results"])
        self.assertNotIn("Contact stress", buffer.getvalue())


if __name__ == "__main__":
    unittest.main()
