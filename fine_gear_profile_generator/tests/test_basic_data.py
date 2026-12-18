"""Basic gear data in ISO 21771-1 terms (``core/basic_data.py``).

The values are report only.  They are checked against the closed formulas of
ISO 21771-1:2024 (clause numbers only; the text is not reproduced here):
working pitch diameters (5.3.5), tip clearance (5.3.8), form over dimension
(5.5.5), path of contact (5.5.6), backlash (5.6), sliding factor (5.7.6),
specific sliding (5.7.7) and the transverse tooth thickness on a circle (4.x,
used for the tip thickness of 9.10).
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
from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core.models import (
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
)


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, module=1.0, alpha=20.0, backlash=0.05,
                beta=0.0, method="rack_trochoid", tooth_edge=0.1):
    return GearPairParameters(
        module=module, pressure_angle_deg=alpha, backlash_factor=backlash, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=tooth_edge,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(12, 8, 12), root_fillet_method=method,
        helix_angle_deg=beta,
    )


def inv(a):
    return np.tan(a) - a


PAIRS = [
    dict(),
    dict(z1=12, x1=0.4, z2=30, x2=0.0),
    dict(z1=20, x1=0.0, z2=-60, x2=0.0),
    dict(z1=28, x1=0.4098, z2=-85, x2=-0.6678, backlash=0.065),
    dict(z1=14, x1=0.3, z2=50, x2=-0.1, module=2.5, alpha=25.0),
    dict(beta=20.0),
    dict(z1=25, x1=0.0, z2=-40, x2=0.3, beta=15.0),
]


class BacklashTest(unittest.TestCase):
    """j_bn from the tooth thicknesses on the working pitch circles (5.6)."""

    def test_normal_backlash_is_twice_the_thinning(self):
        # Each flank of each gear is thinned by b m_n / 2 normal to the flank, and the
        # centre distance is the one of the unthinned pair, so j_bn = 2 b m_n.
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                mesh = gear_core.generate_gear_pair(params).basic.mesh
                self.assertAlmostEqual(mesh.backlash_normal,
                                       2 * params.backlash_factor * params.module, places=9)

    def test_backlash_relations(self):
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                mesh = gear_core.generate_gear_pair(params).basic.mesh
                a_wt = np.radians(mesh.working_pressure_angle_deg)
                beta = np.radians(params.helix_angle_deg)
                cos_beta_b = np.sqrt(1 - (np.sin(beta) * np.cos(np.radians(params.pressure_angle_deg))) ** 2)
                self.assertAlmostEqual(mesh.backlash_normal, mesh.backlash_transverse * cos_beta_b, places=12)
                self.assertAlmostEqual(mesh.backlash_circumferential * np.cos(a_wt),
                                       mesh.backlash_transverse, places=12)
                self.assertAlmostEqual(mesh.backlash_radial,
                                       mesh.backlash_circumferential / (2 * np.tan(a_wt)), places=12)

    def test_no_backlash_factor_no_backlash(self):
        for case in PAIRS:
            case = dict(case, backlash=0.0)
            with self.subTest(**case):
                mesh = gear_core.generate_gear_pair(make_params(**case)).basic.mesh
                self.assertAlmostEqual(mesh.backlash_normal, 0.0, places=10)


class DiameterTest(unittest.TestCase):

    def test_reference_base_and_working_diameters(self):
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(params)
                m_t, alpha_t = result.section.module, np.radians(result.section.pressure_angle_deg)
                a_w = abs(result.analysis.center_distance)
                g1, g2 = result.basic.gear1, result.basic.gear2
                for gear, spec in ((g1, params.driver), (g2, params.driven)):
                    self.assertAlmostEqual(gear.reference_diameter, abs(spec.teeth) * m_t, places=10)
                    self.assertAlmostEqual(gear.base_diameter,
                                           abs(spec.teeth) * m_t * np.cos(alpha_t), places=10)
                # 5.3.5: d_w1 = 2 a_w / (u + 1), signed for an internal pair.
                if params.driven.teeth > 0:
                    self.assertAlmostEqual(g1.working_diameter + g2.working_diameter, 2 * a_w, places=9)
                else:
                    self.assertAlmostEqual(g2.working_diameter - g1.working_diameter, 2 * a_w, places=9)
                self.assertAlmostEqual(g2.working_diameter / g1.working_diameter,
                                       abs(params.driven.teeth) / params.driver.teeth, places=10)

    def test_tip_clearance_of_unshifted_pair(self):
        # 5.3.8 with x1 = x2 = 0: c = (d* - a*) m, plus the tool infeed
        # b m / (2 sin alpha) of the backlash (9.6), which deepens the root.
        c = (0.25 + 0.05 / (2 * np.sin(np.deg2rad(20.0)))) * 2.0
        for z2 in (40, -60):
            with self.subTest(z2=z2):
                basic = gear_core.generate_gear_pair(
                    make_params(z1=20, x1=0.0, z2=z2, x2=0.0, module=2.0)).basic
                self.assertAlmostEqual(basic.gear1.tip_clearance, c, places=9)
                self.assertAlmostEqual(basic.gear2.tip_clearance, c, places=9)
                zero = gear_core.generate_gear_pair(make_params(
                    z1=20, x1=0.0, z2=z2, x2=0.0, module=2.0, backlash=0.0)).basic
                self.assertAlmostEqual(zero.gear1.tip_clearance, 0.5, places=9)
                self.assertAlmostEqual(zero.gear2.tip_clearance, 0.5, places=9)

    def test_root_circle_follows_the_generating_shift(self):
        # 9.6: x_E = x - b / (2 sin alpha); d_f = d - 2 m (d* - x_E), for a ring
        # (outer circle, signed x) d_f = |d| + 2 m (d* - x_E).  The tip follows x.
        for z2, x2, b in ((36, 0.0, 0.05), (36, 0.3, 0.1), (-60, 0.0, 0.05), (-60, -0.2, 0.0)):
            with self.subTest(z2=z2, x2=x2, b=b):
                basic = gear_core.generate_gear_pair(
                    make_params(z1=18, x1=0.2, z2=z2, x2=x2, module=2.0, backlash=b)).basic
                for gear, x in ((basic.gear1, 0.2), (basic.gear2, x2)):
                    x_e = x - b / (2 * np.sin(np.deg2rad(20.0)))
                    self.assertAlmostEqual(gear.generating_shift, x_e, places=12)
                    if gear.teeth > 0:
                        self.assertAlmostEqual(gear.root_diameter,
                                               gear.reference_diameter - 2 * 2.0 * (1.25 - x_e),
                                               places=9)
                    else:
                        self.assertAlmostEqual(gear.root_diameter,
                                               gear.reference_diameter + 2 * 2.0 * (1.25 - x_e),
                                               places=9)
                        self.assertAlmostEqual(gear.tip_diameter,
                                               gear.reference_diameter - 2 * 2.0 * (1.0 + x),
                                               places=9)

    def test_ring_circles(self):
        basic = gear_core.generate_gear_pair(make_params(z1=20, x1=0.0, z2=-60, x2=0.0)).basic
        ring = basic.gear2
        self.assertLess(ring.tip_diameter, ring.reference_diameter)
        self.assertGreater(ring.root_diameter, ring.reference_diameter)
        self.assertLessEqual(ring.tip_diameter, ring.tip_form_diameter)
        self.assertLess(ring.tip_form_diameter, ring.active_root_diameter)
        self.assertLess(ring.active_root_diameter, ring.root_form_diameter)


class TipThicknessTest(unittest.TestCase):

    def test_unshifted_tip_thickness(self):
        # s_a = d_a (psi on the tip circle), with the backlash thinning.
        basic = gear_core.generate_gear_pair(make_params(z1=20, x1=0.0, z2=40, x2=0.0)).basic
        a = np.radians(20.0)
        a_a = np.arccos(20 * np.cos(a) / 22)
        expected = 22 * ((np.pi / 2 - 0.05 / np.cos(a)) / 20 + inv(a) - inv(a_a))
        self.assertAlmostEqual(basic.gear1.tip_thickness, expected, places=10)
        self.assertEqual(basic.gear1.tip_thickness, basic.gear1.tip_thickness_normal)

    def test_thin_tip_note(self):
        # A small pinion with a large profile shift has a thin tip.
        basic = gear_core.generate_gear_pair(make_params(z1=10, x1=0.6, z2=30, x2=0.0)).basic
        self.assertLess(basic.gear1.tip_thickness_normal, 0.2)
        self.assertTrue(any("Tip thickness" in note for note in basic.gear1.notes))
        self.assertFalse(any("Tip thickness" in note for note in basic.gear2.notes))


class PathOfContactAndSlidingTest(unittest.TestCase):
    """Path of contact (5.5.6), sliding factor (5.7.6), specific sliding (5.7.7)."""

    def test_path_of_contact_matches_drawn_contact_ratio(self):
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(params)
                section = result.section
                p_bt = np.pi * section.module * np.cos(np.radians(section.pressure_angle_deg))
                self.assertAlmostEqual(result.basic.mesh.path_of_contact / p_bt,
                                       result.analysis.contact_ratio_drawn, places=9)

    def test_external_pair_against_closed_formulas(self):
        for case in PAIRS:
            if case.get("z2", 36) < 0:
                continue
            params = make_params(**case)
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(params)
                b = result.basic
                g1, g2 = b.gear1, b.gear2
                u = abs(params.driven.teeth) / params.driver.teeth
                a_wt = np.radians(b.mesh.working_pressure_angle_deg)
                span = abs(result.analysis.center_distance) * np.sin(a_wt)
                rho_a2 = np.sqrt((g2.active_tip_diameter / 2) ** 2 - (g2.base_diameter / 2) ** 2)
                rho_a1 = span - rho_a2
                rho_e1 = np.sqrt((g1.active_tip_diameter / 2) ** 2 - (g1.base_diameter / 2) ** 2)
                rho_e2 = span - rho_e1
                self.assertAlmostEqual(g1.specific_sliding_root, 1 - rho_a2 / (u * rho_a1), places=10)
                self.assertAlmostEqual(g2.specific_sliding_root, 1 - u * rho_e1 / rho_e2, places=10)
                self.assertAlmostEqual(g1.specific_sliding_tip, 1 - rho_e2 / (u * rho_e1), places=10)
                self.assertAlmostEqual(g2.specific_sliding_tip, 1 - u * rho_a1 / rho_a2, places=10)
                rho_c1 = g1.working_diameter / 2 * np.sin(a_wt)
                self.assertAlmostEqual(b.mesh.sliding_factor_a,
                                       2 * (rho_c1 - rho_a1) / g1.working_diameter * (1 + 1 / u), places=10)
                self.assertAlmostEqual(b.mesh.sliding_factor_e,
                                       2 * (rho_e1 - rho_c1) / g1.working_diameter * (1 + 1 / u), places=10)
                self.assertAlmostEqual(g1.active_root_diameter,
                                       2 * np.hypot(g1.base_diameter / 2, rho_a1), places=10)
                self.assertAlmostEqual(g1.form_over_dimension,
                                       (g1.active_root_diameter - g1.root_form_diameter) / 2, places=12)

    def test_no_sliding_at_the_pitch_point(self):
        # For any pair the sliding vanishes at C, so K_g grows from C towards A and E.
        for case in PAIRS:
            with self.subTest(**case):
                mesh = gear_core.generate_gear_pair(make_params(**case)).basic.mesh
                self.assertGreater(mesh.sliding_factor_a, 0.0)
                self.assertGreater(mesh.sliding_factor_e, 0.0)

    def test_matches_mating_fillet_form_over_dimension(self):
        result = gear_core.generate_gear_pair(make_params(method="mating_optimized"))
        info = result.gear1.fillet_info
        self.assertIsNotNone(info)
        self.assertAlmostEqual(result.basic.gear1.active_root_diameter, info.sap_diameter, places=6)


class OutputTest(unittest.TestCase):

    def test_headless_prints_and_records_the_basic_data(self):
        with tempfile.TemporaryDirectory() as out:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = fgpg_main.run_headless_mode(output_dir=out, name="basic")
            self.assertEqual(code, 0)
            text = buffer.getvalue()
            self.assertIn("Basic data (Gear 1): d = 18.0000", text)
            self.assertIn("Basic data (mesh): backlash j_bn = 0.1000", text)
            with open(os.path.join(out, "basic.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        basic = record["results"]["basic_data"]
        self.assertAlmostEqual(basic["gear1"]["reference_diameter_mm"], 18.0)
        self.assertAlmostEqual(basic["mesh"]["backlash_normal_j_bn_mm"], 0.1)


if __name__ == "__main__":
    unittest.main()
