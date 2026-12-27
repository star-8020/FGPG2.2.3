"""Basic gear data in ISO 21771-1 terms (``core/basic_data.py``).

The values are report only.  They are checked against the closed formulas of
ISO 21771-1:2024 (clause numbers only; the text is not reproduced here):
working pitch diameters (5.3.5), tip clearance (5.3.8), form over dimension
(5.5.5), path of contact (5.5.6), backlash (5.6), sliding factor (5.7.6),
specific sliding (5.7.7) and the transverse tooth thickness on a circle (4.x,
used for the tip thickness of 9.10).
"""

from __future__ import annotations

import functools
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import basic_data, gear_core
from fine_gear_profile_generator.core.models import (
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
)


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, module=1.0, alpha=20.0, backlash=0.05,
                beta=0.0, method="rack_trochoid", tooth_edge=0.1, addendum=1.0, dedendum=1.25,
                **extra):
    return GearPairParameters(
        module=module, pressure_angle_deg=alpha, backlash_factor=backlash, addendum_factor=addendum,
        dedendum_factor=dedendum, hob_edge_radius=0.2, tooth_edge_radius=tooth_edge,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(12, 8, 12), root_fillet_method=method,
        helix_angle_deg=beta, **extra,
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
        # b m / (2 sin alpha) of the backlash (9.5), which deepens the root.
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
        # 9.5: x_E = x - b / (2 sin alpha); 9.6: d_f = d - 2 m (d* - x_E), for a ring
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

    def test_undercut_ends_the_path_of_contact(self):
        # 5.5.2, Formulas 81, 82, 88 and 89: where the mate's tip reaches past the end
        # of the involute, d_Nf = d_Ff and the mate's active tip diameter follows from
        # it.  The path then covers the drawn flanks only (5.5.9).
        for case in (dict(z1=8, x1=0.0, z2=60, x2=0.0, module=2.5, backlash=0.0),
                     dict(z1=10, x1=0.0, z2=40, x2=0.0),
                     dict(z1=10, x1=0.0, z2=40, x2=0.0, beta=20.0),
                     dict(z1=60, x1=0.0, z2=8, x2=0.0),
                     dict(z1=9, x1=0.0, z2=9, x2=0.0),
                     dict(z1=10, x1=0.0, z2=-60, x2=0.0)):
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(make_params(**case))
                b = result.basic
                gears = (b.gear1, b.gear2)
                limited = [g.mate_tip_past_involute is not None for g in gears]
                self.assertTrue(any(limited))
                a_wt = np.radians(b.mesh.working_pressure_angle_deg)
                span = abs(result.analysis.center_distance) * np.sin(a_wt)
                ring = b.gear2.teeth < 0

                def roll(diameter, gear):
                    return np.sqrt((diameter / 2) ** 2 - (gear.base_diameter / 2) ** 2)

                for gear, mate, hit in zip(gears, gears[::-1], limited, strict=True):
                    if not hit:
                        self.assertGreaterEqual(gear.form_over_dimension, 0.0)
                        self.assertAlmostEqual(mate.active_tip_diameter, mate.tip_form_diameter, places=10)
                        continue
                    self.assertAlmostEqual(gear.active_root_diameter, gear.root_form_diameter, places=9)
                    self.assertAlmostEqual(gear.form_over_dimension, 0.0, places=9)
                    self.assertGreater(gear.mate_tip_past_involute, 0.0)
                    start = roll(gear.root_form_diameter, gear)
                    self.assertAlmostEqual(roll(mate.active_tip_diameter, mate),
                                           span + start if ring else span - start, places=9)
                    self.assertAlmostEqual(
                        abs(roll(mate.tip_form_diameter, mate) - roll(mate.active_tip_diameter, mate)),
                        gear.mate_tip_past_involute, places=9)
                    self.assertTrue(any("d_Ff limits" in line for line in gear.lines(1.0)))
                section = result.section
                p_bt = np.pi * section.module * np.cos(np.radians(section.pressure_angle_deg))
                self.assertAlmostEqual(b.mesh.path_of_contact / p_bt,
                                       result.analysis.contact_ratio_drawn, places=9)

    def test_undercut_example_values(self):
        # m 2.5, z 8/60, x 0, b 0.05: worked out apart from FGPG, with d_Ff of the
        # pinion from the trochoid (clause 10), then 5.5.2 and 5.7.6.
        b = gear_core.generate_gear_pair(make_params(
            z1=8, x1=0.0, z2=60, x2=0.0, module=2.5)).basic
        self.assertAlmostEqual(b.gear1.active_root_diameter, 19.18074, places=4)
        self.assertAlmostEqual(b.mesh.path_of_contact, 6.19227, places=4)
        self.assertAlmostEqual(b.gear2.active_tip_diameter, 151.05503, places=4)
        self.assertAlmostEqual(b.mesh.sliding_factor_a, 0.170419, places=5)

    def test_undercut_keeps_the_stress_estimates(self):
        # The stress estimates keep the path from tip form to tip form circle until
        # they are checked against the ISO 6336 texts.
        params = make_params(z1=10, x1=0.0, z2=40, x2=0.0, face_width=10.0, torque_t1=5.0)
        result = gear_core.generate_gear_pair(params)
        full = functools.partial(basic_data.pair_basic_data, limit_to_involute=False)
        with mock.patch.object(basic_data, "pair_basic_data", full):
            unlimited = gear_core.generate_gear_pair(params)
        self.assertEqual(result.contact, unlimited.contact)
        self.assertEqual(result.rating, unlimited.rating)
        self.assertNotEqual(result.basic.mesh.path_of_contact, unlimited.basic.mesh.path_of_contact)

    def test_matches_mating_fillet_form_over_dimension(self):
        result = gear_core.generate_gear_pair(make_params(method="mating_optimized"))
        info = result.gear1.fillet_info
        self.assertIsNotNone(info)
        self.assertAlmostEqual(result.basic.gear1.active_root_diameter, info.sap_diameter, places=6)


def _beta_b(params):
    beta = np.radians(params.helix_angle_deg)
    return np.arcsin(np.sin(beta) * np.cos(np.radians(params.pressure_angle_deg)))


class LineOfActionTest(unittest.TestCase):
    """Points A to E (5.5.6), radii of curvature (5.5.7, 4.9, 7.4), depths (4.7, 5.3.7)."""

    def test_points_and_paths(self):
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(params)
                b = result.basic
                g1, g2 = b.gear1, b.gear2
                a_wt = np.radians(b.mesh.working_pressure_angle_deg)
                # 5.5.7: rho_C = d_w / 2 sin alpha_wt for both gears.
                self.assertAlmostEqual(g1.curvature_points["C"], g1.working_diameter / 2 * np.sin(a_wt), places=10)
                self.assertAlmostEqual(g2.curvature_points["C"], g2.working_diameter / 2 * np.sin(a_wt), places=10)
                # 5.5.6 Formulas 96, 97: g_a1 = CE, g_f1 = AC, together g_alpha.
                rho_na1 = np.sqrt((g1.active_tip_diameter / 2) ** 2 - (g1.base_diameter / 2) ** 2)
                self.assertAlmostEqual(b.mesh.addendum_path, rho_na1 - g1.curvature_points["C"], places=10)
                self.assertAlmostEqual(b.mesh.addendum_path + b.mesh.dedendum_path,
                                       b.mesh.path_of_contact, places=10)
                # E is the pinion tip, A the gear's tip.
                self.assertAlmostEqual(g1.curvature_points["E"], rho_na1, places=10)
                rho_na2 = np.sqrt((g2.active_tip_diameter / 2) ** 2 - (g2.base_diameter / 2) ** 2)
                self.assertAlmostEqual(g2.curvature_points["A"], rho_na2, places=10)
                p_bt = np.pi * result.section.module * np.cos(np.radians(result.section.pressure_angle_deg))
                self.assertAlmostEqual(b.mesh.base_pitch, p_bt, places=12)
                if g1.single_contact_low is not None:
                    # B is one base pitch from E, D one from A.
                    self.assertAlmostEqual(g1.curvature_points["E"] - g1.curvature_points["B"], p_bt, places=10)
                    self.assertAlmostEqual(g1.curvature_points["D"] - g1.curvature_points["A"], p_bt, places=10)
                    self.assertAlmostEqual(
                        g1.single_contact_low,
                        2 * np.hypot(g1.base_diameter / 2, g1.curvature_points["B"]), places=10)
                    self.assertAlmostEqual(
                        g2.single_contact_high,
                        2 * np.hypot(g2.base_diameter / 2, g2.curvature_points["B"]), places=10)

    def test_highest_point_of_single_contact_is_the_load_point(self):
        # The Y_F load point (ISO 6336-3) is the outer point of single tooth contact.
        for case in (dict(), dict(z1=14, x1=0.3, z2=50, x2=-0.1, module=2.5, alpha=25.0)):
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(make_params(**case))
                for basic, gear in ((result.basic.gear1, result.gear1), (result.basic.gear2, result.gear2)):
                    self.assertAlmostEqual(basic.single_contact_high,
                                           gear.root_strength.load_diameter, places=6)

    def test_no_single_contact_range_outside_one_to_two(self):
        result = gear_core.generate_gear_pair(make_params(
            z1=40, x1=0.0, z2=80, alpha=14.5, addendum=1.3, dedendum=1.6))
        self.assertGreater(result.analysis.contact_ratio_drawn, 2)
        self.assertIsNone(result.basic.gear1.single_contact_low)
        self.assertIsNone(result.basic.mesh.equivalent_curvature["B"])
        self.assertIsNotNone(result.basic.mesh.equivalent_curvature["C"])

    def test_equivalent_radius_of_curvature(self):
        # 7.4 with 4.9: 1/rho_red = 1/rho_1n + 1/rho_2n, rho_n = rho_t / cos(beta_b); a
        # ring flank is concave.
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                b = gear_core.generate_gear_pair(params).basic
                cos_bb = np.cos(_beta_b(params))
                r1, r2 = b.gear1.curvature_points["C"], b.gear2.curvature_points["C"]
                sign = -1 if params.driven.teeth < 0 else 1
                expected = 1 / (1 / r1 + sign / r2) / cos_bb
                self.assertAlmostEqual(b.mesh.equivalent_curvature["C"], expected, places=9)

    def test_depths(self):
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                result = gear_core.generate_gear_pair(params)
                b = result.basic
                for g in (b.gear1, b.gear2):
                    self.assertAlmostEqual(g.addendum + g.dedendum, g.tooth_depth, places=12)
                    self.assertAlmostEqual(g.tooth_depth, abs(g.tip_diameter - g.root_diameter) / 2, places=12)
                # 5.3.7 Formula 73, signed (a ring's d_a and a_w are negative).
                sign = -1 if params.driven.teeth < 0 else 1
                h_w = (b.gear1.tip_diameter + sign * b.gear2.tip_diameter) / 2 \
                    - sign * abs(result.analysis.center_distance)
                self.assertAlmostEqual(b.mesh.working_depth, h_w, places=10)

    def test_involute_length(self):
        # 4.4.11 Formula 23: L_yt = r_b tan^2(alpha_yt) / 2 from the base circle.
        b = gear_core.generate_gear_pair(make_params()).basic
        g = b.gear1
        rb = g.base_diameter / 2
        tan_fa = np.sqrt((g.tip_form_diameter / g.base_diameter) ** 2 - 1)
        tan_ff = np.sqrt((g.root_form_diameter / g.base_diameter) ** 2 - 1)
        self.assertAlmostEqual(g.involute_length, rb * (tan_fa ** 2 - tan_ff ** 2) / 2, places=10)
        self.assertAlmostEqual(g.roll_tip_form, rb * tan_fa, places=10)


class AngularBacklashTest(unittest.TestCase):

    def test_formula_128(self):
        # 5.6.6: phi_j = 2 j_bn / (m_n z cos alpha_n).
        for case in PAIRS:
            params = make_params(**case)
            with self.subTest(**case):
                mesh = gear_core.generate_gear_pair(params).basic.mesh
                for phi, spec in zip(mesh.angular_backlash_deg, (params.driver, params.driven), strict=True):
                    expected = 2 * mesh.backlash_normal / (
                        params.module * abs(spec.teeth) * np.cos(np.radians(params.pressure_angle_deg)))
                    self.assertAlmostEqual(np.radians(phi), expected, places=12)


class HelicalMeshTest(unittest.TestCase):
    """beta_b, beta_w (5.3.6), pitches (4.5), lead (4.4.6), contact lines (5.5.10)."""

    def test_spur_pair_has_no_helical_values(self):
        b = gear_core.generate_gear_pair(make_params()).basic
        self.assertIsNone(b.mesh.base_helix_angle_deg)
        self.assertIsNone(b.gear1.lead)

    def test_helix_values(self):
        params = make_params(beta=20.0)
        result = gear_core.generate_gear_pair(params)
        b = result.basic
        beta, alpha_t = np.radians(20.0), np.radians(result.section.pressure_angle_deg)
        beta_b = np.arctan(np.tan(beta) * np.cos(alpha_t))
        self.assertAlmostEqual(np.radians(b.mesh.base_helix_angle_deg), beta_b, places=12)
        # Formula 71 against tan(beta_w) = tan(beta) d_w / d.
        self.assertAlmostEqual(np.tan(np.radians(b.mesh.working_helix_angle_deg)),
                               np.tan(beta) * b.gear1.working_diameter / b.gear1.reference_diameter,
                               places=12)
        self.assertAlmostEqual(b.mesh.normal_pitch, np.pi, places=12)
        self.assertAlmostEqual(b.mesh.axial_pitch, np.pi / np.sin(beta), places=12)
        self.assertAlmostEqual(b.gear1.lead, np.pi * b.gear1.reference_diameter / np.tan(beta), places=9)
        self.assertIsNone(b.mesh.contact_lines_sum)  # no face width given

    def test_contact_lines_against_a_sampled_mesh(self):
        for width in (5.0, 10.0, 23.7):
            params = make_params(beta=15.0, face_width=width)
            with self.subTest(width=width):
                mesh = gear_core.generate_gear_pair(params).basic.mesh
                beta_b = _beta_b(params)
                g, p_bt = mesh.path_of_contact, mesh.base_pitch
                self.assertAlmostEqual(mesh.contact_line_max,
                                       min(g / np.sin(beta_b), width / np.cos(beta_b)), places=10)
                # Sample the zone of action: lines y -> u = c + y tan(beta_b) a base pitch apart.
                ys = np.linspace(0, width, 4001)
                dy = ys[1] - ys[0]
                sums = []
                for c in np.linspace(0, p_bt, 241, endpoint=False):
                    total = 0.0
                    for k in range(-20, 21):
                        u = c + k * p_bt + ys * np.tan(beta_b)
                        inside = (u >= 0) & (u <= g)
                        total += inside.sum() * dy / np.cos(beta_b)
                    sums.append(total)
                lo, hi = mesh.contact_lines_sum
                self.assertAlmostEqual(lo, min(sums), delta=0.02)
                self.assertAlmostEqual(hi, max(sums), delta=0.02)
                # The mean sum is eps_alpha b / cos(beta_b).
                self.assertAlmostEqual(np.mean(sums), g / p_bt * width / np.cos(beta_b), delta=0.02)
                self.assertAlmostEqual(mesh.overlap_roll_length,
                                       width * np.tan(np.radians(mesh.working_helix_angle_deg)), places=10)


class ChamferTipThicknessTest(unittest.TestCase):

    def test_chamfered_tip_thickness_is_reported_and_checked(self):
        # 9.10: the tip chamfer is counted in the minimum tip thickness.
        plain = gear_core.generate_gear_pair(make_params(z1=12, x1=0.3, z2=30)).basic.gear1
        chamfered = gear_core.generate_gear_pair(make_params(
            z1=12, x1=0.3, z2=30, tip_chamfer_height=0.3, tip_chamfer_angle_deg=40.0)).basic.gear1
        self.assertIsNone(plain.tip_thickness_chamfered)
        self.assertLess(chamfered.tip_thickness_chamfered, 0.2)
        self.assertGreater(plain.tip_thickness_normal, 0.2)
        self.assertAlmostEqual(chamfered.tip_thickness, plain.tip_thickness, places=12)
        self.assertFalse(any("Tip thickness" in n for n in plain.notes))
        self.assertTrue(any("s_aK" in n for n in chamfered.notes))


class VelocityTest(unittest.TestCase):
    """Velocities of the mesh (5.7.1 to 5.7.5) from the speed n1 of gear 1."""

    def test_no_speed_no_velocities(self):
        mesh = gear_core.generate_gear_pair(make_params()).basic.mesh
        self.assertIsNone(mesh.angular_velocity)
        self.assertIsNone(mesh.to_dict()["sliding_velocity_A_E_m_s"])

    def test_against_formulas(self):
        for case in PAIRS:
            params = make_params(speed_n1=1450.0, **case)
            with self.subTest(**case):
                b = gear_core.generate_gear_pair(params).basic
                mesh, g1, g2 = b.mesh, b.gear1, b.gear2
                w1 = np.pi * 1450.0 / 30  # Formula 130
                self.assertAlmostEqual(mesh.angular_velocity[0], w1, places=12)
                self.assertAlmostEqual(mesh.angular_velocity[1] * abs(g2.teeth), w1 * g1.teeth, places=9)
                self.assertAlmostEqual(mesh.reference_velocity, w1 * g1.reference_diameter / 2000, places=12)
                self.assertAlmostEqual(mesh.pitch_line_velocity, w1 * g1.working_diameter / 2000, places=12)
                # 5.7.3: the same normal velocity on both base circles.
                self.assertAlmostEqual(mesh.normal_velocity, w1 * g1.base_diameter / 2000, places=12)
                self.assertAlmostEqual(mesh.normal_velocity,
                                       mesh.angular_velocity[1] * g2.base_diameter / 2000, places=12)
                # 5.7.5: v_g = |v_r1 - v_r2| = omega1 / 1000 (1 + 1/u) g_alpha_y (u < 0 for a ring).
                u = (g2.teeth / g1.teeth)
                for i, key in enumerate("AE"):
                    v_r1, v_r2 = mesh.rolling_velocity[key]
                    self.assertAlmostEqual(mesh.sliding_velocity[i], abs(v_r1 - v_r2), places=12)
                    g_y = abs(g1.curvature_points[key] - g1.curvature_points["C"])
                    self.assertAlmostEqual(mesh.sliding_velocity[i], w1 / 1000 * (1 + 1 / u) * g_y,
                                           places=10)

    def test_inputs(self):
        params = make_params(speed_n1=3000.0)
        self.assertEqual(GearPairParameters.from_dict(params.to_calculation_dict()).speed_n1, 3000.0)
        with self.assertRaisesRegex(ValueError, "Speed n1"):
            make_params(speed_n1=-1.0)
        with tempfile.TemporaryDirectory() as out:
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = fgpg_main.run_headless_mode(output_dir=out, name="speed",
                                                   overrides={'speed_n1': 1500.0})
            self.assertEqual(code, 0)
            self.assertIn("omega1 = 157.080", buffer.getvalue())
            with open(os.path.join(out, "speed.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        self.assertEqual(record["inputs"]["speed_n1"], 1500.0)
        self.assertAlmostEqual(record["results"]["basic_data"]["mesh"]["pitch_line_velocity_m_s"],
                               np.pi * 1500 / 30 * 18.1299 / 2000, places=4)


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
        self.assertIn("single_tooth_contact_high_diameter_mm", basic["gear1"])
        self.assertIn("equivalent_radius_of_curvature_normal_mm", basic["mesh"])
        self.assertIn("Basic data (mesh): angular backlash", text)


if __name__ == "__main__":
    unittest.main()
