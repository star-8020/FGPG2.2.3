"""Inputs and frames of the 3D model (core.model3d, FlankLineModification)."""

import unittest
from dataclasses import replace

import numpy as np

from fine_gear_profile_generator.core import gear_core, model3d, projection
from fine_gear_profile_generator.core.models import (FlankLineModification, GearPairParameters,
                                                     parse_flank_lines)
from fine_gear_profile_generator.main import _apply_overrides
from fine_gear_profile_generator.utils import config_manager, output_naming

BASE = config_manager.get_default_gear_pair_parameters()
HELICAL = replace(BASE, helix_angle_deg=20.0, face_width=20.0)


def _internal(params):
    return replace(params, driven=replace(params.driven, teeth=-60))


class HelixTests(unittest.TestCase):

    def test_hands(self):
        self.assertIsNone(model3d.helix_hand(BASE, 'driver'))
        self.assertEqual(model3d.helix_hand(HELICAL, 'driver'), 'right')
        self.assertEqual(model3d.helix_hand(HELICAL, 'driven'), 'left')
        left = replace(HELICAL, helix_hand='left')
        self.assertEqual(model3d.helix_hand(left, 'driven'), 'right')
        # An internal pair has helices of the same hand.
        self.assertEqual(model3d.helix_hand(_internal(HELICAL), 'driven'), 'right')

    def test_spur_sections_do_not_turn(self):
        np.testing.assert_array_equal(model3d.section_turn(BASE, 'driver', [0.0, 5.0]), [0.0, 0.0])

    def test_right_hand_turns_clockwise_into_the_gear(self):
        r = model3d.reference_radius(HELICAL, 'driver')
        turn = float(model3d.section_turn(HELICAL, 'driver', 10.0))
        self.assertLess(turn, 0.0)
        # On the reference cylinder the helix makes the helix angle with the axis.
        self.assertAlmostEqual(-turn * r / 10.0, np.tan(np.deg2rad(20.0)), places=12)
        self.assertGreater(float(model3d.section_turn(replace(HELICAL, helix_hand='left'),
                                                      'driver', 10.0)), 0.0)

    def test_annex_e_lead(self):
        # The same reduced lead as the axial section (ISO 21771-1, E.3): x = p_z2 * phi.
        r = model3d.reference_radius(HELICAL, 'driver')
        lead = projection.reduced_lead(r, 20.0, True)
        self.assertAlmostEqual(float(model3d.section_turn(HELICAL, 'driver', lead)), -1.0, places=12)

    def test_sections_stay_in_mesh(self):
        # Going into the face, each section turns as the gears would roll:
        # an external mate the other way by z1/z2, an internal mate the same way.
        for params, sign in ((HELICAL, -1.0), (_internal(HELICAL), 1.0)):
            with self.subTest(internal=params.driven.teeth < 0):
                z1, z2 = params.driver.teeth, abs(params.driven.teeth)
                t1 = float(model3d.section_turn(params, 'driver', 7.0))
                t2 = float(model3d.section_turn(params, 'driven', 7.0))
                self.assertAlmostEqual(t2 / t1, sign * z1 / z2, places=12)


class FaceWidthTests(unittest.TestCase):

    def test_defaults_keep_the_overlap_ratio(self):
        self.assertEqual(model3d.common_face_width(HELICAL), 20.0)
        self.assertEqual(HELICAL.gear_face_width('driven'), 20.0)
        self.assertEqual(model3d.face_range(HELICAL, 'driven'), (0.0, -20.0))
        self.assertEqual(model3d.common_face_width(BASE), 0.0)

    def test_narrow_or_offset_gear_2(self):
        narrow = replace(HELICAL, driven_face_width=15.0)
        self.assertEqual(model3d.common_face_width(narrow), 15.0)
        shifted = replace(narrow, axial_offset=10.0)
        self.assertEqual(model3d.face_range(shifted, 'driven'), (-10.0, -25.0))
        self.assertEqual(model3d.common_face_width(shifted), 10.0)
        apart = replace(narrow, axial_offset=30.0)
        self.assertEqual(model3d.common_face_width(apart), 0.0)
        wide = gear_core.generate_gear_pair(HELICAL).analysis.overlap_ratio
        part = gear_core.generate_gear_pair(shifted).analysis.overlap_ratio
        self.assertAlmostEqual(part, wide * 10.0 / 20.0, places=12)

    def test_negative_face_width_2(self):
        with self.assertRaises(ValueError):
            replace(HELICAL, driven_face_width=-1.0)


class BodyTests(unittest.TestCase):

    def test_bore_is_a_hole(self):
        params = replace(BASE, driver_bore_diameter=8.0)
        result = gear_core.generate_gear_pair(params)
        shape = model3d.section_outline(params, 'driver', result.gear1)
        self.assertEqual(len(shape.holes), 1)
        self.assertEqual([s.role for s in shape.holes[0]], ['bore'])
        self.assertAlmostEqual(shape.holes[0][0].curve.radius, 4.0)
        self.assertEqual(model3d.section_outline(params, 'driven', result.gear2).holes, [])

    def test_bore_must_fit(self):
        with self.assertRaises(ValueError):
            gear_core.generate_gear_pair(replace(BASE, driver_bore_diameter=16.0))  # d_f ~ 15.75
        with self.assertRaises(ValueError):
            replace(BASE, driven_bore_diameter=-1.0)
        with self.assertRaises(ValueError):
            gear_core.generate_gear_pair(replace(_internal(BASE), driven_bore_diameter=10.0))

    def test_ring_rim(self):
        params = _internal(BASE)
        result = gear_core.generate_gear_pair(params)
        shape = model3d.section_outline(params, 'driven', result.gear2)
        rim = shape.outer[0].curve.radius
        root = max(float(np.max(np.hypot(*s.points().T))) for s in shape.holes[0])
        self.assertAlmostEqual(rim, root + model3d.DEFAULT_RIM_THICKNESS * params.module, places=9)
        given = replace(params, rim_diameter=80.0)
        self.assertEqual(model3d.section_outline(given, 'driven', result.gear2).outer[0].curve.radius,
                         40.0)
        with self.assertRaises(ValueError):
            gear_core.generate_gear_pair(replace(params, rim_diameter=60.0))

    def test_placement_as_the_dxf(self):
        result = gear_core.generate_gear_pair(BASE)
        centre, turn = model3d.placement(BASE, 'driven', result.gear2.teeth,
                                         result.analysis.center_distance)
        self.assertAlmostEqual(centre[0], result.analysis.center_distance)
        self.assertAlmostEqual(turn, np.pi + np.pi / 36)
        self.assertEqual(model3d.placement(BASE, 'driver', 18, 27.0), ((0.0, 0.0), 0.0))


class FlankLineTests(unittest.TestCase):

    def test_slope_crowning_end_relief(self):
        f = FlankLineModification(helix_slope=0.004, crowning=0.006, crowning_centre=5.0)
        self.assertAlmostEqual(float(f.amount(0.0, 20.0)), 0.006 * (5 / 15) ** 2)
        self.assertAlmostEqual(float(f.amount(5.0, 20.0)), 0.004 * 5 / 20)
        self.assertAlmostEqual(float(f.amount(20.0, 20.0)), 0.004 + 0.006)
        e = FlankLineModification(end_relief_I=0.01, end_relief_length_I=4.0,
                                  end_relief_II=0.02, end_relief_length_II=2.0)
        np.testing.assert_allclose(e.amount([0.0, 2.0, 4.0, 10.0, 18.0, 19.0, 20.0], 20.0),
                                   [0.01, 0.005, 0.0, 0.0, 0.0, 0.01, 0.02], atol=1e-15)

    def test_twists_follow_iso_definitions(self):
        b = 20.0
        sa = FlankLineModification(profile_twist=0.003)
        # S_alpha = C_H_alpha_I - C_H_alpha_II (profile slope: tip minus root form).
        slope_at = lambda f, y: float(f.amount(y, b, 1.0) - f.amount(y, b, 0.0))  # noqa: E731
        self.assertAlmostEqual(slope_at(sa, 0.0) - slope_at(sa, b), 0.003)
        sb = FlankLineModification(flank_line_twist=0.002)
        # S_beta = C_H_beta_Na - C_H_beta_Nf (helix slope: face II minus face I).
        helix_at = lambda f, u: float(f.amount(b, b, u) - f.amount(0.0, b, u))  # noqa: E731
        self.assertAlmostEqual(helix_at(sb, 1.0) - helix_at(sb, 0.0), 0.002)

    def test_checks(self):
        with self.assertRaises(ValueError):  # needs the face width
            replace(BASE, flank_lines={'gear1': {'both': {'C_beta': 0.005}}})
        with self.assertRaises(ValueError):
            replace(HELICAL, flank_lines={'gear1': {'left': {'C_beta_I': 0.01}}})  # no length
        with self.assertRaises(ValueError):
            replace(HELICAL, flank_lines={'gear2': {'right': {'C_beta_I': 0.01, 'L_C_beta_I': 12,
                                                              'C_beta_II': 0.01, 'L_C_beta_II': 12}}})
        with self.assertRaises(ValueError):
            replace(HELICAL, flank_lines={'gear1': {'both': {'b_C_beta': 25, 'C_beta': 0.01}}})
        with self.assertRaises(ValueError):
            parse_flank_lines({'gear3': {}})
        with self.assertRaises(ValueError):
            parse_flank_lines({'gear1': {'top': {}}})
        with self.assertRaises(ValueError):
            parse_flank_lines({'gear1': {'left': {'C_gamma': 1}}})

    def test_sides(self):
        params = replace(HELICAL, flank_lines={'gear1': {'both': {'C_beta': 0.005},
                                                         'left': {'C_H_beta': -0.002}}})
        self.assertEqual(params.flank_line('driver', 'right'), FlankLineModification(crowning=0.005))
        self.assertEqual(params.flank_line('driver', 'left'), FlankLineModification(helix_slope=-0.002))
        self.assertTrue(params.flank_line('driven', 'left').is_zero)

    def test_section_is_unchanged(self):
        plain = gear_core.generate_gear_pair(HELICAL)
        modified = gear_core.generate_gear_pair(replace(
            HELICAL, driven_face_width=15.0, driver_bore_diameter=6.0,
            flank_lines={'gear1': {'both': {'C_beta': 0.005, 'S_alpha': 0.002}}}))
        self.assertEqual(plain.gear1.profile.elements, modified.gear1.profile.elements)
        self.assertEqual(plain.gear2.profile.elements, modified.gear2.profile.elements)


class ParameterFileTests(unittest.TestCase):

    PARAMS = replace(HELICAL, driven_face_width=15.0, axial_offset=2.5, driver_bore_diameter=6.0,
                     driven_bore_diameter=10.0,
                     flank_lines={'gear1': {'both': {'C_beta': 0.005}},
                                  'gear2': {'right': {'C_H_beta': 0.003, 'S_beta': 0.001}}})

    def test_calculation_dict_round_trip(self):
        again = GearPairParameters.from_dict(self.PARAMS.to_calculation_dict())
        for name in ('driven_face_width', 'axial_offset', 'driver_bore_diameter',
                     'driven_bore_diameter', 'rim_diameter', 'flank_lines'):
            self.assertEqual(getattr(again, name), getattr(self.PARAMS, name), name)

    def test_record_inputs_round_trip(self):
        inputs = output_naming.inputs_from_parameters(self.PARAMS)
        config = config_manager.config_with_inputs(config_manager.load_app_config(), inputs)
        again = config_manager.get_default_gear_pair_parameters(config)
        for name in ('driven_face_width', 'axial_offset', 'driver_bore_diameter',
                     'driven_bore_diameter', 'rim_diameter', 'flank_lines'):
            self.assertEqual(getattr(again, name), getattr(self.PARAMS, name), name)

    def test_command_line_values(self):
        params = _apply_overrides(_internal(HELICAL), {'face_width2': 12.0, 'axial_offset': 1.0,
                                                       'bore': 5.0, 'rim_diameter': 90.0})
        self.assertEqual((params.driven_face_width, params.axial_offset, params.driver_bore_diameter,
                          params.rim_diameter), (12.0, 1.0, 5.0, 90.0))


if __name__ == "__main__":
    unittest.main()
