"""Inputs and frames of the 3D model (core.model3d, FlankLineModification)."""

import unittest
from dataclasses import replace

import numpy as np

from fine_gear_profile_generator.core import gear_core, model3d, outline, projection, segmentation
from fine_gear_profile_generator.core.models import (Arc, FlankLineModification, GearPairParameters,
                                                     SegmentationSettings, Spline, TopographicModification,
                                                     parse_flank_lines)
from fine_gear_profile_generator.main import _apply_overrides
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils import config_manager, output_naming

BASE = with_counts(config_manager.get_default_gear_pair_parameters())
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

    def test_arc_crowning_and_parabolic_end_relief(self):
        # ISO 21771-1, 8.4.3: crowning "arc-shaped or parabolic"; 8.4.1: end relief
        # "linear or parabolic".
        b, c = 20.0, 0.006
        arc = FlankLineModification(crowning=c, crowning_shape="arc", crowning_centre=5.0)
        radius = (15.0 ** 2 + c ** 2) / (2 * c)
        y = np.linspace(0.0, b, 41)
        np.testing.assert_allclose(arc.amount(y, b), radius - np.sqrt(radius ** 2 - (y - 5.0) ** 2),
                                   atol=1e-15)
        self.assertAlmostEqual(float(arc.amount(20.0, b)), c, places=15)  # C_beta at the farther face
        self.assertAlmostEqual(float(arc.amount(5.0, b)), 0.0, places=15)
        # On the circle: equal distance from its centre (5, radius).
        np.testing.assert_allclose(np.hypot(y - 5.0, arc.amount(y, b) - radius), radius, rtol=1e-12)
        e = FlankLineModification(end_relief_I=0.01, end_relief_length_I=4.0, end_relief_II=0.02,
                                  end_relief_length_II=2.0, end_relief_shape="parabolic")
        np.testing.assert_allclose(e.amount([0.0, 2.0, 4.0, 10.0, 18.0, 19.0, 20.0], b),
                                   [0.01, 0.0025, 0.0, 0.0, 0.0, 0.005, 0.02], atol=1e-15)
        # Tangent to the flank line where it starts.
        h = 1e-6
        self.assertAlmostEqual(float(e.amount(4.0 - h, b)) / h, 0.0, places=4)

    def test_shapes_in_parameter_files(self):
        mods = parse_flank_lines({'gear1': {'both': {'C_beta': 0.005, 'crowning_shape': 'Arc',
                                                     'C_beta_II': 0.01, 'L_C_beta_II': 3.0,
                                                     'end_relief_shape': 'parabolic'}}})
        flank = mods['gear1']['left']
        self.assertEqual((flank.crowning_shape, flank.end_relief_shape), ('arc', 'parabolic'))
        self.assertEqual(flank.to_dict(), {'C_beta': 0.005, 'C_beta_II': 0.01, 'L_C_beta_II': 3.0,
                                           'crowning_shape': 'arc', 'end_relief_shape': 'parabolic'})
        self.assertEqual(FlankLineModification(crowning=0.01).to_dict(), {'C_beta': 0.01})
        self.assertTrue(FlankLineModification(crowning_shape='arc').is_zero)
        with self.assertRaisesRegex(ValueError, 'crowning_shape'):
            replace(HELICAL, flank_lines={'gear1': {'left': {'C_beta': 0.005, 'crowning_shape': 'elliptic'}}})
        with self.assertRaisesRegex(ValueError, 'end_relief_shape'):
            replace(HELICAL, flank_lines={'gear1': {'left': {'end_relief_shape': 'cubic'}}})

    def test_topography_grid(self):
        # ISO 21771-1, 8.5.1: C_i,j at the transverse sections i and flank lines j;
        # interpolated between them (NOTE), the edge values beyond.
        grid = TopographicModification(positions=(0.0, 5.0, 10.0, 20.0), diameters=(18.0, 19.5, 21.0),
                                       amounts=((0.0, 0.002, 0.004), (0.001, 0.0, 0.003),
                                                (0.002, 0.001, 0.0), (0.005, 0.004, 0.006)))
        for i, y in enumerate(grid.positions):
            for j, d in enumerate(grid.diameters):
                self.assertAlmostEqual(float(grid.amount(y, d)), grid.amounts[i][j], places=12)
        self.assertAlmostEqual(float(grid.amount(25.0, 30.0)), 0.006, places=12)
        self.assertAlmostEqual(float(grid.amount(-1.0, 10.0)), 0.0, places=12)
        flank = FlankLineModification(crowning=0.01, topography=grid)
        self.assertAlmostEqual(float(flank.amount(5.0, 20.0, 0.5, diameter=19.5)),
                               float(FlankLineModification(crowning=0.01).amount(5.0, 20.0)), places=12)
        self.assertAlmostEqual(float(flank.amount(5.0, 20.0, 0.5, diameter=21.0)),
                               float(FlankLineModification(crowning=0.01).amount(5.0, 20.0)) + 0.003, places=12)
        self.assertTrue(flank.varies_along_profile)
        with self.assertRaisesRegex(ValueError, 'diameter'):
            flank.amount(5.0, 20.0)
        self.assertTrue(FlankLineModification(topography=replace(grid, amounts=((0.0,) * 3,) * 4)).is_zero)
        with self.assertRaisesRegex(ValueError, 'increasing'):
            TopographicModification(positions=(0.0, 0.0), diameters=(18.0, 19.0), amounts=((0, 0), (0, 0)))
        with self.assertRaisesRegex(ValueError, 'rows'):
            TopographicModification(positions=(0.0, 5.0), diameters=(18.0, 19.0), amounts=((0, 0),))
        # Parameter files: under 'topography', with b_y, d_y and C as ISO names them.
        values = {'gear1': {'right': {'topography': grid.to_dict()}}}
        params = replace(HELICAL, flank_lines=values)
        self.assertEqual(params.flank_line('driver', 'right').topography, grid)
        self.assertEqual(params.flank_lines_dict(), values)
        with self.assertRaisesRegex(ValueError, 'face width'):
            replace(HELICAL, face_width=15.0, flank_lines=values)  # b_y up to 20 mm
        with self.assertRaisesRegex(ValueError, 'b_y'):
            parse_flank_lines({'gear1': {'left': {'topography': {'b_y': [0, 1], 'd_y': [18, 19]}}}})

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



def _dense_distance(points, curve_points):
    """Distance of each point from a polyline."""

    a, b = curve_points[:-1], curve_points[1:]
    ab = b - a
    out = []
    for p in points:
        t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
        out.append(float(np.min(np.hypot(*(p - (a + t[:, None] * ab)).T))))
    return np.array(out)


class ModifiedSectionTests(unittest.TestCase):
    """Flank line modifications in the transverse sections (model3d.modified_section)."""

    CROWNED = replace(HELICAL, flank_lines={'gear1': {'both': {'C_beta': 0.01}},
                                           'gear2': {'right': {'C_beta': 0.01}}})

    @staticmethod
    def _flank(segments, side):
        return np.vstack([s.points() for s in segments if s.role == 'flank' and s.side == side])

    def _pitch(self, params, gear_type, depth):
        result = gear_core.generate_gear_pair(params)
        geometry = result.gear2 if gear_type == 'driven' else result.gear1
        return geometry, model3d.modified_pitch(params, gear_type, geometry.profile, depth)

    def test_no_modifications_is_the_drawn_section(self):
        result = gear_core.generate_gear_pair(HELICAL)
        self.assertEqual(model3d.modified_section(HELICAL, 'driver', result.gear1, 7.0).outer,
                         model3d.section_outline(HELICAL, 'driver', result.gear1).outer)
        self.assertEqual(model3d.modification_breaks(HELICAL, 'driver'), [])

    def test_depth_normal_to_the_involute(self):
        # ISO 21771-1, 8.1: the modification is a depth normal to the involute in the
        # transverse section; material comes off (the space gets wider).
        dense = replace(self.CROWNED, segmentation=SegmentationSettings(400, 400, 400))
        for gear_type in ('driver', 'driven'):
            geometry, plain = self._pitch(dense, gear_type, 10.0)  # crowning centre: none
            _, crowned = self._pitch(self.CROWNED, gear_type, 0.0)  # face I: C_beta
            sides = ('left', 'right') if gear_type == 'driver' else ('right',)
            for side in ('left', 'right'):
                with self.subTest(gear_type, side=side):
                    # (the ends turn along the circles, past the ends of the plain flank)
                    depth = _dense_distance(self._flank(crowned, side)[1:-1], self._flank(plain, side))
                    expected = 0.01 if side in sides else 0.0
                    np.testing.assert_allclose(depth, expected, atol=2e-6)
            angles = {side: np.mean(np.arctan2(*self._flank(crowned, side).T[::-1])) for side in sides}
            plain_angles = {side: np.mean(np.arctan2(*self._flank(plain, side).T[::-1])) for side in sides}
            for side in sides:  # turned away from the space centre (+x)
                self.assertGreater(abs(angles[side]), abs(plain_angles[side]))

    def test_topography_in_the_sections(self):
        # The flank of the section at y is off the plain flank by the interpolated C(y, d).
        grid = {'b_y': [0.0, 10.0, 20.0], 'd_y': [18.0, 19.5, 21.5],
                'C': [[0.0, 0.004, 0.008], [0.002, 0.003, 0.0], [0.006, 0.0, 0.004]]}
        params = replace(HELICAL, flank_lines={'gear1': {'left': {'topography': grid}}})
        dense = replace(HELICAL, segmentation=SegmentationSettings(400, 400, 400))
        _, plain = self._pitch(dense, 'driver', 0.0)
        result = gear_core.generate_gear_pair(params)
        flank = params.flank_line('driver', 'left')
        for depth in (0.0, 7.0, 20.0):
            modified = model3d.modified_pitch(params, 'driver', result.gear1.profile, depth)
            points = self._flank(modified, 'left')[1:-1]
            depths = _dense_distance(points, self._flank(plain, 'left'))
            # (the point moved along the involute normal, so its diameter is nearly the plain one's)
            expected = flank.amount(depth, 20.0, 0.5, diameter=2 * np.hypot(*points.T))
            np.testing.assert_allclose(depths, np.abs(expected), atol=3e-6)  # distances are unsigned
        self.assertEqual(model3d.modification_breaks(params, 'driver'), [10.0])

    def _contact_line(self, params, gear_type, geometry, side, eps0):
        """Points (eps at each depth) of the line of contact through roll angle eps0 at
        face I, found from the involute helicoid itself, and the sign it moves by."""

        rb = model3d.base_radius(params, gear_type)
        pts = self._flank(geometry.profile.segments, side)
        radius = np.hypot(*pts.T)
        unwinds = np.sign(np.polyfit(radius, np.unwrap(np.arctan2(pts[:, 1], pts[:, 0])), 1)[0])
        return lambda y: eps0 - unwinds * float(model3d.section_turn(params, gear_type, y)), rb

    def test_lines_of_contact_are_generators(self):
        # The lines of contact of an involute helicoid are straight and tangent to the
        # base cylinder: eps + (or -) the section turn is constant along them.
        dense = replace(HELICAL, segmentation=SegmentationSettings(400, 400, 400))
        result = gear_core.generate_gear_pair(dense)
        for side in ('left', 'right'):
            line, rb = self._contact_line(dense, 'driver', result.gear1, side, 0.4)
            pts = self._flank(result.gear1.profile.segments, side)
            eps = np.sqrt(np.hypot(*pts.T) ** 2 - rb ** 2) / rb
            order = np.argsort(eps)

            def point(y, eps_y, eps=eps, order=order, pts=pts):
                x = np.interp(eps_y, eps[order], pts[order, 0])
                v = np.interp(eps_y, eps[order], pts[order, 1])
                t = float(model3d.section_turn(dense, 'driver', y))
                return np.array([x * np.cos(t) - v * np.sin(t), x * np.sin(t) + v * np.cos(t), -y])

            a, m, b = (point(y, line(y)) for y in (0.0, 3.0, 6.0))
            direction = (b - a) / np.linalg.norm(b - a)
            self.assertLess(np.linalg.norm(np.cross(m - a, direction)), 1e-6)
            normal = np.cross(direction, [0.0, 0.0, 1.0])
            self.assertAlmostEqual(abs(np.dot(a, normal)) / np.linalg.norm(normal), rb, places=5)

    def test_triangular_end_relief(self):
        # ISO 21771-1, 8.5.2: constant along the lines of contact, growing from the line
        # through the start roll angle towards the tip (C_Ta) or the root (C_Tf).
        mods = {'both': {'C_Ta': 0.01, 'xi_Ta': 30.0, 'C_Tf': 0.008, 'xi_Tf': 15.0}}
        params = replace(HELICAL, flank_lines={'gear1': mods})
        dense = replace(HELICAL, segmentation=SegmentationSettings(400, 400, 400))
        plain = gear_core.generate_gear_pair(dense).gear1.profile.segments
        geometry = gear_core.generate_gear_pair(params).gear1
        rb = model3d.base_radius(params, 'driver')
        for side in ('left', 'right'):
            reliefs = []
            for eps0 in (np.deg2rad(35.0), np.deg2rad(9.0), np.deg2rad(22.0)):
                line, _ = self._contact_line(params, 'driver', geometry, side, eps0)
                along = []
                for y in (0.0, 0.5, 1.0):
                    modified = self._flank(model3d.modified_pitch(params, 'driver', geometry.profile, y), side)
                    eps = np.sqrt(np.hypot(*modified.T) ** 2 - rb ** 2) / rb
                    if not eps.min() + 0.03 < line(y) < eps.max() - 0.03:  # clear of the flank ends
                        continue
                    depth = _dense_distance(modified[1:-1], self._flank(plain, side))
                    order = np.argsort(eps[1:-1])
                    along.append(float(np.interp(line(y), eps[1:-1][order], depth[order])))
                with self.subTest(side, eps0=np.rad2deg(eps0)):
                    self.assertGreaterEqual(len(along), 2)
                    np.testing.assert_allclose(along, along[0], atol=2e-5)  # one line, one amount
                reliefs.append(along[0])
            self.assertGreater(reliefs[0], 5e-4)  # towards the tip
            self.assertGreater(reliefs[1], 5e-4)  # towards the root
            self.assertLess(reliefs[2], 1e-6)  # between the start lines: none
        # Spur gears: the lines of contact are axial, so it is linear in the roll angle.
        spur = replace(BASE, face_width=10.0, flank_lines={'gear1': {'right': {'C_Ta': 0.01, 'xi_Ta': 30.0}}})
        geometry = gear_core.generate_gear_pair(spur).gear1
        flank = model3d.modified_pitch(spur, 'driver', geometry.profile, 3.0)
        plain = gear_core.generate_gear_pair(replace(spur, flank_lines={},
                                                     segmentation=SegmentationSettings(400, 400, 400)))
        pts = self._flank(flank, 'right')[1:-1]
        rb = model3d.base_radius(spur, 'driver')
        eps = np.sqrt(np.hypot(*pts.T) ** 2 - rb ** 2) / rb
        eps_a = np.sqrt(np.hypot(*self._flank(geometry.profile.segments, 'right')[-1]) ** 2 - rb ** 2) / rb
        expected = 0.01 * np.clip((eps - np.deg2rad(30.0)) / (eps_a - np.deg2rad(30.0)), 0.0, None)
        np.testing.assert_allclose(_dense_distance(pts, self._flank(plain.gear1.profile.segments, 'right')),
                                   expected, atol=2e-5)
        # The flank is two curves that meet at the corner where the relief starts.
        curves = [s for s in flank if s.role == 'flank' and s.side == 'right']
        self.assertEqual([s.smooth for s in curves][1:], [False])
        self.assertAlmostEqual(np.sqrt(np.hypot(*curves[1].start) ** 2 - rb ** 2) / rb, np.deg2rad(30.0), places=6)
        with self.assertRaisesRegex(ValueError, 'usable flank'):
            model3d.modified_pitch(replace(spur, flank_lines={'gear1': {'right': {'C_Ta': 0.01, 'xi_Ta': 60.0}}}),
                                   'driver', geometry.profile, 0.0)
        with self.assertRaisesRegex(ValueError, 'nearer the tip'):
            model3d.modified_pitch(replace(spur, flank_lines={'gear1': {'right': {
                'C_Ta': 0.01, 'xi_Ta': 15.0, 'C_Tf': 0.01, 'xi_Tf': 30.0}}}), 'driver', geometry.profile, 0.0)
        with self.assertRaisesRegex(ValueError, 'xi_Ta'):
            replace(spur, flank_lines={'gear1': {'right': {'C_Ta': 0.01}}})

    def test_triangular_end_relief_sections_have_the_same_curves(self):
        # A loft needs the same curves in every section, also where the start line has left the flank;
        # the breaks are where it reaches an end of the flank or the last strip before it.
        mods = {'both': {'C_Ta': 0.03, 'xi_Ta': 32.0, 'C_Tf': 0.01, 'xi_Tf': 14.0}}
        params = replace(HELICAL, module=2.0, face_width=30.0, flank_lines={'gear1': mods})
        geometry = gear_core.generate_gear_pair(params).gear1
        breaks = model3d.triangular_breaks(params, 'driver', geometry.profile)
        self.assertGreater(len(breaks), 2)
        self.assertEqual(breaks, sorted(breaks))
        self.assertTrue(all(0.0 < y < 30.0 for y in breaks))
        chains = [model3d.modified_pitch(params, 'driver', geometry.profile, float(y))
                  for y in [*breaks, *np.linspace(0.0, 30.0, 9)]]
        for chain in chains:
            self.assertEqual([(s.role, s.side, len(s.points())) for s in chain if s.role == 'flank'],
                             [(s.role, s.side, len(s.points())) for s in chains[0] if s.role == 'flank'])
            self.assertEqual(sum(s.role == 'flank' for s in chain), 6)
            self.assertLess(outline.chain_gap(chain), 1e-9)
        # Next to a break the section hardly changes: nothing jumps where the line leaves the flank.
        for y in breaks:
            before, after = (model3d.modified_pitch(params, 'driver', geometry.profile, y + d) for d in (-1e-6, 1e-6))
            for a, b in zip(before, after, strict=True):
                self.assertLess(np.abs(a.points() - b.points()).max(), 2e-6)
                self.assertLess(np.abs(np.subtract(a.start_tangent, b.start_tangent)).max(), 1e-6)
        self.assertEqual(model3d.triangular_breaks(replace(params, helix_angle_deg=0.0), 'driver',
                                                   geometry.profile), [])

    def test_ring_flanks_turn_towards_the_space(self):
        params = _internal(replace(self.CROWNED, flank_lines={'gear2': {'both': {'C_beta': 0.01}}}))
        result = gear_core.generate_gear_pair(params)
        plain = result.gear2.profile.segments
        crowned = model3d.modified_pitch(params, 'driven', result.gear2.profile, 0.0)
        for side in ('left', 'right'):
            before = np.mean(np.abs(np.arctan2(*self._flank(plain, side).T[::-1])))
            after = np.mean(np.abs(np.arctan2(*self._flank(crowned, side).T[::-1])))
            # The drawn space is a ring tooth: material off makes it narrower.
            self.assertAlmostEqual(before - after, 0.01 / model3d.base_radius(params, 'driven'), places=9)

    def test_profile_position_and_neighbours(self):
        # S_alpha changes the modification along the profile: at face I by +S_alpha/2
        # at the tip form and 0 at the root form.  The root fillet moves with the
        # flank's root end, the tip round with its tip end (bent near the flank to meet
        # it tangentially); lands keep their circles.
        params = replace(HELICAL, flank_lines={'gear1': {'right': {'S_alpha': 0.02}}})
        geometry, twisted = self._pitch(params, 'driver', 0.0)
        rb = model3d.base_radius(params, 'driver')
        for old, new in zip(geometry.profile.segments, twisted, strict=True):
            a, b = old.points(), new.points()
            if len(a) != len(b) or type(old.curve) is not type(new.curve):  # bent near the flank (G1): the ends
                a, b = a[[0, -1]], b[[0, -1]]
            turn = (np.arctan2(b[:, 1], b[:, 0]) - np.arctan2(a[:, 1], a[:, 0])) * rb
            np.testing.assert_allclose(np.hypot(*b.T), np.hypot(*a.T), atol=1e-12)
            if old.side != 'right':
                if old.role != 'top_land':
                    np.testing.assert_allclose(turn, 0.0, atol=1e-15)
                continue
            with self.subTest(old.role):
                if old.role == 'root_fillet':
                    np.testing.assert_allclose(turn, 0.0, atol=1e-15)
                elif old.role == 'flank':
                    self.assertAlmostEqual(turn[0], 0.0, places=12)
                    self.assertAlmostEqual(turn[-1], 0.01, places=12)
                    self.assertTrue(np.all(np.diff(turn) > 0))
                elif old.role == 'tip_round':
                    np.testing.assert_allclose(turn, 0.01, atol=1e-12)
                elif old.role == 'top_land':
                    self.assertAlmostEqual(turn[0], 0.01, places=12)
                    self.assertAlmostEqual(turn[-1], 0.0, places=12)  # on the tooth centre line
        self.assertLess(outline.chain_gap(twisted), 1e-12)

    def test_twisted_flank_with_a_shape_tolerance(self):
        """The counts are chosen for the plain flank; a modification that changes along it gets
        more points and the exact end tangents, so the section stays within the tolerance too."""
        tolerance = 1e-4
        for mods in ({'S_alpha': 0.02}, {'S_beta': 0.02}):
            params = replace(BASE, module=3.0, face_width=30.0, flank_lines={'gear1': {'both': mods}})
            fitted = replace(params, segmentation=replace(BASE.segmentation, tolerance=tolerance))
            many = replace(params, segmentation=SegmentationSettings(involute=1000, edge=15, root_round=1000))
            fitted_gear, exact_gear = (gear_core.generate_gear_pair(p).gear1 for p in (fitted, many))
            for depth in (0.0, 30.0):
                chain = model3d.modified_pitch(fitted, 'driver', fitted_gear.profile, depth)
                exact = np.vstack([s.points(400) for s in
                                   model3d.modified_pitch(many, 'driver', exact_gear.profile, depth)])
                exact = segmentation._Exact.of_points(segmentation._distinct(exact))
                for seg in chain:
                    if isinstance(seg.curve, Spline):
                        drawn = segmentation.step_reading(seg.points(), seg.start_tangent, seg.end_tangent)
                        with self.subTest(mods, depth=depth, role=seg.role, side=seg.side):
                            self.assertLessEqual(exact.distance(drawn).max(), tolerance * 1.01)

    def test_fillet_meets_a_twisted_flank_tangentially(self):
        # A modification that changes along the profile turns the flank's tangent; the
        # root fillet and the tip round bend over G1_BLEND_LENGTH x m to meet it (G1),
        # and stay the turned plain curves beyond that.
        cases = {'rack': HELICAL, 'mating': replace(HELICAL, root_fillet_method='mating_optimized'),
                 'ring': _internal(HELICAL)}
        mods = {'both': {'S_alpha': 0.01, 'S_beta': 0.01,
                         'topography': {'b_y': [0.0, 20.0], 'd_y': [17.0, 22.0, 80.0],
                                        'C': [[0.0, 0.004, 0.0], [0.003, 0.0, 0.0]]}}}
        blend = model3d.G1_BLEND_LENGTH * HELICAL.module
        for name, base in cases.items():
            gear_type = 'driven' if name == 'ring' else 'driver'
            params = replace(base, flank_lines={'gear2' if name == 'ring' else 'gear1': mods})
            geometry = getattr(gear_core.generate_gear_pair(params), 'gear2' if name == 'ring' else 'gear1')
            plain = geometry.profile.segments
            for depth in (0.0, 13.0):
                chain = model3d.modified_pitch(params, gear_type, geometry.profile, depth)
                for k in range(1, len(chain)):
                    if 'flank' not in (chain[k - 1].role, chain[k].role) or not plain[k].smooth:
                        continue
                    with self.subTest(name, depth=depth, join=(chain[k - 1].role, chain[k].role)):
                        np.testing.assert_allclose(chain[k - 1].end_tangent, chain[k].start_tangent, atol=1e-12)
                if name == 'mating':
                    continue
                for old, new in zip(plain, chain, strict=True):
                    if old.role not in ('root_fillet', 'tip_round'):
                        continue
                    # Beyond the blend the curve is the plain one turned as a whole (by
                    # its turn at the other end, a land), within it 0.15 x blend x the
                    # flank's tangent turn rate at most.
                    pts = new.points()
                    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(pts, axis=0).T))])
                    land_end = 0 if old.role == ('tip_round' if old.side == 'left' else 'root_fillet') else -1
                    turn = (np.arctan2(pts[land_end, 1], pts[land_end, 0])
                            - np.arctan2(old.points()[land_end, 1], old.points()[land_end, 0]))
                    c, sn = np.cos(turn), np.sin(turn)
                    rigid = (old.points(4000) if isinstance(old.curve, Arc) else model3d._resampled(old, 4000)) \
                        @ np.array([[c, sn], [-sn, c]])
                    off = _dense_distance(pts, rigid)
                    far = (s > blend + 1e-9) & (s[-1] - s > blend + 1e-9)
                    with self.subTest(name, depth=depth, curve=(old.role, old.side)):
                        self.assertLess(off[far].max() if far.any() else 0.0, 2e-6)
                        self.assertLess(off.max(), 1e-3)


    def test_outlines_stay_closed(self):
        mods = {'gear1': {'left': {'C_beta': 0.01, 'C_beta_I': 0.01, 'L_C_beta_I': 2.0},
                          'right': {'C_H_beta': 0.005, 'S_beta': 0.006, 'C_beta_II': 0.02, 'L_C_beta_II': 3.0}},
                'gear2': {'both': {'C_beta': 0.01, 'S_alpha': -0.004}}}
        cases = {
            'rack': replace(HELICAL, flank_lines=mods),
            'mating': replace(HELICAL, flank_lines=mods, root_fillet_method='mating_optimized'),
            'relief': replace(HELICAL, flank_lines=mods, tip_relief=0.01, tip_relief_diameter=21.0),
            'chamfer': replace(HELICAL, flank_lines=mods, tip_chamfer_height=0.1),
            'ring': _internal(replace(HELICAL, flank_lines=mods)),
            'full round ring root': _internal(replace(HELICAL, flank_lines=mods, root_fillet_method='mating_optimized')),
            'full round tip': replace(HELICAL, flank_lines=mods, tooth_edge_radius=0.6),
        }
        for name, params in cases.items():
            result = gear_core.generate_gear_pair(params)
            for gear_type, geometry in (('driver', result.gear1), ('driven', result.gear2)):
                for depth in (0.0, 1.0, 10.0, 18.5, 20.0):
                    with self.subTest(name, gear=gear_type, depth=depth):
                        shape = model3d.modified_section(params, gear_type, geometry, depth)
                        for loop in shape.loops:
                            self.assertLess(outline.chain_gap(loop, closed=True), 1e-12)
        self.assertEqual(model3d.modification_breaks(cases['rack'], 'driver'), [2.0, 17.0])
        self.assertEqual(model3d.modification_breaks(cases['rack'], 'driven'), [])

    def test_round_that_the_pitch_cuts_on_a_centre_line(self):
        # The full root round of a ring and the full tip round of an external tooth end the pitch on a
        # tooth centre line (issue #132): the halves of two pitches meet there, at the mean turn of
        # their flanks, and go over into each other smoothly; the radii do not change.
        ring = _internal(replace(HELICAL, root_fillet_method='mating_optimized'))
        for name, base, gear, role in (('ring', ring, 'gear2', 'root_fillet'),
                                       ('tip', replace(HELICAL, tooth_edge_radius=0.6), 'gear1', 'tip_round')):
            for mods in ({'both': {'C_beta': 0.05}}, {'left': {'C_beta': 0.02}},
                         {'both': {'S_beta': -0.02}}, {'both': {'S_alpha': 0.01, 'S_beta': 0.01, 'C_beta': 0.01}}):
                params = replace(base, flank_lines={gear: mods})
                gear_type = 'driven' if gear == 'gear2' else 'driver'
                geometry = getattr(gear_core.generate_gear_pair(params), gear)
                plain = geometry.profile.segments
                self.assertEqual((plain[0].role, plain[-1].role), (role, role))
                chain = model3d.modified_pitch(params, gear_type, geometry.profile, 20.0)
                pitch = 2 * np.pi / abs(geometry.teeth)
                c, s = np.cos(pitch), np.sin(pitch)
                turned = np.array([[c, -s], [s, c]])
                angle = {}
                for k in (0, -1):
                    pts, old = chain[k].points(), plain[k].points()
                    for end in (0, -1):
                        self.assertAlmostEqual(np.hypot(*pts[end]), np.hypot(*old[end]), places=12)
                        angle[k, end] = (np.arctan2(pts[end, 1], pts[end, 0]) - np.arctan2(old[end, 1], old[end, 0]))
                with self.subTest(name, mods=mods):
                    self.assertLess(np.hypot(*(turned @ chain[0].start - chain[-1].end)), 1e-12)
                    np.testing.assert_allclose(turned @ chain[0].start_tangent, chain[-1].end_tangent, atol=1e-12)
                    self.assertAlmostEqual(angle[0, 0], 0.5 * (angle[0, -1] + angle[-1, 0]), places=12)
                    self.assertGreater(max(abs(angle[0, -1]), abs(angle[-1, 0])), 1e-5)

    def test_rounds_over_both_flanks_meet_them_tangentially(self):
        # Issue #135: with crowning alone the turn of such a round changed evenly along it, and the
        # round met each flank at an angle (0.7 to 1.2 deg at 10 um, 6 deg at 50 um).
        mating = replace(HELICAL, root_fillet_method='mating_optimized')
        cases = {'root': (mating, 'gear1', 'root_fillet'), 'ring root': (_internal(mating), 'gear2', 'root_fillet'),
                 'tip': (replace(HELICAL, tooth_edge_radius=0.6), 'gear1', 'tip_round'),
                 'rack root': (replace(HELICAL, hob_edge_radius=0.6), 'gear1', 'root_fillet'),
                 'ring tip': (_internal(replace(HELICAL, tooth_edge_radius=0.9)), 'gear2', 'tip_round')}
        for name, (base, gear, role) in cases.items():
            for mods in ({'both': {'C_beta': 0.05}}, {'left': {'C_beta': 0.01}}, {'both': {'C_H_beta': -0.02}},
                         {'both': {'C_beta': 0.01, 'S_beta': 0.01}}):
                params = replace(base, flank_lines={gear: mods})
                gear_type = 'driven' if gear == 'gear2' else 'driver'
                geometry = getattr(gear_core.generate_gear_pair(params), gear)
                plain = geometry.profile.segments
                chain = model3d.modified_pitch(params, gear_type, geometry.profile, 20.0)
                joins = 0
                for k in range(1, len(chain)):
                    if {chain[k - 1].role, chain[k].role} != {'flank', role} or not plain[k].smooth:
                        continue
                    joins += 1
                    with self.subTest(name, mods=mods, join=k):
                        np.testing.assert_allclose(chain[k - 1].end_tangent, chain[k].start_tangent, atol=1e-12)
                with self.subTest(name, mods=mods):
                    self.assertEqual(joins, 2)
                    for old, new in zip(plain, chain, strict=True):
                        if new.role != role:
                            continue
                        # The points only turn, by an amount between those of the flanks.
                        points = new.points()
                        if isinstance(old.curve, Arc):
                            before = old.points(len(points))
                        elif len(old.points()) == len(points):
                            before = old.points()
                        else:
                            before = model3d._resampled(old, len(points))
                        np.testing.assert_allclose(np.hypot(*points.T), np.hypot(*before.T), atol=1e-12)
                        turn = np.arctan2(*points.T[::-1]) - np.arctan2(*before.T[::-1])
                        if 'S_beta' not in mods.get('both', {}):
                            self.assertGreater(min(np.diff(turn).min(), 0.0) if turn[-1] > turn[0]
                                               else -max(np.diff(turn).max(), 0.0), -1e-15)

    def test_full_round_root_of_a_rack_in_two_fillets(self):
        # A rack tip round at its largest (c = 0.510 at 20 deg) leaves two fillets that meet on the
        # space centre line: they stay together there, at the mean turn, whatever each flank does.
        base = replace(HELICAL, hob_edge_radius=0.6)
        for mods in ({'both': {'C_beta': 0.05}}, {'left': {'C_beta': 0.02}}, {'both': {'S_alpha': 0.01, 'S_beta': 0.01}}):
            params = replace(base, flank_lines={'gear1': mods})
            geometry = gear_core.generate_gear_pair(params).gear1
            roles = [s.role for s in geometry.profile.segments]
            self.assertIn(('root_fillet', 'root_fillet'), list(zip(roles, roles[1:], strict=False)))
            k = roles.index('root_fillet')
            chain = model3d.modified_pitch(params, 'driver', geometry.profile, 20.0)
            with self.subTest(mods=mods):
                self.assertLess(outline.chain_gap(chain), 1e-12)
                np.testing.assert_allclose(chain[k].end_tangent, chain[k + 1].start_tangent, atol=1e-12)
                self.assertAlmostEqual(np.hypot(*chain[k].end), np.hypot(*geometry.profile.segments[k].end), places=12)

    def test_flanks_of_a_pointed_tooth_end_where_they_meet(self):
        # Issue #134: a pointed tooth has no land that takes up the flanks' turns.  Each section's flanks
        # are the involutes turned by the modification at their own place, up to where they meet: nearer
        # the axis with material off, farther out with material added (for a ring's root the other way).
        spur = replace(BASE, face_width=10.0, driver=replace(BASE.driver, teeth=12, profile_shift=0.9))
        helical = replace(spur, helix_angle_deg=20.0, driver=replace(spur.driver, profile_shift=0.95))
        ring = replace(BASE, face_width=10.0, pressure_angle_deg=25.0, tooth_edge_radius=0.0,
                       driver=replace(BASE.driver, teeth=12),
                       driven=replace(BASE.driven, teeth=-20, profile_shift=-0.5))
        mods = {'off': ({'both': {'C_beta': 0.01}}, 1), 'added': ({'both': {'C_H_beta': -0.01}}, -1),
                'twist': ({'both': {'S_alpha': 0.01, 'S_beta': -0.01}}, -1), 'one': ({'left': {'C_beta': 0.02}}, 1)}
        for name, base, gear in (('spur', spur, 'gear1'), ('helical', helical, 'gear1'), ('ring', ring, 'gear2'),
                                 ('profile slope', replace(spur, profile_slope=-0.02), 'gear1')):
            gear_type = 'driven' if gear == 'gear2' else 'driver'
            for kind, (values, off) in mods.items():
                params = replace(base, flank_lines={gear: values})
                geometry = getattr(gear_core.generate_gear_pair(params), gear)
                plain, rb = geometry.profile.segments, model3d.base_radius(params, gear_type)
                self.assertEqual((plain[0].role, plain[-1].role), ('flank', 'flank'))
                relief = geometry.profile.flank_modification

                def polar(rho, rb=rb, relief=relief):
                    return rho / rb - np.arctan(rho / rb) + (0.0 if relief is None else relief.amount(rho) / rb)

                chain = model3d.modified_pitch(params, gear_type, geometry.profile, 10.0)
                with self.subTest(name, mods=kind):
                    shape = model3d.modified_section(params, gear_type, geometry, 10.0)
                    self.assertLess(max(outline.chain_gap(loop, closed=True) for loop in shape.loops), 1e-12)
                    for k, way in ((0, -1), (-1, 1)):
                        side = plain[k].side
                        end = plain[k].end if k else plain[k].start
                        points = chain[k].points()
                        radii = np.hypot(*points.T)
                        rho, drawn = (np.sqrt(np.sum(np.atleast_2d(p) ** 2, axis=1) - rb ** 2) for p in (points, end))
                        rolls = model3d._flank_frame(params, gear_type, geometry.profile, side)
                        u = (rho - rolls.rolls[0]) / (rolls.rolls[1] - rolls.rolls[0])
                        amount = params.flank_line(gear_type, side).amount(10.0, 10.0, u)
                        expected = np.arctan2(end[1], end[0]) + way * (polar(rho) - polar(drawn)) + rolls.off * amount / rb
                        np.testing.assert_allclose(np.arctan2(*points.T[::-1]), expected, atol=1e-13)
                        tip = radii[-1 if k else 0]
                        self.assertGreater((np.hypot(*end) - tip) * off * (-1 if gear == 'gear2' else 1)
                                           if (name, kind) != ('ring', 'twist') else 1.0, 1e-3)

    def test_sections_without_a_whole_tip_are_refused_with_the_reason(self):
        # A land narrower than what a modification takes off, or a pointed tooth that would get one:
        # the number of faces would change inside the face width.
        spur = replace(BASE, face_width=10.0, tooth_edge_radius=0.0)
        for shift, mods, reason in ((0.72, {'C_beta': 0.05}, 'whole narrow top land'),
                                    (0.75, {'C_H_beta': -0.02}, 'a land would start inside the face width')):
            params = replace(spur, driver=replace(BASE.driver, teeth=12, profile_shift=shift),
                             flank_lines={'gear1': {'both': mods}})
            geometry = gear_core.generate_gear_pair(params).gear1
            with self.subTest(shift), self.assertRaisesRegex(ValueError, f'Gear 1: .*10 mm from face I .*{reason}'):
                model3d.modified_pitch(params, 'driver', geometry.profile, 10.0)

    def test_base_radius(self):
        result = gear_core.generate_gear_pair(HELICAL)
        section = result.section
        expected = section.module * section.driver.teeth / 2 * np.cos(np.deg2rad(section.pressure_angle_deg))
        self.assertAlmostEqual(model3d.base_radius(HELICAL, 'driver'), expected, places=12)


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
