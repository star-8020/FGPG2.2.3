"""Contact pattern and motion curve of localised spiral bevel pairs (core.spiral_bevel_contact)."""

import unittest
from dataclasses import replace

import numpy as np

from fine_gear_profile_generator.core import spiral_bevel as sb
from fine_gear_profile_generator.core import spiral_bevel_contact as sc
from fine_gear_profile_generator.core.bevel import polar_azimuth, rot_z
from fine_gear_profile_generator.core.bevel_blank import SpiralBevelPair

PAIR = SpiralBevelPair(teeth1=15, teeth2=41, module=4.0, face_width=25.0, spiral_angle_deg=35.0)
SAMPLES = (21, 21)


class ContactPatternTests(unittest.TestCase):

    def test_exact_pair_has_line_contact_everywhere(self):
        self.assertFalse(sc.localised(PAIR))
        for contact in sc.flank_contacts(PAIR, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertAlmostEqual(contact.length_fraction, 1.0, delta=1e-9)
                self.assertAlmostEqual(contact.height_fraction, 1.0, delta=1e-9)
                self.assertLess(abs(contact.motion), 1e-9)
                self.assertLess(max(map(abs, contact.ease_off)), 1e-9)
                self.assertEqual(contact.reaches, ['toe', 'heel', 'tip', 'root'])

    def test_lengthwise_crowning_keeps_the_pattern_off_the_ends(self):
        pair = replace(PAIR, lengthwise_crowning1=0.03)
        for contact in sc.flank_contacts(pair, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertNotIn('toe', contact.reaches)
                self.assertNotIn('heel', contact.reaches)
                self.assertLess(contact.length_fraction, 0.7)
                self.assertLess(abs(contact.centre[0] - PAIR.mean_cone_distance), 0.1 * PAIR.face_width)

    def test_profile_crowning_keeps_the_pattern_off_tip_and_root(self):
        pair = replace(PAIR, profile_crowning2=0.02)
        for contact in sc.flank_contacts(pair, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertNotIn('tip', contact.reaches)
                self.assertNotIn('root', contact.reaches)
                self.assertLess(contact.height_fraction, 0.8)
                self.assertGreater(contact.length_fraction, 0.99)

    def test_blade_angle_change_moves_the_pattern_in_height(self):
        # Relief at gear 1's tip (positive) moves the contact toward its root, at its root
        # toward its tip.
        for relief, toward in ((0.02, 'root'), (-0.02, 'tip')):
            pair = replace(PAIR, blade_angle_relief1=relief, lengthwise_crowning1=0.03)
            self.assertTrue(sc.localised(pair))
            for contact in sc.flank_contacts(pair, samples=SAMPLES):
                with self.subTest(relief=relief, flank=contact.gear1_flank):
                    self.assertIn(toward, contact.reaches)
                    self.assertGreater(contact.centre[1] * (1 if toward == 'tip' else -1), 1.0)

    def test_tapered_depth_keeps_line_contact(self):
        pair = replace(PAIR, depth='tapered')
        self.assertFalse(sc.localised(pair))
        for contact in sc.flank_contacts(pair, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertAlmostEqual(contact.length_fraction, 1.0, delta=1e-9)
                self.assertLess(max(map(abs, contact.ease_off)), 1e-9)

    def test_face_hobbing(self):
        # Exact line contact without localisation; with lengthwise crowning the pattern keeps
        # off the ends as for face milling.
        hobbed = replace(PAIR, cutting='face_hobbing', blade_groups=5)
        for contact in sc.flank_contacts(hobbed, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertAlmostEqual(contact.length_fraction, 1.0, delta=1e-9)
                self.assertLess(max(map(abs, contact.ease_off)), 1e-9)
        for contact in sc.flank_contacts(replace(hobbed, lengthwise_crowning1=0.03), samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertNotIn('toe', contact.reaches)
                self.assertNotIn('heel', contact.reaches)
                self.assertLess(contact.length_fraction, 0.9)

    def test_both_give_a_middle_pattern_and_a_motion_curve(self):
        pair = replace(PAIR, lengthwise_crowning1=0.03, profile_crowning1=0.02)
        for contact in sc.flank_contacts(pair, samples=SAMPLES):
            with self.subTest(flank=contact.gear1_flank):
                self.assertEqual(contact.reaches, [])
                self.assertGreater(contact.motion, 1e-3)
                self.assertGreater(contact.ease_off[1], 0.02)
        report = sc.report(pair, contacts=sc.flank_contacts(pair, samples=SAMPLES))
        self.assertIn('Contact pattern (rigid, nominal positions, marking 6.0 um', report)
        self.assertIn('Gear 1 convex:', report)

    def test_ease_off_is_the_flanks_relief(self):
        # To first order each gear's flank moves (normal to it) by its crown flank's offset
        # at the generating point: compare with the exact flanks on spheres.
        from fine_gear_profile_generator.tests.test_spiral_bevel import _flank_shift

        pair = replace(PAIR, lengthwise_crowning1=0.03, profile_crowning2=0.02, bias1=0.015)
        ref1, ref2 = sb.SpiralBevelGear(PAIR, 1), sb.SpiralBevelGear(PAIR, 2)
        mod1, mod2 = sb.SpiralBevelGear(pair, 1), sb.SpiralBevelGear(pair, 2)
        for i, j, turn in sc._matching(ref1, ref2):
            a, b = ref1.blades[i], ref2.blades[j]
            for radius in (64.0, 75.0, 86.0):
                s1, s2 = ref1.section(radius), ref2.section(radius)
                side1, side2 = sc._side_of(s1, a), sc._side_of(s2, b)
                name1 = 'lower' if side1 is s1.lower else 'upper'
                name2 = 'lower' if side2 is s2.lower else 'upper'
                low = max(min(side1.flank), min(side2.flank))
                high = min(max(side1.flank), max(side2.flank))
                for z in np.linspace(low, high, 4)[1:-1]:
                    points, _ = a.on_sphere(a.flank_meridian(np.array([z])), radius)
                    d1 = sc._depth(mod1.blades[i], points)[0]
                    d2 = sc._depth(mod2.blades[j], points @ rot_z(turn).T)[0]
                    th1 = float(polar_azimuth(ref1.generate(a, a.flank_meridian(np.array([z])), radius) / radius)[0][0])
                    th2 = float(polar_azimuth(ref2.generate(b, b.flank_meridian(np.array([z])), radius) / radius)[0][0])
                    with self.subTest(flank=i, R=radius, z=z):
                        self.assertAlmostEqual(d1, _flank_shift(ref1, mod1, radius, th1, name1),
                                               delta=2e-7 + 0.01 * abs(d1))
                        self.assertAlmostEqual(d2, _flank_shift(ref2, mod2, radius, th2, name2),
                                               delta=2e-7 + 0.01 * abs(d2))


if __name__ == '__main__':
    unittest.main()
