"""Inspection dimensions of helical gears: span W and measurement over balls.

The over-ball measurement is checked in 3D: the flank is built as an involute
helicoid (the transverse involute twisted along the axis) and the distance
from the ball centre to it must be the ball radius, at the contact point the
inspection module reports.  The span is checked against the spur formula
applied to the transverse section (``W = W_t * cos(beta_b)``).
"""

import unittest

import numpy as np
from scipy.optimize import minimize

from fine_gear_profile_generator.core import gear_core, gear_math, inspection
from fine_gear_profile_generator.tests.test_helical import make_params

CASES = ((18, 0.2, 20.0), (17, 0.0, 30.0), (40, -0.3, 15.0), (25, 0.5, 35.0), (12, 0.3, 25.0))


def ball_gap(m_n, z, alpha_n, x, b, beta, dp):
    """Distance from the ball centre to a flank helicoid minus the ball radius, and the roll error."""
    m_t, alpha_t, db, cos_bb = inspection._helix(m_n, z, alpha_n, beta)
    rb, r = db / 2, m_t * z / 2
    # Flank on the base circle, from the transverse space width alone.
    start = inspection._helical_space_half_angle(m_n, z, alpha_n, x, b, beta) - gear_math.inv(alpha_t)
    m = inspection.pin_measurement(m_n, z, alpha_n, x, b, dp, beta)
    centre_r = (m - dp) / 2 / (1.0 if z % 2 == 0 else np.cos(np.pi / (2 * z)))
    twist = np.tan(np.deg2rad(beta)) / r  # rotation per unit length along the axis

    def surface(v):
        u, w = v
        angle = start + u - np.arctan(u) + w * twist
        radius = rb * np.hypot(1.0, u)
        return np.array([radius * np.cos(angle), radius * np.sin(angle), w])

    centre = np.array([centre_r, 0.0, 0.0])
    roll = np.tan(np.arccos(rb / centre_r)) - dp * cos_bb / db  # reported contact
    res = minimize(lambda v: np.sum((surface(v) - centre) ** 2), [roll, 0.0], method='Nelder-Mead',
                   options={'xatol': 1e-13, 'fatol': 1e-22, 'maxiter': 20000})
    return np.sqrt(res.fun) - dp / 2, res.x[0] - roll


INTERNAL_CASES = ((-60, -0.2, 20.0), (-45, 0.0, 30.0), (-71, 0.3, 15.0), (-50, -0.5, 25.0))


def ring_ball_gap(m_n, z, alpha_n, x, b, beta, dp):
    """As :func:`ball_gap`, for the flank of a ring space (internal gear, ``z < 0``)."""
    m_t, alpha_t, db, cos_bb = inspection._helix(m_n, z, alpha_n, beta)
    rb, r = db / 2, m_t * abs(z) / 2
    # The ring space narrows towards the ring centre like the tooth of an external gear.
    start = inspection._helical_space_half_angle(m_n, z, alpha_n, x, b, beta) + gear_math.inv(alpha_t)
    m = inspection.pin_measurement(m_n, z, alpha_n, x, b, dp, beta)
    centre_r = (m + dp) / 2 / (1.0 if z % 2 == 0 else np.cos(np.pi / (2 * abs(z))))
    twist = np.tan(np.deg2rad(beta)) / r

    def surface(v):
        u, w = v
        angle = start - (u - np.arctan(u)) + w * twist
        radius = rb * np.hypot(1.0, u)
        return np.array([radius * np.cos(angle), radius * np.sin(angle), w])

    centre = np.array([centre_r, 0.0, 0.0])
    roll = np.tan(np.arccos(rb / centre_r)) + dp * cos_bb / db  # reported contact
    res = minimize(lambda v: np.sum((surface(v) - centre) ** 2), [roll, 0.0], method='Nelder-Mead',
                   options={'xatol': 1e-13, 'fatol': 1e-22, 'maxiter': 20000})
    return np.sqrt(res.fun) - dp / 2, res.x[0] - roll


class TestInternalHelicalInspection(unittest.TestCase):
    """Measurement between two balls of a helical ring gear."""

    def test_ball_touches_the_helicoid_flanks(self):
        for z, x, beta in INTERNAL_CASES:
            for dp in (None, 3.0):
                with self.subTest(z=z, x=x, beta=beta, dp=dp):
                    d = dp or inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, beta)
                    gap, roll_error = ring_ball_gap(2.0, z, 20.0, x, 0.05, beta, d)
                    self.assertLess(abs(gap), 1e-9)
                    self.assertLess(abs(roll_error), 1e-6)

    def test_ideal_ball_touches_on_d_plus_2xm(self):
        for z, x, beta in INTERNAL_CASES:
            with self.subTest(z=z, x=x, beta=beta):
                m_t, _, db, cos_bb = inspection._helix(2.0, z, 20.0, beta)
                dp = inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, beta)
                phi = inspection.pin_centre_angle(2.0, z, 20.0, x, 0.05, dp, beta)
                roll = np.tan(phi) + dp * cos_bb / db
                self.assertAlmostEqual(db * np.hypot(1, roll), abs(m_t * z + 2 * x * 2.0), places=10)

    def test_spur_limit(self):
        # A vanishing helix angle gives the spur ring's ideal pin and measurement between pins.
        for z, x, _ in INTERNAL_CASES:
            dp = inspection.ideal_pin_diameter(2.0, z, 20.0, x, 0.05)
            self.assertAlmostEqual(inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, 1e-7), dp,
                                   places=7)
            self.assertAlmostEqual(inspection.pin_measurement(2.0, z, 20.0, x, 0.05, dp, 1e-7),
                                   inspection.pin_measurement(2.0, z, 20.0, x, 0.05, dp), places=7)

    def test_gear_pair_report(self):
        params = make_params(z1=20, x1=0.2, z2=-60, x2=-0.2, beta=20.0)
        result = gear_core.generate_gear_pair(params)
        ring = inspection.inspect_gear_pair(params, result)[1]
        self.assertIsNone(ring.span)
        self.assertTrue(ring.pins.balls and ring.pins.between_pins)
        self.assertEqual(ring.notes, [inspection.INTERNAL_HELICAL_NOTE])
        self.assertEqual(ring.to_dict()['pin_measurement'], 'between balls')
        self.assertIn('between balls', ring.summary_lines('Gear 2')[-1])
        self.assertAlmostEqual(ring.tooth_thickness,
                               inspection.tooth_thickness(1.0, -60, 20.0, -0.2, 0.05), places=12)


class TestHelicalInspection(unittest.TestCase):

    def test_ball_touches_the_helicoid_flanks(self):
        for z, x, beta in CASES:
            for dp in (None, 3.0):
                with self.subTest(z=z, x=x, beta=beta, dp=dp):
                    d = dp or inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, beta)
                    gap, roll_error = ball_gap(2.0, z, 20.0, x, 0.05, beta, d)
                    self.assertLess(abs(gap), 1e-9)
                    self.assertLess(abs(roll_error), 1e-6)

    def test_ideal_ball_touches_on_d_plus_2xm(self):
        for z, x, beta in CASES:
            with self.subTest(z=z, x=x, beta=beta):
                m_t, _, db, cos_bb = inspection._helix(2.0, z, 20.0, beta)
                dp = inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, beta)
                phi = inspection.pin_centre_angle(2.0, z, 20.0, x, 0.05, dp, beta)
                roll = np.tan(phi) - dp * cos_bb / db
                self.assertAlmostEqual(db * np.hypot(1, roll), m_t * z + 2 * x * 2.0, places=10)

    def test_spur_values_unchanged(self):
        for z, x in ((18, 0.2), (17, 0.0), (40, -0.3)):
            self.assertEqual(inspection.span_teeth(z, 20.0, x, 0.0), inspection.span_teeth(z, 20.0, x))
            self.assertEqual(inspection.span_measurement(2.0, z, 20.0, x, 0.05, 3, 0.0),
                             inspection.span_measurement(2.0, z, 20.0, x, 0.05, 3))
            self.assertAlmostEqual(inspection.ideal_ball_diameter(2.0, z, 20.0, x, 0.05, 0.0),
                                   inspection.ideal_pin_diameter(2.0, z, 20.0, x, 0.05), places=12)

    def test_span_is_the_transverse_span_times_cos_beta_b(self):
        for z, x, beta in CASES:
            with self.subTest(z=z, x=x, beta=beta):
                m_t, alpha_t, _, cos_bb = inspection._helix(2.0, z, 20.0, beta)
                x_t = x * np.cos(np.deg2rad(beta))
                b_t = 0.05 * np.cos(alpha_t) / np.cos(np.deg2rad(20.0))
                k = inspection.span_teeth(z, 20.0, x, beta)
                w_t = inspection.span_measurement(m_t, z, np.rad2deg(alpha_t), x_t, b_t, k)
                w = inspection.span_measurement(2.0, z, 20.0, x, 0.05, k, beta)
                self.assertAlmostEqual(w, w_t * cos_bb, places=11)

    def test_span_teeth_aims_at_d_plus_2xm(self):
        for z, x, beta in CASES:
            with self.subTest(z=z, x=x, beta=beta):
                m_t, _, db, cos_bb = inspection._helix(2.0, z, 20.0, beta)
                target = m_t * z + 2 * x * 2.0
                k = inspection.span_teeth(z, 20.0, x, beta)

                def contact(j, z=z, x=x, beta=beta, db=db, cos_bb=cos_bb):
                    w = inspection.span_measurement(2.0, z, 20.0, x, 0.0, j, beta)
                    return db * np.hypot(1, w / (db * cos_bb))

                best = min(range(1, z), key=lambda j: abs(contact(j) - target))
                self.assertLessEqual(abs(k - best), 1)
                self.assertLess(abs(contact(k) - target), abs(contact(k + 2) - target))

    def test_gear_pair_report(self):
        params = make_params(beta=20.0, face_width=10.0)
        result = gear_core.generate_gear_pair(params)
        for dims in inspection.inspect_gear_pair(params, result):
            self.assertIsNotNone(dims.span)
            self.assertTrue(dims.pins.balls)
            self.assertIn(inspection.HELICAL_NOTE, dims.notes)
            self.assertEqual(len(dims.notes), 1, dims.notes)
            self.assertEqual(dims.to_dict()['pin_measurement'], 'over balls')
            self.assertIn('over balls', dims.summary_lines('Gear')[-1])
        # The normal tooth thickness is the spur value of the normal plane.
        g1 = inspection.inspect_gear_pair(params, result)[0]
        self.assertAlmostEqual(g1.tooth_thickness,
                               inspection.tooth_thickness(1.0, 18, 20.0, 0.2, 0.05), places=12)

    def test_short_face_width_is_reported(self):
        params = make_params(beta=30.0, face_width=2.0)
        result = gear_core.generate_gear_pair(params)
        notes = inspection.inspect_gear_pair(params, result)[1].notes
        self.assertTrue(any('face width of at least' in n for n in notes), notes)

    def test_anvils_off_the_flank_are_reported(self):
        # Undercut pinion z = 8: a span over three teeth touches above the tip.
        params = make_params(z1=8, x1=0.0, beta=15.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1, teeth_spanned=3)
        self.assertTrue(any('outside the involute flank' in n for n in dims.notes), dims.notes)


if __name__ == '__main__':
    unittest.main()
