"""Inspection dimensions: span measurement W and measurement over/between pins M.

Two kinds of checks:

* Published worked examples, KHK *Gear Technical Reference*, section
  "Gear tooth thickness" (Table 5.10 span measurement, Tables 5.13/5.14 ideal
  pin and over-pin measurement of a spur gear, Tables 5.17/5.18 ideal pin and
  between-pin measurement of an internal gear).  These examples have no
  profile shift on the pin side and no odd tooth numbers, and no published
  example with backlash thinning was found.
* For the cases the examples do not cover (odd tooth numbers, profile shift,
  backlash, internal gears with shift) the pins are placed on the outline FGPG
  actually draws, numerically, and the measurement is compared with the
  formula.  This also checks that the sign conventions of ``x`` and ``b`` in
  the formulas are the ones the geometry uses.
"""

import unittest

import numpy as np
from scipy.optimize import brentq

from fine_gear_profile_generator.core import gear_core, geometry_generator, inspection
from fine_gear_profile_generator.core.models import (
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    Spline,
)


def _pair(module, z1, x1, z2, x2, backlash=0.0, involute_points=60, method='rack_trochoid'):
    return GearPairParameters(
        module=module, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute_points, 20, 50),
        root_fillet_method=method,
    )


def _upper_flank_segments(params, gear_type):
    """Segments of the drawn outline on the y > 0 side of the tooth space at x axis."""
    profile, teeth, *_ = geometry_generator.generate_tooth_profile(params, gear_type)
    segments = []
    for element in profile.elements:
        if isinstance(element, Spline):
            points = np.array(element.vertices)
            if points[:, 1].mean() > 0:
                segments.append((points[:-1], points[1:]))
    a = np.vstack([s[0] for s in segments])
    b = np.vstack([s[1] for s in segments])
    return a, b, int(teeth)


def _distance(point, a, b):
    ab = b - a
    t = np.clip(((point - a) * ab).sum(1) / (ab * ab).sum(1), 0.0, 1.0)
    return np.hypot(*(a + t[:, None] * ab - point).T).min()


def _pins_on_outline(params, gear_type, dp):
    """Measurement over/between pins found by placing the pins on the drawn outline."""
    spec = params.driver if gear_type == 'driver' else params.driven
    a, b, zc = _upper_flank_segments(params, gear_type)
    m = params.module
    if spec.teeth > 0:
        # The tooth space is centred on the x axis: the pin centre lies on it.
        direction = np.array([1.0, 0.0])
        lo, hi = m * (zc / 2 - 1.5), m * (zc / 2 + 2) + dp
    else:
        # A ring space is the tooth of the complementary external outline,
        # centred at pi/z; its flank on that side is the y > 0 flank.
        direction = np.array([np.cos(np.pi / zc), np.sin(np.pi / zc)])
        lo, hi = m * (zc / 2 - 2), m * (zc / 2 + 1)
    r = brentq(lambda radius: _distance(radius * direction, a, b) - dp / 2, lo, hi, xtol=1e-12)
    factor = 1.0 if zc % 2 == 0 else np.cos(np.pi / (2 * zc))
    return 2 * r * factor + (dp if spec.teeth > 0 else -dp)


def _thickness_on_reference_circle(params, gear_type='driver'):
    """Circular tooth thickness measured on the drawn outline (external gear)."""
    a, b, teeth = _upper_flank_segments(params, gear_type)
    points = np.vstack([a, b[-1:]])
    r = params.module * teeth / 2
    radii = np.hypot(*points.T)
    order = np.argsort(radii)
    angle = np.interp(r, radii[order], np.arctan2(points[:, 1], points[:, 0])[order])
    return 2 * r * (np.pi / teeth - angle)


class TestKHKSpanMeasurement(unittest.TestCase):
    """KHK Table 5.10: m = 3, alpha = 20 deg, z = 24, x = +0.4 -> k = 4, W = 32.8266."""

    def test_teeth_spanned(self):
        self.assertEqual(inspection.span_teeth(24, 20.0, 0.4), 4)

    def test_span(self):
        self.assertAlmostEqual(inspection.span_measurement(3, 24, 20.0, 0.4), 32.8266, places=4)
        self.assertAlmostEqual(inspection.span_measurement(3, 24, 20.0, 0.4, k=4), 32.8266, places=4)

    def test_span_of_the_drawn_gear(self):
        params = _pair(3, 24, 0.4, 48, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1)
        self.assertEqual(dims.span.teeth_spanned, 4)
        self.assertAlmostEqual(dims.span.span, 32.8266, places=4)
        self.assertEqual(dims.notes, [])

    def test_internal_gear_has_no_span(self):
        with self.assertRaises(ValueError):
            inspection.span_measurement(1, -40, 20.0, 0.0)
        with self.assertRaises(ValueError):
            inspection.span_teeth(-40, 20.0, 0.0)


class TestKHKOverPins(unittest.TestCase):
    """KHK Tables 5.13/5.14: m = 1, alpha = 20 deg, z = 20, x = 0."""

    def test_ideal_pin_diameter(self):
        # KHK prints 1.7245 from its rounded intermediate values; the exact value
        # is 1.72445, so the last printed digit is a rounding boundary.
        self.assertAlmostEqual(inspection.ideal_pin_diameter(1, 20, 20.0, 0.0), 1.7245, delta=1e-4)

    def test_measurement_over_pins(self):
        phi = inspection.pin_centre_angle(1, 20, 20.0, 0.0, 0.0, 1.7)
        self.assertAlmostEqual(np.tan(phi) - phi, 0.0268197, places=7)
        self.assertAlmostEqual(np.rad2deg(phi), 24.1350, places=4)
        self.assertAlmostEqual(inspection.pin_measurement(1, 20, 20.0, 0.0, 0.0, 1.7), 22.2941, places=4)


class TestKHKBetweenPins(unittest.TestCase):
    """KHK Tables 5.17/5.18: internal gear, m = 1, alpha = 20 deg, z = 40, x = 0."""

    def test_ideal_pin_diameter(self):
        self.assertAlmostEqual(inspection.ideal_pin_diameter(1, -40, 20.0, 0.0), 1.6489, places=4)

    def test_measurement_between_pins(self):
        phi = inspection.pin_centre_angle(1, -40, 20.0, 0.0, 0.0, 1.7)
        self.assertAlmostEqual(np.tan(phi) - phi, 0.0089467, places=7)
        self.assertAlmostEqual(np.rad2deg(phi), 16.9521, places=4)
        self.assertAlmostEqual(inspection.pin_measurement(1, -40, 20.0, 0.0, 0.0, 1.7), 37.5951, places=4)


class TestAGMA918ToothThickness(unittest.TestCase):
    """AGMA 918-A93 Tables 2B and 8B print the thinned reference tooth thickness."""

    def test_reference_thickness(self):
        alpha = np.deg2rad(20.0)
        self.assertAlmostEqual(inspection.tooth_thickness(
            1, 51, 20.0, 0.1127, 0.0215 * np.cos(alpha)), 1.631335, places=6)
        self.assertAlmostEqual(inspection.tooth_thickness(
            1, 104, 20.0, -0.1127, 0.0215 * np.cos(alpha)), 1.467257, places=6)
        self.assertAlmostEqual(inspection.tooth_thickness(
            1, 28, 20.0, 0.4098, 0.065 * np.cos(alpha)), 1.804106, places=6)


class TestAgainstTheDrawnOutline(unittest.TestCase):
    """Pins and span placed on the outline FGPG draws (no published values)."""

    CASES = [
        # (module, z, x, backlash, pin diameter or None for the ideal pin)
        (2.0, 17, 0.3, 0.05, None),
        (2.0, 17, 0.3, 0.05, 3.5),
        (1.0, 20, -0.2, 0.0, None),
        (1.5, 31, 0.0, 0.1, 2.5),
        (1.0, -41, -0.3, 0.05, None),
        (1.0, -41, -0.3, 0.05, 1.5),
        (2.0, -60, 0.2, 0.0, None),
        (1.0, -55, 0.0, 0.08, 1.8),
    ]

    def test_pins(self):
        for m, z, x, b, dp in self.CASES:
            with self.subTest(z=z, x=x, b=b, dp=dp):
                mate = (12, 0.0) if z < 0 else (40, 0.0)
                params = _pair(m, mate[0], mate[1], z, x, b, involute_points=3000)
                pin = dp or inspection.ideal_pin_diameter(m, z, 20.0, x, b)
                expected = _pins_on_outline(params, 'driven', pin)
                self.assertAlmostEqual(inspection.pin_measurement(m, z, 20.0, x, b, pin),
                                       expected, delta=2e-5 * m)

    def test_span_matches_drawn_tooth_thickness(self):
        alpha = np.deg2rad(20.0)
        for m, z, x, b in ((2.0, 17, 0.3, 0.05), (1.0, 20, -0.2, 0.0), (1.5, 31, 0.0, 0.1)):
            with self.subTest(z=z, x=x, b=b):
                params = _pair(m, z, x, 40, 0.0, b, involute_points=3000)
                s = _thickness_on_reference_circle(params)
                self.assertAlmostEqual(inspection.tooth_thickness(m, z, 20.0, x, b), s, delta=1e-5)
                k = inspection.span_teeth(z, 20.0, x)
                db = m * z * np.cos(alpha)
                # W = (k - 1) base pitches + base tooth thickness.
                w = (k - 1) * np.pi * m * np.cos(alpha) + db * (s / (m * z) + np.tan(alpha) - alpha)
                self.assertAlmostEqual(inspection.span_measurement(m, z, 20.0, x, b), w, delta=1e-5)

    def test_ideal_pin_touches_the_circle_d_plus_2xm(self):
        for m, z, x, b in ((2.0, 17, 0.3, 0.05), (1.0, -41, -0.3, 0.05), (2.0, -60, 0.2, 0.0)):
            with self.subTest(z=z):
                mate = (12, 0.0) if z < 0 else (40, 0.0)
                params = _pair(m, mate[0], mate[1], z, x, b)
                result = gear_core.generate_gear_pair(params)
                dims = inspection.inspect_gear(params, 'driven', result.gear2)
                self.assertTrue(dims.pins.ideal)
                self.assertAlmostEqual(dims.pins.contact_diameter, abs(m * (z + 2 * x)), places=9)
                self.assertEqual(dims.notes, [])


class TestInspectGear(unittest.TestCase):

    def test_default_pair(self):
        params = _pair(1, 18, 0.2, 36, 0.0, 0.05)
        result = gear_core.generate_gear_pair(params)
        g1, g2 = inspection.inspect_gear_pair(params, result)
        for dims in (g1, g2):
            self.assertIsNotNone(dims.span)
            self.assertIsNotNone(dims.pins)
            self.assertFalse(dims.pins.between_pins)
            self.assertEqual(dims.notes, [])
        self.assertEqual(g1.span.teeth_spanned, 3)
        # z = 36, x = 0 gives k_th = 4.5 exactly; the usual tables span 4 teeth.
        self.assertEqual(g2.span.teeth_spanned, 4)

    def test_internal_gear_reports_between_pins_and_no_span(self):
        params = _pair(1, 18, 0.0, -60, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driven', result.gear2)
        self.assertIsNone(dims.span)
        self.assertTrue(dims.pins.between_pins)
        self.assertEqual(dims.notes, [])
        self.assertIn("not applicable to an internal gear", dims.summary_lines("Gear 2")[0])
        self.assertIn("between pins", dims.summary_lines("Gear 2")[1])
        record = dims.to_dict()
        self.assertEqual(record["pin_measurement"], "between pins")
        self.assertIsNone(record["span_W_mm"])
        self.assertIn("internal gear", record["span_note"])

    def test_given_pin_diameter_is_used(self):
        params = _pair(1, 20, 0.0, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        g1, _ = inspection.inspect_gear_pair(params, result, (1.7, None))
        self.assertFalse(g1.pins.ideal)
        self.assertAlmostEqual(g1.pins.measurement, 22.2941, places=4)

    def test_small_pin_is_flagged(self):
        params = _pair(1, 20, 0.0, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1, pin_diameter=1.0)
        self.assertIsNone(dims.pins)
        self.assertTrue(any("too small" in n for n in dims.notes))
        dims = inspection.inspect_gear(params, 'driver', result.gear1, pin_diameter=1.2)
        self.assertTrue(any("does not stand out past the tip circle" in n for n in dims.notes))

    def test_large_pin_is_flagged(self):
        params = _pair(1, 20, 0.0, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1, pin_diameter=3.5)
        self.assertTrue(any("touches outside the involute flank" in n for n in dims.notes))

    def test_span_teeth_override_off_the_flank_is_flagged(self):
        params = _pair(1, 20, 0.0, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1, teeth_spanned=8)
        self.assertEqual(dims.span.teeth_spanned, 8)
        self.assertTrue(any("anvils touch outside" in n for n in dims.notes))

    def test_negative_shift_small_gear_uses_middle_of_flank(self):
        # z = 15, x = -0.5: d + 2xm = 14 lies inside the base circle (14.095).
        params = _pair(1, 15, -0.5, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1)
        self.assertIsNotNone(dims.pins)
        self.assertIn("middle of the involute flank", dims.notes[0])
        self.assertAlmostEqual(dims.pins.measurement, _pins_on_outline(
            _pair(1, 15, -0.5, 40, 0.0, involute_points=3000), 'driver', dims.pins.pin_diameter),
            delta=2e-5)

    def test_undercut_start_of_the_flank(self):
        # Rack-cut, undercut: the flank starts where the path of the rack's tip
        # round crosses the involute, above the base circle.
        for z, x, low in ((8, 0.0, 0.1872), (17, 0.0, 0.0212), (12, -0.5, 0.1774)):
            with self.subTest(z=z, x=x):
                params = _pair(1, z, x, 40, 0.0)
                result = gear_core.generate_gear_pair(params)
                self.assertEqual(result.gear1.undercut_status, "Undercut (profile corrected)")
                roll_lo, _ = inspection._involute_roll_range(result.gear1, params, 'driver')
                self.assertAlmostEqual(roll_lo, low, delta=1e-3)
        params = _pair(1, 30, 0.0, 40, 0.0)
        result = gear_core.generate_gear_pair(params)
        self.assertEqual(result.gear1.undercut_status, "OK")
        self.assertEqual(inspection._rack_undercut_roll(
            params, geometry_generator.resolve_tooth(params, 'driver')), 0.0)

    def test_undercut_roll_is_the_one_drawn(self):
        # Inspection and the outline share one undercut calculation
        # (gear_math.rack_fillet_start): the flank start used for the checks is
        # exactly the first point of the drawn involute.
        for z1, x1, z2, x2 in ((8, 0.0, 40, 0.0), (12, -0.5, 30, 0.5), (16, 0.0, -24, -0.516)):
            with self.subTest(z1=z1, x1=x1):
                params = _pair(1, z1, x1, z2, x2)
                result = gear_core.generate_gear_pair(params)
                self.assertEqual(result.gear1.undercut_status, "Undercut (profile corrected)")
                tooth = geometry_generator.resolve_tooth(params, 'driver')
                rb = params.module * tooth.teeth * np.cos(tooth.base_angle) / 2
                drawn = result.gear1.profile.involute_radii[0]
                roll = inspection._rack_undercut_roll(params, tooth)
                self.assertAlmostEqual(rb * np.sqrt(1 + roll ** 2), drawn, places=12)

    def test_shaper_fillet_outline_is_read(self):
        params = _pair(1, 18, 0.2, 36, 0.0, 0.05, method='shaper_trochoid')
        result = gear_core.generate_gear_pair(params)
        rack = _pair(1, 18, 0.2, 36, 0.0, 0.05)
        rack_result = gear_core.generate_gear_pair(rack)
        a = inspection.inspect_gear(params, 'driver', result.gear1)
        b = inspection.inspect_gear(rack, 'driver', rack_result.gear1)
        # Same tooth thickness, so the same measurements; only the fillet differs.
        self.assertAlmostEqual(a.span.span, b.span.span, places=12)
        self.assertAlmostEqual(a.pins.measurement, b.pins.measurement, places=12)
        self.assertEqual(a.notes, [])

    def test_undercut_gear(self):
        # z = 8 without shift is undercut; the ideal pin touches high on the flank.
        params = _pair(1, 8, 0.0, 30, 0.0)
        result = gear_core.generate_gear_pair(params)
        dims = inspection.inspect_gear(params, 'driver', result.gear1)
        self.assertIsNotNone(dims.pins)
        self.assertIsNotNone(dims.span)


if __name__ == '__main__':
    unittest.main()
