"""Checks against published worked examples.

The other tests check that FGPG is consistent with itself.  These tests compare
FGPG with numbers printed in independent references, so that an error shared by
the code and its own tests is caught.  Only the numbers are used; see
docs/REFERENCES.md for where to obtain the documents.

Sources:

* KHK, *Gear Technical Reference*, "Calculation of Gear Dimensions"
  (khkgears.net), Table 4.3 (profile-shifted spur pair), Table 4.6 and 4.7
  (profile-shifted internal pair).  Values are printed to 4-6 significant
  decimals, so the tolerances below follow the printed precision.
* SDP/SI, *Elements of Metric Gear Technology*, section 5.2 (c), Tables 5-3a
  and 5-3b: the smallest internal gear that a pinion cutter can cut without
  trimming interference (the condition FGPG uses for radial assembly, also
  given by KHK for internal gears).
* AGMA 918-A93, Table 2B (example 3.1.1, accurate spur gears) and Table 8B
  (example 3.1.7, spur planet and ring gear).  The examples use a diametral
  pitch of 1, so their lengths equal FGPG values at module 1.

Sign convention: KHK and AGMA give the profile shift of an internal gear with
the opposite sign to FGPG.  FGPG follows ISO 21771 (negative tooth number for
the ring, ring tip radius ``m*(|z|/2 - a - x)``), so a ring shift of ``+0.516``
in KHK is ``x2 = -0.516`` here.

Backlash: FGPG's backlash factor ``b`` thins each tooth by ``b*m`` along the
line of action, i.e. by ``b*m/cos(alpha)`` on the reference circle.  An AGMA
thinning ``delta_sn`` therefore corresponds to ``b = delta_sn * cos(alpha)``.
"""

import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, gear_math, geometry_generator
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    Spline,
)

ALPHA = np.deg2rad(20.0)


def _pair(module, z1, x1, z2, x2, backlash=0.0, involute_points=60, tip_shortening=False):
    return GearPairParameters(
        module=module, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute_points, 20, 50),
        tip_shortening=tip_shortening,
    )


def _radius_range(profile):
    """Smallest and largest radius reached by the outline of one tooth."""
    radii = []
    for element in profile.elements:
        if isinstance(element, Spline):
            radii.extend(np.hypot(*np.array(element.vertices).T))
        elif isinstance(element, Arc) and element.center == (0, 0):
            radii.append(element.radius)
        elif isinstance(element, Arc):
            radii.append(np.hypot(*element.center) + element.radius)
    return min(radii), max(radii)


def _tooth_thickness_on_reference_circle(params, gear_type='driver'):
    """Circular tooth thickness measured on the generated outline (external gear)."""
    profile, teeth, *_ = geometry_generator.generate_tooth_profile(params, gear_type)
    r = params.module * teeth / 2
    for element in profile.elements:
        if not isinstance(element, Spline):
            continue
        points = np.array(element.vertices)
        radii = np.hypot(*points.T)
        if points[:, 1].mean() > 0 and radii.min() < r < radii.max():
            order = np.argsort(radii)
            angle = np.interp(r, radii[order], np.arctan2(points[:, 1], points[:, 0])[order])
            # The tooth space is centred on the x axis; the tooth centre is at pi/z.
            return 2 * r * (np.pi / teeth - angle)
    raise AssertionError("no flank crosses the reference circle")


class TestKHKProfileShiftedSpurPair(unittest.TestCase):
    """KHK Table 4.3: m = 3, alpha = 20 deg, z = 12 / 24, x = +0.6 / +0.36."""

    def setUp(self):
        self.result = gear_core.generate_gear_pair(_pair(3, 12, 0.6, 24, 0.36))

    def test_operating_pressure_angle(self):
        alpha_w = gear_math.calculate_operating_pressure_angle(12, 24, 0.6, 0.36, 20.0)
        self.assertAlmostEqual(gear_math.inv(alpha_w), 0.034316, places=6)
        self.assertAlmostEqual(np.rad2deg(alpha_w), 26.0886, places=4)

    def test_center_distance(self):
        self.assertAlmostEqual(self.result.analysis.center_distance, 56.4999, places=4)

    def test_working_pitch_diameters(self):
        a = self.result.analysis.center_distance
        self.assertAlmostEqual(2 * a * 12 / 36, 37.667, places=3)
        self.assertAlmostEqual(2 * a * 24 / 36, 75.333, places=3)

    def test_root_diameters(self):
        self.assertAlmostEqual(2 * _radius_range(self.result.gear1.profile)[0], 32.100, places=3)
        self.assertAlmostEqual(2 * _radius_range(self.result.gear2.profile)[0], 66.660, places=3)

    def test_tip_diameters_with_tip_shortening(self):
        # KHK shortens the tips by (x1 + x2 - y)*m so that the clearance stays
        # 0.25*m.  FGPG does the same when tip_shortening is on.
        result = gear_core.generate_gear_pair(_pair(3, 12, 0.6, 24, 0.36, tip_shortening=True))
        self.assertAlmostEqual(2 * _radius_range(result.gear1.profile)[1], 44.840, places=3)
        self.assertAlmostEqual(2 * _radius_range(result.gear2.profile)[1], 79.400, places=3)
        # KHK: y = 0.8333, so k = 0.6 + 0.36 - 0.8333 = 0.1267.
        self.assertAlmostEqual(result.analysis.tip_shortening, 0.1267, places=4)

    def test_tip_diameters_without_tip_shortening(self):
        # Off by default: nominal tips d + 2*(1 + x)*m, clearance only about 0.12*m.
        self.assertAlmostEqual(2 * _radius_range(self.result.gear1.profile)[1], 45.600, places=3)
        self.assertAlmostEqual(2 * _radius_range(self.result.gear2.profile)[1], 80.160, places=3)
        self.assertEqual(self.result.analysis.tip_shortening, 0.0)

    def test_no_mesh_warnings(self):
        self.assertEqual(self.result.analysis.mesh_status, "OK")


class TestKHKProfileShiftedInternalPair(unittest.TestCase):
    """KHK Table 4.6: m = 3, z1 = 16 (x = 0), internal z2 = 24 (KHK x = +0.516)."""

    def setUp(self):
        self.result = gear_core.generate_gear_pair(_pair(3, 16, 0.0, -24, -0.516))

    def test_operating_pressure_angle(self):
        alpha_w = gear_math.calculate_operating_pressure_angle(16, -24, 0.0, -0.516, 20.0)
        self.assertAlmostEqual(gear_math.inv(alpha_w), 0.061857, places=6)
        # KHK prints 31.321258 deg; its own printed inv value 0.061857 gives
        # 31.32099 deg, so the printed angle is good to about 3e-4 deg.
        self.assertAlmostEqual(np.rad2deg(alpha_w), 31.321258, delta=5e-4)

    def test_center_distance(self):
        self.assertTrue(self.result.analysis.is_internal)
        self.assertAlmostEqual(abs(self.result.analysis.center_distance), 13.2, delta=1e-4)

    def test_working_pitch_diameters(self):
        a = abs(self.result.analysis.center_distance)
        self.assertAlmostEqual(2 * a * 16 / 8, 52.7998, places=4)
        self.assertAlmostEqual(2 * a * 24 / 8, 79.1997, places=4)

    def test_tip_and_root_diameters(self):
        pinion_root, pinion_tip = _radius_range(self.result.gear1.profile)
        self.assertAlmostEqual(2 * pinion_tip, 54.000, places=3)
        self.assertAlmostEqual(2 * pinion_root, 40.500, places=3)
        # The ring is built as the complement of an external gear: its smallest
        # radius is the ring tip circle and its largest the ring root circle.
        ring_tip, ring_root = _radius_range(self.result.gear2.profile)
        self.assertAlmostEqual(2 * ring_tip, 69.096, places=3)
        self.assertAlmostEqual(2 * ring_root, 82.596, places=3)

    def test_tip_shortening_does_not_apply_to_internal_pairs(self):
        # KHK Table 4.6 gives the nominal tips for the internal pair.
        result = gear_core.generate_gear_pair(_pair(3, 16, 0.0, -24, -0.516, tip_shortening=True))
        self.assertAlmostEqual(2 * _radius_range(result.gear1.profile)[1], 54.000, places=3)
        self.assertAlmostEqual(2 * _radius_range(result.gear2.profile)[0], 69.096, places=3)
        self.assertEqual(result.analysis.tip_shortening, 0.0)

    def test_inverse_example(self):
        # KHK Table 4.7: the same pair with a ring shift of +0.5 (KHK sign).
        alpha_w = gear_math.calculate_operating_pressure_angle(16, -24, 0.0, -0.5, 20.0)
        _, a = gear_math.calculate_contact_ratio(3, 16, -24, 0.0, -0.5, 20.0)
        self.assertAlmostEqual(abs(a), 13.1683, places=4)
        # KHK prints 31.0937 deg; the printed a = 13.1683 itself gives 31.09385 deg,
        # so the printed angle is good to about 2e-4 deg.
        self.assertAlmostEqual(np.rad2deg(alpha_w), 31.0937, delta=2e-4)

    def test_no_mesh_warnings(self):
        self.assertEqual(self.result.analysis.mesh_warnings, [])


class TestAGMA918AccurateSpurGears(unittest.TestCase):
    """AGMA 918-A93 Table 2B: z = 51 / 104, x = +0.1127 / -0.1127, C = 77.5."""

    def test_contact_ratio_and_centre_distance(self):
        eps, a = gear_math.calculate_contact_ratio(
            1, 51, 104, 0.1127, -0.1127, 20.0, tip_radius1=26.6125, tip_radius2=52.887)
        self.assertAlmostEqual(a, 77.5, places=6)
        self.assertAlmostEqual(eps, 1.796404, places=5)

    def test_tooth_thickness_on_reference_circle(self):
        # Both gears are thinned by delta_sn = 0.0215.
        backlash = 0.0215 * np.cos(ALPHA)
        params = _pair(1, 51, 0.1127, 104, -0.1127, backlash, involute_points=4000)
        self.assertAlmostEqual(_tooth_thickness_on_reference_circle(params, 'driver'), 1.631335, places=5)
        self.assertAlmostEqual(_tooth_thickness_on_reference_circle(params, 'driven'), 1.467257, places=5)

    def test_base_radii(self):
        self.assertAlmostEqual(25.5 * np.cos(ALPHA), 23.962162, places=6)
        self.assertAlmostEqual(52.0 * np.cos(ALPHA), 48.864016, places=6)


class TestAGMA918PlanetAndRing(unittest.TestCase):
    """AGMA 918-A93 Table 8B: planet z = 28 (x = 0.4098), ring z = 85 (AGMA x = 0.6678)."""

    def test_operating_pressure_angle_and_centre_distance(self):
        alpha_w = gear_math.calculate_operating_pressure_angle(28, -85, 0.4098, -0.6678, 20.0)
        # AGMA gives the operating centre distance 28.75 as an input; the shifts
        # are printed to 4 decimals, which limits the agreement to about 3e-6 rad.
        self.assertAlmostEqual(alpha_w, 0.372222, delta=1e-5)
        _, a = gear_math.calculate_contact_ratio(1, 28, -85, 0.4098, -0.6678, 20.0)
        self.assertAlmostEqual(abs(a), 28.75, delta=1e-4)

    def test_contact_ratio(self):
        # The AGMA tip radii are shorter than FGPG's nominal tips, so they are passed in.
        eps, _ = gear_math.calculate_contact_ratio(
            1, 28, -85, 0.4098, -0.6678, 20.0, tip_radius1=15.375, tip_radius2=42.125)
        self.assertAlmostEqual(eps, 1.698227, delta=1e-4)

    def test_planet_tooth_thickness(self):
        params = _pair(1, 28, 0.4098, -85, -0.6678, 0.065 * np.cos(ALPHA), involute_points=4000)
        self.assertAlmostEqual(_tooth_thickness_on_reference_circle(params, 'driver'), 1.804106, places=5)

    def test_no_interference(self):
        self.assertEqual(gear_math.internal_mesh_interference(
            1, 28, -85, 0.4098, -0.6678, 20.0, tip_radius1=15.375, tip_radius2=42.125), [])


class TestKHKInternalGearLimits(unittest.TestCase):
    """KHK, internal gears: for standard 20 deg gears the ring needs more than 34
    teeth to avoid involute interference, and trochoid interference is avoided
    when z2 - z1 is larger than 9."""

    def test_ring_tip_inside_base_circle_is_not_ok(self):
        for ring in (-20, -28, -33):
            result = gear_core.generate_gear_pair(_pair(1, 18, 0.0, ring, 0.0))
            self.assertEqual(result.analysis.mesh_status, "Interference", ring)
            self.assertIn("inside its base circle", result.analysis.mesh_warnings[0])

    def test_trochoid_interference_for_a_small_tooth_difference(self):
        warnings = gear_math.internal_mesh_interference(1, 30, -37, 0.0, 0.0, 20.0)
        self.assertTrue(any(w.startswith("Trochoid interference") for w in warnings))
        for ring in (-40, -41, -45):
            self.assertEqual(gear_math.internal_mesh_interference(1, 30, ring, 0.0, 0.0, 20.0), [])

    def test_order_of_gears_does_not_matter(self):
        self.assertEqual(gear_math.internal_mesh_interference(1, 30, -37, 0.0, 0.0, 20.0),
                         gear_math.internal_mesh_interference(1, -37, 30, 0.0, 0.0, 20.0))

    def test_external_pairs_are_not_checked(self):
        self.assertEqual(gear_math.internal_mesh_interference(1, 18, 36, 0.2, 0.0, 20.0), [])


class TestTrimmingInterferenceTables(unittest.TestCase):
    """SDP/SI, *Elements of Metric Gear Technology*, Tables 5-3a and 5-3b.

    The tables list, for a pinion cutter with ``zc`` teeth, the smallest
    standard internal gear (alpha = 20 deg, x2 = 0, addendum 1) that it can cut
    without trimming interference.  A pinion cutter has an addendum of
    ``1.25*m``, so its tip radius is passed in.  Each entry must be the first
    ring tooth number with a non-negative margin.
    """

    # zc: z2 (Table 5-3a, xc = 0)
    TABLE_A = {15: 34, 16: 34, 17: 35, 18: 36, 19: 37, 20: 38, 21: 39, 22: 40, 24: 42,
               25: 43, 27: 45, 28: 46, 30: 48, 31: 49, 32: 50, 33: 51, 34: 52, 35: 53,
               38: 56, 40: 58, 42: 60, 44: 62, 48: 66, 50: 68, 56: 74, 60: 78, 64: 82,
               66: 84, 80: 98, 96: 114, 100: 118}
    # zc: z2 (Table 5-3b, xc = 0.0075*zc + 0.05)
    TABLE_B = {15: 36, 16: 38, 17: 39, 18: 40, 19: 41, 20: 42, 21: 43, 22: 45, 24: 47,
               25: 48, 27: 50, 28: 52, 30: 54, 31: 55, 32: 56, 33: 58, 34: 59, 35: 60,
               38: 64, 40: 66, 42: 68, 44: 71, 48: 76, 50: 78, 56: 86, 60: 90, 64: 95,
               66: 98, 80: 115, 96: 136, 100: 141}

    def margin(self, zc, xc, ring):
        return gear_math.trimming_margin(1, zc, -ring, xc, 0.0, 20.0,
                                         tip_radius1=zc / 2 + xc + 1.25)

    def check(self, zc, xc, ring):
        with self.subTest(zc=zc, ring=ring):
            self.assertGreaterEqual(self.margin(zc, xc, ring), 0.0)
            below = self.margin(zc, xc, ring - 1)
            # None: the smaller ring's tip circle lies inside its base circle
            # (involute interference, the limit for the smallest cutters).
            self.assertTrue(below is None or below < 0.0, below)

    def test_table_5_3a_standard_cutter(self):
        for zc, ring in self.TABLE_A.items():
            self.check(zc, 0.0, ring)

    def test_table_5_3b_shifted_cutter(self):
        for zc, ring in self.TABLE_B.items():
            self.check(zc, 0.0075 * zc + 0.05, ring)


if __name__ == '__main__':
    unittest.main()
