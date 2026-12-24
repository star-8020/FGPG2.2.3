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
* KHK, *Gear Technical Reference*, Tables 4.16, 4.17 and 4.20 (blanks of a
  Gleason straight, a standard straight and a Gleason spiral bevel pair) and
  Tables 5.5 and 5.7 (tooth thickness of the Gleason pairs).
* H. J. Stadtfeld, *Development of a Face-Milled Spiral Bevel Gearset* and
  *Development of a Face-Hobbed Spiral Bevel Gearset*, Gear Technology, August
  and September/October 2015 (excerpts from chapter 2 of his book *Gleason
  Bevel Gear Technology*): pairs of uniform depth worked through by hand.
  FGPG's face-hobbing blades follow the second article (equally spaced inner
  and outer blades).  docs/bevel.md compares the conventions.

Sign convention: KHK and AGMA give the profile shift of an internal gear with
the opposite sign to FGPG.  FGPG follows ISO 21771 (negative tooth number for
the ring, ring tip radius ``m*(|z|/2 - a - x)``), so a ring shift of ``+0.516``
in KHK is ``x2 = -0.516`` here.

Backlash: FGPG's backlash factor ``b`` thins each tooth by ``b*m`` along the
line of action, i.e. by ``b*m/cos(alpha)`` on the reference circle.  An AGMA
thinning ``delta_sn`` therefore corresponds to ``b = delta_sn * cos(alpha)``.
"""

import math
import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, gear_math, geometry_generator
from fine_gear_profile_generator.core import bevel, bevel_blank, bevel_drawing, spiral_bevel
from fine_gear_profile_generator.core.bevel import rot_z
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


def _bevel_blank_sizes(b):
    """Tip diameter, apex to crown, axial face width and inner tip diameter of a bevel blank."""

    tip_line = b.face_width / math.cos(b.face_angle - b.pitch_angle)  # along the tip cone
    crown = b.outer_cone_distance * math.cos(b.pitch_angle) - b.addendum * math.sin(b.pitch_angle)
    return (b.outer_tip_diameter, crown, tip_line * math.cos(b.face_angle),
            b.outer_tip_diameter - 2 * tip_line * math.sin(b.face_angle))


class TestKHKStraightBevelPairs(unittest.TestCase):
    """KHK Tables 4.16 and 4.17: m = 3, alpha = 20 deg, z = 20 / 40, b = 22, shafts at 90 deg."""

    def test_standard_pair(self):
        # Table 4.17: h_a = 1.00 m, h_f = 1.25 m, all cones through the apex, as in FGPG.
        pair = bevel_blank.BevelGearPair(20, 40, 3, 22)
        for gear, delta, delta_a, delta_f, sizes in (
                (1, 26.56505, 29.12569, 23.36545, (65.3666, 58.6584, 19.2374, 43.9292)),
                (2, 63.43495, 65.99559, 60.23535, (122.6833, 27.3167, 8.9587, 82.4485))):
            b = bevel_blank.blank(pair, gear)
            self.assertAlmostEqual(b.outer_cone_distance, 67.08204, places=5)
            for angle, expected in ((b.pitch_angle, delta), (b.face_angle, delta_a), (b.root_angle, delta_f),
                                    (b.addendum_angle, 2.56064), (b.dedendum_angle, 3.19960)):
                self.assertAlmostEqual(math.degrees(angle), expected, places=5)
            for value, expected in zip(_bevel_blank_sizes(b), sizes, strict=True):
                self.assertAlmostEqual(value, expected, places=4)

    def test_gleason_pair(self):
        # Table 4.16: whole depth 2.188 m, h_a1 = 4.035, h_a2 = 1.965, i.e. x1 = 0.345.
        pair = bevel_blank.BevelGearPair(20, 40, 3, 22, dedendum_factor=1.188, profile_shift1=0.345)
        khk_tip_angles = (30.48699, 65.59398)
        for gear, h_a, h_f, theta_f, delta_f, d_a, crown in (
                (1, 4.035, 2.529, 2.15903, 24.40602, 67.2180, 58.1955),
                (2, 1.965, 4.599, 3.92194, 59.51301, 121.7575, 28.2425)):
            b = bevel_blank.blank(pair, gear)
            self.assertAlmostEqual(b.addendum, h_a, places=9)
            self.assertAlmostEqual(b.dedendum, h_f, places=9)
            self.assertAlmostEqual(math.degrees(b.dedendum_angle), theta_f, places=5)
            self.assertAlmostEqual(math.degrees(b.root_angle), delta_f, places=5)
            self.assertAlmostEqual(_bevel_blank_sizes(b)[0], d_a, places=4)
            self.assertAlmostEqual(_bevel_blank_sizes(b)[1], crown, delta=1e-4)
            # Difference in convention: Gleason's tip cone is parallel to the mate's root cone
            # (the same clearance along the face); FGPG's runs through the apex.
            mate = bevel_blank.blank(pair, 3 - gear)
            khk = khk_tip_angles[gear - 1]
            self.assertAlmostEqual(math.degrees(b.pitch_angle + mate.dedendum_angle), khk, places=5)
            self.assertAlmostEqual(khk - math.degrees(b.face_angle), (0.47973, 0.48117)[gear - 1], places=4)

    def test_gleason_pair_with_its_tip_cone(self):
        # Table 4.16 with tip_cone='parallel': tip angles theta_a1 = theta_f2, tip angles delta_a,
        # d_a, apex to crown, axial face width and inner tip diameter, all to print.
        pair = bevel_blank.BevelGearPair(20, 40, 3, 22, dedendum_factor=1.188, profile_shift1=0.345,
                                         tip_cone='parallel')
        for gear, theta_a, delta_a, sizes in ((1, 3.92194, 30.48699, (67.2180, 58.1955, 19.0029, 44.8425)),
                                              (2, 2.15903, 65.59398, (121.7575, 28.2425, 9.0969, 81.6609))):
            b = bevel_blank.blank(pair, gear)
            self.assertAlmostEqual(math.degrees(b.face_angle - b.pitch_angle), theta_a, places=5)
            self.assertAlmostEqual(math.degrees(b.face_angle), delta_a, places=5)
            for value, expected in zip(_bevel_blank_sizes(b), sizes, strict=True):
                self.assertAlmostEqual(value, expected, delta=1.01e-4)
            # The inner tip diameter again, from the drawn blank (tip at the toe).
            r, _ = bevel_drawing.DrawingGear(pair, gear).blank_outline()[2]
            self.assertAlmostEqual(2 * r, sizes[3], places=4)

    def test_gleason_tooth_thickness(self):
        # Table 5.5: m = 4, z = 16 / 40, h_a1 = 5.5456, h_a2 = 2.4544, K = 0.0259.  FGPG's
        # s_e = m (pi/2 + 2 x tan(alpha) + x_s) is KHK's formula with x_s1 = -x_s2 = K.
        pair = bevel_blank.BevelGearPair(16, 40, 4, 20, dedendum_factor=1.188, profile_shift1=0.3864,
                                         thickness_modification1=0.0259)
        for gear, expected in ((1, 7.5119), (2, 5.0545)):
            section = bevel.tooth_section(pair, gear)
            b = bevel_blank.blank(pair, gear)
            measured = 2 * section.half_thickness(b.pitch_angle) * b.outer_pitch_diameter / 2
            self.assertAlmostEqual(measured, expected, places=4)


class TestKHKSpiralBevelPair(unittest.TestCase):
    """KHK Tables 4.20 and 5.7 (Gleason): m = 3, z = 20 / 40, beta_m = 35 deg, b = 20.

    KHK gives the sizes at the heel in the transverse plane, FGPG at the mean point in the
    normal section; ``R_m / R_e`` (and ``cos(beta_m)`` for the thickness) lies between them.
    """

    def test_root_cones_and_thickness(self):
        ratio = (67.08204 - 10) / 67.08204
        h_a, h_f = (3.4275, 1.6725), (2.2365, 3.9915)
        m_mn = bevel_blank.SpiralBevelPair(20, 40, 3, 20).mean_normal_module
        # Root cones run through the apex; mean dedenda give x1 = -x2 and h_f*.
        mean_dedendum = [value * ratio / m_mn for value in h_f]
        shift = (h_a[0] - h_a[1]) / 2 * ratio / m_mn
        self.assertAlmostEqual(shift, (mean_dedendum[1] - mean_dedendum[0]) / 2, places=9)
        pair = bevel_blank.SpiralBevelPair(20, 40, 3, 20, spiral_angle_deg=35, depth='tapered',
                                           dedendum_factor=sum(mean_dedendum) / 2, profile_shift1=shift,
                                           thickness_modification1=0.060)
        for gear, delta_f, s_t in ((1, 24.65553, 5.6722), (2, 60.02976, 3.7526)):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            for radius in (pair.mean_cone_distance - 10, pair.mean_cone_distance + 10):
                self.assertAlmostEqual(math.degrees(model.root_polar(radius)), delta_f, places=4)
            normal = s_t * ratio * math.cos(math.radians(35))
            self.assertAlmostEqual(pair.tooth_thickness(gear), normal, places=4)


    def test_tip_cones(self):
        # Table 4.20: delta_a, d_a and inner tip diameter with tip_cone='parallel'.  FGPG takes
        # the addendum at the mean point: h_a(heel) - (b / 2) tan(theta_a).
        ratio = (67.08204 - 10) / 67.08204
        m_mn = bevel_blank.SpiralBevelPair(20, 40, 3, 20).mean_normal_module
        dedenda = [value * ratio / m_mn for value in (2.2365, 3.9915)]
        addenda = [(heel - 10 * math.tan(math.radians(theta))) / m_mn
                   for heel, theta in ((3.4275, 3.40519), (1.6725, 1.90952))]
        shift = (dedenda[1] - dedenda[0]) / 2
        self.assertAlmostEqual((addenda[0] - addenda[1]) / 2, shift, places=5)
        pair = bevel_blank.SpiralBevelPair(20, 40, 3, 20, depth='tapered', tip_cone='parallel',
                                           addendum_factor=sum(addenda) / 2, dedendum_factor=sum(dedenda) / 2,
                                           profile_shift1=shift)
        for gear, delta_a, d_a, d_i in ((1, 29.97024, 66.1313, 46.1140), (2, 65.34447, 121.4959, 85.1224)):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            self.assertAlmostEqual(math.degrees(model.delta + model.tip_tilt), delta_a, places=4)
            outline = bevel_drawing.DrawingGear(pair, gear).blank_outline()
            self.assertAlmostEqual(2 * outline[3][0], d_a, delta=2e-4)
            self.assertAlmostEqual(2 * outline[2][0], d_i, delta=2e-4)


class TestStadtfeldSpiralBevelPairs(unittest.TestCase):
    """z = 13 / 35, d_e2 = 190, b = 30, beta_m = 30 deg, left-hand pinion, uniform depth
    (h_a = m_n, h_f = 1.2 m_n).  The articles print two decimals and go on with rounded values."""

    def _pair(self, **extra):
        return bevel_blank.SpiralBevelPair(13, 35, 190 / 35, 30, spiral_angle_deg=30, hand='left',
                                           dedendum_factor=1.2, **extra)

    def test_blank(self):
        pair = self._pair()
        self.assertAlmostEqual(pair.mean_cone_distance, 86.34, places=2)
        self.assertAlmostEqual(pair.mean_normal_module, 4.00, delta=0.006)
        self.assertAlmostEqual(pair.depths(2)[0], 4.00, delta=0.006)
        self.assertAlmostEqual(pair.depths(2)[1], 4.80, delta=0.007)
        for gear, delta, face_apex, root_apex, roll in ((1, 20.38, 11.49, 13.78, 0.348245),
                                                        (2, 69.62, 4.27, 5.12, 0.937404)):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            self.assertAlmostEqual(math.degrees(model.delta), delta, places=2)
            # Face and root cones parallel to the pitch cone: their apexes on the axis.
            self.assertAlmostEqual(model.addendum / math.sin(model.delta), face_apex, delta=0.02)
            self.assertAlmostEqual(model.dedendum / math.sin(model.delta), root_apex, delta=0.03)
            self.assertAlmostEqual(math.sin(model.delta), roll, delta=1e-4)
        tip = 190 + 2 * pair.depths(2)[0] * math.cos(math.radians(69.62))
        self.assertAlmostEqual(tip, 192.78, delta=0.015)

    def test_face_milling_cutter(self):
        pair = self._pair(cutter_radius=76.2)
        x, y = pair.cutter_centre()
        self.assertAlmostEqual(x, 48.24, places=2)
        self.assertAlmostEqual(y, 65.99, places=2)
        self.assertAlmostEqual(math.hypot(x, y), 81.74, places=2)
        # Blade radii at the tips of the pinion's and the ring gear's blades.
        for gear, radii in ((1, (74.80, 77.59)), (2, (71.31, 81.09))):
            blades = spiral_bevel.SpiralBevelGear(pair, gear).blades
            depth = pair.depths(gear)[1] * (-1 if gear == 1 else 1)
            tips = sorted(blade.radius + blade.slope * depth for blade in blades)
            for value, expected in zip(tips, radii, strict=True):
                self.assertAlmostEqual(value, expected, delta=0.01)

    def test_face_hobbing_cutter_setting(self):
        # 17 blade groups, r_c = 88.  The article's offset angle asin(m_n z_0 / (2 r_c)) with
        # m_n = 4.00 is FGPG's construction through the rolling point (m_n = 4.0054).
        pair = self._pair(cutting='face_hobbing', cutter_radius=88.0, blade_groups=17)
        x, y = pair.cutter_centre()
        self.assertAlmostEqual(x, 75.20, delta=0.06)
        self.assertAlmostEqual(y, 87.29, delta=0.06)
        self.assertAlmostEqual(math.hypot(x, y), 115.22, delta=0.05)
        offset = math.asin(pair.mean_normal_module * 17 / (2 * 88.0))
        angle = pair.spiral_angle - offset
        self.assertAlmostEqual(x, pair.mean_cone_distance - 88.0 * math.sin(angle), places=9)
        self.assertAlmostEqual(y, 88.0 * math.cos(angle), places=9)

    def test_face_hobbing_blades(self):
        # The article's cutter: blade offset r_c sin(delta_W) = 34.00 from the cutter centre,
        # normal radius R_N = r_c cos(delta_W) = 81.17, blade point radii (in the blade plane,
        # from the foot of the offset) R_N +/- h_f tan(alpha) = 82.92 (inside) and 79.42
        # (outside) for both members, and the outside blades a phase of 180 deg / 17 = 10.59 deg
        # after the inside ones.  The article goes on with m_n = 4.00 (FGPG 4.0054).
        pair = self._pair(cutting='face_hobbing', cutter_radius=88.0, blade_groups=17)
        k = pair.hob_ratio
        for gear in (1, 2):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            tips = []
            for blade in model.blades:
                foot = -float(blade.base @ blade.normal)  # rho of the foot of the offset
                offset = abs(float(blade.base[0] * blade.normal[1] - blade.base[1] * blade.normal[0]))
                self.assertAlmostEqual(offset, 34.00, delta=0.05)
                self.assertAlmostEqual(blade.radius - foot, 81.17, delta=0.03)
                tips.append(blade.radius + blade.slope * blade.tip - foot)
            self.assertEqual(len(tips), 2)
            for value, expected in zip(sorted(tips), (79.42, 82.92), strict=True):
                self.assertAlmostEqual(value, expected, delta=0.03)
        inner, outer = spiral_bevel.SpiralBevelGear(pair, 1).blades
        phase = math.pi / 17
        self.assertAlmostEqual(math.degrees(phase), 10.59, places=2)
        turned = [spiral_bevel.HobbedBlade(inner.centre[:2], inner.radius, inner.slope, inner.material, inner.tip,
                                           inner.edge, inner.near, ratio=k,
                                           normal=tuple(rot_z(sign * phase)[:2, :2] @ inner.normal),
                                           base=tuple(rot_z(sign * phase)[:2, :2] @ inner.base))
                  for sign in (1, -1)]
        taus = np.linspace(-0.2, 0.2, 5)
        self.assertTrue(any(np.allclose(t.tooth_line(taus), outer.tooth_line(taus + sign * phase), atol=1e-10)
                            for t, sign in zip(turned, (1, -1), strict=True)))
        # "The correct tooth thickness (except the backlash)" without profile shift: half the
        # pitch at every cone distance (FGPG's calculation; the article prints no thickness).
        for gear in (1, 2):
            model = spiral_bevel.SpiralBevelGear(pair, gear)
            for radius, expected in ((pair.outer_cone_distance - 30, 6.003), (pair.mean_cone_distance, 7.265),
                                     (pair.outer_cone_distance, 8.527)):
                lo, hi = model.section(radius).half_widths(model.delta)
                self.assertAlmostEqual((hi - lo) * radius * math.sin(model.delta), expected, delta=5e-4)


if __name__ == '__main__':
    unittest.main()
