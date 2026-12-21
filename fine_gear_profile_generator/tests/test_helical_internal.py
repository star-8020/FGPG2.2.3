"""Internal helical gear pairs (stage 6d).

A helical pinion in a helical ring meshes, in every transverse plane, like a
spur internal pair with the transverse values, so the pair is drawn and checked
in the transverse section as an external helical pair is.  The ring is drawn
through its complement as for spur rings; a shaper-cut ring's cutter tip round
is an ellipse in this section.
"""

from __future__ import annotations

import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from fine_gear_profile_generator.core import gear_core, gear_math, helical
from fine_gear_profile_generator.core import internal_shaper_fillet as isf
from fine_gear_profile_generator.core import shaper_fillet
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.io.image_exporter import _structured_profile_to_polyline
from fine_gear_profile_generator.tests.test_helical import make_params
from fine_gear_profile_generator.tests.test_helical_shaper_fillet import polyline_distance
from fine_gear_profile_generator.tests.test_internal_mating_fillet import InternalMeshCheck
from fine_gear_profile_generator.tests.test_internal_shaper_fillet import _local, _ring

PAIRS = ((20, 0.2, -60, -0.2), (28, 0.4098, -85, -0.6678), (12, 0.0, -40, 0.0))
METHODS = ('rack_trochoid', 'shaper_trochoid', 'mating_optimized')


def internal(z1=20, x1=0.2, z2=-60, x2=-0.2, beta=20.0, method='rack_trochoid', **kw):
    return make_params(z1=z1, x1=x1, z2=z2, x2=x2, beta=beta, root_fillet_method=method,
                       driven_fillet_method=method, **kw)


def outline(gear):
    return np.column_stack(_structured_profile_to_polyline(gear.profile))


class TestInternalHelicalPair(unittest.TestCase):

    def test_spur_limit(self):
        """A vanishing helix angle gives the spur internal pair, for every fillet method."""
        for method in METHODS:
            for z1, x1, z2, x2 in PAIRS:
                with self.subTest(method=method, z1=z1, z2=z2):
                    kw = dict(z1=z1, x1=x1, z2=z2, x2=x2, method=method, seg=80)
                    spur = gear_core.generate_gear_pair(internal(beta=0.0, **kw))
                    tiny = gear_core.generate_gear_pair(internal(beta=1e-6, **kw))
                    for a, b in ((spur.gear1, tiny.gear1), (spur.gear2, tiny.gear2)):
                        pa, pb = outline(a), outline(b)
                        gap = max(polyline_distance(pa, pb).max(), polyline_distance(pb, pa).max())
                        self.assertLess(gap, 0.0005)  # 0.5 um at m = 1 (sampling)
                        self.assertEqual(a.notes, b.notes)
                    p1, p2 = spur.gear1.root_strength.product, tiny.gear1.root_strength.product
                    self.assertAlmostEqual(p2 / p1, 1.0, delta=0.002)
                    self.assertIsNone(tiny.gear2.root_strength.product)
                    self.assertAlmostEqual(spur.analysis.contact_ratio, tiny.analysis.contact_ratio,
                                           places=6)

    def test_centre_distance_and_working_pressure_angle(self):
        """ISO 21771-1: inv(alpha_wt) = inv(alpha_t) + 2 tan(alpha_n) (x1 + x2) / (z1 + z2)."""
        for z1, x1, z2, x2, beta in ((20, 0.3, -60, 0.1, 15.0), (28, 0.4098, -85, -0.6678, 25.0),
                                     (17, 0.0, -51, 0.0, 30.0)):
            with self.subTest(z1=z1, z2=z2, beta=beta):
                result = gear_core.generate_gear_pair(internal(z1, x1, z2, x2, beta, seg=20))
                b, an = np.deg2rad(beta), np.deg2rad(20.0)
                at = np.arctan(np.tan(an) / np.cos(b))
                inv_wt = gear_math.inv(at) + 2 * np.tan(an) * (x1 + x2) / (z1 + z2)
                awt = brent_inverse_involute(inv_wt)
                a = (z1 + z2) / (2 * np.cos(b)) * np.cos(at) / np.cos(awt)  # m_n = 1
                self.assertAlmostEqual(result.analysis.center_distance, a, places=9)

    def test_drawn_pair_meshes_on_the_involutes(self):
        """Rolling the drawn transverse outlines: the first contact is on both involutes."""
        for method in ('rack_trochoid', 'shaper_trochoid'):
            with self.subTest(method=method):
                result = gear_core.generate_gear_pair(internal(method=method, seg=50))
                g1, g2 = result.gear1.profile, result.gear2.profile
                mesh = InternalMeshCheck(result, abs(result.analysis.center_distance), steps=20)
                for sign in (1, -1):
                    in1, in2 = mesh.overlap(mesh.first_contact(sign) + sign * 1e-5)
                    self.assertTrue(len(in1) and len(in2))
                    self.assertGreaterEqual(in1.min(), g1.involute_radii[0] - 1e-9)
                    self.assertLessEqual(in2.max(), g2.involute_radii[1] + 1e-9)

    def test_pinion_load_point(self):
        """The load acts at the virtual outer point of single contact, the path starting where
        the ring's drawn involute ends at its tip (inner circle), as in an external pair."""
        for z1, x1, z2, x2, beta in ((20, 0.2, -60, -0.2, 20.0), (28, 0.4098, -85, -0.6678, 30.0)):
            with self.subTest(z1=z1, beta=beta):
                result = gear_core.generate_gear_pair(internal(z1, x1, z2, x2, beta, backlash=0.0))
                s = result.section
                a = abs(result.analysis.center_distance)
                alpha_t = np.deg2rad(s.pressure_angle_deg)
                rb1, rb2 = (s.module * abs(z) * np.cos(alpha_t) / 2 for z in (z1, z2))
                alpha_wt = np.arccos((rb2 - rb1) / a)
                ring_tip = result.gear2.profile.involute_radii[0]
                sap = np.sqrt(ring_tip ** 2 - rb2 ** 2) - a * np.sin(alpha_wt)
                tip_roll = np.sqrt(result.gear1.profile.involute_radii[1] ** 2 - rb1 ** 2)
                eps_a = (tip_roll - max(sap, 0.0)) / (np.pi * s.module * np.cos(alpha_t))
                z_n = helical.virtual_teeth(z1, beta, alpha_t)
                beta_b = np.arctan(np.tan(np.deg2rad(beta)) * np.cos(alpha_t))
                d_bn = z_n * np.cos(np.deg2rad(20.0))
                d_an = z_n + 2 * result.gear1.profile.involute_radii[1] - s.module * z1
                p_bn = np.pi * np.cos(np.deg2rad(20.0))
                sap_n = max(np.sqrt((d_an / 2) ** 2 - (d_bn / 2) ** 2)
                            - p_bn * eps_a / np.cos(beta_b) ** 2, 0.0)
                d_en = 2 * np.hypot(sap_n + p_bn, d_bn / 2)
                report = result.gear1.root_strength
                self.assertAlmostEqual(report.load_diameter, d_en, places=9)
                self.assertIn('virtual spur gear', report.note)
                self.assertIn('internal gear', result.gear2.root_strength.note)

    def test_fillet_methods_differ_only_at_the_root(self):
        rack = gear_core.generate_gear_pair(internal(seg=40))
        for method in ('shaper_trochoid', 'mating_optimized'):
            with self.subTest(method=method):
                other = gear_core.generate_gear_pair(internal(method=method, seg=40))
                self.assertAlmostEqual(other.analysis.contact_ratio_drawn,
                                       rack.analysis.contact_ratio_drawn, places=9)
                self.assertAlmostEqual(other.gear1.profile.involute_radii[1],
                                       rack.gear1.profile.involute_radii[1], places=12)
                self.assertAlmostEqual(other.gear2.profile.involute_radii[0],
                                       rack.gear2.profile.involute_radii[0], places=12)
                self.assertLess(other.gear1.root_strength.product,
                                rack.gear1.root_strength.product)


class TestInternalHelicalMatingFillet(unittest.TestCase):
    """The allowance is normal (``mating_allowance * m_n``), as for external helical pairs."""

    ALLOWANCE = 0.05

    @classmethod
    def setUpClass(cls):
        cls.params = internal(28, 0.4098, -85, -0.6678, 20.0, method='mating_optimized',
                              backlash=0.065, seg=100)
        cls.result = gear_core.generate_gear_pair(cls.params)

    def test_both_gears_get_a_fillet(self):
        pinion, ring = self.result.gear1, self.result.gear2
        self.assertEqual((pinion.notes, ring.notes), ([], []))
        self.assertTrue(pinion.fillet_info.internal_pair)
        self.assertTrue(ring.fillet_info.ring)
        self.assertLess(pinion.fillet_info.strength, 0.9 * pinion.fillet_info.rack_strength)
        self.assertAlmostEqual(pinion.root_strength.product, pinion.fillet_info.strength, places=12)

    def test_outlines_clear_with_allowance_and_touch_on_involutes(self):
        a_w = abs(self.result.analysis.center_distance)
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = InternalMeshCheck(self.result, a_w + self.ALLOWANCE / 2, steps=36)
        for sign in (1, -1):
            in1, in2 = mesh.overlap(mesh.first_contact(sign) + sign * 5e-6)
            self.assertTrue(len(in1) and len(in2))
            self.assertGreaterEqual(in1.min(), info1.form_diameter / 2 - 1e-9)
            self.assertLessEqual(in2.max(), info2.form_diameter / 2 + 1e-9)

    def test_deeper_mesh_hits_a_fillet(self):
        a_w = abs(self.result.analysis.center_distance)
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = InternalMeshCheck(self.result, a_w + 1.5 * self.ALLOWANCE)
        in1, in2 = mesh.overlap(mesh.first_contact(1) + 2e-4)
        self.assertTrue((len(in1) and in1.min() < info1.form_diameter / 2)
                        or (len(in2) and in2.max() > info2.form_diameter / 2))


class TestEllipticalRingCutter(unittest.TestCase):
    """The tip round of a helical cutter inside a ring is an ellipse in the transverse plane."""

    def test_vanishing_helix_is_the_spur_fillet(self):
        for teeth, shift, n0, rho, prot in ((60, 0.0, 25, 0.2, 0.0), (85, -0.6678, 40, 0.25, 0.0),
                                            (60, 0.0, 25, 0.3, 0.05)):
            with self.subTest(teeth=teeth, n0=n0, prot=prot):
                ring = _ring(teeth, shift)
                args = (1.0, ring['z'], ring['alpha'], ring['psi'], ring['root'], n0, rho, prot)
                spur = isf.generate_internal_shaper_fillet(*args, ring_tip_radius=ring['tip'],
                                                           samples=60)
                tiny = isf.generate_internal_shaper_fillet(*args, ring_tip_radius=ring['tip'],
                                                           samples=60, helix_angle_rad=1e-7)
                self.assertLess(np.abs(spur.points - tiny.points).max(), 1e-6)
                self.assertEqual(spur.tangent_to_involute, tiny.tangent_to_involute)
                self.assertEqual(spur.warnings, tiny.warnings)

    def test_fillet_is_the_envelope_of_the_ellipse(self):
        """Every fillet point lies on the moving ellipse and nowhere inside it."""
        ring = _ring(60, 0.0)
        n0, rho, beta = 25, 0.2, np.deg2rad(25.0)
        f = isf.generate_internal_shaper_fillet(1.0, ring['z'], ring['alpha'], ring['psi'],
                                                ring['root'], n0, rho, samples=40,
                                                helix_angle_rad=beta)
        rb0 = 0.5 * n0 * np.cos(ring['alpha'])
        psi0 = np.pi / 2 / n0 + gear_math.inv(ring['alpha'])
        rs0 = f.cutter_outside_radius - rho
        k = 1.0 / np.cos(np.arctan(np.tan(beta) * rs0 / (0.5 * n0)))
        gamma = shaper_fillet._elliptical_tip_angle(rs0, rho, k, rb0, psi0, 0.0)
        s = rs0 * np.array([np.cos(gamma), np.sin(gamma)])
        u_r = s / rs0
        u_t = np.array([-u_r[1], u_r[0]])
        C, ratio = f.center_distance, ring['z'] / n0

        def level(theta, p):
            c, sn = np.cos(theta), np.sin(theta)
            w = np.array([c * p[0] - sn * p[1], sn * p[0] + c * p[1]]) - np.array([C, 0.0])
            c0, s0 = np.cos(-ratio * theta), np.sin(-ratio * theta)
            d = np.array([c0 * w[0] - s0 * w[1], s0 * w[0] + c0 * w[1]]) - s
            return (d @ u_r / rho) ** 2 + (d @ u_t / (rho * k)) ** 2

        theta_deep = -(n0 / ring['z']) * gamma
        for p in _local(f.points, ring['z'])[1:-1]:
            grid = np.linspace(theta_deep - 0.15, theta_deep + 0.15, 1201)
            values = [level(t, p) for t in grid]
            j = int(np.argmin(values))
            res = minimize_scalar(lambda t, p=p: level(t, p), bounds=(grid[j - 1], grid[j + 1]),
                                  method='bounded', options={'xatol': 1e-12})
            self.assertAlmostEqual(res.fun, 1.0, delta=1e-6)

    def test_helical_ring_uses_the_elliptical_cutter(self):
        params = internal(method='shaper_trochoid',
                          shaper_cutter=ShaperCutterParameters(teeth=25), seg=40)
        result = gear_core.generate_gear_pair(params)
        ring = result.gear2
        self.assertFalse(any('rack fillet is used' in n for n in ring.notes), ring.notes)
        self.assertEqual(ring.root_strength.method, 'shaper_trochoid')
        # Normal cutter values: the same outline when the default tip radius (the
        # ring's hob edge c) is given explicitly as a normal factor.
        explicit = internal(method='shaper_trochoid', seg=40,
                            shaper_cutter=ShaperCutterParameters(teeth=25, tip_radius_factor=0.2))
        other = gear_core.generate_gear_pair(explicit).gear2
        self.assertLess(np.abs(outline(ring) - outline(other)).max(), 1e-12)


def brent_inverse_involute(value):
    from scipy.optimize import brentq
    return brentq(lambda a: gear_math.inv(a) - value, 1e-9, np.pi / 2 - 1e-9, xtol=1e-16)


if __name__ == '__main__':
    unittest.main()
