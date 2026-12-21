"""Shaper-cutter root fillet of helical gears (stage 6c-3).

A helical shaper cutter meshes with the helical gear, in every transverse
plane, like a spur cutter with the transverse values.  Its tip round, a circle
of radius rho0 in the cutter's normal section, is taken as an ellipse in the
transverse section (rho0 radially, rho0 / cos(beta_s) across, beta_s the helix
angle at the round's centre), and the fillet is the envelope of that ellipse.
"""

from __future__ import annotations

import unittest

import numpy as np
from scipy.optimize import minimize_scalar

from fine_gear_profile_generator.core import gear_core, gear_math, geometry_generator
from fine_gear_profile_generator.core import shaper_fillet as sf
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.tests.test_helical import flank_points, make_params


def polyline_distance(points, line):
    """Distance of each point to the polyline ``line``."""
    a, b = line[:-1], line[1:]
    keep = np.hypot(*(b - a).T) > 0
    a, b = a[keep], b[keep]
    ab = b - a
    t = np.clip(((points[:, None, :] - a[None]) * ab[None]).sum(-1) / (ab ** 2).sum(-1), 0, 1)
    foot = a[None] + t[..., None] * ab[None]
    return np.hypot(foot[..., 0] - points[:, None, 0], foot[..., 1] - points[:, None, 1]).min(1)


def shaper(n0=50, **kw):
    return make_params(root_fillet_method='shaper_trochoid',
                       shaper_cutter=ShaperCutterParameters(teeth=n0), **kw)


def fillet_inputs(z=18, x=0.2, alpha_deg=20.0):
    vals = gear_math.calculate_gear_parameters(1.0, z, alpha_deg, x, 0.05, 1.0, 1.25, 0.2, 0.1)
    return dict(module=1.0, teeth=z, pressure_angle_rad=np.deg2rad(alpha_deg),
                flank_base_angle=vals[2], root_radius=z / 2 + x - 1.25, cutter_teeth=50,
                tip_radius=0.2)


class TestEllipticalTip(unittest.TestCase):

    def test_tiny_helix_angle_reproduces_the_spur_cutter(self):
        """The ellipse code with a 1e-6 rad helix gives the circle code's fillet."""
        for z, x in ((18, 0.2), (10, 0.0)):  # the second one undercuts
            with self.subTest(z=z):
                kw = fillet_inputs(z, x)
                spur = sf.generate_shaper_fillet(**kw, samples=80)
                ell = sf.generate_shaper_fillet(**kw, samples=80, helix_angle_rad=1e-6)
                self.assertEqual(spur.tangent_to_involute, ell.tangent_to_involute)
                self.assertAlmostEqual(spur.soi_radius, ell.soi_radius, delta=1e-5)
                self.assertLess(np.abs(spur.points - ell.points).max(), 2e-5)

    def test_fillet_is_the_envelope_of_the_tip_ellipse(self):
        """Every fillet point touches the moving tip ellipse once and is never inside it."""
        kw = fillet_inputs(18, 0.2, alpha_deg=np.rad2deg(np.arctan(np.tan(np.deg2rad(20))
                                                                     / np.cos(np.deg2rad(25)))))
        beta = np.deg2rad(25.0)
        result = sf.generate_shaper_fillet(**kw, samples=40, helix_angle_rad=beta)
        alpha, z, n0, rho = kw['pressure_angle_rad'], kw['teeth'], kw['cutter_teeth'], kw['tip_radius']
        r0, rb0 = n0 / 2, n0 / 2 * np.cos(alpha)
        half = (np.pi / 2) / n0 + np.tan(alpha) - alpha
        rs0 = result.cutter_outside_radius - rho
        k = 1 / np.cos(np.arctan(np.tan(beta) * rs0 / r0))
        gamma = sf._elliptical_tip_angle(rs0, rho, k, rb0, half, 0.0)
        s = rs0 * np.array([np.cos(np.pi - gamma), np.sin(np.pi - gamma)])
        u_r = s / rs0
        u_t = np.array([-u_r[1], u_r[0]])
        C = result.center_distance

        def level(theta, p):  # ellipse implicit value of work point p (1 on the ellipse)
            c, sn = np.cos(theta), np.sin(theta)
            w = np.array([c * p[0] - sn * p[1], sn * p[0] + c * p[1]]) - np.array([C, 0.0])
            t0 = -z / n0 * theta
            c0, s0 = np.cos(-t0), np.sin(-t0)
            d = np.array([c0 * w[0] - s0 * w[1], s0 * w[0] + c0 * w[1]]) - s
            return (d @ u_r / rho) ** 2 + (d @ u_t / (rho * k)) ** 2

        theta_deep = -(n0 / z) * gamma
        span = 0.6
        for p in result.points[1:-1]:
            grid = np.linspace(theta_deep - span, theta_deep + span, 1201)
            values = [level(t, p) for t in grid]
            j = int(np.argmin(values))
            res = minimize_scalar(lambda t, p=p: level(t, p), bounds=(grid[max(j - 1, 0)], grid[j + 1]),
                                  method='bounded', options={'xatol': 1e-12})
            self.assertAlmostEqual(res.fun, 1.0, delta=1e-6)


class TestHelicalShaperFillet(unittest.TestCase):

    def test_fillet_is_used_and_reported(self):
        result = gear_core.generate_gear_pair(shaper())
        rack = gear_core.generate_gear_pair(make_params())
        for gear, ref in ((result.gear1, rack.gear1), (result.gear2, rack.gear2)):
            self.assertEqual(gear.notes, [])
            strength = gear.root_strength
            self.assertLess(strength.product, ref.root_strength.product)
            self.assertAlmostEqual(strength.rack_product, ref.root_strength.product, places=9)
            self.assertIn('virtual spur gear', strength.note)
            self.assertAlmostEqual(gear.profile.involute_radii[1], ref.profile.involute_radii[1],
                                   places=12)

    def test_large_cutter_tends_to_the_helical_rack_fillet(self):
        """With 2000 cutter teeth the fillet is the hob's (6a), undercut included."""
        for z1, x1, beta in ((18, 0.2, 20.0), (10, 0.0, 15.0), (30, 0.0, 40.0)):
            with self.subTest(z=z1, beta=beta):
                big = gear_core.generate_gear_pair(shaper(n0=2000, z1=z1, x1=x1, beta=beta, seg=60))
                rack = gear_core.generate_gear_pair(make_params(z1=z1, x1=x1, beta=beta, seg=400))
                a, b = flank_points(big.gear1.profile), flank_points(rack.gear1.profile)
                self.assertLess(polyline_distance(a, b).max(), 0.002)  # 1 um for spur, too
                self.assertAlmostEqual(big.gear1.root_strength.product,
                                       rack.gear1.root_strength.product,
                                       delta=0.006 * rack.gear1.root_strength.product)

    def test_normal_cutter_factors(self):
        """Tip radius and cutter shift are normal factors, as for the hob."""
        base = shaper()
        p = geometry_generator.helical.transverse_parameters(base)
        tooth = geometry_generator.resolve_tooth(p, 'driver')
        explicit = make_params(root_fillet_method='shaper_trochoid',
                               shaper_cutter=ShaperCutterParameters(teeth=50, tip_radius_factor=0.2))
        a = gear_core.generate_gear_pair(base).gear1.profile
        b = gear_core.generate_gear_pair(explicit).gear1.profile
        self.assertLess(np.abs(flank_points(a) - flank_points(b)).max(), 1e-12)
        self.assertAlmostEqual(tooth.hob_edge * p.module, 0.2, places=12)


if __name__ == '__main__':
    unittest.main()
