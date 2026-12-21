"""Smallest radius of curvature of the generated root fillet (ISO 21771-1, 10.4 and 11.4.5).

At the bottom of the fillet the tip round touches the root circle, on the
line through the gear centre and the pitch point.  The curvature centre of
the round there (the circle's centre; for a helical gear the curvature centre
of the transverse ellipse, radius ``r_ea^2 / r_eb``, 10.4) moves on a path
whose radius of curvature at that point follows from Euler-Savary:
``a^2 / (k + a)``, ``a`` being its distance below the pitch point and
``1/k = 1/r + 1/r_0`` (``k = r`` for a rack).  The fillet's radius there is
that plus the round's own radius of curvature.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from fine_gear_profile_generator.core import fillet_curvature, gear_core
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core import shaper_fillet
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.utils import config_manager

DEFAULTS = config_manager.get_default_gear_pair_parameters()


def path_radius(a: float, k: float) -> float:
    return a * a / (k + a)


class TestRadii(unittest.TestCase):
    def test_circle(self):
        t = np.linspace(0.2, 1.4, 50)
        radius = fillet_curvature.radii_of_curvature(np.column_stack([3 * np.cos(t), 3 * np.sin(t)]))
        np.testing.assert_allclose(radius, 3.0, rtol=1e-12)

    def test_straight_and_short(self):
        self.assertIsNone(fillet_curvature.smallest_radius([(0, 0), (1, 1), (2, 2)]))
        self.assertIsNone(fillet_curvature.smallest_radius([(0, 0), (1, 1)]))


class TestGeneratedFillets(unittest.TestCase):
    def check_bottom(self, params, expected):
        result = gear_core.generate_gear_pair(params)
        gear = result.basic.gear1
        self.assertAlmostEqual(gear.fillet_curvature_min, expected, delta=1e-4)
        self.assertAlmostEqual(gear.fillet_curvature_diameter, gear.root_diameter, delta=2e-4)
        self.assertEqual(result.gear1.profile.fillet_curvature,
                         (gear.fillet_curvature_min, gear.fillet_curvature_diameter))
        self.assertTrue(any(line.startswith("root fillet (trochoid): smallest radius of curvature")
                            for line in gear.lines(params.module)))
        self.assertEqual(gear.to_dict()["fillet_smallest_radius_of_curvature_mm"],
                         gear.fillet_curvature_min)
        return gear

    def test_spur_rack(self):
        tooth = gg.resolve_tooth(DEFAULTS, 'driver')
        m = DEFAULTS.module
        r = m * tooth.teeth / 2
        rho = tooth.hob_edge * m
        r_f = m * (tooth.teeth / 2 - tooth.dedendum + tooth.shift)
        a = r - (r_f + rho)
        self.check_bottom(DEFAULTS, rho + path_radius(a, r))

    def test_helical_rack_ellipse(self):
        beta = np.deg2rad(20.0)
        params = replace(DEFAULTS, helix_angle_deg=20.0)
        result = gear_core.generate_gear_pair(params)
        m_n = params.module
        r = m_n * params.driver.teeth / (2 * np.cos(beta))
        r_f = 0.5 * result.basic.gear1.root_diameter
        # 10.4: the transverse ellipse of the round has r_eb = rho (radial) and
        # r_ea = rho / cos(beta); at its bottom point its radius of curvature is r_ea^2 / r_eb.
        rho = DEFAULTS.hob_edge_radius * m_n
        r_e = rho / np.cos(beta) ** 2
        a = r - (r_f + r_e)
        self.check_bottom(params, r_e + path_radius(a, r))

    def test_spur_shaper(self):
        params = replace(DEFAULTS, root_fillet_method='shaper_trochoid',
                         shaper_cutter=ShaperCutterParameters(teeth=40))
        tooth = gg.resolve_tooth(params, 'driver')
        m = params.module
        r_f = m * (tooth.teeth / 2 - tooth.dedendum + tooth.shift)
        rho = tooth.hob_edge * m
        fillet = shaper_fillet.generate_shaper_fillet(
            module=m, teeth=tooth.teeth, pressure_angle_rad=tooth.base_angle,
            flank_base_angle=tooth.involute_start_angle, root_radius=r_f, cutter_teeth=40,
            tip_radius=rho, samples=5)
        c, z, n0 = fillet.center_distance, tooth.teeth, 40
        r_w, r_w0 = c * z / (z + n0), c * n0 / (z + n0)
        a = r_w - (r_f + rho)
        self.check_bottom(params, rho + path_radius(a, r_w * r_w0 / (r_w + r_w0)))

    def test_not_given(self):
        for params in (replace(DEFAULTS, hob_protuberance=0.1),
                       replace(DEFAULTS, root_fillet_method='mating_optimized'),
                       replace(DEFAULTS, hob_edge_radius=0.0)):
            with self.subTest(params=params):
                gear = gear_core.generate_gear_pair(params).basic.gear1
                self.assertIsNone(gear.fillet_curvature_min)
                self.assertFalse(any("smallest radius of curvature" in line
                                     for line in gear.lines(params.module)))
        ring = gear_core.generate_gear_pair(
            replace(DEFAULTS, driven=replace(DEFAULTS.driven, teeth=-60),
                    root_fillet_method='shaper_trochoid'))
        self.assertIsNone(ring.basic.gear2.fillet_curvature_min)


if __name__ == "__main__":
    unittest.main()
