"""Helical gears: transverse section, rack fillet with an elliptical tip, ratios.

The rack fillet is checked independently of the envelope formula in
``core/helical.py``: the hob is defined here again in the normal plane, its
transverse section is the normal section stretched by ``1/cos(beta)``, and the
rack is moved through the whole generating motion.  Every point of the drawn
flank (fillet and involute) must touch the rack in some position and must never
lie inside it.
"""

import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from fine_gear_profile_generator.core import gear_core, geometry_generator, helical
from fine_gear_profile_generator.core.models import (GearPairParameters, GearSpec,
                                                     SegmentationSettings, Spline)
from fine_gear_profile_generator.tests.test_external_references import _pair, _radius_range
from fine_gear_profile_generator.utils import config_manager, output_naming


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, beta=20.0, module=1.0, alpha=20.0, backlash=0.05,
                c=0.2, seg=60, **kw):
    return GearPairParameters(
        module=module, pressure_angle_deg=alpha, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=c, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, 20, seg), helix_angle_deg=beta, **kw)


def flank_points(profile):
    """Drawn points of flank 1 (positive polar angles) up to the end of the involute."""
    pts = []
    for el in profile.elements:
        if isinstance(el, Spline):
            pts += [p for p in el.vertices if p[1] > 0]
    pts = np.array(pts)
    r = np.hypot(*pts.T)
    keep = r <= profile.involute_radii[1] * (1 + 1e-12)
    return pts[keep]


class RackSweep:
    """The cutting rack of one gear, from its normal-plane definition."""

    def __init__(self, params: GearPairParameters, gear_type: str):
        spec = params.driver if gear_type == 'driver' else params.driven
        beta = np.deg2rad(params.helix_angle_deg)
        self.stretch = 1 / np.cos(beta)
        m_n, a_n = params.module, np.deg2rad(params.pressure_angle_deg)
        self.r = spec.teeth * m_n * self.stretch / 2
        self.a_n = a_n
        # The standard rack, moved in by b m_n / (2 sin alpha_n) for the backlash
        # (ISO 21771-1 9.6): generating profile shift x_E.
        x_e = spec.profile_shift - params.backlash_factor / (2 * np.sin(a_n))
        self.h_ref = x_e * m_n
        self.h_tip = (x_e - params.dedendum_factor) * m_n
        self.rho = params.hob_edge_radius * m_n
        self.h_c = self.h_tip + self.rho
        self.w_ref = np.pi * m_n / 4
        self.h_t = self.h_c - self.rho * np.sin(a_n)  # where the round meets the flank

    def boundary(self, h):
        """Transverse half width of the rack tooth at height h (nan below its tip)."""
        h = np.asarray(h, dtype=float)
        line = self.w_ref + (h - self.h_ref) * np.tan(self.a_n)
        t_c = self.w_ref + (self.h_c - self.h_ref) * np.tan(self.a_n) - self.rho / np.cos(self.a_n)
        u = np.clip((self.h_c - h) / self.rho, -1, 1) if self.rho > 0 else np.zeros_like(h)
        round_ = t_c + self.rho * np.sqrt(1 - u ** 2)
        w = np.where(h >= self.h_t, line, round_)
        return np.where(h < self.h_tip - 1e-9, np.nan, w * self.stretch)

    def gap(self, point, phi):
        """Distance along the pitch line from the rack flank (negative: inside the rack)."""
        c, s = np.cos(phi), np.sin(phi)
        x, y = c * point[0] - s * point[1], s * point[0] + c * point[1]
        h, t = x - self.r, y - self.r * phi
        g = t - self.boundary(h)
        return np.where(np.isnan(g), 1e3, g)  # below the rack tip: far away

    def worst(self, points):
        """Largest |touching gap| and most negative gap over the points."""
        phis = np.linspace(-1.2, 1.2, 6001)
        touch, inside = 0.0, 0.0
        for p in points:
            if np.hypot(*p) < self.r + self.h_tip + 1e-7:
                continue  # the root point: cut by the tip in one position only
            g = self.gap(p, phis)
            i = int(np.argmin(g))
            res = minimize_scalar(lambda f, p=p: float(self.gap(p, f)),
                                  bounds=(phis[max(i - 1, 0)], phis[min(i + 1, len(phis) - 1)]),
                                  method='bounded', options={'xatol': 1e-13})
            best = min(res.fun, g[i])
            touch = max(touch, abs(best))
            inside = min(inside, best)
        return touch, inside


class TestHelical(unittest.TestCase):

    def test_spur_parameters_pass_through(self):
        params = make_params(beta=0.0)
        self.assertIs(helical.transverse_parameters(params), params)
        result = gear_core.generate_gear_pair(params)
        self.assertIsNone(result.analysis.overlap_ratio)
        self.assertIs(result.section, params)

    def test_envelope_matches_rack_trochoid_for_spur(self):
        # The elliptical-tip generator with beta = 0 (forced) reproduces the
        # closed-form rack trochoid, with and without undercut.
        for z1, x1 in ((18, 0.2), (8, 0.0), (12, -0.3)):
            params = make_params(z1=z1, x1=x1, beta=0.0, seg=1500)
            spur = geometry_generator.generate_tooth_profile(params, 'driver')
            forced = geometry_generator.generate_tooth_profile(replace(params, transverse=True), 'driver')
            self.assertEqual(spur[4], forced[4])
            np.testing.assert_allclose(spur[0].involute_radii, forced[0].involute_radii,
                                       rtol=0, atol=1e-9)
            a, b = flank_points(spur[0]), flank_points(forced[0])
            seg_a, seg_b = a[:-1], np.diff(a, axis=0)
            for p in b[::25]:
                t = np.clip(((p - seg_a) * seg_b).sum(1) / (seg_b ** 2).sum(1), 0, 1)
                d = np.min(np.hypot(*(seg_a + t[:, None] * seg_b - p).T))
                self.assertLess(d, 2e-6, (z1, x1))

    def test_khk_normal_system_helical_pair(self):
        # KHK Gear Technical Reference, Table 4.8: normal system, profile-shifted
        # helical pair m_n = 3, alpha_n = 20, beta = 30, z = 12/60, x_n = 0.09809/0.
        params = replace(_pair(3.0, 12, 0.09809, 60, 0.0, tip_shortening=True), helix_angle_deg=30.0)
        result = gear_core.generate_gear_pair(params)
        self.assertAlmostEqual(result.analysis.center_distance, 125.000, places=3)
        self.assertAlmostEqual(result.section.pressure_angle_deg, 22.79588, places=5)
        self.assertAlmostEqual(result.section.module * 12, 41.569, places=3)
        self.assertAlmostEqual(result.section.module * 60, 207.846, places=3)
        for gear, (df, da) in ((result.gear1, (34.657, 48.153)), (result.gear2, (200.346, 213.842))):
            low, high = _radius_range(gear.profile)
            self.assertAlmostEqual(2 * low, df, delta=0.0015)
            self.assertAlmostEqual(2 * high, da, delta=0.0015)

    def test_drawn_flank_is_cut_by_the_helical_rack(self):
        cases = [
            (make_params(beta=0.0, seg=200), 'driver'),  # spur: same rack, same infeed
            (make_params(z1=8, x1=0.0, beta=0.0, seg=200), 'driver'),  # spur undercut
            (make_params(beta=20.0, seg=200), 'driver'),
            (make_params(beta=20.0, seg=200), 'driven'),
            (make_params(z1=12, x1=0.1, beta=30.0, c=0.38, seg=200), 'driver'),
            (make_params(z1=8, x1=0.0, beta=15.0, seg=200), 'driver'),  # undercut
            (make_params(z1=10, x1=0.0, beta=35.0, c=0.0, seg=200), 'driver'),  # sharp hob tip
        ]
        for params, gear_type in cases:
            with self.subTest(beta=params.helix_angle_deg, z=params.driver.teeth, gear=gear_type):
                section = helical.transverse_parameters(params)
                profile = geometry_generator.generate_tooth_profile(section, gear_type)[0]
                touch, inside = RackSweep(params, gear_type).worst(flank_points(profile)[::4])
                self.assertLess(touch, 2e-6)
                self.assertGreater(inside, -2e-6)

    def test_undercut_is_reported(self):
        result = gear_core.generate_gear_pair(make_params(z1=8, x1=0.0, beta=15.0))
        self.assertNotEqual(result.gear1.undercut_status, "OK")
        # Virtual tooth number z/cos^3(beta) = 31: no undercut.
        result = gear_core.generate_gear_pair(make_params(z1=12, x1=0.0, beta=40.0))
        self.assertEqual(result.gear1.undercut_status, "OK")

    def test_contact_ratios(self):
        params = make_params(beta=20.0, face_width=10.0)
        result = gear_core.generate_gear_pair(params)
        s = result.section
        a_t = np.deg2rad(s.pressure_angle_deg)
        rb1, rb2 = (s.module * z * np.cos(a_t) / 2 for z in (18, 36))
        ra1, ra2 = (g.profile.tip_radius for g in (result.gear1, result.gear2))
        a = result.analysis.center_distance
        a_wt = np.arccos((rb1 + rb2) / a)
        eps_alpha = (np.sqrt(ra1 ** 2 - rb1 ** 2) + np.sqrt(ra2 ** 2 - rb2 ** 2)
                     - a * np.sin(a_wt)) / (np.pi * s.module * np.cos(a_t))
        self.assertAlmostEqual(result.analysis.contact_ratio, eps_alpha, places=9)
        eps_beta = 10.0 * np.sin(np.deg2rad(20.0)) / np.pi
        self.assertAlmostEqual(result.analysis.overlap_ratio, eps_beta, places=12)
        self.assertAlmostEqual(result.analysis.total_contact_ratio, eps_alpha + eps_beta, places=9)
        self.assertIsNone(gear_core.generate_gear_pair(make_params(beta=20.0)).analysis.overlap_ratio)
        # Working pressure angle from the normal-plane shift (ISO 21771-1):
        # inv(alpha_wt) = 2 tan(alpha_n) (x1 + x2) / (z1 + z2) + inv(alpha_t).
        inv = lambda v: np.tan(v) - v
        self.assertAlmostEqual(inv(a_wt), 2 * np.tan(np.deg2rad(20)) * 0.2 / 54 + inv(a_t), places=12)

    def test_other_fillet_methods_are_used(self):
        params = replace(make_params(beta=20.0), root_fillet_method='mating_optimized',
                         driven_fillet_method='shaper_trochoid')
        result = gear_core.generate_gear_pair(params)
        # See test_helical_mating_fillet and test_helical_shaper_fillet.
        self.assertEqual(result.gear1.notes, [])
        self.assertIsNotNone(result.gear1.fillet_info)
        self.assertEqual(result.gear2.notes, [])
        self.assertEqual(result.gear2.root_strength.method, 'shaper_trochoid')
        self.assertIn('helical', result.gear2.root_strength.note)

    def test_input_checks(self):
        for kw in ({'beta': 45.0}, {'beta': -5.0}, {'helix_hand': 'up'}, {'face_width': -1.0}):
            with self.assertRaises(ValueError):
                make_params(**kw)

    def test_parameters_round_trip_and_naming(self):
        params = make_params(beta=15.5, helix_hand='left', face_width=12.0)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual((again.helix_angle_deg, again.helix_hand, again.face_width),
                         (15.5, 'left', 12.0))
        config = config_manager.config_with_inputs(
            config_manager.load_app_config(), output_naming.inputs_from_parameters(params))
        loaded = config_manager.get_default_gear_pair_parameters(config)
        self.assertEqual((loaded.helix_angle_deg, loaded.helix_hand, loaded.face_width),
                         (15.5, 'left', 12.0))
        self.assertTrue(output_naming.describe_parameters(params).endswith('_beta15.5L'))
        self.assertNotIn('beta', output_naming.describe_parameters(make_params(beta=0.0)))

    def test_headless_run(self):
        from fine_gear_profile_generator.main import run_headless_mode
        with tempfile.TemporaryDirectory() as tmp:
            code = run_headless_mode(tmp, name='h', overrides={'helix_angle': 20.0, 'face_width': 10.0})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'h.json'), encoding='utf-8') as handle:
                record = json.load(handle)
        self.assertEqual(record['inputs']['helix_angle_beta'], 20.0)
        self.assertAlmostEqual(record['results']['helical']['overlap_ratio'],
                               10.0 * np.sin(np.deg2rad(20.0)) / np.pi, places=9)


if __name__ == '__main__':
    unittest.main()
