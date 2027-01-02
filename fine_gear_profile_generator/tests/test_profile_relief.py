"""Tip and root relief (ISO 21771-1, 8.3.2)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from itertools import pairwise
from unittest import mock

import numpy as np
from scipy.optimize import minimize_scalar

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, helical, inspection
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core.models import (Arc, GearPairParameters, GearSpec,
                                                     SegmentationSettings, Spline)
from fine_gear_profile_generator.utils import config_manager


def make_params(z1=20, x1=0.0, z2=40, x2=0.0, e=0.0, beta=0.0, **extra):
    return GearPairParameters(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=0.0,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.38, tooth_edge_radius=e,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=40, edge=30, root_round=15),
        helix_angle_deg=beta, **extra)


def section(params, gear_type='driver'):
    """``(rb, flank start angle, r_Ff, r_Fa)`` of the unrelieved flank, transverse."""
    plain = replace(params, tip_relief=0.0, root_relief=0.0, driven_tip_relief=0.0,
                    driven_root_relief=0.0)
    transverse = helical.transverse_parameters(plain)
    tooth = gg.resolve_tooth(transverse, gear_type)
    rb = 0.5 * transverse.module * tooth.teeth * np.cos(tooth.base_angle)
    profile = gear_core.generate_gear_pair(plain)
    profile = profile.gear1 if gear_type == 'driver' else profile.gear2
    r_ff, r_fa = profile.profile.involute_radii
    return rb, tooth.involute_start_angle, r_ff, r_fa


def flank_vertices(profile):
    """Spline vertices of flank 1 (y > 0)."""
    pts = [v for el in profile.elements if isinstance(el, Spline) for v in el.vertices]
    pts = np.unique(np.round(np.asarray(pts), 15), axis=0)
    return pts[pts[:, 1] > 0]


def deviation(pts, rb, start):
    """Turn of each point from the nominal involute, times r_b (the normal relief)."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    t = np.sqrt(np.maximum((r / rb) ** 2 - 1, 0))
    return r, (np.arctan2(pts[:, 1], pts[:, 0]) - (start + t - np.arctan(t))) * rb


def roll(radius, rb):
    return np.sqrt(radius ** 2 - rb ** 2)


def expected(r, rb, r_ff, r_fa, tip=0.0, d_ca=None, root=0.0, d_cf=None):
    rho = roll(r, rb)
    out = np.zeros_like(rho)
    if tip:
        start = roll(d_ca / 2, rb)
        out += np.where(rho > start, tip * (rho - start) / (roll(r_fa, rb) - start), 0)
    if root:
        start = roll(d_cf / 2, rb)
        out += np.where(rho < start, root * (start - rho) / (start - roll(r_ff, rb)), 0)
    return out


class TestFlank(unittest.TestCase):
    def check_relief(self, params, tip, d_ca, root, d_cf):
        rb, start, r_ff, r_fa = section(params)
        relieved = replace(params, tip_relief=tip, tip_relief_diameter=d_ca, root_relief=root,
                           root_relief_diameter=d_cf)
        profile = gear_core.generate_gear_pair(relieved).gear1.profile
        r_ff = profile.involute_radii[0]  # where the fillet meets the relieved flank (#146)
        pts = flank_vertices(profile)
        r, dev = deviation(pts, rb, start)
        on_flank = (r > r_ff * (1 + 1e-9)) & (r < r_fa)
        self.assertGreater(on_flank.sum(), 30)
        np.testing.assert_allclose(dev[on_flank],
                                   expected(r[on_flank], rb, r_ff, r_fa, tip, d_ca, root, d_cf),
                                   atol=1e-9)
        return profile, rb, start, r_ff, r_fa

    def test_relief_grows_linearly_along_the_line_of_action(self):
        for e in (0.0, 0.1):
            for beta in (0.0, 15.0):
                with self.subTest(e=e, beta=beta):
                    params = make_params(e=e, beta=beta)
                    _, _, r_ff, r_fa = section(params)
                    d_ca = 2 * (r_fa - 0.3 * (r_fa - r_ff))
                    d_cf = 2 * (r_ff + 0.25 * (r_fa - r_ff))
                    self.check_relief(params, 0.012, d_ca, 0.008, d_cf)

    def test_relief_is_a_normal_offset_of_the_involute(self):
        params = make_params()
        rb, start, r_ff, r_fa = section(params)
        d_ca = 2 * (r_fa - 0.4 * (r_fa - r_ff))
        profile = gear_core.generate_gear_pair(
            replace(params, tip_relief=0.02, tip_relief_diameter=d_ca)).gear1.profile
        pts = flank_vertices(profile)
        r, dev = deviation(pts, rb, start)
        relieved = dev > 0.002
        self.assertGreater(relieved.sum(), 5)
        for point, amount in zip(pts[relieved], dev[relieved], strict=True):
            def distance(t, point=point):
                phi = start + t - np.arctan(t)
                return np.hypot(*(point - rb * np.hypot(1, t) * np.array([np.cos(phi),
                                                                          np.sin(phi)])))
            nearest = minimize_scalar(distance, bounds=(0.0, 2.0), method='bounded',
                                      options={'xatol': 1e-13}).fun
            self.assertAlmostEqual(nearest, amount, places=8)

    def test_tip_round_touches_the_relieved_flank_and_the_tip_circle(self):
        params = make_params(e=0.15)
        rb, start, r_ff, r_fa = section(params)
        tip, d_ca = 0.015, 2 * (r_fa - 0.3 * (r_fa - r_ff))
        profile = gear_core.generate_gear_pair(
            replace(params, tip_relief=tip, tip_relief_diameter=d_ca)).gear1.profile
        ra = profile.tip_radius
        rounds = [el for el in profile.elements if isinstance(el, Arc)
                  and np.hypot(*el.center) > 1 and abs(el.radius - 0.3) < 1e-12
                  and el.center[1] > 0]
        self.assertEqual(len(rounds), 1)
        arc = rounds[0]
        centre = np.asarray(arc.center)
        self.assertAlmostEqual(np.hypot(*centre), ra - arc.radius, places=10)
        point = centre + arc.radius * np.array([np.cos(arc.start_angle),
                                                np.sin(arc.start_angle)])
        # The point is on the relieved flank ...
        r, dev = deviation(point[None, :], rb, start)
        self.assertAlmostEqual(dev[0], expected(r, rb, r_ff, r_fa, tip, d_ca)[0], places=10)

        # ... and the round's radius there is normal to the flank.
        def flank(rho):
            t = rho / rb
            phi = start + t - np.arctan(t) + tip * (rho - roll(d_ca / 2, rb)) / (
                roll(r_fa, rb) - roll(d_ca / 2, rb)) / rb
            return np.hypot(rb, rho) * np.array([np.cos(phi), np.sin(phi)])
        rho = roll(r[0], rb)
        tangent = (flank(rho + 1e-6) - flank(rho - 1e-6)) / 2e-6
        self.assertAlmostEqual(np.dot(tangent / np.hypot(*tangent),
                                      (point - centre) / arc.radius), 0.0, places=8)

    def test_root_fillet_turns_with_the_root_relief(self):
        for method in ('rack_trochoid', 'shaper_trochoid'):
            with self.subTest(method=method):
                params = replace(make_params(root_fillet_method=method),
                                 segmentation=SegmentationSettings(involute=40, edge=30, root_round=600))
                rb, start, r_ff, r_fa = section(params)
                root, d_cf = 0.01, 2 * (r_ff + 0.3 * (r_fa - r_ff))
                plain = gear_core.generate_gear_pair(params).gear1.profile
                relieved = gear_core.generate_gear_pair(
                    replace(params, root_relief=root, root_relief_diameter=d_cf)).gear1.profile
                a, b = flank_vertices(plain), flank_vertices(relieved)
                # The same curve, turned to where it is tangent to the relieved flank (#146): by
                # about the amount, and run on past the plain d_Ff.
                turn = relieved.fillet_joint.turn
                self.assertAlmostEqual(turn * rb, root, delta=0.1 * root)
                self.assertGreater(relieved.involute_radii[0], r_ff)
                (ra, ta), (rb_, tb) = ((np.hypot(*p.T), np.arctan2(p[:, 1], p[:, 0])) for p in
                                       (v[np.argsort(np.hypot(*v.T))] for v in (a, b)))
                low = ra[0]
                on = (rb_ > low + 0.02) & (rb_ < r_ff * (1 - 1e-9))
                self.assertGreater(on.sum(), 100)
                np.testing.assert_allclose(tb[on] - np.interp(rb_[on], ra, ta), turn, atol=2e-6)
                self.check_relief(params, 0.0, 0.0, root, d_cf)

    def test_protuberance_hob_and_helical_shaper(self):
        cases = (make_params(hob_protuberance=0.06, hob_protuberance_angle_deg=10.0,
                             hob_allowance=0.02),
                 make_params(beta=12.0, root_fillet_method='shaper_trochoid', e=0.1))
        for params in cases:
            with self.subTest(params=params):
                _, _, r_ff, r_fa = section(params)
                self.check_relief(params, 0.01, 2 * (r_fa - 0.3 * (r_fa - r_ff)), 0.006,
                                  2 * (r_ff + 0.2 * (r_fa - r_ff)))

    def test_outline_is_closed(self):
        for e in (0.0, 0.1):
            with self.subTest(e=e):
                params = make_params(e=e)
                _, _, r_ff, r_fa = section(params)
                params = replace(params, tip_relief=0.02,
                                 tip_relief_diameter=2 * (r_fa - 0.3 * (r_fa - r_ff)),
                                 root_relief=0.01,
                                 root_relief_diameter=2 * (r_ff + 0.3 * (r_fa - r_ff)))
                elements = gear_core.generate_gear_pair(params).gear1.profile.elements

                def ends(el):
                    if isinstance(el, Spline):
                        return [np.asarray(el.vertices[0]), np.asarray(el.vertices[-1])]
                    c = np.asarray(el.center)
                    return [c + el.radius * np.array([np.cos(t), np.sin(t)])
                            for t in (el.start_angle, el.end_angle)]

                for a, b in pairwise(elements):
                    gap = min(np.linalg.norm(p - q) for p in ends(a) for q in ends(b))
                    self.assertLess(gap, 1e-9)


class TestPair(unittest.TestCase):
    def relieved(self, params):
        _, _, r_ff, r_fa = section(params)
        return replace(params, tip_relief=0.01,
                       tip_relief_diameter=2 * (r_fa - 0.3 * (r_fa - r_ff)), root_relief=0.01,
                       root_relief_diameter=2 * (r_ff + 0.3 * (r_fa - r_ff)))

    def test_no_relief_changes_nothing(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params).gear1.profile
        same = gear_core.generate_gear_pair(
            replace(params, tip_relief_diameter=40.0, root_relief_diameter=39.0)).gear1.profile
        self.assertEqual(len(plain.elements), len(same.elements))
        for a, b in zip(plain.elements, same.elements, strict=True):
            self.assertEqual(a, b)
        self.assertFalse(any("8.3.2" in n for n in plain.notes))

    def test_contact_ratio_uses_the_unrelieved_flank(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params)
        relieved = gear_core.generate_gear_pair(self.relieved(params))
        self.assertEqual(plain.analysis.contact_ratio_drawn, relieved.analysis.contact_ratio_drawn)
        # The root relief moves d_Ff (#146); contact still starts above it.
        (low, high), (relieved_low, relieved_high) = (p.gear1.profile.involute_radii for p in (plain, relieved))
        self.assertEqual(high, relieved_high)
        self.assertTrue(low < relieved_low < low + 0.1)
        self.assertTrue(any("tip relief C_alpha_a = 0.0100 mm" in n and "8.3.2" in n
                            for n in relieved.gear1.profile.notes))

    def test_root_strength_of_the_drawn_root(self):
        params = make_params(e=0.1)
        rb, _, r_ff, r_fa = section(params)
        plain = gear_core.generate_gear_pair(params).gear1.profile.root_strength
        tip_only = gear_core.generate_gear_pair(replace(
            params, tip_relief=0.01,
            tip_relief_diameter=2 * (r_fa - 0.3 * (r_fa - r_ff)))).gear1.profile.root_strength
        self.assertEqual(plain.form_factor, tip_only.form_factor)
        root = gear_core.generate_gear_pair(replace(
            params, root_relief=0.01,
            root_relief_diameter=2 * (r_ff + 0.3 * (r_fa - r_ff)))).gear1.profile.root_strength
        # The turned fillets make the critical section thinner by about 2 C_alpha_f r / r_b.
        self.assertAlmostEqual(plain.critical_thickness - root.critical_thickness,
                               2 * 0.01 * r_ff / rb, delta=0.002)
        self.assertGreater(root.form_factor, plain.form_factor)

    def test_inspection_reads_the_unrelieved_flank(self):
        params = self.relieved(make_params())
        rb, _, r_ff, r_fa = section(params)
        geometry = gear_core.generate_gear_pair(params).gear1
        low, high = inspection._involute_roll_range(geometry, params, 'driver')
        self.assertAlmostEqual(high, roll(params.tip_relief_diameter / 2, rb) / rb, places=9)
        self.assertAlmostEqual(low, roll(params.root_relief_diameter / 2, rb) / rb, places=9)

    def test_gear_2_values_and_internal(self):
        params = make_params()
        _, _, r_ff, r_fa = section(params, 'driven')
        result = gear_core.generate_gear_pair(replace(
            params, driven_tip_relief=0.01,
            driven_tip_relief_diameter=2 * (r_fa - 0.3 * (r_fa - r_ff))))
        self.assertFalse(any("8.3.2" in n for n in result.gear1.profile.notes))
        self.assertTrue(any("8.3.2" in n for n in result.gear2.profile.notes))
        ring = gear_core.generate_gear_pair(make_params(z2=-60, driven_tip_relief=0.01,
                                                        driven_tip_relief_diameter=118.0))
        self.assertFalse(any("8.3.2" in n for n in ring.gear1.profile.notes))
        self.assertTrue(any("8.3.2" in n for n in ring.gear2.profile.notes))

    def test_refused(self):
        params = make_params(e=0.1)
        _, _, r_ff, r_fa = section(params)
        mid = r_ff + 0.5 * (r_fa - r_ff)
        cases = (
            (dict(tip_relief=0.01, tip_relief_diameter=2 * r_fa + 0.01), "must lie on the"),
            (dict(root_relief=0.01, root_relief_diameter=2 * r_ff - 0.01), "must lie on the"),
            (dict(tip_relief=0.01, tip_relief_diameter=2 * mid - 0.2, root_relief=0.01,
                  root_relief_diameter=2 * mid + 0.2), "overlap"),
            (dict(tip_relief=2.0, tip_relief_diameter=2 * mid), "pointed"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    gear_core.generate_gear_pair(replace(params, **extra))

    def test_root_relief_with_tip_chamfer(self):
        params = make_params(tip_chamfer_height=0.2)
        _, _, r_ff, r_fa = section(params)
        result = gear_core.generate_gear_pair(replace(
            params, root_relief=0.01, root_relief_diameter=2 * (r_ff + 0.2 * (r_fa - r_ff))))
        self.assertTrue(any("root relief" in n for n in result.gear1.profile.notes))


class TestInputs(unittest.TestCase):
    def test_validation(self):
        for extra, message in (({'tip_relief': -0.01}, "must not be negative"),
                               ({'root_relief': 0.01}, "start diameter d_C_alpha_f"),
                               ({'driven_tip_relief': 0.01}, "gear 2")):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    make_params(**extra)

    def test_dictionary_and_config(self):
        params = make_params(tip_relief=0.01, tip_relief_diameter=43.0, root_relief=0.005,
                             root_relief_diameter=40.0, driven_tip_relief=0.02,
                             driven_tip_relief_diameter=83.0)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.profile_relief('driver'), (0.01, 43.0, 0.005, 40.0))
        self.assertEqual(again.profile_relief('driven'), (0.02, 83.0, 0.0, 0.0))
        loaded = config_manager.get_default_gear_pair_parameters(
            {"defaults": {"tip_relief_caa": 0.01, "tip_relief_dca": 20.0,
                          "root_relief_caf2": 0.02, "root_relief_dcf2": 36.0}})
        self.assertEqual(loaded.profile_relief('driver'), (0.01, 20.0, 0.0, 0.0))
        self.assertEqual(loaded.profile_relief('driven'), (0.0, 0.0, 0.02, 36.0))
        default = config_manager.get_default_gear_pair_parameters()
        self.assertEqual(default.profile_relief('driver'), (0.0, 0.0, 0.0, 0.0))


def run(tmp, **kwargs):
    out = io.StringIO()
    with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
        code = fgpg_main.run_headless_mode(tmp, name="run", **kwargs)
    return code, out.getvalue()


class TestHeadless(unittest.TestCase):
    def test_headless_run_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, overrides={'tip_relief': 0.01, 'tip_relief_d': 19.8,
                                            'root_relief': 0.005, 'root_relief_d': 18.0})
            self.assertEqual(code, 0, out)
            self.assertIn("tip relief C_alpha_a", out)
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["tip_relief_caa"], 0.01)
        self.assertEqual(inputs["tip_relief_dca"], 19.8)
        self.assertEqual(inputs["root_relief_dcf"], 18.0)
        self.assertEqual(inputs["tip_relief_caa2"], 0.0)

    def test_bad_values_are_refused(self):
        for overrides in ({'tip_relief': -0.1}, {'tip_relief': 0.01},
                          {'tip_relief': 0.01, 'tip_relief_d': 30.0}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                code, _ = run(tmp, overrides=overrides)
                self.assertEqual(code, 1)

    def test_command_line_flags(self):
        argv = ['--headless', '--tip-relief', '0.01', '--tip-relief-diameter', '43',
                '--root-relief', '0.005', '--root-relief-diameter', '40',
                '--tip-relief-2', '0.02', '--tip-relief-diameter-2', '83',
                '--root-relief-2', '0.004', '--root-relief-diameter-2', '79']
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(argv)
        overrides = headless.call_args[0][7]
        params = fgpg_main._apply_overrides(make_params(), overrides)
        self.assertEqual(params.profile_relief('driver'), (0.01, 43.0, 0.005, 40.0))
        self.assertEqual(params.profile_relief('driven'), (0.02, 83.0, 0.004, 79.0))


if __name__ == "__main__":
    unittest.main()
