"""Protuberance hob (ISO 21771-1, 8.2.1 and 9.2.1)."""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, gear_math, helical
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core.models import GearPairParameters, GearSpec, SegmentationSettings
from fine_gear_profile_generator.utils import config_manager


def make_params(z1=20, x1=0.0, z2=40, x2=0.0, c=0.38, backlash=0.0, beta=0.0, **extra):
    return GearPairParameters(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=c, tooth_edge_radius=0.0,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=15, edge=10, root_round=15),
        helix_angle_deg=beta, **extra)


def fillet(params, protuberance, angle_deg, samples=40):
    tooth = gg.resolve_tooth(params, 'driver')
    return tooth, helical.rack_fillet(
        replace(params, transverse=True), tooth.teeth, tooth.shift, tooth.backlash,
        tooth.dedendum, tooth.hob_edge, tooth.involute_start_angle, samples,
        protuberance, np.deg2rad(angle_deg))


def outline(profile):
    """All points of the drawn tooth (arc data and spline vertices)."""
    values = []
    for element in profile.elements:
        if hasattr(element, "vertices"):
            values.extend(np.ravel(element.vertices))
        else:
            values.extend([*element.center, element.radius, element.start_angle,
                           element.end_angle])
    return np.asarray(values, dtype=float)


def note_values(notes):
    for note in notes:
        match = re.search(r"q_Fs = ([\d.]+) mm, root form diameter d_Ff = ([\d.]+) mm", note)
        if match:
            return float(match.group(1)), float(match.group(2))
    return None


class TestFillet(unittest.TestCase):
    def test_flank_start_matches_the_shifted_round(self):
        # Where the shifted tip round dominates, the involute starts where the trochoid
        # of a rack with the round moved by pr - q (an equivalent backlash b + 2 s_pr)
        # crosses it, as in ISO 21771-1, 10.1.
        for z, x, pr, angle in ((20, 0.0, 0.05, 10.0), (12, 0.5, 0.06, 12.0),
                                (30, 0.0, 0.15, 5.0)):
            with self.subTest(z=z, x=x, pr=pr):
                params = make_params(z1=z, x1=x, c=0.25 if z == 12 else 0.38)
                tooth, (theta, _, _, undercut) = fillet(params, pr, angle)
                self.assertTrue(undercut)
                tip, end = gear_math.rack_tip_path(tooth.teeth, tooth.base_angle, tooth.shift,
                                                    tooth.backlash + 2 * pr, tooth.dedendum,
                                                    tooth.hob_edge)
                crossing = gear_math.find_undercut_crossing(
                    2.0, tooth.teeth, tooth.base_angle, tooth.shift, tooth.dedendum,
                    tooth.hob_edge, tooth.involute_start_angle, tip, -abs(end) - 1)
                self.assertAlmostEqual(theta, crossing[0], delta=5e-6)

    def test_corner_of_a_steep_protuberance_flank(self):
        # With a flank angle close to the pressure angle the corner K, where the
        # protuberance flank meets the main flank, starts the involute: a rack point at
        # height h above the reference line touches the involute at the roll length
        # r sin(alpha) + h / sin(alpha).
        params = make_params(z1=30)
        tooth, (theta, _, _, _) = fillet(params, 0.02, 19.0)
        alpha, alpha_pr = np.deg2rad(20.0), np.deg2rad(19.0)
        s, rho = 0.02 * 2.0, 0.38 * 2.0
        centre = -1.25 * 2.0 + rho
        tangent = centre - rho * np.sin(alpha_pr)
        run = (s - rho * (1 - np.cos(alpha - alpha_pr))) / np.sin(alpha - alpha_pr)
        h_k = tangent + run * np.cos(alpha_pr)
        r = 30.0
        expected = (r * np.sin(alpha) + h_k / np.sin(alpha)) / (r * np.cos(alpha))
        self.assertAlmostEqual(theta, expected, places=9)

    def test_undercut_depth_is_pr_minus_q(self):
        params = make_params()
        for pr in (0.06, 0.1, 0.2):
            with self.subTest(pr=pr):
                tooth, (_, points, _, _) = fillet(params, pr / 2.0, 10.0, samples=200)
                rb = 20.0 * np.cos(np.deg2rad(20.0))
                depth = helical.fillet_undercut(points, rb, tooth.involute_start_angle)
                self.assertAlmostEqual(depth, pr, delta=0.03 * pr)

    def test_outline_runs_from_root_to_involute(self):
        params = make_params()
        tooth, (theta, points, root_angle, _) = fillet(params, 0.05, 10.0, samples=100)
        points = np.asarray(points)
        radius = np.hypot(points[:, 0], points[:, 1])
        angle = np.arctan2(points[:, 1], points[:, 0])
        r_root = 20.0 - 2.0 * tooth.dedendum
        self.assertAlmostEqual(radius[0], r_root, places=6)
        self.assertAlmostEqual(angle[0], root_angle, places=9)
        rb = 20.0 * np.cos(np.deg2rad(20.0))
        self.assertAlmostEqual(radius[-1], rb * np.hypot(1.0, theta), places=9)
        self.assertAlmostEqual(angle[-1], tooth.involute_start_angle + theta - np.arctan(theta),
                               places=9)
        self.assertTrue(np.all(np.diff(radius) > -1e-9))

    def test_too_small_protuberance_is_refused(self):
        with self.assertRaisesRegex(ValueError, "pr - q must be above"):
            fillet(make_params(), 1e-4, 5.0)


class TestPair(unittest.TestCase):
    def test_zero_protuberance_changes_nothing(self):
        params = make_params(backlash=0.05)
        plain = gear_core.generate_gear_pair(params)
        same = gear_core.generate_gear_pair(replace(params, hob_protuberance_angle_deg=15.0))
        np.testing.assert_array_equal(outline(plain.gear1.profile),
                                      outline(same.gear1.profile))

    def test_allowance_raises_the_root(self):
        # ISO 21771-1, 9.2.1, 9.3 and 9.5: the hob roughs with q left on each flank, i.e.
        # at a profile shift larger by q / (m_n sin(alpha_n)); only the root moves out.
        for beta in (0.0, 15.0):
            with self.subTest(beta=beta):
                a = gear_core.generate_gear_pair(make_params(beta=beta, hob_protuberance=0.16,
                                                             hob_allowance=0.06))
                b = gear_core.generate_gear_pair(make_params(beta=beta, hob_protuberance=0.1))
                raise_ = 0.06 / np.sin(np.deg2rad(20.0))
                self.assertAlmostEqual(a.basic.gear1.root_diameter - b.basic.gear1.root_diameter,
                                       2 * raise_, places=9)
                self.assertAlmostEqual(a.gear1.profile.root_radius,
                                       0.5 * a.basic.gear1.root_diameter, places=9)
                bottom = min(np.hypot(*np.asarray(e.vertices).T).min()
                             for e in a.gear1.profile.elements if hasattr(e, "vertices"))
                self.assertAlmostEqual(bottom, a.gear1.profile.root_radius, places=6)
                # The undercut left after finishing is still about pr - q.
                depth_a, _ = note_values(a.gear1.profile.notes)
                depth_b, _ = note_values(b.gear1.profile.notes)
                self.assertAlmostEqual(depth_a, depth_b, delta=0.004)
                self.assertTrue(any("machining allowance q = 0.06" in n and "9.3" in n
                                    for n in a.gear1.profile.notes))
                self.assertFalse(any("machining allowance q =" in n for n in b.gear1.profile.notes))
                # The mate's tip clearance to this root shrinks by the same amount.
                self.assertAlmostEqual(b.basic.gear2.tip_clearance - a.basic.gear2.tip_clearance,
                                       raise_, places=9)

    def test_allowance_equal_to_protuberance(self):
        a = gear_core.generate_gear_pair(make_params(hob_protuberance=0.05, hob_allowance=0.05))
        b = gear_core.generate_gear_pair(make_params())
        self.assertAlmostEqual(a.basic.gear1.root_diameter - b.basic.gear1.root_diameter,
                               2 * 0.05 / np.sin(np.deg2rad(20.0)), places=9)

    def test_note_and_strength(self):
        params = make_params(backlash=0.05)
        plain = gear_core.generate_gear_pair(params)
        cut = gear_core.generate_gear_pair(replace(params, hob_protuberance=0.1))
        self.assertIsNone(note_values(plain.gear1.profile.notes))
        depth, form = note_values(cut.gear1.profile.notes)
        self.assertAlmostEqual(depth, 0.1, delta=0.003)
        self.assertGreater(form, 20.0 * np.cos(np.deg2rad(20.0)))
        self.assertLess(form, 40.0)
        # Gear 2 uses the gear 1 hob unless given its own.
        self.assertIsNotNone(note_values(cut.gear2.profile.notes))
        self.assertGreater(cut.gear1.root_strength.form_factor,
                           plain.gear1.root_strength.form_factor)

    def test_gear_2_values(self):
        params = make_params(hob_protuberance=0.1, driven_hob_protuberance=0.0)
        result = gear_core.generate_gear_pair(params)
        self.assertIsNotNone(note_values(result.gear1.profile.notes))
        self.assertIsNone(note_values(result.gear2.profile.notes))
        self.assertEqual(params.protuberance('driven'), (0.0, 10.0, 0.0))

    def test_helical(self):
        params = make_params(beta=15.0, hob_protuberance=0.1)
        depth, _ = note_values(gear_core.generate_gear_pair(params).gear1.profile.notes)
        cos_beta_b = np.sqrt(1 - (np.sin(np.deg2rad(15.0)) * np.cos(np.deg2rad(20.0))) ** 2)
        self.assertAlmostEqual(depth, 0.1 / cos_beta_b, delta=0.004)

    def test_not_used_notes(self):
        internal = gear_core.generate_gear_pair(make_params(z2=-60, hob_protuberance=0.1))
        self.assertTrue(any("not used for an internal gear" in n
                            for n in internal.gear2.profile.notes))
        defaults = config_manager.get_default_gear_pair_parameters()
        mating = gear_core.generate_gear_pair(replace(
            defaults, hob_protuberance=0.05, root_fillet_method='mating_optimized'))
        self.assertTrue(any("protuberance hob is not used" in n
                            for n in mating.gear1.profile.notes))
        equal = gear_core.generate_gear_pair(make_params(hob_protuberance=0.05,
                                                         hob_allowance=0.05))
        self.assertTrue(any("pr = q" in n or "protuberance pr = machining allowance q" in n
                            for n in equal.gear1.profile.notes))


class TestInputs(unittest.TestCase):
    def test_validation(self):
        for extra, message in (({'hob_protuberance': -0.1}, "protuberance"),
                               ({'hob_allowance': -0.1}, "allowance"),
                               ({'hob_protuberance': 0.05, 'hob_allowance': 0.1}, "root fillet"),
                               ({'hob_protuberance': 0.1, 'hob_protuberance_angle_deg': 20.0},
                                "angle"),
                               ({'hob_protuberance': 0.1, 'hob_protuberance_angle_deg': 0.0},
                                "angle"),
                               ({'driven_hob_allowance': 0.1}, "gear 2")):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    make_params(**extra)

    def test_dictionary_and_config(self):
        params = make_params(hob_protuberance=0.1, hob_protuberance_angle_deg=12.0,
                             hob_allowance=0.03, driven_hob_protuberance=0.08)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.protuberance('driver'), (0.1, 12.0, 0.03))
        self.assertEqual(again.protuberance('driven'), (0.08, 12.0, 0.03))
        config = {"defaults": {"hob_protuberance_pr": 0.1, "hob_protuberance_angle": 8.0,
                               "hob_allowance_q": 0.02, "hob_allowance_q2": 0.0}}
        loaded = config_manager.get_default_gear_pair_parameters(config)
        self.assertEqual(loaded.protuberance('driver'), (0.1, 8.0, 0.02))
        self.assertEqual(loaded.protuberance('driven'), (0.1, 8.0, 0.0))
        default = config_manager.get_default_gear_pair_parameters()
        self.assertEqual(default.protuberance('driver'), (0.0, 10.0, 0.0))


def run(tmp, **kwargs):
    out = io.StringIO()
    with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
        code = fgpg_main.run_headless_mode(tmp, name="run", **kwargs)
    return code, out.getvalue()


class TestHeadless(unittest.TestCase):
    def test_headless_run_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, overrides={'protuberance': 0.1, 'allowance': 0.02,
                                            'protuberance_angle': 12.0})
            self.assertEqual(code, 0, out)
            self.assertIn("q_Fs", out)
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["hob_protuberance_pr"], 0.1)
        self.assertEqual(inputs["hob_protuberance_angle"], 12.0)
        self.assertEqual(inputs["hob_allowance_q"], 0.02)
        self.assertEqual(inputs["hob_protuberance_pr2"], '')

    def test_bad_values_are_refused(self):
        for overrides in ({'protuberance': -0.1}, {'protuberance': 0.05, 'allowance': 0.1},
                          {'protuberance': 0.1, 'protuberance_angle': 30.0}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                code, _ = run(tmp, overrides=overrides)
                self.assertEqual(code, 1)

    def test_command_line_flags(self):
        argv = ['--headless', '--protuberance', '0.1', '--protuberance-angle', '12',
                '--allowance', '0.02', '--protuberance-2', '0.08', '--protuberance-angle-2', '9',
                '--allowance-2', '0.01']
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(argv)
        overrides = headless.call_args[0][7]
        expected = {'protuberance': 0.1, 'protuberance_angle': 12.0, 'allowance': 0.02,
                    'protuberance2': 0.08, 'protuberance_angle2': 9.0, 'allowance2': 0.01}
        for key, value in expected.items():
            self.assertEqual(overrides[key], value, key)
        params = fgpg_main._apply_overrides(make_params(), overrides)
        self.assertEqual(params.protuberance('driver'), (0.1, 12.0, 0.02))
        self.assertEqual(params.protuberance('driven'), (0.08, 9.0, 0.01))


if __name__ == "__main__":
    unittest.main()
