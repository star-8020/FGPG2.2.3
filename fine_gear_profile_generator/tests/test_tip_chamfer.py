"""Tip corner chamfer (ISO 21771-1, 8.2.2)."""

from __future__ import annotations

import io
import json
import os
import re
import tempfile
import unittest
from dataclasses import replace
from itertools import pairwise
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core.models import (Arc, GearPairParameters, GearSpec,
                                                     SegmentationSettings, Spline)
from fine_gear_profile_generator.utils import config_manager


def make_params(z1=20, x1=0.0, z2=40, x2=0.0, e=0.0, backlash=0.0, beta=0.0, **extra):
    return GearPairParameters(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.38, tooth_edge_radius=e,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=15, edge=30, root_round=15),
        helix_angle_deg=beta, **extra)


def inv(a):
    return np.tan(a) - a


def chamfer_note(notes):
    for note in notes:
        match = re.search(r"h_K = ([\d.]+) mm, tip form diameter d_Fa = ([\d.]+) mm, tip "
                          r"thickness s_aK = ([\d.]+) mm .*d_bK = ([\d.]+) mm, tool form height "
                          r"h_FfP0 = (-?[\d.]+) mm", note)
        if match:
            return [float(v) for v in match.groups()]
    return None


def chamfer_spline(profile, rb, start):
    """The flank-1 spline that leaves the main involute (the chamfer)."""
    for element in profile.elements:
        if not isinstance(element, Spline):
            continue
        pts = np.asarray(element.vertices)
        if pts[0, 1] <= 0 or len(pts) < 3:
            continue
        r = np.hypot(pts[:, 0], pts[:, 1])
        main = start + inv(np.arccos(np.clip(rb / r, -1, 1)))
        if abs(np.arctan2(pts[0, 1], pts[0, 0]) - main[0]) < 1e-9 and \
                abs(np.arctan2(pts[-1, 1], pts[-1, 0]) - main[-1]) > 1e-6 and r[-1] > r[0]:
            return pts
    return None


class TestGeometry(unittest.TestCase):
    def test_chamfer_is_an_involute_of_the_chamfering_base_circle(self):
        for beta, x in ((0.0, 0.0), (0.0, 0.4), (15.0, 0.2)):
            with self.subTest(beta=beta, x=x):
                params = make_params(x1=x, beta=beta, tip_chamfer_height=0.15,
                                     tip_chamfer_angle_deg=32.0)
                profile = gear_core.generate_gear_pair(params).gear1.profile
                h_k, d_fa, _, d_bk, _ = chamfer_note(profile.notes)
                section = gg.helical.transverse_parameters(params)
                tooth = gg.resolve_tooth(section, 'driver')
                r = 0.5 * section.module * tooth.teeth
                alpha_t = np.deg2rad(section.pressure_angle_deg)
                alpha_kt = np.arctan(np.tan(np.deg2rad(32.0)) / np.cos(np.deg2rad(beta)))
                self.assertAlmostEqual(d_bk, 2 * r * np.cos(alpha_kt), places=4)
                r_a = section.module * (tooth.teeth / 2 + tooth.shift + tooth.addendum)
                self.assertAlmostEqual(d_fa, 2 * r_a - 2 * 0.15, places=4)
                rb = r * np.cos(alpha_t)
                pts = chamfer_spline(profile, rb, tooth.involute_start_angle)
                self.assertIsNotNone(pts)
                radius = np.hypot(pts[:, 0], pts[:, 1])
                self.assertAlmostEqual(radius[0], tooth.chamfer.form_radius, places=9)
                self.assertAlmostEqual(tooth.chamfer.form_radius, r_a - 0.15, places=12)
                self.assertAlmostEqual(radius[-1], r_a, places=9)
                rbk = tooth.chamfer.base_radius
                offset = np.arctan2(pts[:, 1], pts[:, 0]) - inv(np.arccos(rbk / radius))
                self.assertLess(np.ptp(offset), 1e-12)
                self.assertAlmostEqual(profile.involute_radii[1], tooth.chamfer.form_radius,
                                       places=9)

    def test_tip_thickness(self):
        # s_aK from the tooth thickness on the tip circle and the two involutes
        # (ISO 21771-1, 9.10).  Formula 242 as printed in the 2024 edition does not
        # give the thickness of the drawn tip; this is the derivation written out.
        for x in (0.0, 0.3):
            with self.subTest(x=x):
                params = make_params(x1=x, tip_chamfer_height=0.2, tip_chamfer_angle_deg=35.0)
                s_ak = chamfer_note(gear_core.generate_gear_pair(params).gear1.profile.notes)[2]
                m, z, alpha = 2.0, 20, np.deg2rad(20.0)
                d, d_a = m * z, m * (z + 2 * x + 2)
                d_b, d_bk, d_fa = d * np.cos(alpha), d * np.cos(np.deg2rad(35.0)), d_a - 0.4
                s = m * (np.pi / 2 + 2 * x * np.tan(alpha))
                s_at = d_a * (s / d + inv(alpha) - inv(np.arccos(d_b / d_a)))
                expected = d_a * (s_at / d_a + inv(np.arccos(d_b / d_a))
                                  - inv(np.arccos(d_b / d_fa)) - inv(np.arccos(d_bk / d_a))
                                  + inv(np.arccos(d_bk / d_fa)))
                self.assertAlmostEqual(s_ak, expected, places=4)

    def test_tool_form_height(self):
        # Without profile shift, a chamfer starting on the reference circle is
        # generated by the tool at its datum line (h_FfP0 = 0, Formula 241).
        params = make_params(tip_chamfer_height=2.0, tip_chamfer_angle_deg=22.0)
        self.assertAlmostEqual(gg.resolve_tooth(params, 'driver').chamfer.tool_form_height, 0.0,
                               places=9)
        # With x = 0.25 the chamfer again starts on the reference circle, which the
        # tool generates at its pitch line, 0.5 mm below the datum line.
        shifted = make_params(x1=0.25, tip_chamfer_height=2.5, tip_chamfer_angle_deg=22.0)
        self.assertAlmostEqual(gg.resolve_tooth(shifted, 'driver').chamfer.tool_form_height,
                               -0.5, places=9)

    def test_tip_round_touches_chamfer_and_tip_circle(self):
        params = make_params(e=0.1, tip_chamfer_height=0.2, tip_chamfer_angle_deg=30.0)
        profile = gear_core.generate_gear_pair(params).gear1.profile
        tooth = gg.resolve_tooth(params, 'driver')
        r_a = 2.0 * (10 + 1)
        arcs = [el for el in profile.elements if isinstance(el, Arc)
                and abs(el.radius - 0.2) < 1e-12 and el.center[1] > 0]
        self.assertEqual(len(arcs), 1)
        centre = np.asarray(arcs[0].center)
        self.assertAlmostEqual(np.hypot(*centre), r_a - 0.2, places=9)
        radii = np.linspace(tooth.chamfer.form_radius, r_a, 20001)
        angles = tooth.chamfer.angle(radii)
        dist = np.hypot(radii * np.cos(angles) - centre[0], radii * np.sin(angles) - centre[1])
        self.assertAlmostEqual(dist.min(), 0.2, places=6)

    def test_outline_is_closed(self):
        for e in (0.0, 0.1):
            with self.subTest(e=e):
                params = make_params(e=e, tip_chamfer_height=0.2)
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
    def test_no_chamfer_changes_nothing(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params)
        same = gear_core.generate_gear_pair(replace(params, tip_chamfer_angle_deg=40.0))
        self.assertEqual(len(plain.gear1.profile.elements), len(same.gear1.profile.elements))
        self.assertEqual(plain.analysis.contact_ratio_drawn, same.analysis.contact_ratio_drawn)
        self.assertIsNone(chamfer_note(plain.gear1.profile.notes))

    def test_contact_ratio_uses_the_tip_form_circle(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params).analysis
        chamfered = gear_core.generate_gear_pair(replace(params, tip_chamfer_height=0.2)).analysis
        self.assertEqual(plain.contact_ratio, chamfered.contact_ratio)
        self.assertLess(chamfered.contact_ratio_drawn, plain.contact_ratio_drawn - 0.05)

    def test_gear_2_values_and_internal(self):
        params = make_params(tip_chamfer_height=0.2, driven_tip_chamfer_height=0.0)
        result = gear_core.generate_gear_pair(params)
        self.assertIsNotNone(chamfer_note(result.gear1.profile.notes))
        self.assertIsNone(chamfer_note(result.gear2.profile.notes))
        # A ring takes its own height only, not that of gear 1.
        ring = gear_core.generate_gear_pair(make_params(z2=-60, tip_chamfer_height=0.2))
        self.assertIsNone(chamfer_note(ring.gear2.profile.notes))
        self.assertTrue(any("not used for the internal gear" in n for n in ring.gear2.profile.notes))
        ring = gear_core.generate_gear_pair(make_params(z2=-60, driven_tip_chamfer_height=0.2))
        self.assertIsNone(chamfer_note(ring.gear1.profile.notes))
        self.assertIsNotNone(chamfer_note(ring.gear2.profile.notes))

    def test_shaper_fillet(self):
        params = make_params(tip_chamfer_height=0.2, root_fillet_method='shaper_trochoid')
        result = gear_core.generate_gear_pair(params)
        self.assertIsNotNone(chamfer_note(result.gear1.profile.notes))

    def test_refused(self):
        cases = (
            (dict(tip_chamfer_height=1.9, tip_chamfer_angle_deg=60.0), "pointed"),
            (dict(e=0.3, tip_chamfer_height=0.02), "larger than the tip chamfer"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    gear_core.generate_gear_pair(make_params(**extra))


class TestInputs(unittest.TestCase):
    def test_validation(self):
        for extra, message in (({'tip_chamfer_height': -0.1}, "must not be negative"),
                               ({'tip_chamfer_height': 0.1, 'tip_chamfer_angle_deg': 20.0},
                                "above the pressure angle"),
                               ({'tip_chamfer_height': 0.1, 'tip_chamfer_angle_deg': 90.0},
                                "below 90"),
                               ({'driven_tip_chamfer_height': -1.0}, "gear 2")):
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    make_params(**extra)

    def test_dictionary_and_config(self):
        params = make_params(tip_chamfer_height=0.15, tip_chamfer_angle_deg=35.0,
                             driven_tip_chamfer_angle_deg=40.0)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.tip_chamfer('driver'), (0.15, 35.0))
        self.assertEqual(again.tip_chamfer('driven'), (0.15, 40.0))
        loaded = config_manager.get_default_gear_pair_parameters(
            {"defaults": {"tip_chamfer_hk": 0.1, "tip_chamfer_angle": 33.0,
                          "tip_chamfer_hk2": 0.0}})
        self.assertEqual(loaded.tip_chamfer('driver'), (0.1, 33.0))
        self.assertEqual(loaded.tip_chamfer('driven'), (0.0, 33.0))
        default = config_manager.get_default_gear_pair_parameters()
        self.assertEqual(default.tip_chamfer('driver'), (0.0, 30.0))


def run(tmp, **kwargs):
    out = io.StringIO()
    with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
        code = fgpg_main.run_headless_mode(tmp, name="run", **kwargs)
    return code, out.getvalue()


class TestHeadless(unittest.TestCase):
    def test_headless_run_and_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, overrides={'chamfer': 0.1, 'chamfer_angle': 35.0})
            self.assertEqual(code, 0, out)
            self.assertIn("tip chamfer h_K", out)
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["tip_chamfer_hk"], 0.1)
        self.assertEqual(inputs["tip_chamfer_angle"], 35.0)
        self.assertEqual(inputs["tip_chamfer_hk2"], '')

    def test_bad_values_are_refused(self):
        for overrides in ({'chamfer': -0.1}, {'chamfer': 0.1, 'chamfer_angle': 10.0},
                          {'chamfer': 0.9, 'chamfer_angle': 70.0}):
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as tmp:
                code, _ = run(tmp, overrides=overrides)
                self.assertEqual(code, 1)

    def test_command_line_flags(self):
        argv = ['--headless', '--tip-chamfer', '0.1', '--tip-chamfer-angle', '35',
                '--tip-chamfer-2', '0.05', '--tip-chamfer-angle-2', '40']
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(argv)
        overrides = headless.call_args[0][7]
        expected = {'chamfer': 0.1, 'chamfer_angle': 35.0, 'chamfer2': 0.05,
                    'chamfer_angle2': 40.0}
        for key, value in expected.items():
            self.assertEqual(overrides[key], value, key)
        params = fgpg_main._apply_overrides(make_params(), overrides)
        self.assertEqual(params.tip_chamfer('driver'), (0.1, 35.0))
        self.assertEqual(params.tip_chamfer('driven'), (0.05, 40.0))


if __name__ == "__main__":
    unittest.main()
