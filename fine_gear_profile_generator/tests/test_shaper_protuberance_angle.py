"""Shaper cutter protuberance as a secondary involute (ISO 21771-1, 11.1.3, B.3.2, Figure 53)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import (gear_core, gear_math, helical, internal_shaper_fillet,
                                             shaper_fillet, tooth_setup)
from fine_gear_profile_generator.core import geometry_generator as gg
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.utils import config_manager

BASE = replace(config_manager.get_default_gear_pair_parameters(), backlash_factor=0.0)


def shaper(teeth=50, delta=0.05, angle=10.0, beta=0.0, **extra):
    cutter = ShaperCutterParameters(teeth=teeth, protuberance_factor=delta,
                                    protuberance_angle_deg=angle)
    return replace(BASE, root_fillet_method='shaper_trochoid', shaper_cutter=cutter,
                   helix_angle_deg=beta, **extra)


def fillet_points(profile):
    return [v for e in profile.elements if hasattr(e, "vertices") for v in e.vertices]


class TestSecondaryInvolute(unittest.TestCase):
    def test_large_cutter_approaches_the_protuberance_hob(self):
        # A cutter with many teeth is a rack: the fillet tends to that of the
        # protuberance hob with the same pr, alpha_pr and tip radius.
        for beta in (0.0, 15.0):
            with self.subTest(beta=beta):
                hob = gear_core.generate_gear_pair(replace(
                    BASE, hob_protuberance=0.05, hob_protuberance_angle_deg=10.0,
                    helix_angle_deg=beta)).basic.gear1.root_form_diameter
                gaps = [abs(gear_core.generate_gear_pair(shaper(teeth=n, beta=beta))
                            .basic.gear1.root_form_diameter - hob) for n in (200, 2000)]
                self.assertLess(gaps[1], 0.004)
                self.assertLess(gaps[1], 0.2 * gaps[0])

    def test_undercut_is_the_protuberance(self):
        for angle in (10.0, 15.0):
            with self.subTest(angle=angle):
                params = shaper(angle=angle)
                result = gear_core.generate_gear_pair(params)
                tooth = gg.resolve_tooth(params, 'driver')
                rb = 0.5 * params.module * tooth.teeth * np.cos(tooth.base_angle)
                depth = helical.fillet_undercut(fillet_points(result.gear1.profile), rb,
                                                tooth.involute_start_angle)
                self.assertAlmostEqual(depth, 0.05, delta=0.002)
                self.assertIn("corrected", result.gear1.undercut_status)
                # The secondary involute is not used for the fillet's radius of curvature.
                self.assertIsNone(result.basic.gear1.fillet_curvature_min)

    def test_steeper_protuberance_flank_relieves_higher(self):
        low, high = (gear_core.generate_gear_pair(shaper(angle=a)).basic.gear1.root_form_diameter
                     for a in (10.0, 15.0))
        self.assertGreater(high, low + 0.05)

    def test_without_protuberance_or_angle_nothing_changes(self):
        plain = gear_core.generate_gear_pair(shaper(delta=0.0, angle=None))
        same = gear_core.generate_gear_pair(shaper(delta=0.0, angle=10.0))
        np.testing.assert_array_equal(fillet_points(plain.gear1.profile),
                                      fillet_points(same.gear1.profile))
        offset = gear_core.generate_gear_pair(shaper(angle=None))
        self.assertFalse(np.array_equal(fillet_points(offset.gear1.profile),
                                        fillet_points(gear_core.generate_gear_pair(
                                            shaper()).gear1.profile)))

    def test_refused_values(self):
        with self.assertRaisesRegex(ValueError, "below the pressure angle"):
            gear_core.generate_gear_pair(shaper(angle=25.0))
        with self.assertRaisesRegex(ValueError, "protuberance angle"):
            ShaperCutterParameters(protuberance_angle_deg=0.0)

    def test_ring(self):
        # Internal gear (ISO 21771-1, clause 11): the ring is relieved from the
        # root towards its tip; a steeper protuberance flank relieves further.
        ring = replace(BASE.driven, teeth=-60)
        for beta in (0.0, 15.0):
            with self.subTest(beta=beta):
                soi = {}
                for angle in (None, 10.0, 15.0):
                    params = replace(shaper(teeth=30, angle=angle, beta=beta), driven=ring)
                    result = gear_core.generate_gear_pair(params)
                    self.assertFalse(any("external gears only" in n or "not possible" in n
                                         for n in result.gear2.profile.notes))
                    tooth = gg.resolve_tooth(params, 'driven')
                    soi[angle] = tooth_setup._internal_shaper_fillet(
                        params, 'driven', tooth, None).soi_radius
                self.assertLess(soi[15.0], soi[10.0] - 0.05)
                self.assertNotAlmostEqual(soi[10.0], soi[None], places=3)

    def test_ring_is_what_the_cutter_cuts(self):
        # Sweep the cutter tooth (top land, tip round, secondary involute, main
        # involute) through the mesh: every fillet point is cut by it, and it cuts
        # nothing beyond the fillet and the ring involute.
        m, n_ring, n0, alpha = 1.0, 60, 24, np.deg2rad(20.0)
        rho, delta, alpha_pr = 0.3, 0.04, np.deg2rad(15.0)
        flank_base = np.pi / (2 * n_ring) - gear_math.involute(alpha)
        root = m * (n_ring / 2 + 1.25)
        result = internal_shaper_fillet.generate_internal_shaper_fillet(
            m, n_ring, alpha, flank_base, root, n0, rho, protuberance=delta, samples=150,
            protuberance_angle_rad=alpha_pr)
        inv = gear_math.involute
        rb, rb0, r0 = (0.5 * m * n_ring * np.cos(alpha), 0.5 * m * n0 * np.cos(alpha), 0.5 * m * n0)
        psi0 = np.pi / 2 / n0 + inv(alpha)
        eta = np.pi / n_ring - flank_base
        c = result.center_distance
        ra0 = result.cutter_outside_radius
        rs0 = ra0 - rho
        gamma = psi0 - inv(np.arccos(rb0 / rs0)) - (rho - delta) / rb0
        rbp = r0 * np.cos(alpha_pr)
        half_p = gamma + inv(np.arccos(rbp / rs0)) + rho / rbp
        centre = rs0 * np.array([np.cos(gamma), np.sin(gamma)])

        def flank(r, half, base):
            psi = half - inv(np.arccos(np.clip(base / r, -1, 1)))
            return np.column_stack([r * np.cos(psi), r * np.sin(psi)])

        r_k = brentq(lambda r: (half_p - inv(np.arccos(rbp / r))) - (psi0 - inv(np.arccos(rb0 / r))),
                     max(rbp, rb0) * (1 + 1e-12), ra0)
        foot = gamma - np.arccos(rbp / rs0)
        u = centre - rbp * np.array([np.cos(foot), np.sin(foot)])
        a = np.linspace(gamma, np.arctan2(u[1], u[0]), 80)
        arc = centre + rho * np.column_stack([np.cos(a), np.sin(a)])
        r_t = np.hypot(*arc[-1])
        land = ra0 * np.column_stack([np.cos(np.linspace(0, gamma, 30)),
                                      np.sin(np.linspace(0, gamma, 30))])
        tooth = np.vstack([land, arc, flank(np.linspace(r_t, r_k, 80), half_p, rbp),
                           flank(np.linspace(r_k, rb0 * 1.0001, 80), psi0, rb0)])
        kin = internal_shaper_fillet._Kinematics(c, n_ring / n0)
        thetas = np.linspace(-0.12, 0.12, 12001)
        cloud = np.vstack([shaper_fillet._generated_path(kin, q, thetas) for q in tooth])
        q = result.points @ gear_math.rotation_matrix(np.pi / n_ring)
        local = np.column_stack([q[:, 0], -q[:, 1]])
        self.assertLess(cKDTree(cloud).query(local)[0].max(), 1e-4)
        r_out, a_out = np.hypot(*local.T), np.arctan2(local[:, 1], local[:, 0])
        rc, ac = np.hypot(*cloud.T), np.arctan2(cloud[:, 1], cloud[:, 0])
        sel = (rc < root - 0.05) & (rc > result.soi_radius - 0.5)
        bound = np.where(rc[sel] >= result.soi_radius, np.interp(rc[sel], r_out[::-1], a_out[::-1]),
                         eta - inv(np.arccos(np.clip(rb / rc[sel], -1, 1))))
        self.assertLess(((ac[sel] - bound) * rc[sel]).max(), 1e-4)


class TestInputs(unittest.TestCase):
    def test_config_and_record(self):
        cutter = config_manager.build_shaper_cutter_parameters(
            {"n0": 40, "protuberance_factor": 0.05, "protuberance_angle": "12"})
        self.assertEqual(cutter.protuberance_angle_deg, 12.0)
        self.assertIsNone(config_manager.build_shaper_cutter_parameters(
            {"protuberance_angle": ""}).protuberance_angle_deg)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = fgpg_main.run_headless_mode(
                tmp, 'shaper_trochoid', 40, 'p', overrides={
                    'cutter_protuberance': 0.05, 'cutter_protuberance_angle': 12.0})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'p.json'), encoding='utf-8') as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["shaper_protuberance_angle"], 12.0)
        self.assertEqual(inputs["shaper_protuberance_factor"], 0.05)
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--cutter-protuberance-angle', '12'])
        self.assertEqual(headless.call_args[0][7]['cutter_protuberance_angle'], 12.0)


if __name__ == "__main__":
    unittest.main()
