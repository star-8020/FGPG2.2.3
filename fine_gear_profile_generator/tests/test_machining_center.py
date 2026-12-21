"""Machining-centre mode, stage 1: the mating-optimised fillet within a ball end mill (issue #41)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, machining
from fine_gear_profile_generator.core.models import GearPairParameters
from fine_gear_profile_generator.utils import config_manager

BASE = replace(config_manager.get_default_gear_pair_parameters(), root_fillet_method='mating_optimized')


def fillet_of(result, gear='gear1'):
    profile = getattr(result, gear).profile
    return profile, profile.fillet_info


class TestEndMill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.free = gear_core.generate_gear_pair(BASE)

    def test_a_small_end_mill_changes_nothing(self):
        result = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.3))
        self.assertEqual(result.gear1.profile.elements, self.free.gear1.profile.elements)
        self.assertTrue(any("fits the end mill r_T = 0.3000 mm" in n
                            for n in result.gear1.profile.notes))
        self.assertFalse(any("end mill" in n for n in self.free.gear1.profile.notes))

    def test_too_wide_an_end_mill_keeps_the_free_fillet(self):
        # The free fillet is a full root radius limited by the mating tip; a larger
        # ball cannot cut it.
        result = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.7))
        self.assertEqual(result.gear1.profile.elements, self.free.gear1.profile.elements)
        self.assertTrue(any("cannot cut it" in n and "0.5841" in n
                            for n in result.gear1.profile.notes))
        self.assertIsNone(result.gear1.profile.tool_access)

    def test_end_mill_access(self):
        result = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.3))
        access = result.gear1.profile.tool_access
        self.assertEqual(access.neck_diameter, 0.6)  # twice the ball radius by default
        self.assertFalse(access.gouge)
        self.assertGreaterEqual(access.tilted_neck_max, access.radial_neck_max)
        self.assertAlmostEqual(access.radial_reach_diameter, result.basic.gear1.root_diameter,
                               places=6)
        self.assertTrue(any("end mill access" in n for n in result.gear1.profile.notes))
        # A neck wider than the space near the root reaches the upper flank only.
        wide = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.5,
                                                    mating_tool_neck=1.1))
        access = wide.gear1.profile.tool_access
        self.assertLess(access.radial_neck_max, 1.1)
        self.assertGreater(access.radial_reach_diameter, wide.basic.gear1.root_diameter + 1.0)
        self.assertTrue(any("up only with a radial axis" in n for n in wide.gear1.profile.notes))

    def test_access_of_a_slot(self):
        # A slot with parallel walls far from the gear centre (so radial is along
        # it) and a round bottom: a neck along the wall the ball touches may be as
        # wide as the ball and no wider.
        from fine_gear_profile_generator.core.models import Arc, Spline
        x0, w = 1000.0, 0.5
        elements = [Spline(vertices=[(x0 + 2.0, -w), (x0, -w)]),
                    Arc(center=(x0, 0.0), radius=w, start_angle=np.pi, end_angle=1.5 * np.pi),
                    Arc(center=(x0, 0.0), radius=w, start_angle=np.pi / 2, end_angle=np.pi),
                    Spline(vertices=[(x0, w), (x0 + 2.0, w)])]
        access = machining.tool_access(elements, 0.3, 0.5, x0 - w, x0 + 1.9)
        self.assertAlmostEqual(access.radial_neck_max, 0.6, delta=0.01)
        self.assertFalse(access.gouge)
        self.assertAlmostEqual(access.radial_reach_diameter, 2 * (x0 - w), places=6)
        too_big = machining.tool_access(elements, 0.6, 0.5, x0 - w, x0 + 1.9)
        self.assertTrue(too_big.gouge)

    def test_helical_pairs_get_a_note(self):
        result = gear_core.generate_gear_pair(replace(BASE, helix_angle_deg=15.0,
                                                      mating_tool_radius=0.3))
        self.assertTrue(any("external spur pairs only" in n for n in result.gear1.profile.notes))

    def test_refused_and_round_trip(self):
        with self.assertRaisesRegex(ValueError, "End mill radius"):
            replace(BASE, mating_tool_radius=-0.1)
        params = replace(BASE, mating_tool_radius=0.4)
        self.assertEqual(GearPairParameters.from_dict(params.to_calculation_dict()).mating_tool_radius, 0.4)

    def test_command_line_and_record(self):
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--tool-radius', '0.4'])
        self.assertEqual(headless.call_args[0][7]['tool_radius'], 0.4)
        with tempfile.TemporaryDirectory() as tmp:
            code = fgpg_main.run_headless_mode(tmp, 'mating_optimized', None, 'm',
                                               overrides={'tool_radius': 0.7})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'm.json'), encoding='utf-8') as handle:
                record = json.load(handle)
        self.assertEqual(record["inputs"]["mating_tool_radius"], 0.7)


class TestToolPath(unittest.TestCase):
    """Stage 3: passes of the end mill laid out for a scallop height."""

    def test_scallop_on_a_flat_wall(self):
        # On a flat wall the scallop of a step-over s is r - sqrt(r^2 - s^2/4).
        from fine_gear_profile_generator.core.models import Arc, Spline
        x0, w, r = 1000.0, 0.5, 0.3
        elements = [Spline(vertices=[(x0 + 2.0, -w), (x0, -w)]),
                    Arc(center=(x0, 0.0), radius=w, start_angle=np.pi, end_angle=1.5 * np.pi),
                    Arc(center=(x0, 0.0), radius=w, start_angle=np.pi / 2, end_angle=np.pi),
                    Spline(vertices=[(x0, w), (x0 + 2.0, w)])]
        h = 0.002
        path = machining.tool_path(elements, r, h, x0 + 1.9)
        self.assertLessEqual(path.scallops.max(), h * (1 + 1e-9))
        on_wall = path.contacts[:, 0] > x0 + 0.05
        steps = path.step_overs()[on_wall[1:] & on_wall[:-1]]
        flat = np.sqrt(r * r - (r - h) ** 2) * 2
        self.assertTrue(np.all(steps <= flat * (1 + 1e-6)))
        self.assertGreater(np.median(steps), 0.9 * flat)
        # One pass on the space axis serves both walls; the passes are symmetric.
        self.assertEqual(path.passes % 2, 1)
        np.testing.assert_allclose(path.contacts[::-1, 1], -path.contacts[:, 1], atol=1e-9)
        np.testing.assert_allclose(np.hypot(*(path.centres - path.contacts).T), r, rtol=1e-9)
        self.assertIsNone(machining.tool_path(elements, r, 0.0, x0 + 1.9))

    def test_tool_path_of_the_mating_fillet(self):
        coarse = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.5,
                                                      mating_tool_scallop=0.01))
        fine = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.5,
                                                    mating_tool_scallop=0.002))
        a, b = coarse.gear1.profile.tool_path, fine.gear1.profile.tool_path
        self.assertLess(a.passes, b.passes)
        self.assertLessEqual(b.scallops.max(), 0.002 * (1 + 1e-9))
        self.assertTrue(any("end mill path" in n for n in fine.gear1.profile.notes))
        # The passes reach from the root to near the tip.
        d = 2 * np.hypot(*b.contacts.T)
        self.assertAlmostEqual(d.min(), fine.basic.gear1.root_diameter, places=4)
        self.assertGreater(d.max(), 2 * fine.gear1.profile.tip_radius - 0.05)
        # The outline does not change.
        self.assertEqual(fine.gear1.profile.elements,
                         gear_core.generate_gear_pair(BASE).gear1.profile.elements)
        # No path without a scallop height, or with a ball too large for the fillet.
        self.assertIsNone(gear_core.generate_gear_pair(
            replace(BASE, mating_tool_radius=0.5)).gear1.profile.tool_path)
        self.assertIsNone(gear_core.generate_gear_pair(
            replace(BASE, mating_tool_radius=0.7, mating_tool_scallop=0.01)).gear1.profile.tool_path)
        with self.assertRaisesRegex(ValueError, "scallop"):
            replace(BASE, mating_tool_scallop=-0.01)

    def test_csv_files(self):
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--tool-scallop', '0.01'])
        self.assertEqual(headless.call_args[0][7]['tool_scallop'], 0.01)
        with tempfile.TemporaryDirectory() as tmp:
            code = fgpg_main.run_headless_mode(tmp, 'mating_optimized', None, 'm',
                                               overrides={'tool_radius': 0.5, 'tool_scallop': 0.01})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'm.json'), encoding='utf-8') as handle:
                record = json.load(handle)
            with open(os.path.join(tmp, 'm_gear1_toolpath.csv'), encoding='utf-8') as handle:
                rows = handle.read().splitlines()
        self.assertEqual(record["inputs"]["mating_tool_scallop"], 0.01)
        self.assertEqual(record["files"]["tool_path"], ['m_gear1_toolpath.csv', 'm_gear2_toolpath.csv'])
        self.assertTrue(rows[0].startswith('"# ball end mill r_T = 0.500000 mm'))
        self.assertEqual(rows[1].split(',')[0], 'pass')
        self.assertEqual(rows[2].split(',')[0], '1')


if __name__ == "__main__":
    unittest.main()
