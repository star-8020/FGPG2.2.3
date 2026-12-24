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
from fine_gear_profile_generator.core import gear_core, machining, machining3d
from fine_gear_profile_generator.core.models import GearPairParameters
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils import config_manager

BASE = replace(with_counts(config_manager.get_default_gear_pair_parameters()), root_fillet_method='mating_optimized')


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

    def test_helical_fillet_is_checked_as_a_surface(self):
        # The helical fillet surface is tighter than its transverse arc: a ball between
        # the two radii does not fit (issue #41 extension).
        result = gear_core.generate_gear_pair(replace(BASE, helix_angle_deg=15.0, mating_tool_radius=0.3))
        notes = result.gear1.profile.notes
        self.assertTrue(any("largest ball 0.56" in n and "fits the end mill r_T = 0.3000" in n for n in notes))
        self.assertTrue(any("end mill access (3+1 axes, radial entry)" in n for n in notes))
        too_big = gear_core.generate_gear_pair(replace(BASE, helix_angle_deg=15.0, mating_tool_radius=0.58))
        self.assertTrue(any("largest ball that cuts the fillet of the helical fillet surface" in n
                            for n in too_big.gear1.profile.notes))
        self.assertIsNone(too_big.gear1.profile.tool_access)

    def test_refused_and_round_trip(self):
        with self.assertRaisesRegex(ValueError, "End mill radius"):
            replace(BASE, mating_tool_radius=-0.1)
        params = replace(BASE, mating_tool_radius=0.4)
        self.assertEqual(GearPairParameters.from_dict(params.to_calculation_dict()).mating_tool_radius, 0.4)
        with self.assertRaisesRegex(ValueError, "Machine set-up"):
            replace(BASE, mating_tool_machine='6axis')
        with self.assertRaisesRegex(ValueError, "End mill entry"):
            replace(BASE, mating_tool_entry='sideways')
        with self.assertRaisesRegex(ValueError, "Tool holder"):
            replace(BASE, mating_tool_holder=-1.0)
        params = replace(BASE, mating_tool_machine='3+2', mating_tool_entry='axial', mating_tool_holder=6.0,
                         mating_tool_length=12.0)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual((again.mating_tool_machine, again.mating_tool_entry, again.mating_tool_holder,
                          again.mating_tool_length), ('3+2', 'axial', 6.0, 12.0))

    def test_command_line_and_record(self):
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--tool-radius', '0.4'])
        self.assertEqual(headless.call_args[0][7]['tool_radius'], 0.4)
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--tool-machine', '5axis', '--tool-entry', 'axial',
                                '--tool-holder', '6', '--tool-length', '12'])
        given = headless.call_args[0][7]
        self.assertEqual((given['tool_machine'], given['tool_entry'], given['tool_holder'],
                          given['tool_length']), ('5axis', 'axial', 6.0, 12.0))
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
        # The z values and the tool axis of each pass (a spur gear: z = 0, the axis in the section).
        self.assertEqual(rows[1].split(',')[-5:], ['centre_z_mm', 'normal_z', 'axis_x', 'axis_y', 'axis_z'])
        values = np.array([[float(v) for v in row.split(',')] for row in rows[2:]])
        np.testing.assert_allclose(values[:, 9], 0.0)
        np.testing.assert_allclose(np.linalg.norm(values[:, 11:14], axis=1), 1.0, atol=1e-5)
        self.assertIn("3+1 axes", rows[0])
        # An entry from the face writes its levels.
        with tempfile.TemporaryDirectory() as tmp:
            code = fgpg_main.run_headless_mode(tmp, 'mating_optimized', None, 'm',
                                               overrides={'tool_radius': 0.5, 'tool_scallop': 0.01,
                                                          'tool_neck': 0.8, 'tool_entry': 'axial',
                                                          'face_width': 4.0})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, 'm_gear1_toolpath.csv'), encoding='utf-8') as handle:
                rows = handle.read().splitlines()
        self.assertIn("entry from the face", rows[0])
        self.assertEqual(rows[1].split(',')[:3], ['level', 'point', 'face'])
        self.assertEqual(rows[2].split(',')[:3], ['1', '1', 'I'])


def screw_rate(params, gear_type='driver'):
    from fine_gear_profile_generator.core import geometry_generator, helical
    return geometry_generator._screw_rate(helical.transverse_parameters(params), gear_type)


class TestSurface(unittest.TestCase):
    """The tooth space as a surface (core/machining3d.py)."""

    @classmethod
    def setUpClass(cls):
        cls.params = replace(BASE, helix_angle_deg=15.0, face_width=10.0)
        result = gear_core.generate_gear_pair(cls.params)
        cls.profile = result.gear1.profile
        cls.omega = screw_rate(cls.params)
        cls.space = machining3d.Space.from_elements(cls.profile.elements, 18, cls.omega, False,
                                                    cls.profile.tip_radius, 0.5 / 40, copies=2)
        spur = gear_core.generate_gear_pair(BASE).gear1.profile
        cls.spur = machining3d.Space.from_elements(spur.elements, 18, 0.0, False, spur.tip_radius,
                                                   0.5 / 40, copies=2)

    def test_screw_rate_follows_the_hand(self):
        from fine_gear_profile_generator.core import model3d
        lead = 1 / self.omega
        r = 0.5 * 18 / np.cos(np.deg2rad(15.0))
        self.assertAlmostEqual(lead, r / np.tan(np.deg2rad(15.0)), places=9)
        # Gear 1 right hand: the section at z is turned by z / p_z2 (model3d.section_turn).
        self.assertAlmostEqual(float(model3d.section_turn(self.params, 'driver', -2.0)), 2.0 * self.omega,
                               places=12)
        self.assertAlmostEqual(screw_rate(self.params, 'driven'), -0.5 * self.omega, places=12)

    def test_surface_distance_against_a_dense_cloud(self):
        from scipy.spatial import cKDTree
        heights = np.linspace(-1.0, 1.0, 1601)
        cloud = np.vstack([np.column_stack([machining3d._rot(self.space.boundary, self.omega * h),
                                            np.full(len(self.space.boundary), h)]) for h in heights])
        centres, normals, valid, _ = self.space.balls(0.5)
        points = centres[valid][::25] + np.array([0.0, 0.0, 0.2])
        exact = cKDTree(cloud).query(points)[0]
        np.testing.assert_allclose(self.space.surface_distance(points), exact, atol=2e-3)
        # The ball centres are the ball radius off the surface, along a normal with an axial part.
        np.testing.assert_allclose(self.space.surface_distance(centres[valid]), 0.5, rtol=2e-3)
        self.assertGreater(np.abs(normals[:, 2]).max(), 0.1)

    def test_neck_widths_reduce_to_the_transverse_check_for_a_spur_gear(self):
        old = gear_core.generate_gear_pair(replace(BASE, mating_tool_radius=0.5)).gear1.profile.tool_access
        found = machining3d.access(self.spur, machining3d.ToolSetup(0.5, 1.0, '4axis'))
        self.assertAlmostEqual(found.reference_neck_max, old.radial_neck_max, places=6)
        self.assertAlmostEqual(found.best_neck_max, old.tilted_neck_max, places=6)

    def test_machine_set_ups_on_a_helical_gear(self):
        results = {m: machining3d.access(self.space, machining3d.ToolSetup(0.5, 1.0, m, face_width=10.0))
                   for m in ('3+1', '3+2', '4axis')}
        # With 3+1 axes the space turns under the fixed tool axis over the face width.
        self.assertGreater(results['3+1'].sweep, 0.1)
        self.assertEqual(results['4axis'].sweep, 0.0)
        self.assertLess(results['3+1'].reference_neck_max, results['4axis'].reference_neck_max)
        self.assertLess(results['3+1'].best_neck_max, results['4axis'].best_neck_max)
        # 3+2 offers the 3+1 axes and more.
        self.assertGreaterEqual(results['3+2'].best_neck_max, results['3+1'].best_neck_max - 1e-9)
        self.assertTrue(any("3+2 axes" in line and "in any direction" in line
                            for line in results['3+2'].lines()))

    def test_holder(self):
        found = machining3d.access(self.spur, machining3d.ToolSetup(0.5, 1.0, holder=4.0, length=1.0))
        self.assertGreater(found.holder_length, 1.0)
        self.assertIsNotNone(found.holder_reach_diameter)
        self.assertTrue(any("holder d_H = 4.0000 mm" in line and "with l_N = 1.0000 mm" in line
                            for line in found.lines()))
        enough = machining3d.access(self.spur, machining3d.ToolSetup(0.5, 1.0, holder=4.0,
                                                                     length=found.holder_length + 0.01))
        self.assertIsNone(enough.holder_reach_diameter)

    def test_entry_from_the_face(self):
        def depth(space, neck, machine='3+1'):
            return machining3d.access(space, machining3d.ToolSetup(0.5, neck, machine, 'axial',
                                                                   face_width=10.0)).axial_depth
        # A spur gear's space is the same all the way down: a neck no wider than the ball reaches.
        self.assertEqual(depth(self.spur, 0.8), np.inf)
        self.assertEqual(depth(self.spur, 1.0), np.inf)
        self.assertEqual(depth(self.spur, 1.2), 0.0)
        # A helical space turns away from a straight neck: it reaches a little way only,
        # further when the axis may lean along the helix.
        straight = depth(self.space, 0.8)
        self.assertGreater(straight, 0.0)
        self.assertLess(straight, 1.0)
        self.assertGreater(depth(self.space, 0.8, '5axis'), straight)

    def test_helical_tool_path(self):
        setup = machining3d.ToolSetup(0.5, 1.0, '4axis', face_width=10.0)
        path = machining3d.tool_path(self.space, setup, 0.005, machining3d.access(self.space, setup))
        self.assertLessEqual(path.scallops.max(), 0.005 * (1 + 1e-6))
        self.assertEqual(path.passes % 2, 1)
        # The -y passes are the +y passes turned half round the space axis.
        np.testing.assert_allclose(path.centres3[::-1], path.centres3 * np.array([1.0, -1.0, -1.0]),
                                   atol=1e-9)
        np.testing.assert_allclose(self.space.surface_distance(path.centres3), 0.5, rtol=2e-3)
        np.testing.assert_allclose(np.linalg.norm(path.axes, axis=1), 1.0, rtol=1e-12)
        self.assertEqual(len(path.rows()[0]), 14)
        self.assertTrue(any("follows the helix" in line for line in path.lines()))


class TestLevels(unittest.TestCase):
    """Passes of an entry from the face: levels (waterlines) of the ball centre."""

    @classmethod
    def setUpClass(cls):
        cls.spur_profile = gear_core.generate_gear_pair(BASE).gear1.profile
        cls.spur = machining3d.Space.from_elements(cls.spur_profile.elements, 18, 0.0, False,
                                                   cls.spur_profile.tip_radius, 0.007, 2)
        params = replace(BASE, helix_angle_deg=15.0, face_width=10.0)
        profile = gear_core.generate_gear_pair(params).gear1.profile
        cls.helical = machining3d.Space.from_elements(profile.elements, 18, screw_rate(params), False,
                                                      profile.tip_radius, 0.007, 2)

    def path(self, space, neck, machine='3+1', scallop=0.005):
        setup = machining3d.ToolSetup(0.5, neck, machine, 'axial', face_width=10.0)
        return machining3d.level_path(space, setup, scallop, machining3d.access(space, setup))

    def test_spur_levels_step_down_as_on_a_wall(self):
        # The spur space is straight along z: the scallop between levels s apart is
        # r - sqrt(r^2 - s^2 / 4).
        r, h = 0.5, 0.005
        path = self.path(self.spur, 0.8)
        self.assertAlmostEqual(path.step, 2 * np.sqrt(r * r - (r - h) ** 2), places=6)
        self.assertEqual(len(path.depths_ii), 0)
        self.assertAlmostEqual(path.depths_i[-1], 10.0, places=9)
        self.assertEqual(path.uncut, 0.0)
        rows = path.rows()
        self.assertEqual(len(rows), path.passes * len(path.centres))
        self.assertEqual(len(rows[0]), len(path.header))
        _, centres, _, axes = path.level(-4.0, False)
        np.testing.assert_allclose(centres[:, 2], -4.0)
        np.testing.assert_allclose(self.spur.surface_distance(centres), 0.5, rtol=1e-4)
        np.testing.assert_allclose(axes, np.tile([0.0, 0.0, 1.0], (len(axes), 1)), atol=1e-12)

    def test_helical_levels(self):
        straight = self.path(self.helical, 0.8)
        # A straight neck reaches a little way from each face only.
        self.assertGreater(len(straight.depths_ii), 0)
        self.assertGreater(straight.uncut, 8.0)
        self.assertTrue(any("middle" in line for line in straight.lines()))
        lean = self.path(self.helical, 0.8, '5axis')
        self.assertEqual(lean.uncut, 0.0)
        self.assertLessEqual(lean.scallop, 0.005 * (1 + 1e-6))
        # Every level is a run of ball centres the ball radius off the surface.
        for z in (-0.3, -6.1):
            _, centres, normals, axes = lean.level(z, False)
            np.testing.assert_allclose(centres[:, 2], z)
            np.testing.assert_allclose(self.helical.surface_distance(centres), 0.5, rtol=2e-4)
            self.assertTrue(np.all(axes[:, 2] > 0))  # from face I the spindle is above
        _, _, _, axes = lean.level(-9.0, True)
        self.assertTrue(np.all(axes[:, 2] < 0))  # from face II it is below


class TestRingGear(unittest.TestCase):
    """A ring gear and its pinion (internal pair) in the machining-centre mode."""

    def test_ring_from_the_bore(self):
        from fine_gear_profile_generator.tests.test_internal_mating_fillet import make_params
        result = gear_core.generate_gear_pair(replace(make_params(), mating_tool_radius=0.3,
                                                      mating_tool_holder=3.0, mating_tool_length=2.0,
                                                      mating_tool_scallop=0.005))
        ring, pinion = result.gear2.profile, result.gear1.profile
        self.assertTrue(any("fits the end mill r_T = 0.3000" in n for n in ring.notes))
        self.assertTrue(any("radial entry from the bore (angle head)" in n for n in ring.notes))
        self.assertTrue(any("inside the bore" in n for n in ring.notes))
        access = ring.tool_access
        self.assertTrue(access.internal)
        self.assertGreater(access.reference_neck_max, 0.6)
        self.assertAlmostEqual(access.root_diameter, result.basic.gear2.root_diameter, places=6)
        self.assertGreater(access.bore_room, 60.0)
        # The ring's passes: ball centres inside the ring's root, axes towards the gear axis.
        path = ring.tool_path
        self.assertLessEqual(path.scallops.max(), 0.005 * (1 + 1e-6))
        radial = path.centres3[:, :2] / np.hypot(*path.centres3[:, :2].T)[:, None]
        self.assertTrue(np.all(np.sum(path.axes[:, :2] * radial, axis=1) < 0))
        self.assertIsNotNone(pinion.tool_access)
        too_big = gear_core.generate_gear_pair(replace(make_params(), mating_tool_radius=0.51))
        self.assertTrue(any("cannot cut it" in n for n in too_big.gear2.profile.notes))


if __name__ == "__main__":
    unittest.main()
