"""Solids and STEP files of straight bevel gears (cad.bevel_solid; issue #45).

Marked ``step``; skipped when OCP is not installed.
"""

import math
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import bevel
from fine_gear_profile_generator.core.bevel_blank import BevelGearPair, blank

PAIR = BevelGearPair(teeth1=12, teeth2=18, module=2.0, face_width=8.0)
BORE = 6.0


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class BevelSolidTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from fine_gear_profile_generator.cad import bevel_solid
        cls.bevel_solid = bevel_solid
        cls.section = bevel.tooth_section(PAIR, 1)
        cls.solid = bevel_solid.gear_solid(PAIR, 1, BORE, cls.section)

    def _state(self, point, tolerance=1e-6):
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT
        classifier = BRepClass3d_SolidClassifier(self.solid, gp_Pnt(*map(float, point)), tolerance)
        return {TopAbs_IN: 'in', TopAbs_ON: 'on', TopAbs_OUT: 'out'}.get(classifier.State(), 'unknown')

    def _distance(self, point):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        return BRepExtrema_DistShapeShape(vertex, self.solid).Value()

    def test_valid_solid(self):
        from fine_gear_profile_generator.cad import validation
        report = validation.check_shape(self.solid)
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        # Per tooth: 2 bottom lands, 2 fillets, 2 flanks, 1 top land; front and back
        # cones and faces, bore.
        self.assertEqual(report.faces, 7 * 12 + 5)
        b = self.section.blank
        # The widest point is the tip at the heel: d_ae.
        self.assertAlmostEqual(report.bounds[3], b.outer_tip_diameter / 2, delta=1e-6)
        # Nearest the apex: the tips at the toe (front cone square to the pitch cone).
        tip_toe = b.inner_cone_distance / math.cos(b.addendum_angle) * math.cos(b.face_angle)
        self.assertAlmostEqual(report.bounds[2], tip_toe, delta=1e-6)
        # Farthest: the back face, square to the axis.
        profile = self.bevel_solid.blank_profile(b, BORE)
        self.assertAlmostEqual(report.bounds[5], profile[-1][1], delta=1e-6)

    def test_teeth_are_the_generated_surfaces(self):
        # Points of the exact tooth (core.bevel) lie on the solid's surface (within
        # 0.01 nm); a step of 0.02 um into the tooth is inside, out of it outside.
        b = self.section.blank
        step = 2e-5
        outline = self.section.outline(land_count=5, fillet_count=9, flank_count=9)
        for cone_distance in (b.inner_cone_distance + 0.5, b.mean_cone_distance, b.outer_cone_distance - 0.5):
            for role, side, points in outline:
                for i in range(1, len(points) - 1):
                    p = points[i]
                    # Outward normal of the cone surface: square to the point and to the
                    # outline (which runs with the tooth on its left, seen from outside).
                    tangent = points[i + 1] - points[i - 1]
                    normal = np.cross(tangent, p)
                    normal /= np.linalg.norm(normal)
                    point = cone_distance * p
                    with self.subTest(R=cone_distance, role=role, side=side, i=i):
                        self.assertLess(self._distance(point), 1e-8)
                        self.assertEqual(self._state(point - step * normal, 1e-9), 'in')
                        self.assertEqual(self._state(point + step * normal, 1e-9), 'out')

    def test_other_teeth_and_bore(self):
        b = self.section.blank
        mid = b.mean_cone_distance * np.array([math.sin(b.pitch_angle), 0.0, math.cos(b.pitch_angle)])
        for k in range(12):
            turn = bevel.rot_z(2 * math.pi * k / 12)
            self.assertEqual(self._state(turn @ mid), 'in')
            self.assertEqual(self._state(bevel.rot_z(math.pi / 12) @ turn @ mid), 'out')
        z = 0.5 * (b.inner_cone_distance + b.outer_cone_distance) * math.cos(b.pitch_angle)
        self.assertEqual(self._state([0.0, 0.0, z]), 'out')
        self.assertEqual(self._state([BORE / 2, 0.0, z]), 'on')

    def test_bore_too_large(self):
        with self.assertRaises(ValueError):
            self.bevel_solid.gear_solid(PAIR, 1, bore=30.0, section=self.section)

    def test_tip_cone_parallel_to_the_mates_root_cone(self):
        """The tips lie on the cone parallel to the mate's root cone from toe to heel, the flanks
        and the root are those of the tooth with its tip cone through the apex."""
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN, TopAbs_OUT

        from fine_gear_profile_generator.cad import validation
        pair = replace(PAIR, dedendum_factor=1.4, tip_cone='parallel')
        for number in (1, 2):
            b = blank(pair, number)
            solid = self.bevel_solid.gear_solid(pair, number, BORE)
            report = validation.check_shape(solid)
            self.assertTrue(report.valid)
            self.assertEqual((report.solids, report.faces), (1, 7 * b.teeth + 5))
            self.assertAlmostEqual(report.bounds[3], b.outer_tip_diameter / 2, delta=1e-6)

            def state(point, solid=solid):
                return BRepClass3d_SolidClassifier(solid, gp_Pnt(*map(float, point)), 1e-7).State()

            for cone_distance in (b.inner_cone_distance + 0.01, b.mean_cone_distance, b.outer_cone_distance - 0.01):
                with self.subTest(gear=number, R=cone_distance):
                    drawn = bevel.tooth_section(pair, number, b.tip_polar_at(cone_distance))
                    d, offset = b.pitch_angle, b.tip_offset(cone_distance)
                    # The clearance to the mate's root cone (a line through the apex), square to it.
                    root = cone_distance * math.tan(b.tip_tilt)
                    self.assertAlmostEqual((root - offset) * math.cos(b.tip_tilt), b.tip_clearance, places=12)
                    for sign, expected in ((-1, TopAbs_IN), (1, TopAbs_OUT)):
                        t = offset + sign * 2e-5
                        r = cone_distance * math.sin(d) + t * math.cos(d)
                        z = cone_distance * math.cos(d) - t * math.sin(d)
                        for phi in (0.0, 0.9 * drawn.tip_half_angle):
                            self.assertEqual(state((r * math.cos(phi), r * math.sin(phi), z)), expected)

    def test_step_files(self):
        from fine_gear_profile_generator.cad import validation
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.bevel_solid.write_steps(PAIR, tmp, 'bevel', bores=(BORE, 0.0))
            self.assertEqual([os.path.basename(p) for p in paths],
                             ['bevel.step', 'bevel_gear1.step', 'bevel_gear2.step'])
            for path in paths:
                self.assertEqual(validation.step_unit(path), 'mm')
            gear1 = validation.check_shape(validation.read_step(paths[1]))
            self.assertTrue(gear1.valid)
            mine = validation.check_shape(self.solid)
            self.assertAlmostEqual(gear1.volume, mine.volume, delta=1e-6 * mine.volume)
            both = validation.check_shape(validation.read_step(paths[0]))
            self.assertEqual(both.solids, 2)
            # In mesh both gears touch the pitch plane z = 0 from either side.
            self.assertLess(both.bounds[2], 0.0)
            self.assertGreater(both.bounds[5], 0.0)


if __name__ == '__main__':
    unittest.main()
