"""Solids and STEP files of spiral bevel gears (cad.spiral_bevel_solid; issue #45).

Marked ``step``; skipped when OCP is not installed.
"""

import math
import os
import tempfile
import unittest

import numpy as np
import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import spiral_bevel as sb
from fine_gear_profile_generator.core.bevel import rot_z
from fine_gear_profile_generator.core.bevel_blank import SpiralBevelPair

PAIR = SpiralBevelPair(teeth1=12, teeth2=20, module=2.0, face_width=6.0, spiral_angle_deg=35.0)
BORE = 4.0


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class SpiralBevelSolidTests(unittest.TestCase):
    pair, number, bore = PAIR, 1, BORE

    @classmethod
    def setUpClass(cls):
        from fine_gear_profile_generator.cad import spiral_bevel_solid
        cls.module = spiral_bevel_solid
        cls.gear = sb.SpiralBevelGear(cls.pair, cls.number)
        cls.solid = spiral_bevel_solid.gear_solid(cls.pair, cls.number, cls.bore, cls.gear)

    def _distance(self, point):
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt
        vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, point))).Vertex()
        return BRepExtrema_DistShapeShape(vertex, self.solid).Value()

    def _state(self, point):
        from OCP.BRepClass3d import BRepClass3d_SolidClassifier
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_IN, TopAbs_ON, TopAbs_OUT
        state = BRepClass3d_SolidClassifier(self.solid, gp_Pnt(*map(float, point)), 1e-9).State()
        return {TopAbs_IN: 'in', TopAbs_ON: 'on', TopAbs_OUT: 'out'}.get(state, 'unknown')

    def test_valid_solid(self):
        from fine_gear_profile_generator.cad import validation
        report = validation.check_shape(self.solid)
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        # Per tooth: 2 bottom lands, 2 fillets, 2 flanks, 1 top land; front and back cones
        # and faces, bore.
        self.assertEqual(report.faces, 7 * self.gear.teeth + 5)
        profile = self.module.blank_profile(self.gear, self.bore)
        self.assertAlmostEqual(report.bounds[5], profile[-1][1], delta=1e-6)

    def test_teeth_are_the_generated_surfaces(self):
        # Exact points (core.spiral_bevel) between and on the loft's sections lie on the
        # solid's surface within 0.1 um (0.01 um away from where the undercut ends); a step
        # of 0.2 um into the tooth is inside, out of it outside.  Spheres inside the blank:
        # the front cone (square to the pitch cone at R_i) cuts the root at sqrt(R_i^2 + h_f^2).
        step = 2e-4
        pair = self.pair
        inner = math.hypot(pair.outer_cone_distance - pair.face_width, self.gear.dedendum)
        outer = pair.outer_cone_distance
        worst = 0.0
        radii = np.linspace(inner + 0.05, outer - 0.05, 7)
        for radius in radii:
            section = self.gear.section(float(radius))
            tolerance = self._tolerance(radius)
            for side in (section.lower, section.upper):
                for role, span, points, normals in (
                        ('flank', side.flank, section.flank_points, section.flank_normals),
                        ('root_fillet', side.fillet, section.fillet_points, None)):
                    params = np.linspace(*span, 7)[1:-1]
                    pts = radius * points(side, params)
                    worst = max(worst, max(self._distance(p) for p in pts) / tolerance)
                    # The in/out probes keep away from the front and back cones, where the
                    # classifier can misjudge a point next to an edge.
                    if normals is None or radius in (radii[0], radii[-1]):
                        continue
                    for p, n in zip(pts, normals(side, params), strict=True):
                        with self.subTest(R=radius, role=role):
                            self.assertEqual(self._state(p - step * n), 'in')
                            self.assertEqual(self._state(p + step * n), 'out')
        self.assertLess(worst, 1.0)

    def _tolerance(self, radius):
        return 1e-4

    def test_body_and_bore(self):
        g = self.gear
        z = 0.5 * (self.module.blank_profile(g)[0][1] + self.module.blank_profile(g)[-1][1])
        self.assertEqual(self._state([0.0, 0.0, z]), 'out')
        self.assertEqual(self._state([self.bore / 2 + 0.2, 0.0, z]), 'in')
        # Middle of each tooth at the mean point, and of each space.
        r_m = self.pair.mean_cone_distance
        mid = r_m * np.array([math.sin(g.delta), 0.0, math.cos(g.delta)])
        for k in range(g.teeth):
            turn = rot_z(2 * math.pi * k / g.teeth)
            self.assertEqual(self._state(turn @ mid), 'in')
            self.assertEqual(self._state(rot_z(math.pi / g.teeth) @ turn @ mid), 'out')

    def test_step_files(self):
        from fine_gear_profile_generator.cad import validation
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.module.write_steps(PAIR, tmp, 'spiral', bores=(BORE, 0.0))
            self.assertEqual([os.path.basename(p) for p in paths],
                             ['spiral.step', 'spiral_gear1.step', 'spiral_gear2.step'])
            for path in paths:
                self.assertEqual(validation.step_unit(path), 'mm')
            gear1 = validation.check_shape(validation.read_step(paths[1]))
            self.assertTrue(gear1.valid)
            mine = validation.check_shape(self.solid)
            self.assertAlmostEqual(gear1.volume, mine.volume, delta=1e-5 * mine.volume)
            gear2 = validation.check_shape(validation.read_step(paths[2]))
            self.assertTrue(gear2.valid)
            self.assertEqual(gear2.faces, 7 * 20 + 4)
            both = validation.check_shape(validation.read_step(paths[0]))
            self.assertEqual(both.solids, 2)
            self.assertLess(both.bounds[2], 0.0)
            self.assertGreater(both.bounds[5], 0.0)


class MeetingFilletsSolidTests(SpiralBevelSolidTests):
    """Gear 2 of a 15/41 pair: toward the toe its slot is narrower than the two edge
    rounds, so the root fillets meet above the root cone (the cut came out empty before
    the fillets were trimmed there)."""

    pair, number, bore = SpiralBevelPair(teeth1=15, teeth2=41, module=4.0, face_width=25.0,
                                         spiral_angle_deg=35.0), 2, 40.0

    def _tolerance(self, radius):
        # Where the bottom land runs out the faces of the tooth space change (the bottom
        # land ends and the fillets start to meet in a crease).  One loft through all
        # spheres cannot follow that corner exactly: within about two sections of it the
        # root fillets are off by up to 0.5 um.  Flanks and everything farther away keep 0.1 um.
        return 5e-4 if radius < self._land_ends() + 2 * self._step() else 1e-4

    def _step(self):
        radii = self.module.section_radii(self.gear)
        return radii[1] - radii[0]

    def _land_ends(self):
        from scipy.optimize import brentq
        pair = self.pair
        return brentq(lambda r: self.gear.section(r).bottom_land, pair.outer_cone_distance - pair.face_width,
                      pair.outer_cone_distance)

    def test_crease_on_the_surface(self):
        pair = self.pair
        toe = math.hypot(pair.outer_cone_distance - pair.face_width, self.gear.dedendum) + 0.05
        self.assertLess(toe, self._land_ends())
        section = self.gear.section(toe)
        self.assertTrue(section.fillets_meet)
        crease = toe * section.fillet_points(section.lower, section.lower.fillet[0])[0]
        for k in (0, 7, 20):
            self.assertLess(self._distance(rot_z(2 * math.pi * k / self.gear.teeth) @ crease), 5e-4)

    def test_step_files(self):
        self.skipTest("STEP files are tested with the smaller pair.")


if __name__ == '__main__':
    unittest.main()
