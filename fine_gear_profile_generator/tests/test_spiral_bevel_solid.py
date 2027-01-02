"""Solids and STEP files of spiral bevel gears (cad.spiral_bevel_solid; issue #45).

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
from fine_gear_profile_generator.core import spiral_bevel as sb
from fine_gear_profile_generator.core.bevel import rot_z
from fine_gear_profile_generator.core.bevel_blank import SpiralBevelPair

PAIR = SpiralBevelPair(teeth1=12, teeth2=20, module=2.0, face_width=6.0, spiral_angle_deg=35.0)
BORE = 4.0


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class SpiralBevelSolidTests(unittest.TestCase):
    pair, number, bore = PAIR, 1, BORE
    one_shard = True  # the solid takes long to build: all tests of it in one CI job (conftest.py)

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
        # Lofted in parts where the tooth's faces change along the face (see section_groups):
        # each part inside the blank adds its own faces.
        pair = self.pair
        inner = pair.outer_cone_distance - pair.face_width
        parts = sum(1 for g in self.module.section_groups(self.gear)
                    if g[-1] > inner and g[0] < pair.outer_cone_distance)
        self.assertEqual(report.faces, 7 * self.gear.teeth * parts + 5)
        profile = self.module.blank_profile(self.gear, self.bore)
        self.assertAlmostEqual(report.bounds[5], profile[-1][1], delta=1e-6)

    def test_teeth_are_the_generated_surfaces(self):
        # Exact points (core.spiral_bevel) between and on the loft's sections lie on the
        # solid's surface within 0.1 um (0.01 um away from where the undercut ends); a step
        # of 0.2 um into the tooth is inside, out of it outside.  Spheres inside the blank:
        # the front cone (square to the pitch cone at R_i) cuts the root at sqrt(R_i^2 + h_f^2).
        step = 2e-4
        pair = self.pair
        inner = math.hypot(pair.outer_cone_distance - pair.face_width,
                           self.gear.dedendum_at(pair.outer_cone_distance - pair.face_width))
        outer = pair.outer_cone_distance
        worst = 0.0
        radii = np.linspace(inner + 0.05, outer - 0.05, 7)
        for radius in radii:
            section = self.gear.section(float(radius))
            for side in (section.lower, section.upper):
                for role, span, points, normals in (
                        ('flank', side.flank, section.flank_points, section.flank_normals),
                        ('root_fillet', side.fillet, section.fillet_points, None)):
                    params = np.linspace(*span, 7)[1:-1]
                    pts = radius * points(side, params)
                    worst = max(worst, max(self._distance(p) for p in pts))
                    # The in/out probes keep away from the front and back cones, where the
                    # classifier can misjudge a point next to an edge.
                    if normals is None or radius in (radii[0], radii[-1]):
                        continue
                    for p, n in zip(pts, normals(side, params), strict=True):
                        with self.subTest(R=radius, role=role):
                            self.assertEqual(self._state(p - step * n), 'in')
                            self.assertEqual(self._state(p + step * n), 'out')
        self.assertLess(worst, 1e-4)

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
    """Gear 2 of a 10/20 pair with a wide face: toward the toe its slot is narrower than
    the two edge rounds, so the root fillets meet above the root cone (for such a gear,
    15/41 with m = 4 and b = 25, the cut came out empty before the fillets were trimmed
    there).  A small pair: the 15/41 gear needs several GB for its boolean."""

    pair, number, bore = SpiralBevelPair(teeth1=10, teeth2=20, module=2.0, face_width=8.0,
                                         spiral_angle_deg=35.0), 2, 4.0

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
        for k in (0, 7, 13):
            self.assertLess(self._distance(rot_z(2 * math.pi * k / self.gear.teeth) @ crease), 1e-4)

    def test_lofted_in_two_parts(self):
        # Split where the bottom land runs out, each part evenly spaced.
        groups = self.module.section_groups(self.gear)
        self.assertEqual(len(groups), 2)
        self.assertEqual(groups[0][-1], groups[1][0])
        self.assertAlmostEqual(self.gear.section(groups[0][-1]).bottom_land, self.module.LAND_SPLIT, delta=1e-9)
        self.assertLess(groups[0][-1] - self._land_ends(), 0.01)
        for group in groups:
            np.testing.assert_allclose(np.diff(group), np.diff(group)[0], rtol=1e-9)

    def test_step_files(self):
        self.skipTest("STEP files are tested with the smaller pair.")


class LocalisedSolidTests(SpiralBevelSolidTests):
    """Gear 2 with lengthwise and profile crowning and bias (contact localisation)."""

    pair, number, bore = replace(PAIR, lengthwise_crowning2=0.015, profile_crowning2=0.01, bias2=-0.008), 2, BORE

    def test_localised(self):
        plain = sb.SpiralBevelGear(PAIR, 2)
        self.assertNotEqual([b.radius for b in plain.blades], [b.radius for b in self.gear.blades])

    def test_step_files(self):
        self.skipTest("STEP files are tested with the plain pair.")


class TaperedSolidTests(SpiralBevelSolidTests):
    """Gear 1 with tapered depth: face and root cones through the apex."""

    pair, number, bore = replace(PAIR, depth="tapered"), 1, BORE

    def test_tapered(self):
        # The blank follows the tapered cones: deeper teeth at the heel than at the toe.
        profile = self.module.blank_profile(self.gear, self.bore)
        uniform = self.module.blank_profile(sb.SpiralBevelGear(PAIR, 1), self.bore)
        self.assertNotEqual(profile, uniform)
        self.assertLess(self.gear.dedendum_at(PAIR.outer_cone_distance - PAIR.face_width), self.gear.dedendum)

    def test_step_files(self):
        self.skipTest("STEP files are tested with the plain pair.")


class TaperedGear2SolidTests(TaperedSolidTests):
    pair, number, bore = replace(PAIR, depth="tapered"), 2, BORE

    def test_tapered(self):
        self.assertTrue(self.gear.tapered)


class ParallelTipConeSolidTests(TaperedSolidTests):
    """Gear 1 with its tip cone parallel to the mate's root cone (Gleason)."""

    pair, number, bore = replace(PAIR, depth="tapered", tip_cone="parallel", dedendum_factor=1.4), 1, BORE

    def test_tapered(self):
        apex = sb.SpiralBevelGear(replace(self.pair, tip_cone="apex"), 1)
        toe, heel = self.pair.outer_cone_distance - self.pair.face_width, self.pair.outer_cone_distance
        self.assertLess(self.gear.addendum_at(toe), apex.addendum_at(toe) - 1e-3)
        self.assertGreater(self.gear.addendum_at(heel), apex.addendum_at(heel) + 1e-3)


class HobbedSolidTests(SpiralBevelSolidTests):
    """Gear 1 of a face-hobbed pair (continuous indexing, extended-epicycloid tooth lines)."""

    pair, number, bore = replace(PAIR, cutting="face_hobbing", blade_groups=5), 1, BORE

    def test_step_files(self):
        self.skipTest("STEP files are tested with the plain pair.")


class HobbedLocalisedSolidTests(SpiralBevelSolidTests):
    """Gear 2 of a face-hobbed pair with lengthwise and profile crowning and bias."""

    pair, number, bore = replace(PAIR, cutting="face_hobbing", blade_groups=3, lengthwise_crowning2=0.015,
                                 profile_crowning2=0.01, bias2=-0.008), 2, BORE

    def test_localised(self):
        plain = sb.SpiralBevelGear(replace(self.pair, lengthwise_crowning2=0.0, profile_crowning2=0.0, bias2=0.0), 2)
        for a, b in zip(plain.blades, self.gear.blades, strict=True):
            self.assertGreater(np.linalg.norm(a.centre - b.centre), 1e-3)

    def test_step_files(self):
        self.skipTest("STEP files are tested with the plain pair.")


if __name__ == '__main__':
    unittest.main()
