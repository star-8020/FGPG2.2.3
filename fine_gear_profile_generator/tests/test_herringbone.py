"""Herringbone (double helical) gears: two helices of opposite hand (core.model3d, cad.solid).

The core tests run everywhere; the solid tests are marked ``step`` and skipped
when OCP is not installed.
"""

import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import pytest
from matplotlib.path import Path
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import gear_core, model3d
from fine_gear_profile_generator.core.models import GearPairParameters
from fine_gear_profile_generator.tests.helpers import LazyResults, LazySolids, for_cases, split_cases, with_counts
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = get_default_gear_pair_parameters()
HELICAL = replace(BASE, helix_angle_deg=30.0, face_width=20.0)
# Halves that meet in the middle, rounded over 2 mm either side of the middle plane.
ROUND = replace(HELICAL, herringbone=True, herringbone_round=2.0)
SHARP = replace(HELICAL, herringbone=True)
# A 4 mm gap for the hob's run-out; gear 1 has a bore.
GAP = replace(HELICAL, face_width=24.0, herringbone=True, herringbone_gap=4.0, driver_bore_diameter=8.0)
# Gear 2 narrower, left hand: the middle planes coincide with the axial offset (b1 - b2) / 2.
UNEQUAL = replace(ROUND, face_width=24.0, driven_face_width=20.0, axial_offset=2.0, helix_hand='left',
                  herringbone_round=3.0)
RING = replace(ROUND, driven=replace(BASE.driven, teeth=-60), rim_diameter=72.0)
# Backlash at the middle: 5 um off both flanks of both gears, over 3 mm either side.
# Triangular end reliefs (8.5.2) on gear 1, given for the face I helix.
TRIANGULAR = replace(ROUND, flank_lines={"gear1": {"both": {"C_Ta": 0.01, "xi_Ta": 30.0, "C_Tf": 0.008,
                                                            "xi_Tf": 15.0}}})
RELIEF = replace(ROUND, herringbone_relief=0.005, herringbone_relief_length=3.0)
# Crowning of each helix (over b_B, mirrored), with a helix slope on gear 1's right flank.
CROWNED = replace(ROUND, flank_lines={"gear1": {"left": {"C_beta": 0.01},
                                                "right": {"C_beta": 0.008, "C_H_beta": 0.004}},
                                      "gear2": {"both": {"C_beta": 0.01}}})


def _teeth(params, gear_type):
    return abs((params.driven if gear_type == 'driven' else params.driver).teeth)


@split_cases
class HerringboneTurnTests(unittest.TestCase):

    def test_symmetric_about_the_middle_plane(self):
        for params in (ROUND, SHARP, GAP, UNEQUAL):
            for gear_type in ('driver', 'driven'):
                width = params.gear_face_width(gear_type)
                y = np.linspace(0.0, width, 401)
                with self.subTest(params.herringbone_gap, gear=gear_type):
                    np.testing.assert_allclose(model3d.section_turn(params, gear_type, y),
                                               model3d.section_turn(params, gear_type, width - y),
                                               rtol=0, atol=1e-14)

    def test_face_I_half_is_the_plain_helix(self):
        for params in (ROUND, SHARP, GAP):
            width = params.gear_face_width('driver')
            straight = 0.5 * width - params.herringbone_round
            y = np.linspace(0.0, straight, 50)
            np.testing.assert_allclose(model3d.section_turn(params, 'driver', y),
                                       model3d.helix_turn(params, 'driver', y), rtol=0, atol=1e-15)
            # The face II half turns the other way (the opposite hand).
            y2 = np.linspace(width - straight, width, 50)
            np.testing.assert_allclose(np.diff(model3d.section_turn(params, 'driver', y2)),
                                       -np.diff(model3d.helix_turn(params, 'driver', y2)), rtol=0, atol=1e-14)

    def test_rounding_is_smooth_to_the_second_derivative(self):
        # e(y) meets the straight helix at d = L with the same value, slope and second
        # derivative (0), and has slope 0 at the middle plane.
        width, rounding = 20.0, 2.0
        middle = 0.5 * width

        def e(y):
            return float(model3d.herringbone_depth(ROUND, 'driver', y))

        h = 1e-4
        for join in (middle - rounding, middle + rounding):
            left = [e(join - k * h) for k in (2, 1, 0)]
            right = [e(join + k * h) for k in (0, 1, 2)]
            with self.subTest(join=join):
                self.assertAlmostEqual(left[2], right[0], places=14)
                self.assertAlmostEqual((left[2] - left[1]) / h, (right[1] - right[0]) / h, places=6)
                self.assertAlmostEqual((left[2] - 2 * left[1] + left[0]) / h ** 2, 0.0, places=3)
                self.assertAlmostEqual((right[2] - 2 * right[1] + right[0]) / h ** 2, 0.0, places=3)
        self.assertAlmostEqual((e(middle + h) - e(middle - h)) / (2 * h), 0.0, places=9)
        # Second derivative at the middle: -3 / (2L); the apex gives up 3L/8.
        self.assertAlmostEqual((e(middle + h) - 2 * e(middle) + e(middle - h)) / h ** 2,
                               -3 / (2 * rounding), places=4)
        self.assertAlmostEqual(e(middle), middle - 3 * rounding / 8, places=14)
        # Monotonic: the turn never reverses inside a half.
        y = np.linspace(0.0, middle, 2001)
        self.assertTrue(np.all(np.diff(model3d.herringbone_depth(ROUND, 'driver', y)) > 0))

    def test_mates_travel_the_same_along_the_pitch_circles(self):
        # The sections of the pair are in mesh at every depth: gear 2 placed (its face I
        # half carried on to z = 0 as the solid's placement does) turns by -z1/z2 times
        # gear 1's turn at the same z (z1/z2 with the sign of an internal pair).
        for params in (ROUND, SHARP, GAP, UNEQUAL, RING):
            z1, z2 = params.driver.teeth, params.driven.teeth
            front2 = model3d.face_range(params, 'driven')[0]
            width = params.gear_face_width('driver')
            z = -np.linspace(0.0, width, 301)
            inside = (z <= front2) & (z >= front2 - params.gear_face_width('driven'))
            t1 = model3d.section_turn(params, 'driver', -z)
            t2 = (model3d.section_turn(params, 'driven', front2 - z)
                  - model3d.helix_turn(params, 'driven', front2))
            with self.subTest(params.herringbone_gap, z2=z2, offset=params.axial_offset):
                np.testing.assert_allclose(t2[inside], -t1[inside] * z1 / z2, rtol=0, atol=1e-13)

    @for_cases("round", "unequal", "relief", "crowned")
    def test_no_interference_through_a_mesh_cycle(self, case):
        # At depths across the rounded zone and its joins, the two sections in mesh
        # (turned as the solids are) do not overlap anywhere through one pitch of rotation,
        # and keep the gap of the pair at face I turned on to the same mesh position.
        params = {"round": ROUND, "unequal": UNEQUAL, "relief": RELIEF, "crowned": CROWNED}[case]
        self._mesh_cycle(with_counts(params))  # follows the drawn points by chords

    def _mesh_cycle(self, params):
        result = gear_core.generate_gear_pair(params)
        a = result.analysis.center_distance
        geometries = {'driver': result.gear1, 'driven': result.gear2}
        z_counts = {g: geometries[g].teeth for g in geometries}
        centre2, turn2 = model3d.placement(params, 'driven', z_counts['driven'], a)
        front2 = model3d.face_range(params, 'driven')[0]
        middle = -0.5 * params.gear_face_width('driver')
        rounding = params.herringbone_round
        heights = [0.0, middle + rounding + 0.01, middle + rounding, middle + 0.6 * rounding,
                   middle + 0.13, middle, middle - 0.71 * rounding, middle - rounding - 0.02]

        def loop(g, depth, plain=False):
            shape = (model3d.section_outline(params, g, geometries[g]) if plain
                     else model3d.modified_section(params, g, geometries[g], depth))
            return np.vstack([seg.points(200) if hasattr(seg.curve, 'radius') else seg.points()
                              for seg in shape.outer])

        def placed(height, phi, plain=False):
            t1 = float(model3d.section_turn(params, 'driver', -height)) + phi
            t2 = (turn2 + float(model3d.section_turn(params, 'driven', front2 - height))
                  - float(model3d.helix_turn(params, 'driven', front2))
                  - phi * z_counts['driver'] / z_counts['driven'])
            out = []
            for pts, t, c in ((loop('driver', -height, plain), t1, (0.0, 0.0)),
                              (loop('driven', front2 - height, plain), t2, centre2)):
                cs, sn = np.cos(t), np.sin(t)
                out.append(pts @ np.array([[cs, sn], [-sn, cs]]) + np.asarray(c))
            return out

        p0, q0 = placed(0.0, 0.0)
        tip = (float(np.max(np.hypot(*p0.T))), float(np.max(np.hypot(*(q0 - centre2).T))))
        pitch = 2 * np.pi / z_counts['driver']
        for height in heights:
            for phi in np.linspace(0.0, pitch, 9):
                p, q = placed(height, phi)
                # Only the points of each gear inside the other's tip circle can be inside it.
                near_q = q[np.hypot(*q.T) < tip[0] + 1e-6]
                near_p = p[np.hypot(*(p - centre2).T) < tip[1] + 1e-6]
                with self.subTest(height=height, phi=phi, offset=params.axial_offset,
                                  relief=params.herringbone_relief):
                    self.assertGreater(len(near_q), 10)
                    self.assertFalse(np.any(Path(p).contains_points(near_q)))
                    self.assertFalse(np.any(Path(q).contains_points(near_p)))
                    if phi == 0.0:
                        # The pair at this height is the pair at face I turned on by
                        # gear 1's section turn: the same gap.
                        # (Unmodified sections: the modifications only widen it.)
                        p0, q0 = placed(0.0, float(model3d.section_turn(params, 'driver', -height)), True)
                        drawn_gap = float(np.min(cKDTree(q0).query(p0)[0]))
                        gap = float(np.min(cKDTree(q).query(p)[0]))
                        if params.flank_lines:  # material off: at least the gap
                            self.assertGreaterEqual(gap, drawn_gap - 1e-9)
                        elif params.herringbone_relief:
                            # Wider in the relief: by C on each gear, normal to the
                            # involutes (along the line of action).
                            extra = 2 * float(model3d.herringbone_relief_amount(params, 'driver', -height))
                            self.assertGreaterEqual(gap, drawn_gap - 1e-9)
                            self.assertAlmostEqual(gap, drawn_gap + extra, delta=0.1 * extra + 1e-6)
                        else:
                            self.assertAlmostEqual(gap, drawn_gap, delta=1e-9)

    def test_middle_relief(self):
        y = np.linspace(0.0, 20.0, 801)
        amount = model3d.herringbone_relief_amount(RELIEF, 'driver', y)
        np.testing.assert_allclose(amount, amount[::-1], rtol=0, atol=1e-16)
        self.assertAlmostEqual(float(model3d.herringbone_relief_amount(RELIEF, 'driver', 10.0)), 0.005, places=15)
        self.assertTrue(np.all(amount[np.abs(y - 10.0) >= 3.0] == 0.0))
        self.assertTrue(np.all(amount >= 0.0))
        # Smooth: slope 0 at the middle plane and at the ends of the relief.
        h = 1e-5
        for y0 in (7.0, 10.0, 13.0):
            slope = (float(model3d.herringbone_relief_amount(RELIEF, 'driver', y0 + h))
                     - float(model3d.herringbone_relief_amount(RELIEF, 'driver', y0 - h))) / (2 * h)
            self.assertAlmostEqual(slope, 0.0, places=6)
        self.assertEqual(model3d.modification_breaks(RELIEF, 'driver'), [7.0, 13.0])
        # Both flanks of the section are turned away from the tooth by C / r_b: the tooth
        # is thinner by the relief on each flank, every section keeping its involute.
        profile = gear_core.generate_gear_pair(RELIEF).gear1.profile
        rb = model3d.base_radius(RELIEF, 'driver')
        plain = {s.side: s.points() for s in profile.segments if s.role == "flank"}
        for depth, expected in ((10.0, 0.005), (8.5, float(model3d.herringbone_relief_amount(RELIEF, 'driver', 8.5))),
                                (5.0, 0.0)):
            moved = {s.side: s.points() for s in model3d.modified_pitch(RELIEF, 'driver', profile, depth)
                     if s.role == "flank"}
            for side, pts in plain.items():
                turn = np.arctan2(moved[side][:, 1], moved[side][:, 0]) - np.arctan2(pts[:, 1], pts[:, 0])
                with self.subTest(depth=depth, side=side):
                    np.testing.assert_allclose(np.abs(turn), expected / rb, rtol=0, atol=1e-12)
                    np.testing.assert_allclose(np.hypot(*moved[side].T), np.hypot(*pts.T), rtol=0, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "gap 0"):
            replace(GAP, herringbone_relief=0.005, herringbone_relief_length=2.0)
        with self.assertRaisesRegex(ValueError, "needs its length"):
            replace(SHARP, herringbone_relief=0.005)
        text = "\n".join(model3d.herringbone_lines(RELIEF))
        self.assertIn("backlash there grows by 0.01 mm", text)

    def test_crowning_of_each_helix(self):
        # Flank line modifications are those of one helix over b_B, mirrored about the middle
        # plane; inside the rounded zone the two meet with slope 0 (no kink).
        width, local = 20.0, 10.0
        for gear_type, side in (('driver', 'left'), ('driver', 'right'), ('driven', 'left')):
            mod = CROWNED.flank_line(gear_type, side)

            def amount(y, u=0.5, gear_type=gear_type, mod=mod):
                return float(model3d.flank_line_amount(CROWNED, gear_type, mod, y, u, None))

            y = np.linspace(0.0, width, 401)
            values = np.array([amount(v) for v in y])
            with self.subTest(gear_type, side=side):
                np.testing.assert_allclose(values, values[::-1], rtol=0, atol=1e-15)
                self.assertTrue(np.all(values >= -1e-15))
                # Outside the zone: the helix's own modification, from its outer face.
                for v in (0.0, 3.0, 7.9):
                    self.assertAlmostEqual(amount(v), float(mod.amount(v, local, 0.5)), places=15)
                    self.assertAlmostEqual(amount(width - v), float(mod.amount(v, local, 0.5)), places=15)
                h = 1e-6
                self.assertAlmostEqual((amount(10.0 + h) - amount(10.0 - h)) / (2 * h), 0.0, places=6)
                for join in (8.0, 12.0):  # tangent-continuous at the joins
                    left = (amount(join) - amount(join - h)) / h
                    right = (amount(join + h) - amount(join)) / h
                    self.assertAlmostEqual(left, right, places=4)
        text = "\n".join(model3d.herringbone_lines(CROWNED))
        self.assertIn("unsmoothed", text)
        # Checked against one helix: an end relief longer than b_B is refused.
        with self.assertRaisesRegex(ValueError, "exceed"):
            replace(ROUND, flank_lines={"gear1": {"both": {"C_beta_I": 0.01, "L_C_beta_I": 12.0}}})

    def test_triangular_end_relief_of_each_helix(self):
        # The face I helix has the relief of a helical gear of width b_B (without a rounding), the
        # other its mirror image; at a rounded middle the relief has slope 0.
        flank_lines = {"gear1": {"both": {"C_Ta": 0.01, "xi_Ta": 30.0, "C_Tf": 0.008, "xi_Tf": 15.0}}}
        profile = gear_core.generate_gear_pair(HELICAL).gear1.profile

        def flanks(params, depth):
            found = {}
            for seg in model3d.modified_pitch(params, 'driver', profile, depth):
                if seg.role == "flank":
                    found.setdefault(seg.side, []).append(seg.points())
            return {side: np.vstack(parts) for side, parts in found.items()}

        half = replace(HELICAL, face_width=10.0, flank_lines=flank_lines)
        for params in (SHARP, GAP, ROUND):
            params = replace(params, flank_lines=flank_lines)
            width, last = params.face_width, model3d.helix_end(params, 'driver')
            for depth in (0.0, 1.5, 4.0, 7.5, last):
                with self.subTest(gap=params.herringbone_gap, round=params.herringbone_round, depth=depth):
                    here, mirrored = flanks(params, depth), flanks(params, width - depth)
                    for side, pts in here.items():
                        np.testing.assert_allclose(pts, mirrored[side], rtol=0, atol=1e-12)
                    if not params.herringbone_round and last == 10.0:
                        for side, pts in flanks(half, depth).items():
                            np.testing.assert_allclose(here[side], pts, rtol=0, atol=1e-12)
        params = replace(ROUND, flank_lines=flank_lines)
        turns = [flanks(params, y) for y in (10.0 - 1e-3, 10.0)]
        for side in turns[0]:
            self.assertLess(np.max(np.hypot(*(turns[0][side][-1] - turns[1][side][-1]).T)), 1e-7)

    def test_overlap_ratio_of_one_helix(self):
        beta = np.deg2rad(30.0)
        cases = ((ROUND, 10.0 - 3 * 2.0 / 8), (SHARP, 10.0), (GAP, 10.0), (HELICAL, 20.0))
        for params, width in cases:
            with self.subTest(params.herringbone, gap=params.herringbone_gap):
                analysis = gear_core.generate_gear_pair(params).analysis
                self.assertAlmostEqual(analysis.overlap_ratio, width * np.sin(beta) / (np.pi * params.module),
                                       places=12)
        self.assertEqual(model3d.loaded_face_width(GAP), 20.0)
        self.assertEqual(model3d.loaded_face_width(ROUND), 20.0)

    def test_section_values_are_the_helical_ones(self):
        # The transverse section, the root strength estimate and the inspection values are
        # those of the helical pair: the herringbone shape is only in the 3D model.
        plain, herring = gear_core.generate_gear_pair(HELICAL), gear_core.generate_gear_pair(ROUND)
        for a, b in ((plain.gear1, herring.gear1), (plain.gear2, herring.gear2)):
            self.assertIsNotNone(b.root_strength.product)
            self.assertAlmostEqual(a.root_strength.product, b.root_strength.product, places=12)
            np.testing.assert_array_equal(np.vstack([s.points() for s in a.profile.segments]),
                                          np.vstack([s.points() for s in b.profile.segments]))

    def test_report(self):
        lines = model3d.herringbone_lines(ROUND, gear_core.generate_gear_pair(ROUND))
        text = "\n".join(lines)
        beta = np.deg2rad(30.0)
        alpha_t = np.arctan(np.tan(np.deg2rad(ROUND.pressure_angle_deg)) / np.cos(beta))
        radius = 2.0 / (1.5 * np.tan(beta) * np.cos(alpha_t))
        self.assertIn(f"radius {radius:.4f} mm", text)
        self.assertIn("nominal ones only outside", text)
        too_big = replace(ROUND, mating_tool_radius=radius * 1.01)
        self.assertIn("does not fit", "\n".join(model3d.herringbone_lines(too_big)))
        self.assertIn("sharp apex", "\n".join(model3d.herringbone_lines(SHARP)))
        gap_text = "\n".join(model3d.herringbone_lines(GAP, gear_core.generate_gear_pair(GAP)))
        self.assertIn("bottom diameter", gap_text)
        self.assertEqual(model3d.herringbone_lines(HELICAL), [])

    def test_inputs(self):
        for changes, message in (
                (dict(helix_angle_deg=0.0), "helix angle"),
                (dict(herringbone_gap=4.0, herringbone_round=1.0), "gap 0"),
                (dict(herringbone_round=10.5), "must not exceed"),
                (dict(herringbone_gap=20.0, herringbone_round=0.0), "leaves no teeth"),
                (dict(driven_face_width=18.0), "middle planes"),
                (dict(herringbone_gap=-1.0), "must not be negative"),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                replace(ROUND, **changes)
        # Off: the herringbone values are not used, and the turn is the plain helix.
        plain = replace(HELICAL, herringbone_round=3.0)
        y = np.linspace(0.0, 20.0, 11)
        np.testing.assert_array_equal(model3d.section_turn(plain, 'driver', y),
                                      model3d.helix_turn(plain, 'driver', y))
        self.assertFalse(BASE.herringbone)

    def test_parameter_round_trip(self):
        params = replace(GAP, herringbone_groove_depth=0.5)
        back = GearPairParameters.from_dict(params.to_calculation_dict())
        for attr in ("herringbone", "herringbone_gap", "herringbone_round", "herringbone_groove_depth"):
            self.assertEqual(getattr(back, attr), getattr(params, attr))


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
@split_cases
class HerringboneSolidTests(unittest.TestCase):
    """A herringbone gear's own frame: middle plane z = 0, face I at z = B/2."""

    CASES = {"round": ROUND, "sharp": SHARP, "gap": GAP, "unequal": UNEQUAL, "ring": RING, "relief": RELIEF,
             "crowned": CROWNED, "triangular": TRIANGULAR}

    @classmethod
    def setUpClass(cls):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Section
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

        from fine_gear_profile_generator.cad import occ_outline, solid, validation
        cls.solid, cls.occ, cls.validation = solid, occ_outline, validation
        cls.Section, cls.Dist = BRepAlgoAPI_Section, BRepExtrema_DistShapeShape
        cls.Pln, cls.Pnt, cls.Dir = gp_Pln, gp_Pnt, gp_Dir
        cls.results = LazyResults(cls.CASES)
        cls.solids = LazySolids(cls.CASES, cls.results, solid.gear_solid)

    def _cut_points(self, shape, z, per_edge=3):
        """Points along the edges of the solid's section in the plane ``z``."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        cut = self.Section(shape, self.Pln(self.Pnt(0, 0, z), self.Dir(0, 0, 1))).Shape()
        explorer, points = TopExp_Explorer(cut, TopAbs_EDGE), []
        while explorer.More():
            curve = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
            for f in (np.arange(per_edge) + 0.5) / per_edge:
                u = curve.FirstParameter() + f * (curve.LastParameter() - curve.FirstParameter())
                p = curve.Value(u)
                points.append((p.X(), p.Y(), p.Z()))
            explorer.Next()
        return np.array(points)

    def _mirror_error(self, shape, z):
        """Largest distance (mm) of the points of the section at ``z``, mirrored to -z,
        from the section at -z."""
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex

        other = self.Section(shape, self.Pln(self.Pnt(0, 0, -z), self.Dir(0, 0, 1))).Shape()
        points = self._cut_points(shape, z, per_edge=1)
        self.assertGreater(len(points), 50)
        return max(self.Dist(BRepBuilderAPI_MakeVertex(self.Pnt(x, y, -zz)).Vertex(), other).Value()
                   for x, y, zz in points[::5])

    def _volume(self, shape):
        return self.validation.check_shape(shape).volume

    def _half_volumes(self, shape, width):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox

        big = 200.0
        return [self._volume(BRepAlgoAPI_Common(
            shape, BRepPrimAPI_MakeBox(self.Pnt(-big, -big, z0), 2 * big, 2 * big, 0.5 * width).Shape()).Shape())
            for z0 in (-0.5 * width, 0.0)]

    @for_cases("round", "sharp", "gap", "unequal", "ring", "relief", "crowned", "triangular")
    def test_one_valid_solid_of_the_right_volume(self, case):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_Plane
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        name, params, result = case, self.CASES[case], self.results[case]
        for gear_type in self.solid.GEAR_TYPES:
            shape = self.solids[name][gear_type]
            geometry = result.gear2 if gear_type == "driven" else result.gear1
            report = self.validation.check_shape(shape)
            width = params.gear_face_width(gear_type)
            section = self.occ.outline_face(model3d.section_outline(params, gear_type, geometry))
            area = self.validation.check_shape(section).area
            expected = area * width
            if params.herringbone_gap:
                # The gap: the ring between the bore and the gap's bottom circle.
                radius = model3d.groove_radius(params, geometry.profile)
                bore = 0.5 * params.bore_diameter(gear_type)
                expected = area * (width - params.herringbone_gap) + np.pi * (radius ** 2 - bore ** 2) \
                    * params.herringbone_gap
            # No face lies in the middle plane (inside the gear: the halves are one body).
            explorer, middle_faces = TopExp_Explorer(shape, TopAbs_FACE), 0
            while explorer.More():
                surface = BRepAdaptor_Surface(TopoDS.Face_s(explorer.Current()))
                if surface.GetType() == GeomAbs_Plane and abs(surface.Plane().Location().Z()) < 1e-6 \
                        and abs(abs(surface.Plane().Axis().Direction().Z()) - 1) < 1e-9:
                    middle_faces += 1
                explorer.Next()
            with self.subTest(name, gear=gear_type):
                self.assertTrue(report.valid)
                self.assertEqual(report.solids, 1)
                self.assertEqual(middle_faces, 0)
                self.assertAlmostEqual(report.bounds[2], -0.5 * width, delta=1e-6)
                self.assertAlmostEqual(report.bounds[5], 0.5 * width, delta=1e-6)
                if model3d.has_flank_line_modifications(params, gear_type):  # material off
                    self.assertLess(report.volume, expected - 1e-4)
                else:
                    self.assertAlmostEqual(report.volume / expected, 1.0, delta=5e-5)

    @for_cases("round", "crowned")
    def test_sections_between_the_lofted_ones(self, case):
        # Inside the rounded zone, at its joins and between the lofted sections, the
        # solid's section is the exact section turned by section_turn: within 0.01 um.
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.gp import gp_Pnt

        name, params, result = case, self.CASES[case], self.results[case]
        middle, rounding = 10.0, params.herringbone_round
        pieces = self.solid.section_pieces(params, "driver")
        inner = pieces[1]  # from the join at middle - L to the middle plane
        depths = [float(0.37 * inner[1] + 0.63 * inner[2]), float(0.5 * (inner[-2] + inner[-1])),
                  middle - rounding + 1e-3, middle - rounding - 1e-3, middle + rounding + 0.03,
                  float(0.41 * pieces[0][1] + 0.59 * pieces[0][2])]
        for depth in depths:
            section = model3d.modified_section(params, "driver", result.gear1, depth)
            expected = self.solid._moved(self.occ.outline_face(section),
                                         float(model3d.section_turn(params, "driver", depth)), middle - depth)
            points = self._cut_points(self.solids[name]["driver"], middle - depth, per_edge=2)
            worst = max(self.Dist(BRepBuilderAPI_MakeVertex(gp_Pnt(*p)).Vertex(), expected).Value()
                        for p in points)
            with self.subTest(name, depth=depth):
                self.assertGreater(len(points), 100)
                self.assertLess(worst, 1e-5)

    @for_cases(("round", "driver"), ("round", "driven"), ("gap", "driver"), ("ring", "driver"),
               ("relief", "driver"), ("crowned", "driver"))
    def test_mirror_symmetric_about_the_middle_plane(self, case):
        # The solid's own sections at z and -z are the same curves, and its halves either
        # side of the middle plane have the same volume.
        # (Heights in the teeth: the gap's middle 4 mm holds only its bottom circle.)
        name, gear_type = case
        params, shape = self.CASES[name], self.solids[name][gear_type]
        for z in {"round": (9.3, 1.6, 0.05), "gap": (2.7,), "ring": (1.1,), "relief": (0.4,),
                  "crowned": (0.2,)}[name]:
            with self.subTest(name, gear=gear_type, z=z):
                self.assertLess(self._mirror_error(shape, z), 1e-9)
        if gear_type == "driven" or name in ("ring", "relief"):
            return  # (booleans on lofted faces are slow: one gear of each kind)
        halves = self._half_volumes(shape, params.gear_face_width(gear_type))
        with self.subTest(name, gear=gear_type, halves=halves):
            self.assertAlmostEqual(halves[0] / halves[1], 1.0, delta=1e-7)
            self.assertAlmostEqual(sum(halves) / self._volume(shape), 1.0, delta=1e-6)

    def test_mirror_symmetric_surfaces(self):
        # Points of the lofted flanks mirrored about z = 0 lie on the solid's surface.
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        shape = self.solids["round"]["driver"]
        explorer, worst, count = TopExp_Explorer(shape, TopAbs_FACE), 0.0, 0
        while explorer.More() and count < 60:
            face = TopoDS.Face_s(explorer.Current())
            surface = BRepAdaptor_Surface(face)
            for fu, fv in ((0.31, 0.47), (0.77, 0.13)):
                u = surface.FirstUParameter() + fu * (surface.LastUParameter() - surface.FirstUParameter())
                v = surface.FirstVParameter() + fv * (surface.LastVParameter() - surface.FirstVParameter())
                p = surface.Value(u, v)
                if abs(p.Z()) < 1e-3:
                    continue
                mirrored = BRepBuilderAPI_MakeVertex(self.Pnt(p.X(), p.Y(), -p.Z())).Vertex()
                worst = max(worst, self.Dist(mirrored, shape).Value())
                count += 1
            explorer.Next()
        self.assertGreater(count, 20)
        self.assertLess(worst, 1e-9)

    def test_mirror_symmetric_faces_with_triangular_end_reliefs(self):
        # Every face has its mirror image, point by point.  (Cutting these narrow faces with a plane
        # is good to only about 3e-5 mm, so the sections do not show it.)
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepTools import BRepTools
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        explorer, points = TopExp_Explorer(self.solids["triangular"]["driver"], TopAbs_FACE), []
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())
            surface = BRepAdaptor_Surface(face)
            u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
            points += [(p.X(), p.Y(), p.Z()) for u in np.linspace(u0, u1, 5) for v in np.linspace(v0, v1, 5)
                       for p in [surface.Value(u, v)]]
            explorer.Next()
        points = np.array(points)
        self.assertGreater(len(points), 10000)
        self.assertLess(cKDTree(points).query(points * [1, 1, -1])[0].max(), 1e-9)

    def test_pair_in_mesh(self):
        # Placed in mesh, the gears do not touch, and come as close as the sections drawn
        # in mesh (the mesh is the same in every transverse plane); both middle planes at z = 0.
        # (Distances between lofted solids are slow; the relieved and crowned pairs are
        # checked through the mesh cycle on their sections.)
        for name in ("unequal",):  # unequal widths: the offset and the rounded middle together
            params, result = self.CASES[name], self.results[name]
            placed = [self.solid.placed_solid(params, g, self.solids[name][g], result)
                      for g in self.solid.GEAR_TYPES]
            outlines = []
            for g, geometry in (("driver", result.gear1), ("driven", result.gear2)):
                centre, turn = model3d.placement(params, g, geometry.teeth, result.analysis.center_distance)
                shape = model3d.section_outline(params, g, geometry)
                points = np.vstack([seg.points(400) if hasattr(seg.curve, 'radius')
                                    else model3d._resampled(seg, 400) for seg in shape.outer])
                c, s = np.cos(turn), np.sin(turn)
                outlines.append(points @ np.array([[c, s], [-s, c]]) + centre)
            beta_b = np.arcsin(np.sin(np.deg2rad(params.helix_angle_deg))
                               * np.cos(np.deg2rad(params.pressure_angle_deg)))
            section_gap = float(np.min(cKDTree(outlines[1]).query(outlines[0])[0])) * np.cos(beta_b)
            with self.subTest(name):
                gap = self.Dist(*placed).Value()
                for g, shape in zip(self.solid.GEAR_TYPES, placed, strict=True):
                    bounds = self.validation.check_shape(shape).bounds
                    width = params.gear_face_width(g)
                    self.assertAlmostEqual(bounds[2], -0.5 * width, delta=1e-6)
                    self.assertAlmostEqual(bounds[5], 0.5 * width, delta=1e-6)
                if params.flank_lines:  # crowned: material off, at least the backlash
                    self.assertGreater(gap, section_gap - 2e-4)
                else:
                    # In the rounded middle the helix angle falls to 0, so the normal gap
                    # there is the transverse one, larger: the least gap is the helices'.
                    self.assertAlmostEqual(gap, section_gap, delta=2e-4)

    def test_step_files(self):
        # Re-read from STEP: one solid per gear, valid, the same volume and still symmetric.
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.solid.write_steps(ROUND, tmp, "pair", self.results["round"])
            report = self.validation.check_shape(self.validation.read_step(paths[0]))
            self.assertTrue(report.valid)
            self.assertEqual(report.solids, 2)
            # Name the gears: the solids are built lazily, so .values() holds only those
            # that earlier tests on this worker happened to build.
            volume = sum(self._volume(self.solids["round"][g]) for g in self.solid.GEAR_TYPES)
            self.assertAlmostEqual(report.volume / volume, 1.0, delta=1e-6)
            shape = self.validation.read_step(paths[1])
            single = self.validation.check_shape(shape)
            self.assertTrue(single.valid)
            self.assertEqual(single.solids, 1)
            halves = self._half_volumes(shape, ROUND.face_width)
            self.assertAlmostEqual(halves[0] / halves[1], 1.0, delta=1e-7)
            self.assertLess(self._mirror_error(shape, 1.3), 1e-7)  # STEP keeps 1e-7 mm

    def test_gap_reaching_the_bore(self):
        with self.assertRaisesRegex(ValueError, "reaches its bore"):
            self.solid.gear_solid(replace(GAP, driver_bore_diameter=18.2), "driver")
