"""Gear solids and STEP files (cad.solid, issue #42).

Marked ``step``; skipped when OCP is not installed (``pip install -e ".[cad]"``).
"""

import math
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import gear_core, model3d
from fine_gear_profile_generator.core.models import ShaperCutterParameters
from fine_gear_profile_generator.tests.helpers import LazyResults, LazySolids, for_cases, split_cases
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = replace(get_default_gear_pair_parameters(), face_width=10.0)
SPUR = replace(BASE, driver_bore_diameter=8.0, driven_bore_diameter=12.0)
HELICAL = replace(BASE, helix_angle_deg=20.0)
# Gear 2 narrower and shifted, left-hand helix.
HELICAL_OFFSET = replace(BASE, helix_angle_deg=15.0, helix_hand='left', driven_face_width=6.0,
                         axial_offset=2.0, driver_bore_diameter=8.0)
RING = replace(HELICAL, driven=replace(BASE.driven, teeth=-60), rim_diameter=72.0)
# Flank line modifications (ISO 21771-1, 8.4, 8.5.3): crowning (arc and parabolic), slope,
# end reliefs (parabolic and linear), twists.
MODS = {"gear1": {"left": {"C_beta": 0.01, "crowning_shape": "arc", "C_beta_I": 0.01, "L_C_beta_I": 2.0,
                           "end_relief_shape": "parabolic"},
                  "right": {"C_beta": 0.008, "C_H_beta": 0.005, "S_alpha": 0.01, "S_beta": 0.006,
                            "C_beta_II": 0.02, "L_C_beta_II": 3.0}},
        # Gear 2's right flank also has a topographical modification (8.5.1).
        "gear2": {"left": {"C_beta": 0.01},
                  "right": {"C_beta": 0.01,
                            "topography": {"b_y": [0.0, 4.0, 10.0], "d_y": [36.5, 38.5, 40.2],
                                           "C": [[0.002, 0.004, 0.006], [0.003, 0.003, 0.003],
                                                 [0.006, 0.004, 0.002]]}}}}
CROWNED = replace(HELICAL, flank_lines=MODS)
CROWNED_SPUR = replace(SPUR, flank_lines=MODS)
CROWNED_RING = replace(RING, flank_lines={"gear2": {"both": {"C_beta": 0.01, "S_alpha": 0.004}}})
# Triangular end reliefs (8.5.2) on both flanks of gear 1: a kink along a slanted line of contact.
TRIANGULAR = replace(HELICAL, flank_lines={"gear1": {"both": {"C_Ta": 0.01, "xi_Ta": 30.0,
                                                              "C_Tf": 0.008, "xi_Tf": 15.0}}})
# Cut by a pinion-type cutter with a sharp tip (tip radius 0): gear 1 undercut.
SHARP_CUTTER = replace(HELICAL, driver=replace(BASE.driver, teeth=12, profile_shift=0.0),
                       root_fillet_method="shaper_trochoid",
                       shaper_cutter=ShaperCutterParameters(teeth=20, tip_radius_factor=0.0))
# Profile modifications (8.3) with a tip chamfer: on teeth with the mating-optimised fillet, on a ring.
MODIFIED = replace(HELICAL, root_fillet_method="mating_optimized", tip_chamfer_height=0.1, profile_slope=-0.005,
                   profile_crowning=0.01, flank_lines={"gear1": {"both": {"C_beta": 0.01}}})
MODIFIED_RING = replace(RING, driven_tip_chamfer_height=0.1, driven_profile_crowning=0.01,
                        driven_tip_relief=0.01, driven_tip_relief_diameter=63.5)
CASES = {"spur": SPUR, "helical": HELICAL, "offset": HELICAL_OFFSET, "ring": RING,
         "crowned": CROWNED, "crowned spur": CROWNED_SPUR, "crowned ring": CROWNED_RING,
         "triangular": TRIANGULAR, "sharp cutter": SHARP_CUTTER,
         "modified": MODIFIED, "modified ring": MODIFIED_RING}


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
@split_cases
class SolidTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common, BRepAlgoAPI_Section
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Dir, gp_Pln, gp_Pnt

        from fine_gear_profile_generator.cad import occ_outline, solid, validation
        cls.solid, cls.occ, cls.validation = solid, occ_outline, validation
        cls.Common, cls.Section, cls.Dist = BRepAlgoAPI_Common, BRepAlgoAPI_Section, BRepExtrema_DistShapeShape
        cls.Pln, cls.Pnt, cls.Dir = gp_Pln, gp_Pnt, gp_Dir
        cls.results = LazyResults(CASES)
        cls.solids = LazySolids(CASES, cls.results, solid.gear_solid)

    @staticmethod
    def _params(name):
        return CASES[name]

    def _volume(self, shape):
        return self.validation.check_shape(shape).volume

    def _edge_points(self, seg, count=400):
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        curve = BRepAdaptor_Curve(self.occ.segment_edge(seg))
        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), count)
        return np.array([[curve.Value(u).X(), curve.Value(u).Y()] for u in params])

    def _section_face(self, name, gear_type):
        params, result = self._params(name), self.results[name]
        geometry = result.gear2 if gear_type == "driven" else result.gear1
        return self.occ.outline_face(model3d.section_outline(params, gear_type, geometry))

    @for_cases(*CASES)
    def test_one_valid_solid_of_the_section_times_the_face_width(self, case):
        # A helical gear's sections are the same curve turned, so its volume is
        # the section area times the face width, as for a spur gear.
        name, params, solids = case, self._params(case), self.solids[case]
        for gear_type in self.solid.GEAR_TYPES:
            shape = solids[gear_type]
            with self.subTest(name, gear=gear_type):
                report = self.validation.check_shape(shape)
                self.assertTrue(report.valid)
                self.assertEqual(report.solids, 1)
                if model3d.has_flank_line_modifications(params, gear_type):
                    continue
                width = params.gear_face_width(gear_type)
                area = self.validation.check_shape(self._section_face(name, gear_type)).area
                # (OCC integrates each face with a few points: up to about 7e-5 on a helical gear.)
                self.assertAlmostEqual(report.volume / (area * width), 1.0, delta=1e-4)
                self.assertAlmostEqual(report.bounds[2], -width, delta=1e-6)
                self.assertAlmostEqual(report.bounds[5], 0.0, delta=1e-6)

    @for_cases(("helical", "driver"), ("ring", "driven"), ("offset", "driver"), ("crowned", "driver"),
               ("crowned", "driven"), ("crowned spur", "driver"), ("crowned ring", "driven"),
               ("triangular", "driver"), ("modified", "driver"), ("modified ring", "driven"))
    def test_sections_follow_the_helix_and_the_modifications(self, case):
        # Between the lofted sections, the solid's section is the face I section with
        # the flank line modifications of its depth, turned by section_turn: within 0.01 um.
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        # (Slicing and measuring take a few seconds per section: one or two each.)
        name, gear_type = case
        count = 2 if case == ("crowned", "driver") else 1
        params, result = self._params(name), self.results[name]
        geometry = result.gear2 if gear_type == "driven" else result.gear1
        depths = self.solid.section_depths(params, gear_type, geometry)
        for depth in (float(0.37 * depths[1] + 0.63 * depths[2]),  # between two sections
                      float(0.5 * depths[-1] + 0.03))[:count]:
            cut = self.Section(self.solids[name][gear_type],
                               self.Pln(self.Pnt(0, 0, -depth), self.Dir(0, 0, 1))).Shape()
            section = model3d.modified_section(params, gear_type, geometry, depth)
            expected = self.solid._moved(self.occ.outline_face(section),
                                         float(model3d.section_turn(params, gear_type, depth)), -depth)
            explorer, worst, points = TopExp_Explorer(cut, TopAbs_EDGE), 0.0, 0
            while explorer.More():
                curve = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
                middle = 0.5 * (curve.FirstParameter() + curve.LastParameter())
                vertex = BRepBuilderAPI_MakeVertex(curve.Value(middle)).Vertex()
                worst = max(worst, self.Dist(vertex, expected).Value())
                points += 1
                explorer.Next()
            with self.subTest(name, gear=gear_type, depth=depth):
                self.assertGreater(points, 100)
                self.assertLess(worst, 1e-5)

    @for_cases("crowned", "helical", "one flank", "end relief", "twist", "triangular", "external tip")
    def test_full_rounds_with_flank_line_modifications(self, case):
        # A ring's full root round and an external full tip round end the pitch on a tooth centre
        # line; the outlines of neighbouring teeth came apart there (issue #132).
        ring = replace(RING, root_fillet_method="mating_optimized")
        params, gear, mods = {
            "crowned": (ring, "gear2", {"both": {"C_beta": 0.05}}),
            "helical": (replace(ring, helix_angle_deg=20.0), "gear2", {"both": {"C_beta": 0.01}}),
            "one flank": (ring, "gear2", {"left": {"C_beta": 0.01}}),
            "end relief": (ring, "gear2", {"both": {"C_beta_I": 0.01, "L_C_beta_I": 3.0}}),
            "twist": (ring, "gear2", {"both": {"S_alpha": 0.01, "S_beta": -0.01}}),
            "triangular": (ring, "gear2", {"both": {"C_Ta": 0.02, "xi_Ta": 21.0}}),
            "external tip": (replace(SPUR, tooth_edge_radius=0.6), "gear1", {"both": {"C_beta": 0.01}}),
        }[case]
        params = replace(params, flank_lines={gear: mods})
        gear_type = "driven" if gear == "gear2" else "driver"
        result = gear_core.generate_gear_pair(params)
        geometry = getattr(result, gear)
        self.assertNotIn(geometry.profile.segments[0].role, ("top_land", "bottom_land"))
        report = self.validation.check_shape(self.solid.gear_solid(params, gear_type, result))
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        self.assertLess(self.solid.tooth_deviation(params, gear_type, geometry, self.solid.FULL_DETAIL),
                        1e-4 if case == "triangular" else 1e-5)

    @for_cases("spur", "helical", "added", "twist", "triangular", "herringbone", "ring", "full round root")
    def test_pointed_teeth_with_flank_line_modifications(self, case):
        # The flanks of a pointed tooth end where they meet in each section (issue #134).
        spur = replace(SPUR, face_width=10.0, driver=replace(SPUR.driver, teeth=12, profile_shift=0.9))
        helical = replace(spur, helix_angle_deg=20.0, driver=replace(spur.driver, profile_shift=0.95))
        ring = replace(RING, face_width=10.0, pressure_angle_deg=25.0, tooth_edge_radius=0.0,
                       driver=replace(RING.driver, teeth=12), driven=replace(RING.driven, teeth=-20, profile_shift=-0.5))
        params, gear, mods = {
            "spur": (spur, "gear1", {"both": {"C_beta": 0.05}}),
            "helical": (helical, "gear1", {"left": {"C_beta": 0.01}, "right": {"C_beta_I": 0.01, "L_C_beta_I": 3.0}}),
            "added": (helical, "gear1", {"both": {"C_H_beta": -0.01}}),
            "twist": (spur, "gear1", {"both": {"S_alpha": 0.01, "S_beta": -0.01}}),
            "triangular": (helical, "gear1", {"both": {"C_Ta": 0.02, "xi_Ta": 38.0}}),
            "herringbone": (replace(helical, face_width=20.0, herringbone=True), "gear1", {"both": {"C_beta": 0.01}}),
            "ring": (ring, "gear2", {"both": {"C_beta": 0.01, "S_beta": 0.01}}),
            "full round root": (replace(HELICAL, hob_edge_radius=0.6), "gear1", {"both": {"C_beta": 0.01}}),
        }[case]
        params = replace(params, flank_lines={gear: mods})
        gear_type = "driven" if gear == "gear2" else "driver"
        result = gear_core.generate_gear_pair(params)
        geometry = getattr(result, gear)
        self.assertEqual(geometry.profile.uncut_tip_radius is None, case == "full round root")
        report = self.validation.check_shape(self.solid.gear_solid(params, gear_type, result))
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        self.assertLess(self.solid.tooth_deviation(params, gear_type, geometry, self.solid.FULL_DETAIL),
                        1e-4 if case == "triangular" else 1e-5)

    @for_cases("both ends", "steep", "spur", "with an end and a tip relief", "ring", "one flank", "mating")
    def test_triangular_end_relief_between_the_sections(self, case):
        # The corner where a triangular end relief starts runs slanted over the flank (issue #127).
        # One tooth, from the bottom land to the tip and at every depth in the middle between two
        # sections, where a loft is farthest off: within 0.1 um (3 to 6 um before).
        def relief(base, gear="gear1", side="both", **values):
            return replace(base, flank_lines={gear: {side: values}})

        helical = replace(HELICAL, module=2.0, face_width=16.0)
        params = {"both ends": TRIANGULAR,
                  "steep": relief(helical, C_Ta=0.03, xi_Ta=32.0),
                  "spur": relief(SPUR, C_Ta=0.02, xi_Ta=28.0),
                  "with an end and a tip relief": relief(
                      replace(helical, helix_hand="left", tip_relief=0.02, tip_relief_diameter=38.5),
                      C_Ta=0.03, xi_Ta=30.0, C_beta_I=0.01, L_C_beta_I=3.0),
                  "ring": relief(RING, "gear2", C_Ta=0.02, xi_Ta=21.0),
                  "one flank": relief(helical, side="left", C_Ta=0.03, xi_Ta=32.0),
                  "mating": relief(replace(helical, root_fillet_method="mating_optimized"), C_Ta=0.03, xi_Ta=32.0),
                  }[case]
        gear_type = "driven" if case == "ring" else "driver"
        result = gear_core.generate_gear_pair(params)
        geometry = result.gear2 if gear_type == "driven" else result.gear1
        self.assertLess(self.solid.tooth_deviation(params, gear_type, geometry, self.solid.FULL_DETAIL), 1e-4)
        if case == "steep":
            report = self.validation.check_shape(self.solid.gear_solid(params, gear_type, result))
            self.assertTrue(report.valid)
            self.assertEqual(report.solids, 1)

    @for_cases(("crowned", "helical"), ("crowned spur", "spur"), ("crowned ring", "ring"), ("triangular", "helical"))
    def test_modifications_take_material_off(self, case):
        # Every modification here takes material off: the solid is smaller than the
        # unmodified one (the sections test checks where).
        name, plain = case
        for gear_type in self.solid.GEAR_TYPES:
            if not model3d.has_flank_line_modifications(self._params(name), gear_type):
                continue
            with self.subTest(name, gear=gear_type):
                self.assertLess(self._volume(self.solids[name][gear_type]),
                                self._volume(self.solids[plain][gear_type]) - 1e-3)

    def test_section_depths(self):
        self.assertEqual([list(p) for p in self.solid.section_pieces(SPUR, "driver")], [[0.0, 10.0]])
        for params, gear_type in ((HELICAL, "driver"), (HELICAL, "driven"), (RING, "driven")):
            depths = self.solid.section_depths(params, gear_type)
            turns = np.diff(model3d.section_turn(params, gear_type, depths))
            self.assertGreaterEqual(len(depths), self.solid.MIN_SECTIONS)
            self.assertLessEqual(np.max(np.abs(turns)), self.solid.SECTION_TURN_STEP + 1e-12)
        steep = replace(BASE, helix_angle_deg=40.0, face_width=50.0)
        turn = abs(float(model3d.section_turn(steep, "driver", 50.0)))
        self.assertEqual(len(self.solid.section_depths(steep, "driver")),
                         math.ceil(turn / self.solid.SECTION_TURN_STEP) + 1)
        # Pieces between the ends of the end reliefs, lofted on their own.
        pieces = self.solid.section_pieces(CROWNED_SPUR, "driver")
        self.assertEqual([(p[0], p[-1]) for p in pieces], [(0.0, 2.0), (2.0, 7.0), (7.0, 10.0)])
        self.assertTrue(all(len(p) >= self.solid.MIN_SECTIONS for p in pieces))
        # Gear 2: pieces between the transverse sections of the topographical grid.
        self.assertEqual([(p[0], p[-1]) for p in self.solid.section_pieces(CROWNED_SPUR, "driven")],
                         [(0.0, 4.0), (4.0, 10.0)])

    @for_cases("spur", "helical", "offset", "ring", "crowned spur")
    def test_pair_in_mesh(self, case):
        # Placed in mesh, the gears do not overlap, and (the mesh being the same in
        # every transverse plane) they come as close as the sections drawn in mesh
        # (the normal backlash).
        # (Booleans and distances of the crowned helical gears take long: the spur ones stand for them.)
        name, params, result = case, self._params(case), self.results[case]
        placed = {g: self.solid.placed_solid(params, g, self.solids[name][g], result)
                  for g in self.solid.GEAR_TYPES}
        outlines = {}
        for g in self.solid.GEAR_TYPES:
            geometry = result.gear2 if g == "driven" else result.gear1
            centre, turn = model3d.placement(params, g, geometry.teeth, result.analysis.center_distance)
            shape = model3d.section_outline(params, g, geometry)
            teeth = shape.holes[0] if geometry.profile.internal else shape.outer
            points = np.vstack([self._edge_points(seg) for seg in teeth])
            c, s = np.cos(turn), np.sin(turn)
            outlines[g] = points @ np.array([[c, s], [-s, c]]) + centre
        # The gap of the sections drawn in mesh, from dense points on their curves;
        # between helical flanks the shortest gap is normal to them: times cos(beta_b).
        section_gap = float(np.min(cKDTree(outlines["driven"]).query(outlines["driver"])[0]))
        beta_b = np.arcsin(np.sin(np.deg2rad(params.helix_angle_deg))
                           * np.cos(np.deg2rad(params.pressure_angle_deg)))
        section_gap *= np.cos(beta_b)
        with self.subTest(name):
            overlap = self.validation.check_shape(self.Common(*placed.values()).Shape()).volume
            self.assertLess(overlap, 1e-6)
            gap = self.Dist(*placed.values()).Value()
            self.assertGreater(gap, 0.0)
            if "crowned" in name:  # material off: at least the backlash
                self.assertGreater(gap, section_gap - 2e-4)
            else:
                self.assertAlmostEqual(gap, section_gap, delta=2e-4)
            z_one, z_two = model3d.face_range(params, "driven")
            bounds = self.validation.check_shape(placed["driven"]).bounds
            self.assertAlmostEqual(bounds[5], z_one, delta=1e-6)
            self.assertAlmostEqual(bounds[2], z_two, delta=1e-6)

    def test_step_files(self):
        params, result = HELICAL_OFFSET, self.results["offset"]
        with tempfile.TemporaryDirectory() as tmp:
            paths = self.solid.write_steps(params, tmp, "pair", result)
            self.assertEqual([os.path.basename(p) for p in paths],
                             ["pair.step", "pair_gear1.step", "pair_gear2.step"])
            volumes = {g: self.validation.check_shape(self.solids["offset"][g]).volume
                       for g in self.solid.GEAR_TYPES}
            for path, expected in zip(paths, (sum(volumes.values()), volumes["driver"],
                                              volumes["driven"]), strict=True):
                with self.subTest(os.path.basename(path)):
                    self.assertEqual(self.validation.step_unit(path), "mm")
                    report = self.validation.check_shape(self.validation.read_step(path))
                    self.assertTrue(report.valid)
                    self.assertEqual(report.solids, 2 if path.endswith("pair.step") else 1)
                    self.assertAlmostEqual(report.volume / expected, 1.0, delta=1e-6)
            with open(paths[0], encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("'Gear 1'", text)
            self.assertIn("'Gear 2'", text)

    def test_inputs(self):
        with self.assertRaisesRegex(ValueError, "face width"):
            self.solid.gear_solid(replace(BASE, face_width=0.0), "driver")
        with self.assertRaisesRegex(ValueError, "face width"):
            self.solid.gear_solid(replace(BASE, driven_face_width=0.0), "driven")
