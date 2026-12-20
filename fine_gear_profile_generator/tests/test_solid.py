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
from fine_gear_profile_generator.core.models import FlankLineModification
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = replace(get_default_gear_pair_parameters(), face_width=10.0)
SPUR = replace(BASE, driver_bore_diameter=8.0, driven_bore_diameter=12.0)
HELICAL = replace(BASE, helix_angle_deg=20.0)
# Gear 2 narrower and shifted, left-hand helix.
HELICAL_OFFSET = replace(BASE, helix_angle_deg=15.0, helix_hand='left', driven_face_width=6.0,
                         axial_offset=2.0, driver_bore_diameter=8.0)
RING = replace(HELICAL, driven=replace(BASE.driven, teeth=-60), rim_diameter=72.0)


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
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
        cls.results = {}
        cls.solids = {}
        for name, params in (("spur", SPUR), ("helical", HELICAL), ("offset", HELICAL_OFFSET),
                             ("ring", RING)):
            result = gear_core.generate_gear_pair(params)
            cls.results[name] = result
            cls.solids[name] = {g: solid.gear_solid(params, g, result) for g in solid.GEAR_TYPES}

    @staticmethod
    def _params(name):
        return {"spur": SPUR, "helical": HELICAL, "offset": HELICAL_OFFSET, "ring": RING}[name]

    def _edge_points(self, seg, count=400):
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        curve = BRepAdaptor_Curve(self.occ.segment_edge(seg))
        params = np.linspace(curve.FirstParameter(), curve.LastParameter(), count)
        return np.array([[curve.Value(u).X(), curve.Value(u).Y()] for u in params])

    def _section_face(self, name, gear_type):
        params, result = self._params(name), self.results[name]
        geometry = result.gear2 if gear_type == "driven" else result.gear1
        return self.occ.outline_face(model3d.section_outline(params, gear_type, geometry))

    def test_one_valid_solid_of_the_section_times_the_face_width(self):
        # A helical gear's sections are the same curve turned, so its volume is
        # the section area times the face width, as for a spur gear.
        for name, solids in self.solids.items():
            params = self._params(name)
            for gear_type, shape in solids.items():
                with self.subTest(name, gear=gear_type):
                    report = self.validation.check_shape(shape)
                    self.assertTrue(report.valid)
                    self.assertEqual(report.solids, 1)
                    width = params.gear_face_width(gear_type)
                    area = self.validation.check_shape(self._section_face(name, gear_type)).area
                    self.assertAlmostEqual(report.volume / (area * width), 1.0, delta=5e-5)
                    self.assertAlmostEqual(report.bounds[2], -width, delta=1e-6)
                    self.assertAlmostEqual(report.bounds[5], 0.0, delta=1e-6)

    def test_sections_follow_the_helix(self):
        # Between the lofted sections, the solid's section is the face I section
        # turned by section_turn: within 0.01 um.
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.TopAbs import TopAbs_EDGE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        for name, gear_type in (("helical", "driver"), ("ring", "driven"), ("offset", "driver")):
            params = self._params(name)
            depths = self.solid.section_depths(params, gear_type)
            depth = float(0.37 * depths[1] + 0.63 * depths[2])  # between two sections
            cut = self.Section(self.solids[name][gear_type],
                               self.Pln(self.Pnt(0, 0, -depth), self.Dir(0, 0, 1))).Shape()
            expected = self.solid._moved(self._section_face(name, gear_type),
                                         float(model3d.section_turn(params, gear_type, depth)), -depth)
            explorer, worst, count = TopExp_Explorer(cut, TopAbs_EDGE), 0.0, 0
            while explorer.More():
                curve = BRepAdaptor_Curve(TopoDS.Edge_s(explorer.Current()))
                for u in np.linspace(curve.FirstParameter(), curve.LastParameter(), 3):
                    vertex = BRepBuilderAPI_MakeVertex(curve.Value(u)).Vertex()
                    worst = max(worst, self.Dist(vertex, expected).Value())
                    count += 1
                explorer.Next()
            with self.subTest(name, gear=gear_type):
                self.assertGreater(count, 100)
                self.assertLess(worst, 1e-5)

    def test_section_depths(self):
        self.assertEqual(list(self.solid.section_depths(SPUR, "driver")), [0.0, 10.0])
        for params, gear_type in ((HELICAL, "driver"), (HELICAL, "driven"), (RING, "driven")):
            depths = self.solid.section_depths(params, gear_type)
            turns = np.diff(model3d.section_turn(params, gear_type, depths))
            self.assertGreaterEqual(len(depths), self.solid.MIN_SECTIONS)
            self.assertLessEqual(np.max(np.abs(turns)), self.solid.SECTION_TURN_STEP + 1e-12)
        steep = replace(BASE, helix_angle_deg=40.0, face_width=50.0)
        turn = abs(float(model3d.section_turn(steep, "driver", 50.0)))
        self.assertEqual(len(self.solid.section_depths(steep, "driver")),
                         math.ceil(turn / self.solid.SECTION_TURN_STEP) + 1)

    def test_pair_in_mesh(self):
        # Placed in mesh, the gears do not overlap, and (the mesh being the same in
        # every transverse plane) they come as close as the sections drawn in mesh
        # (the normal backlash).
        for name in ("spur", "helical", "offset", "ring"):
            params, result = self._params(name), self.results[name]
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
                                              volumes["driven"])):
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
        crowned = replace(BASE, flank_lines={"gear1": {"left": FlankLineModification(crowning=0.01)}})
        with self.assertRaisesRegex(ValueError, "flank line modifications"):
            self.solid.gear_solid(crowned, "driver")
        self.solid.gear_solid(crowned, "driven")  # gear 2 has none
