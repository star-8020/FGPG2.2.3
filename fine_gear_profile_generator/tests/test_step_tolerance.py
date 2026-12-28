"""STEP file size (issue #121): modified sections share their knots, and ``--step-tolerance``
makes lighter files that stay within it.

The solid tests are marked ``step``; skipped when OCP is not installed.
"""

import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import gear_core, model3d, outline
from fine_gear_profile_generator.core.bevel_blank import BevelGearPair, SpiralBevelPair
from fine_gear_profile_generator.core.models import Arc, GearSpec, Spline
from fine_gear_profile_generator.io import step_exporter
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = replace(get_default_gear_pair_parameters(), driver=GearSpec(12, 0.3), driven=GearSpec(17, 0.0), face_width=10.0)
HERRINGBONE = replace(BASE, helix_angle_deg=25.0, face_width=16.0, herringbone=True, herringbone_round=3.0,
                      root_fillet_method="mating_optimized", driver_bore_diameter=5.0)
RELIEVED = replace(HERRINGBONE, herringbone_relief=0.02)
TWISTED = replace(BASE, helix_angle_deg=20.0, flank_lines={"gear1": {"both": {"C_beta": 0.01, "S_alpha": 0.01}}})
RING = replace(BASE, driven=GearSpec(-40, 0.0), helix_angle_deg=15.0, face_width=6.0)


def sections(params, count=5):
    result = gear_core.generate_gear_pair(params)
    depths = np.linspace(0.0, 0.5 * params.face_width, count)
    return result, [model3d.modified_section(params, "driver", result.gear1, float(y)) for y in depths]


class SharedKnotTests(unittest.TestCase):

    def test_same_curves_at_the_same_parameters(self):
        for params in (RELIEVED, TWISTED):
            _, shapes = sections(params)
            common = outline.with_common_parameters(shapes)
            changed = 0
            for i in range(len(common[0].outer)):
                curves = [shape.outer[i] for shape in common]
                self.assertEqual(len({type(seg.curve) for seg in curves}), 1)
                self.assertEqual(len({seg.parameters for seg in curves}), 1)
                changed += curves[0].parameters is not None
                for seg, before in zip(curves, (shape.outer[i] for shape in shapes), strict=True):
                    self.assertEqual(seg.start_tangent, before.start_tangent)
                    self.assertEqual(seg.end_tangent, before.end_tangent)
                    # The vertices stay; between them the curve is the same within 1e-6 mm.
                    self.assertLess(self._gap(seg, before), 1e-6)
            self.assertGreater(changed, 0)

    @staticmethod
    def _gap(a, b):
        points, line = outline.curve_points(a, 101), outline.curve_points(b, 20001)
        return max(float(np.min(np.hypot(*(line - p).T))) for p in points) - 0.5 * float(
            np.max(np.hypot(*np.diff(line, axis=0).T)))

    def test_unmodified_sections_stay_as_they_are(self):
        _, shapes = sections(HERRINGBONE)
        for before, after in zip(shapes, outline.with_common_parameters(shapes), strict=True):
            self.assertEqual(before.outer, after.outer)

    def test_fewer_points_within_the_tolerance(self):
        result, shapes = sections(TWISTED, 3)
        counts = []
        for tolerance in (1e-2, 1e-3, 1e-4):
            fewer, error = outline.with_fewer_points(shapes, result.gear1.teeth, tolerance)
            self.assertLessEqual(error, tolerance)
            self.assertTrue(all(isinstance(seg.curve, Spline) for seg in fewer[0].outer))
            counts.append(sum(len(seg.curve.vertices) for seg in fewer[0].outer))
        self.assertEqual(counts, sorted(counts))
        kept, _ = outline.with_fewer_points(shapes[:1], result.gear1.teeth, 1e-3, keep_arcs=True)
        self.assertTrue(any(isinstance(seg.curve, Arc) for seg in kept[0].outer))

    def test_tolerance_range(self):
        for value in (0.0, 1e-4, 0.05):
            step_exporter.check_tolerance(value)
        for value in (-0.001, 1e-5, 0.1, float("nan")):
            with self.assertRaisesRegex(ValueError, "STEP tolerance"):
                step_exporter.check_tolerance(value)


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class LighterSolidTests(unittest.TestCase):

    def _surfaces(self, shape):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.GeomAbs import GeomAbs_BSplineSurface
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            surface = BRepAdaptor_Surface(TopoDS.Face_s(explorer.Current()))
            if surface.GetType() == GeomAbs_BSplineSurface:
                yield surface
            explorer.Next()

    def test_relief_no_longer_multiplies_the_poles(self):
        from fine_gear_profile_generator.cad import solid

        def poles(params):
            surfaces = [s.BSpline() for s in self._surfaces(solid.gear_solid(params, "driver"))]
            return sum(s.NbUPoles() * s.NbVPoles() for s in surfaces), max(s.NbUPoles() for s in surfaces)

        plain, relieved = poles(HERRINGBONE), poles(RELIEVED)
        self.assertLess(relieved[0], 3 * plain[0])  # 8 times as many before
        self.assertLess(relieved[1], 200)  # 1242 before

    def test_lighter_gears_stay_within_the_tolerance(self):
        # Points all over the finished solid's tooth faces against the full model's sections.
        from fine_gear_profile_generator.cad import solid, validation

        tolerance = 1e-3
        for name, params, gear_type in (("herringbone", HERRINGBONE, "driver"), ("relieved", RELIEVED, "driver"),
                                        ("twisted", TWISTED, "driver"), ("ring", RING, "driven"),
                                        ("gap", replace(HERRINGBONE, herringbone_round=0.0, herringbone_gap=3.0), "driver")):
            with self.subTest(name):
                result = gear_core.generate_gear_pair(params)
                geometry = result.gear2 if gear_type == "driven" else result.gear1
                detail, found = solid.detail_within(params, gear_type, geometry, tolerance)
                self.assertNotEqual(detail, solid.FULL_DETAIL)
                self.assertLessEqual(found.deviation, tolerance)
                full = solid.gear_solid(params, gear_type, result)
                light = solid.gear_solid(params, gear_type, result, detail)
                report = validation.check_shape(light)
                self.assertTrue(report.valid)
                self.assertEqual((report.solids, report.faces), (1, validation.check_shape(full).faces))
                top = 0.5 * params.face_width if params.herringbone else 0.0  # z of face I
                worst, rng = 0.0, np.random.default_rng(1)
                faces = list(self._surfaces(light))
                for depth_faces in rng.choice(len(faces), 12, replace=False):
                    face = faces[depth_faces]
                    for u, v in rng.random((3, 2)):
                        p = face.Value(face.FirstUParameter() + u * (face.LastUParameter() - face.FirstUParameter()),
                                       face.FirstVParameter() + v * (face.LastVParameter() - face.FirstVParameter()))
                        depth = min(max(top - p.Z(), 0.0), params.face_width)
                        turn = -float(model3d.section_turn(params, gear_type, depth))
                        c, s = np.cos(turn), np.sin(turn)
                        point = np.array([c * p.X() - s * p.Y(), s * p.X() + c * p.Y()])
                        shape = model3d.modified_section(params, gear_type, geometry, depth)
                        loop = max(shape.loops, key=len)
                        near = min(float(np.min(np.hypot(*(outline.curve_points(seg, 2001) - point).T)))
                                   for seg in loop if np.min(np.hypot(*(seg.points() - point).T)) < params.module)
                        worst = max(worst, near)
                self.assertLess(worst, 1.02 * tolerance)
                self.assertGreater(worst, 0.0)

    def test_files(self):
        from OCP.Interface import Interface_Static

        from fine_gear_profile_generator.cad import solid, validation

        result = gear_core.generate_gear_pair(RELIEVED)
        with tempfile.TemporaryDirectory() as tmp:
            full = solid.write_steps(RELIEVED, tmp, "full", result)
            before = Interface_Static.IVal_s("write.surfacecurve.mode")
            report = []
            light = step_exporter.export_gear_pair_to_step(tmp, RELIEVED, result, "light", 1e-3, report)
            self.assertEqual(Interface_Static.IVal_s("write.surfacecurve.mode"), before)
            self.assertEqual(len(report), 2)
            self.assertIn("Gear 1: tooth surfaces within 0.000", report[0])
            for a, b in zip(full, light, strict=True):
                with self.subTest(os.path.basename(b)):
                    self.assertLess(os.path.getsize(b), 0.4 * os.path.getsize(a))
                    big, small = (validation.check_shape(validation.read_step(path)) for path in (a, b))
                    self.assertTrue(small.valid)
                    self.assertEqual((small.solids, small.faces), (big.solids, big.faces))
                    self.assertAlmostEqual(small.volume / big.volume, 1.0, delta=1e-4)

    def test_spur_gear_and_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            sizes = {}
            for name, extra in (("full", []), ("light", ["--step-tolerance", "0.001"])):
                out = StringIO()
                with redirect_stdout(out), self.assertRaises(SystemExit) as stop:
                    main.main(["--headless", "--face-width", "5", "--step", "--output-dir", tmp, "--name", name, *extra])
                self.assertEqual(stop.exception.code, 0)
                self.assertEqual(out.getvalue().count("STEP accuracy"), 2 * bool(extra))
                sizes[name] = os.path.getsize(os.path.join(tmp, name + ".step"))
            self.assertLess(sizes["light"], sizes["full"])

    def test_straight_bevel(self):
        from fine_gear_profile_generator.cad import bevel_solid, validation
        from fine_gear_profile_generator.core import bevel

        pair = BevelGearPair(teeth1=12, teeth2=20, module=2.0, face_width=6.0)
        section = bevel.tooth_section(pair, 1)
        height = 1.05 * section.blank.outer_cone_distance
        full = bevel_solid.outline_deviation(section, height, (bevel_solid.FILLET_POINTS, bevel_solid.FLANK_POINTS))
        self.assertLess(full, 1e-5)
        found = []
        light = bevel_solid.gear_solid(pair, 1, 4.0, tolerance=1e-3, accuracies=found)
        self.assertLessEqual(found[0].deviation, 1e-3)
        self.assertGreater(found[0].deviation, full)
        report, exact = (validation.check_shape(s) for s in (light, bevel_solid.gear_solid(pair, 1, 4.0)))
        self.assertTrue(report.valid)
        self.assertEqual((report.solids, report.faces), (1, exact.faces))
        self.assertAlmostEqual(report.volume / exact.volume, 1.0, delta=1e-4)

    def test_spiral_bevel(self):
        from fine_gear_profile_generator.cad import spiral_bevel_solid as module
        from fine_gear_profile_generator.cad import validation
        from fine_gear_profile_generator.core import spiral_bevel

        pair = SpiralBevelPair(teeth1=12, teeth2=20, module=2.0, face_width=6.0, spiral_angle_deg=35.0)
        gear = spiral_bevel.SpiralBevelGear(pair, 1)
        self.assertLess(module.tooth_deviation(gear, module.FULL_DETAIL), 1e-4)
        detail, found = module.detail_within(gear, 1e-3)
        self.assertTrue(detail.splines_only)
        self.assertLessEqual(found.deviation, 1e-3)
        full, light = module.gear_solid(pair, 1, 4.0, gear), module.gear_solid(pair, 1, 4.0, gear, detail)
        report, exact = validation.check_shape(light), validation.check_shape(full)
        self.assertTrue(report.valid)
        self.assertEqual((report.solids, report.faces), (1, exact.faces))
        self.assertAlmostEqual(report.volume / exact.volume, 1.0, delta=1e-4)
        with tempfile.TemporaryDirectory() as tmp:
            big = module.write_named_step([("Gear 1", full)], os.path.join(tmp, "full.step"))
            small = module.write_named_step([("Gear 1", light)], os.path.join(tmp, "light.step"), False)
            self.assertLess(os.path.getsize(small), 0.5 * os.path.getsize(big))
            self.assertTrue(validation.check_shape(validation.read_step(small)).valid)


if __name__ == "__main__":
    unittest.main()
