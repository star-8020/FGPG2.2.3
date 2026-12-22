"""Optional CAD layer: the outline as OpenCASCADE geometry, solid checks, STEP round trips.

Marked ``step``; skipped when OCP is not installed (``pip install -e ".[cad]"``).
CI installs it on Python 3.12 to 3.14 and checks that these tests ran there.
"""

import os
import subprocess
import sys
import unittest
from dataclasses import replace

import numpy as np
import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import gear_core, model3d
from fine_gear_profile_generator.core.models import (Arc, ProfileSegment, SegmentationSettings,
                                                     ShaperCutterParameters, Spline)
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = get_default_gear_pair_parameters()
CASES = {
    "rack": BASE,
    "shaper": replace(BASE, root_fillet_method="shaper_trochoid",
                      shaper_cutter=ShaperCutterParameters()),
    "mating": replace(BASE, root_fillet_method="mating_optimized"),
    "undercut z8": replace(BASE, driver=replace(BASE.driver, teeth=8, profile_shift=0.0)),
    "relief": replace(BASE, tip_relief=0.01, tip_relief_diameter=19.6, root_relief=0.01,
                      root_relief_diameter=17.4),
    "chamfer": replace(BASE, tip_chamfer_height=0.1),
    "bore": replace(BASE, driver_bore_diameter=8.0, driven_bore_diameter=12.0),
    "ring": replace(BASE, driven=replace(BASE.driven, teeth=-60), rim_diameter=72.0),
    "helical section": replace(BASE, helix_angle_deg=15.0, face_width=10.0),
}
WIDTH = 10.0


def _sections(params):
    result = gear_core.generate_gear_pair(params)
    for gear_type, gear in (("driver", result.gear1), ("driven", result.gear2)):
        yield gear_type, gear, model3d.section_outline(params, gear_type, gear)


def _dense_area(params, gear_type):
    """Area of the section from a 400-point outline (a polygon close to the true curves)."""

    dense = replace(params, segmentation=SegmentationSettings(400, 400, 400))
    result = gear_core.generate_gear_pair(dense)
    gear = result.gear1 if gear_type == "driver" else result.gear2
    shape = model3d.section_outline(dense, gear_type, gear)
    total = 0.0
    for k, loop in enumerate(shape.loops):
        pts = np.vstack([s.points(2000)[:-1] for s in loop])
        area = 0.5 * abs(pts[:, 0] @ np.roll(pts[:, 1], -1) - pts[:, 1] @ np.roll(pts[:, 0], -1))
        total += area if k == 0 else -area
    return total


class LayerTests(unittest.TestCase):

    def test_core_does_not_import_ocp(self):
        # The 2D generator, the DXF output and the GUI module work without the CAD layer.
        code = ("import sys; import fine_gear_profile_generator.main, "
                "fine_gear_profile_generator.gui.fgpg_gui as g; "
                "print('OCP' in sys.modules)")
        out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        if out.returncode != 0 and "tkinter" in out.stderr:
            code = code.replace(", fine_gear_profile_generator.gui.fgpg_gui as g", "")
            out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False")


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class CadTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.BRepGProp import BRepGProp
        from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism
        from OCP.GProp import GProp_GProps
        from OCP.gp import gp_Pnt, gp_Vec

        from fine_gear_profile_generator.cad import occ_outline, validation
        cls.occ, cls.validation = occ_outline, validation
        cls.Prism, cls.Vec, cls.Pnt, cls.Adaptor = BRepPrimAPI_MakePrism, gp_Vec, gp_Pnt, BRepAdaptor_Curve
        cls.Props, cls.BRepGProp = GProp_GProps, BRepGProp

    def _area(self, face):
        props = self.Props()
        self.BRepGProp.SurfaceProperties_s(face, props)
        return props.Mass()

    def test_section_faces(self):
        for name, params in CASES.items():
            for gear_type, _gear, shape in _sections(params):
                with self.subTest(name, gear=gear_type):
                    face = self.occ.outline_face(shape)
                    report = self.validation.check_shape(face)
                    self.assertTrue(report.valid)
                    self.assertEqual(report.faces, 1)
                    self.assertAlmostEqual(self._area(face) / _dense_area(params, gear_type), 1.0,
                                           delta=2e-4)

    def test_edges_keep_the_chain_tangents(self):
        params = CASES["relief"]
        result = gear_core.generate_gear_pair(params)
        for seg in result.gear1.profile.segments:
            if not isinstance(seg.curve, Spline):
                continue
            curve = self.Adaptor(self.occ.segment_edge(seg))
            for u, expected in ((curve.FirstParameter(), seg.start_tangent),
                                (curve.LastParameter(), seg.end_tangent)):
                p, v = self.Pnt(), self.Vec()
                curve.D1(u, p, v)
                direction = np.array([v.X(), v.Y()]) / v.Magnitude()
                self.assertGreater(float(direction @ np.array(expected)), 1 - 1e-12, seg.role)

    def test_prism_solids_and_step_round_trip(self):
        for name in ("rack", "mating", "undercut z8", "bore", "ring"):
            for gear_type, _gear, shape in _sections(CASES[name]):
                with self.subTest(name, gear=gear_type):
                    face = self.occ.outline_face(shape)
                    solid = self.Prism(face, self.Vec(0, 0, -WIDTH)).Shape()
                    before, after, unit = self.validation.step_round_trip(solid)
                    self.assertTrue(before.valid)
                    self.assertEqual(before.solids, 1)
                    # OpenCASCADE's volume of interpolated surfaces is good to ~0.03 %.
                    self.assertAlmostEqual(before.volume / (self._area(face) * WIDTH), 1.0,
                                           delta=1e-3)
                    self.assertEqual(unit, "mm")
                    self.assertTrue(after.valid)
                    self.assertEqual(after.solids, 1)
                    self.assertAlmostEqual(after.volume / before.volume, 1.0, delta=1e-9)
                    np.testing.assert_allclose(after.bounds, before.bounds, atol=1e-6)
                    self.assertAlmostEqual(before.bounds[2], -WIDTH, delta=1e-6)


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class EdgeTests(unittest.TestCase):
    """Single curves of the chain as edges: short arcs, both directions, degenerate splines."""

    @staticmethod
    def _travel(edge):
        """Start, end and unit start tangent of the edge in its direction of travel."""
        from OCP.BRep import BRep_Tool
        from OCP.BRepAdaptor import BRepAdaptor_Curve
        from OCP.gp import gp_Pnt, gp_Vec
        from OCP.TopAbs import TopAbs_REVERSED
        from OCP.TopExp import TopExp

        def xy(vertex):
            p = BRep_Tool.Pnt_s(vertex)
            return np.array([p.X(), p.Y()])

        start, end = xy(TopExp.FirstVertex_s(edge, True)), xy(TopExp.LastVertex_s(edge, True))
        curve = BRepAdaptor_Curve(edge)
        reversed_ = edge.Orientation() == TopAbs_REVERSED
        u = curve.LastParameter() if reversed_ else curve.FirstParameter()
        p, v = gp_Pnt(), gp_Vec()
        curve.D1(u, p, v)
        tangent = np.array([v.X(), v.Y()]) * (-1.0 if reversed_ else 1.0)
        return start, end, tangent / np.linalg.norm(tangent), curve

    def test_short_arcs_keep_their_circle_ends_and_direction(self):
        from OCP.GeomAbs import GeomAbs_Circle

        from fine_gear_profile_generator.cad import occ_outline

        centre, radius = (3.0, -2.0), 40.0
        for start_angle, end_angle in ((0.3, 0.3 + 1e-4), (0.3 + 1e-4, 0.3), (2.0, 2.0 + 1e-7), (1.0, 2.5)):
            for reverse in (False, True):
                with self.subTest(start=start_angle, end=end_angle, reverse=reverse):
                    seg = ProfileSegment(role="top_land", side=None,
                                         curve=Arc(centre, radius, start_angle, end_angle),
                                         start_tangent=(0.0, 1.0), end_tangent=(0.0, 1.0), reverse=reverse)
                    start, end, tangent, curve = self._travel(occ_outline.segment_edge(seg))
                    self.assertEqual(curve.GetType(), GeomAbs_Circle)
                    circle = curve.Circle()
                    self.assertAlmostEqual(circle.Radius(), radius, delta=1e-12)
                    self.assertAlmostEqual(circle.Location().X(), centre[0], delta=1e-12)
                    self.assertAlmostEqual(circle.Location().Y(), centre[1], delta=1e-12)
                    np.testing.assert_allclose(start, seg.start, atol=1e-9)
                    np.testing.assert_allclose(end, seg.end, atol=1e-9)
                    # The tangent at the start points along the travel: perpendicular to the
                    # radius and towards the end.
                    radial = (seg.start - np.array(centre)) / radius
                    self.assertAlmostEqual(float(tangent @ radial), 0.0, delta=1e-9)
                    self.assertGreater(float(tangent @ (seg.end - seg.start)), 0.0)

    def test_a_spline_of_one_distinct_point_is_refused(self):
        from fine_gear_profile_generator.cad import occ_outline

        seg = ProfileSegment(role="flank", side="left", curve=Spline([(1.0, 2.0), (1.0, 2.0)]),
                             start_tangent=(0.0, 1.0), end_tangent=(0.0, 1.0))
        with self.assertRaisesRegex(ValueError, "flank curve has fewer than two distinct points"):
            occ_outline.segment_edge(seg)


if __name__ == "__main__":
    unittest.main()
