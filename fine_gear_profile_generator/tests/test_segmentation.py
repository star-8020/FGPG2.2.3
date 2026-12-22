"""Point counts from an allowed shape error (core/segmentation.py)."""

import json
import os
import tempfile
import unittest
from dataclasses import replace

import ezdxf
import numpy as np
import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import gear_core, segmentation
from fine_gear_profile_generator.core.models import GearSpec, SegmentationSettings, Spline
from fine_gear_profile_generator.io import dxf_exporter
from fine_gear_profile_generator.main import run_headless_mode
from fine_gear_profile_generator.utils import config_manager

BASE = config_manager.get_default_gear_pair_parameters()


def with_tolerance(params, tolerance):
    return replace(params, segmentation=replace(params.segmentation, tolerance=tolerance))


class ToleranceTests(unittest.TestCase):

    def test_counts_follow_the_gear_size_for_the_same_tolerance(self):
        """The same 0.001 mm holds for a small and a large gear; the large one needs more points."""
        found = {}
        for module in (0.5, 10.0):
            result = gear_core.generate_gear_pair(with_tolerance(replace(BASE, module=module), 1e-3))
            for gear in (result.gear1, result.gear2):
                accuracy = gear.shape_accuracy
                self.assertIsNotNone(accuracy)
                self.assertTrue(accuracy.met)
                self.assertLessEqual(accuracy.max_deviation, 1e-3)
                self.assertGreater(accuracy.max_deviation, 0.0)
            counts = result.gear1.shape_accuracy.counts
            found[module] = (counts.involute, counts.root_round)
        self.assertGreater(found[10.0][0], found[0.5][0])
        self.assertGreater(found[10.0][1], found[0.5][1])

    def test_a_smaller_tolerance_takes_more_points(self):
        coarse = gear_core.generate_gear_pair(with_tolerance(BASE, 1e-3)).gear1.shape_accuracy
        fine = gear_core.generate_gear_pair(with_tolerance(BASE, 1e-4)).gear1.shape_accuracy
        self.assertTrue(fine.met)
        self.assertLessEqual(fine.max_deviation, 1e-4)
        self.assertGreater(fine.counts.involute + fine.counts.root_round,
                           coarse.counts.involute + coarse.counts.root_round)

    def test_fillet_methods_and_a_ring(self):
        ring = GearSpec(teeth=-60, profile_shift=0.0)
        for name, params in (("shaper", replace(BASE, root_fillet_method="shaper_trochoid")),
                             ("mating", replace(BASE, root_fillet_method="mating_optimized")),
                             ("ring", replace(BASE, driven=ring)),
                             ("chamfer", replace(BASE, tip_chamfer_height=0.1)),
                             ("relief", replace(BASE, tip_relief=0.01, tip_relief_diameter=19.5))):
            with self.subTest(name):
                result = gear_core.generate_gear_pair(with_tolerance(params, 5e-4))
                for gear in (result.gear1, result.gear2):
                    self.assertTrue(gear.shape_accuracy.met)
                    self.assertLessEqual(gear.shape_accuracy.max_deviation, 5e-4)

    def test_mating_fillet_is_the_same_as_with_the_counts(self):
        """The fillet search is reused while the counts are chosen; its result is unchanged."""
        params = replace(BASE, root_fillet_method="mating_optimized")
        plain = gear_core.generate_gear_pair(params).gear1.fillet_info
        fitted = gear_core.generate_gear_pair(with_tolerance(params, 1e-3)).gear1.fillet_info
        self.assertAlmostEqual(plain.fillet_radius, fitted.fillet_radius, places=12)

    def test_counts_mode_is_measured_and_left_unchanged(self):
        result = gear_core.generate_gear_pair(BASE)
        self.assertIsNone(result.gear1.shape_accuracy)
        first, second = segmentation.pair_accuracy(result)
        self.assertIsNone(first.tolerance)
        self.assertEqual(first.counts.involute, BASE.segmentation.involute)
        self.assertGreater(first.max_deviation, 0.0)
        self.assertEqual(set(first.deviation), {"flank", "root_fillet"})
        # The DXF splines keep CAD's own end tangents without a tolerance.
        self.assertTrue(all(e.start_tangent is None for e in result.gear1.profile.elements
                            if isinstance(e, Spline)))

    def test_tolerance_validation(self):
        with self.assertRaises(ValueError):
            SegmentationSettings(involute=15, edge=15, root_round=15, tolerance=1e-7)
        with self.assertRaises(ValueError):
            SegmentationSettings(involute=15, edge=15, root_round=15, tolerance=-0.001)
        for blank in (None, "", "0", 0):
            self.assertIsNone(config_manager.shape_tolerance(blank))
        self.assertEqual(config_manager.shape_tolerance("0.002"), 0.002)

    def test_dxf_splines_as_read_back_stay_within_the_tolerance(self):
        """The DXF written in tolerance mode, read by ezdxf as CAD does (with its end
        tangents), is within the tolerance of the exact outline."""
        tolerance = 1e-3
        params = with_tolerance(replace(BASE, module=4.0), tolerance)
        result = gear_core.generate_gear_pair(params)
        exact = segmentation._Exact(segmentation._reference(result.section, "driver"))
        per_tooth = sum(isinstance(e, Spline) for e in result.gear1.profile.elements)
        with tempfile.TemporaryDirectory() as tmp:
            path = dxf_exporter.export_gear_pair_to_dxf(tmp, result.gear1, result.gear2,
                                                       result.analysis.center_distance, 0.0, 0.0)
            splines = [e for e in ezdxf.readfile(path).modelspace().query("SPLINE")
                       if e.dxf.layer == "GEAR_1"][:per_tooth]  # the first tooth is not turned
        self.assertEqual(len(splines), per_tooth)
        for spline in splines:
            self.assertTrue(spline.dxf.hasattr("start_tangent") and spline.dxf.hasattr("end_tangent"))
            points = np.array([(v.x, v.y) for v in spline.construction_tool().approximate(4000)])
            distance, _ = exact.distances(points)
            self.assertLessEqual(distance.max(), tolerance * 1.01)

    def test_headless_option_and_run_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = run_headless_mode(output_dir=tmp, name="tol", overrides={"shape_tolerance": 0.002})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "tol.json"), encoding="utf-8") as handle:
                record = json.load(handle)
        self.assertEqual(record["inputs"]["shape_tolerance"], 0.002)
        shape = record["results"]["gear1_shape"]
        self.assertEqual(shape["tolerance_mm"], 0.002)
        self.assertTrue(shape["within_tolerance"])
        self.assertLessEqual(shape["max_deviation_mm"], 0.002)
        self.assertEqual(set(shape["points"]), {"involute", "root_round"})
        # The record opens again with the tolerance.
        params = config_manager.get_default_gear_pair_parameters(
            config_manager.config_with_inputs(config_manager.load_app_config(), record["inputs"]))
        self.assertEqual(params.segmentation.tolerance, 0.002)


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class StepToleranceTests(unittest.TestCase):

    def test_step_edges_stay_within_the_tolerance(self):
        """The interpolated OCC edges of the outline (what the STEP solids are built from)."""
        from OCP.BRepAdaptor import BRepAdaptor_Curve

        from fine_gear_profile_generator.cad import occ_outline

        tolerance = 1e-3
        result = gear_core.generate_gear_pair(with_tolerance(replace(BASE, module=4.0), tolerance))
        exact = segmentation._Exact(segmentation._reference(result.section, "driver"))
        for seg in result.gear1.profile.segments:
            if not isinstance(seg.curve, Spline):
                continue
            curve = BRepAdaptor_Curve(occ_outline.segment_edge(seg))
            u = np.linspace(curve.FirstParameter(), curve.LastParameter(), 4000)
            points = np.array([[curve.Value(t).X(), curve.Value(t).Y()] for t in u])
            distance, _ = exact.distances(points)
            self.assertLessEqual(distance.max(), tolerance * 1.01, seg.role)


if __name__ == "__main__":
    unittest.main()
