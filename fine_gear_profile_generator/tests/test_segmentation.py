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
from fine_gear_profile_generator.core import gear_core, outline, projection, segmentation
from fine_gear_profile_generator.core.models import GearSpec, SegmentationSettings, Spline, shape_tolerance
from fine_gear_profile_generator.io import dxf_exporter
from fine_gear_profile_generator.main import run_headless_mode
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils import config_manager

DEFAULT = config_manager.get_default_gear_pair_parameters()
# The same pair drawn with the segment counts.
BASE = with_counts(DEFAULT)


def with_tolerance(params, tolerance):
    return replace(params, segmentation=replace(params.segmentation, tolerance=tolerance))


class TwoPointTests(unittest.TestCase):

    def test_two_points_with_tangents_are_a_curve(self):
        """A short curve of two points is read with its end tangents, as CAD and the STEP model do."""

        t = np.array([0.0, 0.2])
        points = 10.0 * np.column_stack([np.cos(t), np.sin(t)])
        tangents = np.column_stack([-np.sin(t), np.cos(t)])
        for read in (segmentation.step_reading(points, *tangents), segmentation.dxf_reading(points, tangents)):
            self.assertLess(np.abs(np.hypot(*read.T) - 10.0).max(), 2e-4)     # the chord is 0.05 mm off
        self.assertEqual(len(segmentation.dxf_reading(points)), 2)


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

    def test_each_curve_is_a_spline_of_its_own(self):
        """With a tolerance the DXF draws the curves of the outline chain: the fillet and the
        flank apart (their curvatures differ at the join) and a relieved flank split at its
        corner, so that a small tolerance needs few points."""
        relieved = replace(BASE, module=3.0, tip_relief=0.02, tip_relief_diameter=59.0)
        for params, splines in ((replace(BASE, module=10.0), 4), (relieved, 6)):
            with self.subTest(splines=splines):
                gear = gear_core.generate_gear_pair(with_tolerance(params, 1e-5)).gear1
                self.assertTrue(gear.shape_accuracy.met)
                self.assertLess(max(gear.shape_accuracy.used_counts().values()), 60)
                self.assertEqual(sum(isinstance(e, Spline) for e in gear.profile.elements), splines)
                for element, segment in zip(gear.profile.elements, gear.profile.segments, strict=True):
                    self.assertIs(element, segment.curve)
                self.assertLess(outline.chain_gap(gear.profile.segments), 1e-9)

    def test_no_size_is_drawn_less_closely_than_with_the_default_counts(self):
        for module in (0.2, 1.0, 10.0):
            plain = segmentation.pair_accuracy(gear_core.generate_gear_pair(replace(BASE, module=module)))
            fitted = gear_core.generate_gear_pair(replace(DEFAULT, module=module))
            for before, gear in zip(plain, (fitted.gear1, fitted.gear2), strict=True):
                self.assertTrue(gear.shape_accuracy.met)
                self.assertLess(gear.shape_accuracy.max_deviation, before.max_deviation)

    def test_end_mill_check_is_that_of_the_exact_tooth(self):
        """The end mill's check follows chords between the drawn points: with a tolerance it is
        done once, on the tooth drawn with many points."""
        params = replace(BASE, module=3.0, root_fillet_method="mating_optimized", mating_tool_radius=0.6)
        many = replace(params, segmentation=SegmentationSettings(involute=1000, edge=15, root_round=1000))
        exact = gear_core.generate_gear_pair(many).gear1
        fitted = gear_core.generate_gear_pair(with_tolerance(params, 1e-3)).gear1
        self.assertEqual(exact.profile.tool_access.lines(), fitted.profile.tool_access.lines())
        self.assertEqual(exact.notes, fitted.notes)

    def test_tolerance_validation(self):
        with self.assertRaises(ValueError):
            SegmentationSettings(involute=15, edge=15, root_round=15, tolerance=1e-7)
        with self.assertRaises(ValueError):
            SegmentationSettings(involute=15, edge=15, root_round=15, tolerance=-0.001)
        for blank in (None, "", "0", 0):
            self.assertIsNone(shape_tolerance(blank))
        self.assertEqual(shape_tolerance("0.002"), 0.002)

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

    def test_helical_section_file_stays_within_the_tolerance(self):
        """Every spline of the transverse, normal and axial sections, read back as CAD does."""
        tolerance = 1e-4
        params = with_tolerance(replace(BASE, module=3.0, helix_angle_deg=20.0, face_width=20.0), tolerance)
        result = gear_core.generate_gear_pair(params)
        section = result.section
        radius = 0.5 * section.module * section.driver.teeth
        lead = projection.reduced_lead(radius, 20.0, True)
        carried = {"TRANSVERSE_1": projection.transverse_section,
                   "NORMAL_1": lambda pts: projection.normal_section(pts, lead, radius),
                   "AXIAL_1": lambda pts: projection.axial_section(pts, lead)}
        exact = segmentation.exact_curves(section, "driver", 1000)
        with tempfile.TemporaryDirectory() as tmp:
            path = dxf_exporter.export_pair_sections_to_dxf(tmp, params, result, "s.dxf")
            splines = ezdxf.readfile(path).modelspace().query("SPLINE")
        for layer, carry in carried.items():
            with self.subTest(layer):
                drawn = [e for e in splines if e.dxf.layer == layer]
                self.assertEqual(len(drawn), len(exact))
                for spline, curve in zip(drawn, exact, strict=True):
                    points = np.array([(v.x, v.y) for v in spline.construction_tool().approximate(500)])
                    points_on = segmentation._Exact.of_points(carry(curve))
                    # The chords of the 1000 points leave the curve by up to about 1e-6 mm.
                    self.assertLessEqual(points_on.distance(points).max(), tolerance + 2e-6)

    def test_default_and_older_settings(self):
        """The tolerance is the default; settings saved with segment counts only keep them."""
        tolerance = config_manager.DEFAULT_SHAPE_TOLERANCE
        self.assertEqual(DEFAULT.segmentation.tolerance, tolerance)
        def tolerance_of(config):
            return config_manager.get_default_gear_pair_parameters(config).segmentation.tolerance

        self.assertEqual(tolerance_of({}), tolerance)
        self.assertEqual(tolerance_of({"defaults": {"module_m": 2.0}}), tolerance)
        # A config.json from before the shape tolerance, and one with it switched off.
        self.assertIsNone(tolerance_of({"defaults": {"seg_involute": 20}}))
        self.assertIsNone(tolerance_of({"defaults": {"seg_involute": 20, "shape_tolerance": None}}))
        config = config_manager.load_app_config()
        for inputs, expected in (({"module_m": 2.0}, tolerance),
                                 ({"module_m": 2.0, "seg_involute": "20", "seg_root_r": "20"}, None),
                                 ({"seg_involute": "20", "shape_tolerance": ""}, None),
                                 ({"seg_involute": "20", "shape_tolerance": "0.002"}, 0.002)):
            with self.subTest(inputs=inputs):
                merged = config_manager.config_with_inputs(config, inputs)
                self.assertEqual(tolerance_of(merged), expected)
        merged = config_manager.config_with_inputs(config, {"seg_involute": "20", "seg_root_r": "20"})
        self.assertEqual(config_manager.get_default_gear_pair_parameters(merged).segmentation.involute, 20)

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
