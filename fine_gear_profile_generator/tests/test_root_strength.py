"""Root strength estimate (ISO 6336-3 method B Y_F, Y_S) for every fillet method.

The estimate is read from the outline as drawn (``core/root_strength.py``), so
the same calculation covers the rack, shaper-cutter and mating-optimised
fillets.  For the rack fillet the critical section can be checked against the
closed formulas of ISO 6336-3:2019 method B for a rack-generated external
tooth (``E``, ``G``, ``H``, ``theta`` iteration, then ``s_Fn`` and ``rho_F``).
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core.models import (
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    ShaperCutterParameters,
)


def make_params(z1=18, x1=0.2, z2=36, x2=0.0, method="rack_trochoid", method2=None, alpha=20.0,
                backlash=0.05, hob_edge=0.2, seg=12):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=alpha, backlash_factor=backlash, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=hob_edge, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, seg, seg),
        root_fillet_method=method, driven_fillet_method=method2,
    )


def iso_rack_critical_section(z, x, alpha_deg, h_fp, rho_fp, m=1.0):
    """``s_Fn`` and ``rho_F`` of a rack-generated external tooth, ISO 6336-3 method B."""
    a = np.radians(alpha_deg)
    e = np.pi / 4 * m - h_fp * np.tan(a) - (1 - np.sin(a)) * rho_fp / np.cos(a)
    g = rho_fp / m - h_fp / m + x
    h = 2 / z * (np.pi / 2 - e / m) - np.pi / 3
    theta = np.pi / 6
    for _ in range(200):
        theta = 2 * g / z * np.tan(theta) - h
    s_fn = m * (z * np.sin(np.pi / 3 - theta) + np.sqrt(3) * (g / np.cos(theta) - rho_fp / m))
    rho_f = m * (rho_fp / m + 2 * g * g / (np.cos(theta) * (z * np.cos(theta) ** 2 - 2 * g)))
    return s_fn, rho_f


class RackFilletAgainstIsoFormulas(unittest.TestCase):
    """The outline-based critical section of the rack fillet matches the ISO formulas."""

    CASES = [  # z, x, alpha, rack tip radius; zero backlash (the formulas have none)
        (18, 0.2, 20.0, 0.2),
        (36, 0.0, 20.0, 0.2),
        (12, 0.0, 20.0, 0.2),   # undercut
        (12, -0.5, 20.0, 0.2),  # undercut
        (8, 0.0, 20.0, 0.2),    # undercut
        (25, 0.5, 20.0, 0.38),
        (14, 0.4, 25.0, 0.2),
        (40, -0.3, 20.0, 0.3),
    ]

    def test_critical_section(self):
        for z, x, alpha, rho in self.CASES:
            with self.subTest(z=z, x=x, alpha=alpha, rho=rho):
                result = gear_core.generate_gear_pair(
                    make_params(z, x, 40, 0.0, alpha=alpha, backlash=0.0, hob_edge=rho))
                report = result.gear1.root_strength
                self.assertEqual(report.method, "rack_trochoid")
                s_fn, rho_f = iso_rack_critical_section(z, x, alpha, 1.25, rho)
                self.assertAlmostEqual(report.critical_thickness, s_fn, delta=2e-4)
                self.assertAlmostEqual(report.critical_radius, rho_f, delta=0.005 * rho_f)


class EveryMethodHasAnEstimate(unittest.TestCase):
    def test_rack_matches_the_rack_comparison_of_the_other_methods(self):
        rack = gear_core.generate_gear_pair(make_params(method="rack_trochoid"))
        shaper = gear_core.generate_gear_pair(make_params(method="shaper_trochoid"))
        mating = gear_core.generate_gear_pair(make_params(method="mating_optimized"))
        for gear in ("gear1", "gear2"):
            with self.subTest(gear=gear):
                value = getattr(rack, gear).root_strength.product
                self.assertIsNone(getattr(rack, gear).root_strength.rack_product)
                self.assertAlmostEqual(getattr(shaper, gear).root_strength.rack_product, value, places=9)
                self.assertAlmostEqual(getattr(mating, gear).root_strength.rack_product, value, places=9)
                self.assertAlmostEqual(getattr(mating, gear).fillet_info.rack_strength, value, places=9)

    def test_methods_compare(self):
        values = {}
        for method in ("rack_trochoid", "shaper_trochoid", "mating_optimized"):
            report = gear_core.generate_gear_pair(make_params(method=method)).gear1.root_strength
            self.assertEqual(report.method, method)
            self.assertIsNone(report.note)
            for value in (report.form_factor, report.stress_correction, report.critical_thickness,
                          report.critical_radius, report.bending_arm, report.load_diameter):
                self.assertGreater(value, 0)
            values[method] = report.product
        # Larger fillets lower the root stress: mating-optimised < shaper < rack.
        self.assertLess(values["mating_optimized"], values["shaper_trochoid"])
        self.assertLess(values["shaper_trochoid"], values["rack_trochoid"])

    def test_shaper_tends_to_rack_for_a_large_cutter(self):
        base = make_params(method="shaper_trochoid")
        previous = 0.0
        for teeth in (12, 50, 1000):
            params = replace(base, shaper_cutter=ShaperCutterParameters(teeth=teeth))
            report = gear_core.generate_gear_pair(params).gear1.root_strength
            self.assertGreater(report.product, previous)
            previous = report.product
        self.assertAlmostEqual(previous, report.rack_product, delta=0.01 * report.rack_product)

    def test_mating_fallback_reports_the_rack_fillet(self):
        result = gear_core.generate_gear_pair(make_params(x1=0.0, method="mating_optimized"))
        self.assertIsNone(result.gear1.fillet_info)
        self.assertEqual(result.gear1.root_strength.method, "rack_trochoid")
        self.assertIsNotNone(result.gear1.root_strength.product)

    def test_internal_pair(self):
        result = gear_core.generate_gear_pair(
            make_params(20, 0.0, -60, 0.0, method="shaper_trochoid"))
        pinion, ring = result.gear1.root_strength, result.gear2.root_strength
        self.assertEqual(pinion.method, "shaper_trochoid")
        self.assertLess(pinion.product, pinion.rack_product)
        self.assertIsNone(ring.product)
        self.assertIn("internal gear", ring.note)
        self.assertIn("not estimated", ring.lines(1.0)[0])

    def test_load_point_is_the_outer_point_of_single_tooth_contact(self):
        params = make_params(method="rack_trochoid")
        result = gear_core.generate_gear_pair(params)
        report = result.gear1.root_strength
        # SAP (from the mate's drawn involute end) + one base pitch along the line of action.
        rb1, rb2 = 9 * np.cos(np.radians(20)), 18 * np.cos(np.radians(20))
        a = abs(result.analysis.center_distance)
        alpha_w = np.arccos((rb1 + rb2) / a)
        mate_end = result.gear2.profile.involute_radii[1]
        roll = a * np.sin(alpha_w) - np.sqrt(mate_end ** 2 - rb2 ** 2) + np.pi * np.cos(np.radians(20))
        self.assertAlmostEqual(report.load_diameter, 2 * np.hypot(rb1, roll), places=9)


class Outputs(unittest.TestCase):
    def test_headless_text_and_record(self):
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
                code = fgpg_main.run_headless_mode(tmp, name="run", fillet_method="shaper_trochoid")
            self.assertEqual(code, 0, out.getvalue())
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
                results = json.load(handle)["results"]
        text = out.getvalue()
        self.assertIn("Root strength (Gear 1): Y_F*Y_S = ", text)
        self.assertIn("shaper-cutter fillet", text)
        for key in ("gear1_root_strength", "gear2_root_strength"):
            record = results[key]
            self.assertEqual(record["fillet_method"], "shaper_trochoid")
            self.assertAlmostEqual(record["YF_YS"], record["YF"] * record["YS"])
            self.assertLess(record["YF_YS"], record["YF_YS_rack_fillet"])
        self.assertNotIn("gear1_fillet", results)


if __name__ == "__main__":
    unittest.main()
