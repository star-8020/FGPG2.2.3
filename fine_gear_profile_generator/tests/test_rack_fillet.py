"""The mating-optimised roots of a pinion and its rack (core.rack_fit), and the pinion's cutting tools.

The drawing is read again and rolled with code of its own: the other tooth, nearer by the allowance and laid
against one flank, must clear the whole root and come up to it.
"""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core.models import GearSpec, parse_flank_lines
from fine_gear_profile_generator.core.rack import RackParameters, chain_gap, make_rack_pair
from fine_gear_profile_generator.io import rack_exporter
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.tests.test_rack import given, read_layer
from fine_gear_profile_generator.tests.test_tool_shapes import Region, turned

MATING = {"root_fillet_method": "mating_optimized", "module": 2.0}
CASES = {
    "spur": (given(20, 0.2, **MATING), {}),
    "helical": (given(17, 0.3, helix_angle_deg=25.0, face_width=10.0, **MATING), {}),
    "small pinion": (given(12, 0.5, mating_allowance=0.02, **MATING), {}),
    "large pinion": (given(60, 0.0, **MATING), {}),
    "modified": (given(22, 0.1, profile_crowning=0.01, tip_relief=0.02, tip_relief_diameter=47.0,
                       **MATING),
                 {"tip_relief": 0.02, "tip_relief_start": 0.8, "profile_crowning": 0.01}),
    "large allowance": (given(22, 0.1, profile_crowning=0.01, mating_allowance=0.1, **MATING), {}),
    "chamfered rack": (given(21, 0.3, driven_tip_chamfer_height=0.3, face_width=8.0, **MATING), {}),
}


@split_cases
class RackFilletTests(unittest.TestCase):

    def drawn(self, pair):
        """The pinion and the rack of the DXF file, the pinion about the origin."""

        with tempfile.TemporaryDirectory() as folder:
            path = rack_exporter.export_mesh_dxf(pair, os.path.join(folder, "a.dxf"))
            return np.vstack(read_layer(path, "GEAR_1")), read_layer(path, "RACK")

    @for_cases(*CASES)
    def test_the_rack_clears_the_root_and_comes_up_to_it(self, case):
        params, extra = CASES[case]
        pair = make_rack_pair(params, RackParameters(teeth=5, **extra))
        self.assertEqual(pair.warnings, [])
        info = pair.pinion.fillet_info
        self.assertIsNotNone(info)
        m, beta = params.module, np.radians(params.helix_angle_deg)
        r, pitch = 0.5 * m * params.driver.teeth / np.cos(beta), np.pi * m / np.cos(beta)
        pinion, curves = self.drawn(pair)
        # The rack tooth on the line of centres, and its half width over the height.
        tooth = np.vstack([c for c in curves if np.abs(c[:, 0]).max() < 0.5 * pitch + 1e-6])
        tooth = tooth[np.lexsort((-tooth[:, 1] * np.sign(-tooth[:, 0]), tooth[:, 0]))]
        region, right = Region(tooth, step=0.02), tooth[tooth[:, 0] >= 0]
        space = pinion[np.abs(np.arctan2(pinion[:, 0], -pinion[:, 1])) < np.pi / params.driver.teeth]
        root = space[np.hypot(*space.T) < 0.5 * info.form_diameter + 1e-9][::2]
        self.assertAlmostEqual(2 * float(np.hypot(*pinion.T).min()), info.root_diameter, delta=5e-4)
        allowance = params.mating_allowance * m
        limited = 0
        for side in (1.0, -1.0):        # the rack against either flank
            deepest = -np.inf
            for turn in np.linspace(-1.3, 1.3, 401) * np.pi / params.driver.teeth:
                # The rack stands still; the pinion is nearer to it by the allowance.
                x, y = (turned(pinion, turn) - [r * turn, allowance]).T
                x, y = x[y < tooth[:, 1].max()], y[y < tooth[:, 1].max()]
                x = side * ((x + 0.5 * pitch) % pitch - 0.5 * pitch)
                play = np.min(np.where(x >= 0, x, x + pitch) - np.interp(-y, -right[:, 1], right[:, 0]))
                at = turned(root, turn) - [r * turn + side * play, allowance]
                deepest = max(deepest, float(region.depth(at).max()))
            self.assertLess(deepest, 2.5e-4)
            if info.form_diameter < info.sap_diameter_min - 1e-6:   # else the start of contact is the limit
                self.assertGreater(deepest, -2.5e-3)
                limited += 1
        self.assertEqual(limited, 0 if case == "modified" else 2)

    def test_limit_of_a_gear_pair(self):
        """A gear 2 with very many teeth is a rack."""

        params = given(18, 0.2, **MATING)
        rack = make_rack_pair(params).pinion.fillet_info
        found = []
        for teeth in (200, 2000):
            gear = gear_core.generate_gear_pair(replace(params, driven=GearSpec(teeth, 0.0))).gear1.fillet_info
            found.append([gear.fillet_radius - rack.fillet_radius, gear.form_diameter - rack.form_diameter,
                          gear.sap_diameter - rack.sap_diameter, gear.root_diameter - rack.root_diameter])
        found = np.abs(found)
        self.assertLess(found[1].max(), 5e-3)
        np.testing.assert_allclose(found[0] / found[1], 10.0, rtol=0.15)     # it falls with 1 / z2

    def test_no_arc_that_clears(self):
        pair = make_rack_pair(given(9, -0.2, **MATING))
        self.assertIsNone(pair.pinion.fillet_info)
        self.assertTrue(any("The rack fillet is used" in note for note in pair.pinion.notes))

    def test_allowance_without_backlash(self):
        with self.assertRaisesRegex(ValueError, "jam"):
            make_rack_pair(given(20, 0.2, backlash_factor=0.0, mating_allowance=0.1, **MATING))


ROOT = {"root_method": "mating_optimized"}
PLAIN = {"module": 2.0, "root_fillet_method": "rack_trochoid"}
RACK_CASES = {
    "spur": (given(18, 0.2, **PLAIN), {}),
    "helical": (given(17, 0.3, helix_angle_deg=25.0, face_width=10.0, **PLAIN), {}),
    "large pinion": (given(80, 0.0, **PLAIN), {}),
    "large shift": (given(18, 0.8, **PLAIN), {}),
    "both roots": (given(20, 0.2, **MATING), {}),
    "shallow root line": (given(30, 0.0, driven_dedendum_factor=1.1, **PLAIN), {}),
    "chamfered pinion": (given(25, 0.1, tip_chamfer_height=0.3, face_width=8.0, **PLAIN), {}),
    "modified": (given(22, 0.1, profile_crowning=0.01, tip_relief=0.02, tip_relief_diameter=47.0, **MATING),
                 {"tip_relief": 0.02, "tip_relief_start": 0.8, "root_relief": 0.015, "root_relief_start": -1.0,
                  "profile_crowning": 0.01}),
    "modified helical": (given(19, 0.25, helix_angle_deg=20.0, face_width=10.0, tip_relief=0.03,
                               tip_relief_diameter=44.0, **MATING),
                         {"root_relief": 0.02, "root_relief_start": -1.2, "profile_slope": 0.01}),
}


@split_cases
class RackRootTests(unittest.TestCase):
    """The rack's own root against the path of the pinion's tip."""

    drawn = RackFilletTests.drawn

    @for_cases(*RACK_CASES)
    def test_the_pinion_clears_the_root_and_comes_up_to_it(self, case):
        params, extra = RACK_CASES[case]
        pair = make_rack_pair(params, RackParameters(teeth=5, **ROOT, **extra))
        fit = pair.root_fit
        self.assertIsNotNone(fit, pair.warnings)
        self.assertEqual(fit.full, case != "shallow root line")
        m, z, beta = params.module, params.driver.teeth, np.radians(params.helix_angle_deg)
        r, pitch = 0.5 * m * z / np.cos(beta), np.pi * m / np.cos(beta)
        pinion, curves = self.drawn(pair)
        tooth = np.vstack([c for c in curves if np.abs(c[:, 0]).max() < 0.5 * pitch + 1e-6])
        right = tooth[tooth[:, 0] >= 0]
        right = right[np.argsort(-right[:, 1])]
        # The datum line of the drawing, below the pinion's centre; heights of the rack from it.
        datum = -(r + params.driver.profile_shift * m)
        self.assertAlmostEqual(right[:, 1].min() - datum, fit.bottom, delta=5e-4)
        allowance = params.mating_allowance * m
        tree, first = cKDTree(right), int(np.argmax(right[:, 1] < datum + fit.low - 1e-9))
        for side in (1.0, -1.0):        # the pinion against either flank
            low = []
            for turn in np.linspace(-0.5, 0.5, 601) * 2 * np.pi / z:
                x, y = (turned(pinion, turn) - [r * turn, allowance]).T
                on = y < right[:, 1].max()
                x, y = side * ((x[on] + 0.5 * pitch) % pitch - 0.5 * pitch), y[on]
                x = np.where(x >= 0, x, x + pitch)
                flank = y > datum + fit.low
                x = x - np.min(x[flank] - np.interp(-y[flank], -right[:, 1], right[:, 0]))
                low.append(np.column_stack([x, y])[y < datum + fit.low + 0.3 * m])
            low = np.vstack(low)
            # Signed distance of the points that are nearest to the root: the pinion is above it.
            at = tree.query(low)[1]
            inside = (at > first) & (at < len(right) - 1)
            t, v = right[at[inside] + 1] - right[at[inside] - 1], (low - right[at])[inside]
            nearest = float(np.min((t[:, 0] * v[:, 1] - t[:, 1] * v[:, 0]) / np.hypot(*t.T)))
            self.assertGreater(nearest, -2.5e-4)
            if fit.low < fit.contact_end[1] - 1e-6:     # else the contact with the pinion is the limit
                self.assertLess(nearest, 1.5e-3)

    def test_limit_of_a_gear_pair(self):
        """A gear 2 with very many teeth is a rack."""

        params = given(18, 0.2, **PLAIN)
        rack = make_rack_pair(params, RackParameters(**ROOT)).root_fit
        found = []
        for teeth in (100, 400):
            gear = gear_core.generate_gear_pair(replace(
                params, driven=GearSpec(teeth, 0.0), driven_fillet_method="mating_optimized")).gear2.fillet_info
            found.append(gear.fillet_radius - rack.radius)
        self.assertAlmostEqual(0.5 * gear.root_diameter - teeth, rack.bottom, delta=3e-4)
        self.assertLess(found[1], 7e-3)
        self.assertAlmostEqual(found[0] / found[1], 4.0, delta=0.2)     # it falls with 1 / z2

    def test_larger_than_the_form_tool_and_only_the_root(self):
        params = given(20, 0.2, **PLAIN)
        plain, fitted = make_rack_pair(params), make_rack_pair(params, RackParameters(**ROOT))
        self.assertGreater(fitted.root_round, 1.2 * plain.root_round)
        self.assertEqual(fitted.height, plain.height)
        self.assertLess(fitted.dedendum, plain.dedendum)
        above = np.linspace(fitted.root_form, plain.addendum - 1e-9, 50)
        (x, y), (u, v) = (np.vstack([c.points for c in pair.half_tooth]).T for pair in (plain, fitted))
        np.testing.assert_allclose(np.interp(-above, -y, x), np.interp(-above, -v, u), atol=1e-12)

    def test_no_arc_that_clears(self):
        """A pinion whose tip goes as deep as the root line."""

        pair = make_rack_pair(given(20, 0.0, driven_dedendum_factor=0.95, **PLAIN), RackParameters(**ROOT))
        self.assertIsNone(pair.root_fit)
        self.assertTrue(any("The root of the form tool is drawn" in note for note in pair.warnings))

    def test_allowance_without_backlash(self):
        with self.assertRaisesRegex(ValueError, "jam"):
            make_rack_pair(given(20, 0.2, backlash_factor=0.0, mating_allowance=0.1, **PLAIN), RackParameters(**ROOT))


LINES = {
    "crowned": {"both": {"C_beta": 0.02}},
    "thicker at one end": {"both": {"C_H_beta": -0.02}},
    "flanks that differ": {"left": {"C_H_beta": 0.03}, "right": {"C_beta": 0.02}},
}
LED = {
    "form tool": (given(20, 0.2, driven_hob_edge_radius=0.9, face_width=20.0, **PLAIN), {}),
    "fitted": (given(20, 0.2, face_width=20.0, helix_angle_deg=20.0, **PLAIN),
               {"root_relief": 0.01, "root_relief_start": -1.0, **ROOT}),
}


@split_cases
class FullRootTests(unittest.TestCase):
    """A full root radius with flank line modifications: one arc over both flanks in each section."""

    def pair(self, case, lines):
        params, extra = LED[case]
        return make_rack_pair(replace(params, flank_lines=parse_flank_lines({"gear2": LINES[lines]})),
                              RackParameters(teeth=3, **extra))

    @for_cases(*LED)
    def test_sections(self, case):
        for lines in LINES:
            pair = self.pair(case, lines)
            for depth in (0.0, 3.0, 10.0, 20.0):
                with self.subTest(lines=lines, depth=depth):
                    row = pair.teeth_at(depth, 0, 1)
                    self.assertLess(chain_gap(row), 1e-10)
                    self.assertNotIn("bottom_land", [c.role for c in row])
                    k = [c.role for c in row].index("root_fillet", len(row) // 4)
                    flank, one, other, after = row[k - 1:k + 3]
                    self.assertEqual((one.role, other.role), ("root_fillet", "root_fillet"))
                    np.testing.assert_allclose(one.arc[:3], other.arc[:3], rtol=0, atol=1e-10)
                    self.assertAlmostEqual(one.arc[1] - one.arc[2], -pair.dedendum, delta=1e-12)
                    for curve, joint in ((flank, -1), (after, 0)):
                        points = curve.sample(20001)
                        along = points[joint] - points[-2 if joint else 1]
                        radial = (points[joint] - np.array(one.arc[:2])) / one.arc[2]
                        self.assertAlmostEqual(float(np.hypot(*radial)), 1.0, delta=1e-9)
                        self.assertLess(abs(radial @ along) / np.hypot(*along), 1e-5)

    @pytest.mark.step
    @unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
    @for_cases(*LED)
    def test_solid(self, case):
        """Lofted teeth: points of the exact root between the sections lie on the solid."""

        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt

        from fine_gear_profile_generator.cad import rack_solid, validation
        for lines in LINES:
            pair = self.pair(case, lines)
            shape = rack_solid.rack_solid(pair)
            _, report, _ = validation.step_round_trip(shape)
            self.assertTrue(report.valid)
            self.assertEqual(report.solids, 1)
            for depth in (2.9, 13.7):
                for curve in [c for c in pair.outline(-depth) if c.role == "root_fillet"][2:4]:
                    for x, y in pair.transverse(curve, 4):
                        point = BRepBuilderAPI_MakeVertex(gp_Pnt(float(x), float(y), -depth)).Vertex()
                        self.assertLess(BRepExtrema_DistShapeShape(shape, point).Value(), 1e-5)


class RackToolTests(unittest.TestCase):

    def run_main(self, *argv):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as raised:
            main.main(["--headless", "--rack", *argv])
        return raised.exception.code, out.getvalue() + err.getvalue()

    def test_tools_of_the_pinion(self):
        with tempfile.TemporaryDirectory() as folder:
            common = ["--output-dir", folder, "--module", "2", "--z1", "20", "--rack-teeth", "4", "--tool-shapes",
                      "--fillet-method", "mating_optimized", "--mating-allowance", "0.03"]
            code, text = self.run_main(*common, "--skiving-teeth", "24", "--name", "a")
            self.assertEqual(code, 0, text)
            self.assertIn("at the axis distance - 0.06 mm", text)
            made = {name for name in os.listdir(folder) if name.startswith("a_")}
            self.assertEqual(made, {"a_rack.dxf", "a_gear1_ball.dxf", "a_gear1_skiving.dxf", "a_tools.txt"})
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["tools"]["gear1"]["skiving"]["teeth"], 24)
            self.assertAlmostEqual(record["tools"]["gear1"]["ball"]["largest_radius_mm"],
                                   record["pinion_fillet"]["fillet_radius_mm"], places=9)
            self.assertNotIn("rack_root", record)
            # The record gives the same pinion again.
            code, text = self.run_main("--output-dir", folder, "--params", os.path.join(folder, "a.json"), "--name", "b")
            self.assertEqual(code, 0, text)
            with open(os.path.join(folder, "b.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["pinion_fillet"], record["pinion_fillet"])

    def test_root_of_the_rack_on_the_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            common = ["--output-dir", folder, "--module", "2", "--z1", "20", "--x1", "0.2", "--rack-teeth", "4"]
            code, text = self.run_main(*common, "--mating-allowance", "0.03", "--name", "a")
            self.assertEqual(code, 1)
            self.assertIn("--rack-fillet-method mating_optimized", text)
            code, text = self.run_main(*common, "--mating-allowance", "0.03", "--rack-fillet-method",
                                       "mating_optimized", "--name", "a")
            self.assertEqual(code, 0, text)
            self.assertIn("full root radius", text)
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["inputs"]["rack_fillet_method"], "mating_optimized")
            self.assertEqual(record["rack_root"]["allowance_mm"], 0.06)
            self.assertAlmostEqual(record["rack"]["rack_root_round_mm"], record["rack_root"]["radius_mm"], places=4)
            self.assertNotIn("pinion_fillet", record)
            code, text = self.run_main("--output-dir", folder, "--params", os.path.join(folder, "a.json"), "--name", "b")
            self.assertEqual(code, 0, text)
            with open(os.path.join(folder, "b.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["rack_root"], record["rack_root"])


if __name__ == "__main__":
    unittest.main()
