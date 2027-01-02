"""The mating-optimised root of a pinion that meshes with a rack (core.rack_fit), and the pinion's cutting tools.

The drawing is read again and rolled with code of its own: the rack tooth, nearer by the allowance and laid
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

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core.models import GearSpec
from fine_gear_profile_generator.core.rack import RackParameters, make_rack_pair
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
            # The record gives the same pinion again.
            code, text = self.run_main("--output-dir", folder, "--params", os.path.join(folder, "a.json"), "--name", "b")
            self.assertEqual(code, 0, text)
            with open(os.path.join(folder, "b.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["pinion_fillet"], record["pinion_fillet"])


if __name__ == "__main__":
    unittest.main()
