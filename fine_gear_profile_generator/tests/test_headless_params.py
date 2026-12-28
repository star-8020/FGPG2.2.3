"""Headless runs from a parameter file or a result record (issue #17)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from unittest import mock

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.utils import config_manager

# A parameter file as the GUI's Save writes it: every value is a string.
GUI_FILE = {
    "module_m": "2.0", "teeth_number_z": "13", "pressure_angle_alpha": "20",
    "offset_factor_x": "0.3", "backlash_factor_b": "0.05", "addendum_factor_a": "1.0",
    "dedendum_factor_d": "1.25", "hob_edge_radius_c": "0.25", "tooth_edge_radius_e": "0.1",
    "teeth_number_z2": "-41", "offset_factor_x2": "0.0", "x_0": "0", "y_0": "0",
    "seg_involute": "15", "seg_edge_r": "15", "seg_root_r": "15",
    "root_fillet_method": "shaper_trochoid", "root_fillet_method_2": "rack_trochoid",
    "tip_shortening": "off", "shaper_n0": "30", "shaper_tip_radius_factor": "",
    "shaper_protuberance_factor": "0.0", "shaper_profile_shift_x0": "0.0",
    "pin_diameter_1": "3.5", "pin_diameter_2": "",
}


def run(tmp, *args, **kwargs):
    out = io.StringIO()
    with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out):
        code = fgpg_main.run_headless_mode(tmp, *args, **kwargs)
    return code, out.getvalue()


def record(tmp, name):
    with open(os.path.join(tmp, name + ".json"), encoding="utf-8") as handle:
        return json.load(handle)


class TestHeadlessParamsFile(unittest.TestCase):
    def test_gui_parameter_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pair.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(GUI_FILE, handle)
            code, out = run(tmp, name="run", params_file=path)
            self.assertEqual(code, 0, out)
            inputs = record(tmp, "run")["inputs"]
            self.assertEqual(inputs["module_m"], 2.0)
            self.assertEqual(inputs["teeth_number_z"], 13)
            self.assertEqual(inputs["teeth_number_z2"], -41)
            self.assertEqual(inputs["root_fillet_method"], "shaper_trochoid")
            self.assertEqual(inputs["root_fillet_method_2"], "rack_trochoid")
            self.assertEqual(inputs["shaper_n0"], 30)
            # The pin diameter of the file is used and written back.
            self.assertEqual(inputs["pin_diameter_1"], 3.5)
            self.assertEqual(inputs["pin_diameter_2"], "")
            self.assertIn("internal pair", out)

    def test_result_record_reruns_to_the_same_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pair.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(GUI_FILE, handle)
            self.assertEqual(run(tmp, name="first", params_file=path)[0], 0)
            code, out = run(tmp, name="again", params_file=os.path.join(tmp, "first.json"))
            self.assertEqual(code, 0, out)
            first, again = record(tmp, "first"), record(tmp, "again")
            self.assertEqual(first["inputs"], again["inputs"])
            self.assertEqual(first["results"], again["results"])

    def test_missing_values_come_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "partial.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"teeth_number_z": 21}, handle)
            self.assertEqual(run(tmp, name="run", params_file=path)[0], 0)
            inputs = record(tmp, "run")["inputs"]
            defaults = config_manager.get_default_gear_pair_parameters(
                config_manager.load_app_config())
            self.assertEqual(inputs["teeth_number_z"], 21)
            self.assertEqual(inputs["teeth_number_z2"], defaults.driven.teeth)
            self.assertEqual(inputs["module_m"], defaults.module)

    def test_command_line_overrides_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "pair.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(GUI_FILE, handle)
            out = io.StringIO()
            with mock.patch("sys.stdout", out), mock.patch("sys.stderr", out), \
                    self.assertRaises(SystemExit) as exit_info:
                fgpg_main.main(["--headless", "--output-dir", tmp, "--name", "cli",
                                "--params", path, "--z1", "15", "--x2", "-0.1",
                                "--module", "1.5", "--fillet-method", "rack_trochoid",
                                "--pin-diameter", "2.5"])
            self.assertEqual(exit_info.exception.code, 0, out.getvalue())
            inputs = record(tmp, "cli")["inputs"]
            self.assertEqual(inputs["teeth_number_z"], 15)
            self.assertEqual(inputs["teeth_number_z2"], -41)
            self.assertEqual(inputs["offset_factor_x2"], -0.1)
            self.assertEqual(inputs["module_m"], 1.5)
            self.assertEqual(inputs["root_fillet_method"], "rack_trochoid")
            self.assertEqual(inputs["pin_diameter_1"], 2.5)

    def test_file_values_that_need_the_command_line(self):
        # The file alone is not enough (flank line modifications need a face width): it is
        # checked together with the command line (issue #128), and still checked.
        mods = {"gear1": {"both": {"C_beta": 0.02}}}
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "crown.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"flank_line_modifications": mods}, handle)
            code, out = run(tmp, name="run", params_file=path, overrides={"face_width": 16.0})
            self.assertEqual(code, 0, out)
            inputs = record(tmp, "run")["inputs"]
            self.assertEqual(inputs["face_width"], 16.0)
            self.assertEqual(inputs["flank_line_modifications"]["gear1"]["left"]["C_beta"], 0.02)
            code, out = run(tmp, name="alone", params_file=path)
            self.assertEqual(code, 1)
            self.assertIn("need the face width", out)
            code, out = run(tmp, name="wrong", params_file=path, overrides={"face_width": 16.0, "module": -1.0})
            self.assertEqual(code, 1)
            self.assertIn("Module must be positive", out)

    def test_direct_options_without_a_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, name="run", overrides={"z1": 20, "z2": 50, "x1": 0.1})
            self.assertEqual(code, 0, out)
            inputs = record(tmp, "run")["inputs"]
            self.assertEqual((inputs["teeth_number_z"], inputs["teeth_number_z2"]), (20, 50))
            self.assertEqual(inputs["offset_factor_x"], 0.1)

    def test_bad_files_give_exit_code_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_json = os.path.join(tmp, "bad.json")
            with open(bad_json, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            bad_value = os.path.join(tmp, "bad_value.json")
            with open(bad_value, "w", encoding="utf-8") as handle:
                json.dump({"teeth_number_z": 2}, handle)
            for path, message in ((os.path.join(tmp, "missing.json"), "File not found"),
                                  (bad_json, "not a valid JSON"),
                                  (bad_value, "too small")):
                with self.subTest(path=os.path.basename(path)):
                    code, out = run(tmp, name="run", params_file=path)
                    self.assertEqual(code, 1)
                    self.assertIn(message, out)
            self.assertFalse(os.path.exists(os.path.join(tmp, "run.json")))

    def test_invalid_direct_option(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, name="run", overrides={"z1": 1})
            self.assertEqual(code, 1)
            self.assertIn("too small", out)


if __name__ == "__main__":
    unittest.main()
