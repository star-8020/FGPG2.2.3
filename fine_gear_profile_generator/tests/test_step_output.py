"""STEP output from the command line (--step, io.step_exporter, issue #42)."""

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator import main as fgpg_main


def _run(out, **kwargs):
    buffer, errors = io.StringIO(), io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(errors):
        code = fgpg_main.run_headless_mode(output_dir=out, name="g", step=True, **kwargs)
    return code, buffer.getvalue(), errors.getvalue()


class WithoutLayerTests(unittest.TestCase):

    def test_missing_layer_is_an_error_before_any_file(self):
        with tempfile.TemporaryDirectory() as out, \
                mock.patch.object(fgpg_main.step_exporter, "available", return_value=False):
            code, _, errors = _run(out, overrides={"face_width": 10.0})
            self.assertEqual(code, 1)
            self.assertIn('pip install -e ".[cad]"', errors)
            self.assertEqual(os.listdir(out), [])

    def test_option(self):
        with mock.patch.object(fgpg_main, "run_headless_mode", return_value=0) as run, \
                self.assertRaises(SystemExit):
            fgpg_main.main(["--headless", "--step", "--face-width", "10"])
        self.assertTrue(run.call_args.args[10])
        self.assertEqual(run.call_args.args[7]["face_width"], 10.0)


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class HeadlessStepTests(unittest.TestCase):

    def test_writes_the_step_files(self):
        from fine_gear_profile_generator.cad import validation

        with tempfile.TemporaryDirectory() as out:
            code, text, errors = _run(out, overrides={"face_width": 10.0, "helix_angle": 15.0, "bore": 8.0})
            self.assertEqual(code, 0, errors)
            for name in ("g.step", "g_gear1.step", "g_gear2.step"):
                self.assertIn(f"Wrote {os.path.join(out, name)}", text)
                self.assertEqual(validation.step_unit(os.path.join(out, name)), "mm")
            with open(os.path.join(out, "g.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["files"]["step"],
                                 ["g.step", "g_gear1.step", "g_gear2.step"])
            report = validation.check_shape(validation.read_step(os.path.join(out, "g.step")))
            self.assertEqual(report.solids, 2)
            self.assertTrue(report.valid)

    def test_needs_the_face_width(self):
        with tempfile.TemporaryDirectory() as out:
            code, _, errors = _run(out, overrides={"face_width": 0.0})
            self.assertEqual(code, 1)
            self.assertIn("needs its face width", errors)
