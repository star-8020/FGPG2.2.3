"""Notes that only inform are not printed, coloured or recorded as warnings (issue #118)."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core import gear_core, inspection
from fine_gear_profile_generator.core.models import InfoNote, labelled_notes, warning_notes
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils.config_manager import get_default_gear_pair_parameters

BASE = with_counts(get_default_gear_pair_parameters())
MATING = replace(BASE, root_fillet_method="mating_optimized")


class KindTests(unittest.TestCase):

    def test_plain_text_is_a_warning(self):
        notes = [InfoNote("fits"), "does not fit"]
        self.assertEqual(warning_notes(notes), ["does not fit"])
        self.assertEqual(labelled_notes(notes), [("Note", "fits"), ("Warning", "does not fit")])
        self.assertEqual(json.loads(json.dumps(notes)), ["fits", "does not fit"])

    def kinds(self, params, gear="gear1"):
        return labelled_notes(getattr(gear_core.generate_gear_pair(params), gear).notes)

    def check(self, params, texts, gear="gear1"):
        """Each of ``texts`` (part of a note -> its kind) is there with that kind."""
        found = self.kinds(params, gear)
        for text, kind in texts.items():
            with self.subTest(text):
                self.assertEqual({k for k, note in found if text in note}, {kind}, found)

    def test_end_mill_spur(self):
        self.check(replace(MATING, mating_tool_radius=0.3), {
            "fits the end mill": "Note", "end mill access": "Note", "largest neck": "Note"})
        self.check(replace(MATING, mating_tool_radius=0.3, mating_tool_scallop=0.01), {
            "end mill path": "Note", "step-over": "Note"})
        self.check(replace(MATING, mating_tool_radius=2.0), {"cannot cut it": "Warning"})
        # A neck too wide for the space, tilted or not.
        self.check(replace(MATING, mating_tool_radius=0.3, mating_tool_neck=2.5), {
            "fits the end mill": "Note", "end mill access": "Warning", "largest neck": "Note"})

    def test_end_mill_helical(self):
        helical = replace(MATING, helix_angle_deg=20.0, face_width=10.0, mating_tool_radius=0.3)
        self.check(helical, {"fits the end mill": "Note", "end mill access": "Note"})
        self.check(replace(helical, mating_tool_neck=2.5), {"end mill access": "Warning"})
        # Entered from the face, a helical space lets the neck only so deep.
        self.check(replace(helical, face_width=40.0, mating_tool_entry="axial"), {
            "end mill access": "Warning", "cannot be cut from the faces": "Warning"})

    def test_values_and_problems_of_the_tooth(self):
        self.check(replace(BASE, tip_chamfer_height=0.05), {"tip chamfer h_K": "Note"})
        self.check(replace(BASE, tip_relief=0.01, tip_relief_diameter=19.5), {"tip relief C_alpha_a": "Note"})
        self.check(replace(BASE, hob_protuberance=0.03), {"protuberance hob undercut": "Note"})
        self.check(replace(BASE, driver=replace(BASE.driver, teeth=8, profile_shift=0.9)), {
            "Tooth tip is pointed": "Warning"})
        self.check(replace(BASE, hob_edge_radius=0.8), {"Hob edge radius too large": "Warning"})
        ring = replace(BASE, driven=replace(BASE.driven, teeth=-60))
        self.check(ring, {"approximation": "Warning"}, gear="gear2")

    def test_inspection(self):
        params = replace(BASE, helix_angle_deg=20.0, face_width=1.0)
        dims = inspection.inspect_gear_pair(params, gear_core.generate_gear_pair(params))[0]
        kinds = dict((note.split(":")[0].split(" over ")[0], kind) for kind, note in labelled_notes(dims.notes))
        self.assertEqual(kinds, {"Helical gear": "Note", "Span": "Warning"})
        self.assertEqual(len(dims.to_dict()["warnings"]), 1)
        self.assertEqual(len(dims.to_dict()["notes"]), 2)


class OutputTests(unittest.TestCase):

    def run_with(self, tmp, *args):
        out = StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            main.main(["--headless", "--fillet-method", "mating_optimized", "--output-dir", tmp, "--name", "pair", *args])
        self.assertEqual(stop.exception.code, 0)
        with open(os.path.join(tmp, "pair.json"), encoding="utf-8") as handle:
            return out.getvalue(), json.load(handle)["results"]

    def test_passes_are_notes(self):
        with tempfile.TemporaryDirectory() as tmp:
            text, record = self.run_with(tmp, "--tool-radius", "0.3")
        self.assertNotIn("Warning", text)
        self.assertIn("Note (Gear 1): Gear 1: the fillet", text)
        self.assertEqual(record["gear1_warnings"], [])
        self.assertTrue(any("fits the end mill" in note for note in record["gear1_notes"]))

    def test_problems_are_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            text, record = self.run_with(tmp, "--tool-radius", "2")
        self.assertIn("Warning (Gear 1): Gear 1: the end mill r_T = 2.0000 mm is larger", text)
        self.assertEqual(record["gear1_warnings"], record["gear1_notes"])


if __name__ == "__main__":
    unittest.main()
