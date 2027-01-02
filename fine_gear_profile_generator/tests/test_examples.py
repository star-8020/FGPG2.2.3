"""The example files and the commands shown with them and at the end of ``--help`` run as they are written."""

import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import pytest

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters
from fine_gear_profile_generator.core.models import FILLET_METHODS
from fine_gear_profile_generator.core.options import options_of
from fine_gear_profile_generator.core.planetary import PlanetaryParameters
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.utils import config_manager

ROOT = os.path.dirname(config_manager.get_config_path())
FOLDER = os.path.join(ROOT, "examples")
COMMAND = "python -m fine_gear_profile_generator.main "


def read(name):
    with open(os.path.join(FOLDER, name), encoding="utf-8") as handle:
        return handle.read()


def commands(text):
    """The arguments of each command in ``text``, by a name made of what tells them apart."""

    found = {}
    for line in text.splitlines():
        if line.strip().startswith(COMMAND):
            args = line.strip()[len(COMMAND):].split()
            file = args[args.index("--params") + 1] if "--params" in args else ""
            name = "_".join([os.path.splitext(os.path.basename(file))[0],
                             *(a.strip("-").replace("-", "_") for a in args[1:] if a.startswith("--") and a != "--params")])
            found[name.strip("_")] = args
    return found


# Empty where the package is installed without the repository.
NAMES = sorted(n for n in os.listdir(FOLDER) if n.endswith(".json")) if os.path.isdir(FOLDER) else []
COMMANDS = {**commands(main.HELP_EXAMPLES), **commands(read("README.md"))} if NAMES else {}
SOLIDS = [name for name, args in COMMANDS.items() if "--step" in args]


def run(args, folder):
    """Exit code and printed text of ``args`` with the output in ``folder`` and the example file wherever pytest runs."""

    args = [os.path.join(ROOT, a) if a.startswith("examples/") else a for a in args]
    out = StringIO()
    try:
        with redirect_stdout(out), redirect_stderr(out):
            main.main([*args, "--output-dir", folder, "--name", "x"])
    except SystemExit as stop:
        return stop.code, out.getvalue()
    raise AssertionError("main() did not exit")


def check(test, args, *endings):
    """``args`` run without an error or a warning and write these files."""

    with tempfile.TemporaryDirectory() as folder:
        code, out = run(args, folder)
        test.assertEqual(code, 0, out)
        test.assertNotIn("Warning", out)
        written = os.listdir(folder)
        for ending in (".dxf", ".png", *endings):
            test.assertIn("x" + ending, written)


@unittest.skipUnless(NAMES, "the examples are in the repository, not in the installed package")
@split_cases
class ExampleTests(unittest.TestCase):

    @for_cases(*COMMANDS)
    def test_command(self, case):
        """Every command, without the solids."""

        args = COMMANDS[case]
        if "--step" in args:
            args = [a for a in args if a != "--step"]
        if "--step-tolerance" in args:
            k = args.index("--step-tolerance")
            args = args[:k] + args[k + 2:]
        check(self, args, *(["_tools.txt"] if "--tool-shapes" in args else []))

    def test_every_file_is_shown_and_used(self):
        text = read("README.md")
        shown = re.findall(r"^\| \[`([\w.]+)`\]\(([\w.]+)\)", text, re.MULTILINE)
        self.assertEqual(sorted(a for a, _ in shown), NAMES)
        self.assertTrue(all(a == b for a, b in shown))
        for name in NAMES:
            self.assertIn(f"--params examples/{name}", text)

    def test_files_hold_known_inputs_only(self):
        """A name that FGPG doesn't know would be ignored without a word."""

        known = {key for key in config_manager.FALLBACK_DEFAULTS if key != "working_directory"}
        known |= {"shaper_" + key for key in config_manager.SHAPER_FALLBACK_DEFAULTS}
        known |= set(config_manager.rack_inputs(config_manager.rack_parameters({})))
        known |= {"planetary", "cycloid"} | {one.key for cls in (PlanetaryParameters, CycloidalParameters)
                                             for one in options_of(cls)}
        for name in NAMES:
            with self.subTest(file=name):
                values = json.loads(read(name))
                self.assertEqual(set(values) - known, set())
                self.assertIn(values.get("root_fillet_method", "rack_trochoid"), FILLET_METHODS)


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(NAMES and (cad.available() or os.environ.get("FGPG_REQUIRE_CAD")), cad.INSTALL_HINT)
@split_cases
class ExampleSolidTests(unittest.TestCase):

    @for_cases(*SOLIDS)
    def test_command(self, case):
        """The commands that write solids, as they are."""

        part = "_sun" if "planetary" in case else "_disc1" if "cycloidal" in case else "_gear1"
        check(self, COMMANDS[case], ".step", part + ".step")


class HelpTests(unittest.TestCase):

    def test_every_option_is_in_a_group_with_a_subject(self):
        parser = main.build_parser()
        plain = {parser._positionals.title, parser._optionals.title}
        for group in parser._action_groups:
            flags = [flag for action in group._group_actions for flag in action.option_strings]
            if group.title in plain:
                self.assertEqual([f for f in flags if f not in ("-h", "--help")], [])
            else:
                self.assertGreater(len(flags), 1, group.title)

    def test_help_shows_the_examples_line_by_line(self):
        shown = main.build_parser().format_help().splitlines()
        for line in main.HELP_EXAMPLES.splitlines():
            self.assertIn(line, shown)


if __name__ == "__main__":
    unittest.main()
