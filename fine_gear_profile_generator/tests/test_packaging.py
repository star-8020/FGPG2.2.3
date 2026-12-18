"""pyproject.toml stays in step with requirements.txt and the package version."""

import tomllib
import unittest
from pathlib import Path

import fine_gear_profile_generator

ROOT = Path(__file__).resolve().parents[2]


class TestPackaging(unittest.TestCase):

    def setUp(self):
        pyproject = ROOT / "pyproject.toml"
        if not pyproject.exists():  # pragma: no cover - installed without the sources
            self.skipTest("pyproject.toml is not next to the package")
        with open(pyproject, "rb") as fh:
            self.project = tomllib.load(fh)["project"]

    def test_dependencies_match_requirements_txt(self):
        # install_windows.bat installs from requirements.txt, pip from pyproject.toml.
        lines = (ROOT / "fine_gear_profile_generator" / "requirements.txt").read_text().splitlines()
        required = sorted(line.strip() for line in lines if line.strip() and not line.startswith("#"))
        self.assertEqual(sorted(self.project["dependencies"]), required)

    def test_entry_point_and_version(self):
        self.assertEqual(self.project["scripts"]["fgpg"], "fine_gear_profile_generator.main:main")
        self.assertEqual(self.project["requires-python"], ">=3.12")
        self.assertRegex(fine_gear_profile_generator.__version__, r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
