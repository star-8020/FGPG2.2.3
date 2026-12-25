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

    def test_cad_extra_matches_requirements_cad_txt(self):
        # install_windows.bat installs the optional 3D layer from requirements-cad.txt,
        # pip from the "cad" extra; cad/__init__.py names the same OCP release.
        from fine_gear_profile_generator import cad

        lines = (ROOT / "fine_gear_profile_generator" / "requirements-cad.txt").read_text().splitlines()
        required = [line.strip() for line in lines if line.strip() and not line.startswith("#")]
        extra = [spec.split(";")[0].strip() for spec in self.project["optional-dependencies"]["cad"]]
        self.assertEqual(extra, required)
        self.assertEqual(required, [f"cadquery-ocp=={cad.OCP_VERSION}"])

    def test_windows_installer_targets_a_python_with_the_cad_layer(self):
        # OCP has wheels up to Python 3.14, so the installer installs 3.14.
        bat = (ROOT / "install_windows.bat").read_text()
        self.assertIn('set "TARGET=3.14"', bat)
        self.assertIn("requirements-cad.txt", bat)
        cad_spec = self.project["optional-dependencies"]["cad"][0]
        self.assertIn("python_version < '3.15'", cad_spec)

    def test_licence(self):
        self.assertEqual(self.project["license"], "GPL-3.0-only")
        for name in self.project["license-files"]:
            self.assertTrue((ROOT / name).is_file(), name)
        lines = (ROOT / "LICENSE").read_text(encoding="utf-8").split()
        self.assertEqual(" ".join(lines[:9]), "GNU GENERAL PUBLIC LICENSE Version 3, 29 June 2007")
        self.assertIn("https://github.com/dymaxionkim/FGPG2", (ROOT / "NOTICE").read_text(encoding="utf-8"))

    def test_entry_point_and_version(self):
        self.assertEqual(self.project["scripts"]["fgpg"], "fine_gear_profile_generator.main:main")
        self.assertEqual(self.project["requires-python"], ">=3.12")
        self.assertRegex(fine_gear_profile_generator.__version__, r"^\d+\.\d+\.\d+$")


if __name__ == "__main__":
    unittest.main()
