"""Cycloidal reducers: the disc against a blank cut by the moving pins, clearance, play, limits, files, solids."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import numpy as np
import pytest

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import outline
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters, Trochoid, make_drive
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases

SMALL = dict(pins=12, pin_circle=90.0, pin_diameter=10.0, eccentricity=2.0)
CASES = {
    "small": SMALL,
    "deep": dict(SMALL, eccentricity=3.0),
    "fine": dict(pins=40, pin_circle=164.0, pin_diameter=7.0, eccentricity=1.5),
    "clearance": dict(SMALL, flank_clearance=0.02, tip_clearance=0.1),
    "odd": dict(pins=11, pin_circle=90.0, pin_diameter=12.0, eccentricity=2.0, flank_clearance=0.02, tip_clearance=0.15),
}


def drive(case):
    return make_drive(CycloidalParameters(**CASES[case]))


def lobe_points(made, count=1500):
    return outline.curve_points(made.lobe, count)


def path_of_a_pin(pins, radius, eccentricity, steps):
    """A pin's centre in the frame of the disc, from the motion alone: the eccentric turns by alpha and carries
    the disc, which turns back by alpha / lobes."""

    lobes = pins - 1
    alpha = np.linspace(-np.pi * 1.6, np.pi * (2 + 1.6), steps)   # a lobe passes in one turn
    pin = np.full(steps, radius, dtype=complex)
    seen = (pin - eccentricity * np.exp(1j * alpha)) * np.exp(1j * alpha / lobes)
    return seen


@split_cases
class DiscTests(unittest.TestCase):

    @for_cases(*CASES)
    def test_disc_is_what_the_pins_leave(self, case):
        """Cut a blank along many rays with the pins the disc is made for, in small steps of the motion."""

        made = drive(case)
        points = lobe_points(made, 400)
        centres = path_of_a_pin(made.pins, made.made_path.radius, made.eccentricity, 120001)
        r = made.made_radius
        angles = np.arctan2(points[:, 1], points[:, 0])
        left = np.full(len(points), np.inf)
        for k, angle in enumerate(angles):
            across = centres * np.exp(-1j * angle)
            hit = (np.abs(across.imag) < r) & (across.real > 0)
            left[k] = np.min(across.real[hit] - np.sqrt(r * r - across.imag[hit] ** 2))
        np.testing.assert_allclose(np.hypot(*points.T), left, atol=3e-4, rtol=0)
        # Near a steep flank a ray is long against the normal distance; the tips and valleys are closer.
        self.assertAlmostEqual(np.hypot(*points.T).max(), left.max(), delta=1e-5)
        self.assertAlmostEqual(np.hypot(*points.T).min(), left.min(), delta=1e-5)

    @for_cases(*CASES)
    def test_clearance_while_it_turns(self, case):
        """Distances of all pins from the drawn outline through the motion: never less than the least clearance, and
        at tips and valleys the one asked for."""

        made = drive(case)
        asked = made.asked
        lobe = lobe_points(made, 3000)
        pins = made.pin_centres()
        nearest = []
        for alpha in np.linspace(0.0, 2 * np.pi / made.pins, 9):
            (x, y), turn = made.disc_place(0, alpha)
            seen = ((pins[:, 0] - x) + 1j * (pins[:, 1] - y)) * np.exp(-1j * turn)
            # Every pin against the lobes beside it: turned back to the first lobe and its neighbours.
            pitch = 2 * np.pi / made.lobes
            at = np.angle(seen) % pitch
            seen = np.abs(seen) * np.exp(1j * at)
            found = np.min([np.abs(seen[:, None] * np.exp(1j * k * pitch) - (lobe[:, 0] + 1j * lobe[:, 1])).min(axis=1)
                            for k in (-1, 0, 1)], axis=0) - made.pin_radius
            np.testing.assert_allclose(found, made.gaps(alpha), atol=2e-4)
            nearest.append(found)
        flank = asked.flank_clearance or 0.0
        tip = flank if asked.tip_clearance is None else asked.tip_clearance
        self.assertAlmostEqual(made.least_gap(), flank, places=9)
        self.assertGreater(np.min(nearest), flank - 2e-4)
        self.assertAlmostEqual(made.pin_circle_radius - made.eccentricity - made.pin_radius - np.hypot(*lobe.T).min(), tip,
                               places=5)
        self.assertAlmostEqual(made.pin_circle_radius + made.eccentricity - made.pin_radius - np.hypot(*lobe.T).max(), tip,
                               places=5)

    @for_cases("clearance", "odd")
    def test_play(self, case):
        """Turned by its play to either side the disc just touches a pin."""

        made = drive(case)
        for alpha in (0.0, 0.2, 1.0):
            play = made.play(alpha)
            low = next(t for t in np.linspace(0.0, play, 2001) if made.gaps(alpha, t).min() < 1e-7)
            high = next(t for t in np.linspace(0.0, play, 2001) if made.gaps(alpha, -t).min() < 1e-7)
            self.assertAlmostEqual(low + high, play, delta=play * 2e-3)
            # To first order: the smallest gap over lever arm, of the pins on one side.
            self.assertGreater(play, 2 * 0.02 / (made.eccentricity * made.pins))


class TrochoidTests(unittest.TestCase):

    def test_curvature_by_differences(self):
        path = Trochoid(12, 45.0, 3.0)
        phi, h = np.linspace(0.01, 0.6, 50), 1e-4
        before, here, after = (path.point(phi + k * h) for k in (-1, 0, 1))
        first, second = (after - before) / (2 * h), (after - 2 * here + before) / h ** 2
        bend = (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / np.hypot(*first.T) ** 3
        np.testing.assert_allclose(path.curvature(np.cos(11 * phi)), bend, rtol=1e-5, atol=1e-6)
        fine = path.curvature(np.linspace(-1, 1, 200001))
        self.assertAlmostEqual(path.smallest_outward_radius(), 1 / fine.max(), places=6)

    def test_height(self):
        path = Trochoid(12, 45.0, 2.0)
        phi = np.linspace(0.0, 1.0, 40)
        for away in (-4.0, -0.01, 0.02):
            height, foot = path.height(path.point(phi, -away), phi + 0.003)
            np.testing.assert_allclose(height, away, atol=1e-10)
            np.testing.assert_allclose(foot, phi, atol=1e-10)


class LimitTests(unittest.TestCase):

    def test_undercut_limit(self):
        """Just below the largest pin the smallest radius of the lobes goes to 0; above it is refused."""

        wide = dict(pins=12, pin_circle=90.0, eccentricity=3.5)
        limit = 2 * Trochoid(12, 45.0, 3.5).smallest_outward_radius()
        self.assertLess(limit, 90.0 * np.sin(np.pi / 12))
        make_drive(CycloidalParameters(**wide, pin_diameter=limit - 0.01))
        with self.assertRaisesRegex(ValueError, f"undercut.*{limit:.4f}"):
            make_drive(CycloidalParameters(**wide, pin_diameter=limit + 0.01))

    def test_refused(self):
        for change, text in (({"eccentricity": 3.76}, "must be below R / N = 3.7500"), ({"pin_diameter": 24.0}, "overlap"),
                             ({"flank_clearance": 0.1, "tip_clearance": 0.02}, "must not be smaller"),
                             ({"flank_clearance": 0.1, "pin_radius_change": 0.02}, "not both"),
                             ({"pins": None}, "number of ring pins"), ({"discs": 4}, "from 1 to 3"),
                             ({"bore": 78.0}, "No material.*bore to valley"),
                             ({"output_pins": 8}, "need the diameter"),
                             ({"output_pins": 8, "output_circle": 70.0, "output_pin_diameter": 8.0}, "No material")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, text):
                make_drive(CycloidalParameters(**{**SMALL, **change}))

    def test_interference_is_told(self):
        made = make_drive(CycloidalParameters(**SMALL, pin_circle_change=0.05))
        self.assertIn("overlaps the ring pins by up to 0.0500 mm", made.warnings[0])


class AssemblyTests(unittest.TestCase):

    def test_discs_fit_the_pins_and_the_output(self):
        """Every disc clears the ring pins, and every output pin touches its hole from inside (no clearance)."""

        made = make_drive(CycloidalParameters(**SMALL, flank_clearance=0.02, discs=3, output_pins=8, output_circle=52.0,
                                              output_pin_diameter=6.0))
        for disc in range(3):
            loop = made.disc_outline(disc).outer
            points = np.vstack([outline.curve_points(seg, 400) for seg in loop])
            for alpha in (0.0, 0.7):
                (x, y), turn = made.disc_place(disc, alpha)
                seen = (points[:, 0] + 1j * points[:, 1]) * np.exp(1j * turn) + x + 1j * y
                pins = made.pin_centres() @ [1, 1j]
                self.assertAlmostEqual(np.abs(seen[:, None] - pins[None]).min() - 5.0, 0.02, delta=2e-3)
                holes = (made.output_centres() @ [1, 1j]) * np.exp(1j * turn) + x + 1j * y
                pins = (made.output_centres() @ [1, 1j]) * np.exp(1j * turn)
                np.testing.assert_allclose(np.abs(holes - pins) + 3.0, made.hole_radius, atol=1e-12)

    def test_same_parts(self):
        """Discs are the same part when a turn by a hole pitch, or turning over, brings their lobes together."""

        for pins, holes, discs, expected in ((11, 6, 2, [0, 1]), (12, 8, 2, [0]), (40, 10, 2, [0]), (13, 8, 2, [0]), (12, 6, 3, [0]),
                                             (12, 8, 3, [0, 1]), (12, 0, 2, [0])):
            extra = dict(output_pins=holes, output_circle=100.0, output_pin_diameter=6.0) if holes else {}
            made = make_drive(CycloidalParameters(pins=pins, pin_circle=180.0, pin_diameter=10.0, eccentricity=2.0,
                                                  discs=discs, **extra))
            with self.subTest(pins=pins, holes=holes, discs=discs):
                self.assertEqual(made.discs_to_make(), expected)
                lobe, count = 2 * np.pi / made.lobes, max(holes, 720)
                for disc in range(discs):
                    turns = [side * made.disc_turn(disc) + 2 * np.pi * j / count for j in range(count) for side in (1, -1)]
                    off = [abs((t - made.disc_turn(k) + lobe / 2) % lobe - lobe / 2) for t in turns for k in expected]
                    if holes:
                        self.assertLess(min(off), 1e-9)

    def test_housing(self):
        made = make_drive(CycloidalParameters(**SMALL))
        loop = made.housing_outline().holes[0]
        self.assertLess(outline.chain_gap(loop, closed=True), 1e-9)
        self.assertEqual([round(made.housing_bore, 9), made.housing_radius], [45.0, 60.0])
        deep = make_drive(CycloidalParameters(**dict(SMALL, eccentricity=3.0)))
        self.assertAlmostEqual(deep.housing_bore, 45 + 2 * 3 - 5 + 0.5)
        self.assertTrue(any("less than half" in note for note in deep.notes))


class RunTests(unittest.TestCase):

    ARGS = ("--cycloid", "--cycloid-pins", "12", "--cycloid-pin-circle", "90", "--cycloid-pin-diameter", "10",
            "--cycloid-eccentricity", "2")

    def run_main(self, folder, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out), self.assertRaises(SystemExit) as stop:
            main.main(["--headless", "--output-dir", folder, *args])
        return stop.exception.code, out.getvalue()

    def test_files_and_load_again(self):
        import ezdxf
        from ezdxf.math import fit_points_to_cad_cv

        with tempfile.TemporaryDirectory() as folder:
            code, out = self.run_main(folder, *self.ARGS, "--cycloid-flank-clearance", "0.02", "--name", "a")
            self.assertEqual(code, 0, out)
            for ending in (".dxf", "_disc1.dxf", "_housing.dxf", ".png", ".txt", ".json"):
                self.assertTrue(os.path.exists(os.path.join(folder, "a" + ending)), ending)
            # The file as CAD reads it: its splines lie on the exact curve.
            made = make_drive(CycloidalParameters(**SMALL, flank_clearance=0.02))
            splines = ezdxf.readfile(os.path.join(folder, "a_disc1.dxf")).modelspace().query("SPLINE")
            self.assertEqual(len(splines), 11)
            for one in splines:
                curve = fit_points_to_cad_cv(one.fit_points, tangents=[one.dxf.start_tangent, one.dxf.end_tangent])
                points = np.array([(p.x, p.y) for p in curve.approximate(600)])
                phi = np.unwrap(np.arctan2(points[:, 1], points[:, 0]))
                height, _ = made.made_path.height(points, phi)
                self.assertLess(np.abs(height + made.made_radius).max(), 1.2e-4)
            code, out = self.run_main(folder, "--params", os.path.join(folder, "a.json"), "--cycloid-discs", "2",
                                      "--name", "b")
            self.assertEqual(code, 0, out)
            with open(os.path.join(folder, "b.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual((record["cycloidal"]["discs"], record["inputs"]["cycloid_flank_clearance"]), (2, 0.02))

    def test_option_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for args, text in ((["--cycloid-pins", "12"], "only for a cycloidal reducer"),
                               (["--cycloid"], "needs: number of ring pins"),
                               ([*self.ARGS, "--z1", "20"], "not used by a cycloidal reducer: --z1"),
                               ([*self.ARGS, "--cycloid-output-circle", "50"], "no effect without --cycloid-output-pins")):
                with self.subTest(args=args):
                    code, out = self.run_main(folder, *args)
                    self.assertNotEqual(code, 0)
                    self.assertIn(text, out)
            self.assertEqual(os.listdir(folder), [])


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class SolidTests(unittest.TestCase):

    def test_solids(self):
        """Volumes from the areas of the sections; the discs share none with the pins and the housing."""

        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        from fine_gear_profile_generator.cad import cycloidal_solid

        def volume(shape):
            found = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, found)
            return found.Mass()

        made = make_drive(CycloidalParameters(**SMALL, flank_clearance=0.02, discs=2, disc_width=8.0, disc_gap=1.0,
                                              bore=20.0, output_pins=8, output_circle=52.0, output_pin_diameter=6.0,
                                              output_clearance=0.1))
        solids = cycloidal_solid.drive_solids(made)
        self.assertEqual(len(solids), 2 + 12 + 1 + 8)
        phi = np.linspace(0.0, 2 * np.pi, 200001)
        x, y = made.made_path.point(phi, made.made_radius).T
        area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]) - np.pi * (10 ** 2 + 8 * made.hole_radius ** 2)
        for name, solid in solids:
            self.assertTrue(BRepCheck_Analyzer(solid).IsValid(), name)
            if name.startswith("Disc"):
                self.assertAlmostEqual(volume(solid) / (8 * area), 1.0, delta=1e-5)  # the splines are 0.1 um off
            elif name.startswith("Ring pin"):
                self.assertAlmostEqual(volume(solid), np.pi * 25 * 17, places=6)
        for disc in solids[:2]:
            for name, other in solids[2:5] + [solids[14], solids[15], solids[18]]:
                common = BRepAlgoAPI_Common(disc[1], other)
                self.assertTrue(common.IsDone())
                self.assertLess(volume(common.Shape()), 1e-9, f"{disc[0]} and {name}")


if __name__ == "__main__":
    unittest.main()
