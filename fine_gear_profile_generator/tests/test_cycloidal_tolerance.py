"""How much a cycloidal disc may be off: the random errors, the tolerance, the search for it, the band and its files."""

import csv
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO

import ezdxf
import numpy as np
from ezdxf.math import fit_points_to_cad_cv
from scipy.spatial import cKDTree

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core import cycloidal
from fine_gear_profile_generator.core import cycloidal_tolerance as tolerance
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters, drive_data, make_drive, report_lines
from fine_gear_profile_generator.core.cycloidal_tolerance import Band, DiscErrors, Trial, Trials

SMALL = dict(pins=12, pin_circle=90.0, pin_diameter=10.0, eccentricity=2.0, disc_width=10.0, torque=60.0, bore=25.0,
             output_pins=8, output_circle=52.0, output_pin_diameter=6.0, bearing_stiffness=300.0, profile="balanced")
WHOLE = dict(SMALL, elasticity="whole", housing_diameter=120.0)


def trials_of(drive):
    return Trials(replace(drive.load_setup(), size_error=0.0005), drive.load_mesh, cycloidal.pressure_limit(drive.asked))


class ErrorTests(unittest.TestCase):

    def test_discs_reach_their_tolerance_and_keep_their_size(self):
        lobes, count = 11, 8
        made = DiscErrors(lobes, 12 * 2 / 45, count, np.random.default_rng(5))
        psi = np.tile(np.linspace(-np.pi, np.pi, 200, endpoint=False), lobes)
        lobe = np.repeat(np.arange(lobes), 200)
        for disc in range(count):
            smooth = made(np.full(psi.size, disc), lobe, psi, np.zeros(psi.size))
            rough = made.weights[disc, 3] / made.size[disc]
            self.assertAlmostEqual(np.abs(smooth).max() + rough, 1.0, delta=0.02)
            self.assertAlmostEqual(smooth.mean(), 0.0, delta=0.01)
        # The lobes differ from each other.
        first = made(np.zeros(11, int), np.arange(11), np.full(11, 2.0), np.zeros(11))
        self.assertGreater(np.ptp(first), 0.05)

    def test_always_the_same_and_of_the_right_size(self):
        drive = make_drive(CycloidalParameters(**SMALL, disc_error=0.003, size_error=0.0))
        setup = drive.load_setup()
        psi = Trial(setup, drive.load_mesh, 1e9).places.psi
        one, two = (tolerance.disc_errors(setup, psi, 3) for _ in range(2))
        np.testing.assert_array_equal(one, two)
        self.assertLessEqual(np.abs(one).max(), 0.003)
        self.assertGreater(np.abs(one).max(), 0.0027)

    def test_most(self):
        for end in (0.0, 0.0031, 0.0304, 1.0):
            self.assertAlmostEqual(tolerance.most(lambda t, end=end: t <= end), min(end, tolerance.MOST_TOLERANCE), delta=1.01e-4)


class ToleranceTests(unittest.TestCase):

    def test_it_stands_what_it_says_and_not_much_more(self):
        drive = make_drive(CycloidalParameters(**SMALL, tolerance_band=True))
        found, trials = drive.tolerances, trials_of(drive)
        self.assertTrue(trials.stands(lambda one: found.even * one.errors))
        self.assertFalse(trials.stands(lambda one: (found.even + 2e-4) * one.errors))
        self.assertLess(found.both, found.even)
        # The limit: a quarter above the theoretical profile without clearance.
        self.assertAlmostEqual(found.limit / drive.load_theoretical.peak_pressure, 1.25, places=6)
        self.assertEqual(drive.load_setup().disc_error, 0.0)

    def test_what_gives_stands_more(self):
        """Softer pins, and the whole elasticity; with a limit of the pressure alone, since play depends on the preload."""

        found = []
        for more in (dict(SMALL), dict(SMALL, pin_stiffness=200.0), dict(SMALL, pin_stiffness=50.0), dict(WHOLE)):
            drive = make_drive(CycloidalParameters(**more, preload=0.005, tolerance_band=True))
            found.append(drive.tolerances.even)
        self.assertEqual(found[:3], sorted(found[:3]))
        self.assertGreater(found[3], 1.5 * found[0])
        self.assertGreater(found[2], 4 * found[0])

    def test_a_pressure_limit(self):
        low, high = (make_drive(CycloidalParameters(**SMALL, preload=0.003, tolerance_band=True, pressure_limit=limit)).tolerances
                     for limit in (1100.0, 1400.0))
        self.assertEqual(low.limit, 1100.0)
        self.assertLess(low.even, high.even)

    def test_band(self):
        drive = make_drive(CycloidalParameters(**SMALL, preload=0.003, tolerance_band=True))
        band, trials = drive.tolerances.band, trials_of(drive)
        self.assertTrue(trials.stands(lambda one: band.filled(one.errors, one.places.psi)))
        # Alone: the pins press hardest on the upper flank, so material too much is worst there; valley and tip have room.
        outwards = band.alone[0]
        self.assertTrue(75 <= np.rad2deg(band.psi[outwards.argmin()]) <= 135)
        self.assertGreater(outwards[0], 2 * outwards.min())
        self.assertGreater((band.outwards + band.inwards).mean(), 2 * 0.9 * drive.tolerances.even)
        # The curve runs through the values, level at both ends, alike on both flanks.
        up = band.edge(1)
        np.testing.assert_allclose(up(band.psi), band.outwards, atol=1e-12)
        np.testing.assert_allclose(up(-band.psi), band.outwards, atol=1e-12)
        np.testing.assert_allclose(up(np.array([0.0, np.pi]), 1), 0.0, atol=1e-9)
        np.testing.assert_allclose(band.edge(0)(1.0), 0.5 * (up(1.0) + band.edge(-1)(1.0)), atol=1e-9)
        h = 1e-6
        np.testing.assert_allclose(up(-1.3, 1), (up(-1.3 + h) - up(-1.3 - h)) / (2 * h), atol=1e-6)

    def test_filled(self):
        psi = np.linspace(0, np.pi, 13)
        band = Band(psi, np.full(13, 0.002), np.full(13, 0.004), np.zeros((2, 13)))
        np.testing.assert_allclose(band.filled(np.array([1.0, -1.0, 0.5]), np.zeros(3)), [0.002, -0.004, 0.001])


class SearchTests(unittest.TestCase):

    def test_pins_and_preload_for_a_tolerance(self):
        drive = make_drive(CycloidalParameters(**SMALL, disc_error=0.006, pin_give="searched"))
        tried = drive.pins_tried
        self.assertIsNone(tried[0].stiffness)
        self.assertLess(tried[0].stands, 0.006)
        self.assertGreaterEqual(drive.tolerances.even, 0.006)
        self.assertIsNotNone(drive.asked.pin_bore or drive.asked.pin_stiffness)
        enough = [one.stiffness for one in tried if one.stands >= 0.006]
        self.assertAlmostEqual(drive.load_setup().pin_stiffness / max(enough), 1.0, delta=0.02)
        self.assertFalse([text for text in drive.warnings if text.startswith("Tolerance")])
        self.assertIn("stands", "\n".join(report_lines(drive)))

    def test_solid_pins_where_housing_and_discs_give_enough(self):
        drive = make_drive(CycloidalParameters(**WHOLE, disc_error=0.006, pin_give="searched"))
        self.assertIsNone(drive.load_setup().pin_stiffness)
        self.assertGreater(drive.asked.preload, 0.001)
        self.assertIn("solid ones", "\n".join(drive.notes))

    def test_too_much_is_said(self):
        drive = make_drive(CycloidalParameters(**SMALL, disc_error=0.010))
        self.assertIn("keeps its limits only", "\n".join(drive.warnings))

    def test_limits(self):
        for more, text in ((dict(pressure_limit=1000.0), "disc-error"),
                           (dict(pin_give="searched"), "cycloid-disc-error"),
                           (dict(disc_error=-0.001), "disc edge tolerance|Disc Edge Tolerance")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                make_drive(CycloidalParameters(**{**SMALL, **more}))


class FileTests(unittest.TestCase):

    def test_limit_curves_lie_as_far_off_as_the_table_says(self):
        with tempfile.TemporaryDirectory() as folder:
            line = ["--headless", "--cycloid", "--cycloid-tolerance-band", "--name", "a", "--output-dir", folder]
            for key, value in dict(SMALL, discs=2, torque=120.0, preload=0.003).items():
                line += ["--cycloid-" + key.replace("_", "-"), str(value)]
            out = StringIO()
            with redirect_stdout(out), redirect_stderr(out), self.assertRaises(SystemExit) as end:
                main.main(line)
            self.assertEqual(end.exception.code, 0, out.getvalue())
            self.assertTrue(os.path.getsize(os.path.join(folder, "a_tolerance.png")))
            with open(os.path.join(folder, "a_tolerance.csv"), encoding="utf-8") as handle:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(handle)]
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            curves = {}
            for one in ezdxf.readfile(os.path.join(folder, "a_disc1_limits.dxf")).modelspace().query("SPLINE"):
                curve = fit_points_to_cad_cv(one.fit_points, tangents=[one.dxf.start_tangent, one.dxf.end_tangent])
                curves.setdefault(one.dxf.layer, []).append([(v.x, v.y) for v in curve.approximate(3000)])
        self.assertEqual({name: len(each) for name, each in curves.items()},
                         {"DISC_1": 11, "LIMIT_OUT": 11, "LIMIT_IN": 11, "LIMIT_MIDDLE": 11})
        self.assertTrue(record["inputs"]["cycloid_tolerance_band"])
        band = record["cycloidal"]["tolerance"]["band"]
        # From the edge of the disc at each place along its normal: the distance of the nearest point of the limit there.
        drive = make_drive(CycloidalParameters(**dict(SMALL, discs=2, torque=120.0, preload=0.003)))
        for row, kept in zip(rows, band, strict=True):
            self.assertAlmostEqual(row["outwards_um"], kept["outwards_um"], places=2)
            point = drive.edge.point(np.deg2rad(row["psi_deg"]) / 11)
            self.assertAlmostEqual(cKDTree(np.vstack(curves["DISC_1"])).query(point)[0], 0.0, delta=1e-2)
            for layer, key, sign in (("LIMIT_OUT", "outwards_um", 1), ("LIMIT_IN", "inwards_um", -1)):
                each = np.unique(np.round(np.vstack(curves[layer]), 8), axis=0)       # the ends of two lobes are one point
                away, where = cKDTree(each).query(point, k=2)
                # Distance from the line through the two nearest points.
                a, b = each[where[0]], each[where[1]]
                side = (b - a) / np.hypot(*(b - a))
                off = abs(side[0] * (point - a)[1] - side[1] * (point - a)[0])
                self.assertAlmostEqual(off, sign * row[key] / 1000, delta=2.5e-4, msg=f"{layer} {row}")
                outer = np.hypot(*a) > np.hypot(*point)
                self.assertEqual(outer, sign > 0)

    def test_nothing_is_added_without_it(self):
        drive = make_drive(CycloidalParameters(**SMALL))
        self.assertIsNone(drive.tolerances)
        self.assertNotIn("tolerance", drive_data(drive))
        self.assertFalse([line for line in report_lines(drive) if line.startswith(("Tolerance", "What gives"))])


if __name__ == "__main__":
    unittest.main()
