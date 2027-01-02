"""Loaded contact of a cycloidal disc and the searched profile: published cases, a second solution, files, limits."""

import csv
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO

import ezdxf
import numpy as np
from ezdxf.math import fit_points_to_cad_cv
from scipy.optimize import brentq
from scipy.spatial import cKDTree

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core import cycloidal_load as load
from fine_gear_profile_generator.core.cycloidal import (PROFILES, CycloidalParameters, drive_data, load_data, make_drive,
                                                        report_lines)
from fine_gear_profile_generator.core.cycloidal_load import Places, Relief, Setup

SMALL = dict(pins=12, pin_circle=90.0, pin_diameter=10.0, eccentricity=2.0, disc_width=10.0, torque=60.0)
LARGE = dict(pins=40, pin_circle=164.0, pin_diameter=7.0, eccentricity=1.5, disc_width=12.0, torque=400.0)
OUTPUT = dict(output_pins=8, output_circle=52.0, output_pin_diameter=6.0, bearing_stiffness=300.0)
SECOND = 180 / np.pi * 3600


def result(**given):
    return make_drive(CycloidalParameters(**given)).load


class PublishedTests(unittest.TestCase):
    """Cases of two papers that give their geometry, torque and results; bearing and pins rigid as there."""

    def check(self, made, pressure, within, force=None, pins=None, seconds=None):
        self.assertLess(abs(made.peak_pressure / pressure - 1), within)
        if force:
            self.assertLess(abs(made.peak_force / force - 1), 0.12)
        if pins:
            self.assertLessEqual(abs(made.loaded - pins), 1.5)
        if seconds:
            self.assertLess(abs(made.turn * SECOND / seconds - 1), 0.16)

    def test_technical_gazette_2023(self):
        """40 pins of 6 mm on 128 mm, e 1.3, 12 mm wide, 100 N m (docs/cycloidal-load.md)."""

        same = dict(pins=40, pin_circle=128.0, pin_diameter=6.0, eccentricity=1.3, disc_width=12.0, torque=100.0)
        self.check(result(**same), 696.14, 0.04, force=200, pins=20)
        self.check(result(**same, pin_radius_change=0.010, pin_circle_change=0.005), 901.73, 0.04, force=375, pins=7.5)

    def test_machines_10_672(self):
        """40 pins of 7 mm on 164 mm, e 1.5, 12 mm wide, 250 N m."""

        same = dict(LARGE, torque=250.0)
        self.check(result(**same), 868, 0.08, pins=20, seconds=4.745)
        self.check(result(**same, pin_radius_change=0.008), 1017, 0.02, pins=9.5, seconds=37.89)


class BalanceTests(unittest.TestCase):

    def setup_of(self, **changes):
        return Setup(**{**dict(pins=12, pin_circle_radius=45.0, pin_radius=5.0, eccentricity=2.0, width=10.0,
                               torque=60e3), **changes})

    def mesh(self, setup, relief=(0.002, 0.001, -0.003, 0.001), positions=6):
        places = Places(setup, positions)
        return load.relieved_mesh(setup, places, Relief(relief), np.zeros((positions, setup.pins)))

    def test_against_a_second_solution(self):
        """The turn with a rigid bearing, each pin solved by itself with a root finder."""

        setup = self.setup_of()
        mesh = self.mesh(setup)
        state = mesh.balance(setup.torque)
        r, B, nu, E = 5.0, 10.0, 0.3, 206e3
        reduced = E / (2 * (1 - nu ** 2))

        def force(depth, curvature):
            if depth <= 0:
                return 0.0

            def press(f):
                b = np.sqrt(4 * f / (np.pi * B * reduced * (1 / r + curvature)))
                rho = min(1 / abs(curvature), 2 * r)
                return f * (1 - nu ** 2) / (np.pi * B * E) * (2 * np.log(4 * r / b) + 2 * np.log(4 * rho / b) - 2) - depth
            return brentq(press, 1e-9, 1e5)
        for row in range(2):
            lever = mesh.places.lever[row]
            pins = list(zip(lever, mesh.gap[row], mesh.curvature[row], strict=True))

            def missing(turn, pins=pins):
                return sum(force(turn * a - g, k) * a for a, g, k in pins) - setup.torque
            turn = brentq(missing, 1e-5, 5e-3, xtol=1e-14)
            self.assertAlmostEqual(state.turn[row] / turn, 1.0, places=6)
            self.assertAlmostEqual((state.force[row] * lever).sum() / setup.torque, 1.0, places=6)

    def test_forces_and_torque_balance_on_a_soft_bearing(self):
        setup = self.setup_of(bearing_stiffness=300e3, output_pins=8, output_circle_radius=26.0)
        mesh = self.mesh(setup)
        for torque in (60e3, 1800.0, -60e3):
            state = mesh.balance(torque)
            self.assertTrue(state.converged)
            places = mesh.places
            np.testing.assert_allclose((state.force * places.lever).sum(1), torque, rtol=1e-5)
            pull = np.stack([(state.force * places.nx).sum(1), (state.force * places.ny).sum(1)], axis=-1)
            np.testing.assert_allclose(setup.bearing_stiffness * state.shift + pull, abs(torque) * mesh.side, atol=0.05)

    def test_both_ways_are_alike(self):
        """A lobe is the same on both flanks, so a torque the other way loads the pins alike."""

        mesh = self.mesh(self.setup_of(bearing_stiffness=300e3, output_pins=12, output_circle_radius=26.0), positions=1)
        right, left = mesh.balance(60e3), mesh.balance(-60e3)
        np.testing.assert_allclose(np.sort(right.force), np.sort(left.force), rtol=1e-5, atol=1e-3)
        self.assertAlmostEqual(float(right.turn[0] / left.turn[0]), -1.0, places=6)

    def test_friction_holds_back_and_makes_the_loop(self):
        mesh = self.mesh(self.setup_of())
        free = mesh.balance(30e3)
        rising, falling = mesh.sliding(30e3, 1, free), mesh.sliding(30e3, -1, free)
        self.assertTrue((rising.turn < free.turn).all() and (free.turn < falling.turn).all())
        rub = 0.05 * (rising.force * mesh.places.friction_lever).sum(1)
        np.testing.assert_allclose((rising.force * mesh.places.lever).sum(1) + rub, 30e3, rtol=1e-5)

    def test_slopes_of_the_search(self):
        """The derivatives against differences, with a soft bearing and with errors of the pins."""

        for error in (0.0, 0.002):
            search = load._Search(self.setup_of(bearing_stiffness=300e3, output_pins=8, output_circle_radius=26.0,
                                                pin_error=error))
            x = np.array([2e-3, 1e-3, -5e-4, 7e-4, 2e-4, -3e-4, 1e-4])
            slopes = search.measure(x)[1]
            steps = np.eye(len(x)) * 1e-7
            numeric = np.array([(search.measure(x + h)[0] - search.measure(x - h)[0]) / 2e-7 for h in steps]).T
            np.testing.assert_allclose(slopes, numeric, atol=5e-3 * np.abs(numeric).max(1, keepdims=True).max())

    def test_curvature_of_a_relief(self):
        """Against differences of the curve itself (a relief also moves the contact a few micrometres along the lobe,
        which is left out)."""

        drive = make_drive(CycloidalParameters(**SMALL, profile="balanced"))
        phi = np.linspace(0.02, 0.5, 7)
        h = 1e-4
        a, b, c = (drive.edge.point(phi + k * h) for k in (-1, 0, 1))
        first, second = (c - a) / (2 * h), (a - 2 * b + c) / h ** 2
        bend = (first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / np.hypot(*first.T) ** 3
        np.testing.assert_allclose(drive.edge.curvature(drive.lobes * phi), bend, atol=2e-4)
        places = Places(drive.load_setup(), 3)
        direct = load.relieved_mesh(drive.load_setup(), places, drive.relief, np.zeros(places.psi.shape))
        through = drive.load_mesh(places, np.zeros(places.psi.shape))
        np.testing.assert_allclose(through.gap, direct.gap, atol=1e-9)
        np.testing.assert_allclose(through.curvature, direct.curvature, atol=1e-6)


class ProfileTests(unittest.TestCase):

    def test_without_play_and_better_than_the_theoretical_one(self):
        for base in (dict(SMALL, **OUTPUT), dict(LARGE, output_pins=10, output_circle=104.0, output_pin_diameter=12.0,
                                                      bearing_stiffness=600.0)):
            drive = make_drive(CycloidalParameters(**base, profile="balanced"))
            made, plain = drive.load, drive.load_theoretical
            self.assertTrue(made.converged and plain.converged)
            self.assertEqual(made.largest_play, 0.0)
            self.assertEqual(drive.play_range(), (0.0, 0.0))
            self.assertLess(made.peak_pressure, 0.97 * plain.peak_pressure)
            self.assertLess(made.peak_force, 1.001 * plain.peak_force)
            self.assertLess(made.force_over_mean, plain.force_over_mean)
            self.assertLess(made.hysteresis_at_half, plain.hysteresis_at_half)
            self.assertGreaterEqual(drive.least_gap(), -0.001 - 1e-5)
            self.assertLess(drive.shape_error, 1e-4)

    def test_each_aim_does_what_it_says(self):
        found = {aim: result(**SMALL, **OUTPUT, profile=aim) for aim in PROFILES[1:]}
        self.assertEqual(min(found, key=lambda a: found[a].peak_pressure), "low_pressure")
        self.assertEqual(min(found, key=lambda a: found[a].peak_force), "even_force")
        self.assertEqual(min(found, key=lambda a: found[a].hysteresis_at_half), "low_friction")

    def test_limits(self):
        drive = make_drive(CycloidalParameters(**SMALL, profile="balanced", preload=0.0, flank_clearance=0.004,
                                               tip_clearance=0.01))
        self.assertGreater(drive.least_gap(), 0.004 - 1e-5)
        self.assertGreater(min(drive.tip_clearance, drive.valley_clearance), 0.01 - 1e-5)
        drive = make_drive(CycloidalParameters(**SMALL, profile="balanced", preload=0.003))
        self.assertLess(drive.least_gap(), -0.0015)
        self.assertGreater(drive.least_gap(), -0.003 - 1e-5)

    def test_rolling_pins_lower_the_hysteresis(self):
        slide, roll = (result(**SMALL, **OUTPUT, profile="balanced", friction=mu) for mu in (0.05, 0.003))
        self.assertLess(roll.hysteresis_at_zero, 0.1 * slide.hysteresis_at_zero)

    def test_errors_of_the_pins(self):
        exact, rough = (result(**SMALL, **OUTPUT, profile="balanced", pin_error=error) for error in (0.0, 0.002))
        self.assertGreater(rough.peak_pressure, exact.peak_pressure)
        again = result(**SMALL, **OUTPUT, profile="balanced", pin_error=0.002)
        self.assertEqual(rough.peak_pressure, again.peak_pressure)

    def test_discs_out_of_step_even_out_the_turn(self):
        """With an odd number of pins the two discs pass them at different times."""

        odd = dict(SMALL, pins=11, flank_clearance=0.01)
        one, two = result(**odd), result(**dict(odd, torque=120.0), discs=2)
        self.assertAlmostEqual(one.peak_force, two.peak_force, places=6)
        self.assertLess(two.transmission_error, one.transmission_error)
        self.assertAlmostEqual(two.stiffness / one.stiffness, 2.0, places=6)


class InputTests(unittest.TestCase):

    def test_what_does_not_fit(self):
        base = dict(pins=12, pin_circle=90.0, pin_diameter=10.0, eccentricity=2.0)
        for more, text in ((dict(torque=60.0), "width of a disc"),
                           (dict(profile="balanced", disc_width=10.0), "needs the output torque"),
                           (dict(SMALL, preload=0.001), "of a searched profile"),
                           (dict(SMALL, profile="balanced", pin_radius_change=0.01), "takes the place"),
                           (dict(SMALL, profile="balanced", preload=0.001, flank_clearance=0.01), "not both"),
                           (dict(SMALL, profile="best"), "must be one of"),
                           (dict(SMALL, profile="balanced", preload=0.0002, tip_clearance=0.03), "keeps these limits")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                make_drive(CycloidalParameters(**{**base, **more}))

    def test_without_a_torque_nothing_is_added(self):
        drive = make_drive(CycloidalParameters(**dict(SMALL, torque=None)))
        self.assertIsNone(drive.load)
        self.assertNotIn("load", drive_data(drive))
        self.assertFalse([line for line in report_lines(drive) if line.startswith(("Load", "Profile"))])

    def test_notes(self):
        rigid = "\n".join(make_drive(CycloidalParameters(**SMALL, profile="balanced")).notes)
        self.assertIn("counts as rigid", rigid)
        self.assertIn("on purpose", rigid)
        play = make_drive(CycloidalParameters(**SMALL, **OUTPUT, output_clearance=0.05, profile="balanced"))
        self.assertIn("clearance of the output holes", "\n".join(play.notes))
        # One pin takes the whole clearance at the best place: near c / (pin circle) each way.
        self.assertAlmostEqual(play.output_play() / (2 * 0.05 / 52.0), 1.0, delta=0.06)


class FileTests(unittest.TestCase):

    def run_it(self, folder, *more):
        line = ["--headless", "--cycloid", "--cycloid-pins", "12", "--cycloid-pin-circle", "90", "--cycloid-pin-diameter", "10",
                "--cycloid-eccentricity", "2", "--cycloid-disc-width", "10", "--name", "a", "--output-dir", folder, *more]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as end:
            main.main(line)
        return end.exception.code, out.getvalue() + err.getvalue()

    def test_drawn_disc_has_the_clearance_of_the_record(self):
        """A pin led past a lobe of the DXF by the motion alone: its distance is the curve of the record."""

        with tempfile.TemporaryDirectory() as folder:
            code, text = self.run_it(folder, "--cycloid-torque", "60", "--cycloid-profile", "low_pressure")
            self.assertEqual(code, 0, text)
            self.assertIn("searched for the torque (low_pressure)", text)
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)["cycloidal"]
            edge = []
            for one in ezdxf.readfile(os.path.join(folder, "a_disc1.dxf")).modelspace().query("SPLINE"):
                curve = fit_points_to_cad_cv(one.fit_points, tangents=[one.dxf.start_tangent, one.dxf.end_tangent])
                edge.append([(v.x, v.y) for v in curve.approximate(4000)])
            with open(os.path.join(folder, "a_load.csv"), encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertTrue(os.path.getsize(os.path.join(folder, "a_load.png")))
        edge = np.vstack(edge)
        alpha = np.linspace(0, 2 * np.pi, 181)
        seen = (45 - 2 * np.exp(1j * alpha)) * np.exp(1j * alpha / 11)
        distance = cKDTree(edge).query(np.column_stack([seen.real, seen.imag]))[0]
        asked = np.cos(np.multiply.outer(alpha, np.arange(7))) @ record["relief_cosine_terms_mm"]
        np.testing.assert_allclose(distance - 5, asked, atol=1.2e-4)
        largest = max(float(row["pressure_MPa"]) for row in rows)
        self.assertAlmostEqual(largest, record["load"]["this_disc"]["largest_pressure_MPa"], places=3)

    def test_an_option_without_its_torque(self):
        with tempfile.TemporaryDirectory() as folder:
            code, text = self.run_it(folder, "--cycloid-friction", "0.01")
        self.assertEqual(code, 1)
        self.assertIn("--cycloid-friction has no effect without --cycloid-torque", text)

    def test_every_value_is_in_the_record(self):
        values = load_data(result(**SMALL))
        self.assertTrue(all(np.isfinite(v) for v in values.values()))
