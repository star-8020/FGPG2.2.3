"""Ring pins that give: the ring formulas against exact elasticity, a close seat, the search, the drawn parts."""

import os
import tempfile
import unittest

import ezdxf
import numpy as np
import pytest
from ezdxf.math import fit_points_to_cad_cv
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import cycloidal_pins
from fine_gear_profile_generator.core.cycloidal import CycloidalParameters, drive_data, make_drive, report_lines
from fine_gear_profile_generator.core.cycloidal_pins import HollowPin, hollow_pin
from fine_gear_profile_generator.io import cycloidal_exporter

MANY = dict(pins=40, pin_circle=90.0, pin_diameter=3.0, eccentricity=0.675, disc_width=10.0, torque=60.0, output_pins=8,
            output_circle=52.0, output_pin_diameter=6.0, bearing_stiffness=300.0, profile="balanced", pin_error=0.002)


def made(**given):
    return make_drive(CycloidalParameters(**{**MANY, **given}))


def annulus(hollow, half=0.02, terms=3000, poisson=0.3):
    """A tube (outside radius, force, E and width 1, plane strain) between two opposite narrow pressures, from the series of
    Michell's stress function: how much its bore closes along the force, and the hoop stress in the bore under the
    force, in the bore and outside a quarter turn from there."""

    modulus, nu, a = 1 / (1 - poisson ** 2), poisson / (1 - poisson), hollow
    n = np.arange(2, 2 * terms + 1, 2)
    press = 1 / (2 * np.sin(half))
    even, waves = press * 2 * half / np.pi, press * 4 * np.sin(n * half) / (n * np.pi)

    def functions(r):
        """Radial functions r^n, (a/r)^n, r^(n+2), r^2 (a/r)^n with what r d/dr makes of them."""

        up, down = np.exp(n * np.log(r)), np.exp(n * np.log(a / r))
        return np.array([up, down, up * r * r, down * r * r]), np.array([n, -n, n + 2, 2 - n])

    def rows(r):
        f, k = functions(r)
        return f * (k - n * n) / r ** 2, f * n * (k - 1) / r ** 2
    system = np.moveaxis(np.array([*rows(1.0), *rows(a)]), 2, 0)
    right = np.zeros((len(n), 4, 1))
    right[:, 0, 0] = -waves
    scale = np.abs(system).max(1, keepdims=True)
    found = (np.linalg.solve(system / scale, right)[..., 0] / scale[:, 0]).T

    def hoop(r, angle):
        f, k = functions(r)
        return -even * (1 + (a / r) ** 2) / (1 - a * a) + ((found * f * k * (k - 1)).sum(0) / r ** 2 * np.cos(n * angle)).sum()
    f, _ = functions(a)
    moved = (found * f * np.array([-(1 + nu) * n, (1 + nu) * n, 4 - (1 + nu) * (n + 2), 4 + (1 + nu) * (n - 2)])).sum()
    closed = -2 * (moved / (a * modulus) - even / (modulus * (1 - a * a)) * 2 * a)
    return closed, hoop(a, 0.0), hoop(a, np.pi / 2), hoop(1.0, np.pi / 2)


class RingTests(unittest.TestCase):

    def test_give_and_stresses_against_exact_elasticity(self):
        for hollow in (0.5, 0.6, 0.7, 0.8, 0.9):
            with self.subTest(hollow=hollow):
                pin = HollowPin(1.0, hollow, 1.0, 1.0)
                closed, *stresses = annulus(hollow)
                # The ring also holds some of the flattening near the forces: it gives a little more than the bore closes.
                self.assertGreater(1 / pin.stiffness / closed, 0.99)
                self.assertLess(1 / pin.stiffness / closed, 1.17)
                for ring, exact in zip(pin.stresses(1.0), stresses, strict=True):
                    self.assertAlmostEqual(ring / exact, 1.0, delta=0.11)

    def test_thin_ring(self):
        pin = HollowPin(10.0, 9.0, 5.0, 200e3, 0.0)
        thin = (np.pi / 4 - 2 / np.pi) * 9.5 ** 3 / (200e3 * 5.0 / 12)
        self.assertAlmostEqual(1 / pin.stiffness / thin, 1.0, delta=0.02)

    def test_seat(self):
        """A thin ring in a half round seat: free above the clearance given, eleven times stiffer without any."""

        pin = HollowPin(5.0, 4.0, 10.0, 206e3)
        force = 300.0
        stiff = np.pi / 4 - 2 / np.pi
        free = force / pin.stiffness
        at, n = np.linspace(-np.pi / 2, np.pi / 2, 181), np.arange(2, 60)
        unit = free / (force * stiff)                       # R^3 / (E I)
        wave = unit / (np.pi * (n * n - 1.0) ** 2)
        give = np.einsum("n,nij->ij", wave, np.cos(n[:, None, None] * (at[:, None] - at)))
        load = np.einsum("n,ni->i", wave, np.cos(n[:, None] * (at - np.pi)))

        def sinks(clearance):
            # Least energy of the forces of the seat, which hold the force: the sinking is the multiplier of that.
            values, vectors = np.linalg.eigh(give)
            root = np.sqrt(np.clip(values, 0, None))
            big = 1e3 * root.max()
            push = -(force * load + clearance * (1 - np.cos(at)))
            system = np.vstack([(vectors * root).T, big * np.cos(at)])
            right = np.append(np.where(root > 1e-7 * root.max(), vectors.T @ push / np.maximum(root, 1e-30), 0), big * force)
            seat = nnls(system, right, maxiter=10 ** 5)[0]
            held = seat > 1e-6 * force
            sunk = (give @ seat - push)[held] / np.cos(at[held])
            return force * wave.sum() + load @ seat + np.median(sunk)
        self.assertAlmostEqual(sinks(1.05 * pin.seat_clearance(force)) / free, 1.0, delta=0.02)
        self.assertLess(sinks(0.5 * pin.seat_clearance(force)) / free, 0.95)
        self.assertAlmostEqual(free / sinks(0.0), cycloidal_pins.CLOSE_SEAT, delta=0.5)

    def test_bore_for_a_stiffness(self):
        pin = hollow_pin(1.5, 10.0, 206e3, 1e5)
        self.assertAlmostEqual(pin.stiffness, 1e5, delta=1)
        self.assertIsNone(hollow_pin(1.5, 10.0, 206e3, 1e7))
        self.assertIsNone(hollow_pin(1.5, 10.0, 206e3, 1e2))


class SearchTests(unittest.TestCase):

    def test_many_pins_gain(self):
        drive = made(pin_give="searched")
        rigid, found = drive.pins_tried[0].load, drive.load
        self.assertIsNone(drive.pins_tried[0].stiffness)
        self.assertLess(found.peak_pressure, 0.75 * rigid.peak_pressure)
        self.assertLess(found.turn, 1.35 * rigid.turn)
        self.assertLess(found.peak_force, 0.6 * rigid.peak_force)
        # The bore found is the one drawn, and its own give is the one calculated with.
        self.assertAlmostEqual(drive.load_setup().pin_stiffness, drive.hollow_pin.stiffness)
        self.assertGreaterEqual(drive.seat_clearance, drive.hollow_pin.seat_clearance(found.peak_force) - 1e-3)
        pressures = [one.load.peak_pressure for one in drive.pins_tried]
        self.assertEqual(pressures, sorted(pressures, reverse=True))
        again = made(pin_bore=drive.asked.pin_bore, seat_clearance=drive.seat_clearance)
        self.assertAlmostEqual(again.load.peak_pressure, found.peak_pressure)
        text = "\n".join(report_lines(drive))
        self.assertIn("Ring pins       : hollow, bore", text)
        self.assertEqual(len(drive_data(drive)["ring_pins_tried"]), len(drive.pins_tried))

    def test_few_pins_stay_solid(self):
        drive = made(pins=12, pin_diameter=10.0, eccentricity=2.0, pin_give="searched")
        self.assertIsNone(drive.load_setup().pin_stiffness)
        self.assertGreater(len(drive.pins_tried), 3)
        self.assertIn("solid ones", "\n".join(drive.notes))

    def test_pressure_limit(self):
        drive = made(pin_give="searched", pressure_limit=1300.0)
        self.assertLess(drive.load.peak_pressure, 1305)
        self.assertGreater(drive.load.peak_pressure, 1200)
        kept = made(pin_give="searched", pressure_limit=2500.0)
        self.assertIsNone(kept.hollow_pin)
        self.assertIn("solid ones", "\n".join(kept.notes))
        with self.assertRaisesRegex(ValueError, "not to the limit of 300"):
            made(pin_give="searched", pressure_limit=300.0)

    def test_inputs(self):
        for given, text in ((dict(pin_give="searched", pin_error=0.0), "--cycloid-pin-error"),
                            (dict(pin_give="searched", pin_bore=2.0), "takes the place"),
                            (dict(pressure_limit=1000.0), "pin-give searched"),
                            (dict(pin_bore=0.5), "from 0.3 to 0.9"),
                            (dict(seat_clearance=0.5), "below a tenth"),
                            (dict(pin_give="searched", torque=None, profile="given"), "needs the output torque")):
            with self.subTest(given=given), self.assertRaisesRegex(ValueError, text):
                made(**given)

    def test_close_seat_warns(self):
        drive = made(pin_bore=2.0, seat_clearance=0.0)
        self.assertIn("cannot widen", "\n".join(drive.warnings))
        self.assertFalse(made(pin_bore=2.0).warnings)


class DrawingTests(unittest.TestCase):

    def test_pins_pressed_back_meet_the_disc(self):
        """From the DXF alone: pins that lie in their seats against the disc have the clearance of the profile."""

        drive = made(pin_bore=2.0, seat_clearance=0.02)
        with tempfile.TemporaryDirectory() as folder:
            path = cycloidal_exporter.export_drive_dxf(drive, os.path.join(folder, "a.dxf"))
            space = ezdxf.readfile(path).modelspace()
            edge = np.vstack([[(v.x, v.y) for v in fit_points_to_cad_cv(
                one.fit_points, tangents=[one.dxf.start_tangent, one.dxf.end_tangent]).approximate(1500)]
                for one in space.query("SPLINE")])
            circles = [(one.dxf.center.x, one.dxf.center.y, one.dxf.radius) for one in space.query('CIRCLE[layer=="RING_PINS"]')]
            seats = {round(one.dxf.radius, 9) for one in space.query('ARC[layer=="HOUSING"]')}
        pins = np.array([c for c in circles if c[2] == 1.5])
        self.assertEqual(len(pins), 40)
        self.assertEqual(sum(c[2] == 1.0 for c in circles), 40)
        self.assertIn(1.52, seats)
        angles = 2 * np.pi * np.arange(40) / 40
        moved = pins[:, :2] - 45 * np.column_stack([np.cos(angles), np.sin(angles)])
        np.testing.assert_allclose(np.hypot(*moved.T), 0.02, atol=1e-9)
        clearance = cKDTree(edge).query(pins[:, :2])[0] - 1.5
        np.testing.assert_allclose(clearance, drive.relief(39 * angles), atol=2.5e-4)

    @pytest.mark.step
    @unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
    def test_solids(self):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        from fine_gear_profile_generator.cad import cycloidal_solid

        def volume(shape):
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, props)
            return props.Mass()
        drive = made(pin_bore=2.0, seat_clearance=0.02, discs=2, torque=120.0)
        solids = dict(cycloidal_solid.drive_solids(drive))
        self.assertEqual(sum(name.startswith("Ring pin") for name in solids), 80)
        pin = solids["Ring pin 5 of disc 2"]
        self.assertAlmostEqual(volume(pin), np.pi * (1.5 ** 2 - 1.0) * 10, delta=1e-6)
        for name in ("Housing", "Disc 1", "Disc 2"):
            self.assertLess(volume(BRepAlgoAPI_Common(pin, solids[name]).Shape()), 2e-3, name)
