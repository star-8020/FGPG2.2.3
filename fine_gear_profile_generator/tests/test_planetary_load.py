"""Load of a planetary set (core.planetary_load): the places of contact from the drawn outlines, the balance of the
parts by another way, and known cases of load sharing."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import lru_cache
from io import StringIO

import numpy as np
from scipy.optimize import nnls

from fine_gear_profile_generator import main
from fine_gear_profile_generator.core import contact_stress, gear_core, planetary, planetary_load
from fine_gear_profile_generator.core.models import (GearPairParameters, GearSpec, SegmentationSettings,
                                                     parse_flank_lines)
from fine_gear_profile_generator.core.planetary import PlanetaryParameters
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases

TORQUE = 100.0


def given(sun=24, planet=18, **values):
    return GearPairParameters(**{**dict(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0, dedendum_factor=1.25,
        hob_edge_radius=0.2, tooth_edge_radius=0.1, driver=GearSpec(sun, 0.0), driven=GearSpec(planet, 0.0),
        segmentation=SegmentationSettings(15, 15, 15, tolerance=1e-4), face_width=20.0, torque_t1=TORQUE), **values})


CASES = {
    "three": (given(), {}),
    "shifted": (given(21, 18, driver=GearSpec(21, 0.3)), {"ring_teeth": 57}),
    "four floating": (given(30, 18), {"planets": 4, "floating": "sun", "position_tolerance": 0.004}),
    "helical": (given(24, 18, helix_angle_deg=20.0), {"pin_stiffness": 300.0, "position_tolerance": 0.005}),
    "modified": (given(tip_relief=0.008, tip_relief_diameter=50.0, driven_tip_relief=0.008,
                       driven_tip_relief_diameter=38.0, flank_lines=parse_flank_lines({"gear1": {"both": {"C_beta": 0.01}}})),
                 {"tip_relief": 0.006, "tip_relief_diameter": 118.5}),
}


@lru_cache(maxsize=None)
def made(case):
    params, extra = CASES[case]
    return planetary.make_set(params, PlanetaryParameters(addendum_factor=0.8, **extra))


def turned(points, angle):
    return planetary._turn(points, angle)


def outline(gear):
    return planetary.outline_points(gear, 400)


@split_cases
class ContactTests(unittest.TestCase):

    @for_cases("three", "shifted")
    def test_places_from_the_drawn_outlines(self, case):
        """The sun pushes each planet round until it touches, and the planet the ring; where the outlines then
        touch is where the calculation has its contacts."""

        which = made(case)
        model = planetary_load._Model(which, TORQUE)
        zs, zp, zr = which.teeth
        rb = model.base
        sun, planet, ring = (outline(which.gear(part)) for part in planetary.PARTS)
        r_ring, angle_ring = np.hypot(*ring.T), np.arctan2(ring[:, 1], ring[:, 0])
        r_planet, angle_planet = np.hypot(*planet.T), np.arctan2(planet[:, 1], planet[:, 0])

        def limit(radius, angle, teeth, wanted, tooth):
            """Half angle from the middle of a space (of a ring: of a tooth) to the outline at the radii."""
            away = np.abs((angle + np.pi / teeth) % (2 * np.pi / teeth) - np.pi / teeth)
            order = np.argsort(radius)
            return np.interp(wanted, radius[order], away[order], left=tooth, right=tooth)

        for position in (0.0, 0.3, 0.71):
            found = model.contacts(position)
            at_sun = turned(sun, position * 2 * np.pi / zs)
            for i, (centre, turn) in enumerate(which.places("planet")):
                # Points of the sun seen from the planet, rolled back with it.
                seen = turned(at_sun - centre, -(turn - position * 2 * np.pi / zp))
                radius, angle = np.hypot(*seen.T), np.arctan2(seen[:, 1], seen[:, 0])
                on = (radius < r_planet.max() - 0.25) & (radius > r_planet.min())
                place = (angle[on] + np.pi / zp) % (2 * np.pi / zp) - np.pi / zp
                half = limit(r_planet, angle_planet, zp, radius[on], np.pi / zp)
                # The sun, turning on, pushes the planet clockwise: on the side of the smaller angles of its spaces.
                room = half + place
                wanted = found.rho[(found.mesh == 0) & (found.planet == i), 1]
                rho = np.sqrt(radius[on][room < room.min() + 1e-7] ** 2 - rb["planet"] ** 2)
                self.assertLess(max(np.abs(wanted - value).min() for value in rho), 0.05)
                push = room.min()
                # The same planet, turned by that, against the ring: seen from the set's middle.
                ring_turn = which.places("ring")[0][1]
                body = turned(planet, turn - position * 2 * np.pi / zp + push) + centre
                body = turned(body, -(ring_turn - position * 2 * np.pi / zr))
                radius, angle = np.hypot(*body.T), np.arctan2(body[:, 1], body[:, 0])
                on = (radius > r_ring.min() + 0.15) & (radius < r_ring.max())
                place = (angle[on] + np.pi / zr) % (2 * np.pi / zr) - np.pi / zr
                half = limit(r_ring, angle_ring, zr, radius[on], 0.0)
                wanted = found.rho[(found.mesh == 1) & (found.planet == i), 1]
                # It pushes the ring the same way: on the side of the larger angles of the ring's teeth.
                ahead = place > 0
                room, touching = (place - half)[ahead], radius[on][ahead]
                rho = np.sqrt(touching[room < room.min() + 1e-7] ** 2 - rb["ring"] ** 2)
                self.assertLess(max(np.abs(wanted - value).min() for value in rho), 0.05)


@split_cases
class BalanceTests(unittest.TestCase):

    @for_cases(*CASES)
    def test_forces_by_another_way(self, case):
        """The forces are those of least complementary energy among all that balance the parts."""

        which = made(case)
        model = planetary_load._Model(which, TORQUE)
        errors = which.load.position_errors
        moved = model.moved(errors)
        for position in (0.0, 0.4, 0.8):
            found = model.contacts(position)
            _, forces = model.balance(found, moved)
            gap = found.clearance - moved[found.planet, found.mesh]
            load = np.zeros(model.size)
            load[0] = model.force
            pull, stiff, clear = found.pull, found.stiffness, gap
            if model.pins:      # the pins are springs that pull and push
                n = 2 * model.count
                own = np.zeros((n, model.size))
                own[:, -n:] = np.eye(n)
                pull = np.vstack([pull, -own, own])
                stiff = np.concatenate([stiff, np.full(2 * n, 1000.0 * model.pins)])
                clear = np.concatenate([clear, np.zeros(2 * n)])
            weight = 1e4 * np.sqrt(1 / stiff.min())
            matrix = np.vstack([np.diag(1 / np.sqrt(stiff)), weight * pull.T])
            other, _ = nnls(matrix, np.concatenate([-clear * np.sqrt(stiff), weight * load]), maxiter=100000)
            np.testing.assert_allclose(forces, other[:len(forces)], atol=2e-3 * model.force / model.count)

    @for_cases(*CASES)
    def test_every_part_is_in_balance(self, case):
        load = made(case).load
        sun, ring = load.meshes["sun"].force, load.meshes["ring"].force
        np.testing.assert_allclose(sun.sum(axis=1), 1000 * TORQUE / planetary_load._Model(made(case), TORQUE).base["sun"],
                                   rtol=1e-6)
        np.testing.assert_allclose(sun, ring, rtol=1e-6, atol=1e-3)
        self.assertAlmostEqual(load.shares.sum(), load.shares.size, delta=1e-6)


class SharingTests(unittest.TestCase):

    def test_equal_planets_share_equally(self):
        load = made("three").load
        self.assertAlmostEqual(load.highest_share, 1.0, delta=1e-6)
        # 2 F_t on a pin: both tangential forces, while the radial ones cancel.
        self.assertAlmostEqual(load.pin_force, 2 * load.base_force / 3 * np.cos(np.radians(20)), delta=1.0)

    def test_a_floating_sun_between_three_planets_levels_every_error(self):
        params = given()
        fixed, floating = (planetary.make_set(params, PlanetaryParameters(
            addendum_factor=0.8, position_tolerance=0.01, floating=part)).load for part in ("none", "sun"))
        self.assertGreater(fixed.highest_share, 1.5)
        self.assertAlmostEqual(floating.highest_share, 1.0, delta=1e-6)

    def test_small_errors_by_the_formula(self):
        """Rigid pins, nothing floating: a planet ``e`` ahead along the circle closes both meshes by
        ``e cos(alpha_w)`` each, and the meshes in line have the stiffness of both."""

        error = 0.001
        which = planetary.make_set(given(), PlanetaryParameters(addendum_factor=0.8, position_tolerance=error))
        model = planetary_load._Model(which, TORQUE)
        found = model.contacts(0.0)
        _, forces = model.balance(found, model.moved((error, 0.0, 0.0)))
        by_planet = np.bincount(found.planet[found.mesh == 0], forces[found.mesh == 0])
        one = [found.stiffness[(found.mesh == m) & (found.planet == 0)].sum() for m in (0, 1)]
        line = 1 / (1 / one[0] + 1 / one[1])
        closer = error * sum(np.cos(a) for a in model.alpha.values())
        # The pin is pushed on by the forces, so the planet ahead along them carries less.
        self.assertAlmostEqual(by_planet[1] - by_planet[0], line * closer, delta=1e-3 * line * closer)
        # The worst of all combinations: one planet back, the others ahead.
        load = which.load
        self.assertEqual(sorted(load.position_errors), [-error, error, error])
        self.assertAlmostEqual(load.meshes["sun"].force[0].max() - load.base_force / 3, 2 / 3 * line * 2 * closer,
                               delta=2e-3 * load.base_force)

    def test_soft_pins_level_the_load(self):
        shares = [planetary.make_set(given(30, 18), PlanetaryParameters(
            planets=4, addendum_factor=0.8, position_tolerance=0.004, pin_stiffness=k)).load.highest_share
            for k in (0.0, 400.0, 100.0)]
        self.assertGreater(shares[0], shares[1])
        self.assertGreater(shares[1], shares[2])


class PressureTests(unittest.TestCase):

    def test_single_contact_as_for_a_pair(self):
        """Where one pair carries the whole force of a planet, the pressure is that of the gear pair."""

        which = made("three")
        pair = gear_core.generate_gear_pair(replace(which.sun_pair, torque_t1=TORQUE / 3)).contact
        mesh = which.load.meshes["sun"]
        one = mesh.line_load > 0.999 * which.load.base_force / 3 / 20.0
        self.assertGreater(np.count_nonzero(one), 20)
        curve = np.array([row[::2] for row in pair.curve if row[2] is not None], dtype=float)
        wanted = np.interp(mesh.places["sun"][one], curve[:, 0], curve[:, 1])
        inside = np.abs(wanted / mesh.pressure[one] - 1) < 2e-3
        self.assertGreater(np.mean(inside), 0.9)     # but at the two jumps of the pair's curve

    def test_stiffness_near_the_usual_value(self):
        which = made("three")
        for mesh, pair in (("sun", which.sun_pair), ("ring", which.ring_pair)):
            usual = contact_stress.single_stiffness(pair) / contact_stress.STIFFNESS_C_M      # theoretical
            self.assertAlmostEqual(which.load.meshes[mesh].stiffness[1] / usual, 0.9, delta=0.07)

    def test_relief_that_takes_the_load_off_the_tips(self):
        entry = made("three").load.meshes

        def tip_loads(share):
            sun, planet = (share * entry["sun"].entry[part] for part in ("sun", "planet"))
            ring, inner = share * entry["ring"].entry["ring"], share * entry["ring"].entry["planet"]
            which = planetary.make_set(given(
                tip_relief=sun, tip_relief_diameter=50.3, driven_tip_relief=max(planet, inner),
                driven_tip_relief_diameter=38.3), PlanetaryParameters(
                addendum_factor=0.8, tip_relief=ring, tip_relief_diameter=118.2))
            out = []
            for mesh in which.load.meshes.values():
                for part, places in mesh.places.items():
                    end = places.min() if part == "ring" else places.max()
                    out.append(mesh.line_load[np.abs(places - end) < 0.1].max())
            return max(out)
        self.assertGreater(tip_loads(1e-6), 20.0)
        self.assertGreater(tip_loads(0.5), 8.0)
        self.assertLess(tip_loads(1.05), 3.0)

    def test_crowning_loads_the_middle(self):
        which = made("modified")
        model = planetary_load._Model(which, TORQUE)
        flank = model.flanks["sun", "sun"]
        middle, end = planetary_load.SLICES // 2, 0
        x = 1 - 1 / planetary_load.SLICES
        base = np.interp(20.0, *(v[middle] for v in (flank.rolls, flank.amounts))), np.interp(
            20.0, flank.rolls[end], flank.amounts[end])
        self.assertAlmostEqual(base[1] - base[0], 0.01 * x ** 2, delta=2e-5)
        # The tip relief as given: 0.008 at the end of the flank, 0 at its start.
        rolls, amounts = flank.rolls[middle], flank.amounts[middle]
        self.assertAlmostEqual(amounts[-1], 0.008, delta=2e-5)
        self.assertAlmostEqual(np.interp(np.sqrt(25.0 ** 2 - flank.base_radius ** 2), rolls, amounts), 0.0, delta=2e-5)


class InputTests(unittest.TestCase):

    def test_refused(self):
        for params, extra, text in ((given(face_width=0.0), {}, "face width"),
                                    (given(24, 18), {"planets": 2, "floating": "sun"}, "three planets")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                planetary.make_set(params, PlanetaryParameters(addendum_factor=0.8, **extra))
        with self.assertRaisesRegex(ValueError, "floating part"):
            PlanetaryParameters(floating="carrier")
        self.assertIsNone(planetary.make_set(given(torque_t1=0.0), PlanetaryParameters(addendum_factor=0.8)).load)

    def test_files_and_run_again(self):
        def run(*argv):
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as raised:
                main.main(["--headless", "--output-dir", folder, *argv])
            self.assertEqual(raised.exception.code, 0, err.getvalue())
            return out.getvalue()

        with tempfile.TemporaryDirectory() as folder:
            text = run("--planetary", "--module", "2", "--z1", "24", "--z2", "18", "--x1", "0", "--ring-addendum", "0.8",
                       "--face-width", "20", "--torque", "100", "--planet-position-tolerance", "0.005",
                       "--planetary-floating", "sun", "--planet-pin-stiffness", "500", "--ring-elastic-modulus", "170000",
                       "--name", "a")
            self.assertIn("load sharing K_gamma = 1.000", text)
            for name in ("a_load.png", "a_load.csv"):
                self.assertTrue(os.path.exists(os.path.join(folder, name)))
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["planetary"]["load"]["torque_sun_Nm"], 100.0)
            run("--params", os.path.join(folder, "a.json"), "--name", "b")
            with open(os.path.join(folder, "b.json"), encoding="utf-8") as handle:
                again = json.load(handle)
            self.assertEqual(again["planetary"]["load"], record["planetary"]["load"])


if __name__ == "__main__":
    unittest.main()
