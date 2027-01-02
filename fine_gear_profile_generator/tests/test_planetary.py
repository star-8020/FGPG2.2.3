"""Planetary sets: assembly, one planet for both meshes, play of every mesh in the set, files and solids."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import cache
from io import StringIO

import numpy as np
import pytest
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import gear_core, planetary
from fine_gear_profile_generator.core.models import GearSpec, parse_flank_lines
from fine_gear_profile_generator.core.planetary import PlanetaryParameters, make_set, planet_angles
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.utils import config_manager

BASE = replace(config_manager.get_default_gear_pair_parameters({}), module=2.0, face_width=10.0,
               driver=GearSpec(teeth=24, profile_shift=0.0), driven=GearSpec(teeth=18, profile_shift=0.0))
SHORT = {"addendum_factor": 0.8}
HELICAL = replace(BASE, helix_angle_deg=15.0, driver=GearSpec(teeth=20, profile_shift=0.2),
                  driven=GearSpec(teeth=19, profile_shift=0.1))
CASES = {
    "spur": (BASE, PlanetaryParameters(**SHORT)),
    "odd_planet": (replace(BASE, driven=GearSpec(teeth=17, profile_shift=0.25)),
                   PlanetaryParameters(ring_teeth=60, planets=4, **SHORT)),
    "helical_unequal": (replace(HELICAL, helix_hand="left", driven_face_width=8.0, axial_offset=1.0),
                        PlanetaryParameters(planets=4, ring_teeth=59, spacing="nearest", face_width=12.0,
                                            axial_offset=-1.0, **SHORT)),
    "mating": (replace(BASE, pressure_angle_deg=25.0, root_fillet_method="mating_optimized"),
               PlanetaryParameters(**SHORT)),
}


@cache
def made_set(name):
    return make_set(*CASES[name])


def distance(points, others):
    """Smallest distance of ``points`` from the closed polyline ``others``."""

    k = cKDTree(others).query(points)[1]
    found = np.inf
    for step in (-1, 1):
        a, b = others[k], others[(k + step) % len(others)]
        t = np.clip(np.sum((points - a) * (b - a), axis=1) / np.maximum(np.sum((b - a) ** 2, axis=1), 1e-30), 0, 1)
        found = min(found, np.hypot(*(points - a - t[:, None] * (b - a)).T).min())
    return found


def placed(points, centre, turn):
    c, s = np.cos(turn), np.sin(turn)
    return points @ np.array([[c, s], [-s, c]]) + centre


@split_cases
class SetTests(unittest.TestCase):

    @for_cases(*CASES)
    def test_set(self, case):
        """All of it in one test, so that a set is made once."""

        self.check_play(case)
        self.check_one_planet(case)
        self.check_one_centre_distance(case)

    def check_play(self, case):
        """While the whole set turns, flanks are half the play of a mesh (b m) apart, at every planet on both sides."""

        made = made_set(case)
        zs, zp, zr = made.teeth
        outlines = {part: planetary.outline_points(made.gear(part), 30) for part in planetary.PARTS}
        half_play = 0.05 * 2.0 / np.cos(np.arctan(np.tan(np.deg2rad(made.sun_pair.helix_angle_deg))
                                                  * np.cos(np.deg2rad(made.sun_pair.pressure_angle_deg))))
        for turn in (0.0, 0.031, 0.1):
            (centre, start), = made.places("sun")
            sun = placed(outlines["sun"], centre, start + turn)
            (centre, start), = made.places("ring")
            ring = placed(outlines["ring"], centre, start - turn * zs / zr)
            for centre, start in made.places("planet"):
                planet = placed(outlines["planet"], centre, start - turn * zs / zp)
                # The smallest distance anywhere, so that no tooth overlaps either.  In the normal of the
                # transverse section the play is larger by 1 / cos(beta_b).
                self.assertAlmostEqual(distance(planet, sun), half_play, delta=2e-3)
                self.assertAlmostEqual(distance(planet, ring), half_play, delta=2e-3)

    def check_one_planet(self, case):
        made = made_set(case)
        one, two = made.sun_mesh.gear2.profile, made.ring_mesh.gear1.profile
        for a, b in zip(one.segments, two.segments, strict=True):
            np.testing.assert_array_equal(a.points(), b.points())
        self.assertLess(max(made.overlaps.values()), planetary.TOUCH)
        self.assertEqual(made.warnings, [])

    def check_one_centre_distance(self, case):
        """The ring's profile shift gives the centre distance of sun and planet, computed here from the base circles."""

        made = made_set(case)
        distances = [abs(mesh.analysis.center_distance) for mesh in (made.sun_mesh, made.ring_mesh)]
        self.assertAlmostEqual(distances[0], distances[1], places=9)
        zs, zp, zr = made.teeth
        angles = [np.deg2rad(mesh.basic.mesh.working_pressure_angle_deg) for mesh in (made.sun_mesh, made.ring_mesh)]
        self.assertAlmostEqual((zs + zp) / np.cos(angles[0]), (zr - zp) / np.cos(angles[1]), places=8)


class PlanetTests(unittest.TestCase):

    def test_mating_planet_is_the_smaller_arc(self):
        """Alone with the sun or the ring the planet gets two arcs; in the set the one that clears both."""

        made = made_set("mating")
        alone = [gear_core.generate_gear_pair(made.sun_pair).gear2, gear_core.generate_gear_pair(made.ring_pair).gear1]
        starts = [gear.profile.involute_radii[0] for gear in alone]
        self.assertGreater(abs(starts[0] - starts[1]), 0.01)
        self.assertEqual(made.gear("planet").profile.involute_radii[0], min(starts))

    def test_mating_planet_without_an_arc_has_the_rack_root(self):
        params = replace(BASE, driver=GearSpec(teeth=18, profile_shift=0.0), driven=GearSpec(teeth=15, profile_shift=0.0),
                         root_fillet_method="mating_optimized")
        made = make_set(params)
        self.assertIsNone(made.gear("planet").fillet_info)
        self.assertTrue(any("rack fillet is used" in text for _, text in planetary.notes_of(made)))

    def test_planet_keeps_its_own_values_in_the_ring(self):
        """Every value of gear 2 arrives at the planet, and every one of the ring at the ring."""

        params = replace(BASE, root_fillet_method="shaper_trochoid", driven_fillet_method="rack_trochoid",
                         driven_addendum_factor=0.95, driven_dedendum_factor=1.3, driven_hob_edge_radius=0.22,
                         driven_tooth_edge_radius=0.05, driven_tip_chamfer_height=0.1, driven_tip_relief=0.01,
                         driven_tip_relief_diameter=38.5, driven_profile_crowning=0.004, driven_hob_protuberance=0.05,
                         driven_face_width=9.0, driven_bore_diameter=8.0, driven_thickness_upper=-0.02,
                         driven_thickness_lower=-0.05,
                         flank_lines=parse_flank_lines({"gear2": {"both": {"C_beta": 0.005}},
                                                        "ring": {"both": {"C_beta": 0.007}}}))
        asked = PlanetaryParameters(addendum_factor=0.8, tip_relief=0.012, tip_relief_diameter=119.0, tip_chamfer=0.15,
                                    face_width=12.0, cutter_teeth=20, rim_diameter=150.0)
        ringed = planetary.ring_pair(params, asked, 60, 42.0, params)
        for value in ("rack_factors", "tip_chamfer", "profile_relief", "profile_modification", "protuberance",
                      "gear_face_width", "bore_diameter", "thickness_deviations", "fillet_method_for"):
            self.assertEqual(getattr(params, value)("driven"), getattr(ringed, value)("driver"), value)
        self.assertEqual(ringed.flank_line("driver", "left").to_dict(), {"C_beta": 0.005})
        self.assertEqual(ringed.flank_line("driven", "left").to_dict(), {"C_beta": 0.007})
        self.assertEqual(ringed.rack_factors("driven"), (0.8, 1.25, 0.2, 0.1))
        self.assertEqual(ringed.profile_relief("driven"), (0.012, 119.0, 0.0, 0.0))
        self.assertEqual(ringed.tip_chamfer("driven")[0], 0.15)
        self.assertEqual((ringed.gear_face_width("driven"), ringed.rim_diameter, ringed.shaper_cutter.teeth),
                         (12.0, 150.0, 20))
        made = make_set(params, asked)
        self.assertLess(max(made.overlaps.values()), planetary.TOUCH)

    def test_tip_shortening_is_in_both_meshes(self):
        params = replace(BASE, driver=GearSpec(teeth=20, profile_shift=0.4), driven=GearSpec(teeth=18, profile_shift=0.4),
                         tip_shortening=True)
        made = make_set(params, PlanetaryParameters(ring_teeth=58, **SHORT))
        pair = gear_core.generate_gear_pair(params)
        self.assertAlmostEqual(made.tip_shortening, pair.analysis.tip_shortening, places=12)
        self.assertGreater(made.tip_shortening, 0.01)
        self.assertAlmostEqual(made.gear("planet").profile.tip_radius, pair.gear2.profile.tip_radius, places=12)
        self.assertAlmostEqual(made.gear("sun").profile.tip_radius, pair.gear1.profile.tip_radius, places=12)


class AssemblyTests(unittest.TestCase):

    def test_angles(self):
        np.testing.assert_allclose(planet_angles(24, 60, 3), 2 * np.pi * np.arange(3) / 3)
        for sun, ring, planets in ((20, 59, 4), (18, 51, 4), (17, 50, 3)):
            with self.assertRaisesRegex(ValueError, "whole number"):
                planet_angles(sun, ring, planets)
            angles = planet_angles(sun, ring, planets, "nearest")
            steps = np.array(angles) * (sun + ring) / (2 * np.pi)
            np.testing.assert_allclose(steps, np.round(steps), atol=1e-9)
            self.assertLessEqual(np.abs(np.array(angles) - 2 * np.pi * np.arange(planets) / planets).max(),
                                 np.pi / (sun + ring) + 1e-12)

    def test_error_names_teeth_that_fit(self):
        with self.assertRaises(ValueError) as caught:
            planet_angles(24, 60, 5)
        self.assertIn("ring of 61 or 56 teeth" if "61 or 56" in str(caught.exception) else "ring of 56 or 61 teeth",
                      str(caught.exception))

    def test_ratios(self):
        """Willis: the sun turns (w_s - w_c) z_s = -(w_r - w_c) z_r."""

        made = made_set("spur")
        zs, _, zr = made.teeth
        found = made.ratios()
        self.assertAlmostEqual((found["ring"] - 1) * zs, zr, places=12)
        self.assertAlmostEqual((found["sun"] - 1) * zr, zs, places=12)
        self.assertAlmostEqual(found["carrier"] * zs, -zr, places=12)

    def test_planets_need_room(self):
        params = replace(BASE, driver=GearSpec(teeth=12, profile_shift=0.3), driven=GearSpec(teeth=30, profile_shift=0.0))
        with self.assertRaisesRegex(ValueError, "Neighbouring planets overlap.*At most 3"):
            make_set(params, PlanetaryParameters(planets=6, ring_teeth=72, **SHORT))

    def test_refused(self):
        for params, asked, text in ((BASE, {"ring_teeth": 18}, "more teeth than a planet"),
                                    (BASE, {"planets": 0}, "from 1 to"), (BASE, {"ring_teeth": -60}, "positive number"),
                                    (BASE, {"ring_teeth": 90}, "does not fit the centre distance|whole number"),
                                    (replace(BASE, driven=GearSpec(teeth=-60, profile_shift=0.0)), {}, "external gear")):
            with self.subTest(asked=asked), self.assertRaisesRegex(ValueError, text):
                make_set(params, PlanetaryParameters(**asked))

    def test_overlap_is_found(self):
        """Gears set too close overlap by what the rolled check says."""

        mesh = made_set("spur").sun_mesh
        closer = replace(mesh, analysis=replace(mesh.analysis, center_distance=mesh.analysis.center_distance - 0.5))
        self.assertGreater(planetary.rolled_overlap(closer, 24, 18), 0.03)


class RunTests(unittest.TestCase):

    def run_main(self, folder, *args):
        out = StringIO()
        with redirect_stdout(out), redirect_stderr(out), self.assertRaises(SystemExit) as stop:
            main.main(["--headless", "--output-dir", folder, *args])
        return stop.exception.code, out.getvalue()

    def test_files_and_load_again(self):
        import ezdxf

        with tempfile.TemporaryDirectory() as folder:
            code, out = self.run_main(folder, "--planetary", "--module", "2", "--z1", "24", "--z2", "18", "--x1", "0",
                                      "--ring-addendum", "0.8", "--bore", "10", "--dxf-reference", "--name", "a")
            self.assertEqual(code, 0, out)
            self.assertIn("3.5 sun to carrier", out)
            for ending in (".dxf", "_sun.dxf", "_planet.dxf", "_ring.dxf", ".png", ".txt", ".json"):
                self.assertTrue(os.path.exists(os.path.join(folder, "a" + ending)), ending)
            layers = {layer.dxf.name for layer in ezdxf.readfile(os.path.join(folder, "a.dxf")).layers}
            self.assertTrue({"SUN", "PLANET", "RING", "REFERENCE"} <= layers)
            with open(os.path.join(folder, "a.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["planetary"]["teeth_sun_planet_ring"], [24, 18, 60])
            code, out = self.run_main(folder, "--params", os.path.join(folder, "a.json"), "--planets", "4", "--name", "b")
            self.assertEqual(code, 0, out)
            self.assertIn("planets at 0, 90, 180, 270 deg", out)
            self.assertIn("4 planets 18, ring 60", out)

    def test_option_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            for args, text in ((["--planets", "3"], "only for a planetary set"),
                               (["--planetary", "--torque", "5"], "not used by a planetary set: --torque"),
                               (["--planetary", "--rim-diameter", "200"], "--ring-rim-diameter"),
                               (["--planetary", "--rack"], "different kinds"),
                               (["--planetary", "--ring-tip-relief-diameter", "90"], "no effect without --ring-tip-relief"),
                               (["--planetary", "--ring-cutter-teeth", "20", "--ring-fillet-method", "rack_trochoid"],
                                "no effect without --ring-fillet-method")):
                with self.subTest(args=args):
                    code, out = self.run_main(folder, *args)
                    self.assertNotEqual(code, 0)
                    self.assertIn(text, out)
            self.assertEqual(os.listdir(folder), [])


@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
@split_cases
class SolidTests(unittest.TestCase):

    CASES = {"helical": CASES["helical_unequal"],
             "herringbone": (replace(HELICAL, herringbone=True, herringbone_gap=2.0),
                             PlanetaryParameters(planets=2, **SHORT))}

    @for_cases("helical", "herringbone")
    def test_parts_share_no_volume(self, case):
        """In the set every part is a valid solid where it belongs, and no two of them overlap."""

        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.BRepGProp import BRepGProp
        from OCP.GProp import GProp_GProps

        from fine_gear_profile_generator.cad import planetary_solid

        def volume(shape):
            found = GProp_GProps()
            BRepGProp.VolumeProperties_s(shape, found)
            return found.Mass(), found.CentreOfMass()

        made = make_set(*self.CASES[case])
        solids = planetary_solid.placed(made, {part: planetary_solid.part_solid(made, part, 0.002) for part in planetary.PARTS})
        self.assertEqual(len(solids), 2 + made.asked.planets)
        by_name = dict(solids)
        for name, solid in solids:
            self.assertTrue(BRepCheck_Analyzer(solid).IsValid(), name)
            self.assertGreater(volume(solid)[0], 100.0)
        for k, angle in enumerate(made.angles, 1):
            planet = by_name[f"Planet {k}"]
            centre = volume(planet)[1]
            self.assertAlmostEqual(np.hypot(centre.X(), centre.Y()), made.centre_distance, places=3)
            self.assertAlmostEqual(np.cos(np.arctan2(centre.Y(), centre.X()) - angle), 1.0, places=8)
            if k > 2:
                continue
            for other in ("Sun", "Ring"):
                common = BRepAlgoAPI_Common(planet, by_name[other])
                self.assertTrue(common.IsDone())
                self.assertLess(volume(common.Shape())[0], 1e-6, other)


if __name__ == "__main__":
    unittest.main()
