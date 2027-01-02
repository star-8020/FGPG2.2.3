"""Racks (core.rack): the written files are read again and measured with code of their own."""

import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from functools import lru_cache
from io import StringIO

import ezdxf
import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import gear_core, rack
from fine_gear_profile_generator.core.models import GearSpec, ShaperCutterParameters, parse_flank_lines
from fine_gear_profile_generator.core.rack import RackParameters, make_rack_pair
from fine_gear_profile_generator.io import rack_exporter
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.utils import config_manager, output_naming

BASE = config_manager.get_default_gear_pair_parameters(config_manager.load_app_config())


def given(teeth=20, shift=0.0, **values):
    return replace(BASE, driver=GearSpec(teeth=teeth, profile_shift=shift), **values)


CASES = {
    "spur": (given(module=2.0, backlash_factor=0.02, face_width=12.0), RackParameters(teeth=7, height=20.0)),
    "helical right": (given(shift=0.2, module=2.0, backlash_factor=0.02, helix_angle_deg=20.0, face_width=15.0),
                      RackParameters(teeth=8)),
    "helical left": (given(17, 0.3, module=3.0, backlash_factor=0.03, helix_angle_deg=30.0, helix_hand="left",
                           tooth_edge_radius=0.05, driven_tip_chamfer_height=0.3, driven_tip_chamfer_angle_deg=45.0,
                           face_width=20.0), RackParameters(length=90.0)),
    "offset": (given(25, -0.2, module=1.5, helix_angle_deg=35.0, face_width=10.0, driven_face_width=14.0,
                     axial_offset=-3.0, driven_addendum_factor=0.9, driven_tooth_edge_radius=0.15),
               RackParameters(teeth=12)),
    "shaper": (given(14, 0.4, root_fillet_method="shaper_trochoid", shaper_cutter=ShaperCutterParameters(teeth=20),
                     face_width=6.0), RackParameters(teeth=6)),
}


@lru_cache(maxsize=None)
def pair_of(name):
    return make_rack_pair(*CASES[name])


# --- reading a DXF file -------------------------------------------------------------------------

def _xy(v):
    return np.array([v[0], v[1]], dtype=float)


def _points(e):
    kind = e.dxftype()
    if kind == "LINE":
        return np.array([_xy(e.dxf.start), _xy(e.dxf.end)])
    if kind == "ARC":
        a0, a1 = np.radians([e.dxf.start_angle, e.dxf.end_angle])
        a = np.linspace(a0, a1 + (2 * np.pi if a1 < a0 else 0.0), 100)
        return _xy(e.dxf.center) + e.dxf.radius * np.column_stack([np.cos(a), np.sin(a)])
    if kind == "ELLIPSE":
        a = np.linspace(e.dxf.start_param, e.dxf.end_param, 200)
        major = _xy(e.dxf.major_axis)
        minor = e.dxf.ratio * np.array([-major[1], major[0]])
        return _xy(e.dxf.center) + np.outer(np.cos(a), major) + np.outer(np.sin(a), minor)
    if not len(e.fit_points):       # a crowned flank of a rack: a parabola by its control points
        return np.array([_xy(v) for v in e.construction_tool().approximate(200)])
    fit = np.array([_xy(v) for v in e.fit_points])
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(fit, axis=0).T))])
    ends = ((1, _xy(e.dxf.start_tangent)), (1, _xy(e.dxf.end_tangent)))
    return CubicSpline(s, fit, bc_type=ends)(np.linspace(0.0, s[-1], 800))


def read_layer(path, layer):
    return [_points(e) for e in ezdxf.readfile(path).modelspace() if e.dxf.layer == layer]


def open_ends(curves):
    """Largest distance from an end of a curve to the nearest end of another."""

    ends = np.array([p[k] for p in curves for k in (0, -1)])
    away = np.hypot(*(ends[:, None] - ends[None]).transpose(2, 0, 1))
    for k in range(0, len(ends), 2):
        away[k:k + 2, k:k + 2] = np.inf
    return float(away.min(axis=1).max())


@split_cases
class RackDrawingTests(unittest.TestCase):

    def files(self, name):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        pair = pair_of(name)
        mesh = rack_exporter.export_mesh_dxf(pair, os.path.join(tmp.name, "a.dxf"), True)
        alone = rack_exporter.export_rack_dxf(pair, os.path.join(tmp.name, "a_rack.dxf"), True)
        return mesh, alone

    @for_cases(*CASES)
    def test_rack_against_its_definition(self, case):
        params, wanted = CASES[case]
        m, b, beta = params.module, params.backlash_factor, np.radians(params.helix_angle_deg)
        alpha = np.radians(params.pressure_angle_deg)
        a, d, _, _ = params.rack_factors("driven")
        p_t = np.pi * m / np.cos(beta)
        mesh, alone = self.files(case)
        curves = read_layer(alone, "RACK")
        self.assertLess(open_ends(curves), 1e-9)
        every = np.vstack(curves)
        self.assertAlmostEqual(every[:, 1].max(), a * m, delta=1e-12)
        root = -(d * m + b * m / (2 * np.sin(alpha)))
        levels = [p[0, 1] for p in curves if len(p) == 2 and p[0, 1] == p[1, 1]]
        self.assertLess(min(abs(y - root) for y in levels), 1e-9)
        # Flanks: the longest sloping lines, at alpha_t, pi m / 2 - b m / cos(alpha) thick, one pitch apart.
        flanks = [p for p in curves if len(p) == 2 and abs(p[0, 1] - p[1, 1]) > 1.2 * m and p[0, 0] != p[1, 0]]
        slope = [abs((p[1, 0] - p[0, 0]) / (p[1, 1] - p[0, 1])) for p in flanks]
        np.testing.assert_allclose(slope, np.tan(alpha) / np.cos(beta), rtol=1e-12)
        at = np.sort([p[0, 0] - p[0, 1] * (p[1, 0] - p[0, 0]) / (p[1, 1] - p[0, 1]) for p in flanks])
        np.testing.assert_allclose(at[2:] - at[:-2], p_t, atol=1e-10)
        thick = (0.5 * np.pi * m - b * m / np.cos(alpha)) / np.cos(beta)
        k = int(np.argmin(np.abs(at + 0.5 * thick)))
        self.assertAlmostEqual(at[k], -0.5 * thick, delta=1e-10)
        self.assertAlmostEqual(at[k + 1], 0.5 * thick, delta=1e-10)
        length = wanted.length or wanted.teeth * p_t
        self.assertAlmostEqual(float(np.ptp(every[:, 0])), length, delta=1e-9)
        if wanted.teeth:
            self.assertEqual(len(flanks), 2 * wanted.teeth)
        if wanted.height:
            self.assertAlmostEqual(float(np.ptp(every[:, 1])), wanted.height, delta=1e-12)

    @for_cases(*CASES)
    def test_rolling_play_is_the_backlash(self, case):
        """The pinion of the DXF rolls along its rack: the play of the flanks over one pitch."""

        params, _ = CASES[case]
        m, b, beta = params.module, params.backlash_factor, np.radians(params.helix_angle_deg)
        alpha = np.radians(params.pressure_angle_deg)
        r, p_t = 0.5 * m * params.driver.teeth / np.cos(beta), np.pi * m / np.cos(beta)
        datum = -(r + params.driver.profile_shift * m)
        mesh, _ = self.files(case)
        pinion = np.vstack(read_layer(mesh, "GEAR_1"))
        teeth = np.vstack(read_layer(mesh, "RACK"))
        top = teeth[:, 1].max()
        self.assertAlmostEqual(top, datum + params.rack_factors("driven")[0] * m, delta=1e-9)
        # Right half of the tooth on the line of centres, as its half width over the height.
        side = teeth[(teeth[:, 0] >= 0) & (teeth[:, 0] <= 0.5 * p_t + 1e-9) & (teeth[:, 1] > datum - 2 * m)]
        side = side[np.lexsort((-side[:, 1], side[:, 0]))]
        play = []
        for turn in np.linspace(-np.pi / params.driver.teeth, np.pi / params.driver.teeth, 25):
            c, s = np.cos(turn), np.sin(turn)
            x = pinion[:, 0] * c - pinion[:, 1] * s - r * turn
            y = pinion[:, 0] * s + pinion[:, 1] * c
            x, y = x[y < top], y[y < top]
            x = (x + 0.5 * p_t) % p_t - 0.5 * p_t
            half = np.interp(-y, -side[:, 1], side[:, 0])
            play.append([np.min(np.where(x >= 0, x, x + p_t) - half), np.min(np.where(x <= 0, -x, p_t - x) - half)])
        along = b * m / (np.cos(alpha) * np.cos(beta))       # each side, with the tooth in the middle
        np.testing.assert_allclose(play, along, atol=1.5e-4)
        self.assertAlmostEqual(pair_of(case).mesh_data()["backlash_along_rack_mm"], 2 * along, delta=1e-12)
        reach = np.hypot(*pinion.T)
        data = pair_of(case).mesh_data()
        root = -(params.rack_factors("driven")[1] * m + b * m / (2 * np.sin(alpha)))
        self.assertAlmostEqual(-reach.max() - (datum + root), data["pinion_tip_to_rack_root_mm"], delta=1e-9)
        self.assertAlmostEqual(-reach.min() - top, data["rack_tip_to_pinion_root_mm"], delta=1e-9)

    def test_normal_section_of_a_helical_rack(self):
        _, alone = self.files("helical right")
        doc = ezdxf.readfile(alone)
        radii = {round(e.dxf.radius, 9) for e in doc.modelspace() if e.dxftype() == "ARC"
                 and e.dxf.layer == "RACK_NORMAL"}
        self.assertEqual(radii, {0.2, 0.4})                  # e m_n and c m_n
        self.assertTrue(any(e.dxftype() == "ELLIPSE" for e in doc.modelspace() if e.dxf.layer == "RACK"))
        _, spur = self.files("spur")
        self.assertFalse(read_layer(spur, "RACK_NORMAL"))


class RackTests(unittest.TestCase):

    def test_limit_of_a_gear_pair(self):
        """A rack is the gear 2 of ever more teeth."""

        for beta in (0.0, 20.0):
            # Sharp tips: the tip round of a gear is an arc in the transverse section, a rack's in the normal one.
            params = given(21, 0.3, helix_angle_deg=beta, face_width=10.0, tooth_edge_radius=0.0)
            data = make_rack_pair(params).mesh_data()
            large = gear_core.generate_gear_pair(replace(params, driven=GearSpec(teeth=100000, profile_shift=0.0)))
            mesh = large.basic.mesh
            self.assertAlmostEqual(data["contact_ratio_nominal"], large.analysis.contact_ratio, delta=1e-4)
            self.assertAlmostEqual(data["contact_ratio_drawn"], large.analysis.contact_ratio_drawn, delta=1e-4)
            self.assertAlmostEqual(data["normal_backlash_mm"], mesh.backlash_normal, delta=1e-6)
            self.assertAlmostEqual(data["backlash_along_rack_mm"], mesh.backlash_circumferential, delta=1e-6)
            self.assertAlmostEqual(data["radial_backlash_mm"], mesh.backlash_radial, delta=1e-5)
            self.assertAlmostEqual(data["pinion_tip_to_rack_root_mm"], large.basic.gear1.tip_clearance, delta=1e-3)
            self.assertAlmostEqual(data["rack_tip_to_pinion_root_mm"], large.basic.gear2.tip_clearance, delta=1e-3)
            self.assertAlmostEqual(data["pinion_active_root_diameter_mm"], large.basic.gear1.active_root_diameter,
                                   delta=1e-4)
            if beta:
                self.assertAlmostEqual(data["overlap_ratio"], large.analysis.overlap_ratio, delta=1e-12)

    def test_pinion_is_gear_1(self):
        params = CASES["helical right"][0]
        own = pair_of("helical right").pinion.profile.segments
        drawn = gear_core.generate_gear_pair(params).gear1.profile.segments
        self.assertEqual(len(own), len(drawn))
        for a, b in zip(own, drawn, strict=True):
            np.testing.assert_array_equal(a.points(), b.points())

    def test_hand_and_sections(self):
        for name, hand in (("helical right", "left"), ("helical left", "right")):
            pair = pair_of(name)
            self.assertEqual(pair.hand, hand)
            # The pinion's space and the rack's tooth move alike along the axis.
            turn = float(rack.model3d.helix_turn(pair.params, "driver", 1.0))   # 1 mm into the gear: z = -1
            self.assertAlmostEqual(-pair.lean, pair.reference_radius * turn, delta=1e-12)

    def test_default_sizes(self):
        pair = make_rack_pair(given(18, module=2.0))
        self.assertEqual(pair.teeth, 18)
        self.assertAlmostEqual(pair.length, 2 * np.pi * pair.reference_radius, delta=1e-9)
        self.assertAlmostEqual(pair.mesh_data()["rack_body_mm"], 6.0, delta=1e-12)

    def test_length(self):
        pitch = np.pi * BASE.module
        pair = make_rack_pair(given(), RackParameters(length=10.3 * pitch))
        self.assertEqual(pair.teeth, 9)
        self.assertTrue(any("not in the middle of a tooth space" in n for n in pair.notes))
        self.assertEqual(make_rack_pair(given(), RackParameters(length=5 * pitch)).notes, [])
        self.assertTrue(any("even number" in n
                            for n in make_rack_pair(given(), RackParameters(length=4 * pitch)).notes))

    def test_full_round_root_and_interference(self):
        """A root radius that is too large is reduced.  The sharp tip of a rack cuts into the root that a
        shaper cutter of few teeth leaves on the pinion, but not into the root a hob leaves."""

        values = {"driven_hob_edge_radius": 0.9, "tooth_edge_radius": 0.0, "backlash_factor": 0.0}
        self.assertEqual(len(make_rack_pair(given(14, 0.4, **values)).warnings), 1)
        pair = make_rack_pair(given(14, 0.4, root_fillet_method="shaper_trochoid",
                                    shaper_cutter=ShaperCutterParameters(teeth=20), **values))
        limit = (np.pi / 4 - 1.25 * np.tan(np.radians(20))) * np.cos(np.radians(20)) / (1 - np.sin(np.radians(20)))
        self.assertAlmostEqual(pair.root_round, limit, delta=1e-12)
        self.assertLess(rack.chain_gap(pair.outline()), 1e-12)
        self.assertEqual(len(pair.warnings), 2)
        self.assertIn("reduced from 0.9", pair.warnings[0])
        self.assertIn("Interference", pair.warnings[1])
        self.assertEqual(make_rack_pair(given(14, 0.4)).warnings, [])

    def test_undercut_pinion_is_noted(self):
        pair = make_rack_pair(given(10))
        self.assertEqual(pair.warnings, [])
        self.assertTrue(any("start of the pinion's involute" in n for n in pair.notes))

    def test_tip_round_reduced_to_fit(self):
        pair = make_rack_pair(given(driven_tooth_edge_radius=3.0, backlash_factor=0.0))
        self.assertTrue(any("tip round e is reduced" in w for w in pair.warnings))
        self.assertAlmostEqual(pair.half_tooth[0].start[0], 0.0)
        self.assertEqual(pair.half_tooth[0].role, "tip_round")   # no tip line is left

    def test_pin(self):
        """The pin touches both flanks of the space at the datum line."""

        pair = pair_of("spur")
        diameter, height = pair.pin()
        y = height - pair.pitch_line_height - 0.5 * diameter   # centre over the datum line
        x = 0.5 * pair.normal_pitch                           # on the middle of the space
        t = np.tan(pair.alpha)
        away = abs(x - 0.5 * pair.tooth_thickness + y * t) * np.cos(pair.alpha)
        self.assertAlmostEqual(away, 0.5 * diameter, delta=1e-12)

    def test_refused(self):
        for params, wanted, text in (
                (given(-40), {}, "external gear"),
                (given(helix_angle_deg=20.0, herringbone=True), {}, "herringbone"),
                (given(), {"height": 2.0}, "tooth depth"),
                (given(), {"length": 1.0}, "one pitch"),
                (given(driven_addendum_factor=2.3), {}, "pointed"),
                (given(driven_dedendum_factor=2.3), {}, "dedendum"),
                (given(driven_tip_chamfer_height=0.05, driven_tip_chamfer_angle_deg=30.0), {}, "higher than its tip")):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                make_rack_pair(params, RackParameters(**wanted))
        for wanted in ({"teeth": 0}, {"teeth": 3, "length": 9.0}, {"length": -1.0}, {"height": 0.0}):
            with self.subTest(wanted=wanted), self.assertRaises(ValueError):
                RackParameters(**wanted)

    def test_unused_values_are_named(self):
        pair = make_rack_pair(given(center_distance=30.0, driven_tip_relief=0.01, driven_tip_relief_diameter=30.0,
                                    torque_t1=5.0))
        note = next(n for n in pair.notes if n.startswith("Not used"))
        for text in ("centre distance", "profile modifications of gear 2", "torque"):
            self.assertIn(text, note)


# Profile modifications for module 2 (mm), and flank line modifications of the rack.
MODIFIED = {"tip_relief": 0.02, "tip_relief_start": 0.8, "root_relief": 0.015, "root_relief_start": -0.9,
            "profile_slope": 0.005, "profile_crowning": 0.01}
LEAD = {"gear2": {"left": {"C_beta": 0.01}, "right": {"C_beta": 0.01, "C_beta_I": 0.01, "L_C_beta_I": 3.0,
                                                      "S_beta": 0.01, "C_H_beta": 0.004}}}
MODIFIED_CASES = {
    "spur": (given(module=2.0, backlash_factor=0.02, face_width=12.0), {}),
    "helical": (given(module=2.0, backlash_factor=0.02, helix_angle_deg=25.0, face_width=12.0), {}),
    "chamfer": (given(module=2.0, face_width=12.0, driven_tip_chamfer_height=0.3), {"profile_slope": -0.01}),
    "lead": (given(module=2.0, backlash_factor=0.02, helix_angle_deg=25.0, helix_hand="left", face_width=12.0,
                   flank_lines=parse_flank_lines(LEAD)), {}),
}


def modified_pair(name):
    params, extra = MODIFIED_CASES[name]
    return make_rack_pair(params, RackParameters(teeth=4, **{**MODIFIED, **extra}))


def wanted_half(pair, y, depth=0.0, side="right"):
    """Half tooth thickness in the normal section from the definitions: straight flank less the amounts,
    normal to the flank in the transverse section and linear or quadratic in the height."""

    p, a = pair.params, pair.asked
    alpha, beta, m = np.deg2rad(p.pressure_angle_deg), np.deg2rad(p.helix_angle_deg), p.module
    _, dedendum, root, tip = p.rack_factors("driven")
    chamfer = p.tip_chamfer("driven")[0]
    low = -(dedendum * m + p.backlash_factor * m / (2 * np.sin(alpha))) + root * m * (1 - np.sin(alpha))
    high = p.rack_factors("driven")[0] * m - (chamfer or tip * m * (1 - np.sin(alpha)))
    u = (y - low) / (high - low)
    amount = a.tip_relief * np.clip((y - a.tip_relief_start) / (high - a.tip_relief_start), 0, None)
    amount = amount + a.root_relief * np.clip((a.root_relief_start - y) / (a.root_relief_start - low), 0, None)
    amount = amount + (a.profile_slope * u if a.profile_slope > 0 else -a.profile_slope * (1 - u))
    amount = amount + a.profile_crowning * (2 * u - 1) ** 2
    if p.flank_lines:
        t = depth / pair.face_width
        amount = amount + 0.01 * (2 * t - 1) ** 2
        if side == "right":
            amount = amount + 0.01 * max(0.0, 1 - depth / 3) + 0.01 * (u - 0.5) * t + 0.004 * t
    transverse = np.arctan(np.tan(alpha) / np.cos(beta))
    return (np.pi * m / 4 - p.backlash_factor * m / (2 * np.cos(alpha)) - y * np.tan(alpha)
            - amount * np.cos(beta) / np.cos(transverse))


@split_cases
class ModifiedRackTests(unittest.TestCase):

    @for_cases(*MODIFIED_CASES)
    def test_flanks_and_joints(self, case):
        pair = modified_pair(case)
        for depth in (0.0, 1.0, 7.0, 12.0):
            tooth = pair.teeth_at(depth, 0, 0)
            self.assertLess(rack.chain_gap(tooth), 1e-12)
            for curve in tooth:
                if curve.role == "flank":
                    x, y = curve.sample(50).T
                    side = "right" if x[0] > 0 else "left"
                    np.testing.assert_allclose(np.abs(x), wanted_half(pair, y, depth, side), rtol=0, atol=1e-12)
            # The fillet and the round are tangent to the flank: the normal at the joint is the arc's radius.
            for first, second in zip(tooth[:-1], tooth[1:], strict=True):
                if {first.role, second.role} in ({"flank", "root_fillet"}, {"flank", "tip_round"}):
                    arc, flank = (first, second) if first.arc else (second, first)
                    points = flank.sample(20001)
                    joint, along = ((points[0], points[1] - points[0]) if flank is second
                                    else (points[-1], points[-1] - points[-2]))
                    radial = (joint - np.array(arc.arc[:2])) / arc.arc[2]
                    self.assertLess(abs(radial @ along) / np.hypot(*along), 1e-5)

    def test_report_and_pin(self):
        pair = modified_pair("lead")
        text = "\n".join(rack.report_lines(pair))
        for part in ("tip relief C_alpha_a = 0.0200 mm from +0.8000 mm", "profile crowning C_alpha = 0.0100 mm",
                     "left flank line C_beta = 0.01", "before modification"):
            self.assertIn(part, text)
        # The pin touches both modified flanks.
        pair = modified_pair("helical")
        diameter, height = pair.pin()
        y = height - pair.pitch_line_height - 0.5 * diameter
        heights = np.linspace(pair.root_form, pair.tip_form, 200001)
        x = 0.5 * pair.normal_pitch - wanted_half(pair, heights)
        self.assertAlmostEqual(float(np.hypot(x, heights - y).min()), 0.5 * diameter, delta=1e-8)
        self.assertLess(height, make_rack_pair(pair.params, RackParameters(teeth=4)).pin()[1])

    def test_unmodified_rack_keeps_its_lines_and_arcs(self):
        pair = pair_of("helical right")
        again = rack._half_tooth(pair.sizes, pair.asked)
        self.assertEqual([c.role for c in again], [c.role for c in pair.half_tooth])
        for a, b in zip(again, pair.half_tooth, strict=True):
            self.assertEqual(a.kind, b.kind)
            np.testing.assert_allclose(a.points, b.points, rtol=0, atol=1e-12)

    def test_refused(self):
        params = MODIFIED_CASES["spur"][0]
        for wanted, text in (({"tip_relief": 0.01}, "where the tip relief"), ({"tip_relief": -0.01}, "not be negative"),
                             ({"profile_crowning": -1.0}, "not be negative"),
                             ({"tip_relief": 0.01, "tip_relief_start": 1.99}, "must start on the flank"),
                             ({"profile_crowning": 0.01, "crowning_centre": -3.0}, "have its centre"),
                             ({"tip_relief": 0.01, "tip_relief_start": -0.5, "root_relief": 0.01,
                               "root_relief_start": 0.5}, "overlap"),
                             ({"tip_relief": 3.0, "tip_relief_start": 0.0}, "no room")):
            with self.subTest(wanted=wanted), self.assertRaisesRegex(ValueError, text):
                make_rack_pair(params, RackParameters(**wanted))
        for mod, text in (({"C_Ta": 0.01, "xi_Ta": 20.0}, "roll angles"),
                          ({"topography": {"b_y": [0.0, 12.0], "d_y": [30.0, 40.0], "C": [[0.0, 0.01], [0.01, 0.0]]}},
                           "diameters")):
            with self.subTest(mod=mod), self.assertRaisesRegex(ValueError, text):
                make_rack_pair(replace(params, flank_lines=parse_flank_lines({"gear2": {"both": mod}})))

    def test_dxf(self):
        pair = modified_pair("helical")
        with tempfile.TemporaryDirectory() as tmp:
            path = rack_exporter.export_rack_dxf(pair, os.path.join(tmp, "r.dxf"))
            splines = [e for e in ezdxf.readfile(path).modelspace() if e.dxftype() == "SPLINE"]
            self.assertTrue(splines)
            cos_b = np.cos(pair.beta)
            for e in splines:
                if e.dxf.layer != "RACK":
                    continue
                self.assertEqual(e.dxf.degree, 2)
                points = np.array([[v[0], v[1]] for v in e.control_points])
                t = np.linspace(0, 1, 21)[:, None]
                x, y = ((1 - t) ** 2 * points[0] + 2 * t * (1 - t) * points[1] + t ** 2 * points[2]).T
                away = np.abs((x * cos_b + 0.5 * pair.normal_pitch) % pair.normal_pitch - 0.5 * pair.normal_pitch)
                np.testing.assert_allclose(away, wanted_half(pair, y), rtol=0, atol=1e-9)

    @pytest.mark.step
    @unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
    @for_cases("helical", "lead")
    def test_solid(self, case):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.BRepTools import BRepTools
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS

        from fine_gear_profile_generator.cad import rack_solid, validation
        pair = modified_pair(case)
        shape = rack_solid.rack_solid(pair)
        _, report, _ = validation.step_round_trip(shape)
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        hand = 1.0 if pair.params.helix_hand == "right" else -1.0
        explorer, found = TopExp_Explorer(shape, TopAbs_FACE), 0
        while explorer.More():
            face = TopoDS.Face_s(explorer.Current())
            explorer.Next()
            surface = BRepAdaptor_Surface(face)
            if surface.GetType() in (GeomAbs_Plane, GeomAbs_Cylinder):
                continue
            u0, u1, v0, v1 = BRepTools.UVBounds_s(face)
            points = np.array([[p.X(), p.Y(), p.Z()] for u in np.linspace(u0, u1, 7) for v in np.linspace(v0, v1, 7)
                               for p in [surface.Value(u, v)]])
            points = points[(points[:, 1] > pair.root_form + 0.05) & (points[:, 1] < pair.tip_form - 0.05)]
            if len(points) < 10:
                continue
            found += 1
            x = (points[:, 0] - hand * np.tan(pair.beta) * points[:, 2]) * np.cos(pair.beta)
            x = (x + 0.5 * pair.normal_pitch) % pair.normal_pitch - 0.5 * pair.normal_pitch
            side = "right" if np.median(x) > 0 else "left"
            for (_, y, z), at in zip(points, x, strict=True):
                self.assertAlmostEqual(abs(at), float(wanted_half(pair, y, -z, side)), delta=1e-6)
        self.assertGreaterEqual(found, 3 * 2 * 3)


class RackCommandLineTests(unittest.TestCase):

    def run_main(self, tmp, *args):
        out, err = StringIO(), StringIO()
        with self.assertRaises(SystemExit) as stop, redirect_stdout(out), redirect_stderr(err):
            main.main(["--headless", "--output-dir", tmp, *args])
        return stop.exception.code, out.getvalue(), err.getvalue(), sorted(os.listdir(tmp))

    def test_run_and_run_again_from_its_record(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as again:
            code, out, err, files = self.run_main(tmp, "--rack", "--z1", "15", "--helix-angle", "12", "--helix-hand",
                                                  "left", "--rack-teeth", "5", "--rack-height", "9", "--addendum-2",
                                                  "0.9", "--pin-diameter", "1.9")
            self.assertEqual(code, 0, err)
            base = files[0][:-len(".dxf")]
            self.assertRegex(base, r"^FGPG_rack_m1_z15x0")
            self.assertEqual(files, sorted(base + e for e in (".dxf", "_rack.dxf", ".png", ".txt", ".json")))
            self.assertIn("right hand (the pinion left hand)", out)
            self.assertIn("Mounting", out)
            with open(os.path.join(tmp, base + ".json"), encoding="utf-8") as handle:
                first = json.load(handle)
            self.assertEqual(first["rack"]["rack_teeth"], 5)
            # The record switches the rack on by itself; a length given directly replaces the number of teeth.
            code, _, err, files = self.run_main(again, "--params", os.path.join(tmp, base + ".json"), "--name", "b")
            self.assertEqual(code, 0, err)
            with open(os.path.join(again, "b.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["rack"], first["rack"])
            code, _, err, _ = self.run_main(again, "--params", os.path.join(tmp, base + ".json"), "--name", "c",
                                            "--rack-length", "40")
            self.assertEqual(code, 0, err)
            with open(os.path.join(again, "c.json"), encoding="utf-8") as handle:
                self.assertAlmostEqual(json.load(handle)["rack"]["rack_length_mm"], 40.0)

    def test_modifications_run_again_from_their_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err, _ = self.run_main(tmp, "--rack", "--z1", "15", "--name", "a", "--rack-tip-relief", "0.01",
                                              "--rack-tip-relief-start", "0.4", "--rack-profile-crowning", "0.005")
            self.assertEqual(code, 0, err)
            self.assertIn("tip relief C_alpha_a = 0.0100 mm from +0.4000 mm", out)
            code, again, err, _ = self.run_main(tmp, "--params", os.path.join(tmp, "a.json"), "--name", "b")
            self.assertEqual(code, 0, err)
            self.assertIn("profile crowning C_alpha = 0.0050 mm", again)

    def test_options_that_do_not_fit_are_refused(self):
        for args, text in ((("--rack", "--z2", "30"), "--z2"), (("--rack", "--x2", "0.1"), "--x2"),
                           (("--rack", "--tip-relief-2", "0.01"), "--tip-relief-2"),
                           (("--rack", "--torque", "3"), "--torque"), (("--rack", "--tool-radius", "0.5"), "--tool-radius"),
                           (("--rack", "--ka", "1.2"), "--ka"), (("--rack", "--bevel"), "--bevel"),
                           (("--rack-teeth", "5"), "--rack-teeth"), (("--rack", "--helix-hand", "left"), "--helix-angle"),
                           (("--rack", "--rack-teeth", "5", "--rack-length", "30"), "not both"),
                           (("--rack", "--rack-tip-relief", "0.01"), "where the tip relief of the rack starts"),
                           (("--rack", "--rack-crowning-centre", "0.1"), "no effect without --rack-profile-crowning"),
                           (("--rack-profile-slope", "0.01"), "--rack-profile-slope")):
            with self.subTest(args=args), tempfile.TemporaryDirectory() as tmp:
                code, _, err, files = self.run_main(tmp, *args)
                self.assertNotEqual(code, 0)
                self.assertIn(text, err)
                self.assertEqual(files, [])

    def test_names(self):
        params = given(21, 0.2, module=2.0, helix_angle_deg=20.0)
        self.assertEqual(output_naming.describe_rack(params, RackParameters(teeth=30)), "rack_m2_z21x0.2_n30_beta20R")
        self.assertEqual(output_naming.describe_rack(params, RackParameters(length=200.0)),
                         "rack_m2_z21x0.2_L200_beta20R")


@split_cases
@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class RackSolidTests(unittest.TestCase):

    @for_cases(*CASES)
    def test_rack_solid(self, case):
        from fine_gear_profile_generator.cad import rack_solid, validation
        pair = pair_of(case)
        before, after, unit = validation.step_round_trip(rack_solid.rack_solid(pair))
        self.assertEqual(unit, "mm")
        for report in (before, after):
            self.assertTrue(report.valid)
            self.assertEqual(report.solids, 1)
        if CASES[case][1].teeth:
            # Whole pitches: every section has the same area.
            half = np.vstack([c.sample(3000) for c in pair.half_tooth])
            area = 2 * np.sum(0.5 * (half[1:, 1] + half[:-1, 1]) * np.diff(half[:, 0])) / pair.normal_pitch
            self.assertAlmostEqual(after.volume / ((area + pair.pitch_line_height) * pair.length * pair.face_width),
                                   1.0, delta=1e-7)
        x0, y0, z0, x1, y1, z1 = after.bounds
        np.testing.assert_allclose([x0, x1, y0, y1, z0, z1],
                                   [pair.first_end, pair.first_end + pair.length, -pair.pitch_line_height,
                                    pair.addendum, -pair.face_width, 0.0], atol=1e-6)

    def faces(self, shape):
        from OCP.BRepAdaptor import BRepAdaptor_Surface
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS
        explorer = TopExp_Explorer(shape, TopAbs_FACE)
        while explorer.More():
            yield BRepAdaptor_Surface(TopoDS.Face_s(explorer.Current()))
            explorer.Next()

    def test_flank_planes_and_cylinders(self):
        from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane

        from fine_gear_profile_generator.cad import rack_solid
        pair = pair_of("helical right")
        alpha, beta = pair.alpha, pair.beta
        # A right-hand pinion: its rack's teeth run to +x with +z.
        normal = np.array([np.cos(alpha) * np.cos(beta), np.sin(alpha), -np.cos(alpha) * np.sin(beta)])
        found, radii = 0, set()
        for face in self.faces(rack_solid.rack_solid(pair)):
            if face.GetType() == GeomAbs_Plane:
                d = face.Plane().Axis().Direction()
                v = np.array([d.X(), d.Y(), d.Z()])
                away = min(np.linalg.norm(np.cross(v, n)) for n in (normal, normal * [-1, 1, -1]))
                found += away < 1e-9
            else:
                self.assertEqual(face.GetType(), GeomAbs_Cylinder)
                radii.add(round(face.Cylinder().Radius(), 9))
        self.assertGreaterEqual(found, 2 * pair.teeth)
        self.assertEqual(radii, {0.2, 0.4})

    @for_cases("spur", "helical right", "offset")
    def test_solids_in_mesh(self, case):
        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape

        from fine_gear_profile_generator.cad import rack_solid, solid, validation
        params = replace(CASES[case][0], face_width=3.0)     # narrow parts: the distances take long
        params = replace(params, driven_face_width=4.0, axial_offset=-0.5)
        pair = make_rack_pair(params, RackParameters(teeth=3))
        pinion = rack_solid.placed_pinion(pair, solid.gear_solid(pair.params, "driver", rack_solid._as_result(pair)))
        body = rack_solid.placed_rack(pair, rack_solid.rack_solid(pair))

        def moved(by):
            return solid._moved(body, 0.0, 0.0, (by, 0.0))

        gap = BRepExtrema_DistShapeShape(pinion, body).Value()
        self.assertAlmostEqual(gap, params.backlash_factor * params.module, delta=2e-4)   # half of j_bn
        half = 0.5 * pair.mesh_data()["backlash_along_rack_mm"]
        for side in (1.0, -1.0):
            self.assertLess(BRepExtrema_DistShapeShape(pinion, moved(side * half)).Value(), 2e-4)
            close = validation.check_shape(BRepAlgoAPI_Common(pinion, moved(side * (half - 3e-4))).Shape())
            self.assertEqual(close.solids, 0)
            deep = validation.check_shape(BRepAlgoAPI_Common(pinion, moved(side * (half + 0.01))).Shape())
            self.assertGreater(deep.volume, 1e-4)

    def test_files(self):
        params, wanted = CASES["helical right"]
        pair = pair_of("helical right")
        with tempfile.TemporaryDirectory() as tmp:
            report, paths = rack_exporter.write_rack_pair(pair, tmp, "a", {}, step=True, step_tolerance=0.005)
            self.assertEqual([os.path.basename(p) for p in paths["step"]], ["a.step", "a_gear1.step", "a_rack.step"])
            self.assertIn("STEP accuracy", report)
            with open(paths["step"][0], encoding="utf-8") as handle:
                text = handle.read()
            self.assertIn("'Rack'", text)
            self.assertIn("'Gear 1'", text)
        with self.assertRaisesRegex(ValueError, "face width"):
            from fine_gear_profile_generator.cad import rack_solid
            rack_solid.rack_solid(make_rack_pair(replace(params, face_width=0.0), wanted))


if __name__ == "__main__":
    unittest.main()
