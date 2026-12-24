"""2D views of bevel gear pairs: drawing (DXF), preview and their geometry (issue #45)."""

import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from fine_gear_profile_generator.core import bevel_drawing as bd
from fine_gear_profile_generator.core.bevel import polar_azimuth
from fine_gear_profile_generator.core.bevel_blank import BevelGearPair, SpiralBevelPair, blank

STRAIGHT = BevelGearPair(teeth1=10, teeth2=30, module=3, face_width=20)  # gear 1 undercut
SPIRAL = SpiralBevelPair(teeth1=12, teeth2=20, module=2, face_width=6, spiral_angle_deg=35)
UNDERCUT = SpiralBevelPair(teeth1=8, teeth2=30, module=3, face_width=15, spiral_angle_deg=35)
# Gear 2's root fillets meet above the root cone toward the toe (no bottom land there).
MEETING = SpiralBevelPair(teeth1=10, teeth2=40, module=3, face_width=20, spiral_angle_deg=35)
TAPERED = SpiralBevelPair(teeth1=12, teeth2=20, module=2, face_width=6, spiral_angle_deg=35, depth="tapered",
                          lengthwise_crowning1=0.01)
HOBBED = SpiralBevelPair(teeth1=12, teeth2=20, module=2, face_width=6, spiral_angle_deg=35, cutting="face_hobbing",
                         blade_groups=3, lengthwise_crowning2=0.01, bias1=-0.004)
STRAIGHT_PARALLEL = replace(STRAIGHT, dedendum_factor=1.4, tip_cone="parallel")
TAPERED_PARALLEL = replace(TAPERED, dedendum_factor=1.4, tip_cone="parallel")
HOBBED_PARALLEL = replace(TAPERED_PARALLEL, cutting="face_hobbing", blade_groups=3)
LOCALISED = SpiralBevelPair(teeth1=12, teeth2=20, module=2, face_width=6, spiral_angle_deg=35,
                            lengthwise_crowning1=0.01, profile_crowning2=0.005, bias1=-0.004)


def _distance_to_section(gear, point, side_name, role):
    """Distance (mm) of a gear point from the tooth on the sphere through it (``role`` of side)."""

    radius = float(np.linalg.norm(point))
    section = gear.model.section(radius)
    side = next(s for s in (section.lower, section.upper) if gear.model.side(s.blade) == side_name)
    curve = section.flank_points if role == "flank" else section.fillet_points
    span = side.flank if role == "flank" else (0.0, 1.0)
    width = span[1] - span[0]
    u = np.linspace(span[0] - 0.05 * width, span[1] + 0.05 * width, 8001)
    gaps = np.linalg.norm(curve(side, u) * radius - point, axis=1)
    best = np.inf
    # Several starts: near the flank's start the curve slows down (close to the envelope's
    # edge), so the nearest sample need not bracket the nearest point.
    for nearest in np.argsort(gaps)[:6]:
        lo, hi = sorted((u[max(nearest - 2, 0)], u[min(nearest + 2, len(u) - 1)]))
        found = minimize_scalar(lambda v: np.linalg.norm(curve(side, v)[0] * radius - point), bounds=(lo, hi),
                                method="bounded", options={"xatol": 1e-14})
        best = min(best, found.fun)
    return best


class BackConeTests(unittest.TestCase):

    def test_spiral_back_cone_lies_on_the_teeth(self):
        # Every point of the outline is on the generated tooth (on its sphere about the apex)
        # and on the back cone (R cos(theta - delta) = R_c), at heel, mean point and toe,
        # also with an undercut pinion and where gear 2's root fillets meet.
        cases = [(SPIRAL, 1), (SPIRAL, 2), (UNDERCUT, 1), (MEETING, 2), (LOCALISED, 1), (LOCALISED, 2),
                 (TAPERED, 1), (TAPERED, 2), (HOBBED, 1), (HOBBED, 2)]
        for pair, number in cases:
            gear = bd.DrawingGear(pair, number)
            for cone_distance in (gear.outer, gear.mean, gear.inner):
                tooth = gear.back_cone_tooth(cone_distance)
                for role, side, phi_t in tooth.parts:
                    points = tooth.point_3d(phi_t)
                    theta, _ = polar_azimuth(points / np.linalg.norm(points, axis=1)[:, None])
                    on_cone = np.linalg.norm(points, axis=1) * np.cos(theta - gear.delta)
                    np.testing.assert_allclose(on_cone, cone_distance, rtol=0, atol=1e-9)
                    if role not in ("flank", "root_fillet"):
                        continue
                    for point in points[::9]:
                        with self.subTest(pair=pair.teeth1, gear=number, R=cone_distance, role=role, side=side):
                            self.assertLess(_distance_to_section(gear, point, side, role), 1e-7)

    def test_spiral_back_cone_parts_and_depths(self):
        gear = bd.DrawingGear(MEETING, 2)
        heel, toe = gear.back_cone_tooth(gear.outer), gear.back_cone_tooth(gear.inner)
        self.assertEqual([role for role, _, _ in heel.parts],
                         ["bottom_land", "root_fillet", "flank", "top_land", "flank", "root_fillet", "bottom_land"])
        # At the toe the fillets meet: no bottom land, the outline starts and ends at the crease.
        self.assertEqual([role for role, _, _ in toe.parts],
                         ["root_fillet", "flank", "top_land", "flank", "root_fillet"])
        first, last = toe.parts[0][2][0], toe.parts[-1][2][-1]
        self.assertAlmostEqual(last[0] - first[0], 2 * math.pi / gear.teeth, places=12)
        self.assertAlmostEqual(last[1], first[1], places=12)
        self.assertGreater(first[1], -gear.dedendum)
        for tooth in (heel, toe):
            t = np.concatenate([p[:, 1] for _, _, p in tooth.parts])
            self.assertAlmostEqual(t.max(), gear.addendum, places=12)
        self.assertAlmostEqual(heel.parts[0][2][0, 1], -gear.dedendum, places=12)
        # The outline is continuous.
        for tooth in (heel, toe):
            for (_, _, a), (_, _, b) in zip(tooth.parts[:-1], tooth.parts[1:], strict=True):
                np.testing.assert_allclose(a[-1], b[0], atol=1e-12)

    def test_tapered_back_cone_depths(self):
        # Tapered depth: on each back cone the tooth reaches the face and root cones through
        # the apex, R tan(theta_a) and R tan(theta_f) from the pitch circle.
        for number in (1, 2):
            gear = bd.DrawingGear(TAPERED, number)
            for cone_distance in (gear.inner, gear.outer):
                tooth = gear.back_cone_tooth(cone_distance)
                t = np.concatenate([p[:, 1] for _, _, p in tooth.parts])
                self.assertAlmostEqual(t.max(), cone_distance * math.tan(gear.model.addendum_angle), places=12)
                self.assertAlmostEqual(t.min(), -cone_distance * math.tan(gear.model.dedendum_angle), places=12)
                self.assertAlmostEqual(gear.tip_offset(cone_distance), t.max(), places=12)

    def test_tip_cone_parallel_to_the_mates_root_cone(self):
        # Every back cone reaches the tip line drawn in the axial section, which keeps the same
        # distance from the mate's root line; the flanks are those of the plain pair.
        for pair in (STRAIGHT_PARALLEL, TAPERED_PARALLEL, HOBBED_PARALLEL):
            gears = {n: bd.DrawingGear(pair, n) for n in (1, 2)}
            for number, gear in gears.items():
                mate, plain = gears[3 - number], bd.DrawingGear(replace(pair, tip_cone="apex"), number)
                tilt = -math.atan(mate.root_offset(1.0))
                clearances = []
                for cone_distance in (gear.inner, gear.mean, gear.outer):
                    with self.subTest(pair=pair, gear=number, R=cone_distance):
                        tooth = gear.back_cone_tooth(cone_distance)
                        t = np.concatenate([p[:, 1] for _, _, p in tooth.parts])
                        self.assertAlmostEqual(t.max(), gear.tip_offset(cone_distance), places=10)
                        clearances.append((-mate.root_offset(cone_distance) - t.max()) * math.cos(tilt))
                        self.assertAlmostEqual(tooth.pitch_thickness,
                                               plain.back_cone_tooth(cone_distance).pitch_thickness, places=8)
                np.testing.assert_allclose(clearances, clearances[0], atol=1e-10)
                given = gear.mean if gear.spiral else gear.outer
                self.assertAlmostEqual(gear.tip_offset(given), plain.tip_offset(given), places=12)

    def test_straight_back_cone(self):
        # Heel: tooth thickness s_e on the virtual pitch circle (the development keeps the
        # arc), addendum and dedendum at the heel; any other back cone shows it scaled.
        for number in (1, 2):
            gear = bd.DrawingGear(STRAIGHT, number)
            b = blank(STRAIGHT, number)
            heel = gear.back_cone_tooth(gear.outer)
            self.assertAlmostEqual(heel.centre_azimuth, 0.0, places=12)
            self.assertAlmostEqual(heel.pitch_thickness * heel.virtual_radius, b.outer_tooth_thickness, delta=1e-8)
            t = np.concatenate([p[:, 1] for _, _, p in heel.parts])
            self.assertAlmostEqual(t.max(), b.addendum, places=10)
            self.assertAlmostEqual(t.min(), -b.dedendum, places=10)
            toe = gear.back_cone_tooth(gear.inner)
            for (_, _, a), (_, _, c) in zip(heel.parts, toe.parts, strict=True):
                np.testing.assert_allclose(c[:, 1], a[:, 1] * gear.inner / gear.outer, atol=1e-12)
                np.testing.assert_allclose(c[:, 0], a[:, 0], atol=1e-14)

    def test_development_keeps_lengths(self):
        # Rolling a cone out flat keeps lengths along it: a finely sampled flank is as long on
        # the development as on the back cone.
        gear = bd.DrawingGear(SPIRAL, 1)
        tooth = gear.back_cone_tooth(gear.outer)
        _, _, flank = next(p for p in tooth.parts if p[0] == "flank")
        fine = np.stack([np.interp(np.linspace(0, 1, 2001), np.linspace(0, 1, len(flank)), flank[:, k])
                         for k in range(2)], -1)
        length_3d = np.linalg.norm(np.diff(tooth.point_3d(fine), axis=0), axis=1).sum()
        length_2d = np.linalg.norm(np.diff(tooth.developed(fine), axis=0), axis=1).sum()
        self.assertAlmostEqual(length_3d, length_2d, delta=1e-6 * length_3d)

    def test_splines_follow_the_teeth(self):
        # A chord-length cubic through the fit points (as CAD draws a spline through them)
        # follows the exact outline between them within 0.05 um.
        counts = bd.FILLET_POINTS, bd.FLANK_POINTS
        try:
            bd.FILLET_POINTS, bd.FLANK_POINTS = 2 * counts[0] - 1, 2 * counts[1] - 1
            fine = {(number, kind): gear.back_cone_tooth(gear.outer)
                    for number, kind, gear in ((n, k, bd.DrawingGear(p, n)) for n in (1, 2)
                                               for k, p in (("spiral", SPIRAL), ("straight", STRAIGHT)))}
        finally:
            bd.FILLET_POINTS, bd.FLANK_POINTS = counts
        for (number, kind), tooth in fine.items():
            for role, _, phi_t in tooth.parts:
                if role not in ("flank", "root_fillet"):
                    continue
                points = tooth.developed(phi_t)
                fit, check = points[::2], points[1::2]
                d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(fit, axis=0), axis=1))]
                spline = CubicSpline(d, fit)
                worst = max(minimize_scalar(lambda v, c=c, f=spline: np.linalg.norm(f(v) - c), bounds=(d[k], d[k + 1]),
                                            method="bounded", options={"xatol": 1e-13}).fun
                            for k, c in enumerate(check))
                with self.subTest(kind=kind, gear=number, role=role):
                    self.assertLess(worst, 5e-5)


class OtherViewTests(unittest.TestCase):

    def test_tooth_traces(self):
        # Straight: on the pitch cone the tooth spans the same angle at every cone distance.
        gear = bd.DrawingGear(STRAIGHT, 1)
        radii, low, high = gear.tooth_traces(5)
        np.testing.assert_allclose((high - low) * gear.outer * math.sin(gear.delta),
                                   blank(STRAIGHT, 1).outer_tooth_thickness, rtol=1e-9)
        # Spiral: the tooth's middle crosses the mean cone distance at azimuth 0 and at about
        # the spiral angle (gear 2 of the other hand), on the development (beta_m is the angle
        # of the crown gear's tooth; the gear's tooth is the crown gear's space).
        pair = SPIRAL
        for number, sign in ((1, 1), (2, -1)):
            gear = bd.DrawingGear(pair, number)
            step = 1e-3
            radii = np.array([gear.mean - step, gear.mean, gear.mean + step])
            middle = []
            for radius in radii:
                lo, hi = gear.model.section(float(radius)).half_widths(gear.delta)
                middle.append(0.5 * (lo + hi) * math.sin(gear.delta))
            self.assertAlmostEqual(middle[1], 0.0, places=12)
            angle = math.degrees(math.atan(gear.mean * (middle[2] - middle[0]) / (2 * step)))
            self.assertAlmostEqual(angle, sign * pair.spiral_angle_deg, delta=0.2)

    def test_axial_view(self):
        gears = [bd.DrawingGear(STRAIGHT, n) for n in (1, 2)]
        view = bd.axial_view(gears, (4.0, 10.0))
        # The two pitch cones touch along a common generator from the apex to the heel.
        pitch_ends = {tuple(np.round(line.end, 9)) for line in view.layers[bd.REFERENCE_LAYER]
                      if np.allclose(line.start, 0.0) and abs(np.linalg.norm(line.end) - gears[0].outer) < 1e-9}
        self.assertIn(tuple(np.round(np.array([gears[0].axial(gears[0].outer, 0.0)[1],
                                               gears[0].axial(gears[0].outer, 0.0)[0]]), 9)), pitch_ends)
        self.assertEqual(len(pitch_ends), 3)  # common generator and the two far halves
        # Gear 1: the tip at the heel lies on the tip diameter d_ae; the bore is drawn.
        b = blank(STRAIGHT, 1)
        outline = gears[0].blank_outline(4.0)
        self.assertAlmostEqual(2 * outline[3][0], b.outer_tip_diameter, places=9)
        self.assertEqual(outline[0][0], 2.0)
        self.assertEqual(len(view.layers["BEVEL_1"]), 12)  # 6 lines (with the bore) on each side
        with self.assertRaises(ValueError):
            gears[0].blank_outline(1000.0)


class NormalSectionTests(unittest.TestCase):
    """The tooth in the plane square to its middle line at the mean point."""

    CASES = [(STRAIGHT, 1), (STRAIGHT, 2), (SPIRAL, 1), (SPIRAL, 2), (UNDERCUT, 1), (MEETING, 2), (LOCALISED, 1),
             (TAPERED, 2), (HOBBED, 1), (HOBBED, 2), (STRAIGHT_PARALLEL, 1), (STRAIGHT_PARALLEL, 2),
             (TAPERED_PARALLEL, 1), (HOBBED_PARALLEL, 2)]

    @classmethod
    def setUpClass(cls):
        cls.sections = {(id(p), g): (bd.DrawingGear(p, g), bd.DrawingGear(p, g).normal_section()) for p, g in cls.CASES}

    def test_in_the_plane_and_on_the_teeth(self):
        for pair, number in self.CASES:
            gear, section = self.sections[(id(pair), number)]
            self.assertEqual([r for r, _, _ in section.parts],
                             ["bottom_land", "root_fillet", "flank", "top_land", "flank", "root_fillet", "bottom_land"])
            for (_, _, a), (_, _, b) in zip(section.parts[:-1], section.parts[1:], strict=True):
                np.testing.assert_allclose(a[-1], b[0], atol=1e-9)
            for role, side, wh in section.parts:
                points = section.point_3d(wh)
                np.testing.assert_allclose((points - section.origin) @ section.along, 0.0, atol=1e-9)
                theta, _ = polar_azimuth(points / np.linalg.norm(points, axis=1)[:, None])
                radius = np.linalg.norm(points, axis=1)
                with self.subTest(pair=pair.teeth1, gear=number, role=role, side=side):
                    if role in ("top_land", "bottom_land"):
                        if gear.spiral:
                            cone = gear.model.face_polar if role == "top_land" else gear.model.root_polar
                            expect = np.array([cone(float(r)) for r in radius])
                        else:
                            expect = (np.array([gear.blank.tip_polar(float(r)) for r in radius]) if role == "top_land"
                                      else gear.blank.root_angle)
                        np.testing.assert_allclose(theta, expect, atol=1e-11)
                    elif gear.spiral:
                        for point in points[1:-1:9]:  # the ends: the joins, checked by continuity
                            self.assertLess(_distance_to_section(gear, point, side, role), 1e-7)
                    else:
                        # Straight: every point's direction lies on the tooth of the unit sphere.
                        half = np.array([gear.section.half_thickness(float(t)) for t in theta])
                        _, phi = polar_azimuth(points / radius[:, None])
                        np.testing.assert_allclose(np.abs(phi), half, atol=1e-10)

    def test_chord_and_tip(self):
        for pair, number in self.CASES:
            gear, section = self.sections[(id(pair), number)]
            with self.subTest(pair=pair.teeth1, gear=number):
                ends = section.point_3d(np.array(section.chord))
                theta, phi = polar_azimuth(ends / np.linalg.norm(ends, axis=1)[:, None])
                np.testing.assert_allclose(theta, gear.delta, atol=1e-12)  # on the pitch cone
                for point, name, azimuth in zip(ends, ("lower", "upper"), phi, strict=True):
                    radius = float(np.linalg.norm(point))
                    if gear.spiral:
                        s = gear.model.section(radius)
                        self.assertAlmostEqual(s.azimuth(getattr(s, name), gear.delta), float(azimuth), delta=1e-11)
                    else:
                        half = gear.section.half_thickness(gear.delta)
                        self.assertAlmostEqual(abs(float(azimuth)), half, delta=1e-12)
                tip = section.point_3d(section.tip)[0]
                face = (gear.model.face_polar if gear.spiral else gear.blank.tip_polar)(float(np.linalg.norm(tip)))
                self.assertAlmostEqual(float(polar_azimuth(tip / np.linalg.norm(tip))[0]), face, delta=1e-12)
                a, b = section.chord
                self.assertAlmostEqual(float((section.tip - section.chord_middle) @ (b - a)), 0.0, delta=1e-10)

    def test_classical_chordal_values(self):
        # The usual virtual-gear (Tredgold) approximation in the normal section: a spur gear of
        # pitch diameter d_vn = d_m / (cos(delta) cos^2(beta)), s_c = d_vn sin(s / d_vn),
        # h_c = h_a + d_vn (1 - cos(s / d_vn)) / 2.  The exact section agrees within 2 um (4 um for
        # the 10-tooth straight pinion, where the approximation is coarser).
        for pair, number in ((SPIRAL, 1), (SPIRAL, 2), (HOBBED, 1), (STRAIGHT, 1), (STRAIGHT, 2)):
            gear, section = self.sections[(id(pair), number)]
            r_m, delta, beta = gear.mean, gear.delta, section.spiral_angle
            if gear.spiral:
                s, h_a = pair.tooth_thickness(number), pair.depths(number)[0]
            else:
                ratio = r_m / gear.outer
                s, h_a = gear.blank.outer_tooth_thickness * ratio, gear.blank.addendum * ratio
            d_v = 2 * r_m * math.tan(delta) / math.cos(beta) ** 2
            with self.subTest(pair=pair.teeth1, gear=number):
                tolerance = 2e-3 if gear.spiral else 4e-3
                self.assertAlmostEqual(section.chordal_thickness, d_v * math.sin(s / d_v), delta=tolerance)
                self.assertAlmostEqual(section.chordal_addendum, h_a + d_v * (1 - math.cos(s / d_v)) / 2,
                                       delta=tolerance)
        # Straight: every tooth surface is a cone through the apex, so the section scales with R
        # (here the chord in closed form).
        gear, section = self.sections[(id(STRAIGHT), 1)]
        half, d = gear.section.half_thickness(gear.delta), gear.delta
        chord = 2 * gear.mean * math.sin(d) * math.sin(half) / (math.sin(d) ** 2 * math.cos(half) + math.cos(d) ** 2)
        self.assertAlmostEqual(section.chordal_thickness, chord, places=11)
        self.assertEqual(section.spiral_angle, 0.0)


class NarrowFaceTests(unittest.TestCase):
    """The normal plane is turned by the spiral angle, so across the tooth it reaches cone
    distances about half a pitch times sin(beta) from R_m: on a narrow face it leaves the face
    width (12/20, m 2, beta 35 deg: from about b = 3 mm on), and below about 1.4 mm the chord does."""

    @staticmethod
    def pair(width, cutting="face_milling"):
        return SpiralBevelPair(teeth1=12, teeth2=20, module=2, face_width=width, spiral_angle_deg=35,
                               cutting=cutting)

    @classmethod
    def setUpClass(cls):
        cls.cases = {}
        for cutting in ("face_milling", "face_hobbing"):
            for width in (2, 1):
                pair = cls.pair(width, cutting)
                for number in (1, 2):
                    gear = bd.DrawingGear(pair, number)
                    cls.cases[(cutting, width, number)] = (gear, gear.normal_section())

    def test_flags(self):
        for (cutting, width, number), (_, section) in self.cases.items():
            with self.subTest(cutting=cutting, width=width, gear=number):
                self.assertFalse(section.complete)
                self.assertEqual(section.measurable, width == 2)
        wide = bd.DrawingGear(SPIRAL, 2).normal_section()
        self.assertTrue(wide.complete and wide.measurable)
        straight = bd.DrawingGear(BevelGearPair(teeth1=12, teeth2=20, module=2, face_width=1), 1).normal_section()
        self.assertTrue(straight.complete and straight.measurable)  # the straight plane holds R_m's generator

    def test_runs_split_at_the_face(self):
        for (cutting, width, number), (gear, section) in self.cases.items():
            for role, side, wh in section.parts:
                runs = section.runs(wh)
                with self.subTest(cutting=cutting, width=width, gear=number, role=role, side=side):
                    # Together the runs are the part, joined end to end.
                    np.testing.assert_allclose(runs[0][1][0], wh[0], atol=0)
                    np.testing.assert_allclose(runs[-1][1][-1], wh[-1], atol=0)
                    for (_, a), (_, b) in zip(runs[:-1], runs[1:], strict=True):
                        np.testing.assert_allclose(a[-1], b[0], atol=0)
                        c = section.face_distance(a[-1:])[0]
                        self.assertAlmostEqual(min(abs(c - gear.inner), abs(c - gear.outer)), 0.0, delta=1e-9)
                    for beyond, run in runs:
                        c = section.face_distance(run[1:-1]) if len(run) > 2 else np.array([])
                        if beyond:
                            self.assertTrue(np.all((c < gear.inner) | (c > gear.outer)))
                        else:
                            self.assertTrue(np.all((c >= gear.inner - 1e-9) & (c <= gear.outer + 1e-9)))

    def test_on_the_teeth_beyond_the_face(self):
        # The parts beyond the face are the same tooth surfaces continued.
        for cutting in ("face_milling", "face_hobbing"):
            gear, section = self.cases[(cutting, 1, 2)]
            for role, side, wh in section.parts:
                if role in ("flank", "root_fillet"):
                    for point in section.point_3d(wh)[1:-1:15]:
                        self.assertLess(_distance_to_section(gear, point, side, role), 1e-7)

    def test_drawing_and_report(self):
        import ezdxf

        from fine_gear_profile_generator.core import bevel_report
        from fine_gear_profile_generator.io.bevel_exporter import export_bevel_pair_to_dxf

        for width in (2, 1):
            pair = self.pair(width)
            view = bd.normal_section_view(*self.cases[("face_milling", width, 1)])
            self.assertIn("BEVEL_BEYOND_1", view.layers)
            dimensions = view.layers.get(bd.DIMENSION_LAYER, [])
            report = bevel_report.normal_section_lines(pair)
            if width == 2:
                self.assertEqual(len(dimensions), 2)
                self.assertIn("drawn dashed", report)
                self.assertIn("dashed: beyond the face width", view.title)
            else:
                self.assertEqual(dimensions, [])
                self.assertIn("not measurable", view.title)
                self.assertEqual(report.count("not measurable"), 2)
        with tempfile.TemporaryDirectory() as tmp:
            path = export_bevel_pair_to_dxf(tmp, self.pair(1), "narrow.dxf")
            doc = ezdxf.readfile(path)
            for name in ("BEVEL_BEYOND_2", "BEVEL_ROOT_1"):
                self.assertEqual(doc.layers.get(name).dxf.linetype, "DASHED")
            self.assertEqual(doc.layers.get("BEVEL_1").dxf.linetype, "Continuous")
            msp = doc.modelspace()
            self.assertGreater(len(msp.query('SPLINE[layer=="BEVEL_BEYOND_2"]')), 0)
            self.assertEqual(len(msp.query("DIMENSION")), 0)


class OutputTests(unittest.TestCase):

    def test_dxf_and_preview(self):
        import ezdxf

        from fine_gear_profile_generator.io import bevel_exporter

        for pair, rows in ((STRAIGHT, 4), (SPIRAL, 6)):
            views = bd.views(pair, (0.0, 0.0))
            self.assertEqual(len(views), rows)
            with tempfile.TemporaryDirectory() as tmp:
                for reference in (False, True):
                    path = bevel_exporter.export_bevel_pair_to_dxf(tmp, pair, f"pair{reference}.dxf",
                                                                   include_reference=reference, rows=views)
                    doc = ezdxf.readfile(path)
                    self.assertEqual(doc.units, ezdxf.units.MM)
                    layers = {layer.dxf.name for layer in doc.layers}
                    self.assertTrue({"BEVEL_1", "BEVEL_2", "BEVEL_ROOT_1", "BEVEL_ROOT_2", "TEXT", "DIMENSION"} <= layers)
                    self.assertEqual("REFERENCE" in layers, reference)
                    msp = doc.modelspace()
                    texts = [t.dxf.text for t in msp.query("TEXT")]
                    self.assertEqual(len(texts), sum(len(r) for r in views))
                    self.assertTrue(texts[0].startswith("Axial section through both axes"))
                    self.assertTrue(all(" exact" in t for t in texts))
                    splines = msp.query("SPLINE")
                    self.assertGreater(len(splines), 0)
                    self.assertTrue(all(s.dxf.hasattr("start_tangent") for s in splines))
                    if not reference:
                        self.assertEqual(len(msp.query('*[layer=="REFERENCE"]')), 0)
                    # The normal sections' chordal thickness and addendum, as DXF dimensions.
                    sections = [bd.DrawingGear(pair, g).normal_section() for g in (1, 2)]
                    measured = sorted(round(d.get_measurement(), 9) for d in msp.query("DIMENSION"))
                    expected = sorted(round(v, 9) for n in sections for v in (n.chordal_thickness, n.chordal_addendum))
                    self.assertEqual(measured, expected)
                png = bevel_exporter.export_bevel_pair_to_image(tmp, pair, "pair.png", rows=views)
                self.assertGreater(os.path.getsize(png), 1000)

    def test_headless_writes_the_drawing(self):
        from fine_gear_profile_generator import main

        with tempfile.TemporaryDirectory() as tmp:
            with redirect_stdout(StringIO()) as out, self.assertRaises(SystemExit) as stop:
                main.main(["--headless", "--bevel", "--z1", "12", "--z2", "20", "--module", "2",
                           "--face-width", "6", "--spiral-angle", "35", "--output-dir", tmp, "--name", "pair"])
            self.assertEqual(stop.exception.code, 0)
            for ext in (".txt", ".dxf", ".png"):
                self.assertTrue(os.path.exists(os.path.join(tmp, "pair" + ext)), ext)
            self.assertIn("Wrote " + os.path.join(tmp, "pair.dxf"), out.getvalue())
            with open(os.path.join(tmp, "pair.txt"), encoding="utf-8") as handle:
                report = handle.read()
            self.assertIn("Drawing (pair.dxf), views from the top:", report)
            self.assertIn("Gear 1, mean point: tooth outline on the back cone", report)
            self.assertIn("Gear 1: normal section at the mean point", report)
            self.assertIn("chordal thickness s_c = ", report)


if __name__ == "__main__":
    unittest.main()
