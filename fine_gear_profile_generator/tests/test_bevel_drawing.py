"""2D views of bevel gear pairs: drawing (DXF), preview and their geometry (issue #45)."""

import math
import os
import tempfile
import unittest
from contextlib import redirect_stdout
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
    u = np.linspace(span[0] - 0.05 * width, span[1] + 0.05 * width, 1201)
    nearest = int(np.argmin(np.linalg.norm(curve(side, u) * radius - point, axis=1)))
    lo, hi = sorted((u[max(nearest - 1, 0)], u[min(nearest + 1, len(u) - 1)]))
    found = minimize_scalar(lambda v: np.linalg.norm(curve(side, v)[0] * radius - point), bounds=(lo, hi),
                            method="bounded", options={"xatol": 1e-14})
    return found.fun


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


class OutputTests(unittest.TestCase):

    def test_dxf_and_preview(self):
        import ezdxf

        from fine_gear_profile_generator.io import bevel_exporter

        for pair, rows in ((STRAIGHT, 3), (SPIRAL, 5)):
            views = bd.views(pair, (0.0, 0.0))
            self.assertEqual(len(views), rows)
            with tempfile.TemporaryDirectory() as tmp:
                for reference in (False, True):
                    path = bevel_exporter.export_bevel_pair_to_dxf(tmp, pair, f"pair{reference}.dxf",
                                                                   include_reference=reference, rows=views)
                    doc = ezdxf.readfile(path)
                    self.assertEqual(doc.units, ezdxf.units.MM)
                    layers = {layer.dxf.name for layer in doc.layers}
                    self.assertTrue({"BEVEL_1", "BEVEL_2", "BEVEL_ROOT_1", "BEVEL_ROOT_2", "TEXT"} <= layers)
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


if __name__ == "__main__":
    unittest.main()
