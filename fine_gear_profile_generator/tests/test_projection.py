"""Axial and normal sections of a helical tooth space (ISO 21771-1, Annex E)."""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout

import ezdxf
import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, inspection, projection
from fine_gear_profile_generator.tests.test_basic_data import make_params


def involute_flank(rb, r_lo, r_hi, start=0.05, n=4001):
    """Transverse involute (points at positive angles), dense, from r_lo to r_hi."""
    t = np.linspace(np.sqrt((r_lo / rb) ** 2 - 1), np.sqrt((r_hi / rb) ** 2 - 1), n)
    radius = rb * np.hypot(1, t)
    angle = start + t - np.arctan(t)
    return np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])


def across_at(points, along):
    """Across coordinate of a monotonic flank section at ``along`` (linear interpolation)."""
    order = np.argsort(points[:, 1])
    return float(np.interp(along, points[order, 1], points[order, 0]))


class SectionTest(unittest.TestCase):
    beta = 20.0
    alpha_n = 20.0

    def setUp(self):
        beta, alpha_n = np.radians(self.beta), np.radians(self.alpha_n)
        self.alpha_t = np.arctan(np.tan(alpha_n) / np.cos(beta))
        self.m_t = 2.0 / np.cos(beta)
        self.r = self.m_t * 24 / 2
        self.rb = self.r * np.cos(self.alpha_t)
        self.lead = projection.reduced_lead(self.r, self.beta, True)

    def test_axial_space_width(self):
        # The axial section scales the polar angle by p_z2 (E.3), so a space of angular
        # half width psi on the reference circle is p_z2 * 2 psi wide: e_t / tan(beta).
        flank = involute_flank(self.rb, self.rb * 1.001, self.r * 1.08, start=0.07)
        axial = projection.axial_section(flank, self.lead)
        psi = 0.07 + np.tan(self.alpha_t) - self.alpha_t
        self.assertAlmostEqual(2 * across_at(axial, self.r),
                               2 * self.r * psi / np.tan(np.radians(self.beta)), places=6)

    def test_normal_pressure_angle(self):
        # A normal plane through a point of the reference helix cuts the involute
        # helicoid at the normal pressure angle alpha_n (4.4.4).
        flank = involute_flank(self.rb, self.r * 0.97, self.r * 1.03, start=0.0)
        t_ref = np.sqrt((self.r / self.rb) ** 2 - 1)
        phi_ref = t_ref - np.arctan(t_ref)
        c, s = np.cos(-phi_ref), np.sin(-phi_ref)
        turned = flank @ np.array([[c, s], [-s, c]])  # the reference point onto the axis
        normal = projection.normal_section(turned, self.lead, self.r)
        i = int(np.argmin(np.abs(np.hypot(*turned.T) - self.r)))
        d = normal[i + 1] - normal[i - 1]
        self.assertAlmostEqual(abs(np.arctan2(d[0], d[1])), np.radians(self.alpha_n), places=5)
        # The transverse section of the same point has the transverse pressure angle.
        d_t = projection.transverse_section(turned)[i + 1] - projection.transverse_section(turned)[i - 1]
        self.assertAlmostEqual(abs(np.arctan2(d_t[0], d_t[1])), self.alpha_t, places=5)

    def test_points_lie_in_the_normal_plane(self):
        flank = involute_flank(self.rb, self.rb * 1.01, self.r * 1.1, start=0.09, n=50)
        for x, y in flank:
            radius, phi = np.hypot(x, y), np.arctan2(y, x)
            chi = projection.helical_turn(radius, phi, self.lead, self.r)
            # E.14 with the point carried along its helix (E.15).
            self.assertAlmostEqual(self.lead * self.lead * chi + self.r * radius * np.sin(phi + chi),
                                   0.0, places=10)

    def test_hand_mirrors_the_axial_section_only(self):
        flank = involute_flank(self.rb, self.rb * 1.01, self.r * 1.1, start=0.09, n=50)
        left = -self.lead
        np.testing.assert_allclose(projection.axial_section(flank, left)[:, 0],
                                   -projection.axial_section(flank, self.lead)[:, 0])
        np.testing.assert_allclose(projection.normal_section(flank, left, self.r),
                                   projection.normal_section(flank, self.lead, self.r))

    def test_spur_has_no_sections(self):
        with self.assertRaisesRegex(ValueError, "helix angle"):
            projection.reduced_lead(10.0, 0.0)


class DrawnGearTest(unittest.TestCase):

    def test_axial_space_of_the_drawn_gear(self):
        params = make_params(beta=20.0, backlash=0.0, x1=0.0, tooth_edge=0.0)
        result = gear_core.generate_gear_pair(params)
        r = result.section.module * 18 / 2
        lead = projection.reduced_lead(r, 20.0)
        parts = projection.outline_parts(result.gear1.profile)
        flank = np.vstack([p for p in parts if p[:, 1].mean() > 0])
        flank = flank[(np.hypot(*flank.T) > r * 0.97) & (np.hypot(*flank.T) < r * 1.03)]
        axial = projection.axial_section(flank, lead)
        s_t = inspection.tooth_thickness(1.0, 18, 20.0, 0.0, 0.0) / np.cos(np.radians(20.0))
        e_t = np.pi * result.section.module - s_t
        self.assertAlmostEqual(2 * across_at(axial, r), e_t / np.tan(np.radians(20.0)), delta=0.01)


class HeadlessTest(unittest.TestCase):

    def run_headless(self, out, **overrides):
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = fgpg_main.run_headless_mode(output_dir=out, name="g", overrides=overrides,
                                               dxf_sections=True)
        return code, buffer.getvalue()

    def test_helical_pair_writes_the_section_file(self):
        with tempfile.TemporaryDirectory() as out:
            code, text = self.run_headless(out, helix_angle=15.0)
            self.assertEqual(code, 0, text)
            doc = ezdxf.readfile(os.path.join(out, "g_sections.dxf"))
            layers = {e.dxf.layer for e in doc.modelspace()}
            self.assertEqual(layers, {f"{n}_{i}" for n in ("TRANSVERSE", "NORMAL", "AXIAL")
                                      for i in (1, 2)})
            with open(os.path.join(out, "g.json"), encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["files"]["dxf_sections"], "g_sections.dxf")

    def test_spur_pair_writes_none(self):
        with tempfile.TemporaryDirectory() as out:
            code, text = self.run_headless(out)
            self.assertEqual(code, 0, text)
            self.assertIn("helical gears only", text)
            self.assertFalse(os.path.exists(os.path.join(out, "g_sections.dxf")))

    def test_command_line_flag(self):
        from unittest import mock
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(['--headless', '--dxf-sections'])
        self.assertTrue(headless.call_args[0][9])


if __name__ == "__main__":
    unittest.main()
