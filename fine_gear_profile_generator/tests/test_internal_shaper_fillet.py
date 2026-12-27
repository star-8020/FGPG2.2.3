# -*- coding: utf-8 -*-
"""Tests for the shaper-cutter root fillet of internal gears (core/internal_shaper_fillet.py)."""

import unittest
from dataclasses import replace
from itertools import pairwise

import numpy as np

from fine_gear_profile_generator.core import gear_core, gear_math, geometry_generator
from fine_gear_profile_generator.core import internal_shaper_fillet as isf
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    ShaperCutterParameters,
    Spline,
)

MODULE = 1.0
ALPHA_DEG = 20.0


def _ring(teeth, shift, backlash=0.05, addendum=1.0, dedendum=1.25, hob_edge=0.2, tip_edge=0.1):
    """Complement values of a ring with ``teeth`` (> 0) teeth, as the geometry generator uses them."""
    (z, x, b, a, d, c, e) = gear_math.handle_internal_gear_parameters(
        -teeth, shift, backlash, addendum, dedendum, hob_edge, tip_edge)
    # The backlash as tool infeed (ISO 21771-1 9.5): the ring root moves out.
    x, b, a, d = gear_math.apply_tool_infeed(False, x, b, a, d, ALPHA_DEG)
    base, _, psi, *_ = gear_math.calculate_gear_parameters(MODULE, z, ALPHA_DEG, x, b, a, d, c, e)
    return dict(z=z, alpha=base, psi=psi, rb=0.5 * MODULE * z * np.cos(base),
                root=MODULE * (z / 2 + x + a), tip=MODULE * (z / 2 + x - d))


def _fillet(ring, n0, rho=0.2, protuberance=0.0, x0=0.0, samples=200, checks=True):
    return isf.generate_internal_shaper_fillet(
        MODULE, ring['z'], ring['alpha'], ring['psi'], ring['root'], n0, rho, protuberance, x0,
        ring_tip_radius=ring['tip'] if checks else None, samples=samples)


def _local(points, teeth):
    """Complement frame -> local frame (space centre on +x, generated flank on +y)."""
    rot = np.array([[np.cos(np.pi / teeth), -np.sin(np.pi / teeth)],
                    [np.sin(np.pi / teeth), np.cos(np.pi / teeth)]])
    back = np.asarray(points) @ rot  # rotate by -pi/N
    return np.column_stack([back[:, 0], -back[:, 1]])


def _gap(ring, points):
    """Arc length of points inside the ring tooth beyond the involute (> 0: cut into it)."""
    p = _local(points, ring['z'])
    r = np.hypot(p[:, 0], p[:, 1])
    eta = np.pi / ring['z'] - ring['psi']
    a = np.arccos(ring['rb'] / r)
    return (np.arctan2(p[:, 1], p[:, 0]) - (eta - (np.tan(a) - a))) * r


def _sweep(fillet, ring, n0, cutter_points, thetas):
    """Cutter-frame points seen in the local ring frame for each ring rotation."""
    C = fillet.center_distance
    out = []
    for theta in thetas:
        t0 = theta * ring['z'] / n0
        c0, s0 = np.cos(t0), np.sin(t0)
        x = C + c0 * cutter_points[:, 0] - s0 * cutter_points[:, 1]
        y = s0 * cutter_points[:, 0] + c0 * cutter_points[:, 1]
        c, s = np.cos(-theta), np.sin(-theta)
        out.append(np.column_stack([c * x - s * y, s * x + c * y]))
    return np.vstack(out)


def _tip_centre(fillet, ring, n0, rho, protuberance=0.0, x0=0.0):
    rb0 = 0.5 * MODULE * n0 * np.cos(ring['alpha'])
    psi0 = (np.pi / 2 + 2 * x0 * np.tan(ring['alpha'])) / n0 + gear_math.inv(ring['alpha'])
    rs0 = fillet.cutter_outside_radius - rho
    gamma = psi0 - gear_math.inv(np.arccos(rb0 / rs0)) - (rho - protuberance) / rb0
    return rs0 * np.array([np.cos(gamma), np.sin(gamma)]), rb0, psi0, gamma


class TestInternalShaperFilletGeometry(unittest.TestCase):

    CASES = [  # ring teeth, ring shift, backlash, cutter teeth, tip radius
        (60, 0.0, 0.05, 25, 0.2),
        (60, 0.0, 0.05, 40, 0.3),
        (40, 0.3, 0.05, 20, 0.2),
        (100, -0.2, 0.0, 30, 0.25),
        (85, -0.6678, 0.065, 28, 0.2),
    ]

    def test_converges_to_the_circular_root_as_the_cutter_reaches_ring_size(self):
        """As n0 -> N the cutter hardly moves relative to the ring, so the fillet tends to
        the tip round itself: the circular arc of radius c that the rack model draws.
        The deviation falls in proportion to N - n0 (no backlash, so that the
        generating pressure angle stays at alpha)."""
        params = GearPairParameters(
            module=MODULE, pressure_angle_deg=ALPHA_DEG, backlash_factor=0.0,
            addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.2,
            tooth_edge_radius=0.1, driver=GearSpec(20, 0.0), driven=GearSpec(-60, 0.0),
            segmentation=SegmentationSettings(30, 15, 30), root_fillet_method='rack_trochoid')
        profile = geometry_generator.generate_tooth_profile(params, 'driven')[0]
        arc = [el for el in profile.elements if isinstance(el, Arc) and abs(el.radius - 0.2) < 1e-12][-1]
        ring = _ring(60, 0.0, backlash=0.0)
        dev = {}
        for n0 in (50, 55, 58, 59):
            f = _fillet(ring, n0, 0.2, checks=False)
            dev[n0] = np.abs(np.hypot(*(f.points - np.array(arc.center)).T) - 0.2).max()
        self.assertTrue(dev[50] > dev[55] > dev[58] > dev[59], dev)
        self.assertLess(dev[59], 5e-4)
        self.assertAlmostEqual(dev[58] / dev[59], 2.0, delta=0.2)

    def test_soi_matches_closed_form(self):
        """Without protuberance the fillet ends where the cutter tip round meets its flank.

        On the generating line of action that point lies ``C sin(aw) + rho +
        sqrt(rs0^2 - rb0^2)`` from the ring's base tangent point, so the SOI
        radius has a closed form that does not use the envelope at all.
        """
        for teeth, shift, backlash, n0, rho in self.CASES:
            with self.subTest(teeth=teeth, n0=n0):
                ring = _ring(teeth, shift, backlash)
                f = _fillet(ring, n0, rho)
                rb0 = 0.5 * MODULE * n0 * np.cos(ring['alpha'])
                rs0 = f.cutter_outside_radius - rho
                roll = (f.center_distance * np.sin(f.operating_pressure_angle) + rho
                        + np.sqrt(rs0 ** 2 - rb0 ** 2))
                self.assertAlmostEqual(f.soi_radius, np.hypot(ring['rb'], roll), places=9)
                self.assertTrue(f.tangent_to_involute)

    def test_standard_ring_meshes_at_the_reference_pressure_angle(self):
        """x = 0, no backlash: the cutter meshes on its reference circle (aw = alpha)."""
        ring = _ring(60, 0.0, backlash=0.0)
        f = _fillet(ring, 25)
        self.assertAlmostEqual(f.operating_pressure_angle, np.deg2rad(ALPHA_DEG), places=12)
        self.assertAlmostEqual(f.center_distance, MODULE * (60 - 25) / 2, places=12)
        # The cutter reaches the ring root: ra0 = n0/2 + 1.25 (a pinion cutter's addendum).
        self.assertAlmostEqual(f.cutter_outside_radius, 25 / 2 + 1.25, places=12)

    def test_fillet_runs_from_root_circle_to_involute(self):
        for teeth, shift, backlash, n0, rho in self.CASES:
            with self.subTest(teeth=teeth, n0=n0):
                ring = _ring(teeth, shift, backlash)
                f = _fillet(ring, n0, rho)
                r = np.hypot(f.points[:, 0], f.points[:, 1])
                self.assertAlmostEqual(r[0], ring['root'], places=9)
                # From the root circle the fillet climbs monotonically towards the ring tip.
                self.assertTrue(np.all(np.diff(r) < 0))
                # It ends on the involute, and joins it tangentially.
                self.assertLess(abs(_gap(ring, f.points[-1:])[0]), 1e-9)
                # Involute direction (d/dr) at the end point, in the local frame.
                p = _local(f.points[-2:], ring['z'])
                a = np.arccos(ring['rb'] / r[-1])
                phi = np.arctan2(p[1, 1], p[1, 0])
                tangent = np.array([np.cos(phi - a), np.sin(phi - a)])
                d = p[1] - p[0]
                self.assertGreater(abs(np.dot(d, tangent)) / np.linalg.norm(d), 1 - 1e-4)

    def test_fillet_is_the_envelope_of_the_tip_round(self):
        """Brute force: every fillet point is exactly rho from the swept tip-round centre."""
        ring = _ring(60, 0.0)
        n0, rho = 25, 0.2
        f = _fillet(ring, n0, rho, samples=40)
        s, *_ = _tip_centre(f, ring, n0, rho)
        thetas = np.linspace(-0.08, 0.08, 160001)
        centres = _sweep(f, ring, n0, s[None, :], thetas)
        pts = _local(f.points, ring['z'])
        for p in pts:
            d = np.hypot(centres[:, 0] - p[0], centres[:, 1] - p[1]).min()
            self.assertAlmostEqual(d, rho, delta=2e-7)

    def test_zero_backlash_generating_mesh(self):
        """The swept cutter flank touches the ring involute but never cuts into it."""
        ring = _ring(60, 0.0)
        n0, rho = 25, 0.2
        f = _fillet(ring, n0, rho)
        s, rb0, psi0, _ = _tip_centre(f, ring, n0, rho)
        # Flank from the base circle up to the tip-round centre radius.
        radii = np.linspace(rb0 * 1.0001, np.hypot(*s), 200)
        a = np.arccos(rb0 / radii)
        ang = psi0 - (np.tan(a) - a)
        flank = np.column_stack([radii * np.cos(ang), radii * np.sin(ang)])
        pts = _sweep(f, ring, n0, flank, np.linspace(-0.25, 0.25, 4001))
        r = np.hypot(pts[:, 0], pts[:, 1])
        sel = (r > ring['tip']) & (r < f.soi_radius)
        eta = np.pi / ring['z'] - ring['psi']
        aa = np.arccos(ring['rb'] / r[sel])
        gap = (np.abs(np.arctan2(pts[sel, 1], pts[sel, 0])) - (eta - (np.tan(aa) - aa))) * r[sel]
        self.assertLess(gap.max(), 1e-6)   # never cuts into the ring flank
        self.assertGreater(gap.max(), -1e-6)  # and touches it (no play)

    def test_protuberance_relieves_the_involute(self):
        ring = _ring(60, 0.0)
        plain = _fillet(ring, 30, 0.2)
        relieved = _fillet(ring, 30, 0.2, protuberance=0.03)
        self.assertFalse(relieved.tangent_to_involute)
        self.assertLess(abs(_gap(ring, relieved.points[-1:])[0]), 1e-9)
        # The relief is cut into the involute just above the root.
        self.assertGreater(_gap(ring, relieved.points[len(relieved.points) // 2:-1]).max(), 0.0)
        self.assertNotAlmostEqual(relieved.soi_radius, plain.soi_radius, places=4)

    def test_sharp_cutter(self):
        """A cutter without tip round: the fillet is the path of its tip corner."""
        ring = _ring(60, 0.0)
        f = _fillet(ring, 25, 0.0)
        self.assertAlmostEqual(np.hypot(*f.points[0]), ring['root'], places=9)
        self.assertLess(abs(_gap(ring, f.points[-1:])[0]), 1e-9)
        for rho in (1e-3, 1e-4):  # the limit of a small tip round
            small = _fillet(ring, 25, rho)
            self.assertLess(np.hypot(*(small.points - f.points).T).max(), rho)

    def test_infeasible_cutters_are_rejected(self):
        ring = _ring(40, 0.0)
        with self.assertRaisesRegex(ValueError, "does not fit inside"):
            _fillet(ring, 40)
        with self.assertRaisesRegex(ValueError, "does not fit inside"):
            _fillet(ring, 50)
        with self.assertRaisesRegex(ValueError, "tip round does not fit"):
            _fillet(ring, 25, rho=0.8)
        with self.assertRaises(ValueError):
            _fillet(ring, 4)
        with self.assertRaises(ValueError):
            _fillet(ring, 25, rho=0.1, protuberance=0.2)


class TestGenerationInterference(unittest.TestCase):

    @staticmethod
    def _khk_trochoid_margin(ring, f, n0):
        """KHK trochoid interference margin for a sharp cutter tip (< 0: interference)."""
        inv = gear_math.inv
        C, aw, ra1, ra2 = f.center_distance, f.operating_pressure_angle, f.cutter_outside_radius, ring['tip']
        rb1, rb2 = 0.5 * MODULE * n0 * np.cos(ring['alpha']), ring['rb']
        a1, a2 = np.arccos(rb1 / ra1), np.arccos(rb2 / ra2)
        c1 = (ra2 ** 2 - ra1 ** 2 - C ** 2) / (2 * C * ra1)
        c2 = (C ** 2 + ra2 ** 2 - ra1 ** 2) / (2 * C * ra2)
        return (np.arccos(c1) + inv(a1) - inv(aw)) * n0 / ring['z'] + inv(aw) - inv(a2) - np.arccos(c2)

    def test_trochoid_check_matches_khk_condition(self):
        """With a sharp cutter tip the swept-tooth check flips where KHK's condition does."""
        for teeth, shift, first in ((60, 0.0, 52), (80, 0.0, 72), (50, -0.3, 46)):
            ring = _ring(teeth, shift, backlash=0.0)
            for n0 in (first - 1, first):
                with self.subTest(teeth=teeth, n0=n0):
                    f = _fillet(ring, n0, 0.0, samples=20)
                    flagged = any('trochoid interference' in w for w in f.warnings)
                    khk = self._khk_trochoid_margin(ring, f, n0)
                    self.assertEqual(flagged, khk < 0, (khk, f.warnings))
                    self.assertEqual(flagged, n0 == first)

    def test_trimming_reproduces_sdp_table_5_3a(self):
        """SDP/SI Table 5-3a: smallest standard ring a standard pinion cutter can cut."""
        for zc, smallest in {20: 38, 30: 48, 40: 58, 50: 68}.items():
            for teeth, expect in ((smallest, False), (smallest - 1, True)):
                with self.subTest(zc=zc, ring=teeth):
                    ring = _ring(teeth, 0.0, backlash=0.0)
                    f = _fillet(ring, zc, 0.2, samples=20)
                    flagged = any('trimming interference' in w for w in f.warnings)
                    self.assertEqual(flagged, expect, f.warnings)

    def test_involute_interference_for_small_cutter(self):
        ring = _ring(60, 0.0)
        small = _fillet(ring, 12, samples=20)
        self.assertTrue(any('involute interference' in w for w in small.warnings))
        normal = _fillet(ring, 30, samples=20)
        self.assertEqual(normal.warnings, [])

    def test_no_checks_without_ring_tip(self):
        ring = _ring(60, 0.0)
        self.assertEqual(_fillet(ring, 55, checks=False).warnings, [])


class TestInternalShaperIntegration(unittest.TestCase):

    def _params(self, z1=20, z2=-60, x2=0.0, cutter=None, method='shaper_trochoid'):
        return GearPairParameters(
            module=MODULE, pressure_angle_deg=ALPHA_DEG, backlash_factor=0.05,
            addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.2,
            tooth_edge_radius=0.1, driver=GearSpec(z1, 0.0), driven=GearSpec(z2, x2),
            segmentation=SegmentationSettings(30, 15, 30), root_fillet_method=method,
            shaper_cutter=cutter,
        )

    @staticmethod
    def _ends(el):
        if isinstance(el, Spline):
            return [np.array(el.vertices[0]), np.array(el.vertices[-1])]
        return [np.array(el.center) + el.radius * np.array([np.cos(a), np.sin(a)])
                for a in (el.start_angle, el.end_angle)]

    def _assert_continuous(self, profile):
        for first, second in pairwise(profile.elements):
            gap = min(np.hypot(*(p - q)) for p in self._ends(first) for q in self._ends(second))
            self.assertLess(gap, 1e-9)

    def test_ring_uses_the_shaper_fillet(self):
        params = self._params(cutter=ShaperCutterParameters(teeth=30))
        profile, *_, status = geometry_generator.generate_tooth_profile(params, 'driven')
        self.assertEqual(status, "OK")
        self.assertFalse(any('rack fillet is used' in n for n in profile.notes), profile.notes)
        self._assert_continuous(profile)
        expected = _fillet(_ring(60, 0.0), 30, 0.2, samples=30)
        self.assertAlmostEqual(profile.involute_radii[1], expected.soi_radius, places=12)
        # The root arc is the ring root circle, from the fillet to the space centre line.
        root_arcs = [el for el in profile.elements
                     if isinstance(el, Arc) and abs(el.radius - _ring(60, 0.0)['root']) < 1e-12]
        self.assertEqual(len(root_arcs), 2)

    def test_rack_and_shaper_rings_differ_only_at_the_root(self):
        rack, *_ = geometry_generator.generate_tooth_profile(self._params(method='rack_trochoid'),
                                                             'driven')
        shaper, *_ = geometry_generator.generate_tooth_profile(
            self._params(cutter=ShaperCutterParameters(teeth=30)), 'driven')
        self.assertAlmostEqual(rack.involute_radii[0], shaper.involute_radii[0], places=12)
        self.assertAlmostEqual(rack.tip_radius, shaper.tip_radius, places=12)
        self.assertNotAlmostEqual(rack.involute_radii[1], shaper.involute_radii[1], places=4)

    def test_ring_soi_clears_the_pinion_tip(self):
        """The pinion tip meets the ring inside the involute that the cutter generated."""
        for cutter in (20, 30, 40):
            with self.subTest(cutter=cutter):
                result = gear_core.generate_gear_pair(
                    self._params(cutter=ShaperCutterParameters(teeth=cutter)))
                self.assertFalse(any('gear 1 meets gear 2' in w
                                     for w in result.analysis.contact_warnings),
                                 result.analysis.contact_warnings)

    def test_relief_into_the_active_flank_is_reported(self):
        """A protuberance that reaches the pinion's contact shows the drawn-flank caution."""
        result = gear_core.generate_gear_pair(self._params(
            cutter=ShaperCutterParameters(teeth=30, protuberance_factor=0.05)))
        self.assertEqual(result.gear2.undercut_status, "Undercut (profile corrected)")
        self.assertTrue(any('beyond the end of its drawn involute' in w
                            for w in result.analysis.contact_warnings))
        self._assert_continuous(result.gear2.profile)

    def test_generation_interference_reaches_the_notes(self):
        result = gear_core.generate_gear_pair(self._params(cutter=ShaperCutterParameters(teeth=55)))
        notes = result.gear2.notes
        self.assertTrue(any(n.startswith('Cutter trochoid interference') for n in notes), notes)
        self.assertTrue(any(n.startswith('Cutter trimming interference') for n in notes), notes)

    def test_impossible_cutter_falls_back_to_rack_with_reason(self):
        params = self._params(z2=-40, cutter=ShaperCutterParameters(teeth=50))
        profile, *_ = geometry_generator.generate_tooth_profile(params, 'driven')
        rack, *_ = geometry_generator.generate_tooth_profile(
            replace(params, root_fillet_method='rack_trochoid'), 'driven')
        self.assertTrue(profile.notes[0].startswith('Internal gear: the shaper-cutter fillet is '
                                                    'not possible (a 50-tooth cutter'), profile.notes)
        self.assertEqual(profile.involute_radii, rack.involute_radii)

    def test_cutter_tip_radius_defaults_to_the_ring_hob_edge(self):
        """The ring's own c (not its swapped complement value e) sets the cutter tip round."""
        a = geometry_generator.generate_tooth_profile(
            self._params(cutter=ShaperCutterParameters(teeth=30)), 'driven')[0]
        b = geometry_generator.generate_tooth_profile(
            self._params(cutter=ShaperCutterParameters(teeth=30, tip_radius_factor=0.2)), 'driven')[0]
        self.assertEqual(a.involute_radii, b.involute_radii)

    def test_pinion_of_the_pair_is_unchanged(self):
        """Only the ring changes; the external pinion keeps the external shaper fillet."""
        params = self._params(cutter=ShaperCutterParameters(teeth=30))
        pinion, *_ = geometry_generator.generate_tooth_profile(params, 'driver')
        alone = replace(params, driven=GearSpec(60, 0.0))
        same, *_ = geometry_generator.generate_tooth_profile(alone, 'driver')
        self.assertEqual(len(pinion.elements), len(same.elements))
        for p, q in zip(pinion.elements, same.elements, strict=True):
            if isinstance(p, Spline):
                np.testing.assert_allclose(p.vertices, q.vertices, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
