"""Mating-optimised root fillet for internal gear pairs.

The pinion fillet must clear the ring tooth tip, the ring fillet the pinion
tooth tip, over the whole mesh with the pair moved ``mating_allowance`` deeper
into mesh (for an internal pair: the centre distance *grows* by the allowance).
The interference checks here use only the outlines that the exporters draw,
not the optimiser's own model.
"""

from __future__ import annotations

import tempfile
import unittest

import ezdxf
import numpy as np
from matplotlib.path import Path
from scipy.optimize import brentq

from fine_gear_profile_generator.core import gear_core, internal_mating_fillet, transformations
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
)
from fine_gear_profile_generator.io import dxf_exporter
from fine_gear_profile_generator.io.image_exporter import _structured_profile_to_polyline
from fine_gear_profile_generator.tests.test_mating_fillet import local_outline, placed


def make_params(z1=28, z2=-85, x1=0.4098, x2=-0.6678, backlash=0.065, method="mating_optimized",
                allowance=0.05, seg=40):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=backlash, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, seg, seg),
        root_fillet_method=method, mating_allowance=allowance,
    )


class InternalMeshCheck:
    """Rolls the drawn pinion and ring outlines at centre distance ``a``.

    The ring is drawn through its complement: the complement outline is the
    ring's boundary, and ring material is what lies outside the complement
    (inside the rim).  The ring centre is at ``(-a, 0)``; both gears turn the
    same way, the ring turned by ``delta`` from the symmetric position.
    """

    def __init__(self, result, a, steps=60):
        self.g1, self.g2 = local_outline(result.gear1), local_outline(result.gear2)
        self.z1, self.z2 = result.gear1.teeth, result.gear2.teeth
        self.pitch2 = 2 * np.pi / self.z2
        self.rim = max(np.hypot(*self.g2.T)) + 0.5
        self.a = a
        self.phis = np.linspace(0, 2 * np.pi / self.z1, steps, endpoint=False)

    def overlap(self, delta):
        """Pinion points in the ring (radii about the pinion centre) and ring
        boundary points in the pinion (radii about the ring centre)."""
        in1, in2 = [], []
        for phi in self.phis:
            p1 = placed(self.g1, phi)
            p2 = placed(self.g2, delta + phi * self.z1 / self.z2, -self.a)
            # Pinion points in the ring frame (ring centre at the origin).
            q = placed(p1 + np.array([self.a, 0.0]), -(delta + phi * self.z1 / self.z2))
            r = np.hypot(*q.T)
            sector = np.abs(np.arctan2(q[:, 1], q[:, 0])) < 2.5 * self.pitch2
            ring_material = sector & (r < self.rim) & ~Path(self.g2).contains_points(q)
            ring_in_pinion = Path(p1).contains_points(p2)
            in1.extend(np.hypot(*p1[ring_material].T))
            in2.extend(np.hypot(p2[ring_in_pinion, 0] + self.a, p2[ring_in_pinion, 1]))
        return np.array(in1), np.array(in2)

    def touches(self, delta):
        a, b = self.overlap(delta)
        return len(a) + len(b) > 0

    def first_contact(self, sign):
        limit = sign * np.pi / self.z2
        assert not self.touches(0.0)
        return brentq(lambda d: 1.0 if self.touches(d) else -1.0, 0.0, limit, xtol=2e-6)


class TestInternalMatingFillet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = make_params()
        cls.result = gear_core.generate_gear_pair(cls.params)
        cls.rack = gear_core.generate_gear_pair(make_params(method='rack_trochoid'))

    def test_both_gears_get_a_fillet(self):
        pinion, ring = self.result.gear1, self.result.gear2
        self.assertEqual(pinion.notes, [])
        self.assertIsNotNone(pinion.fillet_info)
        self.assertIsNotNone(ring.fillet_info)
        self.assertTrue(ring.fillet_info.ring)
        self.assertTrue(pinion.fillet_info.internal_pair)
        for gear in (pinion, ring):
            info = gear.fillet_info
            self.assertGreaterEqual(info.min_clearance, -1e-5)
            self.assertGreaterEqual(info.form_over_dimension, 0.0)
            arcs = [e for e in gear.profile.elements
                    if isinstance(e, Arc) and abs(e.radius - info.fillet_radius) < 1e-12]
            self.assertEqual(len(arcs), 2)  # one per flank, mirrored
        # Pinion: lower Y_F*Y_S than its rack fillet; ring: no estimate, with a reason.
        self.assertLess(pinion.fillet_info.strength, 0.9 * pinion.fillet_info.rack_strength)
        self.assertEqual(pinion.root_strength.method, 'mating_optimized')
        self.assertIsNone(ring.root_strength.form_factor)
        self.assertEqual(ring.root_strength.method, 'mating_optimized')
        self.assertIn('internal gear', ring.root_strength.note)
        self.assertTrue(any('a_w + 0.05' in line for line in ring.fillet_info.lines(1.0)))
        # The pinion fillet starts at or below the start of active profile.
        self.assertLessEqual(pinion.fillet_info.form_diameter, pinion.fillet_info.sap_diameter_min + 1e-9)
        # The ring fillet starts at or beyond the ring's start of active profile.
        self.assertGreaterEqual(ring.fillet_info.form_diameter, ring.fillet_info.sap_diameter_min - 1e-9)

    def test_ring_root_only_gets_shallower(self):
        info = self.result.gear2.fillet_info
        self.assertLessEqual(info.root_diameter, info.nominal_root_diameter + 1e-9)
        if info.full_root_radius:
            self.assertAlmostEqual(self.result.gear2.profile.root_radius, info.root_diameter / 2, places=12)
            self.assertTrue(any('shallower' in line for line in info.lines(1.0)))

    def test_outline_is_continuous_and_exports(self):
        for gear in (self.result.gear1, self.result.gear2):
            xs, ys = _structured_profile_to_polyline(gear.profile)
            steps = np.hypot(np.diff(xs), np.diff(ys))
            self.assertLess(steps.max(), 0.15)
            x2, y2 = transformations.rotate(np.array([xs[0]]), np.array([ys[0]]), gear.pitch_angle)
            self.assertLess(np.hypot(x2[0] - xs[-1], y2[0] - ys[-1]), 0.15)
        with tempfile.TemporaryDirectory() as tmp:
            path = dxf_exporter.export_gear_pair_to_dxf(
                tmp, self.result.gear1, self.result.gear2, self.result.analysis.center_distance, 0.0, 0.0)
            radius = self.result.gear2.fillet_info.fillet_radius
            arcs = [e for e in ezdxf.readfile(path).modelspace().query('ARC')
                    if abs(e.dxf.radius - radius) < 1e-9]
            self.assertEqual(len(arcs), 2 * self.result.gear2.teeth)

    def test_involute_and_contact_ratio_unchanged(self):
        """Only the fillets change: the active involute and the drawn contact stay."""
        self.assertAlmostEqual(self.result.analysis.contact_ratio_drawn,
                               self.rack.analysis.contact_ratio_drawn, places=9)
        # The pinion involute reaches its tip as before, the ring involute its tip as before.
        self.assertAlmostEqual(self.result.gear1.profile.involute_radii[1],
                               self.rack.gear1.profile.involute_radii[1], places=12)
        self.assertAlmostEqual(self.result.gear2.profile.involute_radii[0],
                               self.rack.gear2.profile.involute_radii[0], places=12)

    def test_outlines_clear_with_allowance_and_touch_on_involutes(self):
        """At a_w + allowance/2 the pair first touches on the involutes, never in a fillet."""
        # The ring tip passes the pinion fillet at a shallow angle, so the
        # check turns the ring only slightly past the first contact and uses
        # finely sampled outlines.
        result = gear_core.generate_gear_pair(make_params(seg=100))
        a_w = abs(result.analysis.center_distance)
        allowance = self.params.mating_allowance * self.params.module
        info1, info2 = result.gear1.fillet_info, result.gear2.fillet_info
        mesh = InternalMeshCheck(result, a_w + allowance / 2, steps=36)
        for sign in (1, -1):  # both flanks
            contact = mesh.first_contact(sign)
            in1, in2 = mesh.overlap(contact + sign * 5e-6)
            self.assertTrue(len(in1) and len(in2))
            self.assertGreaterEqual(in1.min(), info1.form_diameter / 2 - 1e-9)
            self.assertLessEqual(in2.max(), info2.form_diameter / 2 + 1e-9)

    def test_deeper_mesh_hits_a_fillet(self):
        """The arcs are the largest ones: deeper than the allowance a tip reaches a fillet."""
        a_w = abs(self.result.analysis.center_distance)
        allowance = self.params.mating_allowance * self.params.module
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = InternalMeshCheck(self.result, a_w + 1.5 * allowance)
        contact = mesh.first_contact(1)
        in1, in2 = mesh.overlap(contact + 2e-4)
        in_fillet = (len(in1) and in1.min() < info1.form_diameter / 2) or (
            len(in2) and in2.max() > info2.form_diameter / 2)
        self.assertTrue(in_fillet)

    def test_pinion_without_room_falls_back_to_rack(self):
        # z = 20, x = 0 in a 60-tooth ring: even the full root radius tangent at the
        # base circle meets the ring tip, so the pinion keeps the rack fillet.
        result = gear_core.generate_gear_pair(make_params(20, -60, 0.0, 0.0, backlash=0.05, seg=15))
        self.assertIsNone(result.gear1.fillet_info)
        self.assertIn('rack fillet is used', result.gear1.notes[0])
        self.assertIn('a_w + allowance', result.gear1.notes[0])
        self.assertIsNotNone(result.gear2.fillet_info)

    def test_allowance_that_jams_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'allowance'):
            gear_core.generate_gear_pair(make_params(backlash=0.0, seg=15))

    def test_ring_arc_is_tangent_to_flank_and_root_circle(self):
        work = internal_mating_fillet.RingWork(
            teeth=60, base_radius=28.19, flank_base_angle=0.0, root_radius=31.25,
            tip_form_radius=29.2)
        work.flank_base_angle = np.pi / 60 - 0.07
        for u in (0.30, 0.42):
            rho, c, root, full = internal_mating_fillet._ring_arc_for_roll(work, u)
            self.assertGreater(rho, 0)
            f = internal_mating_fillet._reflect(
                internal_mating_fillet._involute_point(work.base_radius, work.flank_base_angle, u)[0],
                work.teeth)
            self.assertAlmostEqual(np.hypot(*(c - f)), rho, places=10)
            if not full:
                self.assertAlmostEqual(np.hypot(*c), work.root_radius - rho, places=10)
                self.assertAlmostEqual(np.hypot(*root), work.root_radius, places=10)
            else:
                self.assertAlmostEqual(c[1], 0.0, places=12)
                self.assertLess(np.hypot(*root), work.root_radius)


if __name__ == '__main__':
    unittest.main()
