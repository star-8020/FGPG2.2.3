"""Root fillet generated against the mating gear (issue #21).

The fillet is the largest circular arc (ISO 21771-1, Annex A.2.3 / A.2.4) that
clears the mating tooth over the whole mesh with the pair moved closer by the
centre distance allowance.  The interference checks here use only the outlines
that the exporters draw, not the optimiser's own model.
"""

from __future__ import annotations

import tempfile
import unittest
from dataclasses import replace

import ezdxf
import numpy as np
from matplotlib.path import Path
from scipy.optimize import brentq

from fine_gear_profile_generator.core import gear_core, mating_fillet, transformations
from fine_gear_profile_generator.core.models import (
    FILLET_METHODS,
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
)
from fine_gear_profile_generator.io import dxf_exporter
from fine_gear_profile_generator.io.image_exporter import _structured_profile_to_polyline
from fine_gear_profile_generator.utils import config_manager, output_naming


def make_params(z1=18, z2=36, x1=0.2, x2=0.0, method="mating_optimized", allowance=0.05, seg=40):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, seg, seg),
        root_fillet_method=method, mating_allowance=allowance,
    )


def local_outline(gear, teeth=3) -> np.ndarray:
    """Teeth -teeth..teeth around the tooth space on +x, closed through the gear centre."""
    xs, ys = _structured_profile_to_polyline(gear.profile)
    parts = []
    for i in range(-teeth, teeth + 1):
        x, y = transformations.rotate(xs, ys, gear.pitch_angle * i)
        parts.append(np.column_stack([x, y]))
    return np.vstack(parts + [np.zeros((1, 2))])


def placed(points, rotation, cx=0.0):
    x, y = transformations.rotate(points[:, 0], points[:, 1], rotation)
    return np.column_stack([x + cx, y])


class MeshCheck:
    """Rolls the drawn outlines at centre distance ``a`` with gear 2 turned by ``delta``."""

    def __init__(self, result, a, steps=60):
        self.g1, self.g2 = local_outline(result.gear1), local_outline(result.gear2)
        self.z1, self.z2 = result.gear1.teeth, result.gear2.teeth
        self.a = a
        self.rot0 = transformations.mating_gear_rotation(self.z2, a)
        self.phis = np.linspace(0, 2 * np.pi / self.z1, steps, endpoint=False)

    def overlap(self, delta):
        """Points of each gear inside the other, as radii about each gear's own centre."""
        in1, in2 = [], []
        for phi in self.phis:
            p1 = placed(self.g1, phi)
            p2 = placed(self.g2, self.rot0 + delta - phi * self.z1 / self.z2, self.a)
            inside1 = Path(p2).contains_points(p1)  # gear 1 points inside gear 2
            inside2 = Path(p1).contains_points(p2)  # gear 2 points inside gear 1
            in1.extend(np.hypot(*p1[inside1].T))
            in2.extend(np.hypot(p2[inside2, 0] - self.a, p2[inside2, 1]))
        return np.array(in1), np.array(in2)

    def touches(self, delta):
        a, b = self.overlap(delta)
        return len(a) + len(b) > 0

    def first_contact(self, sign):
        """Rotation of gear 2 at which the outlines first touch (``sign`` picks the flank)."""
        limit = sign * np.pi / self.z2
        assert not self.touches(0.0)
        return brentq(lambda d: 1.0 if self.touches(d) else -1.0, 0.0, limit, xtol=2e-6)


class TestMatingFillet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = make_params()
        cls.result = gear_core.generate_gear_pair(cls.params)
        cls.rack = gear_core.generate_gear_pair(make_params(method='rack_trochoid'))

    def test_option_is_off_by_default(self):
        self.assertIn('mating_optimized', FILLET_METHODS)
        defaults = config_manager.get_default_gear_pair_parameters()
        self.assertEqual(defaults.root_fillet_method, 'rack_trochoid')
        self.assertIsNone(defaults.driven_fillet_method)
        self.assertAlmostEqual(defaults.mating_allowance, 0.05)
        self.assertIsNone(self.rack.gear1.fillet_info)

    def test_fillet_is_one_arc_and_stronger_than_rack(self):
        for gear in (self.result.gear1, self.result.gear2):
            info = gear.fillet_info
            self.assertIsNotNone(info)
            self.assertEqual(gear.notes, [])
            self.assertGreaterEqual(info.min_clearance, -1e-6)
            self.assertGreaterEqual(info.form_over_dimension, 0.0)  # d_Ff below d_Nf
            self.assertGreaterEqual(info.root_diameter, info.nominal_root_diameter - 1e-9)
            self.assertLess(info.strength, 0.9 * info.rack_strength)
            arcs = [e for e in gear.profile.elements
                    if isinstance(e, Arc) and abs(e.radius - info.fillet_radius) < 1e-12]
            self.assertEqual(len(arcs), 2)  # one per flank, mirrored
        # Default pair (values checked against the prototype of the proposal).
        info = self.result.gear1.fillet_info
        self.assertTrue(info.full_root_radius)
        self.assertAlmostEqual(info.fillet_radius, 0.584, places=3)
        self.assertAlmostEqual(info.form_diameter, 17.014, places=3)
        self.assertAlmostEqual(info.strength, 2.71, places=2)
        self.assertAlmostEqual(info.rack_strength, 3.55, places=2)
        self.assertGreater(info.tip_clearance, self.params.mating_allowance)

    def test_outline_is_continuous_and_exports(self):
        for gear in (self.result.gear1, self.result.gear2):
            xs, ys = _structured_profile_to_polyline(gear.profile)
            steps = np.hypot(np.diff(xs), np.diff(ys))
            self.assertLess(steps.max(), 0.15)
            # The tooth outline of one pitch closes onto the next tooth.
            x2, y2 = transformations.rotate(np.array([xs[0]]), np.array([ys[0]]), gear.pitch_angle)
            self.assertLess(np.hypot(x2[0] - xs[-1], y2[0] - ys[-1]), 0.15)
        with tempfile.TemporaryDirectory() as tmp:
            path = dxf_exporter.export_gear_pair_to_dxf(
                tmp, self.result.gear1, self.result.gear2, self.result.analysis.center_distance, 0.0, 0.0)
            arcs = [e for e in ezdxf.readfile(path).modelspace().query('ARC')
                    if abs(e.dxf.radius - self.result.gear1.fillet_info.fillet_radius) < 1e-9]
            self.assertEqual(len(arcs), 2 * self.result.gear1.teeth)

    def test_involute_above_start_of_active_profile_unchanged(self):
        for gear, ref in ((self.result.gear1, self.rack.gear1), (self.result.gear2, self.rack.gear2)):
            self.assertAlmostEqual(gear.profile.involute_radii[1], ref.profile.involute_radii[1], places=12)
            self.assertLessEqual(gear.profile.involute_radii[0], gear.fillet_info.sap_diameter_min / 2)
        self.assertAlmostEqual(self.result.analysis.contact_ratio_drawn,
                               self.rack.analysis.contact_ratio_drawn, places=9)
        self.assertEqual(self.result.analysis.mesh_status, "OK")

    def test_outlines_clear_with_allowance_and_touch_on_involutes(self):
        """At a_w - allowance/2 the pair first touches on the involutes, never in a fillet."""
        a_w = abs(self.result.analysis.center_distance)
        allowance = self.params.mating_allowance * self.params.module
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = MeshCheck(self.result, a_w - allowance / 2)
        for sign in (1, -1):  # both flanks
            contact = mesh.first_contact(sign)
            in1, in2 = mesh.overlap(contact + sign * 2e-4)
            self.assertTrue(len(in1) and len(in2))
            # Overlapping points of each gear lie on its involute, at or above
            # the root form circle (the fillet starts there).
            self.assertGreaterEqual(in1.min(), info1.form_diameter / 2 - 1e-9)
            self.assertGreaterEqual(in2.min(), info2.form_diameter / 2 - 1e-9)

    def test_larger_approach_hits_the_fillet(self):
        """The arc is the largest one: closer than the allowance the mate tip reaches it."""
        a_w = abs(self.result.analysis.center_distance)
        allowance = self.params.mating_allowance * self.params.module
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = MeshCheck(self.result, a_w - 1.5 * allowance)
        contact = mesh.first_contact(1)
        in1, in2 = mesh.overlap(contact + 2e-4)
        in_fillet = (len(in1) and in1.min() < info1.form_diameter / 2) or (
            len(in2) and in2.min() < info2.form_diameter / 2)
        self.assertTrue(in_fillet)

    def test_annex_a_form_diameter(self):
        # ISO 21771-1, Annex A, Formula (A.10), checked against direct geometry.
        rb, rf, rho = 7.6, 7.5, 0.3
        d_ff = mating_fillet.annex_a_form_diameter(2 * rf, rho, 2 * rb)
        oq = rf + rho
        tq = np.sqrt(oq ** 2 - rb ** 2)
        self.assertAlmostEqual(d_ff, 2 * np.hypot(tq - rho, rb), places=12)

    def test_arc_tangent_to_root_circle_follows_annex_a(self):
        work = mating_fillet.WorkGear(teeth=40, base_radius=18.79, flank_base_angle=0.06,
                                      root_radius=18.75, tip_form_radius=20.9)
        rho, centre, root, full = mating_fillet._arc_for_roll(work, 0.05)
        self.assertFalse(full)
        self.assertAlmostEqual(np.hypot(*centre), work.root_radius + rho, places=12)
        u = 0.05
        r_ff = work.base_radius * np.sqrt(1 + u * u)
        self.assertAlmostEqual(
            2 * r_ff, mating_fillet.annex_a_form_diameter(2 * work.root_radius, rho, 2 * work.base_radius),
            places=10)

    def test_allowance_too_large_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'allowance'):
            gear_core.generate_gear_pair(make_params(allowance=0.3, seg=15))
        with self.assertRaises(ValueError):
            make_params(allowance=-0.01)

    def test_no_arc_falls_back_to_rack_with_note(self):
        # z1 = 18 without profile shift: any arc above the base circle meets the mate tip.
        result = gear_core.generate_gear_pair(make_params(x1=0.0, seg=15))
        self.assertIsNone(result.gear1.fillet_info)
        self.assertIn('rack fillet is used', result.gear1.notes[0])
        self.assertIsNotNone(result.gear2.fillet_info)

    def test_internal_pair_uses_rack_fillet(self):
        result = gear_core.generate_gear_pair(make_params(z2=-60, x1=0.0, seg=15))
        for gear in (result.gear1, result.gear2):
            self.assertIsNone(gear.fillet_info)
            self.assertTrue(any('external pairs only' in n for n in gear.notes))

    def test_parameters_round_trip(self):
        params = make_params(allowance=0.08, seg=15)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.mating_allowance, 0.08)
        self.assertEqual(again.root_fillet_method, 'mating_optimized')
        config = config_manager.config_with_inputs(
            config_manager.load_app_config(), output_naming.inputs_from_parameters(params))
        loaded = config_manager.get_default_gear_pair_parameters(config)
        self.assertEqual(loaded.mating_allowance, 0.08)
        self.assertEqual(loaded.root_fillet_method, 'mating_optimized')
        self.assertIn('_mating', output_naming.describe_parameters(params))

    def test_one_gear_only(self):
        params = replace(make_params(seg=15), root_fillet_method='rack_trochoid',
                         driven_fillet_method='mating_optimized')
        result = gear_core.generate_gear_pair(params)
        self.assertIsNone(result.gear1.fillet_info)
        self.assertIsNotNone(result.gear2.fillet_info)
        self.assertIn('rack+mating', output_naming.describe_parameters(params))


if __name__ == '__main__':
    unittest.main()
