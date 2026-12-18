"""Gear 2 may have its own basic rack (ISO 21771-1, 9.2).

The addendum, dedendum, hob edge radius and tooth edge radius factors of
gear 2 can be given; blank (``None``) uses the gear 1 values, so existing
results do not change.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from dataclasses import replace
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, gear_math, helical
from fine_gear_profile_generator.core.models import GearPairParameters, GearSpec, SegmentationSettings
from fine_gear_profile_generator.tests.test_regression import CASES, summarise
from fine_gear_profile_generator.utils import config_manager, output_naming


def make_params(z1=18, x1=0.0, z2=36, x2=0.0, backlash=0.0, beta=0.0, method="rack_trochoid",
                **driven):
    return GearPairParameters(
        module=2.0, pressure_angle_deg=20.0, backlash_factor=backlash,
        addendum_factor=1.0, dedendum_factor=1.25,
        hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(involute=15, edge=15, root_round=15),
        root_fillet_method=method, helix_angle_deg=beta, **driven,
    )


def same_as_gear1(params: GearPairParameters) -> GearPairParameters:
    return replace(params,
                   driven_addendum_factor=params.addendum_factor,
                   driven_dedendum_factor=params.dedendum_factor,
                   driven_hob_edge_radius=params.hob_edge_radius,
                   driven_tooth_edge_radius=params.tooth_edge_radius)


class TestRackFactors(unittest.TestCase):
    def test_blank_uses_gear1_values(self):
        params = make_params()
        self.assertEqual(params.rack_factors('driven'), params.rack_factors('driver'))
        self.assertFalse(params.has_driven_rack)

    def test_given_values_are_used_for_gear2_only(self):
        params = make_params(driven_addendum_factor=0.8, driven_tooth_edge_radius=0.05)
        self.assertEqual(params.rack_factors('driver'), (1.0, 1.25, 0.2, 0.1))
        self.assertEqual(params.rack_factors('driven'), (0.8, 1.25, 0.2, 0.05))
        self.assertTrue(params.has_driven_rack)

    def test_invalid_values_are_refused(self):
        for field, value in (("driven_addendum_factor", 0.0), ("driven_dedendum_factor", -1.0),
                             ("driven_hob_edge_radius", -0.1), ("driven_tooth_edge_radius", -0.1)):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Gear 2"):
                make_params(**{field: value})

    def test_helical_section_scales_the_gear2_values(self):
        params = make_params(beta=20.0, driven_addendum_factor=0.8, driven_hob_edge_radius=0.3)
        section = helical.transverse_parameters(params)
        cb = np.cos(np.deg2rad(20.0))
        self.assertAlmostEqual(section.driven_addendum_factor, 0.8 * cb, places=14)
        self.assertAlmostEqual(section.driven_hob_edge_radius, 0.3 * cb, places=14)
        self.assertIsNone(section.driven_dedendum_factor)
        self.assertAlmostEqual(section.rack_factors('driven')[1], 1.25 * cb, places=14)


class TestUnchangedWhenSame(unittest.TestCase):
    def test_gear1_values_given_for_gear2_change_nothing(self):
        # Every regression pair: giving gear 2 the gear 1 rack must give exactly
        # the same report as leaving it blank.
        for name, params in CASES.items():
            with self.subTest(case=name):
                self.assertEqual(summarise(same_as_gear1(params)), summarise(params))


class TestOwnRack(unittest.TestCase):
    def test_external_tip_and_root(self):
        # x = 0, b = 0: d_a2 = m (z2 + 2 a2), d_f2 = m (z2 - 2 d2).
        result = gear_core.generate_gear_pair(make_params(
            driven_addendum_factor=0.8, driven_dedendum_factor=1.4))
        gear1, gear2 = result.basic.gear1, result.basic.gear2
        self.assertAlmostEqual(gear2.tip_diameter, 2.0 * (36 + 1.6), places=9)
        self.assertAlmostEqual(gear2.root_diameter, 2.0 * (36 - 2.8), places=9)
        self.assertAlmostEqual(gear1.tip_diameter, 2.0 * (18 + 2.0), places=9)
        self.assertAlmostEqual(gear1.root_diameter, 2.0 * (18 - 2.5), places=9)
        # Clearances (5.3.8): gear 1 tip over gear 2 root (d2 - a1) m, and the other way.
        self.assertAlmostEqual(gear1.tip_clearance, 2.0 * (1.4 - 1.0), places=9)
        self.assertAlmostEqual(gear2.tip_clearance, 2.0 * (1.25 - 0.8), places=9)

    def test_gear1_geometry_does_not_follow_gear2_rack(self):
        base = gear_core.generate_gear_pair(make_params())
        own = gear_core.generate_gear_pair(make_params(
            driven_addendum_factor=0.8, driven_dedendum_factor=1.4,
            driven_hob_edge_radius=0.3, driven_tooth_edge_radius=0.05))
        self.assertEqual(base.gear1.profile.elements, own.gear1.profile.elements)
        self.assertNotEqual(base.gear2.profile.elements, own.gear2.profile.elements)

    def test_shorter_gear2_addendum_lowers_contact_ratio(self):
        base = gear_core.generate_gear_pair(make_params())
        own = gear_core.generate_gear_pair(make_params(driven_addendum_factor=0.8))
        rb1, rb2 = (2.0 * z / 2 * np.cos(np.deg2rad(20.0)) for z in (18, 36))
        ra1, ra2 = 2.0 * (9 + 1.0), 2.0 * (18 + 0.8)
        a_w = 2.0 * 27
        path = (np.sqrt(ra1 ** 2 - rb1 ** 2) + np.sqrt(ra2 ** 2 - rb2 ** 2)
                - a_w * np.sin(np.deg2rad(20.0)))
        expected = path / (np.pi * 2.0 * np.cos(np.deg2rad(20.0)))
        self.assertLess(own.analysis.contact_ratio, base.analysis.contact_ratio)
        self.assertAlmostEqual(own.analysis.contact_ratio, expected, places=6)

    def test_internal_ring_uses_its_own_rack(self):
        # Ring z2 = -60, x2 = 0, b = 0: inner (tip) diameter m (|z2| - 2 a2),
        # outer (root) diameter m (|z2| + 2 d2).
        result = gear_core.generate_gear_pair(make_params(
            z1=20, z2=-60, driven_addendum_factor=0.8, driven_dedendum_factor=1.4))
        ring = result.basic.gear2
        self.assertAlmostEqual(ring.tip_diameter, 2.0 * (60 - 1.6), places=9)
        self.assertAlmostEqual(ring.root_diameter, 2.0 * (60 + 2.8), places=9)
        # Pinion tip in the ring root: (d2 - a1) m; ring tip over the pinion root: (d1 - a2) m.
        self.assertAlmostEqual(result.basic.gear1.tip_clearance, 2.0 * (1.4 - 1.0), places=9)
        self.assertAlmostEqual(ring.tip_clearance, 2.0 * (1.25 - 0.8), places=9)

    def test_radial_assembly_uses_the_ring_addendum(self):
        # z1 = 20 in z2 = -34 cannot be assembled radially with a2 = a1 = 1; a
        # shorter ring tooth (larger ring tip circle) allows it.
        args = (1.0, 20, -34, 0.0, 0.0, 20.0, 1.0)
        base = gear_math.radial_assembly_interference(*args)
        self.assertTrue(base)
        self.assertEqual(gear_math.radial_assembly_interference(*args, a2=1.0), base)
        self.assertEqual(gear_math.radial_assembly_interference(*args, a2=0.6), [])
        # Ring given as gear 1: its addendum is a1.
        swapped = (1.0, -34, 20, 0.0, 0.0, 20.0)
        self.assertEqual(gear_math.radial_assembly_interference(*swapped, 0.6, a2=1.0), [])
        self.assertTrue(gear_math.radial_assembly_interference(*swapped, 1.0, a2=0.6))

    def test_helical_gear2_rack(self):
        result = gear_core.generate_gear_pair(make_params(
            beta=15.0, driven_addendum_factor=0.8))
        cb = np.cos(np.deg2rad(15.0))
        self.assertAlmostEqual(result.basic.gear2.tip_diameter, 2.0 * (36 / cb + 1.6), places=9)


class TestInputs(unittest.TestCase):
    def test_dictionary_round_trip(self):
        params = make_params(driven_addendum_factor=0.8, driven_hob_edge_radius=0.3)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.rack_factors('driven'), params.rack_factors('driven'))
        self.assertIsNone(again.driven_dedendum_factor)

    def test_config_and_record_inputs(self):
        config = {"defaults": {"addendum_factor_a2": 0.8, "dedendum_factor_d2": ""}}
        params = config_manager.get_default_gear_pair_parameters(config)
        self.assertEqual(params.driven_addendum_factor, 0.8)
        self.assertIsNone(params.driven_dedendum_factor)
        inputs = output_naming.inputs_from_parameters(params)
        self.assertEqual(inputs['addendum_factor_a2'], 0.8)
        self.assertEqual(inputs['dedendum_factor_d2'], '')

    def test_headless_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with mock.patch('sys.stdout', out):
                code = fgpg_main.run_headless_mode(
                    output_dir=tmp, name="rack2",
                    overrides={'a2': 0.8, 'd2': 1.4, 'c2': None, 'e2': None})
            self.assertEqual(code, 0)
            with open(os.path.join(tmp, "rack2.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["inputs"]["addendum_factor_a2"], 0.8)
            self.assertEqual(record["inputs"]["dedendum_factor_d2"], 1.4)
            self.assertEqual(record["inputs"]["hob_edge_radius_c2"], '')
            # The record loads back with the same gear 2 rack.
            again = config_manager.get_default_gear_pair_parameters(
                {"defaults": record["inputs"]})
            self.assertEqual(again.rack_factors('driven')[:2], (0.8, 1.4))


if __name__ == "__main__":
    unittest.main()
