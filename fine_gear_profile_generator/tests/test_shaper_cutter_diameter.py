"""Outside diameter of the shaper cutter in the results.

The expected diameters are worked out here from the tight mesh of cutter and gear
(ISO 21771-1, 5.3): the generating pressure angle follows from the profile shifts,
``inv(alpha_w) = inv(alpha) + 2 tan(alpha) (x_E + x_0) / (z + z_0)`` (a ring gear has
negative ``z`` and shift), the centre distance from ``cos(alpha_w)``, and the cutter's
outside circle touches the gear's root circle.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace

import numpy as np
from scipy.optimize import brentq

from fine_gear_profile_generator.core import gear_core
from fine_gear_profile_generator.core.models import GearPairParameters, ShaperCutterParameters
from fine_gear_profile_generator.tests.helpers import with_counts
from fine_gear_profile_generator.utils import config_manager, output_naming

DEFAULTS = with_counts(config_manager.get_default_gear_pair_parameters())


def expected_diameters(params: GearPairParameters, gear_type: str):
    """``(d_a0, d_f)`` of a shaper-cut gear from the formulas above."""
    spec = params.driver if gear_type == 'driver' else params.driven
    cutter = params.shaper_cutter
    alpha_n, beta = np.deg2rad(params.pressure_angle_deg), np.deg2rad(params.helix_angle_deg)
    alpha_t = np.arctan(np.tan(alpha_n) / np.cos(beta))
    m_n, m_t = params.module, params.module / np.cos(beta)
    z, z_0, sign = abs(spec.teeth), cutter.teeth, (1 if spec.teeth > 0 else -1)
    x_e = spec.profile_shift - params.backlash_factor / (2 * np.sin(alpha_n))  # 9.5

    def inv(angle):
        return np.tan(angle) - angle

    # External: x_E + x_0 over z + z_0.  Ring: x_0 - (-x_E) over z_0 - z.
    target = inv(alpha_t) + 2 * np.tan(alpha_n) * (x_e + cutter.profile_shift) / (sign * z + z_0)
    alpha_w = brentq(lambda angle: inv(angle) - target, 1e-6, 1.4, xtol=1e-15)
    centre = abs(sign * z + z_0) * m_t / 2 * np.cos(alpha_t) / np.cos(alpha_w)
    dedendum = params.rack_factors(gear_type)[1]
    root = m_t * z / 2 + sign * m_n * (x_e - dedendum)
    return 2 * (centre - root if sign > 0 else root - centre), 2 * root


def shaper_pair(**changes):
    changes.setdefault('shaper_cutter', ShaperCutterParameters(teeth=24))
    return replace(DEFAULTS, root_fillet_method='shaper_trochoid', **changes)


class TestShaperCutterDiameter(unittest.TestCase):
    def check(self, params, gear_type):
        result = gear_core.generate_gear_pair(params)
        gear = result.basic.gear1 if gear_type == 'driver' else result.basic.gear2
        diameter, root = expected_diameters(params, gear_type)
        self.assertAlmostEqual(gear.root_diameter, root, places=8)
        self.assertEqual(gear.shaper_cutter_teeth, params.shaper_cutter.teeth)
        self.assertAlmostEqual(gear.shaper_cutter_outside_diameter, diameter, places=8)
        data = gear.to_dict()
        self.assertEqual(data["shaper_cutter_teeth"], params.shaper_cutter.teeth)
        self.assertEqual(data["shaper_cutter_outside_diameter_mm"],
                         gear.shaper_cutter_outside_diameter)
        lines = [line for line in gear.lines(params.module) if line.startswith("shaper cutter")]
        self.assertEqual(len(lines), 1)
        self.assertIn(f"(z_0 = {params.shaper_cutter.teeth})", lines[0])
        self.assertIn(f"d_a0 = {diameter:.4f} mm", lines[0])
        return gear

    def test_external(self):
        for name, changes in {
            'spur': {},
            'no backlash': {'backlash_factor': 0.0},
            'shifted cutter': {'shaper_cutter': ShaperCutterParameters(teeth=30, profile_shift=0.1)},
            'sharp tip': {'shaper_cutter': ShaperCutterParameters(teeth=24, tip_radius_factor=0.0)},
            'protuberance flank': {'shaper_cutter': ShaperCutterParameters(
                teeth=40, tip_radius_factor=0.3, protuberance_factor=0.05,
                protuberance_angle_deg=10.0)},
            'helical': {'helix_angle_deg': 20.0},
        }.items():
            with self.subTest(name):
                for gear_type in ('driver', 'driven'):
                    self.check(shaper_pair(**changes), gear_type)

    def test_ring(self):
        ring = replace(DEFAULTS.driven, teeth=-60)
        for helix in (0.0, 20.0):
            with self.subTest(helix=helix):
                self.check(shaper_pair(driven=ring, helix_angle_deg=helix), 'driven')

    def ring_51(self, dedendum):
        """Ring of a 22/51 pair, m = 4, tooth thickness 0.1 mm under nominal."""
        return replace(
            DEFAULTS, module=4.0, pressure_angle_deg=25.0, helix_angle_deg=0.0,
            driver=replace(DEFAULTS.driver, teeth=22, profile_shift=0.2),
            driven=replace(DEFAULTS.driven, teeth=-51, profile_shift=0.2),
            backlash_factor=0.1 * np.cos(np.deg2rad(25.0)) / 4.0,
            addendum_factor=1.0, dedendum_factor=1.25, hob_edge_radius=0.3, tooth_edge_radius=0.0,
            driven_addendum_factor=0.8, driven_dedendum_factor=dedendum,
            root_fillet_method='rack_trochoid', driven_fillet_method='shaper_trochoid',
            shaper_cutter=ShaperCutterParameters(teeth=20, tip_radius_factor=0.0))

    def test_backlash_moves_it_off_the_nominal_size(self):
        # The 20-tooth cutter of nominal size, 4 * (20 + 2 * 1.25) = 90 mm, cuts a smaller
        # root circle than the ring's d_f, so d_f needs a slightly larger cutter.
        gear = self.check(self.ring_51(1.25), 'driven')
        self.assertAlmostEqual(gear.shaper_cutter_outside_diameter, 90.038766, places=6)
        self.assertAlmostEqual(gear.root_diameter, 212.614451, places=6)
        gear = self.check(self.ring_51(1.2451543), 'driven')
        self.assertAlmostEqual(gear.shaper_cutter_outside_diameter, 90.0, delta=1e-6)
        self.assertAlmostEqual(gear.root_diameter, 212.575685, delta=1e-6)

    def test_only_for_the_gear_cut_by_the_cutter(self):
        gear = gear_core.generate_gear_pair(self.ring_51(1.25)).basic.gear1  # cut by the rack
        for basic in (gear, gear_core.generate_gear_pair(DEFAULTS).basic.gear2):
            self.assertIsNone(basic.shaper_cutter_teeth)
            self.assertIsNone(basic.shaper_cutter_outside_diameter)
            self.assertIsNone(basic.to_dict()["shaper_cutter_outside_diameter_mm"])
            self.assertFalse([line for line in basic.lines(4.0) if "shaper cutter" in line])

    def test_rack_used_instead(self):
        # A cutter that doesn't fit inside the ring: the rack root is drawn, so no diameter.
        params = shaper_pair(driven=replace(DEFAULTS.driven, teeth=-60),
                             shaper_cutter=ShaperCutterParameters(teeth=70))
        gear = gear_core.generate_gear_pair(params).basic.gear2
        self.assertIsNone(gear.shaper_cutter_outside_diameter)

    def test_run_record(self):
        params = self.ring_51(1.25)
        result = gear_core.generate_gear_pair(params)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'record.json')
            output_naming.write_run_record(
                path, output_naming.inputs_from_parameters(params), result, {})
            with open(path, encoding='utf-8') as handle:
                record = json.load(handle)
        value = record["results"]["basic_data"]["gear2"]["shaper_cutter_outside_diameter_mm"]
        self.assertAlmostEqual(value, 90.038766, places=6)


if __name__ == '__main__':
    unittest.main()
