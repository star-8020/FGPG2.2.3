"""Mating-optimised root fillet of helical gears (stage 6c-2).

A helical pair with parallel axes meshes in every transverse plane like a spur
pair with the transverse values, so the fillet is optimised and checked in the
transverse section that FGPG draws.  The clearance checks roll the drawn
outlines; ``Y_F*Y_S`` is estimated on the virtual spur gear.
"""

from __future__ import annotations

import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, geometry_generator, helical, root_strength
from fine_gear_profile_generator.tests.test_helical import make_params
from fine_gear_profile_generator.tests.test_mating_fillet import MeshCheck

ALLOWANCE = 0.05  # default, in m_n


def mating(**kw):
    return make_params(root_fillet_method='mating_optimized', mating_allowance=ALLOWANCE, **kw)


class TestHelicalMatingFillet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = gear_core.generate_gear_pair(mating(seg=40))
        cls.rack = gear_core.generate_gear_pair(make_params(seg=40))

    def test_fillet_is_used_and_stronger_than_rack(self):
        for gear, ref in ((self.result.gear1, self.rack.gear1), (self.result.gear2, self.rack.gear2)):
            info = gear.fillet_info
            self.assertIsNotNone(info)
            self.assertEqual(gear.notes, [])
            self.assertGreaterEqual(info.min_clearance, -1e-6)
            self.assertGreaterEqual(info.form_over_dimension, 0.0)
            self.assertLess(info.strength, 0.85 * info.rack_strength)
            # The rack value compared with is the hob-cut virtual gear's, as for
            # a helical gear drawn with the rack fillet.
            self.assertAlmostEqual(info.rack_strength, ref.root_strength.product, places=9)
            self.assertAlmostEqual(gear.root_strength.product, info.strength, places=12)
            self.assertIn('virtual spur gear', gear.root_strength.note)
        # The involute above the start of active profile is the rack-cut one.
        self.assertAlmostEqual(self.result.gear1.profile.involute_radii[1],
                               self.rack.gear1.profile.involute_radii[1], places=12)
        self.assertAlmostEqual(self.result.analysis.contact_ratio_drawn,
                               self.rack.analysis.contact_ratio_drawn, places=9)

    def test_outlines_clear_with_allowance_and_touch_on_involutes(self):
        """At a_w - allowance/2 the transverse outlines first touch on the involutes."""
        a_w = abs(self.result.analysis.center_distance)
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = MeshCheck(self.result, a_w - ALLOWANCE / 2, steps=120)  # m_n = 1
        for sign in (1, -1):
            contact = mesh.first_contact(sign)
            # Turned just past the first touch (2e-5 rad, 0.4 um at the tip of
            # gear 2): the margin left in the fillet at half the allowance is a
            # few um here, less than for the spur pair of the spur test.
            in1, in2 = mesh.overlap(contact + sign * 2e-5)
            self.assertTrue(len(in1) and len(in2))
            self.assertGreaterEqual(in1.min(), info1.form_diameter / 2 - 1e-9)
            self.assertGreaterEqual(in2.min(), info2.form_diameter / 2 - 1e-9)

    def test_larger_approach_hits_the_fillet(self):
        a_w = abs(self.result.analysis.center_distance)
        info1, info2 = self.result.gear1.fillet_info, self.result.gear2.fillet_info
        mesh = MeshCheck(self.result, a_w - 1.5 * ALLOWANCE, steps=120)
        in1, in2 = mesh.overlap(mesh.first_contact(1) + 5e-5)
        self.assertTrue((len(in1) and in1.min() < info1.form_diameter / 2)
                        or (len(in2) and in2.min() < info2.form_diameter / 2))

    def test_no_arc_falls_back_to_rack_with_note(self):
        result = gear_core.generate_gear_pair(mating(z1=10, x1=0.0, beta=15.0))
        self.assertIsNone(result.gear1.fillet_info)
        self.assertTrue(any('rack fillet is used' in n for n in result.gear1.notes))
        self.assertIsNotNone(result.gear1.root_strength.product)

    def test_shaper_fillet_still_falls_back(self):
        result = gear_core.generate_gear_pair(make_params(root_fillet_method='shaper_trochoid'))
        self.assertTrue(any('not available for helical gears' in n for n in result.gear1.notes))


class TestTransverseToVirtual(unittest.TestCase):
    """The normal-section mapping used for the mating-optimised fillet."""

    def test_spur_is_unchanged(self):
        params = make_params(beta=0.0)
        flank = geometry_generator._rack_flank(params, 'driver')
        mapped = helical.transverse_to_virtual(flank, 18, 1.0, 0.0, 18.0, 1.0)
        self.assertLess(np.abs(mapped - flank).max(), 1e-12)

    def test_rack_flank_close_to_hob_cut_virtual_flank(self):
        """Mapped rack-cut flank against the hob-cut virtual flank: within 2 % in Y_F*Y_S."""
        for z1, x1, beta in ((18, 0.2, 20.0), (12, 0.0, 30.0), (25, 0.3, 15.0), (30, 0.0, 40.0)):
            with self.subTest(z=z1, beta=beta):
                result = gear_core.generate_gear_pair(make_params(z1=z1, x1=x1, beta=beta))
                section = result.section
                tooth = geometry_generator.resolve_tooth(section, 'driver')
                rb = 0.5 * section.module * z1 * np.cos(tooth.base_angle)
                virtual = geometry_generator._helical_virtual_gear(
                    section, tooth, 0.0, rb * np.sqrt(1 + tooth.involute_theta_end ** 2))
                # Load where the pair puts it (as for the rack fillet of this gear).
                virtual.load = float(np.sqrt((result.gear1.root_strength.load_diameter / 2) ** 2
                                             - virtual.base_radius ** 2))
                exact = root_strength.root_form_factors(
                    virtual.rack_flank, virtual.module, virtual.teeth, virtual.pressure_angle,
                    virtual.flank_base_angle, virtual.load)
                _, _, b = helical.normal_values(section)
                mapped = root_strength.root_form_factors(
                    helical.transverse_to_virtual(geometry_generator._rack_flank(section, 'driver'),
                                                  z1, section.module, b, virtual.teeth,
                                                  virtual.module),
                    virtual.module, virtual.teeth, virtual.pressure_angle,
                    virtual.flank_base_angle, virtual.load)
                self.assertAlmostEqual(mapped.product / exact.product, 1.0, delta=0.02)
                self.assertAlmostEqual(mapped.critical_thickness / exact.critical_thickness, 1.0,
                                       delta=0.01)


if __name__ == '__main__':
    unittest.main()
