"""Y_F, Y_S of helical gears on the virtual spur gear (ISO 6336-3 method B).

The critical section of the hob-cut virtual gear is checked against the closed
ISO formulas with the (non-whole) virtual number of teeth, and the load point
against the ISO formula for ``d_en``.
"""

import unittest

import numpy as np

from fine_gear_profile_generator.core import gear_core, helical
from fine_gear_profile_generator.tests.test_helical import make_params
from fine_gear_profile_generator.tests.test_root_strength import iso_rack_critical_section

CASES = (  # z1, x1, beta, hob tip radius (zero backlash: the ISO formulas have none)
    (18, 0.2, 15.0, 0.2),
    (18, 0.2, 30.0, 0.2),
    (12, 0.0, 25.0, 0.38),
    (10, 0.0, 15.0, 0.2),  # undercut virtual gear
    (25, -0.3, 40.0, 0.25),
)


def virtual(result, teeth, beta):
    alpha_t = np.deg2rad(result.section.pressure_angle_deg)
    beta_b = np.arctan(np.tan(np.deg2rad(beta)) * np.cos(alpha_t))
    return helical.virtual_teeth(teeth, beta, alpha_t), beta_b


class TestHelicalRootStrength(unittest.TestCase):

    def test_virtual_teeth(self):
        # z_n = z / (cos^2(beta_b) cos(beta)); also close to z / cos^3(beta).
        z_n = helical.virtual_teeth(20, 30.0, np.arctan(np.tan(np.deg2rad(20)) / np.cos(np.deg2rad(30))))
        self.assertAlmostEqual(z_n, 29.636, places=3)  # beta_b = 28.024 deg
        self.assertAlmostEqual(helical.virtual_teeth(20, 0.0, np.deg2rad(20)), 20.0, places=12)

    def test_critical_section_matches_iso(self):
        for z1, x1, beta, rho in CASES:
            with self.subTest(z=z1, x=x1, beta=beta):
                params = make_params(z1=z1, x1=x1, beta=beta, backlash=0.0, c=rho)
                result = gear_core.generate_gear_pair(params)
                report = result.gear1.root_strength
                self.assertEqual(report.method, 'rack_trochoid')
                self.assertIn('virtual spur gear', report.note)
                z_n, _ = virtual(result, z1, beta)
                s_fn, rho_f = iso_rack_critical_section(z_n, x1, 20.0, 1.25, rho)
                self.assertAlmostEqual(report.critical_thickness, s_fn, delta=2e-4)
                self.assertAlmostEqual(report.critical_radius, rho_f, delta=0.005 * rho_f)

    def test_load_point_matches_iso(self):
        for z1, x1, beta, rho in CASES:
            with self.subTest(z=z1, x=x1, beta=beta):
                result = gear_core.generate_gear_pair(
                    make_params(z1=z1, x1=x1, beta=beta, backlash=0.0, c=rho))
                # Transverse contact ratio between the ends of the drawn involutes
                # (as for spur gears, the path starts where the mate's flank ends,
                # but not inside the base circle).
                s = result.section
                a = result.analysis.center_distance
                alpha_t = np.deg2rad(s.pressure_angle_deg)
                rb = [s.module * z * np.cos(alpha_t) / 2 for z in (z1, 36)]
                rolls = [np.sqrt(g.profile.involute_radii[1] ** 2 - b ** 2)
                         for g, b in zip((result.gear1, result.gear2), rb, strict=True)]
                path = a * np.sin(np.arccos(sum(rb) / a))
                p_bt = np.pi * s.module * np.cos(alpha_t)
                for i, (gear, z) in enumerate(((result.gear1, z1), (result.gear2, 36))):
                    sap = max(path - rolls[1 - i], 0.0)
                    eps_a = (rolls[i] - sap) / p_bt
                    z_n, beta_b = virtual(result, z, beta)
                    d_n, d_bn = z_n, z_n * np.cos(np.deg2rad(20.0))  # m_n = 1
                    d_an = d_n + 2 * gear.profile.involute_radii[1] - result.section.module * z
                    eps_an = eps_a / np.cos(beta_b) ** 2
                    p_bn = np.pi * np.cos(np.deg2rad(20.0))
                    # The virtual start of contact is kept on the base circle (an
                    # undercut gear's path starts there), as for spur gears.
                    sap_n = max(np.sqrt((d_an / 2) ** 2 - (d_bn / 2) ** 2) - p_bn * eps_an, 0.0)
                    d_en = 2 * np.hypot(sap_n + p_bn, d_bn / 2)
                    self.assertAlmostEqual(gear.root_strength.load_diameter, d_en, places=9)

    def test_helix_lowers_the_form_factor(self):
        # A larger virtual tooth number gives a lower Y_F (ISO 6336-3 trend).
        values = [gear_core.generate_gear_pair(make_params(beta=b)).gear1.root_strength.form_factor
                  for b in (10.0, 20.0, 30.0)]
        self.assertTrue(values[0] > values[1] > values[2], values)

    def test_text_output(self):
        lines = gear_core.generate_gear_pair(make_params(beta=20.0)).gear1.root_strength.lines(1.0)
        self.assertTrue(lines[0].startswith('Y_F*Y_S = '))
        self.assertTrue(lines[-1].startswith('Note: helical gear: on the virtual spur gear z_n = '))


if __name__ == '__main__':
    unittest.main()
