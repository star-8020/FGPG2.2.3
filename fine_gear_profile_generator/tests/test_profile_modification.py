"""Profile slope modification and profile crowning (ISO 21771-1, 8.3.3 and 8.3.4)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from dataclasses import replace
from itertools import pairwise
from unittest import mock

import numpy as np

from fine_gear_profile_generator import main as fgpg_main
from fine_gear_profile_generator.core import gear_core, inspection
from fine_gear_profile_generator.core.models import GearPairParameters, Spline
from fine_gear_profile_generator.core.profile_relief import ProfileRelief
from fine_gear_profile_generator.tests.test_inspection import _pair, _pins_on_outline
from fine_gear_profile_generator.tests.test_profile_relief import (deviation, flank_vertices,
                                                                   make_params, roll, run,
                                                                   section)
from fine_gear_profile_generator.utils import config_manager


def expected(r, rb, r_ff, r_fa, slope=0.0, crowning=0.0, centre=None):
    """Slope and crowning normal to the involute at radius ``r`` (transverse)."""
    rho, lo, hi = roll(r, rb), roll(r_ff, rb), roll(r_fa, rb)
    out = np.zeros_like(rho)
    if slope > 0:
        out += slope * (rho - lo) / (hi - lo)
    elif slope < 0:
        out += -slope * (hi - rho) / (hi - lo)
    if crowning:
        c = 0.5 * (lo + hi) if centre is None else roll(centre / 2, rb)
        out += crowning * ((rho - c) / max(c - lo, hi - c)) ** 2
    return out


def closed(elements):
    def ends(el):
        if isinstance(el, Spline):
            return [np.asarray(el.vertices[0]), np.asarray(el.vertices[-1])]
        c = np.asarray(el.center)
        return [c + el.radius * np.array([np.cos(t), np.sin(t)])
                for t in (el.start_angle, el.end_angle)]
    return max(min(np.linalg.norm(p - q) for p in ends(a) for q in ends(b))
               for a, b in pairwise(elements))


class TestFlank(unittest.TestCase):
    def check(self, params, slope=0.0, crowning=0.0, centre=None):
        rb, start, r_ff, r_fa = section(params)
        modified = replace(params, profile_slope=slope, profile_crowning=crowning,
                           profile_crowning_diameter=centre or 0.0)
        profile = gear_core.generate_gear_pair(modified).gear1.profile
        r_ff = profile.involute_radii[0]  # where the fillet meets the modified flank (#146)
        r, dev = deviation(flank_vertices(profile), rb, start)
        on_flank = (r > r_ff * (1 + 1e-9)) & (r < r_fa * (1 - 1e-9))
        if params.tooth_edge_radius > 0:
            # The tip round takes over a little below d_Fa.
            on_flank &= r < r_fa - params.tooth_edge_radius * params.module
        self.assertGreater(on_flank.sum(), 20)
        np.testing.assert_allclose(dev[on_flank],
                                   expected(r[on_flank], rb, r_ff, r_fa, slope, crowning, centre),
                                   atol=1e-9)
        self.assertLess(closed(profile.elements), 1e-9)
        return profile

    def test_positive_and_negative_slope(self):
        for slope in (0.02, -0.02):
            for e in (0.0, 0.1):
                with self.subTest(slope=slope, e=e):
                    self.check(make_params(e=e), slope=slope)

    def test_crowning_centred_and_off_centre(self):
        params = make_params(e=0.1)
        _, _, r_ff, r_fa = section(params)
        for centre in (None, 2 * (r_ff + 0.3 * (r_fa - r_ff))):
            with self.subTest(centre=centre):
                profile = self.check(params, crowning=0.01, centre=centre)
                self.assertTrue(any("8.3.4" in n for n in profile.notes))

    def test_combined_with_relief_and_helical(self):
        params = make_params(e=0.1, beta=15.0)
        rb, start, r_ff, r_fa = section(params)
        d_ca = 2 * (r_fa - 0.2 * (r_fa - r_ff))
        combined = replace(params, profile_slope=-0.01, profile_crowning=0.005, tip_relief=0.01,
                           tip_relief_diameter=d_ca)
        profile = gear_core.generate_gear_pair(combined).gear1.profile
        r_ff = profile.involute_radii[0]
        r, dev = deviation(flank_vertices(profile), rb, start)
        on_flank = (r > r_ff * (1 + 1e-9)) & (r < d_ca / 2)
        np.testing.assert_allclose(dev[on_flank],
                                   expected(r[on_flank], rb, r_ff, r_fa, -0.01, 0.005),
                                   atol=1e-9)
        self.assertLess(closed(profile.elements), 1e-9)

    def test_root_fillet_turns_with_the_flank(self):
        # The fillet meets the flank where the modification is largest at the root.
        params = make_params()
        plain = gear_core.generate_gear_pair(params).gear1.profile.root_strength
        crowned = gear_core.generate_gear_pair(
            replace(params, profile_crowning=0.01)).gear1.profile.root_strength
        tip_side = gear_core.generate_gear_pair(
            replace(params, profile_slope=0.01)).gear1.profile.root_strength
        self.assertLess(crowned.critical_thickness, plain.critical_thickness)
        # Nothing is taken off at d_Ff; only the move to the tangent flank (#146) is left, far below the crowning's.
        self.assertLess(abs(tip_side.critical_thickness - plain.critical_thickness), 1e-3)
        self.assertGreater(plain.critical_thickness - crowned.critical_thickness, 0.01)

    def test_no_modification_changes_nothing(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params).gear1.profile
        same = gear_core.generate_gear_pair(
            replace(params, profile_crowning_diameter=40.0)).gear1.profile
        self.assertEqual(plain.elements, same.elements)
        self.assertIsNone(same.flank_modification)

    def test_drawn_contact_ratio_unchanged(self):
        params = make_params(e=0.1)
        plain = gear_core.generate_gear_pair(params)
        crowned = gear_core.generate_gear_pair(replace(params, profile_crowning=0.01))
        self.assertEqual(plain.analysis.contact_ratio_drawn, crowned.analysis.contact_ratio_drawn)


class TestInspection(unittest.TestCase):
    def test_exact_span_of_an_unmodified_flank(self):
        # With no modification the exact span equals the closed formula.
        params = _pair(2.0, 20, 0.2, 40, 0.0, backlash=0.05)
        rb, start, r_ff, r_fa = section(params)
        plain = ProfileRelief(rb, start, 0.0, roll(r_fa, rb), roll(r_fa, rb), 0.0,
                              roll(r_ff, rb), roll(r_ff, rb))
        for k in (2, 3, 4):
            w, _ = inspection._modified_span(plain, 20, k, roll(r_ff, rb), roll(r_fa, rb))
            self.assertAlmostEqual(w, inspection.span_measurement(2.0, 20, 20.0, 0.2, 0.05, k),
                                   places=10)

    def test_pins_placed_on_the_drawn_outline(self):
        for z1 in (20, 21):
            base = _pair(2.0, z1, 0.2, 40, 0.0, backlash=0.05, involute_points=200)
            for extra in (dict(profile_crowning=0.02), dict(profile_slope=0.03),
                          dict(profile_slope=-0.03, profile_crowning=0.01,
                               profile_crowning_diameter=43.5)):
                with self.subTest(z1=z1, **extra):
                    params = replace(base, **extra)
                    dims = inspection.inspect_gear_pair(params, gear_core.generate_gear_pair(params))[0]
                    plain = inspection.inspect_gear_pair(base, gear_core.generate_gear_pair(base))[0]
                    self.assertAlmostEqual(dims.pins.measurement,
                                           _pins_on_outline(params, 'driver', dims.pins.pin_diameter),
                                           delta=1e-4)
                    self.assertLess(dims.pins.measurement, plain.pins.measurement)
                    self.assertLess(dims.span.span, plain.span.span)
                    self.assertTrue(any("measured on the modified flank" in n for n in dims.notes))

    def test_span_drop_is_twice_the_modification(self):
        # Pure slope: W/2 = max(d0 - delta) over the flank, so the drop lies between twice
        # the modification at the new and at the old contact point.
        params = _pair(2.0, 20, 0.2, 40, 0.0, backlash=0.05)
        rb, _, r_ff, r_fa = section(params)
        plain = inspection.inspect_gear_pair(params, gear_core.generate_gear_pair(params))[0]
        sloped = replace(params, profile_slope=0.02)
        result = gear_core.generate_gear_pair(sloped)
        dims = inspection.inspect_gear_pair(sloped, result)[0]
        r_ff = result.gear1.profile.involute_radii[0]

        def delta(diameter):
            rho = roll(diameter / 2, rb)
            return 0.02 * (rho - roll(r_ff, rb)) / (roll(r_fa, rb) - roll(r_ff, rb))

        drop = plain.span.span - dims.span.span
        self.assertGreaterEqual(drop, 2 * delta(dims.span.contact_diameter) - 1e-12)
        self.assertLessEqual(drop, 2 * delta(plain.span.contact_diameter) + 1e-12)
        self.assertAlmostEqual(drop, 2 * delta(plain.span.contact_diameter), delta=5e-4)

    def test_helical_first_order(self):
        params = make_params(beta=15.0, e=0.1)
        plain = inspection.inspect_gear_pair(params, gear_core.generate_gear_pair(params))[0]
        crowned = replace(params, profile_crowning=0.01)
        dims = inspection.inspect_gear_pair(crowned, gear_core.generate_gear_pair(crowned))[0]
        self.assertLess(dims.pins.measurement, plain.pins.measurement)
        self.assertTrue(any("first order" in n for n in dims.notes))

    def test_thickness_limits_follow(self):
        params = _pair(2.0, 20, 0.2, 40, 0.0, backlash=0.05)
        limits = dict(driver_thickness_upper=-0.05, driver_thickness_lower=-0.1)
        plain = replace(params, **limits)
        crowned = replace(plain, profile_crowning=0.01)
        a = inspection.inspect_gear_pair(plain, gear_core.generate_gear_pair(plain))[0]
        b = inspection.inspect_gear_pair(crowned, gear_core.generate_gear_pair(crowned))[0]
        drop_w = a.span.span - b.span.span
        drop_m = a.pins.measurement - b.pins.measurement
        self.assertAlmostEqual(a.limits.span_upper - b.limits.span_upper, drop_w, places=12)
        self.assertAlmostEqual(a.limits.pin_lower - b.limits.pin_lower, drop_m, places=12)


class TestRefusedAndInputs(unittest.TestCase):
    def test_refused(self):
        params = make_params(e=0.1)
        cases = (
            (dict(profile_crowning=0.01, profile_crowning_diameter=10.0), "must lie on the"),
            (dict(profile_slope=3.0), "pointed"),
        )
        for extra, message in cases:
            with self.subTest(extra=extra):
                with self.assertRaisesRegex(ValueError, message):
                    gear_core.generate_gear_pair(replace(params, **extra))
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            make_params(profile_crowning=-0.01)

    def test_negative_slope_with_tip_chamfer_and_internal(self):
        result = gear_core.generate_gear_pair(make_params(tip_chamfer_height=0.2, profile_slope=-0.01))
        self.assertTrue(any("8.3.3" in n for n in result.gear1.profile.notes))
        ring = gear_core.generate_gear_pair(make_params(z2=-60, driven_profile_crowning=0.01))
        self.assertTrue(any("8.3.4" in n for n in ring.gear2.profile.notes))

    def test_dictionary_and_config(self):
        params = make_params(profile_slope=-0.01, profile_crowning=0.02,
                             profile_crowning_diameter=42.0, driven_profile_crowning=0.005)
        again = GearPairParameters.from_dict(params.to_calculation_dict())
        self.assertEqual(again.profile_modification('driver'), (-0.01, 0.02, 42.0))
        self.assertEqual(again.profile_modification('driven'), (0.0, 0.005, 0.0))
        loaded = config_manager.get_default_gear_pair_parameters(
            {"defaults": {"profile_slope_cha": 0.01, "profile_crowning_ca2": 0.02,
                          "profile_crowning_dca2": 36.0}})
        self.assertEqual(loaded.profile_modification('driver'), (0.01, 0.0, 0.0))
        self.assertEqual(loaded.profile_modification('driven'), (0.0, 0.02, 36.0))
        self.assertEqual(config_manager.get_default_gear_pair_parameters()
                         .profile_modification('driver'), (0.0, 0.0, 0.0))

    def test_headless_and_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, out = run(tmp, overrides={'profile_crowning': 0.01, 'profile_slope': -0.005})
            self.assertEqual(code, 0, out)
            self.assertIn("profile crowning C_alpha", out)
            with open(os.path.join(tmp, "run.json"), encoding="utf-8") as handle:
                inputs = json.load(handle)["inputs"]
        self.assertEqual(inputs["profile_crowning_ca"], 0.01)
        self.assertEqual(inputs["profile_slope_cha"], -0.005)
        argv = ['--headless', '--profile-slope', '0.01', '--profile-crowning', '0.02',
                '--profile-crowning-diameter', '42', '--profile-crowning-2', '0.003']
        with mock.patch.object(fgpg_main, 'run_headless_mode', return_value=0) as headless:
            with self.assertRaises(SystemExit):
                fgpg_main.main(argv)
        params = fgpg_main._apply_overrides(make_params(), headless.call_args[0][7])
        self.assertEqual(params.profile_modification('driver'), (0.01, 0.02, 42.0))
        self.assertEqual(params.profile_modification('driven'), (0.0, 0.003, 0.0))


if __name__ == "__main__":
    unittest.main()
