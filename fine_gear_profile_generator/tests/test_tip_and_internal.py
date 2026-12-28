"""Tests for narrow/pointed tooth tips, tip-round arcs and internal gear pairs."""

import unittest
from dataclasses import replace
from itertools import pairwise

import numpy as np

from fine_gear_profile_generator.core import (
    gear_core,
    gear_math,
    geometry_generator,
    internal_mating_fillet,
    outline,
)
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    Spline,
)


def _params(z1=18, x1=0.2, z2=36, x2=0.0, e=0.1, method='rack_trochoid', seg=15,
            tip_shortening=False, backlash=0.05):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=backlash, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=e,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, 15, 15), root_fillet_method=method,
        tip_shortening=tip_shortening,
    )


def _ends(el):
    if isinstance(el, Spline):
        return [np.array(el.vertices[0]), np.array(el.vertices[-1])]
    return [np.array(el.center) + el.radius * np.array([np.cos(a), np.sin(a)])
            for a in (el.start_angle, el.end_angle)]


class TestTipRound(unittest.TestCase):

    def assert_valid_outline(self, profile):
        for el in profile.elements:
            if isinstance(el, Arc):
                self.assertGreaterEqual(el.end_angle - el.start_angle, 0.0)  # never folded
        for first, second in pairwise(profile.elements):
            gap = min(np.hypot(*(p - q)) for p in _ends(first) for q in _ends(second))
            self.assertLess(gap, 1e-9)

    def test_tip_round_is_an_arc_tangent_to_flank_and_tip_circle(self):
        # Dense flank so that its last chord approximates the true tangent.
        profile, *_ = geometry_generator.generate_tooth_profile(_params(seg=5000), 'driver')
        edge = profile.elements[6]
        self.assertIsInstance(edge, Arc)
        self.assertAlmostEqual(edge.radius, 0.1)
        tip_r = 18 / 2 + 0.2 + 1.0
        centre_r = np.hypot(*edge.center)
        self.assertAlmostEqual(centre_r + edge.radius, tip_r, places=12)  # touches tip circle
        # Tangent to the flank: the flank direction at its end is perpendicular
        # to the radius of the arc.
        flank = np.array(profile.elements[5].vertices)
        direction = flank[-1] - flank[-2]
        radius_dir = flank[-1] - np.array(edge.center)
        cos = np.dot(direction, radius_dir) / np.linalg.norm(direction) / np.linalg.norm(radius_dir)
        self.assertLess(abs(cos), 1e-3)
        self.assert_valid_outline(profile)

    def test_no_tip_round_when_radius_zero(self):
        profile, *_ = geometry_generator.generate_tooth_profile(_params(e=0.0), 'driver')
        self.assertEqual(sum(isinstance(el, Arc) for el in profile.elements), 4)  # tip + root arcs
        self.assert_valid_outline(profile)

    def test_narrow_tip_shrinks_round_with_note(self):
        profile, *_ = geometry_generator.generate_tooth_profile(_params(z1=10, x1=0.6), 'driver')
        self.assertTrue(any('Tip round too large' in n for n in profile.notes))
        rounds = [el for el in profile.elements if isinstance(el, Arc) and el.center != (0, 0)]
        self.assertTrue(all(el.radius < 0.1 for el in rounds))
        self.assert_valid_outline(profile)

    def test_pointed_tip_is_topped_with_note(self):
        profile, *_ = geometry_generator.generate_tooth_profile(_params(z1=10, x1=0.8), 'driver')
        self.assertTrue(any('pointed' in n for n in profile.notes))
        self.assertLess(profile.tip_radius, 10 / 2 + 0.8 + 1.0)
        self.assert_valid_outline(profile)

    def test_normal_tooth_has_no_notes(self):
        profile, *_ = geometry_generator.generate_tooth_profile(_params(), 'driver')
        self.assertEqual(profile.notes, [])

    def test_notes_reach_the_result(self):
        result = gear_core.generate_gear_pair(_params(z1=10, x1=0.8))
        self.assertTrue(result.gear1.notes)
        self.assertEqual(result.gear2.notes, [])

    def test_impossible_tooth_raises(self):
        with self.assertRaises(ValueError):
            gear_math.fit_tooth_tip(10, 20.0, -5.0, 0.05, 1.0, 0.1)  # no tooth left


class TestInternalPair(unittest.TestCase):

    def test_textbook_internal_pair(self):
        # z1 = 18, z2 = -60, x = 0, m = 1, alpha = 20 deg:
        # a = (60 - 18)/2 = 21, eps = (sqrt(10^2-rb1^2) - sqrt(29^2-rb2^2) + a sin(alpha)) / pb
        a = np.radians(20)
        rb1, rb2 = 9 * np.cos(a), 30 * np.cos(a)
        expected = (np.sqrt(10 ** 2 - rb1 ** 2) - np.sqrt(29 ** 2 - rb2 ** 2) + 21 * np.sin(a)) / (np.pi * np.cos(a))
        eps, centre = gear_math.calculate_contact_ratio(1, 18, -60, 0.0, 0.0, 20.0)
        self.assertAlmostEqual(centre, -21.0)
        self.assertAlmostEqual(eps, expected, places=10)
        self.assertAlmostEqual(eps, 1.9361, places=4)

    def test_order_of_gears_does_not_matter(self):
        self.assertEqual(gear_math.calculate_contact_ratio(1, 18, -60, 0.1, 0.2, 20.0),
                         gear_math.calculate_contact_ratio(1, -60, 18, 0.2, 0.1, 20.0))

    def test_external_pair_unchanged(self):
        eps, centre = gear_math.calculate_contact_ratio(1, 18, 36, 0.2, 0.0, 20.0)
        self.assertAlmostEqual(eps, 1.5471, places=4)
        self.assertAlmostEqual(centre, 27.1948, places=4)

    def test_invalid_internal_pairs(self):
        with self.assertRaises(ValueError):
            gear_math.calculate_contact_ratio(1, -30, -60, 0, 0, 20.0)
        with self.assertRaises(ValueError):
            gear_math.calculate_contact_ratio(1, 40, -30, 0, 0, 20.0)

    def test_impossible_shift_combination_has_clear_message(self):
        with self.assertRaisesRegex(ValueError, "cannot mesh.*ring gear profile shift"):
            gear_math.calculate_contact_ratio(1, 10, -40, 0.8, 0.0, 20.0)

    def test_internal_pair_result(self):
        result = gear_core.generate_gear_pair(_params(z2=-60, x2=0.0, x1=0.0))
        self.assertTrue(result.analysis.is_internal)
        self.assertAlmostEqual(abs(result.analysis.center_distance), 21.0)
        self.assertAlmostEqual(result.analysis.contact_ratio, 1.9361, places=3)

    def test_standard_ring_with_small_pinion_is_flagged(self):
        # z1 = 18 with a standard 60-tooth ring: the ring tip circle (r = 29)
        # lies just inside the circle through the pinion's interference point
        # (r = 29.09), so the ring tip reaches below the pinion base circle.
        result = gear_core.generate_gear_pair(_params(z2=-60, x2=0.0, x1=0.0))
        self.assertEqual(result.analysis.mesh_status, "Interference")
        self.assertTrue(result.analysis.mesh_warnings[0].startswith("Involute interference"))
        self.assertEqual(result.to_dict()["analysis"]["mesh_status"], "Interference")
        # A larger pinion, or a negative ring shift (larger ring tip circle), clears it.
        self.assertEqual(gear_core.generate_gear_pair(
            _params(z1=24, z2=-60, x2=0.0, x1=0.0)).analysis.mesh_status, "OK")
        self.assertEqual(gear_core.generate_gear_pair(
            _params(z2=-60, x2=-0.3, x1=0.0)).analysis.mesh_status, "OK")


class TestTipShortening(unittest.TestCase):

    def test_clearance_is_restored(self):
        for z1, x1, z2, x2 in ((12, 0.6, 24, 0.36), (18, 0.2, 36, 0.0), (12, 0.5, 20, 0.5),
                               (30, -0.3, 40, 0.0)):
            with self.subTest(z1=z1, x1=x1, z2=z2, x2=x2):
                result = gear_core.generate_gear_pair(_params(z1, x1, z2, x2, tip_shortening=True))
                a = result.analysis.center_distance
                tip1, tip2 = result.gear1.profile.tip_radius, result.gear2.profile.tip_radius
                root1, root2 = z1 / 2 - 1.25 + x1, z2 / 2 - 1.25 + x2
                self.assertAlmostEqual(a - tip1 - root2, 0.25, places=10)
                self.assertAlmostEqual(a - tip2 - root1, 0.25, places=10)

    def test_no_change_when_shift_sum_is_zero(self):
        self.assertAlmostEqual(gear_math.tip_shortening_factor(18, 36, 0.3, -0.3, 20.0), 0.0, places=12)
        self.assertAlmostEqual(gear_math.tip_shortening_factor(18, 36, 0.0, 0.0, 20.0), 0.0, places=12)

    def test_factor_is_never_negative(self):
        for x1 in (-0.5, -0.2, 0.0, 0.3, 0.8):
            self.assertGreaterEqual(gear_math.tip_shortening_factor(20, 40, x1, 0.0, 20.0), 0.0)

    def test_internal_pairs_are_not_shortened(self):
        self.assertEqual(gear_math.tip_shortening_factor(18, -60, 0.2, 0.0, 20.0), 0.0)
        self.assertEqual(gear_math.tip_shortening_factor(-60, 18, 0.0, 0.2, 20.0), 0.0)

    def test_off_by_default_and_outputs_unchanged(self):
        self.assertFalse(_params().tip_shortening)
        off = gear_core.generate_gear_pair(_params(12, 0.6, 24, 0.36))
        self.assertAlmostEqual(off.gear1.profile.tip_radius, 7.6, places=12)
        self.assertAlmostEqual(off.analysis.contact_ratio, 1.3478, places=4)

    def test_contact_ratio_uses_the_shortened_tips(self):
        result = gear_core.generate_gear_pair(_params(12, 0.6, 24, 0.36, tip_shortening=True))
        self.assertAlmostEqual(result.analysis.contact_ratio, 1.2021, places=4)
        eps, _ = gear_math.calculate_contact_ratio(
            1, 12, 24, 0.6, 0.36, 20.0,
            tip_radius1=result.gear1.profile.tip_radius, tip_radius2=result.gear2.profile.tip_radius)
        self.assertAlmostEqual(result.analysis.contact_ratio, eps, places=12)

    def test_dict_round_trip(self):
        data = _params(tip_shortening=True).to_calculation_dict()
        self.assertTrue(GearPairParameters.from_dict(data).tip_shortening)
        data.pop('TIP_SHORTENING')
        self.assertFalse(GearPairParameters.from_dict(data).tip_shortening)


class TestRingTipRound(unittest.TestCase):
    """The tip round of a ring tooth: an arc tangent to the tip circle and the involute, as on an
    external tooth (ISO 21771-1, Annex A.3.1), whatever cuts the ring's root (issue #130)."""

    CASES = {
        "spur": dict(z1=24, x1=0.0, z2=-60, x2=0.0),
        "shifted": dict(z1=28, x1=0.4, z2=-85, x2=-0.6),
        "no backlash": dict(z1=24, x1=0.0, z2=-60, x2=0.0, backlash=0.0),
        "shaper": dict(z1=24, x1=0.0, z2=-60, x2=0.0, method="shaper_trochoid"),
        "mating": dict(z1=24, x1=0.0, z2=-60, x2=0.0, method="mating_optimized"),
        "helical": dict(z1=24, x1=0.0, z2=-60, x2=0.0, beta=20.0),
    }

    @staticmethod
    def ring(e, beta=0.0, **kw):
        params = replace(_params(**kw), module=2.0, helix_angle_deg=beta, tooth_edge_radius=e)
        result = gear_core.generate_gear_pair(params)
        alpha_t = np.arctan(np.tan(np.deg2rad(20.0)) / np.cos(np.deg2rad(beta)))
        rb = np.cos(alpha_t) * 2.0 * abs(kw["z2"]) / 2 / np.cos(np.deg2rad(beta))
        return result, float(rb)

    def test_form_diameter_and_arc(self):
        for name, case in self.CASES.items():
            for e in (0.05, 0.1, 0.25):
                with self.subTest(name, e=e):
                    result, rb = self.ring(e, **case)
                    basic, chain = result.basic.gear2, result.gear2.profile.segments
                    rho, ra = 2.0 * e, basic.tip_diameter / 2
                    # A.3.1: the arc's centre at r_a + rho, on the flank's normal.
                    form = np.hypot(np.sqrt((ra + rho) ** 2 - rb ** 2) - rho, rb)
                    self.assertAlmostEqual(basic.tip_form_diameter / 2, form, places=9)
                    arcs = [s for s in chain if s.role == "tip_round"]
                    self.assertEqual(len(arcs), 2)
                    for arc in arcs:
                        self.assertIsInstance(arc.curve, Arc)
                        self.assertAlmostEqual(arc.curve.radius, rho, places=12)
                        self.assertAlmostEqual(np.hypot(*arc.curve.center), ra + rho, places=9)
                    # Tangent to the flanks and to the tip circle, the land between the two arcs.
                    first = next(i for i, s in enumerate(chain) if s.role == "tip_round")
                    self.assertEqual([s.role for s in chain[first:first + 3]], ["tip_round", "top_land", "tip_round"])
                    self.assertTrue(all(s.smooth for s in chain[first:first + 4]))
                    self.assertLess(outline.chain_gap(chain), 1e-9)

    def test_sharp_tip_keeps_the_involute_up_to_the_tip_circle(self):
        for name, case in self.CASES.items():
            with self.subTest(name):
                result, rb = self.ring(0.0, **case)
                basic, chain = result.basic.gear2, result.gear2.profile.segments
                self.assertAlmostEqual(basic.tip_form_diameter, basic.tip_diameter, places=9)
                self.assertNotIn("tip_round", {s.role for s in chain})
                self.assertLess(outline.chain_gap(chain), 1e-9)
                flank = next(s for s in chain if s.role == "flank" and s.side == "right").points()
                r = np.hypot(*flank.T)
                roll = np.sqrt((r / rb) ** 2 - 1)
                turn = np.arctan2(flank[:, 1], flank[:, 0]) - roll + np.arctan(roll)
                self.assertLess(np.ptp(turn), 1e-9)  # one involute, from the tip circle on

    def test_contact_ratio_follows(self):
        # Without tip rounds the drawn flanks give the nominal contact ratio.
        analysis = self.ring(0.0, **self.CASES["spur"])[0].analysis
        self.assertAlmostEqual(analysis.contact_ratio_drawn, analysis.contact_ratio, places=9)

    def test_largest_round_and_pointed_tooth(self):
        result, _ = self.ring(0.6, **self.CASES["spur"])
        self.assertTrue(any("e reduced from 0.6 to 0.5762" in n for n in result.gear2.notes))
        chain = result.gear2.profile.segments
        self.assertNotIn("top_land", {s.role for s in chain})  # the two rounds meet
        self.assertLess(outline.chain_gap(chain), 1e-9)
        with self.assertRaisesRegex(ValueError, "ring tooth would be pointed"):
            gear_math.fit_ring_tip(60, 20.0, 2.0, 0.0, 3.0, 0.1)
        # A tip circle inside the base circle has no involute there: the rack model's curve stays.
        self.assertIsNone(gear_math.ring_tip_round(24, 20.0, 0.0, 0.0, 1.0, 0.1))
        result = gear_core.generate_gear_pair(_params(z1=12, x1=0.0, z2=-24, x2=0.0))
        self.assertEqual(result.analysis.mesh_status, "Interference")
        tips = [s for s in result.gear2.profile.segments if s.role == "tip_round"]
        self.assertTrue(tips and all(isinstance(s.curve, Spline) for s in tips))

    def test_ring_outline_runs_along_the_tooth(self):
        # The mating-optimised pinion fillet clears this outline of the ring.
        params = replace(_params(**self.CASES["spur"]), module=2.0)
        half = internal_mating_fillet.ring_outline_half(
            gear_core.generate_gear_pair(params).gear2.profile.elements)
        self.assertTrue(np.all(np.diff(np.arctan2(half[:, 1], half[:, 0])) > 0))
        self.assertTrue(np.all(np.diff(np.hypot(*half.T)) > -1e-9))


class TestDrawnFlankContact(unittest.TestCase):
    """Contact ratio over the involute flanks as drawn, and its cautions."""

    def analysis(self, **kw):
        return gear_core.generate_gear_pair(_params(**kw)).analysis

    def test_involute_radii_of_the_drawn_flank(self):
        profile, *_ = geometry_generator.generate_tooth_profile(_params(), 'driver')
        start, end = profile.involute_radii
        rb = 18 / 2 * np.cos(np.deg2rad(20))
        self.assertAlmostEqual(2 * start, 16.9183, places=4)  # SOI, as in the README rack example
        self.assertGreater(start, rb)
        self.assertLess(end, profile.tip_radius)  # ends at the tip round

    def test_default_pair_has_no_caution(self):
        a = self.analysis()
        self.assertAlmostEqual(a.contact_ratio, 1.5471, places=4)
        self.assertAlmostEqual(a.contact_ratio_drawn, 1.4784, places=4)  # tip rounds take a little
        self.assertEqual(a.contact_warnings, [])

    def test_internal_pair_18_60(self):
        a = self.analysis(z1=18, x1=0.0, z2=-60, x2=0.0)
        self.assertAlmostEqual(a.contact_ratio, 1.9361, places=4)
        self.assertAlmostEqual(a.contact_ratio_drawn, 1.7115, places=4)
        # The ring's involute, which ends at its tip round, meets the pinion just below the
        # start of its involute; that the tip circle does too is a mesh warning.
        self.assertEqual(len(a.contact_warnings), 1)
        self.assertIn("d = 16.9145", a.contact_warnings[0])
        self.assertIn("Involute interference", a.mesh_warnings[0])

    def test_undercut_internal_pinion_in_either_order(self):
        a = self.analysis(z1=12, x1=0.0, z2=-60, x2=0.0)
        b = self.analysis(z1=-60, x1=0.0, z2=12, x2=0.0)
        self.assertAlmostEqual(a.contact_ratio_drawn, b.contact_ratio_drawn, places=12)
        self.assertIn("The tip of gear 2 (d_Fa = 58.1507) reaches gear 1 past its base circle", a.contact_warnings[0])
        self.assertIn("The tip of gear 1 (d_Fa = 58.1507) reaches gear 2", b.contact_warnings[0])

    def test_ring_tip_round_is_no_contact(self):
        # Issue #119: the caution took the ring's tip circle (92.0000: contact at d = 27.4846,
        # below the start of the involute), the basic data the end of its involute.
        result = gear_core.generate_gear_pair(replace(
            _params(z1=15, x1=0.2, z2=-48, x2=0.0, method='mating_optimized'), module=2.0, pressure_angle_deg=25.0))
        gear1, gear2 = result.basic.gear1, result.basic.gear2
        self.assertAlmostEqual(gear2.tip_form_diameter, 92.2661, places=4)
        self.assertAlmostEqual(gear1.active_root_diameter, 27.6145, places=4)
        self.assertAlmostEqual(gear1.root_form_diameter, 27.5163, places=4)
        self.assertEqual(result.analysis.contact_warnings, [])

    def test_caution_and_basic_data_agree(self):
        # A caution for a tip exactly where the basic data end the path of contact early.
        warned = 0
        for z1, x1, z2, x2 in ((8, 0.0, 30, 0.0), (12, 0.0, 24, 0.0), (12, 0.3, 24, 0.0), (18, 0.2, 36, 0.0),
                               (12, 0.0, -40, 0.0), (18, 0.0, -60, -0.3), (24, 0.0, -60, 0.0)):
            for backlash in (0.0, 0.05):
                with self.subTest(z1=z1, x1=x1, z2=z2, backlash=backlash):
                    result = gear_core.generate_gear_pair(_params(z1=z1, x1=x1, z2=z2, x2=x2, backlash=backlash))
                    tips = [w for w in result.analysis.contact_warnings if w.startswith("The tip of")]
                    past = [g for g in (result.basic.gear1, result.basic.gear2) if g.mate_tip_past_involute is not None]
                    self.assertEqual(len(tips), len(past))
                    warned += len(tips)
        self.assertGreater(warned, 3)

    def test_undercut_external_pinion(self):
        a = self.analysis(z1=12, x1=0.0, z2=24, x2=0.0)
        self.assertAlmostEqual(a.contact_ratio, 1.5111, places=4)
        self.assertAlmostEqual(a.contact_ratio_drawn, 1.1799, places=4)  # deeper undercut
        self.assertEqual(len(a.contact_warnings), 1)
        self.assertIn("d = 11.3388", a.contact_warnings[0])

    def test_khk_pair(self):
        a = gear_core.generate_gear_pair(GearPairParameters(
            module=3.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
            dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
            driver=GearSpec(12, 0.6), driven=GearSpec(24, 0.36),
            segmentation=SegmentationSettings(15, 15, 15), root_fillet_method='rack_trochoid',
        )).analysis
        self.assertAlmostEqual(a.contact_ratio, 1.3478, places=4)
        self.assertAlmostEqual(a.contact_ratio_drawn, 1.3008, places=4)
        self.assertEqual(a.contact_warnings, [])

    def test_drawn_value_never_exceeds_nominal(self):
        for z1, x1, z2, x2 in ((18, 0.2, 36, 0.0), (18, 0.0, -60, -0.3), (30, 0.0, -40, 0.0),
                               (20, 0.5, 40, 0.5)):
            with self.subTest(z1=z1, z2=z2):
                a = self.analysis(z1=z1, x1=x1, z2=z2, x2=x2)
                self.assertLessEqual(a.contact_ratio_drawn, a.contact_ratio + 1e-12)

    def test_pinion_tip_beyond_the_ring_flank(self):
        # Synthetic flank radii: with a short ring flank the pinion tip passes its end.
        eps_full, cautions = gear_math.drawn_flank_contact(
            1, 18, -60, 0.0, 0.0, 20.0, (8.4578, 9.99), (29.5, 31.13))
        self.assertEqual(cautions, [])
        eps, cautions = gear_math.drawn_flank_contact(
            1, 18, -60, 0.0, 0.0, 20.0, (8.4578, 9.99), (29.5, 30.5))
        self.assertLess(eps, eps_full)
        self.assertEqual(len(cautions), 1)
        self.assertIn("The tip of gear 1 (d_Fa = 19.9800) meets gear 2", cautions[0])
        self.assertIn("beyond the end of its drawn involute (d = 61.0000)", cautions[0])

    def test_to_dict(self):
        result = gear_core.generate_gear_pair(_params(z1=12, x1=0.0, z2=24, x2=0.0))
        data = result.to_dict()['analysis']
        self.assertAlmostEqual(data['contact_ratio_drawn'], 1.1799, places=4)
        self.assertEqual(len(data['contact_warnings']), 1)


class TestRadialAssembly(unittest.TestCase):
    """Trimming interference: whether the pinion can be put into the ring radially."""

    def test_small_tooth_difference_cannot_be_assembled_radially(self):
        a = gear_core.generate_gear_pair(_params(z1=30, x1=0.0, z2=-45, x2=0.0)).analysis
        self.assertEqual(len(a.assembly_warnings), 1)
        warning = a.assembly_warnings[0]
        self.assertTrue(warning.startswith("Trimming interference"))
        self.assertIn("assemble the pair axially", warning)
        self.assertIn("at least 47 ring teeth", warning)
        # A caution about assembly only: the running mesh is still OK.
        self.assertEqual(a.mesh_status, "OK")

    def test_suggested_ring_clears_the_warning(self):
        self.assertEqual(gear_core.generate_gear_pair(
            _params(z1=30, x1=0.0, z2=-47, x2=0.0)).analysis.assembly_warnings, [])

    def test_margin_changes_sign_at_the_limit(self):
        self.assertLess(gear_math.trimming_margin(1, 30, -46, 0.0, 0.0, 20.0), 0.0)
        self.assertGreater(gear_math.trimming_margin(1, 30, -47, 0.0, 0.0, 20.0), 0.0)

    def test_remedies_named_in_the_warning(self):
        base = gear_math.trimming_margin(1, 30, -45, 0.0, 0.0, 20.0)
        # Negative ring shift (larger ring tip circle) helps, a positive pinion shift hurts,
        # a smaller pinion tip helps.
        self.assertGreater(gear_math.trimming_margin(1, 30, -45, 0.0, -0.3, 20.0), base)
        self.assertLess(gear_math.trimming_margin(1, 30, -45, 0.3, 0.0, 20.0), base)
        self.assertGreater(gear_math.trimming_margin(1, 30, -45, 0.0, 0.0, 20.0, tip_radius1=15.8),
                           base)

    def test_order_of_gears_does_not_matter(self):
        self.assertEqual(gear_math.radial_assembly_interference(1, 30, -45, 0.0, 0.0, 20.0)[0]
                         .replace("gear 1", "G").replace("gear 2", "R"),
                         gear_math.radial_assembly_interference(1, -45, 30, 0.0, 0.0, 20.0)[0]
                         .replace("gear 2", "G").replace("gear 1", "R"))
        self.assertAlmostEqual(gear_math.trimming_margin(1, 30, -45, 0.1, -0.2, 20.0),
                               gear_math.trimming_margin(1, -45, 30, -0.2, 0.1, 20.0))

    def test_external_and_documented_pairs_have_no_warning(self):
        for z1, x1, z2, x2 in ((18, 0.2, 36, 0.0), (18, 0.0, -60, 0.0), (18, 0.0, -60, -0.3),
                               (24, 0.0, -60, 0.0)):
            with self.subTest(z1=z1, z2=z2):
                a = gear_core.generate_gear_pair(_params(z1=z1, x1=x1, z2=z2, x2=x2)).analysis
                self.assertEqual(a.assembly_warnings, [])
        self.assertIsNone(gear_math.trimming_margin(1, 18, 36, 0.2, 0.0, 20.0))

    def test_ring_tip_inside_base_circle_is_left_to_the_mesh_check(self):
        self.assertIsNone(gear_math.trimming_margin(1, 18, -28, 0.0, 0.0, 20.0))
        self.assertEqual(gear_math.radial_assembly_interference(1, 18, -28, 0.0, 0.0, 20.0), [])

    def test_to_dict(self):
        data = gear_core.generate_gear_pair(_params(z1=30, x1=0.0, z2=-45, x2=0.0)).to_dict()
        self.assertEqual(len(data['analysis']['assembly_warnings']), 1)


if __name__ == '__main__':
    unittest.main()
