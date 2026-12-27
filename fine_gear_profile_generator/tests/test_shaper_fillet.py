# -*- coding: utf-8 -*-
"""Tests for the shaper-cutter root fillet (core/shaper_fillet.py) and its integration."""

import unittest
from dataclasses import replace
from functools import partial
from itertools import pairwise

import numpy as np
from scipy.spatial.distance import cdist

from fine_gear_profile_generator.core import gear_core, gear_math, geometry_generator
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    ShaperCutterParameters,
    Spline,
)
from fine_gear_profile_generator.core.shaper_fillet import generate_shaper_fillet

MODULE = 1.0
ALPHA_DEG = 20.0
BACKLASH = 0.05
ADDENDUM = 1.0
DEDENDUM = 1.25
HOB_EDGE = 0.2
TIP_EDGE = 0.1


def _gear_data(teeth, shift):
    """Return the quantities shared by the rack and shaper methods for one gear."""
    (z, x, b, a, d, c, e) = gear_math.handle_internal_gear_parameters(
        teeth, shift, BACKLASH, ADDENDUM, DEDENDUM, HOB_EDGE, TIP_EDGE
    )
    # As the geometry generator: the backlash is tool infeed (ISO 21771-1 9.5).
    x, b, a, d = gear_math.apply_tool_infeed(teeth > 0, x, b, a, d, ALPHA_DEG)
    (base_angle, _, flank_base, theta_is, _, _, _, _, _) = gear_math.calculate_gear_parameters(
        MODULE, z, ALPHA_DEG, x, b, a, d, c, e
    )
    alpha_transition = (
        (2 * (c * (1 - np.sin(base_angle)) - d) * np.sin(base_angle) + b) / (z * np.cos(base_angle))
        - 2 * c * np.cos(base_angle) / z + np.pi / (2 * z)
    )
    theta_end = (
        2 * c * np.cos(base_angle) / z
        - 2 * (d - x - c * (1 - np.sin(base_angle))) * np.cos(base_angle) / (z * np.sin(base_angle))
    )
    return dict(z=z, x=x, d=d, c=c, base_angle=base_angle, flank_base=flank_base,
                theta_is=theta_is, alpha_transition=alpha_transition, theta_end=theta_end,
                root_radius=MODULE * (z / 2 + x - d), rb=0.5 * MODULE * z * np.cos(base_angle))


def _shaper(g, n0, protuberance=0.0, samples=200):
    return generate_shaper_fillet(
        MODULE, g['z'], g['base_angle'], g['flank_base'], g['root_radius'],
        n0, g['c'] * MODULE, protuberance * MODULE, samples=samples,
    )


def _rack_points(g, count=20000):
    return np.array(geometry_generator.rack_trochoid_root_curve(
        MODULE, g['z'], g['x'], g['d'], g['c'], g['theta_end'], g['alpha_transition'], count
    ))


def _gap_to_involute(g, point):
    """Arc-length distance of a point from the flank-1 involute (positive = into the tooth)."""
    r = np.hypot(*point)
    alpha_r = np.arccos(g['rb'] / r)
    return (np.arctan2(point[1], point[0]) - g['flank_base'] - (np.tan(alpha_r) - alpha_r)) * r


class TestShaperFilletGeometry(unittest.TestCase):

    def test_converges_to_rack_fillet(self):
        """With n0 -> infinity the shaper fillet must approach the rack (hob) fillet ~ 1/n0."""
        g = _gear_data(18, 0.2)
        rack = _rack_points(g)
        deviations = {}
        for n0 in (100, 1000, 10000):
            fillet = _shaper(g, n0).points
            deviations[n0] = cdist(fillet, rack).min(axis=1).max()
        self.assertLess(deviations[1000], 5e-3)
        self.assertLess(deviations[10000], 5e-4)
        self.assertGreater(deviations[100] / deviations[1000], 5)
        self.assertGreater(deviations[1000] / deviations[10000], 5)

    def test_fillet_starts_on_root_circle_and_ends_on_involute(self):
        g = _gear_data(18, 0.2)
        result = _shaper(g, 40)
        self.assertTrue(result.tangent_to_involute)
        self.assertAlmostEqual(np.hypot(*result.points[0]), g['root_radius'], places=10)
        self.assertAlmostEqual(_gap_to_involute(g, result.points[-1]), 0.0, places=9)
        # Below the SOI the fillet stays on the space side of the involute (no undercut).
        for p in result.points[:-1]:
            if np.hypot(*p) >= g['rb']:
                self.assertLess(_gap_to_involute(g, p), 1e-9)

    def test_fewer_cutter_teeth_raise_the_start_of_involute(self):
        g = _gear_data(36, 0.0)
        soi = [_shaper(g, n0).soi_radius for n0 in (20, 50, 200, 5000)]
        self.assertTrue(all(a > b for a, b in pairwise(soi)), soi)

    def test_undercut_matches_rack_intersection(self):
        g = _gear_data(10, 0.0)
        self.assertLess(g['theta_is'], 0)  # rack method predicts undercut
        theta_is, _ = gear_math.solve_undercut_angles(
            MODULE, g['z'], g['base_angle'], g['x'], g['d'], g['c'],
            g['flank_base'], g['alpha_transition'], [0.01, g['theta_end']],
        )
        rack_soi = g['rb'] * np.sqrt(1 + theta_is ** 2)
        result = _shaper(g, 100000)
        self.assertFalse(result.tangent_to_involute)
        self.assertAlmostEqual(result.soi_radius, rack_soi, delta=1e-4)
        self.assertAlmostEqual(_gap_to_involute(g, result.points[-1]), 0.0, places=9)

    def test_protuberance_creates_relief_and_raises_soi(self):
        g = _gear_data(18, 0.2)
        plain = _shaper(g, 50)
        relieved = _shaper(g, 50, protuberance=0.03)
        self.assertTrue(plain.tangent_to_involute)
        self.assertFalse(relieved.tangent_to_involute)
        self.assertGreater(relieved.soi_radius, plain.soi_radius)

    def test_sharp_tip_is_the_limit_of_a_small_tip_radius(self):
        """rho0 = 0 gives the path of the cutter's corner; the fillets of smaller and
        smaller tip rounds tend to it in proportion to rho0 (spur and helical)."""
        for teeth, shift, n0, helix_deg, tangent in (
                (18, 0.2, 20, 0.0, True), (43, 0.0, 20, 0.0, True), (100, 0.5, 50, 0.0, True),
                (10, 0.0, 20, 0.0, False), (18, 0.2, 20, 20.0, True), (9, 0.0, 15, 20.0, False)):
            with self.subTest(teeth=teeth, shift=shift, n0=n0, helix=helix_deg):
                g = _gear_data(teeth, shift)

                cut = partial(generate_shaper_fillet, MODULE, g['z'], g['base_angle'], g['flank_base'],
                              g['root_radius'], n0, samples=50, helix_angle_rad=np.deg2rad(helix_deg))
                sharp = cut(tip_radius=0.0)
                self.assertEqual(sharp.tangent_to_involute, tangent)
                self.assertAlmostEqual(np.hypot(*sharp.points[0]), g['root_radius'], places=10)
                self.assertAlmostEqual(_gap_to_involute(g, sharp.points[-1]), 0.0, places=9)
                self.assertTrue((np.diff(np.hypot(*sharp.points.T)) > 0).all())
                for rho in (1e-3, 1e-4):
                    small = cut(tip_radius=rho * MODULE)
                    self.assertEqual(small.tangent_to_involute, tangent)
                    self.assertLess(np.hypot(*(small.points - sharp.points).T).max(), rho * MODULE)

    def test_infeasible_cutters_are_rejected(self):
        g = _gear_data(18, 0.2)
        with self.assertRaises(ValueError):
            generate_shaper_fillet(MODULE, g['z'], g['base_angle'], g['flank_base'],
                                   g['root_radius'], 4, 0.2)  # too few teeth
        with self.assertRaises(ValueError):
            generate_shaper_fillet(MODULE, g['z'], g['base_angle'], g['flank_base'],
                                   g['root_radius'], 50, 0.8)  # tip round does not fit
        for tip in (0.0, 0.01):  # protuberance above the tip radius, also of a sharp tip
            with self.assertRaisesRegex(ValueError, "protuberance must not exceed its tip radius"):
                generate_shaper_fillet(MODULE, g['z'], g['base_angle'], g['flank_base'],
                                       g['root_radius'], 50, tip, 0.02)
        with self.assertRaises(ValueError):
            generate_shaper_fillet(MODULE, -g['z'], g['base_angle'], g['flank_base'],
                                   g['root_radius'], 50, 0.2)  # internal gear


def _inv(angle):
    return np.tan(angle) - angle


def _gear(teeth, shift, backlash=BACKLASH, pressure_angle_deg=ALPHA_DEG):
    """Gear data for the independent checks (any backlash and pressure angle)."""
    (z, x, b, a, d, c, e) = gear_math.handle_internal_gear_parameters(
        teeth, shift, backlash, ADDENDUM, DEDENDUM, HOB_EDGE, TIP_EDGE
    )
    (alpha, _, flank_base, *_) = gear_math.calculate_gear_parameters(MODULE, z, pressure_angle_deg, x, b, a, d, c, e)
    return dict(z=z, x=x, b=b, alpha=alpha, flank_base=flank_base,
                root_radius=MODULE * (z / 2 + x - d), rb=0.5 * MODULE * z * np.cos(alpha))


def _line_of_action(g, n0, x0, rho):
    """Generating mesh and start of involute from the standard closed forms.

    Generating centre distance of a pinion-type cutter (zero backlash; the gear
    thinning ``b·m`` acts like a profile shift of ``-b / (2 sin α)``):
    ``inv αw0 = inv α + 2 tan α (x + x0) / (z + n0)``,
    ``a0 = m (z + n0) cos α / (2 cos αw0)``.
    The gear's start of involute is conjugate to the cutter's form point (end of
    the cutter involute at its tip round) along the line of action
    (Van Gerpen & Reece 1989, eq. 2; ISO 21771-1:2024, clause 11):
    ``ρFf = a0 sin αw0 − sqrt(rFa0² − rb0²)``, ``rFf = sqrt(rb² + ρFf²)``.
    A negative ``ρFf`` means the form point passes the interference point: undercut.
    """
    from scipy.optimize import brentq

    alpha, z = g['alpha'], g['z']
    x_eff = g['x'] - g['b'] / (2 * np.sin(alpha))
    inv_w = _inv(alpha) + 2 * np.tan(alpha) * (x_eff + x0) / (z + n0)
    alpha_w = brentq(lambda a: _inv(a) - inv_w, 1e-6, 1.5, xtol=1e-15)
    a0 = MODULE * (z + n0) * np.cos(alpha) / (2 * np.cos(alpha_w))
    rb0 = 0.5 * MODULE * n0 * np.cos(alpha)
    ra0 = a0 - g['root_radius']
    # Tip round tangent to the outside circle (centre at ra0 - rho) and to the
    # involute: the involute normal through the centre touches the base circle.
    roll_length = rho + np.sqrt((ra0 - rho) ** 2 - rb0 ** 2)
    rho_ff = a0 * np.sin(alpha_w) - roll_length
    return alpha_w, a0, rho_ff, np.hypot(g['rb'], rho_ff)


class _SweptCutter:
    """Brute-force pinion cutter, built from its own definition (no shared code).

    One cutter tooth: involute flanks, a tip round of radius ``rho`` tangent to the
    flank and to the outside circle, and the outside circle.  The tip-round centre
    is found numerically.  ``removed`` tells whether gear-frame points are inside
    the cutter (this tooth or a neighbour) for any of the given gear rotations.
    """

    def __init__(self, g, n0, x0, rho, center_distance):
        from scipy.optimize import brentq

        self.z, self.n0, self.rho, self.C = g['z'], n0, rho, center_distance
        alpha = g['alpha']
        self.rb0 = 0.5 * MODULE * n0 * np.cos(alpha)
        self.ra0 = center_distance - g['root_radius']
        self.half_base = (np.pi / 2 + 2 * x0 * np.tan(alpha)) / n0 + _inv(alpha)
        rs = self.ra0 - rho
        centre = lambda u: self._flank(u) + rho * self._inward_normal(u)
        us = np.linspace(1e-6, 3.0, 3001)
        values = [np.linalg.norm(centre(u)) - rs for u in us]
        i = int(np.where(np.diff(np.sign(values)))[0][0])
        u = brentq(lambda u: np.linalg.norm(centre(u)) - rs, us[i], us[i + 1], xtol=1e-15)
        self.r_form = np.linalg.norm(self._flank(u))
        self.S = centre(u)
        self.centre_angle = np.pi - np.arctan2(self.S[1], self.S[0])

    def _flank(self, u):
        """Flank point (+y side of the tooth axis, which points to -x) at roll ``u``."""
        angle = np.pi - (self.half_base - (u - np.arctan(u)))
        return self.rb0 * np.sqrt(1 + u * u) * np.array([np.cos(angle), np.sin(angle)])

    def _inward_normal(self, u, h=1e-7):
        t = self._flank(u + h) - self._flank(u - h)
        n = np.array([t[1], -t[0]]) / np.linalg.norm(t)
        return n if n[1] < 0 else -n

    def _inside(self, q):
        r = np.hypot(q[..., 0], q[..., 1])
        off_axis = np.abs(np.angle(-(q[..., 0] + 1j * q[..., 1])))
        mirrored = np.stack([-r * np.cos(off_axis), r * np.sin(off_axis)], -1)
        psi = self.half_base - _inv(np.arccos(np.clip(self.rb0 / np.maximum(r, 1e-12), -1.0, 1.0)))
        in_round = np.hypot(mirrored[..., 0] - self.S[0], mirrored[..., 1] - self.S[1]) <= self.rho
        in_flank = (r <= self.r_form) & (off_axis <= np.where(r >= self.rb0, psi, self.half_base))
        return (r <= self.ra0) & ((off_axis <= self.centre_angle) | in_round | in_flank)

    def removed(self, points, thetas):
        points = np.asarray(points, float)
        out = np.zeros(len(points), bool)
        for chunk in np.array_split(thetas, max(1, len(thetas) // 2000)):
            c, s = np.cos(chunk)[:, None], np.sin(chunk)[:, None]
            fx = c * points[None, :, 0] - s * points[None, :, 1] - self.C
            fy = s * points[None, :, 0] + c * points[None, :, 1]
            for k in (-1, 0, 1):
                turn = (self.z / self.n0) * chunk[:, None] - 2 * np.pi * k / self.n0
                ct, st = np.cos(turn), np.sin(turn)
                q = np.stack([ct * fx - st * fy, st * fx + ct * fy], -1)
                out |= self._inside(q).any(axis=0)
        return out


class TestShaperFilletAgainstTheory(unittest.TestCase):
    """Independent checks: closed-form theory and a brute-force swept cutter."""

    CASES = [  # (teeth, shift, backlash, alpha, n0, x0, rho / m)
        (18, 0.2, 0.05, 20.0, 50, 0.0, 0.2),
        (25, 0.0, 0.05, 20.0, 20, 0.0, 0.3),
        (36, -0.3, 0.0, 20.0, 12, 0.2, 0.1),
        (60, 0.6, 0.05, 25.0, 200, 0.0, 0.2),
        (14, 0.6, 0.0, 25.0, 30, 0.1, 0.2),
        # A sharp cutter corner (rho = 0): the fillet is the path of the corner.
        (18, 0.2, 0.05, 20.0, 20, 0.0, 0.0),
        (43, 0.0, 0.05, 20.0, 20, 0.0, 0.0),
    ]

    def _fillet(self, g, n0, x0, rho, samples=60):
        return generate_shaper_fillet(MODULE, g['z'], g['alpha'], g['flank_base'], g['root_radius'],
                                      n0, rho, 0.0, x0, samples=samples)

    def test_generating_mesh_and_start_of_involute_match_closed_forms(self):
        for z, x, b, alpha, n0, x0, rho in self.CASES:
            with self.subTest(z=z, x=x, n0=n0, x0=x0):
                g = _gear(z, x, b, alpha)
                alpha_w, a0, rho_ff, r_ff = _line_of_action(g, n0, x0, rho * MODULE)
                result = self._fillet(g, n0, x0, rho * MODULE)
                self.assertAlmostEqual(result.operating_pressure_angle, alpha_w, places=11)
                self.assertAlmostEqual(result.center_distance, a0, places=9)
                self.assertGreater(rho_ff, 0)
                self.assertTrue(result.tangent_to_involute)
                self.assertAlmostEqual(result.soi_radius, r_ff, places=9)

    def test_undercut_flag_matches_interference_point_criterion(self):
        checked = 0
        for z in (10, 12, 14, 18, 25):
            for x in (-0.3, 0.0, 0.2):
                for n0 in (12, 20, 50, 200):
                    for rho in (0.0, 0.1, 0.3):
                        g = _gear(z, x, 0.0)
                        _, _, rho_ff, r_ff = _line_of_action(g, n0, 0.0, rho * MODULE)
                        if r_ff - g['rb'] < 1e-4 * MODULE:
                            continue  # too close to the onset of undercut to call
                        try:
                            result = self._fillet(g, n0, 0.0, rho * MODULE, samples=5)
                        except ValueError:
                            continue
                        checked += 1
                        with self.subTest(z=z, x=x, n0=n0, rho=rho):
                            self.assertEqual(result.tangent_to_involute, rho_ff > 0, rho_ff)
                            self.assertAlmostEqual(_gap_to_involute(g, result.points[-1]), 0.0, places=9)
        self.assertGreater(checked, 130)

    def test_fillet_is_the_boundary_of_the_swept_cutter(self):
        """The fillet separates material the cutter removes from material it leaves."""
        eps = 2e-5 * MODULE
        for z, x, b, alpha, n0, x0, rho in self.CASES[:3] + self.CASES[5:] + [
                (12, 0.0, 0.0, 20.0, 12, 0.0, 0.2), (10, 0.0, 0.0, 20.0, 20, 0.0, 0.0)]:
            with self.subTest(z=z, x=x, n0=n0):
                g = _gear(z, x, b, alpha)
                result = self._fillet(g, n0, x0, rho * MODULE, samples=40)
                cutter = _SweptCutter(g, n0, x0, rho * MODULE, result.center_distance)
                thetas = np.linspace(-4 * np.pi / z, 4 * np.pi / z, 30001)
                # A sharp corner passes a point near the fillet in a much shorter turn.
                near, cutting = (eps, thetas) if rho > 0 else (
                    3 * eps, np.linspace(-2 * np.pi / z, 2 * np.pi / z, 120001))
                points = result.points[1:-1]
                tangent = np.gradient(result.points, axis=0)[1:-1]
                tangent /= np.linalg.norm(tangent, axis=1)[:, None]
                into_tooth = np.stack([-tangent[:, 1], tangent[:, 0]], 1)
                self.assertTrue(cutter.removed(points - near * into_tooth, cutting).all())
                self.assertFalse(cutter.removed(points + eps * into_tooth, thetas).any())
                # The involute above the start of involute is left intact ...
                r = np.linspace(result.soi_radius + 1e-3, result.soi_radius + 0.3, 30)
                angle = g['flank_base'] + _inv(np.arccos(g['rb'] / r)) + eps / r
                flank = np.stack([r * np.cos(angle), r * np.sin(angle)], 1)
                self.assertFalse(cutter.removed(flank, thetas).any())
                if not result.tangent_to_involute:
                    # ... and below it, down to the base circle, it is cut away (undercut).
                    r = np.linspace(g['rb'] + 1e-4, result.soi_radius - 1e-4, 5)
                    angle = g['flank_base'] + _inv(np.arccos(g['rb'] / r)) + eps / r
                    flank = np.stack([r * np.cos(angle), r * np.sin(angle)], 1)
                    self.assertTrue(cutter.removed(flank[:1], thetas).all())

    def test_narrow_undercut_just_above_the_base_circle(self):
        """z = 12 with a 12-tooth cutter: the cutter's form point passes the
        interference point, so the fillet cuts the involute just above the base
        circle.  The cut is narrow (a few micrometres) and was reported as no
        undercut before, with the start of involute at the line-of-action radius."""
        g = _gear(12, 0.0, 0.0)
        _, _, rho_ff, r_ff = _line_of_action(g, 12, 0.0, 0.2)
        self.assertLess(rho_ff, 0)
        result = self._fillet(g, 12, 0.0, 0.2)
        self.assertFalse(result.tangent_to_involute)
        self.assertGreater(result.soi_radius, g['rb'])
        self.assertLess(result.soi_radius, r_ff - 5e-3)
        self.assertAlmostEqual(_gap_to_involute(g, result.points[-1]), 0.0, places=9)


def _half_pitch(profile):
    """Spline points of one drawn pitch, in the order of travel."""
    return np.vstack([np.array(s.curve.vertices) for s in profile.segments if isinstance(s.curve, Spline)])


class TestShaperFilletIntegration(unittest.TestCase):

    def _params(self, method, teeth=18, shift=0.2, cutter=None):
        return GearPairParameters(
            module=MODULE, pressure_angle_deg=ALPHA_DEG, backlash_factor=BACKLASH,
            addendum_factor=ADDENDUM, dedendum_factor=DEDENDUM, hob_edge_radius=HOB_EDGE,
            tooth_edge_radius=TIP_EDGE, driver=GearSpec(teeth, shift), driven=GearSpec(36, 0.0),
            segmentation=SegmentationSettings(15, 15, 15), root_fillet_method=method,
            shaper_cutter=cutter,
        )

    def _assert_continuous(self, profile):
        """Consecutive profile elements must share an end point."""

        def ends(el):
            if isinstance(el, Spline):
                return [np.array(el.vertices[0]), np.array(el.vertices[-1])]
            assert isinstance(el, Arc)
            return [np.array(el.center) + el.radius * np.array([np.cos(a), np.sin(a)])
                    for a in (el.start_angle, el.end_angle)]

        for first, second in pairwise(profile.elements):
            gap = min(np.hypot(*(p - q)) for p in ends(first) for q in ends(second))
            self.assertLess(gap, 1e-9, f"gap between {type(first).__name__} and {type(second).__name__}")

    def test_profile_is_continuous_for_both_methods(self):
        for method, teeth, shift in [
            ('rack_trochoid', 18, 0.2), ('shaper_trochoid', 18, 0.2),
            ('rack_trochoid', 10, 0.0), ('shaper_trochoid', 10, 0.0),
        ]:
            with self.subTest(method=method, teeth=teeth):
                profile, *_ = geometry_generator.generate_tooth_profile(
                    self._params(method, teeth, shift, ShaperCutterParameters(teeth=40)), 'driver'
                )
                self._assert_continuous(profile)

    def test_shaper_profile_differs_from_rack_for_small_cutter(self):
        rack, *_ = geometry_generator.generate_tooth_profile(self._params('rack_trochoid'), 'driver')
        shaper, *_ = geometry_generator.generate_tooth_profile(
            self._params('shaper_trochoid', cutter=ShaperCutterParameters(teeth=20)), 'driver'
        )
        rack_fillet = np.array(rack.elements[5].vertices[:15])
        shaper_fillet = np.array(shaper.elements[5].vertices[:15])
        self.assertGreater(np.abs(rack_fillet - shaper_fillet).max(), 1e-3)

    def test_default_cutter_used_when_parameters_missing(self):
        profile, *_, status = geometry_generator.generate_tooth_profile(
            self._params('shaper_trochoid', cutter=None), 'driver'
        )
        self.assertEqual(status, "OK")
        self._assert_continuous(profile)

    def test_sharp_cutter_tip_draws_a_plain_outline(self):
        """Cutter tip radius 0: the root was drawn crossed, or the pair stopped with "A curve
        of the outline has fewer than two distinct points" (z = 43 with a helix angle)."""
        for helix in (0.0, 20.0):
            for z1, z2 in ((18, 43), (9, 43), (18, -60)):
                with self.subTest(helix=helix, z1=z1, z2=z2):
                    params = self._params('shaper_trochoid', z1, 0.2,
                                          ShaperCutterParameters(teeth=20, tip_radius_factor=0.0))
                    params = replace(params, driven=GearSpec(z2, 0.0), helix_angle_deg=helix)
                    small = replace(params, shaper_cutter=ShaperCutterParameters(
                        teeth=20, tip_radius_factor=1e-4))
                    sharp, near = gear_core.generate_gear_pair(params), gear_core.generate_gear_pair(small)
                    for a, b in ((sharp.gear1, near.gear1), (sharp.gear2, near.gear2)):
                        self.assertEqual(a.undercut_status, b.undercut_status)
                        self._assert_continuous(a.profile)
                        p, q = _half_pitch(a.profile), _half_pitch(b.profile)
                        self.assertLess(np.abs(p - q).max(), 2e-4 * MODULE)
                        # The outline runs round the gear without turning back.
                        self.assertGreater(np.diff(np.unwrap(np.arctan2(p[:, 1], p[:, 0]))).min(),
                                           -2e-2 if a.undercut_status != "OK" else -1e-9)

    def test_undercut_status_reported(self):
        *_, status = geometry_generator.generate_tooth_profile(
            self._params('shaper_trochoid', 10, 0.0, ShaperCutterParameters(teeth=40)), 'driver'
        )
        self.assertEqual(status, "Corrected")

    def test_internal_gear_falls_back_to_rack_with_note(self):
        profile, *_ = geometry_generator.generate_tooth_profile(
            self._params('shaper_trochoid', -40, 0.0), 'driver'
        )
        self.assertTrue(any('Internal gear' in n for n in profile.notes))
        self._assert_continuous(profile)

    def test_fillet_method_per_gear(self):
        params = self._params('rack_trochoid', cutter=ShaperCutterParameters(teeth=20))
        params.driven_fillet_method = 'shaper_trochoid'
        self.assertEqual(params.fillet_method_for('driver'), 'rack_trochoid')
        self.assertEqual(params.fillet_method_for('driven'), 'shaper_trochoid')
        rack_only = self._params('rack_trochoid')
        gear2_rack, *_ = geometry_generator.generate_tooth_profile(rack_only, 'driven')
        gear2_shaper, *_ = geometry_generator.generate_tooth_profile(params, 'driven')
        a = np.array(gear2_rack.elements[5].vertices[:10])
        b = np.array(gear2_shaper.elements[5].vertices[:10])
        self.assertGreater(np.abs(a - b).max(), 1e-3)

    def test_invalid_cutter_parameters(self):
        with self.assertRaises(ValueError):
            ShaperCutterParameters(teeth=3)
        with self.assertRaises(ValueError):
            ShaperCutterParameters(teeth=40, protuberance_factor=-0.1)


if __name__ == '__main__':
    unittest.main()
