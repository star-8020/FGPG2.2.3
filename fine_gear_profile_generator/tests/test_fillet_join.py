"""Generated root fillets against a modified flank (core.fillet_join, issue #146).

The joint is measured on the points of both curves, not on the end tangents that FGPG gives
them.  That one smooth tool cuts the drawn teeth is checked in ``test_tool_shapes``.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from itertools import pairwise, product

import numpy as np
import pytest

from fine_gear_profile_generator import cad
from fine_gear_profile_generator.core import fillet_join, gear_core, model3d
from fine_gear_profile_generator.core.models import (FlankLineModification, GearSpec, SegmentationSettings,
                                                     ShaperCutterParameters)
from fine_gear_profile_generator.tests.test_modifications_everywhere import flank_error, gear, pair

DENSE = SegmentationSettings(200, 10, 200)
SHAPER = {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(teeth=22)}
HELICAL = {"helix_angle_deg": 20.0}


def drawn(teeth=20, shift=0.1, **values):
    """The profile of gear 1 (of the ring for negative ``teeth``, whose values are given as gear 1's)."""

    gear_type = "driven" if teeth < 0 else "driver"
    if teeth < 0:
        values = {("driven_" if k.startswith(("profile", "root_relief", "tip_relief")) else "") + k: v
                  for k, v in values.items()}
    params = pair(z2=teeth if teeth < 0 else 40, segmentation=DENSE, **values)
    if teeth > 0:
        params = replace(params, driver=GearSpec(teeth, shift))
    return gear(gear_core.generate_gear_pair(params), gear_type).profile, params, gear_type


def end_direction(points, end):
    """Direction (as travelled) at an end of a curve, from its three outermost points."""

    q = points[::-1][:3] if end else points[:3]
    near, far = (np.hypot(*(q[k] - q[0])) for k in (1, 2))
    d = (q[1] - q[0]) / near * far - (q[2] - q[0]) / far * near
    return (-d if end else d) / np.hypot(*d)


def corners(profile):
    """Angles (deg) between the pieces of the root fillet and to the flank, from the points alone."""

    right = [s for s in profile.segments if s.side != "left"]
    return [float(np.rad2deg(np.arccos(np.clip(
        end_direction(a.points(), True) @ end_direction(b.points(), False), -1, 1))))
        for a, b in pairwise(right)
        if "root_fillet" in (a.role, b.role) and {a.role, b.role} <= {"root_fillet", "flank"}]


class TangentJoints(unittest.TestCase):

    def check(self, profile, params, gear_type, limit=0.1):
        self.assertLess(max(corners(profile)), limit)
        self.assertLess(flank_error(params, gear_type, profile), 1e-9)
        for a, b in pairwise(profile.segments):
            self.assertLess(np.hypot(*np.subtract(a.end, b.start)), 1e-9)

    def test_external_and_internal(self):
        amounts = ({"profile_crowning": 0.02}, {"profile_slope": -0.02}, {"profile_slope": 0.02},
                   {"profile_slope": 0.002}, {"profile_crowning": 0.005, "profile_slope": 0.01})
        for teeth, root, helix in product((20, 24, 40, 90, -60), ({}, SHAPER), ({}, HELICAL)):
            if teeth < 0 and not root:
                continue  # a ring's rack root is an arc
            for amount in amounts:
                with self.subTest(teeth=teeth, shaper=bool(root), helical=bool(helix), **amount):
                    self.check(*drawn(teeth, **root, **helix, **amount))

    def test_root_relief(self):
        for teeth, start in ((20, 38.5), (40, 78.5), (-60, 123.0)):
            for root in ({}, SHAPER) if teeth > 0 else (SHAPER,):
                with self.subTest(teeth=teeth, shaper=bool(root)):
                    self.check(*drawn(teeth, **root, root_relief=0.02, root_relief_diameter=start))

    def test_the_root_circle_stays_and_the_form_diameter_moves(self):
        plain = drawn()[0]
        for amount, rises in (({"profile_crowning": 0.02}, True), ({"profile_slope": -0.02}, True)):
            profile = drawn(**amount)[0]
            self.assertEqual(profile.involute_radii[0] > plain.involute_radii[0], rises)
            lands = [next(s for s in p.segments if s.role == "bottom_land").curve.radius for p in (plain, profile)]
            self.assertAlmostEqual(*lands, places=12)
            self.assertTrue(any(f"d_Ff = {2 * profile.involute_radii[0]:.4f} mm ({2 * plain.involute_radii[0]:.4f} mm "
                                "without" in n for n in profile.notes))

    def test_small_amounts_tend_to_the_plain_fillet(self):
        plain = drawn()[0]
        for key in ("profile_crowning", "profile_slope"):
            for sign in (1, -1) if key == "profile_slope" else (1,):
                moved = [abs(drawn(**{key: sign * a})[0].involute_radii[0] - plain.involute_radii[0])
                         for a in (1e-3, 1e-5, 1e-7)]
                self.assertLess(moved[1], moved[0])
                self.assertLess(moved[2], 1e-3)

    def test_without_a_slope_at_the_root_nothing_changes(self):
        plain, relieved = drawn()[0], drawn(tip_relief=0.02, tip_relief_diameter=43.0)[0]
        self.assertIsNone(relieved.fillet_joint)
        roots = [next(s for s in p.segments if s.role == "root_fillet" and s.side == "right").points()
                 for p in (plain, relieved)]
        np.testing.assert_array_equal(*roots)


class NextToTheBaseCircle(unittest.TestCase):

    def test_a_straight_piece_of_the_tool(self):
        """The piece is the involute of a tool flank that is straight: its normals touch one circle."""

        profile, _, _ = drawn(20, 0.0, profile_slope=0.02)
        joint = profile.fillet_joint
        points, normals = joint.tool_flank(50)
        lever = points[:, 0] * normals[:, 1] - points[:, 1] * normals[:, 0]
        np.testing.assert_allclose(lever, joint.bridge.base, rtol=1e-12)
        # It starts on the turned fillet and ends on the flank, tangent to both.
        for (point, normal), at in ((joint.contact(joint.last), 0), ((joint.relief.point(joint.rho)[None],
                                                                     joint.relief.normal(joint.rho)[None]), -1)):
            np.testing.assert_allclose(points[at], point[0], atol=1e-10)
            np.testing.assert_allclose(normals[at], normal[0], atol=1e-7)
        self.assertTrue(any("a straight tool flank cuts" in n for n in profile.notes))

    def test_it_stays_close_to_the_amount_run_on(self):
        for teeth in (20, 22, 24):
            joint = drawn(teeth, 0.0, profile_slope=0.02)[0].fillet_joint
            if joint.bridge is None:
                continue
            points = joint.tool_flank(100, drawn=True)[0]
            rb = joint.relief.base_radius
            radius = np.hypot(*points.T)
            outside = radius > rb
            radius, polar = joint.relief.polar(np.sqrt(radius[outside] ** 2 - rb ** 2))
            away = np.abs(np.arctan2(points[outside, 1], points[outside, 0]) - polar) * rb
            self.assertLess(away.max(), 5e-4)


class Corners(unittest.TestCase):

    def test_undercut_teeth_keep_no_more_than_their_own(self):
        plain = max(corners(drawn(17, 0.0)[0]))
        self.assertGreater(plain, 4.0)
        for amount in (0.002, 0.005, 0.01, 0.02):
            with self.subTest(slope=amount):
                profile = drawn(17, 0.0, profile_slope=amount)[0]
                corner = max(corners(profile))
                self.assertLess(corner, plain)
                self.assertAlmostEqual(corner, np.rad2deg(profile.fillet_joint.corner), delta=0.1)
        # The end of a crowned flank leans as the fillet does.
        self.assertLess(max(corners(drawn(17, 0.0, profile_crowning=0.02)[0])), 0.1)

    def test_a_protuberance_keeps_its_own_and_notes_it(self):
        values = {"hob_protuberance": 0.06, "hob_allowance": 0.02, "profile_crowning": 0.02}
        profile = drawn(**values)[0]
        self.assertIsNone(profile.fillet_joint)
        self.assertEqual(sum("at a corner of" in n for n in profile.notes), 1)

    def test_a_steep_root_relief_is_cut_off(self):
        profile = drawn(40, 0.1, root_relief=0.02, root_relief_diameter=77.2)[0]
        self.assertLess(max(corners(profile)), 0.1)
        reached, given = profile.fillet_joint.short_of
        self.assertAlmostEqual(given, 0.02)
        self.assertLess(reached, 0.019)
        self.assertTrue(any(f"{reached:.4f} mm of its 0.0200 mm are reached" in n for n in profile.notes))


class FullRoundRoots(unittest.TestCase):

    def test_the_two_fillets_meet_on_the_centre_line(self):
        for amount in ({"profile_slope": 0.02}, {"profile_slope": 0.06}, {"profile_slope": -0.02},
                       {"profile_crowning": 0.01}):
            for root in ({"hob_edge_radius": 0.6}, {**SHAPER, "shaper_cutter": ShaperCutterParameters(
                    teeth=22, tip_radius_factor=0.348)}):
                with self.subTest(**amount, shaper="shaper_cutter" in root):
                    profile = drawn(20, 0.0, **root, **amount)[0]
                    self.assertLess(max(corners(profile)), 0.1)
                    points = np.vstack([s.points() for s in profile.segments if s.side == "right"])
                    self.assertGreater(points[:, 1].min(), -1e-9)


class Sections(unittest.TestCase):
    """The fillet in the sections of the 3D model."""

    LEAD = FlankLineModification(crowning=0.02, profile_twist=0.01)

    def values(self, **more):
        return {"face_width": 20.0, **HELICAL, "profile_crowning": 0.02,
                "flank_lines": {"gear1": {"left": self.LEAD, "right": self.LEAD}}, **more}

    def test_lead_modifications_and_twist_keep_it_tangent(self):
        for root in ({}, SHAPER):
            params = pair(**self.values(**root), segmentation=SegmentationSettings(200, 20, 200))
            result = gear_core.generate_gear_pair(params)
            for depth in (0.0, 5.0, 10.0, 20.0):
                with self.subTest(depth=depth, shaper=bool(root)):
                    pitch = model3d.modified_pitch(result.section or params, "driver", result.gear1.profile, depth)
                    profile = replace(result.gear1.profile, segments=pitch)
                    self.assertLess(max(corners(profile)), 0.25)

    @pytest.mark.step
    @unittest.skipUnless(cad.available(), cad.INSTALL_HINT)
    def test_solids(self):
        from fine_gear_profile_generator.cad import solid, validation

        for values in (self.values(), {"face_width": 10.0, "profile_slope": 0.02},
                       {"face_width": 10.0, "profile_slope": 0.01, "driver": GearSpec(17, 0.0)}):
            with self.subTest(**{k: str(v) for k, v in values.items() if "flank" not in k}):
                params = pair(**values)
                result = gear_core.generate_gear_pair(params)
                body = solid.gear_solid(params, "driver", result)
                report, _, _ = validation.step_round_trip(body)
                self.assertTrue(report.valid)


def test_no_slope_means_no_joint():
    assert not fillet_join.sloped(None)
