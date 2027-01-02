"""Profile modifications and tip chamfers on every tooth form (docs/modifications.md).

The wanted flank is written here from the definitions (involute of z, x, b; amount normal to
the involute over the length of roll), not taken from FGPG; the mesh is checked with the drawn
outlines only, the mate pressed against the flank.
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from itertools import pairwise

import numpy as np
from matplotlib.path import Path
from scipy.optimize import brentq

from fine_gear_profile_generator.core import gear_core, inspection, mating_fit, tooth_setup
from fine_gear_profile_generator.core.models import (
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    ShaperCutterParameters,
)
from fine_gear_profile_generator.utils import option_checks

CUTTER = ShaperCutterParameters(teeth=15)
ROOTS = {
    "rack": {},
    "protuberance hob": {"hob_protuberance": 0.06, "hob_allowance": 0.02},
    "shaper": {"root_fillet_method": "shaper_trochoid", "shaper_cutter": CUTTER},
    "mating": {"root_fillet_method": "mating_optimized"},
}


def pair(z1=20, z2=40, **extra):
    values = dict(module=2.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
                  dedendum_factor=1.25, hob_edge_radius=0.25, tooth_edge_radius=0.05,
                  driver=GearSpec(z1, 0.1 if z2 > 0 else 0.0), driven=GearSpec(z2, 0.0),
                  segmentation=SegmentationSettings(40, 20, 30))
    return GearPairParameters(**{**values, **extra})


def gear(result, gear_type):
    return result.gear2 if gear_type == "driven" else result.gear1


def modified(params, gear_type, tip=0.02, root=0.01, slope=0.005, crowning=0.005):
    """``params`` with every profile modification on one gear (relief starts at 70 % and 30 % of its flank)."""

    inner, outer = gear(gear_core.generate_gear_pair(params), gear_type).profile.involute_radii
    ring = gear_type == "driven" and params.driven.teeth < 0
    form, top = (outer, inner) if ring else (inner, outer)
    name = "driven_" if gear_type == "driven" else ""
    return replace(params, **{
        name + "tip_relief": tip, name + "tip_relief_diameter": 2 * (form + 0.7 * (top - form)),
        name + "root_relief": root, name + "root_relief_diameter": 2 * (form + 0.3 * (top - form)),
        name + "profile_slope": slope, name + "profile_crowning": crowning})


def flank_error(params, gear_type, profile):
    """Largest distance (mm) of the drawn flank points from the wanted modified involute."""

    spec = params.driven if gear_type == "driven" else params.driver
    alpha, beta = np.deg2rad(params.pressure_angle_deg), np.deg2rad(params.helix_angle_deg)
    alpha_t = np.arctan(np.tan(alpha) / np.cos(beta))
    r = params.module * abs(spec.teeth) / (2 * np.cos(beta))
    rb = r * np.cos(alpha_t)
    thickness = params.module * (np.pi / 2 + 2 * spec.profile_shift * np.tan(alpha)
                                 - params.backlash_factor / np.cos(alpha)) / np.cos(beta)
    involute = np.tan(alpha_t) - alpha_t
    ring = spec.teeth < 0
    # Polar angle of the flank on the base circle: a space on +x, for a ring its tooth.
    start = thickness / (2 * r) - involute if ring else np.pi / spec.teeth - thickness / (2 * r) - involute
    points = np.vstack([s.points() for s in profile.segments if s.role == "flank" and s.side != "left"])

    def roll(radius):
        return np.sqrt(np.maximum(np.asarray(radius) ** 2 - rb ** 2, 0.0))

    rho = roll(np.hypot(*points.T))
    lo, hi = (float(roll(v)) for v in sorted(profile.involute_radii))
    form, top = (hi, lo) if ring else (lo, hi)
    name = "driven_" if gear_type == "driven" else ""
    value = {key: float(getattr(params, name + key)) for key in (
        "tip_relief", "tip_relief_diameter", "root_relief", "root_relief_diameter", "profile_slope",
        "profile_crowning")}
    tip_start, root_start = (float(roll(value[k] / 2)) for k in ("tip_relief_diameter", "root_relief_diameter"))
    amount = np.zeros_like(rho)
    if value["tip_relief"]:
        amount += value["tip_relief"] * np.clip((rho - tip_start) / (top - tip_start), 0, None)
    if value["root_relief"]:
        amount += value["root_relief"] * np.clip((rho - root_start) / (form - root_start), 0, None)
    along = (rho - form) / (top - form)
    amount += value["profile_slope"] * along if value["profile_slope"] > 0 else -value["profile_slope"] * (1 - along)
    amount += value["profile_crowning"] * (2 * along - 1) ** 2
    wanted = start + rho / rb - np.arctan(rho / rb) + (-1 if ring else 1) * amount / rb
    return float(np.max(np.abs(np.arctan2(points[:, 1], points[:, 0]) - wanted)) * rb)


def kink(first, second):
    return float(np.rad2deg(np.arccos(np.clip(np.dot(first.end_tangent, second.start_tangent), -1, 1))))


def rotated(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return points @ np.array([[c, s], [-s, c]])


def _pin_gap(x, flank, diameter):
    """Room between the flank points and a pin with its centre at (x, 0)."""
    return float(np.hypot(flank[:, 0] - x, flank[:, 1]).min() - diameter / 2)


class FlankTests(unittest.TestCase):

    def check(self, params, gear_type):
        profile = gear(gear_core.generate_gear_pair(params), gear_type).profile
        self.assertLess(flank_error(params, gear_type, profile), 1e-9)
        for first, second in pairwise(profile.segments):
            self.assertLess(np.hypot(*(np.subtract(first.end, second.start))), 1e-9)
        return profile

    def test_every_root_external_and_internal(self):
        for teeth, gear_type in ((40, "driver"), (-50, "driven")):
            for root, values in ROOTS.items():
                if gear_type == "driven" and root == "protuberance hob":
                    continue  # not for a ring
                for extra in ({}, {"helix_angle_deg": 20.0}):
                    with self.subTest(gear=gear_type, root=root, **extra):
                        profile = self.check(modified(pair(z2=teeth, **values, **extra), gear_type), gear_type)
                        if root == "mating":
                            joints = [kink(a, b) for a, b in pairwise(profile.segments)
                                      if {a.role, b.role} == {"flank", "root_fillet"}]
                            self.assertTrue(joints)
                            self.assertLess(max(joints), 1e-3)

    def test_with_a_chamfer(self):
        for teeth, gear_type in ((40, "driver"), (-50, "driven")):
            for root in ("rack", "mating"):
                for edge in (0.05, 0.0):
                    with self.subTest(gear=gear_type, root=root, edge=edge):
                        plain = pair(z2=teeth, tip_chamfer_height=0.3, driven_tip_chamfer_height=0.3,
                                     tooth_edge_radius=edge, **ROOTS[root])
                        params = modified(plain, gear_type)
                        profile = self.check(params, gear_type)
                        self.assertIn("tip_chamfer", {s.role for s in profile.segments})
                        # The tip form diameter and the height stay, the tip gets narrower.
                        radius = profile.involute_radii[0 if teeth < 0 else 1]
                        tip = 2.0 * (50 / 2 - 1) if teeth < 0 else 2.0 * (20 / 2 + 1 + 0.1)
                        self.assertAlmostEqual(abs(radius - tip), 0.3, places=9)

    def test_negative_slope_with_a_chamfer_ends_at_the_tip_form_diameter(self):
        params = pair(tip_chamfer_height=0.3, profile_slope=-0.02)
        profile = self.check(params, "driver")
        self.assertAlmostEqual(2 * max(profile.involute_radii), 2 * 2.0 * 11.1 - 0.6, places=9)

    def test_a_fillet_that_meets_the_flank_at_a_corner_is_noted(self):
        # A protuberance cuts into the flank, modified or not (the others: test_fillet_join).
        result = gear_core.generate_gear_pair(pair(profile_crowning=0.02, hob_protuberance=0.06, hob_allowance=0.02))
        profile = result.gear1.profile
        corner = max(kink(a, b) for a, b in pairwise(profile.segments) if {a.role, b.role} == {"flank", "root_fillet"})
        notes = [n for n in profile.notes if "at a corner of" in n]
        self.assertEqual(len(notes), 1)
        self.assertIn(f"at a corner of {corner:.2f} deg", notes[0])
        self.assertFalse(any("at a corner of" in n for n in result.gear2.profile.notes))


class MeshTests(unittest.TestCase):
    """The mating-optimised fillet against the mate as drawn."""

    SIDES = {"driver": 0, "driven": 1}

    @staticmethod
    def outline(geometry, teeth, far):
        one = np.vstack([s.points(60) if s.role != "flank" else s.points() for s in geometry.profile.segments])
        points = np.vstack([rotated(one, k * geometry.pitch_angle) for k in range(-teeth, teeth + 1)])
        angles = np.linspace(np.arctan2(*points[-1][::-1]), np.arctan2(*points[0][::-1]), 40)
        radius = np.hypot(*points.T).max() + 3 if far else np.hypot(*points.T).min() * 0.8
        return np.vstack([points, radius * np.column_stack([np.cos(angles), np.sin(angles)])])

    def deepest(self, params, gear_type, allowance):
        """Least distance (mm, negative inside) between the root arc of ``gear_type`` and the mate,
        pressed on the flank at positions over more than one pitch, at a_w -/+ ``allowance``."""

        result = gear_core.generate_gear_pair(params)
        work, mate = result.gear1, result.gear2
        external = params.driven.teeth > 0
        if gear_type == "driven":
            work, mate = mate, work
        own, other = work.profile.internal, mate.profile.internal
        a = abs(result.analysis.center_distance) + (-allowance if external else allowance)
        body, tooth = self.outline(work, 2, own), self.outline(mate, 3, other)
        arc = np.vstack([s.points(400) for s in work.profile.segments if s.role == "root_fillet"])
        pitch = 2 * np.pi / abs(mate.teeth)
        if own:  # its space half a pitch on, the flank as on an external gear
            body, arc = (rotated(p, -work.pitch_angle / 2) * [1, -1] for p in (body, arc))
        tooth = tooth if other else rotated(tooth, pitch / 2)
        if external:
            tooth = rotated(tooth, np.pi)
        centre = np.array([-a if other else a, 0.0])
        ratio = (-1 if external else 1) * abs(work.teeth) / abs(mate.teeth)
        press = -1 if external else 1
        space = Path(body)
        near = None
        reach = 1.2 * 2 * np.pi / abs(work.teeth) * (1 if external else 2.2)
        positions = np.linspace(-reach, reach, 25)
        out = np.inf

        def placed(angle, phi):
            return rotated(rotated(tooth, angle + ratio * phi) + centre, -phi)

        def touches(angle, phi):
            at = placed(angle, phi)
            close = at[np.hypot(*(at - arc.mean(axis=0)).T) < 4 * params.module]
            return bool(space.contains_points(close).any() or Path(at).contains_points(body[:-40]).any())

        for phi in positions:
            free = 0.0 if near is None else near - press * 2e-4
            if touches(free, phi):
                free = next(t for t in sorted(np.linspace(-0.2, 0.2, 161) * pitch, key=abs) if not touches(t, phi))
            stop = free
            while not touches(stop, phi):
                stop += press * pitch / 200
            near = brentq(lambda t, phi=phi: 1.0 if touches(t, phi) else -1.0, free, stop, xtol=1e-7)
            at = placed(near - press * 1e-7, phi)
            inside = Path(at).contains_points(arc)
            span = at[np.hypot(*(at - arc.mean(axis=0)).T) < 3 * params.module]
            if len(span) < 2:
                continue
            p, q = span[:-1, None], span[1:, None]
            edge = q - p
            length = np.maximum((edge ** 2).sum(-1), 1e-30)
            t = np.clip(((arc[None] - p) * edge).sum(-1) / length, 0, 1)
            gap = np.hypot(*np.moveaxis(arc[None] - p - t[..., None] * edge, -1, 0))
            gap[(edge ** 2).sum(-1)[:, 0] > params.module ** 2] = np.inf
            out = min(out, float(-gap.min() if inside.any() else gap.min()))
        return out

    def test_the_arc_clears_the_modified_mate(self):
        for z2, gear_type in ((40, "driver"), (40, "driven"), (-50, "driven")):
            with self.subTest(z2=z2, gear=gear_type):
                params = pair(z2=z2, segmentation=SegmentationSettings(120, 60, 60), **ROOTS["mating"])
                params = modified(modified(params, "driver"), "driven")
                gap = self.deepest(params, gear_type, params.mating_allowance * params.module)
                self.assertGreater(gap, -2e-3)  # the polygons of the outlines are this coarse
                info = gear(gear_core.generate_gear_pair(params), gear_type).fillet_info
                self.assertGreaterEqual(info.min_clearance, -1e-5)
                if not info.full_root_radius:
                    self.assertLess(gap, 5e-3)  # no room for a larger arc

    def test_without_modifications_as_before(self):
        # The fit to drawn teeth, given unmodified ones, finds the arcs of the former solvers.
        for z2 in (40, -60):
            params = pair(z1=24, z2=z2, **ROOTS["mating"])
            result = gear_core.generate_gear_pair(params)
            fits = tooth_setup._fit_modified_pair(params)
            for gear_type in ("driver", "driven"):
                with self.subTest(z2=z2, gear=gear_type):
                    info = gear(result, gear_type).fillet_info
                    self.assertAlmostEqual(fits[gear_type].radius, info.fillet_radius, delta=1e-4)
                    self.assertAlmostEqual(2 * fits[gear_type].form_radius, info.form_diameter, delta=5e-4)

    def test_unmodified_pairs_do_not_use_the_new_fit(self):
        self.assertFalse(tooth_setup._modified_teeth(pair(**ROOTS["mating"])))
        self.assertTrue(tooth_setup._modified_teeth(pair(tip_chamfer_height=0.2, **ROOTS["mating"])))
        self.assertTrue(tooth_setup._modified_teeth(pair(driven_profile_crowning=0.01, **ROOTS["mating"])))

    def test_corner_where_no_tangent_arc_clears(self):
        params = pair(z1=26, z2=-60, profile_slope=0.02, **ROOTS["mating"])
        result = gear_core.generate_gear_pair(params).gear1
        self.assertLess(flank_error(params, "driver", result.profile), 1e-9)
        self.assertGreaterEqual(result.fillet_info.min_clearance, -1e-5)
        corner = max(kink(a, b) for a, b in pairwise(result.profile.segments)
                     if {a.role, b.role} == {"flank", "root_fillet"})
        self.assertGreater(corner, 1.0)
        self.assertTrue(any(f"{corner:.2f} deg" in n for n in result.notes))

    def test_rounds_are_few(self):
        self.assertLessEqual(mating_fit.MAX_ROUNDS, 12)


class RingTests(unittest.TestCase):

    def test_material_comes_off(self):
        # A ring's tooth gets thinner too: the drawn complement's space is its tooth.
        plain = gear_core.generate_gear_pair(pair(z2=-50)).gear2.profile
        thin = gear_core.generate_gear_pair(modified(pair(z2=-50), "driven")).gear2.profile

        def half(profile):
            points = np.vstack([s.points() for s in profile.segments if s.role == "flank" and s.side != "left"])
            radius = np.hypot(*points.T)
            order = np.argsort(radius)
            return lambda r: np.interp(r, radius[order], np.arctan2(points[:, 1], points[:, 0])[order])

        for radius in (48.5, 50.0, 51.5):
            self.assertLess(half(thin)(radius), half(plain)(radius))

    def test_between_pins(self):
        # Pins sink deeper into a thinner ring: a larger M.  Exact for a spur ring: a pin touches
        # the drawn flank there.
        for beta in (0.0, 20.0):
            plain = pair(z2=-60, helix_angle_deg=beta)
            params = replace(plain, driven_profile_crowning=0.01, driven_profile_slope=-0.02)
            before, after = (inspection.inspect_gear(p, "driven", gear_core.generate_gear_pair(p).gear2)
                             for p in (plain, params))
            self.assertGreater(after.pins.measurement, before.pins.measurement + 0.01)
            self.assertTrue(any("larger than for" in n for n in after.notes))
            if beta:
                continue
            dense = replace(params, segmentation=SegmentationSettings(4001, 20, 20))
            profile = gear_core.generate_gear_pair(dense).gear2.profile
            flank = np.vstack([s.points() for s in profile.segments if s.role == "flank" and s.side != "left"])
            angle = np.pi / 60 - np.arctan2(flank[:, 1], flank[:, 0])
            radius = np.hypot(*flank.T)
            pin = after.pins.pin_diameter
            points = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
            centre = brentq(_pin_gap, 57.0, 62.0, args=(points, pin))
            self.assertAlmostEqual(after.pins.measurement, 2 * centre - pin, places=4)

    def test_chamfer_only_from_its_own_height(self):
        ring = pair(z2=-50, tip_chamfer_height=0.3)
        self.assertEqual(ring.tip_chamfer("driven")[0], 0.0)
        self.assertEqual(ring.tip_chamfer("driven", rack=True)[0], 0.3)
        self.assertEqual(pair(tip_chamfer_height=0.3).tip_chamfer("driven")[0], 0.3)
        with self.assertRaisesRegex(ValueError, "without --tip-chamfer-2|--tip-chamfer-2"):
            option_checks.check_cylindrical(replace(ring, driven_tip_chamfer_angle_deg=35.0),
                                            {"chamfer_angle2": 35.0})
        option_checks.check_cylindrical(replace(ring, driven_tip_chamfer_angle_deg=35.0),
                                        {"chamfer_angle2": 35.0}, rack=True)


if __name__ == "__main__":
    unittest.main()
