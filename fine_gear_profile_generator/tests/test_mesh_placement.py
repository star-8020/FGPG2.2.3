"""Placement of the two gears in the PNG/DXF and full round roots.

Issue #13: an internal gear with an even tooth number was drawn half a pitch out
of phase, so its teeth overlapped the pinion's.  The gears are placed here
exactly as the exporters place them, and the pinion is rolled through one pitch:
the outlines must never cross, and the smallest gap must be the backlash.

Issue #14: a hob tip radius larger than the rack tip can hold made the root arc
run backwards, which the DXF wrote as an almost full circle.
"""

from __future__ import annotations

import tempfile
import unittest

import ezdxf
import numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree

from fine_gear_profile_generator.core import gear_core, gear_math, transformations
from fine_gear_profile_generator.core.models import (
    Arc,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
)
from fine_gear_profile_generator.io import dxf_exporter
from fine_gear_profile_generator.io.image_exporter import _structured_profile_to_polyline


def make_params(z1=18, z2=36, x1=0.0, x2=0.0, alpha=20.0, b=0.05, c=0.2, e=0.1, seg=40):
    return GearPairParameters(
        module=1.0, pressure_angle_deg=alpha, backlash_factor=b, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=c, tooth_edge_radius=e,
        driver=GearSpec(z1, x1), driven=GearSpec(z2, x2),
        segmentation=SegmentationSettings(seg, seg, seg),
    )


def full_outline(gear) -> np.ndarray:
    """All teeth of one gear, about its own centre, as one closed polyline."""
    xs, ys = _structured_profile_to_polyline(gear.profile)
    parts = []
    for i in range(gear.teeth):
        x, y = transformations.rotate(xs, ys, gear.pitch_angle * i)
        parts.append(np.column_stack([x, y]))
    return np.vstack(parts)


def placed(points: np.ndarray, rotation: float, cx: float) -> np.ndarray:
    x, y = transformations.rotate(points[:, 0], points[:, 1], rotation)
    return np.column_stack([x + cx, y])


class TestMeshPlacement(unittest.TestCase):
    def check_pair(self, z1, z2, steps=8):
        params = make_params(z1=z1, z2=z2)
        result = gear_core.generate_gear_pair(params)
        a = result.analysis.center_distance
        g1, g2 = result.gear1, result.gear2
        o1, o2 = full_outline(g1), full_outline(g2)
        rot2 = transformations.mating_gear_rotation(g2.teeth, a)
        internal = a < 0
        backlash = params.backlash_factor * params.module
        smallest = np.inf
        for phi in np.linspace(0.0, g1.pitch_angle, steps, endpoint=False):
            turn2 = phi * g1.teeth / g2.teeth
            p1 = placed(o1, phi, 0.0)
            p2 = placed(o2, rot2 + (turn2 if internal else -turn2), a)
            gap = cKDTree(p2).query(p1)[0]
            smallest = min(smallest, float(gap.min()))
            path1, path2 = Path(p1), Path(p2)
            if internal:
                # The pinion lies inside the outline of the ring's complement.
                outside = ~path2.contains_points(p1)
                self.assertFalse(np.any(outside & (gap > 1e-6)),
                                 f"z = {z1} / {z2}: pinion cuts into the ring at {phi:.4f} rad")
            else:
                inside = path2.contains_points(p1)
                self.assertFalse(np.any(inside & (gap > 1e-6)),
                                 f"z = {z1} / {z2}: gears overlap at {phi:.4f} rad")
                self.assertFalse(np.any(path1.contains_points(p2)
                                        & (cKDTree(p1).query(p2)[0] > 1e-6)))
        # Tight mesh: the flanks are b*m apart (normal) on each side.
        self.assertGreater(smallest, 0.9 * backlash, f"z = {z1} / {z2}")
        self.assertLess(smallest, 1.2 * backlash, f"z = {z1} / {z2}")

    def test_external_pairs(self):
        for z2 in (36, 35):
            with self.subTest(z2=z2):
                self.check_pair(18, z2)

    def test_internal_pairs_even_and_odd(self):
        for z2 in (-36, -35, -60):
            with self.subTest(z2=z2):
                self.check_pair(18, z2)

    def test_rotation_odd_internal_unchanged(self):
        # For an odd ring the old rotation pi + pi/z puts the teeth in the same place.
        for z in (35, 61):
            old = (np.pi + np.pi / z) % (2 * np.pi / z)
            self.assertAlmostEqual(min(old, 2 * np.pi / z - old), 0.0, places=12)
            self.assertEqual(transformations.mating_gear_rotation(z, -10.0), 0.0)
        self.assertAlmostEqual(transformations.mating_gear_rotation(36, 27.0), np.pi + np.pi / 36)


class TestRackTipRadius(unittest.TestCase):
    def test_limit_formula(self):
        # (pi/2 cos 20 - 2.5 sin 20 + b) / (2 (1 - sin 20))
        self.assertAlmostEqual(gear_math.max_rack_tip_radius(20.0, 0.05, 1.25), 0.509906, places=6)
        self.assertAlmostEqual(gear_math.max_rack_tip_radius(20.0, 0.0, 1.25), 0.471911, places=6)
        # Just below the limit the root arc is short but positive; just above, c is reduced.
        # The cutting rack is the standard one (the backlash comes from tool
        # infeed, ISO 21771-1 9.6), so the limit is the one without backlash.
        limit = gear_math.max_rack_tip_radius(20.0, 0.0, 1.25)
        below = gear_core.generate_gear_pair(make_params(c=limit - 1e-3, seg=15)).gear1
        self.assertEqual(below.notes, [])
        spans = self.root_arc_spans(below)
        self.assertTrue(spans and all(0 < s < 1e-2 for s in spans), spans)
        above = gear_core.generate_gear_pair(make_params(c=limit + 1e-3, seg=15)).gear1
        self.assertTrue(any(f"to {limit:.4f}" in n for n in above.notes), above.notes)
        self.assertEqual(self.root_arc_spans(above), [])

    def test_default_pair_unchanged(self):
        result = gear_core.generate_gear_pair(make_params(x1=0.2, seg=15))
        self.assertEqual(result.gear1.notes, [])
        self.assertEqual(result.gear2.notes, [])

    def root_arc_spans(self, gear):
        """Spans of the root arcs (centred arcs inside the pitch circle)."""
        pitch_radius = gear.teeth / 2  # m = 1
        return [el.end_angle - el.start_angle for el in gear.profile.elements
                if isinstance(el, Arc) and el.center == (0, 0) and el.radius < pitch_radius]

    def test_large_c_gives_full_round_root(self):
        for alpha, c in ((25.0, 0.38), (30.0, 0.2), (20.0, 0.55)):
            with self.subTest(alpha=alpha, c=c):
                result = gear_core.generate_gear_pair(make_params(alpha=alpha, c=c, x1=0.2))
                for gear in (result.gear1, result.gear2):
                    self.assertTrue(any("full round root" in n for n in gear.notes), gear.notes)
                    self.assertTrue(all(s >= 0 for s in self.root_arc_spans(gear)))
                    # The two fillets meet on the space centre line (x axis).
                    root_r = min(np.hypot(*v) for el in gear.profile.elements
                                 if not isinstance(el, Arc) for v in el.vertices)
                    ends = [v for el in gear.profile.elements if not isinstance(el, Arc)
                            for v in (el.vertices[0], el.vertices[-1])
                            if abs(np.hypot(*v) - root_r) < 1e-9]
                    self.assertEqual(len(ends), 2)
                    for x, y in ends:
                        self.assertAlmostEqual(np.arctan2(y, x), 0.0, places=9)

    def test_dxf_has_no_near_full_circles(self):
        for alpha, c in ((25.0, 0.38), (30.0, 0.2)):
            params = make_params(alpha=alpha, c=c, x1=0.2, seg=15)
            result = gear_core.generate_gear_pair(params)
            with tempfile.TemporaryDirectory() as tmp:
                path = dxf_exporter.export_gear_pair_to_dxf(
                    tmp, result.gear1, result.gear2, result.analysis.center_distance, 0.0, 0.0,
                    filename='t.dxf')
                arcs = list(ezdxf.readfile(path).modelspace().query('ARC'))
            self.assertTrue(arcs)
            for arc in arcs:
                span = (arc.dxf.end_angle - arc.dxf.start_angle) % 360.0
                self.assertLess(span, 180.0, f"alpha={alpha}, c={c}: ARC spans {span:.2f} deg")

    def test_ring_tip_round_reduced(self):
        result = gear_core.generate_gear_pair(make_params(z2=-36, e=0.6))
        self.assertTrue(any("ring tooth tip" in n for n in result.gear2.notes), result.gear2.notes)

    def test_pointed_rack_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "cutting rack would be pointed"):
            gear_core.generate_gear_pair(make_params(alpha=40.0))


if __name__ == '__main__':
    unittest.main()
