"""DXF read back with ezdxf: units, layers, entity counts and a closed outline."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf import units
from scipy.spatial import cKDTree

from fine_gear_profile_generator.core import gear_core, models
from fine_gear_profile_generator.io import dxf_exporter

ROOT = Path(__file__).resolve().parents[2]
TOL = 1e-6  # mm: entity ends of one outline meet within this


def _pair(z1=18, z2=36, x1=0.2, x2=0.0, method='rack_trochoid', helix=0.0):
    return gear_core.generate_gear_pair(models.GearPairParameters(
        module=1.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
        dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
        driver=models.GearSpec(teeth=z1, profile_shift=x1),
        driven=models.GearSpec(teeth=z2, profile_shift=x2),
        segmentation=models.SegmentationSettings(involute=20, edge=10, root_round=20),
        root_fillet_method=method, helix_angle_deg=helix))


def _export(result, **kwargs):
    with tempfile.TemporaryDirectory() as tmp:
        path = dxf_exporter.export_gear_pair_to_dxf(
            tmp, result.gear1, result.gear2, result.analysis.center_distance, 0.0, 0.0, **kwargs)
        return ezdxf.readfile(path)


def _ends(entity):
    if entity.dxftype() == 'SPLINE':
        pts = list(entity.fit_points)
        return pts[0], pts[-1]
    return entity.start_point, entity.end_point


class TestDxfLayers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.result = _pair()
        cls.doc = _export(cls.result)

    def test_units_are_millimetres(self):
        self.assertEqual(self.doc.units, units.MM)

    def test_one_layer_per_gear(self):
        layers = {layer.dxf.name: layer.color for layer in self.doc.layers}
        self.assertEqual(layers['GEAR_1'], 5)
        self.assertEqual(layers['GEAR_2'], 1)
        self.assertNotIn('REFERENCE', layers)
        msp = self.doc.modelspace()
        self.assertEqual({e.dxf.layer for e in msp}, {'GEAR_1', 'GEAR_2'})
        # The entities take the layer's colour.
        self.assertTrue(all(e.dxf.color == 256 for e in msp))

    def test_entity_count_is_elements_times_teeth(self):
        msp = self.doc.modelspace()
        for layer, gear in (('GEAR_1', self.result.gear1), ('GEAR_2', self.result.gear2)):
            with self.subTest(layer=layer):
                entities = msp.query(f'*[layer=="{layer}"]')
                self.assertEqual(len(entities), len(gear.profile.elements) * gear.teeth)

    def test_each_gear_outline_is_closed(self):
        # Every entity end meets exactly one other entity end of the same gear,
        # so the teeth chain into one closed outline.
        for result in (self.result, _pair(20, -60, 0.0, 0.0), _pair(method='shaper_trochoid'),
                       _pair(helix=15.0)):
            doc = _export(result)
            for layer in ('GEAR_1', 'GEAR_2'):
                with self.subTest(teeth=(result.gear1.teeth, result.gear2.teeth), layer=layer):
                    ends = np.array([[p[0], p[1]] for e in doc.modelspace().query(f'*[layer=="{layer}"]')
                                     for p in _ends(e)])
                    tree = cKDTree(ends)
                    pairs = tree.query_pairs(TOL)
                    self.assertEqual(len(pairs), len(ends) // 2)
                    partners = np.bincount(np.array(list(pairs)).ravel(), minlength=len(ends))
                    self.assertTrue(np.all(partners == 1))

    def test_reference_layer(self):
        result = self.result
        doc = _export(result, include_reference=True)
        layers = {layer.dxf.name: layer.color for layer in doc.layers}
        self.assertEqual(layers['REFERENCE'], 8)
        ref = doc.modelspace().query('*[layer=="REFERENCE"]')
        circles = sorted(e.dxf.radius for e in ref.query('CIRCLE'))
        a = result.analysis.center_distance
        z1, z2 = result.gear1.teeth, result.gear2.teeth
        self.assertAlmostEqual(circles[0], a * z1 / (z1 + z2), places=9)
        self.assertAlmostEqual(sum(circles), a, places=9)
        self.assertEqual(len(ref.query('POINT')), 2)
        self.assertEqual(len(ref.query('LINE')), 1)

    def test_reference_layer_internal_pair(self):
        result = _pair(20, -60, 0.0, 0.0)
        doc = _export(result, include_reference=True)
        circles = sorted(e.dxf.radius for e in doc.modelspace().query('CIRCLE[layer=="REFERENCE"]'))
        # The pitch circles touch inside: r_w2 - r_w1 = |a|, r_w2 / r_w1 = |z2| / z1.
        self.assertAlmostEqual(circles[1] - circles[0], abs(result.analysis.center_distance), places=9)
        self.assertAlmostEqual(circles[1] / circles[0], 3.0, places=9)

    def test_headless_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, '-m', 'fine_gear_profile_generator.main', '--headless',
                            '--output-dir', tmp, '--name', 'ref', '--dxf-reference'],
                           cwd=ROOT, check=True, capture_output=True)
            doc = ezdxf.readfile(os.path.join(tmp, 'ref.dxf'))
            self.assertGreater(len(doc.modelspace().query('CIRCLE[layer=="REFERENCE"]')), 0)


if __name__ == '__main__':
    unittest.main()
