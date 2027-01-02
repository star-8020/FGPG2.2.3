"""Cutting tools of the drawn gears (core.tool_shapes, core.skiving, io.tool_exporter).

The gears are generated again from the exported DXF files with code of its own: for every
point of the drawn tooth space the largest depth that the rolling tool reaches there is 0.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import ezdxf
import numpy as np
import pytest
from matplotlib.path import Path
from scipy.spatial import cKDTree

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import gear_core, segmentation, skiving, tool_shapes
from fine_gear_profile_generator.core.models import (GearPairParameters, GearSpec, SegmentationSettings,
                                                     ShaperCutterParameters, SkivingCutterParameters)
from fine_gear_profile_generator.io import tool_exporter
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.utils import config_manager, output_naming

# The gears are drawn within 1e-4 mm of the exact shape (the default tolerance), the tools within 1e-5 mm.
SHAPE = 1.3e-4
HELICAL = {"helix_angle_deg": 20.0, "face_width": 10.0}
# Modifications of a ring of 60 teeth (tip circle 116, root circle 125 mm).
RING_MODS = {"driven_tip_relief": 0.02, "driven_tip_relief_diameter": 118.0, "driven_root_relief": 0.015,
             "driven_root_relief_diameter": 122.0, "driven_profile_crowning": 0.01}


def pair(**values):
    given = dict(module=2.0, pressure_angle_deg=20.0, backlash_factor=0.05, addendum_factor=1.0,
                 dedendum_factor=1.25, hob_edge_radius=0.2, tooth_edge_radius=0.1,
                 driver=GearSpec(18, 0.2), driven=GearSpec(36, 0.0),
                 segmentation=SegmentationSettings(15, 15, 15, tolerance=1e-4))
    given.update(values)
    params = gear_core.resolve_center_distance(GearPairParameters(**given))
    return params, gear_core.generate_gear_pair(params)


def read_chain(path, layers):
    """The curves of a DXF file on ``layers`` as one chain of points."""

    parts = []
    for entity in ezdxf.readfile(path).modelspace():
        if entity.dxf.layer not in layers or entity.dxftype() not in ("LINE", "ARC", "SPLINE"):
            continue
        if entity.dxftype() == "LINE":
            points = [entity.dxf.start, entity.dxf.end]
        elif entity.dxftype() == "ARC":
            t = np.deg2rad(np.linspace(entity.dxf.start_angle,
                                       entity.dxf.end_angle + 360.0 * (entity.dxf.end_angle < entity.dxf.start_angle),
                                       200))
            points = [entity.dxf.center + ezdxf.math.Vec3(np.cos(a), np.sin(a)) * entity.dxf.radius for a in t]
        else:
            points = list(entity.construction_tool().approximate(200))
        parts.append(np.array([(p[0], p[1]) for p in points]))
    return parts


def joined(parts, start):
    """``parts`` in order, each beginning where the one before ends, from the point nearest ``start``."""

    parts = list(parts)
    at = np.asarray(start, dtype=float)
    out = []
    while parts:
        ends = [min(np.hypot(*(p[0] - at)), np.hypot(*(p[-1] - at))) for p in parts]
        part = parts.pop(int(np.argmin(ends)))
        if np.hypot(*(part[0] - at)) > np.hypot(*(part[-1] - at)):
            part = part[::-1]
        assert not out or np.hypot(*(part[0] - at)) < 1e-6, "the outline does not join"
        out.append(part if not out else part[1:])
        at = part[-1]
    return np.vstack(out)


class Region:
    """A closed polygon with the signed distance of points from it (+ inside)."""

    def __init__(self, points, step=0.05):
        points = points[np.concatenate([[True], np.hypot(*np.diff(points, axis=0).T) > 1e-7])]
        if np.hypot(*(points[-1] - points[0])) < 1e-6:
            points = points[:-1]
        closed = np.vstack([points, points[:1]])
        dense = []
        for a, b in zip(closed[:-1], closed[1:], strict=True):
            count = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
            dense.append(a + (b - a) * np.linspace(0, 1, count, endpoint=False)[:, None])
        self.points = np.vstack(dense)
        self.tree, self.path = cKDTree(self.points), Path(np.vstack([self.points, self.points[:1]]))

    def depth(self, at):
        k = self.tree.query(at)[1]
        best = np.full(len(at), np.inf)
        for i in (k - 1, k):
            a = self.points[i % len(self.points)]
            d = self.points[(i + 1) % len(self.points)] - a
            w = np.clip(np.sum((at - a) * d, 1) / np.sum(d * d, 1), 0, 1)
            best = np.minimum(best, np.hypot(*(a + w[:, None] * d - at).T))
        return np.where(self.path.contains_points(at), best, -best)


def reached(region, to_tool, points, span, count=241):
    """For each point the largest depth (mm) at which the tool passes it during the roll."""

    best, at = np.full(len(points), -np.inf), np.zeros(len(points))
    step = 2 * span / (count - 1)
    for turn in np.linspace(-span, span, count):
        found = region.depth(to_tool(points, np.full(len(points), turn)))
        better = found > best
        best[better], at[better] = found[better], turn
    for _ in range(4):
        middle = at.copy()
        for k in np.linspace(-1, 1, 21):
            found = region.depth(to_tool(points, middle + k * step))
            better = found > best
            best[better], at[better] = found[better], (middle + k * step)[better]
        step /= 8
    return best


def turned(points, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.column_stack([c * points[:, 0] - s * points[:, 1], s * points[:, 0] + c * points[:, 1]])


def space_points(tool, every=9):
    """Points of the drawn tooth space, without the tip, and their roles."""

    points, roles = tool_shapes.space_side(tool.gear, 200)
    roles = np.array(roles)
    keep = np.isin(roles, ("bottom_land", "root_fillet", "flank", "tip_chamfer"))
    return points[keep][::every], roles[keep][::every]


@split_cases
class ExportedToolsCutTheDrawnGears(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def export(self, given=None, **values):
        params, result = pair(**values)
        found = tool_exporter.export_tools(self.folder, params, result, "t", given)
        return {(1 if tool.gear.label == "Gear 1" else 2, tool.kind): tool for tool in found.tools}, found

    def path(self, number, kind):
        return os.path.join(self.folder, f"t_gear{number}_{kind}.dxf")

    def cut_by_hob(self, tool, number):
        outline = joined(read_chain(self.path(number, "hob"), ("TOOL_CUTTING", "TOOL_BODY")), (-1e3, 0))
        low = outline[:, 1].min() - 5.0
        region = Region(np.vstack([outline, [outline[-1, 0], low], [outline[0, 0], low]]))
        datum, r, beta = tool.value("datum_radius_mm"), tool.gear.reference_radius, tool.gear.helix_angle

        def to_tool(points, turn):
            p = turned(points, turn)
            return np.column_stack([(p[:, 1] - r * turn) * np.cos(beta), datum - p[:, 0]])

        points, roles = space_points(tool)
        return reached(region, to_tool, points, 1.2 if tool.gear.teeth < 30 else 0.8), roles

    def cut_by_shaper(self, tool, number):
        region = Region(joined(read_chain(self.path(number, "shaper"), ("TOOL_CUTTING", "TOOL_BODY")), (1e3, 0)))
        centre, sign = tool.value("centre_distance_mm"), -1 if tool.gear.internal else 1

        def to_tool(points, turn):
            p = turned(points, turn) - [centre, 0.0]
            p = turned(p, sign * turn * tool.gear.teeth / tool.teeth)
            return p * [-sign, 1.0]

        points, roles = space_points(tool)
        return reached(region, to_tool, points, 1.0 if tool.gear.teeth < 30 else 0.6), roles

    def cut_by_skiving(self, tool, number):
        value, gear = tool.value, tool.gear
        parts = [p for p in read_chain(self.path(number, "skiving"), ("TOOL_CUTTING",))
                 if p[:, 0].max() < value("edge_width_mm")]      # the edge in its rake face
        edge = joined(parts, (-1e3, 0))
        r0, ring = value("reference_diameter_mm") / 2, gear.internal
        region = Region(np.vstack([edge, edge[-1] * [1 - 3 / r0, 1] - [0, 3], edge[0] * [1 - 3 / r0, 1] - [0, 3]]),
                        step=0.03)
        beta0 = np.deg2rad(value("helix_angle_deg")) * (-1 if value("hand") == "left" else 1)
        beta = gear.helix_angle * (-1 if gear.hand == "left" else 1)
        out = np.array([1.0 if ring else -1.0, 0.0, 0.0])
        line = np.cos(beta0) * np.array([0, 0, 1.0]) + np.sin(beta0) * np.cross([0, 0, 1.0], out)
        rake = np.deg2rad(value("rake_angle_deg"))
        normal, up = np.cos(rake) * line - np.sin(rake) * out, np.cos(rake) * out + np.sin(rake) * line
        across = np.cross(up, normal)
        cross = beta0 - beta if ring else -(beta0 + beta)
        self.assertAlmostEqual(abs(np.rad2deg(cross)), value("shaft_angle_deg"), places=9)
        c, s = np.cos(cross), np.sin(cross)
        tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        lead = np.tan(beta) / gear.reference_radius
        ratio = tool.teeth / gear.teeth * (1 if ring else -1)

        def to_tool(points, turn):
            def at(z):
                # The gear's surface point of the helix through ``points`` at the height z, seen from the rake face.
                p = turned(points, lead * z + ratio * turn)
                p = np.column_stack([p[:, 0] - value("centre_distance_mm"), p[:, 1], z]) @ tilt
                p[:, :2] = turned(p[:, :2], -turn)
                return p - r0 * out
            z = np.zeros(len(points))
            for _ in range(10):
                gap = at(z) @ normal
                z = z - gap / ((at(z + 1e-4) @ normal - gap) / 1e-4)
            p = at(z)
            return np.where((np.abs(z) < 40)[:, None], np.column_stack([p @ across, p @ up]), -1e3)

        points, roles = space_points(tool, 5)
        points, roles = np.vstack([points, points * [1, -1]]), np.concatenate([roles, roles])
        return reached(region, to_tool, points, 0.6), roles, np.hypot(*points.T)

    HOBBED = {
        "default": {}, "helical": HELICAL,
        "undercut": {"driver": GearSpec(10, 0.0), "driven": GearSpec(25, 0.3)},
        "protuberance": {"hob_protuberance": 0.1, "hob_protuberance_angle_deg": 8.0},
        "chamfer": {"tip_chamfer_height": 0.2, **HELICAL},
        "relieved_chamfer": {"tip_chamfer_height": 0.2, "tip_relief": 0.02, "tip_relief_diameter": 39.0,
                             "profile_crowning": 0.01},
        # Modifications with a slope where the root fillet starts (issue #146).
        "crowned": {"profile_crowning": 0.02, "driven_profile_slope": -0.02, **HELICAL},
        "sloped": {"driver": GearSpec(20, 0.0), "profile_slope": 0.02, "driven_root_relief": 0.02,
                   "driven_root_relief_diameter": 70.0},
        "undercut_sloped": {"driver": GearSpec(14, 0.0), "profile_slope": 0.02, "driven_profile_slope": 0.02},
        "full_round_sloped": {"driver": GearSpec(20, 0.0), "hob_edge_radius": 0.6, "profile_slope": 0.04},
    }

    @for_cases(*HOBBED)
    def test_hob(self, case):
        tools, _ = self.export(**self.HOBBED[case])
        for number in (1, 2):
            with self.subTest(gear=number):
                depth, _ = self.cut_by_hob(tools[number, "hob"], number)
                self.assertLess(np.abs(depth).max(), SHAPE)

    def test_hob_leaves_the_allowance(self):
        tools, _ = self.export(hob_protuberance=0.1, hob_protuberance_angle_deg=8.0, hob_allowance=0.04)
        depth, roles = self.cut_by_hob(tools[1, "hob"], 1)
        flank = depth[roles == "flank"]
        np.testing.assert_allclose(flank[len(flank) // 3:-2], -0.04, atol=1e-4)
        self.assertLess(np.abs(depth[roles == "bottom_land"]).max(), SHAPE)

    SHAPED = {
        "external": {"shaper_cutter": ShaperCutterParameters(20)},
        "ring": {"shaper_cutter": ShaperCutterParameters(25), "driven": GearSpec(-60, 0.0)},
        "helical_ring": {"shaper_cutter": ShaperCutterParameters(25, profile_shift=0.1),
                         "driven": GearSpec(-60, 0.2), **HELICAL},
        "modified_ring": {"shaper_cutter": ShaperCutterParameters(25), "driven": GearSpec(-60, 0.0), **RING_MODS},
        "chamfered_ring": {"shaper_cutter": ShaperCutterParameters(25), "driven": GearSpec(-60, 0.0),
                           "driven_tip_chamfer_height": 0.2, "driven_profile_slope": 0.01},
        "crowned": {"shaper_cutter": ShaperCutterParameters(20), "profile_crowning": 0.02,
                    "driven_profile_slope": 0.02, **HELICAL},
        "sloped_ring": {"shaper_cutter": ShaperCutterParameters(25), "driven": GearSpec(-60, 0.0),
                        "driver": GearSpec(18, 0.0), "profile_slope": 0.04, "driven_profile_slope": -0.02},
    }

    @for_cases(*SHAPED)
    def test_shaper_cutter(self, case):
        tools, _ = self.export(root_fillet_method="shaper_trochoid", **self.SHAPED[case])
        for number in (1, 2):
            with self.subTest(gear=number):
                depth, _ = self.cut_by_shaper(tools[number, "shaper"], number)
                self.assertLess(np.abs(depth).max(), SHAPE)

    RING = {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(25),
            "driven": GearSpec(-60, 0.0)}
    SKIVED = {
        "default": ({}, None), "helical": (HELICAL, None), "ring": (RING, None),
        "helical_ring_rake": ({**RING, **HELICAL}, SkivingCutterParameters(25, 25.0, 8.0, 6.0, 0.1)),
        "undercut": ({"driver": GearSpec(10, 0.0), "driven": GearSpec(25, 0.3)}, None),
        "chamfer": ({"tip_chamfer_height": 0.2, "hob_protuberance": 0.1}, None),
        "modified_ring": ({**RING, **RING_MODS, "driven_tip_chamfer_height": 0.2}, None),
    }

    @for_cases(*SKIVED)
    def test_skiving_cutter(self, case):
        values, given = self.SKIVED[case]
        tools, _ = self.export(given, **values)
        for number in (1, 2):
            with self.subTest(gear=number):
                tool = tools[number, "skiving"]
                depth, roles, radius = self.cut_by_skiving(tool, number)
                # Nothing of the drawn teeth is cut away ...
                self.assertLess(depth.max(), SHAPE)
                # ... the flank is cut from the form diameter on ...
                form = tool.value("form_diameter_mm") / 2
                sign = -1 if tool.gear.internal else 1
                flank = (roles == "flank") & (sign * (radius - form) > 0.01)
                self.assertGreater(depth[flank].min(), -SHAPE)
                # ... and what is left in the root is what the tool says.
                self.assertAlmostEqual(-depth.min(), tool.value("left_in_root_mm"), delta=3e-3)


@split_cases
class LargestBall(unittest.TestCase):

    def ball(self, **values):
        params, result = pair(root_fillet_method="mating_optimized", **values)
        return tool_shapes.pair_tools(params, result)[0]

    def test_spur_is_the_fillet_radius(self):
        for tool in self.ball():
            self.assertEqual(tool.kind, "ball")
            self.assertAlmostEqual(tool.value("largest_radius_mm"), tool.value("fillet_radius_mm"), places=9)

    def test_helical_touches_without_cutting_deeper(self):
        """A ball of this radius stays clear of the surface around every point of the fillet; a larger one does not."""

        tool = self.ball(module=1.0, helix_angle_deg=15.0)[0]
        radius = tool.value("largest_radius_mm")
        self.assertLess(radius, tool.value("fillet_radius_mm") - 0.03)
        points, normals = tool_shapes.root_curve(tool.gear)
        points, normals = points[::5], normals[::5]
        screw = tool.gear.screw
        z = np.linspace(-0.3, 0.3, 121)
        surface = np.vstack([np.column_stack([turned(points, screw * h), np.full(len(points), h)]) for h in z])
        for factor, cuts in ((0.999, False), (1.01, True)):
            deepest = 0.0
            for point, normal in zip(points[::4], normals[::4], strict=True):
                across = np.array([-normal[1], normal[0], 0.0])
                along = np.array([-screw * point[1], screw * point[0], 1.0])
                n = np.cross(across, along)
                n *= np.sign(n[:2] @ normal) / np.linalg.norm(n)
                centre = np.append(point, 0.0) + factor * radius * n
                deepest = max(deepest, factor * radius - np.linalg.norm(surface - centre, axis=1).min())
            self.assertEqual(deepest > 1e-5, cuts, (factor, deepest))

    SPACES = {
        "plain": {},
        "tip_relief": {"tip_relief": 0.02, "tip_relief_diameter": 39.5},
        "both_reliefs": {"tip_relief": 0.02, "tip_relief_diameter": 39.5,
                         "root_relief": 0.01, "root_relief_diameter": 36.0},
        "modified_ring": {"driven": GearSpec(-60, 0.0), **RING_MODS},
    }

    @for_cases(*SPACES)
    def test_the_drawing_shows_the_exact_tooth_space(self, case):
        """Also where a relief leaves a short flank of two points (issue #152: it was drawn as a chord)."""

        params, result = pair(root_fillet_method="mating_optimized", **self.SPACES[case])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for tool, gear_type in zip(tool_shapes.pair_tools(params, result)[0], ("driver", "driven"), strict=True):
            path = tool_exporter.write_dxf(tool, os.path.join(folder.name, gear_type + ".dxf"))
            exact = np.vstack(segmentation.exact_curves(result.section, gear_type, 4000))
            if tool.gear.internal:      # drawn with the ring tooth on +x
                exact = turned(exact, -np.pi / tool.gear.teeth)
            exact = segmentation._Exact.of_points(exact)
            splines = [e for e in ezdxf.readfile(path).modelspace() if e.dxf.layer == "TOOTH_SPACE"]
            # No spline runs over the corner where a relief starts: that takes hundreds of points.
            self.assertLess(max(len(e.fit_points) for e in splines), 100)
            drawn = np.vstack([[(p[0], p[1]) for p in e.construction_tool().approximate(300)] for e in splines])
            either = np.minimum(exact.distance(drawn), exact.distance(drawn * [1.0, -1.0]))   # the one pitch or its image
            self.assertLess(either.max(), 1.1e-4)
            self.assertLess(np.abs(drawn[:, 1]).min(), 1e-9)    # both sides meet in the middle of the space


class ToolChoice(unittest.TestCase):

    def test_ring_with_a_rack_root_has_no_hob(self):
        params, result = pair(driven=GearSpec(-60, 0.0))
        found = tool_exporter.make_tools(params, result)
        self.assertEqual([(t.gear.label, t.kind) for t in found.tools],
                         [("Gear 1", "hob"), ("Gear 1", "skiving"), ("Gear 2", "skiving")])
        self.assertIn("internal gear", found.problems[0])

    def test_hob_root_cannot_be_skived_exactly(self):
        params, result = pair()
        rack = skiving.pair_cutters(params, result, SkivingCutterParameters())[0][0]
        self.assertGreater(rack.value("left_in_root_mm"), 0.01)
        self.assertTrue(any("shaper_trochoid" in note for note in rack.notes))
        params, result = pair(root_fillet_method="shaper_trochoid", shaper_cutter=ShaperCutterParameters(20))
        shaped = skiving.pair_cutters(params, result, SkivingCutterParameters())[0][0]
        self.assertLess(shaped.value("left_in_root_mm"), 1e-3)

    def test_impossible_cutter_gives_the_reason(self):
        params, result = pair(driven=GearSpec(-60, 0.0))
        tools, problems = skiving.pair_cutters(params, result, SkivingCutterParameters(70))
        self.assertEqual([t.gear.label for t in tools], ["Gear 1"])
        self.assertIn("does not fit inside", problems[0])

    def test_inputs_are_checked(self):
        for values in ({"teeth": 3}, {"shaft_angle_deg": 0.0}, {"relief_angle_deg": 50.0}, {"width": -1.0}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                SkivingCutterParameters(**values)


class HeadlessToolShapes(unittest.TestCase):

    def run_main(self, folder, *options):
        with mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
            main.main(["--headless", "--output-dir", folder, "--name", "g", *options])
        return stop.exception.code

    def test_files_and_record(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.run_main(folder, "--tool-shapes", "--skiving-teeth", "24"), 0)
            with open(os.path.join(folder, "g.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertEqual(record["files"]["tools"], [
                "g_gear1_hob.dxf", "g_gear1_skiving.dxf", "g_gear2_hob.dxf", "g_gear2_skiving.dxf", "g_tools.txt"])
            for name in record["files"]["tools"]:
                self.assertTrue(any(name == "g" + ending for ending in output_naming.RESULT_EXTENSIONS), name)
                path = os.path.join(folder, name)
                if name.endswith(".dxf"):
                    self.assertFalse(ezdxf.readfile(path).audit().has_errors)
            self.assertEqual(record["results"]["cutting_tools"]["gear1"]["skiving"]["teeth"], 24)
            with open(os.path.join(folder, "g_tools.txt"), encoding="utf-8") as handle:
                self.assertIn("number of teeth z_0 = 24", handle.read())
            # The record opens again with the same cutter.
            self.assertEqual(config_manager.skiving_parameters(record["inputs"]), SkivingCutterParameters(24))

    def test_nothing_changes_without_the_option(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.run_main(folder), 0)
            self.assertEqual(sorted(os.listdir(folder)), ["g.dxf", "g.json", "g.png"])
            with open(os.path.join(folder, "g.json"), encoding="utf-8") as handle:
                record = json.load(handle)
            self.assertNotIn("cutting_tools", record["results"])
            self.assertFalse([key for key in record["inputs"] if "skiving" in key or key == "tool_shapes"])

    def test_cutter_options_need_tool_shapes(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("sys.stderr") as err:
            self.assertEqual(self.run_main(folder, "--skiving-teeth", "24"), 2)
            self.assertIn("--tool-shapes", "".join(call.args[0] for call in err.write.call_args_list))


@pytest.mark.step
# CI sets FGPG_REQUIRE_CAD where the layer is installed, so these fail there instead of skipping.
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
@split_cases
class ToolSolids(unittest.TestCase):

    def solid(self, path):
        from OCP.BRepCheck import BRepCheck_Analyzer
        from OCP.IFSelect import IFSelect_RetDone
        from OCP.STEPControl import STEPControl_Reader
        from OCP.TopAbs import TopAbs_SOLID
        from OCP.TopExp import TopExp_Explorer

        reader = STEPControl_Reader()
        self.assertEqual(reader.ReadFile(path), IFSelect_RetDone)
        reader.TransferRoots()
        shape = reader.OneShape()
        found, count = TopExp_Explorer(shape, TopAbs_SOLID), 0
        while found.More():
            count += 1
            found.Next()
        self.assertEqual(count, 1, path)
        self.assertTrue(BRepCheck_Analyzer(shape).IsValid(), path)
        return shape

    def gap(self, shape, points):
        """Largest distance (mm) of ``points`` from the surface of the solid."""

        from OCP.BRep import BRep_Builder
        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt
        from OCP.TopAbs import TopAbs_FACE
        from OCP.TopExp import TopExp_Explorer
        from OCP.TopoDS import TopoDS_Compound

        faces, every = TopoDS_Compound(), TopExp_Explorer(shape, TopAbs_FACE)
        builder = BRep_Builder()
        builder.MakeCompound(faces)
        while every.More():
            builder.Add(faces, every.Current())
            every.Next()
        return max(BRepExtrema_DistShapeShape(
            faces, BRepBuilderAPI_MakeVertex(gp_Pnt(*map(float, p))).Vertex()).Value() for p in points)

    PAIRS = {
        "hob": HELICAL,
        "shaper": dict(root_fillet_method="shaper_trochoid", shaper_cutter=ShaperCutterParameters(20),
                       driven=GearSpec(-60, 0.0), **HELICAL),
        "ball": dict(root_fillet_method="mating_optimized"),
    }

    @for_cases(*PAIRS)
    def test_step_files(self, case):
        params, result = pair(**self.PAIRS[case])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        found = tool_exporter.export_tools(folder.name, params, result, "s", step=True)
        self.assertEqual(found.problems, [])
        self.assertEqual(len([p for p in found.paths if p.endswith(".step")]), 4)
        self.assertEqual([tool.kind for tool in found.tools[:2]], [case, "skiving"])
        for tool in found.tools[:2]:
            shape = self.solid(os.path.join(folder.name, f"s_gear1_{tool.kind}.step"))
            if tool.kind == "ball":
                r, t = tool.value("largest_radius_mm"), np.linspace(0.1, 1.5, 9)
                points = np.column_stack([r * np.sin(t), 0 * t, -r * np.cos(t)])
            elif tool.kind == "skiving":    # the cutting edge of the new and of the half reground cutter
                points = np.vstack([tool.cutter.in_body(np.vstack([part.points[::40] for part in tool.cutter.edges[k]]),
                                                        tool.cutter.depths[k]) for k in (0, 2)])
            else:
                half = np.vstack([c.sample(9)[:: 1 if c.kind != "spline" else 60] for c in tool.half_tooth])
                points = np.column_stack([half, np.zeros(len(half))])
            self.assertLess(self.gap(shape, points), 1e-4, tool.kind)

    RELIEFS = {
        # Rake angle and helical cutter: the STEP file once held the body without its teeth.
        "rake": (1, {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(25),
                     "driven": GearSpec(-60, 0.0), **HELICAL}, SkivingCutterParameters(25, 25.0, 8.0, 6.0, 0.1)),
        # The corner at the tip of the edge disappears while the cutter is ground back (issue #140).
        "corner_goes": (2, {"root_fillet_method": "shaper_trochoid", "shaper_cutter": ShaperCutterParameters(20),
                            **HELICAL}, SkivingCutterParameters(20)),
    }

    @for_cases(*RELIEFS)
    def test_relief_surfaces_follow_the_edge_of_the_reground_cutter(self, case):
        """Also between the sections the solid is made of."""

        number, values, given = self.RELIEFS[case]
        params, result = pair(**values)
        tool = [t for t in skiving.pair_cutters(params, result, given)[0] if t.gear.label == f"Gear {number}"][0]
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        from fine_gear_profile_generator.cad import tool_solid
        shape = self.solid(tool_solid.write_step(tool, os.path.join(folder.name, "s.step")))
        cutter = tool.cutter
        pieces = skiving._with_corners(skiving._space_pieces(cutter.space), cutter.space.internal)
        sections = skiving.relief_sections(cutter)[0]
        for depth in 0.5 * (sections[:2] + sections[1:3]):
            edge = skiving._edge(cutter, pieces, float(depth), cutter.merged)[0]
            points = np.vstack([part.points[::40] for part in edge])
            self.assertLess(self.gap(shape, cutter.in_body(points, float(depth))), 3e-4, depth)


if __name__ == "__main__":
    unittest.main()
