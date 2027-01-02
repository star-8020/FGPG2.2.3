"""Herringbone racks: the two helices of a herringbone pinion and its rack, their middle, and the solids in mesh."""

import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO

import numpy as np
import pytest

from fine_gear_profile_generator import cad, main
from fine_gear_profile_generator.core import rack
from fine_gear_profile_generator.core.models import parse_flank_lines
from fine_gear_profile_generator.core.rack import RackParameters, make_rack_pair
from fine_gear_profile_generator.tests.helpers import for_cases, split_cases
from fine_gear_profile_generator.tests.test_rack import given

V = {"module": 2.0, "helix_angle_deg": 25.0, "herringbone": True, "backlash_factor": 0.02}
CASES = {
    "gap": given(18, 0.2, herringbone_gap=2.0, face_width=10.0, **V),
    "sharp": given(18, 0.2, face_width=8.0, helix_hand="left", **V),
    "rounded": given(18, 0.2, face_width=8.0, herringbone_round=2.0, **V),
    "widths": given(18, 0.2, herringbone_gap=2.0, herringbone_groove_depth=1.0, face_width=10.0,
                    driven_face_width=8.0, axial_offset=1.0, **V),
}
MODIFIED = replace(CASES["rounded"], herringbone_relief=0.02, root_fillet_method="mating_optimized",
                   flank_lines=parse_flank_lines({"gear2": {"both": {"C_beta": 0.01}, "left": {"C_H_beta": 0.01}}}))


def along(params, depth):
    """Depth on the plain helix with the same place of the teeth (docs/herringbone.md)."""

    half, zone = 0.5 * params.gear_face_width("driven"), params.herringbone_round
    d = abs(depth - half)
    if d < zone:
        return half - 3 * zone / 8 - 3 * d ** 2 / (4 * zone) + d ** 4 / (8 * zone ** 3)
    return half - d


class HerringboneRackTests(unittest.TestCase):

    def test_sections_go_out_and_back(self):
        for case, params in CASES.items():
            pair = make_rack_pair(params, RackParameters(teeth=3))
            plain = make_rack_pair(replace(params, herringbone=False, herringbone_gap=0.0, herringbone_round=0.0),
                                   RackParameters(teeth=3))
            for depth in (0.0, 1.0, 2.9, 4.0, 6.5):
                with self.subTest(case=case, depth=depth):
                    wanted = plain.outline(-along(params, depth))
                    found = pair.outline(-depth)
                    self.assertEqual(len(found), len(wanted))
                    for a, b in zip(found, wanted, strict=True):
                        np.testing.assert_allclose(a.points, b.points, rtol=0, atol=1e-9)

    def test_overlap_ratio_and_report(self):
        for case, width in (("gap", 4.0), ("sharp", 4.0), ("rounded", 4.0 - 0.75), ("widths", 3.0)):
            pair = make_rack_pair(CASES[case])
            self.assertAlmostEqual(pair.mesh_data()["overlap_ratio"], width * np.sin(np.radians(25.0)) / (2 * np.pi),
                                   delta=1e-12)
        text = "\n".join(rack.report_lines(pair))
        self.assertIn("one helix b_B = 3 mm on the rack, gap 2 mm, 1.0000 mm below the root line", text)

    def test_amounts_are_mirrored(self):
        pair = make_rack_pair(MODIFIED, RackParameters(teeth=3))
        self.assertTrue(pair.lead_modified)
        for depth in (0.0, 1.3, 3.1):
            for side in ("left", "right"):
                np.testing.assert_allclose(pair.lead_amount(side, depth), pair.lead_amount(side, 8.0 - depth), atol=1e-12)
        # The middle of a helix, where its crowning is 0, is where the rounded zone starts here.
        self.assertAlmostEqual(pair.lead_amount("right", 4.0)[0], 0.02, delta=1e-12)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as folder:
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err), self.assertRaises(SystemExit) as stop:
                main.main(["--headless", "--rack", "--z1", "20", "--helix-angle", "20", "--face-width", "10", "--herringbone",
                           "--herringbone-gap", "2", "--output-dir", folder, "--name", "a"])
            self.assertEqual(stop.exception.code, 0, err.getvalue())
            self.assertIn("Herringbone     : two helices", out.getvalue())


@split_cases
@pytest.mark.step
@unittest.skipUnless(cad.available() or os.environ.get("FGPG_REQUIRE_CAD"), cad.INSTALL_HINT)
class HerringboneRackSolidTests(unittest.TestCase):

    @for_cases(*CASES)
    def test_solid(self, case):
        from OCP.Bnd import Bnd_Box
        from OCP.BRepBndLib import BRepBndLib

        from fine_gear_profile_generator.cad import rack_solid, validation
        params = CASES[case]
        pair = make_rack_pair(params, RackParameters(teeth=3))
        shape = rack_solid.rack_solid(pair)
        _, report, _ = validation.step_round_trip(shape)
        self.assertTrue(report.valid)
        self.assertEqual(report.solids, 1)
        width, gap = pair.face_width, params.herringbone_gap
        half = np.vstack([c.sample(3000) for c in pair.half_tooth])
        mean = 2 * np.sum(0.5 * (half[1:, 1] + half[:-1, 1]) * np.diff(half[:, 0])) / pair.normal_pitch
        groove = params.herringbone_groove_depth or 0.5
        volume = pair.length * ((mean + pair.pitch_line_height) * (width - gap)
                                + (pair.pitch_line_height - pair.dedendum - groove) * gap)
        self.assertAlmostEqual(report.volume / volume, 1.0, delta=1e-6)
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(shape, box, False, False)    # the plain box takes the poles of trimmed faces in
        x0, y0, z0, x1, y1, z1 = box.Get()
        np.testing.assert_allclose([x0, x1, y0, y1, z0, z1],
                                   [pair.first_end, pair.first_end + pair.length, -pair.pitch_line_height,
                                    pair.addendum, -0.5 * width, 0.5 * width], atol=1e-6)

    def test_surface_between_the_sections(self):
        """Exact points at depths of both helices, in the rounded middle and with every modification."""

        from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.gp import gp_Pnt

        from fine_gear_profile_generator.cad import rack_solid
        pair = make_rack_pair(MODIFIED, RackParameters(teeth=2, root_method="mating_optimized"))
        shape = rack_solid.rack_solid(pair)
        for depth in (0.7, 2.4, 3.77, 4.0, 5.13, 7.5):
            for curve in pair.outline(-depth)[2:8]:
                for x, y in pair.transverse(curve, 4)[1:-1]:
                    point = BRepBuilderAPI_MakeVertex(gp_Pnt(float(x), float(y), 4.0 - depth)).Vertex()
                    self.assertLess(BRepExtrema_DistShapeShape(shape, point).Value(), 1e-5)

    @for_cases(*CASES)
    def test_solids_in_mesh(self, case):
        """Free by the backlash, and in touch when the rack is moved by half of it along its length."""

        from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
        from OCP.BRepExtrema import BRepExtrema_DistShapeShape
        from OCP.BRepPrimAPI import BRepPrimAPI_MakeBox
        from OCP.gp import gp_Pnt

        from fine_gear_profile_generator.cad import rack_solid, solid, validation
        pair = make_rack_pair(CASES[case], RackParameters(teeth=3))
        pinion = rack_solid.placed_pinion(pair, solid.gear_solid(pair.params, "driver", pair.as_result()))
        x, y = pair.params.center_x, pair.params.center_y       # only the teeth near the rack: much faster
        near = BRepPrimAPI_MakeBox(gp_Pnt(x - 9.0, y - 30.0, -9.0), gp_Pnt(x + 9.0, y - 14.0, 9.0)).Shape()
        pinion = BRepAlgoAPI_Common(pinion, near).Shape()
        body = rack_solid.placed_rack(pair, rack_solid.rack_solid(pair))
        half = 0.5 * pair.mesh_data()["backlash_along_rack_mm"]
        for by, touches in ((0.0, False), (half, True), (-half, True)):
            moved = solid._moved(body, 0.0, 0.0, (by, 0.0))
            gap = BRepExtrema_DistShapeShape(pinion, moved).Value()
            self.assertLess(gap, 2e-4) if touches else self.assertAlmostEqual(gap, 0.04, delta=5e-4)
        for side in (1.0, -1.0):
            moved = solid._moved(body, 0.0, 0.0, (side * (half - 4e-4), 0.0))
            self.assertEqual(validation.check_shape(BRepAlgoAPI_Common(pinion, moved).Shape()).solids, 0)


if __name__ == "__main__":
    unittest.main()
