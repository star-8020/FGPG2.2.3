"""Gear solids and STEP files (issue #42).

A gear is built from its transverse sections (:func:`core.model3d.section_outline`)
in the axial frame of :mod:`core.model3d`: the axis is z, the datum face I lies
at ``z = 0`` (in the gear's own frame) and the gear extends from it towards -z
over its face width.

* A spur gear without flank line modifications is its face I section swept
  straight along -z (a prism).
* Otherwise the gear is lofted through its transverse sections: the face I
  section with the flank line modifications of each depth
  (:func:`core.model3d.modified_section`), turned by
  :func:`core.model3d.section_turn` for a helical gear.  A section is put at
  least every ``SECTION_TURN_STEP`` of turn, at least ``MIN_SECTIONS`` in a
  piece, and the face width is lofted in pieces between the kinks of the
  modifications (the ends of the end reliefs).  The solid's sections lie within
  about 0.01 um of the true ones.
* A bore (external gear) or the rim (internal gear) is a loop of the same
  section, so the solid is built in one piece: the end faces at faces I and II
  and the side faces of every loop, sewn together (no boolean operations).

Lengths in mm.  STEP files are written in millimetres.
"""

from __future__ import annotations

import math
import os
from itertools import pairwise
from typing import List, Optional, Sequence, Tuple

import numpy as np

from . import require

require()

from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing,  # noqa: E402
                                BRepBuilderAPI_Transform)
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism  # noqa: E402
from OCP.gp import gp_Ax1, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
from OCP.IFSelect import IFSelect_RetDone  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.STEPCAFControl import STEPCAFControl_Writer  # noqa: E402
from OCP.STEPControl import STEPControl_AsIs  # noqa: E402
from OCP.TCollection import TCollection_ExtendedString  # noqa: E402
from OCP.TDataStd import TDataStd_Name  # noqa: E402
from OCP.TDocStd import TDocStd_Document  # noqa: E402
from OCP.ShapeFix import ShapeFix_Solid  # noqa: E402
from OCP.TopAbs import TopAbs_SHELL  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Shape  # noqa: E402
from OCP.XCAFDoc import XCAFDoc_DocumentTool  # noqa: E402

from ..core import gear_core, model3d  # noqa: E402
from ..core.models import Arc, GearPairParameters, GearPairResult, ProfileSegment  # noqa: E402
from . import occ_outline, validation  # noqa: E402

# Largest turn (rad) between two lofted sections of a helical gear, and the least
# number of sections.
SECTION_TURN_STEP = math.radians(5.0)
MIN_SECTIONS = 5
# Gap (mm) up to which the faces of a solid are sewn together.
SEWING_TOLERANCE = 1e-6

GEAR_TYPES = ("driver", "driven")
PART_NAMES = {"driver": "Gear 1", "driven": "Gear 2"}


def _label(gear_type: str) -> str:
    return PART_NAMES["driven" if gear_type == "driven" else "driver"]


def section_pieces(params: GearPairParameters, gear_type: str) -> List[np.ndarray]:
    """Depths (mm from face I) of the sections a gear is lofted through, piece by piece.

    The face width is split where a flank line modification has a kink (the ends
    of the end reliefs), and each piece is lofted on its own.  Only the two faces
    for a spur gear without flank line modifications; otherwise enough sections
    that the turn between two of them is at most ``SECTION_TURN_STEP``, and at
    least ``MIN_SECTIONS`` in a piece.
    """

    width = params.gear_face_width(gear_type)
    modified = model3d.has_flank_line_modifications(params, gear_type)
    turn = abs(float(model3d.section_turn(params, gear_type, width)))
    if turn == 0.0 and not modified:
        return [np.array([0.0, width])]
    edges = [0.0] + model3d.modification_breaks(params, gear_type) + [width]
    pieces = []
    for start, end in pairwise(edges):
        piece_turn = turn * (end - start) / width
        count = max(MIN_SECTIONS, math.ceil(piece_turn / SECTION_TURN_STEP) + 1)
        pieces.append(np.linspace(start, end, count))
    return pieces


def section_depths(params: GearPairParameters, gear_type: str) -> np.ndarray:
    """All the depths of :func:`section_pieces`, each once."""

    pieces = section_pieces(params, gear_type)
    return np.concatenate([pieces[0]] + [p[1:] for p in pieces[1:]])


def _moved(shape: TopoDS_Shape, turn: float = 0.0, z: float = 0.0,
           centre: Tuple[float, float] = (0.0, 0.0)) -> TopoDS_Shape:
    """``shape`` turned by ``turn`` (rad) about the z axis, then moved by ``(centre, z)``."""

    rotation, shift = gp_Trsf(), gp_Trsf()
    rotation.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), float(turn))
    shift.SetTranslation(gp_Vec(float(centre[0]), float(centre[1]), float(z)))
    return BRepBuilderAPI_Transform(shape, shift.Multiplied(rotation), True).Shape()


def _is_circle(loop: Sequence[ProfileSegment]) -> bool:
    return (len(loop) == 1 and isinstance(loop[0].curve, Arc)
            and abs(loop[0].curve.end_angle - loop[0].curve.start_angle - 2 * np.pi) < 1e-12)


def _side_faces(loop_wires: Sequence[TopoDS_Shape], label: str) -> TopoDS_Shape:
    """The side faces lofted through the wires of one loop at successive depths."""

    loft = BRepOffsetAPI_ThruSections(False, False)
    loft.CheckCompatibility(False)
    for wire in loop_wires:
        loft.AddWire(TopoDS.Wire_s(wire))
    loft.Build()
    if not loft.IsDone():
        raise ValueError(f"The teeth of {label.lower()} could not be lofted.")
    return loft.Shape()


def _sewn_solid(faces: Sequence[TopoDS_Shape], label: str) -> TopoDS_Shape:
    """One solid from faces and shells that close a volume."""

    sewing = BRepBuilderAPI_Sewing(SEWING_TOLERANCE)
    for face in faces:
        sewing.Add(face)
    sewing.Perform()
    builder = BRepBuilderAPI_MakeSolid()
    explorer = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    shells = 0
    while explorer.More():
        builder.Add(TopoDS.Shell_s(explorer.Current()))
        shells += 1
        explorer.Next()
    if shells != 1 or not builder.IsDone():
        raise ValueError(f"The faces of {label.lower()} do not close into one solid.")
    fix = ShapeFix_Solid(builder.Solid())  # orients the shell outwards
    fix.Perform()
    return fix.Solid()


def check_inputs(params: GearPairParameters, gear_type: str) -> None:
    """Raise ``ValueError`` when a gear's solid cannot be built from the inputs."""

    if not params.gear_face_width(gear_type) > 0:
        raise ValueError(f"The solid of {_label(gear_type).lower()} needs its face width.")


def gear_solid(params: GearPairParameters, gear_type: str,
               result: Optional[GearPairResult] = None) -> TopoDS_Shape:
    """The solid of ``'driver'`` (gear 1) or ``'driven'`` (gear 2) in its own frame:
    axis z, face I at ``z = 0``, the gear towards -z.

    The transverse section at each depth is the face I section with the flank line
    modifications of that depth (:func:`model3d.modified_section`), turned along
    the helix (:func:`model3d.section_turn`).
    """

    check_inputs(params, gear_type)
    label = _label(gear_type)
    result = result if result is not None else gear_core.generate_gear_pair(params)
    geometry = result.gear2 if gear_type == "driven" else result.gear1
    pieces = section_pieces(params, gear_type)
    width = float(pieces[-1][-1])
    if len(pieces) == 1 and len(pieces[0]) == 2:  # a straight sweep
        face_one = occ_outline.outline_face(model3d.section_outline(params, gear_type, geometry))
        return BRepPrimAPI_MakePrism(face_one, gp_Vec(0.0, 0.0, -width)).Shape()

    def placed(shape, depth):
        return _moved(shape, float(model3d.section_turn(params, gear_type, depth)), -float(depth))

    sections = {}

    def section(depth):
        if depth not in sections:
            sections[depth] = model3d.modified_section(params, gear_type, geometry, depth)
        return sections[depth]

    faces = [placed(occ_outline.outline_face(section(0.0)), 0.0),
             placed(occ_outline.outline_face(section(width)), width)]
    for k, loop in enumerate(section(0.0).loops):
        if _is_circle(loop):  # the bore or the rim: a cylinder
            faces.append(BRepPrimAPI_MakePrism(occ_outline.segment_edge(loop[0]),
                                               gp_Vec(0.0, 0.0, -width)).Shape())
            continue
        for depths in pieces:
            wires = [placed(occ_outline.loop_wire(section(float(y)).loops[k]), float(y)) for y in depths]
            faces.append(_side_faces(wires, label))
    return _sewn_solid(faces, label)


def placed_solid(params: GearPairParameters, gear_type: str, solid: TopoDS_Shape,
                 result: GearPairResult) -> TopoDS_Shape:
    """A gear's solid moved into mesh: gear 1 about ``(center_x, center_y)``, gear 2
    at the centre distance along +x, its face I at ``z = -axial_offset``.

    The DXF draws both sections in mesh, which is the mesh in the plane of gear 1's
    face I (``z = 0``).  A helical gear 2 with an axial offset is turned by
    :func:`model3d.section_turn` over the offset, so that its section in that
    plane is the drawn one and the pair meshes over the whole face width.
    """

    geometry = result.gear2 if gear_type == "driven" else result.gear1
    centre, turn = model3d.placement(params, gear_type, geometry.teeth, result.analysis.center_distance)
    z = model3d.face_range(params, gear_type)[0]
    turn -= float(model3d.section_turn(params, gear_type, z))
    return _moved(solid, turn, z, centre)


def pair_solids(params: GearPairParameters,
                result: Optional[GearPairResult] = None) -> List[Tuple[str, TopoDS_Shape]]:
    """``[(name, solid)]`` of both gears in their own frames."""

    result = result if result is not None else gear_core.generate_gear_pair(params)
    return [(_label(g), gear_solid(params, g, result)) for g in GEAR_TYPES]


def write_named_step(parts: Sequence[Tuple[str, TopoDS_Shape]], path: str) -> str:
    """Write the shapes to one STEP file (millimetres), each a part with its name."""

    validation.quiet()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    for name, shape in parts:
        TDataStd_Name.Set_s(tool.AddShape(shape, False), TCollection_ExtendedString(name))
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    if not writer.Transfer(doc, STEPControl_AsIs) or writer.Write(path) != IFSelect_RetDone:
        raise OSError(f"Could not write {path}.")
    return path


def write_steps(params: GearPairParameters, output_dir: str, base_name: str,
                result: Optional[GearPairResult] = None) -> List[str]:
    """Write the STEP files of a gear pair and return their paths.

    ``<base>.step`` holds both gears in mesh (parts "Gear 1" and "Gear 2");
    ``<base>_gear1.step`` and ``<base>_gear2.step`` hold one gear each in its own
    frame (axis z, face I at ``z = 0``).
    """

    result = result if result is not None else gear_core.generate_gear_pair(params)
    solids = dict(zip(GEAR_TYPES, (s for _, s in pair_solids(params, result)), strict=True))
    paths = [write_named_step([(_label(g), placed_solid(params, g, solids[g], result))
                               for g in GEAR_TYPES],
                              os.path.join(output_dir, f"{base_name}.step"))]
    for k, g in enumerate(GEAR_TYPES, 1):
        paths.append(write_named_step([(_label(g), solids[g])],
                                      os.path.join(output_dir, f"{base_name}_gear{k}.step")))
    return paths

