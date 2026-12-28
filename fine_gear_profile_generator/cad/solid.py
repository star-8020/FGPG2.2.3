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
  modifications (the ends of the end reliefs, and where the start line of a triangular
  end relief leaves the flank).  The solid's sections lie within
  about 0.01 um of the true ones.  The modified sections share the knots of their
  splines (:func:`core.outline.with_common_parameters`), which keeps the surfaces small.
* A bore (external gear) or the rim (internal gear) is a loop of the same
  section, so the solid is built in one piece: the end faces at faces I and II
  and the side faces of every loop, sewn together (no boolean operations).
* A herringbone gear (:func:`core.model3d.herringbone_depth`) is symmetric by
  construction: its face I half is lofted the same way, in pieces split at the
  ends of the rounded middle zone (more sections there, ``ROUND_SECTIONS``), and
  mirrored about the middle plane; the piece through the rounded middle is lofted
  over mirrored stations.  Its own frame has the middle plane at z = 0,
  face I at z = B/2 (see :func:`_herringbone_solid`).

Lengths in mm.  STEP files are written in millimetres.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from itertools import pairwise
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import require

require()

from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing,  # noqa: E402
                                BRepBuilderAPI_Transform)
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism  # noqa: E402
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Pnt, gp_Trsf, gp_Vec  # noqa: E402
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

from ..core import gear_core, model3d, outline  # noqa: E402
from ..core.models import Arc, GearPairParameters, GearPairResult, ProfileSegment  # noqa: E402
from . import accuracy, occ_outline, validation  # noqa: E402

# Largest turn (rad) between two lofted sections of a helical gear, and the least
# number of sections.
SECTION_TURN_STEP = math.radians(5.0)
MIN_SECTIONS = 5
# Least number of sections over each side of a herringbone gear's rounded middle zone.
ROUND_SECTIONS = 9
# Least facewidth (mm) of a piece that ends at the start line of a triangular end relief.
LEAST_PIECE = 0.01
# Pieces narrower than this (x m_n) next to it are lofted through three sections.
NARROW_PIECE = 0.2
# Gap (mm) up to which the faces of a solid are sewn together.
SEWING_TOLERANCE = 1e-6


@dataclass(frozen=True)
class Detail:
    """How finely a gear is modelled: the default is the full model.

    ``profile_tolerance``: largest error (mm) of the curves of a section drawn with fewer
    points (:func:`outline.with_fewer_points`); 0 keeps the points of the drawn tooth."""

    profile_tolerance: float = 0.0
    turn_step: float = SECTION_TURN_STEP
    round_sections: int = ROUND_SECTIONS


FULL_DETAIL = Detail()
# Lighter models for a STEP tolerance, coarsest first: the part of the tolerance given to the
# profile and to the turn between sections, and the sections of a rounded herringbone middle.
LIGHTER = ((0.8, MIN_SECTIONS), (0.5, 7), (0.25, ROUND_SECTIONS), (0.1, ROUND_SECTIONS))
MAX_TURN_STEP = math.radians(25.0)

GEAR_TYPES = ("driver", "driven")
PART_NAMES = {"driver": "Gear 1", "driven": "Gear 2"}


def _label(gear_type: str) -> str:
    return PART_NAMES["driven" if gear_type == "driven" else "driver"]


def lighter_detail(level: int, tolerance: float, tip_radius: float) -> Detail:
    """The model of ``LIGHTER[level]`` for a STEP tolerance (mm); beyond the last one the full
    model.  Between sections ``h`` rad apart a loft leaves the helix by up to ``5 r h^4 / 384``."""

    if level >= len(LIGHTER):
        return FULL_DETAIL
    part, round_sections = LIGHTER[level]
    step = (384 * part * tolerance / (5 * tip_radius)) ** 0.25
    return Detail(profile_tolerance=part * tolerance,
                  turn_step=min(MAX_TURN_STEP, max(SECTION_TURN_STEP, step)), round_sections=round_sections)


def section_pieces(params: GearPairParameters, gear_type: str, detail: Detail = FULL_DETAIL,
                   geometry=None) -> List[np.ndarray]:
    """Depths (mm from face I) of the sections a gear is lofted through, piece by piece.

    The face width is split where a flank line modification has a kink (the ends
    of the end reliefs), and each piece is lofted on its own; a triangular end relief
    needs the gear's ``geometry`` for that (:func:`model3d.triangular_breaks`).  Only the two faces
    for a spur gear without flank line modifications; otherwise enough sections
    that the turn between two of them is at most ``SECTION_TURN_STEP``, and at
    least ``MIN_SECTIONS`` in a piece.
    """

    width = params.gear_face_width(gear_type)
    modified = model3d.has_flank_line_modifications(params, gear_type)
    turn = abs(float(model3d.helix_turn(params, gear_type, width)))
    if turn == 0.0 and not modified:
        return [np.array([0.0, width])]
    herringbone = model3d.herringbone_breaks(params, gear_type)
    edges = sorted(set([0.0] + model3d.modification_breaks(params, gear_type) + herringbone + [width]))
    starts = [] if geometry is None else model3d.triangular_breaks(params, gear_type, geometry.profile)
    for depth in starts:
        if min(abs(depth - edge) for edge in edges) > LEAST_PIECE:
            edges = sorted([*edges, depth])
    gap = (herringbone[0], herringbone[1]) if params.herringbone and params.herringbone_gap else None
    rounding = float(params.herringbone_round) if params.herringbone and not gap else 0.0
    middle = 0.5 * width
    pieces = []
    for start, end in pairwise(edges):
        if gap is not None and abs(start - gap[0]) < 1e-12 and abs(end - gap[1]) < 1e-12:
            continue  # the gap: no teeth
        piece_turn = abs(float(np.diff(model3d.section_turn(params, gear_type, [start, end]))[0]))
        # Three do in the narrow pieces where a start line of a triangular end relief leaves the flank.
        least = 3 if starts and end - start < NARROW_PIECE * params.module else MIN_SECTIONS
        count = max(least, math.ceil(piece_turn / detail.turn_step) + 1)
        if rounding and abs(start - middle) < rounding + 1e-12 and abs(end - middle) < rounding + 1e-12:
            count = max(count, detail.round_sections)
        pieces.append(np.linspace(start, end, count))
    return pieces


def section_depths(params: GearPairParameters, gear_type: str, geometry=None) -> np.ndarray:
    """All the depths of :func:`section_pieces`, each once."""

    pieces = section_pieces(params, gear_type, geometry=geometry)
    return np.concatenate([pieces[0]] + [p[1:] for p in pieces[1:]])


def _moved(shape: TopoDS_Shape, turn: float = 0.0, z: float = 0.0,
           centre: Tuple[float, float] = (0.0, 0.0)) -> TopoDS_Shape:
    """``shape`` turned by ``turn`` (rad) about the z axis, then moved by ``(centre, z)``."""

    rotation, shift = gp_Trsf(), gp_Trsf()
    rotation.SetRotation(gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)), float(turn))
    shift.SetTranslation(gp_Vec(float(centre[0]), float(centre[1]), float(z)))
    return BRepBuilderAPI_Transform(shape, shift.Multiplied(rotation), True).Shape()


def _sections(params: GearPairParameters, gear_type: str, geometry, depths,
              detail: Detail = FULL_DETAIL) -> Dict[float, outline.GearOutline]:
    """The gear's section at each depth (:func:`model3d.modified_section`), with the same knots
    in the splines of all of them (:func:`outline.with_common_parameters`), and with fewer
    points for a lighter model."""

    keys = sorted({float(depth) for depth in depths})
    shapes = [model3d.modified_section(params, gear_type, geometry, depth) for depth in keys]
    if detail.profile_tolerance > 0:
        shapes, _ = outline.with_fewer_points(shapes, abs(int(geometry.teeth)), detail.profile_tolerance)
    elif model3d.has_flank_line_modifications(params, gear_type):
        shapes = outline.with_common_parameters(shapes)
    return dict(zip(keys, shapes, strict=True))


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


def _is_swept(pieces: Sequence[np.ndarray]) -> bool:
    """A spur gear without flank line modifications: one straight sweep."""

    return len(pieces) == 1 and len(pieces[0]) == 2


def _loft_depths(params: GearPairParameters, gear_type: str, detail: Detail, geometry=None) -> List[np.ndarray]:
    """The depths of each loft of the gear: its pieces, for a rounded herringbone middle the
    two next to the middle plane as one."""

    pieces = section_pieces(params, gear_type, detail, geometry)
    if not (params.herringbone and params.herringbone_round and not params.herringbone_gap):
        return pieces
    middle = 0.5 * params.gear_face_width(gear_type)
    k = next(i for i, piece in enumerate(pieces) if abs(piece[-1] - middle) < 1e-9)
    return pieces[:k] + [np.concatenate([pieces[k], pieces[k + 1][1:]])] + pieces[k + 2:]


def tooth_deviation(params: GearPairParameters, gear_type: str, geometry, detail: Detail) -> float:
    """Largest distance found between one lofted tooth and the full model's sections (mm);
    see :mod:`.accuracy`."""

    depths = _loft_depths(params, gear_type, detail, geometry)
    teeth = abs(int(geometry.teeth))
    if _is_swept(depths):
        shape = model3d.section_outline(params, gear_type, geometry)
        return 0.0 if detail == FULL_DETAIL else outline.with_fewer_points(
            [shape], teeth, detail.profile_tolerance, keep_arcs=True)[1]

    def pitch(shape: outline.GearOutline) -> List[ProfileSegment]:
        loop = max(shape.loops, key=len)
        return loop[:len(loop) // teeth]

    def turn(depth: float) -> float:
        return float(model3d.section_turn(params, gear_type, depth))

    sections = _sections(params, gear_type, geometry, np.concatenate(depths), detail)
    worst = 0.0
    for piece in depths:
        wires = [_moved(occ_outline.chain_wire(pitch(sections[float(y)])), turn(float(y)), -float(y)) for y in piece]
        for grid in accuracy.isolines(_side_faces(wires, _label(gear_type)), len(piece) - 1):
            depth = float(np.clip(-grid[..., 2].mean(), 0.0, piece[-1]))
            c, s = math.cos(turn(depth)), math.sin(turn(depth))
            points = grid.reshape(-1, 3)[:, :2] @ np.array([[c, -s], [s, c]])
            exact = pitch(model3d.modified_section(params, gear_type, geometry, depth))
            lines = [outline.curve_points(seg, accuracy.EXACT_POINTS) for seg in exact]
            worst = max(worst, float(np.min([accuracy.polyline_distance(points, line) for line in lines],
                                            axis=0).max()))
    return worst


def detail_within(params: GearPairParameters, gear_type: str, geometry,
                  tolerance: float) -> Tuple[Detail, accuracy.StepAccuracy]:
    """The lightest model whose teeth stay within ``tolerance`` (mm) of the full model."""

    radius = max(model3d._outline_radii(geometry.profile))
    level, found = accuracy.coarsest(
        _label(gear_type), tolerance, len(LIGHTER) + 1,
        lambda k: tooth_deviation(params, gear_type, geometry, lighter_detail(k, tolerance, radius)))
    return lighter_detail(level, tolerance, radius), found


def gear_solid(params: GearPairParameters, gear_type: str, result: Optional[GearPairResult] = None,
               detail: Detail = FULL_DETAIL) -> TopoDS_Shape:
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
    if params.herringbone:
        return _herringbone_solid(params, gear_type, geometry, label, detail)
    pieces = section_pieces(params, gear_type, detail, geometry)
    width = float(pieces[-1][-1])
    if _is_swept(pieces):
        shape = model3d.section_outline(params, gear_type, geometry)
        if detail.profile_tolerance > 0:
            (shape,), _ = outline.with_fewer_points([shape], abs(int(geometry.teeth)), detail.profile_tolerance,
                                                    keep_arcs=True)
        face_one = occ_outline.outline_face(shape)
        return BRepPrimAPI_MakePrism(face_one, gp_Vec(0.0, 0.0, -width)).Shape()

    def placed(shape, depth):
        return _moved(shape, float(model3d.section_turn(params, gear_type, depth)), -float(depth))

    sections = _sections(params, gear_type, geometry, np.concatenate(pieces), detail)

    def section(depth):
        return sections[float(depth)]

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


def _herringbone_solid(params: GearPairParameters, gear_type: str, geometry, label: str,
                       detail: Detail = FULL_DETAIL) -> TopoDS_Shape:
    """A herringbone gear's solid, symmetric by construction about its middle plane z = 0
    (face I at z = B/2, face II at z = -B/2): the faces of the face I half (end face I,
    lofted teeth, bore or rim, and half the gap), the same faces mirrored about z = 0,
    sewn into one solid.

    With a rounded middle the teeth's faces next to the middle plane are one loft through
    it, over stations mirrored about it (the same sections at y and B - y), so the flank
    is smooth there and symmetric as the stations are; the rest is mirrored.  With a sharp
    middle the mirrored faces meet the half's at the apex; a gap's bottom cylinder is
    split at the middle plane.
    """

    width = params.gear_face_width(gear_type)
    middle = 0.5 * width
    pieces = [p for p in section_pieces(params, gear_type, detail, geometry) if p[-1] <= middle + 1e-9]

    def placed(shape, depth):
        return _moved(shape, float(model3d.section_turn(params, gear_type, depth)), middle - float(depth))

    # A rounded middle: the piece next to the middle plane is lofted on through it, over
    # stations mirrored about it, so the flank has no seam in the middle plane.
    across = bool(params.herringbone_round) and not params.herringbone_gap
    whole = []
    if across:
        inner = pieces.pop()
        whole_depths = np.concatenate([inner, width - inner[-2::-1]])
    sections = _sections(params, gear_type, geometry,
                         np.concatenate(pieces + ([whole_depths] if across else [])), detail)

    def section(depth):
        return sections[float(depth)]

    half = [placed(occ_outline.outline_face(section(0.0)), 0.0)]
    for k, loop in enumerate(section(0.0).loops):
        if _is_circle(loop):  # the bore or the rim, from face I to the middle plane
            half.append(_moved(BRepPrimAPI_MakePrism(occ_outline.segment_edge(loop[0]),
                                                     gp_Vec(0.0, 0.0, -middle)).Shape(), 0.0, middle))
            continue
        for depths in pieces:
            wires = [placed(occ_outline.loop_wire(section(float(y)).loops[k]), float(y)) for y in depths]
            half.append(_side_faces(wires, label))
        if across:
            wires = [placed(occ_outline.loop_wire(section(float(y)).loops[k]), float(y)) for y in whole_depths]
            whole.append(_side_faces(wires, label))
        if params.herringbone_gap:
            half += _gap_faces(params, gear_type, geometry, section(float(pieces[-1][-1])).loops[k],
                               float(pieces[-1][-1]), middle, placed, label)
    mirror = gp_Trsf()
    mirror.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(0, 0, 1)))
    faces = half + [BRepBuilderAPI_Transform(face, mirror, True).Shape() for face in half] + whole
    return _sewn_solid(faces, label)


def _gap_faces(params: GearPairParameters, gear_type: str, geometry, teeth: Sequence[ProfileSegment],
               start: float, middle: float, placed, label: str) -> List[TopoDS_Shape]:
    """The faces of the face I half of a herringbone gear's gap: the ring face at its
    face I end, between the tooth loop and the gap's bottom circle, and the bottom
    cylinder from there to the middle plane."""

    profile = geometry.profile
    radius = model3d.groove_radius(params, profile)
    if profile.internal:
        rim = model3d.rim_radius(params, profile)
        if not radius < rim:
            raise ValueError(f"The herringbone gap of {label.lower()} reaches its rim "
                             f"(gap bottom diameter {2 * radius:.4f} mm, rim diameter {2 * rim:.4f} mm).")
    else:
        bore = 0.5 * params.bore_diameter(gear_type)
        if not radius > bore:
            raise ValueError(f"The herringbone gap of {label.lower()} reaches its bore "
                             f"(gap bottom diameter {2 * radius:.4f} mm, bore diameter {2 * bore:.4f} mm).")
    circle = model3d._circle('gap', radius)
    ring = (outline.GearOutline(outer=[circle], holes=[list(teeth)]) if profile.internal
            else outline.GearOutline(outer=list(teeth), holes=[[circle]]))
    return [placed(occ_outline.outline_face(ring), start),
            _moved(BRepPrimAPI_MakePrism(occ_outline.segment_edge(circle),
                                         gp_Vec(0.0, 0.0, -(middle - start))).Shape(), 0.0, middle - start)]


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
    # The face I half of a herringbone gear is the plain helix: carry it on to gear 1's face I.
    turn -= float(model3d.helix_turn(params, gear_type, z))
    # Herringbone gears: both middle planes at z = 0 (each gear's own frame has its middle there).
    return _moved(solid, turn, 0.0 if params.herringbone else z, centre)


def pair_solids(params: GearPairParameters, result: Optional[GearPairResult] = None,
                details: Optional[Dict[str, Detail]] = None) -> List[Tuple[str, TopoDS_Shape]]:
    """``[(name, solid)]`` of both gears in their own frames."""

    result = result if result is not None else gear_core.generate_gear_pair(params)
    return [(_label(g), gear_solid(params, g, result, (details or {}).get(g, FULL_DETAIL))) for g in GEAR_TYPES]


def write_named_step(parts: Sequence[Tuple[str, TopoDS_Shape]], path: str, surface_curves: bool = True) -> str:
    """Write the shapes to one STEP file (millimetres), each a part with its name.

    ``surface_curves=False`` leaves out the copies of the edges in the parameters of their
    faces (the edges and faces themselves stay); CAD works them out again when it reads the file."""

    validation.quiet()
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    tool = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    for name, shape in parts:
        TDataStd_Name.Set_s(tool.AddShape(shape, False), TCollection_ExtendedString(name))
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPCAFControl_Writer()
    writer.SetNameMode(True)
    before = Interface_Static.IVal_s("write.surfacecurve.mode")
    if not surface_curves:
        Interface_Static.SetIVal_s("write.surfacecurve.mode", 0)
    try:
        if not writer.Transfer(doc, STEPControl_AsIs) or writer.Write(path) != IFSelect_RetDone:
            raise OSError(f"Could not write {path}.")
    finally:  # the setting is OpenCASCADE's own, for every later file
        Interface_Static.SetIVal_s("write.surfacecurve.mode", before)
    return path


def write_steps(params: GearPairParameters, output_dir: str, base_name: str,
                result: Optional[GearPairResult] = None, tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[str]:
    """Write the STEP files of a gear pair and return their paths.

    With a ``tolerance`` (mm) the models are lighter (:func:`detail_within`), and what they
    keep is added to ``accuracies``.

    ``<base>.step`` holds both gears in mesh (parts "Gear 1" and "Gear 2");
    ``<base>_gear1.step`` and ``<base>_gear2.step`` hold one gear each in its own
    frame (axis z, face I at ``z = 0``).
    """

    result = result if result is not None else gear_core.generate_gear_pair(params)
    details = {}
    if tolerance > 0:
        for g, geometry in zip(GEAR_TYPES, (result.gear1, result.gear2), strict=True):
            check_inputs(params, g)
            details[g], found = detail_within(params, g, geometry, tolerance)
            if accuracies is not None:
                accuracies.append(found)
    solids = dict(zip(GEAR_TYPES, (s for _, s in pair_solids(params, result, details)), strict=True))
    full = not tolerance > 0
    paths = [write_named_step([(_label(g), placed_solid(params, g, solids[g], result))
                               for g in GEAR_TYPES],
                              os.path.join(output_dir, f"{base_name}.step"), full)]
    for k, g in enumerate(GEAR_TYPES, 1):
        paths.append(write_named_step([(_label(g), solids[g])],
                                      os.path.join(output_dir, f"{base_name}_gear{k}.step"), full))
    return paths

