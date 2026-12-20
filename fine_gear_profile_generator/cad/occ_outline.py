"""The outline chain (core.outline) as OpenCASCADE edges, wires and faces.

Arcs become exact circular edges.  Splines are interpolated through their
points with the end tangents of the chain (GeomAPI_Interpolate), so curves that
the chain marks as tangent-continuous meet tangentially in the model too.
Lengths in mm.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from . import require

require()

from OCP.BRepBuilderAPI import (BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace,  # noqa: E402
                                BRepBuilderAPI_MakeWire)
from OCP.GC import GC_MakeArcOfCircle, GC_MakeCircle  # noqa: E402
from OCP.GeomAPI import GeomAPI_Interpolate  # noqa: E402
from OCP.gp import gp_Ax2, gp_Circ, gp_Dir, gp_Pnt, gp_Vec  # noqa: E402
from OCP.TColgp import TColgp_HArray1OfPnt  # noqa: E402
from OCP.TopoDS import TopoDS_Edge, TopoDS_Face, TopoDS_Wire  # noqa: E402

from ..core.models import Arc, ProfileSegment  # noqa: E402
from ..core.outline import GearOutline  # noqa: E402

# Points closer than this (mm) are one point for the interpolation.
INTERPOLATION_TOLERANCE = 1e-9


def _pnt(p, z: float = 0.0) -> gp_Pnt:
    return gp_Pnt(float(p[0]), float(p[1]), float(z))


def segment_edge(seg: ProfileSegment, z: float = 0.0) -> TopoDS_Edge:
    """One curve of the chain as an edge in the plane ``z``."""

    curve = seg.curve
    if isinstance(curve, Arc):
        span = curve.end_angle - curve.start_angle
        if abs(span - 2 * np.pi) < 1e-12:
            circle = gp_Circ(gp_Ax2(_pnt(curve.center, z), gp_Dir(0, 0, 1)), float(curve.radius))
            return BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle).Value()).Edge()
        points = seg.points(3)
        geom = GC_MakeArcOfCircle(_pnt(points[0], z), _pnt(points[1], z), _pnt(points[2], z)).Value()
        return BRepBuilderAPI_MakeEdge(geom).Edge()
    pts = seg.points()
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > INTERPOLATION_TOLERANCE])
    pts = pts[keep]
    array = TColgp_HArray1OfPnt(1, len(pts))
    for i, p in enumerate(pts, 1):
        array.SetValue(i, _pnt(p, z))
    interp = GeomAPI_Interpolate(array, False, INTERPOLATION_TOLERANCE)
    interp.Load(gp_Vec(*seg.start_tangent, 0.0), gp_Vec(*seg.end_tangent, 0.0), False)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError(f"The {seg.role} curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def loop_wire(loop: Sequence[ProfileSegment], z: float = 0.0) -> TopoDS_Wire:
    """A closed chain as a wire."""

    builder = BRepBuilderAPI_MakeWire()
    for seg in loop:
        builder.Add(segment_edge(seg, z))
        if not builder.IsDone():
            raise ValueError(f"The outline does not join at the {seg.role} curve.")
    wire = builder.Wire()
    if not wire.Closed():
        raise ValueError("The outline is not closed.")
    return wire


def outline_face(shape: GearOutline, z: float = 0.0) -> TopoDS_Face:
    """The section as a planar face: the outer loop with its holes."""

    builder = BRepBuilderAPI_MakeFace(loop_wire(shape.outer, z), True)
    for hole in shape.holes:
        wire = loop_wire(hole, z)
        wire.Reverse()  # a hole runs the other way
        builder.Add(wire)
    if not builder.IsDone():
        raise ValueError("The section could not be made into a face.")
    return builder.Face()


def outline_edges(shape: GearOutline, z: float = 0.0) -> List[TopoDS_Edge]:
    return [segment_edge(seg, z) for loop in shape.loops for seg in loop]
