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
from OCP.TColStd import TColStd_HArray1OfReal  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Edge, TopoDS_Face, TopoDS_Wire  # noqa: E402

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
        # The circle from the arc's own centre and radius (angles from +x, counter-clockwise),
        # not through three points: those of a short arc are nearly in line, and the circle
        # through them drifts (a 1e-5 rad arc of radius 100 mm came out 1.6 um off).
        circle = gp_Circ(gp_Ax2(_pnt(curve.center, z), gp_Dir(0, 0, 1), gp_Dir(1, 0, 0)), float(curve.radius))
        span = curve.end_angle - curve.start_angle
        if abs(span - 2 * np.pi) < 1e-12:
            return BRepBuilderAPI_MakeEdge(GC_MakeCircle(circle).Value()).Edge()
        # The edge runs counter-clockwise from the smaller angle; flip it where the
        # segment travels the other way (seg.points runs start -> end, reversed by seg.reverse).
        low, high = sorted((float(curve.start_angle), float(curve.end_angle)))
        arc = GC_MakeArcOfCircle(circle, low, high, True)
        if not arc.IsDone():
            raise ValueError(f"The {seg.role} arc could not be made.")
        edge = BRepBuilderAPI_MakeEdge(arc.Value()).Edge()
        clockwise = (span < 0) != bool(seg.reverse)
        return TopoDS.Edge_s(edge.Reversed()) if clockwise else edge
    pts = seg.points()
    if seg.parameters is not None:
        return _spline_edge_at(seg, pts, z)
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > INTERPOLATION_TOLERANCE])
    pts = pts[keep]
    if len(pts) < 2:
        raise ValueError(f"The {seg.role} curve has fewer than two distinct points.")
    array = TColgp_HArray1OfPnt(1, len(pts))
    for i, p in enumerate(pts, 1):
        array.SetValue(i, _pnt(p, z))
    interp = GeomAPI_Interpolate(array, False, INTERPOLATION_TOLERANCE)
    interp.Load(gp_Vec(*seg.start_tangent, 0.0), gp_Vec(*seg.end_tangent, 0.0), False)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError(f"The {seg.role} curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def _spline_edge_at(seg: ProfileSegment, pts: np.ndarray, z: float) -> TopoDS_Edge:
    """The spline of ``seg`` with its vertices at ``seg.parameters`` (shared with other sections)."""

    array, params = TColgp_HArray1OfPnt(1, len(pts)), TColStd_HArray1OfReal(1, len(pts))
    for i, (p, u) in enumerate(zip(pts, seg.parameters, strict=True), 1):
        array.SetValue(i, _pnt(p, z))
        params.SetValue(i, float(u))
    interp = GeomAPI_Interpolate(array, params, False, INTERPOLATION_TOLERANCE)
    # The end tangents are derivatives by the parameter: as long as the curve is fast there.
    speed = np.hypot(*np.diff(pts, axis=0).T) / np.diff(seg.parameters)
    interp.Load(gp_Vec(*(speed[0] * np.asarray(seg.start_tangent)), 0.0),
                gp_Vec(*(speed[-1] * np.asarray(seg.end_tangent)), 0.0), False)
    interp.Perform()
    if not interp.IsDone():
        raise ValueError(f"The {seg.role} curve could not be interpolated.")
    return BRepBuilderAPI_MakeEdge(interp.Curve()).Edge()


def chain_wire(chain: Sequence[ProfileSegment], z: float = 0.0) -> TopoDS_Wire:
    """A chain of curves, open or closed, as a wire."""

    builder = BRepBuilderAPI_MakeWire()
    for seg in chain:
        builder.Add(segment_edge(seg, z))
        if not builder.IsDone():
            raise ValueError(f"The outline does not join at the {seg.role} curve.")
    return builder.Wire()


def loop_wire(loop: Sequence[ProfileSegment], z: float = 0.0) -> TopoDS_Wire:
    """A closed chain as a wire."""

    wire = chain_wire(loop, z)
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
