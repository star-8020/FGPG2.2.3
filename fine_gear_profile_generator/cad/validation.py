"""Checks of a CAD shape: validity, size and STEP round trips (lengths in mm)."""

from __future__ import annotations

import os
import tempfile
from functools import cached_property
from typing import Tuple

from . import require

require()

from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.BRepGProp import BRepGProp  # noqa: E402
from OCP.GProp import GProp_GProps  # noqa: E402
from OCP.IFSelect import IFSelect_RetDone  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.Message import Message, Message_Gravity  # noqa: E402
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Reader, STEPControl_Writer  # noqa: E402
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS_Shape  # noqa: E402


def _count(shape: TopoDS_Shape, kind) -> int:
    explorer, n = TopExp_Explorer(shape, kind), 0
    while explorer.More():
        n += 1
        explorer.Next()
    return n


class ShapeReport:
    """What :func:`check_shape` found.  Each value is computed when first read: on a gear
    solid the area and the bounds take several seconds each."""

    def __init__(self, shape: TopoDS_Shape):
        self._shape = shape

    @cached_property
    def valid(self) -> bool:
        return BRepCheck_Analyzer(self._shape).IsValid()

    @cached_property
    def solids(self) -> int:
        return _count(self._shape, TopAbs_SOLID)

    @cached_property
    def faces(self) -> int:
        return _count(self._shape, TopAbs_FACE)

    @cached_property
    def volume(self) -> float:
        properties = GProp_GProps()
        BRepGProp.VolumeProperties_s(self._shape, properties)
        return float(properties.Mass())

    @cached_property
    def area(self) -> float:
        properties = GProp_GProps()
        BRepGProp.SurfaceProperties_s(self._shape, properties)
        return float(properties.Mass())

    @cached_property
    def bounds(self) -> Tuple[float, float, float, float, float, float]:
        """``(xmin, ymin, zmin, xmax, ymax, zmax)``."""
        box = Bnd_Box()
        BRepBndLib.AddOptimal_s(self._shape, box, False, False)
        return (0.0,) * 6 if box.IsVoid() else tuple(float(v) for v in box.Get())


def check_shape(shape: TopoDS_Shape) -> ShapeReport:
    """Validity (BRepCheck), number of solids and faces, volume, area and bounds
    (all 0 for an empty shape).

    Volume and area come from OpenCASCADE's default integration, which is good to
    about 1e-5 (relative) on lofted and swept B-spline faces.
    """

    return ShapeReport(shape)


def quiet() -> None:
    """Keep OpenCASCADE's transfer statistics off the console (failures still show)."""

    printers = Message.DefaultMessenger_s().Printers()
    for i in range(1, printers.Length() + 1):
        printers.Value(i).SetTraceLevel(Message_Gravity.Message_Fail)


def write_step(shape: TopoDS_Shape, path: str) -> str:
    """Write ``shape`` to a STEP file in millimetres."""

    quiet()
    Interface_Static.SetCVal_s("write.step.unit", "MM")
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(path) != IFSelect_RetDone:
        raise OSError(f"Could not write {path}.")
    return path


def read_step(path: str) -> TopoDS_Shape:
    """Read a STEP file into one shape, in millimetres."""

    Interface_Static.SetCVal_s("xstep.cascade.unit", "MM")
    reader = STEPControl_Reader()
    if reader.ReadFile(path) != IFSelect_RetDone:
        raise OSError(f"Could not read {path}.")
    reader.TransferRoots()
    return reader.OneShape()


def step_unit(path: str) -> str:
    """The length unit named in a STEP file's header data (``MILLI`` metre expected)."""

    with open(path, encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    return "mm" if ".MILLI." in text and ".METRE." in text else "other"


def step_round_trip(shape: TopoDS_Shape) -> Tuple[ShapeReport, ShapeReport, str]:
    """Reports of ``shape`` and of the shape read back from a STEP file written from it,
    and the unit the file declares."""

    with tempfile.TemporaryDirectory() as tmp:
        path = write_step(shape, os.path.join(tmp, "shape.step"))
        return check_shape(shape), check_shape(read_step(path)), step_unit(path)
