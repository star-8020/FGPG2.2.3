"""The parts of a cycloidal reducer (:mod:`..core.cycloidal`) as solids and STEP files.

Every part is a section drawn along the axis: the lobes as splines within the shape tolerance, everything
else exact circles and cylinders.  Faces at z = 0, the parts towards -z; lengths in mm.
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

from . import require

require()

from OCP.BRepPrimAPI import BRepPrimAPI_MakePrism  # noqa: E402
from OCP.gp import gp_Vec  # noqa: E402
from OCP.TopoDS import TopoDS_Shape  # noqa: E402

from ..core.cycloidal import CycloidalDrive, circle  # noqa: E402
from ..core.outline import GearOutline  # noqa: E402
from . import occ_outline  # noqa: E402
from .solid import _moved, write_named_step  # noqa: E402


def _prism(shape: GearOutline, length: float) -> TopoDS_Shape:
    if not length > 0:
        raise ValueError("The solids of a cycloidal reducer need the width of a disc.")
    return BRepPrimAPI_MakePrism(occ_outline.outline_face(shape), gp_Vec(0.0, 0.0, -float(length))).Shape()


def disc_solid(drive: CycloidalDrive, disc: int = 0) -> TopoDS_Shape:
    """A disc in its own frame."""

    return _prism(drive.disc_outline(disc), drive.asked.disc_width)


def pin_solid(drive: CycloidalDrive, diameter: float, bore: Optional[float] = None,
              length: Optional[float] = None) -> TopoDS_Shape:
    """A ring pin or an output pin about the z axis, as long as the stack of discs unless ``length`` is given."""

    holes = [] if bore is None else [[circle("bore", (0.0, 0.0), 0.5 * float(bore))]]
    return _prism(GearOutline(outer=[circle("pin", (0.0, 0.0), 0.5 * float(diameter))], holes=holes),
                  drive.stack_width if length is None else length)


def drive_solids(drive: CycloidalDrive) -> List[Tuple[str, TopoDS_Shape]]:
    """``[(name, solid)]`` of the whole reducer, the first eccentric towards +x."""

    asked = drive.asked
    out = []
    for disc in range(asked.discs):
        centre, turn = drive.disc_place(disc)
        out.append((f"Disc {disc + 1}", _moved(disc_solid(drive, disc), turn,
                                               -disc * (asked.disc_width + asked.disc_gap), centre)))
    if drive.seat_clearance and asked.discs > 1:       # each disc presses pins of its own back
        pin = pin_solid(drive, asked.pin_diameter, asked.pin_bore, asked.disc_width)
        out += [(f"Ring pin {k} of disc {disc + 1}", _moved(pin, 0.0, -disc * (asked.disc_width + asked.disc_gap),
                                                            (float(x), float(y))))
                for disc in range(asked.discs) for k, (x, y) in enumerate(drive.pin_centres(disc), 1)]
    else:
        pin = pin_solid(drive, asked.pin_diameter, asked.pin_bore)
        out += [(f"Ring pin {k}", _moved(pin, 0.0, 0.0, (float(x), float(y))))
                for k, (x, y) in enumerate(drive.pin_centres(), 1)]
    housing = drive.housing_outline()
    if housing is not None:
        out.append(("Housing", _prism(housing, drive.stack_width)))
    if asked.output_pins:
        pin = pin_solid(drive, asked.output_pin_diameter)
        out += [(f"Output pin {k}", _moved(pin, 0.0, 0.0, (float(x), float(y))))
                for k, (x, y) in enumerate(drive.output_centres(), 1)]
    return out


def write_steps(drive: CycloidalDrive, output_dir: str, base_name: str) -> List[str]:
    """Write ``<base>.step`` (the reducer), ``<base>_disc1.step`` (and the other discs that are parts of their
    own) and ``<base>_housing.step``."""

    def path(ending):
        return os.path.join(output_dir, base_name + ending)

    paths = [write_named_step(drive_solids(drive), path(".step"))]
    for disc in drive.discs_to_make():
        paths.append(write_named_step([(f"Disc {disc + 1}", disc_solid(drive, disc))], path(f"_disc{disc + 1}.step")))
    housing = drive.housing_outline()
    if housing is not None:
        paths.append(write_named_step([("Housing", _prism(housing, drive.stack_width))], path("_housing.step")))
    return paths
