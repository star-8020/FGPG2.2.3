"""The parts of a planetary set (:mod:`..core.planetary`) as solids and STEP files.

Each part is the gear solid of :mod:`.solid`, made from the pair that draws it, in its own frame (axis z,
face I at z = 0, the gear towards -z; a herringbone gear's middle plane at z = 0).  The set has the sun
about ``(center_x, center_y)`` with its face I at z = 0.  Lengths in mm.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

from . import require

require()

from OCP.TopoDS import TopoDS_Shape  # noqa: E402

from ..core.planetary import PARTS, PlanetarySet  # noqa: E402
from . import accuracy, solid as gear_solid  # noqa: E402


def part_solid(made: PlanetarySet, part: str, tolerance: float = 0.0,
               accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> TopoDS_Shape:
    """The solid of ``'sun'``, ``'planet'`` or ``'ring'`` in its own frame.

    Raises:
        ValueError: Without a face width, or when the solid cannot be built.
    """

    params, gear_type, mesh = made.side(part)
    if not params.gear_face_width(gear_type) > 0:
        raise ValueError(f"The solid of the {part} needs its face width.")
    detail = gear_solid.FULL_DETAIL
    if tolerance > 0:
        detail, found = gear_solid.detail_within(params, gear_type, made.gear(part), tolerance)
        if accuracies is not None:
            accuracies.append(accuracy.StepAccuracy(part.capitalize(), found.tolerance, found.deviation, found.full))
    return gear_solid.gear_solid(params, gear_type, mesh, detail)


def placed(made: PlanetarySet, solids: Dict[str, TopoDS_Shape]) -> List[Tuple[str, TopoDS_Shape]]:
    """``[(name, solid)]`` of the whole set."""

    out = []
    for part in PARTS:
        places = made.places(part)
        z = 0.0 if made.sun_pair.herringbone else made.face_one(part)
        for k, (centre, turn) in enumerate(places, 1):
            name = part.capitalize() + (f" {k}" if len(places) > 1 else "")
            out.append((name, gear_solid._moved(solids[part], made.solid_turn(part, turn), z, centre)))
    return out


def write_steps(made: PlanetarySet, output_dir: str, base_name: str, tolerance: float = 0.0,
                accuracies: Optional[List[accuracy.StepAccuracy]] = None) -> List[str]:
    """Write ``<base>.step`` (the set) and ``<base>_sun.step``, ``_planet.step``, ``_ring.step``."""

    solids = {part: part_solid(made, part, tolerance, accuracies) for part in PARTS}
    full = not tolerance > 0
    paths = [gear_solid.write_named_step(placed(made, solids), os.path.join(output_dir, base_name + ".step"), full)]
    for part in PARTS:
        paths.append(gear_solid.write_named_step([(part.capitalize(), solids[part])],
                                                 os.path.join(output_dir, f"{base_name}_{part}.step"), full))
    return paths
