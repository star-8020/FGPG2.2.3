"""Files of a cycloidal reducer (:mod:`..core.cycloidal`).

* ``<base>.dxf``: the reducer with the first eccentric towards +x: layers ``DISC_1`` (``DISC_2``, ``DISC_3``),
  ``RING_PINS``, ``HOUSING`` and ``OUTPUT_PINS``;
* ``<base>_disc1.dxf`` (and the other discs that are parts of their own) and ``<base>_housing.dxf``: the parts;
* ``<base>.png``: preview; ``<base>.txt``: the report; ``<base>.json``: inputs, files and values;
* with the optional CAD layer STEP files of the reducer and of the same parts.

On request a layer ``REFERENCE`` has the pin circles, the axis and the centres of the discs.  Lengths in mm.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Tuple

import ezdxf
import numpy as np
from ezdxf import units
from ezdxf.layouts import Modelspace
from ezdxf.math import Vec3
from matplotlib.figure import Figure

from ..core import cycloidal, outline
from ..core.cycloidal import CycloidalDrive
from ..core.models import Arc, ProfileSegment
from .dxf_exporter import REFERENCE_LAYER

DISC_LAYERS = (("DISC_1", 5), ("DISC_2", 3), ("DISC_3", 6))
PIN_LAYER, HOUSING_LAYER, OUTPUT_LAYER = ("RING_PINS", 1), ("HOUSING", 7), ("OUTPUT_PINS", 30)
COLOURS = ("blue", "green", "magenta")


def _document(layers: Sequence[Tuple[str, int]]):
    doc = ezdxf.new("R2000")
    doc.units = units.MM
    for name, colour in layers:
        doc.layers.add(name, color=colour)
    return doc


def _add(msp: Modelspace, loops: Sequence[Sequence[ProfileSegment]], layer: str, place=((0.0, 0.0), 0.0)) -> None:
    (dx, dy), turn = place
    attribs = {"layer": layer}
    for loop in loops:
        for seg in loop:
            one = cycloidal.turned(seg, turn).curve if turn else seg.curve
            if isinstance(one, Arc):
                centre = (one.center[0] + dx, one.center[1] + dy)
                if one.end_angle - one.start_angle > 2 * np.pi - 1e-12:
                    msp.add_circle(centre, one.radius, dxfattribs=attribs)
                else:
                    msp.add_arc(centre, one.radius, float(np.rad2deg(one.start_angle)),
                                float(np.rad2deg(one.end_angle)), dxfattribs=attribs)
                continue
            spline = msp.add_spline(fit_points=[Vec3(x + dx, y + dy, 0) for x, y in one.vertices], dxfattribs=attribs)
            spline.dxf.start_tangent, spline.dxf.end_tangent = Vec3(*one.start_tangent, 0), Vec3(*one.end_tangent, 0)


def export_drive_dxf(drive: CycloidalDrive, path: str, include_reference: bool = False) -> str:
    """The whole reducer."""

    asked, housing = drive.asked, drive.housing_outline()
    doc = _document([*DISC_LAYERS[:asked.discs], PIN_LAYER, *([HOUSING_LAYER] if housing else []),
                     *([OUTPUT_LAYER] if asked.output_pins else []), *([REFERENCE_LAYER] if include_reference else [])])
    msp = doc.modelspace()
    for disc in range(asked.discs):
        _add(msp, drive.disc_outline(disc).loops, DISC_LAYERS[disc][0], drive.disc_place(disc))
    for centres, diameter, layer in ((drive.pin_centres(), asked.pin_diameter, PIN_LAYER[0]),
                                     (drive.output_centres(), asked.output_pin_diameter, OUTPUT_LAYER[0])):
        for x, y in centres:
            msp.add_circle((float(x), float(y)), 0.5 * diameter, dxfattribs={"layer": layer})
    if housing:
        _add(msp, housing.loops, HOUSING_LAYER[0])
    if include_reference:
        attribs = {"layer": REFERENCE_LAYER[0]}
        msp.add_circle((0, 0), drive.pin_circle_radius, dxfattribs=attribs)
        if asked.output_pins:
            msp.add_circle((0, 0), 0.5 * asked.output_circle, dxfattribs=attribs)
        msp.add_point((0, 0), dxfattribs=attribs)
        for disc in range(asked.discs):
            msp.add_point(drive.disc_place(disc)[0], dxfattribs=attribs)
    doc.saveas(path)
    return path


def export_part_dxf(loops: Sequence[Sequence[ProfileSegment]], layer: Tuple[str, int], path: str) -> str:
    """One part in its own frame."""

    doc = _document([layer])
    _add(doc.modelspace(), loops, layer[0])
    doc.saveas(path)
    return path


def export_image(drive: CycloidalDrive, path: str) -> str:
    """Preview of the reducer."""

    fig = Figure(figsize=(8, 8))  # standalone: no GUI backend or display needed
    ax = fig.add_subplot(111)
    ax.set_aspect("equal")
    ax.set_title("Fine Gear Profile Generator - Cycloidal Reducer Preview")
    ax.grid(True)

    def draw(loops, colour, place=((0.0, 0.0), 0.0)):
        (dx, dy), turn = place
        for loop in loops:
            points = np.vstack([outline.curve_points(cycloidal.turned(seg, turn), 181) for seg in loop])
            ax.plot(points[:, 0] + dx, points[:, 1] + dy, "-", linewidth=1.0, color=colour)

    for disc in reversed(range(drive.asked.discs)):
        draw(drive.disc_outline(disc).loops, COLOURS[disc], drive.disc_place(disc))
    for centres, diameter, colour in ((drive.pin_centres(), drive.asked.pin_diameter, "red"),
                                      (drive.output_centres(), drive.asked.output_pin_diameter, "darkorange")):
        for x, y in centres:
            draw([[cycloidal.circle("pin", (x, y), 0.5 * diameter)]], colour)
    housing = drive.housing_outline()
    if housing:
        draw(housing.loops, "black")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def write_drive(drive: CycloidalDrive, working_dir: str, base: str, inputs: Dict[str, object], step: bool = False,
                dxf_reference: bool = False) -> Tuple[str, Dict[str, object]]:
    """Write every file of a run; returns the report and the paths by kind.

    ``inputs`` go into the ``.json`` record, which both the GUI and ``--params`` can load again.

    Raises:
        ImportError: ``step`` without the CAD layer.
        ValueError: A solid cannot be built (without the width of a disc).
        OSError: A file cannot be written.
    """

    os.makedirs(working_dir, exist_ok=True)

    def path(ending):
        return os.path.join(working_dir, base + ending)

    paths: Dict[str, object] = {"dxf": export_drive_dxf(drive, path(".dxf"), dxf_reference)}
    for disc in drive.discs_to_make():
        paths[f"disc{disc + 1}_dxf"] = export_part_dxf(drive.disc_outline(disc).loops, DISC_LAYERS[disc],
                                                       path(f"_disc{disc + 1}.dxf"))
    housing = drive.housing_outline()
    if housing:
        paths["housing_dxf"] = export_part_dxf(housing.loops, HOUSING_LAYER, path("_housing.dxf"))
    paths["png"] = export_image(drive, path(".png"))
    if step:
        from .. import cad

        cad.require()
        from ..cad import cycloidal_solid

        paths["step"] = cycloidal_solid.write_steps(drive, working_dir, base)
    report = "\n".join(cycloidal.report_lines(drive))
    with open(path(".txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
    paths["txt"] = path(".txt")
    files: Dict[str, object] = {kind: (os.path.basename(one) if isinstance(one, str)
                                       else [os.path.basename(p) for p in one]) for kind, one in paths.items()}
    warnings: List[str] = drive.warnings
    record = {"inputs": inputs, "files": files, "cycloidal": cycloidal.drive_data(drive), "warnings": warnings,
              "notes": drive.notes}
    with open(path(".json"), "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    paths["json"] = path(".json")
    return report, paths
