"""Files of a planetary set (:mod:`..core.planetary`).

* ``<base>.dxf``: the set in mesh, in the plane of the sun's face I, on the layers ``SUN``, ``PLANET`` and
  ``RING``, with the bores and the outside of the ring;
* ``<base>_sun.dxf``, ``<base>_planet.dxf``, ``<base>_ring.dxf``: each part alone in its own frame;
* ``<base>.png``: preview; ``<base>.txt``: the report; ``<base>.json``: inputs, files and values;
* with the optional CAD layer ``<base>.step`` (the set) and one STEP file per part.

On request a layer ``REFERENCE`` has the operating pitch circles of both meshes, the circle of the planets'
axes and the lines of centres.  Lengths in mm.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence, Tuple

import ezdxf
import numpy as np
from ezdxf import units
from matplotlib.figure import Figure

from ..core import model3d, planetary
from ..core.planetary import PARTS, PlanetarySet
from . import step_exporter
from .dxf_exporter import REFERENCE_LAYER, _render_tooth_profile

LAYERS = {"sun": ("SUN", 5), "planet": ("PLANET", 3), "ring": ("RING", 1)}
COLOURS = {"sun": "blue", "planet": "green", "ring": "red"}


def _document(layers: Sequence[Tuple[str, int]]):
    doc = ezdxf.new("R2000")
    doc.units = units.MM
    for name, colour in layers:
        doc.layers.add(name, color=colour)
    return doc


def body_radius(made: PlanetarySet, part: str) -> float:
    """Radius (mm) of the bore, or of the outside of the ring; 0 for none."""

    params, gear_type, _ = made.side(part)
    if part == "ring":
        return model3d.rim_radius(params, made.gear(part).profile)
    return 0.5 * params.bore_diameter(gear_type)


def _draw(msp, made: PlanetarySet, part: str, centre: Tuple[float, float], turn: float) -> None:
    gear, layer = made.gear(part), LAYERS[part][0]
    for i in range(gear.teeth):
        _render_tooth_profile(msp, gear.profile, layer, turn + gear.pitch_angle * i, *centre)
    radius = body_radius(made, part)
    if radius > 0:
        msp.add_circle(centre, radius, dxfattribs={"layer": layer})


def export_set_dxf(made: PlanetarySet, path: str, include_reference: bool = False) -> str:
    """The set in mesh."""

    doc = _document([LAYERS[part] for part in PARTS] + ([REFERENCE_LAYER] if include_reference else []))
    msp = doc.modelspace()
    for part in PARTS:
        for centre, turn in made.places(part):
            _draw(msp, made, part, centre, turn)
    if include_reference:
        attribs = {"layer": REFERENCE_LAYER[0]}
        zs, zp, zr = made.teeth
        a = made.centre_distance
        middle = made.places("sun")[0][0]
        msp.add_point(middle, dxfattribs=attribs)
        for radius in (a * zs / (zs + zp), a, a * zr / (zr - zp)):
            msp.add_circle(middle, radius, dxfattribs=attribs)
        for centre, _ in made.places("planet"):
            msp.add_point(centre, dxfattribs=attribs)
            msp.add_line(middle, centre, dxfattribs=attribs)
            for radius in (a * zp / (zs + zp), a * zp / (zr - zp)):   # against the sun, in the ring
                msp.add_circle(centre, radius, dxfattribs=attribs)
    doc.saveas(path)
    return path


def export_part_dxf(made: PlanetarySet, part: str, path: str) -> str:
    """One part alone, a tooth space on +x."""

    doc = _document([LAYERS[part]])
    _draw(doc.modelspace(), made, part, (0.0, 0.0), 0.0)
    doc.saveas(path)
    return path


def export_image(made: PlanetarySet, path: str) -> str:
    """Preview of the set."""

    fig = Figure(figsize=(8, 8))  # standalone: no GUI backend or display needed
    ax = fig.add_subplot(111)
    ax.set_aspect("equal")
    ax.set_title("Fine Gear Profile Generator - Planetary Set Preview")
    ax.grid(True)
    circle = np.linspace(0.0, 2 * np.pi, 361)
    for part in PARTS:
        points = planetary.outline_points(made.gear(part), 12)
        points = np.vstack([points, points[:1]])
        radius = body_radius(made, part)
        for (x, y), turn in made.places(part):
            shown = planetary._turn(points, turn)
            ax.plot(shown[:, 0] + x, shown[:, 1] + y, "-", linewidth=1.0, color=COLOURS[part])
            if radius > 0:
                ax.plot(x + radius * np.cos(circle), y + radius * np.sin(circle), "-", linewidth=1.0,
                        color=COLOURS[part])
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def write_set(made: PlanetarySet, working_dir: str, base: str, inputs: Dict[str, object], step: bool = False,
              dxf_reference: bool = False, step_tolerance: float = 0.0,
              pin_diameters: Sequence[Optional[float]] = (None, None)) -> Tuple[str, Dict[str, object]]:
    """Write every file of a run; returns the report and the paths by kind.

    ``inputs`` go into the ``.json`` record, which both the GUI and ``--params`` can load again.

    Raises:
        ImportError: ``step`` without the CAD layer.
        ValueError: A solid cannot be built (for example without a face width).
        OSError: A file cannot be written.
    """

    step_exporter.check_tolerance(step_tolerance)
    os.makedirs(working_dir, exist_ok=True)
    planetary.shape_accuracy(made)
    lines = planetary.report_lines(made, pin_diameters)

    def path(ending):
        return os.path.join(working_dir, base + ending)

    paths: Dict[str, object] = {"dxf": export_set_dxf(made, path(".dxf"), dxf_reference)}
    for part in PARTS:
        paths[f"{part}_dxf"] = export_part_dxf(made, part, path(f"_{part}.dxf"))
    paths["png"] = export_image(made, path(".png"))
    if step:
        from .. import cad

        cad.require()
        from ..cad import planetary_solid

        accuracies: List[object] = []
        paths["step"] = planetary_solid.write_steps(made, working_dir, base, step_tolerance, accuracies)
        lines += [f"STEP accuracy   : {one.line()}" for one in accuracies]
    report = "\n".join(lines)
    with open(path(".txt"), "w", encoding="utf-8") as handle:
        handle.write(report + "\n")
    paths["txt"] = path(".txt")
    found = planetary.notes_of(made)
    record = {"inputs": inputs,
              "files": {kind: (os.path.basename(one) if isinstance(one, str) else [os.path.basename(p) for p in one])
                        for kind, one in paths.items()},
              "planetary": planetary.set_data(made),
              "inspection": {part: dims.to_dict()
                             for part, dims in planetary.set_inspection(made, pin_diameters).items()},
              "warnings": made.warnings + [text for kind, text in found if kind == "Warning"],
              "notes": made.notes + [text for kind, text in found if kind != "Warning"]}
    with open(path(".json"), "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    paths["json"] = path(".json")
    return report, paths
