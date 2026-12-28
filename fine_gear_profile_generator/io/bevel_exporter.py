"""DXF and preview image of a bevel gear pair (issue #45); the views are in :mod:`core.bevel_drawing`.

The DXF holds, in rows from the top: the axial section of the pair in mesh; the
developed back cone of each gear at the heel (spiral bevel gears also at the mean
point and the toe); the normal section of each gear at the mean point, with its
chordal thickness and addendum dimensioned; the developed pitch cone of each gear with
its tooth traces.  A text above each view says what it shows.  Layers: ``BEVEL_1`` /
``BEVEL_2`` (the gears, blue and red), ``BEVEL_ROOT_1`` / ``BEVEL_ROOT_2`` (root cone
lines of the axial section), ``BEVEL_BEYOND_1`` / ``BEVEL_BEYOND_2`` (dashed: the part
of a normal section beyond a narrow face width), ``DIMENSION`` (green), ``TEXT`` and, on request,
``REFERENCE`` (axes, pitch cones, pitch circles of the developments, the chord and
centre line of the normal sections).  Units: mm.
"""

from __future__ import annotations

import math
import os
from typing import List, Sequence, Tuple, Union

import ezdxf
import numpy as np
from ezdxf import units
from ezdxf.math import Vec3
from matplotlib.figure import Figure
from scipy.interpolate import CubicSpline

from ..core import bevel_drawing
from ..core.bevel_blank import BevelGearPair, SpiralBevelPair
from ..core.bevel_drawing import Arc, Curve, Dimension, Line, View

LAYER_COLOURS = {"BEVEL_1": 5, "BEVEL_2": 1, "BEVEL_ROOT_1": 5, "BEVEL_ROOT_2": 1,
                 "BEVEL_BEYOND_1": 5, "BEVEL_BEYOND_2": 1,
                 bevel_drawing.REFERENCE_LAYER: 8, bevel_drawing.TEXT_LAYER: 7,
                 bevel_drawing.DIMENSION_LAYER: 3}
ROOT_LINETYPE = "DASHED"

Pair = Union[BevelGearPair, SpiralBevelPair]


def end_tangents(points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Tangents at both ends of the smooth curve through ``points`` (chord-length cubic), so that
    CAD does not have to estimate them."""

    d = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(d, points)
    start, end = spline(d[0], 1), spline(d[-1], 1)
    return start / np.linalg.norm(start), end / np.linalg.norm(end)


def _title_height(rows: List[List[View]]) -> float:
    widest = max(v.bounds()[2] - v.bounds()[0] for row in rows for v in row)
    return 0.015 * widest


def export_bevel_pair_to_dxf(working_dir: str, pair: Pair, filename: str, bores: Sequence[float] = (0.0, 0.0),
                             include_reference: bool = False,
                             rows: List[List[View]] = None) -> str:
    """Write the drawing of ``pair``; returns the file's path."""

    rows = rows if rows is not None else bevel_drawing.views(pair, bores)
    doc = ezdxf.new("R2000")
    doc.units = units.MM
    if ROOT_LINETYPE not in doc.linetypes:
        doc.linetypes.add(ROOT_LINETYPE, pattern=[0.75, 0.5, -0.25], description="Dashed __ __ __")
    msp = doc.modelspace()
    for name, colour in LAYER_COLOURS.items():
        if name == bevel_drawing.REFERENCE_LAYER and not include_reference:
            continue
        dashed = name.startswith("BEVEL_ROOT") or name.startswith("BEVEL_BEYOND")
        # The keyword, not dxfattribs: ezdxf's own linetype argument ("Continuous") wins over them.
        doc.layers.add(name, color=colour, linetype=ROOT_LINETYPE if dashed else "Continuous")
    height = _title_height(rows)
    for view, (dx, dy) in bevel_drawing.layout(rows):
        for layer, entities in view.layers.items():
            if layer == bevel_drawing.REFERENCE_LAYER and not include_reference:
                continue
            attribs = {"layer": layer}
            for entity in entities:
                if isinstance(entity, Curve):
                    pts = np.asarray(entity.points, dtype=float)
                    spline = msp.add_spline(fit_points=[Vec3(x + dx, y + dy, 0) for x, y in pts], dxfattribs=attribs)
                    start, end = end_tangents(pts)
                    spline.dxf.start_tangent = Vec3(float(start[0]), float(start[1]), 0)
                    spline.dxf.end_tangent = Vec3(float(end[0]), float(end[1]), 0)
                elif isinstance(entity, Arc):
                    msp.add_arc((entity.centre[0] + dx, entity.centre[1] + dy), entity.radius,
                                math.degrees(entity.start), math.degrees(entity.end), dxfattribs=attribs)
                elif isinstance(entity, Line):
                    msp.add_line((entity.start[0] + dx, entity.start[1] + dy),
                                 (entity.end[0] + dx, entity.end[1] + dy), dxfattribs=attribs)
                elif isinstance(entity, Dimension):
                    dim = msp.add_aligned_dim(p1=(entity.start[0] + dx, entity.start[1] + dy),
                                              p2=(entity.end[0] + dx, entity.end[1] + dy),
                                              distance=entity.offset, text=entity.text,
                                              override={"dimtxt": height, "dimasz": height},
                                              dxfattribs=attribs)
                    dim.render()
        x0, _, _, y1 = view.bounds()
        text = msp.add_text(view.title, height=height, dxfattribs={"layer": bevel_drawing.TEXT_LAYER})
        text.set_placement((x0 + dx, y1 + dy + height))
    path = os.path.join(working_dir, filename)
    doc.saveas(path)
    return path


def export_bevel_pair_to_image(working_dir: str, pair: Pair, filename: str, bores: Sequence[float] = (0.0, 0.0),
                               rows: List[List[View]] = None) -> str:
    """Preview of the drawing (PNG): the same views, without the texts and the reference layer."""

    rows = rows if rows is not None else bevel_drawing.views(pair, bores)
    colours = {"BEVEL_1": "tab:blue", "BEVEL_2": "tab:red", "BEVEL_ROOT_1": "tab:blue",
               "BEVEL_ROOT_2": "tab:red", "BEVEL_BEYOND_1": "tab:blue", "BEVEL_BEYOND_2": "tab:red",
               bevel_drawing.DIMENSION_LAYER: "tab:green"}
    fig = Figure(figsize=(8, 8))  # standalone: no GUI backend or display needed
    ax = fig.add_subplot()
    for view, (dx, dy) in bevel_drawing.layout(rows):
        for layer, entities in view.layers.items():
            if layer == bevel_drawing.REFERENCE_LAYER:
                continue
            style = {"color": colours.get(layer, "k"), "linewidth": 0.8}
            if layer.startswith("BEVEL_ROOT") or layer.startswith("BEVEL_BEYOND"):
                style["linestyle"] = "--"
            for entity in entities:
                if isinstance(entity, Dimension):
                    # The dimension line (the offset copy of the measured segment) and its value.
                    line = entity.points()[2:]
                    ax.plot(line[:, 0] + dx, line[:, 1] + dy, **dict(style, linewidth=0.5))
                    mid = line.mean(axis=0)
                    ax.text(mid[0] + dx, mid[1] + dy, entity.text, fontsize=5, color=style["color"],
                            ha="center", va="center")
                    continue
                pts = bevel_drawing._entity_points(entity) if not isinstance(entity, Arc) else entity.points(64)
                ax.plot(pts[:, 0] + dx, pts[:, 1] + dy, **style)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    path = os.path.join(working_dir, filename)
    fig.savefig(path, dpi=100)
    return path


def view_lines(rows: List[List[View]]) -> List[str]:
    """One line per view: what the drawing shows (for the report)."""

    return [view.title for row in rows for view in row]


def write_bevel_pair(pair: Pair, working_dir: str, base: str, bores: Sequence[float] = (0.0, 0.0),
                     step: bool = False, dxf_reference: bool = False,
                     step_tolerance: float = 0.0) -> Tuple[str, dict]:
    """Report (``<base>.txt``), drawing (``<base>.dxf``), preview (``<base>.png``) and, with
    ``step``, the solids (``<base>.step``, ``<base>_gear1.step``, ``<base>_gear2.step``).

    ``step_tolerance`` (mm, 0 for the full model) makes the STEP files lighter; the report
    then says how close they stay.

    Returns the report and the written paths by kind (``txt``, ``dxf``, ``png``, ``step``).
    """

    from ..core import bevel_report
    from . import step_exporter

    step_exporter.check_tolerance(step_tolerance)
    os.makedirs(working_dir, exist_ok=True)
    rows = bevel_drawing.views(pair, bores)
    report = bevel_report.pair_report(pair)
    report += "\nDrawing (" + base + ".dxf), views from the top:\n" + "\n".join(
        f"  {line}" for line in view_lines(rows))
    paths = {}
    paths['txt'] = os.path.join(working_dir, base + '.txt')
    with open(paths['txt'], 'w', encoding='utf-8') as handle:
        handle.write(report + "\n")
    paths['dxf'] = export_bevel_pair_to_dxf(working_dir, pair, base + '.dxf', bores, dxf_reference, rows)
    paths['png'] = export_bevel_pair_to_image(working_dir, pair, base + '.png', bores, rows)
    if step:
        if isinstance(pair, SpiralBevelPair):
            from ..cad import spiral_bevel_solid as solids
        else:
            from ..cad import bevel_solid as solids
        accuracies = []
        paths['step'] = list(solids.write_steps(pair, working_dir, base, bores, step_tolerance, accuracies))
        if accuracies:
            report += "".join(f"\nSTEP accuracy: {found.line()}" for found in accuracies)
            with open(paths['txt'], 'w', encoding='utf-8') as handle:
                handle.write(report + "\n")
    return report, paths
