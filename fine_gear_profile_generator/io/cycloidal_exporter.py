"""Files of a cycloidal reducer (:mod:`..core.cycloidal`).

* ``<base>.dxf``: the reducer with the first eccentric towards +x: layers ``DISC_1`` (``DISC_2``, ``DISC_3``),
  ``RING_PINS``, ``HOUSING`` and ``OUTPUT_PINS``;
* ``<base>_disc1.dxf`` (and the other discs that are parts of their own) and ``<base>_housing.dxf``: the parts;
* with a torque ``<base>_load.png`` and ``<base>_load.csv``: clearance, force and pressure along a lobe;
* with the tolerances asked for ``<base>_tolerance.png`` and ``<base>_tolerance.csv``, the band of the discs' edge by place on a lobe,
  and ``<base>_disc1_limits.dxf``: the edge at its limits outwards (``LIMIT_OUT``) and inwards (``LIMIT_IN``) and in the middle of the
  band (``LIMIT_MIDDLE``), with the disc itself;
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

from ..core import cycloidal, cycloidal_tolerance, outline
from ..core.cycloidal import CycloidalDrive
from ..core.models import Arc, ProfileSegment
from .dxf_exporter import REFERENCE_LAYER

DISC_LAYERS = (("DISC_1", 5), ("DISC_2", 3), ("DISC_3", 6))
PIN_LAYER, HOUSING_LAYER, OUTPUT_LAYER = ("RING_PINS", 1), ("HOUSING", 7), ("OUTPUT_PINS", 30)
COLOURS = ("blue", "green", "magenta")
LIMIT_LAYERS = (("LIMIT_OUT", 1, 1), ("LIMIT_IN", 4, -1), ("LIMIT_MIDDLE", 3, 0))        # name, colour, side
LOAD_COLOURS = ("#257de0", "#f47230")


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
            if asked.pin_bore is not None and layer == PIN_LAYER[0]:
                msp.add_circle((float(x), float(y)), 0.5 * asked.pin_bore, dxfattribs={"layer": layer})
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
            if drive.asked.pin_bore is not None and colour == "red":
                draw([[cycloidal.circle("bore", (x, y), 0.5 * drive.asked.pin_bore)]], colour)
    housing = drive.housing_outline()
    if housing:
        draw(housing.loops, "black")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def _by_place(load, values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Values of all positions along a lobe: degrees of psi, rising, and the values."""

    order = np.argsort(load.psi, axis=None, kind="stable")
    return np.rad2deg(load.psi.ravel()[order]), values.ravel()[order]


def export_load_csv(drive: CycloidalDrive, path: str) -> str:
    """Every pin in every position calculated, by its place on a lobe (0: valley, +/-180: tip)."""

    load, plain = drive.load, drive.load_theoretical
    psi = load.psi
    columns = [_by_place(load, v)[1] for v in (psi * 180 / np.pi, load.gap * 1000, load.force, load.pressure, plain.force,
                                               plain.pressure)]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write("psi_deg,clearance_um,force_N,pressure_MPa,theoretical_force_N,theoretical_pressure_MPa\n")
        handle.writelines(",".join(f"{v:.4f}" for v in row) + "\n" for row in zip(*columns, strict=True))
    return path


def export_load_image(drive: CycloidalDrive, path: str) -> str:
    """Clearance, force and pressure along a lobe, beside the theoretical profile without clearance."""

    fig = Figure(figsize=(8, 8.5))
    axes = fig.subplots(3, 1, sharex=True)
    shown = ((drive.load, LOAD_COLOURS[0], "this disc"), (drive.load_theoretical, LOAD_COLOURS[1],
                                                         "theoretical profile, no clearance"))
    for ax, name, unit in zip(axes, ("gap", "force", "pressure"), (1000.0, 1.0, 1.0), strict=True):
        for load, colour, label in shown:
            psi, value = _by_place(load, getattr(load, name))
            if drive.asked.pin_error:
                ax.plot(psi, unit * value, ".", markersize=2, color=colour, label=label)
            else:
                ax.plot(psi, unit * value, "-", linewidth=2, color=colour, label=label)
        ax.grid(True, color="#e4e4e4", linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    for ax, text in zip(axes, ("Clearance (um)", "Force on a pin (N)", "Contact pressure (MPa)"), strict=True):
        ax.set_title(text, loc="left", fontsize=10)
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.6, 1.0), fontsize=9, frameon=False, markerscale=4)
    axes[2].set_xlabel("Place on the lobe, psi (deg): 0 valley, 180 tip")
    axes[2].set_xticks(range(-180, 181, 45))
    fig.suptitle(f"Loaded contact at {drive.asked.torque:g} N m", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    return path


def export_limits_dxf(drive: CycloidalDrive, disc: int, path: str) -> str:
    """A disc in its own frame with its edge at the limits of the band."""

    doc = _document([DISC_LAYERS[disc], *(layer[:2] for layer in LIMIT_LAYERS)])
    msp = doc.modelspace()
    _add(msp, drive.disc_outline(disc).loops, DISC_LAYERS[disc][0])
    for name, _, side in LIMIT_LAYERS:
        _add(msp, [drive.limit_outline(disc, side)], name)
    doc.saveas(path)
    return path


def export_tolerance_csv(drive: CycloidalDrive, path: str) -> str:
    """The band of the discs' edge by place on a lobe, in um, outwards positive."""

    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(",".join(cycloidal.TOLERANCE_COLUMNS) + "\n")
        handle.writelines(",".join(f"{v:.3f}" for v in row) + "\n" for row in cycloidal.tolerance_rows(drive))
    return path


def export_tolerance_image(drive: CycloidalDrive, path: str) -> str:
    """The same as a graph."""

    found = drive.tolerances
    band, psi = found.band, np.linspace(0, np.pi, 361)
    fig = Figure(figsize=(8, 5))
    ax = fig.subplots()
    high, low = 1e3 * band.edge(1)(psi), 1e3 * band.edge(-1)(psi)
    ax.fill_between(np.rad2deg(psi), low, high, color=LOAD_COLOURS[0], alpha=0.18, linewidth=0)
    for line in (high, low):
        ax.plot(np.rad2deg(psi), line, "-", linewidth=2, color=LOAD_COLOURS[0],
                label="all places off at once, at random" if line is high else None)
    for side, sign in enumerate((1, -1)):
        ax.plot(np.rad2deg(band.psi), sign * 1e3 * band.alone[side], "--", linewidth=1.5, color=LOAD_COLOURS[1],
                label="one place off alike on every lobe (20: or more)" if not side else None)
    for sign in (1, -1):
        ax.axhline(sign * 1e3 * found.even, linestyle=":", linewidth=1.5, color="#555555",
                   label=f"the same everywhere, +/-{1e3 * found.even:.1f} um" if sign > 0 else None)
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.grid(True, color="#e4e4e4", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    places = np.arange(0, 181, 15)
    ax.set_xticks(places, [f"{p}\n{100 * h:.0f} %" for p, h in zip(places, drive.height_share(np.deg2rad(places)), strict=True)])
    ax.set_xlim(0, 180)
    ax.set_xlabel("Place on the lobe: psi (deg), 0 valley, 180 tip, and height over the valley")
    ax.set_ylabel("Edge of the disc off by (um), outwards positive")
    fig.suptitle(f"How far the edge may be off: limits {found.limit:.0f} MPa and "
                 f"{60 * np.rad2deg(cycloidal_tolerance.PLAY_LIMIT):g} arc minutes of play", x=0.02, ha="left", fontsize=11)
    fig.legend(loc="lower center", ncols=3, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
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
    if drive.load is not None:
        paths["load_png"] = export_load_image(drive, path("_load.png"))
        paths["load_csv"] = export_load_csv(drive, path("_load.csv"))
    if drive.tolerances is not None and drive.tolerances.band is not None and drive.tolerances.even:
        paths["tolerance_png"] = export_tolerance_image(drive, path("_tolerance.png"))
        paths["tolerance_csv"] = export_tolerance_csv(drive, path("_tolerance.csv"))
        for disc in drive.discs_to_make():
            paths[f"disc{disc + 1}_limits_dxf"] = export_limits_dxf(drive, disc, path(f"_disc{disc + 1}_limits.dxf"))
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
