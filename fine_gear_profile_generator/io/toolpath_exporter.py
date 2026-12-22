"""CSV files of the end mill passes over the tooth space (issue #41, stage 3)."""

from __future__ import annotations

import csv
import os
from typing import List

import numpy as np

HEADER = ["pass", "contact_x_mm", "contact_y_mm", "contact_d_mm", "centre_x_mm", "centre_y_mm",
          "normal_x", "normal_y", "scallop_to_next_mm", "centre_z_mm", "normal_z", "axis_x", "axis_y",
          "axis_z"]
MACHINE_TEXT = {
    '3+1': "3+1 axes: the tool axis stays as given during a pass",
    '3+2': "3+2 axes: the tool axis stays as given during a pass",
    '4axis': "simultaneous 4 axes: the tool axis turns with the gear about its axis",
    '5axis': "simultaneous 5 axes: the tool axis turns with the gear about its axis",
}


def export_tool_paths(working_dir: str, result, base: str) -> List[str]:
    """Write ``<base>_gear1_toolpath.csv`` and ``<base>_gear2_toolpath.csv`` where a path exists.

    One row per pass of the ball end mill (for an entry from the face: one
    row per point of each level, see :class:`.machining3d.LevelPath`).  Coordinates are those of one
    tooth space at the drawn transverse section (face I, z = 0, the gear
    extending towards -z): gear centre at the origin, the space centred on
    the +x axis.  The passes go from the top of the -y flank through the root
    to the top of the +y flank.  Each pass runs along the face width: along z
    with the ball centre fixed for a spur gear, along the helix of the ball
    centre for a helical gear.  The tool axis is a unit vector from the ball
    centre towards the spindle.
    """

    paths = []
    for key in ("gear1", "gear2"):
        gear = getattr(result, key, None)
        path = getattr(getattr(gear, "profile", None), "tool_path", None)
        if path is None:
            continue
        file_path = os.path.join(working_dir, f"{base}_{key}_toolpath.csv")
        with open(file_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            omega = float(getattr(path, "omega", 0.0))
            machine = MACHINE_TEXT.get(getattr(path, "machine", "3+1"), "")
            header = getattr(path, "header", None)
            if header is not None:  # levels of an entry from the face
                run = (f"entry from the face: levels {path.step:.6f} mm apart along z, each a run of the "
                       "ball centre at one height; face I levels go down from z = 0, face II levels "
                       f"up from z = -{path.face_width:.6f}")
                fixed = 3
            else:
                run = ("each pass follows the helix of its ball centre, the section turning "
                       f"{np.rad2deg(omega):.6f} deg per mm along +z" if omega else
                       "each pass runs along the face width (z)")
                header, fixed = HEADER, 1
            writer.writerow([f"# ball end mill r_T = {path.tool_radius:.6f} mm, scallop at most "
                             f"{path.scallop_limit:.6f} mm; gear centre at the origin, gear axis z, "
                             f"face I at z = 0, tooth space centred on +x at face I; {run}; {machine}"])
            writer.writerow(header)
            for row in path.rows():
                writer.writerow(list(row[:fixed]) + [f"{float(v):.6f}" for v in row[fixed:]])
        paths.append(file_path)
    return paths
