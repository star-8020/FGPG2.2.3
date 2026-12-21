"""CSV files of the end mill passes over the tooth space (issue #41, stage 3)."""

from __future__ import annotations

import csv
import os
from typing import List

HEADER = ["pass", "contact_x_mm", "contact_y_mm", "contact_d_mm", "centre_x_mm", "centre_y_mm",
          "normal_x", "normal_y", "scallop_to_next_mm"]


def export_tool_paths(working_dir: str, result, base: str) -> List[str]:
    """Write ``<base>_gear1_toolpath.csv`` and ``<base>_gear2_toolpath.csv`` where a path exists.

    One row per pass of the ball end mill; each pass runs along the face
    width with the ball centre fixed.  Coordinates are those of one tooth
    space in the transverse section: gear centre at the origin, the space
    centred on the +x axis.  The passes go from the top of the -y flank
    through the root to the top of the +y flank.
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
            writer.writerow([f"# ball end mill r_T = {path.tool_radius:.6f} mm, scallop at most "
                             f"{path.scallop_limit:.6f} mm; transverse section, gear centre at the "
                             "origin, tooth space centred on +x; each pass runs along the face width"])
            writer.writerow(HEADER)
            for row in path.rows():
                writer.writerow([row[0]] + [f"{float(v):.6f}" for v in row[1:]])
        paths.append(file_path)
    return paths
