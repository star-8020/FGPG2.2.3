# SPDX-License-Identifier: GPL-3.0-only
# reflect_y_vertices, translate and rotate
# correspond to FGPG2 (https://github.com/dymaxionkim/FGPG2, GPL-3.0), modified for
# FGPG since 2025-10-11: see the file NOTICE.
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .models import Arc


def reflect_y_vertices(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Reflect a list of vertices across the y-axis, reversing order."""
    return [(x, -y) for x, y in reversed(vertices)]


def reflect_y_arc(arc: Arc) -> Arc:
    """Reflect an Arc across the y-axis."""
    reflected_start_angle = -arc.end_angle
    reflected_end_angle = -arc.start_angle
    return Arc(
        center=(arc.center[0], -arc.center[1]),
        radius=arc.radius,
        start_angle=reflected_start_angle,
        end_angle=reflected_end_angle,
    )


def translate(Xtemp, Ytemp, X_0, Y_0):
    """Translates coordinates by a given offset (X_0, Y_0)."""
    return Xtemp + X_0, Ytemp + Y_0


def rotate(Xtemp, Ytemp, ANGLE):
    """Rotates coordinates around the origin by a given ANGLE in radians."""
    XX = np.cos(ANGLE) * Xtemp - np.sin(ANGLE) * Ytemp
    YY = np.sin(ANGLE) * Xtemp + np.cos(ANGLE) * Ytemp
    return XX, YY


def mating_gear_rotation(teeth: int, center_distance: float) -> float:
    """Rotation of gear 2's tooth outline so that it meshes with gear 1.

    Gear 1 is drawn with a tooth space centred on the +x axis, facing gear 2.

    * External gear 2 (``center_distance > 0``): its centre lies on +x, so a
      tooth must point along -x (angle ``pi``).  The outline has a tooth at
      ``pi/teeth``, hence the rotation ``pi + pi/teeth``.
    * Internal gear 2 (``center_distance < 0``): the outline is the complement
      of the ring (its "teeth" are the ring's tooth spaces) and the ring centre
      lies on -x, so the mesh is at the ring's angle 0.  A ring tooth (a space
      of the complement, at angle 0 of the outline) must face gear 1's space
      there, so no rotation is needed.  ``pi + pi/teeth`` is only the same
      for an odd tooth number (issue #13).
    """

    if center_distance < 0:
        return 0.0
    return float(np.pi + np.pi / teeth)
