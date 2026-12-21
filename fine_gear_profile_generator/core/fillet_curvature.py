"""Radius of curvature of a generated root fillet (ISO 21771-1, 10.4 and 11.4.5).

Each point of the trochoid is the envelope of the tool's tip round (a circle,
or for a helical gear an ellipse in the transverse plane); ISO 21771-1 gives
the local radius of curvature of the trochoid from that of the round (10.4 for
a rack type cutter, 11.4.5 for a pinion-type cutter).  Here the fillet is
taken from the same generator with many points, so the radius follows from
three neighbouring points of the exact curve.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

# Points of the dense fillet the radius is taken from.
DENSE_SAMPLES = 201


def radii_of_curvature(points: Sequence[Sequence[float]]) -> np.ndarray:
    """Radius of the circle through each point and its two neighbours (inner points).

    ``inf`` where the three points are collinear.
    """

    p = np.asarray(points, dtype=float)
    if len(p) < 3:
        return np.empty(0)
    a = np.hypot(*(p[1:-1] - p[:-2]).T)
    b = np.hypot(*(p[2:] - p[1:-1]).T)
    c = np.hypot(*(p[2:] - p[:-2]).T)
    d1, d2 = p[1:-1] - p[:-2], p[2:] - p[1:-1]
    cross = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])  # twice the triangle's area
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.where(cross > 0, a * b * c / (2 * cross), np.inf)
    return radius


def smallest_radius(points: Sequence[Sequence[float]]) -> Optional[Tuple[float, float]]:
    """``(rho_min, d)``: the smallest radius of curvature of a fillet and the diameter there.

    ``None`` for fewer than three points or a straight polyline.
    """

    p = np.asarray(points, dtype=float)
    radius = radii_of_curvature(p)
    if radius.size == 0 or not np.isfinite(radius).any():
        return None
    i = int(np.argmin(radius))
    return float(radius[i]), float(2 * np.hypot(*p[i + 1]))
