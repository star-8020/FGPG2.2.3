"""Axial and normal sections of a helical tooth outline (ISO 21771-1, Annex E).

FGPG draws a helical gear in its transverse section.  Each point of that
outline lies on its own helix, of reduced lead ``p_z2 = p_z / (2 pi)``.  Moving
the point along its helix carries it into another plane:

* **Axial plane** (E.2): a point at radius ``r`` and polar angle ``phi`` from the
  reference axis lands at the axial position ``x = p_z2 * phi`` (E.3).
* **Normal plane** (E.4, E.5) to the helix of radius ``r_beta`` (here the
  reference cylinder) through the reference axis: ``p_z2 x + r_beta z = 0``
  (E.14).  The point turns by ``chi`` along its helix, where
  ``p_z2**2 chi + r_beta r sin(phi + chi) = 0`` (E.16), and its coordinates in
  the plane are ``|p_z2 chi / sin(beta)|`` across the plane (E.17; signed here so
  that it points the same way as the transverse ``z``) and ``y_N = r cos(phi +
  chi)`` along the reference axis.  The normal section does not depend on the
  hand of the helix.

The reference axis (ISO's ``OY``) is the axis of symmetry of the tooth space
that the outline is drawn around: the geometry generator puts the space centre
on its +x axis.  ``p_z2`` is signed: positive for a right-hand helix (helix
angles of right-hand gears are positive in Annex E).  Lengths in mm.

Section coordinates are returned as ``(across, along)`` pairs: ``along`` is the
coordinate along the reference axis (about the radius) and ``across`` the
coordinate across it (tangential in the transverse plane, axial in the axial
plane, in the normal plane across the helix).  So the transverse, normal and
axial sections of one space can be drawn on top of each other.
"""

from __future__ import annotations

from typing import List

import numpy as np
from scipy.optimize import brentq

from .models import Arc, Spline, StructuredToothProfile


def outline_parts(profile: StructuredToothProfile, arc_points: int = 24) -> List[np.ndarray]:
    """The outline as one ``(n, 2)`` point array per element (splines by their fit
    points, arcs sampled with ``arc_points`` points)."""

    parts = []
    for element in profile.elements:
        if isinstance(element, Spline):
            pts = np.asarray(element.vertices, dtype=float)
        elif isinstance(element, Arc):
            t = np.linspace(element.start_angle, element.end_angle, max(int(arc_points), 2))
            pts = np.column_stack([element.center[0] + element.radius * np.cos(t),
                                   element.center[1] + element.radius * np.sin(t)])
        else:
            continue
        if len(pts) > 1:
            parts.append(pts)
    return parts


def reduced_lead(reference_radius: float, helix_angle_deg: float, right_hand: bool = True) -> float:
    """``p_z2 = r / tan(beta)`` (E.1, E.2), signed by the hand of the helix."""

    beta = np.deg2rad(helix_angle_deg)
    if not 0 < beta < np.pi / 2:
        raise ValueError("Axial and normal sections need a helix angle between 0 and 90 degrees.")
    lead = reference_radius / np.tan(beta)
    return float(lead if right_hand else -lead)


def transverse_section(points: np.ndarray) -> np.ndarray:
    """``(across, along)`` of transverse points: ``(r sin(phi), r cos(phi))``."""

    pts = np.asarray(points, dtype=float)
    return np.column_stack([pts[:, 1], pts[:, 0]])


def axial_section(points: np.ndarray, lead: float) -> np.ndarray:
    """``(x, r)`` of transverse points carried along their helices into the axial plane (E.3)."""

    pts = np.asarray(points, dtype=float)
    radius = np.hypot(pts[:, 0], pts[:, 1])
    phi = np.arctan2(pts[:, 1], pts[:, 0])
    return np.column_stack([lead * phi, radius])


def helical_turn(radius: float, phi: float, lead: float, r_beta: float) -> float:
    """Angle ``chi`` that carries the point ``(radius, phi)`` along its helix into the
    normal plane (E.16): ``lead**2 chi + r_beta radius sin(phi + chi) = 0``."""

    def f(chi):
        return lead * lead * chi + r_beta * radius * np.sin(phi + chi)

    guess = -r_beta * radius * np.sin(phi) / (lead * lead + r_beta * radius * np.cos(phi))
    step = max(abs(guess), 1e-6)
    lo, hi = guess - step, guess + step
    for _ in range(60):
        if f(lo) <= 0 <= f(hi):
            break
        lo, hi = lo - step, hi + step
        step *= 2
    else:
        raise ValueError("No normal-plane position found for a point of the outline.")
    return float(brentq(f, lo, hi, xtol=1e-15))


def normal_section(points: np.ndarray, lead: float, r_beta: float) -> np.ndarray:
    """``(x_N, y_N)`` of transverse points in the normal plane to the helix of radius
    ``r_beta`` through the reference axis (E.15 to E.17)."""

    pts = np.asarray(points, dtype=float)
    sin_beta = r_beta / np.hypot(r_beta, lead)
    out = []
    for x, y in pts:
        radius, phi = float(np.hypot(x, y)), float(np.arctan2(y, x))
        chi = helical_turn(radius, phi, lead, r_beta)
        # The in-plane unit vector across the plane, taken with a positive transverse
        # z component, gives -|p_z2| chi / sin(beta).
        out.append((-abs(lead) * chi / sin_beta, radius * np.cos(phi + chi)))
    return np.asarray(out)
