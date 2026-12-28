"""How far lofted tooth surfaces lie from the exact teeth, for lighter STEP files (issue #121).

``--step-tolerance`` asks for STEP files with fewer points.  Before a gear is built, one of
its teeth is lofted with fewer and fewer points and sections, and compared with the tooth of
the full model: at the middle between the lofted sections (where a loft is farthest off) and
at :data:`ACROSS` places along every curve of the profile.  The whole gear is then built like
the coarsest tooth that stays within the tolerance.  Lengths in mm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import numpy as np

from . import require

require()

from OCP.BRepAdaptor import BRepAdaptor_Surface  # noqa: E402
from OCP.TopAbs import TopAbs_FACE  # noqa: E402
from OCP.TopExp import TopExp_Explorer  # noqa: E402
from OCP.TopoDS import TopoDS, TopoDS_Shape  # noqa: E402

# Places along each curve of the profile, and the most places along the face, where a lofted
# tooth is compared with the exact one.
ACROSS = 23
ALONG = 8
# Points of an exact curve that stands for it as a polyline.
EXACT_POINTS = 3000


@dataclass(frozen=True)
class StepAccuracy:
    """What a lighter gear solid keeps: the largest distance found between a tooth's lofted
    surfaces and the full model's, and the tolerance asked for."""

    gear: str
    tolerance: float
    deviation: float
    full: bool = False

    def line(self) -> str:
        text = (f"{self.gear}: tooth surfaces within {self.deviation:.6f} mm of the full model "
                f"(measured between the lofted sections; asked for {self.tolerance:g} mm)")
        if self.full:
            text += "; no lighter model holds that, so this is the full one"
        return text


def isolines(shell: TopoDS_Shape, spans: int) -> List[np.ndarray]:
    """Points of a lofted shell: for each of up to :data:`ALONG` places along the loft, in the
    middle between two of its ``spans + 1`` sections, an array ``(faces, ACROSS, 3)``."""

    faces = []
    explorer = TopExp_Explorer(shell, TopAbs_FACE)
    while explorer.More():
        faces.append(BRepAdaptor_Surface(TopoDS.Face_s(explorer.Current())))
        explorer.Next()
    middles = (np.arange(spans) + 0.5) / spans
    if spans > ALONG:  # both ends and evenly between them
        middles = middles[np.unique(np.linspace(0, spans - 1, ALONG).round().astype(int))]
    fractions = (np.arange(ACROSS) + 0.5) / ACROSS
    out = []
    for m in middles:
        rows = []
        for face in faces:
            u0, u1 = face.FirstUParameter(), face.LastUParameter()
            v = face.FirstVParameter() + m * (face.LastVParameter() - face.FirstVParameter())
            points = [face.Value(float(u0 + f * (u1 - u0)), float(v)) for f in fractions]
            rows.append([(p.X(), p.Y(), p.Z()) for p in points])
        out.append(np.array(rows))
    return out


def polyline_distance(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance of each point (``(n, dim)``) from a polyline (``(m, dim)``), next to its nearest vertex."""

    nearest = np.argmin(((points[:, None, :] - line[None, :, :]) ** 2).sum(-1), axis=1)
    best = np.full(len(points), np.inf)
    for offset in (-1, 0):
        i = np.clip(nearest + offset, 0, len(line) - 2)
        a, ab = line[i], line[i + 1] - line[i]
        t = np.clip(((points - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-300), 0.0, 1.0)
        best = np.minimum(best, np.linalg.norm(a + t[:, None] * ab - points, axis=-1))
    return best


def coarsest(gear: str, tolerance: float, levels: int,
             deviation: Callable[[int], float]) -> Tuple[int, StepAccuracy]:
    """The first of ``levels`` (0 the coarsest, the last the full model) within ``tolerance``."""

    for level in range(levels):
        found = deviation(level)
        if found <= tolerance:
            break
    return level, StepAccuracy(gear, tolerance, found, full=found > tolerance)
