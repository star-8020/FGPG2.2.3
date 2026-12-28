"""STEP output of a gear pair (issue #42), through the optional CAD layer.

The CAD layer (OCP) is imported only when STEP files are written, so the rest of
FGPG works without it.
"""

from __future__ import annotations

from typing import List, Optional

from .. import cad
from ..core.models import GearPairParameters, GearPairResult

STEP_SUFFIXES = ('.step', '_gear1.step', '_gear2.step')


# STEP tolerances (mm) that make sense: the full model is itself good to about a tenth of the
# least one, and beyond the largest one the teeth no longer keep their shape or backlash.
LEAST_TOLERANCE, LARGEST_TOLERANCE = 1e-4, 0.05


def check_tolerance(tolerance: float) -> None:
    """Raise ``ValueError`` for a STEP tolerance that is neither 0 nor in range."""

    if tolerance != 0 and not LEAST_TOLERANCE <= tolerance <= LARGEST_TOLERANCE:
        raise ValueError(f"The STEP tolerance must be 0 (the full model) or between {LEAST_TOLERANCE:g} and "
                         f"{LARGEST_TOLERANCE:g} mm (got {tolerance:g}).")


def available() -> bool:
    """True when the CAD layer for STEP output is installed."""

    return cad.available()


def export_gear_pair_to_step(working_dir: str, params: GearPairParameters, result: GearPairResult,
                             base_name: str, tolerance: float = 0.0,
                             report: Optional[List[str]] = None) -> List[str]:
    """Write ``<base>.step`` (both gears in mesh), ``<base>_gear1.step`` and
    ``<base>_gear2.step`` (each gear in its own frame) and return their paths.

    Args:
        tolerance: 0 for the full model; otherwise lighter files whose tooth surfaces stay
            within this distance (mm) of it.
        report: With a tolerance, a line per gear on what was measured is added here.

    Raises:
        ImportError: The CAD layer is not installed (the message says how to install it).
        ValueError: A solid cannot be built from the inputs (for example without a
            face width).
    """

    cad.require()
    from ..cad import solid

    check_tolerance(tolerance)
    accuracies = []
    paths = solid.write_steps(params, working_dir, base_name, result, tolerance, accuracies)
    if report is not None:
        report.extend(found.line() for found in accuracies)
    return paths
