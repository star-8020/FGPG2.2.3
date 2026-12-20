"""STEP output of a gear pair (issue #42), through the optional CAD layer.

The CAD layer (OCP) is imported only when STEP files are written, so the rest of
FGPG works without it.
"""

from __future__ import annotations

from typing import List

from .. import cad
from ..core.models import GearPairParameters, GearPairResult

STEP_SUFFIXES = ('.step', '_gear1.step', '_gear2.step')


def available() -> bool:
    """True when the CAD layer for STEP output is installed."""

    return cad.available()


def export_gear_pair_to_step(working_dir: str, params: GearPairParameters, result: GearPairResult,
                             base_name: str) -> List[str]:
    """Write ``<base>.step`` (both gears in mesh), ``<base>_gear1.step`` and
    ``<base>_gear2.step`` (each gear in its own frame) and return their paths.

    Raises:
        ImportError: The CAD layer is not installed (the message says how to install it).
        ValueError: A solid cannot be built from the inputs (for example without a
            face width).
    """

    cad.require()
    from ..cad import solid

    return solid.write_steps(params, working_dir, base_name, result)
