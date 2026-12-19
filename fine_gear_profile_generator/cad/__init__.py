"""Optional CAD layer (OpenCASCADE through OCP) for the 3D model.

Install it with ``pip install -e ".[cad]"`` (Python 3.12 to 3.14: OCP has no
wheels for later versions yet).  The rest of FGPG never imports it, so the 2D
generator, the DXF output and the GUI work without it.
"""

from __future__ import annotations

# The OCP release pinned in pyproject.toml (the one the other BIMM projects use).
OCP_VERSION = "7.9.3.1.1"
INSTALL_HINT = ('The 3D model needs the optional CAD layer: pip install -e ".[cad]" '
                f'(cadquery-ocp {OCP_VERSION}, Python 3.12 to 3.14).')


def available() -> bool:
    """True when OCP can be imported."""

    try:
        import OCP  # noqa: F401
    except ImportError:
        return False
    return True


def require() -> None:
    """Raise ``ImportError`` with the install hint when OCP is missing."""

    if not available():
        raise ImportError(INSTALL_HINT)
