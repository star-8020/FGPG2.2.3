"""DXF export utilities for the Fine Gear Profile Generator."""

from __future__ import annotations

import os
from typing import Optional, Sequence

import ezdxf
from ezdxf import units
import numpy as np
from ezdxf.layouts import Modelspace
from ezdxf.math import Vec3

from ..core import model3d, projection, segmentation, transformations
from ..core.models import Arc, GearProfileGeometry, Spline, StructuredToothProfile

DEFAULT_DXF_FILENAME = 'Result_Gear_Pair.dxf'

# One layer per gear, so a CAD user can hide, lock or recolour each gear.  The
# entities take the layer's colour (BYLAYER): 5 is blue, 1 red, 8 grey.
GEAR_LAYERS = (('GEAR_1', 5), ('GEAR_2', 1))
REFERENCE_LAYER = ('REFERENCE', 8)


def rad2deg(rad: float) -> float:
    """Convert radians to degrees."""
    return rad * 180.0 / np.pi


def _render_tooth_profile(
    msp: Modelspace,
    profile: StructuredToothProfile,
    layer: str,
    rotation_angle: float,
    x_offset: float,
    y_offset: float,
) -> None:
    """Render a single structured tooth profile into the modelspace."""
    for element in profile.elements:
        if isinstance(element, Spline):
            vertices = np.array(element.vertices)
            if vertices.size == 0:
                continue

            x_rot, y_rot = transformations.rotate(vertices[:, 0], vertices[:, 1], rotation_angle)
            x_final, y_final = transformations.translate(x_rot, y_rot, x_offset, y_offset)

            points = [Vec3(x, y, 0) for x, y in zip(x_final, y_final, strict=True)]
            if len(points) > 1:
                spline = msp.add_spline(fit_points=points, dxfattribs={'layer': layer})
                if element.start_tangent is not None and element.end_tangent is not None:
                    # Exact end tangents (shape tolerance mode, core.segmentation),
                    # turned with the tooth; without them CAD estimates the ends.
                    for attr, tangent in (('start_tangent', element.start_tangent),
                                          ('end_tangent', element.end_tangent)):
                        tx, ty = transformations.rotate(tangent[0], tangent[1], rotation_angle)
                        spline.dxf.set(attr, Vec3(float(tx), float(ty), 0))

        elif isinstance(element, Arc):
            center_x, center_y = element.center
            center_vec = np.array([center_x, center_y])

            center_x_rot, center_y_rot = transformations.rotate(center_vec[0], center_vec[1], rotation_angle)
            center_x_final, center_y_final = transformations.translate(
                center_x_rot, center_y_rot, x_offset, y_offset
            )

            start_angle_deg = rad2deg(element.start_angle + rotation_angle)
            end_angle_deg = rad2deg(element.end_angle + rotation_angle)

            msp.add_arc(
                center=(center_x_final, center_y_final),
                radius=element.radius,
                start_angle=start_angle_deg,
                end_angle=end_angle_deg,
                dxfattribs={'layer': layer},
            )


def _render_reference(msp: Modelspace, teeth1: int, teeth2: int, center_dist: float,
                      x_offset: float, y_offset: float) -> None:
    """Operating pitch circles, gear centres and the line of centres on ``REFERENCE``.

    The operating pitch circles roll on each other: ``r_w1 + r_w2 = a`` for an
    external pair (``center_dist > 0``) and ``r_w2 - r_w1 = |a|`` for an internal
    pair (``center_dist < 0``), with ``r_w2 / r_w1 = z2 / z1``.
    """
    attribs = {'layer': REFERENCE_LAYER[0]}
    a = abs(float(center_dist))
    sum_or_difference = abs(teeth2 + teeth1) if center_dist > 0 else abs(teeth2 - teeth1)
    centre1 = (x_offset, y_offset)
    centre2 = (x_offset + center_dist, y_offset)
    msp.add_line(centre1, centre2, dxfattribs=attribs)
    for centre, teeth in ((centre1, teeth1), (centre2, teeth2)):
        msp.add_point(centre, dxfattribs=attribs)
        if a > 0 and sum_or_difference > 0:
            msp.add_circle(centre, radius=a * teeth / sum_or_difference, dxfattribs=attribs)


def export_gear_pair_to_dxf(
    working_dir: str,
    gear1: GearProfileGeometry,
    gear2: GearProfileGeometry,
    center_dist: float,
    x_offset: float,
    y_offset: float,
    filename: str = DEFAULT_DXF_FILENAME,
    include_reference: bool = False,
) -> str:
    """Export the supplied gear pair geometry to a DXF file (units: mm).

    Gear 1 is drawn on layer ``GEAR_1`` (blue) and gear 2 on ``GEAR_2`` (red).
    With ``include_reference`` a ``REFERENCE`` layer (grey) adds the operating
    pitch circles, the two gear centres and the line of centres.

    Returns:
        The path of the written DXF file.

    Raises:
        OSError: If the file cannot be written.
    """
    doc = ezdxf.new('R2000')
    doc.units = units.MM
    msp = doc.modelspace()
    for name, color in GEAR_LAYERS + ((REFERENCE_LAYER,) if include_reference else ()):
        doc.layers.add(name, color=color)

    # Process Gear 1
    profile1 = gear1.profile
    if isinstance(profile1, StructuredToothProfile):
        for i in range(gear1.teeth):
            rotation = gear1.pitch_angle * i
            _render_tooth_profile(
                msp, profile1, layer=GEAR_LAYERS[0][0], rotation_angle=rotation, x_offset=x_offset,
                y_offset=y_offset,
            )

    # Process Gear 2
    profile2 = gear2.profile
    if isinstance(profile2, StructuredToothProfile):
        initial_rotation2 = transformations.mating_gear_rotation(gear2.teeth, center_dist)
        for i in range(gear2.teeth):
            rotation = initial_rotation2 + (gear2.pitch_angle * i)
            _render_tooth_profile(
                msp,
                profile2,
                layer=GEAR_LAYERS[1][0],
                rotation_angle=rotation,
                x_offset=x_offset + center_dist,
                y_offset=y_offset,
            )

    if include_reference:
        _render_reference(msp, gear1.teeth, gear2.teeth, center_dist, x_offset, y_offset)

    output_path = os.path.join(working_dir, filename)
    doc.saveas(output_path)
    return output_path


# Layers of the section file: transverse (grey), normal (cyan), axial (yellow).
SECTION_LAYERS = (('TRANSVERSE', 8), ('NORMAL', 4), ('AXIAL', 2))


def export_helical_sections_to_dxf(
    working_dir: str,
    gear1: GearProfileGeometry,
    gear2: GearProfileGeometry,
    reference_radii: tuple,
    helix_angle_deg: float,
    right_hand: tuple,
    filename: str,
    exact: Optional[Sequence[Sequence[np.ndarray]]] = None,
    tolerance: Optional[float] = None,
) -> str:
    """Transverse, normal and axial sections of one tooth space of each gear
    (ISO 21771-1, Annex E) as a DXF file (units: mm).

    For each gear the space that FGPG draws (with the half teeth beside it) is
    carried along the helices into the normal plane to the reference helix and
    into the axial plane, both through the space centre line (see
    :mod:`core.projection`).  The three sections are drawn on top of each
    other, the space centre line vertical (the vertical coordinate is about the
    radius), on layers ``TRANSVERSE_n``, ``NORMAL_n`` and ``AXIAL_n`` for gear
    ``n``; gear 2 is drawn to the right of gear 1.

    Args:
        reference_radii: Transverse reference radii ``(r_1, r_2)`` [mm].
        right_hand: Hand of each gear's helix, ``(bool, bool)``.
        exact: The exact outline of each gear as curves of many points
            (:func:`core.segmentation.exact_curves`); given with ``tolerance``, every
            curve of every section gets the points that keep its spline within
            ``tolerance`` (mm) and its end tangents.  Otherwise the points of the
            drawn outline are carried into the sections.

    Returns:
        The path of the written DXF file.
    """
    doc = ezdxf.new('R2000')
    doc.units = units.MM
    msp = doc.modelspace()
    shift = 0.0
    for index, (gear, radius, right) in enumerate(zip((gear1, gear2), reference_radii, right_hand, strict=True), 1):
        if not isinstance(gear.profile, StructuredToothProfile):
            continue
        lead = projection.reduced_lead(radius, helix_angle_deg, right)
        fitted = exact is not None and tolerance is not None
        parts = exact[index - 1] if fitted else projection.outline_parts(gear.profile)
        sections = {
            'TRANSVERSE': [projection.transverse_section(p) for p in parts],
            'NORMAL': [projection.normal_section(p, lead, radius) for p in parts],
            'AXIAL': [projection.axial_section(p, lead) for p in parts],
        }
        across = np.concatenate([p[:, 0] for group in sections.values() for p in group])
        offset = shift - float(across.min()) if index > 1 else 0.0
        for name, color in SECTION_LAYERS:
            layer = f'{name}_{index}'
            doc.layers.add(layer, color=color)
            for pts in sections[name]:
                tangents = None
                if fitted:
                    pts, tangents = segmentation.fit_curve(pts, tolerance)
                points = [Vec3(float(x) + offset, float(y), 0) for x, y in pts]
                spline = msp.add_spline(fit_points=points, dxfattribs={'layer': layer})
                if tangents is not None:
                    spline.dxf.start_tangent, spline.dxf.end_tangent = (
                        Vec3(float(t[0]), float(t[1]), 0) for t in tangents)
        shift = offset + float(across.max()) + 0.5 * float(np.ptp(across))
    output_path = os.path.join(working_dir, filename)
    doc.saveas(output_path)
    return output_path


def export_pair_sections_to_dxf(working_dir: str, params, result, filename: str):
    """Write the helical section file of a generated pair (see
    :func:`export_helical_sections_to_dxf`).

    Args:
        params: The pair's :class:`GearPairParameters`.
        result: The pair from ``gear_core.generate_gear_pair(params)``.

    Returns:
        The path of the written file, or ``None`` for spur gears (no file).
    """
    if not params.helix_angle_deg:
        return None
    section = result.section
    tolerance = section.segmentation.tolerance
    exact = (None if tolerance is None else
             [segmentation.exact_curves(section, g) for g in ('driver', 'driven')])
    return export_helical_sections_to_dxf(
        working_dir, result.gear1, result.gear2,
        tuple(section.module * abs(g.teeth) / 2 for g in (section.driver, section.driven)),
        params.helix_angle_deg,
        tuple(model3d.helix_hand(params, g) == 'right' for g in ('driver', 'driven')),
        filename=filename, exact=exact, tolerance=tolerance,
    )
