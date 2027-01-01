"""File naming and run records for generated results.

Every run gets its own base name built from the main gear data and a time
stamp, e.g. ``FGPG_m2_z21x0.2_z36x0_rack_20261109-153012``, so results never
overwrite each other and the file name tells which gear pair it holds.
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from typing import Dict, Iterable, Optional, Sequence, Union

from ..core.bevel_blank import BevelGearPair, SpiralBevelPair
from ..core.inspection import InspectionDimensions
from ..core.models import RATING_FIELDS, GearPairParameters, GearPairResult, warning_notes
from ..core.rack import RackParameters

# Every file a run may write is <base name> + one of these.
RESULT_EXTENSIONS = ('.png', '.dxf', '.json', '.txt', '.step', '_gear1.step', '_gear2.step', '_sections.dxf',
                     '_gear1_toolpath.csv', '_gear2_toolpath.csv',
                     *(f'_gear{gear}_{tool}{ending}' for gear in (1, 2)
                       for tool in ('hob', 'shaper', 'ball', 'skiving') for ending in ('.dxf', '.step')),
                     '_tools.txt', '_rack.dxf', '_rack.step')


def _num(value: float) -> str:
    """Compact number for file names: 2.0 -> '2', 0.25 -> '0.25', -0.1 -> '-0.1'."""
    text = f"{float(value):g}"
    return "0" if text == "-0" else text


def describe_parameters(params: GearPairParameters) -> str:
    """Short, file-name safe description of a gear pair, e.g. ``m2_z21x0.2_z36x0_rack``."""

    def short(method_name: str) -> str:
        if method_name == 'shaper_trochoid':
            teeth = params.shaper_cutter.teeth if params.shaper_cutter else 50
            return f"shaper-n{teeth}"
        if method_name == 'mating_optimized':
            return "mating"
        return "rack"

    method = short(params.fillet_method_for('driver'))
    if params.fillet_method_for('driven') != params.fillet_method_for('driver'):
        method += f"+{short(params.fillet_method_for('driven'))}"
    text = (
        f"m{_num(params.module)}"
        f"_z{params.driver.teeth}x{_num(params.driver.profile_shift)}"
        f"_z{params.driven.teeth}x{_num(params.driven.profile_shift)}"
        f"_{method}"
    )
    if params.helix_angle_deg:
        text += f"_beta{_num(params.helix_angle_deg)}{params.helix_hand[0].upper()}"
    return re.sub(r'[^A-Za-z0-9._+-]', '_', text)


def unique_basename(
    working_dir: str,
    params: GearPairParameters,
    now: Optional[datetime] = None,
    extensions: Iterable[str] = RESULT_EXTENSIONS,
) -> str:
    """Return a base name (without extension) that no existing result file uses."""

    return free_basename(working_dir, timed_stem(describe_parameters(params), now), extensions)


def describe_bevel_pair(pair: Union[BevelGearPair, SpiralBevelPair]) -> str:
    """Short description of a bevel pair, e.g. ``bevel_m2_z12_z20`` or ``spiral_bevel_m2_z12_z20_beta35``."""

    text = f"bevel_m{pair.module:g}_z{pair.teeth1}_z{pair.teeth2}"
    if isinstance(pair, SpiralBevelPair):
        text = f"spiral_{text}_beta{pair.spiral_angle_deg:g}"
    return text


def describe_rack(params: GearPairParameters, rack: RackParameters) -> str:
    """Short description of a rack and its pinion, e.g. ``rack_m2_z21x0.2_n30`` or ``rack_m2_z21x0_L200_beta20R``."""

    text = f"rack_m{_num(params.module)}_z{params.driver.teeth}x{_num(params.driver.profile_shift)}"
    if rack.length is not None:
        text += f"_L{_num(rack.length)}"
    else:
        text += f"_n{params.driver.teeth if rack.teeth is None else rack.teeth}"
    if params.helix_angle_deg:
        text += f"_beta{_num(params.helix_angle_deg)}{params.helix_hand[0].upper()}"
    return re.sub(r'[^A-Za-z0-9._+-]', '_', text)


def timed_stem(description: str, now: Optional[datetime] = None) -> str:
    """``FGPG_<description>_<date-time>``."""

    return f"FGPG_{description}_{(now or datetime.now()).strftime('%Y%m%d-%H%M%S')}"


def free_basename(working_dir: str, base: str, extensions: Iterable[str] = RESULT_EXTENSIONS) -> str:
    """``base``, or ``base_2``, ``base_3`` ...: the first that no existing result file uses."""

    extensions = tuple(extensions)
    candidate, counter = base, 2
    while any(os.path.exists(os.path.join(working_dir, candidate + ext)) for ext in extensions):
        candidate = f"{base}_{counter}"
        counter += 1
    return candidate


def reserve_basename(working_dir: str, base: str, marker: str = '.json') -> str:
    """As :func:`free_basename`, and hold the name with an empty ``<name><marker>`` file.

    Runs started together (a batch in the same second) would otherwise all find the same name
    free and overwrite each other.  ``marker`` is a file the run writes anyway, which replaces
    the empty one; :func:`release_basename` removes it when the run fails.
    """

    os.makedirs(working_dir, exist_ok=True)
    while True:
        candidate = free_basename(working_dir, base)
        try:
            with open(os.path.join(working_dir, candidate + marker), 'x', encoding='utf-8'):
                return candidate
        except FileExistsError:
            continue  # another run took the name in the meantime


def release_basename(working_dir: str, base: str, marker: str = '.json') -> None:
    """Remove the empty file of :func:`reserve_basename` after a failed run (never a written one)."""

    path = os.path.join(working_dir, base + marker)
    if os.path.exists(path) and os.path.getsize(path) == 0:
        os.remove(path)


def write_run_record(
    path: str,
    inputs: Dict[str, object],
    result: GearPairResult,
    files: Dict[str, object],
    inspection: Optional[Sequence[InspectionDimensions]] = None,
    tools: Optional[Dict[str, object]] = None,
) -> None:
    """Write the inputs and key results of one run as JSON.

    The ``inputs`` block uses the same keys as the GUI, so the file can be
    opened again with *Load*.  ``inspection`` holds the inspection dimensions
    of gear 1 and gear 2 (span W, measurement over/between pins M), ``tools`` the cutting
    tools when they were asked for.
    """

    record = {
        "fgpg_record": 1,
        "created": datetime.now().isoformat(timespec='seconds'),
        "inputs": inputs,
        "results": {
            "contact_ratio": result.analysis.contact_ratio,
            "contact_ratio_drawn_flanks": result.analysis.contact_ratio_drawn,
            "contact_warnings": list(result.analysis.contact_warnings),
            "center_distance_mm": abs(result.analysis.center_distance),
            "internal_pair": result.analysis.is_internal,
            "mesh_status": result.analysis.mesh_status,
            "mesh_warnings": list(result.analysis.mesh_warnings),
            "assembly_warnings": list(result.analysis.assembly_warnings),
            "tip_shortening_k": result.analysis.tip_shortening,
            "gear1_undercut": result.gear1.undercut_status,
            "gear2_undercut": result.gear2.undercut_status,
            "gear1_notes": result.gear1.notes,
            "gear2_notes": result.gear2.notes,
            # Those of the notes that point to a problem; the others only inform.
            "gear1_warnings": warning_notes(result.gear1.notes),
            "gear2_warnings": warning_notes(result.gear2.notes),
        },
        "files": files,
    }
    if result.analysis.driven_shift_from_center_distance is not None:
        # The centre distance was given; x2 was derived from it (ISO 21771-1, 5.4).
        record["results"]["x2_from_center_distance"] = result.analysis.driven_shift_from_center_distance
    if result.analysis.helix_angle_deg:
        section = result.section
        record["results"]["helical"] = {
            "helix_angle_deg": result.analysis.helix_angle_deg,
            "transverse_module_mm": section.module if section is not None else None,
            "transverse_pressure_angle_deg": section.pressure_angle_deg if section is not None else None,
            "overlap_ratio": result.analysis.overlap_ratio,
            "total_contact_ratio": result.analysis.total_contact_ratio,
        }
    for key, gear in (("gear1_shape", result.gear1), ("gear2_shape", result.gear2)):
        # Shape error of the drawn splines and their point counts (core.segmentation).
        if gear.shape_accuracy is not None:
            record["results"][key] = gear.shape_accuracy.to_dict()
    for key, gear in (("gear1_fillet", result.gear1), ("gear2_fillet", result.gear2)):
        info = gear.fillet_info
        if info is not None:
            record["results"][key] = {
                "fillet_radius_mm": info.fillet_radius,
                "full_root_radius": info.full_root_radius,
                "root_form_diameter_mm": info.form_diameter,
                "sap_diameter_mm": info.sap_diameter,
                "sap_diameter_at_min_centre_distance_mm": info.sap_diameter_min,
                "form_over_dimension_mm": info.form_over_dimension,
                "root_diameter_mm": info.root_diameter,
                "nominal_root_diameter_mm": info.nominal_root_diameter,
                "centre_distance_allowance_mm": info.allowance,
                "tip_clearance_mm": info.tip_clearance,
                "YF_YS": info.strength,
                "YF_YS_rack_fillet": info.rack_strength,
            }
    for key, gear in (("gear1_root_strength", result.gear1), ("gear2_root_strength", result.gear2)):
        if gear.root_strength is not None:
            record["results"][key] = gear.root_strength.to_dict()
    if result.basic is not None:
        record["results"]["basic_data"] = result.basic.to_dict()
    if getattr(result, "contact", None) is not None:
        record["results"]["contact_stress"] = result.contact.to_dict()
    if getattr(result, "rating", None) is not None:
        record["results"]["load_capacity"] = result.rating.to_dict()
    if inspection is not None:
        record["results"]["gear1_inspection"] = inspection[0].to_dict()
        record["results"]["gear2_inspection"] = inspection[1].to_dict()
    if tools is not None:
        record["results"]["cutting_tools"] = tools
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)


def _blank(value):
    return '' if value is None else value


def inputs_from_parameters(params: GearPairParameters) -> Dict[str, object]:
    """GUI-style input values for a parameter object (used by the headless mode)."""

    values: Dict[str, object] = {
        'module_m': params.module,
        'teeth_number_z': params.driver.teeth,
        'pressure_angle_alpha': params.pressure_angle_deg,
        'offset_factor_x': params.driver.profile_shift,
        'backlash_factor_b': params.backlash_factor,
        'addendum_factor_a': params.addendum_factor,
        'dedendum_factor_d': params.dedendum_factor,
        'hob_edge_radius_c': params.hob_edge_radius,
        'tooth_edge_radius_e': params.tooth_edge_radius,
        'root_fillet_method': params.root_fillet_method,
        'root_fillet_method_2': params.driven_fillet_method or 'same as gear 1',
        'tip_shortening': 'on' if params.tip_shortening else 'off',
        'mating_allowance': params.mating_allowance,
        'mating_tool_radius': params.mating_tool_radius,
        'mating_tool_neck': params.mating_tool_neck,
        'mating_tool_scallop': params.mating_tool_scallop,
        'mating_tool_machine': params.mating_tool_machine,
        'mating_tool_entry': params.mating_tool_entry,
        'mating_tool_holder': params.mating_tool_holder,
        'mating_tool_length': params.mating_tool_length,
        'helix_angle_beta': params.helix_angle_deg,
        'helix_hand': params.helix_hand,
        'face_width': params.face_width,
        'face_width2': _blank(params.driven_face_width),
        'axial_offset': params.axial_offset,
        'bore_diameter': params.driver_bore_diameter,
        'bore_diameter2': params.driven_bore_diameter,
        'rim_diameter': _blank(params.rim_diameter),
        'herringbone': params.herringbone,
        'herringbone_gap': params.herringbone_gap,
        'herringbone_round': params.herringbone_round,
        'herringbone_groove_depth': _blank(params.herringbone_groove_depth),
        'herringbone_relief': params.herringbone_relief,
        'herringbone_relief_length': _blank(params.herringbone_relief_length),
        'flank_line_modifications': params.flank_lines_dict() or None,
        'speed_n1': params.speed_n1,
        'torque_t1': params.torque_t1,
        'elastic_modulus_e': params.elastic_modulus,
        'poisson_ratio_nu': params.poisson_ratio,
        'elastic_modulus_e2': _blank(params.driven_elastic_modulus),
        'poisson_ratio_nu2': _blank(params.driven_poisson_ratio),
        **{f.config_key: _blank(getattr(params, f.attr)) for f in RATING_FIELDS},
        'center_distance_aw': '' if params.center_distance is None else params.center_distance,
        'addendum_factor_a2': _blank(params.driven_addendum_factor),
        'dedendum_factor_d2': _blank(params.driven_dedendum_factor),
        'hob_edge_radius_c2': _blank(params.driven_hob_edge_radius),
        'tooth_edge_radius_e2': _blank(params.driven_tooth_edge_radius),
        'thickness_upper_esns': _blank(params.driver_thickness_upper),
        'thickness_lower_esni': _blank(params.driver_thickness_lower),
        'thickness_upper_esns2': _blank(params.driven_thickness_upper),
        'thickness_lower_esni2': _blank(params.driven_thickness_lower),
        'hob_protuberance_pr': params.hob_protuberance,
        'hob_protuberance_angle': params.hob_protuberance_angle_deg,
        'hob_allowance_q': params.hob_allowance,
        'hob_protuberance_pr2': _blank(params.driven_hob_protuberance),
        'hob_protuberance_angle2': _blank(params.driven_hob_protuberance_angle_deg),
        'hob_allowance_q2': _blank(params.driven_hob_allowance),
        'tip_chamfer_hk': params.tip_chamfer_height,
        'tip_chamfer_angle': params.tip_chamfer_angle_deg,
        'tip_chamfer_hk2': _blank(params.driven_tip_chamfer_height),
        'tip_chamfer_angle2': _blank(params.driven_tip_chamfer_angle_deg),
        'tip_relief_caa': params.tip_relief,
        'tip_relief_dca': params.tip_relief_diameter,
        'root_relief_caf': params.root_relief,
        'root_relief_dcf': params.root_relief_diameter,
        'tip_relief_caa2': params.driven_tip_relief,
        'tip_relief_dca2': params.driven_tip_relief_diameter,
        'root_relief_caf2': params.driven_root_relief,
        'root_relief_dcf2': params.driven_root_relief_diameter,
        'profile_slope_cha': params.profile_slope,
        'profile_crowning_ca': params.profile_crowning,
        'profile_crowning_dca': params.profile_crowning_diameter,
        'profile_slope_cha2': params.driven_profile_slope,
        'profile_crowning_ca2': params.driven_profile_crowning,
        'profile_crowning_dca2': params.driven_profile_crowning_diameter,
        'teeth_number_z2': params.driven.teeth,
        'offset_factor_x2': params.driven.profile_shift,
        'x_0': params.center_x,
        'y_0': params.center_y,
        'seg_involute': params.segmentation.involute,
        'seg_edge_r': params.segmentation.edge,
        'seg_root_r': params.segmentation.root_round,
        'shape_tolerance': _blank(params.segmentation.tolerance),
    }
    if params.shaper_cutter is not None:
        cutter = params.shaper_cutter
        values.update({
            'shaper_n0': cutter.teeth,
            'shaper_tip_radius_factor': '' if cutter.tip_radius_factor is None else cutter.tip_radius_factor,
            'shaper_protuberance_factor': cutter.protuberance_factor,
            'shaper_profile_shift_x0': cutter.profile_shift,
            'shaper_protuberance_angle': ('' if cutter.protuberance_angle_deg is None
                                          else cutter.protuberance_angle_deg),
        })
    return values
