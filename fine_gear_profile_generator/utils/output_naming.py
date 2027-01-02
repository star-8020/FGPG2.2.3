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
from ..core.cycloidal import CycloidalParameters
from ..core.inspection import InspectionDimensions
from ..core.models import PAIR_OPTIONS, GearPairParameters, GearPairResult, warning_notes
from ..core.rack import RackParameters

# Every file a run may write is <base name> + one of these.
RESULT_EXTENSIONS = ('.png', '.dxf', '.json', '.txt', '.step', '_gear1.step', '_gear2.step', '_sections.dxf',
                     '_gear1_toolpath.csv', '_gear2_toolpath.csv',
                     *(f'_gear{gear}_{tool}{ending}' for gear in (1, 2)
                       for tool in ('hob', 'shaper', 'ball', 'skiving') for ending in ('.dxf', '.step')),
                     '_tools.txt', '_rack.dxf', '_rack.step', '_load.png', '_load.csv',
                     *(f'_{part}{ending}' for part in ('sun', 'planet', 'ring', 'disc1', 'disc2', 'disc3', 'housing')
                       for ending in ('.dxf', '.step')))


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


def describe_planetary(params: GearPairParameters, ring_teeth: int, planets: int) -> str:
    """Short description of a planetary set, e.g. ``planetary_m2_z18_z15_z48_n3`` (sun, planet, ring, planets)."""

    text = f"planetary_m{_num(params.module)}_z{params.driver.teeth}_z{params.driven.teeth}_z{ring_teeth}_n{planets}"
    if params.helix_angle_deg:
        text += f"_beta{_num(params.helix_angle_deg)}{params.helix_hand[0].upper()}"
    return re.sub(r'[^A-Za-z0-9._+-]', '_', text)


def describe_cycloidal(asked: CycloidalParameters) -> str:
    """Short description of a cycloidal reducer, e.g. ``cycloid_N40_D164_d7_e1.5``."""

    return (f"cycloid_N{asked.pins}_D{_num(asked.pin_circle)}_d{_num(asked.pin_diameter)}"
            f"_e{_num(asked.eccentricity)}")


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


def inputs_from_parameters(params: GearPairParameters) -> Dict[str, object]:
    """GUI-style input values for a parameter object (used by the headless mode)."""

    return {one.key: one.value_for_file(one.value_in(params)) for one in PAIR_OPTIONS
            if one.owner != 'shaper_cutter' or params.shaper_cutter is not None}
