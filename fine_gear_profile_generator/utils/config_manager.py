"""Helpers for loading and persisting Fine Gear Profile Generator settings."""

from __future__ import annotations

import json
import os
from typing import Dict, Optional, Tuple

from ..core.models import (
    RATING_FIELDS,
    GearPairParameters,
    GearSpec,
    SegmentationSettings,
    ShaperCutterParameters,
    SkivingCutterParameters,
    optional_float,
    parse_flag,
    parse_flank_lines,
)
from ..core.rack import RackParameters

DEFAULT_CONFIG_FILENAME = 'config.json'

# Default shape tolerance in mm (0.1 um; FGPG's choice, see "Shape tolerance" in the README).
DEFAULT_SHAPE_TOLERANCE = 0.0001
SEGMENT_COUNT_KEYS = ('seg_involute', 'seg_edge_r', 'seg_root_r')

FALLBACK_DEFAULTS = {
    'module_m': 1.0,
    'teeth_number_z': 18,
    'pressure_angle_alpha': 20.0,
    'offset_factor_x': 0.2,
    'backlash_factor_b': 0.05,
    'addendum_factor_a': 1.0,
    'dedendum_factor_d': 1.25,
    'hob_edge_radius_c': 0.2,
    'tooth_edge_radius_e': 0.1,
    'teeth_number_z2': 36,
    'offset_factor_x2': 0.0,
    'x_0': 0.0,
    'y_0': 0.0,
    'seg_involute': 15,
    'seg_edge_r': 15,
    'seg_root_r': 15,
    # Largest shape error allowed (mm): when given, the segment counts above are
    # chosen for each gear so that every spline stays within it (core/segmentation.py).
    # None or 0 = draw with the segment counts.
    'shape_tolerance': DEFAULT_SHAPE_TOLERANCE,
    'root_fillet_method': 'rack_trochoid',
    'root_fillet_method_2': None,
    'tip_shortening': False,
    'mating_allowance': 0.05,
    'mating_tool_radius': 0.0,
    'mating_tool_neck': 0.0,
    'mating_tool_scallop': 0.0,
    'mating_tool_machine': '3+1',
    'mating_tool_entry': 'radial',
    'mating_tool_holder': 0.0,
    'mating_tool_length': 0.0,
    'helix_angle_beta': 0.0,
    'helix_hand': 'right',
    'face_width': 0.0,
    # 3D model (core/model3d.py): face width of gear 2 in mm (None = gear 1),
    # axial offset of gear 2's datum face in mm, bore diameters in mm (0 = solid),
    # rim (outer) diameter of an internal gear in mm (None = default) and the flank
    # line modifications of each flank (ISO 21771-1, 8.4, 8.5.3), e.g.
    # {"gear1": {"both": {"C_beta": 0.005}}}.
    'face_width2': None,
    'axial_offset': 0.0,
    'bore_diameter': 0.0,
    'bore_diameter2': 0.0,
    'rim_diameter': None,
    # Herringbone gears (core/model3d.py): on/off, gap in mm (0 = the helices meet),
    # rounding of the middle zone in mm either side of the middle plane (gap 0; 0 =
    # sharp apex) and depth of the gap below the root circle in mm (None = 0.25 m).
    'herringbone': False,
    'herringbone_gap': 0.0,
    'herringbone_round': 0.0,
    'herringbone_groove_depth': None,
    # Middle relief of halves that meet (backlash at the middle, mm, both flanks; 0 =
    # exact shape) and its length either side of the middle plane (None = the rounding).
    'herringbone_relief': 0.0,
    'herringbone_relief_length': None,
    'flank_line_modifications': None,
    # Rotational speed of gear 1 in rpm, for the mesh velocities; 0 = not given.
    'speed_n1': 0.0,
    # Torque on gear 1 in N m, for the Hertz contact stress (needs the face width);
    # 0 = not given.  Material: modulus of elasticity in MPa and Poisson's ratio of
    # gear 1 (steel) and gear 2 (None = gear 1).
    'torque_t1': 0.0,
    'elastic_modulus_e': 206000.0,
    'poisson_ratio_nu': 0.3,
    'elastic_modulus_e2': None,
    'poisson_ratio_nu2': None,
    # ISO 6336 load capacity (issue #44, reference values): load factors, material
    # limits in MPa, life and other factors, minimum safety factors; None = not
    # given (see RATING_FIELDS in core/models.py).
    **{f.config_key: None for f in RATING_FIELDS},
    'center_distance_aw': None,
    # Basic rack of gear 2; None = the gear 1 value.
    'addendum_factor_a2': None,
    'dedendum_factor_d2': None,
    'hob_edge_radius_c2': None,
    'tooth_edge_radius_e2': None,
    # Tooth thickness limit deviations E_sns / E_sni in mm (ISO 21771-1, 9.4); None = no range.
    'thickness_upper_esns': None,
    'thickness_lower_esni': None,
    'thickness_upper_esns2': None,
    'thickness_lower_esni2': None,
    # Protuberance hob (ISO 21771-1, 8.2.1 and 9.2.1): protuberance pr and grinding
    # allowance q in mm, protuberance angle alpha_pr in degrees; gear 2 None = gear 1.
    'hob_protuberance_pr': 0.0,
    'hob_protuberance_angle': 10.0,
    'hob_allowance_q': 0.0,
    'hob_protuberance_pr2': None,
    'hob_protuberance_angle2': None,
    'hob_allowance_q2': None,
    # Tip corner chamfer (ISO 21771-1, 8.2.2): height h_K in mm and the normal
    # chamfering pressure angle alpha_KP0 in degrees; gear 2 None = gear 1.
    'tip_chamfer_hk': 0.0,
    'tip_chamfer_angle': 30.0,
    'tip_chamfer_hk2': None,
    'tip_chamfer_angle2': None,
    # Tip and root relief (ISO 21771-1, 8.3.2): amounts C_alpha_a, C_alpha_f and
    # start diameters d_C_alpha_a, d_C_alpha_f in mm (0 = none); each gear has its own values.
    'tip_relief_caa': 0.0,
    'tip_relief_dca': 0.0,
    'root_relief_caf': 0.0,
    'root_relief_dcf': 0.0,
    'tip_relief_caa2': 0.0,
    'tip_relief_dca2': 0.0,
    'root_relief_caf2': 0.0,
    'root_relief_dcf2': 0.0,
    # Profile slope C_H_alpha and profile crowning C_alpha (ISO 21771-1, 8.3.3,
    # 8.3.4) in mm, crowning centre diameter in mm (0 = middle of the flank); each
    # gear has its own values.
    'profile_slope_cha': 0.0,
    'profile_crowning_ca': 0.0,
    'profile_crowning_dca': 0.0,
    'profile_slope_cha2': 0.0,
    'profile_crowning_ca2': 0.0,
    'profile_crowning_dca2': 0.0,
    'working_directory': './result/',
}

SHAPER_FALLBACK_DEFAULTS = {
    'n0': 50,
    'tip_radius_factor': None,
    'protuberance_factor': 0.0,
    'profile_shift_x0': 0.0,
    # Normal pressure angle of the protuberance flank in degrees (ISO 21771-1,
    # 11.1.3); None/blank: the tip round runs into the offset main flank.
    'protuberance_angle': None,
}


def _or_default(value, default: float) -> float:
    """``value``, or ``default`` when it is ``None`` (0 stays 0)."""
    return default if value is None else float(value)


def get_config_path(filename: str = DEFAULT_CONFIG_FILENAME) -> str:
    """Return the absolute path to the application configuration file."""

    package_root = os.path.dirname(os.path.dirname(__file__))
    project_root = os.path.dirname(package_root)
    return os.path.join(project_root, filename)


def load_app_config(path: str | None = None) -> Dict[str, object]:
    """Load application configuration data from JSON."""

    config_path = path or get_config_path()
    if not os.path.exists(config_path):
        return {}
    try:
        with open(config_path, 'r', encoding='utf-8') as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def get_defaults(config_data: Dict[str, object] | None = None) -> Dict[str, object]:
    """Return merged default values using configuration data with fallbacks."""

    config = load_app_config() if config_data is None else config_data
    given = config.get('defaults', {})
    defaults = dict(FALLBACK_DEFAULTS)
    defaults.update(given)
    if drawn_with_counts(given):
        defaults['shape_tolerance'] = None
    return defaults


def drawn_with_counts(values: Dict[str, object]) -> bool:
    """True for settings saved before the shape tolerance existed: they hold segment
    counts and no ``shape_tolerance``, and keep their meaning (drawn with the counts)."""

    return 'shape_tolerance' not in values and any(key in values for key in SEGMENT_COUNT_KEYS)


def _build_segmentation(defaults: Dict[str, object]) -> SegmentationSettings:
    """Construct segmentation settings from the defaults table."""

    return SegmentationSettings(
        involute=int(defaults.get('seg_involute', FALLBACK_DEFAULTS['seg_involute'])),
        edge=int(defaults.get('seg_edge_r', FALLBACK_DEFAULTS['seg_edge_r'])),
        root_round=int(defaults.get('seg_root_r', FALLBACK_DEFAULTS['seg_root_r'])),
        tolerance=shape_tolerance(defaults.get('shape_tolerance')),
    )


def shape_tolerance(value: object) -> Optional[float]:
    """The shape tolerance (mm) from config, GUI or a parameter file; blank, None
    and 0 give None (draw with the segment counts)."""

    tolerance = optional_float(value)
    return tolerance if tolerance else None


def _build_gear_specs(defaults: Dict[str, object]) -> Tuple[GearSpec, GearSpec]:
    """Return driver and driven gear specifications."""

    driver = GearSpec(
        teeth=int(defaults.get('teeth_number_z', FALLBACK_DEFAULTS['teeth_number_z'])),
        profile_shift=float(defaults.get('offset_factor_x', FALLBACK_DEFAULTS['offset_factor_x'])),
    )
    driven = GearSpec(
        teeth=int(defaults.get('teeth_number_z2', FALLBACK_DEFAULTS['teeth_number_z2'])),
        profile_shift=float(defaults.get('offset_factor_x2', FALLBACK_DEFAULTS['offset_factor_x2'])),
    )
    return driver, driven


def get_shaper_defaults(config_data: Dict[str, object] | None = None) -> Dict[str, object]:
    """Return the shaper cutter defaults merged with the built-in fallbacks."""

    config = load_app_config() if config_data is None else config_data
    merged = dict(SHAPER_FALLBACK_DEFAULTS)
    merged.update(config.get('shaper_cutter_defaults', {}) or {})
    return merged


def build_shaper_cutter_parameters(values: Dict[str, object]) -> ShaperCutterParameters:
    """Create :class:`ShaperCutterParameters` from config/UI style values.

    ``tip_radius_factor`` may be ``None`` or an empty string, meaning "use the
    hob edge radius factor c".
    """

    tip = values.get('tip_radius_factor', SHAPER_FALLBACK_DEFAULTS['tip_radius_factor'])
    if tip is not None and str(tip).strip() == '':
        tip = None
    return ShaperCutterParameters(
        teeth=int(float(values.get('n0', SHAPER_FALLBACK_DEFAULTS['n0']))),
        tip_radius_factor=None if tip is None else float(tip),
        protuberance_factor=float(values.get('protuberance_factor', 0.0) or 0.0),
        profile_shift=float(values.get('profile_shift_x0', 0.0) or 0.0),
        protuberance_angle_deg=optional_float(values.get('protuberance_angle')),
    )


def get_default_gear_pair_parameters(config_data: Dict[str, object] | None = None) -> GearPairParameters:
    """Build a ``GearPairParameters`` instance populated with default values."""

    config = load_app_config() if config_data is None else config_data
    defaults = get_defaults(config)
    segmentation = _build_segmentation(defaults)
    driver, driven = _build_gear_specs(defaults)

    root_fillet_method = str(defaults.get('root_fillet_method', 'rack_trochoid'))
    driven_method = defaults.get('root_fillet_method_2')
    if driven_method in (None, '', 'same', 'same as gear 1'):
        driven_method = None

    shaper_cutter_params = None
    if 'shaper_trochoid' in (root_fillet_method, driven_method):
        shaper_cutter_params = build_shaper_cutter_parameters(get_shaper_defaults(config))

    return GearPairParameters(
        module=float(defaults.get('module_m', FALLBACK_DEFAULTS['module_m'])),
        pressure_angle_deg=float(defaults.get('pressure_angle_alpha', FALLBACK_DEFAULTS['pressure_angle_alpha'])),
        backlash_factor=float(defaults.get('backlash_factor_b', FALLBACK_DEFAULTS['backlash_factor_b'])),
        addendum_factor=float(defaults.get('addendum_factor_a', FALLBACK_DEFAULTS['addendum_factor_a'])),
        dedendum_factor=float(defaults.get('dedendum_factor_d', FALLBACK_DEFAULTS['dedendum_factor_d'])),
        hob_edge_radius=float(defaults.get('hob_edge_radius_c', FALLBACK_DEFAULTS['hob_edge_radius_c'])),
        tooth_edge_radius=float(defaults.get('tooth_edge_radius_e', FALLBACK_DEFAULTS['tooth_edge_radius_e'])),
        driver=driver,
        driven=driven,
        segmentation=segmentation,
        root_fillet_method=root_fillet_method,
        shaper_cutter=shaper_cutter_params,
        driven_fillet_method=driven_method,
        tip_shortening=parse_flag(defaults.get('tip_shortening', False)),
        mating_allowance=float(defaults.get('mating_allowance', FALLBACK_DEFAULTS['mating_allowance'])),
        mating_tool_radius=float(defaults.get('mating_tool_radius') or 0.0),
        mating_tool_neck=float(defaults.get('mating_tool_neck') or 0.0),
        mating_tool_scallop=float(defaults.get('mating_tool_scallop') or 0.0),
        mating_tool_machine=str(defaults.get('mating_tool_machine') or '3+1'),
        mating_tool_entry=str(defaults.get('mating_tool_entry') or 'radial'),
        mating_tool_holder=float(defaults.get('mating_tool_holder') or 0.0),
        mating_tool_length=float(defaults.get('mating_tool_length') or 0.0),
        helix_angle_deg=float(defaults.get('helix_angle_beta') or 0.0),
        helix_hand=str(defaults.get('helix_hand') or 'right'),
        face_width=float(defaults.get('face_width') or 0.0),
        driven_face_width=optional_float(defaults.get('face_width2')),
        axial_offset=float(defaults.get('axial_offset') or 0.0),
        driver_bore_diameter=float(defaults.get('bore_diameter') or 0.0),
        driven_bore_diameter=float(defaults.get('bore_diameter2') or 0.0),
        rim_diameter=optional_float(defaults.get('rim_diameter')),
        herringbone=parse_flag(defaults.get('herringbone', False)),
        herringbone_gap=float(defaults.get('herringbone_gap') or 0.0),
        herringbone_round=float(defaults.get('herringbone_round') or 0.0),
        herringbone_groove_depth=optional_float(defaults.get('herringbone_groove_depth')),
        herringbone_relief=float(defaults.get('herringbone_relief') or 0.0),
        herringbone_relief_length=optional_float(defaults.get('herringbone_relief_length')),
        flank_lines=parse_flank_lines(defaults.get('flank_line_modifications')),
        speed_n1=float(defaults.get('speed_n1') or 0.0),
        torque_t1=float(defaults.get('torque_t1') or 0.0),
        elastic_modulus=float(defaults.get('elastic_modulus_e') or 206000.0),
        poisson_ratio=_or_default(optional_float(defaults.get('poisson_ratio_nu')), 0.3),
        driven_elastic_modulus=optional_float(defaults.get('elastic_modulus_e2')),
        driven_poisson_ratio=optional_float(defaults.get('poisson_ratio_nu2')),
        **{f.attr: optional_float(defaults.get(f.config_key)) for f in RATING_FIELDS},
        center_distance=optional_float(defaults.get('center_distance_aw')),
        driven_addendum_factor=optional_float(defaults.get('addendum_factor_a2')),
        driven_dedendum_factor=optional_float(defaults.get('dedendum_factor_d2')),
        driven_hob_edge_radius=optional_float(defaults.get('hob_edge_radius_c2')),
        driven_tooth_edge_radius=optional_float(defaults.get('tooth_edge_radius_e2')),
        driver_thickness_upper=optional_float(defaults.get('thickness_upper_esns')),
        driver_thickness_lower=optional_float(defaults.get('thickness_lower_esni')),
        driven_thickness_upper=optional_float(defaults.get('thickness_upper_esns2')),
        driven_thickness_lower=optional_float(defaults.get('thickness_lower_esni2')),
        hob_protuberance=float(defaults.get('hob_protuberance_pr') or 0.0),
        hob_protuberance_angle_deg=float(defaults.get('hob_protuberance_angle') or 10.0),
        hob_allowance=float(defaults.get('hob_allowance_q') or 0.0),
        driven_hob_protuberance=optional_float(defaults.get('hob_protuberance_pr2')),
        driven_hob_protuberance_angle_deg=optional_float(defaults.get('hob_protuberance_angle2')),
        driven_hob_allowance=optional_float(defaults.get('hob_allowance_q2')),
        tip_chamfer_height=float(defaults.get('tip_chamfer_hk') or 0.0),
        tip_chamfer_angle_deg=float(defaults.get('tip_chamfer_angle') or 30.0),
        driven_tip_chamfer_height=optional_float(defaults.get('tip_chamfer_hk2')),
        driven_tip_chamfer_angle_deg=optional_float(defaults.get('tip_chamfer_angle2')),
        tip_relief=float(defaults.get('tip_relief_caa') or 0.0),
        tip_relief_diameter=float(defaults.get('tip_relief_dca') or 0.0),
        root_relief=float(defaults.get('root_relief_caf') or 0.0),
        root_relief_diameter=float(defaults.get('root_relief_dcf') or 0.0),
        driven_tip_relief=float(defaults.get('tip_relief_caa2') or 0.0),
        driven_tip_relief_diameter=float(defaults.get('tip_relief_dca2') or 0.0),
        driven_root_relief=float(defaults.get('root_relief_caf2') or 0.0),
        driven_root_relief_diameter=float(defaults.get('root_relief_dcf2') or 0.0),
        profile_slope=float(defaults.get('profile_slope_cha') or 0.0),
        profile_crowning=float(defaults.get('profile_crowning_ca') or 0.0),
        profile_crowning_diameter=float(defaults.get('profile_crowning_dca') or 0.0),
        driven_profile_slope=float(defaults.get('profile_slope_cha2') or 0.0),
        driven_profile_crowning=float(defaults.get('profile_crowning_ca2') or 0.0),
        driven_profile_crowning_diameter=float(defaults.get('profile_crowning_dca2') or 0.0),
        center_x=float(defaults.get('x_0', FALLBACK_DEFAULTS['x_0'])),
        center_y=float(defaults.get('y_0', FALLBACK_DEFAULTS['y_0'])),
    )


def get_default_calculation_params(config_data: Dict[str, object] | None = None) -> Dict[str, object]:
    """Expose defaults using the legacy dictionary schema."""

    params = get_default_gear_pair_parameters(config_data)
    return params.to_calculation_dict()


def get_default_working_directory(config_data: Dict[str, object] | None = None) -> str:
    """Return the default working directory specified in the configuration."""

    defaults = get_defaults(config_data)
    return str(defaults.get('working_directory', FALLBACK_DEFAULTS['working_directory']))


def resolve_working_directory(path: str) -> str:
    """Resolve a working directory; relative paths are relative to the project root.

    The project root is the folder that holds ``config.json``.  Using it for
    both the GUI and the headless mode makes the output location independent
    of the directory the program was started from.
    """

    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(os.path.dirname(get_config_path()), path))


def config_with_inputs(config_data: Dict[str, object], inputs: Dict[str, object]) -> Dict[str, object]:
    """Return a copy of ``config_data`` with GUI-style ``inputs`` laid over its defaults.

    ``inputs`` is what :func:`load_params` returns (a parameter file, an old
    ``Inputs.dat`` or the ``inputs`` block of a result record).  Gear values use
    the same keys as ``defaults`` in ``config.json``; the shaper cutter values
    carry a ``shaper_`` prefix.  Keys that are not gear inputs (such as the pin
    diameters or the working directory) are left out; values missing from
    ``inputs`` keep the configuration default, except the shape tolerance of an
    older file (:func:`drawn_with_counts`).
    """

    config = dict(config_data or {})
    defaults = dict(config.get('defaults', {}) or {})
    for key in FALLBACK_DEFAULTS:
        if key != 'working_directory' and key in inputs:
            defaults[key] = inputs[key]
    if drawn_with_counts(inputs):
        defaults['shape_tolerance'] = None
    config['defaults'] = defaults

    shaper = dict(config.get('shaper_cutter_defaults', {}) or {})
    for key in SHAPER_FALLBACK_DEFAULTS:
        if 'shaper_' + key in inputs:
            shaper[key] = inputs['shaper_' + key]
    config['shaper_cutter_defaults'] = shaper
    return config


def pin_diameters_from_inputs(inputs: Dict[str, object]) -> Tuple[float | None, float | None]:
    """Pin diameters for gear 1 and 2 from GUI-style ``inputs`` (blank or missing = ideal pin)."""

    values = []
    for key in ('pin_diameter_1', 'pin_diameter_2'):
        raw = inputs.get(key)
        if raw is None or str(raw).strip() == '':
            values.append(None)
            continue
        value = float(raw)
        if not value > 0:
            raise ValueError(f"{key} must be positive (got {raw}).")
        values.append(value)
    return values[0], values[1]


# Inputs of the skiving cutter: key in the files and the GUI, field of SkivingCutterParameters.
SKIVING_KEYS = (('skiving_teeth', 'teeth'), ('skiving_shaft_angle', 'shaft_angle_deg'),
                ('skiving_rake_angle', 'rake_angle_deg'), ('skiving_relief_angle', 'relief_angle_deg'),
                ('skiving_profile_shift', 'profile_shift'), ('skiving_width', 'width'))


def skiving_parameters(inputs: Dict[str, object]) -> SkivingCutterParameters:
    """The skiving cutter asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    values = {}
    for key, name in SKIVING_KEYS:
        value = optional_float(inputs.get(key))
        if value is not None:
            values[name] = value
    return SkivingCutterParameters(**values)


# Values of RackParameters by their input key without "rack_": blank = the default, and amounts (blank = 0).
RACK_LENGTHS = ('length', 'height', 'tip_relief_start', 'root_relief_start', 'crowning_centre')
RACK_AMOUNTS = ('tip_relief', 'root_relief', 'profile_slope', 'profile_crowning')


def rack_parameters(inputs: Dict[str, object]) -> RackParameters:
    """The rack asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    teeth = optional_float(inputs.get('rack_teeth'))
    if teeth is not None and teeth != int(teeth):
        raise ValueError(f"The number of teeth of the rack must be a whole number (got {teeth:g}).")
    values = {name: optional_float(inputs.get(f'rack_{name}')) for name in RACK_LENGTHS}
    values.update({name: optional_float(inputs.get(f'rack_{name}')) or 0.0 for name in RACK_AMOUNTS})
    return RackParameters(teeth=None if teeth is None else int(teeth), **values)


def file_asks_for_rack(path: str | None) -> bool:
    """Whether a parameter file was saved with the rack switched on (False for an unreadable one)."""

    if path is None:
        return False
    ok, values = load_params(path)
    try:
        return ok and parse_flag(values.get('rack'))
    except ValueError:
        return False


def rack_inputs(rack: RackParameters) -> Dict[str, object]:
    """The inverse of :func:`rack_parameters`, with the rack switched on."""

    return {'rack': 'on', **{f'rack_{name}': '' if value is None or value == 0 and name in RACK_AMOUNTS else value
                             for name, value in
                             ((name, getattr(rack, name)) for name in ('teeth', *RACK_LENGTHS, *RACK_AMOUNTS))}}


def save_params(path: str, params_dict: Dict[str, object]) -> Tuple[bool, str]:
    """Save GUI parameter values as JSON to ``path``."""

    try:
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as file:
            json.dump(params_dict, file, indent=4, ensure_ascii=False)
        return True, f"Parameters saved to {path}"
    except OSError as error:
        return False, f"Error saving parameters: {error}"


def load_params(path: str) -> Tuple[bool, Dict[str, object] | str]:
    """Load GUI parameter values from ``path``.

    Accepts a parameter file written by *Save* (including the old
    ``Inputs.dat``) and the ``.json`` record written next to every result,
    whose values are stored under ``"inputs"``.
    """

    if not os.path.exists(path):
        return False, f"File not found: {path}"

    try:
        with open(path, 'r', encoding='utf-8') as file:
            loaded_data = json.load(file)
    except json.JSONDecodeError:
        return False, f"Error: The file {path} is not a valid JSON file."
    except OSError as error:
        return False, f"Failed to load parameters: {error}"

    if not isinstance(loaded_data, dict):
        return False, f"Error: The file {path} does not contain FGPG parameters."
    if isinstance(loaded_data.get('inputs'), dict):
        loaded_data = loaded_data['inputs']
    if 'shaper_teeth_n0' in loaded_data:  # key used by FGPG 2.2.x files
        loaded_data.setdefault('shaper_n0', loaded_data.pop('shaper_teeth_n0'))
    return True, loaded_data
