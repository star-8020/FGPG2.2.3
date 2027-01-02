"""Helpers for loading and persisting Fine Gear Profile Generator settings."""

from __future__ import annotations

import json
import os
from typing import Dict, Tuple

from ..core.models import (
    PAIR_OPTIONS,
    GearPairParameters,
    ShaperCutterParameters,
    SkivingCutterParameters,
)
from ..core.cycloidal import CycloidalParameters
from ..core.options import Option, options_of, parse_flag
from ..core.planetary import PlanetaryParameters
from ..core.rack import RackParameters

DEFAULT_CONFIG_FILENAME = 'config.json'

SEGMENT_COUNT_KEYS = ('seg_involute', 'seg_edge_r', 'seg_root_r')
# The shaper cutter's keys have this prefix in settings files and none under
# ``shaper_cutter_defaults`` in config.json.
SHAPER_PREFIX = 'shaper_'
CUTTER_OPTIONS = tuple(one for one in PAIR_OPTIONS if one.owner == 'shaper_cutter')

# What FGPG starts with where config.json says nothing, from the definitions of the inputs.
FALLBACK_DEFAULTS = {**{one.key: one.default for one in PAIR_OPTIONS if one not in CUTTER_OPTIONS},
                     'working_directory': './result/'}
SHAPER_FALLBACK_DEFAULTS = {one.key.removeprefix(SHAPER_PREFIX): one.default for one in CUTTER_OPTIONS}
# Shape tolerance in mm (0.1 um; FGPG's choice, see "Shape tolerance" in the README).
DEFAULT_SHAPE_TOLERANCE = FALLBACK_DEFAULTS['shape_tolerance']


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


def get_shaper_defaults(config_data: Dict[str, object] | None = None) -> Dict[str, object]:
    """Return the shaper cutter defaults merged with the built-in fallbacks."""

    config = load_app_config() if config_data is None else config_data
    merged = dict(SHAPER_FALLBACK_DEFAULTS)
    merged.update(config.get('shaper_cutter_defaults', {}) or {})
    return merged


def build_shaper_cutter_parameters(values: Dict[str, object]) -> ShaperCutterParameters:
    """Create :class:`ShaperCutterParameters` from config/UI style values.

    ``values`` have the keys of ``shaper_cutter_defaults``; a missing one has its default.
    ``tip_radius_factor`` may be ``None`` or an empty string, meaning "use the
    hob edge radius factor c".
    """

    return ShaperCutterParameters(**{
        one.name_of_field: one.value_from(values.get(one.key.removeprefix(SHAPER_PREFIX), one.default))
        for one in CUTTER_OPTIONS})


def get_default_gear_pair_parameters(config_data: Dict[str, object] | None = None) -> GearPairParameters:
    """Build a ``GearPairParameters`` instance populated with default values."""

    config = load_app_config() if config_data is None else config_data
    defaults, cutter = get_defaults(config), get_shaper_defaults(config)

    def given(one: Option) -> object:
        return cutter[one.key.removeprefix(SHAPER_PREFIX)] if one in CUTTER_OPTIONS else defaults[one.key]

    return GearPairParameters.from_options(given)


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
        if SHAPER_PREFIX + key in inputs:
            shaper[key] = inputs[SHAPER_PREFIX + key]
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


def _from_inputs(cls: type, inputs: Dict[str, object]):
    """The dataclass ``cls`` from GUI-style ``inputs`` (blank or missing = the default)."""

    return cls(**{one.name_of_field: one.value_from(inputs.get(one.key)) for one in options_of(cls)})


def skiving_parameters(inputs: Dict[str, object]) -> SkivingCutterParameters:
    """The skiving cutter asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    return _from_inputs(SkivingCutterParameters, inputs)


def rack_parameters(inputs: Dict[str, object]) -> RackParameters:
    """The rack asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    return _from_inputs(RackParameters, inputs)


def planetary_parameters(inputs: Dict[str, object]) -> PlanetaryParameters:
    """The planetary set asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    return _from_inputs(PlanetaryParameters, inputs)


def cycloidal_parameters(inputs: Dict[str, object]) -> CycloidalParameters:
    """The cycloidal reducer asked for in GUI-style ``inputs`` (blank or missing = its default)."""

    return _from_inputs(CycloidalParameters, inputs)


# What a run makes instead of a gear pair when a parameter file has one of these switched on.
FILE_MODES = ('rack', 'planetary', 'cycloid')


def file_asks_for(path: str | None, mode: str) -> bool:
    """Whether a parameter file was saved with a mode of :data:`FILE_MODES` on (False for an unreadable one)."""

    if path is None:
        return False
    ok, values = load_params(path)
    try:
        return ok and parse_flag(values.get(mode))
    except ValueError:
        return False


def rack_inputs(rack: RackParameters) -> Dict[str, object]:
    """The inverse of :func:`rack_parameters`, with the rack switched on."""

    return _mode_inputs('rack', rack)


def planetary_inputs(asked: PlanetaryParameters) -> Dict[str, object]:
    """The inverse of :func:`planetary_parameters`, with the planetary set switched on."""

    return _mode_inputs('planetary', asked)


def cycloidal_inputs(asked: CycloidalParameters) -> Dict[str, object]:
    """The inverse of :func:`cycloidal_parameters`, with the cycloidal reducer switched on."""

    return _mode_inputs('cycloid', asked)


def _mode_inputs(mode: str, asked) -> Dict[str, object]:
    return {mode: 'on', **{one.key: '' if one.value_in(asked) == one.default else one.value_in(asked)
                           for one in options_of(type(asked))}}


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
