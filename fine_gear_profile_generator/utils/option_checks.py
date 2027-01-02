"""Command-line options that would have no effect are errors, not silently ignored.

An option given for another kind of gear pair, or without the option it depends on
(``--spiral-hand`` without ``--spiral-angle``), used to be ignored: the run made another
gear than the one asked for and still ended with exit code 0.  The checks here raise
``ValueError`` before anything is generated or written.

Only options given on the command line are checked.  Values from ``config.json`` or a
parameter file may be there without being used, as in the GUI's input fields.
"""

from __future__ import annotations

import argparse
import difflib
from typing import Dict, Iterable, List, NoReturn, Optional

from ..core.models import RATING_FIELDS, GearPairParameters

# argparse destinations that a headless bevel run reads.
BEVEL_COMMON = frozenset((
    'headless', 'bevel', 'output_dir', 'name', 'module', 'z1', 'z2', 'x1', 'x2', 'face_width',
    'pressure_angle', 'backlash', 'a', 'd', 'c', 'bore', 'bore2', 'step', 'step_tolerance', 'dxf_reference',
    'shaft_angle', 'spiral_angle', 'bevel_tip_cone'))
# Those that only a spiral bevel pair (``--spiral-angle``) reads.
SPIRAL_ONLY = (
    'spiral_hand', 'cutter_radius', 'bevel_depth', 'bevel_cutting', 'blade_groups',
    'lengthwise_crowning1', 'lengthwise_crowning2', 'bevel_profile_crowning1', 'bevel_profile_crowning2',
    'bevel_bias1', 'bevel_bias2', 'blade_angle_relief1', 'blade_angle_relief2')
# Those that only a bevel pair (``--bevel``) reads.
BEVEL_ONLY = ('shaft_angle', 'spiral_angle', 'bevel_tip_cone') + SPIRAL_ONLY

# Those that only a rack (``--rack``) reads, and the options of a gear pair that it does not read.
RACK_ONLY = ('rack_teeth', 'rack_length', 'rack_height', 'rack_tip_relief', 'rack_tip_relief_start',
             'rack_root_relief', 'rack_root_relief_start', 'rack_profile_slope', 'rack_profile_crowning',
             'rack_crowning_centre')
NOT_FOR_RACK = (
    'z2', 'x2', 'center_distance', 'tip_shortening', 'bore2', 'rim_diameter', 'fillet_method_2', 'esns2', 'esni2',
    'protuberance2', 'protuberance_angle2', 'allowance2', 'tip_relief2', 'tip_relief_d2', 'root_relief2',
    'root_relief_d2', 'profile_slope2', 'profile_crowning2', 'profile_crowning_d2', 'pin_diameter_2', 'torque_t1',
    'elastic_modulus', 'elastic_modulus2', 'poisson_ratio', 'poisson_ratio2', 'dxf_sections', 'tool_shapes',
    'herringbone', 'herringbone_gap', 'herringbone_round', 'herringbone_groove_depth', 'herringbone_relief',
    'herringbone_relief_length', 'mating_allowance', 'tool_radius', 'tool_neck', 'tool_scallop', 'tool_machine',
    'tool_entry', 'tool_holder', 'tool_length', *(f.attr for f in RATING_FIELDS))


class HelpFormatter(argparse.HelpFormatter):
    """The usual help, with the lines of the examples at its end left as they are."""

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        if text.startswith("examples:"):
            return "".join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)


class OptionParser(argparse.ArgumentParser):
    """An argument parser whose errors say what is wrong, not the usage of a hundred options."""

    def error(self, message: str) -> NoReturn:
        """Print the reason, the nearest options for an unknown one, and where the help is; exit code 2."""

        known = [flag for action in self._actions for flag in action.option_strings if flag.startswith('--')]
        lines = [f"{self.prog}: error: {message}"]
        if message.startswith("unrecognized arguments"):
            for word in message.split():
                near = difflib.get_close_matches(word.split('=')[0], known, n=3, cutoff=0.75) if word.startswith('--') else []
                if near:
                    lines.append(f"Did you mean {' or '.join(near)} instead of {word.split('=')[0]}?")
        lines.append("--help lists all options.")
        self.exit(2, "\n".join(lines) + "\n")


def given_options(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Dict[str, str]:
    """The options given on the command line: ``{destination: '--flag'}``, in the parser's order."""

    return {action.dest: action.option_strings[0] for action in parser._actions
            if action.option_strings and hasattr(args, action.dest)
            and getattr(args, action.dest) != action.default}


def flags(given: Dict[str, str], names: Iterable[str]) -> str:
    """The flags of those ``names`` that were given, as text ('' for none)."""

    return ", ".join(given[name] for name in names if name in given)


def check_bevel(given: Dict[str, str], face_hobbing: bool) -> None:
    """Raise ``ValueError`` for options that this bevel run would ignore."""

    unused = flags(given, [name for name in given if name not in BEVEL_COMMON and name not in SPIRAL_ONLY])
    if unused:
        raise ValueError(f"not used by a bevel gear pair: {unused}. Leave out these options (or --bevel, "
                         f"for a cylindrical pair).")
    if 'spiral_angle' not in given:
        unused = flags(given, SPIRAL_ONLY)
        if unused:
            raise ValueError(f"only for spiral bevel gears: {unused}. Give the mean spiral angle too, for "
                             f"example --spiral-angle 35, or leave out these options for a straight bevel pair "
                             f"(which always has tapered depth).")
    elif 'blade_groups' in given and not face_hobbing:
        raise ValueError("--blade-groups is for face hobbing (give --bevel-cutting face-hobbing).")


def check_rack(given: Dict[str, str]) -> None:
    """Raise ``ValueError`` for options that a run with a rack would ignore."""

    unused = flags(given, NOT_FOR_RACK)
    if unused:
        raise ValueError(f"not used by a rack and its pinion: {unused}. Leave out these options (or --rack, for a "
                         "gear pair)."
                         + (" A rack has its own profile modifications, --rack-tip-relief and the others."
                            if any(key in given for key in ('tip_relief2', 'root_relief2', 'profile_slope2',
                                                            'profile_crowning2')) else ""))


def check_rack_modifications(asked: Dict[str, object], rack) -> None:
    """Raise ``ValueError`` for a start or centre given without the modification of the ``rack``."""

    for start, amount in (("tip_relief_start", "tip_relief"), ("root_relief_start", "root_relief"),
                          ("crowning_centre", "profile_crowning")):
        if f"rack_{start}" in asked and not getattr(rack, amount):
            raise ValueError(f"--rack-{start.replace('_', '-')} has no effect without "
                             f"--rack-{amount.replace('_', '-')}.")


def check_cylindrical(params: GearPairParameters, overrides: Dict[str, object],
                      cutter_teeth: Optional[int] = None, rack: bool = False) -> None:
    """Raise ``ValueError`` for direct values that this cylindrical pair (``rack``: gear 1
    and a rack) does not use.

    ``overrides`` are the values given directly (see ``main.run_headless_mode``), ``params``
    the complete inputs, so that an option may depend on a value from the configuration or a
    parameter file.  A value of 0 means "none" and is always accepted.
    """

    methods = (params.fillet_method_for('driver'), params.fillet_method_for('driven'))
    mating = 'mating_optimized' in methods
    chamfers = [params.tip_chamfer(gear, rack=rack)[0] > 0 for gear in ('driver', 'driven')]
    hobs = [params.protuberance(gear)[0] > 0 for gear in ('driver', 'driven')]
    rules = [
        ({'helix_hand': '--helix-hand'}, params.helix_angle_deg, "--helix-angle"),
        ({'herringbone_gap': '--herringbone-gap', 'herringbone_round': '--herringbone-round',
          'herringbone_groove_depth': '--herringbone-groove-depth', 'herringbone_relief': '--herringbone-relief',
          'herringbone_relief_length': '--herringbone-relief-length'}, params.herringbone, "--herringbone"),
        ({'cutter_teeth': '--cutter-teeth', 'cutter_tip_radius': '--cutter-tip-radius',
          'cutter_protuberance': '--cutter-protuberance', 'cutter_shift': '--cutter-shift',
          'cutter_protuberance_angle': '--cutter-protuberance-angle'},
         'shaper_trochoid' in methods, "--fillet-method shaper_trochoid"),
        ({'mating_allowance': '--mating-allowance', 'tool_radius': '--tool-radius'}, mating,
         "--fillet-method mating_optimized"),
        ({'tool_neck': '--tool-neck', 'tool_scallop': '--tool-scallop', 'tool_machine': '--tool-machine',
          'tool_entry': '--tool-entry', 'tool_holder': '--tool-holder', 'tool_length': '--tool-length'},
         mating and params.mating_tool_radius > 0, "--fillet-method mating_optimized and --tool-radius"),
        ({'chamfer_angle': '--tip-chamfer-angle'}, any(chamfers), "--tip-chamfer"),
        ({'chamfer_angle2': '--tip-chamfer-angle-2'}, chamfers[1],
         "--tip-chamfer-2" if params.driven.teeth < 0 and not rack else "--tip-chamfer or --tip-chamfer-2"),
        ({'protuberance_angle': '--protuberance-angle'}, any(hobs), "--protuberance"),
        ({'protuberance_angle2': '--protuberance-angle-2'}, hobs[1], "--protuberance or --protuberance-2"),
        ({'tip_relief_d': '--tip-relief-diameter'}, params.tip_relief, "--tip-relief"),
        ({'root_relief_d': '--root-relief-diameter'}, params.root_relief, "--root-relief"),
        ({'tip_relief_d2': '--tip-relief-diameter-2'}, params.driven_tip_relief, "--tip-relief-2"),
        ({'root_relief_d2': '--root-relief-diameter-2'}, params.driven_root_relief, "--root-relief-2"),
        ({'profile_crowning_d': '--profile-crowning-diameter'}, params.profile_crowning, "--profile-crowning"),
        ({'profile_crowning_d2': '--profile-crowning-diameter-2'}, params.driven_profile_crowning,
         "--profile-crowning-2"),
        ({'rim_diameter': '--rim-diameter'}, params.driven.teeth < 0, "an internal gear 2 (--z2 below 0)"),
    ]
    values = {**overrides, 'cutter_teeth': cutter_teeth}
    problems: List[str] = []
    for options, used, needs in rules:
        unused = flags({name: flag for name, flag in options.items() if values.get(name)}, options)
        if unused and not used:
            problems.append(f"{unused} (needs {needs})")
    if problems:
        raise ValueError(f"these options would have no effect: {'; '.join(problems)}.")
