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
from typing import Dict, Iterable, List, NoReturn, Optional, Tuple

from ..core.bevel_blank import BEVEL_OPTIONS
from ..core.cycloidal import CycloidalParameters
from ..core.models import PAIR_OPTIONS, GearPairParameters
from ..core.options import options_of
from ..core.planetary import NOT_USED, PlanetaryParameters
from ..core.rack import RackParameters

# argparse destinations that a headless bevel run reads.
BEVEL_COMMON = frozenset((
    'headless', 'bevel', 'output_dir', 'name', 'step', 'step_tolerance', 'dxf_reference',
    *(one.dest for one in PAIR_OPTIONS if one.bevel),
    *(one.dest for one in BEVEL_OPTIONS if one.group == 'bevel')))
# Those that only a spiral bevel pair (``--spiral-angle``) reads.
SPIRAL_ONLY = tuple(one.dest for one in BEVEL_OPTIONS if one.group == 'spiral')
# Those that only a bevel pair (``--bevel``) reads.
BEVEL_ONLY = tuple(one.dest for one in BEVEL_OPTIONS if one.flag)

# Those that only a rack (``--rack``) reads, and the options of a gear pair that it does not read.
RACK_OPTIONS = options_of(RackParameters)
RACK_ONLY = tuple(one.dest for one in RACK_OPTIONS)
NOT_FOR_RACK = (*(one.dest for one in PAIR_OPTIONS if one.rack is not True),
                'pin_diameter_2', 'dxf_sections')

# The same of a planetary set (``--planetary``) and of a cycloidal reducer (``--cycloid``).
PLANETARY_OPTIONS = options_of(PlanetaryParameters)
PLANETARY_ONLY = tuple(one.dest for one in PLANETARY_OPTIONS)
NOT_FOR_PLANETARY = (*(one.dest for one in PAIR_OPTIONS if one.key in NOT_USED), 'dxf_sections', 'tool_shapes')
CYCLOID_OPTIONS = options_of(CycloidalParameters)
CYCLOID_ONLY = tuple(one.dest for one in CYCLOID_OPTIONS)
FOR_CYCLOID = frozenset(('headless', 'cycloid', 'output_dir', 'name', 'params', 'step', 'dxf_reference',
                         'shape_tolerance', *CYCLOID_ONLY))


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


def check_planetary(given: Dict[str, str]) -> None:
    """Raise ``ValueError`` for options that a planetary set would ignore."""

    unused = flags(given, NOT_FOR_PLANETARY)
    if unused:
        raise ValueError(f"not used by a planetary set: {unused}. Leave out these options (or --planetary, for a gear "
                         "pair)." + (" The ring has --ring-rim-diameter." if 'rim_diameter' in given else ""))


def check_cycloid(given: Dict[str, str]) -> None:
    """Raise ``ValueError`` for options that a cycloidal reducer would ignore."""

    unused = flags(given, [name for name in given if name not in FOR_CYCLOID])
    if unused:
        raise ValueError(f"not used by a cycloidal reducer: {unused}. Leave out these options (or --cycloid, for a "
                         "gear pair).")


def check_needs(asked: Dict[str, object], holder) -> None:
    """Raise ``ValueError`` for an option of a rack, planetary set or cycloidal reducer (the dataclass
    ``holder``) that was given, by its key in ``asked``, without the one it depends on."""

    options = options_of(type(holder))
    flag_of = {one.name_of_field: one.flag for one in options}
    for one in options:
        if one.needs and one.key in asked and not getattr(holder, one.needs):
            raise ValueError(f"{one.flag} has no effect without {flag_of[one.needs]}.")


def conditions(params: GearPairParameters, rack: bool = False, ring_method: Optional[str] = None) -> Dict[str, Tuple[object, str]]:
    """What :attr:`.options.Option.needs` can name: ``{name: (whether it is so, the options for it)}``.

    Every input is there by its field (met when its value is not 0 or off), and the
    conditions that take more than one input.  ``ring_method``: the fillet method of the ring of a
    planetary set, or of the rack.
    """

    methods = (params.fillet_method_for('driver'), params.fillet_method_for('driven'), ring_method)
    mating = 'mating_optimized' in methods
    chamfers = [params.tip_chamfer(gear, rack=rack)[0] > 0 for gear in ('driver', 'driven')]
    hobs = [params.protuberance(gear)[0] > 0 for gear in ('driver', 'driven')]
    ring = params.driven.teeth < 0
    return {
        **{one.name_of_field: (one.value_in(params), one.flag) for one in PAIR_OPTIONS if not one.owner},
        'shaper_trochoid': ('shaper_trochoid' in methods, "--fillet-method shaper_trochoid"),
        'mating_optimized': (mating, "--fillet-method mating_optimized" + (" or --rack-fillet-method mating_optimized" if rack else "")),
        'end_mill': (mating and params.mating_tool_radius > 0, "--fillet-method mating_optimized and --tool-radius"),
        'chamfer': (any(chamfers), "--tip-chamfer"),
        'chamfer2': (chamfers[1], "--tip-chamfer-2" if ring and not rack else "--tip-chamfer or --tip-chamfer-2"),
        'hob': (any(hobs), "--protuberance"),
        'hob2': (hobs[1], "--protuberance or --protuberance-2"),
        'internal': (ring, "an internal gear 2 (--z2 below 0)"),
    }


def check_cylindrical(params: GearPairParameters, overrides: Dict[str, object],
                      cutter_teeth: Optional[int] = None, rack: bool = False,
                      ring_method: Optional[str] = None) -> None:
    """Raise ``ValueError`` for direct values that this cylindrical pair (``rack``: gear 1
    and a rack; ``ring_method``: see :func:`conditions`) does not use.

    ``overrides`` are the values given directly (see ``main.run_headless_mode``), ``params``
    the complete inputs, so that an option may depend on a value from the configuration or a
    parameter file.  A value of 0 means "none" and is always accepted.
    """

    values = {**overrides, 'cutter_teeth': cutter_teeth}
    unused: Dict[str, List[str]] = {}
    known = conditions(params, rack, ring_method)
    for one in PAIR_OPTIONS:
        if one.needs and values.get(one.dest) and not known[one.needs][0]:
            unused.setdefault(one.needs, []).append(one.flag)
    if unused:
        problems = [f"{', '.join(options)} (needs {known[needs][1]})" for needs, options in unused.items()]
        raise ValueError(f"these options would have no effect: {'; '.join(problems)}.")
