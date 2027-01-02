"""Entry point module for the Fine Gear Profile Generator application.

Run it as a module from the project root::

    python -m fine_gear_profile_generator.main             # GUI
    python -m fine_gear_profile_generator.main --headless  # no GUI

The GUI (Tkinter) is imported only when it is needed, so the headless mode
also works on machines without Tk.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from typing import Dict, Iterable, Optional

from . import cad
from .core import gear_core, inspection, model3d, segmentation
from .core.bevel_blank import BEVEL_OPTIONS, BevelGearPair, SpiralBevelPair, backlash_thickness
from .core.models import (PAIR_OPTIONS, PARTS, SkivingCutterParameters, labelled_notes, shape_tolerance,
                          unchecked_parameters)
from .core.options import Option, options_of
from .io import dxf_exporter, image_exporter, step_exporter, tool_exporter, toolpath_exporter
from .utils import config_manager, option_checks, output_naming


def _apply_overrides(params, overrides: Dict[str, object], options: Iterable[Option] = PAIR_OPTIONS):
    """Put direct values (:attr:`.core.options.Option.dest`: value) over those of ``params``.

    ``None`` and missing entries are ignored.
    """

    values: Dict[str, object] = {}
    parts: Dict[str, Dict[str, object]] = {}
    for one in options:
        value = overrides.get(one.dest)
        if value is not None:
            into = parts.setdefault(one.owner, {}) if one.owner else values
            into[one.name_of_field] = one.read(value) if one.read else value
    for name, own in parts.items():
        # dataclasses.replace re-runs __post_init__, so every value is validated.
        values[name] = replace(getattr(params, name) or PARTS[name](), **own)
    return replace(params, **values) if values else params


def _with_params_file(config_data: dict, params_file: Optional[str]) -> tuple:
    """``(configuration with the file's values over its defaults, the file's values)``."""

    if params_file is None:
        return config_data, {}
    ok, loaded = config_manager.load_params(params_file)
    if not ok:
        raise ValueError(loaded)
    return config_manager.config_with_inputs(config_data, loaded), loaded


def _given_parameters(config_data: dict, overrides: Dict[str, object], cutter: bool = False):
    """The inputs of a cylindrical run: the configuration with the direct values over it, with the shaper
    cutter where a gear is cut by one or ``cutter`` is set.

    Call it inside ``unchecked_parameters()`` and check the result with ``replace(params)``.
    """

    params = config_manager.get_default_gear_pair_parameters(config_data)
    methods = ('fillet_method', 'fillet_method_2')
    params = _apply_overrides(params, overrides, [one for one in PAIR_OPTIONS if one.dest in methods])
    if params.shaper_cutter is None and (cutter or 'shaper_trochoid' in (
            params.fillet_method_for('driver'), params.fillet_method_for('driven'))):
        params = replace(params, shaper_cutter=config_manager.build_shaper_cutter_parameters(
            config_manager.get_shaper_defaults(config_data)))
    return _apply_overrides(params, overrides)


def run_headless_mode(
    output_dir: Optional[str] = None,
    fillet_method: Optional[str] = None,
    cutter_teeth: Optional[int] = None,
    name: Optional[str] = None,
    pin_diameters: tuple = (None, None),
    tip_shortening: Optional[bool] = None,
    params_file: Optional[str] = None,
    overrides: Optional[dict] = None,
    dxf_reference: bool = False,
    dxf_sections: bool = False,
    step: bool = False,
    step_tolerance: float = 0.0,
    tool_shapes: bool = False,
    skiving: Optional[dict] = None,
) -> int:
    """Generate a gear pair without a GUI (config.json defaults or a parameter file).

    Args:
        output_dir: Output directory.  Defaults to ``working_directory`` from
            ``config.json``; relative paths are resolved against the project root.
        fillet_method: Overrides ``root_fillet_method`` from the configuration.
        cutter_teeth: Overrides the shaper cutter tooth count.
        name: Base name of the output files.  By default a unique name with the
            gear data and a time stamp is used, so earlier results are kept.
        pin_diameters: Pin (or ball) diameters in mm for gear 1 and gear 2;
            ``None`` uses the ideal pin.
        tip_shortening: Overrides ``tip_shortening`` from the configuration.
        params_file: A parameter file, an old ``Inputs.dat`` or a result
            ``.json`` record (the files the GUI's *Load* accepts).  Its values
            replace the ``config.json`` defaults; values it does not hold keep
            the defaults.  The other arguments still override it.
        overrides: Direct values by :attr:`.core.options.Option.dest`: ``module``, ``z1``, ``z2``,
            ``x1``, ``x2`` and the others of :data:`.core.models.PAIR_OPTIONS`
            (for example ``a2``, ``d2``, ``c2``, ``e2`` for the basic rack of
            gear 2, ``esns``/``esni`` for the thickness limits); ``None``
            entries are ignored.  A centre distance sets ``x2`` (the given
            ``x2`` is not used).  They override the file.
        dxf_reference: Add the ``REFERENCE`` layer (operating pitch circles,
            gear centres, line of centres) to the DXF.
        dxf_sections: For a helical pair, also write ``<name>_sections.dxf``
            with the transverse, normal and axial sections of one tooth space of
            each gear (ISO 21771-1, Annex E).
        step: Also write the solids as STEP files: ``<name>.step`` (both gears in
            mesh), ``<name>_gear1.step`` and ``<name>_gear2.step``.  Needs the
            optional CAD layer and the face width.
        step_tolerance: 0 for the full model; otherwise lighter STEP files whose tooth
            surfaces stay within this distance (mm) of it.
        tool_shapes: Also write the cutting tools of both gears (``io.tool_exporter``) as DXF
            files, with ``step`` as STEP files too, and their dimensions as ``<name>_tools.txt``.
        skiving: Values of the skiving cutter (the keys of its inputs, ``skiving_teeth`` ...) for
            ``tool_shapes``; ``None`` entries keep those of the parameter file or the defaults.

    Returns:
        Process exit code (0 on success).
    """

    print("Running in headless mode...")

    reserved = None  # (folder, base name) held by output_naming.reserve_basename
    config_data = config_manager.load_app_config()
    if step and not step_exporter.available():
        print(f"An error occurred during the headless run: {cad.INSTALL_HINT}", file=sys.stderr)
        return 1

    try:
        config_data, loaded = _with_params_file(config_data, params_file)
        if params_file is not None:
            file_pins = config_manager.pin_diameters_from_inputs(loaded)
            pin_diameters = tuple(
                given if given is not None else from_file
                for given, from_file in zip(pin_diameters, file_pins, strict=True)
            )
        # The values of the file and of the command line are checked together (issue #128).
        with unchecked_parameters():
            params = _given_parameters(config_data, {**(overrides or {}), 'fillet_method': fillet_method,
                                                     'cutter_teeth': cutter_teeth, 'tip_shortening': tip_shortening})
        params = replace(params)
        option_checks.check_cylindrical(params, overrides or {}, cutter_teeth)
        step_exporter.check_tolerance(step_tolerance)
        cutter_wanted = _skiving_cutter(config_data, loaded, skiving) if tool_shapes else None

        working_dir = config_manager.resolve_working_directory(
            output_dir or config_manager.get_default_working_directory(config_data)
        )
        os.makedirs(working_dir, exist_ok=True)

        # A given centre distance sets the profile shift of gear 2.
        params = gear_core.resolve_center_distance(params)
        result = gear_core.generate_gear_pair(params)
        segmentation.pair_accuracy(result)  # shape error of the splines, for the report
        analysis = result.analysis
        dims = inspection.inspect_gear_pair(params, result, pin_diameters)
        base = name
        if not base:
            base = output_naming.reserve_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_parameters(params)))
            reserved = (working_dir, base)

        image_path = image_exporter.export_gear_pair_to_image(
            working_dir,
            result.gear1,
            result.gear2,
            analysis.center_distance,
            params.module,
            params.driver.teeth,
            params.driven.teeth,
            params.center_x,
            params.center_y,
            filename=base + '.png',
        )
        dxf_path = dxf_exporter.export_gear_pair_to_dxf(
            working_dir,
            result.gear1,
            result.gear2,
            analysis.center_distance,
            params.center_x,
            params.center_y,
            filename=base + '.dxf',
            include_reference=dxf_reference,
        )
        outputs = {'png': os.path.basename(image_path), 'dxf': os.path.basename(dxf_path)}
        if dxf_sections:
            sections_path = dxf_exporter.export_pair_sections_to_dxf(
                working_dir, params, result, filename=base + '_sections.dxf')
            if sections_path is not None:
                outputs['dxf_sections'] = os.path.basename(sections_path)
                print(f"Wrote {sections_path}")
            else:
                print("Note: --dxf-sections applies to helical gears only; no section file written.")
        step_paths, step_report = [], []
        if step:
            step_paths = step_exporter.export_gear_pair_to_step(working_dir, params, result, base,
                                                                step_tolerance, step_report)
            outputs['step'] = [os.path.basename(path) for path in step_paths]
        tool_path_files = toolpath_exporter.export_tool_paths(working_dir, result, base)
        if tool_path_files:
            outputs['tool_path'] = [os.path.basename(path) for path in tool_path_files]
        tool_files = None
        if tool_shapes:
            tool_files = tool_exporter.export_tools(working_dir, params, result, base, cutter_wanted, step)
            outputs['tools'] = [os.path.basename(path) for path in tool_files.paths]
        record_path = os.path.join(working_dir, base + '.json')
        record_inputs = output_naming.inputs_from_parameters(params)
        for key, value in zip(('pin_diameter_1', 'pin_diameter_2'), pin_diameters, strict=True):
            record_inputs[key] = '' if value is None else value
        if tool_files is not None:
            record_inputs['tool_shapes'] = 'on'
            record_inputs.update({one.key: one.value_in(cutter_wanted)
                                  for one in options_of(SkivingCutterParameters)})
        output_naming.write_run_record(
            record_path,
            record_inputs,
            result,
            outputs,
            dims,
            None if tool_files is None else tool_files.to_dict(),
        )
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1

    print(f"Fillet method   : {params.root_fillet_method}")
    transverse = " transverse" if params.helix_angle_deg else ""
    print(f"Contact ratio   : {analysis.contact_ratio:.4f} (nominal{transverse}, tip to tip)")
    print(f"Contact ratio   : {analysis.contact_ratio_drawn:.4f} (over the drawn involute flanks)")
    if params.helix_angle_deg:
        section = result.section
        print(f"Helix           : beta = {params.helix_angle_deg:g} deg, gear 1 {params.helix_hand} hand; "
              f"transverse section drawn (m_t = {section.module:.4f} mm, "
              f"alpha_t = {section.pressure_angle_deg:.4f} deg)")
        if analysis.overlap_ratio is None:
            print("Overlap ratio   : not computed (give the face width)")
        else:
            print(f"Overlap ratio   : {analysis.overlap_ratio:.4f} "
                  f"(total contact ratio {analysis.total_contact_ratio:.4f})")
    internal = " (internal pair)" if analysis.is_internal else ""
    print(f"Center distance : {abs(analysis.center_distance):.4f} mm{internal}")
    if analysis.driven_shift_from_center_distance is not None:
        print(f"Profile shift x2: {analysis.driven_shift_from_center_distance:.6f} "
              f"(from the given centre distance; ISO 21771-1, 5.4)")
    if params.tip_shortening:
        print(f"Tip shortening  : k = {analysis.tip_shortening:.4f} (x m), both tips")
    print(f"Mesh check      : {analysis.mesh_status}")
    for warning in analysis.mesh_warnings:
        print(f"Warning (mesh): {warning}")
    for warning in analysis.contact_warnings:
        print(f"Warning (contact): {warning}")
    for warning in analysis.assembly_warnings:
        print(f"Warning (assembly): {warning}")
    helical_pair = bool(params.helix_angle_deg)
    for label, data in (("Gear 1", result.basic.gear1), ("Gear 2", result.basic.gear2)):
        for line in data.lines(params.module, helical_pair):
            print(f"Basic data ({label}): {line}")
        for kind, note in labelled_notes(data.notes):
            print(f"{kind} ({label}): {note}")
    for line in result.basic.mesh.lines():
        print(f"Basic data (mesh): {line}")
    if result.contact is not None:
        for line in result.contact.lines():
            print(f"Contact stress  : {line}")
    if result.rating is not None:
        for line in result.rating.lines():
            print(f"Load capacity   : {line}")
    for line in model3d.herringbone_lines(params, result):
        print(f"Herringbone     : {line}")
    print(f"Gear 1 undercut : {result.gear1.undercut_status}")
    print(f"Gear 2 undercut : {result.gear2.undercut_status}")
    for label, gear in (("Gear 1", result.gear1), ("Gear 2", result.gear2)):
        for kind, note in labelled_notes(gear.notes):
            print(f"{kind} ({label}): {note}")
        if gear.fillet_info is not None:
            for line in gear.fillet_info.lines(params.module):
                print(f"Fillet ({label}): {line}")
        if gear.root_strength is not None:
            for line in gear.root_strength.lines(params.module):
                print(f"Root strength ({label}): {line}")
        if gear.shape_accuracy is not None:
            for line in gear.shape_accuracy.lines():
                print(f"Shape ({label}): {line}")
    for label, gear_dims in (("Gear 1", dims[0]), ("Gear 2", dims[1])):
        for line in gear_dims.summary_lines(label):
            print(line)
        for kind, note in labelled_notes(gear_dims.notes):
            print(f"{kind} ({label} inspection): {note}")
    for line in step_report:
        print(f"STEP accuracy   : {line}")
    for line in tool_files.lines() if tool_files is not None else ():
        print(line)
    print(f"Wrote {image_path}")
    print(f"Wrote {dxf_path}")
    for path in step_paths + tool_path_files + (tool_files.paths if tool_files is not None else []):
        print(f"Wrote {path}")
    print(f"Wrote {record_path}")
    return 0


def _skiving_cutter(config_data: dict, loaded: dict, given: Optional[dict]) -> SkivingCutterParameters:
    """The skiving cutter of the tool shapes: the values ``given``, then those of the parameter file, then the defaults."""

    inputs = {one.key: source[one.key] for source in (config_data.get('defaults') or {}, loaded, given or {})
              for one in options_of(SkivingCutterParameters) if source.get(one.key) is not None}
    return config_manager.skiving_parameters(inputs)


def run_rack_headless(
    output_dir: Optional[str] = None,
    fillet_method: Optional[str] = None,
    cutter_teeth: Optional[int] = None,
    name: Optional[str] = None,
    pin_diameter: Optional[float] = None,
    params_file: Optional[str] = None,
    overrides: Optional[dict] = None,
    dxf_reference: bool = False,
    step: bool = False,
    step_tolerance: float = 0.0,
    rack: Optional[dict] = None,
    given: Optional[dict] = None,
    tool_shapes: bool = False,
    skiving: Optional[dict] = None,
) -> int:
    """A rack in mesh with gear 1, without a GUI (core/rack.py, docs/rack.md).

    The arguments are those of :func:`run_headless_mode`; ``rack`` holds ``rack_teeth``,
    ``rack_length``, ``rack_height`` and the rack's profile modifications (``None`` entries keep
    those of the parameter file or the defaults).  ``given`` holds the options given on the command line
    (:func:`.utils.option_checks.given_options`): one that a rack would not use is an error.

    Returns the process exit code (0 on success).
    """

    from .core import rack as racks
    from .io import rack_exporter

    print("Running in headless mode (rack and pinion)...")
    if step and not step_exporter.available():
        print(f"An error occurred during the headless run: {cad.INSTALL_HINT}", file=sys.stderr)
        return 1
    reserved = None  # (folder, base name) held by output_naming.reserve_basename
    try:
        option_checks.check_rack(given or {})
        config_data, loaded = _with_params_file(config_manager.load_app_config(), params_file)
        if params_file is not None and pin_diameter is None:
            pin_diameter = config_manager.pin_diameters_from_inputs(loaded)[0]
        with unchecked_parameters():
            params = _given_parameters(config_data, {**(overrides or {}), 'fillet_method': fillet_method,
                                                     'cutter_teeth': cutter_teeth})
        params = replace(params)
        asked = {key: value for key, value in (rack or {}).items() if value is not None}
        if 'rack_teeth' in asked and 'rack_length' not in asked:
            loaded = {**loaded, 'rack_length': None}   # one of the two replaces the other of the file
        elif 'rack_length' in asked and 'rack_teeth' not in asked:
            loaded = {**loaded, 'rack_teeth': None}
        wanted = config_manager.rack_parameters({**loaded, **asked})
        option_checks.check_cylindrical(params, overrides or {}, cutter_teeth, rack=True, ring_method=wanted.root_method)
        option_checks.check_needs(asked, wanted)
        cutter_wanted = _skiving_cutter(config_data, loaded, skiving) if tool_shapes else None
        pair = racks.make_rack_pair(params, wanted)
        working_dir = config_manager.resolve_working_directory(
            output_dir or config_manager.get_default_working_directory(config_data))
        base = name
        if not base:
            base = output_naming.reserve_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_rack(pair.params, wanted)))
            reserved = (working_dir, base)
        inputs = output_naming.inputs_from_parameters(params)
        inputs.update({'pin_diameter_1': '' if pin_diameter is None else pin_diameter,
                       **config_manager.rack_inputs(wanted)})
        if cutter_wanted is not None:
            inputs['tool_shapes'] = 'on'
            inputs.update({one.key: one.value_in(cutter_wanted) for one in options_of(SkivingCutterParameters)})
        report, paths = rack_exporter.write_rack_pair(pair, working_dir, base, inputs, step=step,
                                                      dxf_reference=dxf_reference, step_tolerance=step_tolerance,
                                                      pin_diameter=pin_diameter, tools=cutter_wanted)
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1
    _print_report(report, paths)
    return 0


def run_planetary_headless(args, given: dict) -> int:
    """A planetary set without a GUI (core/planetary.py, docs/planetary.md): gear 1 is the sun, gear 2 the
    planet, and the ring and the set have the options of their own.

    ``given`` holds the options given on the command line (:func:`.utils.option_checks.given_options`): one
    that the set would not use is an error.  Returns the process exit code (0 on success).
    """

    from .core import planetary
    from .io import planetary_exporter

    print("Running in headless mode (planetary set)...")
    if args.step and not step_exporter.available():
        print(f"An error occurred during the headless run: {cad.INSTALL_HINT}", file=sys.stderr)
        return 1
    reserved = None  # (folder, base name) held by output_naming.reserve_basename
    try:
        option_checks.check_planetary(given)
        config_data, loaded = _with_params_file(config_manager.load_app_config(), args.params)
        pins = tuple(mine if mine is not None else of_file for mine, of_file in zip(
            (args.pin_diameter, args.pin_diameter_2), config_manager.pin_diameters_from_inputs(loaded), strict=True))
        overrides = {one.dest: getattr(args, one.dest) for one in PAIR_OPTIONS if one.flag}
        with unchecked_parameters():
            params = _given_parameters(config_data, overrides, cutter=True)  # the ring can be cut by one
        params = replace(params)
        asked = {one.key: getattr(args, one.dest) for one in option_checks.PLANETARY_OPTIONS
                 if getattr(args, one.dest) is not None}
        wanted = config_manager.planetary_parameters({**loaded, **asked})
        ring_method = planetary.ring_method(params, wanted)
        option_checks.check_cylindrical(params, overrides, args.cutter_teeth, ring_method=ring_method)
        option_checks.check_needs(asked, wanted)
        if 'ring_cutter_teeth' in asked and ring_method != 'shaper_trochoid':
            raise ValueError("--ring-cutter-teeth has no effect without --ring-fillet-method shaper_trochoid.")
        made = planetary.make_set(params, wanted)
        working_dir = config_manager.resolve_working_directory(
            args.output_dir or config_manager.get_default_working_directory(config_data))
        base = args.name
        if not base:
            base = output_naming.reserve_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_planetary(params, made.teeth[2], wanted.planets)))
            reserved = (working_dir, base)
        inputs = {**output_naming.inputs_from_parameters(params), **config_manager.planetary_inputs(wanted)}
        inputs.update({key: '' if value is None else value
                       for key, value in zip(('pin_diameter_1', 'pin_diameter_2'), pins, strict=True)})
        report, paths = planetary_exporter.write_set(made, working_dir, base, inputs, step=args.step,
                                                     dxf_reference=args.dxf_reference,
                                                     step_tolerance=args.step_tolerance, pin_diameters=pins)
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1
    _print_report(report, paths)
    return 0


def run_cycloid_headless(args, given: dict) -> int:
    """A cycloidal reducer without a GUI (core/cycloidal.py, docs/cycloidal.md).

    ``given``: as for :func:`run_planetary_headless`.  Returns the process exit code (0 on success).
    """

    from .core import cycloidal
    from .io import cycloidal_exporter

    print("Running in headless mode (cycloidal reducer)...")
    if args.step and not step_exporter.available():
        print(f"An error occurred during the headless run: {cad.INSTALL_HINT}", file=sys.stderr)
        return 1
    reserved = None  # (folder, base name) held by output_naming.reserve_basename
    try:
        option_checks.check_cycloid(given)
        config_data, loaded = _with_params_file(config_manager.load_app_config(), args.params)
        asked = {one.key: getattr(args, one.dest) for one in option_checks.CYCLOID_OPTIONS
                 if getattr(args, one.dest) is not None}
        wanted = config_manager.cycloidal_parameters({**loaded, **asked})
        option_checks.check_needs(asked, wanted)
        tolerance = shape_tolerance(config_manager.get_defaults(config_data)['shape_tolerance']
                                    if args.shape_tolerance is None else args.shape_tolerance)
        if args.step and not wanted.disc_width > 0:
            raise ValueError("The solids need the width of a disc (--cycloid-disc-width).")
        drive = cycloidal.make_drive(wanted, tolerance)
        working_dir = config_manager.resolve_working_directory(
            args.output_dir or config_manager.get_default_working_directory(config_data))
        base = args.name
        if not base:
            base = output_naming.reserve_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_cycloidal(wanted)))
            reserved = (working_dir, base)
        inputs = {**config_manager.cycloidal_inputs(wanted), 'shape_tolerance': tolerance}
        report, paths = cycloidal_exporter.write_drive(drive, working_dir, base, inputs, step=args.step,
                                                       dxf_reference=args.dxf_reference)
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1
    _print_report(report, paths)
    return 0


def _print_report(report: str, paths: Dict[str, object]) -> None:
    print(report)
    for found in paths.values():
        for path in [found] if isinstance(found, str) else found:
            print(f"Wrote {path}")


def run_bevel_headless(args, given: dict) -> int:
    """A bevel gear pair without a GUI (issue #45): report, drawing and, with ``--step``, solids.

    Uses ``--z1``, ``--z2``, ``--module`` (outer transverse module), ``--face-width``,
    ``--shaft-angle``, ``--pressure-angle``, ``--addendum``, ``--dedendum``,
    ``--hob-edge`` (edge radius of the crown gear's tooth), ``--backlash``, ``--x1``, ``--x2``,
    ``--bore``, ``--bore-2``, ``--bevel-tip-cone``, ``--dxf-reference``, ``--name`` and ``--output-dir``;
    writes ``<name>.txt``, ``<name>.dxf`` (axial section and developed back and pitch
    cones, see ``core/bevel_drawing.py``), ``<name>.png`` and, with ``--step``,
    ``<name>.step``, ``<name>_gear1.step`` and ``<name>_gear2.step``.  With
    ``--spiral-angle`` (and ``--spiral-hand``, ``--cutter-radius`` and the contact
    localisation, ``--bevel-depth``, ``--bevel-cutting``, ``--blade-groups``) a face-milled or
    face-hobbed spiral bevel pair instead of a straight one.

    ``given`` holds the options given on the command line
    (:func:`.utils.option_checks.given_options`): one that this pair would not use is an error.
    """

    from .io import bevel_exporter

    spiral = args.spiral_angle is not None
    print(f"Running in headless mode ({'spiral' if spiral else 'straight'} bevel gears)...")
    if args.step and not step_exporter.available():
        print(f"An error occurred during the headless run: {cad.INSTALL_HINT}", file=sys.stderr)
        return 1
    reserved = None  # (folder, base name) held by output_naming.reserve_basename
    try:
        option_checks.check_bevel(given, args.bevel_cutting == 'face-hobbing')
        missing = [flag for flag, value in (('--z1', args.z1), ('--z2', args.z2), ('--module', args.module),
                                            ('--face-width', args.face_width)) if value is None]
        if missing:
            raise ValueError(f"a bevel gear pair needs {', '.join(missing)}.")
        values = {'pressure_angle_deg': args.pressure_angle,
                  'addendum_factor': args.a, 'dedendum_factor': args.d, 'edge_radius_factor': args.c,
                  'profile_shift1': args.x1, 'profile_shift2': args.x2}
        for one in options_of(BevelGearPair) + (options_of(SpiralBevelPair) if spiral else ()):
            if one.flag:
                value = getattr(args, one.dest)
                values[one.name_of_field] = value.replace('-', '_') if value and one.dashed else value
        values = {k: v for k, v in values.items() if v is not None}
        if args.backlash is not None:
            values.update(backlash_thickness(args.backlash, values.get('pressure_angle_deg')))
        pair = (SpiralBevelPair if spiral else BevelGearPair)(
            teeth1=args.z1, teeth2=args.z2, module=args.module, face_width=args.face_width, **values)
        config_data = config_manager.load_app_config()
        working_dir = config_manager.resolve_working_directory(
            args.output_dir or config_manager.get_default_working_directory(config_data))
        base = args.name
        if not base:
            pair.validate()
            base = output_naming.reserve_basename(
                working_dir, output_naming.timed_stem(output_naming.describe_bevel_pair(pair)), '.txt')
            reserved = (working_dir, base, '.txt')
        bores = (args.bore or 0.0, args.bore2 or 0.0)
        report, paths = bevel_exporter.write_bevel_pair(pair, working_dir, base, bores, step=args.step,
                                                        dxf_reference=args.dxf_reference,
                                                        step_tolerance=args.step_tolerance)
        print(report)
        for kind in ('txt', 'dxf', 'png'):
            print(f"Wrote {paths[kind]}")
        for path in paths.get('step', []):
            print(f"Wrote {path}")
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1
    return 0


# Shown at the end of --help; tests/test_examples.py runs them.
HELP_EXAMPLES = """examples:
  python -m fine_gear_profile_generator.main --headless --module 2 --z1 20 --z2 41 --x1 0.2
  python -m fine_gear_profile_generator.main --headless --params examples/helical_pair.json --step
  python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --rack-teeth 30
  python -m fine_gear_profile_generator.main --headless --bevel --z1 20 --z2 40 --module 3 --face-width 22

More of them, with parameter files for typical gears, are in examples/README.md."""


# The groups of options in ``--help``: (key, title, description).  A group lists its inputs in the
# order of their definition (``Option.group``), after the switches that build_parser adds itself.
OPTION_GROUPS = (
    ('run', 'run and files', None),
    ('pair', 'gear pair', 'Of a helical pair these are values of the normal section.'),
    ('tooth', 'tooth proportions', 'Factors of the basic rack tooth profile (x m).'),
    ('root', 'root fillet', 'How the root is made: by a rack or hob, by a shaper cutter, or fitted to the mate.'),
    ('hob', 'protuberance hob and tip chamfer', None),
    ('profile', 'profile modifications', 'ISO 21771-1, 8.3; each gear has its own. Flank line modifications '
     '(8.4, 8.5) are given in a parameter file or the window.'),
    ('body', 'face width and body', None),
    ('herringbone', 'herringbone gears', None),
    ('rack', 'rack in place of gear 2', 'With --rack; see docs/rack.md.'),
    ('planetary', 'planetary gear set', 'With --planetary: gear 1 is the sun, gear 2 the planet; see '
     'docs/planetary.md.'),
    ('cycloid', 'cycloidal reducer', 'With --cycloid, which needs the number and diameter of the ring pins, the '
     'pin circle and the eccentricity; see docs/cycloidal.md.'),
    ('bevel', 'bevel gears', 'With --bevel; see docs/bevel.md.'),
    ('spiral', 'spiral bevel gears', 'With --bevel --spiral-angle; see docs/bevel.md.'),
    ('output', 'output files', 'Every run writes a DXF and a PNG file and a record or report.'),
    ('tools', 'cutting tool shapes', 'The skiving options need --tool-shapes; see docs/tools.md.'),
    ('measure', 'measurement', None),
    ('load', 'load and speed', None),
    ('rating', 'load capacity, ISO 6336', 'Reference values, not yet checked against the standard; they need '
     '--torque and --face-width.'),
    ('end_mill', 'ball end mill', 'For a root with --fillet-method mating_optimized; see docs/fillets.md.'),
)


def _add_option(group, one: Option) -> None:
    """Add the command-line option of an input to its group."""

    kind: Dict[str, object] = {'type': int if one.whole else float}
    if one.is_flag:
        kind = {'action': argparse.BooleanOptionalAction if one.negatable else 'store_true', 'default': None}
    elif one.choices:
        kind = {'choices': [word.replace('_', '-') if one.dashed else word for word in one.choices]}
    group.add_argument(one.flag, dest=one.dest, help=one.help.replace('%', '%%'), **kind)


def build_parser() -> option_checks.OptionParser:
    """The command line: its options in groups by subject, which ``--help`` lists in this order.

    The inputs come from their definitions (:mod:`.core.options`); only the switches and the
    options about files are added here.
    """

    parser = option_checks.OptionParser(
        usage="%(prog)s [--headless] [options]",
        description="A fine gear profile generator for spur, helical and internal gears, racks and bevel gears. "
                    "Without options it opens the window; the others need --headless.",
        epilog=HELP_EXAMPLES, formatter_class=option_checks.HelpFormatter)
    groups = {key: parser.add_argument_group(title, text) for key, title, text in OPTION_GROUPS}
    run, rack, bevel, planetary, cycloid, output, tools, measure = (
        groups[key] for key in ('run', 'rack', 'bevel', 'planetary', 'cycloid', 'output', 'tools', 'measure'))

    run.add_argument('--headless', action='store_true',
                     help='Run without a GUI using the defaults from config.json (or --params FILE).')
    run.add_argument('--output-dir', help='folder of the output files (default: working_directory of config.json).')
    run.add_argument('--params', metavar='FILE',
                     help='read the gear inputs from a parameter file, an old '
                          'Inputs.dat or a result .json (the files the GUI can Load). '
                          'Values it does not hold come from config.json; the other options '
                          'override it. Ready-made files are in examples/.')
    run.add_argument('--name',
                     help='base name of the output files '
                          '(default: gear data + time stamp, which never '
                          'overwrites earlier files; files of a given name are replaced).')
    rack.add_argument('--rack', action='store_true',
                      help='a rack in place of gear 2, spur or helical, in mesh with gear 1. Its tooth '
                           'takes the gear 2 options --addendum-2, --dedendum-2, --hob-edge-2 (root radius), '
                           '--tooth-edge-2 (tip round), --tip-chamfer-2 and --face-width-2 (default: as gear 1); '
                           'see docs/rack.md.')
    planetary.add_argument('--planetary', action='store_true',
                           help='a planetary set: sun (gear 1), planets (gear 2) and a ring that fits their '
                                'centre distance, with the assembly condition and the room between the planets '
                                'checked; see docs/planetary.md.')
    cycloid.add_argument('--cycloid', action='store_true',
                         help='a cycloidal reducer: disc, ring pins, output holes and housing; see '
                              'docs/cycloidal.md.')
    bevel.add_argument('--bevel', action='store_true',
                       help='a straight bevel gear pair instead of a cylindrical one (issue #45): '
                            '--z1, --z2, --module (outer transverse module), --face-width are needed; '
                            'see docs/bevel.md.')
    tools.add_argument('--tool-shapes', action='store_true',
                       help='also write the cutting tools that make the two gears as drawn: the rack '
                            'or hob, the shaper cutter or the largest ball end mill (by the root fillet '
                            'method) and a power skiving cutter, as DXF files (with --step also as STEP '
                            'files), and their dimensions as <name>_tools.txt. See docs/tools.md.')

    for one in (*PAIR_OPTIONS, *option_checks.RACK_OPTIONS, *option_checks.PLANETARY_OPTIONS,
                *option_checks.CYCLOID_OPTIONS, *BEVEL_OPTIONS, *options_of(SkivingCutterParameters)):
        if one.flag:
            _add_option(groups[one.group], one)

    output.add_argument('--dxf-reference', action='store_true',
                        help='add a REFERENCE layer to the DXF with the operating pitch '
                             'circles, the gear centres and the line of centres (bevel gears: the '
                             'axes, pitch cones and the pitch circles of the developments).')
    output.add_argument('--dxf-sections', action='store_true',
                        help='helical gears: also write <name>_sections.dxf with the '
                             'transverse, normal and axial sections of one tooth space of each '
                             'gear (ISO 21771-1, Annex E).')
    output.add_argument('--step', action='store_true',
                        help='also write the gear solids as STEP files (mm): <name>.step '
                             '(both gears in mesh), <name>_gear1.step and <name>_gear2.step. Needs '
                             'the optional 3D layer (pip install -e ".[cad]") and --face-width.')
    output.add_argument('--step-tolerance', type=float, default=0.0, metavar='MM',
                        help='with --step: lighter STEP files, for display and assembly: the '
                             'tooth surfaces stay within this distance [mm] of the full model, for '
                             'example 0.001 (default 0: the full model). The distance reached is '
                             'measured and reported.')
    measure.add_argument('--pin-diameter', type=float,
                         help='pin/ball diameter [mm] for gear 1 (default: ideal pin).')
    measure.add_argument('--pin-diameter-2', type=float,
                         help='pin/ball diameter [mm] for gear 2 (default: ideal pin).')
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    """Parse command-line arguments and execute the requested mode."""

    parser = build_parser()
    args = parser.parse_args(argv)

    given = option_checks.given_options(parser, args)
    if 'step_tolerance' in given and not args.step:
        parser.error("--step-tolerance is for STEP files: give --step too.")
    skiving = {one.key: getattr(args, one.dest) for one in options_of(SkivingCutterParameters)}
    unused = option_checks.flags(given, skiving)
    if unused and not args.tool_shapes:
        parser.error(f"only for the cutting tools: {unused} (give --tool-shapes too).")
    asked_for = [mode for mode in ('rack', 'planetary', 'cycloid', 'bevel') if getattr(args, mode)]
    if len(asked_for) > 1:
        parser.error(f"{' and '.join('--' + mode for mode in asked_for)} are different kinds of gearing: give one "
                     "of them.")
    if args.headless and not asked_for:  # the kind that the parameter file was saved with
        asked_for = [mode for mode in config_manager.FILE_MODES if config_manager.file_asks_for(args.params, mode)]
    for mode, what, names, frame in (('rack', 'a rack', option_checks.RACK_ONLY, 'the rack in frame 1.7'),
                                     ('planetary', 'a planetary set', option_checks.PLANETARY_ONLY,
                                      'the planetary set in frame 1.8'),
                                     ('cycloid', 'a cycloidal reducer', option_checks.CYCLOID_ONLY,
                                      'the cycloidal reducer in frame 1.9')):
        unused = option_checks.flags(given, names)
        if unused and mode not in asked_for:
            parser.error(f"only for {what}: {unused} (give --headless --{mode}).")
        if getattr(args, mode) and not args.headless:
            parser.error(f"--{mode} needs --headless (in the GUI, tick {frame}).")
    if len(asked_for) > 1:
        parser.error(f"{args.params} has more than one of these switched on: {', '.join(asked_for)}. Choose one with "
                     + " or ".join('--' + mode for mode in asked_for) + ".")
    if args.headless and args.bevel:
        sys.exit(run_bevel_headless(args, given))
    bevel_flags = option_checks.flags(given, option_checks.BEVEL_ONLY)
    if args.bevel:
        parser.error("--bevel needs --headless (in the GUI, tick the bevel gear pair in frame 1.6).")
    if bevel_flags:
        parser.error(f"only for bevel gears: {bevel_flags} (give --headless --bevel).")
    if args.headless:
        overrides = {one.dest: getattr(args, one.dest) for one in PAIR_OPTIONS if one.flag}
        rack = {key: getattr(args, key) for key in option_checks.RACK_ONLY}
        if 'planetary' in asked_for:
            sys.exit(run_planetary_headless(args, given))
        if 'cycloid' in asked_for:
            sys.exit(run_cycloid_headless(args, given))
        if 'rack' in asked_for:
            sys.exit(run_rack_headless(args.output_dir, args.fillet_method, args.cutter_teeth, args.name,
                                       args.pin_diameter, args.params, overrides, args.dxf_reference, args.step,
                                       args.step_tolerance, rack, given, args.tool_shapes, skiving))
        sys.exit(run_headless_mode(args.output_dir, args.fillet_method, args.cutter_teeth, args.name,
                                   (args.pin_diameter, args.pin_diameter_2), args.tip_shortening,
                                   args.params, overrides, args.dxf_reference, args.dxf_sections,
                                   args.step, args.step_tolerance, args.tool_shapes, skiving))

    try:
        import tkinter as tk
        from .gui.fgpg_gui import GearApp
    except ImportError as exc:
        print(f"Error: the GUI requires Tkinter ({exc}).", file=sys.stderr)
        print("Install Tk for your Python or use --headless.", file=sys.stderr)
        sys.exit(1)

    try:
        app = GearApp()
        app.mainloop()
    except tk.TclError as exc:
        print("Error: Could not start the GUI. This may be because no display is available.",
              file=sys.stderr)
        print(f"({exc})", file=sys.stderr)
        print("You can try running in headless mode with the --headless flag.", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
