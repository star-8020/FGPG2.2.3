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
from typing import Optional

from . import cad
from .core import gear_core, inspection, model3d, segmentation
from .core.models import (FILLET_METHODS, HELIX_HANDS, RATING_FIELDS, TOOL_ENTRIES, TOOL_MACHINES,
                          ShaperCutterParameters, labelled_notes, unchecked_parameters)
from .io import dxf_exporter, image_exporter, step_exporter, tool_exporter, toolpath_exporter
from .utils import config_manager, option_checks, output_naming


def _apply_overrides(params, overrides: dict):
    """Apply direct command-line values to ``params``.

    Gear values (``module``, ``z1``, ``z2``, ``x1``, ``x2``), the names in
    :data:`FIELD_OVERRIDES` and the shaper cutter values in
    :data:`CUTTER_OVERRIDES`; ``None`` entries are ignored.
    """

    driver = params.driver
    driven = params.driven
    # dataclasses.replace re-runs __post_init__, so every value is validated.
    if overrides.get('z1') is not None or overrides.get('x1') is not None:
        driver = replace(driver,
                         teeth=driver.teeth if overrides.get('z1') is None else overrides['z1'],
                         profile_shift=driver.profile_shift if overrides.get('x1') is None
                         else overrides['x1'])
    if overrides.get('z2') is not None or overrides.get('x2') is not None:
        driven = replace(driven,
                         teeth=driven.teeth if overrides.get('z2') is None else overrides['z2'],
                         profile_shift=driven.profile_shift if overrides.get('x2') is None
                         else overrides['x2'])
    module = params.module if overrides.get('module') is None else overrides['module']
    values = {key: overrides[name] for key, name in FIELD_OVERRIDES
              if overrides.get(name) is not None}
    if (driver is not params.driver or driven is not params.driven or module != params.module
            or values):
        params = replace(params, module=module, driver=driver, driven=driven, **values)
    if overrides.get('shape_tolerance') is not None:
        params = replace(params, segmentation=replace(
            params.segmentation, tolerance=config_manager.shape_tolerance(overrides['shape_tolerance'])))
    cutter = {key: overrides[name] for key, name in CUTTER_OVERRIDES
              if overrides.get(name) is not None}
    if cutter:
        base = params.shaper_cutter or ShaperCutterParameters()
        params = replace(params, shaper_cutter=replace(base, **cutter))
    return params


# (GearPairParameters field, override name) for the direct command-line values.
FIELD_OVERRIDES = (
    ('pressure_angle_deg', 'pressure_angle'),
    ('backlash_factor', 'backlash'),
    ('addendum_factor', 'a'),
    ('dedendum_factor', 'd'),
    ('hob_edge_radius', 'c'),
    ('tooth_edge_radius', 'e'),
    ('helix_angle_deg', 'helix_angle'),
    ('helix_hand', 'helix_hand'),
    ('face_width', 'face_width'),
    ('driven_face_width', 'face_width2'),
    ('axial_offset', 'axial_offset'),
    ('driver_bore_diameter', 'bore'),
    ('driven_bore_diameter', 'bore2'),
    ('rim_diameter', 'rim_diameter'),
    ('herringbone', 'herringbone'),
    ('herringbone_gap', 'herringbone_gap'),
    ('herringbone_round', 'herringbone_round'),
    ('herringbone_groove_depth', 'herringbone_groove_depth'),
    ('herringbone_relief', 'herringbone_relief'),
    ('herringbone_relief_length', 'herringbone_relief_length'),
    ('speed_n1', 'speed_n1'),
    ('torque_t1', 'torque_t1'),
    ('elastic_modulus', 'elastic_modulus'),
    ('poisson_ratio', 'poisson_ratio'),
    ('driven_elastic_modulus', 'elastic_modulus2'),
    ('driven_poisson_ratio', 'poisson_ratio2'),
    # ISO 6336 load capacity inputs (issue #44): override name = the field name.
    *((f.attr, f.attr) for f in RATING_FIELDS),
    ('center_distance', 'center_distance'),
    ('driven_addendum_factor', 'a2'),
    ('driven_dedendum_factor', 'd2'),
    ('driven_hob_edge_radius', 'c2'),
    ('driven_tooth_edge_radius', 'e2'),
    ('driver_thickness_upper', 'esns'),
    ('driver_thickness_lower', 'esni'),
    ('driven_thickness_upper', 'esns2'),
    ('driven_thickness_lower', 'esni2'),
    ('hob_protuberance', 'protuberance'),
    ('hob_protuberance_angle_deg', 'protuberance_angle'),
    ('hob_allowance', 'allowance'),
    ('driven_hob_protuberance', 'protuberance2'),
    ('driven_hob_protuberance_angle_deg', 'protuberance_angle2'),
    ('driven_hob_allowance', 'allowance2'),
    ('tip_chamfer_height', 'chamfer'),
    ('tip_chamfer_angle_deg', 'chamfer_angle'),
    ('driven_tip_chamfer_height', 'chamfer2'),
    ('driven_tip_chamfer_angle_deg', 'chamfer_angle2'),
    ('tip_relief', 'tip_relief'),
    ('tip_relief_diameter', 'tip_relief_d'),
    ('root_relief', 'root_relief'),
    ('root_relief_diameter', 'root_relief_d'),
    ('driven_tip_relief', 'tip_relief2'),
    ('driven_tip_relief_diameter', 'tip_relief_d2'),
    ('driven_root_relief', 'root_relief2'),
    ('driven_root_relief_diameter', 'root_relief_d2'),
    ('profile_slope', 'profile_slope'),
    ('profile_crowning', 'profile_crowning'),
    ('profile_crowning_diameter', 'profile_crowning_d'),
    ('driven_profile_slope', 'profile_slope2'),
    ('driven_profile_crowning', 'profile_crowning2'),
    ('driven_profile_crowning_diameter', 'profile_crowning_d2'),
    ('driven_fillet_method', 'fillet_method_2'),
    ('mating_allowance', 'mating_allowance'),
    ('mating_tool_radius', 'tool_radius'),
    ('mating_tool_neck', 'tool_neck'),
    ('mating_tool_scallop', 'tool_scallop'),
    ('mating_tool_machine', 'tool_machine'),
    ('mating_tool_entry', 'tool_entry'),
    ('mating_tool_holder', 'tool_holder'),
    ('mating_tool_length', 'tool_length'),
)
# (ShaperCutterParameters field, override name).
CUTTER_OVERRIDES = (
    ('tip_radius_factor', 'cutter_tip_radius'),
    ('protuberance_factor', 'cutter_protuberance'),
    ('profile_shift', 'cutter_shift'),
    ('protuberance_angle_deg', 'cutter_protuberance_angle'),
)


def _with_params_file(config_data: dict, params_file: Optional[str]) -> tuple:
    """``(configuration with the file's values over its defaults, the file's values)``."""

    if params_file is None:
        return config_data, {}
    ok, loaded = config_manager.load_params(params_file)
    if not ok:
        raise ValueError(loaded)
    return config_manager.config_with_inputs(config_data, loaded), loaded


def _given_parameters(config_data: dict, fillet_method: Optional[str], cutter_teeth: Optional[int],
                      overrides: dict):
    """The inputs of a cylindrical run: the configuration with the direct values over it.

    Call it inside ``unchecked_parameters()`` and check the result with ``replace(params)``.
    """

    params = config_manager.get_default_gear_pair_parameters(config_data)
    if fillet_method is not None:
        params = replace(params, root_fillet_method=fillet_method)
    if overrides.get('fillet_method_2') is not None:
        params = replace(params, driven_fillet_method=overrides['fillet_method_2'])
    if params.shaper_cutter is None and 'shaper_trochoid' in (
            params.fillet_method_for('driver'), params.fillet_method_for('driven')):
        params = replace(params, shaper_cutter=config_manager.build_shaper_cutter_parameters(
            config_manager.get_shaper_defaults(config_data)))
    params = _apply_overrides(params, overrides)
    if cutter_teeth is not None:
        base = params.shaper_cutter or ShaperCutterParameters()
        params = replace(params, shaper_cutter=replace(base, teeth=cutter_teeth))
    return params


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
        overrides: Direct values: ``module``, ``z1``, ``z2``, ``x1``, ``x2``
            and the names in :data:`FIELD_OVERRIDES` and :data:`CUTTER_OVERRIDES`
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
        skiving: Values of the skiving cutter (keys of ``config_manager.SKIVING_KEYS``) for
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
            params = _given_parameters(config_data, fillet_method, cutter_teeth, overrides or {})
            if tip_shortening is not None:
                params = replace(params, tip_shortening=tip_shortening)
        params = replace(params)
        option_checks.check_cylindrical(params, overrides or {}, cutter_teeth)
        step_exporter.check_tolerance(step_tolerance)
        skiving_inputs = {key: value for source in (config_data.get('defaults') or {},
                                                    loaded, skiving or {})
                          for key, value in source.items()
                          if key in dict(config_manager.SKIVING_KEYS) and value is not None}
        cutter_wanted = config_manager.skiving_parameters(skiving_inputs) if tool_shapes else None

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
            record_inputs.update({key: getattr(cutter_wanted, name) for key, name in config_manager.SKIVING_KEYS})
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
            params = _given_parameters(config_data, fillet_method, cutter_teeth, overrides or {})
        params = replace(params)
        option_checks.check_cylindrical(params, overrides or {}, cutter_teeth, rack=True)
        asked = {key: value for key, value in (rack or {}).items() if value is not None}
        if 'rack_teeth' in asked and 'rack_length' not in asked:
            loaded = {**loaded, 'rack_length': None}   # one of the two replaces the other of the file
        elif 'rack_length' in asked and 'rack_teeth' not in asked:
            loaded = {**loaded, 'rack_teeth': None}
        wanted = config_manager.rack_parameters({**loaded, **asked})
        option_checks.check_rack_modifications(asked, wanted)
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
        report, paths = rack_exporter.write_rack_pair(pair, working_dir, base, inputs, step=step,
                                                      dxf_reference=dxf_reference, step_tolerance=step_tolerance,
                                                      pin_diameter=pin_diameter)
    except Exception as exc:  # report any failure as a non-zero exit code
        if reserved is not None:
            output_naming.release_basename(*reserved)
        print(f"An error occurred during the headless run: {exc}", file=sys.stderr)
        return 1
    print(report)
    for found in paths.values():
        for path in [found] if isinstance(found, str) else found:
            print(f"Wrote {path}")
    return 0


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

    from .core.bevel_blank import BevelGearPair, SpiralBevelPair, backlash_thickness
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
        values = {'shaft_angle_deg': args.shaft_angle, 'pressure_angle_deg': args.pressure_angle,
                  'addendum_factor': args.a, 'dedendum_factor': args.d, 'edge_radius_factor': args.c,
                  'profile_shift1': args.x1, 'profile_shift2': args.x2, 'tip_cone': args.bevel_tip_cone}
        values = {k: v for k, v in values.items() if v is not None}
        if args.backlash is not None:
            values.update(backlash_thickness(args.backlash, values.get('pressure_angle_deg')))
        if spiral:
            extra = {'hand': args.spiral_hand, 'cutter_radius': args.cutter_radius,
                     'lengthwise_crowning1': args.lengthwise_crowning1,
                     'lengthwise_crowning2': args.lengthwise_crowning2,
                     'profile_crowning1': args.bevel_profile_crowning1,
                     'profile_crowning2': args.bevel_profile_crowning2,
                     'bias1': args.bevel_bias1, 'bias2': args.bevel_bias2, 'depth': args.bevel_depth,
                     'blade_angle_relief1': args.blade_angle_relief1,
                     'blade_angle_relief2': args.blade_angle_relief2,
                     'cutting': args.bevel_cutting and args.bevel_cutting.replace('-', '_'),
                     'blade_groups': args.blade_groups}
            pair = SpiralBevelPair(teeth1=args.z1, teeth2=args.z2, module=args.module,
                                   face_width=args.face_width, spiral_angle_deg=args.spiral_angle, **values,
                                   **{k: v for k, v in extra.items() if v is not None})
        else:
            pair = BevelGearPair(teeth1=args.z1, teeth2=args.z2, module=args.module,
                                 face_width=args.face_width, **values)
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


def build_parser() -> option_checks.OptionParser:
    """The command line: its options in groups by subject, which ``--help`` lists in this order."""

    parser = option_checks.OptionParser(
        usage="%(prog)s [--headless] [options]",
        description="A fine gear profile generator for spur, helical and internal gears, racks and bevel gears. "
                    "Without options it opens the window; the others need --headless.",
        epilog=HELP_EXAMPLES, formatter_class=option_checks.HelpFormatter)
    group = parser.add_argument_group
    run = group('run and files')
    pair = group('gear pair', 'Of a helical pair these are values of the normal section.')
    tooth = group('tooth proportions', 'Factors of the basic rack tooth profile (x m).')
    root = group('root fillet', 'How the root is made: by a rack or hob, by a shaper cutter, or fitted to the mate.')
    hob = group('protuberance hob and tip chamfer')
    profile = group('profile modifications', 'ISO 21771-1, 8.3; each gear has its own. Flank line modifications '
                    '(8.4, 8.5) are given in a parameter file or the window.')
    body = group('face width and body')
    herringbone = group('herringbone gears')
    rack = group('rack in place of gear 2', 'With --rack; see docs/rack.md.')
    bevel = group('bevel gears', 'With --bevel; see docs/bevel.md.')
    spiral = group('spiral bevel gears', 'With --bevel --spiral-angle; see docs/bevel.md.')
    output = group('output files', 'Every run writes a DXF and a PNG file and a record or report.')
    tools = group('cutting tool shapes', 'The skiving options need --tool-shapes; see docs/tools.md.')
    measure = group('measurement')
    load = group('load and speed')
    rating = group('load capacity, ISO 6336', 'Reference values, not yet checked against the standard; they need '
                   '--torque and --face-width.')
    end_mill = group('ball end mill', 'For a root with --fillet-method mating_optimized; see docs/fillets.md.')

    run.add_argument('--headless', action='store_true',
                        help='Run without a GUI using the defaults from config.json (or --params FILE).')
    run.add_argument('--output-dir', help='folder of the output files (default: working_directory of config.json).')
    run.add_argument('--params', metavar='FILE',
                        help='read the gear inputs from a parameter file, an old '
                             'Inputs.dat or a result .json (the files the GUI can Load). '
                             'Values it does not hold come from config.json; the other options '
                             'override it. Ready-made files are in examples/.')
    pair.add_argument('--module', type=float, help='module m [mm].')
    pair.add_argument('--z1', type=int, help='teeth of gear 1.')
    pair.add_argument('--z2', type=int,
                        help='teeth of gear 2 (negative for an internal gear).')
    pair.add_argument('--x1', type=float, help='profile shift factor of gear 1.')
    pair.add_argument('--x2', type=float, help='profile shift factor of gear 2.')
    pair.add_argument('--helix-angle', type=float,
                        help='helix angle beta [deg] (0 = spur). With a helix angle the '
                             'module, pressure angle and profile shifts are normal-plane values.')
    pair.add_argument('--helix-hand', choices=HELIX_HANDS,
                        help='helix hand of gear 1 (an external mate has the other hand).')
    body.add_argument('--face-width', type=float,
                        help='face width [mm], for the overlap ratio, the contact stress and the solids.')
    load.add_argument('--speed', dest='speed_n1', type=float,
                        help='rotational speed n1 of gear 1 [rpm], for the mesh '
                             'velocities (ISO 21771-1, 5.7).')
    load.add_argument('--torque', dest='torque_t1', type=float,
                        help='torque T1 on gear 1 [N m], for the Hertz contact stress '
                             'along the path of contact (needs --face-width).')
    load.add_argument('--elastic-modulus', type=float,
                        help='modulus of elasticity of gear 1 [MPa] (default 206000, steel).')
    load.add_argument('--elastic-modulus-2', dest='elastic_modulus2', type=float,
                        help='modulus of elasticity of gear 2 [MPa] (default: gear 1).')
    load.add_argument('--poisson', dest='poisson_ratio', type=float,
                        help="Poisson's ratio of gear 1 (default 0.3, steel).")
    load.add_argument('--poisson-2', dest='poisson_ratio2', type=float,
                        help="Poisson's ratio of gear 2 (default: gear 1).")
    for field in RATING_FIELDS:  # ISO 6336 load capacity (issue #44), reference values
        rating.add_argument(f'--{field.option}', dest=field.attr, type=float,
                            help=f'{field.label} {field.unit}.'.replace('%', '%%'))
    pair.add_argument('--center-distance', type=float,
                        help='given centre distance a_w [mm]; sets the profile shift of '
                             'gear 2 (x2 is then not used). ISO 21771-1, 5.4.')
    for flag, key, what in (('--addendum', 'a', 'addendum factor a'),
                            ('--dedendum', 'd', 'dedendum factor d'),
                            ('--hob-edge', 'c', 'hob edge radius factor c'),
                            ('--tooth-edge', 'e', 'tooth edge radius factor e')):
        tooth.add_argument(flag, dest=key, type=float,
                            help=f'{what} (gear 1, and gear 2 unless given for it).')
    for flag, key, what in (('--addendum-2', 'a2', 'addendum factor a'),
                            ('--dedendum-2', 'd2', 'dedendum factor d'),
                            ('--hob-edge-2', 'c2', 'hob edge radius factor c'),
                            ('--tooth-edge-2', 'e2', 'tooth edge radius factor e')):
        tooth.add_argument(flag, dest=key, type=float,
                            help=f'{what} of the basic rack of gear 2 (default: the '
                                 f'gear 1 value). ISO 21771-1, 9.2.')
    for flag, key, what in (('--thickness-upper', 'esns', 'upper limit deviation E_sns'),
                            ('--thickness-lower', 'esni', 'lower limit deviation E_sni'),
                            ('--thickness-upper-2', 'esns2', 'upper limit deviation E_sns'),
                            ('--thickness-lower-2', 'esni2', 'lower limit deviation E_sni')):
        gear = 'gear 2' if key.endswith('2') else 'gear 1'
        measure.add_argument(flag, dest=key, type=float,
                            help=f'{what} of the normal tooth thickness of {gear} [mm]; '
                                 f'gives the W and M ranges (give both limits). ISO 21771-1, 9.4.')
    for flag, key, what in (('--protuberance', 'protuberance', 'protuberance pr [mm]'),
                            ('--protuberance-angle', 'protuberance_angle',
                             'protuberance angle alpha_pr [deg]'),
                            ('--allowance', 'allowance', 'grinding allowance q [mm]'),
                            ('--protuberance-2', 'protuberance2', 'protuberance pr [mm]'),
                            ('--protuberance-angle-2', 'protuberance_angle2',
                             'protuberance angle alpha_pr [deg]'),
                            ('--allowance-2', 'allowance2', 'grinding allowance q [mm]')):
        gear = 'gear 2 (default: the gear 1 value)' if key.endswith('2') else 'gear 1'
        hob.add_argument(flag, dest=key, type=float,
                            help=f'{what} of {gear}. '
                                 f'ISO 21771-1, 8.2.1 and 9.2.1.')
    for flag, key, what in (('--tip-chamfer', 'chamfer', 'tip chamfer height h_K [mm]'),
                            ('--tip-chamfer-angle', 'chamfer_angle',
                             'chamfering pressure angle alpha_KP0 [deg]'),
                            ('--tip-chamfer-2', 'chamfer2', 'tip chamfer height h_K [mm]'),
                            ('--tip-chamfer-angle-2', 'chamfer_angle2',
                             'chamfering pressure angle alpha_KP0 [deg]')):
        gear = 'gear 2 (default: the gear 1 value)' if key.endswith('2') else 'gear 1'
        hob.add_argument(flag, dest=key, type=float,
                            help=f'{what} of {gear}. ISO 21771-1, 8.2.2.')
    for flag, key, what in (('--tip-relief', 'tip_relief', 'tip relief C_alpha_a [mm]'),
                            ('--tip-relief-diameter', 'tip_relief_d',
                             'tip relief start diameter d_C_alpha_a [mm]'),
                            ('--root-relief', 'root_relief', 'root relief C_alpha_f [mm]'),
                            ('--root-relief-diameter', 'root_relief_d',
                             'root relief start diameter d_C_alpha_f [mm]')):
        for suffix, gear in (('', 'gear 1'), ('-2', 'gear 2')):
            profile.add_argument(flag + suffix, dest=key + suffix[1:], type=float,
                                help=f'{what} of {gear}. ISO 21771-1, 8.3.2.')
    for flag, key, what in (('--profile-slope', 'profile_slope',
                             'profile slope modification C_H_alpha [mm] (+ = less material '
                             'towards the tip, 8.3.3)'),
                            ('--profile-crowning', 'profile_crowning',
                             'profile crowning C_alpha [mm] (8.3.4)'),
                            ('--profile-crowning-diameter', 'profile_crowning_d',
                             'diameter of the crowning centre [mm] (0 = middle of the flank)')):
        for suffix, gear in (('', 'gear 1'), ('-2', 'gear 2')):
            profile.add_argument(flag + suffix, dest=key + suffix[1:], type=float,
                                help=f'{what} of {gear}. ISO 21771-1.')
    body.add_argument('--face-width-2', dest='face_width2', type=float,
                        help='face width of gear 2 [mm] (default: that of gear 1).')
    body.add_argument('--axial-offset', type=float,
                        help='axial offset [mm] of the datum face of gear 2 from that of '
                             'gear 1, towards face II (3D model).')
    body.add_argument('--bore', type=float, help='bore diameter of gear 1 [mm] (0 = none).')
    body.add_argument('--bore-2', dest='bore2', type=float,
                        help='bore diameter of gear 2 [mm] (0 = none).')
    body.add_argument('--rim-diameter', type=float,
                        help='outer (rim) diameter of an internal gear [mm] '
                             '(default: root diameter + 6 m).')
    herringbone.add_argument('--herringbone', action='store_true', default=None,
                        help='herringbone (double helical) gears: two helices of opposite hand, '
                             'symmetric about the middle plane; --face-width is the total width B.')
    herringbone.add_argument('--herringbone-gap', type=float,
                        help='width of the gap between the two helices [mm] (0 = they meet).')
    herringbone.add_argument('--herringbone-round', type=float,
                        help='rounding of the middle zone [mm] either side of the middle plane, '
                             'for halves that meet (0 = sharp apex).')
    herringbone.add_argument('--herringbone-groove-depth', type=float,
                        help='depth of the gap below the root circle [mm] (default 0.25 m).')
    herringbone.add_argument('--herringbone-relief', type=float,
                        help='backlash at the middle of halves that meet: relief [mm] of both '
                             'flanks of both gears at the middle plane (0 = exact shape).')
    herringbone.add_argument('--herringbone-relief-length', type=float,
                        help='length [mm] of the middle relief either side of the middle plane '
                             '(default: the rounding).')
    rack.add_argument('--rack', action='store_true',
                        help='a rack in place of gear 2, spur or helical, in mesh with gear 1. Its tooth '
                             'takes the gear 2 options --addendum-2, --dedendum-2, --hob-edge-2 (root radius), '
                             '--tooth-edge-2 (tip round), --tip-chamfer-2 and --face-width-2 (default: as gear 1); '
                             'see docs/rack.md.')
    rack.add_argument('--rack-teeth', type=int,
                        help='number of teeth of the rack (default: as many as the pinion).')
    rack.add_argument('--rack-length', type=float,
                        help='length of the rack [mm], instead of a number of teeth.')
    rack.add_argument('--rack-height', type=float,
                        help='height of the rack [mm], back to tip line (default: 3 m_n of '
                             'body below the root line).')
    for flag, what in (
            ('--rack-tip-relief', 'tip relief of the rack [mm] (0 = none)'),
            ('--rack-tip-relief-start', 'where it starts: height over the datum line [mm], negative below it'),
            ('--rack-root-relief', 'root relief of the rack [mm] (0 = none)'),
            ('--rack-root-relief-start', 'where it starts: height over the datum line [mm], negative below it'),
            ('--rack-profile-slope', 'profile slope of the rack [mm] (> 0 towards the tip, < 0 towards the root)'),
            ('--rack-profile-crowning', 'profile crowning of the rack [mm] (0 = none)'),
            ('--rack-crowning-centre', 'its centre: height over the datum line [mm] (default: middle of the flank)')):
        rack.add_argument(flag, type=float, help=f'{what}.')
    bevel.add_argument('--bevel', action='store_true',
                        help='a straight bevel gear pair instead of a cylindrical one (issue #45): '
                             '--z1, --z2, --module (outer transverse module), --face-width are needed; '
                             'see docs/bevel.md.')
    bevel.add_argument('--shaft-angle', type=float,
                        help='shaft angle Sigma [deg] (default 90).')
    bevel.add_argument('--spiral-angle', type=float,
                        help='mean spiral angle beta_m [deg]; makes a face-milled '
                             'spiral bevel pair instead of a straight one.')
    spiral.add_argument('--bevel-depth', choices=('uniform', 'tapered'),
                        help='tooth depth of the spiral bevel pair, uniform '
                             '(default: face and root cones parallel to the pitch cone) or tapered (through the '
                             'apex; the same flanks).')
    bevel.add_argument('--bevel-tip-cone', choices=('apex', 'parallel'),
                        help="tip cone of tapered teeth, through the apex (default) or "
                             "parallel to the mate's root cone (Gleason's convention: the same clearance along "
                             "the face). A spiral bevel pair needs --bevel-depth tapered for it.")
    spiral.add_argument('--bevel-cutting', choices=('face-milling', 'face-hobbing'),
                        help='face milling (default: single indexing, '
                             'circular tooth line) or face hobbing (continuous indexing, extended-epicycloid '
                             'tooth line).')
    spiral.add_argument('--blade-groups', type=int,
                        help='with --bevel-cutting face-hobbing: number of blade '
                             'groups z_0 of the cutter (default 5).')
    spiral.add_argument('--spiral-hand', choices=('right', 'left'),
                        help='hand of spiral of gear 1 (default right).')
    spiral.add_argument('--cutter-radius', type=float,
                        help='cutter radius r_c [mm] (default R_m).')
    for flag, dest, gear in (('--lengthwise-crowning', 'lengthwise_crowning1', 1),
                             ('--lengthwise-crowning-2', 'lengthwise_crowning2', 2)):
        spiral.add_argument(flag, dest=dest, type=float,
                            help=f'lengthwise crowning of gear {gear} [mm], '
                                 'nominal relief at toe and heel by a cutter radius mismatch (default 0: '
                                 'exact conjugate teeth).')
    for flag, dest, gear in (('--bevel-profile-crowning', 'bevel_profile_crowning1', 1),
                             ('--bevel-profile-crowning-2', 'bevel_profile_crowning2', 2)):
        spiral.add_argument(flag, dest=dest, type=float,
                            help=f'profile crowning of gear {gear} [mm], '
                                 'relief at its tip on the mean sphere by circular-arc blades (default 0).')
    for flag, dest, gear in (('--bevel-bias', 'bevel_bias1', 1), ('--bevel-bias-2', 'bevel_bias2', 2)):
        spiral.add_argument(flag, dest=dest, type=float,
                            help=f'bias (flank twist) of gear {gear} [mm], '
                                 'relief at heel tip and toe root, added at heel root and toe tip (default 0).')
    for flag, dest, gear in (('--blade-angle-relief', 'blade_angle_relief1', 1),
                             ('--blade-angle-relief-2', 'blade_angle_relief2', 2)):
        spiral.add_argument(flag, dest=dest, type=float,
                            help=f'blade angle change of gear {gear} [mm], '
                                 'relief at its tip on the mean sphere (negative: at its root), about as much '
                                 'added on the other side of the pitch cone (default 0).')
    pair.add_argument('--pressure-angle', type=float,
                        help='pressure angle alpha [deg] (normal for helical gears).')
    pair.add_argument('--backlash', type=float,
                        help='backlash factor b: each flank of both gears moves in by b m / 2 '
                             'normal to itself (bevel gears: default 0; with the module at the heel, for '
                             'spiral teeth the mean normal module).')
    end_mill.add_argument('--tool-radius', type=float,
                        help='radius (mm) of the ball end mill the mating-optimised '
                             'fillet has to fit (issue #41, external spur pairs; 0 = no limit).')
    end_mill.add_argument('--tool-neck', type=float,
                        help='neck diameter (mm) of that end mill, checked for access '
                             'to the tooth space (default: twice the tool radius).')
    end_mill.add_argument('--tool-scallop', type=float,
                        help='largest scallop height (mm) between the end mill passes; '
                             'writes the tool path as <name>_gear1_toolpath.csv and '
                             '<name>_gear2_toolpath.csv (issue #41).')
    end_mill.add_argument('--tool-machine', choices=TOOL_MACHINES,
                        help='machine set-up of the end mill (issue #41): 3+1 (default), '
                             '3+2, 4axis or 5axis.')
    end_mill.add_argument('--tool-entry', choices=TOOL_ENTRIES,
                        help='direction of entry of the end mill: radial (default; a ring '
                             'gear from the bore with an angle head) or axial (from the face).')
    end_mill.add_argument('--tool-holder', type=float,
                        help='tool holder diameter (mm) checked against the teeth '
                             '(0 = not checked).')
    end_mill.add_argument('--tool-length', type=float,
                        help='neck length (mm) from the ball centre to the holder '
                             '(0 = not checked).')
    root.add_argument('--fillet-method', choices=FILLET_METHODS,
                        help='root fillet method (overrides config.json).')
    root.add_argument('--fillet-method-2', choices=FILLET_METHODS,
                        help='root fillet method of gear 2 (default: as gear 1).')
    root.add_argument('--cutter-teeth', type=int,
                        help='shaper cutter tooth count (overrides config.json).')
    root.add_argument('--cutter-tip-radius', type=float,
                        help='shaper cutter tip radius rho0/m (default: c).')
    root.add_argument('--cutter-protuberance', type=float,
                        help='shaper cutter protuberance delta0/m.')
    root.add_argument('--cutter-shift', type=float,
                        help='shaper cutter profile shift x0.')
    root.add_argument('--cutter-protuberance-angle', type=float,
                        help='normal pressure angle alpha_pr0 (deg) of the shaper '
                             "cutter's protuberance flank, a secondary involute (ISO 21771-1, "
                             '11.1.3); default: the tip round runs into the offset main flank.')
    root.add_argument('--mating-allowance', type=float,
                        help='centre distance allowance of the mating-optimised fillet '
                             '(x m).')
    output.add_argument('--shape-tolerance', type=float,
                        help='largest shape error allowed [mm] (config.json: 0.0001); the points of '
                             'every flank, root fillet and tip chamfer are then chosen for each gear '
                             'so that its spline stays within it (0 = use the segment counts).')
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
    tools.add_argument('--tool-shapes', action='store_true',
                        help='also write the cutting tools that make the two gears as drawn: the rack '
                             'or hob, the shaper cutter or the largest ball end mill (by the root fillet '
                             'method) and a power skiving cutter, as DXF files (with --step also as STEP '
                             'files), and their dimensions as <name>_tools.txt. See docs/tools.md.')
    for flag, kind, what in (('--skiving-teeth', int, 'number of teeth z_0 (default 20)'),
                             ('--skiving-shaft-angle', float, 'shaft angle Sigma [deg] (default 20)'),
                             ('--skiving-rake-angle', float, 'top rake angle [deg] (default 0)'),
                             ('--skiving-relief-angle', float,
                              'top relief angle, tip cone to axis [deg] (default 5)'),
                             ('--skiving-profile-shift', float, 'profile shift coefficient x_0 (default 0)'),
                             ('--skiving-width', float, 'length of the teeth along the axis [mm] (default 3 m_n)')):
        tools.add_argument(flag, type=kind, help=f'{what} of the skiving cutter.')
    output.add_argument('--dxf-reference', action='store_true',
                        help='add a REFERENCE layer to the DXF with the operating pitch '
                             'circles, the gear centres and the line of centres (bevel gears: the '
                             'axes, pitch cones and the pitch circles of the developments).')
    pair.add_argument('--tip-shortening', action=argparse.BooleanOptionalAction, default=None,
                        help='shorten the tips of a profile-shifted external pair so the '
                             'clearance stays (d - a)*m (overrides config.json).')
    run.add_argument('--name',
                        help='base name of the output files '
                             '(default: gear data + time stamp, which never '
                             'overwrites earlier files; files of a given name are replaced).')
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
    skiving = {key: getattr(args, key) for key, _ in config_manager.SKIVING_KEYS}
    unused = option_checks.flags(given, skiving)
    if unused and not args.tool_shapes:
        parser.error(f"only for the cutting tools: {unused} (give --tool-shapes too).")
    unused = option_checks.flags(given, option_checks.RACK_ONLY)
    rack_wanted = args.rack or (args.headless and not args.bevel and config_manager.file_asks_for_rack(args.params))
    if unused and not rack_wanted:
        parser.error(f"only for a rack: {unused} (give --headless --rack).")
    if args.rack and args.bevel:
        parser.error("--rack and --bevel are two kinds of gearing: give one of them.")
    if args.rack and not args.headless:
        parser.error("--rack needs --headless (in the GUI, tick the rack in frame 1.7).")
    if args.headless and args.bevel:
        sys.exit(run_bevel_headless(args, given))
    bevel_flags = option_checks.flags(given, option_checks.BEVEL_ONLY)
    if args.bevel:
        parser.error("--bevel needs --headless (in the GUI, tick the bevel gear pair in frame 1.6).")
    if bevel_flags:
        parser.error(f"only for bevel gears: {bevel_flags} (give --headless --bevel).")
    if args.headless:
        overrides = {'module': args.module, 'z1': args.z1, 'z2': args.z2,
                     'x1': args.x1, 'x2': args.x2, 'helix_angle': args.helix_angle,
                     'helix_hand': args.helix_hand, 'face_width': args.face_width,
                     'face_width2': args.face_width2, 'axial_offset': args.axial_offset,
                     'bore': args.bore, 'bore2': args.bore2, 'rim_diameter': args.rim_diameter,
                     'herringbone': args.herringbone, 'herringbone_gap': args.herringbone_gap,
                     'herringbone_round': args.herringbone_round,
                     'herringbone_groove_depth': args.herringbone_groove_depth,
                     'herringbone_relief': args.herringbone_relief,
                     'herringbone_relief_length': args.herringbone_relief_length,
                     'speed_n1': args.speed_n1,
                     'torque_t1': args.torque_t1,
                     'elastic_modulus': args.elastic_modulus,
                     'poisson_ratio': args.poisson_ratio,
                     'elastic_modulus2': args.elastic_modulus2,
                     'poisson_ratio2': args.poisson_ratio2,
                     **{f.attr: getattr(args, f.attr) for f in RATING_FIELDS},
                     'center_distance': args.center_distance,
                     'a2': args.a2, 'd2': args.d2, 'c2': args.c2, 'e2': args.e2,
                     'esns': args.esns, 'esni': args.esni, 'esns2': args.esns2,
                     'esni2': args.esni2, 'protuberance': args.protuberance,
                     'protuberance_angle': args.protuberance_angle, 'allowance': args.allowance,
                     'protuberance2': args.protuberance2,
                     'protuberance_angle2': args.protuberance_angle2,
                     'allowance2': args.allowance2, 'chamfer': args.chamfer,
                     'chamfer_angle': args.chamfer_angle, 'chamfer2': args.chamfer2,
                     'chamfer_angle2': args.chamfer_angle2,
                     'tip_relief': args.tip_relief,
                     'tip_relief_d': args.tip_relief_d,
                     'root_relief': args.root_relief,
                     'root_relief_d': args.root_relief_d,
                     'tip_relief2': args.tip_relief2,
                     'tip_relief_d2': args.tip_relief_d2,
                     'root_relief2': args.root_relief2,
                     'root_relief_d2': args.root_relief_d2,
                     'profile_slope': args.profile_slope,
                     'profile_crowning': args.profile_crowning,
                     'profile_crowning_d': args.profile_crowning_d,
                     'profile_slope2': args.profile_slope2,
                     'profile_crowning2': args.profile_crowning2,
                     'profile_crowning_d2': args.profile_crowning_d2,
                     'pressure_angle': args.pressure_angle,
                     'backlash': args.backlash, 'a': args.a, 'd': args.d, 'c': args.c,
                     'e': args.e, 'mating_allowance': args.mating_allowance,
                     'tool_radius': args.tool_radius, 'tool_neck': args.tool_neck,
                     'tool_scallop': args.tool_scallop,
                     'tool_machine': args.tool_machine, 'tool_entry': args.tool_entry,
                     'tool_holder': args.tool_holder, 'tool_length': args.tool_length,
                     'fillet_method_2': args.fillet_method_2,
                     'cutter_tip_radius': args.cutter_tip_radius,
                     'cutter_protuberance': args.cutter_protuberance,
                     'cutter_shift': args.cutter_shift,
                     'cutter_protuberance_angle': args.cutter_protuberance_angle,
                     'shape_tolerance': args.shape_tolerance}
        rack = {key: getattr(args, key) for key in option_checks.RACK_ONLY}
        if rack_wanted:
            sys.exit(run_rack_headless(args.output_dir, args.fillet_method, args.cutter_teeth, args.name,
                                       args.pin_diameter, args.params, overrides, args.dxf_reference, args.step,
                                       args.step_tolerance, rack, given))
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
