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

from .core import gear_core, inspection
from .core.models import FILLET_METHODS, HELIX_HANDS, ShaperCutterParameters
from .io import dxf_exporter, image_exporter
from .utils import config_manager, output_naming


def _apply_overrides(params, overrides: dict):
    """Apply direct command-line gear values (module, z1, z2, x1, x2) to ``params``."""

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
    helix = {key: overrides[name] for key, name in (('helix_angle_deg', 'helix_angle'),
                                                    ('helix_hand', 'helix_hand'),
                                                    ('face_width', 'face_width'),
                                                    ('center_distance', 'center_distance'),
                                                    ('driven_addendum_factor', 'a2'),
                                                    ('driven_dedendum_factor', 'd2'),
                                                    ('driven_hob_edge_radius', 'c2'),
                                                    ('driven_tooth_edge_radius', 'e2'))
             if overrides.get(name) is not None}
    if (driver is params.driver and driven is params.driven and module == params.module
            and not helix):
        return params
    return replace(params, module=module, driver=driver, driven=driven, **helix)


def run_headless_mode(
    output_dir: Optional[str] = None,
    fillet_method: Optional[str] = None,
    cutter_teeth: Optional[int] = None,
    name: Optional[str] = None,
    pin_diameters: tuple = (None, None),
    tip_shortening: Optional[bool] = None,
    params_file: Optional[str] = None,
    overrides: Optional[dict] = None,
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
        overrides: Direct gear values: ``module``, ``z1``, ``z2``, ``x1``,
            ``x2``, ``helix_angle``, ``helix_hand``, ``face_width``,
            ``center_distance``, and ``a2``, ``d2``, ``c2``, ``e2`` (the basic
            rack of gear 2) (``None`` entries are ignored).  A centre
            distance sets ``x2`` (the given ``x2`` is not used).  They override the file.

    Returns:
        Process exit code (0 on success).
    """

    print("Running in headless mode...")

    config_data = config_manager.load_app_config()

    try:
        if params_file is not None:
            ok, loaded = config_manager.load_params(params_file)
            if not ok:
                raise ValueError(loaded)
            config_data = config_manager.config_with_inputs(config_data, loaded)
            file_pins = config_manager.pin_diameters_from_inputs(loaded)
            pin_diameters = tuple(
                given if given is not None else from_file
                for given, from_file in zip(pin_diameters, file_pins)
            )
        params = config_manager.get_default_gear_pair_parameters(config_data)
        params = _apply_overrides(params, overrides or {})
        if fillet_method is not None:
            shaper = params.shaper_cutter
            if fillet_method == 'shaper_trochoid' and shaper is None:
                shaper = config_manager.build_shaper_cutter_parameters(
                    config_manager.get_shaper_defaults(config_data)
                )
            params = replace(params, root_fillet_method=fillet_method, shaper_cutter=shaper)
        if tip_shortening is not None:
            params = replace(params, tip_shortening=tip_shortening)
        if cutter_teeth is not None:
            base = params.shaper_cutter or ShaperCutterParameters()
            # dataclasses.replace re-runs __post_init__, so the value is validated.
            params = replace(params, shaper_cutter=replace(base, teeth=cutter_teeth))

        working_dir = config_manager.resolve_working_directory(
            output_dir or config_manager.get_default_working_directory(config_data)
        )
        os.makedirs(working_dir, exist_ok=True)

        # A given centre distance sets the profile shift of gear 2.
        params = gear_core.resolve_center_distance(params)
        result = gear_core.generate_gear_pair(params)
        analysis = result.analysis
        dims = inspection.inspect_gear_pair(params, result, pin_diameters)
        base = name or output_naming.unique_basename(working_dir, params)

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
        )
        record_path = os.path.join(working_dir, base + '.json')
        record_inputs = output_naming.inputs_from_parameters(params)
        for key, value in zip(('pin_diameter_1', 'pin_diameter_2'), pin_diameters):
            record_inputs[key] = '' if value is None else value
        output_naming.write_run_record(
            record_path,
            record_inputs,
            result,
            {'png': os.path.basename(image_path), 'dxf': os.path.basename(dxf_path)},
            dims,
        )
    except Exception as exc:  # report any failure as a non-zero exit code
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
              f"(from the given centre distance; ISO 21771-1, 5.3.4)")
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
        for note in data.notes:
            print(f"Warning ({label}): {note}")
    for line in result.basic.mesh.lines():
        print(f"Basic data (mesh): {line}")
    print(f"Gear 1 undercut : {result.gear1.undercut_status}")
    print(f"Gear 2 undercut : {result.gear2.undercut_status}")
    for label, gear in (("Gear 1", result.gear1), ("Gear 2", result.gear2)):
        for note in gear.notes:
            print(f"Warning ({label}): {note}")
        if gear.fillet_info is not None:
            for line in gear.fillet_info.lines(params.module):
                print(f"Fillet ({label}): {line}")
        if gear.root_strength is not None:
            for line in gear.root_strength.lines(params.module):
                print(f"Root strength ({label}): {line}")
    for label, gear_dims in (("Gear 1", dims[0]), ("Gear 2", dims[1])):
        for line in gear_dims.summary_lines(label):
            print(line)
        for note in gear_dims.notes:
            print(f"Note ({label} inspection): {note}")
    print(f"Wrote {image_path}")
    print(f"Wrote {dxf_path}")
    print(f"Wrote {record_path}")
    return 0


def main(argv: Optional[list[str]] = None) -> None:
    """Parse command-line arguments and execute the requested mode."""

    parser = argparse.ArgumentParser(
        description="A fine gear profile generator for spur, helical and internal gears."
    )
    parser.add_argument('--headless', action='store_true',
                        help='Run without a GUI using the defaults from config.json (or --params FILE).')
    parser.add_argument('--output-dir', help='Headless output directory.')
    parser.add_argument('--params', metavar='FILE',
                        help='Headless: read the gear inputs from a parameter file, an old '
                             'Inputs.dat or a result .json (the files the GUI can Load). '
                             'Values it does not hold come from config.json; the options '
                             'below override it.')
    parser.add_argument('--module', type=float, help='Headless: module m [mm].')
    parser.add_argument('--z1', type=int, help='Headless: teeth of gear 1.')
    parser.add_argument('--z2', type=int,
                        help='Headless: teeth of gear 2 (negative for an internal gear).')
    parser.add_argument('--x1', type=float, help='Headless: profile shift factor of gear 1.')
    parser.add_argument('--x2', type=float, help='Headless: profile shift factor of gear 2.')
    parser.add_argument('--helix-angle', type=float,
                        help='Headless: helix angle beta [deg] (0 = spur). With a helix angle the '
                             'module, pressure angle and profile shifts are normal-plane values.')
    parser.add_argument('--helix-hand', choices=HELIX_HANDS,
                        help='Headless: helix hand of gear 1 (an external mate has the other hand).')
    parser.add_argument('--face-width', type=float,
                        help='Headless: face width [mm], for the overlap ratio.')
    parser.add_argument('--center-distance', type=float,
                        help='Headless: given centre distance a_w [mm]; sets the profile shift of '
                             'gear 2 (x2 is then not used). ISO 21771-1, 5.3.4.')
    for flag, key, what in (('--addendum-2', 'a2', 'addendum factor a'),
                            ('--dedendum-2', 'd2', 'dedendum factor d'),
                            ('--hob-edge-2', 'c2', 'hob edge radius factor c'),
                            ('--tooth-edge-2', 'e2', 'tooth edge radius factor e')):
        parser.add_argument(flag, dest=key, type=float,
                            help=f'Headless: {what} of the basic rack of gear 2 (default: the '
                                 f'gear 1 value). ISO 21771-1, 9.2.')
    parser.add_argument('--fillet-method', choices=FILLET_METHODS,
                        help='Headless: root fillet method (overrides config.json).')
    parser.add_argument('--cutter-teeth', type=int,
                        help='Headless: shaper cutter tooth count (overrides config.json).')
    parser.add_argument('--tip-shortening', action=argparse.BooleanOptionalAction, default=None,
                        help='Headless: shorten the tips of a profile-shifted external pair so the '
                             'clearance stays (d - a)*m (overrides config.json).')
    parser.add_argument('--name',
                        help='Headless: base name of the output files '
                             '(default: gear data + time stamp, never overwrites).')
    parser.add_argument('--pin-diameter', type=float,
                        help='Headless: pin/ball diameter [mm] for gear 1 (default: ideal pin).')
    parser.add_argument('--pin-diameter-2', type=float,
                        help='Headless: pin/ball diameter [mm] for gear 2 (default: ideal pin).')

    args = parser.parse_args(argv)

    if args.headless:
        overrides = {'module': args.module, 'z1': args.z1, 'z2': args.z2,
                     'x1': args.x1, 'x2': args.x2, 'helix_angle': args.helix_angle,
                     'helix_hand': args.helix_hand, 'face_width': args.face_width,
                     'center_distance': args.center_distance,
                     'a2': args.a2, 'd2': args.d2, 'c2': args.c2, 'e2': args.e2}
        sys.exit(run_headless_mode(args.output_dir, args.fillet_method, args.cutter_teeth, args.name,
                                   (args.pin_diameter, args.pin_diameter_2), args.tip_shortening,
                                   args.params, overrides))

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
