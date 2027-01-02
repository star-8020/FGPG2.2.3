"""Drive the real Tkinter GUI.

Skipped automatically when Tk or a display is not available.  In CI the
suite runs under ``xvfb-run`` so these tests execute there.
"""

import os
import tempfile
import unittest
from unittest import mock

try:
    import tkinter as tk
    _root = tk.Tk()
    _root.destroy()
    TK_AVAILABLE = True
except Exception:  # ImportError (no Tk) or TclError (no display)
    TK_AVAILABLE = False


@unittest.skipUnless(TK_AVAILABLE, "Tkinter with a display is required")
class TestGearAppGui(unittest.TestCase):

    def setUp(self):
        from fine_gear_profile_generator.gui import fgpg_gui

        self.fgpg_gui = fgpg_gui
        self.errors = []
        self._orig_showerror = fgpg_gui.messagebox.showerror
        fgpg_gui.messagebox.showerror = lambda title, msg: self.errors.append(msg)
        self._tmp = tempfile.TemporaryDirectory()
        self.app = fgpg_gui.GearApp()
        self.app.withdraw()
        self.app.vars['working_directory'].set(self._tmp.name)

    def tearDown(self):
        self.app.destroy()
        self.fgpg_gui.messagebox.showerror = self._orig_showerror
        self._tmp.cleanup()

    def test_run_rack_and_shaper(self):
        for method in ('rack_trochoid', 'shaper_trochoid'):
            with self.subTest(method=method):
                self.app.vars['root_fillet_method'].set(method)
                self.app._toggle_shaper_widgets()
                self.app.run_calculation()
                self.assertEqual(self.errors, [])
                self.assertTrue(self.app.status_var.get().startswith("Run: OK"))
                self.assertEqual(self.app.vars['contact_ratio'].get(), "1.5471")
                self.assertEqual(self.app.vars['contact_ratio_drawn'].get(), "1.4784")
        files = sorted(os.listdir(self._tmp.name))
        # two runs -> two separate sets of files, nothing overwritten
        self.assertEqual(len(files), 6, files)
        self.assertEqual(sum(f.endswith('.dxf') for f in files), 2)
        self.assertIn('Saved FGPG_', self.app.status_var.get())

    def test_every_input_is_in_the_window(self):
        """Each has a field in the part that its definition names, and its value is used (core/options.py)."""

        from fine_gear_profile_generator.core.models import unchecked_parameters
        from fine_gear_profile_generator.tests.test_options import EVERY_INPUT, NO_FIELD, WANTED

        for one in EVERY_INPUT:
            if one.section:
                self.assertIn(one.key, self.app.input_widgets)
        self.app.flank_line_inputs = lambda: {'gear1': {'both': {'C_beta': '0.004'}}}
        for one, value in WANTED.items():
            if one.key in self.app.input_widgets:
                self.app.vars[one.key].set(one.value_for_file(value) if one.is_flag else str(value))
        with unchecked_parameters():
            params = self.app._params_from_ui()
        self.assertEqual(self.errors, [])
        for one, value in WANTED.items():
            if one.key not in NO_FIELD:
                self.assertEqual(one.value_in(params), value, one.key)

    def test_shaper_frame_visibility_follows_method(self):
        self.app.vars['root_fillet_method'].set('shaper_trochoid')
        self.app._toggle_shaper_widgets()
        self.assertTrue(self.app.shaper_frame.grid_info())
        self.app.vars['root_fillet_method'].set('rack_trochoid')
        self.app._toggle_shaper_widgets()
        self.assertFalse(self.app.shaper_frame.grid_info())

    def test_mating_fillet_option(self):
        self.assertEqual(self.app.vars['mating_allowance'].get(), '0.05')
        self.assertFalse(self.app.input_widgets["mating_allowance"][1].grid_info())
        self.app.vars['root_fillet_method'].set('mating_optimized')
        self.app._toggle_shaper_widgets()
        self.assertTrue(self.app.input_widgets["mating_allowance"][1].grid_info())
        self.assertFalse(self.app.shaper_frame.grid_info())
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertTrue(self.app.status_var.get().startswith("Run: OK"))
        self.assertIn("Gear 1 fillet: rho_f", self.app.warning_var.get())
        # Ball end mill of the machining-centre mode (issue #41), shown with the method.
        self.assertTrue(self.app.input_widgets["mating_tool_radius"][1].grid_info())
        self.assertTrue(self.app.input_widgets["mating_tool_machine"][1].grid_info())
        self.assertEqual(self.app.vars['mating_tool_machine'].get(), '3+1')
        self.assertEqual(self.app.vars['mating_tool_entry'].get(), 'radial')
        self.assertEqual(self.app.vars['mating_tool_radius'].get(), '0.0')
        self.app.vars['mating_tool_radius'].set('0.7')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn("end mill r_T = 0.7000 mm", self.app.warning_var.get())
        lines = [line for line in self.app.warning_var.get().splitlines() if "end mill r_T" in line]
        self.assertTrue(all(line.startswith("\u26a0") for line in lines), lines)
        # An end mill that fits is information, not a warning (issue #118).
        self.app.vars['mating_tool_radius'].set('0.3')
        self.app.run_calculation()
        lines = [line for line in self.app.warning_var.get().splitlines() if "end mill" in line]
        self.assertTrue(any("fits the end mill r_T = 0.3000 mm" in line for line in lines), lines)
        self.assertTrue(all(line.startswith("\u2139") for line in lines), lines)
        self.app.vars['mating_tool_radius'].set('0.7')
        self.assertEqual(self.app._ui_values()['mating_tool_radius'], '0.7')
        self.app.vars['root_fillet_method'].set('rack_trochoid')
        self.app._toggle_shaper_widgets()
        self.assertFalse(self.app.input_widgets["mating_tool_radius"][1].grid_info())
        self.assertFalse(self.app.input_widgets["mating_tool_length"][1].grid_info())
        self.assertEqual(self.app.vars['contact_ratio_drawn'].get(), "1.4784")
        self.app.vars['mating_allowance'].set('-1')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)

    def test_given_centre_distance_sets_x2(self):
        self.assertEqual(self.app.vars['center_distance_aw'].get(), '')
        self.app.vars['center_distance_aw'].set('27.5')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars['center_distance'].get(), "27.5000 mm, given: x2 = 0.3329")
        self.app.vars['center_distance_aw'].set('25')  # less than a_d cos(alpha)
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('too small', self.errors[0])

    def test_gear2_basic_rack_fields(self):
        for key in ('addendum_factor_a2', 'dedendum_factor_d2', 'hob_edge_radius_c2',
                    'tooth_edge_radius_e2'):
            self.assertEqual(self.app.vars[key].get(), '')
        self.assertFalse(self.app._params_from_ui().has_driven_rack)
        self.app.vars['addendum_factor_a2'].set('0.8')
        self.app.vars['dedendum_factor_d2'].set('1.4')
        params = self.app._params_from_ui()
        self.assertEqual(params.rack_factors('driven'), (0.8, 1.4, 0.2, 0.1))
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.app.vars['addendum_factor_a2'].set('0')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('Gear 2 addendum', self.errors[0])

    def test_thickness_limits_show_w_and_m_ranges(self):
        self.app.vars['thickness_upper_esns'].set('-0.05')
        self.app.vars['thickness_lower_esni'].set('-0.12')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        text = self.app.vars[self.fgpg_gui.INSPECTION_RESULTS[0]].get()
        self.assertIn('span W limits', text)
        self.assertIn('M limits', text)
        self.app.vars['thickness_lower_esni'].set('')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('both tooth thickness', self.errors[0])

    def test_protuberance_hob_inputs(self):
        self.assertEqual(self.app._params_from_ui().protuberance('driver'), (0.0, 10.0, 0.0))
        self.app.vars['hob_protuberance_pr'].set('0.05')
        self.app.vars['hob_allowance_q'].set('0.01')
        self.app.vars['hob_protuberance_angle2'].set('8')
        params = self.app._params_from_ui()
        self.assertEqual(params.protuberance('driver'), (0.05, 10.0, 0.01))
        self.assertEqual(params.protuberance('driven'), (0.05, 8.0, 0.01))
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.app.vars['hob_allowance_q'].set('0.1')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('allowance q', self.errors[0])

    def test_tip_chamfer_inputs(self):
        self.assertEqual(self.app._params_from_ui().tip_chamfer('driver'), (0.0, 30.0))
        self.app.vars['tip_chamfer_hk'].set('0.1')
        self.app.vars['tip_chamfer_angle2'].set('35')
        params = self.app._params_from_ui()
        self.assertEqual(params.tip_chamfer('driver'), (0.1, 30.0))
        self.assertEqual(params.tip_chamfer('driven'), (0.1, 35.0))
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.app.vars['tip_chamfer_angle'].set('15')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('Chamfering pressure angle', self.errors[0])

    def test_profile_relief_inputs(self):
        self.assertEqual(self.app._params_from_ui().profile_relief('driver'), (0.0, 0.0, 0.0, 0.0))
        self.app.vars['tip_relief_caa'].set('0.01')
        self.app.vars['tip_relief_dca'].set('19.8')
        self.app.vars['root_relief_caf2'].set('0.005')
        self.app.vars['root_relief_dcf2'].set('34.5')
        params = self.app._params_from_ui()
        self.assertEqual(params.profile_relief('driver'), (0.01, 19.8, 0.0, 0.0))
        self.assertEqual(params.profile_relief('driven'), (0.0, 0.0, 0.005, 34.5))
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.app.vars['tip_relief_dca'].set('')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('d_C_alpha_a', self.errors[0])

    def test_invalid_input_shows_error(self):
        self.app.vars['root_fillet_method'].set('shaper_trochoid')
        self.app.vars['shaper_n0'].set('3')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('>= 5', self.errors[0])

    def test_save_then_load_restores_values(self):
        self.app.vars['root_fillet_method'].set('shaper_trochoid')
        self.app.vars['shaper_n0'].set('42')
        path = os.path.join(self._tmp.name, 'my_gear.json')
        self.app.save_params_to_file(path)
        self.app.vars['root_fillet_method'].set('rack_trochoid')
        self.app.vars['shaper_n0'].set('99')
        self.app.load_params_from_file(path)
        self.assertEqual(self.app.vars['shaper_n0'].get(), '42')
        self.assertTrue(self.app.shaper_frame.grid_info())  # toggled after load
        self.assertEqual(self.app.status_var.get(), 'Loaded my_gear.json')

    def test_load_resets_keys_missing_from_the_file(self):
        # An older spur parameter file has no helix, face width, tip shortening or
        # gear 2 method: those inputs go back to the config.json defaults, as in a
        # headless run with --params, instead of keeping what was typed before.
        import json
        path = os.path.join(self._tmp.name, 'old_spur.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'module_m': '2', 'teeth_number_z': '21', 'shaper_tip_radius_factor': None}, handle)
        defaults = dict(self.app._default_inputs)
        self.app.vars['helix_angle_beta'].set('20')
        self.app.vars['face_width'].set('15')
        self.app.vars['tip_shortening'].set('on')
        self.app.vars['root_fillet_method_2'].set('mating_optimized')
        self.app.vars['teeth_number_z2'].set('50')
        self.app.vars['shaper_tip_radius_factor'].set('0.3')
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars['module_m'].get(), '2')
        self.assertEqual(self.app.vars['teeth_number_z'].get(), '21')
        for key in ('helix_angle_beta', 'face_width', 'tip_shortening', 'root_fillet_method_2',
                    'teeth_number_z2'):
            self.assertEqual(self.app.vars[key].get(), defaults[key], key)
        self.assertEqual(self.app.vars['shaper_tip_radius_factor'].get(), '')  # None -> blank
        self.assertEqual(self.app.vars['tip_shortening'].get(), 'off')
        self.assertEqual(float(self.app.vars['helix_angle_beta'].get()), 0.0)

    def test_shape_tolerance_default_and_older_files(self):
        import json
        self.assertEqual(self.app.vars['shape_tolerance'].get(), '0.0001')
        self.assertEqual(self.app._params_from_ui().segmentation.tolerance, 0.0001)
        # A file saved with segment counts, before the tolerance existed, keeps them.
        path = os.path.join(self._tmp.name, 'old.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'module_m': '2', 'seg_involute': '20', 'seg_root_r': '20'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars['shape_tolerance'].get(), '')
        segmentation = self.app._params_from_ui().segmentation
        self.assertIsNone(segmentation.tolerance)
        self.assertEqual(segmentation.involute, 20)

    def test_save_dialog_suggests_descriptive_name(self):
        with mock.patch.object(self.fgpg_gui.filedialog, 'asksaveasfilename', return_value='') as dialog:
            self.app.save_params_to_file()
        self.assertEqual(dialog.call_args.kwargs['initialfile'], 'FGPG_m1_z18x0.2_z36x0_rack_params.json')

    def test_load_result_record_restores_run_inputs(self):
        self.app.vars['module_m'].set('2')
        self.app.run_calculation()
        record = [f for f in os.listdir(self._tmp.name) if f.endswith('.json')][0]
        self.assertTrue(record.startswith('FGPG_m2_'))
        self.app.vars['module_m'].set('5')
        with mock.patch.object(self.fgpg_gui.filedialog, 'askopenfilename',
                               return_value=os.path.join(self._tmp.name, record)):
            self.app.load_params_from_file()
        self.assertEqual(self.app.vars['module_m'].get(), '2')

    def test_internal_pair_and_warnings_are_shown(self):
        self.app.vars['teeth_number_z'].set('10')
        self.app.vars['offset_factor_x'].set('0.8')     # pointed pinion tip
        self.app.vars['teeth_number_z2'].set('-60')     # internal ring gear
        self.app.vars['root_fillet_method'].set('shaper_trochoid')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertTrue(self.app.vars['center_distance'].get().endswith('mm (internal)'))
        warning = self.app.warning_var.get()
        self.assertIn('Gear 1: Tooth tip is pointed', warning)
        self.assertIn('Gear 2: Cutter trimming interference', warning)  # 50-tooth cutter in a 60-tooth ring

    def test_report_panel_scrolls_and_colours_warnings(self):
        self.app.vars['teeth_number_z'].set('10')
        self.app.vars['offset_factor_x'].set('0.8')     # pointed pinion tip
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        text = self.app.report_text
        # The panel shows exactly the report in warning_var, read-only.
        self.assertEqual(text.get('1.0', 'end-1c'), self.app.warning_var.get())
        self.assertEqual(str(text.cget('state')), 'disabled')
        self.assertEqual(int(text.cget('height')), self.fgpg_gui.REPORT_LINES)
        lines = self.app.warning_var.get().splitlines()
        self.assertGreater(len(lines), self.fgpg_gui.REPORT_LINES)  # more than fits: it scrolls
        for number, line in enumerate(lines, 1):
            tags = text.tag_names(f'{number}.1')
            self.assertEqual('warning' in tags, line.startswith('\u26a0'), line)
        self.assertTrue(any(line.startswith('\u26a0') for line in lines))
        self.assertTrue(any(line.startswith('\u2139') for line in lines))
        self.assertEqual(text.tag_cget('warning', 'foreground'), self.fgpg_gui.WARNING_COLOUR)
        self.assertTrue(self.app.report_scrollbar.winfo_exists())
        # A failed run clears the panel together with warning_var.
        with mock.patch.object(self.fgpg_gui.gear_core, 'generate_gear_pair',
                               side_effect=ValueError("boom")):
            self.app.run_calculation()
        self.assertEqual(text.get('1.0', 'end-1c'), '')

    def test_dxf_reference_layer_checkbox(self):
        import ezdxf
        self.assertEqual(self.app.vars['dxf_reference'].get(), 'off')
        for flag in ('off', 'on'):
            with self.subTest(flag=flag):
                self.app.vars['dxf_reference'].set(flag)
                self.app.run_calculation()
                self.assertEqual(self.errors, [])
                path = os.path.join(self._tmp.name, self.app.last_output_base + '.dxf')
                layers = {layer.dxf.name for layer in ezdxf.readfile(path).layers}
                self.assertEqual('REFERENCE' in layers, flag == 'on')

    def test_dxf_sections_checkbox(self):
        import json
        self.assertEqual(self.app.vars['dxf_sections'].get(), 'off')
        self.app.vars['dxf_sections'].set('on')
        # Spur: no section file, a note in the report.
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertFalse(os.path.exists(os.path.join(self._tmp.name, base + '_sections.dxf')))
        self.assertIn('helical gears only', self.app.warning_var.get())
        # Helical: <base>_sections.dxf, named in the status and the run record.
        self.app.vars['helix_angle_beta'].set('15')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + '_sections.dxf')))
        self.assertIn('_sections.dxf', self.app.status_var.get())
        with open(os.path.join(self._tmp.name, base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['files']['dxf_sections'], base + '_sections.dxf')
        self.assertEqual(record['inputs']['dxf_sections'], 'on')

    def test_step_checkbox(self):
        import json
        self.assertEqual(self.app.vars['step_output'].get(), 'off')
        self.app.vars['step_output'].set('on')
        # Without the 3D layer (or a face width) the 2D files are still written, with a note.
        with mock.patch.object(self.fgpg_gui.step_exporter, 'export_gear_pair_to_step',
                               side_effect=ImportError("The 3D model needs the optional CAD layer")):
            self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + '.dxf')))
        self.assertIn('STEP: no STEP file was written. The 3D model needs', self.app.warning_var.get())
        # With it: <base>.step, _gear1.step, _gear2.step, named in the status and the record.
        names = ['x.step', 'x_gear1.step', 'x_gear2.step']
        with mock.patch.object(self.fgpg_gui.step_exporter, 'export_gear_pair_to_step',
                               return_value=[os.path.join(self._tmp.name, n) for n in names]) as export:
            self.app.vars['face_width'].set('10')
            self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertEqual(export.call_args.args[3], self.app.last_output_base)
        self.assertIn('.step', self.app.status_var.get())
        with open(os.path.join(self._tmp.name, self.app.last_output_base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['files']['step'], names)
        self.assertEqual(record['inputs']['step_output'], 'on')

    def test_step_tolerance_field(self):
        self.assertEqual(self.app.vars['step_tolerance'].get(), '')
        self.app.vars['face_width'].set('10')
        target = mock.patch.object(self.fgpg_gui.step_exporter, 'export_gear_pair_to_step', return_value=['x.step'])
        # Blank or 0 is the full model.
        self.app.vars['step_output'].set('on')
        for text, tolerance in (('', 0.0), ('0', 0.0), ('0.001', 0.001)):
            with self.subTest(text=text), target as export:
                export.side_effect = lambda *args: args[5].append("Gear 1 measured") or ['x.step']
                self.app.vars['step_tolerance'].set(text)
                self.app.run_calculation()
                self.assertEqual(self.errors, [])
                self.assertEqual(export.call_args.args[4], tolerance)
                self.assertIn('\u2139 STEP accuracy: Gear 1 measured', self.app.warning_var.get())
        # A value out of range stops the run before anything is written.
        files = os.listdir(self._tmp.name)
        for number, text in enumerate(('0.2', '-0.001', 'fine'), 1):
            self.app.vars['step_tolerance'].set(text)
            self.app.run_calculation()
            self.assertEqual(len(self.errors), number, text)
        self.assertIn('between 0.0001 and 0.05 mm', self.errors[0])
        self.assertEqual(os.listdir(self._tmp.name), files)
        self.assertFalse(self.app.run_button.instate(['disabled']))
        # Without STEP output the field is not used.
        self.app.vars['step_output'].set('off')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 3)

    def test_tool_shapes(self):
        import json

        self.assertEqual(self.app.vars['tool_shapes'].get(), 'off')
        self.app.run_calculation()
        self.assertFalse([name for name in os.listdir(self._tmp.name) if 'hob' in name or 'tools' in name])
        self.app.vars['tool_shapes'].set('on')
        self.app.vars['skiving_teeth'].set('24')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        with open(os.path.join(self._tmp.name, base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['files']['tools'], [base + ending for ending in (
            '_gear1_hob.dxf', '_gear1_skiving.dxf', '_gear2_hob.dxf', '_gear2_skiving.dxf', '_tools.txt')])
        for name in record['files']['tools']:
            self.assertTrue(os.path.exists(os.path.join(self._tmp.name, name)), name)
        self.assertIn('skiving cutter: number of teeth z_0 = 24', self.app.warning_var.get())
        # A cutter that cannot be is an input error: no files.
        files = os.listdir(self._tmp.name)
        self.app.vars['skiving_teeth'].set('3')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(os.listdir(self._tmp.name), files)
        # The record brings the settings back.
        self.app.vars['tool_shapes'].set('off')
        self.app.load_params_from_file(os.path.join(self._tmp.name, base + '.json'))
        self.assertEqual((self.app.vars['tool_shapes'].get(), self.app.vars['skiving_teeth'].get()), ('on', '24'))

    def test_load_normalises_check_box_values(self):
        # A hand-written parameter file may store JSON true/false (or "1", "yes"...)
        # for a check box; the variable must hold the box's own 'on'/'off', or the
        # box shows unchecked while the run uses the setting.
        import json
        path = os.path.join(self._tmp.name, 'flags.json')
        for stored, shown in ((True, 'on'), (False, 'off'), ('1', 'on'), ('no', 'off')):
            with self.subTest(stored=stored):
                with open(path, 'w', encoding='utf-8') as handle:
                    json.dump({'tip_shortening': stored, 'dxf_reference': stored,
                               'dxf_sections': stored}, handle)
                self.app.load_params_from_file(path)
                self.assertEqual(self.errors, [])
                for key in ('tip_shortening', 'dxf_reference', 'dxf_sections'):
                    self.assertEqual(self.app.vars[key].get(), shown, key)
        # The loaded setting is the one the run uses.
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'teeth_number_z': '12', 'offset_factor_x': '0.6', 'teeth_number_z2': '24',
                       'offset_factor_x2': '0.36', 'tip_shortening': True}, handle)
        self.app.load_params_from_file(path)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars['tip_shortening_k'].get(), 'k = 0.1267 (x m)')
        # A value that is not on/off is a load error, and nothing is changed.
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'module_m': '3', 'tip_shortening': 'maybe'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(len(self.errors), 1)
        self.assertIn('tip_shortening', self.errors[0])
        self.assertNotEqual(self.app.vars['module_m'].get(), '3')

    def test_herringbone_section(self):
        import json
        section = next(s for s in self.app.advanced_sections if 'Herringbone' in s['title'])
        self.assertFalse(section['open'])
        self.assertEqual(self.app.vars['herringbone'].get(), 'off')
        # A file with herringbone gears opens the section and the run makes them.
        path = os.path.join(self._tmp.name, 'herringbone.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'helix_angle_beta': '30', 'face_width': '20', 'herringbone': True,
                       'herringbone_round': '2'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertTrue(section['open'])
        self.assertEqual(self.app.vars['herringbone'].get(), 'on')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn("Herringbone", self.app.warning_var.get())

    def test_advanced_inputs_fold_and_open_on_load(self):
        import json
        # gear 1, gear 2, ISO 6336 load capacity (the flank line, herringbone and bevel
        # contact localisation sections: their own tests; the skiving cutter: test_tool_shapes;
        # the ring and the load of a planetary set: test_planetary_set; the load of a cycloidal reducer:
        # test_cycloidal_reducer_without_play, its tolerances: test_cycloidal_reducer_with_tolerances)
        sections = [s for s in self.app.advanced_sections
                    if 'Flank line' not in s['title'] and 'Herringbone' not in s['title']
                    and 'Contact localisation' not in s['title'] and 'Skiving' not in s['title']
                    and s['title'] != 'Ring' and 'torque T1 of the sun' not in s['title']
                    and 'without play' not in s['title']
                    and 'elasticity' not in s['title']]
        self.assertEqual(len(sections), 3)
        for section in sections:
            self.assertFalse(section['open'])
            self.assertFalse(any(w.winfo_manager() for w in section['widgets']))
        self.assertIn('tip_relief_caa', sections[0]['keys'])
        self.assertIn('tip_relief_caa2', sections[1]['keys'])
        self.assertNotIn('helix_angle_beta', sections[0]['keys'])
        # The button unfolds and folds a section.
        sections[0]['button'].invoke()
        self.assertTrue(sections[0]['open'])
        self.assertTrue(all(w.winfo_manager() == 'grid' for w in sections[0]['widgets']))
        sections[0]['button'].invoke()
        self.assertFalse(sections[0]['open'])
        # A file without modifications keeps both folded; one that uses gear 1's
        # tip relief opens gear 1's section only.
        path = os.path.join(self._tmp.name, 'mods.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'module_m': '2'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual([s['open'] for s in sections], [False, False, False])
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'tip_relief_caa': '0.01', 'tip_relief_dca': '19.5'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertEqual([s['open'] for s in sections], [True, False, False])
        # Folded fields still take part in the run.
        sections[0]['button'].invoke()
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app._ui_values()['tip_relief_caa'], '0.01')

    def test_load_capacity_inputs(self):
        # ISO 6336 inputs (issue #44): their own folded section, opened by a loaded file
        # that uses them, and a Load capacity part in the report when given.
        import json
        section = next(s for s in self.app.advanced_sections if 'Load capacity' in s['title'])
        self.assertIn('contact_limit_shlim', section['keys'])
        self.assertIn('min_safety_sfmin', section['keys'])
        self.assertTrue(all(self.app.vars[k].get() == '' for k in section['keys']))
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertNotIn('Load capacity', self.app.warning_var.get())
        path = os.path.join(self._tmp.name, 'rating.json')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'torque_t1': '2', 'face_width': '10', 'application_factor_ka': '1.25',
                       'contact_limit_shlim': '1500', 'bending_limit_sflim': '430'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertTrue(section['open'])
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        report = self.app.warning_var.get()
        self.assertIn('Load capacity: ISO 6336 rating, reference values', report)
        self.assertIn('Gear 1 root: sigma_F', report)
        self.assertEqual(self.app._ui_values()['application_factor_ka'], '1.25')

    def test_flank_line_fields(self):
        # Flank line modifications of the 3D model (issue #43): one folded section per
        # gear, the values on both flanks, saved under flank_line_modifications.
        import json
        gui = self.fgpg_gui
        sections = {s['title']: s for s in self.app.advanced_sections if 'Flank line' in s['title']}
        self.assertEqual(sorted(sections), ['Flank line modifications, 3D',
                                            'Flank line modifications, 3D (gear 2)',
                                            'Flank line modifications, 3D (ring)'])
        self.assertTrue(all(not s['open'] for s in sections.values()))
        key = gui.flank_line_key
        self.assertNotIn(key('gear1', 'C_beta'), self.app._ui_values())
        self.assertNotIn('flank_line_modifications', self.app._ui_values())
        self.app.vars['helix_angle_beta'].set('15')
        self.app.vars['face_width'].set('20')
        self.app.vars[key('gear1', 'C_beta')].set('0.01')
        self.app.vars[key('gear1', 'crowning_shape')].set('arc')
        self.app.vars[key('gear1', 'C_beta_I')].set('0.005')
        self.app.vars[key('gear1', 'L_C_beta_I')].set('3')
        self.app.vars[key('gear2', 'S_beta')].set('0.004')
        params = self.app._params_from_ui()
        self.assertEqual(self.errors, [])
        for side in ('left', 'right'):
            mod = params.flank_line('driver', side)
            self.assertEqual((mod.crowning, mod.crowning_shape, mod.end_relief_I,
                              mod.end_relief_length_I), (0.01, 'arc', 0.005, 3.0))
            self.assertEqual(params.flank_line('driven', side).flank_line_twist, 0.004)
        saved = self.app._ui_values()['flank_line_modifications']
        self.assertEqual(saved, {'gear1': {'both': {'C_beta': '0.01', 'crowning_shape': 'arc',
                                                    'C_beta_I': '0.005', 'L_C_beta_I': '3'}},
                                 'gear2': {'both': {'S_beta': '0.004'}}})
        # Save and load again: the fields come back and their sections open.
        path = os.path.join(self._tmp.name, 'flank.json')
        self.app.save_params_to_file(path)
        self.app.vars[key('gear1', 'C_beta')].set('')
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars[key('gear1', 'C_beta')].get(), '0.01')
        self.assertEqual(self.app.vars[key('gear1', 'crowning_shape')].get(), 'arc')
        self.assertEqual(self.app.vars[key('gear2', 'S_beta')].get(), '0.004')
        self.assertEqual({t for t, s in sections.items() if s['open']},
                         {'Flank line modifications, 3D', 'Flank line modifications, 3D (gear 2)'})
        # A bad value is refused by the run.
        self.app.vars[key('gear1', 'crowning_shape')].set('round')
        self.app.run_calculation()
        self.assertTrue(self.errors)
        self.errors.clear()
        # Different flanks or a topography: the gear's fields are cleared and
        # disabled, and the file's values are kept as given.
        per_flank = {'gear1': {'left': {'C_beta': 0.01}, 'right': {'C_beta': 0.02}},
                     'gear2': {'both': {'C_H_beta': 0.003}}}
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'helix_angle_beta': '15', 'face_width': '20',
                       'flank_line_modifications': per_flank}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars[key('gear1', 'C_beta')].get(), '')
        self.assertEqual(str(self.app.entries[key('gear1', 'C_beta')].cget('state')), 'disabled')
        self.assertEqual(self.app.flank_line_notes['gear1'].get(), gui.FLANK_LINE_FILE_NOTE)
        self.assertEqual(self.app.vars[key('gear2', 'C_H_beta')].get(), '0.003')
        self.assertEqual(str(self.app.entries[key('gear2', 'C_H_beta')].cget('state')), 'normal')
        self.assertEqual(self.app.flank_line_notes['gear2'].get(), '')
        self.assertEqual(self.app._ui_values()['flank_line_modifications'],
                         {'gear1': per_flank['gear1'], 'gear2': {'both': {'C_H_beta': '0.003'}}})
        params = self.app._params_from_ui()
        self.assertEqual(params.flank_line('driver', 'right').crowning, 0.02)
        # A file without them clears and enables the fields again.
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump({'module_m': '2'}, handle)
        self.app.load_params_from_file(path)
        self.assertEqual(str(self.app.entries[key('gear1', 'C_beta')].cget('state')), 'normal')
        self.assertEqual(self.app.flank_line_notes['gear1'].get(), '')
        self.assertNotIn('flank_line_modifications', self.app._ui_values())

    def test_radial_assembly_warning_is_shown(self):
        self.app.vars['teeth_number_z'].set('30')
        self.app.vars['offset_factor_x'].set('0')
        self.app.vars['teeth_number_z2'].set('-45')     # small tooth difference
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn('Assembly: Trimming interference', self.app.warning_var.get())
        self.assertTrue(self.app.status_var.get().startswith('Run: OK'))  # mesh not affected

    def test_tip_shortening_checkbox(self):
        self.assertEqual(self.app.vars['tip_shortening'].get(), 'off')
        self.app.vars['teeth_number_z'].set('12')
        self.app.vars['offset_factor_x'].set('0.6')
        self.app.vars['teeth_number_z2'].set('24')
        self.app.vars['offset_factor_x2'].set('0.36')
        self.app.run_calculation()
        self.assertEqual(self.app.vars['contact_ratio'].get(), '1.3478')
        self.assertEqual(self.app.vars['tip_shortening_k'].get(), 'off')
        self.app.vars['tip_shortening'].set('on')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.app.vars['contact_ratio'].get(), '1.2021')
        self.assertEqual(self.app.vars['tip_shortening_k'].get(), 'k = 0.1267 (x m)')
        self.assertEqual(self.app._ui_values()['tip_shortening'], 'on')

    def test_gear2_fillet_method(self):
        self.app.vars['root_fillet_method_2'].set('shaper_trochoid')
        self.app._toggle_shaper_widgets()
        self.assertTrue(self.app.shaper_frame.grid_info())  # cutter inputs needed for gear 2
        params = self.app._params_from_ui()
        self.assertEqual(params.root_fillet_method, 'rack_trochoid')
        self.assertEqual(params.driven_fillet_method, 'shaper_trochoid')
        self.app.run_calculation()
        shown = self.app.warning_var.get()
        self.assertNotIn('\u26a0', shown)  # no warnings, only the root strength of each gear
        self.assertIn('Gear 1 root strength: Y_F*Y_S', shown)
        self.assertIn('Gear 2 root strength: Y_F*Y_S', shown)
        self.assertIn('shaper-cutter fillet', shown)
        self.assertTrue(any('_rack+shaper-n' in f for f in os.listdir(self._tmp.name)))

    def test_inspection_dimensions_are_shown_and_saved(self):
        self.app.vars['teeth_number_z'].set('20')
        self.app.vars['offset_factor_x'].set('0')
        self.app.vars['backlash_factor_b'].set('0')
        self.app.vars['pin_diameter_1'].set('1.7')   # KHK example: M = 22.2941
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn('dp=1.7000 : 22.2941 mm', self.app.vars['inspection_1'].get())
        self.assertIn('(ideal)', self.app.vars['inspection_2'].get())
        self.assertIn('span W (k=', self.app.vars['inspection_1'].get())
        record = [f for f in os.listdir(self._tmp.name) if f.endswith('.json')][0]
        import json
        with open(os.path.join(self._tmp.name, record), encoding='utf-8') as handle:
            data = json.load(handle)
        self.assertEqual(data['inputs']['pin_diameter_1'], '1.7')
        self.assertNotIn('inspection_1', data['inputs'])
        self.assertAlmostEqual(data['results']['gear1_inspection']['pin_M_mm'], 22.2941, places=4)

    def test_internal_gear_shows_between_pins(self):
        self.app.vars['teeth_number_z2'].set('-60')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        text = self.app.vars['inspection_2'].get()
        self.assertIn('not applicable to an internal gear', text)
        self.assertIn('between pins', text)

    def test_invalid_pin_diameter_shows_error(self):
        self.app.vars['pin_diameter_2'].set('-1')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('must be positive', self.errors[0])

    def test_run_disables_button_and_shows_calculating(self):
        seen = {}
        original = self.fgpg_gui.gear_core.generate_gear_pair

        def spy(params):
            seen['status'] = self.app.status_var.get()
            seen['disabled'] = self.app.run_button.instate(['disabled'])
            return original(params)

        with mock.patch.object(self.fgpg_gui.gear_core, 'generate_gear_pair', side_effect=spy):
            self.app.run_calculation()
        self.assertEqual(seen, {'status': 'Calculating...', 'disabled': True})
        self.assertTrue(self.app.status_var.get().startswith("Run: OK"))
        self.assertFalse(self.app.run_button.instate(['disabled']))

    def test_run_button_comes_back_after_a_failure(self):
        with mock.patch.object(self.fgpg_gui.gear_core, 'generate_gear_pair',
                               side_effect=ValueError("boom")):
            self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertTrue(self.app.status_var.get().startswith("Run: Failed. boom"))
        self.assertFalse(self.app.run_button.instate(['disabled']))

    def _bevel_inputs(self, **extra):
        values = {'bevel': 'on', 'teeth_number_z': '10', 'teeth_number_z2': '30', 'module_m': '2',
                  'face_width': '10', 'offset_factor_x': '0'}
        values.update(extra)
        for key, value in values.items():
            self.app.vars[key].set(value)

    def test_rack_and_pinion(self):
        import json

        self.assertEqual(self.app.vars['rack'].get(), 'off')
        for key, value in {'rack': 'on', 'helix_angle_beta': '15', 'helix_hand': 'left', 'face_width': '8',
                           'rack_teeth': '6', 'rack_height': '8', 'tooth_edge_radius_e2': '0.05',
                           'tip_relief_caa2': '0.01', 'tip_relief_dca2': '37', 'tool_shapes': 'on'}.items():
            self.app.vars[key].set(value)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(base.startswith('FGPG_rack_m1_z18x0.2_n6_beta15L_'), base)
        for ext in ('.txt', '.dxf', '_rack.dxf', '.png', '.json'):
            self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + ext)), ext)
        self.assertTrue(self.app.status_var.get().startswith("Run: OK (rack and pinion)"))
        report = self.app.warning_var.get()
        self.assertIn('right hand (the pinion left hand)', report)
        self.assertIn('Not used by a rack and its pinion: profile modifications of gear 2', report)
        self.assertIn('Tool (Gear 1): hob / rack', report)
        self.assertIn('_gear1_*.dxf', self.app.status_var.get())
        self.assertIn('axis to datum line', self.app.vars['center_distance'].get())
        with open(os.path.join(self._tmp.name, base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['inputs']['rack_teeth'], '6')
        self.assertEqual(record['rack']['rack_teeth'], 6)
        # Saved inputs come back on Load; switched off, the next run makes the gear pair again.
        for key in ('rack', 'rack_teeth'):
            self.app.vars[key].set('off' if key == 'rack' else '')
        self.app.load_params_from_file(os.path.join(self._tmp.name, base + '.json'))
        self.assertEqual(self.app.vars['rack'].get(), 'on')
        self.assertEqual(self.app.vars['rack_teeth'].get(), '6')

    def test_rack_root_fitted_to_the_pinion(self):
        allowance = self.app.input_widgets["mating_allowance"][1]
        self.assertFalse(allowance.grid_info())
        for key, value in {'rack': 'on', 'rack_teeth': '3', 'rack_fillet_method': 'mating_optimized',
                           'mating_allowance': '0.04'}.items():
            self.app.vars[key].set(value)
        self.app._toggle_shaper_widgets()
        self.assertTrue(allowance.grid_info())
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        report = self.app.warning_var.get()
        self.assertIn('Rack root       : mating-optimised', report)
        self.assertIn('with the axis 0.04 mm nearer', report)

    def test_rack_input_errors(self):
        for values, text in (({'rack_teeth': '5', 'rack_length': '30'}, 'not both'), ({'rack_teeth': '2.5'}, 'whole'),
                             ({'bevel': 'on'}, 'choose one'),
                             ({'rack_fillet_method': 'mating_optimized', 'backlash_factor_b': '0'}, 'jam')):
            with self.subTest(values=values):
                self.app.vars['rack'].set('on')
                before = {key: self.app.vars[key].get() for key in values}
                for key, value in values.items():
                    self.app.vars[key].set(value)
                self.errors.clear()
                self.app.run_calculation()
                self.assertEqual(len(self.errors), 1)
                self.assertIn(text, self.errors[0])
                for key, value in before.items():
                    self.app.vars[key].set(value)

    def test_planetary_set(self):
        import json

        for key, value in {'planetary': 'on', 'module_m': '2', 'teeth_number_z': '24', 'teeth_number_z2': '18',
                           'offset_factor_x': '0', 'ring_addendum': '0.8', 'bore_diameter2': '8',
                           'flank_line_ring_C_beta': '0.005', 'face_width': '10', 'tool_shapes': 'on',
                           'torque_t1': '50', 'planetary_floating': 'sun'}.items():
            self.app.vars[key].set(value)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(base.startswith('FGPG_planetary_m2_z24_z18_z60_n3_'), base)
        for ext in ('.txt', '.dxf', '_sun.dxf', '_planet.dxf', '_ring.dxf', '.png', '.json'):
            self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + ext)), ext)
        self.assertTrue(self.app.status_var.get().startswith("Run: OK (planetary set)"), self.app.status_var.get())
        report = self.app.warning_var.get()
        self.assertIn('3.5 sun to carrier', report)
        self.assertIn('load sharing K_gamma = 1.000', report)
        self.assertIn('shaper cutter (z_0 = 30)', report)  # half of 60; 50 is the one in frame 1.2
        self.assertIn('Not made for a planetary set: tool shapes', report)
        self.assertIn('sun / ring', self.app.vars['contact_ratio'].get())
        with open(os.path.join(self._tmp.name, base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['inputs']['flank_line_modifications'], {'ring': {'both': {'C_beta': '0.005'}}})
        # Saved inputs come back on Load, the ring's too.
        for key in ('planetary', 'ring_addendum', 'flank_line_ring_C_beta'):
            self.app.vars[key].set('off' if key == 'planetary' else '')
        self.app.load_params_from_file(os.path.join(self._tmp.name, base + '.json'))
        for key, value in (('planetary', 'on'), ('ring_addendum', '0.8'), ('flank_line_ring_C_beta', '0.005')):
            self.assertEqual(self.app.vars[key].get(), value)
        self.assertTrue(next(s for s in self.app.advanced_sections if s['title'] == 'Ring')['open'])

    def test_cycloidal_reducer(self):
        for key, value in {'cycloid': 'on', 'cycloid_pins': '12', 'cycloid_pin_circle': '90',
                           'cycloid_pin_diameter': '10', 'cycloid_eccentricity': '2', 'cycloid_flank_clearance': '0.02',
                           'cycloid_discs': '2', 'teeth_number_z': 'not read'}.items():
            self.app.vars[key].set(value)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(base.startswith('FGPG_cycloid_N12_D90_d10_e2_'), base)
        for ext in ('.txt', '.dxf', '_disc1.dxf', '_housing.dxf', '.png', '.json'):
            self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + ext)), ext)
        self.assertTrue(self.app.status_var.get().startswith("Run: OK (cycloidal reducer)"))
        self.assertIn('-11 eccentric to disc', self.app.warning_var.get())
        self.app.vars['cycloid_pins'].set('')
        self.app.load_params_from_file(os.path.join(self._tmp.name, base + '.json'))
        self.assertEqual(self.app.vars['cycloid_pins'].get(), '12')

    def test_cycloidal_reducer_without_play(self):
        import json
        title = 'Load: contact pressure, sharing, profile without play'
        section = next(s for s in self.app.advanced_sections if s['title'] == title)
        self.assertFalse(section['open'])
        for key, value in {'cycloid': 'on', 'cycloid_pins': '12', 'cycloid_pin_circle': '90',
                           'cycloid_pin_diameter': '10', 'cycloid_eccentricity': '2', 'cycloid_torque': '60',
                           'cycloid_disc_width': '10', 'cycloid_profile': 'low_pressure'}.items():
            self.app.vars[key].set(value)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = os.path.join(self._tmp.name, self.app.last_output_base)
        for ext in ('_disc1.dxf', '_load.png', '_load.csv'):
            self.assertTrue(os.path.exists(base + ext), ext)
        with open(base + '.json', encoding='utf-8') as handle:
            self.assertEqual(json.load(handle)['cycloidal']['load']['this_disc']['play_arcmin'], 0)
        self.app.vars['cycloid_profile'].set('given')
        self.app.load_params_from_file(base + '.json')
        self.assertEqual(self.app.vars['cycloid_profile'].get(), 'low_pressure')
        self.assertTrue(section['open'])

    def test_cycloidal_reducer_with_tolerances(self):
        import json
        section = next(s for s in self.app.advanced_sections
                       if s['title'] == 'Tolerances, and the elasticity of the whole reducer')
        self.assertFalse(section['open'])
        for key, value in {'cycloid': 'on', 'cycloid_pins': '12', 'cycloid_pin_circle': '90', 'cycloid_pin_diameter': '10',
                           'cycloid_eccentricity': '2', 'cycloid_torque': '60', 'cycloid_disc_width': '10', 'cycloid_bore': '25',
                           'cycloid_profile': 'balanced', 'cycloid_preload': '0.003', 'cycloid_elasticity': 'whole',
                           'cycloid_tolerance_band': 'on'}.items():
            self.app.vars[key].set(value)
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = os.path.join(self._tmp.name, self.app.last_output_base)
        for ext in ('_tolerance.png', '_tolerance.csv', '_disc1_limits.dxf'):
            self.assertTrue(os.path.exists(base + ext), ext)
        with open(base + '.json', encoding='utf-8') as handle:
            self.assertGreater(json.load(handle)['cycloidal']['tolerance']['disc_edge_plus_minus_um'], 1)
        for key, value in (('cycloid_elasticity', 'contact'), ('cycloid_tolerance_band', 'off')):
            self.app.vars[key].set(value)
        self.app.load_params_from_file(base + '.json')
        self.assertEqual(self.app.vars['cycloid_elasticity'].get(), 'whole')
        self.assertEqual(self.app.vars['cycloid_tolerance_band'].get(), 'on')
        self.assertTrue(section['open'])

    def test_set_and_reducer_input_errors(self):
        for values, text in (({'cycloid': 'on'}, 'needs: number of ring pins'),
                             ({'cycloid': 'on', 'planetary': 'on'}, 'choose one'),
                             ({'planetary': 'on', 'planets': '2.5'}, 'whole'),
                             ({'planetary': 'on', 'planets': '7'}, 'whole number')):
            with self.subTest(values=values):
                before = {key: self.app.vars[key].get() for key in values}
                for key, value in values.items():
                    self.app.vars[key].set(value)
                self.errors.clear()
                self.app.run_calculation()
                self.assertEqual(len(self.errors), 1)
                self.assertIn(text, self.errors[0])
                for key, value in before.items():
                    self.app.vars[key].set(value)

    def test_bevel_pair_straight(self):
        import json

        import ezdxf
        self.assertEqual(self.app.vars['bevel'].get(), 'off')
        self._bevel_inputs(bore_diameter='6', dxf_reference='on')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        self.assertTrue(base.startswith('FGPG_bevel_m2_z10_z30_'), base)
        for ext in ('.txt', '.dxf', '.png', '.json'):
            self.assertTrue(os.path.exists(os.path.join(self._tmp.name, base + ext)), ext)
        self.assertTrue(self.app.status_var.get().startswith("Run: OK (straight bevel pair)"))
        report = self.app.warning_var.get()
        self.assertIn('Gear 1: z = 10', report)
        self.assertIn('\u26a0 Note: gear 1 is undercut', report)
        self.assertIn('back cone at R =', report)
        doc = ezdxf.readfile(os.path.join(self._tmp.name, base + '.dxf'))
        layers = {layer.dxf.name for layer in doc.layers}
        self.assertTrue({'BEVEL_1', 'BEVEL_2', 'BEVEL_ROOT_1', 'TEXT', 'REFERENCE'} <= layers, layers)
        with open(os.path.join(self._tmp.name, base + '.json'), encoding='utf-8') as handle:
            record = json.load(handle)
        self.assertEqual(record['inputs']['bevel'], 'on')
        self.assertEqual(record['files']['dxf'], base + '.dxf')
        # Saved inputs come back on Load.
        self.app.vars['bevel'].set('off')
        self.app.load_params_from_file(os.path.join(self._tmp.name, base + '.json'))
        self.assertEqual(self.app.vars['bevel'].get(), 'on')
        self.assertEqual(self.app.vars['bore_diameter'].get(), '6')

    def test_bevel_backlash_and_step_tolerance(self):
        import json

        from fine_gear_profile_generator.io import bevel_exporter
        from fine_gear_profile_generator.main import main
        self.assertEqual(self.app.vars['bevel_backlash'].get(), '')
        # The backlash factor of frame 1 (0.05) is for cylindrical gears.
        self._bevel_inputs()
        self.app.run_calculation()
        self.assertIn('Backlash: none', self.app.warning_var.get())
        # With a factor the report is the command line's.
        self._bevel_inputs(bevel_backlash='0.05')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        base = self.app.last_output_base
        with self.assertRaises(SystemExit) as stop, mock.patch('sys.stdout'):
            main(['--headless', '--bevel', '--z1', '10', '--z2', '30', '--module', '2', '--face-width', '10',
                  '--x1', '0', '--backlash', '0.05', '--output-dir', self._tmp.name, '--name', 'cli'])
        self.assertEqual(stop.exception.code, 0)
        texts = []
        for name in (base, 'cli'):
            with open(os.path.join(self._tmp.name, name + '.txt'), encoding='utf-8') as handle:
                texts.append(handle.read().replace(name, '<name>'))
        self.assertEqual(texts[0], texts[1])
        self.assertIn('normal to the flanks 0.2000 mm', texts[0])
        # The value comes back on Load; a file from before the field leaves it blank.
        path = os.path.join(self._tmp.name, base + '.json')
        self.app.vars['bevel_backlash'].set('0.1')
        self.app.load_params_from_file(path)
        self.assertEqual(self.app.vars['bevel_backlash'].get(), '0.05')
        with open(path, encoding='utf-8') as handle:
            older = json.load(handle)
        del older['inputs']['bevel_backlash'], older['inputs']['step_tolerance']
        self.app.vars['step_tolerance'].set('0.001')
        with open(path, 'w', encoding='utf-8') as handle:
            json.dump(older, handle)
        self.app.load_params_from_file(path)
        self.assertEqual((self.app.vars['bevel_backlash'].get(), self.app.vars['step_tolerance'].get()), ('', ''))
        self._bevel_inputs(bevel_backlash='-0.05')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('backlash factor b must not be negative', self.errors[0])
        # The STEP tolerance goes to the bevel solids too.
        self._bevel_inputs(bevel_backlash='', step_output='on', step_tolerance='0.001')
        with mock.patch.object(self.fgpg_gui.step_exporter, 'available', return_value=True), \
                mock.patch.object(bevel_exporter, 'write_bevel_pair', side_effect=ValueError('stop')) as write:
            self.app.run_calculation()
        self.assertEqual(write.call_args.kwargs['step_tolerance'], 0.001)

    def test_bevel_pair_spiral_with_localisation(self):
        self._bevel_inputs(teeth_number_z='12', teeth_number_z2='20', face_width='6',
                           bevel_spiral_angle='35', bevel_lengthwise_crowning1='0.01')
        self.app.vars['bevel_spiral_hand'].set('left')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertTrue(self.app.status_var.get().startswith("Run: OK (spiral bevel pair)"))
        report = self.app.warning_var.get()
        self.assertIn('beta_m = 35 deg, gear 1 left hand', report)
        self.assertIn('Lengthwise crowning (nominal, at toe and heel): gear 1 10.0 um', report)
        self.assertIn('Contact pattern (rigid, nominal positions', report)
        self.assertIn('Gear 2, toe: tooth outline on the back cone', report)
        self.assertTrue(self.app.last_output_base.startswith('FGPG_spiral_bevel_m2_z12_z20_beta35_'))

    def test_bevel_tapered_depth(self):
        self.assertEqual(self.app.vars['bevel_depth'].get(), 'uniform')
        self._bevel_inputs(teeth_number_z='12', teeth_number_z2='20', face_width='6', bevel_spiral_angle='35')
        self.app.vars['bevel_depth'].set('tapered')
        self.app.vars['bevel_blade_angle_relief2'].set('0.005')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn('face-milled, tapered depth', self.app.warning_var.get())
        self.assertIn('Tapered depth (face and root cones through the apex', self.app.warning_var.get())
        self.assertIn('Gear 2 blade angles changed by:', self.app.warning_var.get())
        self.assertIn('Contact pattern (rigid, nominal positions', self.app.warning_var.get())

    def test_bevel_tip_cone(self):
        self.assertEqual(self.app.vars['bevel_tip_cone'].get(), 'apex')
        self._bevel_inputs()
        self.app.vars['bevel_tip_cone'].set('parallel')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn("Tip cone parallel to the mate's root cone (Gleason)", self.app.warning_var.get())
        # With a spiral angle it needs tapered depth.
        self._bevel_inputs(teeth_number_z='12', teeth_number_z2='20', face_width='6', bevel_spiral_angle='35')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('tapered depth', self.errors[0])

    def test_bevel_mesh_warnings(self):
        self._bevel_inputs(offset_factor_x='0.15', bevel_x2='0.15')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])  # the files are written all the same
        self.assertIn("\u26a0 Warning (mesh): Tip interference", self.app.warning_var.get())
        self.assertIn("\u26a0 Warning (mesh): Flank interference", self.app.warning_var.get())
        self.assertIn("Interference, see the warnings", self.app.status_var.get())
        self._bevel_inputs(bevel_x2='')
        self.app.run_calculation()
        self.assertNotIn("Warning", self.app.warning_var.get())
        self.assertIn("Run: OK", self.app.status_var.get())

    def test_bevel_face_hobbing(self):
        self.assertEqual(self.app.vars['bevel_cutting'].get(), 'face_milling')
        self._bevel_inputs(teeth_number_z='12', teeth_number_z2='20', face_width='6', bevel_spiral_angle='35',
                           bevel_blade_groups='3')
        self.app.vars['bevel_cutting'].set('face_hobbing')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn('face-hobbed, uniform depth', self.app.warning_var.get())
        self.assertIn('z_0 = 3 blade groups', self.app.warning_var.get())

    def test_bevel_without_spiral_angle_names_the_unused_choices(self):
        self._bevel_inputs()
        self.app.vars['bevel_spiral_hand'].set('left')
        self.app.run_calculation()
        self.assertEqual(self.errors, [])
        self.assertIn('this is a straight bevel pair; not used: spiral hand', self.app.warning_var.get())

    def test_bevel_runs_in_the_same_second(self):
        from fine_gear_profile_generator.utils import output_naming
        self._bevel_inputs()
        stem = 'FGPG_bevel_m2_z10_z30_20261223-120000'
        with open(os.path.join(self._tmp.name, stem + '_gear1.step'), 'w') as handle:
            handle.write('earlier solid')
        with mock.patch.object(output_naming, 'timed_stem', return_value=stem):
            names = []
            for _ in range(2):
                self.app.run_calculation()
                names.append(self.app.last_output_base)
        self.assertEqual(names, [stem + '_2', stem + '_3'])

    def test_bevel_input_errors(self):
        self._bevel_inputs(face_width='0')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 1)
        self.assertIn('face width', self.errors[0])
        self._bevel_inputs(bevel_profile_crowning2='0.005')
        self.app.run_calculation()
        self.assertEqual(len(self.errors), 2)
        self.assertIn('spiral angle', self.errors[1])
        # A cutter radius or blade groups without a spiral angle: no straight bevel by mistake.
        for number, key in enumerate(('bevel_cutter_radius', 'bevel_blade_groups'), 3):
            self._bevel_inputs(bevel_profile_crowning2='', bevel_cutter_radius='', bevel_blade_groups='')
            self.app.vars[key].set('22')
            self.app.run_calculation()
            self.assertEqual(len(self.errors), number)
            self.assertIn('spiral angle', self.errors[-1])
        self.assertFalse(self.app.run_button.instate(['disabled']))

    def test_input_panel_scrolls(self):
        app = self.app
        app.deiconify()
        app.left_canvas.configure(height=200)
        app.update()
        region = [float(v) for v in str(app.left_canvas.cget('scrollregion')).split()]
        self.assertGreaterEqual(region[3], app.left_frame.winfo_reqheight() - 1)
        self.assertEqual(app.left_canvas.yview()[0], 0.0)
        # X11 wheel down, then Windows / macOS style wheel up.
        app._on_mousewheel(type('Event', (), {'num': 5, 'delta': 0})())
        self.assertGreater(app.left_canvas.yview()[0], 0.0)
        app._on_mousewheel(type('Event', (), {'num': None, 'delta': 120})())
        self.assertEqual(app.left_canvas.yview()[0], 0.0)
        # A panel that fits does not scroll.  (The window cannot always grow
        # to the panel's full height, e.g. on a short CI screen, so the fit is
        # simulated with a canvas taller than the panel's reported height.)
        with mock.patch.object(app.left_frame, 'winfo_reqheight',
                               return_value=app.left_canvas.winfo_height() - 1):
            app._on_mousewheel(type('Event', (), {'num': 5, 'delta': 0})())
        self.assertEqual(app.left_canvas.yview()[0], 0.0)


if __name__ == '__main__':
    unittest.main()
