"""Tkinter based user interface for the Fine Gear Profile Generator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from .. import cad
from ..core import gear_core, inspection, model3d, segmentation
from ..core.models import (DEFAULT_MATING_ALLOWANCE, FILLET_METHODS, HELIX_HANDS, RATING_FIELDS,
                           TOOL_ENTRIES, TOOL_MACHINES,
                           GearPairParameters, GearSpec, SegmentationSettings, labelled_notes,
                           optional_float, parse_flag, parse_flank_lines)
from ..io import dxf_exporter, image_exporter, step_exporter, tool_exporter, toolpath_exporter
from ..utils import config_manager, output_naming

SPEC_FIELDS = [
    ("module_m", "Module, m", "[mm], (>0)"),
    ("teeth_number_z", "Teeth Number, z1", "[ea], (+/-)"),
    ("pressure_angle_alpha", "Pressure Angle, alpha", "[deg]"),
    ("offset_factor_x", "Offset Factor, x1", "(-1~+1)"),
    ("backlash_factor_b", "Backlash Factor, b", "(0~1)"),
    ("addendum_factor_a", "Addendum Factor, a", "(e.g. 1.0)"),
    ("dedendum_factor_d", "Dedendum Factor, d", "(e.g. 1.25)"),
    ("hob_edge_radius_c", "Hob Edge Radius, c", ""),
    ("tooth_edge_radius_e", "Tooth Edge Radius, e", ""),
    ("helix_angle_beta", "Helix Angle, beta", "[deg] (0 = spur)"),
    ("face_width", "Face Width", "[mm] (0 = not given)"),
    ("bore_diameter", "Bore Diameter", "[mm] (0 = none, 3D)"),
    ("speed_n1", "Speed, n1", "[rpm] (0 = not given)"),
    ("torque_t1", "Torque, T1", "[N m] (0 = not given)"),
    ("thickness_upper_esns", "Thickness Dev., E_sns", "[mm] (blank = none)"),
    ("thickness_lower_esni", "Thickness Dev., E_sni", "[mm] (blank = none)"),
    ("hob_protuberance_pr", "Hob Protuberance, pr", "[mm] (0 = none)"),
    ("hob_protuberance_angle", "Protuberance Angle", "[deg] (< alpha)"),
    ("hob_allowance_q", "Grinding Allowance, q", "[mm] (<= pr)"),
    ("tip_chamfer_hk", "Tip Chamfer, h_K", "[mm] (0 = none)"),
    ("tip_chamfer_angle", "Chamfer Angle, alpha_KP0", "[deg] (> alpha)"),
    ("tip_relief_caa", "Tip Relief, C_alpha_a", "[mm] (0 = none)"),
    ("tip_relief_dca", "Tip Relief Start, d_C_alpha_a", "[mm] diameter"),
    ("root_relief_caf", "Root Relief, C_alpha_f", "[mm] (0 = none)"),
    ("root_relief_dcf", "Root Relief Start, d_C_alpha_f", "[mm] diameter"),
    ("profile_slope_cha", "Profile Slope, C_H_alpha", "[mm] (+ = tip, 0 = none)"),
    ("profile_crowning_ca", "Profile Crowning, C_alpha", "[mm] (0 = none)"),
    ("profile_crowning_dca", "Crowning Centre, d", "[mm] (0 = middle)"),
    ("elastic_modulus_e", "Modulus of Elasticity, E", "[MPa] (steel 206000)"),
    ("poisson_ratio_nu", "Poisson's Ratio, nu", "(steel 0.3)"),
]

HELIX_HAND_LABEL = "Helix Hand (gear 1) ="

# The tolerance, hob and profile modification fields sit in a collapsible
# part of each gear frame (folded at start, opened when a loaded file uses them).
FIRST_ADVANCED_KEY = "thickness_upper_esns"
FIRST_ADVANCED_KEY_2 = "thickness_upper_esns2"
# Angles and diameters only say where or how a modification is made; a
# loaded value that differs from the default still opens the section.
_ADVANCED_PLACE_KEYS = ("hob_protuberance_angle", "tip_chamfer_angle", "tip_relief_dca",
                        "root_relief_dcf", "profile_crowning_dca",
                        # material (steel by default): only a changed value opens the section
                        "elastic_modulus_e", "poisson_ratio_nu")

# On/off settings shown as check boxes ('on' / 'off' in the variables).
CHECKBOX_KEYS = ("tip_shortening", "dxf_reference", "dxf_sections", "step_output", "tool_shapes", "herringbone", "bevel",
                 "rack")

# Power skiving cutter of the tool shapes (core.skiving); blank = the default.
SKIVING_FIELDS = [
    ("skiving_teeth", "Skiving Cutter Teeth, z_0", "[ea] (blank = 20)"),
    ("skiving_shaft_angle", "Shaft Angle, Sigma", "[deg] (blank = 20)"),
    ("skiving_rake_angle", "Top Rake Angle", "[deg] (blank = 0)"),
    ("skiving_relief_angle", "Top Relief Angle", "[deg] (blank = 5)"),
    ("skiving_profile_shift", "Cutter Shift, x_0", "(blank = 0)"),
    ("skiving_width", "Cutter Tooth Length", "[mm] (blank = 3 m_n)"),
]

# Herringbone gears (core.model3d): a folded section of the gear 1 frame, for the pair.
HERRINGBONE_FIELDS = [
    ("herringbone_gap", "Herringbone Gap", "[mm] (0 = halves meet)"),
    ("herringbone_round", "Middle Rounding, L", "[mm] either side (gap 0; 0 = sharp)"),
    ("herringbone_groove_depth", "Gap Depth", "[mm] below root (blank = 0.25 m)"),
    ("herringbone_relief", "Middle Relief, C", "[mm] both flanks (gap 0; 0 = none)"),
    ("herringbone_relief_length", "Middle Relief Length", "[mm] either side (blank = L)"),
]

# Bevel gear pair (issue #45): with "bevel" on, Run makes a bevel pair from these and from
# m (outer transverse module m_et), z1, z2, alpha, x1, a, d, the face width and the bores above.
# The backlash has its own field: by default a bevel pair has none, the cylindrical pair has.
BEVEL_FIELDS = [
    ("bevel_shaft_angle", "Shaft Angle, Sigma", "[deg] (blank = 90)"),
    ("bevel_x2", "Offset Factor, x2 (bevel)", "(blank = -x1)"),
    ("bevel_backlash", "Backlash Factor, b (bevel)", "x m (blank or 0 = none)"),
    ("bevel_edge_radius", "Edge Radius, rho_a0*", "x m (blank = 0.2)"),
    ("bevel_spiral_angle", "Spiral Angle, beta_m", "[deg] (blank = straight bevel)"),
    ("bevel_cutter_radius", "Cutter Radius, r_c", "[mm] (blank = R_m)"),
    ("bevel_blade_groups", "Blade Groups, z0", "(face hobbing; blank = 5)"),
]
BEVEL_HANDS = ("right", "left")
BEVEL_DEPTHS = ("uniform", "tapered")
BEVEL_TIP_CONES = ("apex", "parallel")
BEVEL_CUTTINGS = ("face_milling", "face_hobbing")
# Contact localisation of a spiral bevel pair (0 or blank = none: the exact conjugate teeth).
BEVEL_LOCALISATION_FIELDS = [
    ("bevel_lengthwise_crowning1", "Lengthwise Crowning, gear 1", "[mm] at toe and heel (0 = none)"),
    ("bevel_lengthwise_crowning2", "Lengthwise Crowning, gear 2", "[mm] at toe and heel (0 = none)"),
    ("bevel_profile_crowning1", "Profile Crowning, gear 1", "[mm] at the tip (0 = none)"),
    ("bevel_profile_crowning2", "Profile Crowning, gear 2", "[mm] at the tip (0 = none)"),
    ("bevel_bias1", "Bias (flank twist), gear 1", "[mm] (0 = none)"),
    ("bevel_bias2", "Bias (flank twist), gear 2", "[mm] (0 = none)"),
    ("bevel_blade_angle_relief1", "Blade Angle Change, gear 1", "[mm] at the tip (- root; 0 = none)"),
    ("bevel_blade_angle_relief2", "Blade Angle Change, gear 2", "[mm] at the tip (- root; 0 = none)"),
]

# Rack in place of gear 2 (core.rack): with "rack" on, Run makes gear 1 and a rack in mesh.
RACK_FIELDS = [
    ("rack_teeth", "Rack Teeth", "[ea] (blank = z1)"),
    ("rack_length", "Rack Length, L", "[mm] (instead of teeth)"),
    ("rack_height", "Rack Height", "[mm] back to tip (blank = body 3 m_n)"),
    ("rack_tip_relief", "Rack Tip Relief", "[mm] (blank = none)"),
    ("rack_tip_relief_start", "Tip Relief Start", "[mm] height over datum line"),
    ("rack_root_relief", "Rack Root Relief", "[mm] (blank = none)"),
    ("rack_root_relief_start", "Root Relief Start", "[mm] (negative = below it)"),
    ("rack_profile_slope", "Rack Profile Slope", "[mm] (+ = tip, blank = none)"),
    ("rack_profile_crowning", "Rack Profile Crowning", "[mm] (blank = none)"),
    ("rack_crowning_centre", "Crowning Centre", "[mm] height (blank = middle)"),
]


MATING_FIELDS = [
    ("teeth_number_z2", "Teeth Number, z2", "[ea]"),
    ("offset_factor_x2", "Offset Factor, x2", ""),
    ("center_distance_aw", "Centre Distance, a_w", "[mm] (blank = from x2)"),
    ("face_width2", "Face Width 2", "[mm] (blank = gear 1)"),
    ("axial_offset", "Axial Offset, gear 2", "[mm] face I (3D)"),
    ("bore_diameter2", "Bore Diameter 2", "[mm] (0 = none, 3D)"),
    ("rim_diameter", "Ring Rim Diameter", "[mm] (blank = default, 3D)"),
    ("addendum_factor_a2", "Addendum Factor, a2", "(blank = gear 1)"),
    ("dedendum_factor_d2", "Dedendum Factor, d2", "(blank = gear 1)"),
    ("hob_edge_radius_c2", "Hob Edge Radius, c2", "(blank = gear 1)"),
    ("tooth_edge_radius_e2", "Tooth Edge Radius, e2", "(blank = gear 1)"),
    ("thickness_upper_esns2", "Thickness Dev., E_sns2", "[mm] (blank = none)"),
    ("thickness_lower_esni2", "Thickness Dev., E_sni2", "[mm] (blank = none)"),
    ("hob_protuberance_pr2", "Hob Protuberance, pr2", "(blank = gear 1)"),
    ("hob_protuberance_angle2", "Protuberance Angle 2", "(blank = gear 1)"),
    ("hob_allowance_q2", "Grinding Allowance, q2", "(blank = gear 1)"),
    ("tip_chamfer_hk2", "Tip Chamfer, h_K2", "(blank = gear 1)"),
    ("tip_chamfer_angle2", "Chamfer Angle 2", "(blank = gear 1)"),
    ("tip_relief_caa2", "Tip Relief, C_alpha_a2", "[mm] (0 = none)"),
    ("tip_relief_dca2", "Tip Relief Start, d_Ca2", "[mm] diameter"),
    ("root_relief_caf2", "Root Relief, C_alpha_f2", "[mm] (0 = none)"),
    ("root_relief_dcf2", "Root Relief Start, d_Cf2", "[mm] diameter"),
    ("profile_slope_cha2", "Profile Slope, C_H_alpha2", "[mm] (+ = tip, 0 = none)"),
    ("profile_crowning_ca2", "Profile Crowning, C_alpha2", "[mm] (0 = none)"),
    ("profile_crowning_dca2", "Crowning Centre 2, d", "[mm] (0 = middle)"),
    ("elastic_modulus_e2", "Modulus of Elasticity, E2", "[MPa] (blank = gear 1)"),
    ("poisson_ratio_nu2", "Poisson's Ratio, nu2", "(blank = gear 1)"),
]

# Flank line modifications of the 3D model (ISO 21771-1, 8.4, 8.5.2, 8.5.3;
# issue #43), one folded section per gear.  The values apply to both flanks
# ("both" in the parameter file, as ISO keys); per-flank values and a
# topographical modification (8.5.1) stay in the parameter file.
FLANK_LINE_FIELDS = [
    ("C_H_beta", "Helix Slope, C_H_beta", "[mm] (at face II, 0 = none)"),
    ("C_beta", "Lead Crowning, C_beta", "[mm] (0 = none)"),
    ("b_C_beta", "Crowning Centre, b_C_beta", "[mm] from face I (blank = middle)"),
    ("crowning_shape", "Crowning Shape", "parabolic / arc"),
    ("C_beta_I", "End Relief I, C_beta_I", "[mm] (0 = none)"),
    ("L_C_beta_I", "End Relief Length, L_I", "[mm] from face I"),
    ("C_beta_II", "End Relief II, C_beta_II", "[mm] (0 = none)"),
    ("L_C_beta_II", "End Relief Length, L_II", "[mm] from face II"),
    ("end_relief_shape", "End Relief Shape", "linear / parabolic"),
    ("C_Ta", "Triangular Relief, C_Ta", "[mm] towards the tip (0 = none)"),
    ("xi_Ta", "Triangular Start, xi_Ta", "[deg] roll angle at face I"),
    ("C_Tf", "Triangular Relief, C_Tf", "[mm] towards the root (0 = none)"),
    ("xi_Tf", "Triangular Start, xi_Tf", "[deg] roll angle at face I"),
    ("S_alpha", "Profile Twist, S_alpha", "[mm] (0 = none)"),
    ("S_beta", "Flank Line Twist, S_beta", "[mm] (0 = none)"),
]
FLANK_LINE_GEARS = ("gear1", "gear2")


def flank_line_key(gear: str, iso_key: str) -> str:
    """Input variable of one flank line field of ``gear`` (``'gear1'``/``'gear2'``)."""
    return f"flank_line_{gear}_{iso_key}"


FLANK_LINE_VAR_KEYS = tuple(flank_line_key(g, k) for g in FLANK_LINE_GEARS for k, _, _ in FLANK_LINE_FIELDS)
FLANK_LINE_FILE_NOTE = ("Per-flank values or a topography from the parameter file are kept; "
                        "edit them there.")


def flank_line_fields_of_file(sides: object) -> Optional[Dict[str, object]]:
    """The values of one gear's flank line modifications that the GUI fields can show.

    ``None`` when the file gives what the fields cannot: different left and
    right flanks, or a topographical modification.
    """
    if not sides:
        return {}
    if not isinstance(sides, dict) or set(sides) - {"both", "left", "right"}:
        return None
    flanks = parse_flank_lines({"gear1": sides}).get("gear1", {})
    values = [flanks.get(side) for side in ("left", "right")]
    dicts = [v.to_dict() if v is not None else {} for v in values]
    if dicts[0] != dicts[1] or "topography" in dicts[0]:
        return None
    return dicts[0]


# ISO 6336 load capacity inputs (issue #44), in their own folded section.
RATING_GUI_FIELDS = [(f.config_key, f.label, f.unit) for f in RATING_FIELDS]

SHAPER_FIELDS = [
    ("n0", "Shaper Teeth, n0", "[ea], (>=5)"),
    ("tip_radius_factor", "Tip Radius, rho0/m", "(blank = c)"),
    ("protuberance_factor", "Protuberance, delta0/m", "(0 = none)"),
    ("profile_shift_x0", "Cutter Offset, x0", ""),
    ("protuberance_angle", "Protuberance Angle, alpha_pr0", "[deg] (blank = offset flank)"),
]

SAME_AS_GEAR1 = "same as gear 1"

GRAPHIC_FIELDS = [
    ("x_0", "Center, x_0", "[mm]"),
    ("y_0", "Center, y_0", "[mm]"),
    ("shape_tolerance", "Shape Tolerance", "[mm] (blank = Seg counts)"),
    ("seg_involute", "Seg, involute", "[ea] (tolerance blank)"),
    ("seg_root_r", "Seg, root_r", "[ea] (tolerance blank)"),
]

INSPECTION_FIELDS = [
    ("pin_diameter_1", "Pin/Ball Dia., gear 1", "[mm] (blank = ideal)"),
    ("pin_diameter_2", "Pin/Ball Dia., gear 2", "[mm] (blank = ideal)"),
]
INSPECTION_RESULTS = ('inspection_1', 'inspection_2')

PREVIEW_SIZE = 600  # pixels
REPORT_LINES = 10   # visible lines of the run report (it scrolls)
WARNING_COLOUR = "#b45309"


def _float_or(text: str, default: float) -> float:
    """A number from an entry; blank gives ``default`` (0 stays 0)."""
    value = optional_float(text)
    return default if value is None else value


def _split_fields(fields, first_advanced_key):
    """Split a field list into the always shown part and the collapsible part."""
    keys = [key for key, _, _ in fields]
    index = keys.index(first_advanced_key)
    return fields[:index], fields[index:]


def _ui_values_from_file(data: Dict[str, object], known) -> Dict[str, object]:
    """Values of a loaded parameter file for the input variables in ``known``.

    A check box takes ``'on'``/``'off'`` whatever the file stores (``true``,
    ``"1"``, ``"yes"`` ...); a ``None`` ("not set") is a blank field, or gear 1's
    method for gear 2's fillet method.  Raises ``ValueError`` for an on/off
    setting that is neither.
    """
    values = {}
    for key, value in data.items():
        if key not in known:
            continue
        if key in CHECKBOX_KEYS:
            try:
                value = 'on' if parse_flag(value) else 'off'
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from None
        elif value is None:
            value = SAME_AS_GEAR1 if key == 'root_fillet_method_2' else ""
        values[key] = value
    if config_manager.drawn_with_counts(data) and 'shape_tolerance' in known:
        values['shape_tolerance'] = ""  # a file from before the shape tolerance
    return values


def _overlap_text(analysis) -> str:
    """Overlap ratio line of the analysis panel."""
    if not analysis.helix_angle_deg:
        return "-- (spur gears)"
    if analysis.overlap_ratio is None:
        return "-- (give the face width)"
    return (f"{analysis.overlap_ratio:.4f} (total {analysis.total_contact_ratio:.4f})")


class GearApp(tk.Tk):
    """Main Tkinter window hosting all application widgets."""

    def __init__(self) -> None:
        super().__init__()
        self.config_data = config_manager.load_app_config()
        self.defaults = config_manager.get_defaults(self.config_data)
        # Flank line modifications that the fields cannot show, per gear (kept as
        # given in config.json or a loaded parameter file); see FLANK_LINE_FIELDS.
        self.flank_line_file: Dict[str, object] = {}
        self.entries: Dict[str, ttk.Entry] = {}

        window_config = self.config_data.get('window', {})
        self.title(window_config.get('title', "FGPG - Fine Gear Profile Generator"))
        if window_config.get('geometry'):
            self.geometry(window_config['geometry'])
        # Otherwise Tk sizes the window to fit all widgets.

        self.vars: Dict[str, tk.StringVar] = {}
        self.logo_image: Optional[ImageTk.PhotoImage] = None
        self.result_image: Optional[ImageTk.PhotoImage] = None
        self.last_output_base: Optional[str] = None

        main_frame = ttk.Frame(self, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        # The inputs scroll in a canvas, so the window fits a small screen.
        self.left_canvas = tk.Canvas(main_frame, highlightthickness=0, borderwidth=0)
        self.left_canvas.grid(row=0, column=0, sticky="ns")
        self.left_scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=self.left_canvas.yview)
        self.left_scrollbar.grid(row=0, column=1, sticky="ns")
        self.left_canvas.configure(yscrollcommand=self.left_scrollbar.set)
        left_frame = ttk.Frame(self.left_canvas, padding="10")
        self.left_frame = left_frame
        self.left_canvas.create_window((0, 0), window=left_frame, anchor="nw")
        left_frame.bind("<Configure>", self._fit_left_canvas)
        self.left_canvas.bind("<Enter>", self._bind_mousewheel)
        self.left_canvas.bind("<Leave>", self._unbind_mousewheel)
        right_frame = ttk.Frame(main_frame, padding="10")
        right_frame.grid(row=0, column=2, sticky="ns")
        main_frame.grid_columnconfigure(2, weight=1)
        main_frame.grid_rowconfigure(0, weight=1)

        self.create_spec_widgets(left_frame)
        self.create_shaper_cutter_widgets(left_frame) # New frame for shaper params
        self.create_mating_gear_widgets(left_frame)
        self.create_bevel_widgets(left_frame)
        self.create_rack_widgets(left_frame)
        self.create_analysis_widgets(left_frame)
        self.create_graphics_widgets(left_frame)
        self.create_inspection_widgets(left_frame)
        self.create_control_widgets(right_frame)
        self.load_logo_image()
        self.set_flank_line_inputs(self.defaults.get('flank_line_modifications'))

        # Set initial visibility of the shaper frame
        self._toggle_shaper_widgets()
        # Show all inputs if the screen is tall enough, otherwise scroll.
        self.update_idletasks()
        self.left_canvas.configure(
            height=min(left_frame.winfo_reqheight(), max(self.winfo_screenheight() - 160, 300)))
        # The inputs as first shown (config.json defaults).  Load starts from
        # these, so a file that lacks a key gets the default, as in a headless
        # run with --params, not the value that was typed before.
        self._default_inputs = self._ui_values()

    def _fit_left_canvas(self, event=None) -> None:
        """Keep the scroll region and the canvas width on the input panel."""
        self.left_canvas.configure(scrollregion=self.left_canvas.bbox("all"),
                                   width=self.left_frame.winfo_reqwidth())

    def _bind_mousewheel(self, event=None) -> None:
        self.bind_all("<MouseWheel>", self._on_mousewheel)   # Windows, macOS
        self.bind_all("<Button-4>", self._on_mousewheel)     # X11 wheel up
        self.bind_all("<Button-5>", self._on_mousewheel)     # X11 wheel down

    def _unbind_mousewheel(self, event=None) -> None:
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.unbind_all(sequence)

    def _on_mousewheel(self, event) -> str:
        """Scroll the input panel with the wheel, when it does not fit."""
        if self.left_frame.winfo_reqheight() <= self.left_canvas.winfo_height():
            return "break"
        if getattr(event, "num", None) == 4:
            step = -1
        elif getattr(event, "num", None) == 5:
            step = 1
        else:
            delta = getattr(event, "delta", 0)
            # Windows reports multiples of 120, macOS small values.
            step = -int(delta / 120) if abs(delta) >= 120 else (-1 if delta > 0 else 1)
        self.left_canvas.yview_scroll(step, "units")
        return "break"

    def create_entry(
        self,
        parent: ttk.Frame,
        row: int,
        key: str,
        label: str,
        default_val: object,
        unit: str,
    ) -> list:
        """Create a labeled entry widget, store its variable and return its widgets."""

        var = tk.StringVar(value="" if default_val is None else str(default_val))  # None = blank
        self.vars[key] = var
        widgets = [ttk.Label(parent, text=f"{label} ="), ttk.Entry(parent, textvariable=var, width=10),
                   ttk.Label(parent, text=unit)]
        self.entries[key] = widgets[1]
        widgets[0].grid(row=row, column=0, sticky="w", pady=2)
        widgets[1].grid(row=row, column=1, padx=5)
        widgets[2].grid(row=row, column=2, sticky="w")
        return widgets

    def create_spec_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets that capture the first gear's specification."""

        frame = ttk.LabelFrame(parent, text="1. Gear Spec (Gear 1)", padding="10")
        frame.grid(row=0, column=0, sticky="ew", pady=5)
        basic, advanced = _split_fields(SPEC_FIELDS, FIRST_ADVANCED_KEY)
        for i, (key, label, unit) in enumerate(basic):
            default_val = self.defaults.get(key)
            self.create_entry(frame, i, key, label, default_val, unit)

        # Helix hand of gear 1 (an external mate has the other hand).
        row_index = len(basic)
        ttk.Label(frame, text=HELIX_HAND_LABEL).grid(row=row_index, column=0, sticky="w", pady=2)
        self.vars['helix_hand'] = tk.StringVar(value=self.defaults.get('helix_hand') or 'right')
        ttk.Combobox(frame, textvariable=self.vars['helix_hand'], values=list(HELIX_HANDS),
                     state="readonly", width=15).grid(row=row_index, column=1, columnspan=2,
                                                      padx=5, sticky="w")

        # Add root fillet method dropdown
        row_index += 1
        ttk.Label(frame, text="Fillet Method =").grid(row=row_index, column=0, sticky="w", pady=5)
        var = tk.StringVar(value=self.defaults.get('root_fillet_method', 'rack_trochoid'))
        self.vars['root_fillet_method'] = var
        fillet_options = list(FILLET_METHODS)
        fillet_combo = ttk.Combobox(frame, textvariable=var, values=fillet_options, state="readonly", width=15)
        fillet_combo.grid(
            row=row_index, column=1, columnspan=2, padx=5, sticky="w"
        )
        fillet_combo.bind("<<ComboboxSelected>>", self._toggle_shaper_widgets)

        self.advanced_sections = []
        self.flank_line_notes: Dict[str, tk.StringVar] = {}
        self._add_advanced_section(frame, row_index + 1, advanced,
                                   "Tolerances, hob and profile modifications")
        self._add_flank_line_section(frame, row_index + 2 + len(advanced), "gear1")
        self._add_herringbone_section(frame, row_index + 4 + len(advanced) + len(FLANK_LINE_FIELDS))

    def _add_herringbone_section(self, frame: ttk.Frame, row: int) -> None:
        """Folded section of the herringbone inputs (both gears): on/off, gap, rounding."""

        var = tk.StringVar(value='on' if parse_flag(self.defaults.get('herringbone')) else 'off')
        self.vars['herringbone'] = var
        check = ttk.Checkbutton(frame, text="Herringbone (two helices of opposite hand)", variable=var,
                                onvalue='on', offvalue='off')
        check.grid(row=row + 1 + len(HERRINGBONE_FIELDS), column=0, columnspan=3, sticky="w", pady=2)
        section = self._add_advanced_section(frame, row, HERRINGBONE_FIELDS, "Herringbone, 3D",
                                             extra_widgets=[check])
        section['keys'].append('herringbone')

    def _add_advanced_section(self, frame: ttk.Frame, row: int, fields, title: str,
                              extra_widgets=()) -> dict:
        """Entries for ``fields`` under a button that folds and unfolds them (folded at start).

        ``extra_widgets`` (already placed in the grid) fold and unfold with them.
        """

        widgets = []
        for i, (key, label, unit) in enumerate(fields, row + 1):
            widgets += self.create_entry(frame, i, key, label, self.defaults.get(key), unit)
        widgets += list(extra_widgets)
        button = ttk.Button(frame, style="Toolbutton")
        button.grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 2))
        section = {'title': title, 'button': button, 'widgets': widgets,
                   'keys': [key for key, _, _ in fields], 'open': True}
        button.configure(command=lambda: self.set_advanced_open(section, not section['open']))
        self.advanced_sections.append(section)
        self.set_advanced_open(section, False)
        return section

    def _add_flank_line_section(self, frame: ttk.Frame, row: int, gear: str) -> None:
        """Folded section of the flank line modifications of ``gear`` (both flanks)."""

        fields = [(flank_line_key(gear, key), label, unit) for key, label, unit in FLANK_LINE_FIELDS]
        note = tk.StringVar(value="")
        self.flank_line_notes[gear] = note
        label = ttk.Label(frame, textvariable=note, wraplength=320, foreground="gray25")
        label.grid(row=row + 1 + len(fields), column=0, columnspan=3, sticky="w", pady=2)
        suffix = "" if gear == "gear1" else " (gear 2)"
        self._add_advanced_section(frame, row, fields,
                                   f"Flank line modifications, 3D{suffix}", extra_widgets=[label])

    def set_flank_line_inputs(self, values: object) -> None:
        """Show the flank line modifications of a parameter file in the fields.

        A gear whose values the fields cannot show (different flanks, a
        topography) keeps them as given: its fields are cleared and disabled.
        """

        values = values if isinstance(values, dict) else {}
        self.flank_line_file = {}
        for gear in FLANK_LINE_GEARS:
            shown = flank_line_fields_of_file(values.get(gear))
            if shown is None:
                self.flank_line_file[gear] = values[gear]
                shown = {}
            disabled = gear in self.flank_line_file
            for key, _, _ in FLANK_LINE_FIELDS:
                var_key = flank_line_key(gear, key)
                value = shown.get(key)
                self.vars[var_key].set("" if value is None else str(value))
                self.entries[var_key].configure(state="disabled" if disabled else "normal")
            self.flank_line_notes[gear].set(FLANK_LINE_FILE_NOTE if disabled else "")

    def flank_line_inputs(self) -> Dict[str, object]:
        """The flank line modifications for the parameters and the parameter file."""

        out: Dict[str, object] = {}
        for gear in FLANK_LINE_GEARS:
            if gear in self.flank_line_file:
                out[gear] = self.flank_line_file[gear]
                continue
            both = {key: self.vars[flank_line_key(gear, key)].get().strip()
                    for key, _, _ in FLANK_LINE_FIELDS}
            both = {key: value for key, value in both.items() if value}
            if both:
                out[gear] = {"both": both}
        return out

    def set_advanced_open(self, section: dict, is_open: bool) -> None:
        """Show (``True``) or fold (``False``) one collapsible input section."""

        section['open'] = is_open
        section['button'].configure(text=("\u25be " if is_open else "\u25b8 ") + section['title'])
        for widget in section['widgets']:
            if is_open:
                widget.grid()
            else:
                widget.grid_remove()

    def _advanced_in_use(self, section: dict) -> bool:
        """Whether any field of a collapsible section holds a value that matters."""

        defaults = getattr(self, '_default_inputs', {})
        for key in section['keys']:
            text = self.vars[key].get().strip()
            if key in CHECKBOX_KEYS:
                if text == 'on':
                    return True
                continue
            if text != str(defaults.get(key, text)).strip():
                return True
            if not text or key.rstrip('2') in _ADVANCED_PLACE_KEYS:
                continue
            try:
                if float(text) != 0.0:
                    return True
            except ValueError:
                return True
        return False

    def _open_advanced_in_use(self) -> None:
        """Unfold each collapsible section that holds a value (after Load)."""

        for section in self.advanced_sections:
            if self._advanced_in_use(section) or any(
                    flank_line_key(gear, FLANK_LINE_FIELDS[0][0]) in section['keys']
                    for gear in self.flank_line_file):
                self.set_advanced_open(section, True)

    def create_shaper_cutter_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets for shaper cutter parameters."""
        self.shaper_frame = ttk.LabelFrame(parent, text="1.2. Shaper Cutter Spec", padding="10")
        # Grid placement is handled by _toggle_shaper_widgets

        shaper_defaults = config_manager.get_shaper_defaults(self.config_data)
        for i, (key, label, unit) in enumerate(SHAPER_FIELDS):
            default_val = shaper_defaults.get(key)
            self.create_entry(
                self.shaper_frame, i, f"shaper_{key}", label,
                "" if default_val is None else default_val, unit,
            )

    def _toggle_shaper_widgets(self, event=None) -> None:
        """Show or hide the shaper cutter widgets based on the selected fillet method."""
        methods = {self.vars['root_fillet_method'].get(), self.vars['root_fillet_method_2'].get()}
        if 'shaper_trochoid' in methods:
            self.shaper_frame.grid(row=1, column=0, sticky="ew", pady=5)
        else:
            self.shaper_frame.grid_remove()
        for row, widgets in getattr(self, 'mating_rows', []):
            for column, widget in enumerate(widgets):
                if 'mating_optimized' in methods:
                    widget.grid(row=row, column=column, sticky="w", padx=(0, 5), pady=2)
                else:
                    widget.grid_remove()

    def create_mating_gear_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets that capture the mating gear specification."""

        frame = ttk.LabelFrame(parent, text="1.5. Mating Gear Spec (Gear 2)", padding="10")
        frame.grid(row=2, column=0, sticky="ew", pady=5)
        basic, advanced = _split_fields(MATING_FIELDS, FIRST_ADVANCED_KEY_2)
        for i, (key, label, unit) in enumerate(basic):
            default_val = self.defaults.get(key)
            self.create_entry(frame, i, key, label, default_val, unit)

        row_index = len(basic)
        ttk.Label(frame, text="Fillet Method =").grid(row=row_index, column=0, sticky="w", pady=5)
        var = tk.StringVar(value=self.defaults.get('root_fillet_method_2') or SAME_AS_GEAR1)
        self.vars['root_fillet_method_2'] = var
        combo = ttk.Combobox(frame, textvariable=var, values=[SAME_AS_GEAR1, *FILLET_METHODS],
                             state="readonly", width=15)
        combo.grid(row=row_index, column=1, columnspan=2, padx=5, sticky="w")
        combo.bind("<<ComboboxSelected>>", self._toggle_shaper_widgets)

        # A pair setting: shortens both tips of a profile-shifted external pair.
        var = tk.StringVar(value='on' if parse_flag(self.defaults.get('tip_shortening')) else 'off')
        self.vars['tip_shortening'] = var
        ttk.Checkbutton(frame, text="Tip Shortening (keep clearance (d-a)·m)", variable=var,
                        onvalue='on', offvalue='off').grid(
            row=row_index + 1, column=0, columnspan=3, sticky="w", pady=2)

        # Centre distance allowance of the mating-optimised fillet (shown only
        # when that method is selected for either gear).
        default = self.defaults.get('mating_allowance', DEFAULT_MATING_ALLOWANCE)
        self.vars['mating_allowance'] = tk.StringVar(value=str(default))
        self.mating_allowance_widgets = [
            ttk.Label(frame, text="Mating Fillet \u0394a ="),
            ttk.Entry(frame, textvariable=self.vars['mating_allowance'], width=10),
            ttk.Label(frame, text="x m"),
        ]
        # Ball end mill the mating-optimised fillet has to fit (issue #41).
        self.vars['mating_tool_radius'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_radius') or 0.0))
        self.mating_tool_widgets = [
            ttk.Label(frame, text="End Mill Radius, r_T ="),
            ttk.Entry(frame, textvariable=self.vars['mating_tool_radius'], width=10),
            ttk.Label(frame, text="[mm] (0 = no limit)"),
        ]
        self.vars['mating_tool_neck'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_neck') or 0.0))
        self.mating_neck_widgets = [
            ttk.Label(frame, text="End Mill Neck, d_N ="),
            ttk.Entry(frame, textvariable=self.vars['mating_tool_neck'], width=10),
            ttk.Label(frame, text="[mm] (0 = 2 r_T)"),
        ]
        self.vars['mating_tool_scallop'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_scallop') or 0.0))
        self.mating_scallop_widgets = [
            ttk.Label(frame, text="End Mill Scallop, h ="),
            ttk.Entry(frame, textvariable=self.vars['mating_tool_scallop'], width=10),
            ttk.Label(frame, text="[mm] (0 = no tool path)"),
        ]
        # Machine set-up, direction of entry and holder of the end mill (issue #41).
        self.vars['mating_tool_machine'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_machine') or '3+1'))
        self.mating_machine_widgets = [
            ttk.Label(frame, text="Machine Set-up ="),
            ttk.Combobox(frame, textvariable=self.vars['mating_tool_machine'], values=list(TOOL_MACHINES),
                         state="readonly", width=8),
            ttk.Label(frame, text="(3+1 / 3+2 / 4axis / 5axis)"),
        ]
        self.vars['mating_tool_entry'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_entry') or 'radial'))
        self.mating_entry_widgets = [
            ttk.Label(frame, text="End Mill Entry ="),
            ttk.Combobox(frame, textvariable=self.vars['mating_tool_entry'], values=list(TOOL_ENTRIES),
                         state="readonly", width=8),
            ttk.Label(frame, text="(radial / axial from the face)"),
        ]
        self.vars['mating_tool_holder'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_holder') or 0.0))
        self.mating_holder_widgets = [
            ttk.Label(frame, text="Holder Diameter, d_H ="),
            ttk.Entry(frame, textvariable=self.vars['mating_tool_holder'], width=10),
            ttk.Label(frame, text="[mm] (0 = not checked)"),
        ]
        self.vars['mating_tool_length'] = tk.StringVar(
            value=str(self.defaults.get('mating_tool_length') or 0.0))
        self.mating_length_widgets = [
            ttk.Label(frame, text="Neck Length, l_N ="),
            ttk.Entry(frame, textvariable=self.vars['mating_tool_length'], width=10),
            ttk.Label(frame, text="[mm] (0 = not checked)"),
        ]
        self.mating_rows = [(row_index + 2, self.mating_allowance_widgets),
                            (row_index + 3, self.mating_tool_widgets),
                            (row_index + 4, self.mating_neck_widgets),
                            (row_index + 5, self.mating_scallop_widgets),
                            (row_index + 6, self.mating_machine_widgets),
                            (row_index + 7, self.mating_entry_widgets),
                            (row_index + 8, self.mating_holder_widgets),
                            (row_index + 9, self.mating_length_widgets)]
        self._add_advanced_section(frame, row_index + 10, advanced,
                                   "Tolerances, hob and profile modifications (gear 2)")
        self._add_flank_line_section(frame, row_index + 11 + len(advanced), "gear2")
        # ISO 6336 load capacity (issue #44): pair inputs, all blank by default.
        self._add_advanced_section(frame, row_index + 13 + len(advanced) + len(FLANK_LINE_FIELDS),
                                   RATING_GUI_FIELDS, "Load capacity, ISO 6336 (reference values)")

    def create_bevel_widgets(self, parent: ttk.Frame) -> None:
        """Bevel gear pair (issue #45): on/off, shaft and spiral angle, contact localisation."""

        frame = ttk.LabelFrame(parent, text="1.6. Bevel Gear Pair", padding="10")
        frame.grid(row=3, column=0, sticky="ew", pady=5)
        var = tk.StringVar(value='on' if parse_flag(self.defaults.get('bevel')) else 'off')
        self.vars['bevel'] = var
        ttk.Checkbutton(frame, text="Bevel gear pair (Run makes it instead of the cylindrical pair)",
                        variable=var, onvalue='on', offvalue='off').grid(
            row=0, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(frame, text="Uses m (outer transverse module at the heel), z1, z2, alpha, x1, a, d, "
                              "the face width and the bores of the frames above; the backlash "
                              "factor of frame 1 is not used.",
                  wraplength=320, foreground="gray25").grid(row=1, column=0, columnspan=3, sticky="w")
        for i, (key, label, unit) in enumerate(BEVEL_FIELDS, 2):
            self.create_entry(frame, i, key, label, self.defaults.get(key), unit)
        row = 2 + len(BEVEL_FIELDS)
        ttk.Label(frame, text="Spiral Hand (gear 1) =").grid(row=row, column=0, sticky="w", pady=2)
        self.vars['bevel_spiral_hand'] = tk.StringVar(value=self.defaults.get('bevel_spiral_hand') or 'right')
        ttk.Combobox(frame, textvariable=self.vars['bevel_spiral_hand'], values=list(BEVEL_HANDS),
                     state="readonly", width=15).grid(row=row, column=1, columnspan=2, padx=5, sticky="w")
        row += 1
        ttk.Label(frame, text="Tooth Depth (spiral) =").grid(row=row, column=0, sticky="w", pady=2)
        self.vars['bevel_depth'] = tk.StringVar(value=self.defaults.get('bevel_depth') or 'uniform')
        ttk.Combobox(frame, textvariable=self.vars['bevel_depth'], values=list(BEVEL_DEPTHS),
                     state="readonly", width=15).grid(row=row, column=1, sticky="w", padx=5)
        ttk.Label(frame, text="(tapered: cones through the apex)").grid(row=row, column=2, sticky="w")
        row += 1
        ttk.Label(frame, text="Tip Cone (straight, tapered) =").grid(row=row, column=0, sticky="w", pady=2)
        self.vars['bevel_tip_cone'] = tk.StringVar(value=self.defaults.get('bevel_tip_cone') or 'apex')
        ttk.Combobox(frame, textvariable=self.vars['bevel_tip_cone'], values=list(BEVEL_TIP_CONES),
                     state="readonly", width=15).grid(row=row, column=1, sticky="w", padx=5)
        ttk.Label(frame, text="(parallel to mate's root: Gleason)").grid(row=row, column=2, sticky="w")
        row += 1
        ttk.Label(frame, text="Cutting (spiral) =").grid(row=row, column=0, sticky="w", pady=2)
        self.vars['bevel_cutting'] = tk.StringVar(value=self.defaults.get('bevel_cutting') or 'face_milling')
        ttk.Combobox(frame, textvariable=self.vars['bevel_cutting'], values=list(BEVEL_CUTTINGS),
                     state="readonly", width=15).grid(row=row, column=1, sticky="w", padx=5)
        ttk.Label(frame, text="(hobbing: continuous indexing)").grid(row=row, column=2, sticky="w")
        self._add_advanced_section(frame, row + 1, BEVEL_LOCALISATION_FIELDS,
                                   "Contact localisation (spiral bevel)")

    def _bevel_pair_from_ui(self):
        """The bevel pair of the inputs (``BevelGearPair``, or ``SpiralBevelPair`` with a spiral angle)."""

        from ..core.bevel_blank import BevelGearPair, SpiralBevelPair, backlash_thickness

        def text(key: str) -> str:
            return self.vars[key].get().strip()

        values = dict(
            teeth1=int(text('teeth_number_z')), teeth2=int(text('teeth_number_z2')),
            module=float(text('module_m')), face_width=float(text('face_width') or 0),
            shaft_angle_deg=_float_or(text('bevel_shaft_angle'), 90.0),
            pressure_angle_deg=float(text('pressure_angle_alpha')),
            addendum_factor=float(text('addendum_factor_a')), dedendum_factor=float(text('dedendum_factor_d')),
            edge_radius_factor=_float_or(text('bevel_edge_radius'), 0.2),
            profile_shift1=float(text('offset_factor_x')), profile_shift2=optional_float(text('bevel_x2')),
            tip_cone=text('bevel_tip_cone') or 'apex',
        )
        backlash = _float_or(text('bevel_backlash'), 0.0)
        if backlash:
            values.update(backlash_thickness(backlash, values['pressure_angle_deg']))
        if not values['face_width'] > 0:
            raise ValueError("a bevel gear pair needs a face width (frame 1).")
        spiral = optional_float(text('bevel_spiral_angle'))
        localisation = {key[len('bevel_'):]: _float_or(text(key), 0.0) for key, _, _ in BEVEL_LOCALISATION_FIELDS}
        depth = self.vars['bevel_depth'].get() or 'uniform'
        cutting = self.vars['bevel_cutting'].get() or 'face_milling'
        groups = text('bevel_blade_groups')
        if spiral is None:
            if any(localisation.values()):
                raise ValueError("contact localisation (crowning, bias) is for spiral bevel gears: "
                                 "give a spiral angle.")
            if text('bevel_cutter_radius') or groups:
                raise ValueError("the cutter radius and the blade groups are for spiral bevel gears: "
                                 "give a spiral angle, or leave them blank for a straight bevel pair.")
            # Straight bevel gears always have tapered depth; the choice is for spiral ones.
            return BevelGearPair(**values)
        extra = {'blade_groups': int(groups)} if groups and cutting == 'face_hobbing' else {}
        return SpiralBevelPair(spiral_angle_deg=spiral, hand=self.vars['bevel_spiral_hand'].get() or 'right',
                               depth=depth, cutting=cutting, **extra,
                               cutter_radius=optional_float(text('bevel_cutter_radius')), **values,
                               **localisation)

    def _run_bevel(self, step_tolerance: float = 0.0) -> None:
        """Run with the bevel pair on: report, drawing, preview and (on request) STEP."""

        from ..core.bevel_blank import SpiralBevelPair
        from ..io import bevel_exporter

        try:
            pair = self._bevel_pair_from_ui()
            bores = (float(self.vars['bore_diameter'].get() or 0), float(self.vars['bore_diameter2'].get() or 0))
        except (ValueError, KeyError) as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        working_dir = self._working_dir()
        spiral = isinstance(pair, SpiralBevelPair)
        base = output_naming.free_basename(
            working_dir, output_naming.timed_stem(output_naming.describe_bevel_pair(pair)))
        step = parse_flag(self.vars['step_output'].get())
        notes = []
        if not spiral:
            unused = [label for key, label, default in (
                ('bevel_spiral_hand', "spiral hand", 'right'), ('bevel_depth', "tooth depth", 'uniform'),
                ('bevel_cutting', "cutting", 'face_milling')) if (self.vars[key].get() or default) != default]
            if unused:
                notes.append(f"No spiral angle is given, so this is a straight bevel pair; not used: "
                             f"{', '.join(unused)}.")
        if step and not step_exporter.available():
            step = False
            notes.append(f"STEP: no STEP file was written. {cad.INSTALL_HINT}")
        try:
            report, paths = bevel_exporter.write_bevel_pair(
                pair, working_dir, base, bores, step=step,
                dxf_reference=parse_flag(self.vars['dxf_reference'].get()), step_tolerance=step_tolerance)
        except Exception as exc:  # pragma: no cover - UI feedback
            messagebox.showerror("Calculation Error", f"An error occurred: {exc}")
            self.status_var.set(f"Run: Failed. {exc}")
            self.warning_var.set("")
            return
        record = {'inputs': self._ui_values(),
                  'files': {k: (os.path.basename(v) if isinstance(v, str) else [os.path.basename(p) for p in v])
                            for k, v in paths.items()}}
        with open(os.path.join(working_dir, base + '.json'), 'w', encoding='utf-8') as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        self.last_output_base = base
        for key in ('contact_ratio', 'contact_ratio_drawn', 'center_distance', 'tip_shortening_k',
                    'overlap_ratio'):
            self.vars[key].set("--")
        for key in INSPECTION_RESULTS:
            self.vars[key].set("--")
        saved = " ".join(f".{k}" for k in ('txt', 'dxf', 'png') if k in paths) + (" .step" if 'step' in paths else "")
        run_state = "Interference, see the warnings" if "Warning (mesh)" in report else "OK"
        self.status_var.set(f"Run: {run_state} ({'spiral' if spiral else 'straight'} bevel pair). "
                            f"Saved {base} ({saved} .json)")
        lines = [(f"\u26a0 {line.strip()}" if line.strip().startswith(("Note:", "Warning")) else f"\u2139 {line}")
                 for line in report.splitlines()]
        self.warning_var.set("\n".join([f"\u2139 {n}" for n in notes] + lines))
        self.display_result_image(paths['png'])

    def create_rack_widgets(self, parent: ttk.Frame) -> None:
        """Rack in place of gear 2 (core.rack): on/off, length and height."""

        frame = ttk.LabelFrame(parent, text="1.7. Rack", padding="10")
        frame.grid(row=4, column=0, sticky="ew", pady=5)
        var = tk.StringVar(value='on' if parse_flag(self.defaults.get('rack')) else 'off')
        self.vars['rack'] = var
        ttk.Checkbutton(frame, text="Rack with gear 1 (Run makes it instead of gear 2)",
                        variable=var, onvalue='on', offvalue='off').grid(
            row=0, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(frame, text="Spur or helical, as gear 1. The rack tooth takes a2, d2, c2 (root radius), e2 (tip "
                              "round), the tip chamfer 2, the face width 2 and the axial offset of frame 1.5 (blank = "
                              "gear 1) and gear 2's flank line modifications; the other values of gear 2 are "
                              "not used.",
                  wraplength=320, foreground="gray25").grid(row=1, column=0, columnspan=3, sticky="w")
        for i, (key, label, unit) in enumerate(RACK_FIELDS, 2):
            self.create_entry(frame, i, key, label, self.defaults.get(key), unit)

    def _run_rack(self, params: GearPairParameters, step_tolerance: float = 0.0) -> None:
        """Run with the rack on: gear 1 and the rack, report, drawings, preview and (on request) STEP."""

        from ..core import rack as racks
        from ..io import rack_exporter

        try:
            rack = config_manager.rack_parameters({key: self.vars[key].get() for key, _, _ in RACK_FIELDS})
            pin_diameter = self._pin_diameters_from_ui()[0]
        except ValueError as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        working_dir = self._working_dir()
        step = parse_flag(self.vars['step_output'].get())
        notes = []
        for key, what in (('dxf_sections', "helical sections"), ('tool_shapes', "tool shapes")):
            if parse_flag(self.vars[key].get()):
                notes.append(f"Not made for a rack: {what}.")
        if step and not step_exporter.available():
            step = False
            notes.append(f"STEP: no STEP file was written. {cad.INSTALL_HINT}")
        elif step and not (params.gear_face_width('driver') > 0 and params.gear_face_width('driven') > 0):
            step = False
            notes.append("STEP: no STEP file was written. The solids need the face width.")
        try:
            pair = racks.make_rack_pair(params, rack)
            os.makedirs(working_dir, exist_ok=True)
            base = output_naming.free_basename(
                working_dir, output_naming.timed_stem(output_naming.describe_rack(pair.params, rack)))
            report, paths = rack_exporter.write_rack_pair(
                pair, working_dir, base, self._ui_values(), step=step,
                dxf_reference=parse_flag(self.vars['dxf_reference'].get()), step_tolerance=step_tolerance,
                pin_diameter=pin_diameter)
        except Exception as exc:  # pragma: no cover - UI feedback
            messagebox.showerror("Calculation Error", f"An error occurred: {exc}")
            self.status_var.set(f"Run: Failed. {exc}")
            self.warning_var.set("")
            return
        self.last_output_base = base
        data = pair.mesh_data()
        self.vars['contact_ratio'].set(f"{data['contact_ratio_nominal']:.4f}")
        self.vars['contact_ratio_drawn'].set(f"{data['contact_ratio_drawn']:.4f}")
        self.vars['center_distance'].set(f"{pair.distance:.4f} mm (axis to datum line)")
        self.vars['tip_shortening_k'].set("--")
        overlap = data['overlap_ratio']
        self.vars['overlap_ratio'].set("--" if overlap is None else f"{overlap:.4f}")
        self.vars[INSPECTION_RESULTS[0]].set(
            "\n".join(racks.pinion_inspection(pair, pin_diameter).summary_lines("Gear 1")) or "Gear 1: --")
        self.vars[INSPECTION_RESULTS[1]].set(
            f"Rack: over a pin of {data['rack_pin_diameter_mm']:.4f} mm, from the back "
            f"{data['rack_over_pin_from_back_mm']:.4f} mm" if data['rack_over_pin_from_back_mm'] else "Rack: --")
        run_state = "Interference, see the warnings" if any("Interference" in w for w in pair.warnings) else "OK"
        saved = ".png .dxf _rack.dxf .txt" + (" .step" if 'step' in paths else "")
        self.status_var.set(f"Run: {run_state} (rack and pinion). Saved {base} ({saved} .json)")
        lines = [f"\u26a0 {line}" if line.startswith("Warning") else f"\u2139 {line}" for line in report.splitlines()]
        lines.sort(key=lambda line: not line.startswith("\u26a0"))  # the warnings first, the rest in its order
        self.warning_var.set("\n".join(lines + [f"\u2139 {n}" for n in notes]))
        self.display_result_image(paths['png'])

    def create_analysis_widgets(self, parent: ttk.Frame) -> None:
        """Create static fields for presenting calculation results."""

        frame = ttk.LabelFrame(parent, text="Analysis", padding="10")
        frame.grid(row=5, column=0, sticky="ew", pady=5)
        ttk.Label(frame, text="Contact Ratio:").grid(row=0, column=0, sticky="w")
        self.vars['contact_ratio'] = tk.StringVar(value="--")
        ttk.Label(
            frame,
            textvariable=self.vars['contact_ratio'],
            font=("TkDefaultFont", 10, "bold"),
        ).grid(row=0, column=1, sticky="w")
        ttk.Label(frame, text="Contact Ratio (drawn flanks):").grid(row=1, column=0, sticky="w")
        self.vars['contact_ratio_drawn'] = tk.StringVar(value="--")
        ttk.Label(frame, textvariable=self.vars['contact_ratio_drawn']).grid(row=1, column=1, sticky="w")
        ttk.Label(frame, text="Center Distance:").grid(row=2, column=0, sticky="w")
        self.vars['center_distance'] = tk.StringVar(value="--")
        ttk.Label(frame, textvariable=self.vars['center_distance']).grid(row=2, column=1, sticky="w")
        ttk.Label(frame, text="Tip Shortening:").grid(row=3, column=0, sticky="w")
        self.vars['tip_shortening_k'] = tk.StringVar(value="--")
        ttk.Label(frame, textvariable=self.vars['tip_shortening_k']).grid(row=3, column=1, sticky="w")
        ttk.Label(frame, text="Overlap Ratio:").grid(row=4, column=0, sticky="w")
        self.vars['overlap_ratio'] = tk.StringVar(value="--")
        ttk.Label(frame, textvariable=self.vars['overlap_ratio']).grid(row=4, column=1, sticky="w")

    def create_graphics_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets for graphics and miscellaneous settings."""

        frame = ttk.LabelFrame(parent, text="2. Graphics & Misc.", padding="10")
        frame.grid(row=6, column=0, sticky="ew", pady=5)
        for i, (key, label, unit) in enumerate(GRAPHIC_FIELDS):
            default_val = self.defaults.get(key)
            self.create_entry(frame, i, key, label, "" if default_val is None else default_val, unit)

        # Output options (the CLI's --dxf-reference, --dxf-sections, --step and --tool-shapes).
        options = (
            ('dxf_reference', "DXF Reference Layer (pitch circles, centres)"),
            ('dxf_sections', "DXF Helical Sections (<name>_sections.dxf)"),
            ('step_output', "STEP 3D Solids (<name>.step, needs face width and the 3D layer)"),
            ('tool_shapes', "Tool Shapes (hob, shaper, ball R, skiving; DXF, with STEP 3D also STEP)"),
        )
        for i, (key, text) in enumerate(options, len(GRAPHIC_FIELDS)):
            var = tk.StringVar(value='on' if parse_flag(self.defaults.get(key)) else 'off')
            self.vars[key] = var
            ttk.Checkbutton(frame, text=text, variable=var, onvalue='on', offvalue='off').grid(
                row=i, column=0, columnspan=3, sticky="w", pady=2)
        default_val = self.defaults.get('step_tolerance')  # as the CLI's --step-tolerance
        self.create_entry(frame, len(GRAPHIC_FIELDS) + len(options), 'step_tolerance', "STEP Tolerance",
                          default_val, "[mm] (blank or 0 = full model)")
        self._add_advanced_section(frame, len(GRAPHIC_FIELDS) + len(options) + 1, SKIVING_FIELDS,
                                   "Skiving cutter of the tool shapes")

    def _step_tolerance_from_ui(self) -> float:
        """The STEP tolerance (mm); 0, the full model, for a blank field or without STEP output."""

        if not parse_flag(self.vars['step_output'].get()):
            return 0.0
        tolerance = _float_or(self.vars['step_tolerance'].get(), 0.0)
        step_exporter.check_tolerance(tolerance)
        return tolerance

    def create_inspection_widgets(self, parent: ttk.Frame) -> None:
        """Pin diameters and the inspection dimensions (span W, over/between pins M)."""

        frame = ttk.LabelFrame(parent, text="3. Inspection Dimensions", padding="10")
        frame.grid(row=7, column=0, sticky="ew", pady=5)
        for i, (key, label, unit) in enumerate(INSPECTION_FIELDS):
            default_val = self.defaults.get(key)
            self.create_entry(frame, i, key, label, "" if default_val is None else default_val, unit)
        for i, key in enumerate(INSPECTION_RESULTS):
            self.vars[key] = tk.StringVar(value="--")
            ttk.Label(frame, textvariable=self.vars[key], justify="left").grid(
                row=len(INSPECTION_FIELDS) + i, column=0, columnspan=3, sticky="w")

    def _pin_diameters_from_ui(self):
        """Pin diameters for gear 1 and 2; ``None`` (blank field) means the ideal pin."""

        values = []
        for key, label, _ in INSPECTION_FIELDS:
            text = self.vars[key].get().strip()
            if not text:
                values.append(None)
                continue
            value = float(text)
            if value <= 0:
                raise ValueError(f"{label} must be positive.")
            values.append(value)
        return tuple(values)

    def create_control_widgets(self, parent: ttk.Frame) -> None:
        """Create save/load/run controls and the preview panel."""

        dir_frame = ttk.Frame(parent)
        dir_frame.grid(row=0, column=0, sticky="ew", pady=5)
        ttk.Label(dir_frame, text="Working Directory:").grid(row=0, column=0, sticky="w")
        default_working_dir = self.defaults.get('working_directory', "./result/")
        self.vars['working_directory'] = tk.StringVar(value=default_working_dir)
        ttk.Entry(dir_frame, textvariable=self.vars['working_directory'], width=40).grid(row=0, column=1, sticky="ew", padx=5)
        ttk.Button(dir_frame, text="Browse...", command=self.browse_dir).grid(row=0, column=2)
        dir_frame.columnconfigure(1, weight=1)

        # Buttons sit directly under the working directory so they stay visible
        # on small screens.
        btn_frame = ttk.Frame(parent)
        btn_frame.grid(row=1, column=0, sticky="ew", pady=(0, 5))
        ttk.Button(btn_frame, text="Load", command=self.load_params_from_file).pack(side="left", padx=5)
        self.run_button = ttk.Button(btn_frame, text="Run", command=self.run_calculation)
        self.run_button.pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Save", command=self.save_params_to_file).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Open Folder", command=self.open_working_directory).pack(side="left", padx=5)
        ttk.Button(btn_frame, text="Exit", command=self.quit).pack(side="left", padx=5)

        self.status_var = tk.StringVar(value="Welcome to the Fine Gear Profile Generator!")
        status = ttk.Frame(parent)
        status.grid(row=2, column=0, sticky="ew", pady=5)
        ttk.Label(status, textvariable=self.status_var, wraplength=600).pack(anchor="w")
        # The run report: automatic corrections and warnings (\u26a0, orange)
        # and the basic data, fillet and root strength lines (\u2139).  It is a
        # read-only text with a fixed height that scrolls, so a long report
        # does not push the preview off the screen.  ``warning_var`` holds the
        # same text; setting it refreshes the panel.
        self.warning_var = tk.StringVar(value="")
        report = ttk.Frame(parent)
        report.grid(row=3, column=0, sticky="ew", pady=(0, 5))
        report.columnconfigure(0, weight=1)
        self.report_text = tk.Text(report, height=REPORT_LINES, width=80, wrap="word",
                                   font="TkDefaultFont", relief="flat", borderwidth=1, highlightthickness=0,
                                   background=self.cget('background'), state="disabled")
        self.report_text.grid(row=0, column=0, sticky="ew")
        self.report_scrollbar = ttk.Scrollbar(report, orient="vertical", command=self.report_text.yview)
        self.report_scrollbar.grid(row=0, column=1, sticky="ns")
        self.report_text.configure(yscrollcommand=self.report_scrollbar.set)
        self.report_text.tag_configure("warning", foreground=WARNING_COLOUR)
        self.warning_var.trace_add("write", self._show_report)

        self.image_label = ttk.Label(parent, text="Image will be displayed here.")
        self.image_label.grid(row=4, column=0, pady=5, sticky="nsew")
        parent.rowconfigure(4, weight=1)

    def _show_report(self, *_args) -> None:
        """Copy ``warning_var`` into the report panel, warnings in orange."""

        text = self.report_text
        text.configure(state="normal")
        text.delete("1.0", "end")
        for index, line in enumerate(self.warning_var.get().splitlines()):
            if index:
                text.insert("end", "\n")
            text.insert("end", line, ("warning",) if line.startswith("\u26a0") else ())
        text.configure(state="disabled")
        text.yview_moveto(0.0)

    def load_logo_image(self) -> None:
        """Load the application logo if Pillow is available."""

        if not PIL_AVAILABLE:
            self.image_label.config(text="Pillow library not found. Image preview is disabled.")
            return
        logo_path = os.path.join(os.path.dirname(config_manager.get_config_path()), 'FGPG2-05', 'FGPG2.png')
        if os.path.exists(logo_path):
            try:
                img = Image.open(logo_path)
                img.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
                self.logo_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.logo_image)
            except Exception as exc:  # pragma: no cover - UI feedback
                self.status_var.set(f"Info: Could not load logo. {exc}")
        # A missing logo is not an error: the preview area simply stays empty.

    def browse_dir(self) -> None:
        """Prompt the user to choose a working directory."""

        dir_name = filedialog.askdirectory()
        if dir_name:
            self.vars['working_directory'].set(dir_name)

    def _params_from_ui(self) -> Optional[GearPairParameters]:
        """Parse UI fields into a ``GearPairParameters`` instance."""

        try:
            segmentation = SegmentationSettings(
                involute=int(self.vars['seg_involute'].get()),
                edge=int(self.defaults.get('seg_edge_r', 15)),  # tip rounds are exact arcs
                root_round=int(self.vars['seg_root_r'].get()),
                tolerance=config_manager.shape_tolerance(self.vars['shape_tolerance'].get()),
            )
            driver = GearSpec(
                teeth=int(self.vars['teeth_number_z'].get()),
                profile_shift=float(self.vars['offset_factor_x'].get()),
            )
            driven = GearSpec(
                teeth=int(self.vars['teeth_number_z2'].get()),
                profile_shift=float(self.vars['offset_factor_x2'].get()),
            )
            shaper_params = None
            root_fillet_method = self.vars['root_fillet_method'].get()
            driven_method = self.vars['root_fillet_method_2'].get()
            driven_method = None if driven_method in ('', SAME_AS_GEAR1) else driven_method
            if 'shaper_trochoid' in (root_fillet_method, driven_method):
                shaper_params = config_manager.build_shaper_cutter_parameters(
                    {key: self.vars[f"shaper_{key}"].get() for key, _, _ in SHAPER_FIELDS}
                )

            params = GearPairParameters(
                module=float(self.vars['module_m'].get()),
                pressure_angle_deg=float(self.vars['pressure_angle_alpha'].get()),
                backlash_factor=float(self.vars['backlash_factor_b'].get()),
                addendum_factor=float(self.vars['addendum_factor_a'].get()),
                dedendum_factor=float(self.vars['dedendum_factor_d'].get()),
                hob_edge_radius=float(self.vars['hob_edge_radius_c'].get()),
                tooth_edge_radius=float(self.vars['tooth_edge_radius_e'].get()),
                driver=driver,
                driven=driven,
                segmentation=segmentation,
                center_x=float(self.vars['x_0'].get()),
                center_y=float(self.vars['y_0'].get()),
                root_fillet_method=root_fillet_method,
                shaper_cutter=shaper_params,
                driven_fillet_method=driven_method,
                tip_shortening=parse_flag(self.vars['tip_shortening'].get()),
                mating_allowance=float(self.vars['mating_allowance'].get()),
                mating_tool_radius=float(self.vars['mating_tool_radius'].get() or 0),
                mating_tool_neck=float(self.vars['mating_tool_neck'].get() or 0),
                mating_tool_scallop=float(self.vars['mating_tool_scallop'].get() or 0),
                mating_tool_machine=self.vars['mating_tool_machine'].get() or '3+1',
                mating_tool_entry=self.vars['mating_tool_entry'].get() or 'radial',
                mating_tool_holder=float(self.vars['mating_tool_holder'].get() or 0),
                mating_tool_length=float(self.vars['mating_tool_length'].get() or 0),
                helix_angle_deg=float(self.vars['helix_angle_beta'].get() or 0),
                helix_hand=self.vars['helix_hand'].get() or 'right',
                face_width=float(self.vars['face_width'].get() or 0),
                driven_face_width=optional_float(self.vars['face_width2'].get()),
                axial_offset=float(self.vars['axial_offset'].get() or 0),
                driver_bore_diameter=float(self.vars['bore_diameter'].get() or 0),
                driven_bore_diameter=float(self.vars['bore_diameter2'].get() or 0),
                rim_diameter=optional_float(self.vars['rim_diameter'].get()),
                herringbone=parse_flag(self.vars['herringbone'].get()),
                herringbone_gap=float(self.vars['herringbone_gap'].get() or 0),
                herringbone_round=float(self.vars['herringbone_round'].get() or 0),
                herringbone_groove_depth=optional_float(self.vars['herringbone_groove_depth'].get()),
                herringbone_relief=float(self.vars['herringbone_relief'].get() or 0),
                herringbone_relief_length=optional_float(self.vars['herringbone_relief_length'].get()),
                flank_lines=parse_flank_lines(self.flank_line_inputs()),
                speed_n1=float(self.vars['speed_n1'].get() or 0),
                torque_t1=float(self.vars['torque_t1'].get() or 0),
                elastic_modulus=float(self.vars['elastic_modulus_e'].get() or 206000),
                poisson_ratio=_float_or(self.vars['poisson_ratio_nu'].get(), 0.3),
                driven_elastic_modulus=optional_float(self.vars['elastic_modulus_e2'].get()),
                driven_poisson_ratio=optional_float(self.vars['poisson_ratio_nu2'].get()),
                **{f.attr: optional_float(self.vars[f.config_key].get()) for f in RATING_FIELDS},
                center_distance=optional_float(self.vars['center_distance_aw'].get()),
                driven_addendum_factor=optional_float(self.vars['addendum_factor_a2'].get()),
                driven_dedendum_factor=optional_float(self.vars['dedendum_factor_d2'].get()),
                driven_hob_edge_radius=optional_float(self.vars['hob_edge_radius_c2'].get()),
                driven_tooth_edge_radius=optional_float(self.vars['tooth_edge_radius_e2'].get()),
                driver_thickness_upper=optional_float(self.vars['thickness_upper_esns'].get()),
                driver_thickness_lower=optional_float(self.vars['thickness_lower_esni'].get()),
                driven_thickness_upper=optional_float(self.vars['thickness_upper_esns2'].get()),
                driven_thickness_lower=optional_float(self.vars['thickness_lower_esni2'].get()),
                hob_protuberance=float(self.vars['hob_protuberance_pr'].get() or 0),
                hob_protuberance_angle_deg=float(self.vars['hob_protuberance_angle'].get() or 10),
                hob_allowance=float(self.vars['hob_allowance_q'].get() or 0),
                driven_hob_protuberance=optional_float(self.vars['hob_protuberance_pr2'].get()),
                driven_hob_protuberance_angle_deg=optional_float(
                    self.vars['hob_protuberance_angle2'].get()),
                driven_hob_allowance=optional_float(self.vars['hob_allowance_q2'].get()),
                tip_chamfer_height=float(self.vars['tip_chamfer_hk'].get() or 0),
                tip_chamfer_angle_deg=float(self.vars['tip_chamfer_angle'].get() or 30),
                driven_tip_chamfer_height=optional_float(self.vars['tip_chamfer_hk2'].get()),
                driven_tip_chamfer_angle_deg=optional_float(
                    self.vars['tip_chamfer_angle2'].get()),
                tip_relief=float(self.vars['tip_relief_caa'].get() or 0),
                tip_relief_diameter=float(self.vars['tip_relief_dca'].get() or 0),
                root_relief=float(self.vars['root_relief_caf'].get() or 0),
                root_relief_diameter=float(self.vars['root_relief_dcf'].get() or 0),
                driven_tip_relief=float(self.vars['tip_relief_caa2'].get() or 0),
                driven_tip_relief_diameter=float(self.vars['tip_relief_dca2'].get() or 0),
                driven_root_relief=float(self.vars['root_relief_caf2'].get() or 0),
                driven_root_relief_diameter=float(self.vars['root_relief_dcf2'].get() or 0),
                profile_slope=float(self.vars['profile_slope_cha'].get() or 0),
                profile_crowning=float(self.vars['profile_crowning_ca'].get() or 0),
                profile_crowning_diameter=float(self.vars['profile_crowning_dca'].get() or 0),
                driven_profile_slope=float(self.vars['profile_slope_cha2'].get() or 0),
                driven_profile_crowning=float(self.vars['profile_crowning_ca2'].get() or 0),
                driven_profile_crowning_diameter=float(
                    self.vars['profile_crowning_dca2'].get() or 0),
            )
            return params
        except (ValueError, KeyError) as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return None

    def run_calculation(self) -> None:
        """Execute the gear generation engine with the current inputs.

        The Run button is disabled and the status reads "Calculating..." while
        the pair is generated (a shaper or mating-optimised fillet takes a few
        seconds), so a second click is not queued.
        """

        bevel = parse_flag(self.vars['bevel'].get())
        rack = parse_flag(self.vars['rack'].get())
        if bevel and rack:
            messagebox.showerror("Input Error", "Both the bevel gear pair (frame 1.6) and the rack (frame 1.7) are "
                                                "ticked: choose one of them.")
            return
        params = None if bevel else self._params_from_ui()
        if not bevel and not params:
            return
        try:
            step_tolerance = self._step_tolerance_from_ui()
        except ValueError as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        self.run_button.state(["disabled"])
        self.status_var.set("Calculating...")
        self.warning_var.set("")
        self.configure(cursor="watch")
        self.update_idletasks()
        try:
            if bevel:
                self._run_bevel(step_tolerance)
            elif rack:
                self._run_rack(params, step_tolerance)
            else:
                self._run(params, step_tolerance)
        finally:
            self.configure(cursor="")
            self.run_button.state(["!disabled"])

    def _run(self, params: GearPairParameters, step_tolerance: float = 0.0) -> None:
        """Generate, export and show the pair for ``params``."""

        working_dir = self._working_dir()

        try:
            pin_diameters = self._pin_diameters_from_ui()
            skiving = (config_manager.skiving_parameters({key: self.vars[key].get() for key, _, _ in SKIVING_FIELDS})
                       if parse_flag(self.vars['tool_shapes'].get()) else None)
            os.makedirs(working_dir, exist_ok=True)
            # A given centre distance sets the profile shift of gear 2.
            params = gear_core.resolve_center_distance(params)
            result = gear_core.generate_gear_pair(params)
            segmentation.pair_accuracy(result)  # shape error of the splines, for the report
            dims = inspection.inspect_gear_pair(params, result, pin_diameters)

            analysis = result.analysis
            gear1 = result.gear1
            gear2 = result.gear2

            # Every run gets its own file names (gear data + time stamp), so
            # earlier results are never overwritten.
            base = output_naming.unique_basename(working_dir, params)
            image_path = image_exporter.export_gear_pair_to_image(
                working_dir,
                gear1,
                gear2,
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
                gear1,
                gear2,
                analysis.center_distance,
                params.center_x,
                params.center_y,
                filename=base + '.dxf',
                include_reference=parse_flag(self.vars['dxf_reference'].get()),
            )
            outputs = {'png': os.path.basename(image_path), 'dxf': os.path.basename(dxf_path)}
            saved = ".png .dxf"
            notes = []
            if parse_flag(self.vars['dxf_sections'].get()):
                sections_path = dxf_exporter.export_pair_sections_to_dxf(
                    working_dir, params, result, filename=base + '_sections.dxf')
                if sections_path is None:
                    notes.append("DXF sections: the helical sections apply to helical gears only; "
                                 "no section file was written.")
                else:
                    outputs['dxf_sections'] = os.path.basename(sections_path)
                    saved += " _sections.dxf"
            if parse_flag(self.vars['step_output'].get()):
                accuracy: List[str] = []
                try:
                    step_paths = step_exporter.export_gear_pair_to_step(working_dir, params, result, base,
                                                                        step_tolerance, accuracy)
                except (ImportError, ValueError) as error:
                    notes.append(f"STEP: no STEP file was written. {error}")
                else:
                    outputs['step'] = [os.path.basename(path) for path in step_paths]
                    saved += " .step"
                    notes += [f"STEP accuracy: {line}" for line in accuracy]
            tool_files = None
            if skiving is not None:
                solids = parse_flag(self.vars['step_output'].get()) and step_exporter.available()
                tool_files = tool_exporter.export_tools(working_dir, params, result, base, skiving, solids)
                outputs['tools'] = [os.path.basename(path) for path in tool_files.paths]
                saved += " _tools.txt and tool files"
            tool_path_files = toolpath_exporter.export_tool_paths(working_dir, result, base)
            if tool_path_files:
                outputs['tool_path'] = [os.path.basename(path) for path in tool_path_files]
                saved += " _toolpath.csv"
            output_naming.write_run_record(
                os.path.join(working_dir, base + '.json'),
                self._ui_values(),
                result,
                outputs,
                dims,
                None if tool_files is None else tool_files.to_dict(),
            )
            self.last_output_base = base

            self.vars['contact_ratio'].set(f"{analysis.contact_ratio:.4f}")
            self.vars['contact_ratio_drawn'].set(f"{analysis.contact_ratio_drawn:.4f}")
            internal = " (internal)" if analysis.is_internal else ""
            given_aw = ("" if analysis.driven_shift_from_center_distance is None
                        else f", given: x2 = {analysis.driven_shift_from_center_distance:.4f}")
            self.vars['center_distance'].set(f"{abs(analysis.center_distance):.4f} mm{internal}{given_aw}")
            self.vars['tip_shortening_k'].set(
                f"k = {analysis.tip_shortening:.4f} (x m)" if params.tip_shortening else "off")
            self.vars['overlap_ratio'].set(_overlap_text(analysis))
            run_state = "OK" if analysis.mesh_status == "OK" else "Interference, see the warnings"
            self.status_var.set(
                f"Run: {run_state}. Saved {base} ({saved} .json)\n"
                f"Mesh: {analysis.mesh_status}. "
                f"G1 Undercut: {gear1.undercut_status}. G2 Undercut: {gear2.undercut_status}"
            )
            for key, label, gear_dims in zip(INSPECTION_RESULTS, ("Gear 1", "Gear 2"), dims, strict=True):
                self.vars[key].set("\n".join(gear_dims.summary_lines(label)) or f"{label}: --")
            warnings = ([f"Mesh: {w}" for w in analysis.mesh_warnings]
                        + [f"Contact: {w}" for w in analysis.contact_warnings]
                        + [f"Assembly: {w}" for w in analysis.assembly_warnings])
            for label, found in (("Gear 1", gear1.notes), ("Gear 2", gear2.notes),
                                 ("Gear 1", result.basic.gear1.notes), ("Gear 2", result.basic.gear2.notes),
                                 ("Gear 1 inspection", dims[0].notes), ("Gear 2 inspection", dims[1].notes)):
                for kind, note in labelled_notes(found):
                    (warnings if kind == "Warning" else notes).append(f"{label}: {note}")
            lines = [f"\u26a0 {w}" for w in warnings] + [f"\u2139 {n}" for n in notes]
            for label, data in (("Gear 1", result.basic.gear1), ("Gear 2", result.basic.gear2)):
                lines += [f"\u2139 {label}: {line}"
                          for line in data.lines(params.module, bool(params.helix_angle_deg))]
            lines += [f"\u2139 Mesh: {line}" for line in result.basic.mesh.lines()]
            if result.contact is not None:
                lines += [f"\u2139 Contact stress: {line}" for line in result.contact.lines()]
            if result.rating is not None:
                lines += [f"\u2139 Load capacity: {line}" for line in result.rating.lines()]
            lines += [f"\u2139 {line}" for line in model3d.herringbone_lines(params, result)]
            for label, gear in (("Gear 1", gear1), ("Gear 2", gear2)):
                if gear.fillet_info is not None:
                    lines += [f"\u2139 {label} fillet: {line}" for line in gear.fillet_info.lines(params.module)]
                if gear.root_strength is not None:
                    lines += [f"\u2139 {label} root strength: {line}"
                              for line in gear.root_strength.lines(params.module)]
                if gear.shape_accuracy is not None:
                    mark = "\u2139" if gear.shape_accuracy.met else "\u26a0"
                    lines += [f"{mark} {label} shape: {line}" for line in gear.shape_accuracy.lines()]
            if tool_files is not None:
                lines += [f"\u2139 {line}" for line in tool_files.lines()]
            self.warning_var.set("\n".join(lines))
            self.display_result_image(image_path)

        except Exception as exc:  # pragma: no cover - UI feedback
            messagebox.showerror("Calculation Error", f"An error occurred: {exc}")
            self.status_var.set(f"Run: Failed. {exc}")
            self.warning_var.set("")

    def _working_dir(self) -> str:
        return config_manager.resolve_working_directory(self.vars['working_directory'].get())

    def _ui_values(self) -> Dict[str, str]:
        """Current input values (without results and the working directory)."""
        # results, not inputs
        skip = {'working_directory', 'contact_ratio', 'contact_ratio_drawn', 'center_distance',
                'tip_shortening_k', 'overlap_ratio',
                *INSPECTION_RESULTS, *FLANK_LINE_VAR_KEYS}
        values = {key: var.get() for key, var in self.vars.items() if key not in skip}
        flank_lines = self.flank_line_inputs()
        if flank_lines:
            values['flank_line_modifications'] = flank_lines
        return values

    def open_working_directory(self) -> None:
        """Open the result folder in the system file browser."""
        working_dir = self._working_dir()
        os.makedirs(working_dir, exist_ok=True)
        try:
            if sys.platform.startswith('win'):
                os.startfile(working_dir)  # type: ignore[attr-defined]
            elif sys.platform == 'darwin':
                subprocess.Popen(['open', working_dir])
            else:
                subprocess.Popen(['xdg-open', working_dir])
        except OSError as exc:  # pragma: no cover - depends on the desktop
            messagebox.showerror("Open Folder", f"Could not open {working_dir}: {exc}")

    def display_result_image(self, img_path: str) -> None:
        """Show the generated preview image, if possible."""

        if not PIL_AVAILABLE:
            self.status_var.set("Run: OK. Install Pillow (pip install Pillow) for image preview.")
            return
        try:
            if os.path.exists(img_path):
                img = Image.open(img_path)
                img.thumbnail((PREVIEW_SIZE, PREVIEW_SIZE))
                self.result_image = ImageTk.PhotoImage(img)
                self.image_label.config(image=self.result_image)
            else:
                self.image_label.config(image=self.logo_image)
                self.status_var.set(f"Image not found: {img_path}")
        except Exception as exc:  # pragma: no cover - UI feedback
            self.status_var.set(f"Error displaying image: {exc}")

    def save_params_to_file(self, path: Optional[str] = None) -> None:
        """Save the current inputs to a parameter file chosen by the user."""

        if path is None:
            working_dir = self._working_dir()
            os.makedirs(working_dir, exist_ok=True)
            suggested = "FGPG_params.json"
            params = self._params_from_ui()
            if params is not None:
                suggested = f"FGPG_{output_naming.describe_parameters(params)}_params.json"
            path = filedialog.asksaveasfilename(
                title="Save parameters",
                initialdir=working_dir,
                initialfile=suggested,
                defaultextension=".json",
                filetypes=[("FGPG parameters", "*.json"), ("All files", "*.*")],
            )  # the dialog itself asks before overwriting an existing file
            if not path:
                return
        success, message = config_manager.save_params(path, self._ui_values())
        self.status_var.set(message)
        if not success:
            messagebox.showerror("Save Error", message)

    def load_params_from_file(self, path: Optional[str] = None) -> None:
        """Load inputs from a parameter file or from a result's .json record."""

        if path is None:
            path = filedialog.askopenfilename(
                title="Load parameters",
                initialdir=self._working_dir(),
                filetypes=[("FGPG parameters / results", "*.json *.dat"), ("All files", "*.*")],
            )
            if not path:
                return
        success, data_or_error = config_manager.load_params(path)
        if success and isinstance(data_or_error, dict):
            try:
                values = _ui_values_from_file(data_or_error, self.vars)
            except ValueError as error:
                success, data_or_error = False, f"{os.path.basename(path)}: {error}"
        if success and isinstance(data_or_error, dict):
            for key, value in self._default_inputs.items():
                if key in self.vars:
                    self.vars[key].set(value)
            for key, value in values.items():
                self.vars[key].set(value)
            self.set_flank_line_inputs(data_or_error.get(
                'flank_line_modifications', self.defaults.get('flank_line_modifications')))
            self._toggle_shaper_widgets()
            self._open_advanced_in_use()
            self.status_var.set(f"Loaded {os.path.basename(path)}")
        else:
            messagebox.showerror("Load Error", data_or_error)
            self.status_var.set(f"Load failed: {data_or_error}")
