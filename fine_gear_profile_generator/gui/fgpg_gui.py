"""Tkinter based user interface for the Fine Gear Profile Generator."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tkinter as tk
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk
from typing import Dict, List, Optional, Tuple

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

from .. import cad
from ..core import gear_core, inspection, model3d, segmentation
from ..core.bevel_blank import BACKLASH, BEVEL_OPTIONS, BevelGearPair, SpiralBevelPair, backlash_thickness
from ..core.cycloidal import CycloidalParameters
from ..core.models import (PAIR_OPTIONS, FlankLineModification, GearPairParameters, SkivingCutterParameters,
                           labelled_notes, parse_flank_lines, shape_tolerance)
from ..core.options import Option, is_blank, optional_float, options_of, parse_flag
from ..core.planetary import PlanetaryParameters
from ..core.rack import RackParameters
from ..io import dxf_exporter, image_exporter, step_exporter, tool_exporter, toolpath_exporter
from ..utils import config_manager, output_naming

# Every input of a gear, rack, set of gears, reducer or skiving cutter that the window shows, from its
# definition.  ``Option.section`` names the part of the window:
#   gear1, gear2                 the frames "1. Gear Spec" and "1.5. Mating Gear Spec"
#   gear1_more, gear2_more       their folded part "Tolerances, hob and profile modifications"
#   mating                       shown in frame 1.5 with the fillet method mating_optimized only
#   herringbone, rating, skiving, bevel_localisation, planetary_load, cycloid_load, cycloid_give    folded parts
#   shaper, bevel, rack, planetary, cycloid, graphics   frames of their own; ring: folded in that of the set
INPUTS = (*PAIR_OPTIONS, *BEVEL_OPTIONS, BACKLASH, *options_of(RackParameters), *options_of(PlanetaryParameters),
          *options_of(CycloidalParameters), *options_of(SkivingCutterParameters))
# These rows come first in their part, in this order; the others follow in the order of their definition.
FIRST_ROWS = ("module_m", "teeth_number_z", "pressure_angle_alpha", "offset_factor_x",
              "bevel_shaft_angle", "bevel_x2", "bevel_backlash", "bevel_edge_radius",
              "bevel_spiral_hand", "bevel_depth")


def section_inputs(section: str) -> List[Option]:
    """The inputs of one part of the window in the order of its rows: entries, lists, check boxes."""

    def place(one: Option) -> tuple:
        first = FIRST_ROWS.index(one.key) if one.key in FIRST_ROWS else len(FIRST_ROWS)
        return one.is_flag, bool(one.choices), first

    return sorted((one for one in INPUTS if one.section == section), key=place)


# On/off settings shown as check boxes ('on' / 'off' in the variables).
MODES = {"bevel": "the bevel gear pair (frame 1.6)", "rack": "the rack (frame 1.7)",
         "planetary": "the planetary set (frame 1.8)", "cycloid": "the cycloidal reducer (frame 1.9)"}
CHECKBOX_KEYS = ("dxf_reference", "dxf_sections", "step_output", "tool_shapes", *MODES,
                 *(one.key for one in INPUTS if one.is_flag))

# Flank line modifications of the 3D model (ISO 21771-1, 8.4, 8.5.2, 8.5.3;
# issue #43), one folded section per gear.  The values apply to both flanks
# ("both" in the parameter file, as ISO keys); per-flank values and a
# topographical modification (8.5.1) stay in the parameter file.
FLANK_LINE_OPTIONS = options_of(FlankLineModification)
FLANK_LINE_GEARS = ("gear1", "gear2", "ring")


def flank_line_key(gear: str, iso_key: str) -> str:
    """Input variable of one flank line field of ``gear`` (one of :data:`FLANK_LINE_GEARS`)."""
    return f"flank_line_{gear}_{iso_key}"


FLANK_LINE_VAR_KEYS = tuple(flank_line_key(g, one.key) for g in FLANK_LINE_GEARS for one in FLANK_LINE_OPTIONS)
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


SAME_AS_GEAR1 = next(one.text_for_none for one in PAIR_OPTIONS if one.key == 'root_fillet_method_2')

INSPECTION_FIELDS = [
    ("pin_diameter_1", "Pin/Ball Dia., gear 1", "[mm] (blank = ideal)"),
    ("pin_diameter_2", "Pin/Ball Dia., gear 2", "[mm] (blank = ideal)"),
]
INSPECTION_RESULTS = ('inspection_1', 'inspection_2')

PREVIEW_SIZE = 600  # pixels
REPORT_LINES = 10   # visible lines of the run report (it scrolls)
WARNING_COLOUR = "#b45309"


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
        # given in config.json or a loaded parameter file); see FLANK_LINE_OPTIONS.
        self.flank_line_file: Dict[str, object] = {}
        self.entries: Dict[str, ttk.Entry] = {}
        self.input_widgets: Dict[str, list] = {}  # of every input, by its key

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
        self.create_planetary_widgets(left_frame)
        self.create_cycloid_widgets(left_frame)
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

    def create_input(self, parent: ttk.Frame, row: int, one: Option, default_val: object) -> list:
        """Create the widgets of an input by its definition (entry, list or check box) and return them."""

        if not (one.is_flag or one.choices):
            widgets = self.create_entry(parent, row, one.key, one.label, default_val, one.unit)
        elif one.is_flag:
            var = self.vars[one.key] = tk.StringVar(value='on' if parse_flag(default_val) else 'off')
            widgets = [ttk.Checkbutton(parent, text=one.label, variable=var, onvalue='on', offvalue='off')]
            widgets[0].grid(row=row, column=0, columnspan=3, sticky="w", pady=2)
        else:
            shown = [one.text_for_none] if one.default is None else []
            var = self.vars[one.key] = tk.StringVar(value=default_val or one.default or one.text_for_none)
            widgets = [ttk.Label(parent, text=f"{one.label} ="),
                       ttk.Combobox(parent, textvariable=var, values=shown + list(one.choices), state="readonly",
                                    width=8 if one.section == 'mating' else 15)]
            widgets[0].grid(row=row, column=0, sticky="w", pady=2)
            widgets[1].grid(row=row, column=1, columnspan=1 if one.unit else 2, sticky="w", padx=5)
            if one.unit:
                widgets.append(ttk.Label(parent, text=one.unit))
                widgets[2].grid(row=row, column=2, sticky="w")
        self.input_widgets[one.key] = widgets
        return widgets

    def create_inputs(self, parent: ttk.Frame, row: int, section: str) -> int:
        """Create the inputs of one part of the window from ``row`` on; returns the next free row."""

        for one in section_inputs(section):
            self.create_input(parent, row, one, self.defaults.get(one.key))
            row += 1
        return row

    def create_spec_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets that capture the first gear's specification."""

        frame = ttk.LabelFrame(parent, text="1. Gear Spec (Gear 1)", padding="10")
        frame.grid(row=0, column=0, sticky="ew", pady=5)
        row = self.create_inputs(frame, 0, 'gear1')
        self.input_widgets['root_fillet_method'][1].bind("<<ComboboxSelected>>", self._toggle_shaper_widgets)

        self.advanced_sections = []
        self.flank_line_notes: Dict[str, tk.StringVar] = {}
        row = self._add_input_section(frame, row, 'gear1_more', "Tolerances, hob and profile modifications")
        row = self._add_flank_line_section(frame, row, "gear1")
        self._add_input_section(frame, row, 'herringbone', "Herringbone, 3D")

    def _add_input_section(self, frame: ttk.Frame, row: int, section: str, title: str) -> int:
        """A folded part of ``frame`` with the inputs of ``section``; returns the next free row."""

        inputs = section_inputs(section)
        end = self.create_inputs(frame, row + 1, section)
        self._add_folded_section(frame, row, title, [one.key for one in inputs],
                                 [widget for one in inputs for widget in self.input_widgets[one.key]])
        return end

    def _add_folded_section(self, frame: ttk.Frame, row: int, title: str, keys: List[str], widgets: list) -> None:
        """A button in ``row`` that folds and unfolds ``widgets``, already in the grid (folded at start)."""

        button = ttk.Button(frame, style="Toolbutton")
        button.grid(row=row, column=0, columnspan=3, sticky="w", pady=(6, 2))
        section = {'title': title, 'button': button, 'widgets': widgets, 'keys': keys, 'open': True}
        button.configure(command=lambda: self.set_advanced_open(section, not section['open']))
        self.advanced_sections.append(section)
        self.set_advanced_open(section, False)

    def _add_flank_line_section(self, frame: ttk.Frame, row: int, gear: str) -> int:
        """Folded section of the flank line modifications of ``gear`` (both flanks); returns the next free row."""

        keys, widgets, end = [], [], row + 1
        for one in FLANK_LINE_OPTIONS:
            keys.append(flank_line_key(gear, one.key))
            widgets += self.create_entry(frame, end, keys[-1], one.label, None, one.unit)
            end += 1
        note = self.flank_line_notes[gear] = tk.StringVar(value="")
        label = ttk.Label(frame, textvariable=note, wraplength=320, foreground="gray25")
        label.grid(row=end, column=0, columnspan=3, sticky="w", pady=2)
        suffix = {"gear1": "", "gear2": " (gear 2)", "ring": " (ring)"}[gear]
        self._add_folded_section(frame, row, f"Flank line modifications, 3D{suffix}", keys, widgets + [label])
        return end + 1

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
            for one in FLANK_LINE_OPTIONS:
                var_key = flank_line_key(gear, one.key)
                value = shown.get(one.key)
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
            both = {one.key: self.vars[flank_line_key(gear, one.key)].get().strip() for one in FLANK_LINE_OPTIONS}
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
        places = {one.key for one in INPUTS if one.place}
        for key in section['keys']:
            text = self.vars[key].get().strip()
            if key in CHECKBOX_KEYS:
                if text == 'on':
                    return True
                continue
            if text != str(defaults.get(key, text)).strip():
                return True
            if not text or key in places:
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
                    flank_line_key(gear, FLANK_LINE_OPTIONS[0].key) in section['keys']
                    for gear in self.flank_line_file):
                self.set_advanced_open(section, True)

    def create_shaper_cutter_widgets(self, parent: ttk.Frame) -> None:
        """Create widgets for shaper cutter parameters."""
        self.shaper_frame = ttk.LabelFrame(parent, text="1.2. Shaper Cutter Spec", padding="10")
        # Grid placement is handled by _toggle_shaper_widgets

        shaper_defaults = config_manager.get_shaper_defaults(self.config_data)
        for row, one in enumerate(section_inputs('shaper')):
            self.create_input(self.shaper_frame, row, one,
                              shaper_defaults[one.key.removeprefix(config_manager.SHAPER_PREFIX)])

    def _toggle_shaper_widgets(self, event=None) -> None:
        """Show or hide the shaper cutter widgets based on the selected fillet method."""
        methods = {self.vars['root_fillet_method'].get(), self.vars['root_fillet_method_2'].get()}
        if 'shaper_trochoid' in methods:
            self.shaper_frame.grid(row=1, column=0, sticky="ew", pady=5)
        else:
            self.shaper_frame.grid_remove()
        if 'rack_fillet_method' in self.vars:
            methods.add(self.vars['rack_fillet_method'].get())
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
        row = self.create_inputs(frame, 0, 'gear2')
        self.input_widgets['root_fillet_method_2'][1].bind("<<ComboboxSelected>>", self._toggle_shaper_widgets)
        # The mating-optimised fillet and the end mill it has to fit (issue #41): shown only
        # when that method is selected for either gear or for the rack.
        self.mating_rows = []
        for one in [one for one in INPUTS if one.section == 'mating']:
            self.mating_rows.append((row, self.create_input(frame, row, one, self.defaults.get(one.key))))
            row += 1
        row = self._add_input_section(frame, row, 'gear2_more', "Tolerances, hob and profile modifications (gear 2)")
        row = self._add_flank_line_section(frame, row, "gear2")
        # ISO 6336 load capacity (issue #44): pair inputs, all blank by default.
        self._add_input_section(frame, row, 'rating', "Load capacity, ISO 6336 (reference values)")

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
        row = self.create_inputs(frame, 2, 'bevel')
        self._add_input_section(frame, row, 'bevel_localisation', "Contact localisation (spiral bevel)")

    def _bevel_pair_from_ui(self):
        """The bevel pair of the inputs (``BevelGearPair``, or ``SpiralBevelPair`` with a spiral angle)."""

        def text(key: str) -> str:
            return self.vars[key].get().strip()

        values = dict(
            teeth1=int(text('teeth_number_z')), teeth2=int(text('teeth_number_z2')),
            module=float(text('module_m')), face_width=float(text('face_width') or 0),
            pressure_angle_deg=float(text('pressure_angle_alpha')),
            addendum_factor=float(text('addendum_factor_a')), dedendum_factor=float(text('dedendum_factor_d')),
            profile_shift1=float(text('offset_factor_x')),
            **{one.name_of_field: self._input_value(one) for one in options_of(BevelGearPair)},
        )
        backlash = self._input_value(BACKLASH)
        if backlash:
            values.update(backlash_thickness(backlash, values['pressure_angle_deg']))
        if not values['face_width'] > 0:
            raise ValueError("a bevel gear pair needs a face width (frame 1).")
        spiral = {one.name_of_field: self._input_value(one) for one in options_of(SpiralBevelPair)}
        if is_blank(text('bevel_spiral_angle')):
            if any(spiral[one.name_of_field] for one in section_inputs('bevel_localisation')):
                raise ValueError("contact localisation (crowning, bias) is for spiral bevel gears: "
                                 "give a spiral angle.")
            if text('bevel_cutter_radius') or text('bevel_blade_groups'):
                raise ValueError("the cutter radius and the blade groups are for spiral bevel gears: "
                                 "give a spiral angle, or leave them blank for a straight bevel pair.")
            # Straight bevel gears always have tapered depth; the choice is for spiral ones.
            return BevelGearPair(**values)
        if spiral['cutting'] != 'face_hobbing':
            del spiral['blade_groups']
        return SpiralBevelPair(**values, **spiral)

    def _run_bevel(self, step_tolerance: float = 0.0) -> None:
        """Run with the bevel pair on: report, drawing, preview and (on request) STEP."""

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
            unused = [one.name for one in options_of(SpiralBevelPair)
                      if one.choices and self._input_value(one) != one.default]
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
                              "gear 1), the allowance of a mating-optimised fillet and gear 2's flank line "
                              "modifications; the other values of gear 2 are not used.",
                  wraplength=320, foreground="gray25").grid(row=1, column=0, columnspan=3, sticky="w")
        self.create_inputs(frame, 2, 'rack')
        self.input_widgets['rack_fillet_method'][1].bind("<<ComboboxSelected>>", self._toggle_shaper_widgets)

    def _run_rack(self, params: GearPairParameters, step_tolerance: float = 0.0) -> None:
        """Run with the rack on: gear 1 and the rack, report, drawings, preview and (on request) STEP."""

        from ..core import rack as racks
        from ..io import rack_exporter

        try:
            rack = config_manager.rack_parameters(self._texts(options_of(RackParameters)))
            pin_diameter = self._pin_diameters_from_ui()[0]
            skiving = (config_manager.skiving_parameters(self._texts(options_of(SkivingCutterParameters)))
                       if parse_flag(self.vars['tool_shapes'].get()) else None)
        except ValueError as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        working_dir = self._working_dir()
        step = parse_flag(self.vars['step_output'].get())
        notes = []
        if parse_flag(self.vars['dxf_sections'].get()):
            notes.append("Not made for a rack: helical sections.")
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
                pin_diameter=pin_diameter, tools=skiving)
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
        saved = (".png .dxf _rack.dxf .txt" + (" .step" if 'step' in paths else "")
                 + (" _gear1_*.dxf _tools.txt" if 'tools' in paths else ""))
        self.status_var.set(f"Run: {run_state} (rack and pinion). Saved {base} ({saved} .json)")
        lines = [f"\u26a0 {line}" if line.startswith("Warning") else f"\u2139 {line}" for line in report.splitlines()]
        lines.sort(key=lambda line: not line.startswith("\u26a0"))  # the warnings first, the rest in its order
        self.warning_var.set("\n".join(lines + [f"\u2139 {n}" for n in notes]))
        self.display_result_image(paths['png'])

    def _create_mode_frame(self, parent: ttk.Frame, row: int, mode: str, title: str, text: str, note: str,
                           section: str) -> Tuple[ttk.Frame, int]:
        """A frame that switches a kind of gearing on, with a note and its inputs; returns it and its next free row."""

        frame = ttk.LabelFrame(parent, text=title, padding="10")
        frame.grid(row=row, column=0, sticky="ew", pady=5)
        var = self.vars[mode] = tk.StringVar(value='on' if parse_flag(self.defaults.get(mode)) else 'off')
        ttk.Checkbutton(frame, text=text, variable=var, onvalue='on', offvalue='off').grid(
            row=0, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Label(frame, text=note, wraplength=320, foreground="gray25").grid(row=1, column=0, columnspan=3, sticky="w")
        return frame, self.create_inputs(frame, 2, section)

    def create_planetary_widgets(self, parent: ttk.Frame) -> None:
        """Planetary set (core.planetary): on/off, planets, and the ring, folded."""

        frame, row = self._create_mode_frame(
            parent, 5, 'planetary', "1.8. Planetary Set", "Planetary set (Run makes it instead of the pair)",
            "Gear 1 is the sun and gear 2 the planet, with the inputs of frames 1 and 1.5; the ring's profile shift "
            "follows from their centre distance. Blank values of the ring are those of the sun; its root is cut by a "
            "shaper cutter unless given.", 'planetary')
        row = self._add_input_section(frame, row, 'planetary_load', "Load, with the torque T1 of the sun (frame 1)")
        row = self._add_input_section(frame, row, 'ring', "Ring")
        self._add_flank_line_section(frame, row, "ring")

    def create_cycloid_widgets(self, parent: ttk.Frame) -> None:
        """Cycloidal reducer (core.cycloidal): on/off and its inputs."""

        frame, row = self._create_mode_frame(
            parent, 6, 'cycloid', "1.9. Cycloidal Reducer", "Cycloidal reducer (Run makes it instead of the gears)",
            "Uses only the values of this frame and the shape tolerance of frame 2. The ratio is the number of ring pins "
            "less one.", 'cycloid')
        row = self._add_input_section(frame, row, 'cycloid_load', "Load: contact pressure, sharing, profile without play")
        self._add_input_section(frame, row, 'cycloid_give', "Tolerances, and the elasticity of the whole reducer")

    def _step_wanted(self, width: bool, notes: List[str]) -> bool:
        """Whether STEP files are asked for and can be made; adds the reason to ``notes`` when they cannot."""

        if not parse_flag(self.vars['step_output'].get()):
            return False
        reason = ("" if width else "The solids need the face width.") if step_exporter.available() else cad.INSTALL_HINT
        if reason:
            notes.append(f"STEP: no STEP file was written. {reason}")
        return not reason

    def _left_out(self, what: str) -> List[str]:
        """Notes for the outputs that are ticked but not made for ``what``."""

        return [f"Not made for {what}: {name}." for key, name in (('dxf_sections', "helical sections"),
                                                                  ('tool_shapes', "tool shapes"))
                if parse_flag(self.vars[key].get())]

    def _show_run(self, base: str, what: str, report: str, paths: Dict[str, object], warnings: List[str],
                  notes: List[str]) -> None:
        """Status, report and preview of a finished planetary set or cycloidal reducer."""

        self.last_output_base = base
        run_state = "Interference, see the warnings" if any("nterference" in w for w in warnings) else "OK"
        dxfs = [os.path.basename(path)[len(base):] for path in paths.values()
                if isinstance(path, str) and path.endswith('.dxf')]
        saved = " ".join([".png", *dxfs, ".txt"] + ([".step"] if 'step' in paths else []))
        self.status_var.set(f"Run: {run_state} ({what}). Saved {base} ({saved} .json)")
        lines = [f"\u26a0 {line}" if line.startswith("Warning") else f"\u2139 {line}" for line in report.splitlines()]
        lines.sort(key=lambda line: not line.startswith("\u26a0"))  # the warnings first, the rest in its order
        self.warning_var.set("\n".join(lines + [f"\u2139 {n}" for n in notes]))
        self.display_result_image(paths['png'])

    def _clear_results(self) -> None:
        for key in ('contact_ratio', 'contact_ratio_drawn', 'center_distance', 'tip_shortening_k', 'overlap_ratio',
                    *INSPECTION_RESULTS):
            self.vars[key].set("--")

    def _run_planetary(self, params: GearPairParameters, step_tolerance: float = 0.0) -> None:
        """Run with the planetary set on."""

        from ..core import planetary
        from ..io import planetary_exporter

        try:
            asked = config_manager.planetary_parameters(self._texts(options_of(PlanetaryParameters)))
            pins = self._pin_diameters_from_ui()
            params = replace(params, shaper_cutter=config_manager.build_shaper_cutter_parameters(
                {one.key.removeprefix(config_manager.SHAPER_PREFIX): self._given(one)
                 for one in config_manager.CUTTER_OPTIONS}))  # the ring can be cut by one
        except ValueError as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        working_dir, notes = self._working_dir(), self._left_out("a planetary set")
        try:
            made = planetary.make_set(params, asked)
            step = self._step_wanted(all(made.side(part)[0].gear_face_width(made.side(part)[1]) > 0
                                         for part in planetary.PARTS), notes)
            base = output_naming.free_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_planetary(params, made.teeth[2], asked.planets)))
            report, paths = planetary_exporter.write_set(
                made, working_dir, base, self._ui_values(), step=step,
                dxf_reference=parse_flag(self.vars['dxf_reference'].get()), step_tolerance=step_tolerance,
                pin_diameters=pins)
        except Exception as exc:  # pragma: no cover - UI feedback
            self._failed(exc)
            return
        meshes = (made.sun_mesh.analysis, made.ring_mesh.analysis)
        self._clear_results()
        for key, attr in (('contact_ratio', 'contact_ratio'), ('contact_ratio_drawn', 'contact_ratio_drawn'),
                          ('overlap_ratio', 'overlap_ratio')):
            values = [getattr(mesh, attr) for mesh in meshes]
            if None not in values:
                self.vars[key].set(" / ".join(f"{value:.4f}" for value in values) + " (sun / ring)")
        self.vars['center_distance'].set(f"{made.centre_distance:.4f} mm")
        for key, part in zip(INSPECTION_RESULTS, ("sun", "planet"), strict=True):
            self.vars[key].set("\n".join(planetary.set_inspection(made, pins)[part].summary_lines(part.capitalize())))
        warnings = made.warnings + [text for kind, text in planetary.notes_of(made) if kind == "Warning"]
        self._show_run(base, "planetary set", report, paths, warnings, notes)

    def _run_cycloid(self) -> None:
        """Run with the cycloidal reducer on."""

        from ..core import cycloidal
        from ..io import cycloidal_exporter

        try:
            asked = config_manager.cycloidal_parameters(self._texts(options_of(CycloidalParameters)))
            tolerance = shape_tolerance(self.vars['shape_tolerance'].get())
        except ValueError as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return
        working_dir, notes = self._working_dir(), self._left_out("a cycloidal reducer")
        step = self._step_wanted(asked.disc_width > 0, notes)
        try:
            drive = cycloidal.make_drive(asked, tolerance)
            base = output_naming.free_basename(working_dir, output_naming.timed_stem(
                output_naming.describe_cycloidal(asked)))
            report, paths = cycloidal_exporter.write_drive(
                drive, working_dir, base, self._ui_values(), step=step,
                dxf_reference=parse_flag(self.vars['dxf_reference'].get()))
        except Exception as exc:  # pragma: no cover - UI feedback
            self._failed(exc)
            return
        self._clear_results()
        self._show_run(base, "cycloidal reducer", report, paths, drive.warnings, notes)

    def _failed(self, exc: Exception) -> None:
        messagebox.showerror("Calculation Error", f"An error occurred: {exc}")
        self.status_var.set(f"Run: Failed. {exc}")
        self.warning_var.set("")

    def create_analysis_widgets(self, parent: ttk.Frame) -> None:
        """Create static fields for presenting calculation results."""

        frame = ttk.LabelFrame(parent, text="Analysis", padding="10")
        frame.grid(row=7, column=0, sticky="ew", pady=5)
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
        frame.grid(row=8, column=0, sticky="ew", pady=5)
        row = self.create_inputs(frame, 0, 'graphics')

        # Output options (the CLI's --dxf-reference, --dxf-sections, --step and --tool-shapes).
        options = (
            ('dxf_reference', "DXF Reference Layer (pitch circles, centres)"),
            ('dxf_sections', "DXF Helical Sections (<name>_sections.dxf)"),
            ('step_output', "STEP 3D Solids (<name>.step, needs face width and the 3D layer)"),
            ('tool_shapes', "Tool Shapes (hob, shaper, ball R, skiving; DXF, with STEP 3D also STEP)"),
        )
        for key, text in options:
            var = tk.StringVar(value='on' if parse_flag(self.defaults.get(key)) else 'off')
            self.vars[key] = var
            ttk.Checkbutton(frame, text=text, variable=var, onvalue='on', offvalue='off').grid(
                row=row, column=0, columnspan=3, sticky="w", pady=2)
            row += 1
        default_val = self.defaults.get('step_tolerance')  # as the CLI's --step-tolerance
        self.create_entry(frame, row, 'step_tolerance', "STEP Tolerance", default_val,
                          "[mm] (blank or 0 = full model)")
        self._add_input_section(frame, row + 1, 'skiving', "Skiving cutter of the tool shapes")

    def _step_tolerance_from_ui(self) -> float:
        """The STEP tolerance (mm); 0, the full model, for a blank field or without STEP output."""

        if not parse_flag(self.vars['step_output'].get()):
            return 0.0
        tolerance = optional_float(self.vars['step_tolerance'].get()) or 0.0
        step_exporter.check_tolerance(tolerance)
        return tolerance

    def create_inspection_widgets(self, parent: ttk.Frame) -> None:
        """Pin diameters and the inspection dimensions (span W, over/between pins M)."""

        frame = ttk.LabelFrame(parent, text="3. Inspection Dimensions", padding="10")
        frame.grid(row=9, column=0, sticky="ew", pady=5)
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

    def _given(self, one: Option) -> object:
        """What the window holds for an input; one that it does not show has its default."""

        if one.key == 'flank_line_modifications':
            return self.flank_line_inputs()
        return self.vars[one.key].get() if one.key in self.vars else self.defaults.get(one.key, one.default)

    def _input_value(self, one: Option) -> object:
        return one.value_from(self._given(one))

    def _texts(self, options) -> Dict[str, str]:
        return {one.key: self.vars[one.key].get() for one in options}

    def _params_from_ui(self) -> Optional[GearPairParameters]:
        """Parse UI fields into a ``GearPairParameters`` instance."""

        try:
            return GearPairParameters.from_options(self._given)
        except (ValueError, KeyError) as error:
            messagebox.showerror("Input Error", f"Invalid or missing input value: {error}")
            return None

    def run_calculation(self) -> None:
        """Execute the gear generation engine with the current inputs.

        The Run button is disabled and the status reads "Calculating..." while
        the pair is generated (a shaper or mating-optimised fillet takes a few
        seconds), so a second click is not queued.
        """

        modes = [mode for mode in MODES if parse_flag(self.vars[mode].get())]
        if len(modes) > 1:
            messagebox.showerror("Input Error", f"Both {' and '.join(MODES[mode] for mode in modes)} are ticked: choose "
                                                "one of them.")
            return
        mode = modes[0] if modes else ''
        params = None if mode in ('bevel', 'cycloid') else self._params_from_ui()
        if mode not in ('bevel', 'cycloid') and not params:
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
            if mode == 'bevel':
                self._run_bevel(step_tolerance)
            elif mode == 'rack':
                self._run_rack(params, step_tolerance)
            elif mode == 'planetary':
                self._run_planetary(params, step_tolerance)
            elif mode == 'cycloid':
                self._run_cycloid()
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
            skiving = (config_manager.skiving_parameters(self._texts(options_of(SkivingCutterParameters)))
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
