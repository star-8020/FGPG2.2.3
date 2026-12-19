# Fine Gear Profile Generator (FGPG) 2.2.3

FGPG generates precise 2D tooth profiles of spur and helical gear pairs, external and internal
(helical gears are drawn in the transverse section, see "Helical gears"), and exports
them as DXF (CAD) and PNG (preview). Each tooth is assembled from exact primitives: involute flanks and root fillets as fit-point SPLINEs, and the tip and root
circles as ARCs.

The root fillet can be generated in three ways, chosen per gear:

| Method | Model | When to use |
|---|---|---|
| `rack_trochoid` (default) | Fillet cut by a rack / hob with tip radius `c·m` | Hobbed gears |
| `shaper_trochoid` | Fillet cut by a pinion-type shaper cutter with `n0` teeth (gear–gear generation, Lian 2006) | Shaped external and internal gears, spur and helical (a ring needs a cutter with fewer teeth than the ring; see "Internal gears" below) |
| `mating_optimized` | Largest circular-arc fillet that clears the mating tooth over the whole mesh (see "Mating-optimised fillet") | Moulded, sintered, EDM-cut or ground-to-profile gears, external and internal pairs, spur and helical; highest root strength |

For every method FGPG also reports the root strength factor `Y_F·Y_S` (see "Root strength"),
the contact ratio, the mesh and assembly checks and the inspection dimensions.

---

## Getting started

### Windows (easiest)

1. Download the repository (green **Code** button → *Download ZIP*) and unzip it, or `git clone` it.
2. Double-click **`install_windows.bat`** (once). It
   - looks for the newest installed Python 3.12 or newer and uses it. If none is found, it
     installs Python 3.15 with `winget` (or 3.14 if 3.15 is not available). If it finds 3.12,
     3.13 or 3.14, it keeps that version and only offers 3.15 as an optional upgrade,
   - creates a private environment in `.venv` and installs the packages,
   - runs a quick test generation into `result/`.
3. Double-click **`run_fgpg.bat`** to start the GUI.

### Any OS (manual)

Requirements: **Python 3.12 or newer** (CI tests 3.12, 3.14 and 3.15) and the packages in `fine_gear_profile_generator/requirements.txt`. Tkinter is needed
only for the GUI.

```bash
python -m venv .venv
.venv/bin/pip install -r fine_gear_profile_generator/requirements.txt   # Windows: .venv\Scripts\pip
```

Or install the package itself from the repository root (`pyproject.toml`), which also gives the
`fgpg` command (the same as `python -m fine_gear_profile_generator.main`). Install it editable
(`-e`), so that it keeps reading `config.json` from the repository. `[dev]` adds pytest,
pytest-xdist and ruff:

```bash
.venv/bin/pip install -e ".[dev]"
.venv/bin/fgpg --headless
.venv/bin/python -m pytest -q -n auto    # tests in parallel (pytest-xdist)
.venv/bin/ruff check .
```

Run everything from the repository root (the folder that holds `config.json`).

**GUI**

```bash
python -m fine_gear_profile_generator.main
```

**Headless** (no display or Tk needed)

```bash
python -m fine_gear_profile_generator.main --headless
python -m fine_gear_profile_generator.main --headless --fillet-method shaper_trochoid --cutter-teeth 30 --output-dir out
python -m fine_gear_profile_generator.main --headless --tip-shortening    # see "Tip shortening" below
python -m fine_gear_profile_generator.main --headless --params result/FGPG_..._params.json
python -m fine_gear_profile_generator.main --headless --params result/FGPG_...json --z1 21 --x1 0.3
python -m fine_gear_profile_generator.main --headless --module 1.5 --z1 13 --z2 -41
python -m fine_gear_profile_generator.main --headless --center-distance 27.5   # see "Given centre distance"
python -m fine_gear_profile_generator.main --headless --addendum-2 0.8 --dedendum-2 1.4   # see "Basic rack of gear 2"
python -m fine_gear_profile_generator.main --headless --thickness-upper -0.05 --thickness-lower -0.12   # see "Tooth thickness limits"
```

Without `--params` a headless run uses the defaults in `config.json`. `--params FILE` reads the
same files as the GUI's **Load**: a saved parameter file, an old `Inputs.dat` or a result
`.json`, so a result can be run again headless (the run record of the new run holds the same
inputs and results). Values the file does not hold come from `config.json`. The other options
override the file: `--module`, `--z1`, `--z2`, `--x1`, `--x2`, `--center-distance`,
`--addendum-2`, `--dedendum-2`, `--hob-edge-2`, `--tooth-edge-2`, `--thickness-upper`,
`--thickness-lower`, `--thickness-upper-2`, `--thickness-lower-2`, `--pressure-angle`,
`--backlash`, `--addendum`, `--dedendum`, `--hob-edge`, `--tooth-edge`, `--mating-allowance`,
`--fillet-method-2`, `--cutter-tip-radius`, `--cutter-protuberance`, `--cutter-shift`, `--fillet-method`,
`--cutter-teeth`, `--tip-shortening`, `--pin-diameter`, `--pin-diameter-2`, `--dxf-reference`,
`--dxf-sections`, `--speed`, `--profile-slope`, `--profile-crowning`, `--profile-crowning-diameter` (and `-2`),
`--face-width-2`, `--axial-offset`, `--bore`, `--bore-2`, `--rim-diameter`. A pin diameter
saved in the file is used unless `--pin-diameter`/`--pin-diameter-2` is given, and headless
run records now store the pin diameters too.

### Output files

Every run writes three files with the same, unique base name that holds the main gear data
and a time stamp:

```
FGPG_m2_z21x0.2_z36x0_rack_20261109-153012.png    preview
FGPG_m2_z21x0.2_z36x0_rack_20261109-153012.dxf    CAD geometry (mm)
FGPG_m2_z21x0.2_z36x0_rack_20261109-153012.json   inputs + results of this run
```

Pattern: `FGPG_m<module>_z<z1>x<x1>_z<z2>x<x2>_<rack | shaper-n<n0>>_<date-time>`. Earlier
results are never overwritten. If two runs fall in the same second, `_2`, `_3` … is
appended. Headless runs can choose the name with `--name`.

The DXF holds each gear on its own layer, so either can be hidden, locked or recoloured in CAD:
`GEAR_1` (blue) and `GEAR_2` (red); the entities take the layer colour. Each gear is one closed
chain of splines and arcs (every entity end meets the next one within 1e-6 mm). Headless
`--dxf-reference` adds a grey `REFERENCE` layer with the operating pitch circles, the two gear
centres and the line of centres. `tests/test_dxf_layers.py` reads the files back with ezdxf.

For a helical pair, headless `--dxf-sections` also writes `<name>_sections.dxf` with the
transverse, normal and axial sections of one tooth space of each gear (ISO 21771-1, Annex E):
every point of the drawn transverse outline is carried along its own helix (reduced lead
`p_z2 = r / tan β`) into the axial plane (E.3: axial position `p_z2·φ`) and into the plane normal
to the reference helix (E.14 to E.17), both through the space centre line. The three sections lie
on top of each other with the space centre line vertical, on the layers `TRANSVERSE_n` (grey),
`NORMAL_n` (cyan) and `AXIAL_n` (yellow) of gear `n`; gear 2 is to the right of gear 1. Use them to
check a cutter, an EDM electrode or a measurement in those planes. The axial section is mirrored
for a left-hand helix; the normal section does not depend on the hand. For a spur pair a note says
that no section file is written. `tests/test_projection.py` checks that the normal section of an
involute helicoid at the reference helix has the normal pressure angle `α_n` and that the axial
space width is `e_t / tan β`.

In the GUI:
- **Load** opens a parameter file or any result `.json`, so a result's inputs can be
  restored. Old `Inputs.dat` files also load. Inputs that the file does not hold go back to
  the `config.json` defaults (as in a headless run with `--params`).
- **Save** asks for a file name and suggests one from the gear data.
- **Open Folder** shows the result folder.
- **Run** reads "Calculating..." and is greyed out until the pair is drawn (a shaper or
  mating-optimised fillet takes a few seconds).
- The input panel scrolls (scroll bar or mouse wheel) when it is taller than the screen.

A relative working directory is resolved against the repository root, for both GUI and
headless runs.

**Tests**

```bash
pip install pytest
python -m pytest            # GUI tests are skipped when no display is available
xvfb-run -a python -m pytest   # Linux without a desktop: include the GUI tests
```

CI runs the tests on Linux (Python 3.12, 3.14 and 3.15, including the real Tk GUI under
Xvfb). It also runs `install_windows.bat` on a Windows runner.

`tests/test_regression.py` pins everything FGPG reports for sixteen representative pairs
(the default pair, rack undercut, mating-optimised and shaper fillets, internal pairs,
25° with tip shortening, and helical pairs with each fillet method and an internal helical
pair): the tooth outline, tip and root radii, involute range, contact
ratios, warnings, inspection dimensions, `Y_F`·`Y_S` of every fillet and the mating-optimised
fillet report (for helical pairs also the overlap ratio and the transverse module and pressure
angle). The values are in
`tests/data/regression_baseline.json` and must match to 1e-7 mm. When a change to the
results is intended, rewrite the file and commit it with the change:

```bash
python -m fine_gear_profile_generator.tests.test_regression --update
```

---

## Configuration (`config.json`)

`defaults` holds the gear parameters (module, teeth, pressure angle, profile shift, backlash,
addendum/dedendum factors, hob edge radius `c`, tip edge radius `e`, mating gear, segment
counts, working directory) and `root_fillet_method` (`rack_trochoid`, `shaper_trochoid` or
`mating_optimized`, see "Mating-optimised fillet"; `mating_allowance` is that method's
centre distance allowance in x m). Gear 2 can use its own method with
`root_fillet_method_2` (`null` = same as gear 1). In the GUI it is the *Fillet Method*
field of the mating gear.

Lengths in `defaults` are factors of the module `m`, except the module itself and the centre
position `x_0`, `y_0` (mm). Backlash is shared by both gears; addendum, dedendum, `c` and `e`
are too, unless gear 2 has its own basic rack (see "Basic rack of gear 2").

Allowed ranges (checked in the GUI, the headless run and parameter files; a value outside them
stops the run with a message that names the field):

- module `m` > 0 and pressure angle 0° < α < 90°;
- addendum `a` > 0 and dedendum `d` > 0;
- backlash `b`, hob edge radius `c` and tip edge radius `e` ≥ 0 (0 means no backlash or a sharp corner);
- teeth: a whole number with |z| ≥ 3 (negative for an internal gear);
- segment counts ≥ 2 (15 or more is recommended);
- helix angle 0° ≤ β < 45° (`helix_angle_beta`, 0 = spur gear), hand `right` or `left`
  (`helix_hand`, the hand of gear 1; gear 2 has the opposite hand) and face width ≥ 0
  (`face_width` in mm, used for the overlap ratio and the contact lines; 0 = not given);
- speed `speed_n1` ≥ 0 rpm (0 = not given), used only for the velocities in the basic data.

### Given centre distance

`center_distance_aw` (mm; GUI: *Centre Distance, a_w* under the mating gear; headless:
`--center-distance`) sets the centre distance instead of the profile shift of gear 2
(ISO 21771-1, 5.3.4). The sum of the shifts follows from
`cos αw = a_d·cos α / a_w` and `x1 + x2 = (z1 + z2)(inv αw − inv α) / (2 tan α)`, with
`a_d = m (z1 + z2) / 2`; gear 2 gets `x2 = (x1 + x2) − x1`, and the `x2` field is not used.
For a ring gear the signed convention applies (`z2 < 0`, `a_w` entered as a positive value).
For helical gears the transverse values are used (`m_t`, `α_t`, `αwt`) and the shifts stay
normal values: `x1 + x2 = (z1 + z2)(inv αwt − inv αt) / (2 tan αn)`.

Leave the field blank (`null` in `config.json`, the default) to use `x2` as given. The derived
`x2` is shown next to the centre distance in the GUI, in the headless output and as
`x2_from_center_distance` in the run record. Example: the default pair z = 18 / 36, x1 = 0.2
at a_w = 27.5 mm gives x2 = 0.3329. A centre distance at or below `a_d·cos α` is refused.

### Basic rack of gear 2

Each gear can be cut with its own basic rack (ISO 21771-1, 9.2). `addendum_factor_a2`,
`dedendum_factor_d2`, `hob_edge_radius_c2` and `tooth_edge_radius_e2` (GUI: *Addendum Factor, a2*
and the three fields below it under the mating gear; headless: `--addendum-2`, `--dedendum-2`,
`--hob-edge-2`, `--tooth-edge-2`) are the factors of gear 2. A blank field (`null` in
`config.json`, the default) uses the gear 1 value, so results do not change until a value is
given. The module, pressure angle and backlash stay shared, since the two gears must mesh.
The same ranges apply as for gear 1. For a helical pair they are normal values, like the
others.

Every result follows the gear's own rack: tip and root circles, tip clearances
(gear 1 tip over gear 2 root `(d2 − a1) m` and the other way `(d1 − a2) m` for a pair
without profile shift), contact ratio, interference and assembly checks, the fillets and
`Y_F·Y_S`, and the inspection dimensions. Example: a shorter gear 2 tooth `a2 = 0.8` with a
deeper root `d2 = 1.4` on the default pair leaves gear 1 drawn the same.

### Tip shortening

`tip_shortening` (default `false`; GUI: *Tip Shortening* box under the mating gear; headless:
`--tip-shortening` / `--no-tip-shortening`) shortens both tips of a profile-shifted external pair.

Profile shift moves the gears apart by `y·m` but lengthens each tip by `x·m`. When
`x1 + x2 > y`, a tip comes closer to the mating root than the nominal clearance `(d − a)·m`
(0.25·m for the default factors). With the option on, both tips are reduced by `k·m`, with
`k = x1 + x2 − y`, which restores that clearance (KHK Gear Technical Reference, table 4.3;
ISO 21771). The contact ratio then uses the shortened tips. `k` is 0 when `x1 + x2 = 0` and is
never negative, so a pair without profile shift is unchanged. Internal pairs are not shortened.

The value of `k` is shown in the GUI analysis panel, in the headless output and as
`tip_shortening_k` in the run record. Example: z = 12 / 24 with x = 0.6 / 0.36 (KHK table 4.3)
gives k = 0.1267, tip diameters 44.840 / 79.400 mm at m = 3, and a contact ratio of 1.2021
instead of 1.3478. The default pair z = 18 / 36 with x = 0.2 / 0 gives k = 0.0052.

Without the option, the same tips can be had by entering an addendum factor of `a = 1 − k`.

### Backlash `b`

`backlash_factor_b` thins every tooth of both gears by `b·m`, measured along the line of action
(normal to the flanks), half on each flank. On the reference circle that is `b·m / cos α`.

The thinning is made the way a gear is cut (ISO 21771-1, 9.5, 9.6, 10.1): the standard basic
rack (or shaper cutter) moves in by `b·m / (2 sin α)`, the generating profile shift is
`x_E = x − b / (2 sin α)`, and the root circle follows `x_E`. The tip circle stays where `x`
puts it. So the involute flanks are the thinned ones, and the root circle, the rack fillet, the
start of involute and `Y_F·Y_S` are those of the deeper cut. Example: α = 20°, b = 0.05 moves the
root circle in by 0.073 m (root diameter 0.146 m smaller); for a ring gear the root circle moves
out by the same amount. Earlier versions thickened the rack instead and kept the
root circle at `x`.

FGPG reports the centre distance of the tight mesh (no backlash). At that centre distance the
pair therefore has a normal backlash of `2·b·m`, or `2·b·m / cos αw` measured along the operating
pitch circle. Example: m = 1 mm, b = 0.05 gives teeth 0.05 mm thinner (normal) and a pair
backlash of 0.10 mm (normal). For a ring gear the same thinning applies to the ring teeth, so its
tooth spaces become wider. An AGMA tooth thinning `Δsn` (on the reference circle) corresponds to
`b = Δsn·cos α`. The backlash values `j_bn`, `j_bt`, `j_wt` and `j_r` are in the basic data
(see "Basic gear data").

### Protuberance hob

A protuberance hob (ISO 21771-1, 9.2.1) has a small extra flank near its tip, at a smaller
angle `α_pr` than the pressure angle. It cuts a shallow undercut at the foot of the involute, so
that a finishing tool (grinding or shaving), which removes the allowance `q` from the flanks,
does not leave a step at the root (8.2.1). Inputs, in the normal plane:

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `hob_protuberance_pr` (*Hob Protuberance, pr*, `--protuberance`) | Protuberance `pr` in mm, measured normal to the flank (0 = plain hob, the default). |
| `hob_protuberance_angle` (*Protuberance Angle*, `--protuberance-angle`) | Angle `α_pr` of the protuberance flank in degrees, above 0 and below the pressure angle (default 10). |
| `hob_allowance_q` (*Grinding Allowance, q*, `--allowance`) | Allowance `q` in mm left on each flank for finishing, at most `pr` (default 0). |

The `...2` keys (`--protuberance-2`, `--protuberance-angle-2`, `--allowance-2`) give gear 2 its
own values; blank uses the gear 1 values.

FGPG draws the **finished** flank: the involute is the one after finishing, and the root is the
one the hob leaves. The undercut left on the finished gear is `q_Fs ≈ pr − q` (8.2.1), and only
`pr − q` matters for the drawing, so `pr = 0.08, q = 0.03` gives the same tooth as
`pr = 0.05, q = 0`. The hob's tip round moves `pr − q` towards the flank, and the protuberance
flank meets it tangentially. The root fillet is the cut of the round, the protuberance flank and
the corner where that flank meets the main hob flank. It joins the involute at the root form
diameter `d_Ff`. A note gives `q_Fs` and `d_Ff`. The protuberance must leave the corner below the
tooth tip, and a protuberance so small that the corner lies inside the round is refused.

Example: the default pair with `pr = 0.1` mm gives `q_Fs = 0.098` mm and `d_Ff = 17.648` mm for
gear 1, and `Y_F·Y_S` rises from 3.59 to 4.06 (the undercut thins the tooth root). With
`q = 0.04` mm: `q_Fs = 0.059` mm.

The protuberance applies to the rack fillet (`rack_trochoid`) of an external gear, spur or
helical. It is not used for an internal gear or with the shaper or mating-optimised fillet; a
note says so. The shaper cutter has its own protuberance (`protuberance_factor` below).

### Tip chamfer

A tip chamfer (ISO 21771-1, 8.2.2) removes the tip corner of the tooth so that the flank stops at
the tip form diameter `d_Fa = d_a − 2·h_K` (Formula 238). It is cut with the flank by a
semi-topping tool, whose secondary flank has the chamfering pressure angle `α_KP0`, so on the
gear the chamfer is a second involute of the chamfering base diameter
`d_bK = d·cos α_KP0t`, with `tan α_KP0t = tan α_KP0 / cos β` (Formulas 239, 240).

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `tip_chamfer_hk` (*Tip Chamfer, h_K*, `--tip-chamfer`) | Chamfer height `h_K` in mm, radial (0 = none, the default). |
| `tip_chamfer_angle` (*Chamfer Angle, alpha_KP0*, `--tip-chamfer-angle`) | Normal chamfering pressure angle `α_KP0` in degrees, above the pressure angle and below 90 (default 30). |

`tip_chamfer_hk2` and `tip_chamfer_angle2` (`--tip-chamfer-2`, `--tip-chamfer-angle-2`) give
gear 2 its own values; blank uses the gear 1 values.

The involute flank runs up to `d_Fa`, the chamfer from there to the tip circle, and the tip round
`e`, if any, now joins the chamfer to the tip circle. A note gives `h_K`, `d_Fa`, the tip thickness
`s_aK` with a sharp chamfer corner (transverse), `d_bK` and the form height `h_FfP0` of the tool's
secondary flank above its datum line (Formula 241). The drawn contact ratio, the active flank in
the basic data and the load point of `Y_F·Y_S` use the flank up to `d_Fa`; the nominal contact
ratio still runs from tip to tip. A chamfer that makes the tooth pointed, reaches the start of the
involute, or is lower than the tip round is refused.

Example: the default pair with `h_K = 0.1` mm and `α_KP0 = 30°` gives `d_Fa = 20.2` mm and
`s_aK = 0.502` mm for gear 1, and the drawn contact ratio falls from 1.478 to 1.411.

The chamfer applies to external gears, spur or helical, with the rack or shaper fillet. It is
not used for an internal gear (a note says so). With the mating-optimised fillet on either gear
it is refused for now, since that fillet is generated against the mate's tip round.

### Tip and root relief

Tip and root relief (ISO 21771-1, 8.3.2) take material off the involute flank, more and more
towards the tip from the start diameter `d_Ca`, and towards the root from `d_Cf`. Here the relief
grows linearly along the line of action and reaches its amount where the involute flank ends:
`C_αa` at the tip form diameter `d_Fa` (where the tip round, or the tip circle, starts) and
`C_αf` at the root form diameter `d_Ff` (where the root fillet starts). The amounts are normal to
the involute in the transverse plane, the plane in which a profile tester measures them.

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `tip_relief_caa` (*Tip Relief, C_alpha_a*, `--tip-relief`) | Tip relief `C_αa` in mm (0 = none, the default). |
| `tip_relief_dca` (*Tip Relief Start, d_Ca*, `--tip-relief-diameter`) | Diameter `d_Ca` in mm where the tip relief starts, between `d_Ff` and `d_Fa`. |
| `root_relief_caf` (*Root Relief, C_alpha_f*, `--root-relief`) | Root relief `C_αf` in mm (0 = none, the default). |
| `root_relief_dcf` (*Root Relief Start, d_Cf*, `--root-relief-diameter`) | Diameter `d_Cf` in mm where the root relief starts, between `d_Ff` and `d_Ca`. |

Gear 2 has its own four values (`tip_relief_caa2`, …, flags ending in `-2`), since the
diameters belong to one gear; they are not copied from gear 1.

The tip round `e` is drawn tangent to the relieved flank and the tip circle. The root fillet is
turned with the root relief (as the tool that relieves the root generates it), so it still meets
the flank and the root is `C_αf` thinner on each side; `Y_F·Y_S` is estimated on this drawn root.
A note gives the amounts, the start diameters and the relief lengths `L_Ca`, `L_Cf` on the line of
action. The drawn contact ratio still counts the relieved parts as flank, since the relief is meant
to come into contact under load. The span and pin measurements must touch the unrelieved part
(between `d_Cf` and `d_Ca`), and a note says so when no anvil position or pin does. A start diameter off the flank, overlapping reliefs
and a relief that makes the tooth pointed are refused.

Example: the default pair with `C_αa = 0.01` mm from `d_Ca = 19.8` mm and `C_αf = 0.005` mm from
`d_Cf = 18.0` mm on gear 1 gives `L_Ca = 0.475` mm and `L_Cf = 2.899` mm; the drawn contact ratio
stays 1.478 and `Y_F·Y_S` of gear 1 goes from 3.589 to 3.611.

The relief applies to external gears, spur or helical, with the rack, protuberance or shaper
fillet. It is not used for an internal gear (a note says so). For now it is refused with the
mating-optimised fillet on either gear, and a tip relief is refused together with a tip chamfer
(a root relief can be combined with one). Profile slope and crowning are in the next section.

### Profile slope and profile crowning

A profile slope modification `C_Hα` (ISO 21771-1, 8.3.3) and a profile crowning `C_α` (8.3.4) change
the whole drawn involute flank, from the root form diameter `d_Ff` to the tip form diameter `d_Fa`.
Like the relief, the amounts are normal to the involute in the transverse plane and are taken as a
function of the length of roll; they add to a tip or root relief.

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `profile_slope_cha` (*Profile Slope, C_H_alpha*, `--profile-slope`) | `C_Hα` in mm (0 = none, the default). Positive takes material off towards the tip (0 at `d_Ff`, `C_Hα` at `d_Fa`), negative towards the root (`|C_Hα|` at `d_Ff`, 0 at `d_Fa`), linear along the line of action. |
| `profile_crowning_ca` (*Profile Crowning, C_alpha*, `--profile-crowning`) | `C_α` in mm (0 = none, the default): a parabola in the length of roll from its centre. |
| `profile_crowning_dca` (*Crowning Centre, d*, `--profile-crowning-diameter`) | Diameter of the crowning centre in mm; 0 (the default) is the middle of the flank's length of roll. `C_α` is reached at the farther end of the flank. |

Gear 2 has its own three values (`profile_slope_cha2`, `profile_crowning_ca2`,
`profile_crowning_dca2`, flags ending in `-2`). Both modifications only take material off, so the
tooth gets thinner where they act; the root fillet is turned with the amount at `d_Ff` (as for a
root relief), so it still meets the flank, and `Y_F·Y_S` is estimated on this drawn root. The tip
round is drawn tangent to the modified flank. A note gives the amounts and, for the crowning, its
centre diameter.

The span and pin measurements are taken on the modified flank, since no part of it is left
unmodified: for a spur gear the anvils and pins are placed on it exactly; for a helical gear the
modification at the contact point is taken off to first order (the error grows with the square of
the modification's slope; about 1 µm for `C_Hα = 0.03` mm). A note gives how much smaller `W` and
`M` are than for the unmodified involute, and the values at the thickness limits move by the same
amounts. The contact ratio over the drawn flanks still counts the whole flank.

Example: the default pair with `C_α = 0.01` mm and `C_Hα = −0.005` mm on gear 1 gives
`W` = 7.7136 mm (7.7192 unmodified), `M` = 21.1132 mm (21.1238) and `Y_F·Y_S` 3.648 (3.589).

The same limits as for the relief apply: not for an internal gear (a note says so), refused with
the mating-optimised fillet, and refused together with a tip chamfer unless the modification is zero
at `d_Fa` (a negative slope can be combined with a chamfer).

`shaper_cutter_defaults` is used when `root_fillet_method` is `shaper_trochoid`:

```json
"shaper_cutter_defaults": {
  "n0": 50,
  "tip_radius_factor": null,
  "protuberance_factor": 0.0,
  "profile_shift_x0": 0.0
}
```

| Key | Meaning |
|---|---|
| `n0` | Number of cutter teeth (>= 5; for a ring gear fewer than the ring's teeth). |
| `tip_radius_factor` | Cutter tip radius `rho0 / m`. `null` uses the hob edge radius factor `c`, so both methods use the same tool tip radius. |
| `protuberance_factor` | Protuberance `delta0 / m` (0 = plain cutter). |
| `profile_shift_x0` | Profile shift of the cutter. |

The cutter has the module and pressure angle of the gear. Its outside diameter is derived
so that it cuts the gear's root circle `m·(z/2 + x − d)`; for a ring gear the cutter meshes
inside the ring and cuts the ring root circle `m·(|z|/2 − x + d)` (see "Internal gears"). The pre-2.2.3 inch-based keys
(`Pnd0`, `da0`, `sn0`, …) are no longer used.

---

## Shaper-cutter fillet: how it works

Implemented in `fine_gear_profile_generator/core/shaper_fillet.py`. Everything is in mm, in the
transverse plane.

1. **Generating mesh.** Gear and cutter mesh without backlash. The operating pressure
   angle follows in closed form from the gear space width (including profile shift and
   backlash) and the cutter tooth thickness:
   `inv αw = (n0·ψb0 − z·ηb) / (z + n0)`, `C = (rb + rb0) / cos αw`.
2. **Tool tip.** The tip round (radius `rho0`) touches the cutter outside circle and its
   involute flank. Its centre lies on the flank involute offset by `rho0 − delta0`, which is
   the same involute rotated by `(rho0 − delta0)/rb0`.
3. **Fillet.** While the gears roll, the tip-round centre traces a trochoid in the gear
   frame. The fillet is the envelope of the tip round, from the root circle up to the point
   where the contact reaches the flank tangency point. There it joins the involute
   tangentially. This point is the start of involute (SOI).
4. **Undercut and protuberance.** If the fillet cuts into the involute, the profile follows
   the fillet up to its intersection with the involute and is reported as
   "Undercut (profile corrected)". This is the same treatment as the rack method.

### Validation (measured by `fine_gear_profile_generator/tests/test_shaper_fillet.py`)

As `n0 → ∞` the shaper cutter becomes a rack, so the fillet must converge to the rack
fillet. Example: z = 18, x = 0.2, m = 1 mm, α = 20°, c = 0.2, b = 0.05. The rack SOI
diameter is 16.9183 mm.

| Cutter teeth `n0` | Max fillet deviation from rack fillet [mm] | SOI diameter [mm] | SOI − rack SOI [µm] |
|---|---|---|---|
| 20 | 9.94e-02 | 16.9985 | +80.2 |
| 50 | 4.60e-02 | 16.9485 | +30.3 |
| 100 | 2.44e-02 | 16.9318 | +13.6 |
| 1 000 | 2.59e-03 | 16.9193 | +1.1 |
| 10 000 | 2.61e-04 | 16.9184 | +0.1 |

The deviation falls as `1/n0`. The tests also check four more properties:
- The fillet starts exactly on the root circle and ends on the involute (to 1e-9 mm).
- The SOI rises as the cutter gets smaller.
- For undercut gears (z = 10) the SOI converges to the rack method's undercut intersection.
- The whole tooth outline is continuous (all element end points meet within 1e-9 mm).

### Comparison with independent theory and a published example

`TestShaperFilletAgainstTheory` in the same test file checks the method against results that do
not use its code:

| Check | Reference | Agreement |
|---|---|---|
| Generating centre distance and pressure angle | `inv αw0 = inv α + 2 tan α (x + x0) / (z + n0)`, the gear thinning `b·m` counted as a shift of `−b / (2 sin α)` | 1e-11 mm, 2 820 gear/cutter combinations |
| Start of involute (SOI) | The cutter's form point mapped along the line of action: `ρFf = a0 sin αw0 − √(rFa0² − rb0²)`, `dFf = 2 √(rb² + ρFf²)` (Van Gerpen & Reece 1989, eq. 2; ISO 21771-1:2024, clause 11) | 1e-11 mm |
| Undercut or not | Undercut when the cutter's form point passes the interference point (`ρFf < 0`) | all 2 669 combinations of a z = 8…36 sweep |
| Fillet shape | A brute-force cutter tooth (own construction) swept through the whole mesh: points 0.02 µm on the space side of the fillet are cut, points on the tooth side are not, and the involute above the SOI is not touched | 4 gears, incl. a narrow undercut |

Lian (2006, table 1) lists the SOI of a hobbed gear and of the same gear cut with 100-, 1 000-
and 10 000-tooth shaper cutters (AGMA 918-A93 example 3.1.5, z = 35, 12 DP, helical
β = 22.109°, tool tip radius 0.010 in, protuberance 0.0025 in). FGPG run in the transverse plane
of that gear, with the circular tip and protuberance model described above (this comparison
was made before helical shaper fillets existed in FGPG, in the transverse plane with a circular
tip):

| Cutter | Published SOI − hob SOI [in] | FGPG [in] | Published cutter outside diameter [in] | FGPG (derived from the hob root) [in] |
|---|---|---|---|---|
| 100 teeth | 0.010209 | 0.010938 | 9.2357 | 9.2349 |
| 1 000 teeth | 0.001158 | 0.001258 | 90.1882 | 90.1881 |
| 10 000 teeth | 0.000117 | 0.000127 | 899.7129 | 899.7129 |

The cutter diameters agree, so the generating mesh is the same. The SOI shift agrees within
7–9 % and falls with `1/n0` in both. The gap is expected: on a helical tool the normal-plane tip
round is an ellipse in the transverse plane and Lian models the protuberance flank in full; the
comparison used a circle and an offset flank. FGPG now models the elliptical tip for helical
gears (see "Helical gears"); the example has not been rerun because its full inputs are not in
the repository. The absolute SOI is therefore not compared.

Fixed by this comparison: when the cutter's form point passes the interference point only
slightly, the fillet cuts the involute in a narrow band just above the base circle. Earlier
versions missed that band and reported no undercut, with the SOI up to 12 µm too high (radius)
and a step of up to 1.3 µm between fillet and involute; 143 of the 2 669 sweep combinations were
affected. The rack and mating-optimised fillets were not affected.

### Internal gears

Implemented in `fine_gear_profile_generator/core/internal_shaper_fillet.py`. A ring gear cannot
be hobbed; it is shaped by a pinion-type cutter that meshes *inside* the ring (ISO 21771-1:2024,
clause 11, covers pinion-type cutter generation of both kinds of gear). The steps are the same as
above, with the internal mesh:

1. **Generating mesh.** The cutter (`n0` teeth) and the ring (`N` teeth) mesh without
   backlash, both turning the same way, the cutter centre on the ring-centre side of the pitch
   point: `inv αw = (N·ηb − n0·ψb0) / (N − n0)`, `C = (rb − rb0) / cos αw`, where `ηb` is the
   half space angle of the ring on its base circle (with profile shift and backlash) and `ψb0` the
   half tooth angle of the cutter. The cutter outside radius is `ra0 = r_f − C`, so it cuts the
   ring root circle `r_f` (the outer circle of the ring).
2. **Fillet.** The fillet is the envelope of the tip round on its outer side, from the ring root
   circle inwards to where the contact reaches the flank tangency point. There it joins the
   ring involute tangentially; this is where the ring involute ends at its root (shown as the
   outer end of the drawn involute, `involute_radii[1]`).
3. **Protuberance** relief cuts into the ring involute above the root; the profile follows the
   tip round until it meets the involute again and the status is "Undercut (profile corrected)",
   as for an external gear.
4. **Ring tip.** Only the root changes. The ring tip and its tip round are drawn as before.
5. **Cutter tip radius.** Unless the cutter spec gives one, it is the ring's hob edge radius `c`.

The generation is checked for the interferences that limit internal gear shaping. They are shown
as notes of the ring (GUI "Notes", headless and run record notes); the fillet is still drawn:

- **Cutter involute interference**: the ring tip circle lies inside `√(rb² + (C sin αw)²)`, where
  the generating line of action touches the cutter base circle. The cutter cannot generate the
  ring flank below that diameter. More cutter teeth help.
- **Cutter trochoid interference**: a cutter tooth cuts into the ring tooth tips as it enters or
  leaves the space. Found by sweeping the whole cutter tooth (top land, tip rounds and flanks)
  through the engagement. Fewer cutter teeth help.
- **Cutter trimming interference**: a purely radial infeed or withdrawal of the cutter would trim
  the ring tooth tips (SDP/SI eq. 5-9 and 5-10 with the cutter as the pinion).

If the cutter cannot cut the ring at all, the rack fillet is used and the note says why:
`n0 ≥ N`, a tip round that does not fit on the cutter tooth, or a tip-round centre inside the
cutter base circle. The contact check of the pair (see "Contact ratio: nominal and over the drawn flanks")
uses the shaper-cut involute end, so a pinion tip that meets the ring beyond it is reported.
`Y_F·Y_S` is not estimated for a ring gear (see "Root strength").

Example: pinion z = 20 with ring z = −60, x = 0, m = 1 mm, α = 20°, c = 0.2, b = 0.05. The rack
model draws the ring root as a circular arc of radius `c`; its involute ends at d = 62.2687 mm.
The pinion tip meets the ring at d = 61.7232 mm.

| Cutter teeth `n0` | `αw` [°] | `C` [mm] | Involute end d [mm] | Notes |
|---|---|---|---|---|
| 20 | 20.558 | 20.0721 | 62.0242 | involute interference |
| 25 | 20.635 | 17.5720 | 62.0894 | none |
| 30 | 20.737 | 15.0718 | 62.1392 | none |
| 40 | 21.085 | 10.0712 | 62.2098 | none |
| 50 (default) | 22.060 | 5.0696 | 62.2552 | trimming interference |
| 55 | 23.765 | 2.5669 | 62.2678 | trochoid and trimming interference |

### Validation of the internal case (`fine_gear_profile_generator/tests/test_internal_shaper_fillet.py`)

- The involute end matches its closed form `√(rb² + (C sin αw + ρ0 + √(rs0² − rb0²))²)` (the
  point of the generating line of action where the cutter tip round meets its flank) to 1e-9 mm
  for five rings with shift, backlash and different cutters.
- Brute force: every fillet point lies at exactly `ρ0` (to 2e-7 mm) from the swept tip-round
  centre, and the swept cutter flank touches the ring involute without cutting into it (no
  backlash, to 1e-6 mm).
- As `n0 → N` the cutter hardly moves relative to the ring, so the fillet tends to the circular
  arc of radius `c` that the rack model draws: maximum deviation 3.4 µm for n0 = 50 and 0.29 µm
  for n0 = 59 (ring z = −60, no backlash), falling in proportion to `N − n0`.
- With a sharp cutter tip the trochoid check flips at the same cutter tooth number as KHK's
  trochoid interference condition (rings of 50, 60 and 80 teeth).
- The trimming check reproduces SDP/SI Table 5-3a (smallest standard ring for a standard pinion
  cutter, e.g. 20 → 38, 50 → 68 teeth).
- The fillet starts on the root circle, its radius falls monotonically to the involute and it
  joins the involute tangentially; the drawn outline is continuous.
- External gears and the other regression pairs are unchanged (`tests/test_regression.py`).

---

## Mating-optimised fillet (`mating_optimized`)

Off by default. Choose it as the *Fillet Method* of gear 1 and/or gear 2 (headless:
`--fillet-method mating_optimized`; `config.json`: `root_fillet_method` / `root_fillet_method_2`).

A rack or shaper cutter leaves the fillet that its tip round happens to cut. What the root
has to clear in service is the path of the **mating** tooth. This method makes the root fillet
as large as that path allows, which lowers the root stress (see section 1a of
`docs/fgpg_2.2.1dev_plan.md`). The fillet is pure geometry, not tied to a cutting tool, so it
suits moulded, sintered, EDM-cut or ground-to-profile gears (ISO 21771-1, Annex A.1).

Implemented in `core/mating_fillet.py` (external pairs) and `core/internal_mating_fillet.py`
(internal pairs); terms follow ISO 21771-1:2024.

1. **Shape.** A circular arc tangent to the involute at the root form diameter `d_Ff` and to
   the root circle (Annex A.2.3). When the arc centre reaches the axis of the tooth space the
   fillet is the full root radius (A.2.4). A larger arc is still a full root radius, and the
   bottom of the space then rises above the nominal root circle. The fillet never goes below the
   root circle, and `d_Ff` never below the base circle.
2. **Clearance.** The fillet must clear the mating tooth (tip round, top land and flanks) over
   the whole mesh at the centre distance `a_w − Δa`, with the mating tooth pressed against the
   flank (Annex A.1 recommends checking the whole meshing cycle). For an internal pair the deeper
   mesh is at `a_w + Δa`, and every `a_w − Δa` in this section reads `a_w + Δa` there.
   `Δa = mating_allowance · m`,
   default `0.05` (GUI: *Mating Fillet Δa*, shown when the method is selected). This also keeps
   the form over dimension `c_F = (d_Nf − d_Ff)/2 ≥ 0` (5.5.5) at `a_w − Δa`, where `d_Nf` is the
   start of active profile set by the mate's tip form diameter (5.5.2).
3. **Largest arc.** Among the arcs that clear, the one with the largest radius is used. In this
   family the largest arc also gives the lowest root stress.

For each gear with this method the GUI, the headless output and the run record report: `ρ_f`,
`d_Ff`, `d_Nf` at `a_w` and at `a_w − Δa`, `c_F`, the root diameter if it rose, the tip clearance
`c` of the mate over this root (5.3.8), and `Y_F·Y_S` compared with the rack fillet of the same
tooth. `Y_F·Y_S` is an estimate after ISO 6336-3 method B taken from the drawn outline (30°
tangent section, load at the outer point of single tooth contact, `core/root_strength.py`).
It compares fillets of one tooth; it is not a full strength rating.

Default pair (m = 1, z = 18/36, x = 0.2/0, α = 20°, d = 1.25, c = 0.2, e = 0.1, b = 0.05, Δa = 0.05):

| | Rack fillet | Mating-optimised |
|---|---|---|
| Gear 1 `Y_F·Y_S` | 3.59 | 2.71 (−24%) |
| Gear 1 fillet | trochoid | full root radius ρ_f = 0.584 mm, d_Ff = 17.014 mm |
| Gear 1 root diameter | 15.754 mm | 16.011 mm |
| Gear 2 `Y_F·Y_S` | 3.49 | 2.70 (−23%) |

The involute above the start of active profile, the contact ratio and the inspection dimensions
do not change. Limits:

- Internal pairs: the pinion and the ring both get the fillet. The ring's full root radius can
  only make the tooth space shallower (the ring root diameter gets larger), never deeper.
  `Y_F·Y_S` is given for the pinion, not for the ring (see the next section).
- When no arc tangent to the involute at or above the base circle clears the mate (for example
  z = 18 without profile shift against z = 36), the rack fillet is used for that gear and a
  note says so.
- An allowance so large that the teeth jam at `a_w − Δa` (internal: `a_w + Δa`; no backlash
  left) stops the run with a message.
- The fillet clears this one mating gear. A gear that must run with other mates needs the
  check against each of them.

Internal pair (m = 1, z = 28/−85, x = 0.4098/−0.6678, b = 0.065, Δa = 0.05, other values as above):

| | Rack fillet | Mating-optimised |
|---|---|---|
| Pinion `Y_F·Y_S` | 3.32 | 2.49 (−25%) |
| Pinion fillet | trochoid | full root radius ρ_f = 0.527 mm, d_Ff = 27.062 mm |
| Pinion root diameter | 26.130 mm | 26.274 mm |
| Ring fillet | trochoid | full root radius ρ_f = 0.497 mm, d_Ff = 88.065 mm |
| Ring root diameter | 89.026 mm | 88.645 mm (shallower space) |

For an unshifted 20-tooth pinion against a 60-tooth ring no arc above the base circle clears
the ring tip, so that pinion keeps the rack fillet with a note; the ring still gets its fillet.

**Helical pairs.** A helical pair with parallel axes meshes in every transverse plane like a
spur pair with the transverse values, so the arc is made and checked in the transverse section
that FGPG draws, with `Δa = mating_allowance · m_n` (for an internal helical pair too, with the
centre distance growing by `Δa`). `Y_F·Y_S` is estimated on the virtual spur
gear (see "Helical gears"). A circular arc in the transverse section is not a hob-cut shape, so
the drawn flank is taken to the virtual gear by its normal section: each point keeps its height
above the reference circle and its half thickness `s/2` becomes `s/2 · cos β_r`
(`tan β_r = tan β · r/(d/2)`). This reading is within 1.5 % of the hob-cut virtual flank for
the rack fillet (`Y_F·Y_S`, tested for β = 15° to 40°); each factor of the mating-optimised
fillet is scaled by the hob-cut / read ratio of the rack fillet of the same tooth, so the rack
value it is compared with is the one a rack-fillet run gives.

Helical pair (as the default pair, `β = 20°`, all values normal):

| | Rack fillet | Mating-optimised |
|---|---|---|
| Gear 1 `Y_F·Y_S` | 3.43 | 2.56 (−25%) |
| Gear 2 `Y_F·Y_S` | 3.39 | 2.54 (−25%) |

---

## Basic gear data (ISO 21771-1)

Every run also reports the basic data of both gears and the mesh, in ISO 21771-1:2024 terms
(GUI notes, headless `Basic data (...)` lines, run record `basic_data`). These values are a
report only; they do not change the drawing or any other result. All values are taken in the
transverse section that is drawn, so they hold for spur and helical pairs.

| Value | Symbol | Clause |
|---|---|---|
| Reference, base, tip, root, working pitch diameter | `d`, `d_b`, `d_a`, `d_f`, `d_w` | 4.6, 5.3.5 |
| Generating profile shift (root circle follows it, see "Backlash `b`") | `x_E` | 9.6 |
| Tip and root form diameter (ends of the drawn involute) | `d_Fa`, `d_Ff` | 9.7 |
| Active tip and root diameter, form over dimension | `d_Na`, `d_Nf`, `c_F = (d_Nf − d_Ff)/2` | 5.5.5, 5.5.6 |
| Tooth thickness on the tip circle (transverse; normal for helical) | `s_at`, `s_an` | 9.10 |
| Tip clearance of each tip over the mating root circle | `c` | 5.3.8 |
| Working transverse pressure angle, length of path of contact | `α_wt`, `g_α` | 5.3.4, 5.5.6 |
| Backlash: normal, transverse, circumferential, radial | `j_bn`, `j_bt`, `j_wt`, `j_r` | 5.6 |
| Sliding factor at the ends of the path of contact | `K_g` (A, E) | 5.7.6 |
| Specific sliding at the active root and tip of each gear | `ζ` | 5.7.7 |
| Tooth depth, addendum, dedendum of the drawn tooth; working depth | `h`, `h_a`, `h_f`; `h_w` | 4.7, 5.3.7 |
| Lowest and highest point of single tooth contact (points B and D) | `d` at B, D | 5.5.6 |
| Addendum and dedendum path of contact of the pinion | `g_a1` (C to E), `g_f1` (A to C) | 5.5.6 |
| Transverse radius of curvature (= length of roll) at A, B, C, D, E | `ρ_t` | 4.4.10, 5.5.7 |
| Length of roll at `d_Ff` and `d_Fa`, length of the drawn involute | `L_Ff`, `L_Fa`, `L_yt` | 4.4.10, 4.4.11 |
| Equivalent radius of curvature at B, C, D in the normal plane | `ρ_red` | 4.9, 7.4 |
| Transverse pitch and transverse base pitch | `p_t`, `p_bt` | 4.5 |
| Angular backlash of each gear | `φ_j` | 5.6.6 |
| Tip thickness with a tip chamfer | `s_aK` | 8.2.2, 9.10 |
| Helical: base and working helix angle, normal and axial pitch, lead | `β_b`, `β_w`, `p_n`, `p_x`, `p_z` | 4.4.6, 4.4.7, 4.5, 5.3.6 |
| Helical with a face width: overlap roll length, longest contact line, least and greatest sum of the contact lines | `g_β`, `l_max`, `Σl` | 5.5.9.4, 5.5.10 |
| With a speed `n1` of gear 1: angular velocities, circumferential velocity (gear 1 on `d`, pair on `d_w`), normal velocity, sliding velocity at A and E, rolling velocities of both gears at A and E | `ω`, `v`, `v_w`, `v_n`, `v_g`, `v_r` | 5.7.1 to 5.7.5 |

Notes:

- `d_a` and `d_f` are the circles as drawn (after tip shortening, a fitted pointed tip or a
  mating-optimised root). For a ring gear the tip circle is the inner and the root circle the
  outer circle, and `c_F = (d_Ff − d_Nf)/2`.
- The active tip diameter `d_Na` is taken as the tip form diameter `d_Fa`, where the tip round
  starts. The contact cautions use the tip circle itself, so a caution can appear while `c_F` is
  still positive. `g_α` divided by the transverse base pitch is the contact ratio over the drawn
  flanks.
- The backlash follows from the tooth thicknesses on the working pitch circles at the reported
  centre distance, so it is `j_bn = 2·b·m_n` (see "Backlash `b`").
- ISO 21771-1 leaves the minimum tip thickness to the material and heat treatment. FGPG adds a
  note when `s_an < 0.2·m_n` (a common guideline; 0.4·m_n is usual for case-hardened teeth).
- `ζ` is negative at the root and positive at the tip. At the base circle it is infinite and
  shown as `inf`.
- The points A to E lie on the path of contact over the drawn flanks: A where the gear's active
  tip meets the line of action, E at the pinion's active tip (the pinion is the external gear),
  B one transverse base pitch from E and D one from A. B and D are given only when the contact
  ratio over the drawn flanks lies between 1 and 2; otherwise they are shown as `-`. The highest
  point of single tooth contact is the load point of `Y_F·Y_S`. When the pitch point C lies
  outside the path of contact, `g_f1` (or `g_a1`) is negative.
- The radius of curvature of each flank is the transverse length of roll at that point. Its
  normal value is `ρ_t / cos β_b` (4.9), and the equivalent radius
  `1/ρ_red = 1/ρ_1n + 1/ρ_2n` (a ring flank is concave, so its term is negative) is the radius
  Hertzian contact stress is worked out with.
- The angular backlash is `φ_j = 2·j_wt / d_w` (shown in arc minutes), the same as
  `2·j_bn / (m_n·z·cos α_n)`.
- With a tip chamfer the thin-tip note uses `s_aK`, as 9.10 asks.
- `Σl` changes as the teeth roll unless the overlap ratio is a whole number; its average is
  `ε_α·b / cos β_b`. It needs the face width (`face_width`).
- The velocities need the rotational speed of gear 1, `speed_n1` in rpm (GUI *Speed, n1*,
  headless `--speed`; 0, the default, gives none). They are in m/s, in the transverse plane:
  `ω = π·n/30`, `v_w = ω·d_w/2000`, `v_n = ω·d_b/2000` (the same for both gears),
  `v_r = ω·ρ/1000` and `v_g = |v_r1 − v_r2| = K_g·v_w`, largest at A and E and zero at C.
  Example: the default pair at 1500 rpm gives `v_w` = 1.424 m/s and `v_g` = 0.473 / 0.556 m/s at
  A / E.

Default pair (m = 1, z = 18/36, x = 0.2/0, b = 0.05): `d_w` = 18.1299/36.2598 mm,
`c_F` = 0.0910/0.2962 mm, `s_a` = 0.536/0.697 m, `c` = 0.318 m, `j_bn` = 0.100 mm,
`ζ` at the root −2.395/−1.697, single tooth contact from `d` = 17.737 to 18.893 mm on gear 1,
`ρ_red` at C 2.176 mm, `φ_j` = 40.6′/20.3′. `tests/test_basic_data.py` checks the values against
the closed formulas of the clauses above, and `Σl` against a sampled zone of action.

---

## Root strength `Y_F·Y_S` of every fillet method

For every external gear the GUI, the headless output (`Root strength (Gear n): ...`) and the run
record (`gear1_root_strength`, `gear2_root_strength`) give `Y_F`, `Y_S` and `Y_F·Y_S` of the
fillet as drawn, whichever fillet method it has, so the methods can be compared on the same
tooth. Rack fillet, shaper-cutter fillet and mating-optimised fillet all use the same
calculation (`core/root_strength.py`): ISO 6336-3 method B read from the outline, critical
section at the 30° tangent points (`s_Fn`, `ρ_F`), load at the outer point of single tooth
contact with the mating gear (start of active profile, where the mate's drawn involute ends,
plus one base pitch). The shaper-cutter and mating-optimised fillets also show the change
against the rack fillet of the same tooth. Lower `Y_F·Y_S` means lower root stress; it is a
comparison, not a full strength rating.

Default pair (as above; shaper cutter n0 = 50, tip radius = c):

| | Rack fillet | Shaper-cutter fillet | Mating-optimised |
|---|---|---|---|
| Gear 1 `Y_F·Y_S` | 3.59 | 3.28 (−9%) | 2.71 (−24%) |
| Gear 2 `Y_F·Y_S` | 3.49 | 3.14 (−10%) | 2.70 (−23%) |

For the rack fillet, `s_Fn` and `ρ_F` agree with the closed ISO 6336-3 method B formulas for a
rack-generated tooth, undercut teeth included (`tests/test_root_strength.py`); the shaper-cutter
value tends to the rack value as the cutter gets larger.

Not estimated for an internal gear (the run shows why); the pinion of an internal pair is.

For a helical gear `Y_F·Y_S` is estimated on the virtual spur gear of ISO 6336-3, in the normal
plane (see "Helical gears").

---

## Helical gears

Set the helix angle `β` (GUI *Helix Angle β*, `--helix-angle`, `helix_angle_beta` in
`config.json`). All gear inputs stay in the **normal plane**, as on the hob: module `m_n`,
pressure angle `α_n`, profile shift, backlash, addendum, dedendum and the hob tip radius `c`
are normal values. FGPG draws the **transverse section** (the plane perpendicular to the axis),
which is what a 2D drawing and a wire-EDM or a CAD sweep use:

- `m_t = m_n / cos β`, `tan α_t = tan α_n / cos β` (ISO 21771-1);
- radial lengths stay the same (`x·m_n`, `a·m_n`, `d·m_n`), so the tip, root and reference
  diameters, the centre distance and the working pressure angle follow ISO 21771-1;
- the backlash `b` thins each flank by `b·m_n/2` in the normal plane, as for a spur gear, by
  moving the rack in by `b·m_n / (2 sin α_n)` (the same radial infeed in the transverse section);
- the hob tip round of radius `c·m_n` becomes an **ellipse** in the transverse section (semi-axes
  `c·m_n` radially and `c·m_n / cos β` along the pitch line). The rack fillet is the envelope of
  this elliptical tip, so it is not a scaled spur fillet. Undercut is detected the same way as
  for spur gears, so a pinion that would undercut as a spur gear may be free of undercut as a
  helical gear (virtual number of teeth `z / cos³ β`).

The output also gives the transverse module and pressure angle, and, when the face width is
given, the overlap ratio `ε_β = b·sin β / (π·m_n)` and the total contact ratio `ε_γ = ε_α + ε_β`.
The transverse contact ratio `ε_α` is computed as for a spur gear, in the transverse section. The
hand of the helix (`helix_hand`, gear 1; gear 2 has the opposite hand) is recorded in the output
and file name but does not change the section.

The inspection dimensions of a helical gear are the normal tooth thickness, the span `W`
measured normal to the teeth and the measurement over two balls (see "Inspection dimensions").

`Y_F·Y_S` of a helical gear is estimated on its **virtual spur gear** (ISO 6336-3 method B):
`z_n = z / (cos² β_b · cos β)` teeth of the normal module, cut by the hob in the normal plane,
with the tip at the same height above the reference circle as the drawn tooth. The load acts at
the virtual gear's outer point of single tooth contact, one virtual contact ratio
`ε_αn = ε_α / cos² β_b` below its tip, where `ε_α` is the transverse contact ratio over the drawn
flanks. The output notes `z_n`; the load diameter given is the virtual gear's.

The mating-optimised fillet is available for helical pairs (see "Mating-optimised fillet").

**Shaper-cutter fillet.** A helical gear is cut by a helical shaper cutter (normal module and
pressure angle, `n0` teeth, the same helix angle). In the transverse section the cutter acts as
a spur cutter with transverse values, and its tip round of normal radius `ρ` becomes an
**ellipse**: `ρ` radially and `ρ / cos β_s` across, with `tan β_s = tan β · r_s0 / r_0` at the
radius of the round's centre. The fillet is the envelope of this ellipse through the generating
mesh. All cutter inputs stay normal: the tip radius factor (default: the hob tip `c`), the
protuberance (normal; its transverse offset is `δ_n / cos β_b`) and the cutter profile shift.
`Y_F·Y_S` is again estimated on the virtual spur gear: the transverse fillet is taken to the
normal section approximately (heights above the reference circle kept, tooth thickness ×
`cos β` at each radius), and the result is the hob value scaled by the ratio of the two fillets.
The output notes this.

Helical pair as the default pair (`β = 20°`, all values normal), cut with `n0 = 50`:

| Gear | Rack `Y_F·Y_S` | Shaper `Y_F·Y_S` |
|---|---|---|
| Gear 1 | 3.43 | 3.15 (−8 %) |
| Gear 2 | 3.39 | 3.06 (−10 %) |

**Internal helical pairs.** Give the ring a negative tooth number, as for a spur ring. A helical
pinion and ring mesh in every transverse plane like a spur internal pair with the transverse
values, so the pair is drawn, checked (mesh, tip clearance, interference, contact ratio) and
optimised in the transverse section, and the ring is drawn through its complement as for a spur
ring. With the default rack model the ring's root round is a circular arc of radius `c·m_n` and
its tip is rounded like the hob-cut tip of an external helical gear. A shaper-cut ring is
generated by a helical cutter inside the ring with the elliptical tip described above; the
mating-optimised method works for both gears. `Y_F·Y_S` is given for the pinion (on its virtual
spur gear, the path of contact starting where the ring's drawn involute ends) and, as for spur
rings, not for the ring. The ring is measured between two balls.

Internal pair `z = 28 / −85`, `x = 0.4098 / −0.6678`, `b = 0.065` (`m_n = 1`), pinion `Y_F·Y_S`:

| | Rack fillet | Shaper (`n0 = 50`) | Mating-optimised |
|---|---|---|---|
| Spur | 3.32 | 2.90 | 2.49 |
| Helical, `β = 20°` | 3.28 | 2.88 | 2.39 |

No 3D model is made of a helical gear.

Checked by `fine_gear_profile_generator/tests/test_helical.py`:

- with `β = 0` the elliptical-tip generator reproduces the spur rack fillet within 2 µm, with and
  without undercut;
- KHK *Gear Technical Reference*, table 4.8 (normal system, profile-shifted helical pair
  `m_n = 3`, `β = 30°`, `z = 12/60`): centre distance 125.000 mm, `α_t` 22.79588°, reference,
  root and tip diameters to 0.001 mm;
- every drawn flank point (fillet and involute) touches an independently built helical rack
  during the generating motion and never lies inside it (within 2 µm, including an undercut
  pinion and a sharp hob tip);
- the contact, overlap and total contact ratios against their formulas.

`tests/test_helical_root_strength.py` checks `Y_F·Y_S`: the critical section (`s_Fn`, `ρ_F`)
against the closed ISO 6336-3 formulas for the virtual gear, the load diameter against the
ISO virtual-gear `d_en`, and that a larger helix angle lowers `Y_F` for the same normal tooth.
`tests/test_helical_mating_fillet.py` rolls the drawn transverse outlines of a mating-optimised
helical pair: at `a_w − Δa/2` they first touch on the involutes, at `a_w − 1.5 Δa` the mate
reaches a fillet; it also checks the normal-section reading against the hob-cut virtual flank.
`tests/test_helical_shaper_fillet.py` checks the elliptical cutter tip: a vanishing helix angle
reproduces the spur shaper fillet (with and without undercut), every envelope point lies on the
moving ellipse, the fillet of a 2 000-tooth cutter lies within 2 µm of the helical rack fillet
and its `Y_F·Y_S` within 0.6 % for three gears (up to `β = 40°`), and the normal cutter inputs
are converted to the transverse section consistently.
`tests/test_helical_internal.py` checks internal helical pairs: a vanishing helix angle gives the
spur internal pair for all three fillet methods (outline within 0.5 µm, pinion `Y_F·Y_S` within
0.2 %); the centre distance follows ISO 21771-1; the drawn transverse outlines, rolled together,
first touch on both involutes; the mating-optimised pair clears at `a_w + Δa/2` and reaches a
fillet at `a_w + 1.5 Δa`; the pinion's load point matches the ISO virtual-gear `d_en`; and the
elliptical ring cutter reduces to the spur one and its fillet lies on the moving ellipse.

## Project structure

```
fine_gear_profile_generator/
  main.py                 entry point (GUI / --headless)
  core/
    models.py             dataclasses: GearPairParameters, ShaperCutterParameters, results
    gear_math.py          involute function, contact ratio, tooth angles, rack curves
    geometry_generator.py draws one tooth (fillet, involute, tip round, arcs)
    tooth_setup.py        resolved tooth data and cutter set-up for the outline
    strength_report.py    Y_F, Y_S report of each fillet method for the drawn tooth
    tip_chamfer.py        tip corner chamfer (ISO 21771-1 8.2.2)
    profile_relief.py     tip and root relief (ISO 21771-1 8.3.2)
    shaper_fillet.py      shaper-cutter fillet (see above)
    internal_shaper_fillet.py  shaper-cutter fillet of a ring gear (cutter inside the ring)
    mating_fillet.py      fillet optimised against the mating gear (issue #21)
    internal_mating_fillet.py  fillet of an internal pair optimised against the mating gear
    root_strength.py      Y_F, Y_S estimate (ISO 6336-3 method B) from a drawn outline
    transformations.py    mirror / rotate / translate helpers
    gear_core.py          orchestrates a gear pair
    inspection.py         span measurement W, measurement over/between pins M
    helical.py            helical gears: transverse section, rack fillet with an elliptical tip
    projection.py         axial and normal sections of a helical tooth space (ISO 21771-1, Annex E)
    outline.py            the outline as an oriented chain with roles, flank sides and tangents (for 3D)
    model3d.py            3D model inputs and frames: datum face, face widths, helix, bore, rim
  io/                     DXF (ezdxf) and PNG (matplotlib) export
  cad/                    optional CAD layer (OCP): outline as edges and faces, shape checks, STEP
  gui/fgpg_gui.py         Tkinter GUI
  utils/config_manager.py config.json and parameter files
  utils/output_naming.py  unique result file names and run records
  tests/                  pytest / unittest suite
docs/                     design notes (shaper fillet: fgpg_2.2.1dev_plan.md), sources
```

## Outline chain for 3D work

Besides the `elements` that the DXF draws (unchanged), every generated tooth profile carries
`segments`: the same outline of one pitch as a chain of curves, built by `core/outline.py`, as
the starting point for a solid model:

- The root fillet and the flank are separate curves (the DXF draws them as one spline when they
  join tangentially). A relieved flank is split where a relief starts, since it has a corner there.
- The curves run head to tail, from the tooth centre line at `-pitch/2` through the tooth space
  to the one at `+pitch/2`, with exact end tangents for arcs and for the (modified) involute, the
  neighbour's tangent where two curves are tangent by construction, and a cubic fit elsewhere.
  `smooth` says whether a curve is tangent-continuous with the previous one: corners are kept
  where the fillet cuts into the involute (undercut, protuberance), at a chamfer, at a relief
  start, where a root relief, slope or crowning meets the fillet, and at a sharp tip.
- Each curve has a role (`bottom_land`, `root_fillet`, `flank`, `tip_chamfer`, `tip_round`,
  `top_land`) and a flank side (`left`, `right`; ISO 21771-1, 4.2.8.2, with the datum face
  towards +z). For an internal gear the roles are the ring's, not the drawn complement's.

`outline.gear_outline(profile, teeth, pitch_angle)` repeats the pitch into the closed,
counter-clockwise outline of the whole gear, with each top land as one arc; an internal gear also
needs a rim radius, and its tooth loop is then a hole in the rim circle. `tests/test_outline.py`
checks the chain against the DXF outline, its tangents against dense point sets and its joins.

## 3D model inputs

These inputs describe the solid model; they do not change the 2D section, the DXF or any computed
value except the overlap ratio when gear 2 is narrower or offset. `core/model3d.py` holds the
conventions.

- **Axial frame (ISO 21771-1, 4.3.1, 8.6):** the gear axis is z. The datum face I of each gear
  faces +z (it is the face the drawing shows) and the gear extends to -z, to face II. Positions
  along the facewidth are measured from face I towards face II. The DXF section is the one at
  face I. Gear 1's face I is at z = 0, gear 2's at z = -axial offset.
- **Face widths:** `face_width` (gear 1) and `face_width2` (gear 2, blank = gear 1), with
  `axial_offset` (mm) between the datum faces. The overlap ratio and the contact line lengths
  use the facewidth over which the gears overlap, which is `face_width` when gear 2 has the same
  width and no offset.
- **Helix:** seen from the datum face, a right-hand helix turns clockwise into the gear. The
  section at depth y is the face I section turned by `-y / p_z2` (reduced lead `p_z2 = r / tan β`,
  ISO 21771-1, Annex E), so the sections of a pair stay in mesh. An external mate has the other
  hand, an internal mate the same.
- **Body:** `bore_diameter` / `bore_diameter2` (mm, 0 = solid) for an external gear, and
  `rim_diameter` (mm) for an internal gear, whose material lies between the teeth and the rim.
  Without a rim diameter the rim is 3 m beyond the root circle (FGPG's default, not from a
  standard). A bore must be below the root diameter and a rim above it.
- **Flank line modifications (ISO 21771-1, 8.4, 8.5.3)** of each flank, in `config.json` or a
  parameter file (no GUI fields yet), for example
  `"flank_line_modifications": {"gear1": {"both": {"C_beta": 0.005}, "left": {"C_H_beta": 0.002}}}`.
  Keys: `C_H_beta` helix angle modification (0 at face I, the amount at face II), `C_beta`
  crowning with its centre `b_C_beta` (mm from face I, default the middle), end reliefs
  `C_beta_I`/`L_C_beta_I` and `C_beta_II`/`L_C_beta_II`, and the twists `S_alpha =
  C_H_alpha_I - C_H_alpha_II` and `S_beta = C_H_beta_Na - C_H_beta_Nf` (ISO leaves the sign of a
  twist open; FGPG's is set by these formulas). `left`/`right` are the flanks of ISO 21771-1,
  4.2.8.2 seen from the datum face; `both` gives both. The 2D section is not changed: these values
  are for the 3D model, and `FlankLineModification.amount()` gives the modification at any point
  of the flank.

### Optional CAD layer

The solid model will use OpenCASCADE through OCP, as an optional install:
`pip install -e ".[cad]"` (pins `cadquery-ocp` 7.9.3.1.1, the release the other BIMM projects
use; OCP has wheels for Python 3.12 to 3.14 only, so nothing is installed on 3.15). Without it
FGPG works as before; nothing outside `fine_gear_profile_generator/cad/` imports OCP, and a test
checks that.

- `cad/occ_outline.py` turns the outline chain into edges: arcs exactly, splines interpolated
  with the chain's end tangents, so tangent joins stay tangent; then wires and the section face
  with its bore or rim.
- `cad/validation.py` checks a shape (BRepCheck validity, solid and face counts, volume, area,
  bounds) and round-trips it through a STEP file written in millimetres.
- `tests/test_cad.py` (marker `step`) builds the face I section of spur, internal, undercut,
  relieved, chamfered and bored gears, compares its area with a dense polygon (within 0.02 %),
  checks the edge tangents, and extrudes prisms that must be valid single solids whose STEP copy
  keeps volume, bounds and the mm unit. CI runs the whole suite without the layer, then installs
  it on Python 3.12 to 3.14 and runs these tests, which must not skip there.

## Tooth tip, internal gears and warnings

- **Tip round:** the tip round (`e·m`) is exported as a true ARC, tangent to the involute and
  the tip circle.
- **Narrow or pointed tips** are corrected automatically, and the change is reported as a
  warning (orange text in the GUI, `Warning:` lines in headless mode, `gearN_notes` in the
  run record):
  - If the tip round does not fit on a narrow tip, its radius is reduced until the two rounds
    meet on the tooth centre line.
  - If the flanks cross before the tip circle (a pointed tooth), the tip circle is reduced to
    the point where they meet, and the tip round is removed. The contact ratio then uses the
    reduced tip.
- **Hob edge radius too large:** the rack (hob) tip round `c·m` must fit on the rack tooth tip,
  `c ≤ (π/2·cos α − 2·d·sin α + b) / (2·(1 − sin α))`, independent of `z` and `x` (0.510 for the
  defaults, 0.361 at α = 25°). A larger `c` is reduced to this value with a warning; the two root
  fillets then meet on the space centre line (full round root). For a ring gear the same check
  applies to the ring's tip round `e`. If the rack would be pointed even with a sharp tip (for
  example α = 35° with d = 1.25), FGPG stops with an error asking for a smaller dedendum or
  pressure angle.
- **Very small gears:** if the root circle diameter `d_f` is not above zero, or the root fillet
  loops past the tooth centre line (so the outline would overlap the next tooth, as with
  z = 3 to 6 and a negative profile shift), FGPG stops with an error asking for more teeth or a
  larger profile shift. A loop of up to 0.01·m is accepted, because it does not show in the
  drawing (z = 3 at x = 0 crosses by 0.6 µm). `tests/test_robustness.py` sweeps z = 3 to 12 and
  x = −0.8 to 0.6 for the rack and shaper fillets.
- **Internal gears** use a negative tooth number for the ring gear, with the signed
  convention of ISO 21771. The ring tip radius is `m·(|z|/2 − a − x)`.
  - The contact ratio uses the internal-pair path of contact. Example: z1 = 18 with
    z2 = −60 at x = 0 gives 1.9361 nominal and 1.6597 over the drawn flanks (see below).
  - The centre distance is shown as a positive value marked "internal".
  - Profile-shift combinations that cannot mesh raise a clear error.
  - The mesh is checked for interference (involute interference, including a ring tip circle
    inside the ring base circle, and trochoid interference). Any finding sets the mesh status to
    "Interference" and is reported as a warning (GUI status line, `Warning (mesh):` lines in
    headless mode, `mesh_warnings` in the run record). The standard pair z1 = 18 with z2 = −60
    above is flagged: its ring tip reaches just below the pinion base circle, so the nominal
    contact ratio 1.9361 is too high. A ring shift of x2 = −0.3 (larger ring tip circle) or a
    24-tooth pinion clears the interference warning, but see the contact ratio over the drawn
    flanks below.
  - The pair is also checked for **trimming interference**, which stops the pinion from being
    put into or taken out of the ring gear in the radial direction. The condition is eq. 5-9
    and 5-10 of SDP/SI, *Elements of Metric Gear Technology* (KHK's article on internal ring
    gears gives the same condition):
    `θ1 + inv αa1 − inv αw − (z2/z1)·(θ2 + inv αa2 − inv αw) ≥ 0`, with
    `θ1 = asin √((1 − (cos αa1/cos αa2)²) / (1 − (z1/z2)²))`,
    `θ2 = asin √(((cos αa2/cos αa1)² − 1) / ((z2/z1)² − 1))`, `z1` the pinion and `z2` the
    ring tooth number (both positive) and `αa1`, `αa2` the pressure angles at the tip circles.
    When it fails, the pair has to be assembled axially. The running mesh is not affected, so
    the mesh status stays as it is and a caution is shown instead (GUI warning text
    `Assembly:`, headless `Warning (assembly):`, `assembly_warnings` in the run record). The
    caution names the smallest ring tooth number that allows radial assembly with the same
    profile shifts. Example: a 30-tooth pinion needs at least 47 ring teeth (x = 0), so
    z = 30 / −45 is flagged and z = 30 / −47 is not. `tests/test_external_references.py`
    reproduces SDP/SI tables 5-3a and 5-3b (smallest internal gear for a pinion cutter with
    and without profile shift) with this condition.

## Tip-to-root clearance

Every pair is checked for the radial clearance between each tip and the mating root circle at the
operating centre distance. Without profile shift it is `(d − a)·m` (0.25·m for the defaults); profile
shift reduces it by `k·m` with `k = x1 + x2 − y` (see *Tip shortening*). When a tip reaches past the
mating root circle, the mesh status is "Interference" and a `Tip interference` warning suggests tip
shortening, a smaller addendum or profile shift, or a larger dedendum. Example: z = 12 / 24 with
x = 0.8 / 0.8 (k = 0.292) is flagged; with tip shortening on it is not. Internal pairs are checked the
same way (pinion tip against the ring root, ring tip against the pinion root).

## Contact ratio: nominal and over the drawn flanks

Two contact ratios are shown for every pair (GUI analysis panel, headless output, run record):

- **Nominal** (`contact_ratio`): the usual value from the path of contact between the two tip
  circles. It assumes involute contact over the whole path.
- **Over the drawn flanks** (`contact_ratio_drawn_flanks` in the run record; GUI
  *Contact Ratio (drawn flanks)*): each gear only takes part where its involute is actually
  drawn, from the start of the involute (SOI, where the root fillet ends) to the tangent point
  of the tip round. The value is the overlap of the two parts on the line of action divided by
  the base pitch, so it is never higher than the nominal value. The tip rounds alone make it a
  little lower, for example 1.4784 instead of 1.5471 for the default pair.

When a tip meets the mating gear outside its drawn involute (below its SOI, or past the base
circle; for a ring gear past the end of its flank), that part of the path is not involute
contact and a caution is shown (GUI warning text `Contact:`, headless `Warning (contact):`,
`contact_warnings` in the run record). The caution does not change the mesh status.

A contact ratio below 1 also gives a caution: the nominal one (for example z = 5 / 30 with x1 = 1.0,
0.929), or, if only that one is below 1, the one over the drawn flanks (for example an undercut
pinion z = 8 / 30, x = 0, 0.860).

| Pair (m = 1, defaults) | Nominal | Drawn flanks | Caution |
|---|---|---|---|
| z = 18 (x = 0.2) / 36 (x = 0), default | 1.5471 | 1.4784 | no |
| z = 18 / −60, x = 0 | 1.9361 | 1.6597 | ring tip past the pinion base circle |
| z = 18 / −60, x2 = −0.3 | 1.8057 | 1.6327 | ring tip below the pinion SOI |
| z = 24 / −60, x = 0 | 1.9722 | 1.6912 | ring tip below the pinion SOI |
| z = 12 / 24, x = 0 | 1.5111 | 1.2062 | gear 2 tip past the pinion base circle (undercut pinion) |
| KHK table 4.3, m = 3, z = 12 / 24, x = 0.6 / 0.36 | 1.3478 | 1.3008 | no |

## Inspection dimensions

Every run also gives the dimensions used to check tooth thickness on a drawing, for the
tooth thickness FGPG draws (profile shift `x` and backlash factor `b`):

- **Span measurement `W` over `k` teeth** (base tangent length), external gears only.
  `k` is chosen with KHK's rule `k = z·K(x/z) + 0.5` (halves rounded down, as in the usual
  tables). If the anvils would then touch the root fillet or the tip round, another `k` is
  chosen; if none fits, a note says to use the pin measurement. `b` reduces `W` by `b·m`.
  Span measurement does not apply to an internal gear; the result says so.
- **Measurement over pins `M`** (external gear) or **between pins** (internal gear). For a
  spur gear, balls of the same diameter give the same `M`. Odd tooth numbers use the usual
  `cos(90°/z)` factor. By default the ideal pin is used: it touches the flanks on the circle
  `d + 2·x·m`. Enter a real pin size to get `M` for that pin. FGPG checks that the pin
  touches the involute flank, does not sit on the root, and stands out past the tip circle so
  it can be measured; otherwise a note explains what to change.

Where to find them: the **Inspection Dimensions** panel in the GUI (pin diameters for gear 1
and gear 2, blank = ideal pin), `span W` and `M` lines in headless mode
(`--pin-diameter`, `--pin-diameter-2` set the pins), and `gear1_inspection` /
`gear2_inspection` in the run record. Internal gears use FGPG's signed convention, so a ring
shift of `+x` in KHK is `-x` here.

**Helical gears.** All inputs are normal-plane values, and:

- the tooth thickness is the normal circular thickness on the reference circle;
- `W = m_n·cos α_n·(π·(k − 0.5) + z·inv α_t) + 2·x_n·m_n·sin α_n − b·m_n`, measured normal to
  the teeth (the transverse span of the drawn section times `cos β_b`). The anvils touch where
  the transverse roll length is `W / (2·cos β_b)`, and `k` is chosen so that this is near the
  circle `d + 2·x_n·m_n`. With a face width given, a note warns when it is shorter than
  `W·sin β_b`, the length the anvils need along the teeth;
- `M` is measured over two **balls** (a pin does not fit a helical space):
  `inv φ = inv α_t + d_p / (z·m_n·cos α_n) − e_t/d`, `M = d_b / cos φ + d_p` (times
  `cos(90°/z)` for odd `z`), with the transverse base diameter `d_b`. The ball touches the flank
  at the transverse roll `tan φ − d_p·cos β_b / d_b`; the ideal ball touches on `d + 2·x_n·m_n`
  (KHK sizes it from the virtual tooth number instead, which gives a slightly different ball);
- an internal helical gear is measured **between two balls**:
  `inv φ = inv α_t + e_t/d − d_p / (|z|·m_n·cos α_n)`, `M = d_b / cos φ − d_p` (times
  `cos(90°/|z|)` for odd `z`), contact at the transverse roll `tan φ + d_p·cos β_b / d_b`. As for
  a spur ring, no span `W` is given.

`tests/test_helical_inspection.py` checks the ball measurement in 3D: the flank is built as an
involute helicoid and the distance from the ball centre to it equals the ball radius (1e-9 mm),
at the reported contact point, for external gears and for rings (between balls). It also checks `W` against the spur formula on the transverse
section and the choice of `k`.

`tests/test_inspection.py` checks the formulas against KHK's worked examples (span over 4 teeth
of z = 24, x = +0.4; ideal pin and over-pin measurement of z = 20; ideal pin and between-pin
measurement of an internal z = 40). No published example with an odd tooth number, a shifted
pin case or backlash thinning was found, so those cases are checked by placing the pins on the
outline FGPG draws and comparing with the formula.

### Tooth thickness limits

Give the upper and lower limit deviations `E_sns` and `E_sni` of the normal tooth thickness on
the reference cylinder (ISO 21771-1, 9.4), in mm, to get the inspection dimensions at both
limits (GUI: *Thickness Dev., E_sns* / *E_sni* under each gear; `config.json`:
`thickness_upper_esns`, `thickness_lower_esni` and `..._esns2`, `..._esni2` for gear 2;
headless: `--thickness-upper`, `--thickness-lower`, `--thickness-upper-2`,
`--thickness-lower-2`). Give both limits of a gear or neither; blank (the default) gives no
range, so nothing else changes.

- The deviations are measured from the nominal thickness `s_n = m_n (π/2 + 2 x tan α_n)`
  (no backlash): `s_ns = s_n + E_sns`, `s_ni = s_n + E_sni`. They are usually negative.
- `W` at a limit is `W(b = 0) + E·cos α_n`, over the same `k`; `M` uses the same pin or ball.
  A deviation acts like the backlash factor `b = −E·cos α_n / m_n`.
- The generating profile shifts `x_Es = x + E_sns / (2 m_n tan α_n)` and `x_Ei` (9.5) are in the
  run record.
- The tooth is still drawn with the backlash factor `b`, which is the deviation
  `E_sn = −b·m_n / cos α_n`. When that lies outside the limits, a note gives the range of `b`
  that draws the tooth inside them.

The results are the `span W limits` and `M limits` lines (upper limit first) and
`thickness_limits` in `gear1_inspection` / `gear2_inspection` of the run record. For a ring,
a thicker tooth makes `M` between pins smaller.

## Checks against published examples

`fine_gear_profile_generator/tests/test_external_references.py` compares FGPG with worked examples from KHK's Gear
Technical Reference (tables 4.3, 4.6 and 4.7) and AGMA 918-A93 (tables 2B and 8B): operating
pressure angle, centre distance, working pitch, tip and root diameters, contact ratio and tooth
thickness. KHK and AGMA give the profile shift of an internal gear with the opposite sign to
FGPG. An AGMA tooth thinning Δsn corresponds to a backlash factor b = Δsn·cos α.

KHK shortens the tips of a profile-shifted pair to keep the clearance at 0.25·m. FGPG matches its
tip diameters (44.840 and 79.400 mm in table 4.3) when tip shortening is switched on, and gives the
nominal tips (45.600 and 80.160 mm) when it is off, which is the default.

## Known limitations

- Helical gears: no 3D model is made. The shaper fillet of a helical gear uses a full elliptical tip but an offset
  protuberance flank, like the spur model.
- `Y_F·Y_S` is an estimate for comparing fillets of one tooth, not a full ISO 6336 rating, and
  is not given for an internal gear.
- For a spur pair whose contact ratio over the drawn flanks is 2 or more, `Y_F·Y_S` is still
  taken with the load at SAP + one base pitch, and the deep tooth factor `Y_DT` is not applied;
  a note says so. Below 1 there is no single tooth contact and no estimate is given.
- A ring gear with the rack fillet (`rack_trochoid`) gets a note: a real ring gear is cut by a
  shaper cutter (ISO 21771-1, clause 11), so the rack root is an approximation. Use
  `shaper_trochoid` for the generated root.
- Protuberance is modelled as a tip round shifted towards the flank. The finite length of a
  real protuberance flank is not modelled.

## Reference

Van Gerpen, H.; Reece, C. K. (1989). *Form Diameter of Gears.* Gear Technology, May/June 1989.

Lian, G. (2006). *Determining the Shaper Cut Helical Gear Fillet Profile.* Gear Technology,
Sep/Oct 2006.

ISO 21771-1:2024 (gear geometry; mating-optimised fillet) and ISO 6336-3:2019 method B
(root stress factors).

The full list of sources, with where to obtain them, is in [docs/REFERENCES.md](docs/REFERENCES.md).
The documents themselves are copyrighted and are not included in this repository.
