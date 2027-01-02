# Fine Gear Profile Generator (FGPG) 2.6.0

FGPG generates precise 2D tooth profiles of spur and helical gear pairs, external and internal
(helical gears are drawn in the transverse section, see [Helical gears](docs/gear-data.md#helical-gears)), and exports
them as DXF (CAD) and PNG (preview). Each tooth is assembled from exact primitives: involute flanks and root fillets as fit-point SPLINEs, and the tip and root
circles as ARCs.

With the optional CAD layer it also writes the gear solids as STEP files
([3D solids as STEP](#3d-solids-as-step)), with profile and flank line modifications (ISO 21771-1, 8.3 to 8.5),
and straight and spiral bevel pairs, from the GUI or the command line, as STEP files and a DXF drawing
([Bevel gears](docs/bevel.md)). A spur or helical rack can take the place of gear 2
([Rack and pinion](docs/rack.md)). A sun, its planets and a ring can be designed as one set
([Planetary gear sets](docs/planetary.md)), and so can the disc, ring pins and output holes of a cycloidal reducer
([Cycloidal reducers](docs/cycloidal.md)), with the [load on its ring pins](docs/cycloidal-load.md). Given a torque, it reports the
Hertz contact stress and, given the load factors, ISO 6336 load capacity reference values
([Hertz contact stress](docs/gear-data.md#hertz-contact-stress)); given a ball end mill, the machining-centre
passes over the fillet as a tool path CSV
([Machining centre](docs/fillets.md#machining-centre-the-fillet-within-a-ball-end-mill-issue-41)).

The root fillet can be generated in three ways, chosen per gear:

| Method | Model | When to use |
|---|---|---|
| `rack_trochoid` (default) | Fillet cut by a rack / hob with tip radius `c·m` | Hobbed gears |
| `shaper_trochoid` | Fillet cut by a pinion-type shaper cutter with `n0` teeth (gear–gear generation, Lian 2006) | Shaped external and internal gears, spur and helical (a ring needs a cutter with fewer teeth than the ring; see [Internal gears](docs/fillets.md#internal-gears)) |
| `mating_optimized` | Largest circular-arc fillet that clears the mating tooth over the whole mesh (see [Mating-optimised fillet](docs/fillets.md#mating-optimised-fillet-mating_optimized)) | Moulded, sintered, EDM-cut or ground-to-profile gears, external and internal pairs, spur and helical; highest root strength |

For every method FGPG also reports the root strength factor `Y_F·Y_S` (see [Root strength](docs/fillets.md#root-strength-y_fy_s-of-every-fillet-method)),
the contact ratio, the mesh and assembly checks and the inspection dimensions.

---

## Getting started

### Windows (easiest)

1. Download the repository (green **Code** button → *Download ZIP*) and unzip it, or `git clone` it.
2. Double-click **`install_windows.bat`** (once). It
   - looks for Python 3.14, 3.13 or 3.12 and uses it. If none is found, it installs Python 3.14
     with `winget` (or 3.13 if 3.14 is not available). Python 3.14 is the newest version the
     optional 3D layer runs on. If it finds 3.12 or 3.13, it keeps that version and offers 3.14
     as an optional upgrade; if it finds only 3.15, it offers 3.14 (3.15 works for 2D only),
   - creates a private environment in `.venv` and installs the packages,
   - offers the optional 3D layer (OpenCASCADE, about 130 MB to download; see
     [Optional CAD layer](#optional-cad-layer)). 2D drawings work without it,
   - runs a quick test generation into `result/`.

   Without prompts: `set FGPG_NONINTERACTIVE=1`; then `FGPG_CAD=1` installs the 3D layer
   (`FGPG_CAD=0` or no value skips it), and `FGPG_PYTHON` can name the `python.exe` to use.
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
python -m fine_gear_profile_generator.main --headless --tip-shortening    # see "Tip shortening" in docs/inputs.md
python -m fine_gear_profile_generator.main --headless --params result/FGPG_..._params.json
python -m fine_gear_profile_generator.main --headless --params result/FGPG_...json --z1 21 --x1 0.3
python -m fine_gear_profile_generator.main --headless --module 1.5 --z1 13 --z2 -41
python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --rack-teeth 30   # a rack in place of gear 2, see docs/rack.md
python -m fine_gear_profile_generator.main --headless --planetary --module 2 --z1 24 --z2 18 --x1 0 --ring-addendum 0.8   # sun, planets and ring, see docs/planetary.md
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_reducer.json   # see docs/cycloidal.md
python -m fine_gear_profile_generator.main --headless --center-distance 27.5   # see "Given centre distance" in docs/inputs.md
python -m fine_gear_profile_generator.main --headless --addendum-2 0.8 --dedendum-2 1.4   # see "Basic rack of gear 2" in docs/inputs.md
python -m fine_gear_profile_generator.main --headless --thickness-upper -0.05 --thickness-lower -0.12   # see "Tooth thickness limits" in docs/gear-data.md
```

[`examples/`](examples/README.md) holds ready-made parameter files for typical gears (spur, helical, internal,
herringbone, rack, planetary, cycloidal, highest root strength) with the commands to run them, and `--help` lists all options by subject.

Without `--params` a headless run uses the defaults in `config.json`. `--params FILE` reads the
same files as the GUI's **Load**: a saved parameter file, an old `Inputs.dat` or a result
`.json`, so a result can be run again headless (the run record of the new run holds the same
inputs and results). Values the file does not hold come from `config.json`. The other options
override the file: `--module`, `--z1`, `--z2`, `--x1`, `--x2`, `--center-distance`,
`--addendum-2`, `--dedendum-2`, `--hob-edge-2`, `--tooth-edge-2`, `--thickness-upper`,
`--thickness-lower`, `--thickness-upper-2`, `--thickness-lower-2`, `--pressure-angle`,
`--backlash`, `--addendum`, `--dedendum`, `--hob-edge`, `--tooth-edge`, `--mating-allowance`, `--tool-radius`, `--tool-neck`, `--tool-scallop`, `--tool-machine`, `--tool-entry`, `--tool-holder`, `--tool-length`,
`--fillet-method-2`, `--cutter-tip-radius`, `--cutter-protuberance`, `--cutter-protuberance-angle`, `--cutter-shift`, `--fillet-method`,
`--cutter-teeth`, `--tip-shortening`, `--pin-diameter`, `--pin-diameter-2`, `--dxf-reference`,
`--dxf-sections`, `--step`, `--step-tolerance`, `--tool-shapes`, `--skiving-teeth` (and `-shaft-angle`, `-rake-angle`, `-relief-angle`, `-profile-shift`, `-width`), `--shape-tolerance`, `--speed`, `--torque`, `--elastic-modulus`, `--poisson` (and `-2`), the ISO 6336 inputs (`--ka`, `--kv`, `--khb`, `--fby`, `--kha`, `--fpb`, `--ya`, `--sigma-hlim`, `--sigma-flim`, `--znt`, `--ynt` (and `-2`), `--z-other`, `--y-other`, `--sh-min`, `--sf-min`), `--profile-slope`, `--profile-crowning`, `--profile-crowning-diameter` (and `-2`),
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
appended, also when several runs start together (each headless run holds its name from the
start) and when only one file of an earlier run is left. The same holds for bevel pairs.
Headless runs can choose the name with `--name`; files of that name are replaced.

An option that would have no effect stops a headless run with an error before anything is
written, instead of being ignored: a spiral bevel option without `--spiral-angle`, a
cylindrical gear's option with `--bevel` (or the other way round), a gear 2 option that a rack does not
have with `--rack`, or an option without the
one it depends on (`--helix-hand` without a helix angle, `--cutter-teeth` without a shaper
fillet, `--herringbone-gap` without `--herringbone` ...). Values in `config.json` or a parameter
file may stay unused. An unknown option or a wrong value stops the run with the reason in one line,
the nearest option names if there are any, and exit code 2; `--help` lists all options by subject, with examples.

The DXF holds each gear on its own layer, so either can be hidden, locked or recoloured in CAD:
`GEAR_1` (blue) and `GEAR_2` (red); the entities take the layer colour. Each gear is one closed
chain of splines and arcs (every entity end meets the next one within 1e-6 mm). Headless
`--dxf-reference` adds a grey `REFERENCE` layer with the operating pitch circles, the two gear
centres and the line of centres. `tests/test_dxf_layers.py` reads the files back with ezdxf.

### Cutting tool shapes

Headless `--tool-shapes` (**Tool Shapes** in the GUI, frame 2) also writes the cutting tools that make the two gears
as drawn: the rack or hob, the shaper cutter or the largest ball end mill of the root, by the root fillet method, and a
power skiving cutter for each gear. They are DXF files (with `--step` STEP files too), with their main dimensions in
`<name>_tools.txt`. See [Cutting tool shapes](docs/tools.md).

### 3D solids as STEP

Headless `--step` (or **STEP 3D Solids** in the GUI) also writes the gear solids as STEP files
in millimetres, with the same base name:

```
<name>.step         both gears in mesh, as the DXF places them (parts "Gear 1" and "Gear 2")
<name>_gear1.step   gear 1 alone, in its own frame
<name>_gear2.step   gear 2 alone, in its own frame
```

Each gear's axis is z, its datum face I faces +z and the gear extends over its face width to -z
(see [3D model inputs](#3d-model-inputs)). The solids carry the bore or rim and the flank line
modifications. It needs the optional 3D layer ([Optional CAD layer](#optional-cad-layer)) and the
face width (`--face-width`, the GUI's *Face Width*); without the layer a headless run stops with
the install hint before writing anything, and the GUI writes the 2D files and says why no STEP
file was written. A helical pair takes a few seconds more.

```
python -m fine_gear_profile_generator.main --headless --face-width 10 --helix-angle 15 --step
```

`--step-tolerance` (mm, with `--step`; **STEP Tolerance** in the GUI, frame 2, with **STEP 3D Solids**) writes lighter files for display and assembly: every
tooth surface stays within that distance of the full model, which is the default (0). FGPG lofts one
tooth with fewer points and sections until just within the tolerance, measures it against the full
model between the lofted sections, builds the gear that way and reports the distance (`STEP accuracy`
lines). It also leaves out the copies of the edges in the parameters of their faces, which CAD works
out again. The DXF does not change. Values from 0.0001 to 0.05 mm; use the full model for machining.
Module 2 examples, file sizes of the pair in mesh:

| Pair | full model | `--step-tolerance 0.001` |
|---|---:|---:|
| Herringbone 14/42, 25°, B = 30 mm, rounded middle | 19.0 MB | 6.1 MB |
| the same with `--herringbone-relief 0.02` | 31.1 MB (126.5 MB before FGPG shared the sections' knots) | 6.6 MB |
| Spiral bevel 18/36, 35°, b = 11 mm | 19.1 MB | 6.0 MB |
| Straight bevel 18/36, b = 11 mm | 9.2 MB | 3.6 MB |

**Straight bevel gears** (issue #45): `--bevel` makes a straight bevel pair
generated by a crown gear and writes `<name>.txt` (blank data of both gears), `<name>.dxf` (a
drawing: the axial section and the teeth on the developed back and pitch cones, see below),
`<name>.png` (its preview) and, with `--step`, the three STEP files. `--module` is the outer transverse module (at the heel);
`--shaft-angle` (default 90), `--pressure-angle`, `--addendum`, `--dedendum`, `--hob-edge`
(edge radius of the crown gear's tooth), `--backlash` (default 0, see
[Backlash](docs/bevel.md#backlash)), `--x1`, `--x2`, `--bore`, `--bore-2` apply. Each gear's
apex is at the origin, its axis +z; in `<name>.step` the common pitch plane is z = 0. The bevel
teeth use their own point counts (80 per fillet, 120 per flank, well within 0.001 µm);
`--shape-tolerance` does not apply to them and is refused. `--bevel-tip-cone parallel` runs each tip
cone parallel to the mate's root cone (Gleason: the same clearance along the whole face; also for
spiral pairs with tapered depth) instead of through the apex, the default; the flanks and roots do
not change. The report warns (and the files are still written) when the tips reach the mate's root
cone or cut into its root fillets, or when `x1 + x2 > 0` makes the teeth too thick for the pitch;
`--x2` is -x1 unless given.
See [Bevel gears](docs/bevel.md).

```
python -m fine_gear_profile_generator.main --headless --bevel --z1 20 --z2 40 --module 3 --face-width 22 --bore 10 --step
```

With `--spiral-angle` (mean spiral angle), `--spiral-hand` (gear 1, default right) and
`--cutter-radius` (default R_m) the pair is a face-milled spiral bevel pair, of uniform depth or,
with `--bevel-depth tapered`, with face and root cones through the apex (the same flanks, still
exactly conjugate); `--bevel-cutting face-hobbing` (with `--blade-groups`, default 5) cuts it by
face hobbing (continuous indexing, extended-epicycloid tooth lines; still exactly conjugate).
Contact localisation: `--lengthwise-crowning`, `--bevel-profile-crowning`,
`--bevel-bias`, `--blade-angle-relief` (each with a `-2` for gear 2; default 0).

```
python -m fine_gear_profile_generator.main --headless --bevel --z1 12 --z2 20 --module 2 --face-width 6 --spiral-angle 35 --bore 4 --step
```

In the GUI, frame **1.6. Bevel Gear Pair**: with **Bevel gear pair** ticked, Run makes the bevel
pair from m (outer transverse module), z1, z2, alpha, x1, a, d, the face width and the bores of
the frames above, and the frame's shaft angle, x2 (blank = -x1), backlash factor (blank = none; the
factor of frame 1 is for cylindrical gears), edge radius (blank = 0.2),
spiral angle (blank = straight bevel), spiral hand, cutter radius, blade groups, tooth depth (uniform or
tapered), tip cone (through the apex or parallel to the mate's root cone), cutting (face milling or hobbing) and, folded, the contact localisation (0 = none). The report shows the blank data, notes and (localised pairs) the
contact pattern; STEP 3D Solids, STEP Tolerance and DXF Reference Layer apply.

The bevel DXF shows each view with a text that says what it is (layers `BEVEL_1`, `BEVEL_2`,
`BEVEL_ROOT_1/2` dashed, `BEVEL_BEYOND_1/2` dashed, `TEXT`, `DIMENSION`, `REFERENCE` on request), all exact:

- the axial section through both axes, gears in mesh: blank outlines (face, root, front and
  back cones, faces, bore);
- three teeth of each gear on the back cone (square to the pitch cone) at the heel, for spiral
  bevel gears also at the mean point and the toe, developed (rolled out flat, which keeps
  lengths): the real intersection with the generated teeth, not the Tredgold approximation;
- three teeth of each gear on the pitch cone, developed: the tooth traces from toe to heel.
- tooth 0 of each gear in the normal plane at the mean point, with the chordal thickness and
  chordal addendum as dimensions (layer `DIMENSION`; FGPG's definitions, also in the report;
  on a narrow face the part beyond the face width is dashed on `BEVEL_BEYOND_n`, and where the
  chord or the tip lies beyond it the values are marked not measurable).

### Shape tolerance

The flank, the root fillet and a tip chamfer are written as splines through a number of points of
the exact curve; the tip round, the root circle and a mating-optimised fillet are exact arcs. The
**shape tolerance** (`shape_tolerance` in `config.json`, **Shape Tolerance** in the GUI,
`--shape-tolerance` headless) is the largest distance allowed between a spline and the exact
curve. The number of points of each curve is chosen from it for each gear, from its module, teeth
and curvature. The default is **0.0001 mm** (0.1 µm). This value is FGPG's choice, not from a
standard: it is well below what gear measuring machines resolve (about 1 µm), it is closer than the
segment counts used before at every module, and it needs fewer points than they did up to about
m = 10. Give a larger value for smaller files or a smaller one (at least 0.00001 mm).

Leave the tolerance blank (`null`, or `--shape-tolerance 0`) to draw with fixed **segment counts**
instead (`seg_involute`, `seg_root_r`, `seg_edge_r`; **Seg, involute** and **Seg, root_r** in the
GUI): a curve then gets the same number of points whatever the size of the gear. A parameter file,
result record or `config.json` saved before the shape tolerance existed holds only segment counts;
it is still drawn with them, and so is one saved with the tolerance blank.

With a tolerance the DXF draws the same curves as the STEP model: the root fillet and the flank as
two splines with their exact end tangents (they still meet tangentially), and a relieved flank
split where its relief starts. One spline over both cannot follow the jump of the curvature where
they join. With the segment counts the DXF is as before: fillet and flank in one spline, whose end
tangents the CAD program estimates.

| Default pair 18/36 (rack fillet), largest DXF shape error | 15 points | tolerance 0.0001 mm | points per curve |
|---|---|---|---|
| m = 1 | 0.00065 mm | 0.00008 mm | 5 to 9 |
| m = 3 | 0.0020 mm | 0.00007 mm | 6 to 12 |
| m = 10 | 0.0065 mm | 0.00009 mm | 7 to 16 |

The report gives, for each gear, the largest shape error by curve and the points used, with or
without a tolerance (`Shape (Gear n)` lines headless, `gear1_shape` / `gear2_shape` in the run
record). The error is the largest distance from the spline to the exact curve, the spline read
as CAD builds it from the DXF fit points (`ezdxf.math.fit_points_to_cad_cv`) and as the STEP model
interpolates it (with exact end tangents), the exact curve being the same curve drawn with 1000
points (see `core/segmentation.py`).

What follows the tolerance:

| Output | Shape tolerance |
|---|---|
| DXF and STEP of spur, helical, herringbone and internal gears, every fillet method | yes, in the transverse section |
| `--dxf-sections` (transverse, normal and axial section) | yes, each section on its own |
| STEP with flank line modifications | yes for crowning, slope, end relief, triangular end relief (the flank is two splines that meet where it starts) and twist; a topographical modification has a corner inside the flank, which its spline rounds by up to about 0.6 µm for 10 to 20 µm of modification |
| STEP between the lofted sections | no: sections at fixed steps (about 0.01 µm, see `cad/solid.py`; with a triangular end relief within 0.1 µm, measured up to 0.07 µm for 30 µm of relief) |
| STEP with `--step-tolerance` | its own tolerance, on top of the shape tolerance |
| End mill check and tool path | no: their own steps, on the tooth drawn with 1000 points |
| Bevel gears | no: fixed counts, `--shape-tolerance` is refused. Their DXF splines are within about 0.05 µm; at the toe of an undercut pinion up to 0.4 µm at m = 10 |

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
Xvfb). It also runs `install_windows.bat` on Windows runners with Python 3.14 (with the 3D layer
and its solid and STEP tests) and 3.15 (2D only).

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
`mating_optimized`, see [Mating-optimised fillet](docs/fillets.md#mating-optimised-fillet-mating_optimized); `mating_allowance` is that method's
centre distance allowance in x m; `mating_tool_radius` is the ball end mill radius in mm that the
fillet has to fit on a machining centre, 0 = not checked, and `mating_tool_neck` the diameter of
its neck, 0 = `2 r_T`, and `mating_tool_scallop` the largest scallop height in mm the end mill's
passes are laid out for, written as `<name>_gear1_toolpath.csv`, 0 = no tool path;
`mating_tool_machine` the machine set-up (`3+1`, `3+2`, `4axis`, `5axis`), `mating_tool_entry`
the direction of entry (`radial` or `axial` from the face), `mating_tool_holder` the holder
diameter and `mating_tool_length` the neck length in mm, 0 = not checked; see
[Machining centre](docs/fillets.md#machining-centre-the-fillet-within-a-ball-end-mill-issue-41)). Gear 2 can use its own method with
`root_fillet_method_2` (`null` = same as gear 1). In the GUI it is the *Fillet Method*
field of the mating gear.

Lengths in `defaults` are factors of the module `m`, except the module itself and the centre
position `x_0`, `y_0` (mm). Backlash is shared by both gears; addendum, dedendum, `c` and `e`
are too, unless gear 2 has its own basic rack (see [Basic rack of gear 2](docs/inputs.md#basic-rack-of-gear-2)).

Allowed ranges (checked in the GUI, the headless run and parameter files; a value outside them
stops the run with a message that names the field):

- module `m` > 0 and pressure angle 0° < α < 90°;
- addendum `a` > 0 and dedendum `d` > 0;
- backlash `b`, hob edge radius `c` and tip edge radius `e` ≥ 0 (0 means no backlash or a sharp corner);
- teeth: a whole number with |z| ≥ 3 (negative for an internal gear);
- segment counts ≥ 2 (15 or more is recommended), used when the shape tolerance is blank;
- shape tolerance `shape_tolerance` ≥ 0.00001 mm (default 0.0001 mm), or blank (`null`) or 0 to draw
  with the segment counts (see [Shape tolerance](#shape-tolerance));
- helix angle 0° ≤ β < 45° (`helix_angle_beta`, 0 = spur gear), hand `right` or `left`
  (`helix_hand`, the hand of gear 1; gear 2 has the opposite hand) and face width ≥ 0
  (`face_width` in mm, used for the overlap ratio and the contact lines; 0 = not given);
- speed `speed_n1` ≥ 0 rpm (0 = not given), used only for the velocities in the basic data;
- torque `torque_t1` ≥ 0 N·m on gear 1 (0 = not given), modulus of elasticity `elastic_modulus_e`
  > 0 MPa and Poisson's ratio 0 ≤ `poisson_ratio_nu` < 0.5 (steel, 206000 MPa and 0.3, by
  default; `_e2`, `_nu2` for gear 2, blank = gear 1), used only for the contact stress and the
  relief suggestion.
- ISO 6336 load capacity inputs (all blank by default, so no rating): load factors
  `application_factor_ka`, `dynamic_factor_kv`, `face_load_factor_khb`, `transverse_load_factor_kha`
  (> 0), deviations `mesh_misalignment_fby`, `base_pitch_deviation_fpb`, `running_in_allowance_ya`
  (µm, ≥ 0), limits `contact_limit_shlim`, `bending_limit_sflim` (MPa, > 0; `…2` for gear 2), life
  factors `life_factor_znt`, `life_factor_ynt` (`…2` for gear 2), `other_factors_z`,
  `other_factors_y` and minimum safety factors `min_safety_shmin`, `min_safety_sfmin` (> 0); see
  [ISO 6336 load capacity](docs/gear-data.md#iso-6336-load-capacity-reference-values). Reference
  values until checked against the standard.

## More documentation

The details behind the inputs and results are in `docs/`:

- [Input details](docs/inputs.md): given centre distance, basic rack of gear 2, tip shortening,
  backlash, protuberance hob, tip chamfer, tip and root relief, profile slope and crowning.
- [Root fillets and root strength](docs/fillets.md): how the shaper-cutter fillet works and how it
  was validated (external and internal gears), the mating-optimised fillet, and `Y_F·Y_S` of
  every fillet method.
- [Gear data, helical gears, checks and inspection](docs/gear-data.md): basic gear data
  (ISO 21771-1), Hertz contact stress and relief suggestion, ISO 6336 load capacity (reference values), helical gears, tooth tip and warnings, tip-to-root clearance, contact ratio,
  inspection dimensions and tooth thickness limits, checks against published examples.
- [ISO 6336 check list](docs/iso6336-check.md): every formula and factor of the load capacity
  report to verify against ISO 6336-1, -2, -3 and -5.
- [Bevel gears](docs/bevel.md): straight and spiral bevel teeth generated by a crown gear
  (issue #45), solids and STEP, conventions and checks.
- [Flank modifications on every tooth form](docs/modifications.md): which modifications go with which root,
  tip and gear, how the curves next to the flank follow, checks.
- [Rack and pinion](docs/rack.md): spur and helical racks as parts in mesh with gear 1, inputs, definitions,
  DXF and STEP.
- [Planetary gear sets](docs/planetary.md): sun, planets and ring as one set, assembly condition, one planet for both
  meshes, load sharing and contact pressure, checks.
- [Cycloidal reducers](docs/cycloidal.md): disc, ring pins, clearance, output holes, housing, limits and checks.
- [Cycloidal reducers under load](docs/cycloidal-load.md): pressure and force on every pin, lost motion, hysteresis, lobes without play, and hollow ring pins.
- [Cycloidal reducers that stand machining tolerances](docs/cycloidal-tolerance.md): housing, discs and output pins that give, the tolerance a design stands, the band by place on the lobe.
- [Cutting tool shapes](docs/tools.md): rack or hob, shaper cutter, largest ball end mill and skiving cutter as
  DXF and STEP, inputs, definitions and checks.
- [Herringbone gears](docs/herringbone.md): two helices of opposite hand, gap or rounded middle,
  middle relief, checks.
- [References](docs/REFERENCES.md): the sources and where to obtain them.

## Project structure

```
fine_gear_profile_generator/
  main.py                 entry point (GUI / --headless)
  core/
    options.py            what defines an input once: name, default, limits, file key, command-line option, GUI text
    models.py             dataclasses: GearPairParameters (the inputs of a pair), ShaperCutterParameters, results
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
    mating_fit.py         mating-optimised fillet against modified teeth
    rack_fit.py           mating-optimised roots of a pinion and its rack
    fillet_join.py        generated fillet tangent to a modified flank (issue #146)
    contact_stress.py     Hertz contact stress, stiffness and relief suggestion (issue #40)
    load_capacity.py      ISO 6336 load factors, stresses and safety factors (issue #44, reference values)
    transformations.py    mirror / rotate / translate helpers
    gear_core.py          orchestrates a gear pair
    inspection.py         span measurement W, measurement over/between pins M
    helical.py            helical gears: transverse section, rack fillet with an elliptical tip
    projection.py         axial and normal sections of a helical tooth space (ISO 21771-1, Annex E)
    outline.py            the outline as an oriented chain with roles, flank sides and tangents (for 3D)
    gear_space.py         the drawn tooth space as its tools see it (flanks, root, normals)
    tool_curves.py        lines, arcs and splines of a tool outline
    tool_shapes.py        rack or hob, shaper cutter and largest ball end mill of a drawn gear
    skiving.py            power skiving cutter of a drawn gear
    model3d.py            3D model inputs and frames: datum face, face widths, helix, bore, rim
    rack.py               spur and helical racks in mesh with gear 1: tooth, body, mesh and rolling check
    planetary.py          planetary sets: one planet for the meshes with sun and ring, assembly, rolled check
    planetary_load.py     planetary sets under load: load sharing, contact pressure, transmission error
    cycloidal.py          cycloidal reducers: disc, clearance, play, holes, housing
    cycloidal_load.py     the same under load, and the search for the profile of the lobes
    cycloidal_pins.py     hollow ring pins: give, stresses, and how much the pins should give
    cycloidal_body.py     how housing, discs and output pins give
    cycloidal_stack.py    all discs under load with all that gives
    cycloidal_tolerance.py  random errors, the tolerance a reducer stands, the band by place
    bevel_blank.py        straight bevel pair: inputs, pitch cones, blank angles (issue #45)
    bevel.py              straight bevel teeth generated by a crown gear (exact envelopes)
    spiral_bevel.py       face-milled and face-hobbed spiral bevel teeth generated by a cutter on the cradle
    bevel_fit.py          warnings: do the teeth of a bevel pair fit into each other
    bevel_drawing.py      bevel drawing views: axial section, developed back and pitch cones
  io/                     DXF (ezdxf) and PNG (matplotlib) export (bevel_exporter.py: bevel drawing;
                          tool_exporter.py: cutting tools; rack_exporter.py: rack and pinion;
                          planetary_exporter.py, cycloidal_exporter.py: planetary sets, cycloidal reducers)
  cad/                    optional CAD layer (OCP): outline as edges and faces, gear solids, STEP files
                          (bevel_solid.py, spiral_bevel_solid.py: bevel solids; tool_solid.py: cutting tools;
                          rack_solid.py: racks; planetary_solid.py, cycloidal_solid.py)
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
- **Herringbone:** `herringbone` (two helices of opposite hand, mirror images about the middle
  plane; `face_width` is then the total width B), `herringbone_gap` (mm; 0 = the helices meet),
  `herringbone_round` (mm either side of the middle plane over which the helix turns back
  smoothly, gap 0; 0 = sharp apex), `herringbone_groove_depth` (gap bottom below the root, mm;
  default 0.25 m) and `herringbone_relief` / `herringbone_relief_length` (backlash at the middle).
  The middle planes of both gears must coincide; a herringbone gear's own frame has its middle
  plane at z = 0 (face I at z = B/2), and flank line modifications apply to each helix over b_B,
  mirrored. See [Herringbone gears](docs/herringbone.md).
- **Flank line modifications (ISO 21771-1, 8.4, 8.5.3)** of each flank, in `config.json` or a
  parameter file, for example
  `"flank_line_modifications": {"gear1": {"both": {"C_beta": 0.005}, "left": {"C_H_beta": 0.002}}}`.
  Keys: `C_H_beta` helix angle modification (0 at face I, the amount at face II), `C_beta`
  crowning with its centre `b_C_beta` (mm from face I, default the middle) and
  `crowning_shape` `parabolic` (default) or `arc` ("arc-shaped or parabolic", 8.4.3; the arc
  passes through the centre and `C_beta` at the farther face), end reliefs
  `C_beta_I`/`L_C_beta_I` and `C_beta_II`/`L_C_beta_II` with `end_relief_shape` `linear`
  (default) or `parabolic` ("linear or parabolic", 8.4.1; the parabola starts tangent to the
  flank line at `L_C_beta`), a topographical modification `topography` (8.5.1: `b_y`, the
  transverse sections in mm from face I; `d_y`, the flank lines as diameters in mm; `C`, one row of
  amounts per `b_y` with one value per `d_y`, in mm; cubic-spline interpolation between the grid
  points, the edge values beyond it), triangular end reliefs (8.5.2) `C_Ta` from the roll angle
  `xi_Ta` (deg, at face I) towards the tip and `C_Tf` from `xi_Tf` towards the root (constant
  along the lines of contact, growing linearly with their roll angle to `C_Ta`/`C_Tf` at the
  corner of the usable flank that the last line reaches; the linear growth and where the amount
  is given are FGPG's choice; ISO 21771-1, Figure 44, calls the amounts at the corners `C_Ea` and
  `C_Ef` and places the relief by diameter, length and facewidth), and the twists `S_alpha =
  C_H_alpha_I - C_H_alpha_II` and `S_beta = C_H_beta_Na - C_H_beta_Nf` (ISO leaves the sign of a
  twist open; FGPG's is set by these formulas). `left`/`right` are the flanks of ISO 21771-1,
  4.2.8.2 seen from the datum face; `both` gives both. The 2D section is not changed: these values
  are for the 3D model, and `FlankLineModification.amount()` gives the modification at any point
  of the flank. In the GUI each gear has a folded section *Flank line modifications, 3D* with
  these keys for both flanks (issue #43); a file with different left and right flanks or a
  topography keeps that gear's values as given, and its fields are disabled with a note.
- **Modified sections (`model3d.modified_section`):** a modification is a depth normal to the
  involute in the transverse section (ISO 21771-1, 8.1), so the section at depth y turns each
  flank point by `C(y, u) / r_b` about the axis, away from the tooth (material off); `u` is the
  profile position along the length of roll, 0 at the root form and 1 at the tip form diameter.
  The root fillet moves with the flank's root end and the tip round or chamfer with its tip end
  (FGPG's choice: the curves that bound a flank go with it, as when the whole tooth space is cut
  to the modified flank); lands keep their circles, and a mating-optimised fillet that spans the
  space goes over from one flank's turn to the other's, tangent to both flanks (its points stay on
  their radii), and so does a full root round of a ring or a full tip round, which the pitch cuts on
  a tooth centre line. The flanks of a pointed tooth end where they meet in
  each section, so its tip diameter changes along the face width (10 µm off both flanks of a tooth with
  z = 12, x = 0.9 lower it by 0.03 mm), and so does the root diameter of a ring with pointed spaces. A
  modification that takes a whole narrow top land off, or gives a pointed tooth one, inside the face
  width stops with an error. The modifications of a flank add up (8.6). A line of
  contact is where the roll angle plus (or minus, as the involute unwinds) the section's helix
  turn is the same; `tests/test_model3d.py` checks that these are straight lines tangent to the
  base cylinder. A triangular end relief starts with a corner along such a slanted line, which one
  surface over the flank would round off by several µm between the sections (issue #127). So the
  flank is two curves in every section, split at that line, and the face width is lofted in pieces
  between the depths where the line leaves the flank (`model3d.triangular_breaks`). There a last strip of
  `0.025·m_n` of the flank stays split so that every section has the same curves. The STEP file is
  larger for it: module 2, 18 teeth, 16 mm, 30 µm of relief: 21 MB instead of 8 MB, 3.5 MB with
  `--step-tolerance 0.0001`. A
  modification that changes along the profile (a twist, a topographical modification, a
  triangular end relief) turns the flank's tangent where it meets the fillet and the tip round
  (by about 1.2° at the fillet for `S_alpha` = 10 µm on a module 1, 18-tooth gear). The fillet
  and the tip curve therefore bend over the last `0.1·m_n` before the flank (`G1_BLEND_LENGTH`)
  so that they meet it tangentially (G1); the bend moves them by well under 1 µm (0.3 µm in that
  example), and beyond it they are the turned plain curves. This is FGPG's choice: ISO 21771-1
  does not say how a fillet meets a modified flank.

### Optional CAD layer

The solid model uses OpenCASCADE through OCP, as an optional install:
`pip install -e ".[cad]"` (pins `cadquery-ocp` 7.9.3.1.1, the release the other BIMM projects
use; OCP has wheels for Python 3.12 to 3.14 only, so nothing is installed on 3.15). On Windows,
`install_windows.bat` installs Python 3.14 and offers this layer
(`fine_gear_profile_generator/requirements-cad.txt`, the same pin). Without it
FGPG works as before; nothing outside `fine_gear_profile_generator/cad/` imports OCP, and a test
checks that.

- `cad/occ_outline.py` turns the outline chain into edges: arcs exactly, splines interpolated
  with the chain's end tangents, so tangent joins stay tangent; then wires and the section face
  with its bore or rim.
- `cad/solid.py` builds the gear solids (issue #42): a spur gear without flank line modifications
  is its face I section swept along -z over its face width; otherwise the gear is lofted through
  its transverse sections, each the face I section with the flank line modifications of its depth
  (`model3d.modified_section`) and turned along the helix (a section at least every 5° of turn, at
  least 5 sections in each piece of the face width between the ends of the end reliefs, or 3 in the
  narrow pieces where a triangular end relief leaves the flank; the
  solid's sections lie within 0.01 µm of the true ones). Modified sections share the knots of their
  splines (`outline.with_common_parameters`): otherwise the loft puts the knots of every section into
  one surface. The bore or rim is a loop of the same section, so each gear is one
  solid sewn from its faces. `placed_solid()` puts a gear in mesh as the DXF does (with an axial
  offset, a helical gear 2 is turned along its helix by the offset so the pair meshes over the
  whole face width), and `write_steps(params, dir, name)` writes `name.step` (both gears in mesh,
  parts "Gear 1" and "Gear 2"), `name_gear1.step` and `name_gear2.step` (each gear in its own
  frame), in millimetres.
- `cad/accuracy.py` measures one lofted tooth against the full model for `--step-tolerance`; each of
  `cad/solid.py`, `cad/bevel_solid.py` and `cad/spiral_bevel_solid.py` has a list of lighter models
  (`LIGHTER`), and the first one within the tolerance is built. `tests/test_step_tolerance.py` checks
  points of the finished solids.
- `cad/validation.py` checks a shape (BRepCheck validity, solid and face counts, volume, area,
  bounds) and round-trips it through a STEP file written in millimetres.
- `tests/test_cad.py` (marker `step`) builds the face I section of spur, internal, undercut,
  relieved, chamfered and bored gears, compares its area with a dense polygon (within 0.02 %),
  checks the edge tangents, and extrudes prisms that must be valid single solids whose STEP copy
  keeps volume, bounds and the mm unit. CI runs the whole suite without the layer, then installs
  it on Python 3.12 to 3.14 and runs these tests, which must not skip there.
- `tests/test_solid.py` (marker `step`) checks the solids of spur, helical (also left-hand with a
  narrower, offset gear 2 and a bore) and internal helical pairs: one valid solid of the section
  area times the face width, sections between the lofted ones within 0.01 µm of the turned face I
  section, no overlap in mesh and the normal backlash as the closest gap, and STEP files that read
  back with the same volumes, the part names and the mm unit. With flank line modifications
  (crowning, helix slope, end reliefs and both twists, spur, helical and internal), the solid's
  sections match the modified sections within 0.01 µm and the solid is smaller than the plain one;
  `tests/test_model3d.py` checks the modified sections themselves (the depth normal to the
  involute, its direction, the profile position, closed outlines).

## Known limitations

- 3D model: with a triangular end relief the solid is within 0.1 µm of the true flank, fillet and
  tip round (elsewhere 0.01 µm).
- `Y_F·Y_S` is an estimate for comparing fillets of one tooth and is not given for an internal
  gear. The ISO 6336 load capacity report built on it gives reference values only: its formulas
  are written without the standard at hand and wait for the checks in
  [docs/iso6336-check.md](docs/iso6336-check.md); `K_v` and the life factors are inputs, and a ring
  gear gets no root rating.
- The Hertz contact stress takes the load as uniform across the face width and shared equally
  by the pairs in contact; profile and flank line modifications, tooth deflection and the load
  factors of ISO 6336 are not counted (see [Hertz contact stress](docs/gear-data.md#hertz-contact-stress)).
  The relief suggestion is the deflection of one tooth pair at that load (ISO 6336-1 stiffness),
  not the result of a loaded tooth contact analysis.
- For a spur pair whose contact ratio over the drawn flanks is 2 or more, `Y_F·Y_S` is still
  taken with the load at SAP + one base pitch, and the deep tooth factor `Y_DT` is not applied;
  a note says so. Below 1 there is no single tooth contact and no estimate is given.
- A ring gear with the rack fillet (`rack_trochoid`) gets a note: a real ring gear is cut by a
  shaper cutter (ISO 21771-1, clause 11), so the rack root is an approximation. Use
  `shaper_trochoid` for the generated root.
- A shaper cutter's protuberance is a tip round shifted towards the flank unless its
  protuberance angle is given (then a secondary involute, ISO 21771-1 11.1.3, for external
  gears and rings; where the round stands is FGPG's convention, see
  [Shaper-cutter fillet](docs/fillets.md#shaper-cutter-fillet-how-it-works)).
- Machining-centre mode (issue #41): the end mill's fit, neck access, holder and passes are
  checked for gears with the mating-optimised fillet, spur and helical, external and ring gears,
  for the set-ups 3+1, 3+2, 4 and 5 axes and a radial entry or one from the face. The surface is
  the unmodified tooth space (no flank line modifications); the machine's travel, the spindle
  and an angle head beyond the room given in the bore are not checked; the tool path is the ball
  centre and tool axis per pass (per level for an entry from the face), not a full CAM program
  (see [Machining centre](docs/fillets.md#machining-centre-the-fillet-within-a-ball-end-mill-issue-41)).

- Herringbone gears: the machining-centre check and tool path cover one helix, not the middle zone
  (see [Herringbone gears](docs/herringbone.md)).

- Bevel gears (issue #45): straight and face-milled spiral bevel gears from the GUI and the
  command line (`--bevel`, `--spiral-angle`: report, DXF drawing and STEP). Spiral bevels have uniform
  or tapered depth (`--bevel-depth`; tapered: cones through the apex, FGPG's convention; `--bevel-tip-cone parallel` for
  Gleason's tip cones); contact
  localisation by lengthwise and profile crowning, bias and blade angle change
  (`--lengthwise-crowning`, `--bevel-profile-crowning`, `--bevel-bias`, `--blade-angle-relief`,
  default 0: exact conjugate teeth with line contact). Where gear 2's slot is narrower at the toe than its
  two edge rounds, the root fillets meet in a crease (reported; ISO 23509's slot width limits
  are not checked). No load capacity.
  Tapered depth, sizes at the heel and the blank's front and back faces are FGPG's conventions
  until they are checked against ISO 23509-1 (see [Bevel gears](docs/bevel.md)).

## License

FGPG is free software under the GNU General Public License, version 3 only (`GPL-3.0-only`,
[LICENSE](LICENSE)), Copyright (c) 2025 star-8020. It comes without any warranty. You may use, change and
sell it; if you pass on FGPG or a changed version of it, the GPL asks you to do so under the same
licence and with the source code.

The basic tooth outline calculation corresponds to [FGPG2](https://github.com/dymaxionkim/FGPG2) by
dymaxionkim and its other authors (GPL-3.0), and FGPG is distributed as a modified version of it.
[NOTICE](NOTICE) lists the corresponding parts, what FGPG changed and since when, and the licence of
earlier versions.

The files FGPG writes (DXF, PNG, STEP, CSV, JSON and reports) hold the calculated geometry, values and
labels, not the program's code, so the program's licence does not cover them: drawings and models of
your gears are yours to use as you like.

## Reference

Van Gerpen, H.; Reece, C. K. (1989). *Form Diameter of Gears.* Gear Technology, May/June 1989.

Lian, G. (2006). *Determining the Shaper Cut Helical Gear Fillet Profile.* Gear Technology,
Sep/Oct 2006.

ISO 21771-1:2024 (gear geometry; mating-optimised fillet) and ISO 6336-3:2019 method B
(root stress factors).

The full list of sources, with where to obtain them, is in [docs/REFERENCES.md](docs/REFERENCES.md).
The documents themselves are copyrighted and are not included in this repository.
