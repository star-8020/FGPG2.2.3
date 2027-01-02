# FGPG: Examples

Ready-made inputs for typical gears. Run the commands from the repository root (the folder that holds `config.json`);
the files are written to `result/` unless `--output-dir` names another folder. In the window, **Load** opens the same
parameter files.

| File | Gears |
|---|---|
| [`spur_pair.json`](spur_pair.json) | Spur pair 18/45, module 2, with profile shift ±0.3 and tooth thickness limits for the span and pin measurement |
| [`helical_pair.json`](helical_pair.json) | Helical pair 21/43, 20°, with tip relief on both gears and lead crowning on gear 1 |
| [`internal_pair.json`](internal_pair.json) | Pinion 20 in a ring of 60 teeth, both cut by a shaper cutter with 25 teeth |
| [`strong_root_pair.json`](strong_root_pair.json) | Spur pair 15/40, module 3, with the root fillet fitted to the mate for the highest root strength |
| [`herringbone_pair.json`](herringbone_pair.json) | Herringbone pair 18/42, 25°, with a gap of 6 mm in the middle |
| [`rack_and_pinion.json`](rack_and_pinion.json) | Helical pinion 20, 15°, with a rack of 30 teeth |
| [`planetary_set.json`](planetary_set.json) | Helical planetary set, 15°: sun 24, three planets 18, ring 60; ratio 3.5 |
| [`cycloidal_reducer.json`](cycloidal_reducer.json) | Cycloidal reducer 11 to 1: 12 ring pins, two discs, 8 output pins |
| [`cycloidal_without_play.json`](cycloidal_without_play.json) | The same without play: lobes searched for a torque of 120 N m, with their load |
| [`cycloidal_hollow_pins.json`](cycloidal_hollow_pins.json) | Cycloidal reducer 39 to 1 with 40 hollow ring pins, whose bore is searched for errors of ±2 µm |
| [`cycloidal_tolerances.json`](cycloidal_tolerances.json) | Cycloidal reducer 11 to 1 whose housing, disc and output pins give too: how far the disc's edge may be off, with limit curves |

Drawing and measurement data:

```
python -m fine_gear_profile_generator.main --headless --params examples/spur_pair.json
python -m fine_gear_profile_generator.main --headless --params examples/strong_root_pair.json
```

With solids as STEP files (needs the [optional CAD layer](../README.md#optional-cad-layer)):

```
python -m fine_gear_profile_generator.main --headless --params examples/helical_pair.json --step
python -m fine_gear_profile_generator.main --headless --params examples/herringbone_pair.json --step --step-tolerance 0.001
python -m fine_gear_profile_generator.main --headless --params examples/rack_and_pinion.json --step
python -m fine_gear_profile_generator.main --headless --params examples/planetary_set.json --step
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_reducer.json --step
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_without_play.json
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_hollow_pins.json
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_tolerances.json
```

With the cutting tools of both gears, here the shaper cutter and a skiving cutter with 25 teeth:

```
python -m fine_gear_profile_generator.main --headless --params examples/internal_pair.json --tool-shapes --skiving-teeth 25
```

An option on the command line goes before the value in the file. This is the first pair with other teeth:

```
python -m fine_gear_profile_generator.main --headless --params examples/spur_pair.json --z1 20 --z2 47
```

Bevel gears have no parameter file; their inputs are options. A straight pair, and a spiral
pair; `--step` works for them too, and takes a few minutes for a straight pair with many teeth:

```
python -m fine_gear_profile_generator.main --headless --bevel --z1 20 --z2 40 --module 3 --face-width 22 --bore 10
python -m fine_gear_profile_generator.main --headless --bevel --z1 12 --z2 20 --module 2 --face-width 6 --spiral-angle 35
```

## Your own file

A parameter file needs only the values that differ from `config.json`; the names are those of its `defaults`, those of a
shaper cutter begin with `shaper_`, those of a rack with `rack_`, of a planetary set's ring with `ring_` and of a
cycloidal reducer with `cycloid_`. **Save** in the window writes a complete one, and the
`.json` file beside every result can be used as one too. `--help` lists all options by subject.
