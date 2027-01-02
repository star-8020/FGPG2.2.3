# FGPG: Planetary gear sets

`--planetary` (**Planetary set** in the GUI, frame **1.8**) designs a sun, its planets and a ring as one set: one
planet shape that fits both meshes, one centre distance, the assembly condition, the room between the planets, and a
check that nothing overlaps while the gears roll. Gear 1 is the sun and gear 2 the planet, with the inputs they have in
a [gear pair](inputs.md); the ring has inputs of its own.

```
python -m fine_gear_profile_generator.main --headless --planetary --module 2 --z1 24 --z2 18 --x1 0 --planets 3 --ring-addendum 0.8 --face-width 20 --step
python -m fine_gear_profile_generator.main --headless --params examples/planetary_set.json --step
```

| File | What |
|---|---|
| `<name>.dxf` | the set in mesh, in the plane of the sun's face I: layers `SUN`, `PLANET`, `RING`, with the bores and the outside of the ring |
| `<name>_sun.dxf`, `<name>_planet.dxf`, `<name>_ring.dxf` | each part alone, a tooth space on +x |
| `<name>.step`, `<name>_sun.step`, `<name>_planet.step`, `<name>_ring.step` | with `--step`: the set and each part (needs the face width) |
| `<name>_load.png`, `<name>_load.csv` | with `--torque`: the [load](#load) along the flanks and over a pitch |
| `<name>.png`, `<name>.txt`, `<name>.json` | preview, report, and the inputs with all values (the GUI's **Load** and `--params` read it) |

`--dxf-reference` adds the layer `REFERENCE`: the operating pitch circles of both meshes, the circle of the planets'
axes and the lines of centres. Lengths are in mm.

## Inputs

| Option (key) | Meaning |
|---|---|
| `--z1`, `--z2` | teeth of the sun and of a planet |
| `--planets` (`planets`) | number of planets `N`, default 3 |
| `--ring-teeth` (`ring_teeth`) | teeth of the ring, a positive number; blank: `z1 + 2 z2` |
| `--x1`, `--x2`, `--center-distance` | as in a pair. The sun and planet set the centre distance `a_w`, and the ring's profile shift follows from it (ISO 21771-1, 5.4) |
| `--planet-spacing` (`planet_spacing`) | `equal` (default) or `nearest`, see [Assembly](#assembly) |
| `--tip-shortening` | shortens the sun and the planet by the `k` of their pair; the planet has the shortened tip in the ring too |
| `--face-width`, `--face-width-2`, `--axial-offset`, `--bore`, `--bore-2` | sun and planet, as in a pair |

The ring takes the value of the sun (gear 1) where its own is blank:

| Option (key) | Meaning |
|---|---|
| `--ring-addendum`, `--ring-dedendum`, `--ring-tool-edge`, `--ring-tooth-edge` | factors `a, d, c, e` (x m_n) of the ring |
| `--ring-fillet-method` | root of the ring. Default: `shaper_trochoid`, since no rack cuts a ring; with a `mating_optimized` sun, `mating_optimized` |
| `--ring-cutter-teeth` | teeth of its shaper cutter. Default: `--cutter-teeth`, at most half the ring's teeth (FGPG's choice) |
| `--ring-face-width`, `--ring-axial-offset`, `--ring-rim-diameter` | width, face I behind the sun's, outside diameter (default: root diameter + 6 m) |
| `--ring-thickness-upper`, `--ring-thickness-lower`, `--ring-pin-diameter` | tooth thickness deviations and measuring pin |
| `--ring-tip-chamfer`, `--ring-tip-chamfer-angle` | tip chamfer; default: none |
| `--ring-tip-relief`, `--ring-tip-relief-diameter`, `--ring-root-relief`, `--ring-root-relief-diameter` | tip and root relief and the diameters where they start |
| `--ring-profile-slope`, `--ring-profile-crowning`, `--ring-profile-crowning-diameter` | profile slope and crowning |

The keys in a parameter file are the options with `_` (`ring_addendum`, …). Flank line modifications are given as for a
pair, those of the ring under `"ring"` in `flank_line_modifications`, or in its folded section in the GUI. Every
modification of [Flank modifications on every tooth form](modifications.md) applies to the three gears.

With a torque, the inputs of the [load](#load):

| Option (key) | Meaning |
|---|---|
| `--torque` (`torque_t1`) | torque of the sun in N m, with the ring standing. Needs the face width |
| `--planet-position-tolerance` (`planet_position_tolerance`) | how far a planet's axis may be off its place along the circle of the planets, ± mm |
| `--planetary-floating` (`planetary_floating`) | the part that finds its own centre: `none` (default), `sun` or `ring` |
| `--planet-pin-stiffness` (`planet_pin_stiffness`) | stiffness of a planet's pin with its bearing and the carrier, N/µm; 0 (default): rigid |
| `--elastic-modulus`, `--poisson`, `--elastic-modulus-2`, `--poisson-2`, `--ring-elastic-modulus`, `--ring-poisson-ratio` | materials of sun, planet and ring. Default: steel, and as the sun |

The speed, the ISO 6336 load capacity, the end mill check, helical sections and tool shapes are not made for a set:
their options are refused on the command line and named in a note when a file has them. For the tools, run the pairs.

## Definitions

`z_s`, `z_p`, `z_r` are the numbers of teeth of sun, planet and ring, all positive.

**Ratios.** Ring standing: sun to carrier `1 + z_r / z_s`. Sun standing: ring to carrier `1 + z_s / z_r`. Carrier
standing: sun to ring `-z_r / z_s` (they turn opposite ways).

### Assembly

A planet fits both meshes only at the multiples of `360° / (z_s + z_r)` from the first one. Equal spacing therefore needs
`(z_s + z_r) / N` to be a whole number; if it is not, FGPG stops and names numbers of planets and ring teeth that fit. With
`nearest` every planet takes the multiple nearest to its equal place, and a note says how far off it is.

The tip circles of two neighbours are `2 a_w sin(θ / 2) - d_a` apart, `θ` the smallest angle between two planets. A set
whose planets overlap is refused, with the number that has room. Below one module there is a warning (FGPG's choice).

Each planet is drawn in the middle of its play against the sun and the ring. The report gives the phase of each mesh: how
far, in pitches, the mesh of each planet is behind that of the first.

### One planet for two meshes

A root cut by a rack or a shaper cutter does not depend on the mate. A `mating_optimized` root does: fitted to the sun
and to the ring, the same planet comes out with two different arcs. The arcs that are tangent to the flank and the root
circle are one family which grows with the diameter where the arc leaves the flank, so the planet gets the one that
leaves it nearer the root: it clears both mates. Example, m = 2, α = 25°, x = 0, 18 / 15 / 48 (issue #123):

| planet | fitted to the sun | fitted to the ring | in the set |
|---|---:|---:|---:|
| start of the involute `d_Ff` | 27.413 mm | 27.223 mm | 27.223 mm |
| root diameter `d_f` | 25.568 mm | 25.264 mm | 25.264 mm |

If one of the two has no such arc, the planet gets the
rack's root and a warning.

### Rolled check

The outlines as drawn are rolled through one pitch, 48 positions at each end of their play, and the deepest overlap is in the
report. Over 0.0005 mm it is a warning. It looks at the section at face I; flank line modifications only take material
off. This check is there beside those of a pair (interference, contact below the start of the involute), which look at the
involutes only.

A ring with the sun's full addendum often reaches below the base circle of a planet; `--ring-addendum 0.8` or a positive
profile shift of the planet avoids that in many sets. FGPG warns and does not change the ring by itself.

## Load

```
python -m fine_gear_profile_generator.main --headless --planetary --module 2 --z1 30 --z2 18 --x1 0 --planets 4 --ring-addendum 0.8 --face-width 20 --torque 100 --planet-position-tolerance 0.01 --planetary-floating sun
```

With `--torque` FGPG works out, at 48 positions of a pitch, how the teeth of all planets carry the load at once, in the
set as drawn. The report, `<name>_load.png`, `<name>_load.csv` and the record give:

- the share of each planet, and `K_γ`, the largest force of a planet over the mean;
- the contact pressure (Hertz) along each flank, with the largest and its place on both flanks;
- the transmission error of the sun, and the largest force on a planet pin;
- for each tip the relief from which a pair comes in and leaves without load. Use it for `--tip-relief` and the like; the
  next run then shows the effect.

**How.** Each pair of teeth in contact is a spring on the line of action, slice by slice along the face width, which only
pushes and only after its clearance is closed. The clearance is what the modifications take off both flanks, read from
the drawn sections, so every profile and flank line modification counts. Forces and movements are those with which
sun, planets and pins are all in balance. The phases between the planets, and between a planet's two meshes, are those of the
set as drawn.

**Stiffness of the teeth.** Bending, shear and compression of the tooth as drawn, with its real root, the give of the body
at its foot, and the flattening of the contact: Weber and Banaschek (1953). For the set m = 2, 24 / 18 / 60 in steel, one
pair of sun and planet has 8.7 to 12.8 N/(mm µm), depending on the place; the usual value `c'` after ISO 6336-1 is 11.7
(14.6 without its factor 0.8). A finite element calculation of the three teeth, made once for this comparison, gives 3 to 14 %
less deflection of a tooth.

**Planets off their places.** With a tolerance, every combination of +, − is tried and the worst shown beside
the set without errors (more than 8 planets: one planet against the others, and every second). An error in the radial
direction hardly matters and is not asked for; an error of tooth thickness or a runout of a planet acts like an error of place.

Example (the command above, 30 / 18 / 66, N = 4, 100 N m, ±0.01 mm):

| | in their places | worst way |
|---|---:|---:|
| `K_γ` | 1.28 | 2.00 |
| largest pressure sun and planet | 762 MPa | 982 MPa |
| transmission error | 0.9 µm | 6.2 µm |

In their places the four planets carry the same on average; the 1.28 is a moment when two of them have one more pair in
mesh than the other two. A tip relief of 0.005 mm on all three parts lowers it to 1.13, for a transmission error of 1.7 µm. A floating sun between three planets levels every error (`K_γ` = 1); with four it can rest on two planets, as here. Then finer
places, softer pins or three planets help.

**Not in it.** Rims, the bodies of the gears and neighbouring teeth are rigid. Contact outside the drawn flanks, at the tip
corners, is left out. The carrier does not tilt. There are no load factors, no root stress and no life: these
wait for the texts of ISO 6336. The sun turns counter-clockwise against the carrier; if left and right flanks are modified
differently, the other way round is different, and a note says so.

## Checks

`tests/test_planetary.py` compares the ratios and angles with the formulas above, rolls every mesh in the set's own
placement with the whole set turning (all planets at once, in another way than the rolled check), and checks that the
planet is one and the same outline in both meshes and that the solids of a set (spur, helical with offsets and unequal
spacing, herringbone) share no volume.

`tests/test_planetary_load.py` turns the drawn outlines until they touch and finds the places of contact of the calculation
there, works the forces out a second way (least complementary energy), and compares the pressure of single contact with
that of the gear pair, and the load sharing with the formula for small errors.
