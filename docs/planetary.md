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

Load and speed, the ISO 6336 load capacity, the end mill check, helical sections and tool shapes are not made for a set:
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

## Checks

`tests/test_planetary.py` compares the ratios and angles with the formulas above, rolls every mesh in the set's own
placement with the whole set turning (all planets at once, in another way than the rolled check), and checks that the
planet is one and the same outline in both meshes and that the solids of a set (spur, helical with offsets and unequal
spacing, herringbone) share no volume.
