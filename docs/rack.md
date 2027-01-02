# FGPG: Rack and pinion

`--rack` (**Rack with gear 1** in the GUI, frame **1.7. Rack**) makes a rack in place of gear 2: a spur or
helical machine part in mesh with gear 1, the pinion. The pinion is the gear 1 that FGPG always draws, with its
own root fillet, profile shift, tip, profile and lead modifications. Each of the two can have a
[root fitted to the other's tip](#roots-fitted-to-the-mate). This is the rack as a part, with its own tip, root,
clearance, backlash, length and body; the rack *tool* that cuts a gear is in [Cutting tool shapes](tools.md).

```
python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --face-width 20 --rack-teeth 30 --rack-height 20 --step
python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --helix-angle 20 --face-width 20 --rack-length 300 --step
```

| File | What |
|---|---|
| `<name>.dxf` | pinion and rack in mesh: the transverse section in the plane of the pinion's face I; layers `GEAR_1` and `RACK` |
| `<name>_rack.dxf` | the rack alone, datum line on the x axis; for a helical rack also three teeth in the normal section, the profile of a form cutter (layer `RACK_NORMAL`) |
| `<name>.step`, `<name>_gear1.step`, `<name>_rack.step` | with `--step`: both in mesh, and each part in its own frame (needs the face width) |
| `<name>_gear1_….dxf`, `<name>_tools.txt` | with `--tool-shapes`: the pinion's [cutting tools](tools.md) (and STEP files with `--step`); a form cutter for the rack is its normal section in `<name>_rack.dxf` |
| `<name>.png`, `<name>.txt`, `<name>.json` | preview, report, and the inputs with all values (the GUI's **Load** and `--params` read it) |

`--dxf-reference` adds the layer `REFERENCE`: the pinion's reference circle, the pitch line it rolls on, the
rack's datum line and the line of centres. Lengths are in mm.

## Inputs

| Option (GUI field, key) | Meaning |
|---|---|
| `--rack-teeth` (*Rack Teeth*, `rack_teeth`) | Number of teeth `N`; the length is `N · p_t`, `p_t = π m_n / cos β`. Blank: as many as the pinion, one turn of it. |
| `--rack-length` (*Rack Length, L*, `rack_length`) | Length in mm, instead of a number of teeth. |
| `--rack-height` (*Rack Height*, `rack_height`) | Height of the whole rack, back to tip line. Blank: 3 m_n of body below the root line (of the form tool). |
| `--rack-fillet-method` (*Rack Root Fillet*, `rack_fillet_method`) | `form_tool` (default): an arc of the radius `c·m_n`. `mating_optimized`: the largest arc that clears the pinion's tip ([below](#roots-fitted-to-the-mate)). |
| `--mating-allowance` (*Mating Fillet Δa*, `mating_allowance`) | allowance `Δa` (x m_n) of a mating-optimised root, for the pinion's and the rack's |

Profile modifications of the rack (ISO 21771-1, 8.3) have inputs of their own, because a gear starts them at
diameters and a rack has none: they start at a **height over the datum line**, positive towards the tip and negative
towards the root. Blank = none.

| Option (GUI field, key) | Meaning |
|---|---|
| `--rack-tip-relief`, `--rack-tip-relief-start` (*Rack Tip Relief*, *Tip Relief Start*) | tip relief `C_αa` in mm and the height where it starts |
| `--rack-root-relief`, `--rack-root-relief-start` (*Rack Root Relief*, *Root Relief Start*) | root relief `C_αf` in mm and the height where it starts |
| `--rack-profile-slope` (*Rack Profile Slope*) | `C_Hα` in mm: positive takes material off towards the tip, negative towards the root |
| `--rack-profile-crowning`, `--rack-crowning-centre` (*Rack Profile Crowning*, *Crowning Centre*) | `C_α` in mm and the height of its centre (blank: the middle of the flank) |

The keys are the options with `_` (`rack_tip_relief`, …). Flank line modifications (8.4) and the twists (8.5.3) are those of
gear 2: `"gear2"` in `flank_line_modifications`, or its folded section in the GUI, over the rack's face width. The right
flank is the one towards +x in the drawing of the rack.

The rack tooth takes the values that gear 2 would have. Blank, the default, is the gear 1 value:

| Option | On the rack |
|---|---|
| `--addendum-2`, `--dedendum-2` | addendum `a·m_n` and dedendum `d·m_n` from the datum line |
| `--tooth-edge-2` | tip round `e·m_n`, tangent to the tip line and the flank (0 = sharp) |
| `--tip-chamfer-2`, `--tip-chamfer-angle-2` | tip chamfer: height `h_K` and pressure angle `α_KP0` of the chamfer; the tip round then lies between chamfer and tip line |
| `--hob-edge-2` | root fillet radius `c·m_n`; a radius too large for the space is reduced to the full round root, with a warning |
| `--face-width-2`, `--axial-offset` | face width of the rack, and its face I behind the pinion's |
| `--backlash`, `--pressure-angle`, `--module`, `--helix-angle`, `--helix-hand` | shared with the pinion; the rack has the other hand |

What a gear pair has and a rack does not use is refused on the command line and named in a note in the GUI:

- `z2`, the profile shift `x2` and the centre distance: a rack has no reference circle; `x1` places it (below). A given
  mounting distance would only change the backlash: the report says by how much (`j_r`).
- Tip shortening: with a rack `x1` moves the axis by exactly `x1·m_n`, so the clearance stays and `k = 0`.
- The fillet method of gear 2 (the rack has its own, above), and its protuberance hob, bore and tooth thickness
  deviations.
- An end mill radius for the mating-optimised root: the check for hard milling is made for spur gear pairs only.
- The profile modifications of gear 2, which start at diameters; the rack has its own (above). A triangular end relief
  and a topographical modification of gear 2 are refused: they are placed by roll angles and diameters.
- Torque, contact stress and load capacity, and `--dxf-sections`.

## Roots fitted to the mate

```
python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --x1 0.2 --rack-teeth 12 --fillet-method mating_optimized --rack-fillet-method mating_optimized
```

`--fillet-method mating_optimized` fits the **pinion's** root to the path of the rack's tip, and
`--rack-fillet-method mating_optimized` the **rack's** root to the path of the pinion's tip. Each is chosen on its own;
both are off by default, and the rack then is the same as before. The aims and rules are those of the
[mating-optimised fillet](fillets.md#mating-optimised-fillet-mating_optimized) of a gear pair:

- The largest circular arc that is tangent to the flank and to the root circle or root line. Once its centre reaches
  the middle of the tooth space it is the full root radius (ISO 21771-1, A.2.4), and the bottom of the space rises. It never goes
  below the root of the form tool.
- It clears the whole other tooth (flank, chamfer, tip round and tip) at every position of the mesh, with the axis
  nearer to the datum line by `Δa = mating_allowance · m_n` and the teeth pressed on the flank; and it
  starts below the part of the flank that the other tooth touches at that distance.
- Profile modifications and chamfers of both parts count: the arc is tangent to the modified flank and clears
  the modified tooth. With both roots fitted, the two are solved together. Flank line modifications move the
  fillet with the flank in each section, as elsewhere, and are not in the check.
- When no arc clears, the usual root is drawn and a note or warning says so; an allowance that leaves no
  backlash stops the run.

The pinion's arc lies in the transverse section, as for a gear pair; the rack's in the **normal** section, which is
the section of the form tool that cuts it, so a helical rack keeps exact arcs. The report and the record
(`pinion_fillet`, `rack_root`) give the radius, where the arc starts, where the contact ends and the risen root. `Y_F·Y_S` is
estimated for the pinion only.

m = 2, z = 20, α = 20°, d = 1.25, c = 0.2, e = 0.1, b = 0.05, Δa = 0.05 (0.1 mm):

| Pinion shift `x1` | Rack root radius, form tool | Fitted | Rack dedendum | Pinion tip to rack root |
|---|---|---|---|---|
| 0 | 0.400 mm | 1.093 mm | 2.646 → 2.359 mm | 0.646 → 0.359 mm |
| 0.2 | 0.400 mm | 1.128 mm | 2.646 → 2.292 mm | 0.646 → 0.292 mm |
| 0.5 | 0.400 mm | 1.174 mm | 2.646 → 2.204 mm | 0.646 → 0.204 mm |

For `x1 = 0.2` the pinion's own fitted root has ρ_f = 1.138 mm and `Y_F·Y_S` 2.56 instead of 3.29 (−22 %), with 0.483 mm between
the rack's tip and the pinion's root. Both roots are the limit of a gear pair: against a gear 2 with more and more teeth, and as
that gear 2, the difference falls in proportion to 1/z2. The tests read the DXF again, roll one
part along the other at the smaller distance, and find the root cleared everywhere and touched within 1.5 µm
(rack) and 2.5 µm (pinion) wherever clearance and not the contact sets the arc.

## Herringbone

With `--herringbone` the pinion and the rack are both herringbone. The definitions are those of
[herringbone gears](herringbone.md), carried over to the rack:

```
python -m fine_gear_profile_generator.main --headless --rack --module 2 --z1 20 --helix-angle 25 --face-width 24 --herringbone --herringbone-gap 4 --rack-teeth 12 --step
```

- Two helices of opposite hand, mirror images about the middle plane of the face width; that plane is where the
  helix changes, and it is the same for both parts (with different face widths `--axial-offset` is `(b1 − b2)/2`).
- With a gap (`--herringbone-gap`): a straight slot across the rack, flat at its bottom, `--herringbone-groove-depth`
  (0.25 m_n) below the root line. Without one the halves meet at a sharp middle, or in a rounded one over
  `--herringbone-round` on either side: every section is the exact one, moved along the rack by the same curve that turns
  the pinion's.
- `--herringbone-relief` takes both flanks of both parts back at the middle. Flank line modifications are
  given for one helix and mirrored; both fitted roots work as well.
- The rack is one solid, and its own frame has the middle plane at z = 0. The DXF sections are those of the helical rack.

## Definitions

- **Tooth.** The rack tooth is the basic rack tooth profile in the normal section (ISO 21771-1, 4.3.2 and 4.3.3):
  straight flanks at `α_n`, a fillet arc at the root. Pinion and rack have the same basic rack and helix angle (5.1),
  which is why blank fields take the gear 1 values.
- **Place.** The datum line stands `r + x1·m_n` from the pinion's axis. Without backlash the teeth then touch on both
  flanks, so this is the centre distance of a gear pair carried on to infinitely many teeth. The pitch line of the mesh
  is the tangent of the reference circle, `x1·m_n` above the datum line.
- **Backlash.** As on a gear ([Backlash `b`](inputs.md#backlash-b)): each flank moves in by `b·m_n / 2` normal to itself,
  because the tool goes `b·m_n / (2 sin α_n)` deeper. The tooth is `b·m_n / cos α_n` thinner on the datum line, the root
  line lies deeper by that infeed and the tip line stays. With the pinion thinned the same way, the normal backlash is
  `j_bn = 2·b·m_n`, along the rack `j_bn / (cos α_n cos β)`, and moving the rack nearer by `j_r = j_bn / (2 sin α_n)`
  closes it (5.6.4, 5.6.5).
- **Modifications.** The amounts are normal to the flank in the transverse section, as on a gear, and add up (8.6). The
  length of roll of a gear's flank is proportional to the height on a rack, so a relief and a slope are linear in the
  height and a crowning is a parabola. The full amounts are reached where the unmodified straight flank ends (the
  report gives both heights). The root fillet and the tip round keep their radii and are tangent to the modified flank;
  a full round root stays one arc that touches both modified flanks and the root line in each section;
  a chamfer moves with the end of the flank. In each transverse section the flank line amount moves the flank, the
  fillet and the tip round the same way. Root line, tip line, place and backlash `b` stay those of the unmodified rack.
- **Ends.** Square to the length. With a number of teeth both ends are in the middle of a tooth space at the datum face I,
  so racks can be set end to end, helical ones too. With a length the teeth are laid out from a tooth in its middle, and
  the ends fall where they fall; a note says so.
- **Hand.** A right-hand pinion has a left-hand rack, as an external gear pair.
- **Frames.** *Rack alone*: the datum line is the x axis, a tooth is centred on x = 0 at face I, the teeth point to +y,
  face I lies at z = 0 and the rack extends to z = −b (herringbone: from z = b/2 to −b/2). *In mesh*: the pinion's axis at (`x_0`, `y_0`), the rack below
  it, a rack tooth on the line of centres.
- **Pin.** The report gives the height over a pin in a tooth space, from the back of the rack, with the pin that touches
  both flanks at the datum line (without modification; between modified flanks the same pin lies deeper).

The place of the rack, the default sizes, the ends and the pin are FGPG's choices; the standard does not fix them.

### Where another program may differ

- **Tip round.** On a helical rack it is an arc `e·m_n` in the section normal to the teeth, on a helical gear an arc in the
  transverse section. So the straight flank ends at a slightly other height than that of a gear with very many
  teeth: for m_n = 1, β = 20°, e = 0.1 and an 18-tooth pinion the contact ratio over the drawn flanks is 1.5095 instead of 1.5112.
- **Root.** The arc of a form tool, or the fitted arc. A rack cut with a pinion-type cutter has another root curve, which FGPG does not draw.
- **Ends.** A rack given by its length can end in the middle of a tooth.
- **Sharp tip and a shaped pinion.** A small shaper cutter leaves a higher root fillet than a rack does, and the
  sharp tip of a rack (`--tooth-edge-2 0`) can run into it: by 0.0057 mm for m = 1, 14 teeth, a cutter with 20 teeth and no
  backlash. The shapes stay as they are; the run warns.

## Shapes in the files

The rack is exact: lines and arcs in the normal section. In the transverse section of a helical rack the arcs are
ellipses, in the DXF as ELLIPSE entities. So the tip round of a helical rack is `e·m_n` measured normal to its teeth,
while FGPG draws that of a helical gear as an arc in the transverse section. A relieved flank is two or three lines, and
with a crowning each piece is an exact parabola (in the DXF a SPLINE of degree 2). The solid has planes and cylinders
only, and parabolic cylinders with a crowning. With flank line modifications, and on a herringbone rack, it is lofted through transverse sections
(measured: within 0.0001 µm of the exact flank). The normal section in the DXF is drawn without the flank line
modifications, the section in mesh with those at the pinion's face I. `--step-tolerance` makes the
pinion lighter, as for a gear pair, and leaves the rack as it is.

## Checks

Each run rolls the drawn pinion along the rack, flank on flank, and warns when the teeth overlap anywhere by more
than 0.5 µm. It also warns when a tip has no clearance or the contact ratio over the drawn flanks is below 1, and notes
when the rack's tip reaches below the start of the pinion's involute (an undercut pinion).

The tests read the written files again with code of their own. Over one pitch of rolling, the play between the flanks
in the DXF agrees with `j_bn` within 0.1 µm, which is the shape tolerance of the pinion. In the STEP file both parts are
single closed solids that do not overlap, and come into contact when the rack is moved by half the backlash.
