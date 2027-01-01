# FGPG: Rack and pinion

`--rack` (**Rack with gear 1** in the GUI, frame **1.7. Rack**) makes a rack in place of gear 2: a spur or
helical machine part in mesh with gear 1, the pinion. The pinion is the gear 1 that FGPG always draws, with its
own root fillet, profile shift, tip, profile and lead modifications. This is the rack as a part, with its own tip, root,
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
| `<name>.png`, `<name>.txt`, `<name>.json` | preview, report, and the inputs with all values (the GUI's **Load** and `--params` read it) |

`--dxf-reference` adds the layer `REFERENCE`: the pinion's reference circle, the pitch line it rolls on, the
rack's datum line and the line of centres. Lengths are in mm.

## Inputs

| Option (GUI field, key) | Meaning |
|---|---|
| `--rack-teeth` (*Rack Teeth*, `rack_teeth`) | Number of teeth `N`; the length is `N · p_t`, `p_t = π m_n / cos β`. Blank: as many as the pinion, one turn of it. |
| `--rack-length` (*Rack Length, L*, `rack_length`) | Length in mm, instead of a number of teeth. |
| `--rack-height` (*Rack Height*, `rack_height`) | Height of the whole rack, back to tip line. Blank: 3 m_n of body below the root line. |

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
- The fillet method, protuberance hob, bore and tooth thickness deviations of gear 2. The rack's root is the
  arc of the form tool.
- Profile and lead modifications of the rack, herringbone racks and a pinion with the mating-optimised root are
  not made yet. Those of the pinion work, with the rack or shaper fillet.
- Torque, contact stress and load capacity, the cutting tools and `--dxf-sections`.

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
- **Ends.** Square to the length. With a number of teeth both ends are in the middle of a tooth space at the datum face I,
  so racks can be set end to end, helical ones too. With a length the teeth are laid out from a tooth in its middle, and
  the ends fall where they fall; a note says so.
- **Hand.** A right-hand pinion has a left-hand rack, as an external gear pair.
- **Frames.** *Rack alone*: the datum line is the x axis, a tooth is centred on x = 0 at face I, the teeth point to +y,
  face I lies at z = 0 and the rack extends to z = −b. *In mesh*: the pinion's axis at (`x_0`, `y_0`), the rack below
  it, a rack tooth on the line of centres.
- **Pin.** The report gives the height over a pin in a tooth space, from the back of the rack, with the pin that touches
  both flanks at the datum line.

The place of the rack, the default sizes, the ends and the pin are FGPG's choices; the standard does not fix them.

## Shapes in the files

The rack is exact: lines and arcs in the normal section. In the transverse section of a helical rack the arcs are
ellipses, in the DXF as ELLIPSE entities. So the tip round of a helical rack is `e·m_n` measured normal to its teeth,
while FGPG draws that of a helical gear as an arc in the transverse section. The solid has planes and cylinders only. `--step-tolerance` makes the
pinion lighter, as for a gear pair, and leaves the rack as it is.

## Checks

Each run rolls the drawn pinion along the rack, flank on flank, and warns when the teeth overlap anywhere by more
than 0.5 µm. It also warns when a tip has no clearance or the contact ratio over the drawn flanks is below 1, and notes
when the rack's tip reaches below the start of the pinion's involute (an undercut pinion).

The tests read the written files again with code of their own. Over one pitch of rolling, the play between the flanks
in the DXF agrees with `j_bn` within 0.1 µm, which is the shape tolerance of the pinion. In the STEP file both parts are
single closed solids that do not overlap, and come into contact when the rack is moved by half the backlash.
