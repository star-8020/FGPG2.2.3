# FGPG: Cutting tool shapes

`--tool-shapes` (**Tool Shapes** in the GUI, frame 2) writes the tools that make the two gears of
a run exactly as they are drawn, each as a DXF file, and with `--step` (**STEP 3D Solids**) as a STEP
file too. The gears and their files do not change.

```
python -m fine_gear_profile_generator.main --headless --tool-shapes --module 2 --face-width 10 --helix-angle 15 --step
```

| File | Tool | For |
|---|---|---|
| `<name>_gearN_hob.dxf` / `.step` | rack or hob: five teeth of the normal section | a root drawn with `rack_trochoid` (external gears) |
| `<name>_gearN_shaper.dxf` / `.step` | shaper cutter: all teeth, transverse section | a root drawn with `shaper_trochoid` |
| `<name>_gearN_ball.dxf` / `.step` | largest ball end mill, in the tooth space | a root drawn with `mating_optimized` |
| `<name>_gearN_skiving.dxf` / `.step` | power skiving cutter | every gear |
| `<name>_tools.txt` | the main dimensions and notes of all of them | |

With a rack in place of gear 2 (`--rack`) these are the tools of the pinion; the form cutter of the rack is the normal
section in `<name>_rack.dxf` ([Rack and pinion](rack.md)).

The same dimensions are in the report of the run and, under `results.cutting_tools`, in `<name>.json`. To get
the other tool for a gear, choose the root fillet method that it makes: a shaper cutter cannot cut a hob's
root, nor the other way round.

DXF layers: `TOOL_CUTTING` (what cuts), `TOOL_BODY` (the rest of the tool), `TOOTH_SPACE` (the drawn
space, with the ball) and `REFERENCE` (datum line, reference circle, centres). Splines are within
1e-5 mm of the calculated curve. Lengths are in mm.

## What the shapes hold

- Every shape is the tool that generates the drawn gear: the backlash (fed in by the tool), the profile
  shift, the tip radius, the protuberance with the allowance, the tip chamfer and the profile
  modifications (slope, crowning, tip and root relief) are in it. Lead modifications come from the motion of
  the machine and are not.
- **Rack or hob.** Normal section, datum line at y = 0, the teeth towards +y. With an allowance this is the
  pre-finishing tool: it leaves `q` on the flanks. The chamfering flank is the line conjugate to the drawn
  chamfer; where it meets the main flank is given next to the depth `h_FfP0` of ISO 21771-1, Formula 241.
  The STEP file is the rack as a straight prism; the worm, gashes and relief of a hob are not modelled.
- **Shaper cutter.** The protuberance, tip radius and shift of the cutter inputs. The STEP file is the
  generating gear (the edges moved along the cutter's teeth), without clearance angles.
- **Modified flanks.** The tool's flank is then the curve conjugate to the modified flank, so the tool fits that
  gear only. The tip round is tangent to it, with a straight piece (of a cutter, a plain involute) between them
  where the gear [needs one](modifications.md#the-generated-fillet-against-a-modified-flank).
- The bottom of the tool's own tooth space, which cuts nothing, is FGPG's choice: 0.25 m_n below the gear's tip.
- A ring gear drawn with `rack_trochoid` has no hob; the report says so.

## Largest ball end mill

`R` is the largest ball that touches every point of the mating-optimised root without cutting deeper
anywhere: the smallest radius of curvature of the concave root **surface**. On a spur gear this is the
fillet radius `rho_f`. On a helical gear it is smaller than `rho_f`, which is a radius in the transverse
section (default pair with β = 15°, gear 1: 0.5620 mm against 0.5987 mm). The ball is also compared with the
whole tooth space, so a narrow space can limit it further.

The note of the [end mill check](fillets.md#machining-centre-the-fillet-within-a-ball-end-mill-issue-41) gives 0.5634 mm
for the same gear: that check accepts a gouge of 0.1 µm.

## Skiving cutter

The cutter's axis crosses the gear's at the shaft angle Σ; both turn in the ratio of their tooth numbers. The
cutting edge is the line in which the rake face meets the surface conjugate to the drawn gear: for each point
of the gear's section, root fillet and modifications included, the point of the rake face where the relative
velocity lies in the gear's surface (`n · v = 0`). Sources:
[Guo et al. 2023, Olivoni et al. 2022](REFERENCES.md).

| Input | Option | GUI | Default |
|---|---|---|---|
| teeth `z_0` | `--skiving-teeth` | Skiving Cutter Teeth | 20 |
| shaft angle `Σ` | `--skiving-shaft-angle` | Shaft Angle | 20° |
| top rake angle | `--skiving-rake-angle` | Top Rake Angle | 0° |
| top relief angle | `--skiving-relief-angle` | Top Relief Angle | 5° |
| profile shift `x_0` | `--skiving-profile-shift` | Cutter Shift | 0 |
| length of the teeth | `--skiving-width` | Cutter Tooth Length | 3 m_n |

Definitions. Several are in use in the literature; these are FGPG's choices:

- **Helix angle of the cutter.** `β_0 = Σ − β` for an external gear, `β − Σ` for a ring, in the gear's hand; a negative
  value is the other hand. A 20° helical gear cut at Σ = 20° gets a straight cutter.
- **Centre distance.** The reference cylinders (`d_0 = m_n z_0 / cos β_0`) touch, moved apart by `x_0 m_n` (ring:
  closer). The middle of the rake face passes through the common perpendicular of the axes (no offset).
- **Rake face.** One plane for each tooth (step grinding), square to the tooth line on the reference cylinder,
  tilted by the top rake angle, which is positive when the face falls back towards the cutter's axis.
- **Relief.** The top relief angle is the angle between the tip cone and the axis. A cutter ground back by `d`
  is set closer by `d tan(relief)` (ring: further out), and the edge is solved again for that place, so a reground
  cutter cuts the same gear. The dimensions give the outside diameter and centre distance of the new and of
  the fully reground cutter.
- **Cutting speed.** `v / v_0 = sin Σ / cos β`.

The DXF holds the edge of the new cutter in its rake face, true size (`u` across, `v` outwards from the
reference cylinder, seen on the rake face), and to the right all edges seen along the cutter's axis. The STEP file
is the cutter with its step-ground rake faces and relief surfaces on a plain body (axis z, rake faces towards
+z). The relief surfaces run through the edges of five stages of regrinding, and of nine or seventeen where the corner at the
tip of the edge disappears on the way; between them they stay within about 0.3 µm.

What the report checks:

- **Material left in the root.** A cutter with a finite number of teeth cannot make every drawn root. The
  root of a hob needs an edge that would fold back on itself, so the two sound parts of the edge are cut where they
  cross: nothing is cut too deep, and the rest (0.02 to 0.06 mm for m_n = 2 mm and 20 teeth) stays in the
  fillet. The report gives the amount and the form diameter `d_Ff` that the cutter makes. A root drawn with
  `shaper_trochoid` and the cutter's own number of teeth is cut to within a few micrometres: use it when the gear will be skived.
- **Material left at the tip**, when the cutter's flank ends at its base circle before the gear's tip is cut: use more
  cutter teeth or a larger `x_0`.
- **Working clearance and rake angles** along the edge, and whether any part of the edge or of the relief surface
  gets into the teeth outside its place of cut.

Chip thickness, cutting forces, tool holder and machine limits are not checked.

## Accuracy

`tests/test_tool_shapes.py` generates the gears again from the exported DXF files with code of its own and compares
them with the drawn tooth space: external, ring, helical, shifted, undercut, protuberance, chamfer. The largest
difference is 0.13 µm for the rack and the shaper cutter, which is the 0.1 µm shape tolerance of the drawn gear and
the DXF splines together. The skiving cutter never cuts deeper than that and cuts the flanks as closely. `tests/test_skiving_edge.py` looks at it from the other side:
every point of the edge touches the drawn gear somewhere in the cut, within the same 0.13 µm, so the edge is not
trimmed back further than it must be.
