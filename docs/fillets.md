# FGPG: Root fillets and root strength

Part of the FGPG documentation; start with the [README](../README.md).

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
   tangentially. This point is the start of involute (SOI). With a sharp cutter tip
   (`ρ_a0 = 0`) the fillet is the path of the cutter's corner, the limit of a small tip round.
4. **Undercut and protuberance.** If the fillet cuts into the involute, the profile follows
   the fillet up to its intersection with the involute and is reported as
   "Undercut (profile corrected)". This is the same treatment as the rack method.
5. **Protuberance flank (optional).** With a protuberance angle `α_pr0` (`protuberance_angle`,
   normal, in degrees) the protuberance is a secondary involute (ISO 21771-1, 11.1.3, B.3.2,
   Figure 53) of base radius `r0·cos α_tpr0` (`tan α_tpr0 = tan α_pr0 / cos β`). The tip round
   still stands `delta0` out of the main flank, normal to it; the secondary involute is laid
   tangent to the round (for a helical cutter, to the transverse ellipse) and ends where it
   meets the main involute, at the corner K, as for the protuberance hob. The space is cut by
   the round's envelope, the envelope of the secondary involute (each point where its normal
   passes through the pitch point of the generating mesh) and the path of K; the outline is
   the outermost of these cuts at each radius, and the main flank cuts the involute from the
   point K generates upwards. Without the angle (the default) the round runs into the main
   flank offset by `delta0`, as before. Where the round stands relative to the main flank is
   FGPG's convention, the same as the hob's, since the text of ISO 21771-1 defines the
   protuberance of a pinion-type cutter only through its figures. As `n0` grows the fillet
   tends to that of the protuberance hob with the same `pr`, `α_pr` and tip radius
   (`tests/test_shaper_protuberance_angle.py`). A ring is cut the same way, with the cutter
   rolling inside it: the main flank cuts the ring involute from the radius K generates down
   to the ring tip, so the relief runs from the root towards the tip. A test sweeps the whole
   cutter tooth through the mesh and finds every fillet point cut by it, and nothing cut
   beyond the fillet and the involute, to within 0.0001 mm. On a ring of 60 teeth (`m = 1`,
   24-tooth cutter, `ρ_a0 = 0.3`, `delta0 = 0.04`) the offset model that rings used before
   was up to 0.013 mm off the secondary-involute fillet for `α_pr0 = 10°` and 0.095 mm for
   15°.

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
gears (see [Helical gears](gear-data.md#helical-gears)); the example has not been rerun because its full inputs are not in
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
4. **Ring tip.** Only the root changes. The ring tip and its tip round are the same with every fillet method.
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
cutter base circle. The contact check of the pair (see [Contact ratio: nominal and over the drawn flanks](gear-data.md#contact-ratio-nominal-and-over-the-drawn-flanks))
uses the shaper-cut involute end, so a pinion tip that meets the ring beyond it is reported.
`Y_F·Y_S` is not estimated for a ring gear (see [Root strength](#root-strength-y_fy_s-of-every-fillet-method)).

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
[fgpg_2.2.1dev_plan.md](fgpg_2.2.1dev_plan.md)). The fillet is pure geometry, not tied to a cutting tool, so it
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
- With profile modifications or a tip chamfer on either gear the arc is tangent to the modified flank and
  clears the mate as modified ([Flank modifications on every tooth form](modifications.md)).
- With a [rack](rack.md#roots-fitted-to-the-mate) in place of gear 2, the pinion's root and the rack's root can be fitted to each other.
- The fillet clears this one mating gear. A gear that must run with other mates needs the
  check against each of them.

Internal pair (m = 1, z = 28/−85, x = 0.4098/−0.6678, b = 0.065, Δa = 0.05, other values as above):

| | Rack fillet | Mating-optimised |
|---|---|---|
| Pinion `Y_F·Y_S` | 3.31 | 2.49 (−25%) |
| Pinion fillet | trochoid | full root radius ρ_f = 0.526 mm, d_Ff = 27.055 mm |
| Pinion root diameter | 26.130 mm | 26.268 mm |
| Ring fillet | trochoid | full root radius ρ_f = 0.497 mm, d_Ff = 88.065 mm |
| Ring root diameter | 89.026 mm | 88.645 mm (shallower space) |

For an unshifted 20-tooth pinion against a 60-tooth ring no arc above the base circle clears
the ring tip, so that pinion keeps the rack fillet with a note; the ring still gets its fillet.

**Helical pairs.** A helical pair with parallel axes meshes in every transverse plane like a
spur pair with the transverse values, so the arc is made and checked in the transverse section
that FGPG draws, with `Δa = mating_allowance · m_n` (for an internal helical pair too, with the
centre distance growing by `Δa`). `Y_F·Y_S` is estimated on the virtual spur
gear (see [Helical gears](gear-data.md#helical-gears)). A circular arc in the transverse section is not a hob-cut shape, so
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

### Machining centre: the fillet within a ball end mill (issue #41)

On a machining centre (hard milling) no rack or pinion cutter sets the root, so the
mating-optimised fillet can be cut as it is, as long as a ball end mill fits it and reaches it.
Two inputs (GUI rows under the mating gear, shown with this method). This part describes an
external spur pair; helical gears, ring gears, machine set-ups, the direction of entry and the
tool holder follow in [Machine set-ups, entry and holder](#machine-set-ups-entry-and-holder-helical-and-ring-gears).

- `mating_tool_radius` (mm; GUI *End Mill Radius, r_T*; headless `--tool-radius`; 0 = not
  checked, the default): the radius of the ball.
- `mating_tool_neck` (mm; GUI *End Mill Neck, d_N*; headless `--tool-neck`; 0 = `2 r_T`, the
  default): the diameter of the neck behind the ball.

The fillet itself does not change: it is still the largest one that clears the mating tip, so
the end mill has to fit it.

- **`r_T` up to the fillet radius `ρ_f`:** a note says that the fillet fits the end mill, and
  the access of the neck is checked (below).
- **`r_T` above `ρ_f`:** a note says that the end mill cannot cut the fillet and that a larger
  fillet would meet the mating tip, so the end mill has to be at most `ρ_f`. Nothing else is
  checked.

Access is checked in the transverse section with the tool axis in that plane: the ball touches
each point of the tooth space (flanks, fillet and root) with its centre `r_T` off the outline,
and the neck runs from the ball centre along the tool axis and must clear both teeth beside the
space. The notes give how far down the flank a neck `d_N` reaches with the axis along the
radius (3 axes with an indexing head) and with the axis tilted up to 60° either way (4th or 5th
axis), and the largest neck that reaches the whole flank both ways. Where the ball is larger
than a concave part of the outline, a note says that it would cut into the tooth. Example
(default pair, `ρ_f = 0.584` mm, `r_T = 0.5` mm): `d_N = 0.8` mm reaches the whole flank both
ways; the largest neck is 1.021 mm with a radial axis and 1.156 mm tilted; `d_N = 1.1` mm
reaches the flank only from `d = 17.907` mm up with a radial axis, and all of it tilted.

The third input lays out the passes:

- `mating_tool_scallop` (mm; GUI *End Mill Scallop, h*; headless `--tool-scallop`; 0 = no tool
  path, the default): the largest height of the material left between two passes.

Each pass runs along the face width with the ball centre fixed in the transverse section, and
the passes step along the profile from the top of one flank through the root to the top of the
other (one pass on the space axis serves both flanks). Each next pass is the farthest whose
scallop with the last stays within `h`; the scallop is the distance from the cusp (where the two
ball circles cross) to the outline, so the step-over grows where the outline is concave (the
fillet) and shrinks where it is convex (the involute). Notes give the number of passes, the
largest scallop and the range of step-overs. The passes are written to
`<name>_gear1_toolpath.csv` and `<name>_gear2_toolpath.csv` (headless and GUI, listed under
`files.tool_path` in the run record): one row per pass with the contact point and its
diameter, the ball centre, the normal into the space and the scallop to the next pass, all in
the transverse section with the gear centre at the origin and the tooth space centred on +x.
Example (default pair, `r_T = 0.5` mm): `h = 0.01` mm takes 27 passes per space, `h = 0.002` mm
59 passes with step-overs of 0.030 to 0.234 mm.

#### Machine set-ups, entry and holder (helical and ring gears)

Four more inputs (GUI rows under the end mill; headless options in brackets):

- `mating_tool_machine` (`--tool-machine`): the machine set-up, `3+1` (the default), `3+2`,
  `4axis` or `5axis`.
- `mating_tool_entry` (`--tool-entry`): the direction the tool comes in, `radial` (the
  default) or `axial`.
- `mating_tool_holder` (mm, `--tool-holder`; 0 = not checked): the diameter of the tool holder.
- `mating_tool_length` (mm, `--tool-length`; 0 = not checked): the neck length, from the ball
  centre to the holder.

With the defaults an external spur pair is checked exactly as above. Every other gear, set-up
and entry is checked on the tooth space as a surface (`core/machining3d.py`):

- **The space as a surface.** The gear axis is z and face I is at z = 0 (as in the 3D model).
  The transverse section at height z is the drawn section turned by `z / p_z2`, `p_z2` being
  the signed reduced lead (ISO 21771-1, E.1, E.2; 0 turn for a spur gear). The space is
  therefore the same all along the face width, up to that screw motion, and one section
  carries every result. The two flanks are each other's image under a half turn about the
  space axis, so only the +y flank is computed.
- **Fit.** The ball touches each point of the flank, fillet and root with its centre `r_T`
  off it along the surface normal, which on a helical gear leans out of the transverse plane.
  It cuts there without a gouge when its centre is at least `r_T` from the whole surface. The
  largest such ball is the fillet radius in the transverse section for a spur gear (and for a
  ring gear), and smaller on a helical gear. A note gives it (`largest ball ... of the helical
  fillet surface`). A larger end mill gets the note that it cannot cut the fillet, and nothing
  else is checked.
- **Machine set-ups** (FGPG's convention; the tool axis may tilt up to 60° from the radial
  direction):
  - `3+1`: a rotary axis along the gear axis is set before each pass and stands still during
    it; the spindle is square to the gear axis, so the tool axis lies in a transverse plane,
    along the radius or tilted in that plane. On a helical gear the ball follows the helix with
    the linear axes and the space turns under the fixed tool axis by `b / p_z2` over the face
    width `b`. The axis is set for the middle of the face, and the neck must clear the whole
    turn (the note gives it). Without a face width one section is checked, with a note.
  - `3+2`: two rotary axes are set before each pass (positional 5 axes): the tool axis may also
    lean out of the transverse plane; as with `3+1` the space of a helical gear turns under it.
  - `4axis`: the rotary axis turns with the pass (simultaneous 4 axes), so the tool axis keeps
    its place relative to the space; it lies in the transverse plane.
  - `5axis`: as `4axis`, and the tool axis may also lean out of the transverse plane.

  On a spur gear the space does not turn, so `3+1` and `4axis` give the same access, and
  leaning out of the transverse plane does not widen a straight space.
- **Radial entry.** For an external gear the tool comes from outside the tip circle. For a
  ring gear it comes from the bore and points outwards, which needs an angle head; a note
  gives the room for the neck, the holder and the head along the tool axis, from the ball
  centre to the tip circle on the far side of the bore. The notes give how far down (for a
  ring: how far out) the flank the neck `d_N` reaches with the reference axis (radial, set for
  the middle of the face with a fixed axis) and with the axis tilted as the set-up allows, and
  the largest neck for the whole flank both ways.
- **Entry from the face (`axial`).** The tool axis runs along the gear axis (with `3+2` and
  5 axes it may also lean, up to 60°, as far as helps; a 3+2 axis is set again for each level,
  which is a pass of its own). A note gives how deep the ball centre can go below the face
  over the whole profile with the neck clear, and whether that cuts the face width `b` from
  one face, from both faces (`b/2` each) or not at all. On a spur gear a neck up to the ball's
  diameter reaches any depth; on a helical gear a straight neck soon meets the flank as the
  space turns away, and leaning the axis along the helix helps. With a scallop height the
  passes are levels (see below).
- **Holder.** With a holder diameter `d_H`, a note gives the shortest neck length that keeps
  the holder off the teeth (neighbouring teeth included) over the reached flank, with the axis
  each pass uses (radial where the neck clears it, else the widest tilt). With a neck length
  `l_N` too, the note says whether it is enough, or how far the tool then reaches. For an entry
  from the face the holder sits above the face while the ball centre is no deeper than `l_N`.
- **Passes.** With a scallop height and a radial entry, the passes are laid out as above.
  On a helical gear each pass follows the helix of its ball centre, and the scallop is the
  distance from the surface of the ridge where the two passes' swept balls meet (found
  exactly, as the crossing of the two tubes in the section z = 0). The CSV files get five more
  columns: the z of the ball centre and of the normal (at face I) and the tool axis (`axis_x`,
  `axis_y`, `axis_z`, a unit vector from the ball centre towards the spindle; with `3+1` and
  `3+2` it stays as given during a pass, with 4 and 5 axes it turns with the gear). The first
  line says how the passes run and the set-up.
- **Levels (entry from the face).** With a scallop height and `axial` entry the passes are
  levels: each is a run of the ball centre at one height round the whole space, from the top
  of the -y flank through the root to the top of the +y flank (a waterline). The space is the
  same at every height up to the screw motion, so every level is the first one turned by
  `dz / p_z2` and moved `dz` along the axis. The levels are as far apart as the scallop allows:
  the scallop is the distance from the surface of the ridge where two neighbouring levels'
  swept balls meet, found exactly in the plane square to the run (on a spur gear it is
  `r_T − sqrt(r_T² − s²/4)` for a step-down `s`, as on a straight wall). They go down from face I
  as deep as the neck allows, at most `b`; the rest of the face width is cut from face II the
  same way, and a note gives any middle band that neither face reaches. The CSV file then has
  one row per point of each level: `level`, `point`, `face` (I or II), the contact, the ball
  centre, the normal (all 3D) and the tool axis (towards +z from face I, towards −z from face II).

Accuracy: the surface is sampled at `r_T / 40` (finer for a small scallop height), the tool
axis in 2° steps in the transverse plane and 10°/20° steps out of it; on a helical gear the
neck is checked at 40 ball positions along the flank and at every position next to the
narrowest. Neck widths are within about 0.001 mm.

Example (default pair as a helical pair, β = 15°, b = 10 mm, `r_T = 0.5` mm): the largest ball
for the gear 1 fillet is 0.563 mm (`ρ_f` = 0.5987 mm in the transverse section). The largest
neck for the whole flank:

| Set-up | Radial axis | Tilted |
|---|---|---|
| `3+1`, `3+2` (the space turns 16.5° over b) | 1.003 mm | 1.091 mm |
| `4axis`, `5axis` | 1.025 mm | 1.144 mm |

From the face, a neck of 0.8 mm along the gear axis reaches 0.46 mm below the face, and the
whole face width when it may lean along the helix (`5axis`). On the spur pair the same neck
reaches the whole face width with the axis along the gear axis. With `h = 0.005` mm the levels
are 0.1411 mm apart on the spur gear (72 levels over b = 10 mm) and 0.1366 mm on the helical
gear (75 levels with `5axis`; with `3+1` the straight neck cuts 0.46 mm from each face and leaves
the middle 9.07 mm).

Not checked: the flank line modifications (crowning, end relief) of the 3D model (the surface
is the unmodified one); the machine's own travel, the spindle and the parts of an angle head
beyond the room given; the order of the levels and the moves between them; the bevel gears
(issue #45, after ISO 23509-1).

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
plane (see [Helical gears](gear-data.md#helical-gears)).
