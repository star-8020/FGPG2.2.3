# FGPG: Flank modifications on every tooth form

Part of the FGPG documentation; start with the [README](../README.md). The inputs are described in
[Input details](inputs.md#tip-and-root-relief) (profile) and in the README (flank line, 3D).

## What works together

| | Tip/root relief, slope, crowning (8.3) | Tip chamfer (8.2.2) | Flank line modifications, twists, grid (8.4, 8.5) |
|---|---|---|---|
| External, rack, protuberance or shaper fillet | yes | yes | yes |
| External, mating-optimised fillet | yes | yes | yes |
| Internal gear, every fillet method | yes | yes | yes |
| Tip chamfer on the same gear | yes | - | yes |
| Helical | yes | yes | yes |
| Herringbone (gap, sharp or rounded middle) | yes | yes | yes, on each helix |
| Gear 1 with a rack | yes, every root fillet | yes, every root fillet | yes |
| Rack, herringbone too | yes, [starts given as heights](rack.md#inputs), both roots | yes, both roots | yes, but no grid and no triangular end relief |

The clause numbers are those of ISO 21771-1:2024. Gear 2 has its own values. All amounts add up (8.6).

Refused, with the reason in the message: a modification that makes the tooth pointed below its tip,
a start diameter off the flank, overlapping reliefs, a tip round larger than the chamfer, and an
allowance of the mating-optimised fillet so large that the teeth jam. On a rack the grid (8.5.1) and the
triangular end relief (8.5.2) are refused, because they are placed by diameters and roll angles. Bevel gears have
the modifications given in [Bevel gears](bevel.md) only.

## How each part of the outline follows

ISO 21771-1 defines the modification of the flank between the root form and the tip form diameter.
What the curves next to it do is FGPG's choice:

- **Flank.** Each point is turned about the axis by `C / r_b`, `C` being the amount at its length of
  roll. An external tooth and the tooth of an internal gear both get thinner. In an internal gear the tip
  is at the smaller diameter, so a tip relief starts at a diameter `d_Cαa` *above* `d_Fa` and a root
  relief at a diameter `d_Cαf` *below* `d_Ff`.
- **Generated root fillet** (rack, shaper cutter). The fillet of the tool that has the modification on its own
  flank, with its tip round tangent to it. It runs into the modified flank without a corner. See
  [below](#the-generated-fillet-against-a-modified-flank). The fillet of a protuberance hob or cutter meets
  the flank at a corner without a modification too; it is turned as it is with the amount at `d_Ff`.
- **Root arc of an internal gear** with the rack method, and **tip rounds**: made again, tangent to the
  modified flank and to the root or tip circle.
- **Tip chamfer.** Turned as it is with the amount at `d_Fa`, so `d_Fa` and the height `h_K` stay and
  the tip gets narrower by the amount on each side. The note gives the tip thickness as drawn.
- **Mating-optimised fillet.** See below.

An internal gear 2 takes a tip chamfer only from its own height `h_K2`; a blank field does not copy that of
gear 1 (a note says so).

## The generated fillet against a modified flank

Implemented in `core/fillet_join.py` (issue #146); used for a rack, hob or shaper-cut root, external or internal,
when the modification has a slope at `d_Ff` (root relief, slope, crowning). Other gears are drawn as before.

The tip round of the modified tool stands a little to the side of where it stands on the plain tool. Such a shift
only turns the curve that the round cuts about the gear's axis, so the fillet is the plain tool's curve, run on or cut
short, and turned to the one place where it touches the modified flank. With `ρ` the length of roll and `C(ρ)`
the amount, the flank makes the angle `χ` with the radius, `tan χ = (ρ² + C′(ρ)·r²) / (r_b·ρ)`; the fillet
touches it where both have the same `χ` at the same radius `r`. The root circle stays.

- **`d_Ff` moves.** It is the point of contact, and the modification reaches its amounts there, so both are
  found together. Crowning, root relief and a negative slope raise `d_Ff` (z = 20, x = 0.1, m = 2, 20 µm of
  crowning: by 0.15 mm), a positive slope mostly lowers it. Since `C_α` and `C_Hα` are reached at the new `d_Ff`,
  the flank itself changes by up to some µm against one that ends at the plain `d_Ff`. A note gives both diameters, and
  `c_F` in the basic data says whether the mate's contact still ends above it.
- **Next to the base circle** a flank with a positive slope, defined by its amount over the length of roll, turns
  towards the circumference faster than any tool can cut. The tool's flank is then straight below the point that
  cuts `d_Ff`, and the tooth gets the involute which that piece cuts: tangent to the flank and to the fillet, and the
  shortest that there is. It is off the involute with the amount run on by less than 0.5 µm for
  `C_Hα` = 20 µm (m = 2, z = 12 to 24). The note gives its length.
- **An undercut tooth** has a corner where the fillet crosses the flank, modified or not (4.7° for z = 17,
  x = 0). A positive slope makes it smaller, crowning and a root relief may take it away. What is left is in the note.
- **A short, steep root relief** (20 µm within a tenth of the flank) would get steeper the more the fillet cuts off
  and never meet it. It keeps the slope that it has up to the plain `d_Ff`; the note gives the amount that is left.

| m = 2, 20 µm | corner before | now | `d_Ff` | fillet moved by |
|---|---|---|---|---|
| z = 17, x = 0, hob, β = 0°, crowning | 11.3° | < 0.03° | 31.962 → 32.023 mm | 3.2 µm |
| z = 17, x = 0, hob, β = 0°, slope + | 8.8° | 3.3° (undercut) | 31.962 → 31.972 mm | 7.0 µm |
| z = 17, x = 0, shaper, β = 0°, crowning | 30.5° | < 0.03° | 31.952 → 32.088 mm | 4.0 µm |
| z = 20, x = 0.1, hob, β = 0°, crowning | 11.8° | < 0.03° | 37.610 → 37.760 mm | 3.5 µm |
| z = 20, x = 0.1, hob, β = 0°, slope + | 3.0° | < 0.03° | 37.610 → 37.612 mm | 1.3 µm |
| z = 20, x = 0.1, hob, β = 0°, root relief | 5.9° | < 0.03° | 37.610 → 37.696 mm | 1.3 µm |
| z = 25, x = 0, hob, β = 0°, crowning | 5.3° | < 0.03° | 47.119 → 47.296 mm | 3.0 µm |
| z = 25, x = 0, hob, β = 20°, crowning | 3.3° | < 0.03° | 50.026 → 50.186 mm | 2.0 µm |
| z = 40, x = 0, hob, β = 0°, crowning | 2.1° | < 0.03° | 76.434 → 76.571 mm | 1.3 µm |
| z = 80, x = 0, hob, β = 0°, crowning | 1.4° | < 0.03° | 155.887 → 155.963 mm | 0.5 µm |
| z = −60, x = 0, shaper, β = 0°, crowning | 0.8° | < 0.03° | 124.265 → 124.217 mm | 0.2 µm |

The exported tools show that one smooth tool cuts these teeth: gears generated again from the DXF files of the hob and the
shaper cutter agree with the drawn ones within 0.1 µm, fillet and joint included (`tests/test_tool_shapes.py`).

## The mating-optimised fillet against modified teeth

Implemented in `core/mating_fit.py`; used when either gear has a profile modification or a tip chamfer
(without them the fillet is computed as before, with the same result). The fillet is still the largest
circular arc that clears the mate at `a_w − Δa` (internal pair: `a_w + Δa`), see
[Mating-optimised fillet](fillets.md#mating-optimised-fillet-mating_optimized), but:

1. **The arc is tangent to the modified flank**, not to the involute, and to the root circle, so there is
   no kink between the flank and the root.
2. **The mate is the tooth as drawn**: its relief, slope, crowning, chamfer and tip round.
3. **The mate is pressed against the flank at every mesh position.** Modified flanks do not run at a
   constant ratio, so the mate's angle is solved at each position from where the two modified flanks
   touch (the transmission error), and the arc has to clear the mate there.
4. **Both gears are solved together.** The amounts at `d_Ff` depend on `d_Ff` and that on the arc, and the
   mate's flank ends at its own `d_Ff`; the two are repeated until they no longer change (1e-6 mm of roll).

Close to the base circle no arc may be tangent to the modified flank (a slope or crowning turns the
flank faster there than an arc can follow). The arc is then tangent to the involute turned with the amount at
`d_Ff`, and a note gives the angle at the joint: 1.7° for z = 26/−60, m = 2 and `C_Hα` = 0.02 mm. Where no
such arc clears the mate either, the gear keeps the rack fillet with a note, as without modifications. That can
happen to a pair that has the mating-optimised fillet when it is not modified: z = 24/−60 with the same slope
(x = 0, b = 0.05, tip round 0.05·m).

The fillet is made for the transverse section without flank line modifications; those turn the fillet with the
flank in each section of the 3D model and only take material off.

## Triangular end relief on a herringbone gear

`C_Ta`, `C_Tf` (8.5.2) are constant along the lines of contact of the helix that starts at face I, over its
width `b_B`; the other helix is its mirror image. The end that the last line of contact reaches may lie at the
middle. With a rounded middle the lines of contact bend with the helix (each section takes the amount of
its own turn), so the two halves meet with slope 0.

## Checks

`tests/test_modifications_everywhere.py` compares with formulas written in the test, not with FGPG's own:

- every flank point of the outline against the involute and the wanted amount (10⁻⁹ mm), external and internal,
  spur and helical, with every fillet method, with and without a chamfer;
- the joints: closed, and every fillet tangent to the modified flank (from the points of both curves), but for
  the corners named above;
- the drawn outlines rolled together with the mate pressed on the flank at `a_w ∓ Δa`: no overlap, and no room
  for a larger fillet;
- without modifications the same fillet as before.

`tests/test_solid.py` and `tests/test_herringbone.py` check the solids.
