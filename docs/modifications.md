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
| Gear 1 with a rack | yes, rack or shaper fillet | yes, rack or shaper fillet | yes |
| Rack | yes, [starts given as heights](rack.md#inputs) | yes | yes, but no grid and no triangular end relief |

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
- **Generated root fillet** (rack, protuberance hob, shaper cutter). Turned as it is with the amount at
  `d_Ff`, as the tool that makes the modified flank would cut it. Where the modification has a slope at
  `d_Ff` the fillet meets the flank at a small angle. It is the larger the closer `d_Ff` lies to the
  base circle, and the shorter the piece of flank it needs to fade: 11.9° for z = 20, m = 2 and 0.02 mm of
  crowning, 2.0° for z = 40. A note gives both from 1° on.
- **Root arc of an internal gear** with the rack method, and **tip rounds**: made again, tangent to the
  modified flank and to the root or tip circle.
- **Tip chamfer.** Turned as it is with the amount at `d_Fa`, so `d_Fa` and the height `h_K` stay and
  the tip gets narrower by the amount on each side. The note gives the tip thickness as drawn.
- **Mating-optimised fillet.** See below.

An internal gear 2 takes a tip chamfer only from its own height `h_K2`; a blank field does not copy that of
gear 1 (a note says so).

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
such arc clears the mate either, the gear keeps the rack fillet with a note, as without modifications.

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
- the joints: closed, and the mating-optimised fillet tangent to the modified flank;
- the drawn outlines rolled together with the mate pressed on the flank at `a_w ∓ Δa`: no overlap, and no room
  for a larger fillet;
- without modifications the same fillet as before.

`tests/test_solid.py` and `tests/test_herringbone.py` check the solids.
