# FGPG: Cycloidal reducers

`--cycloid` (**Cycloidal reducer** in the GUI, frame **1.9**) makes the disc of a cycloidal reducer, the ring pins with
their housing, and the output pins with their holes.

```
python -m fine_gear_profile_generator.main --headless --cycloid --cycloid-pins 12 --cycloid-pin-circle 90 --cycloid-pin-diameter 10 --cycloid-eccentricity 2 --cycloid-flank-clearance 0.02
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_reducer.json --step
```

| File | What |
|---|---|
| `<name>.dxf` | the reducer, the first eccentric towards +x: layers `DISC_1` (to `DISC_3`), `RING_PINS`, `HOUSING`, `OUTPUT_PINS` |
| `<name>_disc1.dxf` | the disc alone, its first output hole on +x; `_disc2`, `_disc3` only when they are different parts |
| `<name>_housing.dxf` | the housing with the seats of the ring pins |
| `<name>.step` and one per part | with `--step` (needs the width of a disc); the ring pins and output pins are cylinders in the first |
| `<name>.png`, `<name>.txt`, `<name>.json` | preview, report, and the inputs with all values (the GUI's **Load** and `--params` read it) |

`--dxf-reference` adds the pin circles and centres, and `--shape-tolerance` applies to the splines of the lobes (default
0.0001 mm). Lengths are in mm. The eccentric shaft, the bearings and the output flange are not drawn.

## Inputs

| Option | Meaning |
|---|---|
| `--cycloid-pins` | number of ring pins `N`; the disc has `N - 1` lobes |
| `--cycloid-pin-circle` | diameter `2 R` of the circle through the ring pins' centres |
| `--cycloid-pin-diameter` | diameter `2 r` of the ring pins, with their sleeves |
| `--cycloid-eccentricity` | eccentricity `e` |
| `--cycloid-flank-clearance` | least clearance on the flanks, normal to the disc (blank: 0) |
| `--cycloid-tip-clearance` | clearance at the tips and valleys of the lobes (blank: as the flanks) |
| `--cycloid-pin-radius-change`, `--cycloid-pin-circle-change` | instead of the clearances: `dr` and `dR`, see [Clearance](#clearance) |
| `--cycloid-discs` | 1 to 3 discs, their eccentrics at equal angles |
| `--cycloid-disc-width`, `--cycloid-disc-gap` | width of a disc and the gap between two, for the solids |
| `--cycloid-bore` | bore of the disc for the bearing of the eccentric |
| `--cycloid-output-pins`, `--cycloid-output-circle`, `--cycloid-output-pin-diameter` | number, circle and diameter (with sleeves) of the output pins |
| `--cycloid-output-clearance` | added to the diameter of the output holes, which are `d + 2 e` |
| `--cycloid-housing-diameter` | outside of the housing; blank: `2 R + 6 r` |
| `--cycloid-housing-bore` | bore between the pins; blank: the pin circle, or `0.1 r` clear of the lobes where they reach past it |

The keys in a parameter file are the options with `_` (`cycloid_pins`, …). The defaults of the housing are FGPG's choice.

## The disc

While the eccentric turns by `α` the disc turns by `-α / (N - 1)`. Seen from the disc the pins' centres run along the
shortened epitrochoid

`P(φ) = R (cos φ, sin φ) - e (cos Nφ, sin Nφ)`,

and the disc is the parallel curve at the distance `r` inside it. With `K1 = e N / R`, `ψ = (N - 1) φ` and
`S = sqrt(1 + K1² - 2 K1 cos ψ)` the unit normal is `((cos φ, sin φ) - K1 (cos Nφ, sin Nφ)) / S`. This is the profile of
Applied Sciences 10 (2020) 1266, Eq. 2, and of Machines 10 (2022) 672, Eq. 1 (both open access).

Limits, each an error that names the value that would do:

- `K1 < 1`, that is `e < R / N`; from there on the curve has loops.
- The ring pins must not touch: `2 r < 2 R sin(π / N)` (`K2 > 1` in the report).
- No undercut: `r` below the smallest radius of curvature of `P` where it bulges outwards. The curvature is
  `(1 + N K1² - (N + 1) K1 cos ψ) / (R S³)`, greatest at the tip or where
  `cos ψ = (3 (1 + N K1²) - (N + 1)(1 + K1²)) / ((N + 1) K1)`.
- Material must be left between lobes, holes and bore.

`R + e - r` is the radius over the tips and `R - e - r` in the valleys.

### Clearance

A disc with the theoretical profile touches every pin, and cannot be assembled or lubricated. FGPG makes the disc as if
the pins had the radius `r + dr` and stood on a circle of the radius `R + dR` (Machines 10 (2022) 672, Eq. 3):

- `dr > 0` takes the same amount off everywhere;
- `dR < 0` takes `|dR|` off at the tips and valleys, and less on the flanks: least where `cos ψ = K1`, to first order
  `|dR| sqrt(1 - K1²)`.

Give `dr` and `dR`, or the clearance wanted at tips and valleys `c_t` and the least one on the flanks `c_f`: then
`dr - dR = c_t`, exactly, and `dR` is found so that the least distance between the real pins' path and the disc is `c_f`. With
`c_t > c_f` this is the usual combination of a negative `dr` and a negative `dR`. Example: 40 pins of 7 mm on 164 mm,
`e` = 1.5, `c_f` = 0.01, `c_t` = 0.05 give `dr` = -0.0755 and `dR` = -0.1255 mm. Turning the profile (a modification by rotation) is
not made.

With an output torque (`--cycloid-torque`) the load on the pins is calculated, and the lobes can be searched for it, without play:
[Cycloidal reducers under load](cycloidal-load.md).

The report gives the **play**: the angle by which the disc turns from flank to flank with the eccentric held, least and
greatest over a turn, found from the distances of all pins to the disc.

## Discs and holes

The eccentrics of `n` discs stand `360° / n` apart while their output holes are in line. So the lobes of disc `k` stand
`k / n` of a lobe pitch behind those of disc 1 against the holes. Whether that is still the same part, as it is or turned over,
depends on the numbers of lobes and holes: of a pair of discs both are alike when `j (N - 1) / holes` is half of an odd number
for some whole `j`. FGPG draws each different disc and says which to make. Disc 1 has a hole and a valley on the same radius (FGPG's choice).

When the lobes reach past the pin circle (`2 e > r`) the housing's bore must be larger than it, and the seats hold less than
half of each pin: a note says so.

## Checks

`tests/test_cycloidal.py` builds the disc again without these formulas, by cutting the pins out of a blank in many small
steps of the motion, and compares the outlines; it moves the disc through a turn against the pins, compares the curvature with
differences of the curve, the play with a search on the outlines, and the solids' volumes and overlap.
