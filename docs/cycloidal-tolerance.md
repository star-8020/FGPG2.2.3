# FGPG: Cycloidal reducers that stand machining tolerances

A [cycloidal reducer under load](cycloidal-load.md) is made of parts that all give a little and that are all a little off. FGPG can

- let the housing, the bodies of the discs and the output pins give too, all discs together (`--cycloid-elasticity whole`);
- find how far the edges of the discs and the places of the ring pins may be off before pressure or play pass their limits, and the
  tolerance band of the edge by place on the lobe, as graph, table and DXF limit curves (`--cycloid-tolerance-band`);
- and the other way round search the profile, its preload and the give of the ring pins for a tolerance that is given
  (`--cycloid-disc-error` with `--cycloid-pin-give searched`).

```
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_tolerances.json
python -m fine_gear_profile_generator.main --headless --cycloid --cycloid-pins 12 --cycloid-pin-circle 90 --cycloid-pin-diameter 10 --cycloid-eccentricity 2 --cycloid-disc-width 10 --cycloid-bore 25 --cycloid-output-pins 8 --cycloid-output-circle 52 --cycloid-output-pin-diameter 6 --cycloid-torque 60 --cycloid-bearing-stiffness 300 --cycloid-profile balanced --cycloid-elasticity whole --cycloid-housing-diameter 120 --cycloid-disc-error 0.008 --cycloid-pin-give searched --cycloid-tolerance-band
```

Without these options nothing changes.

| Option | Meaning |
|---|---|
| `--cycloid-disc-error` | the edges of the discs are off by up to this (± mm), see [Random errors](#random-errors) |
| `--cycloid-size-error` | what is left of the discs' size once the ring pins are chosen for it (± mm; blank: 0.0005, half a step of pins sorted to 1 µm) |
| `--cycloid-tolerance-band` | find the tolerance that the design stands, and the band by place |
| `--cycloid-pressure-limit` | largest pressure with errors (N/mm²; blank: 1.25 times that of the theoretical profile without clearance or errors, where only contacts and bearing give) |
| `--cycloid-elasticity` | `contact` (as before) or `whole`: housing, discs and output pins give too; needs `--cycloid-bore` |
| `--cycloid-housing-diameter` | outside of the housing: with `whole` its wall decides how far it goes out of round |
| `--cycloid-housing-outside` | `free`: the housing may go out of round, only its net force and torque are taken outside; `held`: in a stiff frame all round |
| `--cycloid-housing-modulus` | of the housing (GPa; blank: as the discs; aluminium about 70) |
| `--cycloid-output-pin-ends` | the output pins are built in at `both` ends, or at `one` |

Files: `<name>_tolerance.png` and `<name>_tolerance.csv`, the band; `<name>_disc1_limits.dxf` (and of other discs that are parts of their own), the disc with its edge
at the limits outwards (layer `LIMIT_OUT`) and inwards (`LIMIT_IN`) and in the middle between them (`LIMIT_MIDDLE`), at true size.

## What comes out

60 N m per disc of 10 mm, pin circle 90 mm, bearing 300 N/µm, 8 output pins of 6 mm on 52 mm held at both ends, profile `balanced`, steel housing 120 mm outside, a size
±0.5 µm off. *Tolerance*: of the edge, ± everywhere, with exact pins; *both*: for the edge and the ring pins' places. Each with the preload that stands most.

**12 ring pins of 10 mm, `e` 2**; limits 1298 MPa and 0.1 arc minutes of play

| What gives | contacts only | | whole, housing held | | whole, housing free | | two discs, free |
|---|---|---|---|---|---|---|---|
| ring pins, N/µm | rigid | 100 | rigid | 100 | rigid | 100 | rigid |
| **tolerance, µm** | **±3.4** | **±16** | **±4.5** | **±17** | **±13** | **±28** | **±8.4** |
| both, µm | ±1.7 | ±8.7 | ±2.5 | ±9.4 | ±6.4 | ±15 | ±4.7 |
| preload, µm | 1 | 3 | 1 | 2 | 5 | 8 | 1 |
| largest pressure without errors, MPa | 962 | 948 | 947 | 934 | 891 | 899 | 885 |
| wind-up, arc min (see below) | 1.81 | 3.05 | 2.88 | 4.45 | 4.17 | 5.29 | 4.56 |
| lost motion, arc min | 0.12 | 0.19 | 0.31 | 0.35 | 0.30 | 0.23 | 0.46 |
| hysteresis at half the torque, arc min | 0.26 | 0.39 | 0.26 | 0.39 | 0.28 | 0.44 | 0.28 |
| drag at rest, N m | 0.05 | 0.05 | 0.04 | 0.04 | 0.07 | 0.10 | 0.05 |

**40 ring pins of 3 mm, `e` 0.675**; limits 1216 MPa and 0.1 arc minutes of play

| What gives | contacts only | | | whole, housing held | | whole, housing free | | |
|---|---|---|---|---|---|---|---|---|
| ring pins, N/µm | rigid | 100 | 50 | rigid | 50 | rigid | 100 | 50 |
| **tolerance, µm** | **±0.8** | **±3.8** | **±7.1** | **±1.2** | **±7.7** | **±1.6** | **±5.1** | **±8.7** |
| both, µm | ±0.4 | ±1.8 | ±3.4 | ±0.6 | ±3.9 | ±0.7 | ±2.5 | ±4.2 |
| preload, µm | 1 | 3 | 3 | 1 | 1 | 1 | 1 | 1 |
| largest pressure without errors, MPa | 924 | 889 | 877 | 889 | 851 | 813 | 809 | 808 |
| wind-up, arc min | 1.09 | 1.33 | 1.74 | 2.00 | 2.92 | 2.89 | 3.27 | 3.54 |
| lost motion, arc min | 0.07 | 0.09 | 0.14 | 0.27 | 0.36 | 0.22 | 0.22 | 0.22 |
| hysteresis at half the torque, arc min | 0.13 | 0.15 | 0.16 | 0.14 | 0.19 | 0.13 | 0.17 | 0.20 |
| drag at rest, N m | 0.018 | 0.021 | 0.010 | 0.012 | 0.002 | 0.004 | 0.005 | 0.004 |

What follows:

1. **Give next to the contact counts.** What lies between one pin and the next (the pin itself, its seat) evens out every error. A housing goes out of round only
   in waves longer than the spacing of the pins, so it helps 12 pins much and 40 pins little. For 40 pins only pins that give open the tolerance.
2. **Few pins stand more.** With everything rigid but the contacts 12 pins stand four times as much as 40.
3. **Whether the housing may go out of round decides** for 12 rigid pins between ±4.5 and ±13 µm. A real housing with flanges and a frame lies between `held` and `free`:
   look at both before relying on the larger one.
4. **Preload belongs to the tolerance.** Where everything gives, play and not pressure ends it first; a few micrometres of interference, which soft surroundings take with
   little force, close it. It costs drag at rest.
5. **Accuracy is not regained.** Whatever gives, the output's turn follows the errors: in both examples its turn under the torque varies by about 6 to 12 arc seconds per micrometre of tolerance
   (±3 µm: 31 to 35″ with 12 pins, 22 to 24″ with 40; ±13 µm with 12 pins: 126″). The limits do not look at it, the report gives it. A drive that must be accurate needs the small tolerance whatever its
   pressures allow.

The **wind-up** with `whole` is that of the output. The one with `contact` is that of the disc alone: it leaves out that the disc yields sideways on its bearing and the
output pins follow, which alone adds about an arc minute here. So the two do not compare like with like.

## The band by place

| Place | psi | |
|---|---|---|
| valley | 0 to 30° | pins without a lever: much room |
| lower flank | 45 to 75° | the hollow side |
| upper flank | 90 to 135°, 65 to 90 % of the height | the tightest: the lobe is most curved there and the pins have long levers |
| tip | 150 to 180° | much room inwards |

Two questions have two answers, and the files give both:

- **All places at once** (`outwards_um`, `inwards_um`): every place of every lobe may be off at random within the band, all at the same time, and 95 of 100 positions keep the limits. The band starts
  at 0.9 times the tolerance that is the same everywhere; then the four zones are widened in turn, outwards and inwards each by itself, 15 % at a time and up to four times that
  tolerance, as long as the limits hold for two sets of random errors; a third set checks it.
- **One place alone** (`alone_…`): that place (20° of psi to each side) is off alike on every lobe, all else is exact, and every position keeps the limits. This is the error of a grinding
  wheel's form. It can be less than the first, because it comes back at every pin; 20 µm stands for 20 or more.

So a disc has to meet both: each measured point inside the band, and the mean form of all lobes inside the limits for one place. The band supposes that the mean size is taken out by the choice of the pins,
apart from `--cycloid-size-error`.

## Random errors

An edge is off by a random mixture, for 120 reducers in 240 to 360 positions, always the same ones:

- waves once, twice and three times round the disc (run-out of the bore, oval and three-cornered discs);
- lobe to lobe: each lobe too high or low, and turned;
- a form that all lobes share, of four smooth waves;
- roughness without order.

Each disc is scaled so that it reaches its tolerance somewhere, and its mean is taken out. The size left over and the ring pins' errors come on top, even between their limits. *Stands* means that in 95 of 100 positions the
largest pressure and the play (the angle that no pin stops, the discs' centres held) stay below their limits. Errors only move the edge: that a wavy edge is also more curved is left out.

## The search

`--cycloid-pin-give searched` with `--cycloid-disc-error` starts with solid pins in close seats and the lightest preload. While only the play is too large it raises the preload (1, 2, 3, 5, 8, 12 µm); when
the pressure is too high it goes to pins that give twice as much. The stiffest pins that stand the tolerance are taken, with the lightest preload that is enough. For each step two profiles are made,
for exact discs and for discs with these errors, and the one that stands more is kept. The report lists every step with what it costs. It takes up to a minute or two.

Examples for ±8 µm: with contacts only 12 pins need to be hollow, about 230 N/µm (bore 4.9 mm of 10) and 40 pins about 41 N/µm (bore 2.1 of 3 mm, about 600 MPa of bending in the bore). In a free housing of 120 mm the 12 pins can stay solid with a preload of 5 µm, and
the 40 pins still need about 50 N/µm.

## What gives

The unknowns are the turn of the output, the turn of each disc and its shift on its bearing. A ring pin is pressed in by what these leave, less what housing and disc give way there under the forces of all pins; the contact itself is that of
[the load](cycloidal-load.md#the-load). The balance is the minimum of the stored energy. The discs share the housing, and the stiffer one takes more torque.

- **Housing**: a plain ring in plane strain with an exact solution for every wave of the load round it. The seats weaken it as if it began at the radius `R + r / sqrt(K2)`, `K2` being the spacing of the pins over their diameter.
  Each force is spread over the half circle of its seat.
- **Discs**: the same kind of ring from the bore to the mean radius of the lobes. The bearing carries the net force and the output holes the torque. What the contact's formula already counts (it looks two pin radii deep) is taken out. The output
  holes add `42 p³ (1 − ν²) / (π E B)` under each pin, `p` being their share of the ring they stand in.
- **Output pins**: beams with shear, built in at the faces of the discs, and the contact in the hole, counted as a straight spring. They push each disc along its eccentric. A clearance of the holes is played through first.

`K2` and `p` in these two formulas are FGPG's own fits to finite elements, see below.

Left out: tilting and uneven load over the width, the carrier and its bearings, the main bearings, the eccentric shaft, clearance and waviness of the bearings, errors of the output holes and pins, pins pressed by two of three discs at once, warmth and the oil
film. The eccentric's bearing gives most of all in these examples: its stiffness should come from its maker.

## Checks

`tests/test_cycloidal_stack.py`: the ring against Lamé's tube and a thin ring between two forces (Roark's Formulas, table 9.2, case 1), housings with seats against finite elements (six-node triangles; within 10 % of the largest displacement), beams against closed formulas, the balance of every disc,
of the output and of every contact, and the work put in against the energy stored. `tests/test_cycloidal_tolerance.py`: that a design stands its tolerance and no more, that the band holds, and that the limit curves of the DXF lie as far from the disc as the table says, within 0.25 µm.

Finite elements of 8 housings (spacing / diameter 1.1 to 5.8, wall 0.8 to 5 pin radii, 12 and 20 pins) put the inner radius of the ring at 0.35 to 0.89 pin radii beyond the pin circle; the formula gives 0.41 to 0.95. That makes the housing's give right within about 12 %, and 30 % too large where the pins nearly touch
(spacing / diameter 1.1). Of a lobed disc without holes they gave
the displacements of the plain ring within 2 %, of six discs with holes that take 27 to 55 % of their ring 0.8 to 6.8 times `(1 − ν²) / (π E B)` more under a pin.

Nothing here is compared with a measured reducer. Published cases that give housing, output pins and errors together with results were not found.
