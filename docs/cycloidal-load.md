# FGPG: Cycloidal reducers under load, and lobes without play

With `--cycloid-torque` FGPG calculates how a disc of [a cycloidal reducer](cycloidal.md) really meets its ring pins: the
force and contact pressure on every pin, how many pins carry and how evenly, play, lost motion, hysteresis, stiffness and
transmission error. With `--cycloid-profile` it also searches the curve of the lobes that serves these best without play.

```
python -m fine_gear_profile_generator.main --headless --cycloid --cycloid-pins 12 --cycloid-pin-circle 90 --cycloid-pin-diameter 10 --cycloid-eccentricity 2 --cycloid-disc-width 10 --cycloid-output-pins 8 --cycloid-output-circle 52 --cycloid-output-pin-diameter 6 --cycloid-torque 60 --cycloid-bearing-stiffness 300 --cycloid-profile balanced
python -m fine_gear_profile_generator.main --headless --params examples/cycloidal_without_play.json --step
```

Without these options nothing changes.

| Option | Meaning |
|---|---|
| `--cycloid-torque` | output torque (N m), shared equally by the discs |
| `--cycloid-profile` | `given`: the lobes as the clearances say; `balanced`, `even_force`, `low_pressure`, `low_friction`: searched, see [The search](#the-search) |
| `--cycloid-preload` | interference (mm) of a searched profile where it touches (blank: 0.001; 0: none, the flank clearance is then the least) |
| `--cycloid-friction` | coefficient of friction between disc and pins (blank: 0.05) |
| `--cycloid-bearing-stiffness` | radial stiffness of the eccentric's bearing in one disc (N/µm; blank: rigid) |
| `--cycloid-pin-stiffness` | stiffness of a ring pin in the housing (N/µm; blank: rigid) |
| `--cycloid-pin-error` | each pin stands up to this much (mm) nearer or farther, at random (blank: 0) |
| `--cycloid-modulus` | elastic modulus of disc and pins (GPa; blank: 206) |

With a searched profile `--cycloid-tip-clearance` is the least clearance at the tips and in the valleys. Files besides those of every
reducer: `<name>_load.png` and `<name>_load.csv` (clearance, force and pressure along a lobe). The record has all values
and the terms of the curve. In the window the inputs are folded in frame 1.9.

## What others found

Published, with the source ([list](#sources)):

- **Clearance costs pins.** In theory half of the ring pins carry. In one calculation 5 µm of `dR` with 10 µm of `dr` left 7 to 8 of
  20, raised the largest force from 200 to 375 N and the pressure from 696 to 902 MPa [1]; in another 8 µm of `dr` halved the loaded
  pins and raised the pressure from 868 to 1017 MPa [2].
- **How play is taken out.** Makers of robot reducers quote 0.1 to 0.3 arc minutes of play from close fits and many pins in contact, not
  from a preload [3]. Preloaded ways are a ring split in two halves turned against each other, or a conical disc pushed in: a test
  of both had less play and more friction the harder they were set [4]. Elastic rollers on the output pins take the play out of the
  output holes (US 4 297 920, expired).
- **Lost motion and hysteresis.** Lost motion is a sum of play, elastic wind-up and friction [5]. The maker of [3] puts most of
  the hysteresis down to friction. For the whole reducer the stiffness of the support bearings matters most to the rigidity, and the clearance
  of the eccentric's bearing to lost motion [6]; in another calculation a real bearing lowered the largest load on a pin by 20 % [7].
- **Stick-slip** needs a friction at rest greater than in motion, little damping and a speed below a critical one [8]. Friction in these reducers
  does fall with speed at first and is least at some speed [9]. Needle bearings have a coefficient of 0.002 to 0.0035 [10]; a model of boundary lubrication in
  cycloidal reducers takes 0.05 [11].
- **Even pressure** is the aim of several published modifications by `dr`, `dR` and a turn of the profile, some with the elastic
  deformation in them [12], and of one in separate pieces about the place of the inflection [13].

FGPG's conclusions from these, and its own calculations below:

1. Preload raises friction. So the preload should be as light as the errors allow, and only where the lever is long: on the flank, not
   at the tips and valleys, where a pin presses without holding the disc.
2. The profile decides play, how evenly the pins carry and the drag at rest. It hardly changes the hysteresis under load: that
   goes with the coefficient of friction. Ring pins that roll (sleeves on needles) lower it about in proportion, from 0.05 to 0.003 by a factor of 17.
3. **Stick-slip is not predicted.** It depends on the drive's inertia, damping, control and on how the friction falls with speed, which FGPG does
   not know. Little drag at rest and little hysteresis work against it, and both are reported.

## The load

The eccentric is held and the torque turns the disc by `θ` against the pins; on a bearing that gives way the disc also shifts by `d`. A
pin with the clearance `g` (negative: interference) and the lever `l = P × n` is pressed in by `δ = θ l + d · n − g`, and pushes back with the force `F` of

`δ = F / (π B) · (1 − ν²) / E · (2 ln(4 r / b) − 1 + 2 ln(4 ρ / b) − 1) + F / k_pin`, `b = sqrt(4 F / (π B E′ κ))`, `p = sqrt(F E′ κ / (π B))`

(Hertz's line contact; the approach as in [2], Eq. 20) with `κ = 1/r + 1/ρ`, `E′ = E / (2 (1 − ν²))`, the width `B` of a disc and its
radius `ρ` at the contact, the relief included. Torque and forces balance: the eccentric's bearing takes what the pins and the output pins leave.
The output pins press in proportion to their levers, along the eccentric.

- **Loaded pins**: those with at least 1 % of the largest force at the time. *As even as this many pins loaded alike*: `(Σ F)² / Σ F²`.
- **Play**: the turn that no pin stops, without load. **Lost motion**: between +3 % and −3 % of the torque, without friction.
- **Hysteresis**: while the torque rises `T = Σ F (l + μ m)`, while it falls `T = Σ F (l − μ m)`, `m` being the lever of the friction at the
  contact. The turn between the two at the same torque is the hysteresis, with the input held, as makers measure it. The play is left out.
- **Drag at rest**: friction torque at the eccentric without load, `μ Σ F a / (N − 1)`, `a` the distance of the contact from the point about which the disc rolls.
- **Transmission error**: how much the turn under the full torque changes while the eccentric turns.

With `--cycloid-pin-error` every pin has an error of its own in each of 240 positions, always the same ones, and the *largest* values are
those that 95 of 100 positions stay below.

### Against published cases

No value was fitted. Both papers hold the bearing rigid.

| Case | | Published | FGPG |
|---|---|---|---|
| [1] 40 pins of 6 mm on 128 mm, `e` 1.3, 12 mm wide, 100 N m | largest force | about 200 N | 218 N |
| | pressure | 696 MPa (finite elements 796) | 717 MPa |
| the same with `dr` = 10, `dR` = 5 µm | largest force | 375 N | 333 N |
| | pressure | 902 MPa (finite elements 997) | 885 MPa |
| | loaded pins | 7 to 8 | 9 |
| [2] 40 pins of 7 mm on 164 mm, `e` 1.5, 12 mm wide, 250 N m | pressure | 868 MPa | 809 MPa |
| | turn | 4.75″ | 4.03″ |
| the same with `dr` = 8 µm | pressure | 1017 MPa | 1010 MPa |
| | turn | 37.9″ (pins' seats included) | 35.6″ |
| [13] 10 pins of 20 mm on 200 mm, `e` 5, 20 mm wide, 800 N m | largest force | 8852 N (finite elements 8510) | 7250 N |

The differences come from the approach of the two bodies, which depends on how deep into the disc it is measured (FGPG counts a disc
radius of at most two pin radii), and in the last case probably from how few pins carry.

## The search

The lobe lies `r + g(ψ)` inside the path of the pins, `ψ = (N − 1) φ`, 0 in the valley and 180° at the tip, with

`g(ψ) = Σ c_j cos(j ψ)`, `j` = 0 to 6:

a free smooth curve, the same on both flanks, instead of `dr` and `dR`. Its edge is the line that circles of that radius about the path all touch,
so `g` is exactly the clearance of a pin there. The search changes the seven terms to make small, each as a share of its value for the theoretical profile: the
largest pressure, the largest force, the lost motion, the drag at rest and the friction at the torque. What weighs how much is FGPG's choice:

| Profile | Weighs most |
|---|---|
| `balanced` | force, then pressure |
| `even_force` | the largest force: the load shared most evenly |
| `low_pressure` | the largest pressure |
| `low_friction` | the friction at the torque: fewer pins carry, those with the longest levers |

Its limits: the overlap is nowhere more than the preload, none at the tips and valleys, and over one spacing of the pins on each flank at least half of the
preload, so that some pin always holds the disc each way. The relief may change the relative curvature by half at most. Several starts are tried; 24 random ones
found nothing better by more than 0.3 %, which is no proof.

**Even force and even pressure are two things.** The pressure grows with the root of force and curvature, and the lobe is most curved
towards the tip. Equal forces press hardest there; equal pressures put more force on the hollow side of the flank.

### Examples

Bearing 300 and 600 N/µm, friction 0.05, preload 1 µm. Small: 12 pins of 10 mm on 90 mm, `e` 2, 10 mm wide, 60 N m, 8 output pins on 52 mm. Large: 40 pins of 7 mm on
164 mm, `e` 1.5, 12 mm wide, 400 N m, 10 output pins on 104 mm.

| Small | clearance 0.01 | theoretical | `balanced` | `even_force` | `low_pressure` | `low_friction` |
|---|---|---|---|---|---|---|
| largest pressure, MPa | 1203 | 1039 | 962 | 969 | 927 | 1026 |
| largest force, N | 1331 | 967 | 923 | 913 | 1074 | 1158 |
| loaded pins, mean | 3.6 | 7.1 | 6.9 | 6.9 | 6.5 | 4.3 |
| largest / mean force | 1.49 | 1.50 | 1.34 | 1.33 | 1.51 | 1.37 |
| largest / mean pressure | 1.30 | 1.35 | 1.24 | 1.24 | 1.20 | 1.23 |
| play, arc min | 3.16 | 0 | 0 | 0 | 0 | 0 |
| lost motion, arc min | 3.34 | 0.12 | 0.12 | 0.12 | 0.12 | 0.13 |
| hysteresis at half the torque, arc min | 0.18 | 0.26 | 0.26 | 0.26 | 0.24 | 0.17 |
| the same, friction 0.003 | 0.011 | 0.016 | 0.016 | 0.016 | 0.014 | 0.010 |

| Large | clearance 0.01 | theoretical | `balanced` | `even_force` | `low_pressure` | `low_friction` |
|---|---|---|---|---|---|---|
| largest pressure, MPa | 1386 | 1146 | 1077 | 1087 | 1009 | 1162 |
| largest force, N | 1108 | 768 | 737 | 724 | 936 | 909 |
| loaded pins, mean | 12.3 | 26.8 | 22.5 | 22.7 | 20.8 | 12.5 |
| largest / mean force | 1.51 | 1.50 | 1.37 | 1.34 | 1.78 | 1.32 |
| largest / mean pressure | 1.33 | 1.40 | 1.26 | 1.27 | 1.22 | 1.22 |
| play, arc min | 1.18 | 0 | 0 | 0 | 0 | 0 |
| lost motion, arc min | 1.25 | 0.05 | 0.05 | 0.05 | 0.06 | 0.06 |
| hysteresis at half the torque, arc min | 0.055 | 0.089 | 0.072 | 0.073 | 0.055 | 0.040 |
| the same, friction 0.003 | 0.0033 | 0.0053 | 0.0043 | 0.0044 | 0.0033 | 0.0024 |

The theoretical profile without clearance cannot be made or assembled as it is: with errors of the pins of ±2 µm it touches everywhere at once. Then its drag at rest is 0.26
and 0.57 N m, that of `balanced` 0.12 and 0.06 N m, and the largest pressures are 1315 and 1686 against 1244 and 1631 MPa. Such errors matter more than the
choice of the curve: they decide how evenly the pins carry.

## What it takes to make one

- The profile departs from the theoretical one by 1 µm in the small example and by up to 3 µm in the large one. Disc and pins have to be ground and sorted to about 1 µm for it to mean anything; choose the preload near the error of the
  pins that remains, and look at the result with `--cycloid-pin-error`.
- **Warmth.** A disc 10 K warmer than the ring grows by about 5 µm on a radius of 45 mm and 9 µm on 82 mm: more than the preload. A steel
  disc in an aluminium housing changes its fit with the temperature of the whole drive.
- **The output holes.** A clearance `c` of their diameter on the circle `D` lets the disc turn by about `2 c / D`: 0.05 mm on 52 mm are 6.8 arc minutes. Without play in the
  lobes, the output pins and the eccentric's bearing decide the play of the drive.

Left out: errors of the disc, tilting, the give of the output pins and of the housing, clearance of bearings, the oil film, and that a contact
creeps before it slides (the hysteresis is that of full sliding, so at small movements it is too large). Friction in the
bearings, the output holes and the seals adds to the hysteresis of the drive.

## Sources

1. *Tehnički vjesnik* (Technical Gazette), January 2023, load distribution and optimal modification of a cycloid-pin gear pair, hrcak.srce.hr/file/417615 (open access).
2. X. Li, L. Tang, H. He, L. Sun, *Machines* 10 (2022) 672, doi:10.3390/machines10080672 (open access).
3. Nabtesco Precision Europe, FAQ on backlash, nabtesco.de (read January 2027).
4. J. Volbeda, *Anti-Backlash Mechanisms for Cost-Effective Cycloidal Drive Robotic Actuators*, master's thesis, University of Twente, 2024.
5. Z. Shi, H. Cheng, B. Yu, H. Li, *Machines* 10 (2022) 765, doi:10.3390/machines10090765 (open access).
6. Xu, Zhao, Geng, Deng, hysteresis curve, torsional rigidity and lost motion of the RV reducer, *Mechanism and Machine Theory* (2026), S0094114X25004240 (abstract read only).
7. Kim, Lee, Ahn, torsional stiffness of a cycloid gear considering bearing and Hertz contact, KSPE autumn conference 2008.
8. J. Abdo, A. A. Abouelsoud, *Journal of Theoretical and Applied Mechanics* 49 (2011) 971–986.
9. H. Xu, Z. Shi, B. Yu, H. Wang, *Applied Sciences* 9 (2019) 2146, doi:10.3390/app9102146 (open access).
10. JTEKT (Koyo), bearing knowledge, table 8-1, friction coefficients of rolling bearings.
11. J. Padgurskas et al., *Lubricants* 13 (2025) 268 (open access).
12. *Machines* 11 (2023) 775, doi:10.3390/machines11080775; *Applied Sciences* 14 (2024) 845 (both open access); Chinese patent CN 110414056 B (shown as lapsed, fee not paid, in October 2026).
13. *Lubricants* 14 (2026) 427 (open access).

Three patents on drives that adjust their play, US 10 926 792, US 6 948 402 and US 12 013 013, could not be opened, so nothing here says what they cover. This is no search for rights.

## Checks

`tests/test_cycloidal_load.py` holds cases 1 and 2 to the published values, solves a position again pin by pin with a root finder, checks the balance of
forces and torque, the slopes of the search against differences, and leads a pin past the drawn lobe of the DXF by the motion alone: its distance is the curve of the record
within 0.12 µm.
