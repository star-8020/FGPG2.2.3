# FGPG: Gear data, helical gears, checks and inspection

Part of the FGPG documentation; start with the [README](../README.md).

## Basic gear data (ISO 21771-1)

Every run also reports the basic data of both gears and the mesh, in ISO 21771-1:2024 terms
(GUI notes, headless `Basic data (...)` lines, run record `basic_data`). These values are a
report only; they do not change the drawing or any other result. All values are taken in the
transverse section that is drawn, so they hold for spur and helical pairs.

| Value | Symbol | Clause |
|---|---|---|
| Reference, base, tip, root, working pitch diameter | `d`, `d_b`, `d_a`, `d_f`, `d_w` | 4.6, 5.3.5 |
| Generating profile shift (root circle follows it, see [Backlash `b`](inputs.md#backlash-b)) | `x_E` | 9.5 |
| Tip and root form diameter (ends of the drawn involute) | `d_Fa`, `d_Ff` | 9.7 |
| Active tip and root diameter, form over dimension | `d_Na`, `d_Nf`, `c_F = (d_Nf − d_Ff)/2` | 5.5.2, 5.5.5 |
| Tooth thickness on the tip circle (transverse; normal for helical) | `s_at`, `s_an` | 9.10 |
| Tip clearance of each tip over the mating root circle | `c` | 5.3.8 |
| Working transverse pressure angle, length of path of contact | `α_wt`, `g_α` | 5.3.4, 5.5.6 |
| Backlash: normal, transverse, circumferential, radial | `j_bn`, `j_bt`, `j_wt`, `j_r` | 5.6 |
| Sliding factor at the ends of the path of contact | `K_g` (A, E) | 5.7.6 |
| Specific sliding at the active root and tip of each gear | `ζ` | 5.7.7 |
| Tooth depth, addendum, dedendum of the drawn tooth; working depth | `h`, `h_a`, `h_f`; `h_w` | 4.7, 5.3.7 |
| Lowest and highest point of single tooth contact (points B and D) | `d` at B, D | 5.5.6 |
| Addendum and dedendum path of contact of the pinion | `g_a1` (C to E), `g_f1` (A to C) | 5.5.6 |
| Transverse radius of curvature (= length of roll) at A, B, C, D, E | `ρ_t` | 4.4.10, 5.5.7 |
| Length of roll at `d_Ff` and `d_Fa`, length of the drawn involute | `L_Ff`, `L_Fa`, `L_yt` | 4.4.10, 4.4.11 |
| Equivalent radius of curvature at B, C, D in the normal plane | `ρ_red` | 4.9, 7.4 |
| Smallest radius of curvature of the generated root fillet (trochoid) and the diameter there | `ρ`, `d` | 10.4, 11.4.5 |
| Shaper-cut root: teeth and outside diameter of the cutter that cuts the root circle `d_f` as drawn (see [Shaper-cutter fillet](fillets.md#shaper-cutter-fillet-how-it-works)) | `z_0`, `d_a0` | 11 |
| Transverse pitch and transverse base pitch | `p_t`, `p_bt` | 4.5 |
| Angular backlash of each gear | `φ_j` | 5.6.6 |
| Tip thickness with a tip chamfer | `s_aK` | 8.2.2, 9.10 |
| Helical: base and working helix angle, normal and axial pitch, lead | `β_b`, `β_w`, `p_n`, `p_x`, `p_z` | 4.4.6, 4.4.7, 4.5, 5.3.6 |
| Helical with a face width: overlap roll length, longest contact line, least and greatest sum of the contact lines | `g_β`, `l_max`, `Σl` | 5.5.9.4, 5.5.10 |
| With a speed `n1` of gear 1: angular velocities, circumferential velocity (gear 1 on `d`, pair on `d_w`), normal velocity, sliding velocity at A and E, rolling velocities of both gears at A and E | `ω`, `v`, `v_w`, `v_n`, `v_g`, `v_r` | 5.7.1 to 5.7.5 |

Notes:

- `d_a` and `d_f` are the circles as drawn (after tip shortening, a fitted pointed tip or a
  mating-optimised root). For a ring gear the tip circle is the inner and the root circle the
  outer circle, and `c_F = (d_Ff − d_Nf)/2`.
- The active tip diameter `d_Na` is the tip form diameter `d_Fa`, where the tip round starts, as
  long as the mate's involute reaches that far. Where it does not (an undercut pinion, for
  example), the mate's `d_Ff` ends the contact (5.5.2): the mate gets `d_Nf = d_Ff` and `c_F = 0`,
  `d_Na` is the diameter that touches there, and the output says how far the tip goes past the
  involute along the line of action. Example: m 2.5, z 8 / 60, x = 0, b = 0.05 has `g_α` = 6.19 mm and
  `d_Na2` = 151.06 mm (`d_Fa2` = 154.71 mm). The stress and load capacity estimates still use the
  path from tip form circle to tip form circle.
- The contact cautions use the tip circle itself, so a caution can appear while `c_F` is still
  positive. `g_α` divided by the transverse base pitch is the contact ratio over the drawn flanks;
  this is the transverse contact ratio of ISO 21771-1 (5.5.9), which counts the active diameters.
  The nominal contact ratio, from tip circle to tip circle, is larger.
- The backlash follows from the tooth thicknesses on the working pitch circles at the reported
  centre distance, so it is `j_bn = 2·b·m_n` (see [Backlash `b`](inputs.md#backlash-b)).
- ISO 21771-1 leaves the minimum tip thickness to the material and heat treatment. FGPG adds a
  note when `s_an < 0.2·m_n` (a common guideline; 0.4·m_n is usual for case-hardened teeth).
- `ζ` is negative at the root and positive at the tip. At the base circle it is infinite and
  shown as `inf`.
- The points A to E lie on the path of contact over the drawn flanks: A where the gear's active
  tip meets the line of action, E at the pinion's active tip (the pinion is the external gear),
  B one transverse base pitch from E and D one from A. B and D are given only when the contact
  ratio over the drawn flanks lies between 1 and 2; otherwise they are shown as `-`. The highest
  point of single tooth contact is the load point of `Y_F·Y_S`. When the pitch point C lies
  outside the path of contact, `g_f1` (or `g_a1`) is negative.
- The radius of curvature of each flank is the transverse length of roll at that point. Its
  normal value is `ρ_t / cos β_b` (4.9), and the equivalent radius
  `1/ρ_red = 1/ρ_1n + 1/ρ_2n` (a ring flank is concave, so its term is negative) is the radius
  Hertzian contact stress is worked out with.
- The trochoid is the envelope of the tool's tip round, a circle or, for a helical gear, an
  ellipse in the transverse plane whose own radius of curvature ISO gives (10.4 for a hob,
  11.4.5 and B.5 for a pinion-type cutter). FGPG takes the radius of curvature from the
  generated fillet itself, 201 points of the exact curve, and reports the smallest (usually at
  the root circle). At the bottom of the fillet it is checked against Euler-Savary: the
  curvature centre of the round, `a` below the pitch point, moves on a path of radius
  `a²/(k + a)` with `1/k = 1/r + 1/r_0` (`k = r` for a rack), and the round's own radius
  (`ρ_aP0`, or `r_ea²/r_eb = ρ_aP0 / cos²β` for the ellipse) is added. For a protuberance
  hob it is taken from the curves the tip round and the protuberance flank generate, where
  they form the fillet. For a ring cut by a pinion-type cutter (`shaper_trochoid`) the cutter
  rolls inside the ring, so `1/k = 1/r_0 − 1/r` and `a` lies beyond the pitch point. It is not
  given for a sharp tool tip, a mating-optimised fillet or a ring with the rack fillet (whose
  root is the tool round itself, an approximation).
- The angular backlash is `φ_j = 2·j_wt / d_w` (shown in arc minutes), the same as
  `2·j_bn / (m_n·z·cos α_n)`.
- With a tip chamfer the thin-tip note uses `s_aK`, as 9.10 asks.
- `Σl` changes as the teeth roll unless the overlap ratio is a whole number; its average is
  `ε_α·b / cos β_b`. It needs the face width (`face_width`).
- The velocities need the rotational speed of gear 1, `speed_n1` in rpm (GUI *Speed, n1*,
  headless `--speed`; 0, the default, gives none). They are in m/s, in the transverse plane:
  `ω = π·n/30`, `v_w = ω·d_w/2000`, `v_n = ω·d_b/2000` (the same for both gears),
  `v_r = ω·ρ/1000` and `v_g = |v_r1 − v_r2| = K_g·v_w`, largest at A and E and zero at C.
  Example: the default pair at 1500 rpm gives `v_w` = 1.424 m/s and `v_g` = 0.473 / 0.556 m/s at
  A / E.

Default pair (m = 1, z = 18/36, x = 0.2/0, b = 0.05): `d_w` = 18.1299/36.2598 mm,
`c_F` = 0.0910/0.2962 mm, `s_a` = 0.536/0.697 m, `c` = 0.318 m, `j_bn` = 0.100 mm,
`ζ` at the root −2.395/−1.697, single tooth contact from `d` = 17.737 to 18.893 mm on gear 1,
`ρ_red` at C 2.176 mm, `φ_j` = 40.6′/20.3′. `tests/test_basic_data.py` checks the values against
the closed formulas of the clauses above, and `Σl` against a sampled zone of action.

---

## Hertz contact stress

With a torque on gear 1 (`torque_t1` in N·m: GUI *Torque, T1*, headless `--torque`; 0, the
default, gives none) and a face width, every run also reports the Hertz contact stress along the
path of contact (GUI and headless `Contact stress` lines, run record `contact_stress`). It is a
report only and a first estimate for comparing designs (issue #40), not a load capacity rating.

- The force on the base circle `F_bt = 2000·T1 / d_b1` acts along the line of action; in the
  normal plane `F_bn = F_bt / cos β_b`. It is spread evenly over all contact lines in mesh,
  giving the line load `w = F_bn / Σl` (N/mm). For spur gears `Σl` is the face width times
  the number of tooth pairs in contact, so the load is shared equally in double contact (A to B
  and D to E) and carried by one pair from B to D. For helical gears the least sum of the contact
  lines (`Σl` min, ISO 21771-1, 5.5.10) is used at every point, an upper bound.
- `σ_H = Z_E·√(w / ρ_red)` with the equivalent radius of curvature `ρ_red` in the normal plane
  (ISO 21771-1, 7.4; a ring flank is concave) and
  `Z_E = √(1 / (π·((1 − ν1²)/E1 + (1 − ν2²)/E2)))`. The material of each gear is its modulus of
  elasticity `elastic_modulus_e` (MPa) and Poisson's ratio `poisson_ratio_nu`; steel (206000 MPa,
  0.3, `Z_E` = 189.8 √MPa) unless given. `elastic_modulus_e2` and `poisson_ratio_nu2` (GUI
  gear 2 frame, headless `--elastic-modulus-2`, `--poisson-2`) default to the gear 1 values.
- Reported: `F_bt`, `F_bn`, `Z_E`, the number of pairs in contact (spur) or `Σl` min (helical),
  `σ_H` at A to E and its largest value along the path with the diameters on both gears where it
  occurs. The run record also holds the curve `(d1, d2, σ_H)` from A to E.
- Not counted: the load distribution across the face width (lead crowning, end relief,
  misalignment; this needs the 3D model, issues #42 and #43), the effect of profile
  modifications and tooth deflection on the load sharing (a relief at the tip unloads A and E;
  see the relief suggestion below), and the load factors `K` of ISO 6336.

For comparison the nominal flank stress of ISO 6336-2 is given with all `K` factors 1:
`σ_H0 = Z_H·Z_E·Z_ε·Z_β·√(F_t/(d_1·b)·(u + 1)/u)`, with the zone factor `Z_H`, the contact ratio
factor `Z_ε`, the helix angle factor `Z_β = 1/√cos β` and the single pair tooth contact factors
`Z_B`, `Z_D` (from `M_1`, `M_2`). FGPG takes `ε_α` and `M_1`, `M_2` from the drawn flanks (the
standard writes `M_1`, `M_2` with the tip diameters) and gives no `Z_B`, `Z_D` for internal
pairs. These are the well-known formulas of ISO 6336-2, written without the standard at hand; they
are a first step towards an ISO 6336 rating (issue #44), not that rating.

Default pair with `T1` = 2 N·m and `b` = 10 mm: `σ_H` at A/B/C/D/E = 623.6/662.5/625.8/595.9/
421.9 MPa (largest at B, `d1` = 17.737 mm), `σ_H0` = 573.8 MPa, `Z_B` = 1.059.
`tests/test_contact_stress.py` checks the pressure at C against the Hertz formula for two
cylinders, the single contact pressure against `σ_H0 / Z_ε` and the ratio of the pressures at B
and C against `M_1`.

### Relief suggestion

With the same inputs the run also suggests how much tip relief to give (`Relief` lines, run
record `contact_stress.relief_recommendation`). ISO 21771-1 (8.3.2) defines the shape of a relief
but no amounts, so this is a first estimate for one load, to start from:

- Stiffness from ISO 6336-1 method B: the single stiffness `c' = c'_th·C_M·C_R·C_B·cos β` with
  `c'_th = 1/q'` (`q'` from the virtual numbers of teeth and the profile shifts of the pinion and
  wheel; a ring counts with an infinite number of teeth), `C_M` = 0.8, `C_R` = 1 (solid gear blanks;
  bores and rims are not counted) and `C_B` from the dedendum of the basic rack and the pressure
  angle (the mean of both gears). The mesh stiffness is `c_γα = c'·(0.75·ε_α + 0.25)`. These are
  the well-known formulas, written without the standard at hand (a step towards issue #44).
- Amount: the deflection of one tooth pair under the load, `C_a = F_t / (b·c')` (in ISO 6336-1 the
  tip relief that just makes up for the deflection; application factor `K_A` = 1). For another
  design load scale it with the torque.
- Where: on each gear's tip, ending at its tip contact (E on gear 1, A on gear 2 for an external
  pair), starting either at the point of single contact next to the tip (*long* relief, D on
  gear 1 and B on gear 2, so the whole double contact zone is relieved) or halfway between that
  point and the tip contact (*short* relief). A long relief evens out the transmission error at the
  design load; a short relief takes less of the flank and keeps more contact at light loads.
- For an internal pair the relief for the ring's tip is given as a root relief of the pinion, from its
  single contact point B down to A. The same amount can be taken off the ring's tip instead.
- A relief already given on that flank is shown next to the suggestion. Enter a suggestion as
  `tip_relief_caa` / `tip_relief_dca` (gear 2: `…2`; see [Tip and root relief](inputs.md#tip-and-root-relief)).

Not worked out: the load sharing and the contact stress with the relief, the transmission error
(no LTCA or FEA), profile crowning, and loads that vary. Default pair with `T1` = 2 N·m and
`b` = 10 mm: `c'` = 12.85, `c_γα` = 17.47 N/(mm·µm), `C_a` = 1.7 µm, long relief from
`d` = 18.893 mm (gear 1) and 36.704 mm (gear 2). The tests check `c'` against a hand calculation,
the start diameters against the single contact points of the basic data, and draw the suggested
reliefs.

## ISO 6336 load capacity (reference values)

With a torque `T1`, a face width and at least one of the ISO 6336 inputs below, the run also
rates the pair for pitting and tooth root bending (issue #44; GUI and headless `Load capacity`
lines, run record `load_capacity`). Nothing changes without such an input. **All of it is a
reference value:** the ISO 6336 texts were not at hand, so the formulas are their generally known
forms and every item to verify is listed in [ISO 6336 check list](iso6336-check.md). The report
says so on its first line, and lists every factor that was taken as 1 because it was not given.

Inputs (all blank by default; GUI gear 2 frame, folded section *Load capacity, ISO 6336*;
headless options in brackets; parameter file keys in `RATING_FIELDS`, `core/models.py`):

| Input | Symbol | Blank means |
|---|---|---|
| Application factor (`--ka`) | `K_A` | 1 |
| Dynamic factor (`--kv`) | `K_v` | 1 |
| Face load factor (`--khb`) or effective mesh misalignment in µm (`--fby`) | `K_Hβ`, `F_βy` | from `F_βy`, else 1 |
| Transverse load factor (`--kha`), or base pitch deviation and running-in allowance in µm (`--fpb`, `--ya`) | `K_Hα`, `f_pb`, `y_α` | from `f_pb`, else 1 |
| Contact and bending stress limits of each gear in MPa (`--sigma-hlim`, `--sigma-flim`, `-2` for gear 2) | `σ_Hlim`, `σ_Flim` | no safety factor (gear 2: gear 1 value) |
| Life factors of each gear (`--znt`, `--ynt`, `-2`) | `Z_NT`, `Y_NT` | 1 (gear 2: gear 1 value) |
| Other factors, one product each (`--z-other`, `--y-other`) | `Z_L·Z_v·Z_R·Z_W·Z_X`, `Y_δrelT·Y_RrelT·Y_X` | 1 |
| Minimum safety factors (`--sh-min`, `--sf-min`) | `S_Hmin`, `S_Fmin` | not checked |

How the factors are worked out when not given directly (ISO 6336-1 method B forms; `c_γα` is the
mesh stiffness of the [relief suggestion](#relief-suggestion), `c_γβ = 0.85·c_γα`,
`F_m/b = F_t·K_A·K_v/b`):

- `K_Hβ = 1 + F_βy·c_γβ/(2·F_m/b)` while that ratio is below 1, else `√(2·F_βy·c_γβ/(F_m/b))`.
- `K_Fβ = K_Hβ^N_F`, `N_F = (b/h)²/(1 + b/h + (b/h)²)`, `b/h` the smaller of the two gears (at
  least 3).
- `K_Hα`, `K_Fα` from `F_tH/b = F_m/b·K_Hβ`: `ε_γ/2·(0.9 + 0.4·c_γα·(f_pb − y_α)/(F_tH/b))` for
  `ε_γ ≤ 2`, `0.9 + 0.4·√(2(ε_γ − 1)/ε_γ)·c_γα·(f_pb − y_α)/(F_tH/b)` above; at least 1, at most
  `ε_γ/(ε_α·Z_ε²)` (`K_Hα`) and `ε_γ/(0.25·ε_α + 0.75)` (`K_Fα`). A `K_Hα` given directly is used
  for `K_Fα` too.

Stresses and safety factors:

- Contact: `σ_H = Z_B,D·σ_H0·√(K_A·K_v·K_Hβ·K_Hα)` with `σ_H0`, `Z_B`, `Z_D` of the
  [contact stress report](#hertz-contact-stress) (`Z_B` for the ISO pinion, the gear with fewer
  teeth; taken as 1 where they are not worked out, as for an internal pair, with a note);
  `σ_HG = σ_Hlim·Z_NT·(Z_L·Z_v·Z_R·Z_W·Z_X)`, `S_H = σ_HG/σ_H`.
- Root: `σ_F = F_t/(b_F·m_n)·Y_F·Y_S·Y_β·K_A·K_v·K_Fβ·K_Fα` with `Y_F`, `Y_S` of the drawn fillet
  ([root strength](fillets.md)), `Y_β = 1 − ε_β·β/120°` (`ε_β` at most 1, `β` at most 30°),
  `Y_B = Y_DT = 1`, and `b_F` the gear's own face width, at most the common width plus one normal
  module each side; `σ_FG = σ_Flim·Y_ST·Y_NT·(Y_δrelT·Y_RrelT·Y_X)` with `Y_ST = 2`,
  `S_F = σ_FG/σ_F`. A ring gear has no `Y_F`, `Y_S` in FGPG, so it gets no root rating.
- With `S_Hmin`, `S_Fmin` the report gives the permissible stresses `σ_HP = σ_HG/S_Hmin`,
  `σ_FP = σ_FG/S_Fmin` and says whether each safety factor is at least the minimum.

Not worked out yet (see the [check list](iso6336-check.md)): `K_v` from the speed and accuracy,
life factors from the number of load cycles, the other factors one by one, a thin rim and the deep
tooth factor. FGPG holds no table values of ISO 6336-5, so the material limits are always inputs.

Example (default pair, regression case `spur_load_capacity`): `T1` = 2 N·m, `b` = 10 mm,
`K_A` = 1.25, `F_βy` = 10 µm, `f_pb` = 8 µm, `y_α` = 1 µm, `σ_Hlim` = 1500 MPa, `σ_Flim` = 430 MPa,
`Z_NT` = 1.1 gives `K_Hβ` = 3.27 (a light line load, `F_m/b` = 27.8 N/mm, makes a given
misalignment count a lot), `K_Hα` = 1.06, `σ_H` = 1266 MPa and `S_H` = 1.30 on gear 1, `σ_F` =
266 MPa and `S_F` = 3.23. `tests/test_load_capacity.py` checks each factor against a hand
calculation and rebuilds the stresses from the contact stress report and `Y_F`, `Y_S`.

---

## Helical gears

Set the helix angle `β` (GUI *Helix Angle β*, `--helix-angle`, `helix_angle_beta` in
`config.json`). All gear inputs stay in the **normal plane**, as on the hob: module `m_n`,
pressure angle `α_n`, profile shift, backlash, addendum, dedendum and the hob tip radius `c`
are normal values. FGPG draws the **transverse section** (the plane perpendicular to the axis),
which is what a 2D drawing and a wire-EDM or a CAD sweep use:

- `m_t = m_n / cos β`, `tan α_t = tan α_n / cos β` (ISO 21771-1);
- radial lengths stay the same (`x·m_n`, `a·m_n`, `d·m_n`), so the tip, root and reference
  diameters, the centre distance and the working pressure angle follow ISO 21771-1;
- the backlash `b` thins each flank by `b·m_n/2` in the normal plane, as for a spur gear, by
  moving the rack in by `b·m_n / (2 sin α_n)` (the same radial infeed in the transverse section);
- the hob tip round of radius `c·m_n` becomes an **ellipse** in the transverse section (semi-axes
  `c·m_n` radially and `c·m_n / cos β` along the pitch line). The rack fillet is the envelope of
  this elliptical tip, so it is not a scaled spur fillet. Undercut is detected the same way as
  for spur gears, so a pinion that would undercut as a spur gear may be free of undercut as a
  helical gear (virtual number of teeth `z / cos³ β`).

The output also gives the transverse module and pressure angle, and, when the face width is
given, the overlap ratio `ε_β = b·sin β / (π·m_n)` and the total contact ratio `ε_γ = ε_α + ε_β`.
The transverse contact ratio `ε_α` is computed as for a spur gear, in the transverse section. The
hand of the helix (`helix_hand`, gear 1; gear 2 has the opposite hand) is recorded in the output
and file name but does not change the section.

The inspection dimensions of a helical gear are the normal tooth thickness, the span `W`
measured normal to the teeth and the measurement over two balls (see [Inspection dimensions](#inspection-dimensions)).

`Y_F·Y_S` of a helical gear is estimated on its **virtual spur gear** (ISO 6336-3 method B):
`z_n = z / (cos² β_b · cos β)` teeth of the normal module, cut by the hob in the normal plane,
with the tip at the same height above the reference circle as the drawn tooth. The load acts at
the virtual gear's outer point of single tooth contact, one virtual contact ratio
`ε_αn = ε_α / cos² β_b` below its tip, where `ε_α` is the transverse contact ratio over the drawn
flanks. The output notes `z_n`; the load diameter given is the virtual gear's.

The mating-optimised fillet is available for helical pairs (see [Mating-optimised fillet](fillets.md#mating-optimised-fillet-mating_optimized)).

**Shaper-cutter fillet.** A helical gear is cut by a helical shaper cutter (normal module and
pressure angle, `n0` teeth, the same helix angle). In the transverse section the cutter acts as
a spur cutter with transverse values, and its tip round of normal radius `ρ` becomes an
**ellipse**: `ρ` radially and `ρ / cos β_s` across, with `tan β_s = tan β · r_s0 / r_0` at the
radius of the round's centre. The fillet is the envelope of this ellipse through the generating
mesh. All cutter inputs stay normal: the tip radius factor (default: the hob tip `c`), the
protuberance (normal; its transverse offset is `δ_n / cos β_b`) and the cutter profile shift.
`Y_F·Y_S` is again estimated on the virtual spur gear: the transverse fillet is taken to the
normal section approximately (heights above the reference circle kept, tooth thickness ×
`cos β` at each radius), and the result is the hob value scaled by the ratio of the two fillets.
The output notes this.

Helical pair as the default pair (`β = 20°`, all values normal), cut with `n0 = 50`:

| Gear | Rack `Y_F·Y_S` | Shaper `Y_F·Y_S` |
|---|---|---|
| Gear 1 | 3.43 | 3.15 (−8 %) |
| Gear 2 | 3.39 | 3.06 (−10 %) |

**Internal helical pairs.** Give the ring a negative tooth number, as for a spur ring. A helical
pinion and ring mesh in every transverse plane like a spur internal pair with the transverse
values, so the pair is drawn, checked (mesh, tip clearance, interference, contact ratio) and
optimised in the transverse section, and the ring is drawn through its complement as for a spur
ring. With the default rack model the ring's root round is a circular arc of radius `c·m_n`. Its
tip round is one of radius `e·m_n`, as on an external helical gear. A shaper-cut ring is
generated by a helical cutter inside the ring with the elliptical tip described above; the
mating-optimised method works for both gears. `Y_F·Y_S` is given for the pinion (on its virtual
spur gear, the path of contact starting where the ring's drawn involute ends) and, as for spur
rings, not for the ring. The ring is measured between two balls.

Internal pair `z = 28 / −85`, `x = 0.4098 / −0.6678`, `b = 0.065` (`m_n = 1`), pinion `Y_F·Y_S`:

| | Rack fillet | Shaper (`n0 = 50`) | Mating-optimised |
|---|---|---|---|
| Spur | 3.31 | 2.89 | 2.49 |
| Helical, `β = 20°` | 3.27 | 2.87 | 2.39 |

No 3D model is made of a helical gear.

Checked by `fine_gear_profile_generator/tests/test_helical.py`:

- with `β = 0` the elliptical-tip generator reproduces the spur rack fillet within 2 µm, with and
  without undercut;
- KHK *Gear Technical Reference*, table 4.8 (normal system, profile-shifted helical pair
  `m_n = 3`, `β = 30°`, `z = 12/60`): centre distance 125.000 mm, `α_t` 22.79588°, reference,
  root and tip diameters to 0.001 mm;
- every drawn flank point (fillet and involute) touches an independently built helical rack
  during the generating motion and never lies inside it (within 2 µm, including an undercut
  pinion and a sharp hob tip);
- the contact, overlap and total contact ratios against their formulas.

`tests/test_helical_root_strength.py` checks `Y_F·Y_S`: the critical section (`s_Fn`, `ρ_F`)
against the closed ISO 6336-3 formulas for the virtual gear, the load diameter against the
ISO virtual-gear `d_en`, and that a larger helix angle lowers `Y_F` for the same normal tooth.
`tests/test_helical_mating_fillet.py` rolls the drawn transverse outlines of a mating-optimised
helical pair: at `a_w − Δa/2` they first touch on the involutes, at `a_w − 1.5 Δa` the mate
reaches a fillet; it also checks the normal-section reading against the hob-cut virtual flank.
`tests/test_helical_shaper_fillet.py` checks the elliptical cutter tip: a vanishing helix angle
reproduces the spur shaper fillet (with and without undercut), every envelope point lies on the
moving ellipse, the fillet of a 2 000-tooth cutter lies within 2 µm of the helical rack fillet
and its `Y_F·Y_S` within 0.6 % for three gears (up to `β = 40°`), and the normal cutter inputs
are converted to the transverse section consistently.
`tests/test_helical_internal.py` checks internal helical pairs: a vanishing helix angle gives the
spur internal pair for all three fillet methods (outline within 0.5 µm, pinion `Y_F·Y_S` within
0.2 %); the centre distance follows ISO 21771-1; the drawn transverse outlines, rolled together,
first touch on both involutes; the mating-optimised pair clears at `a_w + Δa/2` and reaches a
fillet at `a_w + 1.5 Δa`; the pinion's load point matches the ISO virtual-gear `d_en`; and the
elliptical ring cutter reduces to the spur one and its fillet lies on the moving ellipse.

## Tooth tip, internal gears and warnings

- **Tip round:** the tip round (`e·m`) is exported as a true ARC, tangent to the involute and
  the tip circle. A ring gear's too (ISO 21771-1, Annex A.3.1), whatever cuts its root: its involute
  ends at `d_Fa = 2·√(r_b² + (√((r_a + e·m)² − r_b²) − e·m)²)`, and with `e = 0` at the tip circle.
- **Warnings and notes:** a gear's messages are of two kinds. A warning points to a problem or to an
  input that was changed or not used. A note only informs: a value, a result or a check that passed,
  such as an end mill that fits (`Note (Gear N):` headless, ℹ in the GUI). In the run record
  `gearN_notes` holds both and `gearN_warnings` the warnings alone; the inspection and basic data have
  `notes` and `warnings` in the same way.
- **Narrow or pointed tips** are corrected automatically, and the change is reported as a
  warning (orange text in the GUI, `Warning (Gear N):` lines in headless mode, `gearN_warnings` in
  the run record):
  - If the tip round does not fit on a narrow tip, its radius is reduced until the two rounds
    meet on the tooth centre line.
  - If the flanks cross before the tip circle (a pointed tooth), the tip circle is reduced to
    the point where they meet, and the tip round is removed. The contact ratio then uses the
    reduced tip. With flank line modifications the 3D model finds that point in every section.
  - A ring's tip round `e` that is too large is reduced in the same way. A ring tooth whose flanks
    meet before its tip circle stops with an error asking for a smaller addendum or profile shift.
  - A ring tip circle inside the base circle, where no involute exists, keeps the curve of the rack
    model, and the mesh check reports the pair (see below).
- **Hob edge radius too large:** the rack (hob) tip round `c·m` must fit on the rack tooth tip,
  `c ≤ (π/2·cos α − 2·d·sin α + b) / (2·(1 − sin α))`, independent of `z` and `x` (0.510 for the
  defaults, 0.361 at α = 25°). A larger `c` is reduced to this value with a warning; the two root
  fillets then meet on the space centre line (full round root). If the rack would be pointed even with a sharp tip (for
  example α = 35° with d = 1.25), FGPG stops with an error asking for a smaller dedendum or
  pressure angle.
- **Very small gears:** if the root circle diameter `d_f` is not above zero, or the root fillet
  loops past the tooth centre line (so the outline would overlap the next tooth, as with
  z = 3 to 6 and a negative profile shift), FGPG stops with an error asking for more teeth or a
  larger profile shift. A loop of up to 0.01·m is accepted, because it does not show in the
  drawing (z = 3 at x = 0 crosses by 0.6 µm). `tests/test_robustness.py` sweeps z = 3 to 12 and
  x = −0.8 to 0.6 for the rack and shaper fillets.
- **Internal gears** use a negative tooth number for the ring gear, with the signed
  convention of ISO 21771. The ring tip radius is `m·(|z|/2 − a − x)`.
  - The contact ratio uses the internal-pair path of contact. Example: z1 = 18 with
    z2 = −60 at x = 0 gives 1.9361 nominal and 1.7115 over the drawn flanks (see below).
  - The centre distance is shown as a positive value marked "internal".
  - Profile-shift combinations that cannot mesh raise a clear error.
  - The mesh is checked for interference (involute interference, including a ring tip circle
    inside the ring base circle, and trochoid interference). Any finding sets the mesh status to
    "Interference" and is reported as a warning (GUI status line, `Warning (mesh):` lines in
    headless mode, `mesh_warnings` in the run record). The standard pair z1 = 18 with z2 = −60
    above is flagged: its ring tip reaches just below the pinion base circle, so the nominal
    contact ratio 1.9361 is too high. A ring shift of x2 = −0.3 (larger ring tip circle) or a
    24-tooth pinion clears the interference warning, but see the contact ratio over the drawn
    flanks below.
  - The pair is also checked for **trimming interference**, which stops the pinion from being
    put into or taken out of the ring gear in the radial direction. The condition is eq. 5-9
    and 5-10 of SDP/SI, *Elements of Metric Gear Technology* (KHK's article on internal ring
    gears gives the same condition):
    `θ1 + inv αa1 − inv αw − (z2/z1)·(θ2 + inv αa2 − inv αw) ≥ 0`, with
    `θ1 = asin √((1 − (cos αa1/cos αa2)²) / (1 − (z1/z2)²))`,
    `θ2 = asin √(((cos αa2/cos αa1)² − 1) / ((z2/z1)² − 1))`, `z1` the pinion and `z2` the
    ring tooth number (both positive) and `αa1`, `αa2` the pressure angles at the tip circles.
    When it fails, the pair has to be assembled axially. The running mesh is not affected, so
    the mesh status stays as it is and a caution is shown instead (GUI warning text
    `Assembly:`, headless `Warning (assembly):`, `assembly_warnings` in the run record). The
    caution names the smallest ring tooth number that allows radial assembly with the same
    profile shifts. Example: a 30-tooth pinion needs at least 47 ring teeth (x = 0), so
    z = 30 / −45 is flagged and z = 30 / −47 is not. `tests/test_external_references.py`
    reproduces SDP/SI tables 5-3a and 5-3b (smallest internal gear for a pinion cutter with
    and without profile shift) with this condition.

## Tip-to-root clearance

Every pair is checked for the radial clearance between each tip and the mating root circle at the
operating centre distance. Without profile shift it is `(d − a)·m` (0.25·m for the defaults); profile
shift reduces it by `k·m` with `k = x1 + x2 − y` (see *Tip shortening*). When a tip reaches past the
mating root circle, the mesh status is "Interference" and a `Tip interference` warning suggests tip
shortening, a smaller addendum or profile shift, or a larger dedendum. Example: z = 12 / 24 with
x = 0.8 / 0.8 (k = 0.292) is flagged; with tip shortening on it is not. Internal pairs are checked the
same way (pinion tip against the ring root, ring tip against the pinion root).

## Contact ratio: nominal and over the drawn flanks

Two contact ratios are shown for every pair (GUI analysis panel, headless output, run record):

- **Nominal** (`contact_ratio`): the usual value from the path of contact between the two tip
  circles. It assumes involute contact over the whole path.
- **Over the drawn flanks** (`contact_ratio_drawn_flanks` in the run record; GUI
  *Contact Ratio (drawn flanks)*): each gear only takes part where its involute is actually
  drawn, from the start of the involute (SOI, where the root fillet ends) to the tangent point
  of the tip round. The value is the overlap of the two parts on the line of action divided by
  the base pitch, so it is never higher than the nominal value. The tip rounds alone make it a
  little lower, for example 1.4784 instead of 1.5471 for the default pair.

When the tip end of a drawn involute (the tip form circle `d_Fa`, where the tip round begins) meets
the mating gear outside its drawn involute (below its SOI, or past the base circle; for a ring gear
past the end of its flank), that part of the path is not involute contact and a caution is shown (GUI
warning text `Contact:`, headless `Warning (contact):`, `contact_warnings` in the run record). The
caution does not change the mesh status. It takes the same circles as `d_Nf` and `d_Ff` in the
[basic data](#basic-gear-data-iso-21771-1): the tip round itself falls back from the involute and has no part in
the path of contact. A ring whose tip circle reaches past the pinion's base circle still gets the
mesh warning "Involute interference".

A contact ratio below 1 also gives a caution: the nominal one (for example z = 5 / 30 with x1 = 1.0,
0.929), or, if only that one is below 1, the one over the drawn flanks (for example an undercut
pinion z = 8 / 30, x = 0, 0.860).

| Pair (m = 1, defaults) | Nominal | Drawn flanks | Caution |
|---|---|---|---|
| z = 18 (x = 0.2) / 36 (x = 0), default | 1.5471 | 1.4784 | no |
| z = 18 / −60, x = 0 | 1.9361 | 1.7115 | ring tip 0.004 mm below the pinion's SOI (and the mesh warning: involute interference) |
| z = 18 / −60, x2 = −0.3 | 1.8057 | 1.6873 | no |
| z = 24 / −60, x = 0 | 1.9722 | 1.8307 | no |
| z = 12 / 24, x = 0 | 1.5111 | 1.1799 | gear 2 tip past the pinion base circle (undercut pinion) |
| KHK table 4.3, m = 3, z = 12 / 24, x = 0.6 / 0.36 | 1.3478 | 1.3008 | no |

## Inspection dimensions

Every run also gives the dimensions used to check tooth thickness on a drawing, for the
tooth thickness FGPG draws (profile shift `x` and backlash factor `b`):

- **Span measurement `W` over `k` teeth** (base tangent length), external gears only.
  `k` is chosen with KHK's rule `k = z·K(x/z) + 0.5` (halves rounded down, as in the usual
  tables). If the anvils would then touch the root fillet or the tip round, another `k` is
  chosen; if none fits, a note says to use the pin measurement. `b` reduces `W` by `b·m`.
  Span measurement does not apply to an internal gear; the result says so.
- **Measurement over pins `M`** (external gear) or **between pins** (internal gear). For a
  spur gear, balls of the same diameter give the same `M`. Odd tooth numbers use the usual
  `cos(90°/z)` factor. By default the ideal pin is used: it touches the flanks on the circle
  `d + 2·x·m`. Enter a real pin size to get `M` for that pin. FGPG checks that the pin
  touches the involute flank, does not sit on the root, and stands out past the tip circle so
  it can be measured; otherwise a note explains what to change.

Where to find them: the **Inspection Dimensions** panel in the GUI (pin diameters for gear 1
and gear 2, blank = ideal pin), `span W` and `M` lines in headless mode
(`--pin-diameter`, `--pin-diameter-2` set the pins), and `gear1_inspection` /
`gear2_inspection` in the run record. Internal gears use FGPG's signed convention, so a ring
shift of `+x` in KHK is `-x` here.

**Helical gears.** All inputs are normal-plane values, and:

- the tooth thickness is the normal circular thickness on the reference circle;
- `W = m_n·cos α_n·(π·(k − 0.5) + z·inv α_t) + 2·x_n·m_n·sin α_n − b·m_n`, measured normal to
  the teeth (the transverse span of the drawn section times `cos β_b`). The anvils touch where
  the transverse roll length is `W / (2·cos β_b)`, and `k` is chosen so that this is near the
  circle `d + 2·x_n·m_n`. With a face width given, a note warns when it is shorter than
  `W·sin β_b`, the length the anvils need along the teeth;
- `M` is measured over two **balls** (a pin does not fit a helical space):
  `inv φ = inv α_t + d_p / (z·m_n·cos α_n) − e_t/d`, `M = d_b / cos φ + d_p` (times
  `cos(90°/z)` for odd `z`), with the transverse base diameter `d_b`. The ball touches the flank
  at the transverse roll `tan φ − d_p·cos β_b / d_b`; the ideal ball touches on `d + 2·x_n·m_n`
  (KHK sizes it from the virtual tooth number instead, which gives a slightly different ball);
- an internal helical gear is measured **between two balls**:
  `inv φ = inv α_t + e_t/d − d_p / (|z|·m_n·cos α_n)`, `M = d_b / cos φ − d_p` (times
  `cos(90°/|z|)` for odd `z`), contact at the transverse roll `tan φ + d_p·cos β_b / d_b`. As for
  a spur ring, no span `W` is given.

`tests/test_helical_inspection.py` checks the ball measurement in 3D: the flank is built as an
involute helicoid and the distance from the ball centre to it equals the ball radius (1e-9 mm),
at the reported contact point, for external gears and for rings (between balls). It also checks `W` against the spur formula on the transverse
section and the choice of `k`.

`tests/test_inspection.py` checks the formulas against KHK's worked examples (span over 4 teeth
of z = 24, x = +0.4; ideal pin and over-pin measurement of z = 20; ideal pin and between-pin
measurement of an internal z = 40). No published example with an odd tooth number, a shifted
pin case or backlash thinning was found, so those cases are checked by placing the pins on the
outline FGPG draws and comparing with the formula.

### Tooth thickness limits

Give the upper and lower limit deviations `E_sns` and `E_sni` of the normal tooth thickness on
the reference cylinder (ISO 21771-1, 9.4), in mm, to get the inspection dimensions at both
limits (GUI: *Thickness Dev., E_sns* / *E_sni* under each gear; `config.json`:
`thickness_upper_esns`, `thickness_lower_esni` and `..._esns2`, `..._esni2` for gear 2;
headless: `--thickness-upper`, `--thickness-lower`, `--thickness-upper-2`,
`--thickness-lower-2`). Give both limits of a gear or neither; blank (the default) gives no
range, so nothing else changes.

- The deviations are measured from the nominal thickness `s_n = m_n (π/2 + 2 x tan α_n)`
  (no backlash): `s_ns = s_n + E_sns`, `s_ni = s_n + E_sni`. They are usually negative.
- `W` at a limit is `W(b = 0) + E·cos α_n`, over the same `k`; `M` uses the same pin or ball.
  A deviation acts like the backlash factor `b = −E·cos α_n / m_n`.
- The generating profile shifts `x_Es = x + E_sns / (2 m_n tan α_n)` and `x_Ei` (9.5) are in the
  run record.
- The tooth is still drawn with the backlash factor `b`, which is the deviation
  `E_sn = −b·m_n / cos α_n`. When that lies outside the limits, a note gives the range of `b`
  that draws the tooth inside them.

The results are the `span W limits` and `M limits` lines (upper limit first) and
`thickness_limits` in `gear1_inspection` / `gear2_inspection` of the run record. For a ring,
a thicker tooth makes `M` between pins smaller.

## Checks against published examples

`fine_gear_profile_generator/tests/test_external_references.py` compares FGPG with worked examples from KHK's Gear
Technical Reference (tables 4.3, 4.6 and 4.7) and AGMA 918-A93 (tables 2B and 8B): operating
pressure angle, centre distance, working pitch, tip and root diameters, contact ratio and tooth
thickness. KHK and AGMA give the profile shift of an internal gear with the opposite sign to
FGPG. An AGMA tooth thinning Δsn corresponds to a backlash factor b = Δsn·cos α.

KHK shortens the tips of a profile-shifted pair to keep the clearance at 0.25·m. FGPG matches its
tip diameters (44.840 and 79.400 mm in table 4.3) when tip shortening is switched on, and gives the
nominal tips (45.600 and 80.160 mm) when it is off, which is the default.
