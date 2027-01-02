# FGPG: Input details

Part of the FGPG documentation; start with the [README](../README.md).

## Given centre distance

`center_distance_aw` (mm; GUI: *Centre Distance, a_w* under the mating gear; headless:
`--center-distance`) sets the centre distance instead of the profile shift of gear 2
(ISO 21771-1, 5.4). The sum of the shifts follows from
`cos αw = a_d·cos α / a_w` and `x1 + x2 = (z1 + z2)(inv αw − inv α) / (2 tan α)`, with
`a_d = m (z1 + z2) / 2`; gear 2 gets `x2 = (x1 + x2) − x1`, and the `x2` field is not used.
For a ring gear the signed convention applies (`z2 < 0`, `a_w` entered as a positive value).
For helical gears the transverse values are used (`m_t`, `α_t`, `αwt`) and the shifts stay
normal values: `x1 + x2 = (z1 + z2)(inv αwt − inv αt) / (2 tan αn)`.

Leave the field blank (`null` in `config.json`, the default) to use `x2` as given. The derived
`x2` is shown next to the centre distance in the GUI, in the headless output and as
`x2_from_center_distance` in the run record. Example: the default pair z = 18 / 36, x1 = 0.2
at a_w = 27.5 mm gives x2 = 0.3329. A centre distance at or below `a_d·cos α` is refused.

## Basic rack of gear 2

Each gear can be cut with its own basic rack (ISO 21771-1, 9.2). `addendum_factor_a2`,
`dedendum_factor_d2`, `hob_edge_radius_c2` and `tooth_edge_radius_e2` (GUI: *Addendum Factor, a2*
and the three fields below it under the mating gear; headless: `--addendum-2`, `--dedendum-2`,
`--hob-edge-2`, `--tooth-edge-2`) are the factors of gear 2. A blank field (`null` in
`config.json`, the default) uses the gear 1 value, so results do not change until a value is
given. The module, pressure angle and backlash stay shared, since the two gears must mesh.
The same ranges apply as for gear 1. For a helical pair they are normal values, like the
others.

Every result follows the gear's own rack: tip and root circles, tip clearances
(gear 1 tip over gear 2 root `(d2 − a1) m` and the other way `(d1 − a2) m` for a pair
without profile shift), contact ratio, interference and assembly checks, the fillets and
`Y_F·Y_S`, and the inspection dimensions. Example: a shorter gear 2 tooth `a2 = 0.8` with a
deeper root `d2 = 1.4` on the default pair leaves gear 1 drawn the same.

## Tip shortening

`tip_shortening` (default `false`; GUI: *Tip Shortening* box under the mating gear; headless:
`--tip-shortening` / `--no-tip-shortening`) shortens both tips of a profile-shifted external pair.

Profile shift moves the gears apart by `y·m` but lengthens each tip by `x·m`. When
`x1 + x2 > y`, a tip comes closer to the mating root than the nominal clearance `(d − a)·m`
(0.25·m for the default factors). With the option on, both tips are reduced by `k·m`, with
`k = x1 + x2 − y`, which restores that clearance (KHK Gear Technical Reference, table 4.3;
ISO 21771). The contact ratio then uses the shortened tips. `k` is 0 when `x1 + x2 = 0` and is
never negative, so a pair without profile shift is unchanged. Internal pairs are not shortened.
ISO 21771-1 (5.3.9) counts the tip alteration with the opposite sign: a shortened tip has a
negative `k` there.

The value of `k` is shown in the GUI analysis panel, in the headless output and as
`tip_shortening_k` in the run record. Example: z = 12 / 24 with x = 0.6 / 0.36 (KHK table 4.3)
gives k = 0.1267, tip diameters 44.840 / 79.400 mm at m = 3, and a contact ratio of 1.2021
instead of 1.3478. The default pair z = 18 / 36 with x = 0.2 / 0 gives k = 0.0052.

Without the option, the same tips can be had by entering an addendum factor of `a = 1 − k`.

## Backlash `b`

`backlash_factor_b` thins every tooth of both gears by `b·m`, measured along the line of action
(normal to the flanks), half on each flank. On the reference circle that is `b·m / cos α`.

The thinning is made the way a gear is cut (ISO 21771-1, 9.5, 9.6, 10.1): the standard basic
rack (or shaper cutter) moves in by `b·m / (2 sin α)`, the generating profile shift is
`x_E = x − b / (2 sin α)`, and the root circle follows `x_E`. The tip circle stays where `x`
puts it. So the involute flanks are the thinned ones, and the root circle, the rack fillet, the
start of involute and `Y_F·Y_S` are those of the deeper cut. Example: α = 20°, b = 0.05 moves the
root circle in by 0.073 m (root diameter 0.146 m smaller); for a ring gear the root circle moves
out by the same amount. Earlier versions thickened the rack instead and kept the
root circle at `x`.

FGPG reports the centre distance of the tight mesh (no backlash). At that centre distance the
pair therefore has a normal backlash of `2·b·m`, or `2·b·m / cos αw` measured along the operating
pitch circle. Example: m = 1 mm, b = 0.05 gives teeth 0.05 mm thinner (normal) and a pair
backlash of 0.10 mm (normal). For a ring gear the same thinning applies to the ring teeth, so its
tooth spaces become wider. An AGMA tooth thinning `Δsn` (on the reference circle) corresponds to
`b = Δsn·cos α`. The backlash values `j_bn`, `j_bt`, `j_wt` and `j_r` are in the basic data
(see [Basic gear data](gear-data.md#basic-gear-data-iso-21771-1)).

## Protuberance hob

A protuberance hob (ISO 21771-1, 9.2.1) has a small extra flank near its tip, at a smaller
angle `α_pr` than the pressure angle. It cuts a shallow undercut at the foot of the involute, so
that a finishing tool (grinding or shaving), which removes the allowance `q` from the flanks,
does not leave a step at the root (8.2.1). Inputs, in the normal plane:

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `hob_protuberance_pr` (*Hob Protuberance, pr*, `--protuberance`) | Protuberance `pr` in mm, measured normal to the flank (0 = plain hob, the default). |
| `hob_protuberance_angle` (*Protuberance Angle*, `--protuberance-angle`) | Angle `α_pr` of the protuberance flank in degrees, above 0 and below the pressure angle (default 10). |
| `hob_allowance_q` (*Grinding Allowance, q*, `--allowance`) | Allowance `q` in mm left on each flank for finishing, at most `pr` (default 0). |

The `...2` keys (`--protuberance-2`, `--protuberance-angle-2`, `--allowance-2`) give gear 2 its
own values; blank uses the gear 1 values.

FGPG draws the **finished** flank: the involute is the one after finishing, and the root is the
one the hob leaves. The hob roughs with the allowance `q` left on each flank, that is at a profile
shift larger by `q / (m_n sin α_n)` (ISO 21771-1, 9.2.1, 9.3 and 9.5), so its tip line and the root
circle stand `q / sin α_n` higher (radially) than a hob at the finishing position; a note gives the
change of the root diameter. Measured from the finished flank, the protuberance flank stands
`pr − q` inside it, and the undercut left on the finished gear is `q_Fs ≈ pr − q` (8.2.1). So
`pr = 0.08, q = 0.03` gives the same undercut as `pr = 0.05, q = 0`, with the root
`2 · 0.03 / sin 20° = 0.175` mm larger in diameter. The hob's tip round moves `pr − q` towards
the finished flank, and the protuberance flank meets it tangentially. The root fillet is the cut of the round, the protuberance flank and
the corner where that flank meets the main hob flank. It joins the involute at the root form
diameter `d_Ff`. A note gives `q_Fs` and `d_Ff`. The protuberance must leave the corner below the
tooth tip, and a protuberance so small that the corner lies inside the round is refused.

Example: the default pair with `pr = 0.1` mm gives `q_Fs = 0.098` mm and `d_Ff = 17.648` mm for
gear 1, and `Y_F·Y_S` rises from 3.59 to 4.06 (the undercut thins the tooth root). With
`q = 0.04` mm: `q_Fs = 0.060` mm, a root diameter of 15.988 mm instead of 15.754 mm and
`Y_F·Y_S = 3.77`.

The protuberance applies to the rack fillet (`rack_trochoid`) of an external gear, spur or
helical. It is not used for an internal gear or with the shaper or mating-optimised fillet; a
note says so. The shaper cutter has its own protuberance (`protuberance_factor` below).

## Tip chamfer

A tip chamfer (ISO 21771-1, 8.2.2) removes the tip corner of the tooth so that the flank stops at
the tip form diameter `d_Fa = d_a − 2·h_K` (Formula 238). It is cut with the flank by a
semi-topping tool, whose secondary flank has the chamfering pressure angle `α_KP0`, so on the
gear the chamfer is a second involute of the chamfering base diameter
`d_bK = d·cos α_KP0t`, with `tan α_KP0t = tan α_KP0 / cos β` (Formulas 239, 240).

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `tip_chamfer_hk` (*Tip Chamfer, h_K*, `--tip-chamfer`) | Chamfer height `h_K` in mm, radial (0 = none, the default). |
| `tip_chamfer_angle` (*Chamfer Angle, alpha_KP0*, `--tip-chamfer-angle`) | Normal chamfering pressure angle `α_KP0` in degrees, above the pressure angle and below 90 (default 30). |

`tip_chamfer_hk2` and `tip_chamfer_angle2` (`--tip-chamfer-2`, `--tip-chamfer-angle-2`) give
gear 2 its own values; blank uses the gear 1 values, except that an internal gear 2 has a chamfer only
with its own height (a note says so).

The involute flank runs up to `d_Fa`, the chamfer from there to the tip circle, and the tip round
`e`, if any, now joins the chamfer to the tip circle. A note gives `h_K`, `d_Fa`, the tip thickness
`s_aK` with a sharp chamfer corner (transverse), `d_bK` and the form height `h_FfP0` of the tool's
secondary flank above its datum line (Formula 241). The drawn contact ratio, the active flank in
the basic data and the load point of `Y_F·Y_S` use the flank up to `d_Fa`; the nominal contact
ratio still runs from tip to tip. A chamfer that makes the tooth pointed, reaches the start of the
involute, or is lower than the tip round is refused.

Example: the default pair with `h_K = 0.1` mm and `α_KP0 = 30°` gives `d_Fa = 20.2` mm and
`s_aK = 0.502` mm for gear 1, and the drawn contact ratio falls from 1.478 to 1.411.

The chamfer applies to external and internal gears, spur or helical, with every fillet method, and
together with the modifications below ([Flank modifications on every tooth form](modifications.md)). For
an internal gear the tip lies inside: `d_Fa = |d_a| + 2·h_K`.

## Tip and root relief

Tip and root relief (ISO 21771-1, 8.3.2) take material off the involute flank, more and more
towards the tip from the start diameter `d_Cαa`, and towards the root from `d_Cαf`. Here the relief
grows linearly along the line of action and reaches its amount where the involute flank ends:
`C_αa` at the tip form diameter `d_Fa` (where the tip round, or the tip circle, starts) and
`C_αf` at the root form diameter `d_Ff` (where the root fillet starts). The amounts are normal to
the involute in the transverse plane, the plane in which a profile tester measures them.

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `tip_relief_caa` (*Tip Relief, C_alpha_a*, `--tip-relief`) | Tip relief `C_αa` in mm (0 = none, the default). |
| `tip_relief_dca` (*Tip Relief Start, d_Cαa*, `--tip-relief-diameter`) | Diameter `d_Cαa` in mm where the tip relief starts, between `d_Ff` and `d_Fa`. |
| `root_relief_caf` (*Root Relief, C_alpha_f*, `--root-relief`) | Root relief `C_αf` in mm (0 = none, the default). |
| `root_relief_dcf` (*Root Relief Start, d_Cαf*, `--root-relief-diameter`) | Diameter `d_Cαf` in mm where the root relief starts, between `d_Ff` and `d_Cαa`. |

Gear 2 has its own four values (`tip_relief_caa2`, …, flags ending in `-2`), since the
diameters belong to one gear; they are not copied from gear 1.

With a torque `T1` and a face width, the run suggests an amount and two start diameters (long and
short relief) from the tooth deflection; see
[Relief suggestion](gear-data.md#relief-suggestion).

The tip round `e` is drawn tangent to the relieved flank and the tip circle. The root fillet is the
one that the tool which relieves the root generates: it meets the relieved flank
[tangentially](modifications.md#the-generated-fillet-against-a-modified-flank), a little above the `d_Ff` of the
plain tooth, and the root is about `C_αf` thinner on each side; `Y_F·Y_S` is estimated on this drawn root.
A note gives the amounts, the start diameters and the relief lengths `L_Cαa`, `L_Cαf` on the line of
action. The drawn contact ratio still counts the relieved parts as flank, since the relief is meant
to come into contact under load. The span and pin measurements must touch the unrelieved part
(between `d_Cαf` and `d_Cαa`), and a note says so when no anvil position or pin does. A start diameter off the flank, overlapping reliefs
and a relief that makes the tooth pointed are refused.

Example: the default pair with `C_αa = 0.01` mm from `d_Cαa = 19.8` mm and `C_αf = 0.005` mm from
`d_Cαf = 18.0` mm on gear 1 gives `L_Cαa = 0.475` mm and `L_Cαf = 2.642` mm; the drawn contact ratio
stays 1.478 and `Y_F·Y_S` of gear 1 goes from 3.589 to 3.610.

The relief applies to external and internal gears, spur or helical, with every fillet method and with
a tip chamfer ([Flank modifications on every tooth form](modifications.md)). In an internal gear the tip is at
the smaller diameter: `d_Cαa` lies above `d_Fa` and `d_Cαf` below `d_Ff`. The mating-optimised fillet is made
tangent to the relieved flank and clears the mate's tooth as relieved. Profile slope and crowning are in
the next section.

## Profile slope and profile crowning

A profile slope modification `C_Hα` (ISO 21771-1, 8.3.3) and a profile crowning `C_α` (8.3.4) change
the whole drawn involute flank, from the root form diameter `d_Ff` to the tip form diameter `d_Fa`.
Like the relief, the amounts are normal to the involute in the transverse plane and are taken as a
function of the length of roll; they add to a tip or root relief.

| Key (GUI field, headless flag) | Meaning |
|---|---|
| `profile_slope_cha` (*Profile Slope, C_H_alpha*, `--profile-slope`) | `C_Hα` in mm (0 = none, the default). Positive takes material off towards the tip (0 at `d_Ff`, `C_Hα` at `d_Fa`), negative towards the root (`|C_Hα|` at `d_Ff`, 0 at `d_Fa`), linear along the line of action. |
| `profile_crowning_ca` (*Profile Crowning, C_alpha*, `--profile-crowning`) | `C_α` in mm (0 = none, the default): a parabola in the length of roll from its centre. |
| `profile_crowning_dca` (*Crowning Centre, d*, `--profile-crowning-diameter`) | Diameter of the crowning centre in mm; 0 (the default) is the middle of the flank's length of roll. `C_α` is reached at the farther end of the flank. |

Gear 2 has its own three values (`profile_slope_cha2`, `profile_crowning_ca2`,
`profile_crowning_dca2`, flags ending in `-2`). Both modifications only take material off, so the
tooth gets thinner where they act; the root fillet meets the modified flank tangentially, as for a
root relief, and `Y_F·Y_S` is estimated on this drawn root. The tip
round is drawn tangent to the modified flank. A note gives the amounts and, for the crowning, its
centre diameter.

The span and pin measurements are taken on the modified flank, since no part of it is left
unmodified: for a spur gear the anvils and pins are placed on it exactly; for a helical gear the
modification at the contact point is taken off to first order (the error grows with the square of
the modification's slope; about 1 µm for `C_Hα = 0.03` mm). A note gives how much smaller `W` and
`M` are than for the unmodified involute (of an internal gear: how much larger the `M` between pins is), and the values at the thickness limits move by the same
amounts. The contact ratio over the drawn flanks still counts the whole flank.

Example: the default pair with `C_α = 0.01` mm and `C_Hα = −0.005` mm on gear 1 gives
`W` = 7.7142 mm (7.7192 unmodified), `M` = 21.1139 mm (21.1238) and `Y_F·Y_S` 3.662 (3.589).

Like the relief they apply to every gear, fillet method and tip
([Flank modifications on every tooth form](modifications.md)).

`shaper_cutter_defaults` is used when `root_fillet_method` is `shaper_trochoid`:

```json
"shaper_cutter_defaults": {
  "n0": 50,
  "tip_radius_factor": null,
  "protuberance_factor": 0.0,
  "profile_shift_x0": 0.0,
  "protuberance_angle": null
}
```

| Key | Meaning |
|---|---|
| `n0` | Number of cutter teeth (>= 5; for a ring gear fewer than the ring's teeth). |
| `tip_radius_factor` | Cutter tip radius `rho0 / m`. `null` uses the hob edge radius factor `c`, so both methods use the same tool tip radius. 0 = a sharp corner. |
| `protuberance_factor` | Protuberance `delta0 / m` (0 = plain cutter); at most the cutter tip radius, so none with a sharp tip. |
| `profile_shift_x0` | Profile shift of the cutter. |
| `protuberance_angle` (*Protuberance Angle, alpha_pr0*, `--cutter-protuberance-angle`) | Normal pressure angle `α_pr0` of the protuberance flank in degrees, above 0 and below the pressure angle: the protuberance is a secondary involute (ISO 21771-1, 11.1.3). `null` or blank (the default): the tip round runs into the main flank offset by `delta0`. See [Shaper-cutter fillet](fillets.md#shaper-cutter-fillet-how-it-works). |

The cutter has the module and pressure angle of the gear. Its outside diameter is derived
so that it cuts the gear's root circle `m·(z/2 + x − d)`; for a ring gear the cutter meshes
inside the ring and cuts the ring root circle `m·(|z|/2 − x + d)` (see
[Internal gears](fillets.md#internal-gears)). The pre-2.2.3 inch-based keys (`Pnd0`, `da0`,
`sn0`, …) are no longer used.

The [basic data](gear-data.md#basic-gear-data-iso-21771-1) gives this outside diameter, `d_a0`,
for each gear cut by the cutter: compare it with the cutter you have. The root circle follows the
backlash (see [Backlash `b`](#backlash-b)), so `d_a0` can differ from the cutter's nominal
diameter `m·(n0 + 2·x0 + 2·d)`. To draw the root that your cutter cuts, change the gear's dedendum
factor `d` until `d_a0` is your cutter's outside diameter. Example: m = 4 mm, α = 25°, ring
z = −51, x = 0.2, b = 0.022658 and a 20-tooth cutter with `d` = 1.25 give `d_a0` = 90.0388 mm;
`d` = 1.2451543 gives 90.0000 mm.

## For developers: adding an input

An input is defined once, as a field of the dataclass that holds its value: `GearPairParameters` in
`core/models.py` for a gear pair, `RackParameters` in `core/rack.py`, `SkivingCutterParameters` in `core/models.py`
and `BevelGearPair` or `SpiralBevelPair` in `core/bevel_blank.py`.

```python
tip_relief: float = option(
    0.0, key='tip_relief_caa', section='gear1_more', label="Tip Relief, C_alpha_a", unit="[mm] (0 = none)",
    flag='--tip-relief', group='profile', limit='>= 0', name="Tip relief C_alpha_a of gear 1",
    help="tip relief C_alpha_a [mm] of gear 1. ISO 21771-1, 8.3.2.")
```

All of this comes from the definition, whose attributes are described in `core/options.py`:

- the default, where `config.json` says nothing;
- the reading and writing of settings files and run records;
- the command-line option and its text in `--help`;
- the limit and its error message, and the refusal of an option that would have no effect (`needs`);
- what a rack leaves out (`rack`) and what a bevel pair uses too (`bevel`);
- the field in the window.

What is left to write is the calculation that uses the value, a check that takes several inputs together (in
`__post_init__`) and a line in these documents. `tests/test_options.py` takes every input through a settings file and
the command line, `tests/test_gui.py` through the window; they fail for one that is not defined this way or not
documented.
