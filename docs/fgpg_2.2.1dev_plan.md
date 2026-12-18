# Shaper-cutter root fillet: design note (FGPG 2.2.3)

> **Status:** this file started as the development plan for FGPG 2.2.0. It has been rewritten so
> that it describes the code as it is in FGPG 2.2.3. The original plan worked in inch units
> (`Pnd0`, `da0`, `sn0`, …), used an elliptical cutter tip solved with a four-unknown Newton
> iteration, and stated that the method had been validated against AGMA 918-A93 example 3.1.5.
> None of that is implemented, and no such comparison was ever run, so those parts were removed.
> The original text is still in the git history.

---

## 1. Purpose

FGPG can generate the root fillet of a spur gear in three ways, chosen with
`root_fillet_method` in `config.json` (and `root_fillet_method_2` for gear 2):

| Method | Model |
|---|---|
| `rack_trochoid` (default) | The fillet is cut by a rack or hob whose tip round has radius `c·m`. |
| `shaper_trochoid` | The fillet is cut by a pinion-type shaper cutter with `n0` teeth (gear–gear generation, after Lian 2006). |
| `mating_optimized` | The largest circular-arc fillet that clears the mating tooth (`core/mating_fillet.py`, see section 1a and the README). |

This note describes the shaper-cutter method.

A shaper cutter is a gear that meshes with the work gear without backlash. Its tip round traces
a trochoid in the work-gear frame, and the root fillet is the envelope of that tip round. As
`n0 → ∞` the cutter becomes a rack, so the shaper fillet must converge to the rack fillet.

## 1a. Design intent: root strength against the mating gear

The shaper-cutter fillet, and the elliptical cutter tip that was explored for it, were never an
end in themselves. The aim is a stronger tooth root:

- **Reference is the mating gear, not a rack.** A rack or hob leaves the fillet that its tip
  round happens to cut. What the root actually has to clear is the path that the mating
  gear's tooth tip sweeps while the pair runs at its operating centre distance. Generating the
  fillet gear against gear (as a shaper cutter does, after Lian 2006) is the first step towards
  using that path as the boundary.
- **No interference, maximum strength.** The fillet should stay clear of the mating tip path
  by a clearance margin, leave the active involute intact, and otherwise be as full as
  possible, so that the root section is as thick and its fillet radius as large as the mesh
  allows.

What exists today: `shaper_trochoid` generates the fillet with a circular cutter tip and an
optional protuberance (sections 2 to 5), for external gears and, with the cutter meshing inside
the ring, for internal gears (`core/internal_shaper_fillet.py`, README "Internal gears"), and for helical gears, external and internal, with the tip round drawn as an ellipse in the transverse section
(README "Helical gears"). The fillet is still defined by a cutting tool, not
optimised against the mating gear.

Elliptical cutter tip (PR #1, closed 2026-12-15): this changed the cutter tip from a circle to
an ellipse to shape a fuller fillet. It was closed because it was written for the earlier
inch-based shaper code that `core/shaper_fillet.py` has since replaced, its four-unknown Newton
solver (the sketch in `docs/AGENTS.md`) did not give usable fillets, and its tests had been
loosened until they no longer checked convergence to the rack fillet. The closing comment on
PR #1 has the details.

The `mating_optimized` method ([issue #21](https://github.com/star-8020/FGPG2.2.3/issues/21))
implements this intent for external pairs: the largest circular-arc fillet that clears the
mating tooth over the whole mesh with the pair moved closer by a centre distance allowance.
The README section "Mating-optimised fillet" describes it.

## 2. Inputs

All lengths are in millimetres, in the transverse plane. Cutter lengths are given as factors of
the gear module `m` (`shaper_cutter_defaults` in `config.json`, `ShaperCutterParameters` in
`core/models.py`).

| Key | Symbol | Meaning |
|---|---|---|
| `n0` | `n0` | Number of cutter teeth (integer, at least 5). |
| `tip_radius_factor` | `rho0 / m` | Cutter tip-round radius. `null` uses the hob edge radius factor `c` of the gear. |
| `protuberance_factor` | `delta0 / m` | Protuberance (0 for a plain cutter). Must not exceed the tip radius. |
| `profile_shift_x0` | `x0` | Profile shift of the cutter. |

The cutter has the module and pressure angle of the gear. Its outside radius is not an input: it
is chosen so that the cutter reaches the gear root circle `m·(z/2 + x − d)` exactly.

## 3. Algorithm (`core/shaper_fillet.py`, `generate_shaper_fillet`)

1. **Generating mesh.** The gear tooth space (including profile shift and backlash) equals the
   cutter tooth on the operating pitch circles. This gives the operating pressure angle in closed
   form, `inv αw = (n0·ψb0 − z·ηb) / (z + n0)`, and the centre distance
   `C = (rb + rb0) / cos αw`. `ψb0` is the cutter half tooth angle on its base circle and `ηb` the
   polar angle of the gear flank on its base circle.
2. **Cutter tip.** The cutter outside radius is `ra0 = C − rf`. The tip-round centre lies at
   radius `ra0 − rho0`, on the cutter flank involute offset inwards by `rho0 − delta0`. An
   involute offset along its normal is the same involute rotated by `offset / rb0`, so the centre
   position follows in closed form. No Newton iteration is needed.
3. **Fillet.** The gear and cutter roll together at the ratio of their tooth numbers. The tip-round centre traces a
   trochoid in the gear frame, and the fillet is the envelope of the tip round (the parallel curve
   of the trochoid at distance `rho0`). The end of the fillet is found with a bracketed root
   search (`scipy.optimize.brentq`).
4. **Start of involute (SOI).** Where the contact point reaches the tangency point between the
   tip round and the cutter flank, the fillet joins the involute tangentially. That radius is the
   SOI.
5. **Undercut and protuberance.** If the fillet cuts into the involute, the profile follows the
   fillet up to its intersection with the involute and the gear is reported as
   "Undercut (profile corrected)", as with the rack method. A protuberance moves the tip round
   towards the flank, which deliberately relieves the involute near the root.

Infeasible cutters raise a clear error, for example a tip-round centre inside the cutter base
circle or a tip round that does not fit on the cutter tooth.

## 4. Where the code is

```
fine_gear_profile_generator/
  core/models.py              ShaperCutterParameters, GearPairParameters.root_fillet_method
  core/shaper_fillet.py       generate_shaper_fillet (the algorithm above)
  core/internal_shaper_fillet.py  generate_internal_shaper_fillet (ring gear, cutter inside)
  core/geometry_generator.py  calls the rack or shaper fillet and assembles the tooth
  tests/test_shaper_fillet.py tests of the shaper fillet
  tests/test_internal_shaper_fillet.py  tests of the internal-gear shaper fillet
```

Selecting the method in code:

```python
if method == 'shaper_trochoid':
    fillet = shaper_fillet.generate_shaper_fillet(...)
elif method == 'mating_optimized':
    ...  # core/mating_fillet.py
else:  # 'rack_trochoid'
    root = rack_trochoid_root_curve(...)
```

## 5. What has been checked

`fine_gear_profile_generator/tests/test_shaper_fillet.py` checks the method against the rack
fillet and against itself:

- As `n0` grows, the fillet converges to the rack fillet, with a deviation that falls as `1/n0`
  (the README lists the measured values for z = 18, x = 0.2, m = 1 mm).
- The fillet starts exactly on the root circle and ends on the involute (to 1e-9 mm).
- The SOI rises as the cutter gets smaller.
- For an undercut gear (z = 10) the SOI converges to the rack method's undercut intersection.
- A protuberance relieves the involute and raises the SOI.
- The whole tooth outline is continuous for both methods.

`TestShaperFilletAgainstTheory` compares it with independent results: the closed-form generating
centre distance, the start of involute from the line of action (Van Gerpen & Reece 1989, eq. 2;
ISO 21771-1:2024, clause 11), the interference-point undercut criterion and a brute-force swept
cutter. The README ("Comparison with independent theory and a published example") also lists the
comparison with Lian (2006), table 1: same cutter diameters, SOI shift within 7–9 %.
`tests/test_external_references.py` compares the basic gear geometry (operating pressure angle,
centre distance, tip and root diameters, contact ratio, tooth thickness) with KHK and
AGMA 918-A93 worked examples; it does not cover the fillet shape.

`tests/test_internal_shaper_fillet.py` checks the internal case: the start of the ring involute
against its closed form, a brute-force envelope and conjugacy check, convergence to the
rack-model root arc as `n0 → N`, and the cutter interference checks against KHK's trochoid
condition and SDP/SI table 5-3a. The README ("Validation of the internal case") lists them.

## 6. Not implemented

- The finite length of a real protuberance flank.
- Elliptical tips for spur cutters (a helical cutter's tip round is drawn as the ellipse it
  is in the transverse section since stage 6c-3; a spur cutter's tip is a circular arc).
- A published spur-gear shaper example with fillet coordinates to compare against (the Lian 2006
  example is helical, so only its trend is compared).

## 7. References

See [REFERENCES.md](REFERENCES.md) for where to obtain the documents.

Lian, G. (2006). *Determining the Shaper Cut Helical Gear Fillet Profile.* Gear Technology,
September/October 2006.
