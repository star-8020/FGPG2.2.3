# ISO 6336 load capacity: items to check against the standard

Part of the FGPG documentation; start with the [README](../README.md).

The ISO 6336 load capacity report (issue #44, `core/load_capacity.py`, see
[ISO 6336 load capacity](gear-data.md#iso-6336-load-capacity-reference-values)) was written
without the ISO 6336 texts at hand. Its formulas are the generally known forms of ISO 6336-1, -2
and -3, and the material limits of ISO 6336-5 are inputs with no defaults. Every value it gives is
a **reference value** until the items below are checked against the standard.

How to use this list once the texts are available: check each item against the part named,
note the clause and edition in the last column (clause numbers only; no text or tables from the
standard go into this repository), and fix the code and its tests where they differ. The same
list is `CHECK_AGAINST_STANDARD` in `core/load_capacity.py`; `tests/test_load_capacity.py` keeps
the two in step, so add or remove an item in both places.

| Part | Item | What to check | Status |
|---|---|---|---|
| ISO 6336-1 | `K_A` | application factor: guidance values by driving and driven machine (input here) | open |
| ISO 6336-1 | `K_v` | dynamic factor: method B resonance ratio N, ranges and the C_v/B factors (input here, 1 when not given) | open |
| ISO 6336-1 | `c_prime` | single stiffness c' (method B): q' coefficients C1 to C9, C_M = 0.8, C_R, C_B and cos(beta) (PR #71) | open |
| ISO 6336-1 | `c_gamma` | mesh stiffness c_gamma_alpha = c' (0.75 eps_alpha + 0.25) and c_gamma_beta = 0.85 c_gamma_alpha | open |
| ISO 6336-1 | `K_H_beta` | face load factor from F_beta_y: both branches and the limit at 1 | open |
| ISO 6336-1 | `F_beta_y` | effective misalignment from F_beta_x and running-in (input here) | open |
| ISO 6336-1 | `N_F` | exponent N_F, which b/h (smaller of the two gears) and the least b/h = 3 | open |
| ISO 6336-1 | `K_H_alpha` | transverse load factor (method B): both eps_gamma branches, F_tH and the upper limits of K_H_alpha and K_F_alpha | open |
| ISO 6336-1 | `y_alpha` | running-in allowance y_alpha by material (input here) | open |
| ISO 6336-1 | `line_load_floor` | whether a least line load (such as 100 N/mm) applies in K_v, K_H_beta or K_H_alpha (none applied here) | open |
| ISO 6336-2 | `Z_H` | zone factor (PR #70) | open |
| ISO 6336-2 | `Z_E` | elasticity factor (PR #70) | open |
| ISO 6336-2 | `Z_eps` | contact ratio factor, both eps_beta branches (PR #70) | open |
| ISO 6336-2 | `Z_beta` | helix angle factor sqrt(1/cos(beta)) (PR #70; edition dependent) | open |
| ISO 6336-2 | `Z_B_Z_D` | single pair tooth contact factors: M_1, M_2 from the drawn flanks, the helical blend and the internal pair (taken as 1 here) | open |
| ISO 6336-2 | `sigma_H` | sigma_H = Z_B,D sigma_H0 sqrt(K_A K_v K_H_beta K_H_alpha) and sigma_H0 with u negative for an internal pair | open |
| ISO 6336-2 | `Z_NT` | life factor curves by material (input here) | open |
| ISO 6336-2 | `Z_other` | Z_L, Z_v, Z_R, Z_W, Z_X (one product input here) | open |
| ISO 6336-2 | `S_H` | S_H = sigma_HG / sigma_H with sigma_HG = sigma_Hlim Z_NT Z_L Z_v Z_R Z_W Z_X | open |
| ISO 6336-3 | `Y_F_Y_S` | form and stress correction factors (method B), load at the outer point of single contact, helical virtual gear (earlier PRs) | open |
| ISO 6336-3 | `Y_beta` | helix angle factor (1 - eps_beta beta/120 deg form; edition dependent) | open |
| ISO 6336-3 | `Y_B` | rim thickness factor (1 here, solid rim) | open |
| ISO 6336-3 | `Y_DT` | deep tooth factor (1 here) | open |
| ISO 6336-3 | `b_F` | face width at the root: own width, at most common width plus one module each side | open |
| ISO 6336-3 | `sigma_F` | sigma_F = F_t / (b m_n) Y_F Y_S Y_beta Y_B Y_DT K_A K_v K_F_beta K_F_alpha | open |
| ISO 6336-3 | `Y_ST` | stress correction factor of the reference test gear Y_ST = 2 | open |
| ISO 6336-3 | `Y_NT` | life factor curves by material (input here) | open |
| ISO 6336-3 | `Y_other` | Y_delta_relT, Y_R_relT, Y_X (one product input here) | open |
| ISO 6336-3 | `S_F` | S_F = sigma_FG / sigma_F with sigma_FG = sigma_Flim Y_ST Y_NT Y_delta_relT Y_R_relT Y_X | open |
| ISO 6336-5 | `sigma_lim` | material limits sigma_Hlim, sigma_Flim by material, heat treatment and quality grade (inputs here, no defaults) | open |

Edition: the code follows the forms known from the 2006 to 2019 editions; where they differ
(for example `Z_β` and `Y_β`), note which edition the check used.

Not in this first step, to add once the texts are at hand (each a later PR):

- `K_v` from the speed `n1`, the accuracy grade and the masses of the gears (ISO 6336-1 method B).
- Life factors `Z_NT`, `Y_NT` from the number of load cycles and the material (ISO 6336-2, -3).
- The factors `Z_L`, `Z_v`, `Z_R`, `Z_W`, `Z_X` and `Y_δrelT`, `Y_RrelT`, `Y_X` one by one, from the
  lubricant, velocity, roughness, hardness and size (now one product input each).
- Guidance values for `σ_Hlim`, `σ_Flim` by material and heat treatment (ISO 6336-5), for the
  user to pick from; FGPG does not hold any table values of the standard.
