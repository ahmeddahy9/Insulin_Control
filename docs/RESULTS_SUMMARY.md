# Results of the reconstruction (NOT the archived results)

**Provenance.** The original code and parameters were not available. Everything here was run on a
*reconstructed* plant whose parameters p1-p5, Ib, meal size, fuzzy rule matrix, S_e_neg, tuning bounds,
supervisor thresholds and scenario list are ASSUMED (see `insulin_control/params.py`). p3 and the meal
size were chosen so that the archived gains give MAE of the same order and the open-loop peak is ~200 mg/dL;
this is a calibration, not a validation. Numbers are therefore NOT comparable with the paper's tables
and must not replace them. Simulation only; no clinical claim.

Tests: 53 passed (this suite; the archived 300-test run was not re-executed).
Seeds: tuning noise 1000-11999, held-out noise >=100000, MC 50000+, hypo-prone 70000+ (disjoint, tested).

## Exp 1 - held-out sensor noise, n=50 per level (Level A, paired noise)
| group | config | median MAE | cases G<70 | worst Gmin | median du_rms |
|---|---|---|---|---|---|
| sigma=5 | PID nf / Fuzzy nf | 14.44 / 19.91 | 0 / 0 | 74.8 / 77.0 | 5.82 / 4.89 |
| sigma=5 | PID na / Fuzzy na | 12.34 / 17.05 | 0 / 0 | 79.1 / 81.4 | 2.76 / 1.47 |
| sigma=10 | PID nf / Fuzzy nf | 18.92 / 23.95 | 1 / 1 | 67.0 / 68.9 | 7.25 / 6.23 |
| sigma=10 | PID na / Fuzzy na | 15.93 / 18.31 | 0 / 0 | 74.2 / 78.5 | 4.38 / 2.35 |
| clean MC (50) | PID nf / Fuzzy nf | 9.66 / 14.63 | 0 / 0 | 76.6 / 85.8 | 1.54 / 1.47 |
| clean MC (50) | PID na / Fuzzy na | 10.52 / 16.54 | 0 / 0 | 76.5 / 74.8 | 1.16 / 1.01 |

Noise-aware tuning lowered noisy-set MAE for both controllers and raised clean-MC MAE slightly (PID +1.1, Fuzzy +1.7;
paired). The archived finding "primary PID is much worse than primary Fuzzy under noise" did NOT reproduce here.
Full paired stats: `results/csv/exp1_noise_paired_stats.csv`.

## Exp 2 - safety (hypo-prone patients: insulin sensitivity x1.5-3, small meals, noise)
- Penalty term is 0 on nominal T0 for both primary controllers, but active on 4/6 (PID) and 5/6 (Fuzzy) hypo-prone tuning scenarios.
- 100 hypo-prone test patients, cases G<70 at Level A/B/C: PID primary 17/17/17; Fuzzy primary 24/23/23;
  PID hypo-tuned (M=100) 15/15/14; Fuzzy hypo-tuned 0/0/0 (same controller for M=100 and M=0).
- Mismatch sweep (30 patients per cell, true p3 / assumed p3): at x4 PID 16/16/16, Fuzzy 12/10/8 (A/B/C); at x3 PID 4/4/4, Fuzzy 2/1/1.
  The nominal-parameter supervisor gave no benefit for PID and a modest one for Fuzzy. No safety guarantee follows.
- Caveat: with 3 seeds the PID M=100 tuning ended with a worse objective than the M=0 tuning on the same objective,
  i.e. the DE search was not converged on this landscape.

## Exp 3 - optimisation (5 seeds per setting, 1,980 evaluations per seed)
- PID, nominal objective: Ki ~0.03 (not ~0) with base bounds; with log10(Ki) bounds down to 1e-9 the objective is nearly flat in Ki
  (J ~8.59 for all seeds) while Ki varies widely between seeds -> Ki is weakly identified. Mismatch-aware objective: Ki ~0.019.
- Fuzzy: the optimum follows the upper bound. S_u_pos median 12.3 (bound 12.6), 14.0 (bound 14), 28.0 (bound 28), 45 (bound 56);
  S_e_pos also moves to its bound (150 / 300). Objective gain from wider bounds is tiny (14.69 -> 14.60).
  Since the command is clamped at 14 - ub, S_u_pos above that mainly raises gain in the clamped region; a boundary optimum is
  therefore not evidence of a true interior optimum.
- Held-out (50 MC + param/meal/disturbance suite): all variants within ~0.3 mg/dL median MAE; no ranking change PID vs Fuzzy.
- Noise-aware PID tuning: 2 of 5 seeds stuck in a poor local optimum (J ~ 99.7); best seed retained as in the paper's protocol.

## Not done
Sensor lag / rate limits / subcutaneous kinetics (optional priority 5); paper and presentation were NOT modified;
author/university/supervisor/template, figure captions and fuzzy appendix still needed.
