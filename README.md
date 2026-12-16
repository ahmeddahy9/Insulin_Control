# Insulin Control: PID vs Mamdani Fuzzy PD on the Extended Bergman Minimal Model

A simulation study comparing a classical discrete PID controller with a Mamdani fuzzy PD controller for glucose regulation on a four-state Extended Bergman Minimal Model (EBMM).

> **Simulation only.** This is a research prototype. It is not clinically validated, and simulated insulin commands are not dosing recommendations. Nothing here supports any claim of clinical safety or efficacy.

---

## 1. Important note on provenance

The original code and parameter files were not available when this repository was built. It is a **reconstruction** based on the specifications in the research paper, the presentation and the independent assessment.

- **From the original project (used as is):** model equations, RK4 settings, 5-minute sampling, 10-minute derivative filter, insulin accounting (`u_b = p4 * Ib`, `0 <= u_total <= 14`), the three safety levels, the optimization budget, and the archived controller parameters and result tables (kept in `params.py` for reference only).
- **Assumed (not in the documents):** plant parameters `p1..p5` and `Ib`, meal size, Monte-Carlo spreads, the fuzzy rule matrix, the negative-error scale `S_e_neg`, optimizer bounds, supervisor thresholds, and the scenario list. They are marked `ASSUMED` in the code.
- `p3` and the meal size were chosen so that the archived gains give MAE of the same order of magnitude and the open-loop glucose peak is about 200 mg/dL. This is a calibration, not a validation.

**Consequence:** the numbers in `results/` are not comparable with the paper's tables and must not replace them. To reproduce against the original project, replace the assumed values (see section 8) and re-run.

---

## 2. Model and controllers

**Plant (EBMM):**

```
dG/dt = -p1 (G - Gb) - X G + D
dX/dt = -p2 X + p3 (I - Ib)
dI/dt = -p4 (I - Ib) + u
dD/dt = -p5 D
```

Meals are discrete jumps in `D` followed by exponential decay. Integration is RK4 with a maximum internal step of 1 minute. Controller sampling is 5 minutes. A DOP853 reference integrator is used for numerical validation.

**Insulin accounting (critical, do not remove):**

- Patient-specific basal infusion `u_b = p4 * Ib`
- Total infusion `u_total = u_b + u`
- Deviation bounds `-u_b <= u <= 14 - u_b`, hence `0 <= u_total <= 14 mU/L/min`

This correction removes negative plasma insulin by construction. A regression test reproduces the failure mode when the basal term is ignored.

**PID:** parallel discrete form, filtered derivative (`Tf = 10 min`), and conditional-integration anti-windup based on the final (post-safety) command.

**Fuzzy PD:** two inputs (error, filtered error rate), five triangular sets (NB, NS, ZE, PS, PB), 5x5 rule base, min conjunction, max aggregation, centroid on a 1201-point grid. Negative outputs are scaled by `u_b`, so full suspension is reachable. The implementation is cross-checked against a brute-force 25-rule Mamdani evaluation.

**Safety levels:**

| Level | Behaviour |
|---|---|
| A | Clamp total infusion to [0, 14] |
| B | A + suspend when measured glucose < 70 mg/dL |
| C | B + predictive supervisor (30-minute nominal-model look-ahead, bisection on the infusion) |

The supervisor deliberately uses nominal parameters so that its behaviour under mismatch can be evaluated.

---

## 3. Repository layout

```
insulin_control/
  params.py        patient model, constants, ARCHIVED reference values
  model.py         EBMM, RK4, DOP853 reference
  controllers.py   derivative filter, PID, Fuzzy PD, rule base
  safety.py        levels A/B/C and the predictive supervisor
  sim.py           closed loop, noise, metrics, objective
  scenarios.py     scenario library, Monte-Carlo and hypo-prone patients, seed namespaces
  stats.py         paired Wilcoxon, bootstrap CI, rank-biserial effect size
  tuning.py        differential evolution, equal budgets, resumable cache
tests/             53 tests
experiments/
  common.py, step0_tune_primary.py, exp1_noise.py,
  exp2_safety.py, exp3_optimization.py, run_all.py
results/
  csv/  plots/  tuning/  logs/
docs/RESULTS_SUMMARY.md
```

---

## 4. Install and run

```bash
pip install numpy scipy pandas matplotlib pytest scikit-fuzzy   # scikit-fuzzy is optional
python -m pytest tests -q
python experiments/run_all.py     # about 40 min on one CPU core, resumable
```

Tuning results are cached in `results/tuning/*.json`. If a run is interrupted, re-running continues from the cache. A notebook version (`Insulin_Control_Project.ipynb`) writes all files and runs the tests, and runs the experiments when `RUN_EXPERIMENTS = True`.

---

## 5. What was done

**Priority 1: expanded sensor-noise experiments**
- 50 independent held-out noise realizations per level (sigma = 5 and 10 mg/dL), up from 10.
- Paired design: every controller receives the identical noise array for a given scenario (verified by a test and an assertion in the script).
- Tuning noise seeds (1000-11999) are disjoint from test seeds (100000+), also verified by tests.
- Configurations: PID and Fuzzy, noise-free and noise-aware tuned.
- Metrics: MAE, RMSE, minimum glucose, time below 70, `du_rms`, TIR. Outputs: CSV, paired statistics, plots.

**Priority 2: safety evaluation**
- Hypo-prone patients (insulin sensitivity x1.5-3, small meals, sensor noise) so that the safety penalty actually becomes active.
- Levels A, B and C evaluated independently on 100 test patients, with paired comparisons.
- Predictive supervisor tested under insulin-sensitivity (`p3`) and clearance (`p4`) mismatch.
- Controllers tuned with and without the penalty (M=100 vs M=0) for comparison.

**Priority 3: optimization diagnostics**
- Multi-start differential evolution, 5 seeds per setting, identical budget for both controllers (45 x 44 = 1,980 evaluations per seed).
- PID: baseline bounds, and wide bounds with `log10(Ki)` from -9 to -0.5.
- Fuzzy: `S_u_pos` upper bound 12.6, 14, 28 and 56.
- Both a nominal objective and a mismatch-aware objective, plus a held-out comparison.

**Priority 4: testing**
- 53 tests covering numerics (RK4 versus DOP853, fourth-order convergence), insulin accounting and actuator bounds, controller logic, safety levels, reproducibility with fixed seeds, paired noise, seed-namespace separation, statistics and tuning budget.
- Last run: **53 passed**. This is the new suite. The archived 300-test run was not re-executed and no claim is made about it.

**Not done:** optional realism extensions (sensor lag, actuator rate limits, subcutaneous insulin kinetics). The paper and presentation were not modified.

---

## 6. Results (reconstructed plant, not the archived results)

### 6.1 Held-out sensor noise (n = 50 per level, Level A, median values)

| Group | Config | MAE | Cases G<70 | Worst Gmin | du_rms |
|---|---|---|---|---|---|
| sigma=5 | PID noise-free | 14.44 | 0 | 74.8 | 5.82 |
| sigma=5 | Fuzzy noise-free | 19.91 | 0 | 77.0 | 4.89 |
| sigma=5 | PID noise-aware | 12.34 | 0 | 79.1 | 2.76 |
| sigma=5 | Fuzzy noise-aware | 17.05 | 0 | 81.4 | 1.47 |
| sigma=10 | PID noise-free | 18.92 | 1 | 67.0 | 7.25 |
| sigma=10 | Fuzzy noise-free | 23.95 | 1 | 68.9 | 6.23 |
| sigma=10 | PID noise-aware | 15.93 | 0 | 74.2 | 4.38 |
| sigma=10 | Fuzzy noise-aware | 18.31 | 0 | 78.5 | 2.35 |
| clean MC (50) | PID noise-free | 9.66 | 0 | 76.6 | 1.54 |
| clean MC (50) | Fuzzy noise-free | 14.63 | 0 | 85.8 | 1.47 |
| clean MC (50) | PID noise-aware | 10.52 | 0 | 76.5 | 1.16 |
| clean MC (50) | Fuzzy noise-aware | 16.54 | 0 | 74.8 | 1.01 |

- Noise-aware tuning lowered noisy-set MAE for both controllers and raised clean-MC MAE slightly (PID +1.1, Fuzzy +1.7, paired).
- The archived finding that the primary PID is much worse than the primary Fuzzy under noise did **not** reproduce on this plant. On this plant PID had lower MAE in every group.
- Full paired statistics are in `results/csv/exp1_noise_paired_stats.csv`.

### 6.2 Safety

- The penalty term is 0 on the nominal scenario for both primary controllers, but active in 4 of 6 (PID) and 5 of 6 (Fuzzy) hypo-prone tuning scenarios.
- Cases with G < 70 on 100 hypo-prone test patients (Level A / B / C):

| Controller | A | B | C |
|---|---|---|---|
| PID primary | 17 | 17 | 17 |
| Fuzzy primary | 24 | 23 | 23 |
| PID hypo-tuned (M=100) | 15 | 15 | 14 |
| Fuzzy hypo-tuned | 0 | 0 | 0 |

- Supervisor under mismatch (30 patients per cell, true `p3` over assumed `p3`):
  - x3: PID 4/4/4, Fuzzy 2/1/1
  - x4: PID 16/16/16, Fuzzy 12/10/8
- The nominal-parameter supervisor gave no benefit for PID and a modest one for Fuzzy. These are counts in a finite simulated set. **They are not safety guarantees.**
- Caveat: with 3 seeds the PID M=100 tuning ended with a worse objective than the M=0 tuning on the same objective, so the search was not converged on this landscape.

### 6.3 Optimization

- **PID `Ki`:** about 0.03 on this plant (not about 0). With `log10(Ki)` bounds down to 1e-9, the objective is nearly flat in `Ki` (J about 8.59 across seeds) while `Ki` varies widely between seeds, so `Ki` is weakly identified. The mismatch-aware objective gives `Ki` about 0.019.
- **Fuzzy `S_u_pos`:** the optimum follows the upper bound (median 12.3 with bound 12.6, 14.0 with 14, 28.0 with 28, 45 with 56), and `S_e_pos` also moves to its bound. The objective gain from wider bounds is negligible (14.69 to 14.60). Because the command is clamped at `14 - u_b`, a larger `S_u_pos` mostly raises gain in the clamped region, so a boundary optimum is not evidence of a true interior optimum.
- **Held-out comparison** (50 MC patients plus the parameter, meal and disturbance suite): all tuning variants are within about 0.3 mg/dL median MAE, and the PID-versus-Fuzzy ranking does not change.
- **Noise-aware PID tuning:** 2 of 5 seeds converged to a poor local optimum (J about 99.7). The best seed is retained, following the paper's protocol, and all seeds are reported.

---

## 7. Experimental protocol details

- **Objective:** `J = mean|G - 100| + M * max(0, Gc - Gmin)` with `M = 100`, `Gc = 80`.
- **Seeds:** tuning noise 1000-11999, held-out noise 100000+, Monte-Carlo patients 50000+, hypo-prone patients 70000+ (tuning set 75000+). The separation is enforced by tests.
- **Metric definitions:** MAE and RMSE use the 1-minute true-glucose grid. `du_rms` is the RMS of consecutive changes in `u_total` per 5-minute step. TIR is the percentage of time in 70-180 mg/dL.
- **Scenario library:** about 26 deterministic scenarios (meal size, multiple meals, parameter shifts, initial conditions, late meal), 50 Monte-Carlo patients, noise sets and hypo-prone sets. This is not the original 84-scenario list.

---

## 8. Reproducing against the original project

1. Replace the `ASSUMED` values in `insulin_control/params.py`: `NOMINAL`, `MC_SPREAD`, `MEAL_D0`, `FUZZY_ASSUMED`.
2. Replace the rule matrix `RULES` in `controllers.py` and the optimizer bounds in `tuning.py` with the original ones.
3. Delete `results/` and run `python experiments/run_all.py`.
4. Compare the new CSV files with the archived tables, keeping archived and newly executed results clearly separated.

---

## 9. Limitations

- Reconstructed plant with assumed parameters. Results are not the archived results.
- Single simulated plant family. No clinical or real-patient data.
- The safety results are counts on finite simulated sets with limited seeds, and the supervisor was only tested against `p3` and `p4` mismatch.
- The PID and Fuzzy controllers have different structures, which limits claims about controller-family superiority.
- DE tuning on rough objectives is seed-sensitive (see the noise-aware PID and hypo-tuned PID notes).
- Optional extensions (sensor lag, rate limits, subcutaneous kinetics) are not implemented.

## 10. Still needed for the paper

Team member names, university and supervisor, official formatting, figure captions, and an appendix with the full fuzzy rule matrix and membership functions. Result tables should only be updated after re-running with the original parameters.
