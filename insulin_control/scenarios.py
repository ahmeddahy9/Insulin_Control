"""Scenario library (reconstruction of the experiment groups).

The original 84-scenario list was not supplied; this library covers the same
groups (nominal, meals, parameter shifts, disturbances, sensor noise,
Monte-Carlo patients). The number of scenarios is reported as built, not forced.
"""
from __future__ import annotations
from typing import List
import numpy as np
from .params import (NOMINAL, MC_SPREAD, MEAL_D0, T0_HORIZON, TARGET, Patient)
from .sim import Scenario

# Seed namespaces keep tuning / test / MC randomness disjoint by construction.
SEED_TUNE_NOISE = 1_000      # 1000..1999 : noise-aware tuning realisations
SEED_TEST_NOISE = 100_000    # 100000+    : held-out noise test
SEED_MC = 50_000             # 50000+     : Monte-Carlo patients
SEED_HYPO = 70_000           # 70000+     : hypo-prone patients


def t0(**kw) -> Scenario:
    return Scenario(name=kw.pop("name", "T0_nominal"), group="nominal", **kw)


def sample_patient(rng: np.random.Generator, spread=MC_SPREAD, base: Patient = NOMINAL) -> Patient:
    mult = {k: float(np.exp(rng.normal(0.0, s))) for k, s in spread.items()}
    return base.scaled(**mult)


def mc_scenarios(n: int = 50, seed0: int = SEED_MC) -> List[Scenario]:
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        p = sample_patient(rng)
        d0 = MEAL_D0 * float(np.exp(rng.normal(0.0, 0.15)))
        out.append(Scenario(f"MC_{i:03d}", patient=p, meals=((0.0, d0),), group="monte_carlo"))
    return out


def noise_scenarios(n_per_level: int, seed0: int, sigmas=(5.0, 10.0)) -> List[Scenario]:
    """Nominal patient + T0 meal with additive sensor noise. Seed = seed0 + 10_000*level + i
    so each (level, index) has its own realisation, identical for all controllers."""
    out = []
    for li, sg in enumerate(sigmas):
        for i in range(n_per_level):
            out.append(Scenario(f"noise_s{int(sg)}_{i:03d}", noise_sigma=sg,
                                noise_seed=seed0 + 10_000 * li + i, group=f"noise_s{int(sg)}"))
    return out


def primary_suite() -> List[Scenario]:
    """Deterministic scenario library (non-MC part)."""
    S: List[Scenario] = [t0()]
    for m in (0.5, 0.75, 1.25, 1.5):                       # meal size
        S.append(Scenario(f"meal_x{m}", meals=((0.0, MEAL_D0 * m),), group="meal"))
    S.append(Scenario("meal_double", meals=((0.0, MEAL_D0), (240.0, MEAL_D0)), horizon=720.0, group="meal"))
    S.append(Scenario("meal_triple", meals=((0.0, MEAL_D0 * .8), (240.0, MEAL_D0 * .6), (480.0, MEAL_D0 * .8)),
                      horizon=900.0, group="meal"))
    for k in ("p1", "p2", "p3", "p4", "p5"):               # parameter shifts +/-30 %
        for m in (0.7, 1.3):
            S.append(Scenario(f"{k}_x{m}", patient=NOMINAL.scaled(**{k: m}), group="param_shift"))
    for m in (0.7, 1.3):
        S.append(Scenario(f"Ib_x{m}", patient=NOMINAL.scaled(Ib=m), group="param_shift"))
    S.append(Scenario("combo_low_sensitivity", patient=NOMINAL.scaled(p3=0.6, p4=1.2), group="param_shift"))
    S.append(Scenario("combo_high_sensitivity", patient=NOMINAL.scaled(p3=1.5, p4=0.85), group="param_shift"))
    S.append(Scenario("meal_x2.0", meals=((0.0, MEAL_D0 * 2.0),), group="meal"))
    for g0 in (80.0, 140.0, 180.0):                        # initial-condition disturbance
        S.append(Scenario(f"G0_{int(g0)}", G0=g0, meals=((0.0, 0.0),), group="disturbance"))
    S.append(Scenario("late_meal", meals=((120.0, MEAL_D0),), group="disturbance"))
    return S


def hypo_prone_scenarios(n: int, seed0: int = SEED_HYPO, sigmas=(5.0, 10.0)) -> List[Scenario]:
    """Insulin-sensitive patients with small meals: the aggressive command can
    drive glucose below 70 so the safety penalty / safety layers actually bind."""
    out = []
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        p = sample_patient(rng)
        sens = float(rng.uniform(1.5, 3.0))
        p = p.scaled(p3=sens)
        d0 = MEAL_D0 * float(rng.uniform(0.3, 1.0))
        sg = sigmas[i % len(sigmas)]
        out.append(Scenario(f"hypo_{i:03d}", patient=p, meals=((0.0, d0),), noise_sigma=sg,
                            noise_seed=seed0 + 10_000 + i, group="hypo_prone"))
    return out
