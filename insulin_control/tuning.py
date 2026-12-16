"""Differential-evolution tuning with identical budget for both controllers.

Budget matches the paper: population 45, 43 generations, 1,980 evaluations per
seed (scipy: popsize=15 x 3 parameters; 45 initial + 43*45). The best seed is
retained; all seeds are reported.
"""
from __future__ import annotations
import json, os, time
from dataclasses import asdict
from typing import Callable, Dict, List, Sequence, Tuple
import numpy as np
from scipy.optimize import differential_evolution
from .params import OBJ_M, OBJ_GC
from .controllers import PID, PIDParams, FuzzyPD, FuzzyParams
from .sim import Scenario, run, objective

POP, GENS = 45, 43           # 45 * (43 + 1) = 1980 evaluations


def make_pid(v) -> PID:
    return PID(PIDParams(float(v[0]), float(v[1]), float(v[2])))


def make_pid_logki(v) -> PID:
    """Parametrisation with log10(Ki) so that very small / larger Ki are both reachable."""
    return PID(PIDParams(float(v[0]), float(10.0 ** v[1]), float(v[2])))


def make_fuzzy(v) -> FuzzyPD:
    return FuzzyPD(FuzzyParams(float(v[0]), float(v[1]), float(v[2])))


FACTORIES = {"PID": make_pid, "PID_logKi": make_pid_logki, "Fuzzy": make_fuzzy}

# Baseline search bounds (RECONSTRUCTED; the original bounds were not supplied,
# except that S_u_pos upper bound = 12.6 = 0.9*14).
BOUNDS_BASE = {
    "PID":   [(0.0, 5.0), (0.0, 0.1), (0.0, 100.0)],
    "Fuzzy": [(10.0, 150.0), (0.5, 10.0), (1.0, 12.6)],
}
# Expanded bounds used in experiment 3.
BOUNDS_WIDE = {
    "PID_logKi": [(0.0, 5.0), (-9.0, -0.5), (0.0, 150.0)],
    "Fuzzy":     [(10.0, 300.0), (0.5, 20.0), (1.0, 56.0)],
}


def mean_objective(ctrl, scenarios: Sequence[Scenario], level: str = "A",
                   M: float = OBJ_M, Gc: float = OBJ_GC) -> float:
    return float(np.mean([objective(run(ctrl, s, level), M, Gc)[0] for s in scenarios]))


def tune(kind: str, bounds, scenarios: Sequence[Scenario], seed: int, level: str = "A",
         M: float = OBJ_M, Gc: float = OBJ_GC, maxiter: int = GENS, popsize_total: int = POP) -> dict:
    fac = FACTORIES[kind]
    nparam = len(bounds)
    popsize = popsize_total // nparam
    t0 = time.time()
    nfev = [0]

    def f(v):
        nfev[0] += 1
        return mean_objective(fac(v), scenarios, level, M, Gc)

    res = differential_evolution(f, bounds, popsize=popsize, maxiter=maxiter, seed=seed,
                                 tol=0.0, atol=0.0, polish=False, init="latinhypercube",
                                 updating="immediate", workers=1)
    x = [float(a) for a in res.x]
    ctrl = fac(x)
    J_parts = [objective(run(ctrl, s, level), M, Gc) for s in scenarios]
    at_bound = [bool(abs(x[i] - lo) < 1e-3 * (hi - lo) or abs(x[i] - hi) < 1e-3 * (hi - lo))
                for i, (lo, hi) in enumerate(bounds)]
    return dict(kind=kind, seed=seed, x=x, J=float(res.fun), nfev=int(res.nfev),
                track=float(np.mean([p[1] for p in J_parts])),
                penalty=float(np.mean([p[2] for p in J_parts])),
                at_bound=at_bound, bounds=[list(b) for b in bounds], seconds=time.time() - t0)


def cached_tune(path: str, *args, **kw) -> dict:
    """Resumable: tuning results are stored as JSON and never silently recomputed."""
    if os.path.exists(path):
        return json.load(open(path))
    r = tune(*args, **kw)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(r, open(path, "w"), indent=1)
    return r
