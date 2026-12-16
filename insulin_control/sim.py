"""Closed-loop simulation, scenarios, noise generation and metrics."""
from __future__ import annotations
import math
from dataclasses import dataclass, field, replace
from typing import List, Optional, Tuple
import numpy as np
from .params import (Patient, NOMINAL, TS, H_MAX, TARGET, MEAL_D0, T0_HORIZON,
                     G_LOW, G_HIGH, OBJ_M, OBJ_GC, U_TOTAL_MAX)
from .model import advance
from .controllers import DerivativeFilter
from .safety import Safety


@dataclass(frozen=True)
class Scenario:
    name: str
    patient: Patient = NOMINAL
    meals: Tuple[Tuple[float, float], ...] = ((0.0, MEAL_D0),)   # (time [min], D0 jump)
    horizon: float = T0_HORIZON
    noise_sigma: float = 0.0
    noise_seed: Optional[int] = None
    G0: float = TARGET
    group: str = "misc"

    @property
    def n_samples(self) -> int:
        return int(round(self.horizon / TS))


def make_noise(seed: Optional[int], sigma: float, n: int) -> np.ndarray:
    """Deterministic measurement-noise sequence. Identical for every controller
    that is run on the same scenario => paired comparison."""
    if not sigma or seed is None:
        return np.zeros(n)
    return np.random.default_rng(seed).normal(0.0, sigma, n)


@dataclass
class Result:
    scenario: Scenario
    t: np.ndarray          # 1-min grid
    G: np.ndarray
    X: np.ndarray
    I: np.ndarray
    u_dev: np.ndarray      # per controller sample
    u_total: np.ndarray    # per controller sample
    noise: np.ndarray
    y_meas: np.ndarray
    interventions: int = 0


def run(controller, scenario: Scenario, level: str = "A",
        noise: Optional[np.ndarray] = None, safety: Optional[Safety] = None) -> Result:
    p = scenario.patient
    ub = p.ub
    n = scenario.n_samples
    if noise is None:
        noise = make_noise(scenario.noise_seed, scenario.noise_sigma, n)
    controller.reset()
    filt = DerivativeFilter()
    sf = safety if safety is not None else Safety(level)
    sf.reset()
    meals = {int(round(t / TS)): d for t, d in scenario.meals}
    s = (scenario.G0, 0.0, p.Ib, 0.0)
    G = [s[0]]; X = [s[1]]; I = [s[2]]
    u_dev_log, u_tot_log, y_log = [], [], []
    for k in range(n):
        if k in meals:
            s = (s[0], s[1], s[2], s[3] + meals[k])
            G[-1], X[-1], I[-1] = s[0], s[1], s[2]
        y = s[0] + noise[k]
        de = filt.update(y)
        u_raw = controller.compute(y - TARGET, de, ub)
        u_fin = sf.apply(u_raw, y, de, ub)
        controller.commit(u_fin)
        traj, s = advance(s, u_fin, p, TS, H_MAX)
        for st in traj:
            G.append(st[0]); X.append(st[1]); I.append(st[2])
        u_dev_log.append(u_fin); u_tot_log.append(ub + u_fin); y_log.append(y)
    t = np.arange(len(G)) * (TS * n / (len(G) - 1))
    return Result(scenario, t, np.array(G), np.array(X), np.array(I),
                  np.array(u_dev_log), np.array(u_tot_log), np.asarray(noise),
                  np.array(y_log), getattr(sf, "n_interventions", 0))


def open_loop(scenario: Scenario) -> Result:
    class Zero:
        def reset(self): pass
        def compute(self, e, de, ub): return 0.0
        def commit(self, u): pass
    return run(Zero(), scenario, "A")


# ------------------------------------------------------------- metrics -----
def metrics(r: Result) -> dict:
    G = r.G
    err = G - TARGET
    dt = float(r.t[1] - r.t[0])
    du = np.diff(r.u_total)
    return dict(
        MAE=float(np.mean(np.abs(err))),
        RMSE=float(np.sqrt(np.mean(err ** 2))),
        IAE=float(np.sum(np.abs(err)) * dt),
        Gmin=float(G.min()),
        Gmax=float(G.max()),
        TIR=float(100.0 * np.mean((G >= G_LOW) & (G <= G_HIGH))),
        t_below70=float(100.0 * np.mean(G < G_LOW)),
        below70=int(G.min() < G_LOW),
        du_rms=float(np.sqrt(np.mean(du ** 2))) if len(du) else 0.0,
        u_total_min=float(r.u_total.min()),
        u_total_max=float(r.u_total.max()),
        I_min=float(r.I.min()),
        interventions=int(r.interventions),
    )


def objective(r: Result, M: float = OBJ_M, Gc: float = OBJ_GC) -> Tuple[float, float, float]:
    """J = mean|G-100| + M*max(0, Gc-Gmin).  Returns (J, tracking, penalty)."""
    track = float(np.mean(np.abs(r.G - TARGET)))
    pen = float(M * max(0.0, Gc - r.G.min()))
    return track + pen, track, pen
