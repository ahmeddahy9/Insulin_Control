"""Shared helpers for experiment scripts (resumable, results written to results/)."""
from __future__ import annotations
import json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import pandas as pd
from insulin_control.params import (ARCHIVED_PID, ARCHIVED_FUZZY)
from insulin_control.controllers import PID, PIDParams, FuzzyPD, FuzzyParams
from insulin_control.tuning import (cached_tune, BOUNDS_BASE, BOUNDS_WIDE, FACTORIES, tune)
from insulin_control.scenarios import t0, SEED_TUNE_NOISE
from insulin_control.sim import Scenario, run, metrics, objective

RES = os.path.join(ROOT, "results")
TUNE_DIR = os.path.join(RES, "tuning")
CSV_DIR = os.path.join(RES, "csv")
PLOT_DIR = os.path.join(RES, "plots")
N_SEEDS = int(os.environ.get("N_SEEDS", 5))          # paper: five seeds, best retained
for d in (TUNE_DIR, CSV_DIR, PLOT_DIR, os.path.join(RES, "logs")):
    os.makedirs(d, exist_ok=True)


def tuning_noise_scenarios():
    """Six noisy T0 tuning realisations (sigma 5 and 10, three each). Seeds live in
    the 1000..11999 namespace; held-out test seeds start at 100000."""
    out = []
    for li, sg in enumerate((5.0, 10.0)):
        for i in range(3):
            out.append(t0(name=f"tune_noise_s{int(sg)}_{i}", noise_sigma=sg,
                          noise_seed=SEED_TUNE_NOISE + 10_000 * li + i))
    return out


def tune_all_seeds(tag: str, kind: str, bounds, scenarios, level="A", seeds=None, budget_s=None,
                   M=100.0, Gc=80.0):
    """Run (or load) DE for several seeds. Stops early when ``budget_s`` is exhausted
    so that a long job can be resumed in the next call."""
    seeds = list(range(N_SEEDS)) if seeds is None else seeds
    t_start = time.time(); out = []
    for sd in seeds:
        path = os.path.join(TUNE_DIR, f"{tag}_{kind}_seed{sd}.json")
        if not os.path.exists(path) and budget_s is not None and time.time() - t_start > budget_s:
            print(f"  [budget] stopping before {tag}/{kind}/seed{sd}")
            return out, False
        r = cached_tune(path, kind, bounds, scenarios, seed=sd, level=level, M=M, Gc=Gc)
        out.append(r)
    return out, True


def best_of(results):
    return min(results, key=lambda r: r["J"])


def load_tuned(tag: str, kind: str):
    paths = [os.path.join(TUNE_DIR, f) for f in os.listdir(TUNE_DIR)
             if f.startswith(f"{tag}_{kind}_seed")]
    res = [json.load(open(p)) for p in sorted(paths)]
    if len(res) < N_SEEDS:
        raise RuntimeError(f"tuning '{tag}/{kind}' incomplete ({len(res)}/{N_SEEDS} seeds)")
    return best_of(res)


def controller_from(kind: str, x):
    return FACTORIES[kind](x)


def archived_controllers():
    return {"PID_archivedgains": PID(PIDParams(**ARCHIVED_PID)),
            "Fuzzy_archivedgains": FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))}
