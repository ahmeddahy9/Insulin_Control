"""PID and Mamdani fuzzy PD controllers (deviation-from-basal commands)."""
from __future__ import annotations
import math
from dataclasses import dataclass
import numpy as np
from .params import TS, TF_DERIV, FUZZY_GRID, FUZZY_ASSUMED


class DerivativeFilter:
    """First-order filtered finite-difference of the measured glucose.

    Shared by both controllers so they see identical conditioned signals.
    """

    def __init__(self, ts: float = TS, tf: float = TF_DERIV):
        self.ts, self.tf = ts, tf
        self.a = math.exp(-ts / tf)
        self.reset()

    def reset(self):
        self.prev = None
        self.d = 0.0

    def update(self, y: float) -> float:
        raw = 0.0 if self.prev is None else (y - self.prev) / self.ts
        self.prev = y
        self.d = self.a * self.d + (1.0 - self.a) * raw
        return self.d


# ---------------------------------------------------------------- PID ------
@dataclass
class PIDParams:
    Kp: float
    Ki: float
    Kd: float

    def as_vector(self):
        return [self.Kp, self.Ki, self.Kd]


class PID:
    """Discrete parallel PID: u = Kp e + Ki * sum(e Ts) + Kd * de_filtered.

    e = G_measured - target (positive => above target => more insulin).
    Conditional-integration anti-windup uses the FINAL command (after the
    safety layer): the integral is frozen when the final command differs from
    the raw command in the direction that the error would push further.
    """
    name = "PID"

    def __init__(self, params: PIDParams, ts: float = TS):
        self.p, self.ts = params, ts
        self.reset()

    def reset(self):
        self.integ = 0.0
        self._tent = 0.0
        self._u = 0.0
        self._e = 0.0

    def compute(self, e: float, de: float, ub: float) -> float:
        self._e = e
        self._tent = self.integ + e * self.ts
        self._u = self.p.Kp * e + self.p.Ki * self._tent + self.p.Kd * de
        return self._u

    def commit(self, u_applied: float):
        saturated = abs(u_applied - self._u) > 1e-9
        pushes_further = self._e * (self._u - u_applied) > 0.0
        if not (saturated and pushes_further):
            self.integ = self._tent


# -------------------------------------------------------------- Fuzzy ------
LABELS = ["NB", "NS", "ZE", "PS", "PB"]
CENTERS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
HALF_WIDTH = 0.5

# 5x5 rule base: rows = error set, columns = error-rate set, value = output set
# index (0..4 = NB..PB).  ASSUMED standard PD "sum" rule base (original matrix
# was not in the supplied documents): out = clip(i_e + i_de - 2, 0, 4).
RULES = np.array([[int(min(4, max(0, ie + ide - 2))) for ide in range(5)] for ie in range(5)])


def memberships(x: float) -> np.ndarray:
    """Triangular partition on [-1,1] (end sets are shoulders after clipping)."""
    return np.maximum(0.0, 1.0 - np.abs(x - CENTERS) / HALF_WIDTH)


_Y = np.linspace(-1.0, 1.0, FUZZY_GRID)
_MU_OUT = np.stack([np.maximum(0.0, 1.0 - np.abs(_Y - c) / HALF_WIDTH) for c in CENTERS])


@dataclass
class FuzzyParams:
    S_e_pos: float
    S_de: float
    S_u_pos: float
    S_e_neg: float = FUZZY_ASSUMED["S_e_neg"]

    def as_vector(self):
        return [self.S_e_pos, self.S_de, self.S_u_pos]


class FuzzyPD:
    """Mamdani fuzzy PD controller.

    min conjunction, max aggregation, centroid on a 1201-point output grid.
    Normalised output u_n in [-1,1] -> u = S_u_pos*u_n (u_n>0) or ub*u_n (u_n<0),
    so u_n=-1 means complete insulin suspension (u_total = 0).
    """
    name = "Fuzzy"

    def __init__(self, params: FuzzyParams, ts: float = TS):
        self.p, self.ts = params, ts
        self.reset()

    def reset(self):
        pass

    def infer(self, e_n: float, de_n: float) -> float:
        me, md = memberships(e_n), memberships(de_n)
        w = np.zeros(5)
        for i in np.nonzero(me)[0]:
            for j in np.nonzero(md)[0]:
                k = RULES[i, j]
                f = me[i] if me[i] < md[j] else md[j]      # min conjunction
                if f > w[k]:
                    w[k] = f                                 # max across rules
        if not w.any():
            return 0.0
        agg = np.max(np.minimum(w[:, None], _MU_OUT), axis=0)  # clip + max aggregate
        s = agg.sum()
        return float((_Y * agg).sum() / s) if s > 0 else 0.0   # centroid

    def compute(self, e: float, de: float, ub: float) -> float:
        p = self.p
        e_n = e / p.S_e_pos if e >= 0 else e / p.S_e_neg
        e_n = max(-1.0, min(1.0, e_n))
        de_n = max(-1.0, min(1.0, de / p.S_de))
        u_n = self.infer(e_n, de_n)
        return p.S_u_pos * u_n if u_n >= 0 else ub * u_n

    def commit(self, u_applied: float):
        pass
