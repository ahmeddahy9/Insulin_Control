"""Three-level safety ablation.

A : clamp total infusion to [0, 14] mU/L/min  (deviation in [-ub, 14-ub])
B : A + suspend (u_total=0) when measured glucose < 70 mg/dL
C : B + predictive supervisor (nominal-model look-ahead using estimated X, I)

The supervisor uses NOMINAL parameters on purpose: it is the component whose
behaviour under parameter mismatch is evaluated in experiment 2.
"""
from __future__ import annotations
from .params import (Patient, NOMINAL, TS, U_TOTAL_MAX, SUSPEND_BELOW)
from .model import rk4_step

PRED_HORIZON = 30.0   # min  (ASSUMED)
PRED_MIN_G = 75.0     # mg/dL: supervisor intervenes if predicted minimum falls below (ASSUMED)
PRED_STEP = 2.5       # min


class Safety:
    def __init__(self, level: str = "A", nominal: Patient = NOMINAL,
                 horizon: float = PRED_HORIZON, g_pred_min: float = PRED_MIN_G):
        assert level in ("A", "B", "C")
        self.level, self.nom = level, nominal
        self.horizon, self.g_pred_min = horizon, g_pred_min
        self.reset()

    def reset(self):
        self.Xh = 0.0
        self.Ih = self.nom.Ib
        self.Dh = 0.0
        self.n_interventions = 0

    # -- helpers --------------------------------------------------------
    def _predict_min(self, G, X, I, D, u_total):
        n = self.nom
        u_dev = u_total - n.ub
        s = (G, X, I, D)
        gmin = G
        steps = int(round(self.horizon / PRED_STEP))
        for _ in range(steps):
            s = rk4_step(s, u_dev, n, PRED_STEP)
            if s[0] < gmin:
                gmin = s[0]
        return gmin

    def apply(self, u_dev: float, y: float, de_f: float, ub: float) -> float:
        # Level A: clamp -----------------------------------------------
        u_total = min(max(ub + u_dev, 0.0), U_TOTAL_MAX)
        # Level B: low-glucose suspend ------------------------------------
        if self.level in ("B", "C") and y < SUSPEND_BELOW:
            u_total = 0.0
        # Level C: predictive supervisor --------------------------------
        if self.level == "C":
            n = self.nom
            # disturbance observer from the glucose equation residual
            self.Dh = max(0.0, de_f + n.p1 * (y - n.Gb) + self.Xh * y)
            if u_total > 0.0:
                if self._predict_min(y, self.Xh, self.Ih, self.Dh, u_total) < self.g_pred_min:
                    self.n_interventions += 1
                    if self._predict_min(y, self.Xh, self.Ih, self.Dh, 0.0) < self.g_pred_min:
                        u_total = 0.0
                    else:
                        lo, hi = 0.0, 1.0
                        cand = u_total
                        for _ in range(8):
                            mid = 0.5 * (lo + hi)
                            if self._predict_min(y, self.Xh, self.Ih, self.Dh, mid * cand) >= self.g_pred_min:
                                lo = mid
                            else:
                                hi = mid
                        u_total = lo * cand
            # propagate the estimator one controller period
            s = (y, self.Xh, self.Ih, self.Dh)
            u_nom_dev = u_total - n.ub
            for _ in range(int(round(TS / 1.0))):
                s = rk4_step(s, u_nom_dev, n, 1.0)
            _, self.Xh, self.Ih, _ = s
        return u_total - ub   # back to deviation form
