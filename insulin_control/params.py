"""Model parameters, controller constants and ARCHIVED reference values.

IMPORTANT (provenance)
----------------------
Values in ``NOMINAL`` / ``MC_SPREAD`` / ``MEAL_D0`` / ``FUZZY_ASSUMED`` were NOT
available in the project documents. They are ASSUMED engineering values chosen
for this reconstruction (Bergman-family magnitudes). Replace them with the
values from the original archived ``parameters.json`` and re-run to make the new
results directly comparable with the archived ones.

Values in ``ARCHIVED_*`` are copied from the paper / assessment and are the only
numbers here that come from the original project.
"""
from __future__ import annotations
from dataclasses import dataclass, replace, asdict

# --------------------------------------------------------------------------
# ASSUMED nominal patient (Bergman-family magnitudes; see note above)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Patient:
    p1: float = 0.028735   # 1/min   glucose effectiveness          (ASSUMED)
    p2: float = 0.028344   # 1/min   remote insulin decay           (ASSUMED)
    p3: float = 2.0e-5     # 1/min^2 per mU/L insulin sensitivity   (ASSUMED, calibrated: see docs)
    p4: float = 0.2659     # 1/min   plasma insulin clearance       (ASSUMED)
    p5: float = 0.05       # 1/min   meal appearance decay          (ASSUMED)
    Gb: float = 80.0       # mg/dL   basal glucose  (stated: Gb=80)
    Ib: float = 15.0       # mU/L    basal insulin                  (ASSUMED)

    @property
    def ub(self) -> float:
        """Patient-specific basal infusion u_b = p4 * Ib  (mU/L/min)."""
        return self.p4 * self.Ib

    def scaled(self, **mult) -> "Patient":
        return replace(self, **{k: getattr(self, k) * v for k, v in mult.items()})

NOMINAL = Patient()

# Monte-Carlo patient variation: lognormal multipliers (ASSUMED spreads)
MC_SPREAD = dict(p1=0.20, p2=0.20, p3=0.25, p4=0.15, p5=0.15, Ib=0.15)

# Controller / simulation constants (STATED in the paper)
TS = 5.0               # controller sampling [min]
H_MAX = 1.0            # maximum internal RK4 step [min]
TF_DERIV = 10.0        # derivative filter time constant [min]
U_TOTAL_MAX = 14.0     # mU/L/min  total infusion cap
TARGET = 100.0         # mg/dL     simulation target (design choice)
G_LOW, G_HIGH = 70.0, 180.0
SUSPEND_BELOW = 70.0   # Level B threshold
OBJ_M = 100.0          # safety penalty weight
OBJ_GC = 80.0          # primary G_c  [mg/dL]

# Scenario constants (ASSUMED)
MEAL_D0 = 12.0         # mg/dL/min   meal appearance jump (ASSUMED; open-loop peak ~200 mg/dL)
T0_HORIZON = 480.0     # min

# Fuzzy design constants. S_e_neg is NOT tuned; value is ASSUMED.
FUZZY_ASSUMED = dict(S_e_neg=30.0)
FUZZY_GRID = 1201

# --------------------------------------------------------------------------
# ARCHIVED values (from the research paper / assessment) -- reference only
# --------------------------------------------------------------------------
ARCHIVED_PID = dict(Kp=1.23752, Ki=1.1578e-7, Kd=50.5525)
ARCHIVED_FUZZY = dict(S_e_pos=83.7373, S_de=2.7850, S_u_pos=12.6000)

ARCHIVED_RESULTS = {
    "clean_mc_n50": {
        "PID":   dict(median_MAE=11.06, median_du_rms=0.888, tir=93.50, below70="0/50"),
        "Fuzzy": dict(median_MAE=13.14, median_du_rms=0.753, tir=93.25, below70="0/50"),
    },
    "noise_n10": {
        "PID":   dict(median_MAE=34.84, worst_gmin=42.23, below70="6/10", median_du_rms=6.504),
        "Fuzzy": dict(median_MAE=19.64, worst_gmin=78.08, below70="0/10", median_du_rms=2.884),
    },
    "noise_aware": {
        "PID_noise_free":   dict(noise_MAE=34.84, clean_MC_MAE=11.06),
        "PID_noise_aware":  dict(noise_MAE=15.10, clean_MC_MAE=12.15),
        "Fuzzy_noise_free": dict(noise_MAE=19.64, clean_MC_MAE=13.14),
        "Fuzzy_noise_aware": dict(noise_MAE=17.48, clean_MC_MAE=13.81),
    },
}
