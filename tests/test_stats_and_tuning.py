import numpy as np
import pytest
from insulin_control.stats import paired_summary
from insulin_control.tuning import tune, BOUNDS_BASE, BOUNDS_WIDE, POP, GENS, FACTORIES
from insulin_control.scenarios import t0


def test_paired_summary_detects_shift():
    rng = np.random.default_rng(0)
    b = rng.normal(10, 1, 50)
    a = b - 2 + rng.normal(0, 0.1, 50)
    s = paired_summary(a, b)
    assert s["median_diff"] == pytest.approx(-2, abs=0.1)
    assert s["wilcoxon_p"] < 1e-8 and s["ci_hi"] < 0 and s["rank_biserial"] == pytest.approx(-1.0)
    assert s["frac_a_lower"] == 1.0


def test_wilcoxon_floor_for_n50_all_one_sided():
    a = np.arange(50.0); b = a + 1.0 + np.arange(50) * 0.01
    p = paired_summary(a, b)["wilcoxon_p"]
    assert p == pytest.approx(2 / 2 ** 50, rel=1e-6)     # = 1.78e-15, same floor as the paper's p


def test_paired_summary_identical_samples():
    s = paired_summary([1, 2, 3], [1, 2, 3])
    assert s["wilcoxon_p"] == 1.0 and s["median_diff"] == 0


def test_budget_matches_paper():
    assert POP * (GENS + 1) == 1980


def test_tuning_is_reproducible_and_respects_bounds_and_budget():
    r1 = tune("PID", BOUNDS_BASE["PID"], [t0()], seed=3, maxiter=2)
    r2 = tune("PID", BOUNDS_BASE["PID"], [t0()], seed=3, maxiter=2)
    assert r1["x"] == r2["x"] and r1["J"] == r2["J"]
    for xi, (lo, hi) in zip(r1["x"], BOUNDS_BASE["PID"]):
        assert lo <= xi <= hi
    assert r1["nfev"] == POP * (2 + 1)


def test_tuning_reduces_objective_vs_random_bound_center():
    from insulin_control.tuning import mean_objective
    r = tune("Fuzzy", BOUNDS_BASE["Fuzzy"], [t0()], seed=1, maxiter=6)
    centre = FACTORIES["Fuzzy"]([(lo + hi) / 2 for lo, hi in BOUNDS_BASE["Fuzzy"]])
    assert r["J"] <= mean_objective(centre, [t0()]) + 1e-9


def test_wide_bounds_contain_base_bounds():
    for lo_hi_base, lo_hi_wide in zip(BOUNDS_BASE["Fuzzy"], BOUNDS_WIDE["Fuzzy"]):
        assert lo_hi_wide[0] <= lo_hi_base[0] and lo_hi_wide[1] >= lo_hi_base[1]
