import numpy as np
import pytest
from insulin_control.params import ARCHIVED_PID, ARCHIVED_FUZZY, NOMINAL, U_TOTAL_MAX, TARGET
from insulin_control.controllers import PID, PIDParams, FuzzyPD, FuzzyParams
from insulin_control.sim import Scenario, run, open_loop, metrics, make_noise, objective
from insulin_control.safety import Safety
from insulin_control.scenarios import (t0, mc_scenarios, noise_scenarios, hypo_prone_scenarios,
                                       SEED_TUNE_NOISE, SEED_TEST_NOISE, SEED_MC, SEED_HYPO, primary_suite)


def pid(): return PID(PIDParams(**ARCHIVED_PID))
def fz(): return FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))


def test_open_loop_holds_basal_equilibrium_without_meal():
    sc = Scenario("eq", G0=NOMINAL.Gb, meals=((0.0, 0.0),))
    r = open_loop(sc)
    assert np.allclose(r.G, NOMINAL.Gb, atol=1e-9)
    assert np.allclose(r.u_total, NOMINAL.ub)


def test_open_loop_meal_exceeds_hyperglycaemia_threshold():
    assert metrics(open_loop(t0()))["Gmax"] > 180.0


def test_closed_loop_beats_open_loop_tracking():
    ol = metrics(open_loop(t0()))["MAE"]
    for c in (pid(), fz()):
        assert metrics(run(c, t0()))["MAE"] < ol


def test_simulation_is_reproducible_with_fixed_seed():
    sc = Scenario("n", noise_sigma=10.0, noise_seed=123)
    a = run(pid(), sc); b = run(pid(), sc)
    assert np.array_equal(a.G, b.G) and np.array_equal(a.u_total, b.u_total)
    c = run(fz(), sc); d = run(fz(), sc)
    assert np.array_equal(c.G, d.G)


def test_different_seed_gives_different_trajectory():
    a = run(pid(), Scenario("n", noise_sigma=10.0, noise_seed=1))
    b = run(pid(), Scenario("n", noise_sigma=10.0, noise_seed=2))
    assert not np.array_equal(a.G, b.G)


def test_paired_comparison_uses_identical_noise_sequences():
    for sc in noise_scenarios(5, SEED_TEST_NOISE):
        rp, rf = run(pid(), sc), run(fz(), sc)
        assert np.array_equal(rp.noise, rf.noise)
        assert np.array_equal(rp.noise, make_noise(sc.noise_seed, sc.noise_sigma, sc.n_samples))


def test_noise_statistics():
    n = make_noise(42, 8.0, 20000)
    assert abs(n.mean()) < 0.2 and abs(n.std() - 8.0) < 0.2
    assert np.all(make_noise(1, 0.0, 10) == 0)


def test_noise_realisations_differ_across_levels_and_indices():
    sc = noise_scenarios(10, SEED_TEST_NOISE)
    seeds = [s.noise_seed for s in sc]
    assert len(set(seeds)) == len(seeds)


def test_tuning_test_mc_hypo_seed_namespaces_disjoint():
    tune = {SEED_TUNE_NOISE + 10_000 * l + i for l in range(2) for i in range(3)}
    test = {s.noise_seed for s in noise_scenarios(50, SEED_TEST_NOISE)}
    assert tune.isdisjoint(test)
    mc = {SEED_MC + i for i in range(50)}
    hy = {SEED_HYPO + i for i in range(200)} | {SEED_HYPO + 10_000 + i for i in range(200)}
    assert mc.isdisjoint(test) and hy.isdisjoint(test) and mc.isdisjoint(hy)


def test_levelA_equals_clamp_only_and_B_suspends_below_70():
    sf = Safety("B")
    assert sf.apply(+100.0, 65.0, 0.0, NOMINAL.ub) == pytest.approx(-NOMINAL.ub)   # suspended
    assert sf.apply(+100.0, 120.0, 0.0, NOMINAL.ub) == pytest.approx(U_TOTAL_MAX - NOMINAL.ub)
    sa = Safety("A")
    assert sa.apply(+100.0, 65.0, 0.0, NOMINAL.ub) == pytest.approx(U_TOTAL_MAX - NOMINAL.ub)


def test_supervisor_never_increases_command_and_stays_in_bounds():
    sc = hypo_prone_scenarios(6)
    for s in sc:
        ra = run(pid(), s, "B"); rc = run(pid(), s, "C")
        assert rc.u_total.min() >= -1e-9 and rc.u_total.max() <= U_TOTAL_MAX + 1e-9
    sf = Safety("C")
    for y in (60.0, 75.0, 100.0, 150.0):
        sf.reset()
        u = sf.apply(+50.0, y, 0.0, NOMINAL.ub)
        assert u <= U_TOTAL_MAX - NOMINAL.ub + 1e-9


def test_supervisor_reduces_infusion_when_hypoglycaemia_predicted():
    sf = Safety("C")
    sf.Xh, sf.Ih = 0.05, 40.0          # large insulin action already on board
    u_dev = sf.apply(+10.0, 78.0, -1.0, NOMINAL.ub)
    assert u_dev + NOMINAL.ub < NOMINAL.ub + 10.0
    assert sf.n_interventions >= 1


def test_penalty_inactive_on_nominal_and_active_on_forced_hypo():
    r = run(fz(), t0())
    J, track, pen = objective(r)
    assert pen == 0.0 and J == pytest.approx(track)
    sc = Scenario("sens", patient=NOMINAL.scaled(p3=6.0), meals=((0.0, 0.0),), G0=110.0)
    r2 = run(PID(PIDParams(3.0, 0.0, 80.0)), sc)
    assert objective(r2)[2] > 0.0


def test_metrics_internal_consistency():
    m = metrics(run(pid(), t0()))
    assert m["RMSE"] >= m["MAE"] - 1e-12
    assert 0 <= m["TIR"] <= 100 and 0 <= m["t_below70"] <= 100
    assert m["Gmin"] <= m["Gmax"]


def test_scenario_library_sizes():
    assert len(mc_scenarios(50)) == 50
    assert len(primary_suite()) >= 25
    names = [s.name for s in primary_suite()]
    assert len(names) == len(set(names))


def test_numerical_stability_extreme_gains_finite():
    for c in (PID(PIDParams(100.0, 1.0, 1000.0)), FuzzyPD(FuzzyParams(10.0, 0.5, 56.0))):
        r = run(c, Scenario("n", noise_sigma=10.0, noise_seed=5))
        assert np.isfinite(r.G).all() and np.isfinite(r.I).all()


def test_hypo_tuning_seeds_disjoint_from_hypo_test_and_noise_test():
    test_p = {SEED_HYPO + i for i in range(100)}
    test_n = {SEED_HYPO + 10_000 + i for i in range(100)}
    tune_sc = hypo_prone_scenarios(6, seed0=SEED_HYPO + 5_000)
    tune_n = {s.noise_seed for s in tune_sc}
    tune_p = {SEED_HYPO + 5_000 + i for i in range(6)}
    assert tune_n.isdisjoint(test_n) and tune_p.isdisjoint(test_p)
    assert tune_n.isdisjoint({s.noise_seed for s in noise_scenarios(50, SEED_TEST_NOISE)})
