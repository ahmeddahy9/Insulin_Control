import numpy as np
import pytest
from insulin_control.controllers import (PID, PIDParams, FuzzyPD, FuzzyParams, DerivativeFilter,
                                         memberships, RULES, _MU_OUT, _Y, CENTERS)
from insulin_control.params import ARCHIVED_FUZZY, NOMINAL, TS, TF_DERIV


def test_membership_partition_of_unity():
    for x in np.linspace(-1, 1, 101):
        assert memberships(x).sum() == pytest.approx(1.0)


def test_output_grid_size():
    assert len(_Y) == 1201 and _MU_OUT.shape == (5, 1201)


def test_rule_base_shape_and_monotonic():
    assert RULES.shape == (5, 5)
    assert (np.diff(RULES, axis=0) >= 0).all() and (np.diff(RULES, axis=1) >= 0).all()
    assert RULES[0, 0] == 0 and RULES[4, 4] == 4 and RULES[2, 2] == 2


def test_fuzzy_zero_at_zero_and_antisymmetric_core():
    f = FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY, S_e_neg=ARCHIVED_FUZZY["S_e_pos"]))
    assert f.infer(0.0, 0.0) == pytest.approx(0.0, abs=1e-9)
    for e, d in [(0.3, 0.1), (0.8, -0.4), (0.5, 0.5)]:
        assert f.infer(e, d) == pytest.approx(-f.infer(-e, -d), abs=1e-9)


def test_fuzzy_output_in_range_and_monotonic_in_error():
    f = FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))
    vals = [f.infer(x, 0.0) for x in np.linspace(-1, 1, 41)]
    assert min(vals) >= -1 - 1e-9 and max(vals) <= 1 + 1e-9
    assert all(b >= a - 1e-9 for a, b in zip(vals, vals[1:]))


def test_fuzzy_matches_bruteforce_mamdani():
    """Cross-check the fast implementation against a naive 25-rule min/max/centroid."""
    f = FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))
    rng = np.random.default_rng(0)
    for _ in range(50):
        e, d = rng.uniform(-1, 1, 2)
        me, md = memberships(e), memberships(d)
        agg = np.zeros_like(_Y)
        for i in range(5):
            for j in range(5):
                w = min(me[i], md[j])
                agg = np.maximum(agg, np.minimum(w, _MU_OUT[RULES[i, j]]))
        ref = (_Y * agg).sum() / agg.sum()
        assert f.infer(e, d) == pytest.approx(ref, abs=1e-12)


def test_fuzzy_negative_command_limited_by_basal():
    f = FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))
    u = f.compute(-1e3, -1e3, NOMINAL.ub)
    assert u >= -NOMINAL.ub - 1e-9 and u < 0
    up = f.compute(1e3, 1e3, NOMINAL.ub)
    assert up <= ARCHIVED_FUZZY["S_u_pos"] + 1e-9 and up > 0


def test_derivative_filter_step_response():
    d = DerivativeFilter()
    out = [d.update(0.0)]
    for k in range(1, 60):
        out.append(d.update(float(k) * TS * 1.0))      # ramp of 1 mg/dL/min
    assert out[-1] == pytest.approx(1.0, abs=1e-2)
    a = np.exp(-TS / TF_DERIV)
    assert out[1] == pytest.approx((1 - a) * 1.0, rel=1e-9)


def test_pid_proportional_and_derivative_terms():
    c = PID(PIDParams(2.0, 0.0, 10.0))
    assert c.compute(5.0, 0.2, NOMINAL.ub) == pytest.approx(2.0 * 5 + 10.0 * 0.2)


def test_pid_integral_accumulates_and_antiwindup_freezes():
    c = PID(PIDParams(0.0, 1.0, 0.0))
    u = c.compute(10.0, 0.0, 1.0); c.commit(u)
    assert c.integ == pytest.approx(10.0 * TS)
    # saturated command that would push further -> integral frozen
    u = c.compute(10.0, 0.0, 1.0); c.commit(u - 5.0)
    assert c.integ == pytest.approx(10.0 * TS)
    # upper saturation but error of opposite sign -> integral is allowed to unwind
    u = c.compute(-10.0, 0.0, 1.0); c.commit(u - 5.0)
    assert c.integ == pytest.approx(10.0 * TS + (-10.0) * TS)
    # lower saturation with a negative error pushes further -> frozen
    before = c.integ
    u = c.compute(-10.0, 0.0, 1.0); c.commit(u + 5.0)
    assert c.integ == pytest.approx(before)


def test_optional_scikit_fuzzy_crosscheck():
    skfuzzy = pytest.importorskip("skfuzzy")
    from skfuzzy import control as ctrl
    f = FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY))
    # centroid of a clipped triangle via skfuzzy.defuzz equals our centroid
    w = np.array([0.0, 0.3, 0.7, 0.0, 0.0])
    agg = np.max(np.minimum(w[:, None], _MU_OUT), axis=0)
    assert skfuzzy.defuzz(_Y, agg, "centroid") == pytest.approx((_Y * agg).sum() / agg.sum(), abs=1e-9)
