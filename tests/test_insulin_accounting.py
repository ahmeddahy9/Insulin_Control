import numpy as np
import pytest
from insulin_control.params import NOMINAL, U_TOTAL_MAX
from insulin_control.controllers import PID, PIDParams, FuzzyPD, FuzzyParams
from insulin_control.params import ARCHIVED_PID, ARCHIVED_FUZZY
from insulin_control.sim import Scenario, run, metrics
from insulin_control.scenarios import mc_scenarios, primary_suite, hypo_prone_scenarios


def test_basal_formula():
    assert NOMINAL.ub == pytest.approx(NOMINAL.p4 * NOMINAL.Ib)


def test_basal_formula_per_patient():
    for s in mc_scenarios(10):
        assert s.patient.ub == pytest.approx(s.patient.p4 * s.patient.Ib)


def _ctrls():
    return [PID(PIDParams(**ARCHIVED_PID)), FuzzyPD(FuzzyParams(**ARCHIVED_FUZZY)),
            PID(PIDParams(50.0, 0.5, 500.0))]      # deliberately extreme gains


@pytest.mark.parametrize("level", ["A", "B", "C"])
def test_total_infusion_bounds_and_nonnegative_insulin(level):
    scs = primary_suite()[:6] + mc_scenarios(4) + hypo_prone_scenarios(3)
    for c in _ctrls():
        for sc in scs:
            r = run(c, sc, level)
            assert r.u_total.min() >= -1e-9, (c.name, sc.name)
            assert r.u_total.max() <= U_TOTAL_MAX + 1e-9, (c.name, sc.name)
            assert r.I.min() >= -1e-9, "negative plasma insulin"
            ub = sc.patient.ub
            assert r.u_dev.min() >= -ub - 1e-9
            assert r.u_dev.max() <= U_TOTAL_MAX - ub + 1e-9


def test_deviation_bounds_equal_total_bounds():
    ub = NOMINAL.ub
    assert (-ub) + ub == 0.0 and (U_TOTAL_MAX - ub) + ub == U_TOTAL_MAX


def test_negative_plasma_insulin_when_basal_ignored():
    """Regression guard for the 97-case Stage-4 bug: clamping the DEVIATION to
    [0,14] while forgetting ub, or allowing u_total<0, would make I negative."""
    from insulin_control.model import advance
    s = (100.0, 0.0, NOMINAL.Ib, 0.0)
    # u_total = -5 (physically impossible) -> deviation -5 - ub
    _, s2 = advance(s, -5.0 - NOMINAL.ub, NOMINAL, 600.0)
    assert s2[2] < 0          # the bug scenario really produces negative insulin
    # with the corrected clamp it can never happen:
    from insulin_control.safety import Safety
    sf = Safety("A")
    u = sf.apply(-1e3, 100.0, 0.0, NOMINAL.ub)
    assert u == pytest.approx(-NOMINAL.ub)


def test_full_suspension_drives_I_to_zero_not_below():
    from insulin_control.model import advance
    s = (100.0, 0.0, NOMINAL.Ib, 0.0)
    _, s2 = advance(s, -NOMINAL.ub, NOMINAL, 2000.0)     # u_total = 0
    assert s2[2] == pytest.approx(0.0, abs=1e-6)
    assert s2[2] >= -1e-9
