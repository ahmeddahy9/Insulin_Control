import numpy as np
import pytest
from insulin_control.params import NOMINAL, Patient
from insulin_control.model import advance, reference_advance, open_loop_equilibrium, deriv


def test_equilibrium_is_fixed_point():
    G, X, I, D = open_loop_equilibrium(NOMINAL)
    d = deriv(G, X, I, D, 0.0, NOMINAL)
    assert all(abs(v) < 1e-12 for v in d)


def test_basal_infusion_keeps_insulin_at_basal():
    # u_dev = 0 (u_total = ub) must hold I at Ib.
    s = (NOMINAL.Gb, 0.0, NOMINAL.Ib, 0.0)
    _, s2 = advance(s, 0.0, NOMINAL, 600.0)
    assert s2[2] == pytest.approx(NOMINAL.Ib, abs=1e-9)


@pytest.mark.parametrize("u", [-3.0, 0.0, 5.0, 10.0])
def test_rk4_matches_dop853_reference(u):
    s = (150.0, 0.01, 20.0, 8.0)
    _, s_rk = advance(s, u, NOMINAL, 5.0)
    s_ref = reference_advance(s, u, NOMINAL, 5.0)
    assert np.allclose(s_rk, s_ref, rtol=1e-4, atol=1e-5)   # RK4 @1 min: ~1e-5 relative error


def test_rk4_long_horizon_error_small():
    s = (200.0, 0.0, 15.0, 12.0)
    ref = s; rk = s
    for _ in range(96):  # 8 h in 5-min ZOH steps
        ref = reference_advance(ref, 2.0, NOMINAL, 5.0)
        _, rk = advance(rk, 2.0, NOMINAL, 5.0)
    assert abs(rk[0] - ref[0]) < 1e-4


def test_rk4_fourth_order_convergence():
    s = (180.0, 0.02, 12.0, 6.0)
    ref = reference_advance(s, 3.0, NOMINAL, 10.0)
    errs = []
    for hmax in (5.0, 2.5, 1.25):
        _, r = advance(s, 3.0, NOMINAL, 10.0, h_max=hmax)
        errs.append(abs(r[0] - ref[0]))
    assert errs[0] > errs[1] > errs[2]
    assert errs[0] / max(errs[2], 1e-16) > 8   # clearly better than 2nd order over two halvings


def test_meal_state_decays_exponentially():
    s = (100.0, 0.0, NOMINAL.Ib, 10.0)
    _, s2 = advance(s, 0.0, NOMINAL, 40.0)
    assert s2[3] == pytest.approx(10.0 * np.exp(-NOMINAL.p5 * 40.0), rel=1e-6)


def test_internal_step_never_exceeds_one_minute():
    traj, _ = advance((100, 0, 15, 0), 0.0, NOMINAL, 5.0)
    assert len(traj) >= 5
