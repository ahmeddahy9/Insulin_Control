"""Four-state Extended Bergman Minimal Model (EBMM).

    dG/dt = -p1 (G - Gb) - X G + D
    dX/dt = -p2 X + p3 (I - Ib)
    dI/dt = -p4 (I - Ib) + u_total - u_b      (u_b = p4*Ib  => basal-consistent)
    dD/dt = -p5 D

Insulin accounting
------------------
The plasma-insulin equation of the paper is dI/dt = -p4 (I - Ib) + u where ``u``
is the DEVIATION from basal. The physical total infusion is
``u_total = u_b + u`` with ``u_b = p4 * Ib``; hence ``u_total >= 0`` implies
``I >= 0`` for all time (checked in the tests).
"""
from __future__ import annotations
import math
from typing import Tuple
import numpy as np
from scipy.integrate import solve_ivp
from .params import Patient, H_MAX

State = Tuple[float, float, float, float]


def deriv(G: float, X: float, I: float, D: float, u: float, p: Patient):
    return (
        -p.p1 * (G - p.Gb) - X * G + D,
        -p.p2 * X + p.p3 * (I - p.Ib),
        -p.p4 * (I - p.Ib) + u,
        -p.p5 * D,
    )


def rk4_step(s: State, u: float, p: Patient, h: float) -> State:
    G, X, I, D = s
    k1 = deriv(G, X, I, D, u, p)
    k2 = deriv(G + .5*h*k1[0], X + .5*h*k1[1], I + .5*h*k1[2], D + .5*h*k1[3], u, p)
    k3 = deriv(G + .5*h*k2[0], X + .5*h*k2[1], I + .5*h*k2[2], D + .5*h*k2[3], u, p)
    k4 = deriv(G + h*k3[0], X + h*k3[1], I + h*k3[2], D + h*k3[3], u, p)
    c = h / 6.0
    return (G + c*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]),
            X + c*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1]),
            I + c*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2]),
            D + c*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3]))


def advance(s: State, u_dev: float, p: Patient, T: float, h_max: float = H_MAX):
    """Integrate T minutes with zero-order-hold deviation input ``u_dev``.

    Returns list of states at each internal step (excluding the initial one)
    and the final state.
    """
    n = max(1, int(math.ceil(T / h_max - 1e-12)))
    h = T / n
    traj = []
    for _ in range(n):
        s = rk4_step(s, u_dev, p, h)
        traj.append(s)
    return traj, s


def reference_advance(s: State, u_dev: float, p: Patient, T: float) -> State:
    """High-accuracy DOP853 reference for numerical-convergence tests."""
    def f(_t, y):
        return deriv(y[0], y[1], y[2], y[3], u_dev, p)
    sol = solve_ivp(f, (0.0, T), list(s), method="DOP853", rtol=1e-10, atol=1e-10)
    return tuple(sol.y[:, -1])  # type: ignore[return-value]


def open_loop_equilibrium(p: Patient) -> State:
    """Equilibrium for u_dev=0, D=0 : (Gb, 0, Ib, 0)."""
    return (p.Gb, 0.0, p.Ib, 0.0)
