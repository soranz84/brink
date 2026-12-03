"""Power-curve strength (Slide2 help, Power Curve: tau = a (sigma_n + d)^b + c)
solved by iterating on the base normal stress (lem._with_envelope)."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from slidevibes import Circle
from slidevibes.lem import (bishop_solve, build_slices, fellenius_solve,
                            janbu_corrected_solve, morgenstern_price_solve,
                            power_curve_secant)

sys.path.insert(0, str(Path(__file__).parent))
from test_vp03 import make_ground  # noqa: E402

CIRCLES = [Circle(35.0, 45.0, 22.0), Circle(38.0, 50.0, 27.0), Circle(30.0, 40.0, 16.0)]


def _with_power_curve(g, pc_of):
    regs = []
    for r in g.regions:
        m = r.material
        pc = pc_of(m)
        regs.append(replace(r, material=replace(m, power_curve=pc)))
    return replace(g, regions=regs)


def _solvers(circle):
    return {
        "fellenius": lambda sl: fellenius_solve(sl, circle=circle),
        "bishop": lambda sl: bishop_solve(sl, circle=circle),
        "janbu": lambda sl: janbu_corrected_solve(sl, circle),
        "spencer": lambda sl: morgenstern_price_solve(sl, "constant", circle=circle),
        "gle": lambda sl: morgenstern_price_solve(sl, "half_sine", circle=circle),
    }


def test_secant_reproduces_the_envelope():
    env = np.array([[2.0, 0.7, 1.5, 0.3]] * 4)
    sig = np.array([0.5, 3.0, 40.0, 250.0])
    c_eq, t_eq = power_curve_secant(env, sig)
    np.testing.assert_allclose(c_eq + sig * t_eq, 2.0 * (sig + 0.3) ** 0.7 + 1.5, rtol=1e-13)


def test_linear_power_curve_equals_mohr_coulomb():
    """b = 1, d = 0: tau = a sigma + c, i.e. Mohr-Coulomb with tan(phi) = a."""
    g = make_ground()
    gp = _with_power_curve(g, lambda m: (m.tan_phi, 1.0, m.c, 0.0))
    for c in CIRCLES:
        sl = build_slices(g, c, 40)
        slp = build_slices(gp, c, 40)
        assert slp.envelope is not None
        for name, solve in _solvers(c).items():
            ref, got = solve(sl), solve(slp)
            assert ref.ok and got.ok, name
            assert got.F == pytest.approx(ref.F, rel=1e-8), name


def test_nonlinear_solution_carries_the_envelope_strength():
    g = make_ground()
    gp = _with_power_curve(g, lambda m: (1.4, 0.8, 0.5 * m.c, 0.0))
    c = CIRCLES[0]
    slp = build_slices(gp, c, 40)
    for name, solve in _solvers(c).items():
        if name == "janbu":
            continue                   # corrected F is f0 x simplified; normals are the simplified ones
        sol = solve(slp)
        assert sol.ok, name
        sigma = sol.normals / slp.dl
        assert np.all(sigma > 0)
        c_eq, t_eq = power_curve_secant(slp.envelope, sigma)
        # one more linear solve at the converged stresses returns the same F
        again = solve(replace(slp, cohesion=c_eq, tan_phi=t_eq, envelope=None))
        assert again.F == pytest.approx(sol.F, rel=1e-7), name
