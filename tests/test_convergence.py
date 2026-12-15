"""Spencer/GLE solution independent of the solver's scan order, and the
equilibrium-curve check of a solution (13 Dec 2026, #085).

* lambda at a given F does not depend on the warm start
  (lem.MP_LAMBDA_FROM_ZERO, _kernels.LAMBDA_SCAN_CONTINUE);
* the factor of safety does not depend on where the F scan points lie
  (lem.mp_scan_variant shifts and refines them);
* brink.convergence: the moment and force equilibrium curves F(lambda) of a
  clean solution cross once, at the solution; the crossing count of sampled
  curves (touching curves count as two crossings, gaps are reported).
"""
from __future__ import annotations

import numpy as np
import pytest

from brink import Circle, Ground, Material, Region
from brink import lem
from brink.convergence import count_crossings, crossover_check
from brink.lem import build_slices, morgenstern_price_solve, mp_scan_variant


def _case():
    surf = np.array([(0.0, 10.0), (20.0, 10.0), (40.0, 0.0), (80.0, 0.0)])
    poly = np.vstack([surf, [(80.0, -15.0), (0.0, -15.0)]])
    g = Ground(surf, [Region(Material("s", 20.0, 10.0, 30.0), poly)], base_y=-15.0,
               phreatic=np.array([(0.0, 6.0), (80.0, -1.0)]), gamma_w=9.81)
    c = Circle(30.0, 25.0, 27.0)
    return g, c, build_slices(g, c, n_slices=40)


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_lambda_does_not_depend_on_the_warm_start(kind):
    g, c, sl = _case()
    sol = morgenstern_price_solve(sl, kind, circle=c, kh=0.1)
    arrays, f, lam = sol.mp_state
    for F in (0.8 * sol.F, sol.F, 1.3 * sol.F):
        ref = lem._solve_lambda(arrays, F, f, lam_hint=0.0)
        for hint in (-2.0, -0.7, 0.4, 1.5):
            got = lem._solve_lambda(arrays, F, f, lam_hint=hint)
            assert got == ref or (np.isnan(got) and np.isnan(ref))


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_factor_of_safety_does_not_depend_on_the_scan(kind):
    g, c, sl = _case()
    ref = morgenstern_price_solve(sl, kind, circle=c, kh=0.1).F
    for variant in (("shift", 0.13), ("shift", 0.5), ("shift", 0.87), ("fine", 3)):
        with mp_scan_variant(variant):
            assert morgenstern_price_solve(sl, kind, circle=c, kh=0.1).F == pytest.approx(ref, rel=1e-9)
    assert lem._MP_SCAN == "normal"


def test_scan_variant_rejects_nonsense():
    with pytest.raises(ValueError):
        mp_scan_variant(("shift", 1.5))
    with pytest.raises(ValueError):
        mp_scan_variant("coarse")


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_clean_solution_crosses_once(kind):
    g, c, sl = _case()
    sol = morgenstern_price_solve(sl, kind, circle=c, kh=0.1)
    chk = crossover_check(sol)
    assert chk is not None
    assert chk.crossings == 1 and chk.gaps == 0 and not chk.ambiguous
    assert chk.message() is None
    i = len(chk.lams) // 2
    assert chk.lams[i] == pytest.approx(chk.lam) and chk.Fm[i] == chk.Ff[i] == sol.F
    # on a circle moment equilibrium hardly depends on lambda, force
    # equilibrium does (GeoStudio, Stability Modeling, sec. 2.6.1)
    fm = np.array(chk.Fm, float)
    ff = np.array(chk.Ff, float)
    assert np.ptp(fm) < np.ptp(ff)
    # every point of each curve is a root of its own equation
    arrays, f, _ = sol.mp_state
    scale = float(np.sum(np.abs(arrays["W"])))
    for lam, a, b in zip(chk.lams[::10], chk.Fm[::10], chk.Ff[::10]):
        assert abs(lem._march_flat(arrays, a, lam, f)[0]) < 1e-6 * scale
        assert abs(lem._E_of(arrays, b, lam, f)) < 1e-6 * scale


def test_lambda_limit_rejects_steep_roots(monkeypatch):
    """A root whose |lambda| exceeds lem.MP_LAMBDA_MAX is rejected with
    status lambda_outside_range.  The default is no limit (15 Dec 2026:
    published-matching circles with reinforcement have |lambda| up to 5.9).
    Here the limit is set below the solution's own lambda."""
    g, c, sl = _case()
    sol = morgenstern_price_solve(sl, "constant", circle=c, kh=0.1)
    lam = sol.mp_state[2]
    assert lem.MP_LAMBDA_MAX is None
    monkeypatch.setattr(lem, "MP_LAMBDA_MAX", 0.5 * abs(lam))
    s2 = morgenstern_price_solve(sl, "constant", circle=c, kh=0.1)
    assert not s2.ok and s2.status is lem.SolveStatus.MP_LAMBDA_RANGE
    monkeypatch.setattr(lem, "MP_LAMBDA_MAX", None)
    assert morgenstern_price_solve(sl, "constant", circle=c, kh=0.1).F == sol.F


def test_failed_solution_has_no_curves():
    sol = lem.Solution.fail(lem.SolveStatus.NO_ROOT_IN_RANGE)
    assert crossover_check(sol) is None


def test_count_crossings():
    # one crossing at the solution (index 2)
    assert count_crossings([1.0, 1.1, 1.2, 1.3, 1.4], [1.2, 1.15, 1.2, 1.25, 1.3], 2) == (1, 0)
    # touching at the solution: counted as two
    assert count_crossings([1.0, 1.1, 1.2, 1.3], [1.1, 1.15, 1.2, 1.35], 2) == (2, 0)
    # a second crossing nearby (#085-like)
    assert count_crossings([1.0, 1.1, 1.2, 1.3, 1.4], [0.95, 1.12, 1.2, 1.27, 1.38], 2) == (2, 0)
    # gaps
    assert count_crossings([1.0, None, 1.2, 1.3], [1.1, 1.0, 1.2, 1.25], 2) == (1, 1)
