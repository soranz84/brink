"""Sarma's method with vertical slices (Sarma 1973; brink.sarma73)."""
import numpy as np
import pytest

from brink import sarma73
from brink.geometry import Circle, Ground, Material, Region, circle_ground_interval
from brink.lem import build_slices, morgenstern_price_solve


def _ground(c=10.0, phi=30.0, gamma=20.0, phreatic=None, mirror=False):
    surface = np.array([[0.0, 10.0], [20.0, 10.0], [40.0, 0.0], [60.0, 0.0]])
    poly = np.array([[0.0, -10.0], [60.0, -10.0], [60.0, 0.0], [40.0, 0.0],
                     [20.0, 10.0], [0.0, 10.0]])
    if mirror:
        surface = surface[::-1] * [-1, 1]
        poly = poly[::-1] * [-1, 1]
        if phreatic is not None:
            phreatic = np.asarray(phreatic)[::-1] * [-1, 1]
    return Ground(surface=surface, regions=[Region(Material("soil", gamma, c, phi), poly)],
                  base_y=-10.0, phreatic=phreatic)


CIRCLE = (32.0, 28.0, 28.5)


def _slices(g, circle=CIRCLE, n=40):
    x0, x1 = circle_ground_interval(g, Circle(*circle))
    return sarma73.build_vertical(g, np.linspace(x0, x1, n + 1), circle=circle)


@pytest.mark.parametrize("mode", ["uniform", "1973"])
def test_solution_satisfies_every_equilibrium_condition(mode):
    vs = _slices(_ground(phreatic=np.array([[0.0, 6.0], [40.0, -1.0], [60.0, -1.0]])))
    r = sarma73.solve(vs, mode)
    assert r.status == "converged"
    a, b = sarma73._shape(vs, mode)
    E, X, N, T, Mo = sarma73._march(vs, r.factor_of_safety, r.lam, a, b)
    wd = vs.wd
    assert E[-1] - wd.PW[-1] == pytest.approx(0.0, abs=1e-6 * wd.W.sum())
    assert Mo == pytest.approx(0.0, abs=1e-6 * wd.W.sum() * 60)
    # every slice: sum of forces = 0 (sliding to -x convention of brink.sarma)
    for i in range(wd.n):
        s = wd.B[i + 1] - wd.B[i]
        l = np.hypot(*s); s = s / l
        nn = np.array([-s[1], s[0]])
        f = N[i] * nn + T[i] * s + E[i] * np.array([1, 0]) + X[i] * np.array([0, 1]) \
            - E[i + 1] * np.array([1, 0]) - X[i + 1] * np.array([0, 1]) + np.array([0, -wd.W[i]]) + wd.Q[i]
        assert np.allclose(f, 0.0, atol=1e-7 * wd.W.sum())
    # the interslice shear has the prescribed shape
    assert np.allclose(X, r.lam * (a + b * E), atol=1e-9 * wd.W.sum())


def test_close_to_spencer_on_a_circle():
    """Independent check: Sarma (complete equilibrium) and Spencer (brink.lem,
    verified against the Slide manual) differ only in the interslice force
    assumption; on a simple dry slope they agree within 1 %."""
    g = _ground()
    sp = morgenstern_price_solve(build_slices(g, Circle(*CIRCLE), n_slices=40), f_kind="constant")
    for mode in ("uniform", "1973"):
        r = sarma73.solve(_slices(g), mode)
        assert np.isfinite(sp.F)
        assert r.factor_of_safety == pytest.approx(sp.F, rel=0.01)


def test_mirror_invariance():
    g, gm = _ground(), _ground(mirror=True)
    c = CIRCLE
    r1 = sarma73.solve(_slices(g, c), "uniform")
    r2 = sarma73.solve(_slices(gm, (-c[0], c[1], c[2])), "uniform")
    assert r1.factor_of_safety == pytest.approx(r2.factor_of_safety, rel=1e-9)


def test_uniform_lambda_is_reciprocal_local_factor_of_safety():
    r = sarma73.solve(_slices(_ground()), "uniform")
    FL = r.forces["F_local"][1:-1]
    assert np.allclose(FL, 1.0 / r.lam, rtol=1e-9)


def test_unknown_shape_is_refused():
    with pytest.raises(ValueError):
        sarma73.solve(_slices(_ground()), "linear")
