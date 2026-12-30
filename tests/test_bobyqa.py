"""brink.bobyqa (10 Dec 2026): bound-constrained derivative-free minimisation."""
import numpy as np

from brink.bobyqa import _trust_step, bobyqa


def rosen(x):
    return float(np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (1 - x[:-1]) ** 2))


def test_rosenbrock_unconstrained_minimum():
    for n in (2, 5):
        r = bobyqa(rosen, -1.2 * np.ones(n), -5 * np.ones(n), 5 * np.ones(n), 0.5, 1e-8,
                   maxfun=5000)
        assert r.message == "rhoend reached"
        assert np.abs(r.x - 1).max() < 1e-6
        assert r.f < 1e-10


def test_bounds_respected_and_active_bound_found():
    # min (x - c)^2 + 0.3 x0 x1 in [-1, 1]^4: the minimum lies on the bounds
    # x0 = 1, x1 = -1, x3 = 1 (KKT: the gradients there point outward) and
    # at x2 = 0.5 inside
    c = np.array([2.0, -3.0, 0.5, 4.0])
    f = lambda x: float(np.sum((x - c) ** 2) + 0.3 * x[0] * x[1])
    r = bobyqa(f, np.zeros(4), -np.ones(4), np.ones(4), 0.4, 1e-8)
    assert np.allclose(r.x, [1.0, -1.0, 0.5, 1.0], atol=1e-6)
    assert np.all(r.x >= -1) and np.all(r.x <= 1)


def test_inadmissible_points_are_skipped():
    # f is None where x0 + x1 > 1.5: the constrained minimum of Rosenbrock
    # lies on that line; the result must be admissible and better than x0
    g = lambda x: None if x[0] + x[1] > 1.5 else rosen(x)
    r = bobyqa(g, np.array([-1.2, 1.0]), -5 * np.ones(2), 5 * np.ones(2), 0.5, 1e-8,
               maxfun=3000)
    assert r.x.sum() <= 1.5 + 1e-12
    assert r.f < 0.05


def test_inadmissible_start():
    r = bobyqa(lambda x: None, np.zeros(2), -np.ones(2), np.ones(2), 0.1)
    assert r.f is None


def test_deterministic():
    a = bobyqa(rosen, np.array([-1.2, 1.0, 0.5]), -5 * np.ones(3), 5 * np.ones(3), 0.5, 1e-6)
    b = bobyqa(rosen, np.array([-1.2, 1.0, 0.5]), -5 * np.ones(3), 5 * np.ones(3), 0.5, 1e-6)
    assert a.nfev == b.nfev and np.array_equal(a.x, b.x)


def test_trust_step_newton_inside_and_on_boundary():
    G = np.diag([2.0, 4.0])
    g = np.array([-2.0, -4.0])          # Newton step (1, 1)
    d = _trust_step(g, G, 10.0, -np.ones(2) * 10, np.ones(2) * 10)
    assert np.allclose(d, [1.0, 1.0])
    d = _trust_step(g, G, 0.5, -np.ones(2) * 10, np.ones(2) * 10)
    assert abs(np.linalg.norm(d) - 0.5) < 1e-12
    d = _trust_step(g, G, 10.0, -np.ones(2), np.array([0.3, 10.0]))
    assert abs(d[0] - 0.3) < 1e-12 and abs(d[1] - 1.0) < 1e-9


def test_bobyqa_surface_and_refinement():
    """brink.pathsearch.bobyqa_surface / refine_bobyqa on the ground of
    test_noncircular_search with a stand-in objective (distance to a
    parabola): F decreases, the ends stay on the ground, refinement adds
    vertices and does not worsen F."""
    from brink.geometry import PolylineSurface
    from brink.pathsearch import bobyqa_surface, refine_bobyqa
    from tests.test_noncircular_search import G
    xs = np.linspace(12.0, 50.0, 300)

    def fs(s):
        P = s.points
        if np.any(P[1:-1, 1] > G.y_top(P[1:-1, 0]) + 1e-9):
            return None
        target = 4.0 + 6.0 * ((xs - 31.0) / 19.0) ** 2
        return float(np.mean((s.y_lower(xs) - target) ** 2) + 0.01 * (P[0, 0] - 10) ** 2)
    y = lambda x: float(G.y_top(np.array([x]))[0])
    s0 = PolylineSurface(np.array([[12.0, y(12.0)], [25.0, 6.0], [40.0, 6.0], [52.0, y(52.0)]]))
    f0 = fs(s0)
    s1, f1, r = bobyqa_surface(s0, fs, G, rhobeg=1.0, rhoend=1e-4, maxfun=2000, f0=f0)
    assert f1 < 0.5 * f0
    P = s1.points
    assert abs(P[0, 1] - y(P[0, 0])) < 1e-9 and abs(P[-1, 1] - y(P[-1, 0])) < 1e-9
    assert np.all(np.diff(P[:, 0]) > 0)
    s2, f2 = refine_bobyqa(s1, f1, fs, G, refine=2)
    assert f2 <= f1 and len(s2.points) >= len(s1.points)


def test_failed_svd_does_not_stop_the_minimisation(monkeypatch):
    """LAPACK may report "SVD did not converge" for a finite matrix (#084
    cz-0, 29 Dec 2026): the model is then linear for that step."""
    def fail(*a, **k):
        raise np.linalg.LinAlgError("SVD did not converge")
    monkeypatch.setattr(np.linalg, "pinv", fail)
    monkeypatch.setattr(np.linalg, "inv", fail)
    r = bobyqa(rosen, np.array([-1.2, 1.0]), -5 * np.ones(2), 5 * np.ones(2), 0.5, 1e-4, maxfun=300)
    assert np.isfinite(r.f) and r.f < rosen(np.array([-1.2, 1.0]))
