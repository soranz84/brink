"""Particle swarm search (brink.pso, 10 Dec 2026)."""
import numpy as np

from brink.geometry import Ground, Material, Region
from brink.gridsearch import within_slope_limits
from brink.lem import surface_ground_interval
from brink.pathsearch import max_concave_angle
from brink.pso import PsoSpec, decode, pso_search

SURF = np.array([[0.0, 10.0], [20.0, 10.0], [40.0, 20.0], [70.0, 20.0]])
POLY = np.array([[0, -5], [70, -5], [70, 20], [40, 20], [20, 10], [0, 10]], float)
G = Ground(surface=SURF, regions=[Region(Material("s", 18.0, 10.0, 30.0), POLY)], base_y=-5.0)
LIMS = ((0.0, 70.0),)
XS = np.linspace(12.0, 52.0, 200)


def _target(s):
    """Stand-in objective: mean squared distance to a convex bowl through
    (12, 10) and (52, 20) with its lowest point near y = 2."""
    t = (XS - 12.0) / 40.0
    target = 10.0 + 10.0 * t - 28.0 * t * (1.0 - t)
    return float(np.mean((s.y_lower(XS) - target) ** 2)) + 1.0


def test_decoded_surfaces_are_admissible():
    """Every feasible particle gives a surface with its ends on the ground
    within the slope limits, its inner vertices below the ground and above
    the model bottom; with Convex Surfaces Only every surface is convex."""
    rng = np.random.default_rng(3)
    for convex in (False, True):
        n_ok = 0
        for _ in range(500):
            P = decode(rng.random(8), G, LIMS, convex)
            if P is None:
                continue
            n_ok += 1
            assert len(P) == 8 and np.all(np.diff(P[:, 0]) > 0)
            np.testing.assert_allclose(P[[0, -1], 1], G.y_top(P[[0, -1], 0]), atol=1e-9)
            assert np.all(P[1:-1, 1] < G.y_top(P[1:-1, 0])) and np.all(P[:, 1] >= G.base_y - 1e-9)
            assert within_slope_limits((P[0, 0], P[-1, 0]), LIMS)
            if convex:
                assert max_concave_angle(P) < 1e-6
        assert n_ok > 100


def test_two_sets_of_limits_put_one_end_in_each():
    lims = ((0.0, 15.0), (45.0, 70.0))
    rng = np.random.default_rng(4)
    for _ in range(200):
        P = decode(rng.random(6), G, lims, False)
        if P is not None:
            assert 0.0 <= P[0, 0] <= 15.0 and 45.0 <= P[-1, 0] <= 70.0


def test_swarm_finds_the_minimum_and_is_reproducible():
    """Unimodal and multimodal swarms both approach the bowl (the objective's
    minimum is 1); the same seed gives the same result; records are sorted
    and the best history never rises."""
    for unimodal in (True, False):
        spec = PsoSpec(n_vertices=8, n_particles=30, max_iter=150, n_init=200, convex=True,
                       unimodal=unimodal)
        rec, st = pso_search(_target, G, spec, LIMS, np.random.default_rng(11))
        assert rec[0][1] < 1.6
        assert all(a[1] <= b[1] for a, b in zip(rec, rec[1:]))
        h = st["best_history"]
        assert all(b <= a for a, b in zip(h, h[1:]))
        assert surface_ground_interval(G, rec[0][0]) is not None
        rec2, _ = pso_search(_target, G, spec, LIMS, np.random.default_rng(11))
        assert rec2[0][1] == rec[0][1]


def test_swarm_improves_on_its_initial_population():
    spec = PsoSpec(n_vertices=6, n_particles=20, max_iter=80, n_init=40)
    _, st = pso_search(_target, G, spec, LIMS, np.random.default_rng(2))
    assert st["best_history"][-1] < st["best_history"][0]


def test_free_x_encoding_irregular_spacing_and_convexity():
    """free_x (10 Dec 2026): the n - 1 extra coordinates set the segment
    widths; spacing is irregular, x increases, the ends stay on the ground
    and convex surfaces stay convex and close on their right end."""
    spec = PsoSpec(n_vertices=8, convex=True)
    assert spec.dim == 15 and PsoSpec(n_vertices=8, free_x=False).dim == 8
    rng = np.random.default_rng(11)
    n_ok, irregular = 0, 0
    for _ in range(500):
        P = decode(rng.random(15), G, LIMS, True, 8)
        if P is None:
            continue
        n_ok += 1
        dx = np.diff(P[:, 0])
        assert len(P) == 8 and np.all(dx > 0)
        assert dx.max() / dx.min() <= (1.0 + 0.1) / 0.1 + 1e-9
        irregular += dx.max() / dx.min() > 1.5
        np.testing.assert_allclose(P[[0, -1], 1], G.y_top(P[[0, -1], 0]), atol=1e-9)
        assert max_concave_angle(P) < 1e-6
    assert n_ok > 20 and irregular > 0.5 * n_ok
