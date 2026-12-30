"""Block search, path search and Monte-Carlo optimisation (non-circular)."""
import numpy as np

from brink.blocksearch import BlockObject, BlockSearchSpec, generate, is_convex
from brink.geometry import Ground, Material, Region
from brink.gridsearch import within_slope_limits
from brink.pathsearch import PathSearchSpec, generate_path, optimize_surface

SURF = np.array([[0.0, 10.0], [20.0, 10.0], [40.0, 20.0], [70.0, 20.0]])
POLY = np.array([[0, -5], [70, -5], [70, 20], [40, 20], [20, 10], [0, 10]], float)
G = Ground(surface=SURF, regions=[Region(Material("s", 18.0, 10.0, 30.0), POLY)], base_y=-5.0)
LIMS = ((0.0, 70.0),)


def test_block_surfaces_respect_objects_and_limits():
    spec = BlockSearchSpec(samples=200, left=(135.0, 155.0), right=(45.0, 65.0), convex=False,
                           optimize=False, objects=[
                               BlockObject("window", np.array([[18, 4], [26, 4], [26, 8], [18, 8]], float)),
                               BlockObject("point", np.array([[33.0, 6.0]])),
                               BlockObject("line", np.array([[42.0, 9.0], [48.0, 12.0]]))])
    rng = np.random.default_rng(1)
    n = 0
    for _ in range(400):
        s = generate(G, spec, LIMS, rng)
        if s is None:
            continue
        n += 1
        P = s.points
        assert np.all(np.diff(P[:, 0]) > 0)
        assert within_slope_limits((P[0, 0], P[-1, 0]), LIMS)
        assert any(np.allclose(q, [33.0, 6.0]) for q in P)                 # the point
        assert any(18 <= q[0] <= 26 and 4 <= q[1] <= 8 for q in P[1:-1])   # in the window
        np.testing.assert_allclose(P[0, 1], G.y_top(np.array([P[0, 0]]))[0], atol=1e-9)
        np.testing.assert_allclose(P[-1, 1], G.y_top(np.array([P[-1, 0]]))[0], atol=1e-9)
    assert n > 50


def test_convex_only_discards_non_convex_surfaces():
    spec = BlockSearchSpec(samples=200, left=(100.0, 170.0), right=(10.0, 80.0), convex=True,
                           optimize=False, objects=[
                               BlockObject("window", np.array([[15, 0], [30, 0], [30, 8], [15, 8]], float)),
                               BlockObject("window", np.array([[32, 0], [45, 0], [45, 14], [32, 14]], float))])
    rng = np.random.default_rng(2)
    got = [generate(G, spec, LIMS, rng) for _ in range(300)]
    got = [s for s in got if s is not None]
    assert got and all(is_convex(s.points) for s in got)


def test_path_surfaces_start_in_toe_range_and_turn_upward():
    spec = PathSearchSpec(samples=100, optimize=False, seg_len=3.0, n_max=25,
                          start_range=(0.0, 20.0), end_limits=LIMS, toe_left=True)
    rng = np.random.default_rng(3)
    ok = [s for s in (generate_path(G, spec, LIMS, rng) for _ in range(500)) if s is not None]
    assert len(ok) > 20
    for s in ok:
        P = s.points
        assert 0.0 <= P[0, 0] <= 20.0
        ang = np.arctan2(np.diff(P[:, 1]), np.diff(P[:, 0]))
        assert np.all(np.diff(ang[:-1]) >= -1e-9)        # turns upward only (last is to the ground)


def test_optimisation_never_returns_a_worse_surface():
    from brink.geometry import PolylineSurface
    s0 = PolylineSurface(np.array([[10.0, 10.0], [25.0, 5.0], [45.0, 8.0], [55.0, 20.0]]))

    def fs(s):                      # a smooth stand-in objective: depth of the lowest point
        return float(10.0 + 0.01 * np.sum((s.points[:, 1] - 4.0) ** 2))
    s1, f1 = optimize_surface(s0, fs, np.random.default_rng(4), 2.0)
    assert f1 <= fs(s0)


def test_vertex_refinement_adds_vertices_and_never_worsens():
    """refine_surface (9 Dec 2026): midpoints inserted, walk continued.  The
    stand-in objective rewards a surface close to a parabola, which four
    vertices cannot follow: the refined surface has more vertices and a
    lower value; zero rounds leave the surface unchanged."""
    from brink.geometry import PolylineSurface
    from brink.pathsearch import _midpoints, refine_surface
    np.testing.assert_allclose(_midpoints(np.array([[0.0, 0.0], [2.0, 2.0], [4.0, 0.0]])),
                               [[0, 0], [1, 1], [2, 2], [3, 1], [4, 0]])
    xs = np.linspace(10.0, 55.0, 400)

    def fs(s):
        target = 4.0 + 16.0 * ((xs - 32.5) / 22.5) ** 2
        return float(np.mean((s.y_lower(xs) - target) ** 2))
    s0, f0 = optimize_surface(PolylineSurface(np.array([[10.0, 20.0], [25.0, 6.0], [40.0, 6.0],
                                                         [55.0, 20.0]])), fs,
                              np.random.default_rng(5), 2.0)
    s1, f1 = refine_surface(s0, f0, fs, np.random.default_rng(6), 2.0, refine=3)
    assert f1 < 0.5 * f0 and len(s1.points) > len(s0.points) and len(s1.points) <= 33
    s2, f2 = refine_surface(s0, f0, fs, np.random.default_rng(6), 2.0, refine=0)
    assert s2 is s0 and f2 == f0


def test_polyline_outside_the_model_is_not_a_trial_surface():
    """A polyline beyond the model's sides or below its base is refused
    (30 Nov 2026; #075's optimised block search ended on such a surface)."""
    from brink.geometry import PolylineSurface
    from brink.lem import surface_ground_interval
    inside = PolylineSurface(np.array([[10.0, 10.0], [30.0, 2.0], [55.0, 20.0]]))
    beyond = PolylineSurface(np.array([[-5.0, 10.0], [30.0, 2.0], [55.0, 20.0]]))
    below = PolylineSurface(np.array([[10.0, 10.0], [30.0, -8.0], [55.0, 20.0]]))
    assert surface_ground_interval(G, inside) is not None
    assert surface_ground_interval(G, beyond) is None
    assert surface_ground_interval(G, below) is None


def test_total_concave_angle_is_the_sum_of_concave_kinks():
    """total_concave_angle (10 Dec 2026): two concave kinks of 2 degrees each
    give 4; convex kinks do not count; max_concave_angle gives 2."""
    from brink.pathsearch import total_concave_angle, max_concave_angle
    ang = np.radians([-30.0, -32.0, -20.0, -22.0, 10.0])
    P = np.vstack([[0.0, 0.0], np.cumsum(np.column_stack([np.cos(ang), np.sin(ang)]) * 10, axis=0)])
    assert abs(total_concave_angle(P) - 4.0) < 1e-9
    assert abs(max_concave_angle(P) - 2.0) < 1e-9
    assert total_concave_angle(np.array([[0, 0], [1, -1], [2, -1], [3, 0]], float)) == 0.0


def test_convex_hull_below():
    from brink.ncsearch import convex_hull_below
    from brink.pathsearch import max_concave_angle
    P = np.array([[0, 5], [1, 3], [2, 3.5], [3, 1], [5, 2], [6, 1.8], [8, 6]], float)
    H = convex_hull_below(P)
    assert max_concave_angle(H) == 0.0
    np.testing.assert_allclose(H[[0, -1]], P[[0, -1]])
    assert np.all(np.interp(P[:, 0], H[:, 0], H[:, 1]) <= P[:, 1] + 1e-12)
    np.testing.assert_allclose(convex_hull_below(H), H)


def test_convex_restart_obeys_the_limit_and_is_never_higher():
    """Under a concave limit a surface with few vertices can hardly change its
    shape; the restart (30 Dec 2026) finds a lower admissible surface.  Only
    the search is tested: the "factor of safety" is an analytic function,
    lowest (1) on a parabola far below the four-vertex block surfaces."""
    from brink.ncsearch import SearchSettings, search
    from brink.pathsearch import max_concave_angle
    x = np.linspace(12.0, 58.0, 47)
    target = 0.0 + 20.0 * ((x - 30.0) / 28.0) ** 2

    def evaluate(s, iv, methods=None):
        y = np.interp(x, s.points[:, 0], s.points[:, 1])
        return {"janbu": 1.0 + float(np.mean((y - target) ** 2)) / 50.0}

    def run(restart):
        spec = BlockSearchSpec(samples=40, left=(135.0, 155.0), right=(45.0, 65.0), convex=False,
                               optimize=True, objects=[
                                   BlockObject("window", np.array([[18, 6], [26, 6], [26, 8], [18, 8]], float)),
                                   BlockObject("window", np.array([[30, 7], [40, 7], [40, 12], [30, 12]], float))])
        st = SearchSettings(max_concave_angle=2.0, convex_restart=restart, scan_check=False,
                            bobyqa_maxfun=200, refine_rounds=2, local_optimiser="bobyqa")
        r = search(G, evaluate, spec, generate, LIMS, st)
        return r["vals"]["janbu"], r["crit"]["janbu"].points
    assert SearchSettings().convex_restart is False
    f0, P0 = run(False)
    f1, P1 = run(True)
    assert f1 < f0
    assert max(max_concave_angle(P0), max_concave_angle(P1)) <= 2.0 + 1e-6
    f2, P2 = run(True)
    assert f2 == f1 and np.array_equal(P1, P2)      # reproducible
