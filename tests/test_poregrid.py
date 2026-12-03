"""Water-pressure grid interpolation (slidevibes/poregrid.py), against the
definitions in the Slide2 help and an independent implementation."""
import numpy as np
import pytest
from scipy.interpolate import RBFInterpolator

from slidevibes.poregrid import PoreGrid, ThinPlateSpline, inverse_distance

RNG = np.random.default_rng(3)
PTS = RNG.uniform(0, 20, (40, 2))
VALS = 50 + 3 * PTS[:, 0] - 2 * PTS[:, 1] + 10 * np.sin(PTS[:, 0] / 3)


def test_tps_interpolates_the_data_exactly():
    f = ThinPlateSpline(PTS, VALS)
    np.testing.assert_allclose(f(PTS[:, 0], PTS[:, 1]), VALS, atol=1e-8)


def test_tps_reproduces_a_plane():
    v = 4.0 + 0.5 * PTS[:, 0] - 1.25 * PTS[:, 1]
    f = ThinPlateSpline(PTS, v)
    q = RNG.uniform(-5, 25, (50, 2))
    np.testing.assert_allclose(f(q[:, 0], q[:, 1]), 4.0 + 0.5 * q[:, 0] - 1.25 * q[:, 1],
                               atol=1e-8)


def test_tps_matches_scipy_independent_implementation():
    f = ThinPlateSpline(PTS, VALS)
    ref = RBFInterpolator(PTS, VALS, kernel="thin_plate_spline", degree=1, smoothing=0.0)
    q = RNG.uniform(-2, 22, (200, 2))
    np.testing.assert_allclose(f(q[:, 0], q[:, 1]), ref(q), rtol=1e-9, atol=1e-8)


def test_tin_is_linear_on_the_triangle():
    pts = np.array([[0, 0, 0.0], [10, 0, 10.0], [0, 10, 20.0], [10, 10, 30.0]])
    g = PoreGrid(pts, "pore pressure", "tin", 9.81)
    # any Delaunay split of the square: both triangles hold the plane x + 2y
    q = np.array([[2.0, 3.0], [7.5, 1.0], [5.0, 5.0], [9.0, 8.0]])
    np.testing.assert_allclose(g.value(q[:, 0], q[:, 1]), q[:, 0] + 2 * q[:, 1], atol=1e-12)


def test_tin_outside_hull_uses_local_tps():
    g = PoreGrid(np.column_stack([PTS, VALS]), "pore pressure", "tin", 9.81)
    x, y = np.array([30.0]), np.array([30.0])
    d = np.hypot(PTS[:, 0] - 30, PTS[:, 1] - 30)
    near = np.argsort(d)[:10]
    expect = ThinPlateSpline(PTS[near], VALS[near])(x, y)
    np.testing.assert_allclose(g.value(x, y), expect, rtol=1e-12)


def test_kinds_and_negative_clip():
    pts = np.array([[0, 0, 5.0], [10, 0, 5.0], [0, 10, 5.0], [10, 10, 5.0]])
    th = PoreGrid(pts, "total head", "tin", 9.81)
    assert th.pore_pressure(np.array([5.0]), np.array([2.0]))[0] == pytest.approx(9.81 * 3.0)
    assert th.pore_pressure(np.array([5.0]), np.array([7.0]))[0] == 0.0     # above the head
    ph = PoreGrid(pts, "pressure head", "tin", 9.81)
    assert ph.pore_pressure(np.array([5.0]), np.array([2.0]))[0] == pytest.approx(9.81 * 5.0)


def test_inverse_distance_formula():
    pts = np.array([[0.0, 0.0], [2.0, 0.0]])
    v = np.array([1.0, 3.0])
    # distances 1 and 1 -> mean; at a data point -> its value
    assert inverse_distance(pts, v, np.array([1.0]), np.array([0.0]))[0] == pytest.approx(2.0)
    assert inverse_distance(pts, v, np.array([0.0]), np.array([0.0]))[0] == 1.0
    w = np.array([1 / 0.25, 1 / 2.25])        # point (0.5, 0): d^2 = 0.25, 2.25
    assert inverse_distance(pts, v, np.array([0.5]), np.array([0.0]))[0] == \
        pytest.approx(np.sum(w * v) / np.sum(w))


def test_repeated_points_refused():
    with pytest.raises(ValueError):
        PoreGrid(np.array([[0, 0, 1.0], [0, 0, 2.0], [1, 0, 1.0]]), "pore pressure", "tin", 9.81)


def test_water_table_is_a_zero_pressure_line_in_the_grid():
    """Adopted 29 Nov 2026 (reproduces Slide's #12 slice pore pressures; not
    in the Slide2 help): zero-pressure points along the water table."""
    from slidevibes.poregrid import water_table_points
    wt = np.array([[0.0, 10.0], [26.0, 10.0], [40.0, 10.0]])
    pts = water_table_points(wt, "pore pressure")
    assert np.all(pts[:, 2] == 0.0) and np.allclose(pts[:, 1], 10.0)
    assert np.max(np.diff(pts[:, 0])) <= 0.4 + 1e-12
    th = water_table_points(np.array([[0.0, 5.0], [10.0, 7.0]]), "total head")
    np.testing.assert_allclose(th[:, 2], th[:, 1])       # head = elevation, u = 0
    grid = np.array([[5.0, 2.0, 50.0], [15.0, 2.0, 50.0], [10.0, 6.0, 40.0], [20.0, 4.0, 60.0]])
    g = PoreGrid(grid, "pore pressure", "thin_plate_spline", 9.81, water_table=wt)
    assert abs(g.value(np.array([12.0]), np.array([10.0]))[0]) < 1e-6
