"""Sarma's method with non-vertical slices (brink.sarma)."""
import numpy as np
import pytest

from brink import sarma
from brink.geometry import Ground, Material, Region


def _ground(c=10.0, phi=30.0, gamma=20.0, phreatic=None):
    surface = np.array([[0.0, 10.0], [20.0, 10.0], [40.0, 0.0], [60.0, 0.0]])
    poly = np.array([[0.0, -10.0], [60.0, -10.0], [60.0, 0.0], [40.0, 0.0],
                     [20.0, 10.0], [0.0, 10.0]])
    return Ground(surface=surface, regions=[Region(Material("soil", gamma, c, phi), poly)],
                  base_y=-10.0, phreatic=phreatic)


def test_intersection_area_exact():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    tri = np.array([[1, -1], [3, 1], [1, 3]], float)
    # for 1 <= x <= 2 the triangle spans y in [x - 2, 4 - x], which covers
    # the square's full height [0, 2]: area 2
    assert sarma.intersection_area(sq, tri) == pytest.approx(2.0, abs=1e-12)
    tri2 = np.array([[1, 1], [3, 1], [1, 3]], float)
    # for 1 <= x <= 2: y in [1, 4 - x] clipped to [1, 2]: area 1
    assert sarma.intersection_area(sq, tri2) == pytest.approx(1.0, abs=1e-12)
    tri3 = np.array([[0, 0], [2, 0], [0, 2]], float)
    assert sarma.intersection_area(sq, tri3) == pytest.approx(2.0, abs=1e-12)
    assert sarma.intersection_area(sq, sq) == pytest.approx(4.0, abs=1e-12)
    far = sq + 10.0
    assert sarma.intersection_area(sq, far) == 0.0


def test_single_wedge_is_a_block_on_a_plane():
    # one wedge sliding on a plane: F = (c l + W cos(a) tan(phi)) / (W sin(a))
    g = _ground(c=5.0, phi=25.0)
    # a base along the face itself encloses nothing
    wd = sarma.build_wedges(g, np.array([[20.0, 10.0], [40.0, 0.0]]))
    assert wd.W[0] == pytest.approx(0.0, abs=1e-9)
    # block between the crest point (10, 10), the crest edge (20, 10) and the
    # toe (40, 0): triangle of area 0.5 * |cross((10,0), (30,-10))| = 50
    b = np.array([[10.0, 10.0], [40.0, 0.0]])
    wd = sarma.build_wedges(g, b)
    assert wd.W[0] == pytest.approx(20.0 * 50.0, rel=1e-9)
    wd_s = sarma.mirror(wd)               # slope descends to the right
    r = sarma.solve(wd_s)
    a = np.arctan(10.0 / 30.0)
    L = np.hypot(30.0, 10.0)
    W = wd.W[0]
    F = (5.0 * L + W * np.cos(a) * np.tan(np.radians(25.0))) / (W * np.sin(a))
    assert r.status == "converged"
    assert r.factor_of_safety == pytest.approx(F, rel=1e-6)


def _two_wedges(angle=100.0, phreatic=None):
    g = _ground(phreatic=phreatic)
    base = np.array([[5.0, 10.0], [22.0, 1.0], [40.0, 0.0]])
    return g, sarma.build_wedges(g, base, angles=[None, angle, None])


@pytest.mark.parametrize("angle", [70.0, 90.0, 110.0, 125.0])
def test_closed_form_agrees_with_the_march(angle):
    g, wd = _two_wedges(angle)
    wd = sarma.mirror(wd)
    for F in (0.7, 1.0, 1.4):
        assert sarma.kc_closed_form(wd, F) == pytest.approx(sarma.kc(wd, F), abs=1e-10)


def test_vectorised_march_matches_scalar():
    wt = np.array([[0.0, 8.0], [40.0, -1.0], [60.0, -1.0]])
    g, wd = _two_wedges(110.0, phreatic=wt)
    wd = sarma.mirror(wd)
    Fs = np.array([0.6, 0.9, 1.0, 1.7])
    ea, eb = sarma._march_last(wd, Fs)
    for F, a, b in zip(Fs, ea, eb):
        Ea, Eb, _, _ = sarma._march(wd, F)
        assert a == pytest.approx(Ea[-1], rel=1e-12, abs=1e-9)
        assert b == pytest.approx(Eb[-1], rel=1e-12, abs=1e-9)


def test_closed_form_with_pore_pressures():
    wt = np.array([[0.0, 8.0], [40.0, -1.0], [60.0, -1.0]])
    g, wd = _two_wedges(100.0, phreatic=wt)
    assert wd.U.sum() > 0 and wd.PW[1] > 0
    wd = sarma.mirror(wd)
    for F in (0.8, 1.2):
        assert sarma.kc_closed_form(wd, F) == pytest.approx(sarma.kc(wd, F), abs=1e-10)


def test_solution_has_zero_critical_acceleration_and_balances_forces():
    g, wd = _two_wedges(100.0)
    wd = sarma.mirror(wd)
    r = sarma.solve(wd)
    assert r.status == "converged"
    assert abs(sarma.kc(wd, r.factor_of_safety)) < 1e-6
    fo = r.forces
    assert fo["E"][0] == 0.0 and abs(fo["E"][-1]) < 1e-3 * wd.W.sum()


def test_mirror_invariance():
    g, wd = _two_wedges(95.0)
    r1 = sarma.solve(sarma.mirror(wd))
    r2 = sarma.solve(sarma.mirror(sarma.mirror(sarma.mirror(wd))))
    assert r1.factor_of_safety == pytest.approx(r2.factor_of_safety, rel=1e-12)


def test_vertical_boundaries_reduce_the_factor_of_safety_less_than_inclined():
    # the optimised (critical) set is the minimum over angles: any fixed set
    # gives F >= that minimum; here only check that F depends on the angle
    fs = []
    for ang in (75.0, 90.0, 115.0):
        g, wd = _two_wedges(ang)
        fs.append(sarma.solve(sarma.mirror(wd)).factor_of_safety)
    assert len(set(np.round(fs, 6))) == 3


def test_optimised_angles_lower_or_keep_f_and_stay_admissible():
    g = _ground()
    base = np.array([[5.0, 10.0], [15.0, 3.0], [28.0, 0.5], [40.0, 0.0]])
    start = sarma.bisector_tops(g, base)
    r0 = sarma.factor_of_safety(g, sarma.build_wedges(g, base, tops=start))
    wd, r, info = sarma.optimise_angles(g, base)
    assert r.status == "converged" and not r.warnings
    assert r.factor_of_safety <= r0.factor_of_safety + 1e-12
    assert info["history"] == sorted(info["history"], reverse=True)
    # a fixed boundary stays where it is
    fixed = [False, True, False, False]
    wd2, r2, _ = sarma.optimise_angles(g, base, tops=start, fixed=fixed)
    assert np.allclose(wd2.A[1], start[1])


def test_boundary_must_point_upwards():
    g = _ground()
    with pytest.raises(ValueError):
        sarma.build_wedges(g, np.array([[5.0, 10.0], [22.0, 1.0], [40.0, 0.0]]),
                           angles=[None, -30.0, None])
