"""Second Spencer/GLE solution on non-circular surfaces without supports
(lem.MP_SECOND_TENSION, lem.MP_FALSE_SIGNATURE; 30 Dec 2026).  The slopes are
made up for the test; the comparison with Slide is in the report."""
import numpy as np
import pytest

from brink import lem
from brink.geometry import Circle, GeneralSurface, Ground, Material, PolylineSurface, Region


def _two_layers():
    s = np.array([[0, 20], [20, 20], [25, 10], [70, 10]], float)
    upper = np.array([[0, 20], [20, 20], [25, 10], [70, 10], [70, 7], [0, 7]], float)
    lower = np.array([[0, 7], [70, 7], [70, 0], [0, 0]], float)
    return Ground(s, [Region(Material("upper", 19, 40, 15), upper),
                      Region(Material("lower", 19, 20, 8), lower)], base_y=0)


def _one_layer():
    s = np.array([[0, 20], [20, 20], [40, 10], [70, 10]], float)
    poly = np.array([[0, 20], [20, 20], [40, 10], [70, 10], [70, 0], [0, 0]], float)
    return Ground(s, [Region(Material("clay", 19, 10, 20), poly)], base_y=0)


def _slices(g, points):
    surf = PolylineSurface(np.array(points, float))
    sl = lem.build_slices(g, surf, n_slices=30, interval=lem.surface_ground_interval(g, surf))
    p = surf.points
    return sl, GeneralSurface(surf, float(p[:, 0].mean()), float(p[:, 1].max()) + 30.0, 30.0)


CASE_A = [[14, 20], [20, 7], [27, 8], [31, 10]]
CASE_B = [[16, 20], [32, 8], [41, 7], [43, 10]]


def _off(monkeypatch):
    monkeypatch.setattr(lem, "MP_SECOND_TENSION", None)


def test_solution_with_least_tension_is_taken(monkeypatch):
    """The scan finds 1.334 (strong tension, lambda > 0); the second solution
    lies above twice the start value and is nearer to Bishop (3.045)."""
    sl, arm = _slices(_two_layers(), CASE_A)
    new = lem.morgenstern_price_solve(sl, "constant", circle=arm)
    _off(monkeypatch)
    old = lem.morgenstern_price_solve(sl, "constant", circle=arm)
    assert old.F == pytest.approx(1.3339, abs=2e-3) and old.mp_state[2] > 0.15
    assert lem._interslice_tension(sl, old) > 0.3
    assert new.ok and new.F == pytest.approx(2.6707, abs=2e-3) and new.mp_state[2] < 0.0
    assert lem._interslice_tension(sl, new) < 0.1
    bishop = lem.bishop_solve(sl, circle=arm).F
    assert abs(new.F - bishop) < abs(old.F - bishop)


def test_false_solution_without_alternative_is_not_accepted(monkeypatch):
    sl, arm = _slices(_one_layer(), CASE_B)
    new = lem.morgenstern_price_solve(sl, "constant", circle=arm)
    assert not new.ok and new.status is lem.SolveStatus.MP_FALSE_SOLUTION
    assert "tension" in lem.STATUS_MESSAGES[new.status]
    monkeypatch.setattr(lem, "MP_FALSE_SIGNATURE", None)
    kept = lem.morgenstern_price_solve(sl, "constant", circle=arm)
    assert kept.ok and kept.F == pytest.approx(0.8307, abs=2e-3)


def test_not_used_with_a_support_load(monkeypatch):
    """Slide itself reports solutions with strong tension on reinforced walls,
    so a (here zero) support load switches the rule off."""
    sl, arm = _slices(_one_layer(), CASE_B)
    ld = [lem.PointLoad(fx=0.0, fy=0.0, x=30.0, y=12.0, role="support")]
    new = lem.morgenstern_price_solve(sl, "constant", circle=arm, loads=ld)
    _off(monkeypatch)
    assert new.ok and new.F == lem.morgenstern_price_solve(sl, "constant", circle=arm, loads=ld).F


def test_not_used_with_a_horizontal_point_load():
    """A load pressing on a vertical cut acts like a support: Spencer 0.496 and
    GLE 0.496 agree with Janbu (0.509) but are just beyond both limits."""
    s = np.array([[0, 20], [30, 20], [30.000001, 10], [40, 10]], float)
    g = Ground(s, [Region(Material("soil", 20, 3, 19.6), np.vstack([s, [[40, 0], [0, 0]]]))], base_y=0)
    sl, arm = _slices(g, [[20, 20], [25, 14], [30.000001, 10]])
    ld = [lem.PointLoad(fx=-50.0, fy=0.0, x=30.0, y=15.0)]
    janbu = lem.janbu_simplified_solve(sl, loads=ld).F
    for kind in ("constant", "half_sine"):
        r = lem.morgenstern_price_solve(sl, kind, circle=arm, loads=ld)
        assert r.ok and r.F == pytest.approx(janbu, rel=0.1)


def test_circles_are_unchanged(monkeypatch):
    g, c = _one_layer(), Circle(45.0, 40.0, 32.0)
    sl = lem.build_slices(g, c, n_slices=30)
    new = lem.morgenstern_price_solve(sl, "half_sine", circle=c)
    _off(monkeypatch)
    assert new.F == lem.morgenstern_price_solve(sl, "half_sine", circle=c).F
