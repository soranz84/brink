"""Force-equilibrium methods with prescribed interslice inclination (Corps of
Engineers #1/#2, Lowe-Karafiath; 30 Nov 2026)."""
import numpy as np
import pytest

from brink import lem
from brink.geometry import Circle, Ground, Material, Region, circle_ground_interval


def _slope(flip=1):
    S = np.array([[0, 10], [20, 10], [40, 20], [70, 20]], float)
    P = np.array([[0, -5], [70, -5], [70, 20], [40, 20], [20, 10], [0, 10]], float)
    if flip < 0:
        S, P = (S * [-1, 1])[::-1], P * [-1, 1]
    g = Ground(surface=S, regions=[Region(Material("s", 18.0, 10.0, 30.0), P)], base_y=-5.0)
    c = Circle(flip * 25.0, 35.0, 26.0)
    sl = lem.build_slices(g, c, n_slices=30, interval=circle_ground_interval(g, c))
    return g, c, sl


def test_zero_inclination_is_janbu_simplified():
    g, c, sl = _slope()
    f = lem.force_inclination_solve(sl, 0.0, circle=c).F
    assert f == pytest.approx(lem.janbu_simplified(sl, circle=c), rel=1e-9)


@pytest.mark.parametrize("method", ["corps1", "corps2", "lowe_karafiath"])
def test_mirror_invariant_and_near_spencer(method):
    out = []
    for flip in (1, -1):
        g, c, sl = _slope(flip)
        tan = lem.interslice_inclinations(method, sl, c, g)
        s = lem.force_inclination_solve(sl, tan, circle=c)
        assert s.ok
        out.append(s.F)
    assert out[0] == pytest.approx(out[1], rel=1e-9)
    g, c, sl = _slope()
    sp = lem.morgenstern_price_solve(sl, "constant", circle=c).F
    js = lem.janbu_simplified(sl, circle=c)
    # an interslice resultant inclined like the slope raises F above Janbu
    # simplified (horizontal forces) toward the rigorous value
    assert js < out[0] < 1.1 * sp


def test_corps1_inclination_is_entry_exit_line():
    g, c, sl = _slope()
    x0, x1 = sl.x_left, sl.x_right
    y0, y1 = float(c.y_lower(x0)), float(c.y_lower(x1))
    assert lem.corps1_inclination(sl, c) == pytest.approx(abs((y1 - y0) / (x1 - x0)))


def test_corps2_slice_top_is_the_water_surface_under_ponding():
    """Under water standing on the slope the slice top is the water level:
    the Corps #2 inclination there is 0 (Slide's solved #099_3)."""
    g, c, sl = _slope()
    g.phreatic = np.array([[0.0, 30.0], [70.0, 30.0]])     # above the whole slope
    tan = lem.interslice_inclinations("corps2", sl, c, g)
    assert np.allclose(tan, 0.0)


def _steep(cohesion):
    S = np.array([[0, 10], [20, 10], [40, 30], [70, 30]], float)
    P = np.array([[0, -5], [70, -5], [70, 30], [40, 30], [20, 10], [0, 10]], float)
    g = Ground(surface=S, regions=[Region(Material("s", 18.0, float(cohesion), 30.0), P)],
               base_y=-5.0)
    c = Circle(25.0, 35.0, 26.0)
    sl = lem.build_slices(g, c, n_slices=30, interval=circle_ground_interval(g, c))
    return g, c, sl, lem.interslice_inclinations("corps2", sl, c, g)


def _both(sl, tan, c, monkeypatch):
    out = {}
    for floor in (False, True):
        monkeypatch.setattr(lem, "FORCE_STRENGTH_FLOOR", floor)
        out[floor] = lem.force_inclination_solve(sl, tan, circle=c)
    return out


def test_force_methods_floor_negative_base_strength(monkeypatch):
    """A base whose strength c l + N' tan(phi) would be negative carries no
    shear (FORCE_STRENGTH_FLOOR, 26 Dec 2026; #051 Corps #2 1.4244 against
    Slide's 1.422, 1.3988 without): on this steep slope one crest base is in
    tension with c = 10 kPa and the floor raises F."""
    g, c, sl, tan = _steep(10.0)
    s = _both(sl, tan, c, monkeypatch)
    assert s[False].ok and s[True].ok
    assert int(np.sum(s[False].normals < 0)) >= 1
    assert s[True].F > s[False].F + 1e-3
    # the switch is restored after each solve
    assert not lem._FLOOR_FORCED[0]


def test_force_methods_keep_cohesion_on_tension_bases(monkeypatch):
    """Not a no-friction-in-tension rule: with c = 40 kPa the tension bases
    keep a positive strength c l + N' tan(phi); F is unchanged."""
    g, c, sl, tan = _steep(40.0)
    s = _both(sl, tan, c, monkeypatch)
    assert int(np.sum(s[False].normals < 0)) >= 1
    assert s[True].F == pytest.approx(s[False].F, rel=1e-12)


def test_force_floor_leaves_spencer_unchanged(monkeypatch):
    """The force-method floor does not switch on Spencer's (parked) floor."""
    g, c, sl, tan = _steep(10.0)
    monkeypatch.setattr(lem, "FORCE_STRENGTH_FLOOR", True)
    before = lem.morgenstern_price_solve(sl, "constant", circle=c).F
    lem.force_inclination_solve(sl, tan, circle=c)
    assert lem.morgenstern_price_solve(sl, "constant", circle=c).F == before
