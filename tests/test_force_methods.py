"""Force-equilibrium methods with prescribed interslice inclination (Corps of
Engineers #1/#2, Lowe-Karafiath; 30 Nov 2026)."""
import numpy as np
import pytest

from slidevibes import lem
from slidevibes.geometry import Circle, Ground, Material, Region, circle_ground_interval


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
