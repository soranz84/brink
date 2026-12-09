"""Weak layers (9 Dec 2026): base strength, clipping and cases.

Rules: Slide2 help, "Weak Layer" (quoted in brink/weaklayer.py).
"""
import numpy as np
import pytest

from brink.geometry import Ground, Material, PolylineSurface, Region, WeakLayer
from brink.lem import bishop_solve, build_slices, surface_ground_interval
from brink.weaklayer import cases, clip, clip_one, touches

SOIL = Material("soil", gamma=20.0, c=10.0, phi=30.0)
WEAK = Material("weak", gamma=20.0, c=0.0, phi=10.0)


def _ground(layers):
    # 2:1 slope 10 m high, toe at x = 20, crest at x = 40; slides to the left
    surf = np.array([[0, 0], [20, 0], [40, 10], [70, 10]], float)
    reg = Region(SOIL, np.array([[0, -10], [70, -10], [70, 10], [40, 10], [20, 0], [0, 0]], float))
    g = Ground(surf, [reg], base_y=-10.0, weak_layers=layers)
    g.slide_sign = -1.0
    return g


def _fs(g, P, active=None):
    s = PolylineSurface(np.array(P, float))
    if active is not None:
        s.weak_active = active
    sl = build_slices(g, s, 40, surface_ground_interval(g, s))
    return bishop_solve(sl, circle=s).F


# a horizontal weak layer at y = 4 inside the slope (the face is at y = 4.5
# at x = 29) to x = 60
LAYER = WeakLayer(np.array([[29.0, 4.0], [60.0, 4.0]]), WEAK, "w")
# a surface from the face that follows the layer from x = 33 to x = 50
ALONG = [[30.0, 5.0], [33.0, 4.0], [50.0, 4.0], [56.0, 10.0]]
# a surface that dips below the layer and crosses it twice (x = 32, 45.14)
DIP = np.array([[30.0, 5.0], [34.0, 3.0], [44.0, 3.0], [52.0, 10.0]])


def test_base_on_layer_takes_its_strength():
    f_on = _fs(_ground([LAYER]), ALONG)
    f_off = _fs(_ground([]), ALONG)
    assert f_on < 0.8 * f_off
    # the layer switched off for this case: the soil's strength again
    assert _fs(_ground([LAYER]), ALONG, active=()) == pytest.approx(f_off, rel=1e-12)


def test_layer_index_needs_both_ends_on_the_layer():
    g = _ground([LAYER])
    on = g.weak_layer_index([35.0, 31.0], [4.0, 4.5], [36.0, 33.0], [4.0, 4.0])
    assert on.tolist() == [0, -1]


def test_surface_crossing_layer_is_clipped_along_it():
    # rule 2: from the crest end the walk meets the layer at x = 45.14,
    # follows it to the other crossing at x = 32 and resumes on the surface
    g = _ground([LAYER])
    Q = clip_one(DIP, LAYER, g, g.slide_sign)
    np.testing.assert_allclose(Q, [[30.0, 5.0], [32.0, 4.0], [44.0 + 8.0 / 7.0, 4.0], [52.0, 10.0]],
                               atol=1e-9)
    xs = np.linspace(Q[0, 0], Q[-1, 0], 200)
    assert np.all(np.interp(xs, Q[:, 0], Q[:, 1]) >= np.interp(xs, DIP[:, 0], DIP[:, 1]) - 1e-9)


def test_layer_reaching_ground_ends_the_surface():
    # rule 1: a layer from the slope face (x = 28, y = 4) into the slope
    lay = WeakLayer(np.array([[28.0, 4.0], [60.0, 4.0]]), WEAK)
    g = _ground([lay])
    P = np.array([[21.0, 0.5], [45.0, 1.0], [55.0, 10.0]])
    Q = clip_one(P, lay, g, g.slide_sign)
    np.testing.assert_allclose(Q, [[28.0, 4.0], [45.0 + 10.0 / 3.0, 4.0], [55.0, 10.0]], atol=1e-9)


def test_layer_ending_inside_soil_cannot_cut():
    lay = WeakLayer(np.array([[30.0, 2.0], [50.0, 2.0]]), WEAK)
    g = _ground([lay])
    P = np.array([[21.0, 0.5], [40.0, 0.0], [55.0, 10.0]])
    # crossed once (x = 43); the layer ends at x = 30 inside the mass: it
    # cannot cut the mass "in its entirety"
    assert clip_one(P, lay, g, g.slide_sign) is None


def test_no_crossing_leaves_surface_unchanged():
    g = _ground([LAYER])
    P = np.array([[30.0, 5.0], [34.0, 4.5], [45.0, 4.6], [55.0, 10.0]])
    assert not touches(P, LAYER, 1e-6)
    np.testing.assert_array_equal(clip(P, g, [0]), P)


def test_automatic_cases_include_layer_off():
    g = _ground([LAYER])
    s = PolylineSurface(DIP)
    assert sorted(c.weak_active for c in cases(s, g, "automatic")) == [(), (0,)]
    assert [c.weak_active for c in cases(s, g, "snap")] == [(0,)]
    with pytest.raises(ValueError):
        cases(s, g, "heuristic")


def test_weak_layer_rejects_non_mohr_coulomb():
    with pytest.raises(ValueError):
        WeakLayer(np.array([[0.0, 0.0], [1.0, 0.0]]),
                  Material("p", 20.0, 0.0, 30.0, power_curve=(1, 1, 0, 0)))
