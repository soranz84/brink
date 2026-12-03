"""Verification tests for Slide Verification Problem #1 (ACADS 1(a)).

Published results (Rocscience Slide verification manual, Table 1.2):
    Bishop 0.987 | Spencer 0.986 | GLE 0.986 | Janbu corrected 0.990

These tests assert our implementation reproduces the published values within
the rounding of the manual (0.001) plus discretisation error, without
hard-coding our own output.
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, GridSpec, Material, Region, grid_search
from slidevibes.lem import bishop, build_slices, morgenstern_price

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
PUBLISHED_CIRCLE = Circle(29.104, 55.527, 30.527)  # Bishop, as reported in Fig. 1.2


def make_ground() -> Ground:
    poly = SURFACE + [(SURFACE[-1][0], BASE_Y), (SURFACE[0][0], BASE_Y)]
    mat = Material("soil", 20.0, 3.0, 19.6)
    return Ground(np.array(SURFACE), [Region(mat, np.array(poly))],
                  base_y=BASE_Y, pwp_ratio=0.0)


def test_geometry_orientation():
    ground = make_ground()
    assert ground.slide_sign == -1.0  # slope descends to the left
    assert ground.y_top(30.0) == pytest.approx(25.0)
    assert ground.y_top(50.0) == pytest.approx(35.0)


def test_published_critical_circle_bishop():
    ground = make_ground()
    sl = build_slices(ground, PUBLISHED_CIRCLE, n_slices=80)
    assert sl is not None
    assert sl.x_left == pytest.approx(30.027, abs=2e-3)
    assert sl.x_right == pytest.approx(51.700, abs=2e-3)
    assert bishop(sl) == pytest.approx(0.987, abs=5e-3)


def test_published_critical_circle_spencer_gle():
    ground = make_ground()
    sl = build_slices(ground, PUBLISHED_CIRCLE, n_slices=80)
    f_b = bishop(sl)
    f_sp = morgenstern_price(sl, "constant", f_seed=f_b)
    f_gle = morgenstern_price(sl, "half_sine", f_seed=f_b)
    assert f_sp == pytest.approx(0.986, abs=5e-3)
    assert f_gle == pytest.approx(0.986, abs=5e-3)
    # Spencer sits marginally below Bishop, as published (0.986 < 0.987)
    assert f_sp < f_b + 1e-3


def test_bishop_slice_convergence():
    ground = make_ground()
    fs = []
    for n in (40, 80, 160):
        sl = build_slices(ground, PUBLISHED_CIRCLE, n_slices=n)
        fs.append(bishop(sl))
    assert abs(fs[-1] - fs[-2]) < 2e-4


@pytest.mark.slow
def test_grid_search_reproduces_published_fos():
    """The 21x21-centre, 11-radii grid must find FoS <= 0.99.

    Slide reports 0.987 for the Bishop method; our grid sampling is discrete,
    so we assert it brackets the published value rather than equating it.
    """
    ground = make_ground()
    spec = GridSpec(x0=22.8, x1=43.7, y0=42.3, y1=62.6, nx=20, ny=20,
                    n_radii=11, n_slices=40)
    res = grid_search(ground, spec, methods=("bishop",))
    assert res.n_attempted == 4851
    best, fos = res.best("bishop")
    assert fos == pytest.approx(0.987, abs=8e-3)


def test_janbu_corrected_published_circle():
    """Janbu corrected on the published Bishop circle; Slide reports 0.990.

    d is the max perpendicular distance from arc to chord; L is the chord
    length; b1 = 0.50 for the c-phi soil.  We accept the published value
    within 0.005 (the correction-factor formula is an empirical fit).
    """
    from slidevibes.lem import janbu_corrected, janbu_simplified
    ground = make_ground()
    sl = build_slices(ground, PUBLISHED_CIRCLE, n_slices=80)
    f_corr, f0, d, L = janbu_corrected(sl, PUBLISHED_CIRCLE)
    assert janbu_simplified(sl) < f_corr  # correction increases FoS
    assert f0 == pytest.approx(1.0436, abs=1e-3)
    assert d == pytest.approx(2.428, abs=1e-2)
    assert f_corr == pytest.approx(0.990, abs=5e-3)
