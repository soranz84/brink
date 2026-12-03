"""Verification tests for Slide Verification Problem #2 (ACADS 1(b)).

Published results (Rocscience Slide verification manual, Table 2.2):
    Bishop 1.596 | Spencer 1.592 | GLE 1.592 | Janbu corrected 1.489
Critical circle (Bishop): centre (37.562, 43.223), R = 20.228 m;
slip-surface endpoints (28.782, 25.000) and (53.776, 31.130).
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, GridSpec, Material, Region, grid_search
from slidevibes.geometry import circle_ground_interval
from slidevibes.lem import (bishop, build_slices, crack_loads, janbu_corrected,
                            morgenstern_price, truncate_at_crack)

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
C_KPA, PHI_DEG, GAMMA = 32.0, 10.0, 20.0
CRACK_DEPTH = (2 * C_KPA / GAMMA) * np.tan(np.radians(45.0 + PHI_DEG / 2.0))
PUB = Circle(37.562, 43.223, 20.228)


def make_ground(crack_depth=CRACK_DEPTH) -> Ground:
    poly = SURFACE + [(SURFACE[-1][0], BASE_Y), (SURFACE[0][0], BASE_Y)]
    mat = Material("soil", GAMMA, C_KPA, PHI_DEG)
    return Ground(np.array(SURFACE), [Region(mat, np.array(poly))],
                  base_y=BASE_Y, pwp_ratio=0.0,
                  crack_depth=crack_depth, crack_water=True)


def cracked_slices(ground, circle, n_slices=80):
    iv = circle_ground_interval(ground, circle)
    iv2, crack = truncate_at_crack(ground, circle, iv)
    loads = crack_loads(ground, crack)
    sl = build_slices(ground, circle, n_slices=n_slices, interval=iv2)
    return sl, loads, crack


def test_crack_depth_formula():
    assert CRACK_DEPTH == pytest.approx(3.8136, abs=1e-3)


def test_truncation_matches_published_exit():
    """The arc must terminate at the crack, ~3.8 m below the crest surface."""
    ground = make_ground()
    sl, loads, crack = cracked_slices(ground, PUB)
    assert crack is not None
    assert crack.x == pytest.approx(53.78, abs=0.05)   # published 53.776
    assert crack.y_arc == pytest.approx(31.19, abs=0.1)  # published 31.130
    assert loads is not None and loads[0].fx < 0        # pushes toward the toe


def test_published_circle_bishop():
    ground = make_ground()
    sl, loads, _ = cracked_slices(ground, PUB)
    fos = bishop(sl, loads=loads, circle=PUB)
    assert fos == pytest.approx(1.596, abs=5e-3)


def test_published_circle_spencer_gle():
    ground = make_ground()
    sl, loads, _ = cracked_slices(ground, PUB)
    f_b = bishop(sl, loads=loads, circle=PUB)
    f_sp = morgenstern_price(sl, "constant", f_seed=f_b, loads=loads, circle=PUB)
    f_gle = morgenstern_price(sl, "half_sine", f_seed=f_b, loads=loads, circle=PUB)
    assert f_sp == pytest.approx(1.592, abs=5e-3)
    assert f_gle == pytest.approx(1.592, abs=5e-3)


def test_published_circle_janbu():
    """Janbu corrected: published 1.489; allow 0.03 (see report, Sec. 5)."""
    ground = make_ground()
    sl, loads, _ = cracked_slices(ground, PUB)
    f, f0, d, L = janbu_corrected(sl, PUB, loads=loads)
    assert f == pytest.approx(1.489, abs=0.03)
    assert f0 == pytest.approx(1.07, abs=0.02)


def test_water_increases_drive():
    """Removing the crack water must raise the FoS, not lower it."""
    ground = make_ground()
    iv = circle_ground_interval(ground, PUB)
    iv2, crack = truncate_at_crack(ground, PUB, iv)
    sl = build_slices(ground, PUB, n_slices=80, interval=iv2)
    with_water = bishop(sl, loads=crack_loads(ground, crack), circle=PUB)
    dry = bishop(sl, loads=None, circle=PUB)
    assert dry > with_water


@pytest.mark.slow
def test_grid_search_reproduces_published_fos():
    ground = make_ground()
    spec = GridSpec(x0=31.0, x1=47.0, y0=34.0, y1=49.0, nx=20, ny=20,
                    n_radii=11, n_slices=40)
    res = grid_search(ground, spec, methods=("bishop",))
    assert res.n_attempted == 4851
    best, fos = res.best("bishop")
    assert fos == pytest.approx(1.596, abs=8e-3)
