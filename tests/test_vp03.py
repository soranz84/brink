"""Verification tests for Slide Verification Problem #3 (ACADS 1(c)).

Published results (Rocscience Slide2 verification manual, Table 3.2):
    Bishop 1.405 | Spencer 1.375 | GLE 1.374 | Janbu corrected 1.357
Critical circle (Figure 3.2): centre (34.121, 43.254), R = 18.781 m,
entry (29.702, 25.000), exit (50.991, 35.000).
Mean Bishop of 16 programs = 1.406.

The two interior material boundaries are not labelled in the manual's figure;
the coordinates used here are the published ones for ACADS 1(c) (see the
report, Sec. 2.2).
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, GridSpec, grid_search
from slidevibes.lem import (bishop, build_slices, janbu_corrected,
                            morgenstern_price)

from verification.run_vp03 import make_ground, PUBLISHED_CRITICAL

PUB = Circle(PUBLISHED_CRITICAL["xc"], PUBLISHED_CRITICAL["yc"], PUBLISHED_CRITICAL["R"])


def test_three_regions_assign_correctly():
    """Each soil must be reached, and in the right place."""
    g = make_ground()
    cases = [
        ((60.0, 33.0), "soil1"),   # crest, above the upper line (31)
        ((60.0, 28.0), "soil2"),   # between the lines (24 to 31)
        ((40.0, 22.0), "soil3"),   # below the lower line (27)
        ((40.0, 29.5), "soil1"),   # on the face, above 27
        ((22.0, 22.0), "soil3"),   # left of the lines' toe
    ]
    for (x, y), expect in cases:
        idx = int(g.material_at(np.array([x]), np.array([y]))[0])
        assert g.regions[idx].material.name == expect, (x, y)


def test_published_circle_endpoints():
    g = make_ground()
    sl = build_slices(g, PUB, n_slices=80)
    assert sl.x_left == pytest.approx(29.702, abs=2e-3)
    assert sl.x_right == pytest.approx(50.991, abs=2e-3)


def test_published_circle_cuts_all_three_soils():
    """The published critical arc must pass through all three materials."""
    g = make_ground()
    sl = build_slices(g, PUB, n_slices=80)
    idx = g.material_at(sl.x_mid, sl.y_base)
    names = {g.regions[i].material.name for i in idx}
    assert names == {"soil1", "soil2", "soil3"}


def test_published_circle_bishop():
    g = make_ground()
    sl = build_slices(g, PUB, n_slices=80)
    assert bishop(sl) == pytest.approx(1.405, abs=5e-3)


def test_published_circle_spencer_gle():
    g = make_ground()
    sl = build_slices(g, PUB, n_slices=80)
    f_b = bishop(sl)
    f_sp = morgenstern_price(sl, "constant", f_seed=f_b)
    f_gle = morgenstern_price(sl, "half_sine", f_seed=f_b)
    assert f_sp == pytest.approx(1.375, abs=5e-3)
    assert f_gle == pytest.approx(1.374, abs=5e-3)
    # the rigorous methods sit below Bishop, as published (1.375/1.374 < 1.405)
    assert f_sp < f_b and f_gle < f_b


def test_published_circle_janbu():
    """Janbu corrected: published 1.357; allow 0.03 (see report, Sec. 5)."""
    g = make_ground()
    sl = build_slices(g, PUB, n_slices=80)
    f, f0, d, L = janbu_corrected(sl, PUB)
    assert f == pytest.approx(1.357, abs=0.03)
    assert f0 == pytest.approx(1.066, abs=0.01)


def test_slice_edges_align_with_material_boundaries():
    """Boundary-aligned slicing must remove the slice-count sensitivity.

    Without alignment the Bishop FoS wanders by ~1.5 % between 20 and 160
    slices on this layered slope; with alignment it is stable to 1e-4 with
    chord-exact moment arms.  Since 1 Dec 2026 the circle takes the base
    shear at the radius R (published Bishop form, ``SliceSet.drive_sin``),
    which adds an O((b/R)^2) term: 40 slices are 3.7e-4 above 160.
    """
    g = make_ground()
    aligned = [bishop(build_slices(g, PUB, n_slices=n)) for n in (40, 80, 160)]
    assert max(aligned) - min(aligned) < 1e-3
    raw = [bishop(build_slices(g, PUB, n_slices=n, align_boundaries=False)) for n in (20, 160)]
    assert abs(raw[0] - raw[1]) > 10 * (max(aligned) - min(aligned))


def test_unseeded_mp_does_not_return_spurious_root():
    """An unseeded M--P call must not report a root far below Bishop's."""
    g = make_ground()
    circle = Circle(33.75, 43.75, 19.180)
    sl = build_slices(g, circle, n_slices=80)
    f_b = bishop(sl)
    for kind in ("constant", "half_sine"):
        f = morgenstern_price(sl, kind)
        assert f == pytest.approx(f_b, abs=0.05)


@pytest.mark.slow
def test_grid_search_reproduces_published_fos():
    g = make_ground()
    spec = GridSpec(x0=25.0, x1=50.0, y0=35.0, y1=60.0, nx=20, ny=20,
                    n_radii=11, n_slices=40)
    res = grid_search(g, spec, methods=("bishop",))
    assert res.n_attempted == 4851
    best, fos = res.best("bishop")
    assert fos == pytest.approx(1.405, abs=8e-3)
