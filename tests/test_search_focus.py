"""Search focus objects of the circular grid search (point / tangent line)."""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Ground, Material, Region
from slidevibes.geometry import Circle
from slidevibes.gridsearch import (FocusLine, FocusPoint, GridSpec, focus_radius,
                                   grid_search)


def test_point_focus_radius_passes_through_point():
    r = focus_radius(np.array([3.0, 4.0]), FocusPoint(0.0, 0.0))
    assert r == pytest.approx(5.0)


def test_line_focus_radius_is_tangent():
    line = FocusLine((0.0, 1.0), (10.0, 1.0))
    assert focus_radius(np.array([4.0, 7.5]), line) == pytest.approx(6.5)
    # foot of the perpendicular off the segment: no circle
    assert focus_radius(np.array([12.0, 7.5]), line) is None


def test_inclined_line_focus():
    line = FocusLine((0.0, 0.0), (10.0, 10.0))
    c = np.array([2.0, 6.0])
    r = focus_radius(c, line)
    assert r == pytest.approx(abs(c[1] - c[0]) / np.sqrt(2.0))


def _slope() -> Ground:
    surf = [(0.0, 10.0), (10.0, 10.0), (20.0, 0.0), (40.0, 0.0)]
    poly = surf + [(40.0, -10.0), (0.0, -10.0)]
    return Ground(np.array(surf), [Region(Material("s", 20.0, 10.0, 25.0), np.array(poly))],
                  base_y=-10.0, pwp_ratio=0.0)


def test_grid_search_honours_focus():
    g = _slope()
    toe = FocusPoint(20.0, 0.0)
    spec = GridSpec(12.0, 24.0, 14.0, 26.0, nx=4, ny=4, n_slices=30, focus=(toe,))
    res = grid_search(g, spec, methods=("bishop",))
    assert res.n_valid > 0
    for rec in res.records:
        d = np.hypot(rec.center[0] - toe.x, rec.center[1] - toe.y)
        assert rec.radius == pytest.approx(d, rel=1e-12)
    # one circle per centre at most
    assert res.n_attempted <= 25

    line = FocusLine((0.0, -5.0), (40.0, -5.0))
    spec = GridSpec(12.0, 24.0, 14.0, 26.0, nx=4, ny=4, n_slices=30, focus=(line,))
    res = grid_search(g, spec, methods=("bishop",))
    assert res.n_valid > 0
    for rec in res.records:
        c = Circle(rec.center[0], rec.center[1], rec.radius)
        assert c.yc - c.R == pytest.approx(-5.0, abs=1e-9)   # lowest point on the line


def test_edge_exit_admitted_only_at_the_ground_surface():
    """A circle may end on the model's side boundary only at the corner (#061),
    not by running into the boundary below the ground (#037-2, #078)."""
    from slidevibes.gridsearch import circle_in_domain
    surf = np.array([(0.0, 5.0), (5.0, 5.0), (17.0, 17.0), (40.0, 17.0)])
    poly = np.vstack([surf, [(40.0, 0.0), (0.0, 0.0)]])
    g = Ground(surf, [Region(Material("s", 20.0, 0.0, 36.0), poly)], base_y=0.0)
    # through the left corner (0, 5): radius = distance from centre to the corner
    xc, yc = 12.0, 20.0
    corner = Circle(xc, yc, float(np.hypot(xc - 0.0, yc - 5.0)))
    assert circle_in_domain(g, corner, on_edge_ok=True)
    # a larger circle from the same centre hits x = 0 below the ground surface
    cut = Circle(xc, yc, corner.R + 2.0)
    assert float(cut.y_lower(0.0)) < 5.0 - 1e-3
    assert not circle_in_domain(g, cut, on_edge_ok=True)
