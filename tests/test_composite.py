"""Composite surfaces (Slide Tutorial Manual, Composite Surfaces Tutorial):
a circle that goes below the lower edge of the External Boundary conforms to
it; moments about the circle centre with each slice's own lever arms
(lem.general_arms, Fredlund & Krahn 1977)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from slidevibes import Circle
from slidevibes.geometry import CompositeSurface, circle_ground_interval, lower_boundary
from slidevibes.lem import (bishop_solve, build_slices, fellenius_solve,
                            morgenstern_price_solve)

sys.path.insert(0, str(Path(__file__).parent))
from test_vp03 import make_ground  # noqa: E402

CIRCLES = [Circle(35.0, 45.0, 22.0), Circle(38.0, 50.0, 27.0), Circle(30.0, 40.0, 16.0)]


def test_lower_boundary_of_a_polygon():
    ring = np.array([[0, 16], [0, 15], [180, 15], [180, 16], [180, 20], [140, 20],
                     [60, 60], [0, 60]], float)
    np.testing.assert_allclose(lower_boundary(ring), [[0, 15], [60, 15], [140, 15], [180, 15]])
    ring2 = np.array([[0, 0], [10, -2], [20, 1], [20, 10], [0, 10]], float)
    np.testing.assert_allclose(lower_boundary(ring2), [[0, 0], [10, -2], [20, 1]])


def test_surface_is_max_of_circle_and_boundary_with_kinks():
    c = Circle(50.0, 40.0, 30.0)                      # bottom of circle at y = 10
    comp = CompositeSurface(c, np.array([[0.0, 15.0], [100.0, 15.0]]))
    xs = np.linspace(25, 75, 51)
    np.testing.assert_allclose(comp.y_lower(xs), np.maximum(c.y_lower(xs), 15.0))
    k = comp.kinks(25.0, 75.0)
    half = np.sqrt(30.0 ** 2 - 25.0 ** 2)             # circle meets y = 15
    np.testing.assert_allclose(k, [50 - half, 50 + half], atol=1e-9)


@pytest.mark.parametrize("n", [40, 200])
def test_general_moments_reduce_to_the_circle(n):
    """A composite surface that never meets the boundary is the circle; the
    general arms differ from the circular formula only at second order in the
    slice angle (chord vs arc), so the gap shrinks with more slices.

    Since 1 Dec 2026 the plain circle takes the base shear at the radius R
    (published Bishop / Fredlund-Krahn form, ``SliceSet.drive_sin``) while a
    composite surface keeps the chord-exact arms; the comparison is therefore
    made with the circle's chord form (``arm=None``), the same mechanics."""
    from dataclasses import replace
    g = make_ground()
    tol = 1e-4 if n == 40 else 5e-6
    for c in CIRCLES:
        comp = CompositeSurface(c, np.array([[-1e3, -1e4], [1e3, -1e4]]))
        iv = circle_ground_interval(g, c)
        s1, s2 = build_slices(g, c, n, interval=iv), build_slices(g, comp, n, interval=iv)
        s1 = replace(s1, arm=None)
        for solve in (lambda s, cc: fellenius_solve(s, circle=cc),
                      lambda s, cc: bishop_solve(s, circle=cc),
                      lambda s, cc: morgenstern_price_solve(s, "constant", circle=cc),
                      lambda s, cc: morgenstern_price_solve(s, "half_sine", circle=cc)):
            a, b = solve(s1, c).F, solve(s2, comp).F
            assert b == pytest.approx(a, rel=tol)


class _MovedMomentPoint(CompositeSurface):
    """Same surface, moments taken about another point."""
    def __init__(self, circle, bottom, dx, dy):
        super().__init__(circle, bottom)
        self._d = (dx, dy)

    @property
    def xc(self):
        return self.circle.xc + self._d[0]

    @property
    def yc(self):
        return self.circle.yc + self._d[1]


def test_spencer_independent_of_moment_point_on_composite_surface():
    """Spencer satisfies force and moment equilibrium, so its factor of safety
    cannot depend on the moment point; Bishop (moment only) may."""
    g = make_ground()
    c = Circle(36.0, 44.0, 30.0)
    y_bot = c.yc - c.R + 6.0                     # boundary cuts the circle
    bottom = np.array([[-100.0, y_bot], [200.0, y_bot]])
    iv = circle_ground_interval(g, c)
    comp = CompositeSurface(c, bottom)
    assert comp.is_composite(*iv)
    sl = build_slices(g, comp, 60, interval=iv)
    f0 = morgenstern_price_solve(sl, "constant", circle=comp)
    assert f0.ok
    for dx, dy in ((5.0, 0.0), (0.0, 8.0), (-7.0, 3.0)):
        moved = _MovedMomentPoint(c, bottom, dx, dy)
        f1 = morgenstern_price_solve(build_slices(g, moved, 60, interval=iv), "constant",
                                     circle=moved)
        assert f1.ok and f1.F == pytest.approx(f0.F, rel=1e-6)
