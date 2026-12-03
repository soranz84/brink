"""Verification of non-circular (polyline) slip surfaces.

Two independent anchors, neither of which needs another piece of software:

1. **Closed form for a planar surface.**  On a straight slip plane every slice
   has the same base inclination, so Bishop, Fellenius, Janbu (simplified and
   corrected, whose correction factor is 1 for a plane) and the moment equations
   all reduce to the same wedge formula
   ``F = [c L + W cos(alpha) tan(phi)] / [W sin(alpha)]``.  The engine must
   reproduce it exactly from the geometry alone.

2. **A circle described as a polyline.**  Sampling an already-verified circular
   surface densely and analysing it as a non-circular surface must return the
   circular results.  This ties the general machinery to the verifications of
   VRP-01/02/03 rather than to itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from slidevibes import Circle, Ground, Material, Region
from slidevibes.geometry import PolylineSurface, circle_ground_interval
from slidevibes.lem import (bishop, build_slices, fellenius, janbu_corrected,
                            surface_ground_interval)

C_, PHI_, GAM = 15.0, 25.0, 20.0


def slope(c: float = C_) -> Ground:
    """Homogeneous slope, crest y = 15 for x <= 0, face to the toe at (20, 0)."""
    surf = [(-40.0, 15.0), (0.0, 15.0), (20.0, 0.0), (60.0, 0.0)]
    poly = surf + [(60.0, -20.0), (-40.0, -20.0)]
    return Ground(np.array(surf), [Region(Material("s", GAM, c, PHI_), np.array(poly))],
                  base_y=-20.0, pwp_ratio=0.0)


def planar_wedge(c: float = C_) -> tuple[Ground, PolylineSurface, float]:
    """The toe-to-crest plane and its closed-form factor of safety."""
    g = slope(c)
    plane = PolylineSurface(np.array([(-10.0, 15.0), (20.0, 0.0)]))
    wedge = np.array([(20.0, 0.0), (0.0, 15.0), (-10.0, 15.0)])
    xs, ys = wedge[:, 0], wedge[:, 1]
    area = 0.5 * abs(np.sum(xs * np.roll(ys, -1) - np.roll(xs, -1) * ys))
    W = GAM * area
    L = float(np.hypot(30.0, 15.0))
    alpha = np.arctan2(15.0, 30.0)
    F = (c * L + W * np.cos(alpha) * np.tan(np.radians(PHI_))) / (W * np.sin(alpha))
    return g, plane, F


# ---------------------------------------------------------------------------
# 1. closed form for a plane
# ---------------------------------------------------------------------------
def test_planar_surface_matches_the_closed_form():
    g, plane, F_ref = planar_wedge()
    iv = surface_ground_interval(g, plane)
    assert iv is not None
    for n in (10, 40, 200):
        sl = build_slices(g, plane, n_slices=n, interval=iv)
        assert fellenius(sl) == pytest.approx(F_ref, rel=1e-9)
        # Bishop: exact unless a slice base is in tension.  Since 1 Dec 2026
        # a base in tension has no frictional strength (lem.NO_TENSION_FRICTION,
        # observed in Slide); near the crest of this cohesive wedge N' < 0
        # (W -> 0 against c'l sin(a)/F), so Bishop is slightly ABOVE the
        # closed form (+0.137 % from 40 slices on; never below).
        fb = bishop(sl)
        assert F_ref * (1 - 1e-9) <= fb <= F_ref * 1.002


def test_planar_surface_janbu_correction_is_unity():
    """Janbu's f0 is 1 for a straight surface: d = 0 above its own chord.
    (Cohesionless: no crest slice in tension, see the test above.)"""
    g, plane, F_ref = planar_wedge(c=0.0)
    iv = surface_ground_interval(g, plane)
    sl = build_slices(g, plane, n_slices=40, interval=iv)
    f_corr, f0, d, L = janbu_corrected(sl, plane)
    assert f0 == pytest.approx(1.0, abs=1e-9)
    assert d == pytest.approx(0.0, abs=1e-6)
    assert f_corr == pytest.approx(F_ref, rel=1e-9)


def test_slice_count_independence_on_a_plane():
    # cohesionless: with cohesion the crest slices are in tension (no friction)
    g, plane, _ = planar_wedge(c=0.0)
    iv = surface_ground_interval(g, plane)
    vals = [bishop(build_slices(g, plane, n_slices=n, interval=iv)) for n in (5, 20, 80, 300)]
    assert max(vals) - min(vals) < 1e-9


# ---------------------------------------------------------------------------
# 2. a circle described as a polyline
# ---------------------------------------------------------------------------
def verified_circle() -> tuple[Ground, Circle, tuple[float, float]]:
    """The ACADS 1(a) published critical circle (verified in VRP-01)."""
    surf = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
    poly = surf + [(70.0, 20.0), (20.0, 20.0)]
    g = Ground(np.array(surf), [Region(Material("s", 20.0, 3.0, 19.6), np.array(poly))],
               base_y=20.0, pwp_ratio=0.0)
    c = Circle(29.104, 55.527, 30.527)
    return g, c, circle_ground_interval(g, c)


def test_circle_as_polyline_reproduces_the_circular_result():
    g, c, iv = verified_circle()
    # chord form of the circle (arm=None): a polyline has no centre, so it
    # takes the chord-exact moment arms; the circle's published form (shear
    # at R, since 1 Dec 2026) differs by O((b/R)^2), checked separately
    from dataclasses import replace
    sl_c = replace(build_slices(g, c, n_slices=80, interval=iv), arm=None)
    ref = {"fellenius": fellenius(sl_c), "bishop": bishop(sl_c),
           "janbu": janbu_corrected(sl_c, c)[0]}

    x = np.linspace(iv[0], iv[1], 2000)
    pl = PolylineSurface(np.column_stack([x, c.y_lower(x)]))
    sl_p = build_slices(g, pl, n_slices=80, interval=iv)
    got = {"fellenius": fellenius(sl_p), "bishop": bishop(sl_p),
           "janbu": janbu_corrected(sl_p, pl)[0]}

    for k in ref:
        assert got[k] == pytest.approx(ref[k], abs=1e-6)


def test_circle_polyline_is_not_a_trivial_construction():
    """A different polyline over the same span must give a different answer.

    Guards against the general path silently ignoring the surface shape.

    The comparison surface is a two-segment (bilinear) wedge through the same
    entry and exit points, dipping to y = 23 m, below the circle.  An earlier
    version used a *horizontal* line: that surface has no driving force, F is
    undefined, and the test only passed because the solver used to return
    ``inf`` there (``|inf - 0.987| > 0.01``).  The solver now returns ``nan``
    for a non-driving mass, so the test needs a surface that defines a failing
    mass; both values are asserted finite so it cannot pass vacuously again.
    """
    g, c, iv = verified_circle()
    x0, x1 = iv
    y0 = float(g.y_top(np.array([x0]))[0])
    y1 = float(g.y_top(np.array([x1]))[0])
    wedge = PolylineSurface(np.array([[x0, y0], [38.0, 23.0], [x1, y1]]))
    sl_wedge = build_slices(g, wedge, n_slices=60, interval=iv)
    assert sl_wedge is not None
    sl_circ = build_slices(g, c, n_slices=60, interval=iv)
    f_wedge, f_circ = bishop(sl_wedge), bishop(sl_circ)
    assert np.isfinite(f_wedge) and np.isfinite(f_circ)
    assert abs(f_wedge - f_circ) > 0.01


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def test_end_segments_extend_to_the_ground():
    g = slope()
    short = PolylineSurface(np.array([(-8.0, 13.0), (18.0, 1.0)]))
    ext = short.with_ends_on_ground(g)
    # both daylight points must sit on the ground surface; the interior points
    # of the specified surface are untouched
    for x, y in (ext.points[0], ext.points[-1]):
        assert abs(g.y_top(np.array([x]))[0] - y) < 0.02
    assert ext.points.shape[0] == short.points.shape[0] + 2


def test_polyline_rejects_decreasing_x():
    with pytest.raises(ValueError):
        PolylineSurface(np.array([(1.0, 0.0), (0.0, 0.0)]))
