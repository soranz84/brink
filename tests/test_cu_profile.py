"""Undrained strength increasing linearly with depth (Slide material type 1, ctype 1/2).

The independent check uses the fact that for phi = 0 every slice method that
satisfies overall moment equilibrium about the centre reduces to

    F = R * integral(c ds) / integral(gamma * h(x) * (x - xc) dx),

which is evaluated here by direct quadrature along the arc, with no slices.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from slidevibes import Ground, Material, Region
from slidevibes.geometry import Circle
from slidevibes.lem import bishop, build_slices, fellenius

GAMMA, C_CRUST, C_TOP, RATE = 18.0, 30.0, 10.0, 2.0
SURF = [(0.0, 10.0), (20.0, 10.0), (30.0, 0.0), (60.0, 0.0)]


def interface(x):
    return 3.0 - 0.15 * np.asarray(x, dtype=float)


def _ground() -> Ground:
    crust = Material("crust", GAMMA, C_CRUST, 0.0)
    clay = Material("clay", GAMMA, C_TOP, 0.0, cu_rate=RATE)
    # the clay is split into two triangles-ish pieces sharing an internal edge,
    # as a meshed model is: that edge must not count as a layer top
    crust_poly = SURF + [(60.0, -6.0), (0.0, 3.0)]
    clay_a = [(0.0, 3.0), (60.0, -6.0), (0.0, -12.0)]
    clay_b = [(60.0, -6.0), (60.0, -12.0), (0.0, -12.0)]
    return Ground(np.array(SURF),
                  [Region(crust, np.array(crust_poly)),
                   Region(clay, np.array(clay_a)), Region(clay, np.array(clay_b))],
                  base_y=-12.0, pwp_ratio=0.0)


def test_layer_top_ignores_internal_mesh_edges():
    g = _ground()
    x = np.array([5.0, 30.0, 55.0, 59.0])
    y = np.array([-11.0, -5.0, -11.5, -7.0])
    np.testing.assert_allclose(g.layer_top("clay", x, y), interface(x), atol=1e-12)


def test_strength_follows_profile():
    g = _ground()
    x = np.array([10.0, 10.0, 40.0])
    y = np.array([5.0, -4.0, -9.0])
    c, tphi = g.strength_at(x, y)
    expect = [C_CRUST, C_TOP + RATE * (interface(10.0) + 4.0),
              C_TOP + RATE * (interface(40.0) + 9.0)]
    np.testing.assert_allclose(c, expect, rtol=0, atol=1e-9)
    np.testing.assert_allclose(tphi, 0.0)


def test_datum_profile_and_negative_cohesion_refused():
    from dataclasses import replace
    g = _ground()
    clay = Material("clay", GAMMA, C_TOP, 0.0, cu_rate=RATE, cu_datum=0.0)
    g2 = replace(g, regions=[g.regions[0], replace(g.regions[1], material=clay),
                             replace(g.regions[2], material=clay)])
    c, _ = g2.strength_at(np.array([10.0]), np.array([-4.0]))
    assert c[0] == pytest.approx(C_TOP + RATE * 4.0)
    weak = Material("clay", GAMMA, 1.0, 0.0, cu_rate=-1.0)
    g3 = replace(g, regions=[g.regions[0], replace(g.regions[1], material=weak),
                             replace(g.regions[2], material=weak)])
    with pytest.raises(ValueError, match="c < 0"):
        g3.strength_at(np.array([10.0]), np.array([-10.0]))


def _moment_ratio(circle: Circle) -> float:
    """phi = 0 factor of safety by quadrature, independent of the slice code."""
    xc, yc, R = circle.xc, circle.yc, circle.R
    x_in = xc - np.sqrt(R**2 - (10.0 - yc) ** 2)      # on the crest, y = 10
    x_out = xc + np.sqrt(R**2 - (0.0 - yc) ** 2)      # on the toe flat, y = 0
    th = np.linspace(np.arcsin((x_in - xc) / R), np.arcsin((x_out - xc) / R), 400001)
    tm = 0.5 * (th[1:] + th[:-1])
    xs, ys = xc + R * np.sin(tm), yc - R * np.cos(tm)
    top = interface(xs)
    c = np.where(ys >= top, C_CRUST, C_TOP + RATE * (top - ys))
    resist = R * np.sum(c * R * np.diff(th))
    xx = np.linspace(x_in, x_out, 400001)
    xm = 0.5 * (xx[1:] + xx[:-1])
    h = np.interp(xm, *np.array(SURF).T) - (yc - np.sqrt(R**2 - (xm - xc) ** 2))
    drive = np.sum(GAMMA * h * (xm - xc) * np.diff(xx))
    return resist / abs(drive)


def test_phi0_profile_matches_moment_quadrature():
    g = _ground()
    circle = Circle(24.0, 16.0, 19.0)
    ref = _moment_ratio(circle)
    sl = build_slices(g, circle, n_slices=400)
    assert bishop(sl) == pytest.approx(ref, rel=1e-4)
    assert fellenius(sl) == pytest.approx(ref, rel=1e-4)
    # and the profile matters: the constant-c reading gives a different answer
    flat = Material("clay", GAMMA, C_TOP, 0.0)
    from dataclasses import replace
    g0 = replace(g, regions=[g.regions[0], replace(g.regions[1], material=flat),
                             replace(g.regions[2], material=flat)])
    assert bishop(build_slices(g0, circle, n_slices=400)) < 0.97 * ref


SLIM = Path(__file__).resolve().parents[2] / "Slope Stability Verification"


@pytest.mark.skipif(not (SLIM / "slope stability #023.slim").exists(),
                    reason="verification model files not available")
def test_slim_reading_of_problem_23():
    """#23 (Low 1989): lower soil cu = 15 at its top and 30 at its bottom (manual Table 23.1)."""
    from slidevibes.slim import read_slim
    from slidevibes.slimmodel import build_ground
    g = build_ground(read_slim(str(SLIM / "slope stability #023.slim")))
    ys = [r.polygon[:, 1] for r in g.regions if r.material.name == "soil3"]
    lo, hi = min(y.min() for y in ys), max(y.max() for y in ys)
    xs = np.concatenate([r.polygon[:, 0] for r in g.regions if r.material.name == "soil3"])
    xm = float(np.median(xs))
    c, _ = g.strength_at(np.array([xm, xm]), np.array([hi - 1e-6, lo + 1e-6]))
    np.testing.assert_allclose(c, [15.0, 30.0], atol=1e-4)
