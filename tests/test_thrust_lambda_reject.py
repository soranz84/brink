"""lem.MP_THRUST_LAMBDA_REJECT (23 Dec 2026; tested, not adopted, off by default):
a Spencer/GLE root on a non-circular surface is rejected when |lambda|
exceeds the limit and the line of thrust lies outside the sliding mass on
every boundary where it is defined.  Circles are never affected.

The thrust condition is forced here by replacing lem.thrust_inside (a
synthetic slope whose thrust really leaves the mass everywhere is hard to
build); the real cases are #062-dry-noncirc and #072 case 2b Spencer
(lambda 5.5 and 5.9; see the comment at the switch)."""
from __future__ import annotations

import numpy as np

from brink import Circle, Ground, Material, Region
from brink import lem
from brink.analysis import _moment_surface
from brink.geometry import PolylineSurface
from brink.lem import build_slices, morgenstern_price_solve


def _ground():
    surf = np.array([(0.0, 10.0), (20.0, 10.0), (40.0, 0.0), (80.0, 0.0)])
    poly = np.vstack([surf, [(80.0, -15.0), (0.0, -15.0)]])
    return Ground(surf, [Region(Material("s", 20.0, 10.0, 30.0), poly)], base_y=-15.0,
                  phreatic=np.array([(0.0, 6.0), (80.0, -1.0)]), gamma_w=9.81)


def _poly():
    """A polyline with the moment point the analysis gives it
    (analysis._moment_surface: GeneralSurface, as the solver receives it)."""
    p = PolylineSurface(np.array([(14.0, 10.0), (22.0, 4.0), (34.0, 0.5),
                                  (44.0, -0.5), (50.0, 0.0)]))
    return p, _moment_surface(p, None)


def _outside_everywhere(tl):
    return (0, 5)


def test_off_by_default():
    assert lem.MP_THRUST_LAMBDA_REJECT is None
    assert lem.SolveStatus.MP_THRUST_STEEP in lem.STATUS_MESSAGES


def test_rejects_steep_root_on_polyline_with_thrust_outside(monkeypatch):
    g, (p, s) = _ground(), _poly()
    sl = build_slices(g, p, n_slices=30)
    ref = morgenstern_price_solve(sl, "constant", circle=s)
    assert ref.ok
    lam = abs(ref.mp_state[2])
    monkeypatch.setattr(lem, "thrust_inside", _outside_everywhere)
    # limit above |lambda|: kept (only the diagnostic warning is added)
    monkeypatch.setattr(lem, "MP_THRUST_LAMBDA_REJECT", lam + 1.0)
    kept = morgenstern_price_solve(sl, "constant", circle=s)
    assert kept.ok and kept.F == ref.F
    # limit below |lambda|: the root is rejected.  The solver then tries its
    # other candidate roots, so the status reported can be that of the last
    # candidate (here mp_denominator_below_0.2) rather than MP_THRUST_STEEP.
    monkeypatch.setattr(lem, "MP_THRUST_LAMBDA_REJECT", 0.5 * lam)
    rej = morgenstern_price_solve(sl, "constant", circle=s)
    assert not rej.ok and np.isnan(rej.F)


def test_thrust_inside_somewhere_is_kept(monkeypatch):
    g, (p, s) = _ground(), _poly()
    sl = build_slices(g, p, n_slices=30)
    ref = morgenstern_price_solve(sl, "constant", circle=s)
    assert ref.ok
    monkeypatch.setattr(lem, "thrust_inside", lambda tl: (1, 5))
    monkeypatch.setattr(lem, "MP_THRUST_LAMBDA_REJECT", 0.0)
    assert morgenstern_price_solve(sl, "constant", circle=s).F == ref.F


def test_circles_are_not_affected(monkeypatch):
    g, c = _ground(), Circle(30.0, 25.0, 27.0)
    sl = build_slices(g, c, n_slices=40)
    ref = morgenstern_price_solve(sl, "constant", circle=c, kh=0.1)
    monkeypatch.setattr(lem, "thrust_inside", _outside_everywhere)
    monkeypatch.setattr(lem, "MP_THRUST_LAMBDA_REJECT", 0.0)
    assert morgenstern_price_solve(sl, "constant", circle=c, kh=0.1).F == ref.F
