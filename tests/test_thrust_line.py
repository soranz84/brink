"""Line of thrust of Spencer/GLE roots and its warning (lem.thrust_line,
lem.MP_THRUST_DIAGNOSTIC; 16 Dec 2026, GitHub issue #5).  Nothing is
rejected; a root whose thrust is outside the sliding mass on every boundary
carries a warning."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from brink import lem
from brink.geometry import Circle, Ground, Material, PolylineSurface, Region, circle_ground_interval

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT.parent / "Slope Stability Verification"


def _slope():
    S = np.array([[0, 20], [20, 20], [40, 10], [70, 10]], float)
    poly = np.array([[0, 20], [20, 20], [40, 10], [70, 10], [70, 0], [0, 0]], float)
    return Ground(S, [Region(Material("clay", 19, 10, 25), poly)], base_y=0)


def _solve(g, surf, kind="constant", loads=None):
    iv = (circle_ground_interval(g, surf) if isinstance(surf, Circle)
          else lem.surface_ground_interval(g, surf))
    sl = lem.build_slices(g, surf, n_slices=30, interval=iv)
    arm = surf
    if not isinstance(surf, Circle):
        from brink.geometry import GeneralSurface
        pts = surf.points
        arm = GeneralSurface(surf, float(pts[:, 0].mean()), float(pts[:, 1].max()) + 30.0, 30.0)
    sol = lem.morgenstern_price_solve(sl, kind, loads=loads, circle=arm)
    assert sol.ok
    return sl, sol, arm


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_circle_closes_and_thrust_inside(kind):
    """The per-slice moment march closes on the solvers' global moment
    equation to round-off; on a plain slope the thrust lies inside the mass
    away from the ends and no warning is given."""
    g = _slope()
    sl, sol, c = _solve(g, Circle(45.0, 40.0, 32.0), kind)
    tl = lem.thrust_line(sl, sol, circle=c)
    assert abs(tl["closure"]) < 1e-9
    inside, defined = lem.thrust_inside(tl)
    assert defined >= 20 and inside >= 0.8 * defined
    assert not any("line of thrust" in w for w in sol.warnings)


def test_polyline_with_point_load_closes():
    """A non-circular surface with a point load (horizontal and vertical
    parts) on the crest: the march still closes."""
    g = _slope()
    surf = PolylineSurface(np.array([[12, 20], [22, 12], [34, 7], [44, 9], [48, 10]], float))
    ld = [lem.PointLoad(fx=15.0, fy=-40.0, x=16.0, y=20.0)]
    sl, sol, arm = _solve(g, surf, loads=ld)
    tl = lem.thrust_line(sl, sol, loads=ld, circle=arm)
    assert abs(tl["closure"]) < 1e-9


def test_thrust_inside_counts():
    tl = {"y_slip": np.zeros(5), "y_ground": np.full(5, 10.0),
          "y_thrust": np.array([np.nan, -1.0, 3.0, 12.0, np.nan]),
          "E": np.array([0.0, 5.0, 5.0, 5.0, 0.0])}
    assert lem.thrust_inside(tl) == (1, 3)
    tl["y_thrust"][2] = -2.0
    assert lem.thrust_inside(tl) == (0, 3)
    tl["E"][1] = -5.0                  # a boundary in tension is not counted
    assert lem.thrust_inside(tl) == (0, 2)
    assert lem.thrust_inside(None) is None


def test_warning_on_072_case2b_spencer_root():
    """Slide's #072 case 2b, non-circular (model file not distributed): the
    batch's critical Spencer root (F 0.906 against the published 1.632,
    lambda 5.33) has its thrust below the slip surface on every boundary;
    it is kept, with the warning.  The batch of 15 Dec was sliced with the
    rounding allocation, which is used here to reproduce its root (with the
    Webster allocation, the default since 24 Dec 2026, the same surface gives
    0.8900 with lambda 5.94).  Since 30 Dec 2026 the root is not accepted any
    more (MP_FALSE_SOLUTION); that rule is off here to test the warning."""
    name = "#072_-_duncan_page101_figure_6-39_case2b_noncircular.slim"
    if not (VER / f"slope stability {name}").exists():
        pytest.skip("verification model not available")
    batch = ROOT / "results" / "slim" / "batch_2026-12-15b_branch-early-stop.json"
    rec = next(r for r in json.loads(batch.read_text()) if r["file"].endswith(name))
    crit = rec["best"]["critical_by_method"]["spencer"]
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    seen = []
    real = lem.morgenstern_price_solve

    def wrapped(*a, **k):
        s = real(*a, **k)
        if s.ok:
            seen.append(s)
        return s
    lem.morgenstern_price_solve = wrapped
    alloc, second = lem.NONCIRC_SLICE_ALLOCATION, lem.MP_SECOND_TENSION
    lem.NONCIRC_SLICE_ALLOCATION, lem.MP_SECOND_TENSION = "round", None
    try:
        g, ev = batch_evaluator(str(VER / f"slope stability {name}"))
        surf = PolylineSurface(np.asarray(crit["surface"], float))
        v = ev(surf, lem.surface_ground_interval(g, surf))
    finally:
        lem.morgenstern_price_solve = real
        lem.NONCIRC_SLICE_ALLOCATION, lem.MP_SECOND_TENSION = alloc, second
    assert v["spencer"] == pytest.approx(crit["F"], rel=1e-9)
    hit = [s for s in seen if abs(s.F - crit["F"]) < 1e-9]
    assert hit and any("line of thrust lies outside" in w for w in hit[-1].warnings)
