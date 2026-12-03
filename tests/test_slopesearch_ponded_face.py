"""Slope Search geometry and water standing against a vertical face at the
end of the sliding mass (both 1 Dec 2026)."""
import math

import numpy as np
import pytest

from slidevibes import Circle
from slidevibes.geometry import Ground, Material, Region
from slidevibes.lem import build_slices, ponded_loads
from slidevibes.slopesearch import SlopeSearchSpec, circle_from_toe, slope_search


def test_circle_from_toe_has_the_tangent_and_passes_both_points():
    T, U = np.array([100.0, 0.0]), np.array([60.0, 20.0])
    c = circle_from_toe(T, -20.0, U, toe_left=False)    # toe on the right
    assert math.hypot(T[0] - c.xc, T[1] - c.yc) == pytest.approx(c.R)
    assert math.hypot(U[0] - c.xc, U[1] - c.yc) == pytest.approx(c.R)
    # tangent at T is perpendicular to the radius and points 20 deg below
    # the horizontal, toward -x (into the slope)
    d = np.array([-math.cos(math.radians(20)), -math.sin(math.radians(20))])
    assert abs(d @ np.array([T[0] - c.xc, T[1] - c.yc])) < 1e-9
    assert c.yc > T[1]


def test_circle_curving_the_wrong_way_is_refused():
    T, U = np.array([100.0, 0.0]), np.array([60.0, -30.0])
    assert circle_from_toe(T, 10.0, U, toe_left=False) is None


def _slope():
    S = np.array([[0, 10], [20, 10], [40, 0], [60, 0]], float)
    poly = np.vstack([S, [[60, -20], [0, -20]]])
    return Ground(surface=S, regions=[Region(Material("s", 18, 5, 30), poly)], base_y=-20)


def test_slope_search_is_reproducible_and_finds_toe_circles():
    g = _slope()
    spec = SlopeSearchSpec(samples=300, limits=((0.0, 60.0),), n_slices=20, toe_left=False)
    from slidevibes.gridsearch import evaluate_circle
    ev = lambda c, iv: evaluate_circle(g, c, 20, ("bishop",), interval=iv)  # noqa: E731
    r1 = slope_search(g, spec, evaluator=ev)
    r2 = slope_search(g, spec, evaluator=ev)
    assert r1.n_valid > 50
    assert r1.best("bishop")[1] == r2.best("bishop")[1]
    # every toe-side (right) end lies in the toe half, by length, of the
    # limits: total length 62.36, half at x = 28.5 on the slope face
    from slidevibes.geometry import circle_ground_interval
    for r in r1.records:
        iv = circle_ground_interval(g, Circle(r.center[0], r.center[1], r.radius))
        assert iv[1] >= 28.5 - 1e-6


def test_water_against_a_vertical_face_at_the_end_of_the_mass():
    # ground: bench at y = 6 for x < 6, vertical face to y = 9, flat above;
    # water table at y = 9 (the bench is under 3 m of water)
    S = np.array([[0, 6], [6, 6], [6 + 2e-8, 12], [30, 12]], float)
    poly = np.vstack([S, [[30, -10], [0, -10]]])
    g = Ground(surface=S, regions=[Region(Material("s", 20, 0, 34), poly)], base_y=-10,
               phreatic=np.array([[0.0, 9.0], [30.0, 9.0]]))
    c = Circle(-4.9, 20.5, math.hypot(6 + 4.9, 20.5 - 6.5))   # enters the face at y = 6.5
    sl = build_slices(g, c, 25, interval=(6.0, 20.0))
    loads = ponded_loads(g, sl, c)
    face = [q for q in loads if abs(q.fy) < 1e-12]
    assert len(face) == 1
    h = 9.0 - 6.5
    assert face[0].fx == pytest.approx(0.5 * g.gamma_w * h * h, rel=1e-6)
    assert face[0].y == pytest.approx(6.5 + h / 3.0, rel=1e-6)


def test_circle_leaving_through_the_model_side_is_not_in_the_domain():
    # #052-3 geometry: the circle Bishop picked before 1 Dec 2026 runs into
    # the left model boundary (x = -20) 6 m below the ground
    from slidevibes.gridsearch import circle_in_domain
    S = np.array([[-20, 0], [0, 0], [6, 3], [18, 9], [30, 15], [50, 15]], float)
    poly = np.vstack([S, [[50, -20], [-20, -20]]])
    g = Ground(surface=S, regions=[Region(Material("s", 18.8, 20, 18), poly)], base_y=-20)
    bad = Circle(-4.776793450800458, 33.012984479340574, 41.897191328812184)
    good = Circle(10.91063799780774, 23.208339823960443, 32.106)
    assert not circle_in_domain(g, bad, on_edge_ok=True, ignore_base=True)
    assert circle_in_domain(g, good, on_edge_ok=True, ignore_base=True)


def test_arc_below_an_inclined_model_base_is_rejected():
    """#020: the External Boundary's lower edge rises from (0, 0) to (150, 15);
    a circle reaching y = 2.5 at x = 103.5 runs outside the model (Slide:
    error -103) although it clears the lowest base point."""
    from slidevibes import Circle
    from slidevibes.geometry import arc_above_base, circle_ground_interval, lower_boundary
    S = np.array([[0, 20], [55, 20], [75, 30], [95, 40], [100, 40], [145, 70], [150, 70],
                  [240, 70]], float)
    ring = np.array([[0, 0.5], [0, 0], [150, 15], [240, 15], [240, 70]] + S[::-1].tolist(), float)
    g = Ground(surface=S, regions=[Region(Material("s", 18, 5, 30), ring)], base_y=0.0,
               bottom=lower_boundary(ring))
    bad = Circle(103.542309864566, 78.5267652643039, 76.0377412061076)
    good = Circle(70.7015436749591, 106.675993426824, 88.0866976040365)   # Slide's critical
    assert not arc_above_base(g, bad, *circle_ground_interval(g, bad))
    assert arc_above_base(g, good, *circle_ground_interval(g, good))


def test_janbu_simplified_and_power_curve_b1_match_slide_040():
    """Slide's solved #040 (power-curve soil, specified 5-slice surface):
    Janbu simplified 0.944299, corrected 1.01803 (b1 = 0.50 for a curved
    envelope).  The manual labels 0.944 'Janbu Corrected' (erratum)."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    f = root.parent / "Slope Stability Verification" / "slope stability #040.slim"
    if not f.exists():
        pytest.skip("model file not available")
    sys.path.insert(0, str(root / "verification"))
    from run_slim_batch import analyse
    v = analyse(str(f))["best"]["values"]
    assert v["janbu_simpl"] == pytest.approx(0.944299, rel=2e-4)
    assert v["janbu"] == pytest.approx(1.01803, rel=2e-4)
    # Bishop about the observed automatic axis (run_slim_batch.auto_axis):
    # Slide 1.02416 about (104.7, 128.9)
    assert v["bishop"] == pytest.approx(1.02416, rel=2e-4)


def test_ordinary_uses_w_minus_ub_cos_alpha():
    """Ordinary: N' = (W - u b) cos(a) (Slide's form, #012)."""
    from slidevibes import Circle
    from slidevibes.lem import build_slices, fellenius_solve
    S = np.array([[0, 10], [20, 10], [40, 0], [60, 0]], float)
    poly = np.vstack([S, [[60, -20], [0, -20]]])
    g = Ground(surface=S, regions=[Region(Material("s", 20, 5, 30), poly)], base_y=-20,
               phreatic=np.array([[0.0, 8.0], [60.0, -1.0]]))
    c = Circle(35.0, 30.0, 33.0)
    sl = build_slices(g, c, 30)
    n = (sl.weight - sl.pore * sl.b) * sl.cos_a
    # no friction where the total base normal N' + u l is tensile
    # (lem.NO_TENSION_FRICTION)
    n = np.where(n + sl.pore * sl.dl < 0.0, 0.0, n)
    f = np.sum(sl.c_force + n * sl.tan_phi) / np.sum(sl.weight * sl.drive_sin)
    assert fellenius_solve(sl, circle=c).F == pytest.approx(f, rel=1e-12)


def test_m_alpha_below_02_is_rejected_as_in_slide_012():
    """Slide's #012 gives error -112 on this circle for Bishop and Janbu."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    p = root.parent / "slide_runs" / "2026-11-29b" / "slope stability #012.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    sys.path.insert(0, str(root / "verification"))
    from compare_slide_circles import batch_evaluator
    from slidevibes import Circle
    _, ev = batch_evaluator(str(p))
    v = ev(Circle(25.19319818767, 14.87154601134, 7.440002639467354), None)
    assert v["status"]["bishop"] == "m_alpha_below_0.2"
    assert not np.isfinite(v["bishop"]) or v["bishop"] is None
