"""Arc touching the ground at a vertex (split into separate sliding masses)
and the bisector support-force orientation (both adopted 1 Dec 2026 from
the solved Slide files of #059 and #087-1)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from brink import Circle
from brink.geometry import Ground, Material, Region, circle_ground_interval, split_at_touch_points
from brink.reinforcement import Support, resolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
SOLVED = ROOT.parent / "slide_runs" / "2026-12-01"


def _wall_ground():
    # #059 geometry: lower slope, flat bench, 20 ft vertical wall at x = 0, upper slope
    S = np.array([[-50, -14.559], [-10, 0], [0, 0], [9e-8, 20], [40, 34.559]], float)
    poly = np.vstack([S, [[40, -30], [-50, -30]]])
    return Ground(surface=S, regions=[Region(Material("s", 120, 0, 30), poly)], base_y=-30)


def test_circle_through_the_toe_vertex_is_split_in_two_masses():
    g = _wall_ground()
    c = Circle(-25.0750618760013, 24.1851034554893, 34.8378810321561)   # Slide's Bishop circle
    iv = circle_ground_interval(g, c)
    pieces = split_at_touch_points(g, c, iv)
    assert len(pieces) == 2
    assert pieces[0][1] == 0.0 and pieces[1][0] == 0.0          # snapped to the vertex
    assert pieces[1][1] == pytest.approx(9.75705373513513, abs=1e-6)   # Slide's x2


def test_ordinary_circle_is_not_split():
    g = _wall_ground()
    c = Circle(20.0, 60.0, 45.0)
    iv = circle_ground_interval(g, c)
    assert split_at_touch_points(g, c, iv) == [iv]


def test_bisector_orientation_halves_the_angle_to_the_tangent():
    # horizontal element; circle tangent at the crossing inclined at 72 deg
    c = Circle(-5.71259686972846, 20.4317167374193, 18.5472155609182)
    s = Support(head=(8.7, 14.7), tip=(15.0, 14.7), kind="geotextile", tensile=10.0,
                orientation="bisector")
    r = resolve([s], c)
    assert len(r) == 1
    ang = np.degrees(np.arctan2(r[0].direction[1], r[0].direction[0]))
    assert ang == pytest.approx(36.0, abs=0.1)        # Slide #087-1: 35.9 deg


def test_tangent_orientation_follows_the_slip_surface():
    # same crossing: the circle's tangent is inclined at 72 deg (8 Dec 2026, fo_flag 2)
    c = Circle(-5.71259686972846, 20.4317167374193, 18.5472155609182)
    s = Support(head=(8.7, 14.7), tip=(15.0, 14.7), kind="geotextile", tensile=10.0,
                orientation="tangent")
    r = resolve([s], c)
    assert len(r) == 1
    ang = np.degrees(np.arctan2(r[0].direction[1], r[0].direction[0]))
    assert ang == pytest.approx(72.0, abs=0.1)


def test_unknown_orientation_is_refused():
    c = Circle(-5.71259686972846, 20.4317167374193, 18.5472155609182)
    s = Support(head=(8.7, 14.7), tip=(15.0, 14.7), kind="geotextile", tensile=10.0,
                orientation="fo_flag 4")
    with pytest.raises(ValueError):
        resolve([s], c)


@pytest.mark.skipif(not (SOLVED / "slope stability #059-slope5.slim").exists(),
                    reason="solved Slide file not available")
def test_059_bishop_on_slides_critical_circle():
    from compare_slide_circles import batch_evaluator
    _, ev = batch_evaluator(str(SOLVED / "slope stability #059-slope5.slim"))
    v = ev(Circle(-25.0750618760013, 24.1851034554893, 34.8378810321561))
    assert v["bishop"] == pytest.approx(0.582417, rel=0.005)


def test_geosynthetic_pullout_and_stripping_match_slide_087():
    # Slide's #087-1 output, layer 1 on its critical Bishop circle:
    # F1 (pullout) = 17.9323, F2 (tensile) = 10, F3 (stripping) = 58.7801
    p = SOLVED / "slope stability #087-1 (circular).slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from compare_slide_circles import batch_evaluator
    from brink.reinforcement import _geosynthetic_options, _segment_crossing
    from brink.slim import read_slim
    g, _ = batch_evaluator(str(p))
    s = read_slim(str(p)).supports()[0]
    c = Circle(-5.71259686972846, 20.4317167374193, 18.5472155609182)
    a, b = np.array(s.head), np.array(s.tip)
    t = _segment_crossing(c, s.head, s.tip)
    o = _geosynthetic_options(s, g, a, b, a + t * (b - a), True)
    assert s.anchorage == "face"
    assert o["tensile"] == pytest.approx(10.0)
    assert o["pullout"] == pytest.approx(17.9323, rel=0.005)
    assert o["stripping"] == pytest.approx(58.7801, rel=0.005)


def test_moment_arm_forms_converge_with_slice_count():
    """Published form (weight on the slice centreline, base shear at R) and
    chord-exact form differ by O((b/R)^2): the gap falls ~4x per halving."""
    from dataclasses import replace
    from brink.lem import bishop_solve, build_slices
    g = _wall_ground()
    c = Circle(20.0, 60.0, 45.0)
    iv = circle_ground_interval(g, c)
    gaps = []
    for n in (10, 20, 40):
        sl = build_slices(g, c, n, interval=iv)
        gaps.append(abs(bishop_solve(sl).F - bishop_solve(replace(sl, arm=None)).F))
    assert gaps[0] > 0
    assert gaps[1] < 0.4 * gaps[0] and gaps[2] < 0.4 * gaps[1]


@pytest.mark.parametrize("name,bishop", [("#065", 2.71949), ("#069", 2.01064)])
def test_usace_specified_circles_match_slides_solved_output(name, bishop):
    """Slide's solved #065/#069 (9 slices of up to 58 ft): ponded water with
    the water's edge inside a slice, weight moment on the centreline and
    shear at R.  Bishop within 0.15 % with our own slicing."""
    p = ROOT.parent / "slide_runs" / "2026-12-01b" / f"slope stability {name}-circular.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from run_slim_batch import analyse
    v = analyse(str(p))["specified"][0]["values"]
    assert v["bishop"] == pytest.approx(bishop, rel=0.0015)


def test_two_set_auto_refine_first_iteration_matches_slide_087():
    """Observed rule (user decision 1 Dec 2026): 3 + 7 divisions over the two
    sets of #087-1, midpoints as in Slide's output, cross-set pairs only."""
    from brink.autorefine import (AutoRefineSpec, _Surface, _allocate, _divide,
                                       _midpoint, auto_refine)
    S = np.array([[0, 6], [6, 6], [6 + 2e-8, 9], [6.3, 9], [7.2, 9], [7.2 + 2e-8, 12],
                  [7.5, 12], [8.4, 12], [8.4 + 2e-8, 15], [8.7, 15], [24, 15]], float)
    poly = np.vstack([S, [[24, 0], [0, 0]]])
    g = Ground(surface=S, regions=[Region(Material("s", 18, 5, 30), poly)], base_y=0)
    sets = (((0.0, 6.0), (6.5, 9.0)), ((8.4, 15.0), (24.0, 15.0)))
    surf = _Surface(g)
    pieces = [[tuple(sorted((surf.s_of_point(*a), surf.s_of_point(*b))))] for a, b in sets]
    counts = _allocate([q[0][1] - q[0][0] for q in pieces], 10)
    assert counts == [3, 7]
    mids = [_midpoint(d) for q, k in zip(pieces, counts) for d in _divide(q, k)]
    slide = [1.5833, 4.75, 7.9167, 18.5143, 20.7429, 22.9714, 25.2, 27.4286, 29.6571, 31.8857]
    assert mids == pytest.approx(slide, abs=2e-4)
    spec = AutoRefineSpec(0.0, 6.5, 10, 2, 1, 50.0, sets=sets)
    seen = []
    auto_refine(g, spec, "bishop", lambda c: seen.append(c) or {"bishop": 1.0})
    # 21 cross-set pairs x 2 circles at most; never a pair within one set
    assert 0 < len(seen) <= 42


def test_087_bishop_with_tension_and_passive_geotextiles_matches_slide():
    """Slide #087-1 critical Bishop circle, 1.04029: passive geotextiles as
    full force vectors with their moment on the resisting side, no friction
    where the total base normal is tensile (1 Dec 2026)."""
    p = SOLVED / "slope stability #087-1 (circular).slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from compare_slide_circles import batch_evaluator
    _, ev = batch_evaluator(str(p))
    v = ev(Circle(-5.71259686972846, 20.4317167374193, 18.5472155609182))
    assert v["bishop"] == pytest.approx(1.04029, rel=0.002)


def test_031_passive_horizontal_geotextile_matches_slide():
    """Slide #031-1 (specified circle): Bishop 1.17634, passive support moment
    820 = T (yc - y); ours differs only by slicing (+0.09 %)."""
    p = ROOT.parent / "slide_runs" / "2026-12-01c" / "slope stability #031-1.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from run_slim_batch import analyse
    v = analyse(str(p))["specified"][0]["values"]
    assert v["bishop"] == pytest.approx(1.17634, rel=0.0015)


def test_059_ordinary_resolves_the_tieback_normal_to_the_base():
    """Slide #059 Ordinary critical 0.859125: the active tieback's force is
    resolved normal to the base (both components), N' = (W - u b) cos(a)."""
    import zipfile
    p = SOLVED / "slope stability #059-slope5.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from compare_slide_circles import batch_evaluator
    L = zipfile.ZipFile(p).read([n for n in zipfile.ZipFile(p).namelist()
                                 if n.endswith(".s01")][0]).decode("latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("* Global Minimum FS"))
    v = L[i + 1].split()
    _, ev = batch_evaluator(str(p))
    o = ev(Circle(*map(float, v[:3])))
    assert o["fellenius"] == pytest.approx(0.859125, rel=0.002)


def _ev(name, sub="2026-12-01"):
    p = ROOT.parent / "slide_runs" / sub / f"slope stability {name}.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from compare_slide_circles import batch_evaluator
    return batch_evaluator(str(p))[1]


def test_strength_floor_keeps_negative_friction_under_cohesion_023():
    """#023 Bishop critical 1.19175: a steep cohesive end slice with N' < 0
    keeps its negative friction (c'l + N' tan(phi) > 0); only the base
    strength as a whole is floored at zero (lem.STRENGTH_FLOOR)."""
    ev = _ev("#023", "2026-11-30f")
    import zipfile
    p = ROOT.parent / "slide_runs" / "2026-11-30f" / "slope stability #023.slim"
    z = zipfile.ZipFile(p)
    L = z.read([n for n in z.namelist() if n.endswith(".s01")][0]).decode("latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("* Global Minimum FS"))
    v = L[i + 2].split()
    assert ev(Circle(*map(float, v[:3])))["bishop"] == pytest.approx(1.19175, rel=0.001)


def test_run_choice_and_supports_on_the_analysed_run_087():
    """A circle meeting the ground four times: Slide analyses the wall-to-crest
    run (x 6.0 to 11.19), 1.12831; the geotextiles count only there."""
    ev = _ev("#087-1 (circular)")
    v = ev(Circle(0.902998221148476, 15.0, 10.2827160645658))
    assert v["bishop"] == pytest.approx(1.12831, rel=0.002)


def test_reverse_curvature_tension_crack_092():
    """reverse_curvature: 1 -- the arc ends at its horizontal diameter
    (x = xc + R = 12.317) with a vertical crack; Slide 1.15763."""
    ev = _ev("#092-1 (circular)")
    v = ev(Circle(2.83703565615722, 15.0, 9.4803750581285))
    assert v["bishop"] == pytest.approx(1.15763, rel=0.003)


def test_run_cut_off_by_the_model_side_is_not_a_sliding_mass():
    """A run of the arc below the ground that ends on the side of the model
    (arc still below the ground there) is rejected; #070 had a 0.014 ft
    sliver at x = 0 giving F = 0.07 against Slide's 1.60 (1 Dec 2026)."""
    from brink.geometry import circle_ground_runs
    S = np.array([[0, 15], [1, 15], [2, 10], [80, 10]], float)
    poly = np.vstack([S, [[80, -20], [0, -20]]])
    g = Ground(surface=S, regions=[Region(Material("s", 20, 5, 30), poly)], base_y=-20)
    c = Circle(40.0, 100.0, 95.0)           # below the ground at x = 0 and in the middle
    runs = circle_ground_runs(g, c)
    assert len(runs) == 1
    d = np.sqrt(95.0 ** 2 - 90.0 ** 2)
    assert runs[0] == pytest.approx((40 - d, 40 + d), abs=1e-6)
