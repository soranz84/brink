"""Reinforcement on non-circular surfaces (both adopted 2 Dec 2026, user
decision, from the solved Slide files of #091-2):

* a reinforcement force acts in the sense that resists sliding
  (reinforcement.RESIST_SLIDING);
* Bishop and Ordinary about the axis point use the moment form of passive
  supports, as on circles (lem._passive_form).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from brink import Circle
from brink.geometry import Ground, Material, PolylineSurface, Region
from brink.reinforcement import Support, _resisting_sense, resolve

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
RUNS = ROOT.parent / "slide_runs" / "2026-12-02"
# the specified surface of the solved file (as entered in Slide)
SPECIFIED = np.array([[6, 7.31], [7.91, 5.59], [10.26, 5.28], [13.03, 5.32], [15.55, 5.85],
                      [17, 7.97], [17.59, 10.47], [18.1, 12.99], [18.45, 15]], float)


def _wall():
    # a 9 m vertical wall at x = 6 retaining ground to the right: slides to the left
    S = np.array([[-2, 6], [6, 6], [6 + 1e-8, 15], [24, 15]], float)
    poly = np.vstack([S, [[24, 0], [-2, 0]]])
    return Ground(surface=S, regions=[Region(Material("s", 18, 0, 30), poly)], base_y=0)


def test_layer_crossed_near_its_face_end_pulls_against_sliding():
    """The surface cuts a layer (x 6.3 .. 12.6, anchored at the face) 0.2 m
    behind its head: the mass holds the long back part.  Towards the anchored
    part the force would point the way the mass slides (-x); it is reversed."""
    g = _wall()
    assert g.slide_sign == -1.0
    surf = PolylineSurface(SPECIFIED)
    lay = Support(head=(6.3, 6.9), tip=(12.6, 6.9), kind="geotextile", tensile=10.0)
    r = resolve([lay], surf, g)
    assert len(r) == 1
    assert r[0].point[0] == pytest.approx(6.0 + (7.31 - 6.9) / (7.31 - 5.59) * 1.91, rel=1e-9)
    assert r[0].direction[0] > 0.0          # against the sliding direction (-x)


def test_layer_crossed_far_from_its_face_end_is_unchanged():
    g = _wall()
    surf = PolylineSurface(SPECIFIED)
    lay = Support(head=(6.0, 13.0), tip=(20.0, 13.0), kind="geotextile", tensile=10.0)
    r = resolve([lay], surf, g)
    assert len(r) == 1 and r[0].direction == pytest.approx((1.0, 0.0))


def test_resisting_sense_on_a_circle_follows_the_rotation():
    c = Circle(0.0, 10.0, 10.0)
    # slope descending to the right: the base (below the centre) moves +x
    assert _resisting_sense(c, np.array([0.0, 0.0]), np.array([1.0, 0.0]), 1.0)[0] == -1.0
    assert _resisting_sense(c, np.array([0.0, 0.0]), np.array([-1.0, 0.0]), 1.0)[0] == -1.0
    assert _resisting_sense(c, np.array([0.0, 0.0]), np.array([1.0, 0.0]), -1.0)[0] == 1.0


def _evaluator(name):
    p = RUNS / f"slope stability #091-2 (non-circular){name}.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    import run_slim_batch as rsb

    class _Stop(Exception):
        pass
    cap = {}

    def fake(out, model, ground, evaluate, *a, **k):
        cap["g"], cap["ev"] = ground, evaluate
        raise _Stop
    real = rsb._noncircular_search
    rsb._noncircular_search = fake
    try:
        rsb.analyse(str(p))
    except _Stop:
        pass
    finally:
        rsb._noncircular_search = real
    return cap["g"], cap["ev"]


# the specified-surface files are the search models plus that one surface;
# the model is read from the search file of the same model
@pytest.mark.parametrize("name,bishop", [("", 2.5163), (" no supports", 2.41144)])
def test_specified_surface_bishop_matches_slide_091_2(name, bishop):
    """Slide's Bishop on the specified surface: 2.5163 with the two lowest
    geosynthetic layers (crossed just behind the face), 2.41144 without the
    reinforcement.  Before 2 Dec 2026: 2.3546 with the reinforcement."""
    from brink import lem
    g, ev = _evaluator(name)
    s = PolylineSurface(SPECIFIED)
    v = ev(s, lem.surface_ground_interval(g, s))
    assert v["bishop"] == pytest.approx(bishop, rel=0.001)


def test_bishop_on_slides_critical_surfaces_091_2():
    """Moment form about the axis on Slide's three critical surfaces (rebuilt
    from its slice output): Bishop 0.7746 (2 layers), 0.845 and 0.858 (14)."""
    import zipfile
    from brink import lem
    g, ev = _evaluator("")
    z = zipfile.ZipFile(RUNS / "slope stability #091-2 (non-circular).slim")
    L = z.read([n for n in z.namelist() if n.endswith(".s01")][0]).decode("latin-1").splitlines()

    def slices(tag):
        i = next(i for i, l in enumerate(L) if l.startswith("* minimum slice info") and tag in l)
        pts = []
        for l in L[i + 1:]:
            if l.startswith("*"):
                break
            v = l.split()
            pts.append((float(v[0]), float(v[3])))
        return np.array(pts)
    for tag, bishop in (("bishop", 0.774608), ("spencer", 0.845), ("gle/", 0.858)):
        s = PolylineSurface(slices(tag))
        v = ev(s, lem.surface_ground_interval(g, s))
        assert v["bishop"] == pytest.approx(bishop, rel=0.0015), tag


def test_anchor_sense_is_not_reversed_on_a_steep_slip_surface():
    """Rule 1 covers geotextiles only (the #091-2 evidence).  An anchor
    dipping into the slope, crossed where the slip surface is steep (the
    second run of #058-slope4's circle), keeps the sense towards its tip,
    although that sense has a component along the (downward) motion."""
    S = np.array([[-50, 0], [0, 0], [40, 30], [120, 30]], float)
    poly = np.vstack([S, [[120, -40], [-50, -40]]])
    g = Ground(surface=S, regions=[Region(Material("s", 18, 10, 30), poly)], base_y=-40)
    assert g.slide_sign == -1.0
    c = Circle(0.0, 30.0, 45.0)            # crossed near x = 45, where it is steep
    anchor = Support(head=(36.0, 27.0), tip=(80.0, 7.0), kind="anchor", tensile=100.0,
                     active=True)
    r = resolve([anchor], c, g)
    assert len(r) == 1
    d = np.array([80.0 - 36.0, 7.0 - 27.0]) / np.hypot(44.0, 20.0)
    assert r[0].direction == pytest.approx(tuple(d))
    # the scenario is the one the restriction is for: the general rule would reverse it
    assert _resisting_sense(c, np.asarray(r[0].point), d, g.slide_sign)[0] < 0.0


def test_anchor_sense_on_slides_specified_circle_058():
    """Slide's solved #058-slope4 with the specified circle (131.3512,
    128.7158, R 87.7318), whose run behind the wall crosses two active
    anchors where the arc is steep: Slide applies both towards the tip
    (Fx 37587.7, Fy -13680.9 per 40000) and gives Bishop 1.44769, Ordinary
    1.65609.  Reversing the upper anchor would give 1.097.  Also checks the
    exact moment of a point load's vertical part (lem._loads_by_slice, 2 Dec
    2026; before: Bishop 1.44454, -0.22 %)."""
    p = RUNS / "slope stability #058-slope4 slip specified.slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    import run_slim_batch as rsb
    o = rsb.analyse(str(p))
    v = o["best"]["values"]
    assert v["bishop"] == pytest.approx(1.44769, rel=0.0005)
    assert v["fellenius"] == pytest.approx(1.65609, rel=0.0005)
    assert v["support_force"] == pytest.approx(80000.0)


SURFACE_A = np.array([[6, 6.6], [7.91, 5.59], [10.26, 5.28], [13.03, 5.32], [15.55, 5.85],
                      [17, 7.97], [17.59, 10.47], [18.1, 12.99], [18.45, 15]], float)


@pytest.mark.parametrize("name,bishop,spencer", [("", 2.10701, 2.65692),
                                                 (" no supports", 2.07281, 2.62612)])
def test_one_layer_surface_A_091_2(name, bishop, spencer):
    """Slide's #091-2 'specified' files (2 Dec 2026): a surface crossing only
    the lowest layer, 0.27 m behind its face end.  Bishop confirms rule 1 with
    one layer (unreversed: 2.0384).  Spencer's support effect agrees with the
    passive split (+0.0320 vs Slide +0.0308).  GLE (Slide 2.59087, ours
    2.5798, -0.43 %) is not tested: how Slide enters a passive support in GLE
    is open (support question 18)."""
    from brink import lem
    g, ev = _evaluator(name)
    s = PolylineSurface(SURFACE_A)
    v = ev(s, lem.surface_ground_interval(g, s))
    assert v["bishop"] == pytest.approx(bishop, rel=0.0005)
    if name == "":
        # KNOWN DISCREPANCY (3 Dec 2026): with lem.MP_PASSIVE_HORIZONTAL (the
        # Spencer/GLE passive rule read from Slide's #087-2, which reproduces
        # that file to 0.01 % on its critical surface and cuts the 95th
        # percentile on its random surfaces from 18 % to 2 %) Spencer here is
        # 2.66898, +0.45 % above Slide (support effect +0.043 against Slide's
        # +0.031); the T_N / T_S split gave +0.0320.  Regression value of the
        # adopted rule, and the split checked with the flag off.  Since 24 Dec
        # 2026 with Webster slice allocation: 2.66815 (+0.42 %; 2.66898 with
        # the earlier rounding).
        assert v["spencer"] == pytest.approx(2.66815, rel=1e-4)
        old = lem.MP_PASSIVE_HORIZONTAL
        try:
            lem.MP_PASSIVE_HORIZONTAL = False
            v0 = ev(s, lem.surface_ground_interval(g, s))
        finally:
            lem.MP_PASSIVE_HORIZONTAL = old
        assert v0["spencer"] == pytest.approx(spencer, rel=0.002)
    else:
        assert v["spencer"] == pytest.approx(spencer, rel=0.002)


def test_concave_angle_and_optimiser_limit_from_the_model():
    """Slide2 help (Block/Path Search, Optimize Surfaces): non-convex = an
    external angle below 180 deg; #091-2 sets Convex Surfaces Only for the
    path search and Use checks + Maximum Concave Angle 2 deg."""
    from brink.pathsearch import max_concave_angle, optimize_concave_limit
    bowl = np.array([[0, 5], [2, 3], [5, 2.5], [8, 4], [9, 8]], float)
    assert max_concave_angle(bowl) == 0.0
    kink = np.array([[6, 8.4], [8, 8.45], [11, 8.95], [14, 9.15]], float)  # surface B
    assert max_concave_angle(kink) == pytest.approx(
        np.degrees(np.arctan(0.5 / 3) - np.arctan(0.2 / 3)), rel=1e-9)
    p = RUNS / "slope stability #091-2 (non-circular).slim"
    if not p.exists():
        pytest.skip("solved Slide file not available")
    from brink.slim import read_slim
    m = read_slim(str(p))
    assert optimize_concave_limit(m, True) == 2.0
    # a ticked limit does not depend on Convex Surfaces Only (29 Dec 2026)
    assert optimize_concave_limit(m, False) == 2.0


@pytest.mark.parametrize("checks,ticked,convex,limit", [
    (1, 1, False, 2.0), (1, 1, True, 2.0),      # a ticked limit always applies
    (1, 0, True, 0.0), (1, 0, False, 2.0),      # not ticked: 0 if convex only, else 2
    (0, 1, False, None), (0, 1, True, None)])   # Use checks off: no limit
def test_optimiser_concave_limit_settings(checks, ticked, convex, limit):
    from types import SimpleNamespace

    from brink.pathsearch import optimize_concave_limit
    m = SimpleNamespace(raw_sections={"optimize surfaces": [
        f"  use_checks: {checks}", "  max_concave_angle: 2", f"  use_max_concave_angle: {ticked}"]})
    assert optimize_concave_limit(m, convex) == limit
