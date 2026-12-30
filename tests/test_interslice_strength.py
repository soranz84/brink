"""Interslice strength check of Morgenstern--Price roots
(lem.MP_INTERSLICE_STRENGTH, 3 Dec 2026).  Off by default: it rejects the
spurious roots on concave optimised surfaces, but also the published
ACADS 1(a) GLE solution (recorded below)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from brink import lem
from brink.geometry import Circle, Ground, Material, PolylineSurface, Region

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT.parent / "Slope Stability Verification"


def test_side_integrals_two_layers_and_water_table():
    """A boundary through 4 m of layer A (c 10, phi 30) over layer B (c 20,
    phi 20), water table 3 m above the slip surface: C, the height-averaged
    tan(phi) and the hydrostatic water force by hand."""
    S = np.array([[0, 10], [100, 10]], float)
    A = Region(Material("A", 18, 10, 30), np.array([[0, 10], [100, 10], [100, 6], [0, 6]], float))
    B = Region(Material("B", 19, 20, 20), np.array([[0, 6], [100, 6], [100, 0], [0, 0]], float))
    g = Ground(S, [A, B], base_y=0, phreatic=np.array([[0, 5], [100, 5]], float))
    sl = lem.SliceSet.__new__(lem.SliceSet)
    sl.sides = (g, np.array([50.0]), np.array([2.0]))          # boundary from y = 2 to 10
    h, C, T, U = lem._side_strength(sl)
    assert h[0] == pytest.approx(8.0)
    assert C[0] == pytest.approx(10 * 4 + 20 * 4, rel=2e-2)     # the layer change is inside a Gauss interval
    assert T[0] == pytest.approx(0.5 * (np.tan(np.radians(30)) + np.tan(np.radians(20))), rel=2e-2)
    # 8 Gauss points across the kink of u at the water table: 0.5 % here
    assert U[0] == pytest.approx(0.5 * 9.81 * 3.0 ** 2, rel=1e-2)


@pytest.fixture
def second_solution_off(monkeypatch):
    """Since 30 Dec 2026 brink rejects the spurious #083 root by itself
    (lem.MP_FALSE_SIGNATURE); the older checks are tested without that rule."""
    monkeypatch.setattr(lem, "MP_SECOND_TENSION", None)


def _evaluator(name):
    p = VER / f"slope stability {name}"
    if not p.exists():
        pytest.skip("verification model not available")
    sys.path.insert(0, str(ROOT / "verification"))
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


def _surfaces():
    """#083 profile-II: GLE's critical surface of batch j (concave 41 deg)
    and Spencer's (convex), from the archived batch."""
    b = json.loads((ROOT / "results" / "slim" / "batch_2026-12-03j_noncirc.json").read_text())
    r = next(r for r in b if "profile-II_non-circ" in r["file"])
    c = r["best"]["critical_by_method"]
    return np.array(c["gle"]["surface"]), np.array(c["spencer"]["surface"])


@pytest.fixture
def check_on():
    old = lem.MP_INTERSLICE_STRENGTH
    lem.MP_INTERSLICE_STRENGTH = True
    yield
    lem.MP_INTERSLICE_STRENGTH = old


def test_flag_off_by_default():
    assert lem.MP_INTERSLICE_STRENGTH is False


def test_spurious_gle_root_on_a_concave_surface_is_rejected_083(check_on, second_solution_off):
    """Batch j: GLE 0.8458 on a surface where Bishop is 1.728 and Spencer has
    no solution; its interslice shear exceeds the boundary strength on 29 % of
    the boundaries.  With the check: no GLE value.  Spencer's own critical
    surface (1.1897, manual 1.182) keeps its value."""
    g, ev = _evaluator("#083_-_duncan_page230_figure_14-20b_profile-II_non-circ.slim")
    gs, ss = _surfaces()
    s = PolylineSurface(gs)
    v = ev(s, lem.surface_ground_interval(g, s), methods=("gle",)) or {}
    assert v.get("gle") is None or not np.isfinite(v["gle"])
    lem.MP_INTERSLICE_STRENGTH = False
    v0 = ev(s, lem.surface_ground_interval(g, s), methods=("gle",)) or {}
    lem.MP_INTERSLICE_STRENGTH = True
    assert v0["gle"] == pytest.approx(0.8458, abs=1e-4)
    s2 = PolylineSurface(ss)
    v2 = ev(s2, lem.surface_ground_interval(g, s2), methods=("spencer",)) or {}
    assert v2["spencer"] == pytest.approx(1.1897, abs=1e-4)


def test_published_vp01_gle_solution_fails_the_strict_check(check_on):
    """Why the check is off: on the ACADS 1(a) / VP #1 critical circle Spencer
    (0.986, published 0.986) satisfies it, but GLE (0.986, published 0.986)
    does not -- its interslice shear exceeds the mobilised boundary strength by
    about 6 % in the middle of the mass.  A correct, published solution."""
    S = np.array([[20, 25], [30, 25], [50, 35], [70, 35]], float)
    g = Ground(S, [Region(Material("s", 20, 3, 19.6), np.vstack([S, [[70, 20], [20, 20]]]))], base_y=20)
    sl = lem.build_slices(g, Circle(29.104, 55.527, 30.527), n_slices=50)
    sp = lem.morgenstern_price_solve(sl, "constant")
    assert sp.ok and sp.F == pytest.approx(0.986, abs=5e-3)
    gle = lem.morgenstern_price_solve(sl, "half_sine")
    assert gle.status is lem.SolveStatus.MP_INTERSLICE_SHEAR
    lem.MP_INTERSLICE_STRENGTH = False
    assert lem.morgenstern_price_solve(sl, "half_sine").F == pytest.approx(0.986, abs=5e-3)


def test_diagnostic_warns_without_rejecting():
    """Option (d): the published VP #1 GLE solution is kept and carries the
    margin (0.93 on 11 of 49 boundaries); Spencer on the same circle has no
    such warning."""
    assert lem.MP_INTERSLICE_DIAGNOSTIC is True
    S = np.array([[20, 25], [30, 25], [50, 35], [70, 35]], float)
    g = Ground(S, [Region(Material("s", 20, 3, 19.6), np.vstack([S, [[70, 20], [20, 20]]]))], base_y=20)
    sl = lem.build_slices(g, Circle(29.104, 55.527, 30.527), n_slices=50)
    gle = lem.morgenstern_price_solve(sl, "half_sine")
    assert gle.ok and gle.F == pytest.approx(0.986, abs=5e-3)
    w = [x for x in gle.warnings if x.startswith("interslice shear")]
    assert len(w) == 1 and "11 of 49" in w[0] and "ratio of strength to shear 0.93" in w[0]
    sp = lem.morgenstern_price_solve(sl, "constant")
    assert sp.ok and not any(x.startswith("interslice shear") for x in sp.warnings)


def test_diagnostic_on_the_spurious_root_083(second_solution_off):
    """The spurious #083 profile-II GLE root (0.8458) is kept (check off) and
    flagged with a margin far below 1."""
    g, ev = _evaluator("#083_-_duncan_page230_figure_14-20b_profile-II_non-circ.slim")
    gs, _ = _surfaces()
    s = PolylineSurface(gs)
    cap = []
    real = lem.interslice_margin

    def spy(*a, **k):
        r = real(*a, **k)
        cap.append(r)
        return r
    lem.interslice_margin = spy
    try:
        v = ev(s, lem.surface_ground_interval(g, s), methods=("gle",)) or {}
    finally:
        lem.interslice_margin = real
    assert v["gle"] == pytest.approx(0.8458, abs=1e-4)
    assert cap and cap[-1][0] < 0.5 and cap[-1][1] > 0
