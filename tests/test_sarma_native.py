"""Sarma's method (non-vertical slices) in brink's own input format (format
0.6, method 'sarma', 16 Dec 2026).

The wedge solver (brink.sarma) is verified on Slide's Sarma models #1-#7
(verification/sarma_check.py); verification/sarma_native.py converts those
models to this format (equal to the engine on all 15 runs).  Here:
validation, and checks with an independent answer.
"""
import copy
import math

import numpy as np
import pytest

from brink import analysis, model, sarma

GROUND = [[0, 0], [10, 0], [30, 10], [50, 10]]
BASE = [[14, 2], [27, 6], [40, 10]]        # straight: a planar block


def _base(points=BASE, methods=("sarma",), **sarma_opts) -> dict:
    d = {"brink": "0.6", "units": "SI",
         "geometry": {"ground_surface": GROUND, "base_y": -10},
         "materials": {"soil": {"unit_weight": 19.0, "cohesion": 5.0, "friction_angle": 25.0}},
         "regions": [{"material": "soil", "polygon": [[0, -10], [50, -10], [50, 10], [30, 10], [10, 0], [0, 0]]}],
         "analysis": {"methods": list(methods), "surface": {"type": "polyline", "points": points}}}
    if sarma_opts:
        d["analysis"]["sarma"] = sarma_opts
    return d


def _run(d):
    return analysis.run(model.load(d))


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return " | ".join(i.message for i in e.value.issues)


def test_validation():
    d = _base()
    d["analysis"]["surface"] = {"type": "circle", "center": [20, 30], "radius": 25}
    assert "given polyline surface only" in _issues(d)
    assert "1 interior vertices" in _issues(_base(boundary_angles=[90, 90]))
    assert "2 entries for 3 surface points" in _issues(
        _base(interslice_strength=[[0, 0], [0, 0]]))
    d = _base()
    d["seismic"] = {"kh": 0.1}
    assert "not combined with 'seismic'" in _issues(d)
    d = _base(methods=("spencer",), boundary_angles="vertical")
    assert "settings for 'sarma' but the method is not in analysis.methods" in _issues(d)
    d = _base()
    d["brink"] = "0.5"
    assert "the method 'sarma' needs input format 0.6" in _issues(d)


def test_planar_block_closed_form():
    """A straight base with frictionless, cohesionless boundaries: the
    internal forces cancel and the whole mass is one block on a plane,
    F = (c L + W cos(a) tan(phi)) / (W sin(a)), whatever the boundary angle."""
    B = np.asarray(BASE, float)
    G = np.asarray(GROUND, float)
    inner = G[(G[:, 0] > B[0, 0]) & (G[:, 0] < B[-1, 0])]
    poly = np.vstack([B[0], B[-1], inner[::-1]])
    x, y = poly[:, 0], poly[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    W = 19.0 * area
    a = math.atan2(B[-1, 1] - B[0, 1], B[-1, 0] - B[0, 0])
    L = math.hypot(*(B[-1] - B[0]))
    want = (5.0 * L + W * math.cos(a) * math.tan(math.radians(25.0))) / (W * math.sin(a))
    for ang in ("vertical", "bisector", [60.0], [120.0]):
        r = _run(_base(boundary_angles=ang,
                       interslice_strength={"cohesion": 0, "friction_angle": 0}))["results"]["sarma"]
        assert r["converged"]
        assert r["factor_of_safety"] == pytest.approx(want, rel=1e-6), ang
        assert sum(r["sarma_wedges"]["wedge_weights_kN_per_m"]) == pytest.approx(W, rel=1e-12)


def _bent(points=((14, 2), (24, 3.5), (40, 10))):
    return [list(p) for p in points]


def test_closed_form_kc_vanishes_at_F():
    """At the reported F the critical acceleration of Hoek's (1987) closed
    form (separate code from the solver's march) is zero."""
    out = _run(_base(points=_bent(), boundary_angles="bisector"))
    r = out["results"]["sarma"]
    assert r["converged"]
    m = model.load(_base(points=_bent()))
    sw = r["sarma_wedges"]
    base = np.array([b["base"] for b in sw["boundaries"]])
    tops = np.array([b["top"] for b in sw["boundaries"]])
    wd = sarma.build_wedges(m.ground, base, tops=tops)
    wd_s = wd if m.ground.slide_sign < 0 else sarma.mirror(wd)
    assert abs(sarma.kc_closed_form(wd_s, r["factor_of_safety"])) < 1e-6


def test_mirror_symmetry():
    """The model mirrored about x = 0 (sliding toward +x) gives the same F."""
    d = _base(points=_bent(), boundary_angles="bisector")
    f = _run(d)["results"]["sarma"]["factor_of_safety"]
    m = copy.deepcopy(d)
    flip = lambda P: [[-x, y] for x, y in reversed(P)]      # noqa: E731
    m["geometry"]["ground_surface"] = flip(GROUND)
    m["regions"][0]["polygon"] = [[-x, y] for x, y in m["regions"][0]["polygon"]]
    m["analysis"]["surface"]["points"] = flip(_bent())
    out = _run(m)
    assert out["settings"]["failure_direction"]["used"] == "left_to_right"
    assert out["results"]["sarma"]["factor_of_safety"] == pytest.approx(f, rel=1e-10)


def test_format_equals_engine_and_optimisation_lowers_F():
    m = model.load(_base(points=_bent()))
    base = np.asarray(_bent(), float)
    wd = sarma.build_wedges(m.ground, base, tops=sarma.bisector_tops(m.ground, base))
    want = sarma.factor_of_safety(m.ground, wd).factor_of_safety
    got = _run(_base(points=_bent()))["results"]["sarma"]
    assert got["factor_of_safety"] == pytest.approx(want, rel=1e-12)
    opt = _run(_base(points=_bent(), optimize_angles=True))["results"]["sarma"]
    assert opt["converged"] and opt["factor_of_safety"] <= want + 1e-12
    assert "optimization" in opt["sarma_wedges"]
    assert any("local search" in w for w in opt["warnings"])


def test_sarma_with_other_methods_on_the_same_surface():
    out = _run(_base(points=_bent(), methods=("spencer", "sarma")))
    assert out["results"]["spencer"]["converged"] and out["results"]["sarma"]["converged"]
    # different methods, close on this simple slope
    assert out["results"]["sarma"]["factor_of_safety"] == pytest.approx(
        out["results"]["spencer"]["factor_of_safety"], rel=0.1)
