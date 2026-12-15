"""Point loads in brink's input (format 0.6, 15 Dec 2026).

A point load is a force per metre of slope width at a point of the ground
surface.  It acts on a slip surface only when its x lies strictly between
the surface's ends; the engine itself would put a load beyond an end on the
end slice (lem._loads_by_slice), so brink.analysis leaves such loads out.
The independent check against another program is the GeoStudio comparison
(verification/run_geostudio.py, 'Active and Passive Earth Pressures' and
'Basic Probabilistic Stability Analysis' 3)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from brink import analysis, model
from brink.geometry import Circle, circle_ground_interval
from brink.lem import PointLoad, build_slices, fellenius_solve, morgenstern_price_solve

BASE = dict(
    brink="0.6", title="ACADS 1(a) geometry", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["ordinary", "bishop", "spencer", "gle", "janbu_corrected"], slices=30,
                  surface=dict(type="circle", center=[35, 45], radius=23)))
METHODS = BASE["analysis"]["methods"]


def _model(*loads, version="0.6"):
    d = copy.deepcopy(BASE)
    d["brink"] = version
    if loads:
        d["loads"] = list(loads)
    return d


def _fs(d):
    r = analysis.run(model.load(d))["results"]
    return {m: r[m]["factor_of_safety"] for m in METHODS}


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def _point(x, F=200.0, direction=270.0):
    y = float(np.interp(x, *np.asarray(BASE["geometry"]["ground_surface"], float).T))
    return dict(type="point", point=[x, y], magnitude=F, direction=direction)


def test_point_load_reaches_the_solvers():
    """The analysis gives what the engine gives with the same load passed
    directly (Ordinary and Spencer); a crest load lowers every F."""
    free = _fs(_model())
    m = model.load(_model(_point(46.0)))
    r = analysis.run(m)["results"]
    for k in METHODS:
        assert r[k]["converged"]
        assert r[k]["factor_of_safety"] < free[k]
    c = Circle(35, 45, 23)
    iv = circle_ground_interval(m.ground, c)
    sl = build_slices(m.ground, c, n_slices=30, interval=iv)
    ld = [PointLoad(fx=200 * np.cos(np.radians(270)), fy=-200.0, x=46.0, y=33.0)]
    assert r["ordinary"]["factor_of_safety"] == pytest.approx(
        fellenius_solve(sl, loads=ld, circle=c).F, rel=1e-9)
    assert r["spencer"]["factor_of_safety"] == pytest.approx(
        morgenstern_price_solve(sl, "constant", f_seed=1.0, loads=ld, circle=c).F, rel=1e-8)


def test_point_load_beyond_the_sliding_mass_is_left_out():
    m = model.load(_model())
    iv = circle_ground_interval(m.ground, Circle(35, 45, 23))
    assert iv[1] < 69.0
    free = _fs(_model())
    beyond = _fs(_model(_point(69.0, F=5000.0)))
    for k in METHODS:
        assert beyond[k] == pytest.approx(free[k], rel=1e-12)


def test_horizontal_point_load_direction():
    """On this right-facing slope the mass slides to the left: a load
    pointing left (180 deg) drives it, one pointing right (0 deg) holds it."""
    free = _fs(_model())
    left = _fs(_model(_point(46.0, F=100.0, direction=180.0)))
    right = _fs(_model(_point(46.0, F=100.0, direction=0.0)))
    for k in METHODS:
        assert left[k] < free[k] < right[k]


def test_point_load_equals_a_narrow_distributed_load():
    """A point load and a uniform distributed load of the same resultant over
    0.02 m around the same point give nearly the same F.  The distributed
    load takes the slice's mid-x as its moment arm, the point load its own x,
    so the point is put at a slice's mid-x (at x = 46.0, 0.3 m off it,
    Ordinary differs by 0.34%)."""
    m = model.load(_model())
    c = Circle(35, 45, 23)
    sl = build_slices(m.ground, c, n_slices=30, interval=circle_ground_interval(m.ground, c))
    x, F, w = float(sl.x_mid[np.argmin(np.abs(sl.x_mid - 46.0))]), 200.0, 0.02
    y = lambda x_: 25 + 0.5 * (x_ - 30)       # noqa: E731
    dist = dict(type="distributed", points=[[x - w / 2, y(x - w / 2)], [x + w / 2, y(x + w / 2)]],
                intensity=[F / w, F / w])
    a, b = _fs(_model(_point(x, F))), _fs(_model(dist))
    for k in METHODS:
        assert a[k] == pytest.approx(b[k], rel=2e-3)


def test_point_load_checks():
    off = dict(_point(46.0), point=[46.0, 34.0])
    assert any(i.path == "loads/0/point" and "33" in i.hint for i in _issues(_model(off)))
    out = dict(_point(46.0), point=[80.0, 35.0])
    assert any(i.path == "loads/0/point" and "outside" in i.message for i in _issues(_model(out)))
    assert any(i.path == "brink" and "0.6" in i.message
               for i in _issues(_model(_point(46.0), version="0.5")))
    bad = dict(_point(46.0), magnitude=0)
    assert any(i.path.startswith("loads/0") for i in _issues(_model(bad)))
    unk = dict(type="line", point=[46.0, 33.0], magnitude=10)
    assert any("distributed, point" in i.hint for i in _issues(_model(unk)))


def test_load_on_a_wall_face_at_the_exit_acts():
    """A point load on a vertical face above the point where the surface
    leaves the ground acts on the end slice (a wall: 'Active and Passive
    Earth Pressures'); one at the exit point itself does not."""
    d = copy.deepcopy(BASE)
    d["geometry"] = dict(ground_surface=[[0, 20], [30, 20], [30.000001, 10], [40, 10]], base_y=0)
    d["regions"] = [dict(material="soil", polygon=[[0, 20], [30, 20], [30.000001, 10], [40, 10],
                                                   [40, 0], [0, 0]])]
    d["analysis"]["surface"] = dict(type="polyline", points=[[20, 20], [25, 14], [30.000001, 10]])
    d["analysis"]["methods"] = ["spencer"]
    free = analysis.run(model.load(d))["results"]["spencer"]["factor_of_safety"]
    d["loads"] = [dict(type="point", point=[30.0, 15.0], magnitude=50.0, direction=180.0)]
    held = analysis.run(model.load(d))["results"]["spencer"]["factor_of_safety"]
    assert held > free
    d["loads"] = [dict(type="point", point=[30.000001, 10.0], magnitude=50.0, direction=180.0)]
    assert analysis.run(model.load(d))["results"]["spencer"]["factor_of_safety"] == pytest.approx(free)


def test_failure_direction():
    """A stated direction overrides the geometric guess and is reported; on
    flat ground it is needed (a warning without it)."""
    d = _model()
    r = analysis.run(model.load(d))
    assert r["settings"]["failure_direction"] == {"used": "right_to_left", "source": "geometry"}
    d["analysis"]["failure_direction"] = "right_to_left"
    r2 = analysis.run(model.load(d))
    assert r2["settings"]["failure_direction"] == {"used": "right_to_left", "source": "model"}
    assert r2["results"]["bishop"]["factor_of_safety"] == r["results"]["bishop"]["factor_of_safety"]
    d["brink"] = "0.5"
    assert any("failure_direction" in i.message for i in _issues(d))
    flat = copy.deepcopy(BASE)
    flat["geometry"]["ground_surface"] = [[20, 35], [70, 35]]
    flat["regions"] = [dict(material="soil", polygon=[[20, 35], [70, 35], [70, 20], [20, 20]])]
    assert any("flat" in w for w in model.load(flat).warnings)
    flat["analysis"]["failure_direction"] = "left_to_right"
    assert not any("flat" in w for w in model.load(flat).warnings)


def test_point_load_in_table_and_figure(tmp_path):
    from brink import plot, tables
    m = model.load(_model(_point(46.0), dict(type="distributed", points=[[52, 35], [62, 35]],
                                                intensity=[30, 50])))
    assert "point load 200 kN/m" in tables.materials_table(m.data)
    out = tmp_path / "model.png"
    plot.model_figure(m, out)
    assert out.exists() and out.stat().st_size > 0
