"""Tension cracks in brink's input (format 0.6, 15 Dec 2026).

The engine's crack (lem.truncate_at_crack, lem.crack_loads) is verified
through the Slide batch (#002, #056); here: the input reaches it unchanged,
the water force is gamma_w h^2 / 2; the water options, a surface inside the
crack zone and the validation messages.  Comparison with another program:
verification/run_geostudio.py ('Tension cracks' 3 and 4)."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from brink import analysis, model
from brink.geometry import Circle, circle_ground_interval
from brink.gridsearch import evaluate_circle

BASE = dict(
    brink="0.6", title="ACADS 1(a) geometry with a crack", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["ordinary", "bishop", "spencer", "gle", "janbu_corrected"], slices=30,
                  surface=dict(type="circle", center=[35, 45], radius=23)))
METHODS = BASE["analysis"]["methods"]
GW = 9.81


def _model(water="full", **crack):
    d = copy.deepcopy(BASE)
    d["tension_crack"] = dict(crack or {"depth": 2.0}, water=water)
    return d


def _run(d):
    return analysis.run(model.load(d))


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def test_crack_reaches_the_engine():
    """The analysis equals the grid search's own circle evaluation (the code
    the Slide batch verifies) on the same circle with the same crack."""
    for water in ("dry", "full"):
        m = model.load(_model(water))
        r = analysis.run(m)["results"]
        ref = evaluate_circle(m.ground, Circle(35, 45, 23), 30, ("bishop", "fellenius"))
        assert r["bishop"]["factor_of_safety"] == pytest.approx(ref["bishop"], rel=1e-9)
        assert r["ordinary"]["factor_of_safety"] == pytest.approx(ref["fellenius"], rel=1e-9)


def test_crack_geometry_and_water_force():
    """The crack ends the surface on its upper side, 2 m deep, at the point
    where the circle is 2 m below the ground; a full crack pushes with
    gamma_w d^2 / 2."""
    r = _run(_model("full"))
    tc = r["results"]["bishop"]["critical_surface"]["tension_crack"]
    assert tc["depth_m"] == pytest.approx(2.0, abs=1e-6)
    assert tc["water_force_kN_per_m"] == pytest.approx(0.5 * GW * 4.0, rel=1e-6)
    assert tc["water_force_y"] == pytest.approx(tc["y_bottom"] + 2.0 / 3.0, abs=1e-6)
    m = model.load(_model("full"))
    iv = circle_ground_interval(m.ground, Circle(35, 45, 23))
    assert iv[0] < tc["x"] < iv[1]
    cs = r["results"]["bishop"]["critical_surface"]
    # the mass slides to the left: the crack is its right (upper) end
    assert cs["x_right"] == pytest.approx(tc["x"])


@pytest.mark.parametrize("water,h", [({"fraction": 0.5}, 1.0), ({"depth": 0.5}, 0.5),
                                      ("dry", 0.0)])
def test_partly_filled_crack(water, h):
    tc = _run(_model(water))["results"]["bishop"]["critical_surface"]["tension_crack"]
    assert tc["water_force_kN_per_m"] == pytest.approx(0.5 * GW * h * h, rel=1e-6, abs=1e-12)


def test_water_lowers_and_crack_line_equals_depth():
    """More water, lower F; a crack line 2 m below the ground equals depth 2."""
    f = {w: _run(_model(w))["results"] for w in ("dry", "full")}
    for k in METHODS:
        assert f["full"][k]["factor_of_safety"] < f["dry"][k]["factor_of_safety"]
    S = np.asarray(BASE["geometry"]["ground_surface"], float)
    line = [[float(x), float(y) - 2.0] for x, y in S]
    g = _run(_model("full", line=line))["results"]
    for k in METHODS:
        assert g[k]["factor_of_safety"] == pytest.approx(f["full"][k]["factor_of_safety"], rel=1e-6)


def test_surface_inside_the_crack_zone():
    d = _model("dry", depth=4.9)
    d["analysis"]["surface"] = dict(type="circle", center=[55, 45], radius=11)
    r = _run(d)["results"]
    assert all(r[k]["status"] == "inside_crack_zone" and r[k]["factor_of_safety"] is None
               for k in METHODS)


def test_crack_checks():
    d = _model()
    d["brink"] = "0.5"
    assert any(i.path == "brink" and "tension_crack" in i.message for i in _issues(d))
    d = _model("full", line=[[40, 31], [60, 36]])
    assert any(i.path == "tension_crack/line" and "above the ground" in i.message for i in _issues(d))
    d = _model("full", depth=6.0)
    assert any(i.path == "tension_crack/depth" for i in _issues(d))
    d = _model()
    del d["tension_crack"]["water"]
    assert any("water" in i.message for i in _issues(d))
    d = _model("pore_pressure")
    assert any(i.path == "tension_crack/water" for i in _issues(d))
    d = _model()
    d["tension_crack"]["line"] = [[40, 28], [60, 33]]
    assert _issues(d)                                  # depth and line together


def test_crack_in_table_and_figures(tmp_path):
    from brink import plot, tables
    m = model.load(_model({"fraction": 0.5}))
    assert "Tension crack: zone 2 m below the ground; water: fraction 0.5." in tables.materials_table(m.data)
    plot.model_figure(m, tmp_path / "m.png")
    r = analysis.run(m)
    plot.result_figure(m, r, tmp_path / "r.png")
    assert (tmp_path / "m.png").stat().st_size > 0 and (tmp_path / "r.png").stat().st_size > 0
