"""Pore pressures from finite-element seepage in brink's own input (format
0.5, water.seepage; brink.fepore.from_model, rift.terrain_seepage)."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rift.terrain_seepage")

import brink.api as api                     # noqa: E402
from brink.model import ModelError, load    # noqa: E402

EXAMPLE = Path(__file__).resolve().parent.parent / "brink" / "examples" / "seepage_slope.yaml"


def _model(water):
    return {
        "brink": "0.5", "units": "SI",
        "geometry": {"ground_surface": [[0, 20], [20, 20], [40, 10], [60, 10]], "base_y": 0},
        "materials": {
            "fill": {"unit_weight": 19, "unit_weight_saturated": 21, "cohesion": 5,
                     "friction_angle": 30, "hydraulic": {"ks": 1e-6}},
            "found": {"unit_weight": 20, "cohesion": 10, "friction_angle": 28,
                      "hydraulic": {"ks": 1e-7}}},
        "regions": [{"material": "fill",
                     "polygon": [[0, 20], [20, 20], [40, 10], [60, 10], [60, 6], [0, 6]]},
                    {"material": "found", "polygon": [[0, 6], [60, 6], [60, 0], [0, 0]]}],
        "water": water,
        "analysis": {"methods": ["bishop", "spencer", "gle"], "slices": 40,
                     "surface": {"type": "circle", "center": [38, 32], "radius": 24}},
    }


def test_no_flow_equals_a_horizontal_water_table():
    # equal heads on both sides: no flow, h = 8 m everywhere, so the pore
    # pressures, the derived water table and every factor of safety equal
    # those of a horizontal water table at 8 m
    H = 8.0
    seep = _model({"seepage": {"boundaries": [{"where": "left", "total_head": H},
                                              {"where": "right", "total_head": H}],
                               "mesh": {"columns": 30, "rows": 10}}})
    wt = _model({"water_table": [[0, H], [60, H]]})
    for m in wt["materials"].values():
        m.pop("hydraulic")
    wt["brink"] = "0.4"
    g = load(seep).ground
    x = np.linspace(1, 59, 40)
    y = np.linspace(0.5, 7.5, 40)
    assert np.allclose(g.pore_pressure_at(x, y), 9.81 * (H - y), atol=1e-9)
    assert np.allclose(g.y_water(x), H, atol=1e-9)
    rs, rw = api.run(seep)["results"], api.run(wt)["results"]
    for m in ("bishop", "spencer", "gle"):
        assert rs[m]["converged"]
        assert rs[m]["factor_of_safety"] == pytest.approx(rw[m]["factor_of_safety"], rel=1e-9)


def test_example_runs_and_reports_the_mesh_check():
    v = api.validate(str(EXAMPLE))
    assert v["status"] == "valid"
    assert any("finite-element seepage" in w and "Mesh check" in w for w in v["warnings"])
    r = api.run(str(EXAMPLE))
    assert r["status"] == "ok"
    assert all(x["converged"] for x in r["results"].values())


def test_model_figure_shows_the_seepage_input(tmp_path):
    pytest.importorskip("matplotlib")
    out = api.plot(str(EXAMPLE), None, str(tmp_path / "seepage.png"))
    assert Path(out).stat().st_size > 10_000


@pytest.mark.parametrize("change, where, text", [
    (lambda d: d.update(brink="0.4"), "brink", "needs input format 0.5"),
    (lambda d: d["materials"]["found"].pop("hydraulic"), "materials/found", "no 'hydraulic'"),
    (lambda d: d["materials"]["fill"]["hydraulic"].update(model="van_genuchten", n=1.5),
     "materials/fill/hydraulic", "needs alpha"),
    (lambda d: d["water"]["seepage"].update(
        boundaries=[{"where": "ground", "x": [0, 60], "infiltration": 1e-8}]),
     "water/seepage/boundaries", "heads are not determined"),
    (lambda d: d["water"]["seepage"]["boundaries"][0].update(x=[0, 1]),
     "water/seepage/boundaries/0/x", "'x' selects nodes"),
])
def test_validation_messages(change, where, text):
    d = _model({"seepage": {"boundaries": [{"where": "left", "total_head": 18}]}})
    change(d)
    r = api.validate(d)
    assert r["status"] == "invalid_input"
    assert any(i["path"] == where and text in i["message"] for i in r["issues"]), r["issues"]


def test_hydraulic_without_seepage_is_reported():
    d = _model({"water_table": [[0, 8], [60, 8]]})
    r = api.validate(d)
    assert any("only with water.seepage" in i["message"] for i in r["issues"])


def test_without_rift_the_model_is_refused(monkeypatch):
    d = _model({"seepage": {"boundaries": [{"where": "left", "total_head": 18}]}})
    monkeypatch.setitem(sys.modules, "rift.terrain_seepage", None)   # import fails
    with pytest.raises(ModelError) as e:
        load(copy.deepcopy(d))
    assert "rift" in e.value.issues[0].message
