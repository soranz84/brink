"""Transient seepage in brink's own input (format 0.6,
water.seepage.transient; brink.fepore.from_model,
rift.terrain_seepage.solve_terrain_transient)."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("rift.terrain_seepage")
pytest.importorskip("rift.transient")

import brink.api as api                     # noqa: E402
from brink.model import ModelError, load    # noqa: E402

EXAMPLE = (Path(__file__).resolve().parent.parent / "brink" / "examples"
           / "transient_seepage_slope.yaml")
SIDE = [{"where": "ground", "x": [20, 60], "seepage_face": True}]


def _model(h0, stages=None):
    seep = {"boundaries": [{"where": "left", "total_head": h0}] + SIDE,
            "mesh": {"columns": 30, "rows": 10}}
    if stages is not None:
        seep["transient"] = {"stages": stages}
    return {
        "brink": "0.6", "units": "SI",
        "geometry": {"ground_surface": [[0, 20], [20, 20], [40, 10], [60, 10]], "base_y": 0},
        "materials": {
            "fill": {"unit_weight": 19, "unit_weight_saturated": 20, "cohesion": 5,
                     "friction_angle": 30,
                     "hydraulic": {"ks": 1e-5, "model": "van_genuchten", "alpha": 1.0, "n": 2.0,
                                   "water_content": {"model": "van_genuchten", "theta_s": 0.35,
                                                     "theta_r": 0.05, "alpha": 1.0, "n": 2.0,
                                                     "mv": 1e-4}}},
            "found": {"unit_weight": 20, "cohesion": 10, "friction_angle": 28,
                      "hydraulic": {"ks": 1e-7, "water_content": {"model": "mv", "mv": 5e-5}}}},
        "regions": [{"material": "fill",
                     "polygon": [[0, 20], [20, 20], [40, 10], [60, 10], [60, 6], [0, 6]]},
                    {"material": "found", "polygon": [[0, 6], [60, 6], [60, 0], [0, 0]]}],
        "water": {"seepage": seep},
        "analysis": {"methods": ["bishop"], "slices": 40,
                     "surface": {"type": "circle", "center": [38, 32], "radius": 24}},
    }


def _steady(h0):
    d = _model(h0)
    for m in d["materials"].values():
        m["hydraulic"].pop("water_content")
    return d


def _rise(duration, steps=10):
    return [{"duration": duration, "steps": steps,
             "boundaries": [{"where": "left", "total_head": 18}] + SIDE}]


def _pp(d):
    x, y = np.meshgrid(np.linspace(1, 59, 30), np.linspace(0.5, 9.5, 10))
    return load(d).ground.pore_pressure_at(x.ravel(), y.ravel())


def test_unchanged_boundaries_keep_the_steady_pore_pressures():
    tr = _model(12, [{"duration": 1e5, "steps": 4}])
    assert np.allclose(_pp(tr), _pp(_steady(12)), atol=1e-6)


def test_long_stage_reaches_the_new_steady_state():
    # 1e10 s >> L^2 / D: the heads are those of the steady solution for 18 m
    tr = _model(12, _rise(1e10, steps=10))
    assert np.allclose(_pp(tr), _pp(_steady(18)), atol=1e-3)


def test_factor_of_safety_lies_between_the_steady_states():
    f = lambda d: api.run(d)["results"]["bishop"]   # noqa: E731
    lo, mid, hi = f(_steady(18)), f(_model(12, _rise(864000))), f(_steady(12))
    assert lo["converged"] and mid["converged"] and hi["converged"]
    assert lo["factor_of_safety"] < mid["factor_of_safety"] < hi["factor_of_safety"]


def test_stage_without_boundaries_continues_the_previous_ones():
    a = _model(12, _rise(4e5, 4) + [{"duration": 4e5, "steps": 4}])
    b = _model(12, _rise(4e5, 4) + _rise(4e5, 4))
    assert np.array_equal(_pp(a), _pp(b))


def test_transient_is_reported_in_the_warnings():
    v = api.validate(_model(12, _rise(864000)))
    assert v["status"] == "valid"
    assert any("TRANSIENT seepage" in w and "864000 s" in w for w in v["warnings"])
    assert any("twice the time steps" in w for w in v["warnings"])


def _issues(d):
    with pytest.raises(ModelError) as e:
        load(d)
    return [(i.path, i.message) for i in e.value.issues]


def test_water_content_is_required():
    d = _model(12, _rise(1e5))
    d["materials"]["found"]["hydraulic"].pop("water_content")
    assert any(p == "materials/found/hydraulic" and "water_content" in m for p, m in _issues(d))


def test_water_content_without_transient_is_refused():
    d = _model(12)
    assert any("water_content" in p for p, _ in _issues(d))


def test_transient_needs_format_06():
    d = _model(12, _rise(1e5))
    d["brink"] = "0.5"
    assert any(p == "brink" for p, _ in _issues(d))


def test_missing_water_content_parameters_are_named():
    d = _model(12, _rise(1e5))
    d["materials"]["fill"]["hydraulic"]["water_content"] = {"model": "van_genuchten", "n": 2.0}
    assert any("theta_s" in m and "alpha" in m for _, m in _issues(d))


def test_bad_stage_is_refused_by_the_schema():
    d = _model(12, [{"duration": 0, "steps": 4}])
    assert _issues(copy.deepcopy(d))


def test_example_runs():
    r = api.run(str(EXAMPLE))
    assert r["status"] == "ok"
    assert all(x["converged"] for x in r["results"].values())
