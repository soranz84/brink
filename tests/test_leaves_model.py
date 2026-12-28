"""A specified circle that leaves the model gives no factor of safety (28 Dec
2026).  Until then the part of the sliding mass beyond the side was cut off
without a warning; the searches already dropped such circles."""
from __future__ import annotations

import copy

import pytest

from brink import api


def _model(right=150.0, base=0.0, circle=((83.0, 47.0), 42.0), **analysis):
    """Embankment of Chowdhury & Xu (1995), example 5, sliding to the right."""
    return dict(
        brink="0.6", units="SI",
        geometry=dict(ground_surface=[[0, 15], [30, 15], [55, 25], [60, 25], [80, 15], [right, 15]],
                      base_y=base),
        materials=dict(fill=dict(unit_weight=20, cohesion=10, friction_angle=12),
                       clay=dict(unit_weight=18, cohesion=40, friction_angle=0)),
        regions=[dict(material="fill", polygon=[[30, 15], [55, 25], [60, 25], [80, 15]]),
                 dict(material="clay", polygon=[[0, 15], [right, 15], [right, base], [0, base]])],
        analysis=dict(methods=["bishop", "spencer"], slices=60, failure_direction="left_to_right",
                      surface=dict(type="circle", center=list(circle[0]), radius=circle[1]),
                      **analysis))


def _refused(r, status):
    assert r["status"] == "failed"
    for m in ("bishop", "spencer"):
        v = r["results"][m]
        assert v["factor_of_safety"] is None and not v["converged"]
        assert v["status"] == status and "extend" in v["message"]


def test_circle_through_the_side_is_refused():
    # the circle comes out at x = 110.2; the model ended at 90 (Bishop 0.675)
    _refused(api.run(_model(right=90.0)), "leaves_model")


def test_same_circle_in_a_wide_enough_model():
    wide = api.run(_model(right=150.0))
    assert wide["status"] == "ok"
    f = wide["results"]["bishop"]["factor_of_safety"]
    assert f == pytest.approx(1.4644, abs=2e-3)
    # just wide enough gives the same
    near = api.run(_model(right=110.5))
    assert near["results"]["bishop"]["factor_of_safety"] == pytest.approx(f, rel=1e-9)


def test_side_at_the_crest_end_is_refused():
    d = _model()
    d["geometry"]["ground_surface"] = [[50, 23], [55, 25], [60, 25], [80, 15], [150, 15]]
    d["regions"] = [dict(material="fill", polygon=[[50, 15], [50, 23], [55, 25], [60, 25], [80, 15]]),
                    dict(material="clay", polygon=[[50, 15], [150, 15], [150, 0], [50, 0]])]
    _refused(api.run(d), "leaves_model")


def test_circle_below_the_base_is_refused_and_tangent_one_is_not():
    # lowest point of the circle: y = 5
    _refused(api.run(_model(base=6.0)), "below_model_base")
    tangent = api.run(_model(base=5.0))
    assert tangent["status"] == "ok"
    deep = api.run(_model(base=0.0))
    assert tangent["results"]["bishop"]["factor_of_safety"] == pytest.approx(
        deep["results"]["bishop"]["factor_of_safety"], rel=1e-9)


def test_tension_crack_that_ends_the_circle_before_the_side():
    """The crack replaces the part of the arc that would meet the side."""
    d = _model()
    d["geometry"]["ground_surface"] = [[49.5, 22.8], [55, 25], [60, 25], [80, 15], [150, 15]]
    d["regions"] = [dict(material="fill", polygon=[[49.5, 15], [49.5, 22.8], [55, 25], [60, 25],
                                                   [80, 15]]),
                    dict(material="clay", polygon=[[49.5, 15], [150, 15], [150, 0], [49.5, 0]])]
    _refused(api.run(copy.deepcopy(d)), "leaves_model")
    d["tension_crack"] = dict(depth=3.0, water="dry")
    r = api.run(d)
    assert r["status"] == "ok", r["results"]["bishop"]["message"]


def test_reliability_is_refused_on_such_a_circle():
    d = _model(right=90.0)
    d["reliability"] = dict(method="bishop", variables=[
        dict(parameter="cohesion", material="clay", distribution="normal", standard_deviation=8,
             minimum=0.0)])
    r = api.run(d)
    assert r["status"] == "failed" and r["reliability"]["status"] == "failed"
