"""A sliding mass with (almost) no driving moment is not analysed (Slide's
check -108, lem.DRIVING_MIN), and a failure direction against the slope is
warned about (16 Dec 2026).  Found by the agent benchmark (issue #11): a
model with the failure direction reversed gave Bishop 7.2e15, reported as
converged."""
from __future__ import annotations

import copy

import pytest

from brink import analysis, api, lem, model
from brink.geometry import Circle, circle_ground_interval

BASE = dict(
    brink="0.6", units="SI", title="ACADS 1(a) geometry, c' = 8 kPa",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=8, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["bishop", "spencer"], slices=50,
                  surface=dict(type="grid_search", x=[22.8, 43.7], y=[42.3, 62.6],
                               intervals=[6, 6], radii=4)))


def test_reversed_direction_gives_no_result_and_a_warning():
    d = copy.deepcopy(BASE)
    d["analysis"]["failure_direction"] = "left_to_right"        # the slope descends to the left
    r = api.run(d)
    assert r["status"] == "failed"
    for m in ("bishop", "spencer"):
        assert r["results"][m]["factor_of_safety"] is None
    assert any("failure_direction is left_to_right" in w and "right_to_left" in w for w in r["warnings"])


def test_right_direction_unchanged_and_no_warning():
    d = copy.deepcopy(BASE)
    d["analysis"]["failure_direction"] = "right_to_left"
    r = api.run(d)
    auto = api.run(BASE)
    assert r["status"] == "ok"
    assert r["results"]["bishop"]["factor_of_safety"] == pytest.approx(
        auto["results"]["bishop"]["factor_of_safety"], rel=1e-12)
    assert not any("failure_direction is" in w for w in r["warnings"])


EMBANKMENT = dict(
    brink="0.6", units="SI", title="Chowdhury & Xu (1995) example 5 embankment",
    geometry=dict(ground_surface=[[0, 15], [30, 15], [55, 25], [60, 25], [80, 15], [90, 15]], base_y=0),
    materials=dict(fill=dict(unit_weight=20, cohesion=10, friction_angle=12),
                   clay=dict(unit_weight=18, cohesion=40, friction_angle=0)),
    regions=[dict(material="fill", polygon=[[30, 15], [55, 25], [60, 25], [80, 15]]),
             dict(material="clay", polygon=[[0, 15], [90, 15], [90, 0], [0, 0]])],
    analysis=dict(methods=["bishop"], slices=40,
                  surface=dict(type="circle", center=[37.369, 42.429], radius=27.429)))


@pytest.mark.parametrize("direction", ["right_to_left", "left_to_right"])
def test_embankment_either_face_no_direction_warning(direction):
    """(28 Dec 2026) An embankment has a face each way: the gentler left face
    (1:2.5, not the steepest segment) is a legitimate failure direction and
    must not be warned about as 'uphill'."""
    d = copy.deepcopy(EMBANKMENT)
    d["analysis"]["failure_direction"] = direction
    m = model.load(d)
    assert not any("failure_direction is" in w for w in m.warnings)


def test_a_circle_without_driving_moment_is_not_analysed():
    """The circle the reversed search ended on (it cuts only the flat ground
    at the toe): Slide's -108 and brink's status driving_below_limit."""
    d = copy.deepcopy(BASE)
    d["analysis"]["failure_direction"] = "left_to_right"
    m = model.load(d)
    c = Circle(23.845, 42.3, 17.625042995040722)
    iv = circle_ground_interval(m.ground, c)
    sl = lem.build_slices(m.ground, c, n_slices=50, interval=iv)
    assert abs(lem.driving_term(sl, c)) < lem.DRIVING_MIN
    res, _ = analysis.solve_circle(m.ground, c, 50, ["bishop", "spencer"])
    for m_ in ("bishop", "spencer"):
        assert res[m_]["status"] == "driving_below_limit" and res[m_]["factor_of_safety"] is None
    # a circle through the slope drives well above the limit
    c2 = Circle(29.104, 55.527, 30.527)
    m2 = model.load(BASE)
    sl2 = lem.build_slices(m2.ground, c2, n_slices=50, interval=circle_ground_interval(m2.ground, c2))
    assert abs(lem.driving_term(sl2, c2)) > 1000.0
