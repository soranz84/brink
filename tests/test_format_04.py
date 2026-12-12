"""Input format 0.4 (12 Dec 2026): pseudo-static seismic loading and the Hu
option 'parallel_seepage' (format 0.3's 'auto')."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

from brink import analysis, model
from brink.geometry import Circle, circle_ground_interval
from brink.lem import bishop_solve, build_slices, morgenstern_price_solve

ROOT = Path(__file__).resolve().parents[1]
BASE = dict(
    brink="0.4", title="ACADS 1(a) geometry", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["bishop", "spencer"], slices=30,
                  surface=dict(type="circle", center=[35, 45], radius=23)))


def _d(**extra):
    d = copy.deepcopy(BASE)
    d.update(extra)
    return d


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def test_seismic_needs_format_04_and_a_valid_kh():
    d = _d(seismic=dict(kh=0.1))
    d["brink"] = "0.3"
    assert any(i.path == "brink" and "'seismic'" in i.message for i in _issues(d))
    assert _issues(_d(seismic=dict(kh=-0.1)))
    assert _issues(_d(seismic=dict(kh=0.1, kv=0.05)))      # no vertical coefficient


def test_seismic_lowers_f_and_matches_the_engine():
    r0 = analysis.run(model.load(_d()))["results"]
    m = model.load(_d(seismic=dict(kh=0.15)))
    r = analysis.run(m)
    assert r["settings"]["seismic_kh"] == 0.15
    c = Circle(35, 45, 23)
    sl = build_slices(m.ground, c, n_slices=30, interval=circle_ground_interval(m.ground, c))
    b = bishop_solve(sl, circle=c, kh=0.15)
    s = morgenstern_price_solve(sl, "constant", f_seed=b.F, circle=c, kh=0.15)
    assert r["results"]["bishop"]["factor_of_safety"] == pytest.approx(b.F, rel=1e-12)
    assert r["results"]["spencer"]["factor_of_safety"] == pytest.approx(s.F, rel=1e-12)
    for k in ("bishop", "spencer"):
        assert r["results"][k]["factor_of_safety"] < r0[k]["factor_of_safety"]


def test_parallel_seepage_is_format_03_auto():
    wt = [[20, 24], [30, 24], [50, 31], [70, 31]]
    a = model.load(_d(water=dict(water_table=wt, hu="parallel_seepage")))
    d3 = _d(water=dict(water_table=wt, hu="auto"))
    d3["brink"] = "0.3"
    b = model.load(d3)
    assert not b.warnings
    x, y = np.array([40.0, 60.0]), np.array([22.0, 30.0])
    assert np.array_equal(a.ground.pore_pressure_at(x, y), b.ground.pore_pressure_at(x, y))
    assert model.load(_d(water=dict(water_table=wt, hu="auto"))).warnings     # renamed in 0.4
    d = _d(water=dict(water_table=wt, hu="parallel_seepage"))
    d["brink"] = "0.3"
    assert any(i.path == "brink" for i in _issues(d))


def test_problem_4_model_on_its_critical_circles():
    """verification/models/vp004.yaml (Slide2 Verification Problem #4, kh =
    0.15) on the critical circles that the batch and brink's own input both
    find (12 Dec 2026): the values of both runs; published Bishop 1.016,
    Spencer 0.991, GLE 0.989, Janbu corrected 0.965."""
    d = yaml.safe_load((ROOT / "verification" / "models" / "vp004.yaml").read_text(encoding="utf-8"))
    want = {"bishop": ([34.120568981725, 43.25439091481999], 18.781432245291995, 1.0155415818235014),
            "spencer": ([34.120568981725, 43.25439091481999], 18.781432245291995, 0.991308834960533),
            "gle": ([34.120568981725, 44.26507722437999], 19.63714052897094, 0.9886297441154273),
            "janbu_corrected": ([35.10862798585, 41.2330182957], 17.20537633557654, 0.9651103156125129)}
    for m, (c, R, F) in want.items():
        d["analysis"]["methods"] = [m]
        d["analysis"]["surface"] = dict(type="circle", center=c, radius=R)
        r = analysis.run(model.load(d))["results"][m]
        assert r["factor_of_safety"] == pytest.approx(F, rel=1e-12)
