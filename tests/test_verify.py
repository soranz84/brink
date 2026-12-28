"""`brink verify`: re-check a result from the inputs it records (GitHub
issue #10, 16 Dec 2026).  A result of this installation must be reproduced
exactly; a changed value, a changed surface or another model must not."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from brink import api, cli
from brink.verify import verify

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "brink" / "examples" / "acads_1a.yaml"
BASE = dict(
    brink="0.6", title="ACADS 1(a) geometry", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["bishop", "spencer", "gle", "janbu_corrected", "ordinary"], slices=30,
                  surface=dict(type="circle", center=[29.104, 55.527], radius=30.527)))


def _grid():
    """A small grid search with slope limits (the limits act on the
    critical circle's run below the ground)."""
    d = copy.deepcopy(BASE)
    d["analysis"]["surface"] = dict(type="grid_search", x=[22.8, 43.7], y=[42.3, 62.6],
                                    intervals=[4, 4], radii=3, slope_limits=[20, 70])
    return d


def _crack():
    d = copy.deepcopy(BASE)
    d["analysis"]["surface"] = dict(type="circle", center=[35, 45], radius=23)
    d["tension_crack"] = dict(depth=2.0, water="full")
    return d


def _block():
    d = copy.deepcopy(BASE)
    d["analysis"]["methods"] = ["spencer", "gle", "janbu_corrected"]
    d["analysis"]["surface"] = dict(
        type="block_search", surfaces=60, optimize=False,
        left_projection_angle=[150, 170], right_projection_angle=[30, 60],
        objects=[dict(type="window", points=[[30, 21], [38, 21], [38, 24], [30, 24]]),
                 dict(type="window", points=[[40, 21], [48, 21], [48, 25], [40, 25]])])
    return d


@pytest.mark.parametrize("make", [lambda: BASE, _grid, _crack, _block],
                         ids=["circle", "grid_limits", "crack", "block_search"])
def test_own_result_is_reproduced_exactly(make):
    d = make()
    res = api.run(d)
    assert res["status"] in ("ok", "partial")
    rep = verify(res, d)
    assert rep["status"] == "reproduced", json.dumps(rep, indent=1)[:3000]
    assert rep["input"]["matches_recorded"] == "content"
    for m, c in rep["critical_surfaces"].items():
        if c["checked"]:
            assert c["rel_diff"] == 0.0
    for m, c in rep["rerun"]["methods"].items():
        assert c.get("rel_diff", 0.0) == 0.0 and c["surface_max_diff_m"] == 0.0


def test_changed_value_or_surface_is_not_reproduced():
    res = api.run(BASE)
    bad = copy.deepcopy(res)
    bad["results"]["spencer"]["factor_of_safety"] *= 1.0 + 1e-5
    rep = verify(bad, BASE, surfaces_only=True)
    assert rep["status"] == "not_reproduced"
    assert not rep["critical_surfaces"]["spencer"]["ok"]
    assert rep["critical_surfaces"]["bishop"]["ok"]
    assert rep["rerun"]["done"] is False
    # a surface moved by 1 cm: its factor of safety is not the recorded one
    bad = copy.deepcopy(res)
    bad["results"]["bishop"]["critical_surface"]["radius"] += 0.01
    rep = verify(bad, BASE)
    assert rep["status"] == "not_reproduced"
    assert not rep["critical_surfaces"]["bishop"]["ok"]
    assert not rep["rerun"]["methods"]["bishop"]["ok"]


def test_other_model_or_not_a_result():
    res = api.run(BASE)
    d = copy.deepcopy(BASE)
    d["materials"]["soil"]["cohesion"] = 3.1
    rep = verify(res, d)
    assert rep["status"] == "input_mismatch" and "critical_surfaces" not in rep
    assert verify({"results": {}}, BASE)["status"] == "invalid_result"
    assert verify(res, {"brink": "0.1"})["status"] == "invalid_input"


def test_cli_file_and_exit_codes(tmp_path):
    """A result written by `brink run FILE` records the file's bytes; the
    same file verifies (exit 0), the same model as other text still matches
    by content; a changed result exits 4."""
    mf = tmp_path / "m.yaml"
    mf.write_text("# a comment changes the bytes, not the content\n" + yaml.safe_dump(BASE),
                  encoding="utf-8")
    rf = tmp_path / "r.json"
    assert cli.main(["run", str(mf), "-o", str(rf)]) == 0
    out = tmp_path / "v.json"
    assert cli.main(["verify", str(rf), str(mf), "--surfaces-only", "-o", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["input"]["matches_recorded"] == "file"
    other = tmp_path / "m2.yaml"
    other.write_text(yaml.safe_dump(BASE), encoding="utf-8")
    assert verify(json.loads(rf.read_text()), str(other), surfaces_only=True)["status"] == "input_mismatch"
    r = json.loads(rf.read_text())
    r["results"]["gle"]["factor_of_safety"] = 1.5
    rf.write_text(json.dumps(r))
    assert cli.main(["verify", str(rf), str(mf), "--surfaces-only", "-o", str(out)]) == 4
    assert cli.main(["verify", str(tmp_path / "missing.json"), str(mf)]) == 1


def test_reliability_index_is_compared():
    """FORM on one circle (tests/test_reliability.py's model): beta is
    reproduced exactly; a changed beta is not."""
    d = {"brink": "0.2", "units": "SI",
         "geometry": {"ground_surface": [[-10, 10], [10, 10], [20, 0], [40, 0]], "base_y": -5},
         "materials": {"s": {"unit_weight": 20, "cohesion": 10, "friction_angle": 25}},
         "regions": [{"material": "s",
                      "polygon": [[-10, 10], [10, 10], [20, 0], [40, 0], [40, -5], [-10, -5]]}],
         "analysis": {"methods": ["bishop"], "surface": {"type": "circle", "center": [12, 18],
                                                          "radius": 15}},
         "reliability": {"method": "bishop", "variables": [
             {"parameter": "cohesion", "material": "s", "cov": 0.3},
             {"parameter": "tan_friction_angle", "material": "s", "cov": 0.15}]}}
    res = api.run(d)
    rep = verify(res, d)
    assert rep["status"] == "reproduced"
    assert rep["rerun"]["reliability_beta"]["recorded"] == rep["rerun"]["reliability_beta"]["recomputed"]
    res["reliability"]["beta"] *= 1.001
    rep = verify(res, d)
    assert rep["status"] == "not_reproduced" and not rep["rerun"]["reliability_beta"]["ok"]


def test_other_version_is_a_warning():
    res = api.run(BASE)
    res["brink_version"] = "0.0.1"
    rep = verify(res, BASE, surfaces_only=True)
    assert rep["status"] == "reproduced"
    assert any("0.0.1" in w for w in rep["warnings"])
