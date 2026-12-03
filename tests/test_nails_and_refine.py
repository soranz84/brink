"""Input format 0.2: soil nails; and the local refinement of the grid search
(3 Dec 2026)."""
import copy
from pathlib import Path

import numpy as np
import pytest
import yaml

import brink.api as b
from brink.model import ModelError, load

EX = Path(__file__).resolve().parents[1] / "brink" / "examples" / "nailed_slope.yaml"


def _d():
    return yaml.safe_load(EX.read_text(encoding="utf-8"))


def _single(d, center=(8.25, 11.75), radius=12.82):
    d = copy.deepcopy(d)
    d["analysis"]["surface"] = {"type": "circle", "center": list(center), "radius": radius}
    return d


def test_nail_validation():
    d = _d()
    d["brink"] = "0.1"
    assert any(i.path == "brink" for i in _issues(d))
    d = _d()
    d["supports"][0]["head"] = [1.5, 9.5]            # 1 m above the face
    iss = _issues(d)
    assert iss[0].path == "supports/0/head" and "8.5" in iss[0].hint
    d = _d()
    d["supports"][3]["length"] = 40                  # tip below the base
    assert any(i.path == "supports/3/length" for i in _issues(d))


def _issues(d):
    with pytest.raises(ModelError) as e:
        load(d)
    return e.value.issues


def test_nail_points_into_the_slope():
    m = load(_d())
    s = m.supports[0]
    assert m.ground.slide_sign == 1.0                # the slope descends to the right
    assert s.tip[0] < s.head[0] and s.tip[1] < s.head[1]
    assert s.length == pytest.approx(8.0)


def test_nails_raise_the_factor_of_safety_and_report_their_forces():
    d = _single(_d())
    bare = copy.deepcopy(d)
    bare.pop("supports")
    rb, rn = b.run(bare), b.run(d)
    fb, fn = rb["results"]["bishop"]["factor_of_safety"], rn["results"]["bishop"]["factor_of_safety"]
    assert fn > fb
    sf = rn["results"]["bishop"]["critical_surface"]["support_forces"]
    assert len(sf) == 4 and all(f["governed_by"] == "pullout" for f in sf)
    # pull-out = bond x length beyond the surface / spacing
    for f in sf:
        assert f["force_kN_per_m"] == pytest.approx(31.4 * f["length_beyond_surface_m"] / 1.5, rel=1e-9)


def test_negligible_nails_leave_the_bare_value():
    d = _single(_d())
    for n in d["supports"]:
        n["tensile_capacity"] = 1e-9
    bare = copy.deepcopy(d)
    bare.pop("supports")
    f0 = b.run(bare)["results"]["bishop"]["factor_of_safety"]
    assert b.run(d)["results"]["bishop"]["factor_of_safety"] == pytest.approx(f0, rel=1e-6)


@pytest.mark.slow
def test_refinement_lowers_and_is_grid_independent_on_the_nailed_cut():
    """Two different grids: grid minima 1.085 and 1.087 (Bishop); refined both
    1.0307 (Bishop) and 1.0331 (Spencer)."""
    out = []
    for y, x in (([4, 35], [-8, 18]), ([0, 35], [-10, 20])):
        d = _d()
        d["analysis"]["surface"].update(y=y, x=x, intervals=[16, 16], refine=True)
        r = b.run(d)
        ri = r["search"]["refine"]
        for k in ("bishop", "spencer"):
            assert r["results"][k]["factor_of_safety"] <= ri[k]["grid_factor_of_safety"]
        out.append((r["results"]["bishop"]["factor_of_safety"], r["results"]["spencer"]["factor_of_safety"]))
    assert out[0] == pytest.approx(out[1], abs=2e-4)
    assert out[0][0] == pytest.approx(1.0307, abs=5e-4)
