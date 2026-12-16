"""Rapid drawdown in brink's own input format (format 0.6, 16 Dec 2026).

The stage formulas are tested in test_drawdown.py and the staged analysis
against Slide's #95-#101 through the batch (verification/drawdown_native.py
converts those models to this format: equal to the batch on every critical
circle).  Here: validation, and checks with an exact answer.
"""
import copy

import numpy as np
import pytest

from brink import analysis, model

WT_BEFORE = [[0.0, 18.0], [60.0, 18.0]]
WT_AFTER = [[0.0, 11.0], [60.0, 14.0]]
CIRCLE = {"type": "circle", "center": [30.0, 32.0], "radius": 24.0}


def _base(**extra) -> dict:
    """A slope descending to the left into a reservoir: fill over clay
    (y < 5), water at 18 m before drawdown."""
    d = {"brink": "0.6", "units": "SI",
         "geometry": {"ground_surface": [[0, 10], [20, 10], [40, 20], [60, 20]], "base_y": 0},
         "materials": {"fill": {"unit_weight": 19.0, "cohesion": 5.0, "friction_angle": 30.0},
                       "clay": {"unit_weight": 18.0, "cohesion": 10.0, "friction_angle": 25.0}},
         "regions": [{"material": "fill", "polygon": [[0, 5], [60, 5], [60, 20], [40, 20], [20, 10], [0, 10]]},
                     {"material": "clay", "polygon": [[0, 0], [60, 0], [60, 5], [0, 5]]}],
         "water": {"water_table": WT_BEFORE},
         "analysis": {"methods": ["bishop", "spencer", "gle"], "slices": 30, "surface": dict(CIRCLE)}}
    d.update(extra)
    return d


def _rd(method="army_corps_2stage", und=None):
    return {"method": method, "water_table_after": WT_AFTER,
            "undrained_materials": und or {"fill": {"cohesion_r": 8.0, "friction_angle_r": 16.0}}}


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return {(i.path, i.message) for i in e.value.issues}


def _F(d):
    out = analysis.run(model.load(d))
    return {m: r["factor_of_safety"] for m, r in out["results"].items()}, out


def test_validation():
    d = _base(rapid_drawdown=_rd(und={"fill": {"cohesion_r": 8.0}, "sand": {"b_bar": 1.0}}))
    d["water"] = {"ru": 0.2}
    d["analysis"]["methods"] = ["bishop", "janbu_corrected"]
    d["seismic"] = {"kh": 0.1}
    msgs = " | ".join(m for _, m in _issues(d))
    assert "needs the water level before drawdown" in msgs
    assert "needs friction_angle_r" in msgs
    assert "material 'sand' is not defined" in msgs
    assert "janbu_corrected is/are not available with rapid drawdown" in msgs
    assert "not combined with 'seismic'" in msgs
    d = _base(rapid_drawdown=_rd("b_bar", {"fill": {"b_bar": 1.0, "cohesion_r": 3.0}}))
    d["analysis"]["surface"] = {"type": "polyline", "points": [[18, 10], [30, 6], [45, 20]]}
    msgs = " | ".join(m for _, m in _issues(d))
    assert "cohesion_r do(es) not apply to method 'b_bar'" in msgs
    assert "circular surfaces only" in msgs
    d = _base(rapid_drawdown=_rd())
    d["brink"] = "0.5"
    assert any("'rapid_drawdown' needs input format 0.6" in m for _, m in _issues(d))
    d = _base(rapid_drawdown=dict(_rd(), water_table_after=[[5, 11], [60, 14]]))
    assert any("spans x = 5" in m for _, m in _issues(d))


def test_bbar_without_level_change_is_the_drained_analysis():
    """B-bar with the same water table before and after: no water removed,
    the pore pressures stay those before drawdown, so F is the ordinary
    effective-stress F of the model without drawdown."""
    rd = dict(_rd("b_bar", {"fill": {"b_bar": 1.0}}), water_table_after=WT_BEFORE)
    got, out = _F(_base(rapid_drawdown=rd))
    want, _ = _F(_base())
    for m in want:
        assert got[m] == pytest.approx(want[m], rel=1e-10), m
    assert out["settings"]["rapid_drawdown"]["method"] == "b_bar"


def test_undrained_material_off_the_surface_is_the_drained_analysis_after():
    """The circle stays in the fill; with only the clay undrained, every base
    keeps (c', phi') and the after-drawdown water table: F is the drained F
    with the water table after drawdown (no saturated unit weight, so the
    weight does not depend on which table sets it)."""
    for meth in ("army_corps_2stage", "duncan_wright_wong", "lowe_karafiath"):
        got, out = _F(_base(rapid_drawdown=_rd(meth, {"clay": {"cohesion_r": 8.0,
                                                               "friction_angle_r": 16.0}})))
        want, _ = _F(_base(water={"water_table": WT_AFTER}))
        for m in want:
            assert got[m] == pytest.approx(want[m], rel=1e-10), (meth, m)
        st = out["results"]["bishop"]["rapid_drawdown_stages"]
        assert st["F2"] == pytest.approx(want["bishop"], rel=1e-10)


def test_native_equals_engine_on_hand_built_ground():
    """The format's run equals brink.drawdown.staged_analysis on grounds
    built directly (geometry.Ground), for each method and drawdown method."""
    from brink.drawdown import DrawdownMaterial, DrawdownSpec, staged_analysis
    from brink.geometry import Circle, Ground, Material, Region, circle_ground_interval
    d0 = _base()
    regs = [Region(Material("fill", 19.0, 5.0, 30.0), np.array(d0["regions"][0]["polygon"], float)),
            Region(Material("clay", 18.0, 10.0, 25.0), np.array(d0["regions"][1]["polygon"], float))]
    S = np.array(d0["geometry"]["ground_surface"], float)
    gb = Ground(S, regs, base_y=0.0, phreatic=np.array(WT_BEFORE), gamma_w=9.81)
    ga = Ground(S, regs, base_y=0.0, phreatic=np.array(WT_AFTER), gamma_w=9.81,
                weight_table=np.array(WT_BEFORE))
    c = Circle(*CIRCLE["center"], CIRCLE["radius"])
    iv = circle_ground_interval(gb, c)
    for meth, code in (("army_corps_2stage", "ace"), ("duncan_wright_wong", "dww"),
                       ("lowe_karafiath", "lk"), ("b_bar", "bbar")):
        und = {"fill": {"b_bar": 0.8}} if code == "bbar" else None
        got, out = _F(_base(rapid_drawdown=_rd(meth, und)))
        spec = DrawdownSpec(code, 0, [], {
            "fill": DrawdownMaterial(True, 5.0, 30.0, cR=8.0, phiR=16.0, bbar=0.8),
            "clay": DrawdownMaterial(False, 10.0, 25.0)})
        for m in ("bishop", "spencer", "gle"):
            r = staged_analysis(spec, gb, ga, c, iv, m, 30)
            assert r["status"] == "converged"
            assert got[m] == pytest.approx(r["F"], rel=1e-12), (meth, m)
        st = out["results"]["bishop"]["rapid_drawdown_stages"]
        assert ("F1" in st) == (code != "bbar")
        assert ("stage3_drained_slices" in st) == (code == "dww")


def test_drawdown_lowers_the_factor_of_safety():
    """Drawdown with undrained fill: lower than before drawdown (stage 1)."""
    got, out = _F(_base(rapid_drawdown=_rd()))
    st = out["results"]["bishop"]["rapid_drawdown_stages"]
    assert got["bishop"] == pytest.approx(st["F2"], rel=1e-12)
    assert got["bishop"] < st["F1"]
    assert "rapid drawdown" in out["results"]["bishop"]["method"]


def test_grid_search_with_drawdown():
    """A grid search minimises the drawdown factor of safety: the critical
    circle re-solved gives the recorded value, which differs from the
    drained search's."""
    d = _base(rapid_drawdown=_rd())
    d["analysis"]["methods"] = ["bishop"]
    d["analysis"]["surface"] = {"type": "grid_search", "x": [24, 40], "y": [26, 40],
                                "intervals": [4, 4], "radii": 4}
    out = analysis.run(model.load(d))
    r = out["results"]["bishop"]
    assert r["converged"]
    assert not any("re-solved" in w for w in out["warnings"])
    cs = r["critical_surface"]
    one = copy.deepcopy(d)
    one["analysis"]["surface"] = {"type": "circle", "center": cs["center"], "radius": cs["radius"]}
    f1, _ = _F(one)
    assert f1["bishop"] == pytest.approx(r["factor_of_safety"], rel=1e-12)
    # the drained search (no drawdown) gives a different value on the grid
    d2 = copy.deepcopy(d)
    del d2["rapid_drawdown"]
    assert analysis.run(model.load(d2))["results"]["bishop"]["factor_of_safety"] != \
        pytest.approx(r["factor_of_safety"], rel=1e-6)
