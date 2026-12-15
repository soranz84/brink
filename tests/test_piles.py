"""Piles in brink's input (format 0.6, 16 Dec 2026).

The engine's pile (brink.reinforcement, kind "pile") is verified through the
Slide batch (#049 and #054 shear; #106 Ito & Matsui against Slide's solved
files); here: Slide2 Verification #54 written in this format reproduces the
batch on its critical circle, the force of each failure mode against a hand
calculation, the validation messages and the figure.
verification/piles_native.py checks #54 and #106 against the batch."""
from __future__ import annotations

import copy

import pytest

from brink import analysis, model
from brink.supportcap import ito_matsui_p

#: Slide2 Verification #54 with the pile (numbers of Slide's model file):
#: one soil, a passive shear pile of 10.7 kN at x = 9 m
VP054 = dict(
    brink="0.6", title="Slide2 Verification #54, with pile", units="SI",
    geometry=dict(ground_surface=[[-6.0, 0.0], [0.0, 0.0], [8.0, 4.0], [12.0, 4.0]], base_y=-5.0),
    materials=dict(soil1=dict(unit_weight=15.68, cohesion=4.9, friction_angle=10.0)),
    regions=[dict(material="soil1", polygon=[[-6, 0], [0, 0], [8, 4], [12, 4], [12, -5], [-6, -5]])],
    supports=[dict(type="pile", points=[[9.0, 4.0], [9.0, -2.0]], spacing=1.0, failure_mode="shear",
                   shear_capacity=10.7, application="passive")],
    analysis=dict(methods=["bishop"], slices=30, failure_direction="right_to_left",
                  surface=dict(type="circle", center=[2.674235030955555, 7.376495896271632],
                               radius=8.101798814190527)))


def _run(d, method="bishop"):
    r = analysis.run(model.load(d))["results"][method]
    sf = r["critical_surface"].get("support_forces") or []
    return r, (sf[0] if sf else None)


def _with(**p):
    d = copy.deepcopy(VP054)
    d["supports"][0].update(p)
    for k in [k for k, v in p.items() if v is None]:
        del d["supports"][0][k]
    return d


def test_problem_54_reproduces_the_batch():
    """Bishop 1.1931775918 on the batch's critical circle (published 1.193)."""
    r, s = _run(VP054)
    assert r["factor_of_safety"] == pytest.approx(1.1931775918112024, rel=1e-9)
    assert s["force_kN_per_m"] == pytest.approx(10.7) and s["governed_by"] == "pile shear"


def test_shear_divided_by_spacing():
    _, s = _run(_with(spacing=2.0))
    assert s["force_kN_per_m"] == pytest.approx(10.7 / 2.0)


def test_efw_force_by_hand():
    """P = top_pressure H + efw H^2 / 2 per pile, H from the pile top to the
    slip surface, F = P / S; at the crossing or at the diagram's centroid."""
    d = _with(failure_mode="efw", shear_capacity=None, equivalent_fluid_unit_weight=12.0,
              top_pressure=3.0, spacing=1.5, force_location="intersection")
    _, s = _run(d)
    H = 4.0 - s["point"][1]          # the result rounds the point to 0.1 mm
    assert s["force_kN_per_m"] == pytest.approx((3.0 * H + 12.0 * H * H / 2) / 1.5, rel=1e-4)
    d["supports"][0]["force_location"] = "centroid"
    _, c = _run(d)
    assert c["force_kN_per_m"] == pytest.approx(s["force_kN_per_m"], rel=1e-12)
    assert 4.0 - H < c["point"][1] < 4.0            # above the crossing


def test_ito_matsui_force_by_hand():
    """The engine integrates p(z) of Ito & Matsui (Eq. 13) with the vertical
    effective stress over the pile from its top to the crossing and divides
    by D1 = spacing; a hand midpoint sum with 400 parts agrees within 0.5%."""
    d = _with(failure_mode="ito_matsui", shear_capacity=None, diameter=0.4, spacing=1.2,
              force_location="intersection")
    _, s = _run(d)
    ycross = s["point"][1]
    n, P = 400, 0.0
    for k in range(n):
        z = (k + 0.5) / n * (4.0 - ycross)               # depth below the ground (= pile top)
        P += ito_matsui_p(4.9, 10.0, 15.68 * z, 1.2, 0.8) * (4.0 - ycross) / n
    assert s["force_kN_per_m"] == pytest.approx(P / 1.2, rel=5e-3)


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def test_pile_checks():
    d = copy.deepcopy(VP054)
    d["brink"] = "0.5"
    assert any(i.path == "brink" and "piles" in i.message for i in _issues(d))
    assert any("needs shear_capacity" in i.message for i in _issues(_with(shear_capacity=None)))
    assert any("force_location" in i.message
               for i in _issues(_with(failure_mode="efw", shear_capacity=None,
                                      equivalent_fluid_unit_weight=10.0)))
    assert any("do(es) not apply" in i.message for i in _issues(_with(diameter=0.3)))
    assert any(i.path == "supports/0/diameter"
               for i in _issues(_with(failure_mode="ito_matsui", shear_capacity=None, diameter=1.0,
                                      force_location="centroid")))
    assert any(i.path == "supports/0/points" for i in _issues(_with(points=[[9, -2], [9, 4]])))
    assert any(i.path == "supports/0/points/1" for i in _issues(_with(points=[[9, 4], [9, -6]])))
    assert _issues(_with(application=None))


def test_pile_figure(tmp_path):
    from brink import plot
    m = model.load(VP054)
    plot.model_figure(m, tmp_path / "m.png")
    assert (tmp_path / "m.png").stat().st_size > 0
