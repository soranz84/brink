"""Vertical pseudo-static seismic coefficient (format 0.6, 16 Dec 2026).

A vertical force kv * W at each slice's centroid, positive downward.  No
Slide or SLOPE/W verification model uses kv on its own (SLOPE/W's only ones
also have distributed reinforcement), so the checks are an exact
equivalence and the signs: without water and without kh, kv * W is the
same as unit weights (1 + kv) gamma in every method; with kh the horizontal
force keeps the weight W (as SLOPE/W's slice tables show: SeismicForceX =
kh W, SeismicForceY = kv W)."""
from __future__ import annotations

import copy

import pytest

from brink import analysis, model

BASE = dict(
    brink="0.6", title="kv test", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])],
    analysis=dict(methods=["ordinary", "bishop", "spencer", "gle", "janbu_corrected"], slices=30,
                  surface=dict(type="circle", center=[35, 45], radius=23)))
METHODS = BASE["analysis"]["methods"]


def _fs(d):
    r = analysis.run(model.load(d))["results"]
    assert all(r[m]["converged"] for m in METHODS)
    return {m: r[m]["factor_of_safety"] for m in METHODS}


def _model(kh=None, kv=None, gamma=20.0, cohesion=3.0, phi=19.6):
    d = copy.deepcopy(BASE)
    d["materials"]["soil"].update(unit_weight=gamma, cohesion=cohesion, friction_angle=phi)
    if kh is not None or kv is not None:
        d["seismic"] = {"kh": kh or 0.0}
        if kv is not None:
            d["seismic"]["kv"] = kv
    return d


@pytest.mark.parametrize("kv", [0.1, -0.15])
def test_kv_equals_scaled_unit_weight(kv):
    a = _fs(_model(kv=kv))
    b = _fs(_model(gamma=20.0 * (1 + kv)))
    for m in METHODS:
        assert a[m] == pytest.approx(b[m], rel=1e-9)


def test_zero_kv_changes_nothing():
    a, b = _fs(_model(kh=0.1)), _fs(_model(kh=0.1, kv=0.0))
    for m in METHODS:
        assert a[m] == b[m]


def test_horizontal_force_keeps_the_unfactored_weight():
    """With kh, kv * W is not the same as scaling the weight: the scaled
    model also scales the horizontal force kh W, so it is less safe."""
    a = _fs(_model(kh=0.15, kv=0.1))
    b = _fs(_model(kh=0.15, gamma=22.0))
    for m in METHODS:
        assert b[m] < a[m]


def test_sign_on_an_undrained_soil():
    """phi = 0: more weight only drives; a downward kv lowers F, an upward
    one raises it."""
    f0 = _fs(_model(cohesion=40.0, phi=0.0))
    fd = _fs(_model(kv=0.1, cohesion=40.0, phi=0.0))
    fu = _fs(_model(kv=-0.1, cohesion=40.0, phi=0.0))
    for m in METHODS:
        assert fd[m] < f0[m] < fu[m]


def test_kv_checks_and_report():
    d = _model(kh=0.1, kv=0.05)
    d["brink"] = "0.5"
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    assert any("seismic.kv" in i.message for i in e.value.issues)
    r = analysis.run(model.load(_model(kh=0.1, kv=0.05)))
    assert r["settings"]["seismic_kv"] == 0.05
    from brink import tables
    assert "downward" in tables.materials_table(model.load(_model(kh=0.1, kv=0.05)).data)
