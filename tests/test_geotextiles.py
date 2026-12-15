"""Geotextiles in brink's input (format 0.6, 15 Dec 2026).

The engine's geosynthetic (brink.reinforcement, kind "geotextile", Slide2
help "Geosynthetic") is verified through the Slide batch; here: the capacity
modes on a small model (tensile, pull-out, an anchored embedded end,
stripping with a face connection, coverage), active against passive, the
validation messages and the figure.  verification/geotextiles_native.py
checks the format against the batch on Slide's #087-1, #092-1 and #094-1."""
from __future__ import annotations

import copy
import math

import pytest

from brink import analysis, model

#: a 2:1 slope 10 m high in a frictional fill, one geotextile 3 m above the
#: toe from the face 12 m into the slope; the circle crosses it
BASE = dict(
    brink="0.6", title="geotextile test", units="SI",
    geometry=dict(ground_surface=[[0, 0], [10, 0], [30, 10], [50, 10]], base_y=-10),
    materials=dict(fill=dict(unit_weight=20, cohesion=2, friction_angle=30)),
    regions=[dict(material="fill", polygon=[[0, 0], [10, 0], [30, 10], [50, 10], [50, -10], [0, -10]])],
    supports=[dict(type="geotextile", points=[[16, 3], [28, 3]], tensile_strength=50,
                   anchorage="none", interface_friction_angle=25, application="passive")],
    analysis=dict(methods=["bishop"], slices=40, failure_direction="right_to_left",
                  surface=dict(type="circle", center=[14, 26], radius=26)))
GAMMA = 20.0


def _model(**g):
    d = copy.deepcopy(BASE)
    d["supports"][0].update(g)
    for k in [k for k, v in g.items() if v is None]:
        del d["supports"][0][k]
    return d


def _run(d):
    r = analysis.run(model.load(d))["results"]["bishop"]
    sf = r["critical_surface"]["support_forces"]
    return r, (sf[0] if sf else None)


def _crossing_x():
    _, s = _run(_model(tensile_strength=1e-3))
    return s["point"][0]


def _tau_integral(x0, x1, y=3.0, delta=25.0, a=0.0):
    """Both faces: 2 * integral of a + gamma (h(x) - y) tan(delta) dx, the
    ground of BASE (h = (x - 10) / 2 on the slope, 10 behind it)."""
    def h(x):
        return min(max((x - 10) / 2, 0.0), 10.0)
    n = 4000
    dx = (x1 - x0) / n
    s = sum(a + GAMMA * max(h(x0 + (k + 0.5) * dx) - y, 0.0) * math.tan(math.radians(delta))
            for k in range(n)) * dx
    return 2.0 * s


def test_tensile_governs():
    r, s = _run(_model(tensile_strength=5.0))
    assert r["converged"] and s["governed_by"] == "tensile"
    assert s["force_kN_per_m"] == pytest.approx(5.0)


def test_pullout_and_stripping_follow_the_interface_shear():
    """Without anchorage the force is the smaller of pull-out (the part
    beyond the surface) and stripping (the part inside the mass), 2 a + 2
    sigma_v' tan(delta) per metre on both faces; the engine integrates over
    50 segments, so agreement within 1%."""
    xc = _crossing_x()
    r, s = _run(_model(tensile_strength=1e6))
    inside = _tau_integral(16.0, xc)        # the face end lies in the mass
    beyond = _tau_integral(xc, 28.0)
    assert s["governed_by"] in ("pullout", "stripping")
    assert s["force_kN_per_m"] == pytest.approx(min(inside, beyond), rel=0.01)


def test_anchorage_and_coverage():
    big = 1e6
    _, s_none = _run(_model(tensile_strength=big))
    # embedded end anchored: no pull-out, stripping or tensile instead
    _, s_emb = _run(_model(tensile_strength=big, anchorage="embedded"))
    assert s_emb["governed_by"] != "pullout"
    # face end anchored with a connection strength: stripping grows by it
    _, s_face = _run(_model(tensile_strength=big, anchorage="face", connection_strength=30.0))
    assert s_face["force_kN_per_m"] >= s_none["force_kN_per_m"]
    # 50% coverage halves the interface capacities
    _, s_half = _run(_model(tensile_strength=big, coverage=50.0))
    assert s_half["force_kN_per_m"] == pytest.approx(0.5 * s_none["force_kN_per_m"], rel=1e-9)


def test_reinforcement_raises_and_application_matters():
    d0 = copy.deepcopy(BASE)
    del d0["supports"]
    f0 = analysis.run(model.load(d0))["results"]["bishop"]["factor_of_safety"]
    fp, _ = _run(_model())
    fa, _ = _run(_model(application="active"))
    assert fp["factor_of_safety"] > f0 and fa["factor_of_safety"] > f0
    assert abs(fp["factor_of_safety"] - fa["factor_of_safety"]) > 1e-4


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


def test_geotextile_checks():
    d = _model()
    d["brink"] = "0.5"
    assert any(i.path == "brink" and "geotextiles" in i.message for i in _issues(d))
    assert any(i.path == "supports/0/points/1" for i in _issues(_model(points=[[16, 3], [28, 12]])))
    assert any(i.path == "supports/0/points" for i in _issues(_model(points=[[16, 3], [16, 3]])))
    assert any(i.path == "supports/0/connection_strength"
               for i in _issues(_model(connection_strength=10.0)))
    assert _issues(_model(anchorage=None))
    assert _issues(_model(interface_friction_angle=None))


def test_geotextile_figure(tmp_path):
    from brink import plot
    m = model.load(_model(anchorage="face", connection_strength=10.0))
    plot.model_figure(m, tmp_path / "m.png")
    plot.result_figure(m, analysis.run(m), tmp_path / "r.png")
    assert (tmp_path / "m.png").stat().st_size > 0 and (tmp_path / "r.png").stat().st_size > 0
