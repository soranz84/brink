"""Input format 0.3 (12 Dec 2026): non-circular surfaces, weak layers,
Anisotropic Linear materials and the moment axis in brink's own input.

The searches run here without the local optimisation (``optimize: false``)
and with few surfaces, to keep the tests fast; the optimisation is the same
code as the verification batch's (brink.ncsearch), whose results were
checked unchanged on five non-circular batch files when it was moved there."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from brink import analysis, model
from brink.geometry import PolylineSurface
from brink.lem import build_slices, morgenstern_price_solve, surface_ground_interval

BASE = dict(
    brink="0.3", title="ACADS 1(a) geometry", units="SI",
    geometry=dict(ground_surface=[[20, 25], [30, 25], [50, 35], [70, 35]], base_y=20),
    materials=dict(soil=dict(unit_weight=20, cohesion=3, friction_angle=19.6)),
    regions=[dict(material="soil", polygon=[[20, 25], [30, 25], [50, 35], [70, 35], [70, 20], [20, 20]])])
POLY = [[28, 25], [35, 22], [45, 24], [55, 35]]


def _model(surface, methods=("spencer", "gle", "janbu_corrected"), **extra):
    d = copy.deepcopy(BASE)
    d["analysis"] = dict(methods=list(methods), slices=30, surface=surface)
    for k, v in extra.items():
        if k == "axis":
            d["analysis"]["axis"] = v
        else:
            d[k] = v
    return d


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return e.value.issues


# --- validation ---------------------------------------------------------

def test_noncircular_needs_format_03():
    d = _model(dict(type="polyline", points=POLY))
    d["brink"] = "0.2"
    iss = _issues(d)
    assert any(i.path == "brink" and "0.3" in i.message for i in iss)


def test_bishop_on_noncircular_needs_axis():
    iss = _issues(_model(dict(type="polyline", points=POLY), methods=("bishop", "spencer")))
    assert any(i.path == "analysis/methods" and "axis" in i.hint for i in iss)


def test_unknown_surface_type_lists_the_types():
    iss = _issues(_model(dict(type="spline", points=POLY)))
    assert any("path_search" in i.hint for i in iss)


def test_block_object_point_count():
    s = dict(type="block_search", objects=[dict(type="window", points=[[30, 22], [45, 22], [45, 24]])])
    iss = _issues(_model(s))
    assert any(i.path == "analysis/surface/objects/0/points" for i in iss)


def test_weak_layer_checks():
    wl = [dict(material="seam", polyline=[[20, 23], [70, 23]])]
    iss = _issues(_model(dict(type="path_search", surfaces=10), weak_layers=wl))
    assert any(i.path == "weak_layers/0/material" for i in iss)
    d = _model(dict(type="circle", center=[40, 50], radius=25),
               weak_layers=[dict(material="soil", polyline=[[20, 23], [70, 23]])])
    assert any(i.path == "weak_layers" for i in _issues(d))


def test_anisotropic_angles_and_bedding_choice():
    d = _model(dict(type="polyline", points=POLY))
    d["materials"]["soil"]["anisotropic_linear"] = dict(cohesion_2=10, friction_angle_2=30,
                                                       angle_a=30, angle_b=10, bedding_angle=0)
    assert any("angle_a" in i.message for i in _issues(d))
    d["materials"]["soil"]["anisotropic_linear"] = dict(cohesion_2=10, friction_angle_2=30,
                                                       angle_a=10, angle_b=30)
    assert _issues(d)                       # neither bedding_angle nor bedding_surface


def test_reliability_needs_a_circular_surface():
    rel = dict(variables=[dict(parameter="cohesion", material="soil", cov=0.2)])
    iss = _issues(_model(dict(type="polyline", points=POLY), methods=("spencer",), reliability=rel))
    assert any(i.path == "reliability" for i in iss)


# --- analysis -------------------------------------------------------------

def test_given_polyline_matches_the_engine_directly():
    """Independent of the analysis layer: the same surface through the
    engine's functions gives the same Spencer value."""
    m = model.load(_model(dict(type="polyline", points=POLY)))
    r = analysis.run(m)
    assert r["status"] == "ok"
    surf = PolylineSurface(np.asarray(POLY, float)).with_ends_on_ground(m.ground)
    from brink.analysis import _moment_surface
    sl = build_slices(m.ground, surf, n_slices=30, interval=surface_ground_interval(m.ground, surf))
    f = morgenstern_price_solve(sl, "constant", f_seed=1.0, circle=_moment_surface(surf, None))
    assert f.ok
    assert r["results"]["spencer"]["factor_of_safety"] == pytest.approx(f.F, rel=1e-8)
    assert r["results"]["spencer"]["critical_surface"]["type"] == "polyline"


def test_spencer_does_not_depend_on_the_axis_bishop_does():
    a = analysis.run(model.load(_model(dict(type="polyline", points=POLY),
                                       methods=("spencer", "bishop"), axis=[40, 45])))
    b = analysis.run(model.load(_model(dict(type="polyline", points=POLY),
                                       methods=("spencer", "bishop"), axis=[30, 60])))
    assert a["results"]["spencer"]["factor_of_safety"] == pytest.approx(
        b["results"]["spencer"]["factor_of_safety"], rel=1e-6)
    assert a["results"]["bishop"]["factor_of_safety"] != pytest.approx(
        b["results"]["bishop"]["factor_of_safety"], rel=1e-6)
    assert "axis (40, 45)" in a["results"]["bishop"]["method"]


@pytest.mark.parametrize("surface", [
    dict(type="path_search", surfaces=80, optimize=False),
    # (one window gives single-vertex wedges, on which Spencer and GLE have
    # no root on this slope: reported as no_root_in_range, not a test case)
    dict(type="block_search", surfaces=150, optimize=False,
         left_projection_angle=[150, 170], right_projection_angle=[30, 60],
         objects=[dict(type="window", points=[[30, 21], [38, 21], [38, 24], [30, 24]]),
                  dict(type="window", points=[[40, 21], [48, 21], [48, 25], [40, 25]])]),
    dict(type="particle_swarm", particles=10, max_iterations=15, initial_surfaces=60, optimize=False),
])
def test_searches_run_reproducibly(surface):
    d = _model(surface)
    r1 = analysis.run(model.load(d))
    r2 = analysis.run(model.load(d))
    assert r1["status"] == "ok"
    for m in ("spencer", "gle", "janbu_corrected"):
        f = r1["results"][m]["factor_of_safety"]
        assert f is not None and 0.8 < f < 2.0
        assert f == r2["results"][m]["factor_of_safety"]
    assert r1["search"]["type"] == surface["type"]
    assert any("random (seed" in w for w in r1["warnings"])
    # each method's surface re-solved gives the recorded value (no warning)
    assert not any("re-solved" in w for w in r1["warnings"])


def test_weak_layer_clips_and_lowers_the_factor_of_safety():
    s = dict(type="path_search", surfaces=150, optimize=False)
    plain = analysis.run(model.load(_model(s)))
    d = _model(s, weak_layers=[dict(name="seam", material="seam", polyline=[[20, 22.5], [70, 22.5]])])
    d["materials"]["seam"] = dict(unit_weight=20, cohesion=0, friction_angle=10)
    weak = analysis.run(model.load(d))
    assert weak["status"] == "ok"
    assert weak["search"]["weak_layers"] == {"n": 1, "handling": "automatic"}
    fw = weak["results"]["spencer"]["factor_of_safety"]
    assert fw < plain["results"]["spencer"]["factor_of_safety"]
    P = np.asarray(weak["results"]["spencer"]["critical_surface"]["points"])
    assert np.any(np.isclose(P[:, 1], 22.5))           # runs along the seam


def test_anisotropic_material_built_and_used():
    d = _model(dict(type="polyline", points=POLY))
    iso = analysis.run(model.load(d))["results"]["spencer"]["factor_of_safety"]
    # same strength across the bedding: the isotropic result
    d["materials"]["soil"]["anisotropic_linear"] = dict(cohesion_2=3, friction_angle_2=19.6,
                                                       angle_a=10, angle_b=30, bedding_angle=5)
    m = model.load(d)
    assert m.ground.regions[0].material.aniso == (3.0, 19.6, 10.0, 30.0, 5.0)
    assert analysis.run(m)["results"]["spencer"]["factor_of_safety"] == pytest.approx(iso, rel=1e-9)
    # stronger across the bedding: higher F
    d["materials"]["soil"]["anisotropic_linear"]["cohesion_2"] = 30
    assert analysis.run(model.load(d))["results"]["spencer"]["factor_of_safety"] > iso
    # bedding from a polyline
    d["materials"]["soil"]["anisotropic_linear"].pop("bedding_angle")
    d["materials"]["soil"]["anisotropic_linear"]["bedding_surface"] = [[20, 30], [70, 32]]
    assert isinstance(model.load(d).ground.regions[0].material.aniso[4], tuple)


def test_figures_and_tables_of_a_noncircular_result(tmp_path):
    pytest.importorskip("matplotlib")
    from brink import plot, tables
    d = _model(dict(type="block_search", surfaces=60, optimize=False,
                    objects=[dict(type="window", points=[[30, 21], [45, 21], [45, 26], [30, 26]])]),
               weak_layers=[dict(material="soil", polyline=[[20, 22.5], [70, 22.5]])])
    m = model.load(d)
    r = analysis.run(m)
    assert plot.model_figure(m, tmp_path / "m.png")
    assert plot.result_figure(m, r, tmp_path / "r.png")
    md = tables.markdown(m, r)
    assert "Weak layer" in md and "Spencer" in md


def test_noncircular_example_validates():
    from importlib import resources
    p = resources.files("brink").joinpath("examples/acads_1a_noncircular.yaml")
    m = model.load(str(p))
    assert m.data["analysis"]["surface"]["type"] == "path_search"
