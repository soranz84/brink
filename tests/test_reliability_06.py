"""Format 0.6 reliability features: phi as a variable, standard deviations,
uniform and truncated distributions, correlations, Latin hypercube sampling
and sampling with a search of the critical surface for each sample."""
import math

import numpy as np
import pytest
from scipy.stats import truncnorm

import brink.api as api
from brink.model import ModelError, load
from brink.reliability import (Variable, correlation_factor, latin_hypercube, sampling_summary,
                               variables_of, wilson)


def _model(rel, fmt="0.6", c=10.0, phi=10.0, surface=None, methods=("ordinary",)):
    return {"brink": fmt, "units": "SI",
            "geometry": {"ground_surface": [[-10, 10], [10, 10], [20, 0], [40, 0]], "base_y": -5},
            "materials": {"s": {"unit_weight": 20, "cohesion": c, "friction_angle": phi}},
            "regions": [{"material": "s", "polygon": [[-10, 10], [10, 10], [20, 0], [40, 0],
                                                      [40, -5], [-10, -5]]}],
            "analysis": {"methods": list(methods),
                         "surface": surface or {"type": "circle", "center": [12, 18], "radius": 15}},
            **({"reliability": rel} if rel is not None else {})}


def _issues(d):
    with pytest.raises(ModelError) as e:
        load(d)
    return {i.path: i.message for i in e.value.issues}


# ---------------------------------------------------------------- transforms

def test_closed_forms_unchanged():
    """A variable given with cov keeps the transforms of format 0.2 exactly."""
    v = Variable("unit_weight", 20.0, 0.03, "normal")
    assert v.to_x(1.3) == 20.0 * (1.0 + 0.03 * 1.3)
    w = Variable("cohesion", 10.0, 0.3, "lognormal")
    zeta = math.sqrt(math.log(1 + 0.09))
    assert w.to_x(-0.7) == math.exp(math.log(10.0) - 0.5 * zeta ** 2 + zeta * -0.7)


def test_standard_deviation_equals_cov():
    a = Variable("cohesion", 10.0, 0.3, "lognormal")
    b = Variable("cohesion", 10.0, None, "lognormal", standard_deviation=3.0)
    for u in (-2.0, 0.0, 1.5):
        assert b.to_x(u) == pytest.approx(a.to_x(u), rel=1e-12)


def test_uniform():
    v = Variable("cohesion", 5.0, None, "uniform", "s", 1.0, 95.0)
    assert v.to_x(0.0) == pytest.approx(48.0)
    assert v.to_x(-40.0) == pytest.approx(1.0) and v.to_x(40.0) == pytest.approx(95.0)
    xs = np.array([v.to_x(u) for u in latin_hypercube(1000, 1, 3)[:, 0]])
    # one sample in each of the 1000 equal strata of [1, 95]
    assert np.array_equal(np.sort(np.floor((xs - 1.0) / 94.0 * 1000)), np.arange(1000))


def test_truncated_normal_against_scipy():
    v = Variable("friction_angle", 30.0, None, "normal", "s", 16.0, 40.0, standard_deviation=7.0)
    a, b = (16.0 - 30.0) / 7.0, (40.0 - 30.0) / 7.0
    for p in (0.01, 0.3, 0.5, 0.9, 0.999):
        u = float(np.sqrt(2) * __import__("scipy.special", fromlist=["erfinv"]).erfinv(2 * p - 1))
        assert v.to_x(u) == pytest.approx(truncnorm.ppf(p, a, b, loc=30.0, scale=7.0), rel=1e-9)


def test_truncated_lognormal_in_bounds():
    v = Variable("cohesion", 10.0, None, "lognormal", "s", 1.0, 19.0, standard_deviation=3.0)
    xs = [v.to_x(u) for u in np.linspace(-8, 8, 101)]
    assert min(xs) >= 1.0 and max(xs) <= 19.0
    assert np.all(np.diff(xs) >= 0)


def test_latin_hypercube_strata():
    U = latin_hypercube(200, 3, seed=7)
    from scipy.stats import norm
    for j in range(3):
        k = np.sort(np.floor(norm.cdf(U[:, j]) * 200).astype(int))
        assert np.array_equal(k, np.arange(200))
    assert np.array_equal(U, latin_hypercube(200, 3, seed=7))


def test_correlation_of_underlying_normals():
    d = load(_model({"method": "ordinary", "variables": [
        {"parameter": "cohesion", "material": "s", "standard_deviation": 3},
        {"parameter": "friction_angle", "material": "s", "standard_deviation": 2}],
        "correlations": [{"variables": ["s.cohesion", "s.friction_angle"], "coefficient": -0.5}],
        "form": False, "sampling": {"samples": 10}})).data
    L = correlation_factor(d, variables_of(d))
    Z = latin_hypercube(20000, 2, seed=1) @ L.T
    assert np.corrcoef(Z.T)[0, 1] == pytest.approx(-0.5, abs=0.02)


def test_wilson_and_summary():
    lo, hi = wilson(9, 100)
    assert lo < 0.09 < hi and lo == pytest.approx(0.0481, abs=5e-4) and hi == pytest.approx(0.1622, abs=5e-4)
    s = sampling_summary([0.9, 1.1, None, 1.3], "random", 0)
    assert s["evaluated"] == 3 and s["failures"] == 1 and s["probability_of_failure"] == pytest.approx(1 / 3)
    assert s["mean_factor_of_safety"] == pytest.approx(1.1)


# ---------------------------------------------------------------- validation

def test_new_features_need_format_06():
    rel = {"method": "ordinary", "variables": [
        {"parameter": "friction_angle", "material": "s", "cov": 0.1}]}
    iss = _issues(_model(rel, fmt="0.5"))
    assert "reliability" in iss and "0.6" in iss["reliability"]


@pytest.mark.parametrize("var,msg", [
    ({"parameter": "cohesion", "material": "s", "distribution": "uniform", "minimum": 1}, "minimum and maximum"),
    ({"parameter": "cohesion", "material": "s", "distribution": "uniform", "minimum": 1, "maximum": 20,
      "cov": 0.2}, "minimum and maximum only"),
    ({"parameter": "cohesion", "material": "s", "cov": 0.2, "standard_deviation": 2}, "exactly one"),
    ({"parameter": "cohesion", "material": "s"}, "exactly one"),
    ({"parameter": "cohesion", "material": "s", "cov": 0.2, "minimum": 12}, "outside"),
    ({"parameter": "cohesion", "material": "s", "cov": 0.2, "minimum": 5, "maximum": 5}, "not below"),
    ({"parameter": "cohesion", "material": "s", "distribution": "normal", "standard_deviation": 0.01,
      "minimum": 9.0, "maximum": 10.0}, None),
])
def test_variable_validation(var, msg):
    d = _model({"method": "ordinary", "variables": [var]})
    if msg is None:
        load(d)
        return
    iss = _issues(d)
    assert any(msg in m for m in iss.values()), iss


def test_phi_twice_and_correlation_checks():
    v = [{"parameter": "friction_angle", "material": "s", "cov": 0.1},
         {"parameter": "tan_friction_angle", "material": "s", "cov": 0.1}]
    assert any("twice" in m for m in _issues(_model({"method": "ordinary", "variables": v})).values())
    v = [{"parameter": "cohesion", "material": "s", "cov": 0.2},
         {"parameter": "friction_angle", "material": "s", "cov": 0.1},
         {"parameter": "unit_weight", "material": "s", "cov": 0.05}]
    bad_name = [{"variables": ["s.cohesion", "s.phi"], "coefficient": 0.3}]
    assert any("not a random variable" in m for m in
               _issues(_model({"method": "ordinary", "variables": v, "correlations": bad_name})).values())
    inconsistent = [{"variables": ["s.cohesion", "s.friction_angle"], "coefficient": 0.9},
                    {"variables": ["s.friction_angle", "s.unit_weight"], "coefficient": 0.9},
                    {"variables": ["s.cohesion", "s.unit_weight"], "coefficient": -0.9}]
    assert any("positive definite" in m for m in
               _issues(_model({"method": "ordinary", "variables": v,
                               "correlations": inconsistent})).values())
    assert "reliability/form" in _issues(_model({"method": "ordinary", "variables": v[:1], "form": False}))


# ---------------------------------------------------------------- sampling

def test_sampling_fixed_surface_exact_probability():
    """Ordinary method on a fixed circle: F is linear in c, so with c uniform
    on [a, b] P_f = (c* - a)/(b - a) exactly (c*: F(c*) = 1); a Latin
    hypercube puts one sample in each of N equal strata, so the count of
    failures is within 1 of N P_f."""
    f = {c: api.run(_model(None, c=c))["results"]["ordinary"]["factor_of_safety"] for c in (2.0, 20.0)}
    k = (f[20.0] - f[2.0]) / 18.0
    c_star = 2.0 + (1.0 - f[2.0]) / k
    a, b, n = 1.0, 20.0, 400
    assert a < c_star < b
    rel = {"method": "ordinary", "form": False, "seed": 11,
           "variables": [{"parameter": "cohesion", "material": "s", "distribution": "uniform",
                          "minimum": a, "maximum": b}],
           "sampling": {"samples": n}}
    r = api.run(_model(rel))
    s = r["reliability"]["sampling"]
    assert r["status"] == "ok" and s["evaluated"] == n
    assert abs(s["failures"] - n * (c_star - a) / (b - a)) <= 1.0
    assert s["surface"].startswith("critical surface at the nominal values")
    # every sampled F lies on the straight line F(c)
    assert s["mean_factor_of_safety"] == pytest.approx(f[2.0] + k * ((a + b) / 2 - 2.0), rel=1e-3)


def test_sampling_with_search_reproducible_and_reported():
    grid = {"type": "grid_search", "x": [8, 22], "y": [12, 26], "intervals": [3, 3], "radii": 3}
    rel = {"method": "bishop", "seed": 5, "form": False,
           "variables": [{"parameter": "cohesion", "material": "s", "standard_deviation": 3,
                          "minimum": 2, "maximum": 18},
                         {"parameter": "friction_angle", "material": "s", "distribution": "normal",
                          "standard_deviation": 3}],
           "correlations": [{"variables": ["s.cohesion", "s.friction_angle"], "coefficient": -0.3}],
           "sampling": {"samples": 6}}
    d = _model(rel, phi=20.0, surface=grid, methods=("bishop",))
    r1, r2 = api.run(d), api.run(d)
    s = r1["reliability"]["sampling"]
    assert r1["status"] in ("ok", "partial") and s["samples"] == 6
    assert s["surface"].startswith("critical surface searched again")
    assert s["factors_of_safety"] == r2["reliability"]["sampling"]["factors_of_safety"]
    assert r1["reliability"]["correlations"]["coefficients"][0]["coefficient"] == -0.3
    sv = s["sampled_variables"]["s.cohesion"]
    assert 2.0 <= sv["min"] and sv["max"] <= 18.0
    # the sampled F differ from sample to sample (the search was rerun)
    assert len(set(round(f, 9) for f in s["factors_of_safety"] if f is not None)) > 1


def test_form_and_sampling_together_and_old_format_unchanged():
    rel = {"method": "ordinary", "variables": [{"parameter": "cohesion", "material": "s", "cov": 0.3}]}
    old = api.run(_model(dict(rel), fmt="0.2"))
    assert "sampling" not in old["reliability"] and old["reliability"]["beta"] > 0
    both = api.run(_model({**rel, "sampling": {"samples": 50, "surface": "fixed"}}))
    assert both["reliability"]["beta"] == pytest.approx(old["reliability"]["beta"], rel=1e-12)
    assert both["reliability"]["sampling"]["evaluated"] == 50
