"""brink.reliability: FORM (HLRF) and Monte Carlo against closed forms, and
the reliability section of the input format."""
import math

import numpy as np
import pytest
from scipy.stats import norm

from brink.model import ModelError, load
from brink.reliability import Variable, form, monte_carlo


def test_form_linear_limit_state_exact():
    """g(u) = 3 - (u1 + 2 u2)/sqrt(5): beta = 3 exactly, alpha = (1, 2)/sqrt(5)."""
    g = lambda u: 3.0 - (u[0] + 2.0 * u[1]) / math.sqrt(5.0)
    f = form(g, 2)
    assert f["converged"] and f["beta"] == pytest.approx(3.0, abs=1e-6)
    assert np.abs(f["alpha"]) == pytest.approx(np.array([1, 2]) / math.sqrt(5), abs=1e-6)


def test_form_resistance_minus_load_lognormal():
    """R lognormal, S fixed: g = R - S has beta = (lambda_R - ln S) / zeta_R."""
    R = Variable("cohesion", mean=10.0, cov=0.3, distribution="lognormal")
    S = 6.0
    f = form(lambda u: R.to_x(u[0]) - S, 1)
    zeta = math.sqrt(math.log(1 + 0.3 ** 2))
    lam = math.log(10.0) - 0.5 * zeta ** 2
    assert f["beta"] == pytest.approx((lam - math.log(S)) / zeta, abs=1e-5)


def test_normal_and_lognormal_transforms():
    v = Variable("unit_weight", 20.0, 0.03, "normal")
    assert v.to_x(0.0) == 20.0 and v.to_x(1.0) == pytest.approx(20.6)
    w = Variable("cohesion", 10.0, 0.3, "lognormal")
    zs = np.random.default_rng(1).standard_normal(200000)
    xs = np.array([w.to_x(z) for z in zs])
    assert xs.mean() == pytest.approx(10.0, rel=5e-3) and xs.std() / xs.mean() == pytest.approx(0.3, rel=2e-2)


def test_monte_carlo_against_exact_probability():
    """g = 1.5 - u1: P_f = Phi(-1.5) = 0.0668; the 95 % interval contains it."""
    mc = monte_carlo(lambda u: 1.5 - u[0], 1, samples=20000, seed=3)
    lo, hi = mc["pf_95_interval"]
    assert lo <= norm.cdf(-1.5) <= hi


def _model(rel):
    return {"brink": "0.2", "units": "SI",
            "geometry": {"ground_surface": [[-10, 10], [10, 10], [20, 0], [40, 0]], "base_y": -5},
            "materials": {"s": {"unit_weight": 20, "cohesion": 10, "friction_angle": 25}},
            "regions": [{"material": "s", "polygon": [[-10, 10], [10, 10], [20, 0], [40, 0], [40, -5], [-10, -5]]}],
            "analysis": {"methods": ["bishop"], "surface": {"type": "circle", "center": [12, 18], "radius": 15}},
            "reliability": rel}


def test_reliability_validation():
    with pytest.raises(ModelError) as e:
        load(_model({"variables": [{"parameter": "cohesion", "material": "clay", "cov": 0.3},
                                   {"parameter": "ru", "cov": 0.2}]}))
    paths = [i.path for i in e.value.issues]
    assert "reliability/method" in paths                 # spencer is not analysed
    assert "reliability/variables/0/material" in paths
    assert "reliability/variables/1" in paths            # no water.ru


def test_reliability_on_a_circle_and_its_check():
    """Bishop on one circle with c and tan(phi) random: FORM converges and the
    limit state at the design point is F = 1 on the representative circle."""
    import brink.api as b
    m = _model({"method": "bishop", "target_beta": 3.8, "variables": [
        {"parameter": "cohesion", "material": "s", "cov": 0.3},
        {"parameter": "tan_friction_angle", "material": "s", "cov": 0.15}]})
    r = b.run(m)
    rel = r["reliability"]
    assert rel["status"] == "ok" and rel["rounds"][0]["form"]["converged"]
    f = r["results"]["bishop"]["factor_of_safety"]
    assert f > 1.0 and rel["beta"] > 0 and rel["meets_target"] == (rel["beta"] >= 3.8)
    assert rel["probability_of_failure"] == pytest.approx(norm.cdf(-rel["beta"]))
    # F at the design point on the same circle is 1
    d = dict(m)
    d["materials"] = {"s": {"unit_weight": 20, "cohesion": rel["design_point"]["s.cohesion"],
                            "friction_angle": math.degrees(math.atan(rel["design_point"]["s.tan_friction_angle"]))}}
    d.pop("reliability")
    assert b.run(d)["results"]["bishop"]["factor_of_safety"] == pytest.approx(1.0, abs=2e-4)


@pytest.mark.slow
def test_surface_update_on_the_nail_design_case():
    """brink/examples/nail_design_case.yaml with nails 25, 25, 25, 23 m: FORM on
    the critical circle at the means gives beta 4.22, but at its design point a
    deeper circle has F = 0.963; FORM on that circle gives 3.97 and the check
    there is consistent (3 Dec 2026).  The lower value governs."""
    import copy
    from pathlib import Path
    import yaml
    import brink.api as b
    d = yaml.safe_load((Path(__file__).resolve().parents[1] / "brink" / "examples"
                        / "nail_design_case.yaml").read_text(encoding="utf-8"))
    for n, L in zip(d["supports"], [25, 25, 25, 23]):
        n["length"] = L
    rel = b.run(d)["reliability"]
    assert rel["surface_updates"] >= 1 and rel["search_check_consistent"]
    assert rel["rounds"][0]["beta"] == pytest.approx(4.22, abs=0.02)
    assert rel["beta"] == pytest.approx(3.97, abs=0.02) and rel["beta"] < rel["rounds"][0]["beta"]
    assert rel["meets_target"] is True


def test_importance_sampling_linear_limit_state():
    """g = 3.5 - u1: P_f = Phi(-3.5) = 2.33e-4; importance sampling at the
    design point (3.5, 0) estimates it within its own 95 % interval with a
    few thousand samples (crude Monte Carlo would need millions)."""
    from brink.reliability import importance_sampling
    r = importance_sampling(lambda u: 3.5 - u[0], [3.5, 0.0], samples=4000, seed=2)
    p = norm.cdf(-3.5)
    assert abs(r["probability_of_failure"] - p) <= 1.96 * r["cov"] * r["probability_of_failure"] + 1e-12
    assert r["beta"] == pytest.approx(3.5, abs=0.05) and r["cov"] < 0.05
