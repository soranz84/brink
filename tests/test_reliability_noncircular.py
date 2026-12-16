"""Reliability (FORM) on non-circular slip surfaces (format 0.6,
16 Dec 2026).

Exact check: on a planar slip surface in a dry, uniform soil Spencer and
Janbu corrected (f0 = 1 on a straight surface) give the block formula
F = (c L + W cos(a) tan(phi)) / (W sin(a)), linear in c and tan(phi); with
normal variables the limit state g = F - 1 is linear and FORM's beta is
exact: beta = (E[F] - 1) / sd(F).
"""
import copy
import math

import numpy as np
import pytest

from brink import analysis, model

GROUND = [[0, 0], [10, 0], [30, 10], [50, 10]]
PLANE = [[14, 2], [40, 10]]
GAMMA, C, PHI = 19.0, 5.0, 25.0


def _base(surface, methods=("spencer",), cov_c=0.3, cov_t=0.1, **rel) -> dict:
    d = {"brink": "0.6", "units": "SI",
         "geometry": {"ground_surface": GROUND, "base_y": -10},
         "materials": {"soil": {"unit_weight": GAMMA, "cohesion": C, "friction_angle": PHI}},
         "regions": [{"material": "soil", "polygon": [[0, -10], [50, -10], [50, 10], [30, 10], [10, 0], [0, 0]]}],
         "analysis": {"methods": list(methods), "slices": 30, "surface": surface},
         "reliability": {"method": methods[0], "variables": [
             {"parameter": "cohesion", "material": "soil", "cov": cov_c, "distribution": "normal"},
             {"parameter": "tan_friction_angle", "material": "soil", "cov": cov_t,
              "distribution": "normal"}], **rel}}
    return d


def _block():
    B = np.asarray(PLANE, float)
    G = np.asarray(GROUND, float)
    inner = G[(G[:, 0] > B[0, 0]) & (G[:, 0] < B[-1, 0])]
    poly = np.vstack([B[0], B[-1], inner[::-1]])
    x, y = poly[:, 0], poly[:, 1]
    W = GAMMA * 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    a = math.atan2(B[-1, 1] - B[0, 1], B[-1, 0] - B[0, 0])
    L = math.hypot(*(B[-1] - B[0]))
    return W, a, L


@pytest.mark.parametrize("method", ["spencer", "janbu_corrected"])
def test_planar_surface_beta_exact(method):
    W, a, L = _block()
    kc, kt = L / (W * math.sin(a)), 1.0 / math.tan(a)      # F = kc c + kt tan(phi)
    t = math.tan(math.radians(PHI))
    mean = kc * C + kt * t
    sd = math.hypot(kc * 0.3 * C, kt * 0.1 * t)
    beta = (mean - 1.0) / sd
    out = analysis.run(model.load(_base({"type": "polyline", "points": PLANE}, (method,))))
    assert out["results"][method]["factor_of_safety"] == pytest.approx(mean, rel=1e-6)
    rel = out["reliability"]
    assert rel["status"] == "ok"
    assert rel["beta"] == pytest.approx(beta, rel=1e-5)
    assert rel["governing_surface"]["points"][0] == pytest.approx(PLANE[0])
    assert rel["surface_updates"] == 0 and "design_point_search_check" not in rel["rounds"][0]


def test_validation_and_old_format():
    d = _base({"type": "polyline", "points": PLANE})
    d["brink"] = "0.5"
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    assert any("reliability on a non-circular surface needs input format 0.6" in i.message
               for i in e.value.issues)


def test_path_search_is_checked_at_the_design_point():
    """A path search: FORM on its critical surface, and the same search (same
    seed) run again at the design point as a check."""
    s = {"type": "path_search", "surfaces": 300, "optimize": False, "seed": 7,
         "slope_limits": [[11, 20], [32, 48]]}
    d = _base(s, cov_c=0.2, cov_t=0.08)
    out = analysis.run(model.load(d))
    rel = out["reliability"]
    assert rel["beta"] is not None and np.isfinite(rel["beta"])
    chk = rel["rounds"][0]["design_point_search_check"]
    assert "factor_of_safety" in chk and isinstance(chk["consistent"], bool)
    # FORM's beta on the governing surface equals the one of the same surface given
    gs = rel["governing_surface"]
    if rel["surface_updates"] == 0:
        one = copy.deepcopy(d)
        one["analysis"]["surface"] = {"type": "polyline", "points": gs["points"]}
        r1 = analysis.run(model.load(one))["reliability"]
        assert r1["beta"] == pytest.approx(rel["beta"], rel=1e-9)
