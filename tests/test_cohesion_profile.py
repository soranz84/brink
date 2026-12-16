"""Cohesion varying with depth in brink's own input format (format 0.6,
'cohesion_profile', 16 Dec 2026).

The engine's profile is verified through the Slide batch (#023, #031, #073,
#083, #084); verification/cohesion_profile_native.py converts those models to
this format (equal to the batch on every critical circle).  Here:
validation, and checks with an independent answer.
"""
import copy
import math

import numpy as np
import pytest

from brink import analysis, model

GROUND = [[0, 10], [10, 10], [30, 20], [40, 20]]
CIRCLE = {"type": "circle", "center": [18.0, 30.0], "radius": 22.0}


def _base(profile=None, **extra) -> dict:
    clay = {"unit_weight": 18.0, "cohesion": 10.0, "friction_angle": 0.0}
    if profile is not None:
        clay["cohesion_profile"] = profile
    d = {"brink": "0.6", "units": "SI",
         "geometry": {"ground_surface": GROUND, "base_y": 0},
         "materials": {"clay": clay},
         "regions": [{"material": "clay", "polygon": [[0, 0], [40, 0], [40, 20], [30, 20], [10, 10], [0, 10]]}],
         "analysis": {"methods": ["ordinary", "bishop", "spencer", "gle", "janbu_corrected"],
                      "slices": 200, "surface": dict(CIRCLE)}}
    d.update(extra)
    return d


def _F(d):
    out = analysis.run(model.load(d))
    return {m: r["factor_of_safety"] for m, r in out["results"].items()}, out


def _issues(d):
    with pytest.raises(model.ModelError) as e:
        model.load(d)
    return " | ".join(i.message for i in e.value.issues)


def test_validation():
    d = _base({"rate": -2.0})                     # 10 - 2 * 20 m (layer height) < 0
    assert "c falls to -30 kPa at 20 m depth" in _issues(d)
    d = _base({"rate": -2.0, "datum": 12.0})      # 10 - 2 * 12 < 0
    assert "c falls to -14 kPa at 12 m depth" in _issues(d)
    _F(_base({"rate": -0.4}))                     # 10 - 0.4 * 20 = 2 >= 0: accepted
    d = _base({"rate": 2.0})
    d["brink"] = "0.5"
    assert "'cohesion_profile' needs input format 0.6" in _issues(d)
    d = _base({"rate": 2.0})
    d["materials"]["clay"]["anisotropic_linear"] = {"cohesion_2": 5, "friction_angle_2": 0,
                                                    "angle_a": 10, "angle_b": 30, "bedding_angle": 0}
    assert "not combined with 'anisotropic_linear'" in _issues(d)
    d = _base({"rate": 2.0}, reliability={"method": "bishop", "variables": [
        {"parameter": "cohesion", "material": "clay", "cov": 0.2}]})
    assert "random cohesion of a material with a cohesion_profile" in _issues(d)


def _hand_F(c0, rate, gamma=18.0, n=200_000):
    """phi = 0: moment equilibrium about the centre is exact, so
    F = R * integral(c ds) / driving moment.  Both integrals by the midpoint
    rule on n strips, independently of brink's slices; c at the arc from
    the depth below the ground (the top of the only layer)."""
    xc, yc, R = CIRCLE["center"][0], CIRCLE["center"][1], CIRCLE["radius"]
    G = np.asarray(GROUND, float)

    def arc(x):
        return yc - np.sqrt(np.maximum(R * R - (x - xc) ** 2, 0.0))
    xs = np.linspace(xc - R + 1e-9, min(xc + R, G[-1, 0]) - 1e-9, 400_001)
    inside = np.interp(xs, G[:, 0], G[:, 1]) > arc(xs)
    xa, xb = xs[inside][0], xs[inside][-1]
    # refine the ends: ground = arc
    for i, (lo, hi) in enumerate(((xa - 1e-4, xa), (xb, xb + 1e-4))):
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            f = np.interp(mid, G[:, 0], G[:, 1]) - arc(mid)
            if (f > 0) == (i == 0):
                hi = mid
            else:
                lo = mid
        if i == 0:
            xa = 0.5 * (lo + hi)
        else:
            xb = 0.5 * (lo + hi)
    dx = (xb - xa) / n
    xm = xa + dx * (np.arange(n) + 0.5)
    ya, yt = arc(xm), np.interp(xm, G[:, 0], G[:, 1])
    drive = abs(float(np.sum(gamma * (yt - ya) * (xm - xc) * dx)))
    ds = dx * R / np.sqrt(R * R - (xm - xc) ** 2)          # arc length of each strip
    c = c0 + rate * (yt - ya)
    return R * float(np.sum(c * ds)) / drive


@pytest.mark.parametrize("rate", [0.0, 2.5, 6.0])
def test_phi0_moment_equilibrium_by_hand(rate):
    """Bishop and the Ordinary method with phi = 0 equal the hand integral
    to the slice discretisation (200 slices with chord bases: 2e-5 to 4e-5
    on 16 Dec 2026)."""
    got, _ = _F(_base({"rate": rate} if rate else None))
    want = _hand_F(10.0, rate)
    assert got["bishop"] == pytest.approx(want, rel=1e-4)
    assert got["ordinary"] == pytest.approx(got["bishop"], rel=1e-12)


def test_datum_at_a_flat_layer_top_equals_the_layer_top_profile():
    """A layer whose top is flat at y = 10 (the ground slopes above it in
    another material): depth below the layer top and depth below the datum
    10 are the same, so every method gives the same F."""
    def layered(profile):
        d = _base()
        d["materials"] = {
            "fill": {"unit_weight": 19.0, "cohesion": 5.0, "friction_angle": 30.0},
            "clay": {"unit_weight": 18.0, "cohesion": 10.0, "friction_angle": 0.0,
                     "cohesion_profile": profile}}
        d["regions"] = [
            {"material": "fill", "polygon": [[10, 10], [40, 10], [40, 20], [30, 20]]},
            {"material": "clay", "polygon": [[0, 0], [40, 0], [40, 10], [10, 10], [0, 10]]}]
        return d
    a, _ = _F(layered({"rate": 3.0}))
    b, _ = _F(layered({"rate": 3.0, "datum": 10.0}))
    for m in a:
        assert a[m] == pytest.approx(b[m], rel=1e-12), m
    c, _ = _F(layered({"rate": 3.0, "datum": 8.0}))    # 2 m lower: weaker everywhere
    assert c["bishop"] < a["bishop"]


def test_rate_raises_the_factor_of_safety():
    f0, _ = _F(_base())
    f1, out = _F(_base({"rate": 2.0}))
    for m in f0:
        assert f1[m] > f0[m], m
    assert out["status"] == "ok"


def test_grid_search_with_profile():
    """The search's critical circle re-solved gives the recorded value (the
    grid's own evaluator and solve_circle agree on the profile)."""
    d = _base({"rate": 2.0})
    d["analysis"]["methods"] = ["bishop", "spencer"]
    d["analysis"]["slices"] = 40
    d["analysis"]["surface"] = {"type": "grid_search", "x": [12, 28], "y": [24, 40],
                                "intervals": [4, 4], "radii": 4}
    out = analysis.run(model.load(d))
    assert out["results"]["bishop"]["converged"]
    assert not any("re-solved" in w for w in out["warnings"])
    cs = out["results"]["bishop"]["critical_surface"]
    one = copy.deepcopy(d)
    one["analysis"]["surface"] = {"type": "circle", "center": cs["center"], "radius": cs["radius"]}
    f, _ = _F(one)
    assert f["bishop"] == pytest.approx(out["results"]["bishop"]["factor_of_safety"], rel=1e-12)
    assert math.isfinite(f["spencer"])
