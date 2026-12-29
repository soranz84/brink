"""The warning for a Spencer value far below GLE on a non-circular surface
(brink.convergence.spencer_gle_check, 29 Dec 2026)."""
import copy

import pytest

from brink import analysis
from brink.convergence import SPENCER_GLE_MIN, spencer_gle_check


def test_far_below_gle_on_the_same_surface_warns():
    # Slide's #072 case 2a: Spencer 0.8545, GLE 1.6514 on the same surface
    c = spencer_gle_check(0.8545, 1.6514, 1.4083)
    assert c["compared_with"] == "same_surface"
    assert c["ratio"] == pytest.approx(0.5174, abs=1e-4)
    assert "48% below GLE" in c["warning"] and "on the same surface" in c["warning"]


def test_close_values_do_not_warn():
    # the lowest ratio of a sound solution in the verification set (#084 cz-0)
    assert spencer_gle_check(0.7937, 0.8147)["warning"] is None
    # above GLE is not this check
    assert spencer_gle_check(1.149, 0.6715)["warning"] is None
    assert spencer_gle_check(SPENCER_GLE_MIN, 1.0)["warning"] is None


def test_gle_minimum_is_used_only_without_gle_on_the_surface():
    # #078 case 3b: GLE has no solution on Spencer's surface
    c = spencer_gle_check(0.4237, None, 0.4964)
    assert c["compared_with"] == "gle_minimum" and "GLE's own critical surface" in c["warning"]
    assert spencer_gle_check(1.0, 1.02, 5.0)["warning"] is None


def test_no_comparison_is_recorded_as_such():
    c = spencer_gle_check(1.0, float("nan"), None)
    assert c["compared_with"] is None and c["ratio"] is None and c["warning"] is None


def _fake(monkeypatch, factor):
    """solve_surface with the Spencer factor multiplied by ``factor``."""
    real, calls = analysis.solve_surface, []

    def solve(ground, surf, n, methods, *a, **k):
        calls.append(tuple(methods))
        r, d = real(ground, surf, n, methods, *a, **k)
        r = copy.deepcopy(r)
        if "spencer" in r and r["spencer"]["converged"]:
            r["spencer"]["factor_of_safety"] *= factor
        return r, d
    monkeypatch.setattr(analysis, "solve_surface", solve)
    return calls


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    """brink's own non-circular example with its search made short."""
    from pathlib import Path

    import yaml
    p = Path(analysis.__file__).parent / "examples" / "acads_1a_noncircular.yaml"
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["analysis"]["surface"]["surfaces"] = 60
    d["analysis"]["surface"]["optimize"] = False
    return d


def _run(d, tmp_path, methods, polyline=None):
    import yaml

    import brink.api as b
    d = copy.deepcopy(d)
    d["analysis"]["methods"] = list(methods)
    if polyline is not None:
        d["analysis"]["surface"] = {"type": "polyline", "points": polyline}
    f = tmp_path / "m.yaml"
    f.write_text(yaml.safe_dump(d), encoding="utf-8")
    return b.run(str(f), processes=1)


def test_search_and_polyline_carry_the_check(example, tmp_path, monkeypatch):
    r = _run(example, tmp_path, ("spencer", "gle"))
    s = r["results"]["spencer"]
    assert s["converged"] and s["gle_check"]["compared_with"] == "same_surface"
    assert s["gle_check"]["ratio"] > 0.95
    assert not any("below GLE" in w for w in s["warnings"])
    assert "gle_check" not in r["results"]["gle"]
    pts = s["critical_surface"]["points"]

    # a false Spencer value (half the true one): kept, with the warning; GLE
    # is solved for the check although only Spencer was requested
    calls = _fake(monkeypatch, 0.5)
    p = _run(example, tmp_path, ("spencer",), polyline=pts)["results"]
    assert set(p) == {"spencer"} and ("gle",) in calls
    assert p["spencer"]["converged"]
    assert p["spencer"]["factor_of_safety"] == pytest.approx(0.5 * s["factor_of_safety"], rel=1e-6)
    assert sum("below GLE" in w for w in p["spencer"]["warnings"]) == 1
