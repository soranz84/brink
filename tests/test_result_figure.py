"""The result figure (brink.plot): its headline, the part of the model it shows
and the warnings written on it."""
import copy

import numpy as np
import pytest
import yaml

pytest.importorskip("matplotlib")

from pathlib import Path  # noqa: E402

from brink import analysis, model, plot  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "brink" / "examples" / "acads_1a.yaml"


def _run(center=(29.104, 55.527), radius=30.527, methods=("bishop", "ordinary")):
    d = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    d["analysis"]["surface"] = {"type": "circle", "center": list(center), "radius": radius}
    d["analysis"]["methods"] = list(methods)
    m = model.load(d)
    return m, analysis.run(m)


def test_headline_gives_the_lowest_converged_value_and_the_range():
    _, r = _run()
    lo, hi = (r["results"][k]["factor_of_safety"] for k in ("ordinary", "bishop"))
    assert plot._headline(r, "ordinary") == f"F = {lo:.3f}  (Ordinary; 2 methods, {lo:.3f} to {hi:.3f})"
    one = copy.deepcopy(r)
    one["results"]["bishop"].update(converged=False, factor_of_safety=None)
    assert plot._headline(one, "ordinary") == f"F = {lo:.3f}  (Ordinary)"


def test_no_converged_method_gives_no_number(tmp_path):
    m, r = _run(center=(15, 60), radius=80)
    assert not any(x["converged"] for x in r["results"].values())
    text = plot._headline(r, None)
    assert "No factor of safety" in text and not any(c.isdigit() for c in text)
    assert plot.result_figure(m, r, tmp_path / "r.png")


def test_the_view_contains_the_critical_surface_and_stays_in_the_model():
    m, r = _run()
    P = plot._surface_points(r["results"]["bishop"]["critical_surface"])
    x0, x1, y0, y1 = plot._zoom(m, [P])
    assert x0 < P[:, 0].min() and x1 > P[:, 0].max() and y0 < P[:, 1].min() and y1 > 35
    S = np.asarray(m.data["geometry"]["ground_surface"], float)
    assert x1 - x0 < 1.1 * np.ptp(S[:, 0])


def test_warnings_are_counted_and_none_is_dropped_silently():
    w = plot._warning_lines({"warnings": [f"warning {i} " + "long text " * 60 for i in range(6)]})
    assert w[0].startswith("6 warnings") and w[-1].endswith("and 2 more")
    assert sum("…" in x for x in w) == 4                       # shortened ones say so
    assert plot._warning_lines({"warnings": []}) == []


def test_warnings_of_a_method_are_in_the_figure_and_the_tables():
    from brink import tables
    r = {"warnings": ["bishop: centre on the edge", "spencer: centre on the edge", "random search"],
         "results": {"bishop": {"warnings": []}, "spencer": {"warnings": ["interslice shear"]},
                     "gle": {"warnings": ["interslice shear", "gle: thrust"]}}}
    assert tables.all_warnings(r) == [
        "Bishop simplified, Spencer: centre on the edge", "random search",
        "Spencer, GLE (half-sine): interslice shear", "GLE (half-sine): thrust"]
    assert plot._warning_lines(r)[0].startswith("4 warnings")
    m, res = _run()
    res["results"]["bishop"]["warnings"] = ["a warning of one method"]
    assert "- Bishop simplified: a warning of one method" in tables.markdown(m, res)
