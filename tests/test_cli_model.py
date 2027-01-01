"""brink's YAML input (format 0.1) and command line: validation messages an
agent can act on, results that always carry a status, and agreement with the
engine called directly."""
import copy
import json
from pathlib import Path

import pytest
import yaml

from brink import Circle
from brink.cli import main
from brink.lem import bishop, build_slices
from brink.model import ModelError, load

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "brink" / "examples" / "acads_1a.yaml"
#: ACADS 1(a) critical circle published with Slide2 Verification Problem #1
CRIT = {"type": "circle", "center": [29.104, 55.527], "radius": 30.527}


def _base(surface=None):
    d = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    if surface is not None:
        d["analysis"]["surface"] = surface
    return d


def _issues(d):
    with pytest.raises(ModelError) as e:
        load(d)
    return e.value.issues


def test_example_is_valid_and_defaults_are_filled():
    m = load(EXAMPLE)
    assert len(m.sha256) == 64
    s = m.data["analysis"]["surface"]
    assert s["min_area"] == 0.5 and s["spencer_gle_screen"] == 0.25
    assert m.ground.slide_sign == -1.0


def test_schema_errors_name_the_place_and_a_fix():
    d = _base()
    del d["units"]
    d["analysis"]["methods"] = ["bishop", "taylor"]      # not a method (was "sarma" before format 0.6)
    iss = {i.path: i for i in _issues(d)}
    assert "" in iss and "units" in iss[""].message and iss[""].hint
    assert "analysis/methods/1" in iss and "one of" in iss["analysis/methods/1"].hint


def test_errors_of_the_surface_type_meant_are_reported():
    d = _base({"type": "grid_search", "x": [22.8, 43.7], "y": "high"})
    iss = _issues(d)
    assert [i.path for i in iss] == ["analysis/surface/y"]
    d = _base({"type": "ellipse"})
    assert _issues(d)[0].path == "analysis/surface/type"


def test_semantic_checks():
    d = _base()
    d["geometry"]["ground_surface"][2] = [29, 35]
    iss = _issues(d)
    assert iss[0].path == "geometry/ground_surface/2" and "vertical face" in iss[0].hint
    d = _base()
    d["regions"][0]["material"] = "clay"
    assert _issues(d)[0].path == "regions/0/material"
    d = _base()
    d["regions"][0]["polygon"] = [[20, 25], [30, 25], [50, 35], [50, 20], [20, 20]]
    iss = _issues(d)
    assert iss[0].path == "regions" and "no region" in iss[0].message
    d = _base()
    d["water"] = {"ru": 0.2, "water_table": [[20, 22], [70, 22]]}
    assert _issues(d)[0].path == "water"


def test_single_circle_equals_the_engine_called_directly():
    from brink.analysis import run
    d = _base(CRIT)
    d["analysis"]["methods"] = ["bishop", "spencer", "gle", "janbu_corrected", "ordinary"]
    m = load(d)
    r = run(m)
    assert r["status"] == "ok"
    sl = build_slices(m.ground, Circle(29.104, 55.527, 30.527), n_slices=50)
    assert r["results"]["bishop"]["factor_of_safety"] == pytest.approx(bishop(sl), rel=1e-12)
    for k, pub in {"bishop": 0.987, "spencer": 0.986, "gle": 0.986}.items():
        assert r["results"][k]["converged"]
        assert r["results"][k]["factor_of_safety"] == pytest.approx(pub, abs=5e-3)
    assert r["input"]["sha256"] == m.sha256 and r["brink_version"]
    assert r["results"]["bishop"]["critical_surface"]["x_left"] == pytest.approx(30.027, abs=2e-3)


def test_a_circle_missing_the_ground_reports_no_factor_of_safety(tmp_path, capsys):
    d = _base({"type": "circle", "center": [45, 80], "radius": 5})
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    assert main(["run", str(p)]) == 2
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "failed"
    b = r["results"]["bishop"]
    assert b["factor_of_safety"] is None and b["status"] == "surface_misses_ground" and b["message"]


def test_cli_exit_codes(tmp_path, capsys):
    p = tmp_path / "bad.yaml"
    p.write_text("brink: '0.1'\nunits: [SI\n", encoding="utf-8")
    assert main(["validate", str(p)]) == 1
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "invalid_input" and "line" in out["issues"][0]["message"]
    assert main(["validate", str(EXAMPLE)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "valid"
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"].startswith("brink model")


def test_the_skills_example_model_is_valid():
    """The skill teaches the format by example; it must validate."""
    text = (ROOT / "skills" / "brink" / "references" / "format.md").read_text(encoding="utf-8")
    block = text.split("```yaml\n", 1)[1].split("```", 1)[0]
    m = load(yaml.safe_load(block))
    assert m.data["analysis"]["surface"]["type"] == "grid_search"
    assert set(m.data["materials"]) == {"clay", "sand"}


@pytest.mark.slow
def test_example_grid_search_matches_the_published_values():
    """examples/acads_1a.yaml through the input format and the runner against
    Slide2 Verification Problem #1, Table 1.2; acceptance |d| <= max(0.005,
    0.5 %) as in the verification campaign.  brink (3 Dec 2026): Bishop
    0.98642, Spencer 0.98556, GLE 0.98554, Janbu corrected 0.99026."""
    from brink.analysis import run
    r = run(load(EXAMPLE))
    assert r["status"] == "ok" and r["warnings"] == []
    for k, pub in {"bishop": 0.987, "spencer": 0.986, "gle": 0.986, "janbu_corrected": 0.990}.items():
        f = r["results"][k]["factor_of_safety"]
        assert abs(f - pub) <= max(0.005, 0.005 * pub), (k, f)
    assert r["search"]["surfaces_attempted"] == 4851


def test_api_takes_a_dict_or_yaml_text_and_never_raises_on_bad_input():
    import brink.api as b
    assert b.validate(_base())["status"] == "valid"
    assert b.validate(EXAMPLE.read_text(encoding="utf-8"))["status"] == "valid"
    r = b.run({"brink": "0.1"})
    assert r["status"] == "invalid_input" and r["issues"]
    assert b.validate("a: [1\n")["status"] == "invalid_input"


def test_stdin_and_figures(tmp_path, capsys, monkeypatch):
    import io
    pytest.importorskip("matplotlib")
    d = _base(CRIT)
    d["analysis"]["methods"] = ["bishop", "spencer"]
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(d)))
    fig = tmp_path / "r.png"
    assert main(["run", "-", "--figure", str(fig)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["status"] == "ok" and r["figure"] == str(fig) and fig.stat().st_size > 10000
    mfig = tmp_path / "m.png"
    assert main(["plot", str(EXAMPLE), "-o", str(mfig)]) == 0
    assert mfig.stat().st_size > 10000


def test_tables_of_a_result(tmp_path, capsys):
    """Markdown tables: every method row, a factor of safety only when
    converged, and the CLI writes them with --tables."""
    from brink.analysis import run
    from brink.tables import markdown
    d = _base(CRIT)
    d["analysis"]["methods"] = ["bishop", "spencer"]
    m = load(d)
    r = run(m)
    md = markdown(m, r)
    assert "| Bishop simplified | 0.98" in md and "| Spencer | 0.98" in md and "### Materials" in md
    miss = _base({"type": "circle", "center": [45, 80], "radius": 5})
    mm = load(miss)
    assert "none (surface_misses_ground)" in markdown(mm, run(mm))
    p = tmp_path / "m.yaml"
    p.write_text(yaml.safe_dump(d), encoding="utf-8")
    out = tmp_path / "t.md"
    assert main(["run", str(p), "--tables", str(out)]) == 0
    assert "### Results" in out.read_text(encoding="utf-8")
