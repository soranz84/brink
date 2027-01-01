"""The HTML report (brink.report): self-contained, complete, safe to share and
checkable from its own content."""
import copy
import json
import re
from pathlib import Path

import pytest
import yaml

pytest.importorskip("matplotlib")

import brink.api as b  # noqa: E402
from brink import report  # noqa: E402
from brink.cli import main  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[1] / "brink" / "examples" / "acads_1a.yaml"


def _model(**surface):
    d = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    d["analysis"]["surface"] = surface or {"type": "circle", "center": [29.104, 55.527], "radius": 30.527}
    d["analysis"]["methods"] = ["bishop", "spencer"]
    return d


def _block(page, name):
    return json.loads(re.search(rf'<script type="application/json" id="{name}">(.*?)</script>', page, re.S)[1])


def test_report_has_everything_and_loads_nothing(tmp_path):
    d = _model()
    r = b.run(d)
    r["results"]["bishop"]["warnings"] = ["a warning of one method"]
    page = Path(b.report(d, r, tmp_path / "r.html")).read_text(encoding="utf-8")
    assert "{{" not in page and "Bishop simplified: a warning of one method" in page
    assert r["input"]["sha256"] in page and r["disclaimer"] in page
    assert "default-src 'none'" in page                       # the browser loads nothing else
    assert not re.search(r'(?:src|href)="(?!data:)', page)
    data = _block(page, "data")
    low = min(x["factor_of_safety"] for x in r["results"].values())
    assert data["surfaces"][0]["F"] == low and len(data["surfaces"][0]["slices"]) >= 50
    # the slices cover the sliding mass
    s = data["surfaces"][0]
    assert sum(x["b"] for x in s["slices"]) == pytest.approx(s["xr"] - s["xl"], abs=0.01)


def test_model_and_result_in_the_report_reproduce(tmp_path, monkeypatch, capsys):
    """Saved from the report, both pass brink verify, for a file as input too;
    the folder of the model is not in the report."""
    folder = tmp_path / "private folder"
    folder.mkdir()
    (folder / "m.yaml").write_text(yaml.safe_dump(_model()), encoding="utf-8")
    assert main(["run", str(folder / "m.yaml"), "--report", str(tmp_path / "r.html"),
                 "-o", str(tmp_path / "x.json")]) == 0
    assert json.loads(capsys.readouterr().out)["report"] == str(tmp_path / "r.html")
    page = (tmp_path / "r.html").read_text(encoding="utf-8")
    assert "private folder" not in page
    files = _block(page, "files")
    (tmp_path / files["modelName"]).write_bytes(files["model"].encode())
    rep = b.verify(json.loads(files["result"]), str(tmp_path / files["modelName"]))
    assert rep["status"] == "reproduced"


def test_text_from_the_model_cannot_become_code(tmp_path):
    d = _model()
    bad = '</script><script>alert(1)</script><img src=x onerror="alert(2)">'
    d["title"] = bad
    d["materials"] = {bad: d["materials"].pop("soil")}
    d["regions"][0]["material"] = bad
    page = Path(b.report(d, b.run(d), tmp_path / "r.html")).read_text(encoding="utf-8")
    assert "<script>alert" not in page and "<img src=x" not in page
    assert _block(page, "data")["regions"][0]["m"] == bad


def test_no_number_without_convergence(tmp_path):
    d = _model(type="circle", center=[15, 60], radius=80)
    page = Path(b.report(d, b.run(d), tmp_path / "r.html")).read_text(encoding="utf-8")
    assert "No factor of safety" in page
    assert all(s["F"] is None and "slices" not in s for s in _block(page, "data")["surfaces"])


def test_refusals(tmp_path):
    d = _model()
    r = b.run(d)
    other = copy.deepcopy(d)
    other["title"] = "another model"
    with pytest.raises(ValueError, match="does not belong"):
        b.report(other, r, tmp_path / "r.html")
    with pytest.raises(ValueError, match="ending in .html"):
        b.report(d, r, tmp_path / "r.txt")
    (tmp_path / "mine.html").write_text("<p>not brink's</p>", encoding="utf-8")
    with pytest.raises(ValueError, match="not a brink report"):
        b.report(d, r, tmp_path / "mine.html")
    b.report(d, r, tmp_path / "r.html")
    assert b.report(d, r, tmp_path / "r.html")                # its own file is replaced
    assert (tmp_path / "r.html").read_text(encoding="utf-8").startswith(report.MARK)
