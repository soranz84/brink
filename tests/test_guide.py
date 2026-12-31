"""The input format in portions (brink.guide): short enough for an agent
client, complete, and in agreement with the schema."""
import json
import re

import pytest
import yaml

from brink import api, cli
from brink.guide import TOPICS, format_guide, topic_schema
from brink.model import schema

BASIC = format_guide()


def test_example_of_the_guide_is_valid():
    text = re.search(r"```yaml\n(.*?)```", BASIC, re.S).group(1)
    rep = api.validate(text)
    assert rep["status"] == "valid" and not rep["warnings"], rep
    # the options in comments and the other surfaces are valid too
    m = yaml.safe_load(text)
    m["analysis"]["surface"].update(refine=True, slope_limits=[5, 55], intervals=[20, 20], radii=11)
    assert api.validate(m)["status"] == "valid"
    for s in re.findall(r"surface: (\{type: .*?\})`", BASIC):
        m["analysis"]["surface"] = yaml.safe_load(s)
        m["analysis"]["methods"] = ["spencer", "gle"]
        assert api.validate(m)["status"] == "valid", s
    m["water"] = {"ru": 0.2}
    assert api.validate(m)["status"] == "valid"


def test_defaults_named_in_the_guide():
    p = schema()["$defs"]["grid_search"]["properties"]
    assert f"intervals: {p['intervals']['default']}, radii: {p['radii']['default']}" in BASIC


def test_every_answer_is_short():
    # Claude Code moves long tool answers to a file and shows the first 2 KB
    for t in ("basic", *TOPICS):
        assert len(format_guide(t).encode()) < 12_000, t


def test_topics_cover_the_schema():
    s = schema()
    defs = {d for t in TOPICS for d in topic_schema(t).get("$defs", {})}
    assert defs == set(s["$defs"])
    props = {p for _, ps, _ in TOPICS.values() for p in ps}
    assert props == set(s["properties"]) - {"brink", "title", "units", "geometry"}


@pytest.mark.parametrize("topic", TOPICS)
def test_topic_is_closed_and_listed(topic):
    out = topic_schema(topic)
    refs = set(re.findall(r'"\$ref": "#/\$defs/(\w+)"', json.dumps(out)))
    assert refs <= set(out.get("$defs", {}))
    for t in re.findall(r'"see topic": "(\w+)', json.dumps(out)):
        assert t in TOPICS and t != topic
    assert f"- `{topic}`:" in BASIC


def test_unknown_key_names_the_allowed_ones():
    rep = api.validate({"brink": "0.6", "units": "SI", "geometry": {"surface": [[0, 0], [1, 0]]},
                        "materials": {}, "regions": [], "analysis": {}})
    hints = [i["hint"] for i in rep["issues"] if i["path"] == "geometry"]
    assert any("ground_surface" in h and "base_y" in h for h in hints)


def test_command_line(capsys):
    assert cli.main(["schema", "supports"]) == 0
    assert "soil_nail" in capsys.readouterr().out
    assert cli.main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out) == schema()
    assert cli.main(["schema", "nonsense"]) == 1
    assert "basic" in capsys.readouterr().out
