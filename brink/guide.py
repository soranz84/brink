"""The input format in portions an agent can read.

The full JSON Schema has about 70 000 characters.  Agent clients cut off such
an answer, so the agent guessed keys and brink rejected the drafts (recorded
sessions, 31 Dec 2026).  ``format_guide()`` gives a short page for the usual
model; ``format_guide(topic)`` one feature, cut from the schema itself so that
it cannot differ from what brink accepts.
"""
from __future__ import annotations

import copy
import json
from importlib import resources

from .model import schema

# topic: (what it is for, properties of the model, definitions)
TOPICS = {
    "circular": ("one given circle or a grid search, with all search settings",
                 (), ("circle", "grid_search")),
    "noncircular": ("a given polyline, block search, path search or particle swarm",
                    (), ("polyline_surface", "block_search", "path_search", "particle_swarm")),
    "analysis": ("methods, slices, failure direction, moment axis, Sarma's method",
                 ("analysis",), ()),
    "materials": ("anisotropic strength, cohesion varying with depth",
                  ("materials", "regions"), ()),
    "weak_layers": ("thin weak seams given as polylines", ("weak_layers",), ()),
    "water": ("water table, ru, Hu", ("water",), ()),
    "seepage": ("pore pressures from steady or transient finite-element seepage",
                (), ("seepage", "hydraulic")),
    "loads": ("distributed and point loads", ("loads",), ()),
    "seismic": ("pseudo-static kh and kv", ("seismic",), ()),
    "tension_crack": ("tension crack, dry or with water", ("tension_crack",), ()),
    "supports": ("soil nails, anchors, geotextiles, piles", ("supports",), ()),
    "rapid_drawdown": ("fall of the water level in front of the slope", ("rapid_drawdown",), ()),
    "reliability": ("reliability index, probability of failure, sampling", ("reliability",), ()),
}
# where the definitions of a topic go in the model
PLACE = {"circular": "analysis.surface", "noncircular": "analysis.surface",
         "seepage": "water.seepage; 'hydraulic' goes into every material"}
# definitions explained in a topic of their own
ELSEWHERE = {"circle": "circular", "grid_search": "circular", "polyline_surface": "noncircular",
             "block_search": "noncircular", "path_search": "noncircular",
             "particle_swarm": "noncircular", "seepage": "seepage", "hydraulic": "seepage"}


def _refs(node, own, found):
    """Replace references to other topics in place; collect the others."""
    if isinstance(node, dict):
        name = str(node.get("$ref", "")).rpartition("/")[2]
        if name in ELSEWHERE and name not in own:
            node.pop("$ref")
            node["see topic"] = f"{ELSEWHERE[name]} ({name})"
        elif name:
            found.add(name)
        for v in node.values():
            _refs(v, own, found)
    elif isinstance(node, list):
        for v in node:
            _refs(v, own, found)


def topic_schema(topic: str) -> dict:
    """The part of the JSON Schema that belongs to ``topic``."""
    _, props, defs = TOPICS[topic]
    s = schema()
    out = {"properties": {k: copy.deepcopy(s["properties"][k]) for k in props}} if props else {}
    got, todo = {}, set(defs)
    _refs(out, defs, todo)
    while todo:
        name = todo.pop()
        if name not in got:
            got[name] = copy.deepcopy(s["$defs"][name])
            _refs(got[name], defs, todo)
    if got:
        out["$defs"] = {k: got[k] for k in s["$defs"] if k in got}
    return out


def format_guide(topic: str = "basic") -> str:
    """The short guide (``basic``), one topic, or the whole schema (``full``)."""
    if topic == "full":
        return json.dumps(schema(), ensure_ascii=False)
    if topic == "basic":
        text = resources.files("brink").joinpath("schema/guide.md").read_text(encoding="utf-8")
        return text + "\n" + "".join(f"- `{k}`: {v[0]}\n" for k, v in TOPICS.items()) + \
            "- `full`: the whole schema (very long)\n"
    if topic not in TOPICS:
        raise ValueError(f"unknown topic {topic!r}; use one of: basic, {', '.join(TOPICS)}, full")
    what, props, _ = TOPICS[topic]
    where = PLACE.get(topic) or " and ".join(props)
    return (f"Topic {topic}: {what}. Place in the model: {where}. Add it to a model as in the "
            f"guide 'basic', with format version brink: \"0.6\".\n"
            + json.dumps(topic_schema(topic), ensure_ascii=False))
