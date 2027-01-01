"""brink's native input: a YAML (or JSON) model validated against
``brink/schema/model.schema.json`` (format versions 0.1 to 0.6).

Validation has two stages, and both report every problem found, not only the
first, as :class:`Issue` records (where, what, how to fix) so that an agent
can correct the input without guessing:

1. the JSON Schema (types, required keys, ranges, allowed values);
2. checks the schema cannot express (x strictly increasing, material names
   that exist, regions that cover the ground, ranges in order, ...).

The engine is not changed by this module: it builds the same
:class:`~brink.geometry.Ground` the verification scripts build.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import numpy as np

FORMAT_VERSION = "0.6"

#: surface types of each kind
CIRCULAR = ("circle", "grid_search")
NONCIRCULAR = ("polyline", "block_search", "path_search", "particle_swarm")


@dataclass
class Issue:
    """One validation problem. ``path`` is a JSON-pointer-like location in
    the input (e.g. ``geometry/ground_surface/3``)."""
    path: str
    message: str
    hint: str = ""

    def as_dict(self) -> dict:
        return {"path": self.path, "message": self.message, "hint": self.hint}


class ModelError(Exception):
    """The input is invalid; ``issues`` lists every problem found."""

    def __init__(self, issues: list[Issue]):
        self.issues = issues
        super().__init__("; ".join(f"{i.path or '(top)'}: {i.message}" for i in issues))


@dataclass
class Model:
    data: dict                 # the validated input, defaults filled in
    sha256: str                # hash of the input file's bytes
    ground: object             # brink.geometry.Ground
    source: str = ""
    warnings: list[str] = field(default_factory=list)
    supports: list = field(default_factory=list)   # brink.reinforcement.Support
    loads: list = field(default_factory=list)      # brink.loads.DistributedLoad
    raw: bytes = b""           # the input as read, what sha256 is the hash of


def schema() -> dict:
    return json.loads(resources.files("brink").joinpath("schema/model.schema.json")
                      .read_text(encoding="utf-8"))


def _path(p) -> str:
    return "/".join(str(x) for x in p)


_HINTS = {
    "required": "add the missing key (see `brink schema basic`; MCP: brink_schema)",
    "additionalProperties": "remove or rename the key; allowed keys are listed in `brink schema`",
    "const": "use the value given in the message",
    "enum": "use one of the listed values",
    "type": "change the value to the type given",
    "minItems": "give more items",
    "maxItems": "give fewer items",
    "minimum": "use a larger value",
    "exclusiveMinimum": "use a larger value",
    "maximum": "use a smaller value",
    "exclusiveMaximum": "use a smaller value",
    "oneOf": "give exactly one of the alternatives (e.g. 'water_table' or 'ru', "
             "'bedding_angle' or 'bedding_surface', one surface type, the 'depth' or the "
             "'line' of a tension crack)",
}


def _hint(e) -> str:
    """What to do about a schema error; for an unknown key the allowed ones."""
    if e.validator == "additionalProperties" and e.schema.get("properties"):
        return "remove or rename the key; allowed here: " + ", ".join(e.schema["properties"])
    return _HINTS.get(e.validator, "")


def _schema_issues(data) -> list[Issue]:
    import jsonschema
    v = jsonschema.Draft202012Validator(schema())
    out = []
    for e in sorted(v.iter_errors(data), key=lambda e: list(e.absolute_path)):
        if e.validator == "oneOf" and isinstance(e.instance, dict) and "type" in e.instance:
            # the alternative the user meant is the one whose 'type' matches:
            # report its errors instead of "is not valid under any of the schemas"
            alts: dict = {}
            for c in e.context or []:
                alts.setdefault(c.relative_schema_path[0], []).append(c)
            meant = [errs for errs in alts.values()
                     if not any(c.validator == "const" and list(c.relative_path) == ["type"]
                                for c in errs)]
            if len(meant) == 1:
                for c in meant[0]:
                    out.append(Issue(_path(list(e.absolute_path) + list(c.relative_path)),
                                     c.message, _hint(c)))
                continue
            if not meant:
                top = list(e.absolute_path)[:1]
                kinds = (("distributed", "point") if top == ["loads"]
                         else ("soil_nail", "anchor", "geotextile", "pile") if top == ["supports"]
                         else CIRCULAR + NONCIRCULAR)
                out.append(Issue(_path(list(e.absolute_path) + ["type"]),
                                 f"unknown type {e.instance['type']!r}",
                                 "use one of: " + ", ".join(kinds)))
                continue
        out.append(Issue(_path(e.absolute_path), e.message, _hint(e)))
    return out


def _fill_defaults(d: dict) -> None:
    a = d["analysis"]
    a.setdefault("slices", 50)
    s = a["surface"]
    if s.get("type") == "grid_search":
        s.setdefault("intervals", [20, 20])
        s.setdefault("radii", 11)
        s.setdefault("min_area", 0.5)
        s.setdefault("spencer_gle_screen", 0.25)
        s.setdefault("refine", False)
        s.setdefault("refine_evaluations", 200)
    if s.get("type") in NONCIRCULAR[1:]:
        s.setdefault("optimize", True)
        s.setdefault("convex_only", False)
        s.setdefault("seed", 20261129)
    if s.get("type") in ("block_search", "path_search"):
        s.setdefault("surfaces", 5000)
    if s.get("type") == "block_search":
        s.setdefault("left_projection_angle", [135.0, 135.0])
        s.setdefault("right_projection_angle", [45.0, 45.0])
        s.setdefault("multiple_groups", False)
        for o in s["objects"]:
            o.setdefault("group", 1)
            if o["type"] == "polyline":
                o.setdefault("left_end", "random")
                o.setdefault("right_end", "random")
    if s.get("type") == "particle_swarm":
        s.setdefault("vertices", 8)
        s.setdefault("particles", 50)
        s.setdefault("max_iterations", 500)
        s.setdefault("initial_surfaces", 1000)
        s.setdefault("multimodal", False)
    if d.get("weak_layers"):
        a.setdefault("weak_layer_handling", "automatic")
    if "sarma" in a["methods"]:
        o = a.setdefault("sarma", {})
        o.setdefault("boundary_angles", "bisector")
        o.setdefault("optimize_angles", False)
        o.setdefault("interslice_strength", "average")
    if "water" in d:
        d["water"].setdefault("unit_weight_water", 9.81)
        if "water_table" in d["water"]:
            d["water"].setdefault("hu", 1)
    for ld in d.get("loads") or []:
        ld.setdefault("direction", 270.0)
    for s in d.get("supports") or []:
        if s["type"] in ("anchor", "geotextile"):
            s.setdefault("force_direction", "parallel")
        if s["type"] == "geotextile":
            s.setdefault("adhesion", 0.0)
            s.setdefault("coverage", 100.0)
    if "reliability" in d:
        r = d["reliability"]
        r.setdefault("method", "spencer")
        r.setdefault("monte_carlo_samples", 0)
        r.setdefault("importance_samples", 0)
        r.setdefault("seed", 0)
        for v in r["variables"]:
            v.setdefault("distribution", "lognormal")
        if "sampling" in r:
            r["sampling"].setdefault("scheme", "latin_hypercube")
            r["sampling"].setdefault("surface", "search")


def _increasing(P, path, what, issues):
    x = np.asarray(P, float)[:, 0]
    bad = np.where(np.diff(x) <= 0)[0]
    for i in bad:
        issues.append(Issue(f"{path}/{i + 1}",
                            f"{what}: x must increase strictly from point to point "
                            f"(x = {x[i]:g} then {x[i + 1]:g})",
                            "order the points from left to right; enter a vertical face "
                            "as two points whose x differ by a small amount, e.g. 1e-6 m"))


def _semantic_issues(d: dict) -> list[Issue]:
    issues: list[Issue] = []
    S = np.asarray(d["geometry"]["ground_surface"], float)
    _increasing(S, "geometry/ground_surface", "ground surface", issues)
    base = float(d["geometry"]["base_y"])
    if np.any(S[:, 1] <= base):
        issues.append(Issue("geometry/base_y",
                            f"base_y = {base:g} m is not below every ground point "
                            f"(lowest ground point y = {S[:, 1].min():g} m)",
                            "set base_y below the lowest ground point"))
    names = set(d["materials"])
    for i, r in enumerate(d["regions"]):
        if r["material"] not in names:
            issues.append(Issue(f"regions/{i}/material",
                                f"material '{r['material']}' is not defined",
                                f"use one of: {', '.join(sorted(names))}"))
        P = np.asarray(r["polygon"], float)
        area = 0.5 * abs(np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
        if area <= 1e-9:
            issues.append(Issue(f"regions/{i}/polygon", "the polygon has zero area",
                                "give the region's corner points in order around it"))
    for k, m in d["materials"].items():
        if m["cohesion"] == 0 and m["friction_angle"] == 0 and "anisotropic_linear" not in m:
            issues.append(Issue(f"materials/{k}", "the material has no shear strength "
                                "(cohesion 0 and friction_angle 0)",
                                "give a cohesion or a friction angle"))
    w = d.get("water") or {}
    if "water_table" in w:
        _increasing(np.asarray(w["water_table"], float), "water/water_table", "water table", issues)
        WT = np.asarray(w["water_table"], float)
        if WT[0, 0] > S[0, 0] + 1e-9 or WT[-1, 0] < S[-1, 0] - 1e-9:
            issues.append(Issue("water/water_table",
                                f"the water table spans x = {WT[0, 0]:g} to {WT[-1, 0]:g} m but "
                                f"the ground spans {S[0, 0]:g} to {S[-1, 0]:g} m",
                                "extend the water table over the whole model width"))
    s = d["analysis"]["surface"]
    for key in ("x", "y"):
        if key in s and s[key][0] >= s[key][1]:
            issues.append(Issue(f"analysis/surface/{key}",
                                f"range [{s[key][0]:g}, {s[key][1]:g}] is empty or reversed",
                                "give [lower, upper] with lower < upper"))
    if "slope_limits" in s:
        sl_ = s["slope_limits"]
        rngs = [("analysis/surface/slope_limits", sl_)] if not isinstance(sl_[0], list) else \
            [(f"analysis/surface/slope_limits/{i}", r) for i, r in enumerate(sl_)]
        for where, (a, b) in rngs:
            # a range of zero width is a fixed end point (path search)
            if a > b or (a == b and s["type"] == "grid_search"):
                issues.append(Issue(where, f"range [{a:g}, {b:g}] is empty or reversed",
                                    "give [lower, upper] with lower < upper"))
            elif a < S[0, 0] - 1e-9 or b > S[-1, 0] + 1e-9:
                issues.append(Issue(where,
                                    f"slope limits [{a:g}, {b:g}] extend beyond the ground surface "
                                    f"(x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                    "keep the slope limits within the ground surface"))
    issues += _format_03_issues(d, S, base, names)
    rel = d.get("reliability")
    if rel is not None:
        if d["brink"] == "0.1":
            issues.append(Issue("brink", "'reliability' needs input format 0.2", "set brink: \"0.2\""))
        meth = rel.get("method", "spencer")
        if meth not in d["analysis"]["methods"]:
            issues.append(Issue("reliability/method", f"'{meth}' is not among analysis.methods",
                                f"add '{meth}' to analysis.methods or choose one of them"))
        seen = set()
        for i, v in enumerate(rel["variables"]):
            if v["parameter"] == "ru":
                if "ru" not in (d.get("water") or {}):
                    issues.append(Issue(f"reliability/variables/{i}", "'ru' is random but the model has no water.ru",
                                        "give water: {ru: <mean>} or remove this variable"))
                key = ("ru",)
            else:
                if v.get("material") not in names:
                    issues.append(Issue(f"reliability/variables/{i}/material",
                                        f"material '{v.get('material')}' is not defined",
                                        f"use one of: {', '.join(sorted(names))}"))
                    continue
                if v["parameter"] == "cohesion" and d["materials"][v["material"]]["cohesion"] <= 0 \
                        and v.get("distribution", "lognormal") == "lognormal":
                    issues.append(Issue(f"reliability/variables/{i}", "a lognormal variable needs a positive mean "
                                        "(the material's cohesion is 0)", "remove the variable or use a normal one"))
                key = ("phi" if v["parameter"] in ("friction_angle", "tan_friction_angle")
                       else v["parameter"], v["material"])
            if key in seen:
                issues.append(Issue(f"reliability/variables/{i}", "the same parameter is random twice "
                                    "(friction_angle and tan_friction_angle are the same parameter)",
                                    "list each parameter once"))
            seen.add(key)
        issues += _reliability_06_issues(d, rel, names)
    sup = d.get("supports") or []
    if sup and d["brink"] == "0.1":
        issues.append(Issue("brink", "'supports' needs input format 0.2",
                            "set brink: \"0.2\""))
    if any(n["type"] in ("anchor", "geotextile", "pile") for n in sup) and d["brink"] != "0.6":
        issues.append(Issue("brink", "anchors, geotextiles and piles need input format 0.6",
                            f"set brink: \"{FORMAT_VERSION}\""))
    for i, n in enumerate(sup):
        if n["type"] == "pile":
            issues += _pile_issues(i, n, S, base)
            continue
        if n["type"] == "geotextile":
            (x1, y1), (x2, y2) = n["points"]
            if np.hypot(x2 - x1, y2 - y1) <= 1e-6:
                issues.append(Issue(f"supports/{i}/points", "the two ends coincide",
                                    "give the face end and the embedded end"))
            for j, (px, py) in enumerate(n["points"]):
                if not (S[0, 0] - 1e-9 <= px <= S[-1, 0] + 1e-9):
                    issues.append(Issue(f"supports/{i}/points/{j}", f"x = {px:g} m is outside the "
                                        f"ground surface (x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                        "put the geotextile in the soil body"))
                    continue
                gy = float(np.interp(px, S[:, 0], S[:, 1]))
                near = min(_point_segment_distance(px, py, *S[k], *S[k + 1])
                           for k in range(len(S) - 1))
                if (py > gy + 1e-9 and near > 0.05) or py <= base:
                    issues.append(Issue(f"supports/{i}/points/{j}",
                                        f"({px:g}, {py:g}) is not in the soil body (ground at "
                                        f"x = {px:g}: y = {gy:g}; base {base:g})",
                                        "put both ends in the soil, below the ground surface"))
            if "connection_strength" in n and n["anchorage"] not in ("face", "both"):
                issues.append(Issue(f"supports/{i}/connection_strength",
                                    "a connection strength applies to an end anchored at the face",
                                    "set anchorage to 'face' or 'both' (or remove it)"))
            continue
        what = "anchor" if n["type"] == "anchor" else "nail"
        if n["type"] == "anchor":
            if ("bond_strength" in n) != ("bond_length" in n):
                issues.append(Issue(f"supports/{i}", "bond_strength and bond_length go together",
                                    "give both (grouted anchor) or neither (end-anchored)"))
            if n.get("bond_length", 0) > n["length"] + 1e-9:
                issues.append(Issue(f"supports/{i}/bond_length",
                                    f"bond length {n['bond_length']:g} m exceeds the anchor's "
                                    f"length {n['length']:g} m", "give a bond length <= length"))
        hx, hy = n["head"]
        if not (S[0, 0] <= hx <= S[-1, 0]):
            issues.append(Issue(f"supports/{i}/head", f"{what} head x = {hx:g} m is outside the "
                                f"ground surface (x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                "put the head on the slope face"))
            continue
        # on the ground: within 0.05 m of the surface polyline (a head on a
        # vertical wall face lies between the face's two y values)
        dist = min(_point_segment_distance(hx, hy, *S[k], *S[k + 1]) for k in range(len(S) - 1))
        if dist > 0.05:
            gy = float(np.interp(hx, S[:, 0], S[:, 1]))
            issues.append(Issue(f"supports/{i}/head",
                                f"{what} head ({hx:g}, {hy:g}) is not on the ground surface "
                                f"(ground at x = {hx:g}: y = {gy:g})",
                                f"set the head's y to {gy:g}, or move it onto the slope face"))
    if not issues:
        issues += _coverage_issues(d, S, base)
    if not issues and sup:
        g = build_ground(d)
        for i, s in enumerate(build_supports(d, g)):
            if s.kind in ("geotextile", "pile"):
                continue                   # both ends checked above
            tx, ty = s.tip
            if (not (S[0, 0] - 1e-9 <= tx <= S[-1, 0] + 1e-9) or ty <= base
                    or ty >= float(np.interp(tx, S[:, 0], S[:, 1]))):
                what = "anchor" if sup[i]["type"] == "anchor" else "nail"
                issues.append(Issue(f"supports/{i}/length",
                                    f"the {what}'s tip ({tx:.3g}, {ty:.3g}) is not inside the soil "
                                    "body", f"shorten the {what} or reduce its inclination"))
    return issues


_NPTS = {"window": (4, 4), "line": (2, 2), "point": (1, 1), "polyline": (2, 10_000)}


def _seepage_issues(d: dict) -> list[Issue]:
    """Checks of 'water.seepage' and the materials' 'hydraulic' (format 0.5)."""
    issues: list[Issue] = []
    sp = (d.get("water") or {}).get("seepage")
    hyd = [k for k, m in d["materials"].items() if "hydraulic" in m]
    if sp is None:
        if hyd:
            issues.append(Issue(f"materials/{hyd[0]}/hydraulic",
                                "'hydraulic' is used only with water.seepage",
                                "remove it or give water.seepage"))
        return issues
    if d["brink"] not in ("0.5", "0.6"):
        issues.append(Issue("brink", "water.seepage needs input format 0.5 or later",
                            f"set brink: \"{FORMAT_VERSION}\""))
    for r_ in d["regions"]:
        m = d["materials"].get(r_["material"], {})
        if r_["material"] in d["materials"] and "hydraulic" not in m:
            issues.append(Issue(f"materials/{r_['material']}",
                                "the material of a region has no 'hydraulic' conductivity, "
                                "which water.seepage needs",
                                "give hydraulic: {ks: <m/s>} (and the unsaturated model if any)"))
    for k in hyd:
        h = d["materials"][k]["hydraulic"]
        need = {"van_genuchten": ("alpha", "n"), "gardner": ("a", "n"),
                "table": ("table",)}.get(h.get("model"), ())
        miss = [p for p in need if p not in h]
        if miss:
            issues.append(Issue(f"materials/{k}/hydraulic",
                                f"model '{h['model']}' needs {', '.join(miss)}",
                                f"give {', '.join(miss)}"))
        if "table" in h and h.get("model") == "table" and any(
                p > 0 or k <= 0 for p, k in h["table"]):
            issues.append(Issue(f"materials/{k}/hydraulic/table",
                                "table points need pressure head <= 0 and k > 0",
                                "give [[psi <= 0, k > 0], ...]"))
        if h.get("model") == "van_genuchten" and "n" in h and h["n"] <= 1:
            issues.append(Issue(f"materials/{k}/hydraulic/n", "van Genuchten n must exceed 1",
                                "give n > 1 (typically 1.1 to 3)"))
    bs = sp["boundaries"]
    for i, b in enumerate(bs):
        p = f"water/seepage/boundaries/{i}"
        if "x" in b and b["where"] in ("left", "right"):
            issues.append(Issue(p + "/x", "'x' selects nodes on the ground or the base",
                                "use 'y' to select part of a side"))
        if "y" in b and b["where"] in ("ground", "base"):
            issues.append(Issue(p + "/y", "'y' selects nodes on the left or right side",
                                "use 'x' to select part of the ground or the base"))
        for key in ("x", "y"):
            if key in b and b[key][0] > b[key][1]:
                issues.append(Issue(f"{p}/{key}", "range not in increasing order",
                                    "give [from, to] with from <= to"))
        if "infiltration" in b and b["where"] != "ground":
            issues.append(Issue(p, "infiltration acts on the ground surface only",
                                "set where: ground"))
    if not any("total_head" in b or b.get("seepage_face") for b in bs):
        issues.append(Issue("water/seepage/boundaries",
                            "no fixed total head and no seepage face: the heads are not "
                            "determined",
                            "give at least one boundary with total_head or seepage_face"))
    issues += _transient_issues(d, sp)
    return issues


def _transient_issues(d: dict, sp: dict) -> list[Issue]:
    """Checks of 'water.seepage.transient' and 'hydraulic.water_content'
    (format 0.6)."""
    issues: list[Issue] = []
    wc = [k for k, m in d["materials"].items() if "water_content" in (m.get("hydraulic") or {})]
    if "transient" not in sp:
        if wc:
            issues.append(Issue(f"materials/{wc[0]}/hydraulic/water_content",
                                "'water_content' is used only with water.seepage.transient",
                                "remove it or give water.seepage.transient"))
        return issues
    if d["brink"] != "0.6":
        issues.append(Issue("brink", "water.seepage.transient needs input format 0.6",
                            f"set brink: \"{FORMAT_VERSION}\""))
    for name in dict.fromkeys(r_["material"] for r_ in d["regions"]):
        h = (d["materials"].get(name) or {}).get("hydraulic")
        if h is not None and "water_content" not in h:
            issues.append(Issue(f"materials/{name}/hydraulic",
                                "the material of a region has no 'water_content', which "
                                "water.seepage.transient needs (storage)",
                                "give water_content: {model: mv, mv: <1/kPa>} (or "
                                "van_genuchten or table)"))
    for k in wc:
        w = d["materials"][k]["hydraulic"]["water_content"]
        need = {"mv": ("mv",), "van_genuchten": ("theta_s", "alpha", "n"),
                "table": ("table",)}[w["model"]]
        miss = [p for p in need if p not in w]
        if miss:
            issues.append(Issue(f"materials/{k}/hydraulic/water_content",
                                f"model '{w['model']}' needs {', '.join(miss)}",
                                f"give {', '.join(miss)}"))
        if w["model"] == "van_genuchten" and "theta_s" in w and w.get("theta_r", 0) >= w["theta_s"]:
            issues.append(Issue(f"materials/{k}/hydraulic/water_content",
                                "theta_r must be below theta_s", "check the water contents"))
        if w["model"] == "table" and "table" in w:
            p = [q[0] for q in w["table"]]
            if len(set(p)) != len(p):
                issues.append(Issue(f"materials/{k}/hydraulic/water_content/table",
                                    "the pressure heads of the table must be distinct",
                                    "remove the repeated points"))
    for i, st in enumerate(sp["transient"]["stages"]):
        for j, b in enumerate(st.get("boundaries", [])):
            p = f"water/seepage/transient/stages/{i}/boundaries/{j}"
            if "x" in b and b["where"] in ("left", "right"):
                issues.append(Issue(p + "/x", "'x' selects nodes on the ground or the base",
                                    "use 'y' to select part of a side"))
            if "y" in b and b["where"] in ("ground", "base"):
                issues.append(Issue(p + "/y", "'y' selects nodes on the left or right side",
                                    "use 'x' to select part of the ground or the base"))
            if "infiltration" in b and b["where"] != "ground":
                issues.append(Issue(p, "infiltration acts on the ground surface only",
                                    "set where: ground"))
    return issues


#: parameters each pile failure mode needs (format 0.6)
_PILE_NEEDS = {"shear": ("shear_capacity",),
               "efw": ("equivalent_fluid_unit_weight", "force_location"),
               "ito_matsui": ("diameter", "force_location")}


def _pile_issues(i: int, n: dict, S, base: float) -> list[Issue]:
    """Checks of a pile (format 0.6) the schema cannot express."""
    issues: list[Issue] = []
    p = f"supports/{i}"
    mode = n["failure_mode"]
    miss = [k for k in _PILE_NEEDS[mode] if k not in n]
    if miss:
        issues.append(Issue(p, f"failure mode '{mode}' needs {', '.join(miss)}",
                            f"give {', '.join(miss)}"))
    extra = [k for m, ks in _PILE_NEEDS.items() if m != mode for k in ks
             if k in n and k not in _PILE_NEEDS[mode]]
    extra += [k for k in ("top_pressure",) if k in n and mode != "efw"]
    if extra:
        issues.append(Issue(p, f"{', '.join(extra)} do(es) not apply to failure mode '{mode}'",
                            "remove it or change failure_mode"))
    if mode == "ito_matsui" and "diameter" in n and n["diameter"] >= n["spacing"]:
        issues.append(Issue(f"{p}/diameter", f"the diameter ({n['diameter']:g} m) must be smaller "
                            f"than the spacing ({n['spacing']:g} m)",
                            "check the two values (Ito & Matsui need a gap between the piles)"))
    (x1, y1), (x2, y2) = n["points"]
    if y1 <= y2:
        issues.append(Issue(f"{p}/points", "the first point must be the pile top (higher than "
                            "the bottom)", "give [[top x, top y], [bottom x, bottom y]]"))
    for j, (px, py) in enumerate(n["points"]):
        if not (S[0, 0] - 1e-9 <= px <= S[-1, 0] + 1e-9):
            issues.append(Issue(f"{p}/points/{j}", f"x = {px:g} m is outside the ground surface "
                                f"(x = {S[0, 0]:g} to {S[-1, 0]:g})", "put the pile in the model"))
        elif j == 1 and (py <= base or py >= float(np.interp(px, S[:, 0], S[:, 1]))):
            issues.append(Issue(f"{p}/points/1", f"the pile bottom ({px:g}, {py:g}) is not in the "
                                "soil body", "put the bottom below the ground and above base_y"))
    return issues


def _crack_issues(d: dict, S) -> list[Issue]:
    """Checks of 'tension_crack' (format 0.6) the schema cannot express."""
    issues: list[Issue] = []
    tc = d["tension_crack"]
    w = tc["water"]
    if "line" in tc:
        L = np.asarray(tc["line"], float)
        if np.any(np.diff(L[:, 0]) <= 0):
            issues.append(Issue("tension_crack/line", "x must be strictly increasing",
                                "give the points of the crack bottom from left to right"))
        inside = (L[:, 0] >= S[0, 0] - 1e-9) & (L[:, 0] <= S[-1, 0] + 1e-9)
        above = L[inside, 1] > np.interp(L[inside, 0], S[:, 0], S[:, 1]) + 1e-9
        if np.any(above):
            p = L[inside][above][0]
            issues.append(Issue("tension_crack/line",
                                f"({p[0]:g}, {p[1]:g}) is above the ground surface; the line is "
                                "the bottom of the crack zone",
                                "put the line below the ground (its depth is the crack depth)"))
        if not np.any(inside):
            issues.append(Issue("tension_crack/line", "the line lies outside the ground surface's "
                                "x range", "give the line where the crack zone is"))
    base = float(d["geometry"]["base_y"])
    if "depth" in tc and tc["depth"] >= float(S[:, 1].min()) - base:
        issues.append(Issue("tension_crack/depth",
                            f"the crack zone ({tc['depth']:g} m) reaches below base_y somewhere",
                            "give a smaller depth"))
    if isinstance(w, dict) and "level" in w:
        Lw = np.asarray(w["level"], float)
        if np.any(np.diff(Lw[:, 0]) <= 0):
            issues.append(Issue("tension_crack/water/level", "x must be strictly increasing",
                                "give the level line from left to right"))
    if ("unit_weight_water" in tc and d.get("water")
            and abs(tc["unit_weight_water"] - d["water"]["unit_weight_water"]) > 1e-12):
        # one unit weight of water serves the pore pressures and the crack
        issues.append(Issue("tension_crack/unit_weight_water",
                            f"{tc['unit_weight_water']:g} differs from water.unit_weight_water "
                            f"({d['water']['unit_weight_water']:g}); brink uses one value",
                            "remove it or make the two equal"))
    if w == "pore_pressure" and not d.get("water"):
        issues.append(Issue("tension_crack/water", "'pore_pressure' needs pore pressures "
                            "('water')", "give 'water' or choose another crack water"))
    return issues


#: the input's rapid-drawdown method -> brink.drawdown's code
DRAWDOWN_METHODS = {"army_corps_2stage": "ace", "duncan_wright_wong": "dww",
                    "lowe_karafiath": "lk", "b_bar": "bbar"}
#: limit-equilibrium methods with rapid drawdown: the stages take the
#: consolidation stresses from the base normals of the method's own stage-1
#: solution (brink.drawdown.staged_analysis); Janbu corrected's base normals
#: are those before its correction factor, and the Ordinary method is not
#: run by the verification batch on drawdown models
DRAWDOWN_LE_METHODS = ("bishop", "spencer", "gle")


def _drawdown_issues(d: dict, S, names) -> list[Issue]:
    """Checks of 'rapid_drawdown' (format 0.6) the schema cannot express:
    what the staged analysis needs and the features it is not combined with
    (as in the verification batch, run_slim_batch.unsupported_reasons)."""
    issues: list[Issue] = []
    rd = d["rapid_drawdown"]
    p = "rapid_drawdown"
    w = d.get("water") or {}
    if "water_table" not in w:
        issues.append(Issue("water", "rapid drawdown needs the water level before drawdown as "
                            "water.water_table", "give water: {water_table: [[x, y], ...]} "
                            "(ru and seepage are not used with rapid drawdown)"))
    elif w.get("hu", 1) != 1:
        issues.append(Issue("water/hu", "rapid drawdown uses hydrostatic pore pressures (hu = 1)",
                            "remove water.hu"))
    WA = np.asarray(rd["water_table_after"], float)
    _increasing(WA, f"{p}/water_table_after", "water table after drawdown", issues)
    if WA[0, 0] > S[0, 0] + 1e-9 or WA[-1, 0] < S[-1, 0] - 1e-9:
        issues.append(Issue(f"{p}/water_table_after",
                            f"the water table after drawdown spans x = {WA[0, 0]:g} to {WA[-1, 0]:g} m "
                            f"but the ground spans {S[0, 0]:g} to {S[-1, 0]:g}",
                            "extend it over the whole model width"))
    meth = rd["method"]
    for k, m in rd["undrained_materials"].items():
        q = f"{p}/undrained_materials/{k}"
        if k not in names:
            issues.append(Issue(q, f"material '{k}' is not defined",
                                f"use one of: {', '.join(sorted(names))}"))
            continue
        if "anisotropic_linear" in d["materials"][k]:
            issues.append(Issue(q, "an undrained material in rapid drawdown takes a Mohr-Coulomb "
                                "strength; this one is Anisotropic Linear",
                                "remove it from undrained_materials or give it c' and phi' only"))
        need = ("b_bar",) if meth == "b_bar" else ("cohesion_r", "friction_angle_r")
        miss = [x for x in need if x not in m]
        extra = [x for x in ("b_bar", "cohesion_r", "friction_angle_r") if x in m and x not in need]
        if miss:
            issues.append(Issue(q, f"method '{meth}' needs {', '.join(miss)}", f"give {', '.join(miss)}"))
        if extra:
            issues.append(Issue(q, f"{', '.join(extra)} do(es) not apply to method '{meth}'",
                                "remove it or change rapid_drawdown.method"))
    a = d["analysis"]
    if a["surface"]["type"] not in CIRCULAR:
        issues.append(Issue("analysis/surface/type", "rapid drawdown is implemented for circular "
                            "surfaces only", "use a surface of type 'circle' or 'grid_search'"))
    bad = [m for m in a["methods"] if m not in DRAWDOWN_LE_METHODS]
    if bad:
        issues.append(Issue("analysis/methods", f"{', '.join(bad)} is/are not available with rapid "
                            "drawdown", f"use {', '.join(DRAWDOWN_LE_METHODS)}"))
    other = [what for what, on in (
        ("distributed loads", any(ld["type"] == "distributed" for ld in d.get("loads") or [])),
        ("'tension_crack'", d.get("tension_crack") is not None),
        ("'supports'", bool(d.get("supports"))),
        ("'seismic'", d.get("seismic") is not None),
        ("'reliability'", d.get("reliability") is not None),
        ("'weak_layers'", bool(d.get("weak_layers")))) if on]
    if other:
        issues.append(Issue(p, f"rapid drawdown is not combined with {', '.join(other)} (not "
                            "implemented)", f"remove {', '.join(other)} or 'rapid_drawdown'"))
    return issues


def _reliability_06_issues(d: dict, rel: dict, names) -> list[Issue]:
    """Checks of the format-0.6 reliability features (phi as a variable,
    standard deviations, uniform and truncated distributions, correlations,
    sampling) that the schema cannot express."""
    from .reliability import Variable, nominal
    issues: list[Issue] = []
    p6 = d["brink"] == "0.6"
    new = []
    for i, v in enumerate(rel["variables"]):
        q = f"reliability/variables/{i}"
        dist = v.get("distribution", "lognormal")
        used = [k for k in ("standard_deviation", "minimum", "maximum") if k in v]
        if v["parameter"] == "friction_angle":
            used.append("parameter 'friction_angle'")
        if dist == "uniform":
            used.append("distribution 'uniform'")
        new += used
        if v["parameter"] != "ru" and v.get("material") not in names:
            continue          # reported above
        if v["parameter"] == "ru" and "ru" not in (d.get("water") or {}):
            continue          # reported above
        mean = nominal(d, v["parameter"], v.get("material"))
        lo, hi = v.get("minimum"), v.get("maximum")
        if dist == "uniform":
            if lo is None or hi is None:
                issues.append(Issue(q, "a uniform variable needs minimum and maximum",
                                    "give minimum and maximum"))
            if "cov" in v or "standard_deviation" in v:
                issues.append(Issue(q, "a uniform variable is defined by minimum and maximum only",
                                    "remove cov / standard_deviation"))
        else:
            n_sd = ("cov" in v) + ("standard_deviation" in v)
            if n_sd != 1:
                issues.append(Issue(q, f"a {dist} variable needs exactly one of cov and "
                                    "standard_deviation" if p6 else f"a {dist} variable needs cov",
                                    "give cov (standard deviation / mean) or standard_deviation"
                                    if p6 else "give cov"))
            if dist == "lognormal" and mean <= 0 and v["parameter"] != "cohesion":
                issues.append(Issue(q, f"a lognormal variable needs a positive mean (the model's "
                                    f"{v['parameter']} is {mean:g})",
                                    "remove the variable or use a normal one"))
        if lo is not None and hi is not None and lo >= hi:
            issues.append(Issue(q, f"minimum {lo:g} is not below maximum {hi:g}",
                                "give minimum < maximum"))
            continue
        if (lo is not None and mean < lo) or (hi is not None and mean > hi):
            issues.append(Issue(q, f"the model's nominal {v['parameter']} ({mean:g}) lies outside "
                                f"[{lo if lo is not None else '-inf'}, {hi if hi is not None else 'inf'}]",
                                "the analysis at the nominal values must be a possible state: "
                                "change the model's value or the bounds"))
            continue
        truncated = dist != "uniform" and (lo is not None or hi is not None)
        has_sd = "cov" in v or "standard_deviation" in v
        if truncated and has_sd and (dist == "normal" or mean > 0):
            sd = float(v["standard_deviation"]) if "standard_deviation" in v else float(v["cov"]) * mean
            if sd > 0:
                var = Variable(v["parameter"], mean, None, dist, v.get("material"), lo, hi, sd)
                pa = 0.0 if lo is None else var._cdf(lo)
                pb = 1.0 if hi is None else var._cdf(hi)
                if pb - pa < 1e-9:
                    issues.append(Issue(q, "the interval [minimum, maximum] has (almost) no "
                                        "probability under the distribution",
                                        "check the bounds, the mean and the standard deviation"))
    cor = rel.get("correlations") or []
    if cor:
        new.append("'correlations'")
        vnames = []
        for v in rel["variables"]:
            vnames.append("ru" if v["parameter"] == "ru" else f"{v.get('material')}.{v['parameter']}")
        pairs = set()
        for k, c in enumerate(cor):
            q = f"reliability/correlations/{k}"
            a_, b_ = c["variables"]
            bad = [x for x in (a_, b_) if x not in vnames]
            if bad:
                issues.append(Issue(q, f"{', '.join(bad)} is not a random variable",
                                    f"use names of reliability.variables: {', '.join(vnames)}"))
                continue
            if a_ == b_:
                issues.append(Issue(q, "a variable is correlated with itself",
                                    "give two different variables"))
                continue
            pr = frozenset((a_, b_))
            if pr in pairs:
                issues.append(Issue(q, "this pair is listed twice", "list each pair once"))
            pairs.add(pr)
        if not any(i.path.startswith("reliability/correlations") for i in issues):
            import numpy as _np
            idx = {n_: i for i, n_ in enumerate(vnames)}
            R = _np.eye(len(vnames))
            for c in cor:
                i, j = idx[c["variables"][0]], idx[c["variables"][1]]
                R[i, j] = R[j, i] = float(c["coefficient"])
            if _np.linalg.eigvalsh(R).min() <= 1e-10:
                issues.append(Issue("reliability/correlations", "the correlation coefficients are "
                                    "inconsistent (their matrix is not positive definite)",
                                    "reduce the coefficients; e.g. if A-B and B-C are strongly "
                                    "positive, A-C cannot be strongly negative"))
    if "form" in rel:
        new.append("'form'")
    if "sampling" in rel:
        new.append("'sampling'")
    if rel.get("form", True) is False and "sampling" not in rel:
        issues.append(Issue("reliability/form", "form: false leaves nothing to compute",
                            "add reliability.sampling or remove form: false"))
    if new and not p6:
        issues.append(Issue("reliability", f"{', '.join(dict.fromkeys(new))} need(s) input format 0.6",
                            f"set brink: \"{FORMAT_VERSION}\""))
    return issues


def _profile_issues(d: dict) -> list[Issue]:
    """Checks of a material's 'cohesion_profile' (format 0.6): c must stay
    >= 0 at every depth the material reaches (the engine stops with an error
    otherwise), and the features it is not combined with."""
    issues: list[Issue] = []
    for k, m in d["materials"].items():
        cp = m.get("cohesion_profile")
        if cp is None:
            continue
        p = f"materials/{k}/cohesion_profile"
        if "anisotropic_linear" in m:
            issues.append(Issue(p, "a cohesion profile is not combined with 'anisotropic_linear'",
                                "remove one of the two"))
        ys = [y for r in d["regions"] if r["material"] == k for _, y in r["polygon"]]
        if not ys or cp["rate"] >= 0:
            continue
        # the deepest point below the reference: the layer's own height (depth
        # from the layer top) or the depth of its lowest point below the datum
        depth = (max(ys) - min(ys)) if "datum" not in cp else max(0.0, cp["datum"] - min(ys))
        c_min = m["cohesion"] + cp["rate"] * depth
        if c_min < 0:
            issues.append(Issue(p, f"c falls to {c_min:.4g} kPa at {depth:.4g} m depth (rate "
                                f"{cp['rate']:g} kPa/m from {m['cohesion']:g} kPa); c must not "
                                "become negative", "check the rate and its sign, or split the "
                                "material into layers"))
    for i, wl in enumerate(d.get("weak_layers") or []):
        if "cohesion_profile" in d["materials"].get(wl["material"], {}):
            issues.append(Issue(f"weak_layers/{i}/material", "a weak layer takes a constant "
                                "cohesion; this material has a cohesion_profile",
                                "give the layer a material without 'cohesion_profile'"))
    for k in ((d.get("rapid_drawdown") or {}).get("undrained_materials") or {}):
        if "cohesion_profile" in d["materials"].get(k, {}):
            issues.append(Issue(f"rapid_drawdown/undrained_materials/{k}",
                                "an undrained material in rapid drawdown takes a constant c'; "
                                "this one has a cohesion_profile", "remove one of the two"))
    for i, v in enumerate((d.get("reliability") or {}).get("variables") or []):
        if v["parameter"] == "cohesion" and "cohesion_profile" in d["materials"].get(
                v.get("material"), {}):
            issues.append(Issue(f"reliability/variables/{i}", "a random cohesion of a material "
                                "with a cohesion_profile is not defined (the top value only, or "
                                "the whole profile?)", "remove the variable"))
    return issues


def _sarma_issues(d: dict) -> list[Issue]:
    """Checks of the method 'sarma' (format 0.6) the schema cannot express:
    a given polyline, per-vertex lists of the right length, and the features
    the wedge solver (brink.sarma) does not take: it has the weight,
    pore water from a water table (with ponded water) and the strengths only
    (verified on Slide's Sarma models #1-#7 with those)."""
    issues: list[Issue] = []
    a = d["analysis"]
    if "sarma" not in a["methods"]:
        issues.append(Issue("analysis/sarma", "settings for 'sarma' but the method is not in "
                            "analysis.methods", "add 'sarma' to analysis.methods or remove analysis.sarma"))
        return issues
    s = a["surface"]
    if s["type"] != "polyline":
        issues.append(Issue("analysis/surface/type", "'sarma' is implemented on a given polyline "
                            "surface only (no search)", "use a surface of type 'polyline'"))
        return issues
    npts = len(s["points"])
    if npts < 3:
        issues.append(Issue("analysis/surface/points", "Sarma's wedges need at least one interior "
                            "vertex (3 points)", "give the slip surface with at least 3 points"))
    o = a.get("sarma") or {}
    ang = o.get("boundary_angles")
    if isinstance(ang, list) and len(ang) != npts - 2:
        issues.append(Issue("analysis/sarma/boundary_angles", f"{len(ang)} angles for {npts - 2} "
                            "interior vertices", "give one angle (or null) per interior vertex of "
                            "the surface"))
    st = o.get("interslice_strength")
    if isinstance(st, list):
        if len(st) != npts:
            issues.append(Issue("analysis/sarma/interslice_strength", f"{len(st)} entries for "
                                f"{npts} surface points", "give one [cohesion, friction_angle] per "
                                "point of the surface (the two end entries are not used)"))
        if any(p >= 90 for _, p in st):
            issues.append(Issue("analysis/sarma/interslice_strength",
                                "a friction angle must be below 90 degrees", "check the values"))
    w = d.get("water") or {}
    other = [what for what, on in (
        ("water.ru", "ru" in w), ("water.seepage", "seepage" in w),
        ("water.hu", w.get("hu", 1) != 1),
        ("'loads'", bool(d.get("loads"))), ("'seismic'", d.get("seismic") is not None),
        ("'tension_crack'", d.get("tension_crack") is not None),
        ("'supports'", bool(d.get("supports"))), ("'weak_layers'", bool(d.get("weak_layers"))),
        ("'anisotropic_linear'", any("anisotropic_linear" in m for m in d["materials"].values())))
        if on]
    if other:
        issues.append(Issue("analysis/methods", f"'sarma' is not combined with {', '.join(other)} "
                            "(not implemented in the wedge solver)",
                            f"remove {', '.join(other)} or the method 'sarma'"))
    return issues


def _format_03_issues(d: dict, S, base, names) -> list[Issue]:
    """Checks of the format-0.3 inputs: non-circular surfaces, weak layers,
    Anisotropic Linear materials and the moment axis."""
    issues: list[Issue] = []
    a = d["analysis"]
    s = a["surface"]
    nc = s["type"] in NONCIRCULAR
    used = []
    if nc:
        used.append(f"a surface of type '{s['type']}'")
    if d.get("weak_layers"):
        used.append("'weak_layers'")
    if any("anisotropic_linear" in m for m in d["materials"].values()):
        used.append("'anisotropic_linear'")
    if "axis" in a:
        used.append("'analysis.axis'")
    if d.get("loads"):
        used.append("'loads'")
    w = d.get("water") or {}
    if "hu" in w and w["hu"] != 1:
        used.append("'water.hu'")
    if used and d["brink"] not in ("0.3", "0.4", "0.5", "0.6"):
        issues.append(Issue("brink", f"{', '.join(used)} needs input format 0.3 or later",
                            f"set brink: \"{FORMAT_VERSION}\""))
    used4 = []
    if d.get("seismic") is not None:
        used4.append("'seismic'")
    if w.get("hu") == "parallel_seepage":
        used4.append("water.hu: parallel_seepage")
    if used4 and d["brink"] not in ("0.4", "0.5", "0.6"):
        issues.append(Issue("brink", f"{', '.join(used4)} needs input format 0.4 or later",
                            f"set brink: \"{FORMAT_VERSION}\""))
    used6 = []
    if any(ld["type"] == "point" for ld in d.get("loads") or []):
        used6.append("point loads")
    if a.get("failure_direction", "auto") != "auto":
        used6.append("'analysis.failure_direction'")
    if (d.get("seismic") or {}).get("kv", 0):
        used6.append("'seismic.kv'")
    if d.get("tension_crack") is not None:
        used6.append("'tension_crack'")
        issues += _crack_issues(d, S)
    if d.get("rapid_drawdown") is not None:
        used6.append("'rapid_drawdown'")
        issues += _drawdown_issues(d, S, names)
    if any("cohesion_profile" in m for m in d["materials"].values()):
        used6.append("'cohesion_profile'")
        issues += _profile_issues(d)
    if "sarma" in a["methods"] or "sarma" in a:
        used6.append("the method 'sarma'")
        issues += _sarma_issues(d)
    if used6 and d["brink"] != "0.6":
        issues.append(Issue("brink", f"{', '.join(used6)} needs input format 0.6",
                            f"set brink: \"{FORMAT_VERSION}\""))
    issues += _seepage_issues(d)
    if nc:
        for m in ("bishop", "ordinary"):
            if m in a["methods"] and "axis" not in a:
                issues.append(Issue("analysis/methods",
                                    f"'{m}' on a non-circular surface needs a moment point "
                                    "(its factor of safety depends on it)",
                                    "give analysis.axis: [x, y], e.g. above the middle of the slope, "
                                    f"or remove '{m}' (Spencer, GLE and Janbu corrected need no axis)"))
        if d.get("reliability") is not None:
            # (format 0.6, 16 Dec 2026) reliability on non-circular surfaces;
            # Bishop/Ordinary need analysis.axis (checked below for every
            # method of analysis.methods, which includes reliability.method)
            if d["brink"] != "0.6":
                issues.append(Issue("reliability", "reliability on a non-circular surface needs "
                                    "input format 0.6", f"set brink: \"{FORMAT_VERSION}\""))
    elif d.get("weak_layers"):
        issues.append(Issue("weak_layers", "weak layers clip non-circular surfaces only; with circles "
                            "they would have no effect on the slip surface",
                            "use a non-circular search (block_search, path_search, particle_swarm) "
                            "or remove 'weak_layers'"))
    if s["type"] == "polyline":
        _increasing(np.asarray(s["points"], float), "analysis/surface/points", "slip surface", issues)
    if s["type"] == "block_search":
        for i, o in enumerate(s["objects"]):
            lo, hi = _NPTS[o["type"]]
            n = len(o["points"])
            if not lo <= n <= hi:
                want = f"{lo}" if lo == hi else f"at least {lo}"
                issues.append(Issue(f"analysis/surface/objects/{i}/points",
                                    f"a {o['type']} has {want} point(s), not {n}",
                                    f"give {want} [x, y] point(s)"))
                continue
            P = np.asarray(o["points"], float)
            if np.any(P[:, 1] < base):
                issues.append(Issue(f"analysis/surface/objects/{i}", "the object reaches below base_y",
                                    "keep block-search objects inside the soil body"))
            if o["type"] != "polyline" and ("left_end" in o or "right_end" in o):
                issues.append(Issue(f"analysis/surface/objects/{i}",
                                    "left_end and right_end apply to a polyline only",
                                    "remove them"))
    for i, wl in enumerate(d.get("weak_layers") or []):
        if wl["material"] not in names:
            issues.append(Issue(f"weak_layers/{i}/material", f"material '{wl['material']}' is not defined",
                                f"use one of: {', '.join(sorted(names))}"))
        elif "anisotropic_linear" in d["materials"][wl["material"]]:
            issues.append(Issue(f"weak_layers/{i}/material",
                                "a weak layer takes a Mohr-Coulomb material; this one is Anisotropic Linear",
                                "give the layer a material without 'anisotropic_linear'"))
    if "hu" in w and "water_table" not in w:
        issues.append(Issue("water/hu", "'hu' applies to a water table only",
                            "remove 'hu' or give a 'water_table' instead of 'ru'"))
    for i, ld in enumerate(d.get("loads") or []):
        if ld["type"] == "point":
            px, py = ld["point"]
            if not (S[0, 0] - 1e-9 <= px <= S[-1, 0] + 1e-9):
                issues.append(Issue(f"loads/{i}/point", f"x = {px:g} m is outside the ground "
                                    f"surface (x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                    "put the load on the ground surface"))
                continue
            # on the ground: within 0.05 m of the surface polyline (a point on
            # a vertical face lies between the face's two y values)
            dist = min(_point_segment_distance(px, py, *S[k], *S[k + 1]) for k in range(len(S) - 1))
            if dist > 0.05:
                gy = float(np.interp(px, S[:, 0], S[:, 1]))
                issues.append(Issue(f"loads/{i}/point",
                                    f"({px:g}, {py:g}) is not on the ground surface "
                                    f"(ground at x = {px:g}: y = {gy:g})",
                                    f"set y to {gy:g}"))
            continue
        (x1, y1), (x2, y2) = ld["points"]
        if abs(x2 - x1) <= 1e-9:
            issues.append(Issue(f"loads/{i}/points", "the load's two ends have the same x; a "
                                "distributed load needs a loaded length along x",
                                "give two different points on the ground surface"))
            continue
        n_before = len(issues)
        for j, (px, py) in enumerate(ld["points"]):
            if not (S[0, 0] - 1e-9 <= px <= S[-1, 0] + 1e-9):
                issues.append(Issue(f"loads/{i}/points/{j}", f"x = {px:g} m is outside the ground "
                                    f"surface (x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                    "put the load on the ground surface"))
                continue
            gy = float(np.interp(px, S[:, 0], S[:, 1]))
            if abs(py - gy) > 0.05:
                issues.append(Issue(f"loads/{i}/points/{j}",
                                    f"({px:g}, {py:g}) is not on the ground surface "
                                    f"(ground at x = {px:g}: y = {gy:g})",
                                    f"set y to {gy:g}"))
        if len(issues) == n_before:
            # one straight piece of ground: the load's line is its chord
            lo, hi = sorted((x1, x2))
            inner = S[(S[:, 0] > lo + 1e-9) & (S[:, 0] < hi - 1e-9)]
            for px, py in inner:
                t = (px - x1) / (x2 - x1)
                if abs(y1 + t * (y2 - y1) - py) > 0.05:
                    issues.append(Issue(f"loads/{i}/points",
                                        f"the ground bends at ({px:g}, {py:g}) between the load's ends",
                                        "split the load at the ground's vertices into one load per "
                                        "straight piece"))
                    break
    for k, m in d["materials"].items():
        al = m.get("anisotropic_linear")
        if al and not al["angle_a"] < al["angle_b"]:
            issues.append(Issue(f"materials/{k}/anisotropic_linear",
                                f"angle_a ({al['angle_a']:g}) must be smaller than angle_b ({al['angle_b']:g})",
                                "swap or change the angles"))
    return issues


def _point_segment_distance(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 == 0 else min(1.0, max(0.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return float(np.hypot(px - ax - t * dx, py - ay - t * dy))


def build_supports(d: dict, ground) -> list:
    """Soil nails and anchors of the input as
    :class:`brink.reinforcement.Support`.  Every element points into the
    slope: away from the direction the mass moves (``ground.slide_sign``).
    Nails: passive, force parallel to the nail, the whole length bonded.
    Anchors (format 0.6): Slide's grouted tieback (bond length from the tip;
    the engine's ``kind="anchor"``, verified through the Slide batch) or,
    without bond, end-anchored (min(tensile, plate)); active or passive as
    given; force parallel, tangent or bisector."""
    from .reinforcement import Support
    out = []
    for i, n in enumerate(d.get("supports") or []):
        if n["type"] == "pile":
            # Slide's micro-pile (engine kind "pile"): shear verified on Slide's
            # #049 and #054, Ito-Matsui checked on the solved #106, EFW against
            # the help's equations only; force along the slip surface
            (x1, y1), (x2, y2) = n["points"]
            out.append(Support(head=(float(x1), float(y1)), tip=(float(x2), float(y2)),
                               kind="pile", shear=float(n.get("shear_capacity", 0.0)),
                               pile_mode=n["failure_mode"],
                               pile_diameter=float(n.get("diameter", 0.0)),
                               efw=float(n.get("equivalent_fluid_unit_weight", 0.0)),
                               top_pressure=float(n.get("top_pressure", 0.0)),
                               force_location=n.get("force_location", "intersection"),
                               spacing=float(n["spacing"]),
                               active=n["application"] == "active",
                               name=n.get("name", f"pile {i + 1}")))
            continue
        if n["type"] == "geotextile":
            # Slide's geosynthetic (engine kind "geotextile", verified through
            # the Slide batch: #031, #087-#094): head = the face end
            (x1, y1), (x2, y2) = n["points"]
            out.append(Support(head=(float(x1), float(y1)), tip=(float(x2), float(y2)),
                               kind="geotextile", tensile=float(n["tensile_strength"]),
                               plate=float(n.get("connection_strength", float("inf"))),
                               anchorage=n["anchorage"], adhesion=float(n.get("adhesion", 0.0)),
                               interface_phi=float(n["interface_friction_angle"]),
                               coverage=float(n.get("coverage", 100.0)),
                               active=n["application"] == "active",
                               orientation=n.get("force_direction", "parallel"),
                               name=n.get("name", f"geotextile {i + 1}")))
            continue
        a = np.radians(float(n["inclination"]))
        L = float(n["length"])
        hx, hy = (float(v) for v in n["head"])
        tip = (hx - ground.slide_sign * L * np.cos(a), hy - L * np.sin(a))
        if n["type"] == "anchor":
            out.append(Support(head=(hx, hy), tip=(float(tip[0]), float(tip[1])), kind="anchor",
                               tensile=float(n["tensile_capacity"]),
                               plate=float(n.get("plate_capacity", float("inf"))),
                               bond=float(n.get("bond_strength", 0.0)),
                               bond_length=float(n.get("bond_length", float("inf"))),
                               spacing=float(n["spacing"]),
                               active=n["application"] == "active",
                               orientation=n.get("force_direction", "parallel"),
                               name=n.get("name", f"anchor {i + 1}")))
            continue
        out.append(Support(head=(hx, hy), tip=(float(tip[0]), float(tip[1])), kind="nail",
                           tensile=float(n["tensile_capacity"]),
                           plate=float(n.get("plate_capacity", float("inf"))),
                           bond=float(n["bond_strength"]), spacing=float(n["spacing"]),
                           active=False, name=n.get("name", f"nail {i + 1}")))
    return out


def _coverage_issues(d, S, base) -> list[Issue]:
    """Every point of the soil body (between the ground and base_y) must lie
    in some region; checked on a grid of points."""
    from .geometry import _points_in_polygon
    xs = np.linspace(S[0, 0], S[-1, 0], 61)[1:-1]
    pts = []
    for x in xs:
        yt = float(np.interp(x, S[:, 0], S[:, 1]))
        for f in np.linspace(0.02, 0.98, 15):
            pts.append((x, base + f * (yt - base)))
    pts = np.array(pts)
    inside = np.zeros(len(pts), bool)
    for r in d["regions"]:
        inside |= _points_in_polygon(pts[:, 0], pts[:, 1], np.asarray(r["polygon"], float))
    if not inside.all():
        # a test point on a region's edge (e.g. on a vertical wall face at a
        # sampled x) is covered: the point-in-polygon test may call it outside
        tol = 1e-7 * max(1.0, float(np.ptp(S[:, 0])))
        for k in np.flatnonzero(~inside):
            px, py = pts[k]
            for r in d["regions"]:
                P = np.asarray(r["polygon"], float)
                if any(_point_segment_distance(px, py, *P[j], *P[(j + 1) % len(P)]) <= tol
                       for j in range(len(P))):
                    inside[k] = True
                    break
    if inside.all():
        return []
    p = pts[~inside][0]
    return [Issue("regions", f"{int((~inside).sum())} of {len(pts)} test points of the soil body "
                  f"are in no region, e.g. ({p[0]:.3g}, {p[1]:.3g})",
                  "extend the region polygons to cover everything between the ground "
                  "surface and base_y")]


def build_ground(d: dict):
    from .geometry import Ground, Material, Region, WeakLayer
    mats = {}
    for k, m in d["materials"].items():
        al = m.get("anisotropic_linear")
        aniso = None
        if al:
            direction = (float(al["bedding_angle"]) if "bedding_angle" in al
                         else tuple((float(x), float(y)) for x, y in al["bedding_surface"]))
            aniso = (float(al["cohesion_2"]), float(al["friction_angle_2"]),
                     float(al["angle_a"]), float(al["angle_b"]), direction)
        # (format 0.6) cohesion varying with depth: the engine's linear
        # profile (Material.cu_rate / cu_datum; verified through the Slide
        # batch on #023, #083, #084 and others)
        cp = m.get("cohesion_profile") or {}
        mats[k] = Material(k, float(m["unit_weight"]), float(m["cohesion"]),
                           float(m["friction_angle"]),
                           gamma_sat=(float(m["unit_weight_saturated"])
                                      if "unit_weight_saturated" in m else None),
                           aniso=aniso, cu_rate=float(cp.get("rate", 0.0)),
                           cu_datum=float(cp["datum"]) if "datum" in cp else None)
    regions = [Region(mats[r["material"]], np.asarray(r["polygon"], float)) for r in d["regions"]]
    wls = [WeakLayer(np.asarray(w["polyline"], float),
                     Material(w["material"], mats[w["material"]].gamma, mats[w["material"]].c,
                              mats[w["material"]].phi),
                     name=w.get("name", w["material"]))
           for w in d.get("weak_layers") or []]
    w = d.get("water") or {}
    kw = {}
    if "water_table" in w:
        kw["phreatic"] = np.asarray(w["water_table"], float)
        hu = w.get("hu", 1)
        if hu != 1:
            # every region on the water table with this Hu (None: Auto Hu,
            # cos^2 of the water table's inclination; Ground._pore_by_material)
            for r in regions:
                r.water_surface, r.hu = "wt", (None if hu in ("auto", "parallel_seepage") else float(hu))
            kw["water_lines"] = {"wt": kw["phreatic"]}
    if "ru" in w:
        kw["pwp_ratio"] = float(w["ru"])
    if w:
        kw["gamma_w"] = float(w["unit_weight_water"])
    if "seepage" in w:
        # (format 0.5) pore pressures from a seepage solution on the regions
        # built above; the water table derived from it sets the saturated
        # unit weight and ponded water (brink.fepore.from_model)
        from .fepore import from_model
        dry = Ground(np.asarray(d["geometry"]["ground_surface"], float), regions,
                     base_y=float(d["geometry"]["base_y"]))
        field, wt = from_model(d, dry)
        for r in regions:
            r.water_surface = "grid"
        kw["pore_grid"] = field
        kw["phreatic"] = wt
    if wls:
        kw["weak_layers"] = wls
    if build_loads(d):
        kw["distributed"] = build_loads(d)
    if build_point_loads(d):
        kw["point_loads"] = build_point_loads(d)
    if d.get("seismic"):
        kw["kh"] = float(d["seismic"]["kh"])
        kw["kv"] = float(d["seismic"].get("kv", 0.0))
    tc = d.get("tension_crack")
    if tc:
        # (format 0.6) the engine's tension crack (lem.truncate_at_crack,
        # crack_loads), verified on Slide's #002 and #056 through the batch
        if "line" in tc:
            kw["crack_line"] = np.asarray(tc["line"], float)
        else:
            kw["crack_depth"] = float(tc["depth"])
        w_ = tc["water"]
        kw["crack_water"] = w_ == "full"
        kw["crack_water_level"] = (
            None if w_ in ("dry", "full") else ("intersect", None) if w_ == "pore_pressure"
            else ("fraction", float(w_["fraction"])) if "fraction" in w_
            else ("depth", float(w_["depth"])) if "depth" in w_
            else ("line", np.asarray(w_["level"], float)))
        if "gamma_w" not in kw:
            kw["gamma_w"] = float((d.get("water") or {}).get("unit_weight_water", 9.81))
        if "unit_weight_water" in tc:
            # equal to water.unit_weight_water if both are given (_crack_issues)
            kw["gamma_w"] = float(tc["unit_weight_water"])
    g = Ground(np.asarray(d["geometry"]["ground_surface"], float), regions,
               base_y=float(d["geometry"]["base_y"]), **kw)
    # (format 0.6) a stated failure direction wins over the geometric guess
    # (as for Slide's models, brink.slimmodel)
    g.slide_sign_geometric = g.slide_sign
    fd = d["analysis"].get("failure_direction", "auto")
    if fd != "auto":
        g.slide_sign = 1.0 if fd == "left_to_right" else -1.0
    g.direction_source = "geometry" if fd == "auto" else "model"
    if d.get("rapid_drawdown"):
        g.drawdown = build_drawdown(d, g)
    return g


def build_drawdown(d: dict, g) -> tuple:
    """(format 0.6) The rapid drawdown of the input for the staged analysis
    (brink.drawdown, verified through the Slide batch on Slide2 Verification
    #95-#101): its :class:`~brink.drawdown.DrawdownSpec` and the ground after
    drawdown, the same ground with ``water_table_after`` as its water table.
    The unit weights of both stages follow the water table before drawdown
    (``weight_table``; as the batch, from the Slide2 help and #099_2's slice
    weights)."""
    import dataclasses

    from .drawdown import DrawdownMaterial, DrawdownSpec
    rd = d["rapid_drawdown"]
    und = rd["undrained_materials"]
    mats = {}
    for k, m in d["materials"].items():
        u = und.get(k)
        mats[k] = DrawdownMaterial(undrained=u is not None, c=float(m["cohesion"]),
                                   phi=float(m["friction_angle"]),
                                   cR=float((u or {}).get("cohesion_r", 0.0)),
                                   phiR=float((u or {}).get("friction_angle_r", 0.0)),
                                   bbar=float((u or {}).get("b_bar", 0.0)))
    spec = DrawdownSpec(DRAWDOWN_METHODS[rd["method"]], 0, [], mats)
    after = dataclasses.replace(g, phreatic=np.asarray(rd["water_table_after"], float),
                                weight_table=g.weight_table, drawdown=None)
    after.slide_sign = g.slide_sign           # (__post_init__ guesses it again)
    return spec, after


def build_loads(d: dict) -> list:
    """Distributed loads of the input as :class:`brink.loads.DistributedLoad`."""
    from .loads import DistributedLoad
    return [DistributedLoad(float(ld["points"][0][0]), float(ld["points"][0][1]),
                            float(ld["points"][1][0]), float(ld["points"][1][1]),
                            float(ld["intensity"][0]), float(ld["intensity"][1]),
                            float(ld["direction"]))
            for ld in d.get("loads") or [] if ld["type"] == "distributed"]


def build_point_loads(d: dict) -> list:
    """Point loads of the input (format 0.6) as :class:`brink.lem.PointLoad`
    (global components, fy positive upwards)."""
    out = []
    for ld in d.get("loads") or []:
        if ld["type"] != "point":
            continue
        from .lem import PointLoad      # here: loading the solver takes seconds
        a = np.radians(float(ld["direction"]))
        F = float(ld["magnitude"])
        out.append(PointLoad(fx=float(F * np.cos(a)), fy=float(F * np.sin(a)),
                             x=float(ld["point"][0]), y=float(ld["point"][1])))
    return out


def load(source) -> Model:
    """Read, validate and build a model from a file path (YAML or JSON) or a
    dict.  Raises :class:`ModelError` listing every problem found."""
    import yaml
    if isinstance(source, dict):
        raw = json.dumps(source, sort_keys=True).encode()
        data, name = json.loads(raw), "<dict>"
    else:
        p = Path(source)
        if not p.exists():
            raise ModelError([Issue("", f"file not found: {p}", "check the path")])
        raw = p.read_bytes()
        name = str(p)
        try:
            data = yaml.safe_load(raw.decode("utf-8"))
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            where = f" (line {mark.line + 1}, column {mark.column + 1})" if mark else ""
            raise ModelError([Issue("", f"not valid YAML{where}: {getattr(e, 'problem', e)}",
                                    "fix the YAML syntax (indentation, colons, brackets)")])
    if not isinstance(data, dict):
        raise ModelError([Issue("", "the file does not contain a mapping of keys",
                                "start from an example in examples/ or `brink schema`")])
    issues = _schema_issues(data)
    if issues:
        raise ModelError(issues)
    _fill_defaults(data)
    issues = _semantic_issues(data)
    if issues:
        raise ModelError(issues)
    from .fepore import SeepageUnavailable
    try:
        ground = build_ground(data)
    except SeepageUnavailable as e:
        raise ModelError([Issue("water/seepage", str(e),
                                "install rift, or check the boundary conditions and "
                                "conductivities (a fixed head or a seepage face is needed)")])
    except ValueError as e:
        if "seepage" not in (data.get("water") or {}):
            raise
        raise ModelError([Issue("water/seepage", f"the seepage model cannot be built: {e}",
                                "check that the regions cover the model and the boundaries "
                                "name existing parts")])
    warns = []
    if "seepage" in (data.get("water") or {}):
        ref = ground.pore_grid.info.get("refinement", {})
        tinfo = ground.pore_grid.info
        if "stage_end_times_s" in tinfo:
            warns.append(
                f"pore pressures from a TRANSIENT seepage solution at t = "
                f"{tinfo['stage_end_times_s'][-1]:.6g} s, the end of the last of "
                f"{len(tinfo['stage_end_times_s'])} stage(s) (initial state: steady solution "
                f"of water.seepage.boundaries; backward Euler, {tinfo['steps']} steps per "
                f"stage, lumped storage). rift's transient solver is checked against analytical "
                f"solutions and Slide2's transient groundwater models on Slide's meshes, not on "
                f"brink's terrain mesh")
        warns.append(
            f"pore pressures from a finite-element seepage solution (rift; mesh "
            f"{ground.pore_grid.info['mesh'][0]} x {ground.pore_grid.info['mesh'][1]}, "
            f"elements take the material at their centre). Mesh check: on a mesh of half "
            f"the element size{' and twice the time steps' if 'time_steps' in ref else ''} "
            f"the pore pressure changes by up to "
            f"{ref.get('max_pore_pressure_change_kpa', float('nan')):.3g} kPa (largest pore "
            f"pressure {ref.get('max_pore_pressure_kpa', float('nan')):.3g} kPa); refine "
            f"water.seepage.mesh{' or the steps' if 'time_steps' in ref else ''} "
            f"if that matters")
    S_ = np.asarray(data["geometry"]["ground_surface"], float)
    if (data["analysis"].get("failure_direction", "auto") == "auto"
            and float(np.max(np.abs(np.diff(S_[:, 1])))) <= 1e-9):
        warns.append("the ground surface is flat, so the failure direction cannot be taken "
                     "from it; right_to_left is assumed. Give analysis.failure_direction")
    elif (data["analysis"].get("failure_direction", "auto") != "auto"
          and getattr(ground, "slide_sign_geometric", ground.slide_sign) != ground.slide_sign
          and not np.any(np.diff(S_[:, 1]) * ground.slide_sign < -1e-9)):
        # (16 Dec 2026) issue #11's benchmark: an agent's reversed direction
        # gave a meaningless search; right only for e.g. a passive wedge.
        # (28 Dec 2026) Only when no segment of the ground descends in the
        # stated direction: an embankment or a cut has a face each way and the
        # stated face need not be the steepest (Chowdhury & Xu's example 5).
        downhill = "right_to_left" if ground.slide_sign_geometric < 0 else "left_to_right"
        warns.append(f"analysis.failure_direction is {data['analysis']['failure_direction']}, but "
                     f"the ground descends {downhill.replace('_', ' ')}: the mass is taken to move "
                     f"uphill. That is right for a passive wedge or a mass pushed by a load; "
                     f"otherwise set failure_direction: {downhill}")
    if (data.get("water") or {}).get("hu") == "auto" and data["brink"] == "0.4":
        warns.append("water.hu: 'auto' is the format-0.3 name of 'parallel_seepage' "
                     "(Hu = cos^2 of the water table's inclination); read as such")
    return Model(data=data, sha256=hashlib.sha256(raw).hexdigest(), ground=ground,
                 source=name, supports=build_supports(data, ground), loads=build_loads(data),
                 warnings=warns, raw=raw)
