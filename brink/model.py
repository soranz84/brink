"""brink's native input: a YAML (or JSON) model validated against
``brink/schema/model.schema.json`` (format version 0.1).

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

FORMAT_VERSION = "0.2"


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


def schema() -> dict:
    return json.loads(resources.files("brink").joinpath("schema/model.schema.json")
                      .read_text(encoding="utf-8"))


def _path(p) -> str:
    return "/".join(str(x) for x in p)


_HINTS = {
    "required": "add the missing key (see `brink schema`)",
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
             "a surface of type 'circle' or 'grid_search')",
}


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
                                     c.message, _HINTS.get(c.validator, "")))
                continue
            if not meant:
                out.append(Issue(_path(list(e.absolute_path) + ["type"]),
                                 f"unknown type {e.instance['type']!r}",
                                 "use 'circle' or 'grid_search'"))
                continue
        out.append(Issue(_path(e.absolute_path), e.message, _HINTS.get(e.validator, "")))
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
    if "water" in d:
        d["water"].setdefault("unit_weight_water", 9.81)
    if "reliability" in d:
        r = d["reliability"]
        r.setdefault("method", "spencer")
        r.setdefault("monte_carlo_samples", 0)
        r.setdefault("importance_samples", 0)
        r.setdefault("seed", 0)
        for v in r["variables"]:
            v.setdefault("distribution", "lognormal")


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
        if m["cohesion"] == 0 and m["friction_angle"] == 0:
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
    for key in ("x", "y", "slope_limits"):
        if key in s and s[key][0] >= s[key][1]:
            issues.append(Issue(f"analysis/surface/{key}",
                                f"range [{s[key][0]:g}, {s[key][1]:g}] is empty or reversed",
                                "give [lower, upper] with lower < upper"))
    if "slope_limits" in s:
        a, b = s["slope_limits"]
        if a < S[0, 0] - 1e-9 or b > S[-1, 0] + 1e-9:
            issues.append(Issue("analysis/surface/slope_limits",
                                f"slope limits [{a:g}, {b:g}] extend beyond the ground surface "
                                f"(x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                "keep the slope limits within the ground surface"))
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
                key = (v["parameter"], v["material"])
            if key in seen:
                issues.append(Issue(f"reliability/variables/{i}", "the same parameter is random twice",
                                    "list each parameter once"))
            seen.add(key)
    sup = d.get("supports") or []
    if sup and d["brink"] == "0.1":
        issues.append(Issue("brink", "'supports' needs input format 0.2",
                            "set brink: \"0.2\""))
    for i, n in enumerate(sup):
        hx, hy = n["head"]
        if not (S[0, 0] <= hx <= S[-1, 0]):
            issues.append(Issue(f"supports/{i}/head", f"nail head x = {hx:g} m is outside the ground "
                                f"surface (x = {S[0, 0]:g} to {S[-1, 0]:g})",
                                "put the head on the slope face"))
            continue
        gy = float(np.interp(hx, S[:, 0], S[:, 1]))
        if abs(hy - gy) > 0.05:
            issues.append(Issue(f"supports/{i}/head",
                                f"nail head ({hx:g}, {hy:g}) is not on the ground surface "
                                f"(ground at x = {hx:g}: y = {gy:g})",
                                f"set the head's y to {gy:g}, or move it onto the slope face"))
    if not issues:
        issues += _coverage_issues(d, S, base)
    if not issues and sup:
        g = build_ground(d)
        for i, s in enumerate(build_supports(d, g)):
            tx, ty = s.tip
            if not (S[0, 0] <= tx <= S[-1, 0]) or ty <= base or ty >= float(np.interp(tx, S[:, 0], S[:, 1])):
                issues.append(Issue(f"supports/{i}/length",
                                    f"the nail's tip ({tx:.3g}, {ty:.3g}) is not inside the soil body",
                                    "shorten the nail or reduce its inclination"))
    return issues


def build_supports(d: dict, ground) -> list:
    """Soil nails of the input as :class:`brink.reinforcement.Support`
    (passive, force parallel to the nail).  The nail points into the slope:
    away from the direction the slope descends (``ground.slide_sign``)."""
    from .reinforcement import Support
    out = []
    for i, n in enumerate(d.get("supports") or []):
        a = np.radians(float(n["inclination"]))
        L = float(n["length"])
        hx, hy = (float(v) for v in n["head"])
        tip = (hx - ground.slide_sign * L * np.cos(a), hy - L * np.sin(a))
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
    if inside.all():
        return []
    p = pts[~inside][0]
    return [Issue("regions", f"{int((~inside).sum())} of {len(pts)} test points of the soil body "
                  f"are in no region, e.g. ({p[0]:.3g}, {p[1]:.3g})",
                  "extend the region polygons to cover everything between the ground "
                  "surface and base_y")]


def build_ground(d: dict):
    from .geometry import Ground, Material, Region
    mats = {}
    for k, m in d["materials"].items():
        mats[k] = Material(k, float(m["unit_weight"]), float(m["cohesion"]),
                           float(m["friction_angle"]),
                           gamma_sat=(float(m["unit_weight_saturated"])
                                      if "unit_weight_saturated" in m else None))
    regions = [Region(mats[r["material"]], np.asarray(r["polygon"], float)) for r in d["regions"]]
    w = d.get("water") or {}
    kw = {}
    if "water_table" in w:
        kw["phreatic"] = np.asarray(w["water_table"], float)
    if "ru" in w:
        kw["pwp_ratio"] = float(w["ru"])
    if w:
        kw["gamma_w"] = float(w["unit_weight_water"])
    return Ground(np.asarray(d["geometry"]["ground_surface"], float), regions,
                  base_y=float(d["geometry"]["base_y"]), **kw)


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
    ground = build_ground(data)
    return Model(data=data, sha256=hashlib.sha256(raw).hexdigest(), ground=ground,
                 source=name, supports=build_supports(data, ground))
