"""One HTML file with the whole analysis, to open in a browser or send to
someone: the slope to zoom and point at, each method's critical surface with its
slices, all warnings, the equilibrium curves, the tables and the settings.  It
needs no network and no installation.  The model and the result are inside, so
the reader can save both and check them with ``brink verify``.

The numbers come from the result and from the slices brink builds on the
recorded critical surface; nothing is computed in the browser.  The page is
``templates/report.html``; this module fills in the data.
"""
from __future__ import annotations

import base64
import copy
import html
import json
import math
import re
import tempfile
from importlib import resources
from pathlib import Path

import numpy as np

from . import tables

#: first line of every report: only such a file is replaced without asking
MARK = "<!-- brink report -->"


def _pts(a) -> list:
    return [[round(float(x), 5), round(float(y), 5)] for x, y in np.asarray(a, float)]


def _material_text(m: dict) -> list:
    out = [f"unit weight {m['unit_weight']:g} kN/m³"]
    if "unit_weight_saturated" in m:
        out.append(f"saturated unit weight {m['unit_weight_saturated']:g} kN/m³")
    cp = m.get("cohesion_profile")
    out.append(f"cohesion {m['cohesion']:g} kPa" + (" at the top, changing with depth" if cp else ""))
    out.append(f"friction angle {m['friction_angle']:g}°")
    if m.get("anisotropic_linear"):
        out.append("anisotropic: these values apply along the bedding")
    return out


def _slices(model, cs: dict) -> list:
    """The slices of a critical surface: edges, base, top and the quantities
    shown when the reader points at one."""
    from .geometry import Circle, PolylineSurface
    from .lem import build_slices
    surf = (Circle(*cs["center"], cs["radius"]) if cs.get("type") == "circle"
            else PolylineSurface(np.asarray(cs["points"], float)))
    sl = build_slices(model.ground, surf, n_slices=cs.get("slices", 50),
                      interval=(cs["x_left"], cs["x_right"]))
    if sl is None:
        return []
    S = np.asarray(model.data["geometry"]["ground_surface"], float)
    x0, x1 = sl.x_mid - 0.5 * sl.b, sl.x_mid + 0.5 * sl.b
    yb0, yb1 = surf.y_lower(x0), surf.y_lower(x1)
    yt0, yt1 = np.interp(x0, *S.T), np.interp(x1, *S.T)
    staged = bool(model.data.get("rapid_drawdown"))      # pore pressure differs by stage
    out = []
    for i in range(len(sl.x_mid)):
        d = {"p": _pts([[x0[i], yt0[i]], [x1[i], yt1[i]], [x1[i], yb1[i]], [x0[i], yb0[i]]]),
             "b": float(sl.b[i]), "h": float(sl.y_top[i] - sl.y_base[i]), "W": float(sl.weight[i]),
             "a": math.degrees(math.atan2(float(sl.sin_a[i]), float(sl.cos_a[i])))}
        if not staged:
            d["u"] = float(sl.pore[i])
        out.append({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    return out


def _drawing(model, result: dict) -> dict:
    """What the browser draws."""
    from .plot import _COLOURS, _LABEL, _METHOD_STYLE, _surface_points, _zoom
    d = model.data
    names = list(d["materials"])
    w = d.get("water") or {}
    g = model.ground
    out = {
        "ground": _pts(d["geometry"]["ground_surface"]), "base": float(d["geometry"]["base_y"]),
        "materials": {n: {"colour": _COLOURS[i % len(_COLOURS)], "text": _material_text(d["materials"][n])}
                      for i, n in enumerate(names)},
        # the first region wins where two overlap, so it is drawn last
        "regions": [{"m": r["material"], "p": _pts(r["polygon"])} for r in reversed(d["regions"])],
        "water": [], "lines": [], "supports": [], "loads": [], "surfaces": []}
    if "water_table" in w:
        out["water"].append({"p": _pts(w["water_table"]), "dash": False,
                             "t": "water table before drawdown" if d.get("rapid_drawdown") else "water table"})
    if d.get("rapid_drawdown"):
        out["water"].append({"p": _pts(d["rapid_drawdown"]["water_table_after"]), "dash": True,
                             "t": "water table after drawdown"})
    if "seepage" in w and getattr(g, "phreatic", None) is not None:
        out["water"].append({"p": _pts(g.phreatic), "dash": True,
                             "t": "water table from the seepage solution"})
    if "ru" in w:
        out["ru"] = float(w["ru"])
    for i, wl in enumerate(d.get("weak_layers") or []):
        out["lines"].append({"p": _pts(wl["polyline"]), "c": "#8d0801", "t": f"weak layer {wl.get('name', i + 1)}",
                             "s": _material_text(d["materials"][wl["material"]])})
    tc = d.get("tension_crack")
    if tc:
        S = np.asarray(d["geometry"]["ground_surface"], float)
        line = tc["line"] if "line" in tc else np.column_stack([S[:, 0], S[:, 1] - float(tc["depth"])])
        out["lines"].append({"p": _pts(line), "c": "#6d597a", "dash": True,
                             "t": "bottom of the tension crack zone", "s": []})
    for s, raw in zip(model.supports or [], d.get("supports") or []):
        out["supports"].append({"p": _pts([s.head, s.tip]), "k": s.kind, "t": str(raw.get("name", s.kind)),
                                "s": [f"{raw['type'].replace('_', ' ')}, {raw.get('application', 'passive')}"]
                                + [f"{k.replace('_', ' ')}: {v:g}" for k, v in raw.items()
                                   if isinstance(v, (int, float)) and not isinstance(v, bool)]})
    for i, ld in enumerate(d.get("loads") or []):
        q = [ld["magnitude"]] if ld["type"] == "point" else ld["intensity"]
        out["loads"].append({"p": _pts([ld["point"]] if ld["type"] == "point" else ld["points"]),
                             "q": [float(x) for x in q], "dir": float(ld.get("direction", 270)),
                             "unit": "kN/m" if ld["type"] == "point" else "kPa",
                             "t": str(ld.get("name", f"load {i + 1}"))})
    s = d["analysis"]["surface"]
    if s["type"] == "grid_search":
        out["grid"] = {"x": [float(v) for v in s["x"]], "y": [float(v) for v in s["y"]],
                       "n": [int(v) for v in s["intervals"]], "radii": int(s["radii"])}
    shown = []
    for m, r in result["results"].items():
        e = {"key": m, "label": _LABEL[m], "name": tables._LABEL[m], "colour": _METHOD_STYLE[m][0],
             "ok": bool(r["converged"]),
             "F": r["factor_of_safety"] if r["converged"] else None,
             "status": r["status"], "message": r.get("message", ""), "method": r.get("method", ""),
             "warnings": len(r.get("warnings") or [])}
        cs = r.get("critical_surface")
        if r["converged"] and cs and "x_left" in cs:
            P = _surface_points(cs)
            shown.append(P)
            e.update(p=_pts(P), xl=cs["x_left"], xr=cs["x_right"], type=cs.get("type"))
            if cs.get("type") == "circle":
                e.update(c=[float(v) for v in cs["center"]], r=float(cs["radius"]))
            if r.get("sarma_wedges"):
                e["wedges"] = [_pts([b["base"], b["top"]]) for b in r["sarma_wedges"]["boundaries"][1:-1]]
            else:
                e["slices"] = _slices(model, cs)
            t = cs.get("tension_crack")
            if t:
                e["crack"] = _pts([[t["x"], t["y_bottom"]], [t["x"], t["y_top"]]])
        ec = r.get("equilibrium_curves")
        if r["converged"] and ec:
            e["curves"] = {k: ec[k] for k in ("F", "lambda", "crossings", "gaps", "ambiguous", "lambdas",
                                              "F_moment", "F_force")}
        out["surfaces"].append(e)
    out["surfaces"].sort(key=lambda e: (not e["ok"], e["F"] or 0.0))
    out["view"] = [float(v) for v in _zoom(model, shown)]
    return out


def _html(md: str | None) -> str:
    """The Markdown brink.tables writes (tables, paragraphs, lists) as HTML."""
    if not md:
        return ""
    out = []
    for block in re.split(r"\n\s*\n", md.strip()):
        lines = block.split("\n")
        if lines[0].startswith("| "):
            rows = [[html.escape(c.strip()) for c in ln.strip().strip("|").split(" | ")] for ln in lines]
            out.append('<div class="scroll"><table><thead><tr>' + "".join(f"<th>{c}</th>" for c in rows[0])
                       + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows[2:])
                       + "</tbody></table></div>")
        else:
            out.append("<p>" + html.escape(" ".join(lines)) + "</p>")
    return "\n".join(out)


def _settings(d, prefix="") -> list:
    """Nested settings as (name, value) rows; nothing is left out."""
    rows = []
    for k, v in d.items():
        name = f"{prefix}{str(k).replace('_', ' ')}"
        if isinstance(v, dict):
            rows += _settings(v, name + ": ")
        else:
            text = (", ".join(json.dumps(x) if isinstance(x, (list, dict)) else str(x) for x in v)
                    if isinstance(v, list) else {True: "yes", False: "no", None: "–"}.get(v, str(v))
                    if isinstance(v, (bool, type(None))) else str(v))
            rows.append((name, text if len(text) < 400 else text[:400] + " … (all values in the result file)"))
    return rows


def _script_json(x) -> str:
    """JSON that is safe inside a <script> element."""
    return (json.dumps(x, allow_nan=False, ensure_ascii=False).replace("&", "\\u0026")
            .replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028")
            .replace("\u2029", "\\u2029"))


def _for_sharing(result: dict) -> dict:
    """The result without folder names of this computer."""
    r = copy.deepcopy(result)
    if r["input"].get("file"):
        r["input"]["file"] = re.split(r"[\\/]", str(r["input"]["file"]))[-1]
    for k in ("figure", "lambda_figure", "tables", "report"):
        r.pop(k, None)
    return r


def write(model, result: dict, path, title: str | None = None) -> str:
    """Write the report of ``result`` (an analysis of ``model``, a loaded
    brink.model.Model) to ``path``.  Returns the path."""
    from .plot import _headline, result_figure
    if "results" not in result:
        raise ValueError(f"no analysis result to report (status {result.get('status')!r})")
    if result["input"]["sha256"] != model.sha256:
        raise ValueError("the result does not belong to this model (different input hash)")
    path = Path(path)
    if path.suffix.lower() not in (".html", ".htm"):
        raise ValueError("the report is an HTML file: give a name ending in .html")
    if path.exists() and not path.read_text(encoding="utf-8", errors="replace").startswith(MARK):
        raise ValueError(f"{path} exists and is not a brink report; choose another name")
    result = _for_sharing(result)
    res = result["results"]
    conv = {m: r for m, r in res.items() if r["converged"]}
    gov = min(conv, key=lambda m: conv[m]["factor_of_safety"]) if conv else None
    title = title or model.data.get("title") or "brink analysis"
    big, _, small = _headline(result, gov).partition("  ")
    warn = tables.all_warnings(result)
    with tempfile.TemporaryDirectory() as t:
        png = Path(result_figure(model, result, Path(t) / "f.png", title)).read_bytes()
    raw = model.raw.decode("utf-8")
    is_json = raw.lstrip().startswith("{")
    sections = [("Results", tables.results_table(result)), ("Reinforcement", tables.nails_table(result)),
                ("Reliability", tables.reliability_table(result)),
                ("Materials, water and loads", tables.materials_table(model.data))]
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{html.escape(b)}</td></tr>" for a, b in
                   _settings({"search": result.get("search") or {}, "settings": result.get("settings") or {},
                              "environment": result.get("environment") or {}}))
    fill = {
        "TITLE": html.escape(title), "BIG": html.escape(big), "SMALL": html.escape(small.strip("()")),
        "HEADCLASS": "ok" if gov else "bad",
        "STATUS": html.escape(result["status"]), "STATUSCLASS": "ok" if result["status"] == "ok" else "bad",
        "VERSION": html.escape(str(result["brink_version"])), "SHA": html.escape(result["input"]["sha256"]),
        "WARNINGS": "" if not warn else (
            f'<section class="warn" id="warnings"><h2>{len(warn)} warning{"s" if len(warn) > 1 else ""}</h2><ul>'
            + "".join(f"<li>{html.escape(w)}</li>" for w in warn) + "</ul></section>"),
        "TABLES": "".join(f"<section><h2>{html.escape(h)}</h2>{_html(md)}</section>" for h, md in sections if md),
        "SETTINGS": rows, "DISCLAIMER": html.escape(result.get("disclaimer", "")),
        "VERIFICATION": html.escape(result.get("verification", "")),
        "PNG": base64.b64encode(png).decode(),
        "DATA": _script_json(_drawing(model, result)),
        "FILES": _script_json({"model": raw, "modelName": "model.json" if is_json else "model.yaml",
                               "result": json.dumps(result, indent=1, allow_nan=False)}),
    }
    page = resources.files("brink").joinpath("templates/report.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{([A-Z]+)\}\}", lambda m: fill[m.group(1)], page)
    path.write_text(MARK + "\n" + page, encoding="utf-8", newline="\n")
    return str(path)
