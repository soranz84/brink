"""Tables of a model and its result (Markdown), for a person or an agent to
show: material properties, each method's result, nail forces, reliability and
warnings.  Values are formatted here only; the result JSON keeps full
precision.  A factor of safety appears only for methods that converged."""
from __future__ import annotations

import math

_LABEL = {"ordinary": "Ordinary", "bishop": "Bishop simplified", "janbu_corrected": "Janbu corrected",
          "spencer": "Spencer", "gle": "GLE (half-sine)", "sarma": "Sarma (non-vertical slices)"}


def _row(cells) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def _table(head, rows) -> str:
    return "\n".join([_row(head), _row(["---"] * len(head))] + [_row(r) for r in rows])


def _f(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def all_warnings(result: dict) -> list:
    """Every warning of a result: those of the analysis and those each method
    carries, named by method.  The same text for several methods is one entry
    that names them all."""
    found = {}                   # text -> methods ([] for the whole analysis)
    res = result.get("results") or {}
    for w in result.get("warnings") or []:
        m, sep, text = str(w).partition(": ")
        if sep and m in res:
            found.setdefault(text, []).append(m)
        else:
            found.setdefault(str(w), [])
    for m, r in res.items():
        for w in r.get("warnings") or []:
            text = str(w).removeprefix(f"{m}: ")
            if m not in found.setdefault(text, []):
                found[text].append(m)
    return [(", ".join(_LABEL[m] for m in ms) + ": " if ms else "") + text
            for text, ms in found.items()]


def materials_table(data: dict) -> str:
    rows = []
    for name, m in data["materials"].items():
        rows.append([name, _f(m["unit_weight"], 2), _f(m.get("unit_weight_saturated"), 2),
                     _f(m["cohesion"], 2), _f(m["friction_angle"], 2)])
    out = _table(["Material", "γ (kN/m³)", "γ_sat (kN/m³)", "c' (kPa)", "φ' (°)"], rows)
    for name, m in data["materials"].items():
        al = m.get("anisotropic_linear")
        if al:
            how = (f"bedding at {al['bedding_angle']:g}°" if "bedding_angle" in al
                   else f"bedding along a surface of {len(al['bedding_surface'])} points")
            out += (f"\n\n{name} is Anisotropic Linear: c' and φ' above apply along the bedding "
                    f"(angle to the base ≤ {al['angle_a']:g}°), c' = {al['cohesion_2']:g} kPa and "
                    f"φ' = {al['friction_angle_2']:g}° across it (≥ {al['angle_b']:g}°); {how}.")
    for name, m in data["materials"].items():
        cp = m.get("cohesion_profile")
        if cp:
            ref = (f"below the elevation {cp['datum']:g} m" if "datum" in cp
                   else "below the top of its layer")
            out += (f"\n\n{name}: c' = {m['cohesion']:g} kPa {'+' if cp['rate'] >= 0 else '−'} "
                    f"{abs(cp['rate']):g} kPa/m × depth {ref}.")
    for i, wl in enumerate(data.get("weak_layers") or []):
        out += (f"\n\nWeak layer {wl.get('name', i + 1)}: material {wl['material']}, "
                f"{len(wl['polyline'])} points.")
    w = data.get("water") or {}
    if "ru" in w:
        out += f"\n\nPore pressure: r_u = {w['ru']:g}."
    elif "water_table" in w:
        out += f"\n\nPore pressure: water table through {len(w['water_table'])} points (γ_w = {w['unit_weight_water']:g} kN/m³)."
        hu = w.get("hu", 1)
        if hu in ("auto", "parallel_seepage"):
            out += " Hu = cos² of the water table's inclination (seepage parallel to it)."
        elif hu != 1:
            out += f" Hu = {hu:g}."
    for i, ld in enumerate(data.get("loads") or []):
        if ld["type"] == "point":
            px, py = ld["point"]
            out += (f"\n\nLoad {ld.get('name', i + 1)}: point load {ld['magnitude']:g} kN/m at "
                    f"({px:g}, {py:g}), acting at {ld.get('direction', 270):g}°.")
            continue
        (x1, y1), (x2, y2) = ld["points"]
        q1, q2 = ld["intensity"]
        out += (f"\n\nLoad {ld.get('name', i + 1)}: {q1:g} to {q2:g} kPa from ({x1:g}, {y1:g}) "
                f"to ({x2:g}, {y2:g}), acting at {ld.get('direction', 270):g}°.")
    tc = data.get("tension_crack")
    if tc:
        where = (f"zone {tc['depth']:g} m below the ground" if "depth" in tc
                 else f"zone bottom along {len(tc['line'])} points")
        w_ = tc["water"]
        wtxt = w_ if isinstance(w_, str) else ", ".join(
            f"{k} {v:g}" if not isinstance(v, list) else f"{k} line" for k, v in w_.items())
        out += f"\n\nTension crack: {where}; water: {wtxt}."
    rd = data.get("rapid_drawdown")
    if rd:
        from .drawdown import RDD_NAMES
        from .model import DRAWDOWN_METHODS
        und = "; ".join(
            f"{k}: " + ", ".join(f"{p} {v:g}" for p, v in u.items())
            for k, u in sorted(rd["undrained_materials"].items()))
        out += (f"\n\nRapid drawdown ({RDD_NAMES[DRAWDOWN_METHODS[rd['method']]]}): from the water "
                f"table above to one through {len(rd['water_table_after'])} points; undrained "
                f"materials: {und}.")
    if data.get("seismic"):
        out += (f"\n\nSeismic (pseudo-static): k_h = {data['seismic']['kh']:g}, a horizontal "
                "force k_h·W on each slice in the direction of sliding.")
        kv = data["seismic"].get("kv", 0)
        if kv:
            out += (f" k_v = {kv:g}: a vertical force k_v·W on each slice, "
                    f"{'downward' if kv > 0 else 'upward'}.")
    return out


def results_table(result: dict) -> str:
    rows = []
    for m, r in result["results"].items():
        cs = r.get("critical_surface") or {}
        fs = _f(r["factor_of_safety"]) if r["converged"] else f"none ({r['status']})"
        centre = (f"({cs['center'][0]:.2f}, {cs['center'][1]:.2f})" if cs.get("center") else "–")
        ends = (f"{cs['x_left']:.2f} – {cs['x_right']:.2f}" if "x_left" in cs else "–")
        rows.append([_LABEL.get(m, m), fs, centre, _f(cs.get("radius"), 2), ends,
                     len([w for w in r.get("warnings", [])])])
    out = _table(["Method", "F", "Centre (m)", "Radius (m)", "Surface from – to x (m)", "Warnings"], rows)
    st = {m: r["rapid_drawdown_stages"] for m, r in result["results"].items()
          if r.get("rapid_drawdown_stages")}
    if st:
        rows = [[_LABEL.get(m, m), _f(s.get("F1")), _f(s.get("F2")), _f(s.get("F3")),
                 s.get("stage3_drained_slices", "–")] for m, s in st.items()]
        out += ("\n\nRapid-drawdown stages on each critical circle (the reported F is the last "
                "stage's):\n\n"
                + _table(["Method", "F stage 1 (before)", "F stage 2 (after)", "F stage 3",
                          "Slices drained in stage 3"], rows))
    return out


def nails_table(result: dict, method: str | None = None) -> str | None:
    res = result["results"]
    conv = {m: r for m, r in res.items() if r["converged"]}
    if not conv:
        return None
    m = method or min(conv, key=lambda k: conv[k]["factor_of_safety"])
    sf = (res[m].get("critical_surface") or {}).get("support_forces")
    if sf is None:
        return None
    if not sf:
        return f"No reinforcement crosses the critical surface of {_LABEL.get(m, m)}."
    rows = [[s["name"], f"({s['point'][0]:.2f}, {s['point'][1]:.2f})", _f(s["force_kN_per_m"], 1),
             s["governed_by"], _f(s["length_beyond_surface_m"], 2)] for s in sf]
    return (f"Support forces on the critical surface of {_LABEL.get(m, m)}:\n\n"
            + _table(["Element", "Crossing (m)", "Force (kN/m)", "Governed by",
                      "Length beyond surface (m)"], rows))


def reliability_table(result: dict) -> str | None:
    rel = result.get("reliability")
    if not rel:
        return None
    smp = _sampling_text(rel.get("sampling"))
    if rel.get("beta") is None:
        if smp:
            return smp
        return f"Reliability: {rel.get('status')} — {rel.get('message', '')}"
    rows = [["β", _f(rel["beta"], 3)], ["P_f", f"{rel['probability_of_failure']:.3g}"],
            ["Target β", _f(rel.get("target_beta"), 2)],
            ["Meets target", {True: "yes", False: "no", None: "–"}[rel.get("meets_target")]],
            ["Search check at the design point", "consistent" if rel.get("search_check_consistent") else "NOT consistent"],
            ["Surface updates", rel.get("surface_updates", 0)],
            ["F at the means", _f(rel.get("factor_of_safety_at_means"))]]
    out = _table(["Quantity", "Value"], rows)
    var = {v["name"]: v for v in rel.get("variables", [])}
    dp = [[k, _f(var[k]["mean"], 4) if k in var else "–", _f(x, 4), _f(rel["alpha"].get(k), 3)]
          for k, x in rel.get("design_point", {}).items()]
    out += "\n\n" + _table(["Variable", "Mean", "Design point", "α"], dp)
    if "importance_sampling" in rel:
        isr = rel["importance_sampling"]
        if "beta" in isr:
            out += (f"\n\nImportance sampling at the design point ({isr['samples']} samples): "
                    f"β = {isr['beta']:.3f}, P_f = {isr['probability_of_failure']:.3g} "
                    f"(coefficient of variation {isr['cov']:.2f}).")
    if smp:
        out += "\n\n" + smp
    return out


def _sampling_text(s: dict | None) -> str | None:
    """Table of a sampling result (reliability.sampling, format 0.6)."""
    if not s:
        return None
    if not s.get("evaluated"):
        return f"Sampling: no sample of {s.get('samples')} gave a converged result."
    lo, hi = s["pf_95_interval"]
    rows = [["Scheme", s["scheme"].replace("_", " ")], ["Surface", s["surface"]],
            ["Samples (evaluated)", f"{s['samples']} ({s['evaluated']})"],
            ["Samples with F < 1", s["failures"]],
            ["P_f (95% interval)", f"{s['probability_of_failure']:.4g} ({lo:.3g}–{hi:.3g})"],
            ["Mean F", _f(s["mean_factor_of_safety"], 4)],
            ["Standard deviation of F", _f(s.get("sd_factor_of_safety"), 4)]]
    return "Sampling:\n\n" + _table(["Quantity", "Value"], rows)


def markdown(model, result: dict) -> str:
    """All tables of a result, with headings."""
    parts = [f"## {result.get('title') or 'brink result'}",
             f"Status: **{result['status']}** · brink {result['brink_version']} · "
             f"input sha256 `{result['input']['sha256'][:16]}…`",
             "### Materials", materials_table(model.data),
             "### Results", results_table(result)]
    n = nails_table(result)
    if n:
        parts += ["### Nails", n]
    r = reliability_table(result)
    if r:
        parts += ["### Reliability", r]
    if all_warnings(result):
        parts += ["### Warnings"] + [f"- {w}" for w in all_warnings(result)]
    parts += ["", f"*{result.get('disclaimer', '')}*"]
    return "\n\n".join(parts) + "\n"
