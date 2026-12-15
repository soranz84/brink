"""Generate one LaTeX verification report per Slide verification problem.

Reads
    results/slim/batch.json     our results for every model file
    results/published.json      the manual's published factors of safety
and writes
    report/vpNNN.tex            one standalone report per problem
    report/tables/ledger.tex    the problem-by-problem ledger, included by
                                report/overview.tex

Every number in a report comes from a run recorded in ``batch.json`` or from the
manual's own table.  A problem the engine cannot model is reported as such with
the reason; nothing is filled in.
"""

from __future__ import annotations

import argparse
import os
import json
import re
import sys

import numpy as np
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
RES = ROOT / "results" / "slim" / "batch.json"
PUB = ROOT / "results" / "published.json"


def norm_pub(d: dict) -> dict:
    """Published values keyed as the batch keys its methods: the manual's
    "Ordinary" (stored as ``ordinary``) is the batch's ``fellenius``.  Until
    1 Dec 2026 the two keys never met, so no Ordinary value was compared."""
    if isinstance(d, dict) and "ordinary" in d and "fellenius" not in d:
        d = {**d, "fellenius": d["ordinary"]}
    return d
PUBFILE = ROOT / "results" / "published_by_file.json"
OUT = ROOT / "report"

METHODS = [("bishop", "Bishop simplified"),
           ("fellenius", "Ordinary/Fellenius"),
           ("spencer", "Spencer"),
           ("gle", "GLE (Morgenstern--Price)"),
           ("janbu", "Janbu corrected"),
           ("janbu_simpl", "Janbu simplified"),
           # force-equilibrium methods, run for rapid-drawdown models (30 Nov 2026)
           ("corps1", r"Corps of Engineers \#1"),
           ("corps2", r"Corps of Engineers \#2"),
           ("lowe_karafiath", "Lowe-Karafiath")]

# acceptance: the manual prints three decimals, so 0.001 is its resolution; we
# allow 0.5 % or 0.005 absolute, whichever is larger, and say so in the report.
#: force-equilibrium methods (rapid-drawdown models only) and their ledger names
FORCE_NAMES = {"corps1": r"Corps \#1", "corps2": r"Corps \#2",
               "lowe_karafiath": "Lowe-Karafiath"}

TOL_ABS = 0.005
TOL_REL = 0.005

REASON_TEXT = {
    "noncircular_surface": "a non-circular slip surface",
    "noncircular_search": "a *search* over non-circular surfaces of a type not implemented",
    "noncircular_autorefine": "Slide's non-circular Auto Refine search (not documented)",
    "planar_reinforced_wall": "a reinforced wall analysed on a planar wedge",
    "wedge_sweep_empty": "a failure plane that daylights inside the model",
    "no_search_geometry": "a search box that can be derived from the model",
    "reinforcement": "reinforcement (nails, anchors, geotextiles, piles)",
    "tension_crack_polyline": "a tension crack defined as a polyline",
    "pore_pressure_grid": "a pore-pressure grid (interpolated field)",
    "pore_pressure_grid_interpolation": "a water-pressure grid with an interpolation method not implemented",
    "undrained_strength_profile": "undrained strength varying with depth, of a form not implemented (material above its datum)",
    "rapid_drawdown": "rapid-drawdown (multi-stage) analysis",
    "rapid_drawdown_bbar": "the B-bar rapid-drawdown method (its equation is not in the readable documentation)",
    "rapid_drawdown_unknown": "a rapid-drawdown method not identified in the model file",
    "rapid_drawdown_without_drawdown_line": "a rapid-drawdown analysis without a drawdown line",
    "rapid_drawdown_kc_envelope": "a rapid-drawdown undrained envelope of the Kc = K1 form",
    "rapid_drawdown_with_other_features": "rapid drawdown together with seismic load, supports or non-circular surfaces",
    "circle_exits_above_centre": "circle meets the ground beyond its horizontal diameter",
    "fe_seepage_pore_pressure": "pore pressures from a finite-element seepage analysis (rift not installed)",
    "fe_seepage_no_deck": "pore pressures from a finite-element seepage analysis whose mesh is not in the file",
    "non_mohr_coulomb_strength": "a non-Mohr--Coulomb strength envelope (power curve, SHANSEP, Hoek--Brown)",
    "weak_layers": "explicit weak layers",
    "weak_layers_without_block_or_path_search": "weak layers with a search other than the block or path search",
    "weak_layer_handling": "a Weak Layer Handling option that brink does not implement",
    "pile_lateral_pressure": "a pile failure mode or force location code that brink does not read",
    "anisotropic_strength": "anisotropic strength",
    "ponded_water": "the load of water standing above the ground surface (reservoir or ponding)",
    "search_focus_polyline": "a polyline search focus object",
    "search_focus_line": "a search focus line not marked tangent",
    "model_build": "a geometry this builder could not reduce to a single-valued ground profile",
    "planar_reinforced_wall": "a reinforced wall analysed on a planar wedge",
    "wedge_sweep_empty": "a failure plane that daylights inside the model",
    "no_search_geometry": "a search box that can be derived from the model",
}


# ---------------------------------------------------------------------------
def problem_of(fname: str) -> int | None:
    # "#108 #109.slmd" holds both problems; its "Weak Layer" scenario is #109
    # (manual 109.2: the stepped gabion wall with weak layers)
    if "#108 #109" in fname:
        return 109 if "Weak Layer" in fname else 108
    m = re.search(r"#0*(\d+)", fname)
    return int(m.group(1)) if m else None


def variant_of(fname: str) -> str:
    m = re.search(r"\[(.*)\]\.slmd$", fname)          # a scenario of a .slmd file
    if m:
        return m.group(1)
    m = re.search(r"#\d+[-\s]*(.*?)\.slim$", fname)
    return (m.group(1) or "").strip() if m else ""


def _published_by_file_keys() -> set[str]:
    try:
        return {k for k in json.loads(PUBFILE.read_text(encoding="utf-8")) if not k.startswith("_")}
    except OSError:
        return set()


def surface_mismatch(entry: dict, pub: dict | None) -> str | None:
    """Why a published value is not like for like with ``entry``, or None.

    ``pub["_surface"]`` (results/published*.json, quoted from the manual)
    marks a published value obtained on a non-circular surface or on Slide's
    composite circular surface.  brink's value on a plain circle is not
    compared with it: the difference would measure the surface type, not the
    engine (until 29 Nov 2026 such pairs were counted as failures, e.g. #18
    against a Monte-Carlo non-circular search).
    """
    # (8 Dec 2026) pore pressures from rift's seepage solution where the model
    # uses Slide's undocumented "Simple" conductivity function: rift solves
    # those materials as saturated, so the pore pressures are not Slide's and
    # the comparison would measure that, not the engine
    if entry.get("status") == "ok" and (entry.get("seepage") or {}).get("warning"):
        return ("pore pressures from rift's seepage solution with Slide's undocumented "
                "'Simple' conductivity function solved as saturated")
    kind = (pub or {}).get("_surface")
    if not kind or entry.get("status") != "ok":
        return None
    best = entry.get("best") or {}
    if "surface" in best:            # brink analysed a non-circular surface
        return None
    if kind == "noncircular":
        return "published value is for a non-circular surface; brink analysed circles"
    if kind == "composite":
        if entry.get("composite_surfaces"):
            return None      # composite surfaces analysed too (since 29 Nov 2026)
        return ("published value is for Slide's composite circular surface; "
                "brink analysed plain circles")
    return f"published surface type '{kind}' differs"


def pick_primary(cands: list[dict], comparable=None) -> dict | None:
    """Choose the model that represents the problem when several files exist.

    ``comparable(entry) -> bool``, if given, puts files whose published value
    is like for like first (29 Nov 2026; #57: the circular file, not the
    composite-surface one)."""
    ok = [c for c in cands if c.get("status") == "ok"]
    if not ok:
        return None

    keys = _published_by_file_keys()

    def rank(c):
        # a scenario of a .slmd file: the one the manual tabulates comes first
        # (8 Dec 2026; #106 "no pile", not the shorter "D1-D3=2")
        f = c["file"]
        scen = 1 if f.endswith(".slmd") and f.replace("slope stability ", "") not in keys else 0
        return (scen, 0 if comparable is None or comparable(c) else 1) + _rank(c)

    def _rank(c):
        v = variant_of(c["file"]).lower()
        # prefer the plain model, then the circular one, then anything else
        if v == "":
            return (0, len(c["file"]), c["file"])
        if "circular" in v and "noncircular" not in v:
            return (1, len(c["file"]), c["file"])
        if "noncircular" in v or "noncirc" in v:
            return (3, len(c["file"]), c["file"])
        return (2, len(c["file"]), c["file"])

    # The file name breaks ties (29 Nov 2026).  Before, equal ranks were
    # resolved by the order of the batch, which follows completion order, so
    # the primary file of #072 and #085 changed between runs.
    return sorted(ok, key=rank)[0]


def sane(x: float | None) -> bool:
    """True if ``x`` is an admissible factor of safety: finite and positive.

    The solvers already return ``nan`` for every failure they can detect (no
    driving mass, no convergence, F <= 0, collapse onto the trivial root F = 0),
    so this is a second line of defence for older result files, not a filter
    on magnitude.  An earlier version also rejected values outside 0.1 < F < 6;
    that window hid correct results (#35 surfaces G and H: published 6.074 and
    11.23, reproduced) and hid genuine discrepancies (#29: 0.089 against a
    published 1.168) behind the word "rejected".  A wrong but admissible value
    is now reported and flagged against the published one.
    """
    return x is not None and bool(np.isfinite(x)) and x > 0.0


def verdict(ours: float | None, pub: float | None) -> tuple[str, float | None]:
    return _verdict(ours, pub)


def _verdict(ours: float | None, pub: float | None) -> tuple[str, float | None]:
    if ours is None or pub is None:
        return ("--", None)
    if not sane(ours):
        return ("invalid", None)
    d = ours - pub
    tol = max(TOL_ABS, TOL_REL * abs(pub))
    return ("pass" if abs(d) <= tol else "flag", d)


def tex_escape(text: str) -> str:
    """Escape a file name or other plain text for LaTeX."""
    out = text
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}")):
        out = out.replace(a, b)
    return out


def headline_published(pu: dict) -> tuple[str, float | None]:
    """(method label, value) of the published reference shown in the ledger
    for a problem that brink did not analyse: the first of Bishop,
    Spencer, GLE, Janbu corrected; otherwise the ``_ledger`` entry of
    results/published.json (rapid-drawdown procedures and other quantities
    that are not one of these methods; display only, never compared)."""
    names = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE", "janbu": "Janbu corr.",
             "janbu_simpl": "Janbu simpl."}
    for m in names:
        if pu.get(m) is not None:
            return names[m], pu[m]
    led = pu.get("_ledger") or {}
    return led.get("label", "--"), led.get("value")


def brk(escaped: str) -> str:
    """Allow line breaks after '_' and '-' in an escaped file name (long
    model file names otherwise run past the margin inside \\texttt)."""
    return escaped.replace(r"\_", r"\_\allowbreak{}").replace("-", r"-\allowbreak{}")


def fmt(x: float | None, n: int = 4) -> str:
    return "--" if x is None else f"{x:.{n}f}"


def fmt_fs(x: float | None, n: int = 4) -> str:
    """A computed factor of safety for display.

    An inadmissible value (non-finite, non-positive, or outside the plausibility
    window) is printed as *rejected*, never as a number that could be read as a
    result.
    """
    if x is None:
        return "--"
    return f"{x:.{n}f}" if sane(x) else r"\textit{rejected}"


def radii_text(g: dict) -> str:
    """How the trial radii were chosen: increment, or the model's focus objects."""
    if g.get("radii") != "focus":
        return "%d radii per centre" % g["radii"]
    parts = []
    for f in g.get("focus", []):
        if f["type"] == "point":
            parts.append("through the focus point (%.3f, %.3f)" % tuple(f["xy"]))
        else:
            parts.append("tangent to the focus line (%.3f, %.3f)--(%.3f, %.3f)"
                         % (*f["a"], *f["b"]))
    return "one circle per centre " + " and ".join(parts)


STATUS_TEXT = {
    "converged": "converged",
    "no_driving_mass": "no driving moment (not a failing mass)",
    "not_converged": "did not converge",
    "non_positive_F": r"$F \le 0$ (tensile base normal)",
    "trivial_root": r"collapsed onto $F = 0$",
    "m_alpha_nonpositive": r"$m_\alpha \le 0$ on a slice",
    "no_root_in_range": "no equilibrium root in the searched range",
    "admissibility_unchecked": "root not confirmed",
    "invalid_geometry": "degenerate surface geometry",
    "mp_denominator_below_0.2": r"base-normal denominator $D < 0.2$ (Whitman \& Bailey)",
    "no_slices": "no slices (surface outside the soil)",
    "not_evaluated": "not evaluated",
    "crosses_infinite_strength": "passes through an infinite-strength (excluded) zone",
    "inside_crack_zone": "lies wholly inside the tension-crack zone (no sliding base)",
}


def status_breakdown(entry: dict) -> str:
    """Why no admissible surface was found: solver statuses over the trial surfaces."""
    counts = (entry.get("grid") or {}).get("bishop_status_counts")
    if not counts:
        cases = entry.get("specified") or entry.get("specified_noncircular") or []
        counts = {}
        for c in cases:
            for m, s in ((c.get("values") or {}).get("status") or {}).items():
                if m in ("bishop", "janbu"):
                    counts[s] = counts.get(s, 0) + 1
    if not counts:
        return ""
    parts = ["%d %s" % (n, STATUS_TEXT.get(k, k.replace("_", " ")))
             for k, n in sorted(counts.items(), key=lambda kv: -kv[1])]
    return (r"Solver outcome over the evaluated trial surfaces: " + "; ".join(parts) + ".")


def status_notes(v: dict) -> str:
    """Per-method solver status where it is not a plain convergence, and warnings."""
    out = []
    for m, s in (v.get("status") or {}).items():
        if s != "converged":
            out.append(r"%s: %s" % (tex_escape(m.capitalize()), STATUS_TEXT.get(s, s.replace("_", " "))))
    for m, ws in (v.get("warnings") or {}).items():
        for w in ws:
            out.append(r"%s converged with a warning: %s" % (
                tex_escape(m.capitalize()), tex_escape(w).replace("N'", r"$N'$")))
    return (r"\noindent\textit{Solver status.}  " + ".  ".join(out) + ".") if out else ""


# ---------------------------------------------------------------------------
def build_report(pid: int, entry: dict, published: dict, subtitle: str,
                 cands: list[dict], fig_path: Path | None = None) -> str:
    name = tex_escape(entry["file"])
    units = entry.get("units", "metric")
    si = ("metres, kN, kPa", "kN/m$^3$", "m") if units.startswith("metric") else ("feet, lb, psf", "lb/ft$^3$", "ft")
    L = []
    a = L.append

    a(r"\documentclass[11pt,a4paper]{article}")
    a(r"\usepackage[margin=2.3cm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}")
    a(r"\usepackage{lmodern}\usepackage{microtype}\usepackage{amsmath}\usepackage{booktabs}")
    a(r"\usepackage{array}\usepackage{graphicx}\usepackage{float}\usepackage{enumitem}\usepackage{xcolor}")
    a(r"\usepackage[colorlinks=true,linkcolor=black,urlcolor=blue!45!black]{hyperref}")
    a(r"\usepackage{fancyhdr}\pagestyle{fancy}\fancyhf{}")
    a(r"\fancyhead[L]{\small brink verification report VRP-%03d}" % pid)
    a(r"\fancyhead[R]{\small\thepage}\renewcommand{\headrulewidth}{0.4pt}")
    a(r"\definecolor{okg}{RGB}{0,115,60}\definecolor{warn}{RGB}{165,100,0}")
    a(r"\newcommand{\pass}{\textcolor{okg}{\textbf{pass}}}")
    a(r"\newcommand{\flag}{\textcolor{warn}{\textbf{flag}}}")
    a(r"\newcommand{\nay}{\textbf{not modelled}}")
    a("")
    a(r"\title{\textbf{brink Verification Report VRP-%03d}\\[4pt]" % pid)
    # an unescaped '&' in a manual heading (#106 "Ito & Matsui pile") breaks the title
    a(r"\large Verification Problem \#%d: %s}" % (pid, re.sub(r"(?<!\\)&", r"\\&", subtitle)))
    a(r"\author{brink project}\date{\today}")
    a(r"\begin{document}\maketitle\thispagestyle{fancy}\sloppy")
    a("")

    # ---- abstract
    best = entry.get("best")
    v = best["values"] if best and best.get("values") else {}
    vb, vs, vg, vj = v.get("bishop"), v.get("spencer"), v.get("gle"), v.get("janbu")
    pb, ps, pg, pj = (published.get(k) for k in ("bishop", "spencer", "gle", "janbu"))
    analysed = entry.get("status") == "ok" and bool(v)
    headline = "bishop" if vb is not None else "janbu"
    ns = surface_mismatch(entry, published)

    def verdict(ours, pub):           # noqa: F811 - local: no verdict across surface types
        ok_, d_ = _verdict(ours, pub)
        return ("n/s", d_) if ns and ok_ in ("pass", "flag") else (ok_, d_)
    okb, db = verdict(v.get(headline), published.get(headline))
    a(r"\begin{abstract}\noindent")
    a(r"This report verifies brink against \emph{Slide} Verification Problem \#%d." % pid)
    if analysed:
        a(r"The model was rebuilt from the numerical inputs of the published model file "
          r"\texttt{%s} and analysed independently." % brk(name))
        if not sane(v.get(headline)):
            a(r"\textbf{No admissible factor of safety was obtained} on the governing "
              r"surface: the solver did not converge, or returned a non-positive or "
              r"non-finite value, or collapsed onto the trivial root $F = 0$.  "
              r"No value is compared with the published one.")
        elif headline == "bishop" and pb is not None:
            a(r"Bishop's factor of safety is %.4f against the published %.3f%s." %
              (vb, pb, r" --- \pass" if okb == "pass" else
               r" --- not compared (other surface type)" if okb == "n/s" else r" --- \flag"))
        elif headline == "janbu" and pj is not None:
            a(r"Janbu's corrected factor of safety is %.4f against the published %.3f%s." %
              (vj, pj, r" --- \pass" if okb == "pass" else
               r" --- not compared (other surface type)" if okb == "n/s" else r" --- \flag"))
        if vb is None:
            a(r"Bishop and Fellenius take moments about a circle centre, and "
              r"Spencer/GLE in this engine use the circular moment equation, so on this "
              r"non-circular surface only Janbu (force equilibrium) is reported.")
        if sane(vs) and ps is not None:
            a(r"Spencer gives %.4f against %.3f." % (vs, ps))
        if sane(vg) and pg is not None:
            a(r"GLE gives %.4f against %.3f." % (vg, pg))
    else:
        reasons = entry.get("reasons") or []
        a(r"This problem is \nay{} by the current engine%s." %
          ((": it requires " + ", ".join(REASON_TEXT.get(r, r) for r in reasons))
           if reasons else "."))
        a(r"No factor of safety is reported for it.")
    a(r"\end{abstract}")
    a("")

    # ---- 1. problem
    a(r"\section{The problem as published}")
    a(r"\emph{Slide} Verification Problem \#%d is documented in \S%d of the Slide2 "
      r"Slope Stability Verification Manual~\cite{roc}.  The published factors of "
      r"safety quoted below are the manual's own table." % (pid, pid))
    if published:
        a(r"\begin{center}\begin{tabular}{lr}\toprule Method & Published FoS \\ \midrule")
        for key, label in (("ordinary", "Ordinary/Fellenius"), ("bishop", "Bishop simplified"),
                           ("spencer", "Spencer"), ("gle", "GLE (Morgenstern--Price)"),
                           ("janbu", "Janbu corrected"), ("janbu_simpl", "Janbu simplified"),
                           ("corps1", r"Corps of Engineers \#1"),
                           ("corps2", r"Corps of Engineers \#2"),
                           ("lowe_karafiath", "Lowe-Karafiath")):
            if key in published:
                a(r"%s & %.3f \\" % (label, published[key]))
        a(r"\bottomrule\end{tabular}\end{center}")

    # ---- 2. model as read from the published file
    a(r"\section{Model, as read from the published model file}")
    a(r"The model was not reconstructed from a figure.  The numerical inputs were read "
      r"from the published \texttt{.slim} model file that accompanies the manual, and the "
      r"engine was driven from those numbers directly:")
    a(r"\begin{center}\begin{tabular}{lp{0.6\textwidth}}\toprule Item & Value \\ \midrule")
    a(r"Source file & \texttt{%s} \\" % brk(name))
    a(r"Units & %s (%s) \\" % (units, si[0]))
    a(r"Failure direction & %s%s \\" % (
        entry.get("direction", "--"),
        r" (overrides the geometric guess)"
        if str(entry.get("direction_source", "")).startswith("model (overrides") else ""))
    if v.get("support_application"):
        a(r"Support force application & %s \\" % ", ".join(v["support_application"]))
    if entry.get("n_materials"):
        a(r"Materials & %d \\" % entry["n_materials"])
    if entry.get("n_cells"):
        a(r"Mesh cells (material regions) & %d \\" % entry["n_cells"])
    a(r"Slices (as published) & %d \\" % entry.get("slices", 0))
    if entry.get("seismic"):
        a(r"Seismic coefficient $k_h$ & %.3f \\" % entry["seismic"])
    else:
        a(r"Seismic coefficient & none \\")
    g = entry.get("grid")
    if g and g.get("search") in ("block", "path"):
        a(r"Non-circular search & %s search, %d surfaces%s \\" %
          (g["search"], g.get("surfaces", 0),
           ", Monte-Carlo optimisation" if g.get("optimize_in_model") else ""))
        g = None
    if g and g.get("search") == "slope search":
        a(r"Circular search & Slope Search, %d random surfaces (seed %d) \\" %
          (g.get("samples", 0), g.get("seed", 0)))
        g = None
    if g and g.get("box") is None:
        g = None
    if g:
        a(r"Centre grid & $x\in[%.3f,%.3f]$, $y\in[%.3f,%.3f]$ "
          r"\\" %
          (g["box"][0], g["box"][2], g["box"][1], g["box"][3]))
        a(r"Grid intervals & $%d\times%d$, %s \\" %
          (g["nx"], g["ny"], radii_text(g)))
    if entry.get("specified_noncircular"):
        for c in entry["specified_noncircular"]:
            pts = c.get("surface") or []
            if pts:
                a(r"Specified non-circular surface & %d points, from (%.2f, %.2f) to (%.2f, %.2f) \\" %
                  (len(pts), pts[0][0], pts[0][1], pts[-1][0], pts[-1][1]))
    if entry.get("specified"):
        for c in entry["specified"]:
            a(r"Specified circle & centre (%.3f, %.3f), $R=%.3f$ \\" %
              (c["center"][0], c["center"][1], c["radius"]))
    a(r"\bottomrule\end{tabular}\end{center}")
    a(r"\noindent The material regions come from the model's triangulation: each "
      r"triangle is one region, so the stratigraphy is reproduced exactly as "
      r"published rather than approximately.")
    a("")

    # ---- 3. results
    if fig_path is not None and fig_path.exists():
        a(r"\begin{figure}[H]\centering")
        a(r"\includegraphics[width=\textwidth]{%s}" % fig_path.relative_to(OUT).as_posix())
        a(r"\caption{The published model of Verification Problem \#%d: the material regions are those of the model's own mesh;  the governing slip surface found by brink is drawn with its slice discretisation.  A water table, tension crack or reinforcement element appears where the model has one.}" % pid)
        a(r"\end{figure}")
        a("")
    a(r"\section{Results}")
    if v:
        gs = entry.get("grid") or {}
        if gs.get("search") in ("block", "path"):
            a(r"The critical non-circular surface of each method was located by a %s "
              r"search over %d surfaces (each method its own minimum; Spencer and GLE "
              r"on the surfaces within 25\,\%% of the Janbu minimum)%s." %
              (gs["search"], gs.get("surfaces", 0),
               ", followed by Monte-Carlo optimisation" if gs.get("optimize_in_model") else ""))
        elif g:
            a(r"The critical circle was located by running the model's own centre grid "
              r"and keeping the Bishop minimum; the search examined %d circles of which "
              r"%d were admissible." % (g["attempted"], g["valid"]))
        elif entry.get("specified_noncircular"):
            a(r"Each stated non-circular surface was evaluated directly, with no search.")
        else:
            a(r"Each stated circle was evaluated directly, with no search.")
        a("")
        rd = entry.get("rapid_drawdown")
        if rd:
            from brink.drawdown import RDD_NAMES
            a(r"\paragraph{Rapid drawdown.}  %s procedure (model file), staged as in "
              r"\texttt{brink/drawdown.py}: stage 1 before drawdown (water table, "
              r"effective strengths) gives each slice's consolidation stresses; stage 2 "
              r"after drawdown (drawdown line) uses undrained strengths, as a cohesion "
              r"with $\phi = 0$, on the bases in the undrained materials (%s)%s.  Each "
              r"method runs its own stages; Fellenius and Janbu corrected are not run." %
              (RDD_NAMES.get(rd["method"], rd["method"]),
               tex_escape(", ".join(rd["undrained"])),
               "; stage 3 replaces them by the drained strength where that is lower"
               if rd["method"] == "dww" else ""))
            a("")
        a(r"\begin{center}\begin{tabular}{lcccl}\toprule")
        a(r"Method & Published & brink & $\Delta$ & Verdict \\ \midrule")
        for key, label in METHODS:
            ours = v.get(key)
            pub = published.get(key if key != "fellenius" else "ordinary")
            if key in FORCE_NAMES and ours is None and pub is None:
                continue          # force methods: only where run or published
            ok, d = verdict(ours, pub)
            mark = r"\pass" if ok == "pass" else (r"\flag" if ok == "flag" else
                                                 "n/s" if ok == "n/s" else "--")
            a(r"%s & %s & %s & %s & %s \\" % (
                label, fmt(pub, 3), fmt_fs(ours),("%+.4f" % d) if d is not None else "--", mark))
        a(r"\bottomrule\end{tabular}\end{center}")
        a("")
        if ns:
            sec = published.get("_surface_sec") or published.get("_sec") or ""
            a(r"\noindent\textbf{Not a like-for-like comparison:} %s%s.  The "
              r"differences are printed for information and marked n/s; they are not "
              r"verdicts, and the problem is neither verified nor failed by them." %
              (ns, (" (manual " + tex_escape(sec) + ")") if sec else ""))
            a("")
        a(r"\noindent Acceptance: $|\Delta| \le \max(0.005,\ 0.5\%\ \text{of the published "
          r"value})$.  The manual prints three decimals, so 0.001 is its own resolution.  "
          r"\textit{Rejected} means the solver returned no admissible value (not "
          r"converged, $F \le 0$, non-finite, or collapsed onto the trivial root "
          r"$F = 0$); no comparison is made for it.")
        if best and best.get("critical_by_method") and "surface" in best:
            a(r"Each method's value is that method's own minimum over the search.  "
              r"Critical non-circular surfaces (vertices $x$, $y$):")
            a(r"\begin{center}\small\begin{tabular}{lp{0.75\textwidth}}\toprule")
            a(r"Method & Vertices \\ \midrule")
            for key, label in METHODS:
                cm = best["critical_by_method"].get(key)
                if cm and cm.get("surface"):
                    a(r"%s & %s \\" % (label, ", ".join(
                        "(%.2f, %.2f)" % (p_[0], p_[1]) for p_ in cm["surface"])))
            a(r"\bottomrule\end{tabular}\end{center}")
        elif best and best.get("critical_by_method"):
            a(r"Each method's value is that method's own minimum over the search "
              r"(the global minimum surface of each method need not be the same "
              r"circle).  Critical circles, %d slices:" % v.get("n_slices", 0))
            a(r"\begin{center}\small\begin{tabular}{lrrr}\toprule")
            a(r"Method & $x_c$ & $y_c$ & $R$ \\ \midrule")
            for key, label in METHODS:
                cm = best["critical_by_method"].get(key)
                if cm:
                    a(r"%s & %.3f & %.3f & %.3f \\" % (label, cm["center"][0],
                                                       cm["center"][1], cm["radius"]))
            a(r"\bottomrule\end{tabular}\end{center}")
            g_ = entry.get("grid") or {}
            if g_.get("mp_screen") is not None:
                a(r"\noindent Spencer and GLE were evaluated on the %d circles whose "
                  r"Bishop factor of safety is within %.0f\,\%% of the Bishop "
                  r"minimum; the other methods on every circle." %
                  (g_.get("mp_circles", 0), 100 * g_["mp_screen"]))
        elif best and "center" in best:
            a(r"The governing circle found is centre (%.3f, %.3f), $R = %.3f$~%s, "
              r"evaluated with %d slices." %
              (best["center"][0], best["center"][1], best["radius"], si[2],
               v.get("n_slices", 0)))
        elif best and "surface" in best:
            a(r"The governing surface is the specified non-circular surface with "
              r"%d points, evaluated with %d slices." %
              (len(best["surface"]), v.get("n_slices", 0)))
    elif entry.get("status") == "no_valid_surface":
        a(r"\textbf{No admissible slip surface was found.}  The model was analysed, "
          r"but no trial surface gave a converged, positive factor of safety, so no "
          r"value is reported.")
        a(status_breakdown(entry))
    else:
        a(r"\nay.  " + ", ".join(REASON_TEXT.get(r, r) for r in entry.get("reasons", [])) + ".")
    if v:
        a(status_notes(v))
    a("")

    # ---- 4. what was and was not verified
    a(r"\section{What was verified, and what was not}")
    a(r"\begin{itemize}[leftmargin=1.5em]")
    if v:
        a(r"\item The geometry, material strengths and unit weights are the published "
          r"model's own numbers, not a reconstruction.")
        if v.get("bishop") is not None:
            if best and best.get("critical_by_method"):
                a(r"\item Each limit-equilibrium method was searched for its own "
                  r"critical circle over the same trial circles; the published "
                  r"methods are compared above.")
            else:
                a(r"\item All five limit-equilibrium methods were evaluated on the "
                  r"same circle; the published methods are compared above.")
        else:
            a(r"\item The surface is non-circular, so only the force-equilibrium "
              r"method (Janbu simplified and corrected) is reported; the moment "
              r"methods need a centre or the general moment arms.")
        if g:
            a(r"\item The search reproduced the manual's own protocol "
              r"($%d\times%d$ centre intervals, %s)." %
              (g["nx"], g["ny"], radii_text(g)))
        a(r"\item The engine's search radius rule is documented but is not Slide's "
          r"(proprietary) rule, so the located circle can differ slightly from the "
          r"manual's; the published-critical-circle column of the earlier reports in "
          r"this series is the check that removes search from the comparison.")
    else:
        a(r"\item Not modelled: " + ", ".join(REASON_TEXT.get(r, r) for r in entry.get("reasons", [])) + ".")
        a(r"\item The engine reports no number rather than an approximation.")
    a(r"\item This is verification against a published benchmark, not validation "
      r"against observed failure, and not a certification for design use.")
    a(r"\end{itemize}")
    a("")

    # ---- other variants of the same problem
    others = [c for c in cands if c is not entry]
    if others:
        a(r"\section{Other model files supplied for this problem}")
        a(r"\begin{center}\begin{tabular}{p{0.5\textwidth}lp{0.25\textwidth}}\toprule"
          r" File & Status & Note \\ \midrule")
        for c in others:
            st = str(c.get("status")).replace("_", " ")
            note = ""
            if st == "skipped":
                note = ", ".join(REASON_TEXT.get(r, r) for r in c.get("reasons", [])).replace("_", " ")
            elif st == "ok" and c.get("best") and c["best"].get("values"):
                vv = c["best"]["values"]
                if vv.get("bishop") is not None:
                    note = "Bishop %s (analysed)" % fmt_fs(vv["bishop"])
                elif vv.get("janbu") is not None:
                    note = "Janbu %s (analysed, non-circular)" % fmt_fs(vv["janbu"])
                else:
                    note = "analysed"
            a(r"\texttt{%s} & %s & %s \\" % (brk(tex_escape(c["file"])), st, note))
        a(r"\bottomrule\end{tabular}\end{center}")
        a("")

    # ---- provenance
    a(r"\section{Provenance}")
    a(r"The published model file is Rocscience's material and is not redistributed "
      r"with brink.  It was read at run time; only the numerical inputs it "
      r"contains were used, and the analysis was performed by brink's own code.  "
      r"See the project's \texttt{AGENTS.md} for the provenance rules.")
    a("")
    a(r"\begin{thebibliography}{9}")
    a(r"\bibitem{roc} Rocscience Inc.  \emph{Slide2 Slope Stability Verification Manual}. "
      r"Rocscience Inc., Toronto, 2022.  \S%d." % pid)
    a(r"\bibitem{bishop} Bishop, A.W.  The use of the slip circle in the stability analysis "
      r"of slopes. \emph{G\'eotechnique} 5(1), 7--17, 1955.")
    a(r"\bibitem{spencer} Spencer, E.  A method of analysis of the stability of embankments "
      r"assuming parallel inter-slice forces. \emph{G\'eotechnique} 17(1), 11--26, 1967.")
    a(r"\bibitem{mp} Morgenstern, N.R. \& Price, V.E.  The analysis of the stability of "
      r"general slip surfaces. \emph{G\'eotechnique} 15(1), 79--93, 1965.")
    a(r"\bibitem{janbu} Janbu, N.  Slope stability computations.  In \emph{Embankment-Dam "
      r"Engineering, Casagrande Volume}, Wiley, New York, 47--86, 1973.")
    a(r"\end{thebibliography}")
    a(r"\end{document}")
    return "\n".join(L)


# ---------------------------------------------------------------------------
def subtitles() -> dict[int, str]:
    """Problem subtitle (the manual's one-line descriptor) per problem number."""
    txt = (ROOT / "results" / "manual_headings.txt")
    out = {}
    if txt.exists():
        for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
            if "\t" in line:
                n, s = line.split("\t", 1)
                try:
                    out[int(n)] = s.strip()
                except ValueError:
                    pass
    return out


def make_problem_figure(pid, entry, models_dir, figs_dir, subtitle):
    """Draw the model figure for one problem; return its path (or None)."""
    try:
        from brink.slim import read_slim
        from brink.slimmodel import UnsupportedModel, build_ground
        from verification.figures import make_figure
    except Exception as exc:  # noqa: BLE001
        print(f"  ! figures module unavailable: {exc}")
        return None
    src = Path(models_dir) / entry["file"]
    # a scenario of a .slmd file has a virtual name ("... [model - scenario].slmd",
    # brink.slim); read_slim opens it from the real file (until 15 Dec 2026 the
    # existence check below skipped #103-#109, which therefore had no figure)
    real = re.sub(r" \[[^\[\]]+\]\.slmd$", ".slmd", str(src))
    if not Path(real).exists():
        print(f"  ! no figure for #{pid}: model file not found ({src.name})")
        return None
    try:
        model = read_slim(str(src))
    except Exception as exc:  # noqa: BLE001
        print(f"  ! no figure for #{pid}: {type(exc).__name__}: {exc}")
        return None
    try:
        ground = build_ground(model)
    except Exception:  # noqa: BLE001
        ground = None      # the figure falls back to the raw mesh
    out = figs_dir / ("vp%03d.pdf" % pid)
    try:
        make_figure(model, ground, entry, out,
                    "Problem #%d: %s" % (pid, subtitle))
        return out
    except Exception as exc:  # noqa: BLE001
        print(f"  ! no figure for #{pid}: {type(exc).__name__}: {exc}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=os.environ.get(
        "BRINK_VERIFICATION_MODELS",
        str(Path(__file__).resolve().parents[2] / "Slope Stability Verification")))
    args = ap.parse_args()
    batch = json.loads(RES.read_text())
    published = {int(k): norm_pub(v) for k, v in json.loads(PUB.read_text()).items()} \
        if PUB.exists() else {}
    # Values that live in a multi-case table are keyed by model file, because the
    # file identifies the case (dry / ru / water table, per layer, per angle).
    by_file = {}
    if PUBFILE.exists():
        # entries keep their "_" keys (_sec, _surface); methods are looked up by name
        by_file = {k: norm_pub(v) for k, v in json.loads(PUBFILE.read_text()).items()
                   if not k.startswith("_")}
    subs = subtitles()

    by_problem: dict[int, list[dict]] = defaultdict(list)
    for r in batch:
        pid = problem_of(r["file"])
        if pid is not None:
            by_problem.setdefault(pid, []).append(r)

    OUT.mkdir(parents=True, exist_ok=True)
    FIGS = ROOT / "report" / "figs" / "problems"
    FIGS.mkdir(parents=True, exist_ok=True)
    models_dir = Path(args.models)
    index_rows = []
    written = 0
    for pid in sorted(by_problem):
        cands = by_problem[pid]

        def _pub_of(c, pid=pid):
            return by_file.get(c["file"].replace("slope stability ", "")) or published.get(pid, {})
        entry = pick_primary(cands, comparable=lambda c: surface_mismatch(c, _pub_of(c)) is None)
        if entry is None:
            # nothing analysed: report the first skip reason
            entry = sorted(cands, key=lambda c: (c.get("status") != "skipped", c["file"]))[0]
        sub = subs.get(pid, "Slide verification problem %d" % pid)
        fig = make_problem_figure(pid, entry, models_dir, FIGS, sub)
        key = entry["file"].replace("slope stability ", "")
        pub_use = by_file.get(key) or published.get(pid, {})
        tex = build_report(pid, entry, pub_use, sub, cands, fig)
        (OUT / f"vp{pid:03d}.tex").write_text(tex, encoding="utf-8")
        written += 1
        st = entry.get("status")
        if st == "ok" and entry.get("best") and entry["best"].get("values"):
            v = entry["best"]["values"]
            key = entry["file"].replace("slope stability ", "")
            pu = by_file.get(key) or published.get(pid, {})
            # Headline method: the first (Bishop, Spencer, GLE, Janbu corrected)
            # with both an admissible brink value and a published value.
            # (Until 28 Nov 2026 the ledger always showed Bishop, or Janbu when
            # Bishop was absent, and printed "--" whenever the manual publishes
            # only Spencer/GLE, although both values existed.)
            names = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE",
                     "janbu": "Janbu corr.", "janbu_simpl": "Janbu simpl.", **FORCE_NAMES}
            order = ("bishop", "spencer", "gle", "janbu", "janbu_simpl") + tuple(FORCE_NAMES)
            m_ = next((m for m in order if sane(v.get(m)) and pu.get(m) is not None), None)
            if m_ is None:
                # no method has both: show the published value anyway (the
                # brink value of that method is then missing, "n/c")
                m_ = next((m for m in order if pu.get(m) is not None), None)
            if m_ is None:
                m_ = next((m for m in order if sane(v.get(m))), "bishop")
            meth = names[m_]
            b, p = v.get(m_), pu.get(m_)
            if p is None and (published.get(pid, {}).get("_ledger") or {}).get("label"):
                # nothing comparable published (e.g. #37: a required force)
                meth = published[pid]["_ledger"]["label"]
                b = None
            ok, _ = verdict(b, p)
            if surface_mismatch(entry, pu) and p is not None:
                ok = "n/s"           # published on another surface type: not compared
            if not any(sane(v.get(m)) for m in order):
                st = "rejected"      # analysed, but no admissible factor of safety
            elif not sane(b) and p is not None:
                ok = "n/c"           # published method has no admissible value here
            index_rows.append((pid, st, meth, b, p, ok))
        else:
            key = entry["file"].replace("slope stability ", "")
            lab, val = headline_published(by_file.get(key) or published.get(pid, {}))
            index_rows.append((pid, st, lab, None, val, "--"))

    # ---- ledger (a table fragment, included by report/overview.tex)
    a = [r"% generated by verification/make_reports.py -- do not edit by hand",
         r"{\small\setlength{\tabcolsep}{5pt}"
         r"\begin{longtable}{rllrrll}\toprule",
         r"Problem & Status & Method & brink & Published & Verdict & Report \\ \midrule",
         r"\endhead",
         r"\bottomrule\endfoot"]
    # Every problem of the manual gets a row, also those with no readable
    # model file (until 27 Nov 2026 they were silently absent from the ledger).
    # Short labels keep the table narrow; the note below the table explains them.
    no_file = {}
    for pid in sorted(set(subs) - set(by_problem)):
        slmd = [f for f in models_dir.glob("*.slmd")
                if re.search(r"#%03d\b" % pid, f.name)]
        no_file[pid] = r"not read$^1$" if slmd else r"no file$^2$"
        lab, val = headline_published(published.get(pid, {}))
        index_rows.append((pid, no_file[pid], lab, None, val, "--"))
    index_rows.sort(key=lambda r: r[0])
    for pid, st, meth, b, p, ok in index_rows:
        mark = (r"\textcolor{okg}{pass}" if ok == "pass" else
                r"\textcolor{warn}{flag}" if ok == "flag" else
                r"n/c$^3$" if ok == "n/c" else
                r"n/s$^4$" if ok == "n/s" else "--")
        link = "--" if pid in no_file else r"\href{vp%03d.pdf}{\texttt{vp%03d}}" % (pid, pid)
        a.append(r"%d & %s & %s & %s & %s & %s & %s \\" % (
            pid, str(st).replace("_", " "), meth, fmt_fs(b),
            "--" if p is None else f"{p:.3f}", mark, link))
    a.append(r"\end{longtable}}")
    a.append(r"\noindent{\small $^1$\,The model file is in Slide's \texttt{.slmd} "
             r"multi-scenario format and could not be read.  "
             r"$^2$\,No model file was supplied with the manual.  "
             r"$^3$\,Not compared: brink has no admissible value for the "
             r"method the manual publishes (e.g.\ no Spencer root, or Spencer/GLE "
             r"on a non-circular surface, not implemented); the problem's report "
             r"gives the values it does have.  "
             r"$^4$\,Not compared: the manual's value is for a non-circular or "
             r"composite surface and brink analysed plain circles, or the pore "
             r"pressures come from rift's seepage solution of a model that uses "
             r"Slide's undocumented ``Simple'' conductivity function; the "
             r"difference would measure that, not the engine.  "
             r"\emph{skipped}: the model needs a feature that is not implemented; "
             r"the problem's report gives the reason.  "
             r"FoS values are dimensionless.}")
    (OUT / "tables" / "ledger.tex").write_text("\n".join(a) + "\n", encoding="utf-8")
    print(f"wrote {written} per-problem reports to {OUT} + tables/ledger.tex")
    n_ok = sum(1 for r in index_rows if r[1] == "ok")
    n_rej = sum(1 for r in index_rows if r[1] == "rejected")
    n_pass = sum(1 for r in index_rows if r[5] == "pass")
    n_flag = sum(1 for r in index_rows if r[5] == "flag")
    n_ns = sum(1 for r in index_rows if r[5] == "n/s")
    print(f"problems in batch: {len(index_rows)}, analysed ok: {n_ok}, rejected: {n_rej}, "
          f"pass: {n_pass}, flag: {n_flag}, other surface type: {n_ns}")


if __name__ == "__main__":
    main()
