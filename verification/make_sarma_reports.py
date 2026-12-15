"""Standalone verification reports for the Slide2 Sarma Method manual.

    python verification/make_sarma_reports.py [--dir <folder with the sarma .slim files>]
                                              [--no-rerun]

One report per Sarma model file (11 files, 9 problems):
``report/sarma_NN.tex`` with the model figure ``report/figs/sarma/sarma_NN.pdf``.
Files: sarma_01a / sarma_01b (#001 part 1 / part 2), sarma_04 (#004 drained),
sarma_04w (#004 with water table), otherwise sarma_NN.

The numbers come from ``results/sarma/check.json`` (written by
``verification/sarma_check.py``); they are the numbers of
``report/tables/sarma.tex`` (``verification/sarma_table.py``: same published
values, same acceptance rule, same choice of brink's end-to-end value).  Unless
``--no-rerun`` is given, every file is recomputed with ``sarma_check.check``
and the largest difference from check.json is stated in the report: the
report never shows a recomputed number in place of the tabulated one.

The figure draws the model (material regions, ground surface, water table),
Slide's critical slip surface and the interslice boundaries of Slide's solved
wedges (or slices); where brink optimises the angles itself
(``sarma.optimise_angles``, the same call as sarma_check.py), brink's
boundaries are drawn too.

The Slide model files are Rocscience's material and are not in the repository.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Polygon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

import sarma_check as sc  # noqa: E402
from sarma_table import PUBLISHED, fmt, passes, pct  # noqa: E402
from brink import sarma  # noqa: E402
from brink.slim import read_slim  # noqa: E402
from brink.slimmodel import build_ground  # noqa: E402

REPORT = ROOT / "report"
FIGS = REPORT / "figs" / "sarma"
PALETTE = ["#e8c520", "#2fa06a", "#e8622a", "#6b8fbf", "#b07fc4",
           "#7fbf7f", "#d98b8b", "#8f8f8f", "#c9b458", "#4fa3a3"]

# file -> (report id, manual section, manual title, paraphrased description).
# Descriptions are short summaries in this project's own words of the
# introduction of each problem in the manual (Rocscience 2016).
PROBLEMS = {
    "slope stability sarma #001 part 1.slim": (
        "01a", 1, "Slope, two materials, weak layer",
        "A dry slope with a weak layer near its base, after Baker (1980) who took it "
        "from Fredlund and Krahn (1977).  Slide searches the critical non-vertical-slice "
        "mechanism with a block search along a polyline in the weak layer.  This file is "
        "the mechanism with three wedges (``part 1'')."),
    "slope stability sarma #001 part 2.slim": (
        "01b", 1, "Slope, two materials, weak layer",
        "The slope of part 1 (Baker 1980; Fredlund and Krahn 1977) with a finer mechanism. "
        " The manual speaks of seven slices; the solved model file has eight wedges."),
    "slope stability sarma #002.slim": (
        "02", 2, "Slope, homogeneous",
        "A homogeneous slope studied by Zienkiewicz et al.\\ (1975) and Donald and Giam "
        "(1975).  Slide finds the critical mechanism with six non-vertical slices by its "
        "Cuckoo search.  The manual also reports a seven-slice mechanism (1.109), for which "
        "no model file was supplied; it is not checked here."),
    "slope stability sarma #003.slim": (
        "03", 3, "Slope, four materials, water table",
        "Spoil dumped in an open-pit coal mine (Bowen Basin, Queensland) on rock, with a "
        "water table.  The manual analyses two specified failure surfaces; this model file "
        "holds surface~2 (published 1.508).  Surface~1 (1.149) has no model file here."),
    "slope stability sarma #004.slim": (
        "04", 4, "Pile, two materials, weak layer, water table",
        "A spoil pile on a weak, inclined sheared floor, a failure mode of strip coal "
        "mining (Coulthard 1979; Hoek 1987), with two wedges.  This file is the drained "
        "case."),
    "slope stability sarma #004 with watertable.slim": (
        "04w", 4, "Pile, two materials, weak layer, water table",
        "The spoil pile of the drained case (Coulthard 1979; Hoek 1987) with a water table "
        "(saturated pile), two wedges."),
    "slope stability sarma #005.slim": (
        "05", 5, "Slope, homogeneous material, water table",
        "A slope of a large open-pit coal mine: soft tuff over a thin coal seam along which "
        "an existing failure slides, with a high water table recharged by a reservoir near "
        "the crest (Hoek 1987).  Nine wedges with interslice angles and strengths given by "
        "the user."),
    "slope stability sarma #006.slim": (
        "06", 6, "Slope, homogeneous material, water table",
        "A partly submerged rockfill slope (Hoek 1987).  Hoek's critical surface is "
        "analysed with eight slices whose interslice boundaries are given by the user as "
        "vertical (90 degrees), with user-defined interslice strengths."),
    "slope stability sarma #007.slim": (
        "07", 7, "Slope, three materials",
        "A slope of a sand layer over two clay layers (Matthews, Farook and Helm 2014). "
        " Slide finds the critical circular surface with the non-vertical Sarma method; the "
        "manual gives its centre as (39.88, 33.63)."),
    "slope stability sarma #008.slim": (
        "08", 8, "Slope, three materials, water table",
        "A dam-site slope in the wet season: two soil layers over bedrock with a water "
        "table (Prasad 2006).  Slide finds the critical circle with Sarma's vertical-slice "
        "method."),
    "slope stability sarma #009.slim": (
        "09", 9, "Slope, two materials, weak layer, water table",
        "The slope of Fredlund and Krahn (1977) with a weak layer and a water table, in "
        "imperial units.  Slide finds the critical circle with Sarma's vertical-slice "
        "method."),
}


# ------------------------------------------------------------------ helpers
def tex(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("#", r"\#").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&"))


def units(model) -> dict:
    if model.metric:
        return {"len": "m", "c": "kPa", "g": "kN/m$^3$", "W": "kN/m"}
    return {"len": "ft", "c": "psf", "g": "pcf", "W": "lb/ft"}


def slide_geometry(path: Path, res: dict):
    sl = res["slices"]
    base = np.column_stack([sl[:, 0], sl[:, 3]])
    tops = np.column_stack([sl[:, 1], sl[:, 2]])
    o = np.argsort(base[:, 0])
    return base[o], tops[o]


def end_to_end(r: dict) -> tuple:
    """brink's end-to-end value, the rule of sarma_table.py."""
    g = dict(r.get("global", {}))
    s0 = r.get("initial", {})
    o = r.get("optimised", {})
    if "brink_slices_uniform" in r and r["brink_slices_uniform"].get("brink_fs"):
        return r["brink_slices_uniform"]["brink_fs"], "brink's own slicing of Slide's slip surface"
    if o.get("brink_fs") is not None:
        return o["brink_fs"], "brink's own angle optimisation on Slide's slip surface"
    if s0.get("brink_fs") is not None:
        return s0["brink_fs"], "Slide's wedges (angles fixed by the input)"
    if g.get("brink_fs") is not None:
        return g["brink_fs"], "Slide's wedges"
    return None, ""


def max_diff(a, b, path="") -> tuple[float, str]:
    """Largest relative difference between two nested records (numbers only,
    run times ignored)."""
    worst, where = 0.0, ""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k == "seconds":
                continue
            if k not in a or k not in b:
                if isinstance(a.get(k, b.get(k)), (int, float, dict)):
                    return math.inf, f"{path}/{k} missing"
                continue
            d, w = max_diff(a[k], b[k], f"{path}/{k}")
            if d > worst:
                worst, where = d, w
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) \
            and not isinstance(a, bool):
        d = abs(a - b) / max(abs(b), 1e-12)
        if abs(a - b) < 1e-12:
            d = 0.0
        return d, path
    return worst, where


# ------------------------------------------------------------------ figure
def draw(path: Path, model, ground, res: dict, rec: dict, out: Path, title: str) -> dict:
    """Model figure; returns what was drawn (for the caption)."""
    u = units(model)
    names = [n for n in model.materials if any(r.material.name == n for r in ground.regions)]
    col = {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    for reg in ground.regions:
        ax.add_patch(Polygon(reg.polygon, closed=True, facecolor=col[reg.material.name],
                             edgecolor=col[reg.material.name], lw=0.3, zorder=1))
    s = ground.surface
    ax.plot(s[:, 0], s[:, 1], color="k", lw=1.4, zorder=4)
    handles = [Patch(facecolor=col[n], label=f"{n}: $c$ = {model.materials[n].c:g} {u['c']}, "
                     f"$\\phi$ = {model.materials[n].phi:g}$^\\circ$, "
                     f"$\\gamma$ = {model.materials[n].gamma:g} {u['g']}") for n in names]
    if ground.phreatic is not None:
        ax.plot(*ground.phreatic.T, color="#1f5fa8", lw=1.2, ls="--", zorder=5)
        handles.append(Line2D([], [], color="#1f5fa8", ls="--", lw=1.2, label="water table"))
    base, tops = slide_geometry(path, res)
    ax.plot(*base.T, color="#c0392b", lw=2.0, zorder=8)
    handles.append(Line2D([], [], color="#c0392b", lw=2.0, label="Slide's critical slip surface"))
    drawn = {"brink": False}
    vertical = "slide_slices_uniform" in rec
    if vertical:
        for j in range(len(base)):
            ax.plot([base[j, 0], tops[j, 0]], [base[j, 1], tops[j, 1]], color="#7b3294",
                    lw=0.6, zorder=6)
        handles.append(Line2D([], [], color="#7b3294", lw=0.6,
                              label=f"Slide's {len(base) - 1} vertical slices"))
    else:
        A = sarma.build_wedges(ground, base, tops=tops).A
        for j in range(1, len(base) - 1):
            ax.plot([base[j, 0], A[j, 0]], [base[j, 1], A[j, 1]], color="#7b3294", lw=1.8,
                    alpha=0.8, zorder=6)
        handles.append(Line2D([], [], color="#7b3294", lw=1.8,
                              label=f"Slide's wedge boundaries ({len(base) - 1} wedges)"))
        if "optimised" in rec:
            n = len(base) - 1
            ang = sc.surface_angles(model)
            fixed = [False] * (n + 1)
            if ang is not None and len(ang) == n + 1:
                fixed = [False] + [ang[j] >= 0 for j in range(1, n)] + [False]
            start = sarma.bisector_tops(ground, base)
            for j in range(1, n):
                if fixed[j]:
                    a = np.radians(ang[j])
                    start[j] = base[j] + 1000.0 * np.array([np.cos(a), np.sin(a)])
            ss = None
            pv = sc.surface_strengths(model)
            if pv is not None and len(pv) == n + 1:
                ss = pv
            elif sc.key(model, "sarma_interslice") == 1:
                ss = [(sc.key(model, "sarma_cohesion"), sc.key(model, "sarma_phi"))] * (n + 1)
            wd_o, r_o, _ = sarma.optimise_angles(ground, base, tops=start, side_strength=ss,
                                                 fixed=fixed)
            for j in range(1, n):
                ax.plot([base[j, 0], wd_o.A[j, 0]], [base[j, 1], wd_o.A[j, 1]], color="k",
                        lw=0.8, ls=(0, (3, 1.5)), zorder=7)
            handles.append(Line2D([], [], color="k", lw=0.8, ls=(0, (3, 1.5)),
                                  label="brink's optimised boundaries"))
            drawn["brink"] = True
            drawn["brink_fs_figure"] = r_o.factor_of_safety
    allx = np.concatenate([r.polygon[:, 0] for r in ground.regions])
    ally = np.concatenate([r.polygon[:, 1] for r in ground.regions])
    dx, dy = np.ptp(allx), np.ptp(ally)
    ax.set_xlim(allx.min() - 0.02 * dx, allx.max() + 0.02 * dx)
    ax.set_ylim(ally.min() - 0.04 * dy, ally.max() + 0.06 * dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(f"x ({u['len']})", fontsize=8)
    ax.set_ylabel(f"y ({u['len']})", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.18, lw=0.4)
    ax.set_title(title, fontsize=8.5)
    ax.legend(handles=handles, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0),
              frameon=False)
    fig.tight_layout(pad=0.4)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return drawn


# ------------------------------------------------------------------ report
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usepackage{lmodern}\usepackage{microtype}\usepackage{amsmath}\usepackage{booktabs}
\usepackage{array}\usepackage{graphicx}\usepackage{float}\usepackage{enumitem}\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=black,urlcolor=blue!45!black]{hyperref}
\usepackage{fancyhdr}\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small brink verification report SARMA-%(rid)s}
\fancyhead[R]{\small\thepage}\renewcommand{\headrulewidth}{0.4pt}
\definecolor{okg}{RGB}{0,115,60}\definecolor{warn}{RGB}{165,100,0}
\newcommand{\pass}{\textcolor{okg}{\textbf{pass}}}
\newcommand{\flag}{\textcolor{warn}{\textbf{flag}}}
"""


def warn_text(ws) -> str:
    return "; ".join(tex(w) for w in ws) if ws else "none"


def build(path: Path, rec: dict, rerun: dict | None, drawn: dict, model, ground) -> str:
    rid, sec, mtitle, desc = PROBLEMS[path.name]
    label, pub, src = PUBLISHED[path.name]
    u = units(model)
    res = sc.read_s01(path)
    vertical = "slide_slices_uniform" in rec
    f_end, how = end_to_end(rec)
    ok = f_end is not None and pub is not None and passes(f_end, pub)
    d_pub = 100 * (f_end - pub) / pub if f_end is not None else None
    verdict = r"\pass" if ok else r"\flag"
    solved = rec.get("slide_fs_global") if vertical else rec.get("global", {}).get("slide_fs")
    fname = tex(path.name)
    L = [PREAMBLE % {"rid": rid.upper()}]
    L.append(rf"""\title{{\textbf{{brink Verification Report SARMA-{rid.upper()}}}\\[4pt]
\large Sarma Verification Problem \#{sec}: {mtitle}\\[2pt]\normalsize model file \texttt{{{fname}}}}}
\author{{brink project}}\date{{\today}}
\begin{{document}}\maketitle\thispagestyle{{fancy}}\sloppy
""")
    method = ("Sarma's vertical-slice method (Sarma 1973; \\texttt{brink.sarma73}, uniform "
              "local factor of safety)" if vertical else
              "Sarma's method with non-vertical slices (Sarma 1979; \\texttt{brink.sarma})")
    L.append(r"\begin{abstract}\noindent")
    L.append(f"This report checks brink against Problem~\\#{sec} of the Slide Slope Stability "
             f"Verification Manual (Sarma Method)~\\cite{{roc}}, model file \\texttt{{{fname}}}. "
             f" Method: {method}.  The slip surface is Slide's own critical surface from the "
             f"solved model file; the search is not checked.  brink's end-to-end value is "
             f"{fmt(f_end)} against the published {fmt(pub, 3)} "
             f"($\\Delta = {pct(d_pub)}$\\%) --- {verdict}.  Slide's own value in the solved "
             f"file is {fmt(solved, 5)}.")
    L.append(r"\end{abstract}")

    # -- problem
    L.append(r"\section{The problem}")
    L.append(desc + f"  (Summary in this project's words of \\S{sec} of the manual~\\cite{{roc}}.)")
    L.append("")
    L.append(f"\\noindent Published factor of safety (manual, {tex(src).replace('``', '``')}, "
             f"column ``Slide Factor of Safety''): {fmt(pub, 3)}.  The manual's "
             f"``Reference Factor of Safety'' of other authors is not used, as in the "
             f"overview table.")

    # -- model
    nsl = rec.get("n_slices") if vertical else rec.get("n_wedges")
    ang_opt = sc.key(model, "sarma_slice_angle_option")
    rows = [("Source file", f"\\texttt{{{fname}}}"),
            ("Units", "metric (m, kPa, kN/m$^3$)" if model.metric else "imperial (ft, psf, pcf)"),
            ("Failure direction", tex(model.direction)),
            ("Slices", f"{nsl} {'vertical slices' if vertical else 'non-vertical wedges'}"),
            ("Interslice strength", tex(rec.get("interslice_strength", "--"))),
            ("Interslice angles", "vertical" if vertical else
             ("optimised by Slide" if ang_opt == 0 else "given in the input (user-defined)")),
            ("Water", "water table" if ground.phreatic is not None else "dry"),
            ("Unit weight of water", f"{model.gammaw:g} {u['g']}"),
            ("Seismic coefficient", "none" if not model.seismic else f"{model.seismic:g}"),
            ("Slide's critical surface", f"{len(res['slices'])} base points from "
             f"$x$ = {res['slices'][:, 0].min():.3f} to {res['slices'][:, 0].max():.3f} {u['len']}")]
    if res.get("circle") and vertical or (res.get("circle") and sec == 7):
        xc, yc, rr = res["circle"]
        rows.append(("Slide's critical circle", f"centre ({xc:.3f}, {yc:.3f}), radius {rr:.3f} {u['len']}"))
    L.append(r"\section{Model, as read from the solved model file}")
    L.append("The numerical inputs were read from the solved \\texttt{.slim} file that "
             "accompanies the manual; the slip surface and Slide's wedges (or slices) are "
             "those of the file's result block (critical surface).")
    L.append(r"\begin{center}\begin{tabular}{lp{0.6\textwidth}}\toprule Item & Value \\ \midrule")
    L += [f"{a} & {b} \\\\" for a, b in rows]
    L.append(r"\bottomrule\end{tabular}\end{center}")
    mats = [n for n in model.materials if any(r.material.name == n for r in ground.regions)]
    L.append(r"\begin{center}\begin{tabular}{lrrr}\toprule Material (file name) & "
             f"$c'$ ({u['c']}) & $\\phi'$ (deg) & $\\gamma$ ({u['g']}) \\\\ \\midrule")
    for n in mats:
        m = model.materials[n]
        L.append(f"{tex(n)} & {m.c:g} & {m.phi:g} & {m.gamma:g} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{center}")
    cap = ("The model of the file: material regions of the model's own mesh, ground "
           "surface" + (", water table" if ground.phreatic is not None else "") +
           ", Slide's critical slip surface (red) and the boundaries of Slide's " +
           ("vertical slices" if vertical else "solved wedges") + " (purple)")
    if drawn.get("brink"):
        cap += ("; dashed: the boundaries of brink's own angle optimisation on the same "
                "slip surface (\\texttt{sarma.optimise\\_angles})")
    cap += "."
    L.append(r"\begin{figure}[H]\centering")
    L.append(f"\\includegraphics[width=\\textwidth]{{figs/sarma/sarma_{rid}.pdf}}")
    L.append(f"\\caption{{{cap}}}\\end{{figure}}")

    # -- results
    L.append(r"\section{Results}")
    L.append(r"\begin{center}\begin{tabular}{p{0.47\textwidth}rrr}\toprule")
    L.append(r"Comparison & brink & Slide & $\Delta$ (\%) \\ \midrule")
    if vertical:
        for lab, k in (("brink on Slide's slices, uniform local FS (default)", "slide_slices_uniform"),
                       ("brink's own slicing of Slide's slip surface, uniform", "brink_slices_uniform"),
                       ("brink on Slide's slices, Sarma's eq.~26 (for comparison)", "slide_slices_1973"),
                       ("brink's own slicing, Sarma's eq.~26 (for comparison)", "brink_slices_1973")):
            o = rec.get(k, {})
            L.append(f"{lab} & {fmt(o.get('brink_fs'))} & {fmt(solved, 5)} & "
                     f"{pct(o.get('diff_pct'))} \\\\")
    else:
        s0 = rec.get("initial")
        if s0:
            L.append(f"Slide's starting wedges ({tex(s0.get('boundaries', ''))}) against Slide's "
                     f"FS of the starting wedges & {fmt(s0.get('brink_fs'))} & "
                     f"{fmt(s0.get('slide_fs'), 5)} & {pct(s0.get('diff_pct'))} \\\\")
        g = rec.get("global", {})
        L.append(f"Slide's optimised (final) wedges against Slide's global minimum & "
                 f"{fmt(g.get('brink_fs'))} & {fmt(g.get('slide_fs'), 5)} & "
                 f"{pct(g.get('diff_pct'))} \\\\")
        o = rec.get("optimised")
        if o:
            L.append(f"brink's own angle optimisation on Slide's slip surface against "
                     f"Slide's global minimum & {fmt(o.get('brink_fs'))} & "
                     f"{fmt(o.get('slide_fs_global'), 5)} & {pct(o.get('diff_pct'))} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{center}")
    L.append(r"\noindent These rows check the equations and the loads on exactly Slide's "
             r"geometry; they are not part of the acceptance rule below.")
    extra = []
    if vertical:
        if "weight_max_abs_diff_kN" in rec:
            extra.append(f"slice weights (brink against Slide's on Slide's slices): largest "
                         f"difference {rec['weight_max_abs_diff_kN']:.3g} {u['W']}, "
                         f"sum {100 * rec['weight_sum_rel_diff']:+.4f}\\%")
        lam = rec.get("slide_slices_uniform", {}).get("lambda")
        if lam is not None:
            extra.append(f"$\\lambda$ of the uniform shape on Slide's slices: {lam:.4f}")
        extra.append("warnings (uniform, Slide's slices): "
                     + warn_text(rec.get("slide_slices_uniform", {}).get("warnings")))
    else:
        s0 = rec.get("initial", {})
        if "weight_max_rel_diff" in s0:
            extra.append(f"wedge weights against Slide's on the starting wedges: largest "
                         f"relative difference {s0['weight_max_rel_diff']:.2g}")
        extra.append("solver status on Slide's final wedges: "
                     + tex(rec.get("global", {}).get("status", "--")) + "; warnings: "
                     + warn_text(rec.get("global", {}).get("warnings")))
        o = rec.get("optimised")
        if o:
            extra.append(f"brink's optimisation: {o['sweeps']} sweeps, {o['evaluations']} "
                         f"evaluations, starting FS {o['fs_start']:.4f}, "
                         f"{o['fixed_boundaries']} boundaries fixed by the input")
    if extra:
        L.append(r"\begin{itemize}[leftmargin=1.5em]")
        L += [f"\\item {e}" for e in extra]
        L.append(r"\end{itemize}")

    L.append(r"\subsection*{Against the published value}")
    L.append(r"\begin{center}\small\begin{tabular}{p{0.3\textwidth}rrrrl}\toprule")
    L.append(r"brink value used & brink & Published & Solved file & $\Delta_\mathrm{pub}$ (\%) & Verdict \\ \midrule")
    L.append(f"{how} & {fmt(f_end)} & {fmt(pub, 3)} & {fmt(solved, 5)} & {pct(d_pub)} & {verdict} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{center}")
    L.append(r"\noindent Acceptance: $|F_\mathrm{brink} - F_\mathrm{pub}| \le \max(0.005,\ "
             r"0.5\%\ \text{of}\ F_\mathrm{pub})$, the rule of the overview's Sarma table "
             r"(\texttt{verification/sarma\_table.py}).  brink's value is its own angle "
             r"optimisation where Slide optimised the angles, Slide's wedges where the input "
             r"fixes them and brink's own slicing for the vertical-slice method.")
    if sec == 7:
        L.append("")
        L.append(r"\noindent \emph{Why flagged}: the solved file's critical circle has the "
                 r"manual's centre (39.88, 33.63) but Slide's own FS on it is 1.1659, not the "
                 r"manual's 1.175.  brink reproduces the file (1.1659); the difference is "
                 r"between the manual and Slide's own solved file.")
    if sec == 9:
        L.append("")
        L.append(r"\noindent \emph{Why flagged}: Slide's solved file (1.45955) differs from "
                 r"the manual (1.438) by $+1.5$\%.  brink agrees with the solved file "
                 f"({pct(rec['brink_slices_uniform'].get('diff_pct'))}\\%); the difference is "
                 r"between the manual and Slide's own solved file.")
    if vertical:
        L.append("")
        L.append(r"\noindent How Slide determines the magnitude $\lambda$ of the "
                 r"vertical-slice interslice shear is not documented (open question 43 of the "
                 r"overview).  brink uses a uniform local factor of safety on the verticals "
                 r"(adopted as brink's default by the project owner on 8 December 2026).")

    # -- reproducibility
    L.append(r"\section{Source of the numbers and reproducibility}")
    L.append(r"The numbers above are those of \texttt{results/sarma/check.json}, written by "
             r"\texttt{verification/sarma\_check.py}; the overview's Table ``Sarma "
             r"verification'' (\texttt{report/tables/sarma.tex}) is generated from the same "
             r"file.")
    if rerun is not None:
        d, where = rerun["max_rel_diff"], rerun["where"]
        if d <= 1e-9:
            L.append(f"  When this report was generated the check was run again "
                     f"(\\texttt{{sarma\\_check.check}}): every number reproduced the stored one "
                     f"(largest relative difference {d:.1g}; run times ignored).")
        else:
            ch = "; ".join(f"\\texttt{{{tex(k)}}}: FS {fmt(o, 5)} stored, {fmt(n, 5)} now"
                           for k, o, n in rerun["changed"])
            L.append(f"  When this report was generated the check was run again "
                     f"(\\texttt{{sarma\\_check.check}}) and \\textbf{{did not reproduce every "
                     f"stored number}} (largest relative difference {d:.3g}, at "
                     f"\\texttt{{{tex(where)}}}): {ch}.  The report shows the stored numbers, "
                     f"which are those of the overview table; check.json was written on "
                     f"{rerun['stored_date']} and the cause of the change has not been "
                     f"investigated here.  The verdict against the published value is "
                     + ("unchanged" if rerun["verdict_same"] else "\\textbf{different}")
                     + " with the recomputed value.")
    else:
        L.append("  The check was not run again for this report (\\texttt{--no-rerun}).")
    if drawn.get("brink_fs_figure") is not None:
        L.append(f"  The dashed boundaries of the figure come from a fresh run of brink's angle "
                 f"optimisation (FS {drawn['brink_fs_figure']:.4f}).")

    # -- scope
    L.append(r"\section{What was verified and what was not}")
    L.append(r"\begin{itemize}[leftmargin=1.5em]")
    L.append(r"\item The geometry, strengths and unit weights are the model file's own numbers.")
    L.append(r"\item The slip surface is Slide's critical surface from the solved file.  "
             r"Searches with the Sarma method are not verified.")
    if not vertical and rec.get("optimised"):
        L.append(r"\item The interslice angles: brink's own optimisation on Slide's slip "
                 r"surface is compared, so the angle search is checked on this surface.")
    L.append(r"\item This is verification against a published benchmark, not validation "
             r"against observed failure and not a certification for design use.  brink is a "
             r"developing engineering tool and does not replace qualified engineering "
             r"judgement or independent review.")
    L.append(r"\end{itemize}")

    L.append(r"\section{Provenance}")
    L.append(r"The model file is Rocscience's material and is not redistributed with brink.  "
             r"It was read at run time; only its numerical inputs and Slide's solved critical "
             r"surface were used and the analysis was performed by brink's own code.  The "
             r"problem summary above is written in this project's own words.  Report generated "
             r"by \texttt{verification/make\_sarma\_reports.py}.")
    L.append(r"""\begin{thebibliography}{9}
\bibitem{roc} Rocscience Inc.  \emph{Slide Slope Stability Verification Manual (Sarma Method)}. Rocscience Inc., Toronto, 2016.""" + f"  \\S{sec}.")
    L.append(r"""\bibitem{s73} Sarma, S.K.  Stability analysis of embankments and slopes. \emph{G\'eotechnique} 23(3), 423--433, 1973.
\bibitem{s79} Sarma, S.K.  Stability analysis of embankments and slopes. \emph{Journal of the Geotechnical Engineering Division, ASCE} 105(GT12), 1511--1524, 1979.
\end{thebibliography}
\end{document}
""")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(sc.DEFAULT_DIR))
    ap.add_argument("--no-rerun", action="store_true")
    a = ap.parse_args()
    stored = {r["file"]: r for r in
              json.loads((ROOT / "results" / "sarma" / "check.json").read_text())}
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    for p in sorted(Path(a.dir).glob("*.slim")):
        if p.name not in PROBLEMS:
            print("skipped (unknown file):", p.name)
            continue
        rec = stored.get(p.name)
        if rec is None or "status" in rec and str(rec["status"]).startswith("error"):
            print("no stored result:", p.name)
            continue
        rid = PROBLEMS[p.name][0]
        model = read_slim(str(p))
        ground = build_ground(model)
        res = sc.read_s01(p)
        rerun = None
        if not a.no_rerun:
            new = sc.check(p)
            d, w = max_diff(new, rec)
            changed = [(k, rec[k].get("brink_fs"), new[k].get("brink_fs")) for k in rec
                       if isinstance(rec[k], dict) and k in new and max_diff(new[k], rec[k])[0] > 1e-9]
            f_old, f_new = end_to_end(rec)[0], end_to_end(new)[0]
            pub = PUBLISHED[p.name][1]
            import datetime
            stamp = datetime.date.fromtimestamp(
                (ROOT / "results" / "sarma" / "check.json").stat().st_mtime)
            rerun = {"max_rel_diff": d, "where": w, "changed": changed,
                     "stored_date": stamp.strftime("%-d %B %Y") if sys.platform != "win32"
                     else stamp.strftime("%#d %B %Y"),
                     "verdict_same": f_new is not None and passes(f_old, pub) == passes(f_new, pub)}
        drawn = draw(p, model, ground, res, rec, FIGS / f"sarma_{rid}.pdf",
                     f"Sarma #{PROBLEMS[p.name][1]}: {p.name}")
        texsrc = build(p, rec, rerun, drawn, model, ground)
        (REPORT / f"sarma_{rid}.tex").write_text(texsrc, encoding="utf-8")
        print(f"sarma_{rid}.tex", "rerun max rel diff:",
              None if rerun is None else f"{rerun['max_rel_diff']:.2e} {rerun['where']}",
              "figure brink F:", drawn.get("brink_fs_figure"), flush=True)


if __name__ == "__main__":
    main()
