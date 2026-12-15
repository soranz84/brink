"""Standalone verification reports for the Slide2 Groundwater Verification Manual.

    python verification/make_groundwater_reports.py [--dir <folder with the groundwater .slim files>]
                                                    [--only 006]

One report per problem (21 problems, 36 model files): ``report/groundwater_NNN.tex``,
with one section per model file (``_1``, ``_2``, ...) and one figure per file,
``report/figs/groundwater/gwNNN[_k].pdf``.

The seepage solver is rift's (``rift.seepage``); brink only reports it.  The
comparison numbers and verdicts are those of rift's
``verification/slide_groundwater/results.json`` (written by rift's
``verification/slide_groundwater/check.py``), the same file from which
``verification/groundwater_table.py`` writes the overview's table, with the
same classes (``groundwater_table.klass``): matches <= 1e-4, agrees <= 1e-2
of the range of Slide's heads; files that use Slide's undocumented "Simple"
conductivity function are not comparable; transient files are not run.

For the figures every steady file is solved again with rift exactly as
check.py does (its own ``conductivity`` and ``DEDUP``, linear table
interpolation, ``k_eval="gauss_psi"``, tol 1e-7, 1000 iterations); the report
states whether the re-solve reproduces the stored max |dh|.  Transient files
are not solved; their figure shows the model only.  rift is imported from its
repository (``$RIFT_DIR`` or ``../../rift``) and not modified.

The Slide model files are Rocscience's material and are not in the repository.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
from groundwater_table import ACCEPT, KMODEL, klass  # noqa: E402

RIFT = Path(os.environ.get("RIFT_DIR", ROOT.parents[1] / "rift"))
DEFAULT_DIR = ROOT.parent / "slide_runs" / "2026-12-02" / "groundwater"
RESULTS = RIFT / "verification" / "slide_groundwater" / "results.json"
REPORT = ROOT / "report"
FIGS = REPORT / "figs" / "groundwater"
PALETTE = ["#9ecae1", "#fdd0a2", "#c7e9c0", "#dadaeb", "#fcbba1", "#d9d9d9"]


def load_check():
    """rift's check.py as a module (it puts rift on sys.path itself)."""
    spec = importlib.util.spec_from_file_location(
        "rift_slide_groundwater_check", RIFT / "verification" / "slide_groundwater" / "check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# problem -> (manual title, paraphrased description, {file suffix: case label}).
# The descriptions summarise the manual's problem statement in this project's
# own words.  Case labels for files _1, _2, ... follow the order of the
# manual's cases; the mapping is inferred from the file suffix (an assumption).
PROBLEMS = {
    1: ("Shallow unconfined flow with rainfall",
        "Unconfined flow in a strip of land between two long, straight, parallel rivers; "
        "rainfall infiltrates the ground surface (free surface).  The manual compares Slide "
        "with a closed-form solution (Haar 1990).", {}),
    2: ("Flow around a cylinder",
        "Uniform flow around an impervious cylinder of unit radius; the manual compares "
        "Slide with the closed-form potential-flow solution (Streeter 1948).", {}),
    3: ("Confined flow under a dam foundation",
        "Confined flow under a dam resting on homogeneous isotropic soil; the dam's walls "
        "and base are impervious, the water level is 5\\,m upstream and 0\\,m downstream "
        "(Rushton and Redshaw 1979).", {}),
    4: ("Steady unconfined flow through an earth dam",
        "Seepage through an earth dam with a trapezoidal toe drain; the line of seepage is "
        "compared with Kozeny's basic parabola (Haar 1990).", {}),
    5: ("Unsaturated flow behind an embankment",
        "Flow through two materials of very different conductivity (a modified example of "
        "the FLAC manual); total head 10\\,m on the left and 4\\,m on the right, no flow on "
        "the top and the bottom.", {}),
    6: ("Steady-state seepage through saturated-unsaturated soils",
        "An earth dam from Fredlund and Rahardjo (1993) on a mapped mesh, in five cases.",
        {"1": "case 1: isotropic dam with a horizontal drain",
         "2": "case 2: anisotropic dam with a horizontal drain",
         "3": "case 3: isotropic dam with a core and a horizontal drain",
         "4": "case 4: isotropic dam under steady infiltration",
         "5": "case 5: isotropic dam with a seepage face"}),
    7: ("Seepage within a layered slope",
        "A sandbox slope of medium sand with a layer of finer, less permeable sand (Rulon "
        "and Freeze), with unsaturated conductivity functions similar to those of Fredlund "
        "and Rahardjo (1993).", {}),
    8: ("Flow through ditch-drained soils",
        "Rainfall infiltrating two soil layers drained by an empty ditch; half the drain "
        "spacing (1\\,m) and 0.5\\,m of soil above an impermeable base are modelled.", {}),
    9: ("Seepage through a dam",
        "Seepage through two earth dams from Bowles (1984), also solved with SEEP/W by "
        "Chapuis et al.\\ (2001).",
        {"1": "case 1: homogeneous dam", "2": "case 2: dam with an impervious core"}),
    10: ("Steady-state unconfined flow, van Genuchten conductivity",
         "Unconfined flow through a 10\\,m by 10\\,m block with van Genuchten's "
         "conductivity function: water level 10\\,m upstream and four downstream levels; "
         "the height of the seepage face is examined.",
         {"1": "downstream level 2~m", "2": "downstream level 4~m",
          "3": "downstream level 6~m", "4": "downstream level 8~m"}),
    11: ("Earth and rock-fill dam, Gardner conductivity",
         "Seepage in an earth and rock-fill dam with Gardner's conductivity function above "
         "and below the free surface (Zhang et al.\\ 2001).",
         {"1": "case 1: uniform dam", "2": "case 2: non-homogeneous dam"}),
    12: ("Seepage from a trapezoidal ditch into a deep horizontal drainage layer",
         "Seepage from a trapezoidal ditch into a deep drainage layer, compared in the manual "
         "with Vedernikov's solution (Haar 1990).", {}),
    13: ("Seepage from a triangular ditch into a deep horizontal drainage layer",
         "Seepage from a triangular ditch into a deep drainage layer, compared in the manual "
         "with Vedernikov's solution (Haar 1990).", {}),
    14: ("Unsaturated soil column",
         "Steady capillary head above the water table in a soil column with Gardner's "
         "conductivity function, compared in the manual with Gardner's analytical solution.",
         {"1": "constant infiltration", "2": "constant exfiltration"}),
    15: ("1-D consolidation with uniform initial excess pore pressure",
         "Transient dissipation of a uniform initial excess pore pressure in a 1\\,m soil "
         "column (Terzaghi's consolidation), drained at both ends or at the top only.",
         {"1": "case 1: flow through top and bottom", "2": "case 2: flow through the top only"}),
    16: ("Pore pressure dissipation of stratified soil",
         "Transient one-dimensional consolidation of stratified soil in three cases (Pyrah "
         "1996).", {"1": "case 1", "2": "case 2", "3": "case 3"}),
    17: ("Transient seepage through an earth fill dam with a toe drain",
         "The reservoir behind an earth fill dam with a toe drain is raised quickly from 4 to "
         "10\\,m and the transient seepage is followed.", {}),
    18: ("Transient seepage through an earth fill dam",
         "As problem 17 without the toe drain: the reservoir is raised from 4 to 10\\,m at "
         "the start of the analysis.", {}),
    19: ("Transient seepage below a lagoon",
         "Half of a symmetric lagoon on a soil liner over sand; the water level in the "
         "lagoon is raised instantly to 1\\,m above an initial water table 5\\,m deep.", {}),
    20: ("Transient seepage in a layered slope",
         "A medium-sand slope with a horizontal fine-sand layer under constant infiltration "
         "from time zero, starting from a water table 0.1\\,m above the toe.", {}),
    21: ("Transient seepage through a fully confined aquifer",
         "A confined aquifer 100\\,ft long and 5\\,ft thick receives five feet of head on its "
         "left side; the transient response is compared with the Ferris formula.",
         {"1": "case 1: no initial pore-water distribution",
          "2": "case 2: initial pore-water distribution of 5 feet"}),
}

WORDS = {"matches": r"\textcolor{okg}{\textbf{pass}} (matches)",
         "agrees": r"\textcolor{okg}{\textbf{pass}}",
         "differs": r"\textcolor{warn}{\textbf{flag}}",
         "not converged": r"\textcolor{warn}{\textbf{flag}} (rift not converged)",
         "not comparable": r"\textbf{not comparable} (Slide's undocumented ``Simple'' function)",
         "transient, not run": r"\textbf{not run} (transient analysis not implemented in rift)",
         "error": r"\textbf{error}"}
SHORT = {"matches": "pass (matches Slide)", "agrees": "pass", "differs": "flag",
         "not converged": "flag (rift not converged)", "not comparable": "not comparable",
         "transient, not run": "not run (transient)", "error": "error"}


# ------------------------------------------------------------------ helpers
def tex(s: str) -> str:
    return (s.replace("\\", r"\textbackslash{}").replace("#", r"\#").replace("_", r"\_")
            .replace("%", r"\%").replace("&", r"\&"))


def sci(v: float, nd: int = 1) -> str:
    """1.2e-03 -> 1.2\\times10^{-3} (math mode)."""
    if v == 0:
        return "0"
    m, e = f"{v:.{nd}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def units_of(path: Path, chk) -> str:
    import re

    from rift.slide_io import _read_member   # rift is on sys.path after load_check()
    t = _read_member(path, ".sli") or ""
    m = re.search(r"units:\s*(\S+)", t)
    return (m.group(1) if m else "metric").lower()


def corners(mesh):
    out = []
    for c, et in zip(mesh.connect, mesh.etype):
        nc = 3 if et.startswith("tri") else 4
        out.append(list(c[:nc]))
    return out


def triangles(cs):
    tri = []
    for c in cs:
        tri.append([c[0], c[1], c[2]])
        if len(c) == 4:
            tri.append([c[0], c[2], c[3]])
    return np.array(tri)


def edges(cs, mats):
    """Boundary edges and material-interface edges of the corner mesh."""
    owner = defaultdict(list)
    for e, c in enumerate(cs):
        for k in range(len(c)):
            a, b = c[k], c[(k + 1) % len(c)]
            owner[(min(a, b), max(a, b))].append(e)
    bnd, iface = [], []
    for (a, b), es in owner.items():
        if len(es) == 1:
            bnd.append((a, b))
        elif len({mats[e] for e in es}) > 1:
            iface.append((a, b))
    return bnd, iface


def prepare(path: Path, chk):
    """Deck, mesh and boundary conditions in rift's numbering (as check.py)."""
    deck = chk.read_deck(path)
    mesh, index, names, fluxes = chk.to_mesh(deck)
    if chk.DEDUP:
        seen, uniq = set(), []
        for fl in fluxes:
            if (fl[0], fl[1]) not in seen:
                seen.add((fl[0], fl[1]))
                uniq.append(fl)
        fluxes = uniq
    return deck, mesh, index, names, fluxes


def resolve(path: Path, chk, deck, mesh, index, names, fluxes) -> dict:
    """Steady solve exactly as rift's check.py (defaults of its main())."""
    mats, kinds = zip(*[chk.conductivity(deck.materials[n], "linear") for n in names])
    ref = chk.read_heads(path)
    head_bc = {index[n]: h for n, h in deck.heads.items()}
    seep = [index[n] for n in deck.noflow]
    r = chk.solve_steady(mesh, list(mats), head_bc, fluxes, seepage_nodes=seep, tol=1e-7,
                         max_iter=1000, k_eval="gauss_psi")
    ids = sorted(index)
    hs = np.array([ref[i][0] if i in ref else np.nan for i in ids])
    used = np.zeros(len(ids), dtype=bool)
    for c in mesh.connect:
        used[c] = True
    ok = np.isfinite(hs) & used
    rng = max(float(np.ptp(hs[ok])), 1e-12)
    d = np.abs(r.head - hs)
    return {"h_slide": hs, "h_rift": np.asarray(r.head, dtype=float), "ok": ok, "range": rng,
            "rel": np.where(ok, d / rng, np.nan), "max_rel_dh": float(np.nanmax(d[ok]) / rng),
            "mean_rel_dh": float(np.mean(d[ok]) / rng), "converged": bool(r.converged),
            "iterations": int(r.iterations)}


# ------------------------------------------------------------------ figure
def draw_model(ax, mesh, cs, names, bnd, iface, deck, index, fluxes, ulen, filled=True,
               mesh_lines=False):
    xy = mesh.nodes
    handles = []
    if filled:
        polys = [xy[c] for c in cs]
        cols = [PALETTE[mesh.material[e] % len(PALETTE)] for e in range(len(cs))]
        ax.add_collection(PolyCollection(polys, facecolors=cols,
                                         edgecolors="0.55" if mesh_lines else cols,
                                         linewidths=0.15 if mesh_lines else 0.3, zorder=1))
        handles += [Patch(facecolor=PALETTE[i % len(PALETTE)], label=f"material {n}")
                    for i, n in enumerate(names)]
    ax.add_collection(LineCollection([xy[[a, b]] for a, b in bnd], colors="k", linewidths=0.9,
                                     zorder=5))
    if iface:
        ax.add_collection(LineCollection([xy[[a, b]] for a, b in iface], colors="0.35",
                                         linewidths=0.7, linestyles="--", zorder=5))
        handles.append(Line2D([], [], color="0.35", lw=0.7, ls="--", label="material boundary"))
    if fluxes:
        segs = []
        for e, k, _q1, _q2 in fluxes:
            c = cs[e]
            segs.append(xy[[c[k], c[(k + 1) % len(c)]]])
        ax.add_collection(LineCollection(segs, colors="#2ca02c", linewidths=2.4, zorder=6))
        handles.append(Line2D([], [], color="#2ca02c", lw=2.4, label="edge inflow (flux)"))
    hb = np.array([xy[index[n]] for n in deck.heads]) if deck.heads else np.zeros((0, 2))
    if len(hb):
        ax.plot(hb[:, 0], hb[:, 1], "v", ms=3.2, color="#1f5fa8", zorder=7)
        handles.append(Line2D([], [], marker="v", ls="", ms=3.2, color="#1f5fa8",
                              label="fixed total head"))
    sp = np.array([xy[index[n]] for n in deck.noflow]) if deck.noflow else np.zeros((0, 2))
    if len(sp):
        ax.plot(sp[:, 0], sp[:, 1], "o", ms=3.4, mfc="none", mec="#d62728", mew=0.8, zorder=7)
        handles.append(Line2D([], [], marker="o", ls="", ms=3.4, mfc="none", mec="#d62728",
                              label="candidate seepage face"))
    x0, y0 = xy[np.unique(np.concatenate(cs))].min(0)
    x1, y1 = xy[np.unique(np.concatenate(cs))].max(0)
    dx, dy = x1 - x0, y1 - y0
    ax.set_xlim(x0 - 0.03 * dx, x1 + 0.03 * dx)
    ax.set_ylim(y0 - 0.03 * dy, y1 + 0.03 * dy)
    asp = dx / max(dy, 1e-12)
    scaled = 0.2 <= asp <= 5
    ax.set_aspect("equal" if scaled else "auto")
    ax.set_xlabel(f"x ({ulen})" + ("" if scaled else ", not to scale"), fontsize=8)
    ax.set_ylabel(f"y ({ulen})", fontsize=8)
    ax.tick_params(labelsize=7)
    return handles, asp, scaled


def figure(out: Path, title: str, mesh, names, deck, index, fluxes, ulen, sol=None):
    cs = corners(mesh)
    bnd, iface = edges(cs, mesh.material)
    xy = mesh.nodes
    dx, dy = np.ptp(xy[:, 0]), np.ptp(xy[:, 1])
    asp = dx / max(dy, 1e-12)
    if sol is None:
        fig, ax = plt.subplots(figsize=(7.2, 3.8 if asp > 1 else 5.0))
        h, _, _ = draw_model(ax, mesh, cs, names, bnd, iface, deck, index, fluxes, ulen,
                             mesh_lines=len(cs) < 4000)
        ax.set_title(title + ": model only (transient, not run)", fontsize=8.5)
        ax.legend(handles=h, fontsize=6.5, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                  frameon=False)
    else:
        from mpl_toolkits.axes_grid1 import make_axes_locatable
        scaled = 0.2 <= asp <= 5
        if asp >= 1.3:
            ph = (5.6 / asp) if scaled else 2.2          # panel height (in)
            fig, axs = plt.subplots(2, 1, figsize=(7.2, min(9.0, 2 * ph + 2.0)))
        else:
            pw = 2.6
            ph = (pw / asp) if scaled else 5.0
            fig, axs = plt.subplots(1, 2, figsize=(7.2, min(8.0, ph + 2.0)))
        T = mtri.Triangulation(xy[:, 0], xy[:, 1], triangles(cs))
        hs = np.where(sol["ok"], sol["h_slide"], 0.0)
        hr = sol["h_rift"]
        lo, hi = np.nanmin(sol["h_slide"][sol["ok"]]), np.nanmax(sol["h_slide"][sol["ok"]])
        levels = np.linspace(lo, hi, 13) if hi > lo else np.linspace(lo - 0.5, hi + 0.5, 3)
        ax = axs[0]
        cf = ax.tricontourf(T, hs, levels=levels, cmap="viridis", zorder=0)
        ax.tricontour(T, hs, levels=levels[1:-1], colors="w", linewidths=0.7, zorder=2)
        ax.tricontour(T, hr, levels=levels[1:-1], colors="k", linewidths=0.7,
                      linestyles="dashed", zorder=3)
        h, _, _ = draw_model(ax, mesh, cs, names, bnd, iface, deck, index, fluxes, ulen,
                             filled=False)
        cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
        cb = fig.colorbar(cf, cax=cax, format="%.3g")
        cb.set_label(f"Slide total head ({ulen})", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        h = [Line2D([], [], color="w", lw=0.8, label="Slide head contours"),
             Line2D([], [], color="k", lw=0.8, ls="--", label="rift head contours"),
             ] + h
        ax.set_title("total head: Slide (filled, white lines), rift (dashed)", fontsize=8)
        ax = axs[1]
        rel = np.where(sol["ok"], sol["rel"], 0.0)
        vmax = max(float(np.nanmax(sol["rel"])), 1e-12)
        cf2 = ax.tricontourf(T, rel, levels=np.linspace(0, vmax, 11), cmap="magma_r", zorder=0)
        draw_model(ax, mesh, cs, names, bnd, iface, deck, index, fluxes, ulen, filled=False)
        k = int(np.nanargmax(sol["rel"]))
        ax.plot(*xy[k], "X", ms=7, color="#00bfff", mec="k", mew=0.5, zorder=9)
        h.append(Line2D([], [], marker="X", ls="", ms=7, color="#00bfff", mec="k", mew=0.5,
                        label="largest difference"))
        cax = make_axes_locatable(ax).append_axes("right", size="3%", pad=0.08)
        cb = fig.colorbar(cf2, cax=cax, format="%.1e")
        cb.set_label(r"$|h_\mathrm{rift}-h_\mathrm{Slide}|$ / range", fontsize=7)
        cb.ax.tick_params(labelsize=6.5)
        ax.set_title("difference relative to the range of Slide's heads", fontsize=8)
        fig.suptitle(title, fontsize=8.5)
        fig.tight_layout(pad=0.5, rect=(0, 0.07, 1, 0.97))
        leg = fig.legend(handles=h, fontsize=6.5, loc="lower center", ncol=4, frameon=True,
                         facecolor="0.82", bbox_to_anchor=(0.5, 0.0))
        leg.get_frame().set_linewidth(0)
    if sol is None:
        fig.tight_layout(pad=0.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------ report
PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.3cm]{geometry}\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usepackage{lmodern}\usepackage{microtype}\usepackage{amsmath}\usepackage{booktabs}
\usepackage{array}\usepackage{graphicx}\usepackage{float}\usepackage{enumitem}\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=black,urlcolor=blue!45!black]{hyperref}
\usepackage{fancyhdr}\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\small brink verification report GW-%(nnn)s}
\fancyhead[R]{\small\thepage}\renewcommand{\headrulewidth}{0.4pt}
\definecolor{okg}{RGB}{0,115,60}\definecolor{warn}{RGB}{165,100,0}
"""


def kmodel_text(d: dict) -> str:
    m = d["model"]
    base = f"$k_\\mathrm{{ratio}}$ = {d['kratio']:g}, angle {d['kangle']:g}$^\\circ$"
    if m == "Custom":
        t = d.get("table", [])
        return (f"table (``Custom''), {len(t)} points, pressure head "
                f"{min(p for p, _ in t):g} to {max(p for p, _ in t):g}; {base}")
    if m == "Gardner":
        return f"Gardner, $K_s$ = {d['SK']:g}, $a$ = {d['Gardner_a']:g}, $n$ = {d['Gardner_n']:g}; {base}"
    if m == "Van_Genuchten":
        mm = "computed" if d.get("Van_m_calculated", 0) else f"{d.get('Van_m', float('nan')):.4g}"
        return (f"van Genuchten, $K_s$ = {d['SK']:g}, $\\alpha$ = {d['Van_alpha']:g}, "
                f"$n$ = {d['Van_n']:g}, $m$ = {mm}; {base}")
    if m == "Simple":
        return (f"``Simple'' (undocumented; type {tex(d.get('STYPE', '?'))}), "
                f"$K_s$ = {d['SK']:g}; {base}")
    return tex(m)


def file_section(path: Path, case: str, rec: dict, deck, mesh, names, fluxes, sol, ulen,
                 figname: str) -> tuple[list, str]:
    k = klass(rec)
    L = []
    stem = path.stem.replace("groundwater ", "")
    head = f"File \\texttt{{{tex(path.name)}}}" + (f" ({case})" if case else "")
    L.append(f"\\section{{{head}}}")
    et = Counter(e[1] for e in deck.elements)
    ets = ", ".join(f"{v} {kk}" for kk, v in sorted(et.items()))
    hv = sorted(deck.heads.values())
    trans = k == "transient, not run"
    rows = [("Analysis", "transient (manual); the deck states "
             f"(\\texttt{{analysis: {tex(deck.analysis)}}})" if trans else
             f"steady (\\texttt{{analysis: {tex(deck.analysis)}}})"),
            ("Units", "metric (m)" if ulen == "m" else "imperial (ft)"),
            ("Mesh", f"{len(deck.nodes)} nodes, {len(deck.elements)} elements ({ets})"),
            ("Fixed total head", f"{len(deck.heads)} nodes" + (
                f", {hv[0]:g} to {hv[-1]:g} {ulen}" if hv and hv[0] != hv[-1] else
                (f", {hv[0]:g} {ulen}" if hv else ""))),
            ("Candidate seepage face", f"{len(deck.noflow)} nodes (\\texttt{{f: 0}}; "
             "fixed at pressure head zero where water leaves the domain)" if deck.noflow
             else "none"),
            ("Edge inflow", f"{len(fluxes)} element edges" + (
                f", normal flux {min(min(q[2], q[3]) for q in fluxes):g} to "
                f"{max(max(q[2], q[3]) for q in fluxes):g} (deck units)" if fluxes else "")),
            ("Other boundaries", "no flow")]
    L.append(r"\begin{center}\begin{tabular}{lp{0.66\textwidth}}\toprule Item & Value \\ \midrule")
    L += [f"{a} & {b} \\\\" for a, b in rows]
    for n in names:
        L.append(f"Material {tex(n)} & {kmodel_text(deck.materials[n])} \\\\")
    L.append(r"\bottomrule\end{tabular}\end{center}")
    L.append(r"\noindent Conductivities are as stored in the deck; the deck does not state "
             r"their unit.  Steady heads with fixed heads only do not depend on a common "
             r"scale of all conductivities.")
    cap = (f"File \\texttt{{{tex(path.name)}}}: mesh outline (solid), material boundaries "
           f"(dashed grey), fixed-head nodes (triangles), candidate seepage-face nodes "
           f"(circles) and edge inflows (green). ")
    if trans:
        cap += ("Model only: the file is a transient analysis, which rift does not run, so "
                "no heads are compared.")
    else:
        cap += ("Top or left: Slide's total head (filled contours, white lines) with rift's "
                "total head on the same contour levels (black dashed lines).  Bottom or "
                "right: $|h_\\mathrm{rift}-h_\\mathrm{Slide}|$ divided by the range of Slide's "
                "heads, with its largest value marked (at a node; the contours interpolate between element corners only, so the mark can sit where the contours show less).")
        if not sol["converged"]:
            cap += "  rift did not converge on this file; its last iterate is drawn."
    L.append(r"\begin{figure}[H]\centering")
    L.append(f"\\includegraphics[width=\\textwidth,height=0.62\\textheight,keepaspectratio]"
             f"{{figs/groundwater/{figname}.pdf}}")
    L.append(f"\\caption{{{cap}}}\\end{{figure}}")

    L.append(r"\subsection*{Comparison with Slide}")
    if trans:
        L.append(r"Not run: transient groundwater analysis is not implemented in rift.  "
                 r"No comparison is made and nothing about this file is verified.")
        return L, k
    km = ", ".join(KMODEL.get(m, m).replace("$^1$", "") for m in rec.get("models", []))
    L.append(r"\begin{center}\begin{tabular}{lp{0.5\textwidth}}\toprule Quantity & Value \\ \midrule")
    L += [f"Conductivity models (rift) & {tex(km)} \\\\",
          f"Nodes compared & {rec['n_nodes']} \\\\",
          f"Candidate seepage-face nodes & {rec.get('seepage_candidates', 0)} \\\\",
          f"rift converged & {'yes' if rec['converged'] else 'no'} ({rec['iterations']} iterations) \\\\",
          f"$\\max|\\Delta h|$ & {rec['max_abs_dh']:.3g} {ulen} \\\\",
          f"$\\max|\\Delta h|$ / range of Slide's heads & ${sci(rec['max_rel_dh'])}$ \\\\",
          f"mean $|\\Delta h|$ / range of Slide's heads & ${sci(rec['mean_rel_dh'])}$ \\\\",
          f"Range of Slide's heads & {sol['range']:.4g} {ulen} \\\\",
          f"Slide's smallest pressure head & {rec['slide_min_pressure_head']:.4g} {ulen} \\\\",
          f"Verdict & {WORDS[k]} \\\\"]
    L.append(r"\bottomrule\end{tabular}\end{center}")
    notes = []
    if k == "not comparable":
        notes.append("This file uses Slide's ``Simple'' conductivity function, whose curve is "
                     "not documented (open question 40 of the overview).  rift runs such "
                     "material as saturated, which is comparable only where Slide's solution "
                     "has no negative pressure head; here Slide's smallest pressure head is "
                     f"{rec['slide_min_pressure_head']:.4g} {ulen}.  The difference is shown "
                     "but not judged.")
    if k == "differs":
        notes.append("The largest difference exceeds the acceptance rule.  In unsaturated "
                     "models the differences come from where the conductivity is evaluated in "
                     "an element; Slide's rule is not documented and rift uses the pressure head "
                     "at each Gauss point (open question 41 of the overview).")
    if k == "not converged":
        notes.append("rift's iteration did not converge (1000 iterations, tolerance "
                     "$10^{-7}$); the numbers are those of the last iterate and are not "
                     "accepted.")
    notes.append(f"Re-solve for this report: $\\max|\\Delta h|$/range ${sci(sol['max_rel_dh'], 3)}$ "
                 f"against the stored ${sci(rec['max_rel_dh'], 3)}$ "
                 + ("(reproduced)." if abs(sol["max_rel_dh"] - rec["max_rel_dh"])
                    <= 1e-9 * max(rec["max_rel_dh"], 1e-12) + 1e-14
                    else "(\\textbf{not identical}; the stored value is the one reported)."))
    L.append(r"\begin{itemize}[leftmargin=1.5em]")
    L += [f"\\item {n}" for n in notes]
    L.append(r"\end{itemize}")
    return L, k


def build(num: int, files: list, recs: dict, chk, d: Path, only_model: bool = False):
    title, desc, cases = PROBLEMS[num]
    nnn = f"{num:03d}"
    L = [PREAMBLE % {"nnn": nnn}]
    L.append(rf"""\title{{\textbf{{brink Verification Report GW-{nnn}}}\\[4pt]
\large Groundwater Verification Problem \#{num}: {title}}}
\author{{brink project}}\date{{\today}}
\begin{{document}}\maketitle\thispagestyle{{fancy}}\sloppy
""")
    body, verdicts, reproduced = [], [], []
    for p in files:
        rec = recs[p.name]
        suf = p.stem.split("_")[-1] if "_" in p.stem else ""
        case = cases.get(suf, "")
        deck, mesh, index, names, fluxes = prepare(p, chk)
        ulen = "m" if units_of(p, chk) == "metric" else "ft"
        figname = "gw" + p.stem.split("#")[1]
        sol = None
        if klass(rec) != "transient, not run":
            sol = resolve(p, chk, deck, mesh, index, names, fluxes)
            reproduced.append((p.name, sol["max_rel_dh"], rec["max_rel_dh"],
                               sol["converged"] == rec["converged"]))
        figure(FIGS / f"{figname}.pdf", p.name, mesh, names, deck, index, fluxes, ulen, sol)
        sec, k = file_section(p, case, rec, deck, mesh, names, fluxes, sol, ulen, figname)
        body += sec
        verdicts.append((p, k, rec))
        print(f"  {p.name}: {k}" + ("" if sol is None else
              f", re-solve {sol['max_rel_dh']:.3e} vs stored {rec['max_rel_dh']:.3e}"), flush=True)

    summ = "; ".join(f"\\texttt{{{tex(p.stem.replace('groundwater ', ''))}}}: "
                     + SHORT[k] for p, k, _ in verdicts)
    L.append(r"\begin{abstract}\noindent")
    L.append(f"This report checks the steady seepage solver of rift (\\texttt{{rift.seepage}}, "
             f"which brink uses for pore pressures from seepage) against Problem~\\#{num} of the "
             f"Slide2 Groundwater Verification Manual~\\cite{{roc}} ({len(files)} model "
             f"file{'s' if len(files) > 1 else ''}).  rift solves Slide's own mesh with Slide's "
             f"boundary conditions and is compared node by node with Slide's total heads.  "
             f"Outcome: {summ}.")
    L.append(r"\end{abstract}")
    L.append(r"\section{The problem}")
    L.append(desc + f"  (Summary in this project's words of \\S{num} of the manual~\\cite{{roc}}.)")
    L.append("")
    L.append(r"\noindent The comparison is with Slide's own finite-element solution stored in "
             r"each model file (\texttt{.w01}), not with the closed-form or published solutions "
             r"the manual cites.  Model files:")
    L.append(r"\begin{itemize}[leftmargin=1.5em]")
    for p in files:
        suf = p.stem.split("_")[-1] if "_" in p.stem else ""
        c = cases.get(suf, "")
        L.append(f"\\item \\texttt{{{tex(p.name)}}}" + (f": {c}" if c else ""))
    L.append(r"\end{itemize}")
    if any(cases.get(p.stem.split("_")[-1], "") for p in files if "_" in p.stem):
        L.append(r"\noindent The assignment of the files to the manual's cases follows the "
                 r"order of the file suffixes; it is not stated in the files.")
    L.append(r"\section{Method and acceptance rule}")
    L.append(r"Each model file holds Slide's finite-element deck (\texttt{.slw}: nodes, "
             r"elements, conductivity of each material, fixed total heads, candidate "
             r"seepage-face nodes, edge inflows) and Slide's nodal solution.  rift reads them "
             r"with \texttt{rift.slide\_io} and solves the steady problem with "
             r"\texttt{rift.seepage.solve\_steady} on the same mesh (tolerance $10^{-7}$, at "
             r"most 1000 iterations, conductivity evaluated from the pressure head at each Gauss "
             r"point, linear interpolation of conductivity tables), exactly as rift's "
             r"\texttt{verification/slide\_groundwater/check.py}.")
    L.append("")
    L.append(r"\noindent\emph{Acceptance rule}: the largest difference of total head at "
             r"Slide's nodes, divided by the range of Slide's heads, is at most "
             f"$10^{{{int(np.log10(ACCEPT))}}}$ (1\\%; ``agrees''); at most $10^{{-4}}$ it "
             r"``matches'' (Slide prints five significant digits).  Files using Slide's "
             r"undocumented ``Simple'' conductivity function are not comparable where Slide's "
             r"solution has negative pressure heads; transient files are not run.")
    L += body
    L.append(r"\section{Source of the numbers and reproducibility}")
    L.append(r"The comparison numbers and verdicts are those of rift's "
             r"\texttt{verification/slide\_groundwater/results.json}, from which "
             r"\texttt{verification/groundwater\_table.py} writes the overview's Table "
             r"``Groundwater verification''.  For the figures every steady file was solved again "
             r"when this report was generated (\texttt{verification/make\_groundwater\_reports.py})"
             + ("." if reproduced else "; this problem has only transient files, so nothing was solved."))
    if reproduced:
        allok = all(abs(a - b) <= 1e-9 * max(b, 1e-12) + 1e-14 and c for _, a, b, c in reproduced)
        L.append(("  The re-solve reproduced the stored largest difference of every steady file "
                  "of this problem." if allok else
                  "  \\textbf{The re-solve did not reproduce every stored value}; see the "
                  "notes in the file sections.  The stored values are reported."))
    L.append(r"\section{What was verified and what was not}")
    L.append(r"\begin{itemize}[leftmargin=1.5em]")
    L.append(r"\item rift's steady solution on Slide's mesh and boundary conditions, against "
             r"Slide's nodal total heads.  Mesh generation and the definition of the boundary "
             r"conditions are Slide's and are not checked.")
    L.append(r"\item Not checked: flow rates, the manual's closed-form or published reference "
             r"solutions, transient analysis and any stability calculation.")
    L.append(r"\item This is verification against another program's solution, not validation "
             r"against measurements.  brink and rift are developing engineering tools and do "
             r"not replace qualified engineering judgement or independent review.")
    L.append(r"\end{itemize}")
    L.append(r"\section{Provenance}")
    L.append(r"The model files are Rocscience's material and are not redistributed with brink "
             r"or rift.  They were read at run time; only the numerical deck and Slide's nodal "
             r"heads were used.  The problem summary is written in this project's own words.  "
             r"Report generated by \texttt{verification/make\_groundwater\_reports.py}.")
    L.append(r"""\begin{thebibliography}{9}
\bibitem{roc} Rocscience Inc.  \emph{Slide2 Groundwater Verification Manual}. Rocscience Inc., Toronto, 2022.""" + f"  \\S{num}.")
    L.append(r"""\end{thebibliography}
\end{document}
""")
    (REPORT / f"groundwater_{nnn}.tex").write_text("\n".join(L), encoding="utf-8")
    return verdicts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(DEFAULT_DIR))
    ap.add_argument("--only", default=None, help="problem number, e.g. 006")
    a = ap.parse_args()
    chk = load_check()
    recs = {r["file"]: r for r in json.loads(RESULTS.read_text(encoding="utf-8"))}
    d = Path(a.dir)
    by_problem = defaultdict(list)
    for p in sorted(d.glob("*.slim")):
        num = int(p.stem.split("#")[1][:3])
        by_problem[num].append(p)
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    for num in sorted(by_problem):
        if a.only and int(a.only) != num:
            continue
        missing = [p.name for p in by_problem[num] if p.name not in recs]
        if missing:
            print(f"#{num:03d}: no stored result for {missing}; skipped")
            continue
        print(f"groundwater_{num:03d}.tex", flush=True)
        build(num, by_problem[num], recs, chk, d)


if __name__ == "__main__":
    main()
