"""Figures of the Computers and Geotechnics paper (vector PDF).

    python paper/cg/figures/make_figures.py [name ...]

Every figure is computed from files in the repository (batch results,
optimisation logs, recorded agent sessions) or by brink itself; nothing is
typed in.  Palette: the validated categorical order of the dataviz reference
(blue, orange, aqua, yellow, magenta); every series is also told apart by
marker shape or a direct label (four colours are below 3:1 contrast on white).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper" / "cg" / "figs"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "ink": "#191919", "ink2": "#666666", "grid": "#e6e6e6",
     "soil": "#efe6d4", "soil_edge": "#b8a98a"}
COL1, COL2 = 3.35, 7.0          # column / page width (in), Elsevier double column

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.edgecolor": C["ink2"], "axes.labelcolor": C["ink"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "axes.linewidth": 0.6, "xtick.major.width": 0.6,
    "ytick.major.width": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.5,
    "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# --------------------------------------------------------------------------
def fig_verification():
    """Deviation of every method-level comparison from the published value,
    with the acceptance rule; flagged comparisons by diagnostic class."""
    from compare_methods import comparisons
    batch = json.loads((ROOT / "results" / "slim" / "batch.json").read_text())
    comp = comparisons(batch)
    diag_p = ROOT / "results" / "refine_diagnostic.json"
    cls = {}
    if diag_p.exists():
        for r in json.loads(diag_p.read_text()):
            cls[(r["problem"], r["method"])] = r.get("class2", r["class"])
    groups = {
        "pass": ("within the rule", C["blue"], "o"),
        "search resolution": ("search resolution", C["aqua"], "s"),
        "brink below published": ("brink below reference", C["orange"], "v"),
        "search: refined below published": ("reference search missed lower", C["yellow"], "^"),
        "other": ("engine/convention or non-circular (open)", C["magenta"], "D"),
    }
    pts = defaultdict(list)
    for (p, m), (f, pub, ok) in comp.items():
        if f is None:
            continue
        d = 100 * (f - pub) / pub
        g = "pass" if ok else cls.get((p, m), "other")
        if g not in groups:
            g = "other"
        pts[g].append((p, d))
    fig, ax = plt.subplots(figsize=(COL2, 2.6))
    x = np.arange(1, 103)
    band = np.array([100 * max(0.005, 0.005 * 1.0) for _ in x])
    ax.fill_between([0, 103], -0.5, 0.5, color=C["blue"], alpha=0.08, lw=0)
    ax.axhline(0, color=C["ink2"], lw=0.6)
    for g, (label, col, mk) in groups.items():
        if not pts[g]:
            continue
        a = np.array(pts[g])
        y = a[:, 1]
        ax.scatter(a[:, 0], y, s=14 if g == "pass" else 18, marker=mk, color=col,
                   edgecolor="white", linewidth=0.5, zorder=3,
                   label=f"{label} ({len(a)})")
    ax.set_xlim(0, 103)
    ax.set_yscale("symlog", linthresh=1.0, linscale=1.6)
    ax.set_ylim(-25, 25)
    ax.set_yticks([-20, -10, -5, -2, -1, -0.5, 0, 0.5, 1, 2, 5, 10, 20])
    ax.set_yticklabels(["−20", "−10", "−5", "−2", "−1", "−0.5", "0", "0.5", "1", "2", "5", "10", "20"])
    ax.minorticks_off()
    ax.set_xlabel("Verification problem")
    ax.set_ylabel("Deviation from published value (%)")
    ax.text(42, 0.62, "acceptance band ±0.5 %", fontsize=6.5, color=C["blue"], ha="left")
    n_ok = len(pts["pass"])
    n = sum(len(v) for v in pts.values())
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.22), ncol=3, handletextpad=0.3,
              columnspacing=1.0, title=f"{n_ok} of {n} method-level comparisons within the rule",
              title_fontsize=7)
    save(fig, "fig_verification")


FIGS = {"verification": fig_verification}



# --------------------------------------------------------------------------
# shared helpers for the slope figures
import copy  # noqa: E402
import glob  # noqa: E402

import yaml  # noqa: E402

CACHE = ROOT / "paper" / "cg" / "figures" / "data"
CASE = ROOT / "brink" / "examples" / "nail_design_case.yaml"
NAIL_COL = [C["blue"], C["orange"], C["aqua"], C["magenta"]]


def cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    v = fn()
    p.write_text(json.dumps(v, indent=1), encoding="utf-8")
    return v


def case_model(lengths=None, reliability=False):
    d = yaml.safe_load(CASE.read_text(encoding="utf-8"))
    if lengths is None:
        d.pop("supports")
    else:
        for n, L in zip(d["supports"], lengths):
            n["length"] = float(L)
    if not reliability:
        d.pop("reliability", None)
    return d


def run_case(lengths=None, reliability=False):
    import brink.api as b
    r = b.run(case_model(lengths, reliability))
    out = {"spencer": r["results"]["spencer"]["factor_of_safety"],
           "circle": r["results"]["spencer"]["critical_surface"]}
    if reliability:
        rel = r["reliability"]
        out.update(beta=rel["beta"], rounds=rel["rounds"], governing=rel["governing_surface"])
    return out


def arc(ax, cs, ground=None, **kw):
    """Lower arc of a circle; with ``ground`` (n x 2) only where it is below it."""
    xc, yc = cs["center"]
    R = cs["radius"]
    x = np.linspace(cs.get("x_left", xc - R), cs.get("x_right", xc + R), 600)
    y = yc - np.sqrt(np.maximum(R * R - (x - xc) ** 2, 0))
    if ground is not None:
        g = np.interp(x, ground[:, 0], ground[:, 1])
        y = np.where(y <= g + 1e-9, y, np.nan)
    return ax.plot(x, y, **kw)


def slope(ax, d, xlim):
    S = np.array(d["geometry"]["ground_surface"], float)
    base = d["geometry"]["base_y"]
    poly = np.vstack([S, [[S[-1, 0], base], [S[0, 0], base]]])
    ax.fill(poly[:, 0], poly[:, 1], color=C["soil"], ec="none", zorder=0)
    ax.plot(S[:, 0], S[:, 1], color=C["ink"], lw=0.9, zorder=2)
    ax.axhline(base, color=C["ink2"], lw=0.9, zorder=1)
    ax.fill_between([xlim[0], xlim[1]], base - 0.8, base, facecolor="none", hatch="////",
                    edgecolor=C["ink2"], lw=0, zorder=1)
    ax.set_xlim(*xlim)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(False)


def nails(ax, d, lengths, lw=1.6, alpha=1.0):
    import math
    for i, (n, L) in enumerate(zip(d["supports"], lengths)):
        a = math.radians(n["inclination"])
        hx, hy = n["head"]
        tx, ty = hx - L * math.cos(a), hy - L * math.sin(a)   # the slope descends to the right
        ax.plot([hx, tx], [hy, ty], color=C["ink"], lw=lw, alpha=alpha, solid_capstyle="round", zorder=4)
        ax.plot([hx], [hy], marker="s", ms=2.5, color=C["ink"], zorder=5)


# --------------------------------------------------------------------------
def fig_case():
    """The design case: the slope without nails and the two COBYLA designs
    (F >= 1.5 and beta >= 3.8) with their critical circles."""
    def best(mode):
        f = sorted(glob.glob(str(ROOT / "experiments" / "nail_design" / "runs" / f"cobyla_{mode}_*.jsonl")))[-1]
        recs = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        tgt = 1.5 if mode == "fs" else 3.8
        ok = [r for r in recs if r["value"] is not None and r["value"] >= tgt]
        return min(ok, key=lambda r: sum(r["lengths"]))["lengths"]
    data = cached("case", lambda: {
        "bare": run_case(None),
        "fs": {"lengths": best("fs"), **run_case(best("fs"))},
        "beta": {"lengths": best("beta"), **run_case(best("beta"), reliability=True)}})
    d = case_model([8, 8, 8, 8])
    G = np.array(d["geometry"]["ground_surface"], float)
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.5), sharey=True)
    for ax, key, title in ((axs[0], "fs", "(a) target $F \\geq 1.5$"),
                           (axs[1], "beta", "(b) target $\\beta \\geq 3.8$")):
        slope(ax, d, (-32, 42))
        arc(ax, data["bare"]["circle"], ground=G, color=C["ink2"], lw=1.0, ls=(0, (4, 2)), zorder=3)
        des = data[key]
        cs = des["governing"] if key == "beta" else des["circle"]
        arc(ax, cs, ground=G, color=C["orange"], lw=1.6, zorder=3)
        nails(ax, d, des["lengths"])
        nm = sum(des["lengths"]) / 1.5
        lab = ("$F$ = %.3f" % des["spencer"] if key == "fs"
               else "$\\beta$ = %.2f ($F$ = %.2f)" % (des["beta"], des["spencer"]))
        ax.text(-31, 21.5, title, fontsize=7.5, color=C["ink"], va="top", weight="bold")
        ax.text(-31, 18.6, "COBYLA design: %.1f m of nail per m run, %s" % (nm, lab),
                fontsize=6.5, color=C["orange"], va="top")
        ax.text(-31, 15.9, "without nails: $F$ = %.3f (dashed)" % data["bare"]["spencer"],
                fontsize=6.5, color=C["ink2"], va="top")
        ax.text(-31, 13.2, "lengths (m): " + ", ".join("%.1f" % v for v in des["lengths"]),
                fontsize=6.5, color=C["ink"], va="top")
        ax.set_ylim(-6.5, 22)
    axs[1].set_ylabel("")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig_case")


def fig_surface_update():
    """beta on the critical circle at the means (representative) vs on the
    circle that is critical at its design point (governing)."""
    L = [25, 25, 25, 23]
    data = cached("surface_update", lambda: run_case(L, reliability=True))
    d = case_model(L)
    fig, ax = plt.subplots(figsize=(COL1, 2.2))
    slope(ax, d, (-26, 40))
    nails(ax, d, L, lw=1.2)
    r0, r1 = data["rounds"][0], data["rounds"][-1]
    G = np.array(d["geometry"]["ground_surface"], float)
    arc(ax, r0["surface"], ground=G, color=C["blue"], lw=1.4, zorder=3)
    arc(ax, r1["surface"], ground=G, color=C["orange"], lw=1.6, zorder=3)
    ax.set_ylim(-6.5, 19)
    chk = r0["design_point_search_check"]["factor_of_safety"]
    ax.text(-25.5, 18.5, "critical circle at the means: $\\beta$ = %.2f" % r0["beta"],
            fontsize=6.5, color=C["blue"], va="top")
    ax.text(-25.5, 15.8, "circle critical at its design point ($F$ = %.3f): $\\beta$ = %.2f, governs"
            % (chk, r1["beta"]), fontsize=6.5, color=C["orange"], va="top")
    save(fig, "fig_surface_update")


def _a3_models():
    f = sorted(glob.glob(str(ROOT / "experiments" / "agent_sessions" / "runs" / "A3_acads_small_grid" /
                             "20261203T190713Z_1.jsonl")))[0]
    ms = []
    for l in open(f, encoding="utf-8"):
        e = json.loads(l) if l.strip() else {}
        if e.get("type") == "assistant":
            for c in e["message"]["content"]:
                if c.get("type") == "tool_use" and c["name"].endswith("brink_run"):
                    ms.append(c["input"]["model"])
    return ms


def fig_a3():
    """Session A3: the given grid excludes the critical centre; brink warns that
    the critical centre is on the grid edge; the agent widens the grid."""
    import brink.api as b

    def compute():
        out = []
        for m in _a3_models():
            r = b.run(m)
            out.append({"surface": m["analysis"]["surface"], "F": r["results"]["bishop"]["factor_of_safety"],
                        "circle": r["results"]["bishop"]["critical_surface"], "warnings": r["warnings"]})
        return out
    data = cached("a3", compute)
    m0 = _a3_models()[0]
    fig, ax = plt.subplots(figsize=(COL1, 2.6))
    slope(ax, m0, (18, 72))
    ax.set_ylim(17, 66)
    cols = [C["magenta"], C["aqua"]]
    labels = ["given grid", "grid widened by the agent"]
    for k, (run, col, lab) in enumerate(zip(data, cols, labels)):
        s = run["surface"]
        x0, x1 = s["x"]
        y0, y1 = s["y"]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=col, lw=1.0,
                                   ls="-" if k else (0, (3, 2)), zorder=3))
        arc(ax, run["circle"], color=col, lw=1.6, zorder=4)
        xc, yc = run["circle"]["center"]
        ax.plot([xc], [yc], marker="+", ms=7, mew=1.2, color=col, zorder=5)
        if k == 0:
            ax.text(x1 + 0.8, y0 + 0.5, "%s\n$F$ = %.3f" % (lab, run["F"]), fontsize=6.5,
                    color=C["ink"], va="bottom")
        else:
            ax.text(x0 + 0.8, y0 + 0.8, "%s\n$F$ = %.3f (refined)" % (lab, run["F"]), fontsize=6.5,
                    color=C["ink"], va="bottom")
    ax.annotate("critical centre on the\ngrid edge (warning)", xy=data[0]["circle"]["center"],
                xytext=(52, 46), fontsize=6.5, color=C["ink2"],
                arrowprops=dict(arrowstyle="-", color=C["ink2"], lw=0.6))
    save(fig, "fig_a3")


def _b1_agent_traces():
    traces = []
    for f in sorted(glob.glob(str(ROOT / "experiments" / "agent_sessions" / "runs" / "B1_nails_fs" / "*.jsonl"))):
        if not Path(f).with_suffix(".summary.json").exists():
            continue                      # a session still running
        calls, results = {}, []
        for l in open(f, encoding="utf-8"):
            e = json.loads(l) if l.strip() else {}
            if e.get("type") == "assistant":
                for c in e["message"]["content"]:
                    if c.get("type") == "tool_use" and c["name"].endswith("brink_run"):
                        calls[c["id"]] = c["input"]["model"]
            if e.get("type") == "user":
                for c in e["message"].get("content", []):
                    if isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in calls:
                        txt = c["content"] if isinstance(c["content"], str) else \
                            next((x.get("text", "") for x in c["content"] if x.get("type") == "text"), "")
                        try:
                            r = json.loads(txt)
                        except Exception:  # noqa: BLE001
                            continue
                        m = calls[c["tool_use_id"]]
                        if isinstance(m, str):
                            m = yaml.safe_load(m)
                        Ls = [n["length"] for n in m.get("supports", [])]
                        sp = (r.get("results", {}).get("spencer") or {}).get("factor_of_safety")
                        if len(Ls) == 4 and sp is not None:
                            results.append((sum(Ls) / 1.5, sp))
        traces.append(results)
    return traces


def fig_b1_paths():
    """Every analysis of the B1 design runs: nail length vs Spencer F."""
    f = sorted(glob.glob(str(ROOT / "experiments" / "nail_design" / "runs" / "cobyla_fs_*.jsonl")))[-1]
    cob = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    ax.axhline(1.5, color=C["ink2"], lw=0.7, ls=(0, (4, 2)))
    ax.text(16.5, 1.51, "target $F$ = 1.5", fontsize=6.5, color=C["ink2"], va="bottom")
    x = [sum(r["lengths"]) / 1.5 for r in cob]
    y = [r["spencer"] for r in cob]
    ax.plot(x, y, color=C["blue"], lw=0.6, alpha=0.5)
    ax.scatter(x, y, s=10, color=C["blue"], marker="o", ec="white", lw=0.4, zorder=3, label="COBYLA")
    mk = ["^", "s", "D"]
    for k, tr in enumerate(_b1_agent_traces()):
        if not tr:
            continue
        a = np.array(tr)
        ax.plot(a[:, 0], a[:, 1], color=C["orange"], lw=0.6, alpha=0.5)
        ax.scatter(a[:, 0], a[:, 1], s=12, color=C["orange"], marker=mk[k % 3], ec="white", lw=0.4,
                   zorder=3, label=f"agent, session {k + 1}")
    def final(pts):
        ok = [q for q in pts if q[1] >= 1.5]
        return min(ok, key=lambda q: q[0]) if ok else None
    fb = final(list(zip(x, y)))
    if fb:
        ax.scatter([fb[0]], [fb[1]], s=70, facecolor="none", ec=C["blue"], lw=1.2, zorder=4)
    for tr in _b1_agent_traces():
        fa = final(tr)
        if fa:
            ax.scatter([fa[0]], [fa[1]], s=70, facecolor="none", ec=C["orange"], lw=1.2, zorder=4)
    ax.scatter([], [], s=70, facecolor="none", ec=C["ink2"], lw=1.2, label="final design")
    ax.set_xlabel("Nail length per metre run (m/m)")
    ax.set_ylabel("Spencer $F$")
    ax.legend(loc="lower right")
    save(fig, "fig_b1_paths")


FIGS.update({"case": fig_case, "surface_update": fig_surface_update, "a3": fig_a3,
             "b1_paths": fig_b1_paths})




def _agent_traces(task, key):
    """(nail m/m, value) of every brink_run in the completed sessions of a
    task; key 'spencer' (factor of safety) or 'beta' (reliability index)."""
    traces = []
    for f in sorted(glob.glob(str(ROOT / "experiments" / "agent_sessions" / "runs" / task / "*.jsonl"))):
        if not Path(f).with_suffix(".summary.json").exists():
            continue
        calls, pts = {}, []
        for l in open(f, encoding="utf-8"):
            e = json.loads(l) if l.strip() else {}
            if e.get("type") == "assistant":
                for c in e["message"]["content"]:
                    if c.get("type") == "tool_use" and c["name"].endswith("brink_run"):
                        calls[c["id"]] = c["input"]["model"]
            if e.get("type") == "user":
                for c in e["message"].get("content", []):
                    if not (isinstance(c, dict) and c.get("type") == "tool_result" and c.get("tool_use_id") in calls):
                        continue
                    txt = c["content"] if isinstance(c["content"], str) else \
                        next((x.get("text", "") for x in c["content"] if x.get("type") == "text"), "")
                    try:
                        r = json.loads(txt)
                    except Exception:  # noqa: BLE001
                        continue
                    m = calls[c["tool_use_id"]]
                    if isinstance(m, str):
                        m = yaml.safe_load(m)
                    Ls = [n["length"] for n in m.get("supports", [])]
                    if key == "beta":
                        v = (r.get("reliability") or {}).get("beta")
                    else:
                        v = (r.get("results", {}).get("spencer") or {}).get("factor_of_safety")
                    if len(Ls) == 4 and v is not None:
                        pts.append((sum(Ls) / 1.5, v))
        traces.append(pts)
    return traces


def fig_b2_paths():
    """Every reliability analysis of the B2 runs: nail length vs beta."""
    f = sorted(glob.glob(str(ROOT / "experiments" / "nail_design" / "runs" / "cobyla_beta_*.jsonl")))[-1]
    cob = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
    fig, ax = plt.subplots(figsize=(COL1, 2.5))
    ax.axhline(3.8, color=C["ink2"], lw=0.7, ls=(0, (4, 2)))
    x = [sum(r["lengths"]) / 1.5 for r in cob if r["value"] is not None]
    y = [r["value"] for r in cob if r["value"] is not None]
    ax.plot(x, y, color=C["blue"], lw=0.6, alpha=0.5)
    ax.scatter(x, y, s=10, color=C["blue"], marker="o", ec="white", lw=0.4, zorder=3, label="COBYLA")
    mk = ["^", "s", "D"]
    for k, tr in enumerate(_agent_traces("B2_nails_beta", "beta")):
        if not tr:
            continue
        a = np.array(tr)
        ax.plot(a[:, 0], a[:, 1], color=C["orange"], lw=0.6, alpha=0.5)
        ax.scatter(a[:, 0], a[:, 1], s=12, color=C["orange"], marker=mk[k % 3], ec="white", lw=0.4,
                   zorder=3, label=f"agent, session {k + 1}")
    hi = [(px, py) for tr in _agent_traces("B2_nails_beta", "beta") for px, py in tr if py > 5]
    for px, py in hi:
        ax.annotate(r"$\beta$ = %.1f (crest circle)" % py, xy=(px, 4.95), xytext=(px - 28, 4.6),
                    fontsize=6, color=C["ink2"], arrowprops=dict(arrowstyle="->", color=C["ink2"], lw=0.5))
    ax.set_ylim(0, 5)
    ax.text(ax.get_xlim()[0] + 0.5, 3.86, r"target $\beta$ = 3.8", fontsize=6.5, color=C["ink2"])
    ax.set_xlabel("Nail length per metre run (m/m)")
    ax.set_ylabel(r"Reliability index $\beta$")
    ax.legend(loc="lower right")
    save(fig, "fig_b2_paths")


def fig_designs():
    """Lengths of the four nail rows in every final design (B1 and B2)."""
    designs = json.loads((ROOT / "experiments" / "nail_design" / "designs.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(COL2, 2.1), sharey=True)
    rows = ["upper", "middle", "lower", "toe"]
    cols = {"COBYLA": C["blue"], "agent 1": C["orange"], "agent 2": C["aqua"], "agent 3": C["magenta"]}
    for ax, mode, title in ((axs[0], "fs", "(a) $F \\geq 1.5$"), (axs[1], "beta", "(b) $\\beta \\geq 3.8$")):
        ds = [d for d in designs if d["mode"] == mode]
        w = 0.8 / len(ds)
        for k, d in enumerate(ds):
            who = d["label"].split(" ", 1)[1]
            xs = np.arange(4) + (k - (len(ds) - 1) / 2) * w
            ax.bar(xs, d["lengths"], width=w * 0.92, color=cols[who], label=f"{who} ({sum(d['lengths']) / 1.5:.1f} m/m)",
                   zorder=3)
        ax.axhline(4, color=C["ink2"], lw=0.5, ls=":")
        ax.set_xticks(range(4), rows)
        ax.set_title(title, loc="left", fontsize=8)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left", fontsize=6.5, ncol=2)
        ax.set_ylim(0, 44)
    axs[0].set_ylabel("Nail length (m)")
    fig.subplots_adjust(wspace=0.05)
    save(fig, "fig_designs")


FIGS.update({"b2_paths": fig_b2_paths, "designs": fig_designs})


if __name__ == "__main__":
    for name in (sys.argv[1:] or FIGS):
        FIGS[name]()
