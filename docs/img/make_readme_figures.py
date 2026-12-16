"""Figures for the README (16 Dec 2026), all made by brink itself from its
examples and verification results; run again after a change:

    python docs/img/make_readme_figures.py

* readme_grid.png        ACADS 1(a), grid search, every method's critical circle
* readme_lambda.png      the Spencer/GLE equilibrium curves of that result
* readme_noncircular.png ACADS 1(a), optimised path search
* readme_nails.png       a slope with soil nails
* readme_verification[_dark].png  brink against the published values of the
  Slide2 verification manual (every comparison of the current batch)
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

# reference palette (dataviz skill, references/palette.md)
LIGHT = dict(surface="#ffffff", ink="#191919", ink2="#666666", grid="#e7e7e7", axis="#c2c2c2",
             series="#257de0", neutral="#9c9c9c", band="#eef4fc")
DARK = dict(surface="#191919", ink="#efefef", ink2="#9c9c9c", grid="#303030", axis="#474747",
            series="#338ced", neutral="#666666", band="#1c2a3a")


def brink_figures() -> None:
    import brink.api as b
    from brink.plot import equilibrium_figure
    ex = ROOT / "brink" / "examples"
    r = b.run(str(ex / "acads_1a.yaml"), processes=None)
    b.plot(str(ex / "acads_1a.yaml"), r, OUT / "readme_grid.png",
           title="ACADS 1(a): grid search, critical circle of each method")
    equilibrium_figure(r, OUT / "readme_lambda.png", title="ACADS 1(a), Spencer and GLE")
    r = b.run(str(ex / "nail_design_case.yaml"), processes=None)
    b.plot(str(ex / "nail_design_case.yaml"), r, OUT / "readme_nails.png",
           title="Soil nails: critical circle and nail forces")
    r = b.run(str(ex / "acads_1a_noncircular.yaml"), processes=None)
    b.plot(str(ex / "acads_1a_noncircular.yaml"), r, OUT / "readme_noncircular.png",
           title="ACADS 1(a): optimised non-circular path search")


def verification_chart(theme: dict, path: Path) -> dict:
    import json

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from compare_methods import comparisons
    comp = comparisons(json.loads((ROOT / "results" / "slim" / "batch.json").read_text()))
    rows = sorted(((ours / pub - 1) * 100, ok) for (pid, m), (ours, pub, ok) in comp.items())
    d = np.array([r[0] for r in rows])
    ok = np.array([r[1] for r in rows])
    lim = 6.0
    x = np.arange(d.size)
    t = theme
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10})
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])
    ax.axhspan(-0.5, 0.5, color=t["band"], zorder=0, lw=0)
    ax.axhline(0, color=t["axis"], lw=1, zorder=1)
    inside = np.abs(d) <= lim
    ax.scatter(x[~ok & inside], d[~ok & inside], s=16, color=t["neutral"], zorder=2, lw=0)
    ax.scatter(x[ok], d[ok], s=16, color=t["series"], zorder=3, lw=0)
    for sgn, mk, va in ((1, "^", "bottom"), (-1, "v", "top")):
        sel = np.where(sgn * d > lim)[0]
        if sel.size:
            ax.scatter(x[sel], np.full(sel.size, sgn * lim), marker=mk, s=22, color=t["neutral"],
                       zorder=2, lw=0)
            ax.text(x[sel].mean(), sgn * (lim + 0.45), f"{sel.size} beyond {lim:.0f}%",
                    ha="center", va=va, color=t["ink2"], fontsize=8.5)
    dc = np.where(inside, d, np.sign(d) * lim)
    ax.set_ylim(-lim - 1.2, lim + 1.2)
    ax.set_xlim(-3, d.size + 2)
    ax.set_xticks([])
    ax.set_ylabel("brink vs published (%)", color=t["ink2"])
    ax.tick_params(colors=t["ink2"], length=0)
    ax.yaxis.grid(True, color=t["grid"], lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    n_ok, n = int(ok.sum()), int(d.size)
    ax.set_title(f"{n_ok} of {n} published factors of safety reproduced within 0.5% (or 0.005)",
                 loc="left", color=t["ink"], fontsize=11.5, pad=10)
    i_ok = int(np.where(ok)[0][len(np.where(ok)[0]) // 2])
    ax.annotate("within the rule", (x[i_ok], dc[i_ok]), xytext=(x[i_ok] - 40, 3.2),
                color=t["ink"], fontsize=9.5, arrowprops=dict(arrowstyle="-", color=t["ink2"], lw=0.8))
    i_no = int(np.where(~ok & inside & (d > 1))[0][-1])
    ax.annotate("outside it", (x[i_no], d[i_no]), xytext=(x[i_no] - 70, 4.2),
                color=t["ink"], fontsize=9.5, arrowprops=dict(arrowstyle="-", color=t["ink2"], lw=0.8))
    ax.text(1.0, -0.12, "Each dot: one method of one problem of the Slide2 verification manual, "
            "sorted; shaded band: 0.5%.", transform=ax.transAxes, ha="right",
            color=t["ink2"], fontsize=8)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["surface"])
    plt.close(fig)
    return {"within": n_ok, "total": n, "beyond_6pct": int(np.sum(np.abs(d) > lim))}


if __name__ == "__main__":
    print(verification_chart(LIGHT, OUT / "readme_verification.png"))
    verification_chart(DARK, OUT / "readme_verification_dark.png")
    if "--chart-only" not in sys.argv:
        brink_figures()
    print("done")
