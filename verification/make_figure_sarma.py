"""Figure for the Sarma report: brink's optimised wedges against Slide's
(Sarma #007, and #005 with fixed angles).

    python verification/make_figure_sarma.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

import sarma_check as sc  # noqa: E402
from brink import sarma  # noqa: E402
from brink.slim import read_slim  # noqa: E402
from brink.slimmodel import build_ground  # noqa: E402

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False})


def panel(ax, path, title, optimise, legend_loc="upper right"):
    model = read_slim(str(path))
    ground = build_ground(model)
    res = sc.read_s01(path)
    sl = res["slices"]
    base = np.column_stack([sl[:, 0], sl[:, 3]])
    tops = np.column_stack([sl[:, 1], sl[:, 2]])
    o = np.argsort(base[:, 0])
    base, tops = base[o], tops[o]
    for reg in ground.regions:
        p = np.vstack([reg.polygon, reg.polygon[:1]])
        ax.fill(p[:, 0], p[:, 1], color="#efe6d4", ec="#b8a98a", lw=0.4)
    if ground.phreatic is not None:
        ax.plot(*ground.phreatic.T, color="#257de0", lw=0.8, label="water table")
    ax.plot(*base.T, color="#191919", lw=1.2)
    slide_A = sarma.build_wedges(ground, base, tops=tops).A
    for j in range(1, len(base) - 1):
        ax.plot([base[j, 0], slide_A[j, 0]], [base[j, 1], slide_A[j, 1]], color="#f47230",
                lw=1.6, alpha=0.7, label="Slide" if j == 1 else None)
    if optimise:
        wd, r, info = sarma.optimise_angles(ground, base, side_strength=None)
        F = r.factor_of_safety
        lab = f"brink, own optimisation (F = {F:.4f})"
    else:
        wd = sarma.build_wedges(ground, base, tops=tops,
                                side_strength=sc.surface_strengths(model))
        F = sarma.factor_of_safety(ground, wd).factor_of_safety
        lab = f"brink, Slide's angles (F = {F:.4f})"
    for j in range(1, len(base) - 1):
        ax.plot([base[j, 0], wd.A[j, 0]], [base[j, 1], wd.A[j, 1]], color="#191919",
                lw=0.6, ls=(0, (3, 1.5)), label=lab if j == 1 else None)
    ax.set_title(f"{title}: Slide F = {res['fs_global']}", loc="left", fontsize=8)
    ax.set_aspect("equal")
    x0, x1 = base[:, 0].min(), base[:, 0].max()
    ax.set_xlim(x0 - 0.08 * (x1 - x0), x1 + 0.08 * (x1 - x0))
    y0 = base[:, 1].min()
    y1 = max(slide_A[:, 1].max(), wd.A[:, 1].max())
    ax.set_ylim(y0 - 0.1 * (y1 - y0), y1 + 0.15 * (y1 - y0))
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=6.5, frameon=False, loc=legend_loc)


def main():
    d = sc.DEFAULT_DIR
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
    panel(axs[0], d / "slope stability sarma #007.slim", "#007 (optimised angles)", True)
    panel(axs[1], d / "slope stability sarma #005.slim", "#005 (user-defined angles)", False, "lower right")
    fig.tight_layout()
    out = ROOT / "report" / "figs"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "sarma_wedges.pdf", bbox_inches="tight")
    print("wrote", out / "sarma_wedges.pdf")


if __name__ == "__main__":
    main()
