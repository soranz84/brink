"""Generate the figures for the Verification Problem #3 report."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidevibes import Circle
from slidevibes.geometry import circle_ground_interval
from slidevibes.lem import build_slices, bishop
from verification.run_vp03 import (LOWER_LINE, PUBLISHED_CRITICAL, UPPER_LINE,
                                   make_ground)

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "results" / "vp03.json").read_text())

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
COL = {"soil1": "#e8c520", "soil2": "#2fa06a", "soil3": "#e8622a"}


def fig_geometry():
    g = make_ground()
    fig, ax = plt.subplots(figsize=(9.8, 4.9), dpi=200)
    label_at = {"soil1": (61.5, 33.4), "soil2": (62.5, 27.6), "soil3": (56.0, 21.6)}
    for reg in g.regions:
        ax.fill(*zip(*reg.polygon), color=COL[reg.material.name], alpha=0.85,
                zorder=1, lw=0)
        c = reg.material
        tag = (c.name + ": $c'$=" + f"{c.c:g}" + " kPa, "
               + r"$\phi'$=" + f"{c.phi:g}" + r"$^\circ$")
        cx, cy = label_at[c.name]
        ax.text(cx, cy, tag, fontsize=8.5, ha="center", va="center", zorder=4,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

    for pts, style in ((SURFACE, dict(color="k", lw=1.6)),
                       (UPPER_LINE, dict(color="#333", lw=1.0, ls="-")),
                       (LOWER_LINE, dict(color="#333", lw=1.0, ls="-"))):
        ax.plot(*zip(*pts), zorder=3, **style)

    for label, (xc, yc, R, style) in {
        "SlideVibes grid optimum (Bishop)": (*RES["refined"]["center"], RES["refined"]["radius"],
                                             ("-", "#8e1b1b")),
        "Slide published critical (Bishop)": (PUBLISHED_CRITICAL["xc"], PUBLISHED_CRITICAL["yc"],
                                              PUBLISHED_CRITICAL["R"], ("--", "#1f3f8f")),
    }.items():
        iv = circle_ground_interval(g, Circle(xc, yc, R))
        circ = Circle(xc, yc, R)
        th_a = np.arctan2(circ.y_lower(iv[0]) - yc, iv[0] - xc)
        th_b = np.arctan2(circ.y_lower(iv[1]) - yc, iv[1] - xc)
        th = np.linspace(th_a, th_b, 400)
        ax.plot(xc + R * np.cos(th), yc + R * np.sin(th), style[0], color=style[1],
                lw=2.0, zorder=5, label=label)
        ax.plot([xc], [yc], "+", color=style[1], ms=9, zorder=6)

    for x, y in SURFACE:
        ax.annotate(f"({x:.0f}, {y:.0f})", (x, y), textcoords="offset points",
                    xytext=(0, 8), fontsize=8, ha="center", zorder=7,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.6", alpha=0.9))
    for x, y in [(40.0, 27.0), (50.0, 29.0), (54.0, 31.0), (52.0, 24.0)]:
        ax.annotate(f"({x:.0f}, {y:.0f})", (x, y), textcoords="offset points",
                    xytext=(0, -13), fontsize=7.5, ha="center", zorder=7, color="#333",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="0.75", alpha=0.9))

    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(15, 76)
    ax.set_ylim(17.5, 47)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp03_geometry.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


def fig_convergence():
    """Slice-count convergence with and without boundary-aligned edges."""
    g = make_ground()
    pub = Circle(PUBLISHED_CRITICAL["xc"], PUBLISHED_CRITICAL["yc"], PUBLISHED_CRITICAL["R"])
    ns = [10, 20, 30, 40, 60, 80, 120, 160, 240]
    aligned = [bishop(build_slices(g, pub, n_slices=n)) for n in ns]
    raw = [bishop(build_slices(g, pub, n_slices=n, align_boundaries=False)) for n in ns]

    fig, ax = plt.subplots(figsize=(8.4, 4.3), dpi=200)
    ax.semilogx(ns, raw, "s--", color="#b04040", lw=1.5, ms=5,
                label="uniform slice edges (earlier version)")
    ax.semilogx(ns, aligned, "o-", color="#1f5fa8", lw=1.7, ms=5,
                label="edges aligned to material boundaries (default)")
    ax.axhline(1.405, color="#1a1a1a", lw=1.3, ls=":", label="Slide published Bishop FoS = 1.405")
    ax.axhline(1.406, color="#2fa06a", lw=1.0, ls="-.", label="ACADS mean Bishop (16 programs) = 1.406")
    ax.set_xlabel("number of slices")
    ax.set_ylabel("Bishop factor of safety")
    ax.set_title("Published critical circle, ACADS 1(c) (three materials)", fontsize=9)
    ax.set_ylim(1.395, 1.43)
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp03_convergence.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_geometry()
    fig_convergence()
