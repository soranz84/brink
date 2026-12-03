"""Generate the figures for the Verification Problem #1 report."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidevibes import Circle, Ground, Material, Region
from slidevibes.lem import build_slices, bishop

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "results" / "vp01.json").read_text())

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0


def make_ground():
    poly = SURFACE + [(70.0, BASE_Y), (20.0, BASE_Y)]
    mat = Material("soil", 20.0, 3.0, 19.6)
    return Ground(np.array(SURFACE), [Region(mat, np.array(poly))],
                  base_y=BASE_Y, pwp_ratio=0.0)


def fig_geometry():
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
    xs = [p[0] for p in SURFACE] + [70.0, 20.0, 20.0]
    ys = [p[1] for p in SURFACE] + [BASE_Y, BASE_Y, 25.0]
    ax.fill(xs, ys, color="#d8c56a", alpha=0.55, zorder=0, label="soil ($c'=3$ kPa, $\\phi'=19.6^\\circ$, $\\gamma=20$ kN/m$^3$)")
    ax.plot([p[0] for p in SURFACE], [p[1] for p in SURFACE], "k-", lw=1.6)
    ax.plot([20, 70], [BASE_Y, BASE_Y], "k:", lw=1.2, alpha=0.7)

    from slidevibes.geometry import circle_ground_interval
    for label, (xc, yc, R, style) in {
        "SlideVibes critical (Bishop)": (RES["refined"]["center"][0], RES["refined"]["center"][1],
                                        RES["refined"]["radius"], ("-", "#c0392b")),
        "Slide published critical (Bishop)": (29.104, 55.527, 30.527, ("--", "#1f5fa8")),
    }.items():
        # draw only the segment of the arc that actually bounds the sliding mass
        ground = make_ground()
        iv = circle_ground_interval(ground, Circle(xc, yc, R))
        th_a = np.arctan2(float(ground.y_top(np.array([iv[0]]))[0]) - yc, iv[0] - xc)
        th_b = np.arctan2(float(ground.y_top(np.array([iv[1]]))[0]) - yc, iv[1] - xc)
        th = np.linspace(th_a, th_b, 400)
        ax.plot(xc + R * np.cos(th), yc + R * np.sin(th), style[0], color=style[1],
                lw=1.8, label=label)
        ax.plot([xc], [yc], "+", color=style[1], ms=8)

    for x, y in SURFACE:
        ax.annotate(f"({x:.0f}, {y:.0f})", (x, y), textcoords="offset points",
                    xytext=(0, -14), fontsize=8, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.9))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(17, 74)
    ax.set_ylim(16, 66)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp01_geometry.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


def fig_fos_curve():
    ground = make_ground()
    # grid centre closest to the published critical centre
    gx = 22.8 + np.round((29.104 - 22.8) / 1.045) * 1.045
    gy = 42.3 + np.round((55.527 - 42.3) / 1.015) * 1.015
    sys.path.insert(0, str(ROOT))
    from slidevibes.gridsearch import radii_for_center
    c = np.array([gx, gy])
    radii = radii_for_center(ground, c, 11)
    fos = []
    for r in radii:
        sl = build_slices(ground, Circle(gx, gy, float(r)), n_slices=80)
        fos.append(bishop(sl) if sl else np.nan)
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
    ax.plot(radii, fos, "o-", color="#1f5fa8", lw=1.6, ms=5, label="grid samples (Bishop)")
    ax.axhline(0.987, color="#c0392b", lw=1.4, ls="--", label="Slide published Bishop FoS = 0.987")
    ax.set_xlabel("circle radius R (m)  — grid centre nearest to the published critical centre")
    ax.set_ylabel("Bishop factor of safety")
    ax.set_title(f"Grid centre ({gx:.3f}, {gy:.3f})", fontsize=9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp01_radius_scan.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_geometry()
    fig_fos_curve()
