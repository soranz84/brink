"""Generate the figures for the Verification Problem #2 report."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from slidevibes import Circle, Ground, Material, Region
from slidevibes.geometry import circle_ground_interval
from slidevibes.lem import truncate_at_crack

ROOT = Path(__file__).resolve().parent.parent
RES = json.loads((ROOT / "results" / "vp02.json").read_text())

SURFACE = [(20.0, 25.0), (30.0, 25.0), (50.0, 35.0), (70.0, 35.0)]
BASE_Y = 20.0
CRACK = RES["crack_depth_m"]


def make_ground():
    poly = SURFACE + [(70.0, BASE_Y), (20.0, BASE_Y)]
    mat = Material("soil", 20.0, 32.0, 10.0)
    return Ground(np.array(SURFACE), [Region(mat, np.array(poly))],
                  base_y=BASE_Y, pwp_ratio=0.0,
                  crack_depth=CRACK, crack_water=True)


def fig_geometry():
    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=200)
    xs = [p[0] for p in SURFACE] + [70.0, 20.0, 20.0]
    ys = [p[1] for p in SURFACE] + [BASE_Y, BASE_Y, 25.0]
    ax.fill(xs, ys, color="#d8c56a", alpha=0.55, zorder=0,
            label="soil ($c'=32$ kPa, $\\phi'=10^\\circ$, $\\gamma=20$ kN/m$^3$)")
    # tension-crack zone shading
    zx = np.array([20, 30, 50, 70])
    for a, b in [(20, 30), (30, 50), (50, 70)]:
        zt = np.linspace(a, b, 8)
        ax.fill_between(zt, np.interp(zt, zx, [25, 25, 35, 35]) - CRACK,
                        np.interp(zt, zx, [25, 25, 35, 35]),
                        color="#1f5fa8", alpha=0.18, zorder=1)
    ax.plot([p[0] for p in SURFACE], [p[1] for p in SURFACE], "k-", lw=1.6)
    zone = np.array([(20, 21), (30, 21), (50, 31), (70, 31)])
    ax.plot(zone[:, 0], zone[:, 1], "b--", lw=1.2, alpha=0.8)
    ax.plot([20, 70], [BASE_Y, BASE_Y], "k:", lw=1.2, alpha=0.7)

    ground = make_ground()
    for label, (xc, yc, R, style) in {
        "SlideVibes critical (Bishop)": (RES["refined"]["center"][0], RES["refined"]["center"][1],
                                         RES["refined"]["radius"], ("-", "#c0392b")),
        "Slide published critical (Bishop)": (37.562, 43.223, 20.228, ("--", "#1f5fa8")),
    }.items():
        iv = circle_ground_interval(ground, Circle(xc, yc, R))
        iv2, crack = truncate_at_crack(ground, Circle(xc, yc, R), iv)
        circ = Circle(xc, yc, R)
        th_a = np.arctan2(circ.y_lower(iv2[0]) - yc, iv2[0] - xc)
        th_b = np.arctan2(circ.y_lower(iv2[1]) - yc, iv2[1] - xc)
        if th_b < th_a:
            th_a, th_b = th_b, th_a
        th = np.linspace(th_a, th_b, 300)
        ax.plot(xc + R * np.cos(th), yc + R * np.sin(th), style[0], color=style[1],
                lw=1.8, label=label)
        # crack face (vertical)
        ax.plot([crack.x, crack.x], [crack.y_arc, crack.y_top], style[0],
                color=style[1], lw=1.8)
        ax.plot([xc], [yc], "+", color=style[1], ms=8)

    for x, y in SURFACE:
        ax.annotate(f"({x:.0f}, {y:.0f})", (x, y), textcoords="offset points",
                    xytext=(0, -14), fontsize=8, ha="center",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.6", alpha=0.9))
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_xlim(15, 76)
    ax.set_ylim(16.5, 47)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.95)
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp02_geometry.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


def fig_fos_curve():
    ground = make_ground()
    gx = 31.0 + np.round((37.562 - 31.0) / 0.8) * 0.8
    gy = 34.0 + np.round((43.223 - 34.0) / 0.75) * 0.75
    from slidevibes.gridsearch import radii_for_center
    from slidevibes.lem import build_slices, bishop
    from slidevibes.lem import truncate_at_crack, crack_loads
    c = np.array([gx, gy])
    radii = radii_for_center(ground, c, 11)
    fos = []
    for r in radii:
        circle = Circle(gx, gy, float(r))
        iv = circle_ground_interval(ground, circle)
        iv, crack = truncate_at_crack(ground, circle, iv)
        loads = crack_loads(ground, crack) if crack else None
        sl = build_slices(ground, circle, n_slices=80, interval=iv)
        fos.append(bishop(sl, loads=loads, circle=circle) if sl is not None else np.nan)
    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=200)
    ax.plot(radii, fos, "o-", color="#1f5fa8", lw=1.6, ms=5, label="grid samples (Bishop)")
    ax.axhline(1.596, color="#c0392b", lw=1.4, ls="--", label="Slide published Bishop FoS = 1.596")
    ax.set_ylim(0.0, 8.0)
    ax.set_xlabel(f"circle radius R (m)  (centre ({gx:.2f}, {gy:.2f}), nearest grid node to published; y-axis clipped)")
    ax.set_ylabel("Bishop factor of safety (crack-corrected)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp02_radius_scan.pdf"
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    fig_geometry()
    fig_fos_curve()
