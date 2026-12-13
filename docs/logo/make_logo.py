"""brink logo: a slope with a slip circle and its slices, and the wordmark.

    python docs/logo/make_logo.py

writes brink-logo.svg/.png (icon and wordmark, for the README),
brink-logo-dark.svg/.png (the same with light text, for dark pages) and
brink-icon.svg/.png (the icon alone, square) next to this file.  Text is
written as outlines (svg.fonttype = path), so the SVG looks the same
everywhere.  Original artwork of the brink project (MIT licence).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon  # noqa: E402

matplotlib.rcParams["svg.fonttype"] = "path"
HERE = Path(__file__).resolve().parent

NAVY = "#1b4965"
SAND = "#d9c49b"
MASS = "#c9a96e"
RED = "#c1121f"
SKY = "#eaf2f8"

# ground profile in the unit square: crest, slope, toe
GROUND = np.array([(0.0, 0.64), (0.36, 0.64), (0.70, 0.30), (1.0, 0.30)])
# slip circle through a crest point A and the toe region B, centre on the
# perpendicular bisector of AB
A = np.array([0.17, 0.64])
B = np.array([0.80, 0.30])


def _circle():
    M = 0.5 * (A + B)
    d = B - A
    n = np.array([-d[1], d[0]]) / np.hypot(*d)
    if n[1] < 0:
        n = -n
    C = M + 0.30 * n
    return C, float(np.hypot(*(A - C)))


def ground_y(x):
    return np.interp(x, GROUND[:, 0], GROUND[:, 1])


def draw_icon(ax, x0=0.0, y0=0.0, s=1.0):
    """The icon in the box (x0, y0)-(x0 + s, y0 + s)."""
    def T(P):
        P = np.atleast_2d(P)
        return np.column_stack([x0 + s * P[:, 0], y0 + s * P[:, 1]])
    ax.add_patch(FancyBboxPatch((x0 + 0.02 * s, y0 + 0.02 * s), 0.96 * s, 0.96 * s,
                                boxstyle=f"round,pad=0,rounding_size={0.16 * s}",
                                facecolor=SKY, edgecolor="none", zorder=0))
    clip = FancyBboxPatch((x0 + 0.02 * s, y0 + 0.02 * s), 0.96 * s, 0.96 * s,
                          boxstyle=f"round,pad=0,rounding_size={0.16 * s}",
                          facecolor="none", edgecolor="none", transform=ax.transData)
    ax.add_patch(clip)
    ground = np.vstack([GROUND, [(1.0, 0.0), (0.0, 0.0)]])
    g = ax.add_patch(Polygon(T(ground), closed=True, facecolor=SAND, edgecolor="none", zorder=1))
    g.set_clip_path(clip)
    C, R = _circle()
    a0 = np.arctan2(*(A - C)[::-1])
    a1 = np.arctan2(*(B - C)[::-1])
    if a1 < a0:
        a1 += 2 * np.pi
    t = np.linspace(a0, a1, 200)
    arc = np.column_stack([C[0] + R * np.cos(t), C[1] + R * np.sin(t)])
    # the arc runs below the ground from A to B: the sliding mass
    if np.mean(arc[:, 1]) > np.mean(ground_y(arc[:, 0])):
        t = np.linspace(a0, a1 - 2 * np.pi, 200)
        arc = np.column_stack([C[0] + R * np.cos(t), C[1] + R * np.sin(t)])
    xs = np.linspace(B[0], A[0], 120)
    mass = np.vstack([arc, np.column_stack([xs, ground_y(xs)])])
    ax.add_patch(Polygon(T(mass), closed=True, facecolor=MASS, edgecolor="none", zorder=2))
    # slices
    for x in np.linspace(A[0], B[0], 9)[1:-1]:
        yb = np.interp(x, arc[:, 0][::-1] if arc[0, 0] > arc[-1, 0] else arc[:, 0],
                       arc[:, 1][::-1] if arc[0, 0] > arc[-1, 0] else arc[:, 1])
        P = T(np.array([(x, yb), (x, ground_y(x))]))
        ax.plot(P[:, 0], P[:, 1], color=NAVY, lw=1.1 * s, alpha=0.55, zorder=3,
                solid_capstyle="butt")
    G = T(GROUND)
    (gl,) = ax.plot(G[:, 0], G[:, 1], color=NAVY, lw=3.2 * s, zorder=4, solid_capstyle="butt",
                    solid_joinstyle="round")
    gl.set_clip_path(clip)
    P = T(arc)
    ax.plot(P[:, 0], P[:, 1], color=RED, lw=3.6 * s, zorder=5, solid_capstyle="round")
    # the centre of the slip circle
    c = T(C)[0]
    ax.plot([c[0]], [c[1]], "+", color=RED, ms=9 * s, mew=2.0 * s, zorder=5)


def logo(dark: bool = False):
    """The wordmark; ``dark``: light text for dark page backgrounds."""
    fig = plt.figure(figsize=(5.4, 1.8))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3.0)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_icon(ax, 0.0, 0.0, 1.0)
    ax.text(1.12, 0.47, "brink", fontsize=60, fontweight="bold",
            color="#e8eef3" if dark else NAVY, family="DejaVu Sans", va="center", ha="left")
    ax.text(1.15, 0.13, "limit-equilibrium slope stability", fontsize=11.5,
            color="#aab4bd" if dark else "#555555", family="DejaVu Sans", va="center", ha="left")
    name = "brink-logo-dark" if dark else "brink-logo"
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=200, transparent=True)
    plt.close(fig)


def icon():
    fig = plt.figure(figsize=(2.56, 2.56))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_icon(ax, 0.0, 0.0, 1.0)
    for ext in ("svg", "png"):
        fig.savefig(HERE / f"brink-icon.{ext}", dpi=200, transparent=True)
    plt.close(fig)


if __name__ == "__main__":
    logo()
    logo(dark=True)
    icon()
    print("written to", HERE)
