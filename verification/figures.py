"""Draw the model and the result for one verification problem.

Every per-problem report carries a figure of the actual model: the material
regions exactly as the published mesh defines them, the ground surface, the
water table, the tension crack, the reinforcement elements and the governing
slip surface with its slice discretisation.  A problem whose mechanism the
engine does not model still gets its section drawing, so the reader can see
what was not attempted.

Figures are written as PDF (vector) next to the reports and included with
``\\includegraphics``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from slidevibes.geometry import Circle, PolylineSurface
from slidevibes.lem import build_slices, surface_ground_interval, truncate_at_crack

# a stable, colour-blind-safe-ish palette, assigned by material name
PALETTE = ["#e8c520", "#2fa06a", "#e8622a", "#6b8fbf", "#b07fc4",
           "#7fbf7f", "#d98b8b", "#8f8f8f", "#c9b458", "#4fa3a3"]


def _material_colours(model) -> dict:
    """Colour by the model's own material order (soil1, soil2, ...).

    Slide assigns the same palette in the same order, so the report figure reads
    the same way as the manual's.
    """
    names = [n for n, m in model.materials.items()
             if m.gamma > 0.0 and any(c[1] == n for c in model.cells)]
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(names)}


def draw(ax, model, ground, entry=None, title: str = "", show_slices: bool = True):
    """Draw one model section (and its governing surface, if there is one)."""
    colours = _material_colours(model)

    for reg, (_ids, mat_name) in zip(ground.regions, model.cells):
        ax.add_patch(Polygon(reg.polygon, closed=True, facecolor=colours[mat_name],
                             edgecolor="none", lw=0.0, alpha=1.0, zorder=1,
                             antialiased=False))

    # ground surface
    s = ground.surface
    ax.plot(s[:, 0], s[:, 1], color="k", lw=1.6, zorder=4)

    # water table
    if ground.phreatic is not None and len(ground.phreatic) > 1:
        ax.plot(ground.phreatic[:, 0], ground.phreatic[:, 1], color="#1f5fa8",
                lw=1.3, ls="--", zorder=5, label="water table")
    # piezometric lines (per-material water surfaces)
    pz = {k: v for k, v in (getattr(ground, "water_lines", None) or {}).items()
          if k.startswith("pz")}
    for k, line in pz.items():
        ax.plot(line[:, 0], line[:, 1], color="#1f5fa8", lw=1.1, ls=":", zorder=5)
        ax.text(line[0, 0], line[0, 1], " " + k[2:], color="#1f5fa8", fontsize=6.5,
                va="bottom", zorder=6)

    # tension crack
    if ground.crack_line is not None and len(ground.crack_line) > 1:
        ax.plot(ground.crack_line[:, 0], ground.crack_line[:, 1], color="#8e1b1b",
                lw=1.3, ls="-.", zorder=5,
                label="tension crack (%s)" % (
                    "filled" if ground.crack_water else
                    "dry" if getattr(ground, "crack_water_level", None) is None else
                    "partly filled: %s" % ground.crack_water_level[0]))

    # reinforcement
    try:
        supports = model.supports()
    except Exception:  # noqa: BLE001
        supports = []
    for sup in supports:
        col = {"pile": "#333333", "nail": "#7a4b00", "anchor": "#00008b",
               "geotextile": "#5a2d82"}.get(sup.kind, "#333333")
        ax.plot([sup.head[0], sup.tip[0]], [sup.head[1], sup.tip[1]],
                color=col, lw=2.2, solid_capstyle="butt", zorder=6)
        ax.plot(*sup.head, marker="o", ms=2.6, color=col, zorder=7)
    if supports:
        kinds = sorted({f"{s.kind} (n={sum(1 for x in supports if x.kind == s.kind)})"
                        for s in supports})
        ax.plot([], [], color="#333333", lw=2.2, label=", ".join(kinds))

    # governing slip surface
    best = (entry or {}).get("best") or {}
    vals = best.get("values") or {}
    if best.get("center") and best.get("radius"):
        c = Circle(*best["center"], best["radius"])
        iv = surface_ground_interval(ground, c)
        if iv is not None:
            iv2, crack = truncate_at_crack(ground, c, iv)
            x = np.linspace(iv2[0], iv2[1], 500)
            ax.plot(x, c.y_lower(x), color="#c0392b", lw=2.2, zorder=8,
                    label="critical circle")
            if crack is not None:
                ax.plot([crack.x, crack.x], [crack.y_arc, crack.y_top],
                        color="#c0392b", lw=2.2, zorder=8)
            ax.plot([c.xc], [c.yc], "+", color="#c0392b", ms=9, zorder=9)
            if show_slices:
                try:
                    sl = build_slices(ground, c, n_slices=30, interval=iv2)
                    if sl is not None:
                        for i in range(sl.n_slices):
                            ax.plot([sl.x_mid[i], sl.x_mid[i]],
                                    [sl.y_base[i], sl.y_top[i]],
                                    color="#c0392b", lw=0.3, alpha=0.30, zorder=3)
                except Exception:  # noqa: BLE001
                    pass
    elif best.get("surface"):
        pts = np.array(best["surface"], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color="#c0392b", lw=2.2, zorder=8,
                label="specified non-circular surface")

    # The centre grid is tabulated in the report; drawing it here would only
    # stretch the axes to an empty region above the slope.

    # materials legend
    handles = [Patch(facecolor=colours[n], label=n) for n in colours]
    if ground.phreatic is not None:
        handles.append(Line2D([], [], color="#1f5fa8", ls="--", lw=1.3, label="water table"))
    if pz:
        handles.append(Line2D([], [], color="#1f5fa8", ls=":", lw=1.1,
                              label="piezometric line (ID)"))
    if ground.crack_line is not None:
        handles.append(Line2D([], [], color="#8e1b1b", ls="-.", lw=1.3, label="tension crack"))
    if supports:
        handles.append(Line2D([], [], color="#333333", lw=2.2, label="reinforcement"))
    if best.get("center"):
        handles.append(Line2D([], [], color="#c0392b", lw=2.2, label="critical circle"))
    elif best.get("surface"):
        handles.append(Line2D([], [], color="#c0392b", lw=2.2, label="slip surface"))

    ax.legend(handles=handles, fontsize=6.5, loc="upper left", framealpha=0.92,
              ncol=1, borderpad=0.4, labelspacing=0.3)

    # annotations
    txt = []
    if vals.get("bishop") is not None and np.isfinite(vals["bishop"]):
        txt.append("Bishop %.3f" % vals["bishop"])
    if vals.get("janbu") is not None and np.isfinite(vals["janbu"]):
        txt.append("Janbu %.3f" % vals["janbu"])
    status = (entry or {}).get("status")
    if status is not None and status != "ok":
        txt.append("not modelled")
    if txt:
        ax.text(0.985, 0.02, "\n".join(txt), transform=ax.transAxes, ha="right",
                va="bottom", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9))
    ax.set_title(title, fontsize=8.5, pad=4)

    # limits from the modelled geometry
    allx = np.concatenate([r.polygon[:, 0] for r in ground.regions])
    ally = np.concatenate([r.polygon[:, 1] for r in ground.regions])
    dx, dy = allx.max() - allx.min(), ally.max() - ally.min()
    ax.set_xlim(allx.min() - 0.02 * dx, allx.max() + 0.02 * dx)
    y_lo = ally.min()
    y_hi = max(ally.max(), (best.get("center") or [0, ally.max()])[1] if best.get("center") else ally.max())
    ax.set_ylim(y_lo - 0.05 * dy, y_hi + 0.10 * dy)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (%s)" % ("m" if model.metric else "ft"), fontsize=7)
    ax.set_ylabel("y (%s)" % ("m" if model.metric else "ft"), fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.18, lw=0.4)


def draw_raw(ax, model, title: str = ""):
    """Draw the model straight from its mesh, when Ground cannot be built.

    Used for problems the engine cannot analyse (undrained profiles, unsupported
    strength models): the report still shows what was not attempted.
    """
    colours = _material_colours(model)
    for ids, mat in model.cells:
        try:
            poly = np.array([model.vertices[i] for i in ids], dtype=float)
        except KeyError:
            continue
        ax.add_patch(Polygon(poly, closed=True, facecolor=colours.get(mat, "#cccccc"),
                             edgecolor="none", lw=0.0, antialiased=False, zorder=1))
    ring = np.array([model.vertices[i] for i in model.exterior], dtype=float)
    ax.plot(ring[:, 0], ring[:, 1], color="k", lw=1.2, zorder=4)
    if model.crack_vertices:
        pts = np.array([model.vertices[i] for i in model.crack_vertices], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color="#8e1b1b", ls="-.", lw=1.3, zorder=5,
                label="tension crack")
    if model.water_table:
        pts = np.array([model.vertices[i] for i in model.water_table], dtype=float)
        ax.plot(pts[:, 0], pts[:, 1], color="#1f5fa8", ls="--", lw=1.3, zorder=5,
                label="water table")
    try:
        sup = model.supports()
    except Exception:  # noqa: BLE001
        sup = []
    for sp in sup:
        ax.plot([sp.head[0], sp.tip[0]], [sp.head[1], sp.tip[1]], color="#333333",
                lw=2.0, zorder=6)
    handles = [Patch(facecolor=colours[n], label=n) for n in colours]
    if model.water_table:
        handles.append(Line2D([], [], color="#1f5fa8", ls="--", lw=1.3, label="water table"))
    if model.crack_vertices:
        handles.append(Line2D([], [], color="#8e1b1b", ls="-.", lw=1.3, label="tension crack"))
    if sup:
        handles.append(Line2D([], [], color="#333333", lw=2.0, label="reinforcement"))
    ax.legend(handles=handles, fontsize=6.5, loc="upper left", framealpha=0.92)
    ax.text(0.985, 0.02, "not modelled", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=7,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6", alpha=0.9))
    ax.set_title(title, fontsize=8.5, pad=4)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (%s)" % ("m" if model.metric else "ft"), fontsize=7)
    ax.set_ylabel("y (%s)" % ("m" if model.metric else "ft"), fontsize=7)
    ax.tick_params(labelsize=6.5)
    ax.grid(alpha=0.18, lw=0.4)


def make_figure(model, ground, entry, path_pdf: Path, title: str) -> Path:
    """Write one model figure (vector PDF) and return its path."""
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    if ground is None:
        draw_raw(ax, model, title)
    else:
        draw(ax, model, ground, entry, title)
    fig.tight_layout(pad=0.4)
    path_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_pdf, bbox_inches="tight")
    plt.close(fig)
    return path_pdf
