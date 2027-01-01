"""Figures of a brink model and its result, for the user and for an agent to
show: the material regions with their properties, the ground surface, the
water table, the search grid, and for a result the critical surface of each
method with the slices of the governing one and the factors of safety.

matplotlib is imported only when a figure is drawn.
Every figure has axes in m, a legend and a title; nothing is drawn that is
not in the model or the result.
"""
from __future__ import annotations

import math

import numpy as np

from .tables import all_warnings

_COLOURS = ["#c9b28f", "#a3b18a", "#d4a373", "#b7b7a4", "#cdb4db", "#e9c46a", "#94b0b3", "#ddbea9"]
_METHOD_STYLE = {"bishop": ("#1b4965", "-"), "spencer": ("#c1121f", "--"), "gle": ("#6a4c93", "-."),
                 "janbu_corrected": ("#2a9d8f", ":"), "ordinary": ("#6c757d", (0, (5, 1, 1, 1))),
                 "sarma": ("#bc6c25", (0, (3, 1)))}
_LABEL = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE", "janbu_corrected": "Janbu corr.",
          "ordinary": "Ordinary", "sarma": "Sarma"}


def _plt():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:      # pragma: no cover - depends on the installation
        raise RuntimeError("figures need matplotlib: pip install matplotlib") from e
    return plt


def _boundary_part(S, base_y, b):
    """[x, y] points of the part of the model boundary a seepage boundary
    condition ``b`` names (format 0.5)."""
    x0, x1 = float(S[0, 0]), float(S[-1, 0])
    if b["where"] in ("left", "right"):
        x = x0 if b["where"] == "left" else x1
        top = float(S[0, 1] if b["where"] == "left" else S[-1, 1])
        lo, hi = b.get("y", (base_y, top))
        return np.array([[x, max(lo, base_y)], [x, min(hi, top)]])
    lo, hi = b.get("x", (x0, x1))
    xs = np.linspace(max(lo, x0), min(hi, x1), 200)
    if b["where"] == "base":
        return np.column_stack([xs, np.full(xs.shape, base_y)])
    xs = np.unique(np.concatenate([xs, S[(S[:, 0] > xs[0]) & (S[:, 0] < xs[-1]), 0]]))
    return np.column_stack([xs, np.interp(xs, S[:, 0], S[:, 1])])


def _draw_seepage(ax, model, S):
    """Seepage model (format 0.5): the boundary conditions where they act,
    the water table derived from the solution and pore-pressure contours,
    and each material's conductivity in the legend."""
    from matplotlib.patches import Patch
    d = model.data
    base_y = float(d["geometry"]["base_y"])
    handles = []
    style = {"total_head": dict(color="#08519c", lw=4.0, alpha=0.8),
             "seepage_face": dict(color="#41b6c4", lw=4.0, ls=(0, (2, 1.2))),
             "infiltration": dict(color="#31a354", lw=4.0, ls=(0, (4, 1.5)))}
    seen = set()
    for b in d["water"]["seepage"]["boundaries"]:
        P = _boundary_part(S, base_y, b)
        kind = next(k for k in style if k in b)
        ax.plot(P[:, 0], P[:, 1], zorder=6, solid_capstyle="butt", **style[kind])
        if kind == "total_head":
            m = P[len(P) // 2]
            ax.annotate(f"h = {b['total_head']:g} m", m, xytext=(4, 4), textcoords="offset points",
                        fontsize=7, color=style[kind]["color"], zorder=8)
        if kind not in seen:
            seen.add(kind)
            lab = {"total_head": "fixed total head", "seepage_face": "seepage face",
                   "infiltration": "infiltration"}[kind]
            handles.append(ax.plot([], [], **style[kind], label=lab)[0])
    g = model.ground
    if g.pore_grid is not None:
        f = g.pore_grid
        tri = f._tri
        u = f.pore_pressure(f.xy[:, 0], f.xy[:, 1])
        if np.max(u) > 0:
            levels = np.linspace(0, np.max(u), 9)[1:-1]
            cs = ax.tricontour(tri, u, levels=levels, colors="#1d70b8", linewidths=0.6,
                               alpha=0.7, zorder=3)
            ax.clabel(cs, fmt="%.0f", fontsize=6)
            handles.append(ax.plot([], [], color="#1d70b8", lw=0.6, alpha=0.7,
                                   label="pore pressure from the seepage solution (kPa)")[0])
        if g.phreatic is not None:
            W = np.asarray(g.phreatic, float)
            (h,) = ax.plot(W[:, 0], W[:, 1], color="#1d70b8", lw=1.3, ls="--", zorder=5,
                           label="water table from the seepage solution")
            handles.append(h)
    for n, m in d["materials"].items():
        hy = m.get("hydraulic")
        if hy:
            extra = "" if hy.get("model", "constant") == "constant" else f", {hy['model']}"
            handles.append(Patch(facecolor="none", edgecolor="none",
                                 label=f"{n}: $k_s$ {hy['ks']:.3g} m/s{extra}"))
    return handles


def _load_tails(d, S, span=None) -> list:
    """The tails of the load arrows (and room for a label above them), so
    that the frame shows the arrows whole."""
    span = span or max(float(np.ptp(S[:, 0])), float(np.ptp(S[:, 1])), 1e-9)
    L = 0.08 * span
    out = []
    for ld in d.get("loads") or []:
        a = np.radians(float(ld.get("direction", 270)))
        u = np.array([np.cos(a), np.sin(a)])
        for p in ([ld["point"]] if ld["type"] == "point" else ld["points"]):
            tail = np.asarray(p, float) - L * u
            out.append(np.array([tail, tail + [0.0, 0.03 * span]]))
    return out


def _draw_loads(ax, d, S, span=None) -> list:
    """Arrows of the surface loads, ending on the ground where they act:
    distributed loads as a row of arrows scaled by the intensity, point
    loads as one heavier arrow, labelled with the magnitude."""
    loads = d.get("loads") or []
    if not loads:
        return []
    span = span or max(float(np.ptp(S[:, 0])), float(np.ptp(S[:, 1])), 1e-9)
    L = 0.08 * span                       # length of the largest arrow
    qmax = max([max(ld["intensity"]) for ld in loads if ld["type"] == "distributed"] or [1.0]) or 1.0
    kw = dict(length_includes_head=True, zorder=8)
    handles = []
    for ld in loads:
        a = np.radians(float(ld.get("direction", 270)))
        u = np.array([np.cos(a), np.sin(a)])
        if ld["type"] == "point":
            tip = np.asarray(ld["point"], float)
            tail = tip - L * u
            ax.arrow(*tail, *(L * u), width=0.006 * span, head_width=0.025 * span,
                     head_length=0.03 * span, color="#6a040f", **kw)
            ax.annotate(f"{ld['magnitude']:g} kN/m", tail, textcoords="offset points",
                        xytext=(3, 3), fontsize=7, color="#6a040f", zorder=8)
            continue
        (x1, y1), (x2, y2) = ld["points"]
        q1, q2 = ld["intensity"]
        n = max(3, int(abs(x2 - x1) / span * 40) + 1)
        for t in np.linspace(0, 1, n):
            q = q1 + t * (q2 - q1)
            if q <= 0:
                continue
            tip = np.array([x1 + t * (x2 - x1), y1 + t * (y2 - y1)])
            ln = L * q / qmax
            ax.arrow(*(tip - ln * u), *(ln * u), width=0.002 * span, head_width=0.012 * span,
                     head_length=min(0.015 * span, 0.5 * ln), color="#9d0208", **kw)
        tails = [np.array([x1, y1]) - L * q1 / qmax * u, np.array([x2, y2]) - L * q2 / qmax * u]
        ax.plot([tails[0][0], tails[1][0]], [tails[0][1], tails[1][1]], color="#9d0208", lw=0.8,
                zorder=8)
    if any(ld["type"] == "distributed" for ld in loads):
        handles.append(ax.plot([], [], color="#9d0208", lw=1.2,
                               label="distributed loads (kPa per horizontal m), "
                                     f"largest {qmax:g} kPa")[0])
    if any(ld["type"] == "point" for ld in loads):
        handles.append(ax.plot([], [], color="#6a040f", lw=2.4, label="point loads (kN/m)")[0])
    return handles


def _draw_model(ax, model, span=None):
    """The model; ``span`` is the width shown (default: the whole model), to
    which the load arrows are scaled."""
    from matplotlib.patches import Patch, Polygon
    d = model.data
    names = list(d["materials"])
    col = {n: _COLOURS[i % len(_COLOURS)] for i, n in enumerate(names)}
    handles = []
    for r in reversed(d["regions"]):     # first region on top (it wins at overlaps)
        ax.add_patch(Polygon(np.asarray(r["polygon"], float), closed=True,
                             facecolor=col[r["material"]], edgecolor="#555555", lw=0.6, zorder=1))
    for n in names:
        m = d["materials"][n]
        gs = f", $\\gamma_{{sat}}$ {m['unit_weight_saturated']:g}" if "unit_weight_saturated" in m else ""
        cp = m.get("cohesion_profile")
        ctxt = f"c {m['cohesion']:g} kPa"
        if cp:
            ref = f"below y = {cp['datum']:g} m" if "datum" in cp else "below layer top"
            ctxt += f" {'+' if cp['rate'] >= 0 else '−'} {abs(cp['rate']):g} kPa/m × depth {ref}"
        handles.append(Patch(facecolor=col[n], edgecolor="#555555",
                             label=f"{n}: $\\gamma$ {m['unit_weight']:g}{gs} kN/m$^3$, "
                                   f"{ctxt}, $\\phi$ {m['friction_angle']:g}°"))
    S = np.asarray(d["geometry"]["ground_surface"], float)
    ax.plot(S[:, 0], S[:, 1], color="black", lw=1.4, zorder=4)
    w = d.get("water") or {}
    if "water_table" in w:
        W = np.asarray(w["water_table"], float)
        rd = d.get("rapid_drawdown")
        (h,) = ax.plot(W[:, 0], W[:, 1], color="#1d70b8", lw=1.3, zorder=5,
                       label="water table before drawdown" if rd else "water table")
        handles.append(h)
        xs = np.linspace(S[0, 0], S[-1, 0], 800)
        wt, gt = np.interp(xs, W[:, 0], W[:, 1]), np.interp(xs, S[:, 0], S[:, 1])
        ax.fill_between(xs, gt, wt, where=wt > gt + 1e-9, color="#9ecae1", alpha=0.7, zorder=2,
                        lw=0)
        if rd:
            from .drawdown import RDD_NAMES
            from .model import DRAWDOWN_METHODS
            A = np.asarray(rd["water_table_after"], float)
            (h,) = ax.plot(A[:, 0], A[:, 1], color="#1d70b8", lw=1.3, ls="--", zorder=5,
                           label=f"water table after drawdown "
                                 f"({RDD_NAMES[DRAWDOWN_METHODS[rd['method']]]}; "
                                 f"undrained: {', '.join(sorted(rd['undrained_materials']))})")
            handles.append(h)
    if "ru" in w:
        handles.append(Patch(facecolor="none", edgecolor="none", label=f"pore pressure: $r_u$ = {w['ru']:g}"))
    if "seepage" in w:
        handles += _draw_seepage(ax, model, S)
    for i, wl in enumerate(d.get("weak_layers") or []):
        W = np.asarray(wl["polyline"], float)
        mat = d["materials"][wl["material"]]
        (h,) = ax.plot(W[:, 0], W[:, 1], color="#8d0801", lw=1.6, zorder=5,
                       label=f"weak layer {wl.get('name', i + 1)}: c {mat['cohesion']:g} kPa, "
                             f"$\\phi$ {mat['friction_angle']:g}°")
        handles.append(h)
    handles += _draw_loads(ax, d, S, span)
    if model.supports:
        kinds = set()
        for s, raw in zip(model.supports, d.get("supports") or []):
            (hx, hy), (tx, ty) = s.head, s.tip
            if s.kind == "geotextile":
                ax.plot([hx, tx], [hy, ty], color="#2d6a4f", lw=1.6, zorder=6)
                if s.anchorage in ("face", "both"):
                    ax.plot([hx], [hy], "|", color="#2d6a4f", ms=8, mew=2, zorder=6)
                if s.anchorage in ("embedded", "both"):
                    ax.plot([tx], [ty], "|", color="#2d6a4f", ms=8, mew=2, zorder=6)
                kinds.add((s.kind, raw.get("application", "passive")))
                continue
            if s.kind == "pile":
                ax.plot([hx, tx], [hy, ty], color="#7f5539", lw=3.0, solid_capstyle="butt",
                        zorder=6)
                kinds.add((s.kind, raw.get("application", "passive")))
                continue
            ax.plot([hx, tx], [hy, ty], color="#3d405b", lw=1.0, zorder=6)
            if s.kind == "anchor" and np.isfinite(s.bond_length):
                f = 1.0 - s.bond_length / s.length       # bonded part, from the tip
                ax.plot([hx + f * (tx - hx), tx], [hy + f * (ty - hy), ty], color="#3d405b",
                        lw=3.0, solid_capstyle="butt", zorder=6)
            ax.plot([hx], [hy], "s", color="#3d405b", ms=3.5, zorder=6)
            kinds.add((s.kind, raw.get("application", "passive")))
        for kind, app in sorted(kinds):
            if kind == "geotextile":
                handles.append(ax.plot([], [], color="#2d6a4f", lw=1.6,
                                       label=f"geotextiles ({app}; bar: anchored end)")[0])
                continue
            if kind == "pile":
                handles.append(ax.plot([], [], color="#7f5539", lw=3.0, label=f"piles ({app})")[0])
                continue
            lab = ("soil nails (passive)" if kind == "nail" else
                   f"anchors ({app}; thick: bonded length)")
            handles.append(ax.plot([], [], color="#3d405b", lw=1.0 if kind == "nail" else 3.0,
                                   label=lab)[0])
    tc = d.get("tension_crack")
    if tc:
        if "line" in tc:
            C = np.asarray(tc["line"], float)
        else:
            C = np.column_stack([S[:, 0], S[:, 1] - float(tc["depth"])])
        w_ = tc["water"]
        wtxt = (w_ if isinstance(w_, str) else
                ", ".join(f"{k} {v:g}" if not isinstance(v, list) else f"{k} line"
                          for k, v in w_.items()))
        (h,) = ax.plot(C[:, 0], C[:, 1], color="#6d597a", lw=1.2, ls=(0, (5, 2)), zorder=5,
                       label=f"tension crack zone, bottom (water: {wtxt})")
        handles.append(h)
    for n in names:
        al = d["materials"][n].get("anisotropic_linear")
        if al:
            how = (f"bedding {al['bedding_angle']:g}°" if "bedding_angle" in al else "bedding surface")
            handles.append(Patch(facecolor=col[n], edgecolor="#555555", hatch="///",
                                 label=f"{n} anisotropic: across bedding c {al['cohesion_2']:g} kPa, "
                                       f"$\\phi$ {al['friction_angle_2']:g}°; A {al['angle_a']:g}°, "
                                       f"B {al['angle_b']:g}°, {how}"))
            if "bedding_surface" in al:
                B = np.asarray(al["bedding_surface"], float)
                (h,) = ax.plot(B[:, 0], B[:, 1], color="#6c584c", lw=1.0, ls="--", zorder=5,
                               label=f"bedding surface of {n}")
                handles.append(h)
    s = d["analysis"]["surface"]
    if s["type"] == "grid_search":
        nx, ny = s["intervals"]
        X, Y = np.meshgrid(np.linspace(*s["x"], nx + 1), np.linspace(*s["y"], ny + 1))
        (h,) = ax.plot(X.ravel(), Y.ravel(), ".", color="#888888", ms=1.5, zorder=3,
                       label=f"search grid: {(nx + 1) * (ny + 1)} centres × {s['radii']} radii")
        handles.append(h)
    if s["type"] == "block_search":
        for o in s["objects"]:
            P = np.asarray(o["points"], float)
            if o["type"] == "window":
                P = np.vstack([P, P[:1]])
            ax.plot(P[:, 0], P[:, 1], "o-" if o["type"] == "point" else "-", color="#e76f51",
                    lw=1.2, ms=4, zorder=6)
        handles.append(ax.plot([], [], color="#e76f51", lw=1.2,
                               label=f"block-search objects ({len(s['objects'])})")[0])
    if "slope_limits" in s:
        lim = s["slope_limits"]
        for x in (np.ravel(lim)):
            ax.axvline(x, color="#888888", lw=0.8, ls=":", zorder=3)
        handles.append(ax.plot([], [], color="#888888", lw=0.8, ls=":", label="slope limits")[0])
    if "axis" in d["analysis"]:
        (h,) = ax.plot(*d["analysis"]["axis"], "x", color="black", ms=7, zorder=7,
                       label="axis (moment point of Bishop and Ordinary)")
        handles.append(h)
    return handles


def _frame(ax, model, extra_pts=()):
    d = model.data
    S = np.asarray(d["geometry"]["ground_surface"], float)
    pts = [S, np.array([[S[0, 0], d["geometry"]["base_y"]]])] + [np.atleast_2d(p) for p in extra_pts]
    s = d["analysis"]["surface"]
    if s["type"] == "grid_search":
        pts.append(np.array([[s["x"][0], s["y"][0]], [s["x"][1], s["y"][1]]]))
    if "axis" in d["analysis"]:
        pts.append(np.atleast_2d(np.asarray(d["analysis"]["axis"], float)))
    pts += _load_tails(d, S)
    P = np.vstack(pts)
    lo, hi = P.min(axis=0), P.max(axis=0)
    pad = 0.04 * max(hi - lo)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, lw=0.3, color="#dddddd", zorder=0)


def model_figure(model, path, title: str | None = None):
    """The input: regions and materials, ground, water, search grid."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(10, 6))
    handles = _draw_model(ax, model)
    s = model.data["analysis"]["surface"]
    if s["type"] == "circle":
        c = s["center"]
        t = np.linspace(0, 2 * math.pi, 400)
        (h,) = ax.plot(c[0] + s["radius"] * np.cos(t), c[1] + s["radius"] * np.sin(t),
                       color="#1b4965", lw=1.0, ls="--", zorder=6, label="trial circle")
        ax.plot(*c, "+", color="#1b4965", zorder=6)
        handles.append(h)
    if s["type"] == "polyline":
        P = np.asarray(s["points"], float)
        (h,) = ax.plot(P[:, 0], P[:, 1], "o--", color="#1b4965", lw=1.0, ms=3, zorder=6,
                       label="trial surface (its end segments are extended to the ground)")
        handles.append(h)
    _frame(ax, model)
    ax.set_title(title or model.data.get("title") or "brink model")
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1,
              fontsize=8, frameon=False)
    fig.tight_layout()
    # tight bounding box: with a tall model (equal axis scales) the title and
    # the legend below the axes would otherwise be cut off
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


_INK, _INK2, _WARN = "#191919", "#5c5c5c", "#9a4a00"


def _headline(result: dict, gov: str | None) -> str:
    """The result in one line: the lowest converged factor of safety and the
    range of the methods, or that there is none."""
    res = result["results"]
    if gov is None:
        return "No factor of safety: no method converged"
    F = [r["factor_of_safety"] for r in res.values() if r["converged"]]
    return (f"F = {min(F):.3f}  ({_LABEL[gov]}"
            + (f"; {len(F)} methods, {min(F):.3f} to {max(F):.3f})" if len(F) > 1 else ")"))


def _surface_points(cs: dict) -> np.ndarray:
    """300 points [x, y] along a critical surface of the result."""
    from .geometry import PolylineSurface
    xs = np.linspace(cs["x_left"], cs["x_right"], 300)
    if cs.get("type") == "circle":
        (xc, yc), r = cs["center"], cs["radius"]
        ys = yc - np.sqrt(np.maximum(r ** 2 - (xs - xc) ** 2, 0))
    else:
        ys = PolylineSurface(np.asarray(cs["points"], float)).y_lower(xs)
    return np.column_stack([xs, ys])


def _zoom(model, surfaces) -> tuple:
    """x and y range that shows the slope, the critical surfaces and every
    support and load near them, not the whole model and search grid."""
    d = model.data
    S = np.asarray(d["geometry"]["ground_surface"], float)
    base = float(d["geometry"]["base_y"])
    if not surfaces:
        lo, hi = np.r_[S[0, 0], base], np.r_[S[-1, 0], S[:, 1].max()]
    else:
        P = np.vstack(surfaces)
        x0, x1 = P[:, 0].min(), P[:, 0].max()
        w = x1 - x0
        m = 0.35 * w
        near = [P]
        for s in model.supports or []:
            Q = np.array([s.head, s.tip], float)
            if Q[:, 0].max() > x0 - m and Q[:, 0].min() < x1 + m:
                near.append(Q)
        for Q in _load_tails(d, S, 1.7 * w):
            if x0 - m < Q[0, 0] < x1 + m:
                near.append(Q)
        P = np.vstack(near)
        bottom = max(P[:, 1].min() - 0.15 * w, base)
        x0, x1 = P[:, 0].min() - m, P[:, 0].max() + m
        for _ in range(2):      # not narrower than 1.7 times the height, within the model
            xs = np.linspace(max(x0, S[0, 0]), min(x1, S[-1, 0]), 400)
            g = np.interp(xs, S[:, 0], S[:, 1])
            top, low = max(P[:, 1].max(), g.max()), min(bottom, max(g.min() - 0.15 * w, base))
            more = 0.5 * max(1.7 * (top - low) - (xs[-1] - xs[0]), 0.0)
            x0, x1 = xs[0] - more, xs[-1] + more
        lo = np.r_[max(x0, S[0, 0]), low]
        hi = np.r_[min(x1, S[-1, 0]), top]
    pad = 0.03 * max(hi - lo)
    return lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + 2 * pad


def _overview(ax, model, outlines, centres, view) -> None:
    """Small map of the whole model: search grid, critical surfaces with the
    centres of the circles and the part the main figure shows."""
    from matplotlib.patches import Polygon, Rectangle
    d = model.data
    S = np.asarray(d["geometry"]["ground_surface"], float)
    base = float(d["geometry"]["base_y"])
    ax.add_patch(Polygon(np.vstack([S, [S[-1, 0], base], [S[0, 0], base]]), closed=True,
                         facecolor="#e4e0d8", edgecolor="#8a8a8a", lw=0.6))
    pts = [S, np.array([[S[0, 0], base]])]
    s = d["analysis"]["surface"]
    if s["type"] == "grid_search":
        nx, ny = s["intervals"]
        X, Y = np.meshgrid(np.linspace(*s["x"], nx + 1), np.linspace(*s["y"], ny + 1))
        ax.plot(X.ravel(), Y.ravel(), ".", color="#a8a8a8", ms=0.9)
        pts.append(np.column_stack([X.ravel(), Y.ravel()]))
    for xs, ys, colour in outlines:
        ax.plot(xs, ys, color=colour, lw=1.0)
    for (x, y), colour in centres:
        ax.plot([x], [y], "+", color=colour, ms=6, mew=1.3, zorder=5)
        pts.append(np.array([[x, y]]))
    ax.add_patch(Rectangle((view[0], view[2]), view[1] - view[0], view[3] - view[2], fill=False,
                           edgecolor=_INK2, lw=0.8, ls=(0, (3, 2))))
    P = np.vstack(pts + [np.array([[view[0], view[2]], [view[1], view[3]]])])
    lo, hi = P.min(axis=0), P.max(axis=0)
    pad = 0.04 * max(hi - lo)
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal", anchor="N")
    ax.tick_params(labelsize=7, colors=_INK2, length=2)
    for sp in ax.spines.values():
        sp.set_color("#c2c2c2")
    what = "whole model"
    if s["type"] == "grid_search":
        what += f", search grid ({(s['intervals'][0] + 1) * (s['intervals'][1] + 1)} centres × " \
                f"{s['radii']} radii)"
    if centres:
        what += ", + critical centre" + ("s" if len(centres) > 1 else "")
    import textwrap
    ax.set_title(textwrap.fill(what, 46), fontsize=8, color=_INK2, loc="left")


def _warning_lines(result: dict, width: int = 150, most: int = 4) -> list:
    """The warnings as lines of text for the figure: each on at most two
    lines, the rest counted.  The result has them in full."""
    import textwrap
    w = all_warnings(result)
    if not w:
        return []
    out = [f"{len(w)} warning{'s' if len(w) > 1 else ''} (full text in the result)"]
    for x in w[:most]:
        out += textwrap.wrap(x, width, max_lines=2, placeholder=" …", initial_indent="•  ",
                             subsequent_indent="    ")
    if len(w) > most:
        out.append(f"•  and {len(w) - most} more")
    return out


def result_figure(model, result: dict, path, title: str | None = None):
    """The result: the factor of safety as the headline, the slope with each
    method's critical surface and the slices of the lowest converged one, a
    small map of the whole model with the search grid, and the warnings."""
    from matplotlib.patheffects import withStroke
    from .geometry import Circle, PolylineSurface
    from .lem import build_slices
    plt = _plt()
    fig = plt.figure(figsize=(10, 9))
    ax = fig.add_axes([0.07, 0.42, 0.9, 0.48])
    view = _zoom(model, [_surface_points(r["critical_surface"]) for r in result["results"].values()
                         if r["converged"] and "x_left" in (r.get("critical_surface") or {})])
    model_handles = [h for h in _draw_model(ax, model, span=view[1] - view[0])
                     if not str(h.get_label()).startswith("search grid")]
    for ln in list(ax.lines):                  # the grid is in the small map
        if str(ln.get_label()).startswith("search grid"):
            ln.remove()
    S = np.asarray(model.data["geometry"]["ground_surface"], float)
    res = result["results"]
    conv = {m: r for m, r in res.items() if r["converged"]}
    gov = min(conv, key=lambda m: conv[m]["factor_of_safety"]) if conv else None
    handles, seen, outlines, centres, slices = [], {}, [], [], []
    for m in sorted(res, key=lambda m: (m != gov, not res[m]["converged"],
                                        res[m]["factor_of_safety"] or 0.0)):
        r = res[m]
        cs = r.get("critical_surface")
        if not r["converged"] or not cs or "x_left" not in cs:
            continue
        colour, ls = _METHOD_STYLE[m]
        lw = 2.4 if m == gov else 1.3
        xs, ys = _surface_points(cs).T
        if cs.get("type") == "circle":
            key = (round(cs["center"][0], 9), round(cs["center"][1], 9), round(cs["radius"], 9))
            c = Circle(*cs["center"], cs["radius"])
            what = "circle"
            centres.append((cs["center"], colour))
        else:
            P = np.asarray(cs["points"], float)
            key = tuple(np.round(P, 9).ravel())
            c = PolylineSurface(P)
            what = "surface"
        lab = f"{_LABEL[m]}  F = {r['factor_of_safety']:.3f}"
        if key in seen:
            lab += f" (same {what} as {seen[key]})"
        else:
            seen[key] = _LABEL[m]
        (h,) = ax.plot(xs, ys, color=colour, ls="-" if m == gov else ls, lw=lw,
                       zorder=7.5 if m == gov else 7, label=lab)
        handles.append(h)
        outlines.append((xs, ys, colour))
        tcr = cs.get("tension_crack")
        if tcr:
            # the vertical crack face that ends the surface
            ax.plot([tcr["x"], tcr["x"]], [tcr["y_bottom"], tcr["y_top"]], color=colour,
                    ls="-" if m == gov else ls, lw=lw, zorder=7)
            if m == gov:
                handles.append(ax.plot([], [], " ", label=(
                    f"tension crack {tcr['depth_m']:.2f} m deep at x = {tcr['x']:.2f} m; water "
                    f"force {tcr['water_force_kN_per_m']:.1f} kN/m"))[0])
        sw = r.get("sarma_wedges")
        if sw:
            # Sarma's wedge boundaries (inclined), drawn whether or not it governs
            for b in sw["boundaries"][1:-1]:
                ax.plot([b["base"][0], b["top"][0]], [b["base"][1], b["top"][1]], color=colour,
                        lw=0.8, zorder=6)
            handles.append(ax.plot([], [], color=colour, lw=0.8,
                                   label=f"{len(sw['boundaries']) - 1} Sarma wedges")[0])
        if m == gov:
            ax.fill_between(xs, ys, np.interp(xs, *S.T), color=colour, alpha=0.16, lw=0, zorder=5)
            k = len(xs) // 2
            nx, ny = ys[k + 5] - ys[k - 5], -(xs[k + 5] - xs[k - 5])     # outward normal
            nx, ny = np.array([nx, ny]) / math.hypot(nx, ny)
            ax.annotate(f"{_LABEL[m]} {r['factor_of_safety']:.3f}", (xs[k], ys[k]),
                        xytext=(10 * nx, 10 * ny), textcoords="offset points", va="top",
                        ha="left" if nx > 0.15 else "right" if nx < -0.15 else "center",
                        fontsize=11, fontweight="bold", color=_INK, zorder=9,
                        path_effects=[withStroke(linewidth=3, foreground="white")])
        if m == gov and not sw:
            sl = build_slices(model.ground, c, n_slices=cs.get("slices", 50),
                              interval=(cs["x_left"], cs["x_right"]))
            if sl is not None:
                xe = np.unique(np.r_[sl.x_mid - 0.5 * sl.b, sl.x_mid + 0.5 * sl.b])[1:-1]
                ax.vlines(xe, c.y_lower(xe), np.interp(xe, *S.T), color=colour, lw=0.4, alpha=0.6,
                          zorder=6)
                slices = ax.plot([], [], color=colour, lw=0.4,
                                 label=f"{sl.n_slices} slices of the {_LABEL[m]} surface")
    handles += slices
    for m, r in res.items():
        if not r["converged"]:
            handles.append(ax.plot([], [], " ", label=f"{_LABEL[m]}: no result ({r['status']})")[0])
    ax.set_xlim(view[0], view[1])
    ax.set_ylim(view[2], view[3])
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, lw=0.3, color="#dddddd", zorder=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # everything else is placed from the height the slope really takes
    fig.canvas.draw()
    W, H = fig.get_size_inches()
    wa, ha = 0.9 * W, 0.9 * W * (view[3] - view[2]) / (view[1] - view[0])
    if ha > 6.5:
        wa, ha = wa * 6.5 / ha, 6.5
    left = 0.07 * W
    top, bottom = 7.9, 7.9 - ha                 # inches from the lower edge
    ax.set_position([(left + (0.9 * W - wa) / 2) / W, bottom / H, wa / W, ha / H])
    fig.text(left / W, (top + 0.62) / H, title or model.data.get("title") or "brink result",
             fontsize=11, color=_INK2, va="bottom")
    big, _, small = _headline(result, gov).partition("  ")
    head = fig.text(left / W, (top + 0.2) / H, big, fontsize=21, fontweight="bold",
                    color=_INK if gov else _WARN, va="baseline")
    fig.text(head.get_window_extent().x1 / fig.dpi / W + 0.012, (top + 0.2) / H, small.strip("()"),
             fontsize=12, color=_INK, va="baseline")
    notes = [] if result["status"] == "ok" else [f"status: {result['status']}"]
    n = len(all_warnings(result))
    if n:
        notes.append(f"{n} warning{'s' if n > 1 else ''}, see below")
    fig.text(0.97, (top + 0.2) / H, "\n".join(notes), fontsize=11, ha="right", color=_WARN,
             va="bottom", fontweight="bold")
    y = bottom - 0.65
    l1 = fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(left / W, y / H),
                    fontsize=9, frameon=False, borderaxespad=0, borderpad=0, title="Critical surfaces",
                    alignment="left", title_fontproperties=dict(size=9, weight="bold"))
    l2 = None
    if model_handles:
        fig.canvas.draw()
        h1 = l1.get_window_extent().height / fig.dpi
        l2 = fig.legend(handles=model_handles, loc="upper left",
                        bbox_to_anchor=(left / W, (y - h1 - 0.12) / H), fontsize=8.5, frameon=False,
                        borderaxespad=0, borderpad=0, title="Model", alignment="left",
                        title_fontproperties=dict(size=9, weight="bold"))
    inset = fig.add_axes([0.68, (y - 2.3) / H, 0.29, 2.1 / H])
    _overview(inset, model, outlines[::-1], centres[::-1], view)
    fig.canvas.draw()
    low = min([x.get_window_extent().y0 for x in (l1, l2) if x is not None]
              + [inset.get_tightbbox().y0]) / fig.dpi - 0.2
    warn = _warning_lines(result)
    for k, line in enumerate(warn):
        fig.text(left / W, (low - 0.17 * k) / H, line, fontsize=8.5, va="top",
                 color=_WARN, fontweight="bold" if k == 0 else "normal")
    low -= 0.17 * len(warn) + (0.1 if warn else 0)
    fig.text(left / W, low / H, f"brink {result['brink_version']} · status {result['status']} · input "
             f"sha256 {result['input']['sha256'][:12]} · developing tool, does not replace "
             "qualified engineering judgement", fontsize=7.5, color=_INK2, va="top")
    fig.savefig(path, dpi=150, bbox_inches="tight", pad_inches=0.15, facecolor="white")
    plt.close(fig)
    return str(path)


def equilibrium_figure(result: dict, path, title: str | None = None):
    """Factor of safety against lambda for each Spencer / GLE result: the
    moment-equilibrium curve Fm, the force-equilibrium curve Ff and the
    solution where they cross (brink.convergence).  A clear solution is a
    single crossing at an angle; curves that touch or cross repeatedly mark
    a fortuitous one.  Returns the path, or None when no result carries the
    curves."""
    res = result["results"]
    have = [m for m in ("spencer", "gle")
            if m in res and res[m].get("converged") and res[m].get("equilibrium_curves")]
    if not have:
        return None
    plt = _plt()
    fig, axes = plt.subplots(1, len(have), figsize=(5.5 * len(have), 4.5), squeeze=False)
    for ax, m in zip(axes[0], have):
        ec = res[m]["equilibrium_curves"]
        lam = np.asarray(ec["lambdas"], float)
        fm = np.array([np.nan if v is None else v for v in ec["F_moment"]], float)
        ff = np.array([np.nan if v is None else v for v in ec["F_force"]], float)
        ax.plot(lam, fm, "-", color="#1b4965", lw=1.4, marker=".", ms=3,
                label="moment equilibrium $F_m(\\lambda)$")
        ax.plot(lam, ff, "--", color="#c1121f", lw=1.4, marker=".", ms=3,
                label="force equilibrium $F_f(\\lambda)$")
        ax.plot([ec["lambda"]], [ec["F"]], "o", color="black", ms=6,
                label=f"solution F = {ec['F']:.4f}, $\\lambda$ = {ec['lambda']:.3f}")
        verdict = ("crossing ambiguous: " if ec["ambiguous"] else "single crossing: ") + \
            f"{ec['crossings']} crossing(s), {ec['gaps']} gap(s)"
        ax.set_title(f"{_LABEL[m]}\n{verdict}", fontsize=10,
                     color="#c1121f" if ec["ambiguous"] else "black")
        ax.set_xlabel("$\\lambda$ (scaling of the interslice function, -)")
        ax.set_ylabel("factor of safety F (-)")
        ax.grid(True, lw=0.3, color="#dddddd")
        ax.legend(fontsize=8, loc="best")
    t = title or result.get("title") or "brink result"
    fig.suptitle(f"{t}: equilibrium curves; brink {result['brink_version']}; "
                 f"input sha256 {result['input']['sha256'][:12]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return str(path)
