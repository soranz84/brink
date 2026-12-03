"""Run a validated :class:`brink.model.Model` and return a result that an
agent can read: every method's factor of safety together with its solver
status, the critical surface, the settings used, warnings, and what makes
the result reproducible (brink version, hash of the input).

A factor of safety is only reported when its solver status is
``converged``; otherwise ``factor_of_safety`` is ``null`` and ``status`` /
``message`` say why.  Nothing here changes the numerics of the engine.
"""
from __future__ import annotations

import math
import platform
import time

import numpy as np

from . import __version__
from .geometry import Circle, circle_ground_interval
from .gridsearch import GridSpec, grid_search, run_within_limits
from .lem import (STATUS_MESSAGES, SolveStatus, bishop_solve, build_slices,
                  fellenius_solve, janbu_corrected_solve, morgenstern_price_solve,
                  ponded_loads, truncate_at_crack)

#: input method name -> (name in the grid-search records, description)
METHODS = {
    "ordinary": ("fellenius", "Ordinary method of slices (Fellenius), moment equilibrium"),
    "bishop": ("bishop", "Bishop simplified, moment equilibrium"),
    "janbu_corrected": ("janbu", "Janbu simplified with Janbu's correction factor f0, force equilibrium"),
    "spencer": ("spencer", "Spencer: Morgenstern-Price with a constant interslice force function"),
    "gle": ("gle", "GLE / Morgenstern-Price with a half-sine interslice force function"),
}

DISCLAIMER = ("brink is a developing engineering tool under verification. It does not "
              "replace qualified engineering judgement or independent review.")

_EXTRA_MESSAGES = {
    "surface_misses_ground": "the circle does not cut the ground surface twice; there is no sliding mass",
    "no_slices": "no slices could be built for this surface (the sliding mass is degenerate)",
    "no_admissible_surface": "no surface of the search gave a converged factor of safety for this method",
}


def _status(sol) -> dict:
    ok = sol.status is SolveStatus.CONVERGED and math.isfinite(sol.F)
    return {"factor_of_safety": float(sol.F) if ok else None,
            "converged": ok, "status": sol.status.value,
            "message": STATUS_MESSAGES[sol.status], "iterations": int(sol.iterations),
            "warnings": list(sol.warnings)}


def _fail(code: str) -> dict:
    return {"factor_of_safety": None, "converged": False, "status": code,
            "message": _EXTRA_MESSAGES[code], "iterations": 0, "warnings": []}


def solve_circle(ground, circle: Circle, n_slices: int, methods, limits=()) -> tuple[dict, dict]:
    """Each method on one circle, with status.  Returns (per-method results,
    surface description)."""
    iv = circle_ground_interval(ground, circle)
    if iv is not None and limits:
        iv = run_within_limits(ground, circle, iv, limits)
    surf = {"type": "circle", "center": [circle.xc, circle.yc], "radius": circle.R}
    if iv is None:
        return {m: _fail("surface_misses_ground") for m in methods}, surf
    iv, crack = truncate_at_crack(ground, circle, iv)
    sl = build_slices(ground, circle, n_slices=n_slices, interval=iv)
    if sl is None:
        return {m: _fail("no_slices") for m in methods}, surf
    surf.update(x_left=float(iv[0]), x_right=float(iv[1]), slices=int(sl.n_slices))
    loads = ponded_loads(ground, sl, circle) or None
    out = {}
    b = bishop_solve(sl, loads=loads, circle=circle)
    seed = b.F if b.ok else None
    for m in methods:
        if m == "bishop":
            out[m] = _status(b)
        elif m == "ordinary":
            out[m] = _status(fellenius_solve(sl, loads=loads, circle=circle))
        elif m == "spencer":
            out[m] = _status(morgenstern_price_solve(sl, "constant", f_seed=seed, loads=loads, circle=circle))
        elif m == "gle":
            out[m] = _status(morgenstern_price_solve(sl, "half_sine", f_seed=seed, loads=loads, circle=circle))
        elif m == "janbu_corrected":
            out[m] = _status(janbu_corrected_solve(sl, circle, loads=loads))
    return out, surf


def _grid(model, a, methods):
    s = a["surface"]
    ground = model.ground
    limits = (tuple(s["slope_limits"]),) if "slope_limits" in s else ()
    spec = GridSpec(x0=s["x"][0], x1=s["x"][1], y0=s["y"][0], y1=s["y"][1],
                    nx=s["intervals"][0], ny=s["intervals"][1], n_radii=s["radii"],
                    n_slices=a["slices"], min_area=s["min_area"], limits=limits)
    # Bishop (and the other non-Morgenstern-Price methods) on every circle;
    # Spencer/GLE on the circles within the screen of the Bishop minimum
    mp = [m for m in methods if m in ("spencer", "gle")]
    gm = tuple(dict.fromkeys(["bishop"] + [METHODS[m][0] for m in methods if m not in mp]))
    res = grid_search(ground, spec, methods=gm)
    best_of = {m: res.best(METHODS[m][0]) for m in methods if m not in mp}
    n_mp = 0
    if mp:
        bb = res.best("bishop")
        mp_best = {m: None for m in mp}
        if bb is not None:
            f_cut = bb[1] * (1.0 + s["spencer_gle_screen"])
            for rec in res.records:
                if not (np.isfinite(rec.bishop) and 0 < rec.bishop <= f_cut):
                    continue
                n_mp += 1
                c = Circle(float(rec.center[0]), float(rec.center[1]), float(rec.radius))
                r, _ = solve_circle(ground, c, a["slices"], mp, limits)
                for m in mp:
                    f = r[m]["factor_of_safety"]
                    if f is not None and (mp_best[m] is None or f < mp_best[m][1]):
                        mp_best[m] = (rec, f)
        best_of.update(mp_best)
    results, surfaces, warnings = {}, {}, []
    for m in methods:
        best = best_of[m]
        if best is None:
            results[m], surfaces[m] = _fail("no_admissible_surface"), None
            continue
        rec = best[0]
        c = Circle(float(rec.center[0]), float(rec.center[1]), float(rec.radius))
        r, surf = solve_circle(ground, c, a["slices"], (m,), limits)
        results[m], surfaces[m] = r[m], surf
        if r[m]["converged"] and not math.isclose(r[m]["factor_of_safety"], best[1], rel_tol=1e-9):
            warnings.append(f"{m}: the re-solved critical circle gives {r[m]['factor_of_safety']:.6g}, "
                            f"the search recorded {best[1]:.6g}")
        on_x = math.isclose(rec.center[0], spec.x0) or math.isclose(rec.center[0], spec.x1)
        on_y = math.isclose(rec.center[1], spec.y0) or math.isclose(rec.center[1], spec.y1)
        if on_x or on_y:
            warnings.append(f"{m}: the critical centre ({rec.center[0]:.4g}, {rec.center[1]:.4g}) lies "
                            f"on the edge of the search grid; the minimum may lie outside it. "
                            f"Extend the grid in that direction and run again.")
    search = {"type": "grid_search", "centres": int(len(spec.centers)),
              "surfaces_attempted": int(res.n_attempted), "surfaces_analysed": int(res.n_valid),
              "rejected_thin_slivers": int(res.n_slivers),
              "rejected_outside_slope_limits": int(res.n_outside_limits),
              "rejected_leaving_model": int(res.n_outside_model),
              "bishop_status_counts": res.status_counts(),
              "spencer_gle_screen": s["spencer_gle_screen"] if mp else None,
              "spencer_gle_circles_solved": n_mp if mp else None,
              "radius_rule": spec.radius_rule}
    return results, surfaces, search, warnings


def run(model) -> dict:
    """Analyse a validated model; returns a JSON-serialisable dict."""
    t0 = time.time()
    a = model.data["analysis"]
    methods = list(a["methods"])
    s = a["surface"]
    warnings = list(model.warnings)
    if s["type"] == "circle":
        c = Circle(float(s["center"][0]), float(s["center"][1]), float(s["radius"]))
        res, surf = solve_circle(model.ground, c, a["slices"], methods)
        surfaces = {m: surf for m in methods}
        search = {"type": "circle"}
    else:
        res, surfaces, search, w = _grid(model, a, methods)
        warnings += w
    for m in methods:
        res[m]["method"] = METHODS[m][1]
        res[m]["critical_surface"] = surfaces[m]
    n_ok = sum(r["converged"] for r in res.values())
    status = "ok" if n_ok == len(methods) else ("partial" if n_ok else "failed")
    if status != "ok":
        warnings.append("not every requested method converged; see each method's status "
                        "and message. Do not report a factor of safety for those methods.")
    return {
        "brink_version": __version__,
        "input": {"file": model.source, "sha256": model.sha256, "format_version": model.data["brink"]},
        "title": model.data.get("title", ""),
        "units": {"length": "m", "stress": "kPa", "unit_weight": "kN/m3", "angle": "deg"},
        "status": status,
        "results": res,
        "search": search,
        "settings": {"methods": methods, "slices": a["slices"], "surface": s,
                     "unit_weight_water": (model.data.get("water") or {}).get("unit_weight_water", 9.81),
                     "solver": {"bishop_tolerance": 1e-12, "morgenstern_price_tolerance": 1e-10}},
        "warnings": warnings,
        "verification": "see report/overview.pdf in the brink repository for which cases and "
                        "methods are verified, and against what",
        "disclaimer": DISCLAIMER,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "elapsed_s": round(time.time() - t0, 3),
    }
