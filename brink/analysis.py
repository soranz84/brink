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


def _nail_forces(ground, circle, iv, supports):
    """Supports crossing the analysed run of the (lower) arc, resolved into
    forces on the sliding mass (as the verification batch does)."""
    from .reinforcement import resolve
    if not supports:
        return []
    eps = 1e-9 * max(1.0, abs(iv[1] - iv[0]))
    return [r for r in resolve(supports, circle, ground)
            if iv[0] - eps <= r.point[0] <= iv[1] + eps and r.point[1] <= circle.yc + eps]


def solve_circle(ground, circle: Circle, n_slices: int, methods, limits=(),
                 supports=(), interval=None) -> tuple[dict, dict]:
    """Each method on one circle, with status.  Returns (per-method results,
    surface description).  ``supports``: brink.reinforcement.Support list
    (passive soil nails)."""
    from .reinforcement import apply_supports
    iv = interval if interval is not None else circle_ground_interval(ground, circle)
    if iv is not None and limits and interval is None:
        iv = run_within_limits(ground, circle, iv, limits)
    surf = {"type": "circle", "center": [circle.xc, circle.yc], "radius": circle.R}
    if iv is None:
        return {m: _fail("surface_misses_ground") for m in methods}, surf
    iv, crack = truncate_at_crack(ground, circle, iv)
    sl = build_slices(ground, circle, n_slices=n_slices, interval=iv)
    if sl is None:
        return {m: _fail("no_slices") for m in methods}, surf
    surf.update(x_left=float(iv[0]), x_right=float(iv[1]), slices=int(sl.n_slices))
    loads = []
    if supports:
        resolved = _nail_forces(ground, circle, iv, supports)
        sl, sup_loads = apply_supports(sl, resolved, circle, ground.slide_sign)
        loads += sup_loads
        surf["support_forces"] = [{"name": r.name, "point": [round(r.point[0], 4), round(r.point[1], 4)],
                                   "force_kN_per_m": r.force, "governed_by": r.mode,
                                   "length_beyond_surface_m": r.bonded_length}
                                  for r in resolved]
    loads = (loads + ponded_loads(ground, sl, circle)) or None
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
    sup = list(model.supports or [])
    evaluator = None
    if sup:
        # the search minimises the reported problem: every circle with the nails
        inv = {v[0]: k for k, v in METHODS.items()}

        def evaluator(circle, interval):
            r, _ = solve_circle(ground, circle, a["slices"], [inv[k] for k in gm], limits,
                                sup, interval=interval)
            vals = {k: r[inv[k]]["factor_of_safety"] for k in gm}
            return {**vals, "status": {"bishop": r["bishop"]["status"]}}
    res = grid_search(ground, spec, methods=gm, evaluator=evaluator)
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
                r, _ = solve_circle(ground, c, a["slices"], mp, limits, sup)
                for m in mp:
                    f = r[m]["factor_of_safety"]
                    if f is not None and (mp_best[m] is None or f < mp_best[m][1]):
                        mp_best[m] = (rec, f)
        best_of.update(mp_best)
    results, surfaces, warnings, refine_info, grid_best = {}, {}, [], {}, {}
    for m in methods:
        best = best_of[m]
        if best is None:
            results[m], surfaces[m] = _fail("no_admissible_surface"), None
            continue
        rec = best[0]
        c = Circle(float(rec.center[0]), float(rec.center[1]), float(rec.radius))
        r, surf = solve_circle(ground, c, a["slices"], (m,), limits, sup)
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
        grid_best[m] = c
    if s["refine"] and grid_best:
        refine_info = _refine_all(ground, res, grid_best, methods, results, surfaces, a["slices"],
                                  limits, sup, s["min_area"], s["refine_evaluations"])
    search = {"type": "grid_search", "centres": int(len(spec.centers)),
              "surfaces_attempted": int(res.n_attempted), "surfaces_analysed": int(res.n_valid),
              "rejected_thin_slivers": int(res.n_slivers),
              "rejected_outside_slope_limits": int(res.n_outside_limits),
              "rejected_leaving_model": int(res.n_outside_model),
              "bishop_status_counts": res.status_counts(),
              "spencer_gle_screen": s["spencer_gle_screen"] if mp else None,
              "spencer_gle_circles_solved": n_mp if mp else None,
              "radius_rule": spec.radius_rule,
              "refine": refine_info if s["refine"] else False}
    return results, surfaces, search, warnings


def _reliability(model, res, surfaces, max_updates: int = 3) -> dict:
    """FORM on a representative slip surface, with a search at the design
    point as a check; when another surface fails there, FORM is repeated on
    that surface (at most ``max_updates`` times) and the lowest beta governs.
    Optional Monte Carlo on the governing surface.  See brink.reliability."""
    from scipy.stats import norm
    from .model import build_ground, build_supports, load
    from .reliability import (LimitStateError, form, importance_sampling, model_at,
                              monte_carlo, variables_of)
    data = model.data
    rel = data["reliability"]
    m = rel["method"]
    a = data["analysis"]
    s = a["surface"]
    limits = (tuple(s["slope_limits"]),) if s.get("slope_limits") else ()
    out = {"method": m, "limit_state": f"g = F_{m} - 1 on a representative slip surface",
           "target_beta": rel.get("target_beta"), "_warnings": []}
    if not res[m]["converged"] or not surfaces.get(m):
        out.update(status="failed", message=f"no converged {m} result at the mean values; "
                                            "the limit state is not defined")
        return out
    var = variables_of(data)

    def x_of(u):
        x = np.array([v.to_x(float(ui)) for v, ui in zip(var, u)])
        for i, v in enumerate(var):
            if v.parameter == "ru":
                x[i] = min(max(x[i], 0.0), 0.99)   # physical range of r_u
        return x

    def limit_state(c):
        cache = {}

        def g(u):
            key = tuple(np.round(u, 12))
            if key in cache:
                v = cache[key]
                if isinstance(v, str):
                    raise LimitStateError(v)
                return v
            d = model_at(data, var, x_of(u))
            ground = build_ground(d)
            r, _ = solve_circle(ground, c, a["slices"], (m,), limits, build_supports(d, ground))
            if not r[m]["converged"]:
                cache[key] = r[m]["status"]
                raise LimitStateError(r[m]["status"])
            cache[key] = r[m]["factor_of_safety"] - 1.0
            return cache[key]
        return g

    cs = surfaces[m]
    circle = Circle(float(cs["center"][0]), float(cs["center"][1]), float(cs["radius"]))
    tried, rounds = set(), []
    for k in range(1 + max_updates):
        key = (round(circle.xc, 6), round(circle.yc, 6), round(circle.R, 6))
        if key in tried:
            break
        tried.add(key)
        g = limit_state(circle)
        rd = {"surface": {"center": [circle.xc, circle.yc], "radius": circle.R}}
        try:
            f = form(g, len(var))
        except LimitStateError as e:
            rd.update(status="failed", message=f"{m} did not converge during FORM ({e})")
            rounds.append(rd)
            break
        xs = x_of(f["u_star"])
        rd.update(status="ok" if f["converged"] else "not_converged", beta=f["beta"],
                  design_point={v.name: float(xi) for v, xi in zip(var, xs)},
                  alpha={v.name: float(ai) for v, ai in zip(var, f["alpha"])},
                  form={"iterations": f["iterations"], "evaluations": f["evaluations"],
                        "converged": f["converged"]}, _g=g, _u=f["u_star"])
        rounds.append(rd)
        if s["type"] != "grid_search":
            break
        try:
            d_star = model_at(data, var, xs)
            d_star.pop("reliability", None)
            ms = load(d_star)
            r2, surf2, _, _ = _grid(ms, ms.data["analysis"], [m])
            f2 = r2[m]["factor_of_safety"]
        except Exception as e:  # noqa: BLE001 - reported
            rd["design_point_search_check"] = {"error": f"{type(e).__name__}: {e}"}
            break
        ok = f2 is None or f2 >= 1.0 - 5e-3
        rd["design_point_search_check"] = {"factor_of_safety": f2, "consistent": ok,
                                           "critical_surface": surf2.get(m)}
        if ok or not surf2.get(m):
            break
        cs2 = surf2[m]
        circle = Circle(float(cs2["center"][0]), float(cs2["center"][1]), float(cs2["radius"]))
    good = [r for r in rounds if r.get("beta") is not None]
    if not good:
        out.update(status="failed", message=rounds[-1].get("message", "FORM failed"),
                   rounds=rounds)
        return out
    gov = min(good, key=lambda r: r["beta"])
    last_check = rounds[-1].get("design_point_search_check", {})
    consistent = bool(last_check.get("consistent", s["type"] != "grid_search"))
    beta = gov["beta"]
    status = "ok" if all(r["status"] == "ok" for r in good) and consistent else "not_converged"
    out.update(
        status=status, beta=beta, probability_of_failure=float(norm.cdf(-beta)),
        meets_target=(None if rel.get("target_beta") is None
                      else bool(beta >= rel["target_beta"] and consistent)),
        factor_of_safety_at_means=res[m]["factor_of_safety"],
        governing_surface=gov["surface"], design_point=gov["design_point"], alpha=gov["alpha"],
        surface_updates=len(rounds) - 1, search_check_consistent=consistent,
        variables=[{"name": v.name, "mean": v.mean, "cov": v.cov, "distribution": v.distribution}
                   for v in var],
        rounds=[{k: v for k, v in r.items() if k not in ("_g", "_u")} for r in rounds])
    if len(rounds) > 1:
        out["_warnings"].append(
            f"reliability: the critical surface at the mean values was not the critical one at the "
            f"design point; FORM was repeated on {len(rounds) - 1} other surface(s) and the lowest "
            f"beta ({beta:.2f}) governs")
    if not consistent:
        out["_warnings"].append(
            "reliability: after the surface updates another slip surface still fails at the design "
            f"point; beta = {beta:.2f} is an upper bound (unconservative), not the reliability of the design")
    if rel.get("importance_samples"):
        out["importance_sampling"] = importance_sampling(gov["_g"], gov["_u"],
                                                       int(rel["importance_samples"]),
                                                       int(rel["seed"]))
        out["importance_sampling"]["surface"] = "governing surface"
    if rel["monte_carlo_samples"]:
        out["monte_carlo"] = monte_carlo(gov["_g"], len(var), int(rel["monte_carlo_samples"]),
                                         int(rel["seed"]))
        out["monte_carlo"]["surface"] = "governing surface"
    return out


def _admissible_circle(ground, c: Circle, limits, min_area):
    """The analysed run of ``c`` if the circle passes the grid search's filters
    (cuts the ground, stays in the model, ends within the slope limits, arc
    above the base, sliding area >= min_area), else None."""
    from .geometry import arc_above_base
    from .gridsearch import circle_in_domain, sliding_area
    if not (c.R > 0 and np.isfinite(c.xc) and np.isfinite(c.yc)):
        return None
    iv = circle_ground_interval(ground, c)
    if iv is None or not circle_in_domain(ground, c, on_edge_ok=True, ignore_base=True):
        return None
    if limits:
        iv = run_within_limits(ground, c, iv, limits)
        if iv is None:
            return None
    if not arc_above_base(ground, c, *iv):
        return None
    if min_area > 0 and sliding_area(ground, c, iv) < min_area:
        return None
    return iv


def _refine_all(ground, res, grid_best, methods, results, surfaces, n_slices, limits, sup,
                min_area, maxfev, n_extra=2):
    """Multi-start local refinement (updates ``results``/``surfaces`` in place).

    Starts: every method's best grid circle and the next ``n_extra`` best
    Bishop grid circles with a different centre.  Each method is refined from
    every start (Nelder-Mead), then every method is evaluated on every refined
    circle and keeps its lowest converged value: one method's local minimum
    can be another's lower one (a single start stopped 2.8 % above the
    minimum on the nailed-cut example, 3 Dec 2026)."""
    starts = list({(c.xc, c.yc, c.R): c for c in grid_best.values()}.values())
    seen = {(round(c.xc, 6), round(c.yc, 6)) for c in starts}
    ranked = sorted((rec for rec in res.records if np.isfinite(rec.bishop) and rec.bishop > 0),
                    key=lambda rec: rec.bishop)
    for rec in ranked:
        if len(starts) >= len(grid_best) + n_extra:
            break
        key = (round(rec.center[0], 6), round(rec.center[1], 6))
        if key not in seen:
            seen.add(key)
            starts.append(Circle(float(rec.center[0]), float(rec.center[1]), float(rec.radius)))
    info = {m: {"grid_factor_of_safety": results[m]["factor_of_safety"],
                "grid_circle": dict(surfaces[m]) if surfaces.get(m) else None,
                "starts": len(starts), "evaluations": 0} for m in grid_best}
    candidates = []
    for m in grid_best:
        for c0 in starts:
            rr, rsurf, inf = _refine(ground, c0, m, n_slices, limits, sup, min_area, maxfev)
            info[m]["evaluations"] += inf["evaluations"]
            if rsurf is not None:
                candidates.append(Circle(*rsurf["center"], rsurf["radius"]))
    for c in {(c.xc, c.yc, c.R): c for c in candidates}.values():
        iv = _admissible_circle(ground, c, limits, min_area)
        if iv is None:
            continue
        r, surf = solve_circle(ground, c, n_slices, list(grid_best), (), sup, interval=iv)
        for m in grid_best:
            if r[m]["converged"] and (not results[m]["converged"]
                                      or r[m]["factor_of_safety"] < results[m]["factor_of_safety"]):
                results[m], surfaces[m] = r[m], surf
    return info


def _refine(ground, c0: Circle, m, n_slices, limits, sup, min_area, maxfev):
    """Nelder-Mead over (xc, yc, R) from the best grid circle, minimising the
    method's converged factor of safety over admissible circles."""
    from scipy.optimize import minimize
    cache = {}

    def f(p):
        key = tuple(np.round(p, 9))
        if key in cache:
            return cache[key][0]
        c = Circle(float(p[0]), float(p[1]), float(p[2]))
        iv = _admissible_circle(ground, c, limits, min_area)
        val, out = 1e6, None
        if iv is not None:
            r, surf = solve_circle(ground, c, n_slices, (m,), (), sup, interval=iv)
            if r[m]["converged"]:
                val, out = r[m]["factor_of_safety"], (r[m], surf)
        cache[key] = (val, out)
        return val
    step = 0.05 * c0.R
    simplex = np.array([[c0.xc, c0.yc, c0.R], [c0.xc + step, c0.yc, c0.R],
                        [c0.xc, c0.yc + step, c0.R], [c0.xc, c0.yc, c0.R + step]])
    res = minimize(f, simplex[0], method="Nelder-Mead",
                   options={"initial_simplex": simplex, "maxfev": int(maxfev),
                            "xatol": 1e-4, "fatol": 1e-7})
    best = min(cache.values(), key=lambda v: v[0])
    info = {"evaluations": len(cache), "converged": bool(res.success)}
    if best[1] is None:
        return None, None, info
    return best[1][0], best[1][1], info


def run(model) -> dict:
    """Analyse a validated model; returns a JSON-serialisable dict."""
    t0 = time.time()
    a = model.data["analysis"]
    methods = list(a["methods"])
    s = a["surface"]
    warnings = list(model.warnings)
    if s["type"] == "circle":
        c = Circle(float(s["center"][0]), float(s["center"][1]), float(s["radius"]))
        res, surf = solve_circle(model.ground, c, a["slices"], methods, supports=model.supports)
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
    rel = None
    if "reliability" in model.data:
        rel = _reliability(model, res, surfaces)
        warnings += rel.pop("_warnings", [])
        if rel["status"] != "ok":
            status = "partial" if status == "ok" else status
    out_rel = {"reliability": rel} if rel is not None else {}
    return {
        **out_rel,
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
