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
import os
import platform
import re
import time

import numpy as np

from . import __version__
from . import lem
from .geometry import Circle, arc_above_base, circle_ground_interval
from .gridsearch import GridSpec, cut_by_model_side, grid_search, run_within_limits
from .lem import (DRIVING_MIN, STATUS_MESSAGES, SolveStatus, bishop_solve, build_slices,
                  crack_loads, driving_term, fellenius_solve, in_crack_zone, janbu_corrected_solve,
                  morgenstern_price_solve, ponded_loads, truncate_at_crack)

#: input method name -> (name in the grid-search records, description)
METHODS = {
    "ordinary": ("fellenius", "Ordinary method of slices (Fellenius), moment equilibrium"),
    "bishop": ("bishop", "Bishop simplified, moment equilibrium"),
    "janbu_corrected": ("janbu", "Janbu simplified with Janbu's correction factor f0, force equilibrium"),
    "spencer": ("spencer", "Spencer: Morgenstern-Price with a constant interslice force function"),
    "gle": ("gle", "GLE / Morgenstern-Price with a half-sine interslice force function"),
    "sarma": ("sarma", "Sarma (1979), non-vertical slices: force equilibrium of wedges, "
                       "limiting equilibrium on every base and boundary"),
}

#: default largest concave angle (degrees) of an optimised non-circular
#: surface in format 0.6 (owner's decision 16 Dec 2026, issue #5: "the same"
#: as the commercial programs): the value Slide2 stores with its Maximum
#: Concave Angle option (5 in 307 of the 385 verification files; the option
#: itself is off by default there) and GeoStudio's driving-side tolerance
#: (5 as read from SLOPE/W's files, which store only other values; the 2025
#: manual gives the rule, Eq. 37, but not the default).  One angle for both
#: sides; GeoStudio's separate resisting-side tolerance is not used.
DEFAULT_MAX_CONCAVE_ANGLE = 5.0

DISCLAIMER = ("brink is a developing engineering tool under verification. It does not "
              "replace qualified engineering judgement or independent review.")

_EXTRA_MESSAGES = {
    "surface_misses_ground": "the circle does not cut the ground surface twice; there is no sliding mass",
    "leaves_model": "the circle runs into a side of the model below the ground surface, so the "
                    "model boundary would cut off part of the sliding mass; extend the ground "
                    "surface and the regions beyond the point where the circle comes out",
    "below_model_base": "the circle goes below the base of the model, where no soil is defined; "
                        "lower geometry.base_y and extend the regions, or use a circle that stays "
                        "above the base",
    "no_slices": "no slices could be built for this surface (the sliding mass is degenerate)",
    "driving_below_limit": "the sliding mass has (almost) no driving moment or force (below 0.1 "
                           "kN m/m or kN/m), so a factor of safety would be meaningless; if the "
                           "whole search gives this, check analysis.failure_direction",
    "inside_crack_zone": "the surface lies wholly inside the tension-crack zone: it would be all "
                         "crack and has no sliding base",
    "no_admissible_surface": "no surface of the search gave a converged factor of safety for this method",
    "needs_axis": "on a non-circular surface this method needs a moment point (analysis.axis)",
    "sarma_end_not_on_ground": "an end of the surface is not on the ground surface",
    "sarma_invalid_boundaries": "the wedge boundaries are not admissible",
}


def _status(sol, crossover: bool = False) -> dict:
    """A solver result as reported.  ``crossover``: for a converged Spencer /
    GLE solution, add its equilibrium curves F(lambda) and warn when their
    crossing is ambiguous (brink.convergence; only for reported results, not
    inside searches: about 0.1 s each)."""
    ok = sol.status is SolveStatus.CONVERGED and math.isfinite(sol.F)
    out = {"factor_of_safety": float(sol.F) if ok else None,
           "converged": ok, "status": sol.status.value,
           "message": STATUS_MESSAGES[sol.status], "iterations": int(sol.iterations),
           "warnings": list(sol.warnings)}
    if crossover and ok:
        from .convergence import crossover_check
        chk = crossover_check(sol)
        if chk is None:
            out["equilibrium_curves"] = None
        else:
            out["equilibrium_curves"] = chk.as_dict()
            msg = chk.message()
            if msg:
                out["warnings"].append(msg)
    return out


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


def _vertical_seismic_loads(ground, sl) -> list:
    """The vertical pseudo-static force kv * W of every slice (format 0.6)
    as a point load at the slice's centroid, positive kv downward; the
    solvers carry it like any vertical load (in the base normal through the
    slice weight, in the moment about the centre at the slice's mid-x, which
    is where the weight acts)."""
    from .lem import PointLoad
    kv = float(getattr(ground, "kv", 0.0) or 0.0)
    if kv == 0.0 or sl is None:
        return []
    yc = sl.y_centroid if sl.y_centroid is not None else 0.5 * (sl.y_top + sl.y_base)
    return [PointLoad(fx=0.0, fy=float(-kv * w), x=float(x), y=float(y))
            for w, x, y in zip(sl.weight, sl.x_mid, yc)]


def _crack_record(ground, crack, desc: dict) -> list:
    """The water force in the tension crack that ends a surface (a
    horizontal point load, lem.crack_loads) and its record in the surface
    description: where the crack is, how deep, the water force."""
    if crack is None:
        return []
    loads = list(crack_loads(ground, crack))
    desc["tension_crack"] = {
        "x": float(crack.x), "y_bottom": float(crack.y_arc), "y_top": float(crack.y_top),
        "depth_m": float(crack.depth),
        "water_force_kN_per_m": float(abs(loads[0].fx)) if loads else 0.0,
        "water_force_y": float(loads[0].y) if loads else None}
    return loads


#: x tolerance (m) of a point load at an end of a slip surface: larger than
#: the 1e-6 m width of a vertical face in the ground surface
POINT_LOAD_END_TOL = 1e-5


def _point_loads_on(ground, surf, iv) -> list:
    """The model's point loads that act on the sliding mass of ``surf``
    running from x = iv[0] to iv[1] (after a tension crack): x between the
    ends or at an end on a vertical face above the point where the surface
    leaves the ground (a wall face: 'Active and Passive Earth Pressures',
    GeoStudio applies the load to the end slice).  The solvers would put a
    load beyond an end on the end slice (lem._loads_by_slice), so loads
    outside are left out here."""
    out = []
    for p in ground.point_loads or ():
        if iv[0] + POINT_LOAD_END_TOL < p.x < iv[1] - POINT_LOAD_END_TOL:
            out.append(p)
            continue
        for xe in iv:
            if abs(p.x - xe) <= POINT_LOAD_END_TOL:
                ye = float(np.asarray(surf.y_lower(np.array([xe])), float).ravel()[0])
                if p.y > ye + 1e-6:
                    out.append(p)
                break
    return out


def _leaves_model(ground, circle, iv) -> str | None:
    """The status code of a circle that leaves the model through a side
    below the ground surface or through the base, else None.  (28 Dec 2026)
    The searches drop such circles; a specified one was analysed without a
    warning: on the mass cut off by the side (Bishop 0.675 against 1.464 with
    the model extended) or as if the soil went on below the base."""
    if cut_by_model_side(ground, circle, iv):
        return "leaves_model"
    if isinstance(circle, Circle) and not arc_above_base(ground, circle, *iv):
        return "below_model_base"
    return None


def solve_circle(ground, circle: Circle, n_slices: int, methods, limits=(),
                 supports=(), interval=None, crossover: bool = False) -> tuple[dict, dict]:
    """Each method on one circle, with status.  Returns (per-method results,
    surface description).  ``supports``: brink.reinforcement.Support list
    (passive soil nails).  ``crossover``: equilibrium-curve check of the
    Spencer/GLE solutions (:func:`_status`)."""
    from .reinforcement import apply_supports
    iv = interval if interval is not None else circle_ground_interval(ground, circle)
    if iv is not None and limits and interval is None:
        iv = run_within_limits(ground, circle, iv, limits)
    surf = {"type": "circle", "center": [circle.xc, circle.yc], "radius": circle.R}
    if iv is None:
        return {m: _fail("surface_misses_ground") for m in methods}, surf
    if getattr(ground, "drawdown", None) is not None:
        out_code = _leaves_model(ground, circle, iv)
        if out_code:
            return {m: _fail(out_code) for m in methods}, surf
        return _drawdown_circle(ground, circle, n_slices, methods, iv, surf, crossover)
    iv, crack = truncate_at_crack(ground, circle, iv)
    if in_crack_zone(ground, circle, iv):
        return {m: _fail("inside_crack_zone") for m in methods}, surf
    # after the crack, which may end the arc before it reaches the side
    out_code = _leaves_model(ground, circle, iv)
    if out_code:
        return {m: _fail(out_code) for m in methods}, surf
    sl = build_slices(ground, circle, n_slices=n_slices, interval=iv)
    if sl is None:
        return {m: _fail("no_slices") for m in methods}, surf
    surf.update(x_left=float(iv[0]), x_right=float(iv[1]), slices=int(sl.n_slices))
    loads = _crack_record(ground, crack, surf)
    if supports:
        resolved = _nail_forces(ground, circle, iv, supports)
        sl, sup_loads = apply_supports(sl, resolved, circle, ground.slide_sign)
        loads += sup_loads
        surf["support_forces"] = [{"name": r.name, "point": [round(r.point[0], 4), round(r.point[1], 4)],
                                   "force_kN_per_m": r.force, "governed_by": r.mode,
                                   "length_beyond_surface_m": r.bonded_length}
                                  for r in resolved]
    loads += _point_loads_on(ground, circle, iv)
    loads += _vertical_seismic_loads(ground, sl)
    loads = (loads + ponded_loads(ground, sl, circle)) or None
    # every external force: ponded water and supports (loads), surface loads
    # (distributed) and the pseudo-static seismic force (kh)
    kw = dict(loads=loads, distributed=ground.distributed or None, kh=ground.kh)
    if abs(driving_term(sl, circle, **kw)) < DRIVING_MIN:
        return {m: _fail("driving_below_limit") for m in methods}, surf
    out = {}
    b = bishop_solve(sl, circle=circle, **kw)
    seed = b.F if b.ok else None
    for m in methods:
        if m == "bishop":
            out[m] = _status(b)
        elif m == "ordinary":
            out[m] = _status(fellenius_solve(sl, circle=circle, **kw))
        elif m == "spencer":
            out[m] = _status(morgenstern_price_solve(sl, "constant", f_seed=seed, circle=circle, **kw),
                             crossover)
        elif m == "gle":
            out[m] = _status(morgenstern_price_solve(sl, "half_sine", f_seed=seed, circle=circle, **kw),
                             crossover)
        elif m == "janbu_corrected":
            out[m] = _status(janbu_corrected_solve(sl, circle, **kw))
    return out, surf


_STAGE_NAMES = {"stage1": "stage 1 (before drawdown)", "stage2": "stage 2 (after drawdown)",
                "stage3": "stage 3 (drained limit)"}


def _drawdown_circle(ground, circle, n_slices, methods, iv, surf, crossover=False):
    """Each method on one circle by the staged rapid-drawdown analysis
    (format 0.6; brink.drawdown.staged_analysis, the routine of the
    verification batch).  Ponded water is added per stage from that stage's
    water table; point loads act in every stage.  The per-method result
    carries the stage factors of safety."""
    from .drawdown import staged_analysis
    spec, after = ground.drawdown
    pts = _point_loads_on(ground, circle, iv)
    out = {}
    for m in methods:
        r = staged_analysis(spec, ground, after, circle, iv, m, n_slices, loads=pts or None)
        st = r.get("status", "")
        stages = {k: (float(r[k]) if np.isfinite(r[k]) else None)
                  for k in ("F1", "F2", "F3") if k in r}
        if "stage3_drained_slices" in r:
            stages["stage3_drained_slices"] = int(r["stage3_drained_slices"])
        sol = r.get("solution")
        if st == "converged" and sol is not None:
            res = _status(sol, crossover)
        elif st == "no_slices":
            res = _fail("no_slices")
        else:
            stage, _, code = st.partition("_") if st[:6] in ("stage1", "stage2", "stage3") \
                else ("", "", st)
            try:
                msg = STATUS_MESSAGES[SolveStatus(code)]
            except ValueError:
                msg = ("the slices before and after drawdown differ (the stages cannot be "
                       "combined)" if st == "stage_slices_differ" else st)
            if stage:
                msg = f"{_STAGE_NAMES.get(stage, stage)}: {msg}"
            res = {"factor_of_safety": None, "converged": False, "status": st, "message": msg,
                   "iterations": int(getattr(sol, "iterations", 0) or 0), "warnings": []}
        res["rapid_drawdown_stages"] = stages
        out[m] = res
        if r.get("n_slices") is not None:
            surf.update(x_left=float(iv[0]), x_right=float(iv[1]), slices=int(r["n_slices"]))
    return out, surf


#: input method name -> key of the non-circular search (brink.ncsearch)
_NC_KEY = {"ordinary": "fellenius", "bishop": "bishop", "janbu_corrected": "janbu",
           "spencer": "spencer", "gle": "gle"}
_NC_METHOD = {v: k for k, v in _NC_KEY.items()}


def _moment_surface(surf, axis):
    """The surface with a moment point (geometry.GeneralSurface): the model's
    axis if given, else a point above the middle of the surface (Spencer, GLE
    and Janbu corrected do not depend on it; Bishop and Ordinary are only
    computed with the axis)."""
    from .geometry import GeneralSurface
    P = surf.points
    L = max(float(np.hypot(*(P[-1] - P[0]))), 1.0)
    if axis is not None:
        return GeneralSurface(surf, float(axis[0]), float(axis[1]), L, axis_defined=True)
    return GeneralSurface(surf, float(P[:, 0].mean()), float(P[:, 1].max()) + 0.5 * L, L)


def _sarma(ground, surf, opts: dict) -> dict:
    """Sarma (1979) with non-vertical slices on the polyline ``surf``
    (format 0.6; brink.sarma, verified on Slide's Sarma models #1-#7 on
    Slide's own wedges, and with brink's own angle optimisation).  The
    wedge boundaries start at the interior vertices; their tops follow
    ``opts['boundary_angles']`` (and the optimisation if asked)."""
    from . import sarma as sm
    base = np.asarray(surf.points, float)
    n = base.shape[0] - 1
    S = ground.surface
    tol = 1e-6 * max(1.0, float(np.ptp(S[:, 0])), float(np.ptp(S[:, 1])))
    for p in (base[0], base[-1]):
        d = min(_seg_dist(p, S[k], S[k + 1]) for k in range(len(S) - 1))
        if d > tol:
            return {**_fail("sarma_end_not_on_ground"),
                    "message": f"an end of the surface ({p[0]:.4g}, {p[1]:.4g}) is not on the ground "
                               "surface (Sarma's end boundaries have zero length)"}
    st = opts.get("interslice_strength", "average")
    ss = (None if st == "average" else [(float(st["cohesion"]), float(st["friction_angle"]))] * (n + 1)
          if isinstance(st, dict) else [(float(c), float(p)) for c, p in st])
    ang = opts.get("boundary_angles", "bisector")
    fixed = [False] * (n + 1)
    try:
        tops = sm.bisector_tops(ground, base) if ang != "vertical" else sm._tops(ground, base)
        if isinstance(ang, list):
            for j, v in enumerate(ang, start=1):
                if v is not None:
                    a_ = np.radians(float(v))
                    tops[j] = base[j] + 1000.0 * np.array([np.cos(a_), np.sin(a_)])
                    fixed[j] = True
        if opts.get("optimize_angles"):
            wd, r, info = sm.optimise_angles(ground, base, tops=tops, side_strength=ss, fixed=fixed)
        else:
            wd = sm.build_wedges(ground, base, tops=tops, side_strength=ss)
            r, info = sm.factor_of_safety(ground, wd), None
    except ValueError as e:
        return {**_fail("sarma_invalid_boundaries"),
                "message": f"the wedge boundaries are not admissible: {e}"}
    ok = r.status == "converged" and r.factor_of_safety is not None
    out = {"factor_of_safety": float(r.factor_of_safety) if ok else None, "converged": ok,
           "status": r.status, "message": STATUS_MESSAGES[SolveStatus.CONVERGED] if ok else
           (r.message or "no factor of safety found"), "iterations": int(r.iterations),
           "warnings": [f"sarma: {w} (an inadmissible wedge system)" for w in r.warnings]}
    rec = {"boundary_angles": ang if isinstance(ang, str) else "given",
           "interslice_strength": st if isinstance(st, str) else "given",
           "critical_acceleration_at_F_1": r.kc_at_1,
           "boundaries": [{"base": [float(b[0]), float(b[1])], "top": [float(t[0]), float(t[1])]}
                          for b, t in zip(wd.B, wd.A)],
           "wedge_weights_kN_per_m": [float(v) for v in wd.W]}
    if ok and r.forces is not None:
        fo = r.forces
        rev = ground.slide_sign > 0           # solved mirrored: arrays in reverse order
        f = {k: (np.asarray(v)[::-1] if rev else np.asarray(v)) for k, v in fo.items()}
        rec["boundary_forces"] = [{"E_eff": float(e), "X": float(x)} for e, x in zip(f["E_eff"], f["X"])]
        rec["base_forces"] = [{"N_eff": float(nn), "T": float(t)} for nn, t in zip(f["N_eff"], f["T"])]
    if info is not None:
        rec["optimization"] = {"sweeps": info["sweeps"], "evaluations": info["evaluations"],
                               "fixed_boundaries": [j for j in range(1, n) if fixed[j]],
                               "admissible_only": True}
        if ok:
            out["warnings"].append("sarma: the boundary angles come from a local search; it "
                                   "finds a low factor of safety, not a proven minimum")
    out["sarma_wedges"] = rec
    return out


def _seg_dist(p, a, b) -> float:
    d = b - a
    L2 = float(d @ d)
    t = 0.0 if L2 == 0.0 else min(1.0, max(0.0, float((p - a) @ d) / L2))
    return float(np.hypot(*(p - a - t * d)))


def solve_surface(ground, surf, n_slices: int, methods, axis=None, supports=(),
                  interval=None, crossover: bool = False, sarma=None) -> tuple[dict, dict]:
    """Each method on one non-circular surface (brink.geometry.
    PolylineSurface), with status.  Returns (per-method results, surface
    description).  Bishop and Ordinary need ``axis`` (moment point).
    ``crossover``: equilibrium-curve check of the Spencer/GLE solutions
    (:func:`_status`).  ``sarma``: the settings of the method 'sarma'
    (analysis.sarma), which needs no slices."""
    if "sarma" in methods:
        rest = [m for m in methods if m != "sarma"]
        P = np.asarray(surf.points, float)
        out, desc = (solve_surface(ground, surf, n_slices, rest, axis, supports, interval,
                                   crossover) if rest else
                     ({}, {"type": "polyline", "points": P.tolist(),
                           "x_left": float(P[0, 0]), "x_right": float(P[-1, 0])}))
        out["sarma"] = _sarma(ground, surf, sarma or {})
        return out, desc
    from .lem import janbu_simplified_solve, surface_ground_interval
    from .reinforcement import apply_supports, resolve
    iv = interval if interval is not None else surface_ground_interval(ground, surf)
    desc = {"type": "polyline", "points": [[float(x), float(y)] for x, y in surf.points]}
    if getattr(surf, "weak_active", None) is not None:
        desc["weak_layers_on"] = [int(k) for k in surf.weak_active]
    if iv is None:
        return {m: _fail("surface_misses_ground") for m in methods}, desc
    iv, crack = truncate_at_crack(ground, surf, iv)
    if in_crack_zone(ground, surf, iv):
        return {m: _fail("inside_crack_zone") for m in methods}, desc
    sl = build_slices(ground, surf, n_slices=n_slices, interval=iv)
    if sl is None:
        return {m: _fail("no_slices") for m in methods}, desc
    desc.update(x_left=float(iv[0]), x_right=float(iv[1]), slices=int(sl.n_slices))
    loads = _crack_record(ground, crack, desc)
    if supports:
        resolved = resolve(supports, surf, ground)
        sl, sup_loads = apply_supports(sl, resolved, surf, ground.slide_sign)
        loads += sup_loads
        desc["support_forces"] = [{"name": r.name, "point": [round(r.point[0], 4), round(r.point[1], 4)],
                                   "force_kN_per_m": r.force, "governed_by": r.mode,
                                   "length_beyond_surface_m": r.bonded_length}
                                  for r in resolved]
    loads += _point_loads_on(ground, surf, iv)
    loads += _vertical_seismic_loads(ground, sl)
    loads = (loads + ponded_loads(ground, sl, surf)) or None
    kw = dict(loads=loads, distributed=ground.distributed or None, kh=ground.kh)
    ms = _moment_surface(surf, axis)
    if abs(driving_term(sl, ms, **kw)) < DRIVING_MIN:
        return {m: _fail("driving_below_limit") for m in methods}, desc
    js = janbu_simplified_solve(sl, circle=ms, **kw)
    out = {}
    for m in methods:
        if m in ("bishop", "ordinary") and axis is None:
            out[m] = _fail("needs_axis")
        elif m == "bishop":
            out[m] = _status(bishop_solve(sl, circle=ms, **kw))
        elif m == "ordinary":
            out[m] = _status(fellenius_solve(sl, circle=ms, **kw))
        elif m == "spencer":
            out[m] = _status(morgenstern_price_solve(sl, "constant", f_seed=js.F, circle=ms, **kw),
                             crossover)
        elif m == "gle":
            out[m] = _status(morgenstern_price_solve(sl, "half_sine", f_seed=js.F, circle=ms, **kw),
                             crossover)
        elif m == "janbu_corrected":
            out[m] = _status(janbu_corrected_solve(sl, ms, simplified=js, **kw))
    return out, desc


def _nc_limits(s, ground) -> tuple:
    lim = s.get("slope_limits")
    if not lim:
        return ()
    if isinstance(lim[0], (list, tuple)):
        return tuple(tuple(sorted(map(float, r))) for r in lim)
    return (tuple(sorted(map(float, lim))),)


def _nc_spec(s, ground, limits, n_slices):
    """The generator's specification and its generate function."""
    if s["type"] == "block_search":
        from .blocksearch import BlockObject, BlockSearchSpec, generate
        lm = {"random": "poly_random", "end": "poly_left_end", "end_segment": "poly_left"}
        rm = {"random": "poly_random", "end": "poly_right_end", "end_segment": "poly_right"}
        objs = [BlockObject(o["type"], np.asarray(o["points"], float),
                            left_mode=lm[o.get("left_end", "random")],
                            right_mode=rm[o.get("right_end", "random")], group=int(o["group"]))
                for o in s["objects"]]
        spec = BlockSearchSpec(samples=int(s["surfaces"]),
                               left=tuple(map(float, s["left_projection_angle"])),
                               right=tuple(map(float, s["right_projection_angle"])),
                               convex=bool(s["convex_only"]), optimize=bool(s["optimize"]),
                               objects=objs, multiple_groups=bool(s["multiple_groups"]))
        return spec, generate
    if s["type"] == "path_search":
        from .pathsearch import generate_path, path_spec
        spec = path_spec(ground, limits, n_slices, samples=int(s["surfaces"]),
                         optimize=bool(s["optimize"]), convex=bool(s["convex_only"]),
                         seg_len=s.get("segment_length"))
        return spec, generate_path
    from .pso import PsoSpec
    spec = PsoSpec(n_vertices=int(s["vertices"]), n_particles=int(s["particles"]),
                   max_iter=int(s["max_iterations"]), n_init=int(s["initial_surfaces"]),
                   convex=bool(s["convex_only"]), unimodal=not s["multimodal"],
                   optimize=bool(s["optimize"]))
    return spec, None


class _NcEvaluator:
    """``evaluate`` of brink.ncsearch.search for a native model: the factors
    of safety by search key of one surface.  A class (not a closure) so that
    the optimisation can send it to other processes."""

    def __init__(self, ground, n, axis, sup, keys, want):
        self.ground, self.n, self.axis, self.sup = ground, n, axis, sup
        self.keys, self.want = keys, want

    def __call__(self, surf, iv, methods=None):
        methods = self.keys if methods is None else methods
        ms = [_NC_METHOD[k] for k in methods if k in self.keys]
        if any(k in methods for k in ("spencer", "gle")):
            # Bishop and Ordinary on the screened surfaces, as Spencer/GLE
            ms += [m for m in ("bishop", "ordinary") if m in self.want and m not in ms]
        r, _ = solve_surface(self.ground, surf, self.n, ms, self.axis, self.sup, interval=iv)
        return {_NC_KEY[m]: r[m]["factor_of_safety"] for m in ms}


def _check_spencer_gle(res, ground, surfs, n, axis, sup, same_surface):
    """Add ``gle_check`` to a converged Spencer result and ``spencer_check``
    to a converged GLE result on a non-circular surface and warn when one is
    far below the other (brink.convergence.spencer_gle_check and
    gle_spencer_check).  The other method is solved on the method's surface
    (``surfs``: surface by method) even when it was not requested;
    ``same_surface``: ``res`` holds both on one surface (a given polyline)."""
    from .convergence import gle_spencer_check, spencer_gle_check
    for m, o, check in (("spencer", "gle", spencer_gle_check),
                        ("gle", "spencer", gle_spencer_check)):
        r = res.get(m)
        if not r or not r["converged"] or m not in surfs:
            continue
        own = (res.get(o) or {}).get("factor_of_safety")
        if same_surface and o in res:
            same = own
        else:
            same = solve_surface(ground, surfs[m], n, (o,), axis, sup)[0][o]["factor_of_safety"]
        chk = check(r["factor_of_safety"], same, own)
        msg = chk.pop("warning")
        r[f"{o}_check"] = chk
        if msg:
            r["warnings"].append(msg)


def _noncircular(model, a, methods, processes=1):
    """A given polyline, or a non-circular search (brink.ncsearch)."""
    from .geometry import PolylineSurface
    from .ncsearch import NC_STARTS, SearchSettings, search
    s = a["surface"]
    ground, n = model.ground, a["slices"]
    axis = a.get("axis")
    sup = list(model.supports or [])
    warnings = []
    if s["type"] == "polyline":
        surf = PolylineSurface(np.asarray(s["points"], float)).with_ends_on_ground(ground)
        res, desc = solve_surface(ground, surf, n, methods, axis, sup, crossover=True,
                                  sarma=a.get("sarma"))
        _check_spencer_gle(res, ground, {"spencer": surf, "gle": surf}, n, axis, sup,
                           same_surface=True)
        return res, {m: desc for m in methods}, {"type": "polyline"}, warnings
    limits = _nc_limits(s, ground)
    spec, generate = _nc_spec(s, ground, limits, n)
    # concave-angle limit of optimised surfaces: the model's value (null: no
    # limit); else 0 with convex_only; else, in format 0.6, the default
    # DEFAULT_MAX_CONCAVE_ANGLE (16 Dec 2026, issue #5; older formats keep
    # no limit, so their results do not change)
    if "max_concave_angle" in s:
        cmax, csrc = s["max_concave_angle"], "model"
    elif s["convex_only"]:
        cmax, csrc = 0.0, "convex_only"
    elif model.data["brink"] == "0.6":
        cmax, csrc = DEFAULT_MAX_CONCAVE_ANGLE, "default (format 0.6)"
    else:
        cmax, csrc = None, f"none (format {model.data['brink']})"
    want = [m for m in methods]
    keys = tuple(dict.fromkeys(["janbu"] + [_NC_KEY[m] for m in want]))

    evaluate = _NcEvaluator(ground, n, axis, sup, keys, tuple(want))
    hand = a.get("weak_layer_handling", "automatic")
    # one process per optimised method (the result does not depend on it);
    # BRINK_WORKERS caps the number
    if processes is None:
        cap = int(os.environ.get("BRINK_WORKERS", "0") or 0) or (os.cpu_count() or 1)
        processes = min(cap, len(want))
    st = SearchSettings(seed=int(s["seed"]), max_concave_angle=cmax, weak_layer_handling=hand,
                        optimise_methods=tuple(_NC_KEY[m] for m in want),
                        workers=max(1, int(processes)))
    out = search(ground, evaluate, spec, generate, limits, st,
                 swarm=s["type"] == "particle_swarm")
    info = {"type": s["type"], "seed": int(s["seed"]),
            "slope_limits": [list(r) for r in limits] or None,
            "convex_only": bool(s["convex_only"]),
            "max_concave_angle": cmax, "max_concave_angle_source": csrc,
            "spencer_gle_screen": st.mp_screen,
            "ranking_method": "janbu_corrected"}
    if ground.weak_layers:
        info["weak_layers"] = {"n": len(ground.weak_layers), "handling": hand}
    if out is None:
        info["trial_surfaces_analysed"] = 0
        return ({m: _fail("no_admissible_surface") for m in methods}, {m: None for m in methods},
                info, warnings)
    info.update(trial_surfaces_analysed=out["surfaces"], trial_surfaces_attempted=out["attempted"],
                surfaces_screened_for_spencer_gle=out["mp_surfaces"],
                # Spencer/GLE minima that depended on the solver's F scan were
                # rejected (brink.ncsearch.scan_robust, 13 Dec 2026)
                scan_check=out["scan_check"], scan_rejected=out["scan_rejected"])
    if s["type"] != "particle_swarm":
        info["surfaces"] = int(s["surfaces"])
    if out["swarm_stats"]:
        ss = out["swarm_stats"]
        info["swarm"] = {"vertices": spec.n_vertices, "particles": spec.n_particles,
                         "max_iterations": spec.max_iter, "initial_surfaces": spec.n_init,
                         "multimodal": not spec.unimodal, "iterations": ss["iterations"],
                         "evaluations": ss["evaluations"]}
    info["optimize"] = ({"local_optimiser": st.local_optimiser, "starts": NC_STARTS[st.local_optimiser],
                         "vertex_refine_rounds": st.refine_rounds,
                         "bobyqa_maxfun": st.bobyqa_maxfun, "max_concave_angle": cmax,
                         "max_concave_angle_source": csrc,
                         "processes": st.workers}
                        if spec.optimize else False)
    res, surfaces = {}, {}
    vals, crit = out["vals"], out["crit"]
    for m in methods:
        k = _NC_KEY[m]
        if k not in crit:
            res[m], surfaces[m] = _fail("no_admissible_surface"), None
            continue
        r, desc = solve_surface(ground, crit[k], n, (m,), axis, sup, crossover=True)
        res[m], surfaces[m] = r[m], desc
        if r[m]["converged"] and not math.isclose(r[m]["factor_of_safety"], vals[k], rel_tol=1e-9):
            warnings.append(f"{m}: the re-solved critical surface gives {r[m]['factor_of_safety']:.6g}, "
                            f"the search recorded {vals[k]:.6g}")
        P = crit[k].points
        for lo, hi in limits:
            for x in (P[0, 0], P[-1, 0]):
                if lo < hi and (abs(x - lo) < 1e-3 * (hi - lo) or abs(x - hi) < 1e-3 * (hi - lo)) \
                        and not (abs(x - ground.surface[0, 0]) < 1e-9 or abs(x - ground.surface[-1, 0]) < 1e-9):
                    warnings.append(f"{m}: an end of the critical surface (x = {x:.4g}) lies on a slope "
                                    f"limit; the minimum may lie beyond it. Widen the slope limits and "
                                    f"run again.")
    _check_spencer_gle(res, ground, crit, n, axis, sup, same_surface=False)
    n_rej = sum(out["scan_rejected"].values())
    if n_rej:
        warnings.append(f"{n_rej} candidate Spencer/GLE minima were rejected because their factor of "
                        "safety depended on the solver's scan of trial factors (no root, or a "
                        "different one, with a shifted or finer scan). The reported minima passed "
                        "this check.")
    warnings.append(f"the non-circular search is random (seed {int(s['seed'])}): it finds a low "
                    "factor of safety, not a proven minimum. For a design check, run again with "
                    "another seed (and more surfaces) and report the lowest value.")
    return res, surfaces, info, warnings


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
    if (sup or ground.distributed or ground.point_loads or ground.kh or ground.kv
            or ground.drawdown is not None):
        # the search minimises the reported problem: every circle with the
        # nails, the surface loads and the seismic force (the built-in
        # evaluator has none of them)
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
        r, surf = solve_circle(ground, c, a["slices"], (m,), limits, sup, crossover=True)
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


def _reliability(model, res, surfaces, max_updates: int = 3, processes=1) -> dict:
    """FORM on a representative slip surface, with a search at the design
    point as a check; when another surface fails there, FORM is repeated on
    that surface (at most ``max_updates`` times) and the lowest beta governs.
    Optional Monte Carlo on the governing surface.  See brink.reliability.
    Circles and (format 0.6) non-circular surfaces: a given surface has no
    search check; a search (grid, block, path, particle swarm) is run again
    at the design point, with the same settings and seed."""
    from scipy.stats import norm
    from .model import build_ground, build_supports, load
    from .reliability import (LimitStateError, correlation_factor, form, importance_sampling,
                              model_at, monte_carlo, variables_of)
    data = model.data
    rel = data["reliability"]
    m = rel["method"]
    a = data["analysis"]
    s = a["surface"]
    limits = (tuple(s["slope_limits"]),) if s.get("slope_limits") else ()
    do_form = rel.get("form", True)
    out = {"method": m, "limit_state": f"g = F_{m} - 1 on a representative slip surface"
           if do_form else f"F_{m} < 1 on the critical surface of each sample",
           "target_beta": rel.get("target_beta"), "_warnings": []}
    if not res[m]["converged"] or not surfaces.get(m):
        out.update(status="failed", message=f"no converged {m} result at the mean values; "
                                            "the limit state is not defined")
        return out
    var = variables_of(data)
    L = correlation_factor(data, var)
    if L is not None:
        out["correlations"] = {
            "coefficients": [dict(c) for c in rel["correlations"]],
            "model": "coefficients between the underlying standard normal variables (Nataf "
                     "model without adjustment of the coefficients)"}

    def x_of(u):
        u = np.asarray(u, float)
        if L is not None:
            u = L @ u
        x = np.array([v.to_x(float(ui)) for v, ui in zip(var, u)])
        for i, v in enumerate(var):
            if v.parameter == "ru":
                x[i] = min(max(x[i], 0.0), 0.99)   # physical range of r_u
        return x

    circular = s["type"] in ("circle", "grid_search")
    searched = s["type"] not in ("circle", "polyline")

    def solve_on(ground, d, c):
        """F of the method on the fixed surface ``c`` (a circle or, since 16 Dec
        2026, a polyline: format 0.6) for the model ``d``."""
        if isinstance(c, Circle):
            r, _ = solve_circle(ground, c, a["slices"], (m,), limits, build_supports(d, ground))
        else:
            r, _ = solve_surface(ground, c, a["slices"], (m,), a.get("axis"),
                                 build_supports(d, ground))
        return r[m]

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
            r = solve_on(ground, d, c)
            if not r["converged"]:
                cache[key] = r["status"]
                raise LimitStateError(r["status"])
            cache[key] = r["factor_of_safety"] - 1.0
            return cache[key]
        return g

    def surface_of(desc):
        """The fixed slip surface of a result's surface description; a
        polyline keeps the weak layers its search switched on."""
        if "center" in desc:
            return Circle(float(desc["center"][0]), float(desc["center"][1]), float(desc["radius"]))
        from .geometry import PolylineSurface
        p = PolylineSurface(np.asarray(desc["points"], float))
        if desc.get("weak_layers_on") is not None:
            p.weak_active = tuple(int(k) for k in desc["weak_layers_on"])
        return p

    def key_of(c):
        if isinstance(c, Circle):
            return (round(c.xc, 6), round(c.yc, 6), round(c.R, 6))
        return tuple(np.round(c.points, 6).ravel())

    def record_of(c):
        if isinstance(c, Circle):
            return {"center": [c.xc, c.yc], "radius": c.R}
        out_ = {"points": c.points.tolist()}
        if getattr(c, "weak_active", None) is not None:
            out_["weak_layers_on"] = list(c.weak_active)
        return out_

    circle = circle0 = surface_of(surfaces[m])
    # the rebuilt surface must give the reported result at the mean values
    # (a polyline is rebuilt from its points: a check that nothing is lost)
    r0 = solve_on(model.ground, data, circle)
    if not (r0["converged"] and math.isclose(r0["factor_of_safety"], res[m]["factor_of_safety"],
                                             rel_tol=1e-9)):
        out.update(status="failed", message=f"the critical surface re-solved at the mean values gives "
                                            f"{r0['factor_of_safety']} instead of "
                                            f"{res[m]['factor_of_safety']}; the limit state is not "
                                            "reproducible")
        return out

    def run_sampling():
        """reliability.sampling (format 0.6): F of the method for each sample,
        on the critical surface searched again for that sample ('search') or
        on the critical surface at the nominal values ('fixed')."""
        from .reliability import latin_hypercube, sampling_summary
        sp = rel["sampling"]
        n, seed = int(sp["samples"]), int(rel["seed"])
        if sp["scheme"] == "latin_hypercube":
            U = latin_hypercube(n, len(var), seed)
        else:
            U = np.random.default_rng(seed).standard_normal((n, len(var)))
        on_search = sp["surface"] == "search" and searched
        g_fixed = None if on_search else limit_state(circle0)
        fs, xs_all, errors, search_w = [], [], {}, {}
        for u in U:
            x = x_of(u)
            xs_all.append(x)
            f = None
            try:
                if on_search:
                    d_k = model_at(data, var, x)
                    d_k.pop("reliability", None)
                    mk = load(d_k)
                    if circular:
                        rk, _, _, wk = _grid(mk, mk.data["analysis"], [m])
                    else:
                        rk, _, _, wk = _noncircular(mk, mk.data["analysis"], [m], processes)
                    for w in wk:
                        # grouped by their text without the numbers of the sample
                        k = re.sub(r"-?\d+(\.\d+)?(e-?\d+)?", "#", w)[:160]
                        search_w[k] = search_w.get(k, 0) + 1
                    if rk[m]["converged"]:
                        f = float(rk[m]["factor_of_safety"])
                    else:
                        errors[rk[m]["status"]] = errors.get(rk[m]["status"], 0) + 1
                else:
                    f = float(g_fixed(u) + 1.0)
            except LimitStateError as e:
                errors[str(e)] = errors.get(str(e), 0) + 1
            except Exception as e:  # noqa: BLE001 - counted and reported
                k = f"{type(e).__name__}: {e}"
                errors[k] = errors.get(k, 0) + 1
            fs.append(f)
        summ = sampling_summary(fs, sp["scheme"], seed)
        summ["surface"] = ("critical surface searched again for each sample (same search "
                           "settings and seed)" if on_search else
                           "critical surface at the nominal values (fixed)")
        if errors:
            summ["not_evaluated_reasons"] = errors
        if search_w:
            summ["search_warnings"] = search_w
            out["_warnings"].append(
                "reliability sampling: the searches of some samples gave warnings (see "
                "reliability.sampling.search_warnings, counted per message); e.g. a critical "
                "centre on the edge of the grid means that sample's F may be too high")
        X = np.array(xs_all)
        summ["sampled_variables"] = {v.name: {"mean": float(X[:, i].mean()),
                                              "sd": float(X[:, i].std(ddof=1)) if n > 1 else None,
                                              "min": float(X[:, i].min()), "max": float(X[:, i].max())}
                                     for i, v in enumerate(var)}
        summ["factors_of_safety"] = fs
        if summ["not_evaluated"]:
            out["_warnings"].append(
                f"reliability sampling: {summ['not_evaluated']} of {n} samples gave no converged "
                f"{m} result and are left out of P_f and the mean factor of safety")
        if sp["scheme"] == "latin_hypercube":
            summ["interval_note"] = ("the 95% intervals assume independent samples; for a Latin "
                                     "hypercube they are conservative (too wide)")
        out["sampling"] = summ
        return summ

    if not do_form:
        summ = run_sampling()
        ok = summ.get("evaluated", 0) > 0
        out.update(status="ok" if ok else "failed",
                   probability_of_failure=summ.get("probability_of_failure"),
                   factor_of_safety_at_means=res[m]["factor_of_safety"],
                   variables=[v.record() for v in var])
        if not ok:
            out["message"] = "no sample gave a converged result"
        return out
    tried, rounds = set(), []
    for k in range(1 + max_updates):
        key = key_of(circle)
        if key in tried:
            break
        tried.add(key)
        g = limit_state(circle)
        rd = {"surface": record_of(circle)}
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
        if not searched:
            break
        try:
            d_star = model_at(data, var, xs)
            d_star.pop("reliability", None)
            ms = load(d_star)
            # the same search (same seed for a random one) at the design point
            if circular:
                r2, surf2, _, _ = _grid(ms, ms.data["analysis"], [m])
            else:
                r2, surf2, _, _ = _noncircular(ms, ms.data["analysis"], [m], processes)
            f2 = r2[m]["factor_of_safety"]
        except Exception as e:  # noqa: BLE001 - reported
            rd["design_point_search_check"] = {"error": f"{type(e).__name__}: {e}"}
            break
        ok = f2 is None or f2 >= 1.0 - 5e-3
        rd["design_point_search_check"] = {"factor_of_safety": f2, "consistent": ok,
                                           "critical_surface": surf2.get(m)}
        if ok or not surf2.get(m):
            break
        circle = surface_of(surf2[m])
    good = [r for r in rounds if r.get("beta") is not None]
    if not good:
        out.update(status="failed", message=rounds[-1].get("message", "FORM failed"),
                   rounds=rounds)
        return out
    gov = min(good, key=lambda r: r["beta"])
    last_check = rounds[-1].get("design_point_search_check", {})
    consistent = bool(last_check.get("consistent", not searched))
    beta = gov["beta"]
    status = "ok" if all(r["status"] == "ok" for r in good) and consistent else "not_converged"
    out.update(
        status=status, beta=beta, probability_of_failure=float(norm.cdf(-beta)),
        meets_target=(None if rel.get("target_beta") is None
                      else bool(beta >= rel["target_beta"] and consistent)),
        factor_of_safety_at_means=res[m]["factor_of_safety"],
        governing_surface=gov["surface"], design_point=gov["design_point"], alpha=gov["alpha"],
        surface_updates=len(rounds) - 1, search_check_consistent=consistent,
        variables=[v.record() for v in var],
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
    if rel.get("sampling"):
        run_sampling()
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
        r, surf = solve_circle(ground, c, n_slices, list(grid_best), (), sup, interval=iv,
                               crossover=True)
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


#: Caveat on every result of a model with an Anisotropic Linear material whose
#: bedding direction follows a bedding surface (16 Dec 2026, GitHub issue #2).
#: A slice takes the direction of the bedding-surface segment nearest to its
#: base midpoint; next to a bend of the bedding surface a slice cut a little
#: differently takes the other segment's direction and, at a different angle
#: to the bedding, a different strength.  On Slide2's #105 brink and Slide
#: agree on the same slices (0.0004%), but Slide divides a surface into
#: slices by a rule that could not be determined; on 6% of its surfaces
#: the factor of safety differs by up to 1.2% for this reason.  Three
#: criteria for a targeted warning were tried and none predicted it.
ANISO_SURFACE_CAVEAT = (
    "anisotropic strength with a bedding surface: next to a bend of the bedding surface a "
    "slice takes the bedding direction (and so the strength) of one segment or the other "
    "depending on where the slices are cut. Programs that divide the surface into "
    "slices differently can differ by about 1% for this reason (Slide2 verification "
    "problem #105: up to 1.2%). brink's optimiser can settle on such places; compare the "
    "critical surface with other surfaces and methods before relying on small margins.")


def run(model, processes: int | None = 1) -> dict:
    """Analyse a validated model; returns a JSON-serialisable dict.

    ``processes``: processes for the local optimisation of a non-circular
    search, one method per process (the result does not depend on it).
    None: one per optimised method, capped by the processor count and the
    environment variable BRINK_WORKERS.  More than one starts new Python
    processes, which on Windows and macOS import the calling script again:
    a script must then run brink under ``if __name__ == "__main__":``.
    The command line and the MCP server pass None."""
    t0 = time.time()
    a = model.data["analysis"]
    methods = list(a["methods"])
    s = a["surface"]
    warnings = list(model.warnings)
    if any(r.material.aniso is not None and np.ndim(r.material.aniso[4]) > 0
           for r in model.ground.regions):
        # (16 Dec 2026, GitHub issue #2) no criterion found predicts when it
        # matters, so the caveat goes with every such result
        warnings.append(ANISO_SURFACE_CAVEAT)
    if s["type"] == "circle":
        c = Circle(float(s["center"][0]), float(s["center"][1]), float(s["radius"]))
        res, surf = solve_circle(model.ground, c, a["slices"], methods, supports=model.supports,
                                 crossover=True)
        surfaces = {m: surf for m in methods}
        search = {"type": "circle"}
    elif s["type"] == "grid_search":
        res, surfaces, search, w = _grid(model, a, methods)
        warnings += w
    else:
        res, surfaces, search, w = _noncircular(model, a, methods, processes)
        warnings += w
    rd = model.data.get("rapid_drawdown")
    rd_settings = None
    if rd:
        from .drawdown import RDD_NAMES
        from .model import DRAWDOWN_METHODS
        rd_settings = {"method": rd["method"], "description": RDD_NAMES[DRAWDOWN_METHODS[rd["method"]]],
                       "undrained_materials": sorted(rd["undrained_materials"]),
                       "unit_weights_from": "water.water_table (before drawdown)"}
    for m in methods:
        res[m]["method"] = METHODS[m][1]
        if rd_settings:
            res[m]["method"] += f"; rapid drawdown: {rd_settings['description']}"
        if s["type"] not in ("circle", "grid_search") and m in ("bishop", "ordinary") and a.get("axis"):
            res[m]["method"] += (f"; non-circular surface: moments about the axis "
                                 f"({a['axis'][0]:g}, {a['axis'][1]:g})")
        res[m]["critical_surface"] = surfaces[m]
    n_ok = sum(r["converged"] for r in res.values())
    status = "ok" if n_ok == len(methods) else ("partial" if n_ok else "failed")
    if status != "ok":
        warnings.append("not every requested method converged; see each method's status "
                        "and message. Do not report a factor of safety for those methods.")
    rel = None
    if "reliability" in model.data:
        rel = _reliability(model, res, surfaces, processes=processes)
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
                     "seismic_kh": float(model.ground.kh),
                     "seismic_kv": float(model.ground.kv),
                     "rapid_drawdown": rd_settings,
                     "failure_direction": {
                         "used": "left_to_right" if model.ground.slide_sign > 0 else "right_to_left",
                         "source": getattr(model.ground, "direction_source", "geometry")},
                     "solver": {"bishop_tolerance": 1e-12, "morgenstern_price_tolerance": 1e-10,
                                # admissibility of Spencer/GLE roots (brink.lem)
                                "spencer_gle_lambda_max": lem.MP_LAMBDA_MAX,
                                "spencer_gle_min_denominator": lem.MP_D_MIN}},
        "warnings": warnings,
        "verification": "see report/overview.pdf in the brink repository for which cases and "
                        "methods are verified, and against what",
        "disclaimer": DISCLAIMER,
        "environment": {"python": platform.python_version(), "numpy": np.__version__},
        "elapsed_s": round(time.time() - t0, 3),
    }
