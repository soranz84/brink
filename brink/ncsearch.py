"""Search for the critical non-circular slip surface of each method.

One implementation for the verification batch (``verification/
run_slim_batch.py``, Slide models) and for brink's own input format
(:mod:`brink.analysis`, format 0.3); moved here from the batch on 12 Dec 2026
without a change of the numbers (the batch's results on five non-circular
models were compared before and after, see report/overview.tex).

The search (each step brink's own, documented in the modules named):

1. Trial surfaces: a block search (:mod:`brink.blocksearch`), a path search
   (:mod:`brink.pathsearch`) or the personal bests of a particle swarm driven
   by Janbu corrected (:mod:`brink.pso`).  With weak layers every on/off case
   of a trial surface is a surface of its own (:mod:`brink.weaklayer`).
2. Janbu corrected on every surface; Spencer and GLE (and Bishop and the
   Ordinary method when the evaluator gives them) on the surfaces within
   ``mp_screen`` of the Janbu minimum.  Each method keeps its own minimum.
3. Optional local optimisation of each method's critical surface
   (``optimize``): a Monte-Carlo random walk from the best few surfaces,
   vertex refinement, then BOBYQA (:mod:`brink.pathsearch`,
   :mod:`brink.bobyqa`).
4. Every method on every method's critical surface; a method keeps the
   lowest.

``evaluate(surface, interval, methods=...)`` returns a dict of factors of
safety by method key (``janbu``: Janbu corrected, ``spencer``, ``gle``,
``bishop``, ``fellenius``), ``None`` for a method that gave none.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

#: start surfaces per method for each local optimiser (see the batch's notes
#: of 10 Dec 2026 in verification/run_slim_batch.py)
NC_STARTS = {"walk": 5, "bobyqa": 10, "walk+bobyqa": 5}
#: fixed sub-stream of the surface optimiser per method (independent of which
#: other methods are optimised, and in which order)
NC_OPT_STREAM = {"janbu": 1, "spencer": 2, "gle": 3, "bishop": 4, "fellenius": 5}

#: methods whose new minima are tested for dependence on the solver's F scan
#: (13 Dec 2026; see :func:`scan_robust`)
SCAN_CHECK_METHODS = ("spencer", "gle")
#: largest relative difference between the values with the normal, shifted
#: and finer scans for a minimum to be kept
SCAN_CHECK_RTOL = 1e-6
#: the scan variants of the check (brink.lem.mp_scan_variant): shifted by a
#: quarter, a half and three quarters of a step, and four times as fine.
#: With only the half-step shift and a twice-finer scan (whose points are the
#: normal and the shifted ones together), #085 active GLE still reached a
#: minimum, 1.1750, that has no root with the scan shifted by 0.71 of a step.
SCAN_CHECK_VARIANTS = (("shift", 0.25), ("shift", 0.5), ("shift", 0.75), ("fine", 4))


def scan_robust(evaluate, sf, iv, m_: str, f_: float) -> bool:
    """True if method ``m_``'s factor of safety ``f_`` on surface ``sf`` does
    not depend on the F scan of :func:`brink.lem.morgenstern_price_solve`:
    the same value (within :data:`SCAN_CHECK_RTOL`) with every scan of
    :data:`SCAN_CHECK_VARIANTS`.

    Why (13 Dec 2026, decided by the project owner): when two roots of the
    moment residual lie inside one scan step, the root with the smallest
    |lambda| gives no sign change and is not seen.  The local optimiser then
    finds surfaces on which the reported root sits just above a scan point and
    vanishes or jumps with any other scan; such a minimum is an artefact of
    the scan.  Of the 120 critical Spencer/GLE surfaces of the verification
    batch, 10 were so (#015, #076, #078 case 2b/3b, #083 profile II, #085
    active and passive, #086, #087-2), all below the published value
    (#085 active GLE 1.105 against 2.051).  A surface that fails is rejected
    as a minimum, as an inadmissible one is."""
    from .lem import mp_scan_variant
    if m_ not in SCAN_CHECK_METHODS:
        return True
    for variant in SCAN_CHECK_VARIANTS:
        with mp_scan_variant(variant):
            g = (evaluate(sf, iv, methods=(m_,)) or {}).get(m_)
        if g is None or not np.isfinite(g) or abs(g - f_) > SCAN_CHECK_RTOL * abs(f_):
            return False
    return True


@dataclass
class SearchSettings:
    """Settings of :func:`search`.  The defaults are the verification batch's
    (12 Dec 2026)."""
    #: Spencer/GLE on the surfaces within this fraction of the Janbu minimum
    mp_screen: float = 0.25
    #: "walk", "bobyqa" or "walk+bobyqa"
    local_optimiser: str = "walk+bobyqa"
    #: vertex-doubling rounds after the optimisation
    refine_rounds: int = 3
    #: evaluation limit of one BOBYQA run
    bobyqa_maxfun: int = 3000
    #: methods that drive a particle swarm of their own ("janbu" always)
    swarm_methods: tuple = ("janbu",)
    #: seed of the random numbers (reproducible; not Slide's sequence)
    seed: int = 20261129
    #: largest concave angle (degrees) of an optimised surface; None: no limit
    max_concave_angle: float | None = None
    #: largest sum of the concave angles (degrees); None: no limit
    total_concave_angle: float | None = None
    #: with ``max_concave_angle``: optimise a second time, first without the
    #: limit, then from the convex hull of that surface with it; the lower
    #: value is kept (30 Dec 2026, :func:`_convex_restart`)
    convex_restart: bool = False
    #: weak-layer handling: "snap" or "automatic"
    weak_layer_handling: str = "snap"
    #: methods to optimise; None: every method with a value
    optimise_methods: tuple | None = None
    #: processes for the local optimisation, one method per process (12 Dec
    #: 2026, speed).  Each method's optimisation is independent of the others
    #: (its own start surfaces and random stream), so the result does not
    #: depend on this number.  Needs a picklable ``evaluate`` and ground;
    #: 1: in this process.
    workers: int = 1
    #: reject a new Spencer/GLE minimum whose value depends on the solver's F
    #: scan (13 Dec 2026, :func:`scan_robust`)
    scan_check: bool = True
    extra: dict = field(default_factory=dict)


def search(ground, evaluate, spec, generate, limits: tuple, settings: SearchSettings,
           swarm: bool = False) -> dict | None:
    """Run the search; None when no trial surface gave a Janbu value.

    ``spec``: the search's specification (``samples``, ``optimize``,
    ``convex`` and the generator's own fields); ``generate(ground, spec,
    limits, rng)`` draws one trial surface (not used with ``swarm``).
    Returns ``vals`` / ``crit`` (factor of safety and surface by method key)
    and counts of the search."""
    from .lem import surface_ground_interval
    from .weaklayer import cases as weak_cases
    st = settings
    rng = np.random.default_rng(st.seed)
    lims = limits
    n_target = spec.samples
    handling = st.weak_layer_handling
    recs = []
    tries = 0
    n_ok = 0            # trial surfaces with at least one valid case
    swarm_stats = None
    swarm_best = {}
    if swarm:
        from .pso import pso_search

        def fs_of(m_):
            def fs(sf):
                iv_ = surface_ground_interval(ground, sf)
                if iv_ is None:
                    return None
                return (evaluate(sf, iv_, methods=(m_,)) or {}).get(m_)
            return fs
        found, swarm_stats = pso_search(fs_of("janbu"), ground, spec, lims, rng)
        # a swarm of its own for each further method (swarm_methods): each
        # method keeps its own minimum, and on #105 the Janbu-driven swarm
        # left Bishop and Spencer about 1% above surfaces that exist
        for m_ in st.swarm_methods:
            if m_ == "janbu":
                continue
            f_m, _ = pso_search(fs_of(m_), ground, spec, lims,
                                np.random.default_rng([st.seed, NC_OPT_STREAM[m_], 7]))
            if f_m:
                swarm_best[m_] = f_m[0]
        for sf, _ in found:
            iv = surface_ground_interval(ground, sf)
            v = evaluate(sf, iv, methods=("janbu",))
            if v and v.get("janbu") is not None and np.isfinite(v["janbu"]) and v["janbu"] > 0:
                recs.append((sf, iv, v))
        tries = n_ok = swarm_stats["evaluations"]
        n_target = 0
    while n_ok < n_target and tries < 20 * n_target:
        tries += 1
        surf0 = generate(ground, spec, lims, rng)
        if surf0 is None:
            continue
        # weak layers (9 Dec 2026, brink.weaklayer): every case of the trial
        # surface is a record; the search minimum is then the minimum over
        # the cases, as automatic case generation records it
        any_ok = False
        for surf in weak_cases(surf0, ground, handling):
            if lims and not _within_limits(surf, lims):
                continue
            iv = surface_ground_interval(ground, surf)
            if iv is None:
                continue
            v = evaluate(surf, iv, methods=("janbu",))
            if not v or v.get("janbu") is None or not np.isfinite(v["janbu"]) or v["janbu"] <= 0:
                continue
            recs.append((surf, iv, v))
            any_ok = True
        n_ok += any_ok
    if not recs:
        return None
    best = {"janbu": min(recs, key=lambda r: r[2]["janbu"])}
    jmin = best["janbu"][2]["janbu"]
    vals = {"janbu": jmin}
    crit = {"janbu": best["janbu"][0]}
    cand = [r for r in recs if r[2]["janbu"] <= jmin * (1.0 + st.mp_screen)]
    # new Spencer/GLE minima that depend on the solver's F scan are rejected
    # (scan_robust); counted by stage for the record
    rejected = {"screen": 0, "optimise": 0, "final": 0}

    def robust(sf, iv_, m_, f_, stage):
        if not st.scan_check or scan_robust(evaluate, sf, iv_, m_, f_):
            return True
        rejected[stage] += 1
        return False
    for surf, iv, _ in cand:
        v = evaluate(surf, iv, methods=("spencer", "gle")) or {}
        for m_ in ("spencer", "gle", "bishop", "fellenius"):
            f_ = v.get(m_)
            if (f_ is not None and np.isfinite(f_) and f_ > 0 and (m_ not in vals or f_ < vals[m_])
                    and robust(surf, iv, m_, f_, "screen")):
                vals[m_], crit[m_] = f_, surf
    for m_, (sf, f_) in swarm_best.items():
        if (m_ not in vals or f_ < vals[m_]) and robust(
                sf, surface_ground_interval(ground, sf), m_, f_, "screen"):
            vals[m_], crit[m_] = f_, sf
    # local optimisation of each method's critical surface (Slide2 help,
    # Optimize Surfaces) when the search asks for it
    if getattr(spec, "optimize", False):
        # start from the best few surfaces of each method (Janbu ranking for
        # Spencer/GLE among the screened ones), ends sliding along the ground
        n_starts = NC_STARTS[st.local_optimiser]
        ranked = [r[0] for r in sorted(recs, key=lambda r: r[2]["janbu"])[:n_starts]]
        todo = [m_ for m_ in crit
                if st.optimise_methods is None or m_ in st.optimise_methods]
        jobs = [(m_, vals[m_], crit[m_],
                 [crit[m_]] + [s for s in ranked if s is not crit[m_]][:n_starts - 1])
                for m_ in todo]
        outs = _run_jobs(jobs, ground, evaluate, lims, st)
        for (m_, *_), (f_, s_, n_rej) in zip(jobs, outs):
            vals[m_], crit[m_] = f_, s_
            rejected["optimise"] += n_rej
        if st.convex_restart and st.max_concave_angle is not None:
            for m_, (f_, s_, n_rej) in _convex_restart(
                    jobs, ground, evaluate, lims, st, robust).items():
                rejected["optimise"] += n_rej
                if s_ is not None and f_ < vals[m_]:
                    vals[m_], crit[m_] = f_, s_
    # every method on every method's critical surface (9 Dec 2026): a method
    # keeps the lowest of them.  The screen and the per-method optimisation
    # could leave a method on a worse surface than another method found
    # (#109: Bishop 3.76 on its own surface, 1.79 on Janbu's optimised one).
    _share_surfaces(vals, crit, ground, evaluate, robust)
    return {"vals": vals, "crit": crit, "surfaces": len(recs), "attempted": tries,
            "mp_surfaces": len(cand), "samples": n_target, "swarm_stats": swarm_stats,
            "scan_check": st.scan_check, "scan_rejected": rejected}


def _share_surfaces(vals, crit, ground, evaluate, robust):
    """Every method on every method's critical surface; ``vals`` and ``crit``
    are updated where another method's surface gives a lower value."""
    from .lem import surface_ground_interval
    for c in list({id(c): c for c in crit.values()}.values()):
        iv_ = surface_ground_interval(ground, c)
        if iv_ is None:
            continue
        v_ = evaluate(c, iv_) or {}
        for m_ in list(vals):
            f_ = v_.get(m_)
            if (f_ is not None and np.isfinite(f_) and f_ > 0 and f_ < vals[m_]
                    and robust(c, iv_, m_, f_, "final")):
                vals[m_], crit[m_] = f_, c


def _run_jobs(jobs, ground, evaluate, lims, st):
    """:func:`_optimise_method` for every job (method, F, surface, starts)."""
    if st.workers > 1 and len(jobs) > 1:
        # (one BLAS thread per process: brink/__init__.py sets it in the
        # environment, which the processes inherit)
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=min(st.workers, len(jobs))) as ex:
            return list(ex.map(_optimise_method, *zip(*[
                (*j, ground, evaluate, lims, st) for j in jobs])))
    with _one_blas_thread():
        return [_optimise_method(*j, ground, evaluate, lims, st) for j in jobs]


def convex_hull_below(P: np.ndarray) -> np.ndarray:
    """The lower convex hull of a surface's points (x increasing): the convex
    surface with the same ends that nowhere lies above it."""
    P = np.asarray(P, float)
    keep = np.r_[True, np.diff(P[:, 0]) > 1e-6]     # (nearly) coincident points
    h: list = []
    for p in P[keep]:
        while len(h) >= 2 and ((h[-1][0] - h[-2][0]) * (p[1] - h[-2][1])
                               - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0])) <= 0:
            h.pop()
        h.append(p)
    return np.array(h)


def _convex_restart(jobs, ground, evaluate, lims, st, robust) -> dict:
    """Optimisation without the concave limit, then from the convex hull of
    each method's surface with it (30 Dec 2026, brink's own).

    Why: a block-search surface has four vertices and the vertices the
    optimiser inserts are collinear; moving any one of them makes concave
    angles at its neighbours, so under a limit of 2 degrees the surface can
    hardly change its shape (#074: Bishop 1.326, with this restart 1.089).
    Returns {method: (F, surface or None, surfaces rejected by the scan
    check)}; the surfaces obey the limit."""
    from .geometry import PolylineSurface
    from .lem import surface_ground_interval
    free = replace(st, max_concave_angle=None, total_concave_angle=None)
    vals, crit, rej = {}, {}, {}
    for (m_, *_), (f_, s_, n_) in zip(jobs, _run_jobs(jobs, ground, evaluate, lims, free)):
        vals[m_], crit[m_], rej[m_] = f_, s_, n_
    _share_surfaces(vals, crit, ground, evaluate, robust)
    again = []
    for m_, c in crit.items():
        s = _as_case(ground, PolylineSurface(convex_hull_below(c.points)),
                     getattr(c, "weak_active", None))
        iv = surface_ground_interval(ground, s) if s is not None else None
        f_ = (evaluate(s, iv, methods=(m_,)) or {}).get(m_) if iv is not None else None
        if (f_ is not None and np.isfinite(f_) and f_ > 0
                and robust(s, iv, m_, f_, "optimise")):
            again.append((m_, f_, s, [s]))
    out = {m_: (np.inf, None, rej[m_]) for m_ in crit}
    for (m_, *_), (f_, s_, n_) in zip(again, _run_jobs(again, ground, evaluate, lims, st)):
        out[m_] = (f_, s_, rej[m_] + n_)
    return out


def _one_blas_thread():
    """One BLAS thread while the optimisation runs in this process: its
    result depends on the thread count (see brink/__init__.py).  Needed only
    when numpy was loaded before brink; uses threadpoolctl if installed,
    otherwise does nothing."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        import contextlib
        return contextlib.nullcontext()
    return threadpool_limits(limits=1, user_api="blas")


def _as_case(ground, sf, act):
    """An optimised surface keeps the on/off states of its case and is
    clipped by its active layers again (help, Weak Layer: optimisation
    "while maintaining constant the states of the weak layers")."""
    if act is None or not getattr(ground, "weak_layers", None):
        return sf
    from .geometry import PolylineSurface
    from .weaklayer import clip
    Q = clip(sf.points, ground, list(act))
    if Q is None:
        return None
    s_ = PolylineSurface(Q)
    s_.weak_active = act
    return s_


def _fs_for(ground, evaluate, lims, st, m_, act=None, rej=None, best=None):
    """The objective of the optimisation: method ``m_``'s factor of safety
    of an admissible surface, None otherwise.

    With ``st.scan_check``, a value below every value accepted so far
    (``best[0]``, shared by the stages of one method's optimisation) is
    accepted only if it does not depend on the solver's F scan
    (:func:`scan_robust`); otherwise the surface counts as inadmissible and
    ``rej[0]`` is incremented.  Values above the best so far cannot become
    the optimiser's result, so they are not tested (13 Dec 2026)."""
    from .gridsearch import within_slope_limits
    from .lem import surface_ground_interval
    from .pathsearch import max_concave_angle, total_concave_angle
    cmax, ctot = st.max_concave_angle, st.total_concave_angle
    check = st.scan_check and m_ in SCAN_CHECK_METHODS
    if best is None:
        best = [np.inf]
    if rej is None:
        rej = [0]

    def fs(sf):
        sf = _as_case(ground, sf, act)
        if sf is None:
            return None
        P = sf.points
        if cmax is not None and max_concave_angle(P) > cmax + 1e-9:
            return None
        if ctot is not None and total_concave_angle(P) > ctot + 1e-9:
            return None
        if np.any(P[1:-1, 1] > ground.y_top(P[1:-1, 0]) + 1e-9):
            return None
        # the ends stay within the slope limits (as at generation)
        if lims and not within_slope_limits((P[0, 0], P[-1, 0]), lims):
            return None
        iv_ = surface_ground_interval(ground, sf)
        if iv_ is None:
            return None
        v_ = evaluate(sf, iv_, methods=(m_,)) or {}
        f_ = v_.get(m_)
        if f_ is None or not np.isfinite(f_) or f_ <= 0:
            return None
        if check and f_ < best[0]:
            if not scan_robust(evaluate, sf, iv_, m_, f_):
                rej[0] += 1
                return None
            best[0] = f_
        return f_
    return fs


def _optimise_method(m_, f0, crit0, starts, ground, evaluate, lims, st):
    """Local optimisation of one method's critical surface (Slide2 help,
    Optimize Surfaces): from each start surface, then vertex refinement,
    then (walk+bobyqa) BOBYQA.  Returns (F, surface, number of surfaces
    rejected by the scan check); depends only on its arguments, so the
    methods can run in separate processes."""
    from .pathsearch import bobyqa_surface, optimize_surface, refine_bobyqa, refine_surface
    opt = st.local_optimiser
    val, cr = f0, crit0
    # shared by every objective below: the best value accepted so far (the
    # start value passed the scan check when it was found) and the count of
    # surfaces the scan check rejected
    best, rej = [f0], [0]

    def objective(act):
        return _fs_for(ground, evaluate, lims, st, m_, act, rej=rej, best=best)
    # each method draws from its own random stream (3 Dec 2026): with
    # one shared stream a change in one method's optimisation changed
    # the numbers, and so the optimised minimum, of the methods after it
    rng_m = np.random.default_rng([st.seed, NC_OPT_STREAM[m_]])
    for s0 in starts:
        P = s0.points
        act = getattr(s0, "weak_active", None)
        fs = objective(act)
        if opt == "bobyqa":
            seg = float(np.mean(np.hypot(*np.diff(P, axis=0).T)))
            s2, f2, _r = bobyqa_surface(s0, fs, ground, 0.2 * seg, 1e-3, maxfun=st.bobyqa_maxfun)
        else:
            step0 = 0.5 * float(np.max(np.hypot(*np.diff(P, axis=0).T)))
            s2, f2 = optimize_surface(s0, fs, rng_m, step0, ground=ground)
        if f2 is not None and f2 < val:
            val, cr = f2, _as_case(ground, s2, act)
    # vertex refinement of the method's best surface (9 Dec 2026;
    # brink.pathsearch.refine_surface / refine_bobyqa): midpoints
    # inserted and the optimisation continued, up to refine_rounds
    act = getattr(cr, "weak_active", None)
    fs = objective(act)
    if opt == "bobyqa":
        s2, f2 = refine_bobyqa(cr, val, fs, ground, refine=st.refine_rounds, maxfun=st.bobyqa_maxfun)
    else:
        step0 = 0.5 * float(np.max(np.hypot(*np.diff(cr.points, axis=0).T)))
        s2, f2 = refine_surface(cr, val, fs, rng_m, step0, refine=st.refine_rounds, ground=ground)
    if f2 is not None and f2 < val:
        val, cr = f2, _as_case(ground, s2, act)
    if opt == "walk+bobyqa":
        act = getattr(cr, "weak_active", None)
        seg = float(np.mean(np.hypot(*np.diff(cr.points, axis=0).T)))
        s2, f2, _r = bobyqa_surface(cr, objective(act), ground,
                                    0.2 * seg, 1e-3, maxfun=st.bobyqa_maxfun, f0=val)
        if f2 is not None and f2 < val:
            val, cr = f2, _as_case(ground, s2, act)
    return val, cr, rej[0]


def _within_limits(surf, lims) -> bool:
    """The ends of a (clipped) surface within the slope limits."""
    from .gridsearch import within_slope_limits
    P = surf.points
    return within_slope_limits((P[0, 0], P[-1, 0]), lims)
