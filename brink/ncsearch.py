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

from dataclasses import dataclass, field

import numpy as np

#: start surfaces per method for each local optimiser (see the batch's notes
#: of 10 Dec 2026 in verification/run_slim_batch.py)
NC_STARTS = {"walk": 5, "bobyqa": 10, "walk+bobyqa": 5}
#: fixed sub-stream of the surface optimiser per method (independent of which
#: other methods are optimised, and in which order)
NC_OPT_STREAM = {"janbu": 1, "spencer": 2, "gle": 3, "bishop": 4, "fellenius": 5}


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
    for surf, iv, _ in cand:
        v = evaluate(surf, iv, methods=("spencer", "gle")) or {}
        for m_ in ("spencer", "gle", "bishop", "fellenius"):
            f_ = v.get(m_)
            if f_ is not None and np.isfinite(f_) and f_ > 0 and (m_ not in vals or f_ < vals[m_]):
                vals[m_], crit[m_] = f_, surf
    for m_, (sf, f_) in swarm_best.items():
        if m_ not in vals or f_ < vals[m_]:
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
        if st.workers > 1 and len(jobs) > 1:
            # (one BLAS thread per process: brink/__init__.py sets it in the
            # environment, which the processes inherit)
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(max_workers=min(st.workers, len(jobs))) as ex:
                outs = list(ex.map(_optimise_method, *zip(*[
                    (j[0], j[1], j[2], j[3], ground, evaluate, lims, st) for j in jobs])))
        else:
            with _one_blas_thread():
                outs = [_optimise_method(*j, ground, evaluate, lims, st) for j in jobs]
        for (m_, *_), (f_, s_) in zip(jobs, outs):
            vals[m_], crit[m_] = f_, s_
    # every method on every method's critical surface (9 Dec 2026): a method
    # keeps the lowest of them.  The screen and the per-method optimisation
    # could leave a method on a worse surface than another method found
    # (#109: Bishop 3.76 on its own surface, 1.79 on Janbu's optimised one).
    for c in list({id(c): c for c in crit.values()}.values()):
        iv_ = surface_ground_interval(ground, c)
        if iv_ is None:
            continue
        v_ = evaluate(c, iv_) or {}
        for m_ in list(vals):
            f_ = v_.get(m_)
            if f_ is not None and np.isfinite(f_) and f_ > 0 and f_ < vals[m_]:
                vals[m_], crit[m_] = f_, c
    return {"vals": vals, "crit": crit, "surfaces": len(recs), "attempted": tries,
            "mp_surfaces": len(cand), "samples": n_target, "swarm_stats": swarm_stats}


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


def _fs_for(ground, evaluate, lims, st, m_, act=None):
    """The objective of the optimisation: method ``m_``'s factor of safety
    of an admissible surface, None otherwise."""
    from .gridsearch import within_slope_limits
    from .lem import surface_ground_interval
    from .pathsearch import max_concave_angle, total_concave_angle
    cmax, ctot = st.max_concave_angle, st.total_concave_angle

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
        return f_ if f_ is not None and np.isfinite(f_) and f_ > 0 else None
    return fs


def _optimise_method(m_, f0, crit0, starts, ground, evaluate, lims, st):
    """Local optimisation of one method's critical surface (Slide2 help,
    Optimize Surfaces): from each start surface, then vertex refinement,
    then (walk+bobyqa) BOBYQA.  Returns (F, surface); depends only on its
    arguments, so the methods can run in separate processes."""
    from .pathsearch import bobyqa_surface, optimize_surface, refine_bobyqa, refine_surface
    opt = st.local_optimiser
    val, cr = f0, crit0
    # each method draws from its own random stream (3 Dec 2026): with
    # one shared stream a change in one method's optimisation changed
    # the numbers, and so the optimised minimum, of the methods after it
    rng_m = np.random.default_rng([st.seed, NC_OPT_STREAM[m_]])
    for s0 in starts:
        P = s0.points
        act = getattr(s0, "weak_active", None)
        fs = _fs_for(ground, evaluate, lims, st, m_, act)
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
    fs = _fs_for(ground, evaluate, lims, st, m_, act)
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
        s2, f2, _r = bobyqa_surface(cr, _fs_for(ground, evaluate, lims, st, m_, act), ground,
                                    0.2 * seg, 1e-3, maxfun=st.bobyqa_maxfun, f0=val)
        if f2 is not None and f2 < val:
            val, cr = f2, _as_case(ground, s2, act)
    return val, cr


def _within_limits(surf, lims) -> bool:
    """The ends of a (clipped) surface within the slope limits."""
    from .gridsearch import within_slope_limits
    P = surf.points
    return within_slope_limits((P[0, 0], P[-1, 0]), lims)
