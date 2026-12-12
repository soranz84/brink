"""Batch verification of the Slide verification problems from their ``.slim`` models.

For every ``.slim`` file in the user-supplied directory this script:

1. parses the model (vertices, cells, materials, water table, ru, seismic, grid),
2. builds an independent :class:`~brink.geometry.Ground`,
3. evaluates the published critical circle if the model states one, otherwise
   runs the model's own centre grid ($n_x \times n_y$ intervals, ``rinc + 1``
   radii per centre) and keeps the Bishop minimum,
4. evaluates Fellenius, Bishop, Spencer, GLE and Janbu-corrected on that circle,
5. writes ``results/slim/<model>.json``.

Models that use a capability the engine does not implement are *skipped* and
recorded as such -- they are never silently approximated.

Usage
    python verification/run_slim_batch.py [--dir DIR] [--jobs 8] [--limit N]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

# One BLAS thread per process (11 Dec 2026): the parallelism is the worker
# pool.  With OpenBLAS's default (one thread per core in every worker) 8
# workers ran 64+ threads on 8 cores, and BOBYQA's 134x134 matrix inverse took
# 2.6 s instead of ~10 ms: a model took hours.  Must be set before numpy is
# imported; spawned workers import this module again and inherit it.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from brink.slimmodel import UnsupportedModel, cu_profile  # noqa: E402

#: directory of the Rocscience verification models (not distributed with
#: brink): environment variable BRINK_VERIFICATION_MODELS, else the folder
#: "Slope Stability Verification" beside the repository
DEFAULT_DIR = os.environ.get(
    "BRINK_VERIFICATION_MODELS",
    str(Path(__file__).resolve().parents[2] / "Slope Stability Verification"))
OUT = Path(__file__).resolve().parent.parent / "results" / "slim"
#: Spencer/GLE are evaluated on the grid circles whose Bishop F is within this
#: fraction of the Bishop minimum (see the grid-search block in analyse()).
MP_SCREEN = 0.25
#: threads for the Spencer/GLE screen of one model (speed only; results
#: identical).  Environment variable BRINK_MP_THREADS, default 4.
MP_THREADS = int(os.environ.get("BRINK_MP_THREADS", "4"))


# ---------------------------------------------------------------------------
NONCIRC_HINTS = ("noncircular", "noncirc", "blocksearch", "block search",
                  "pathsearch", "path search", "threepoint", "maxcoverage")


def unsupported_reasons(model, fname: str = "") -> list[str]:
    """Features this engine cannot represent, as short machine-readable tags."""
    reasons = []
    # Rapid drawdown (30 Nov 2026; brink/drawdown.py): the Corps 2-stage,
    # Duncan-Wright-Wong and Lowe-Karafiath procedures on circles.  The B-bar
    # method is not implemented (its equation is not in the readable help).
    if any(m.rapid_drawdown for m in model.materials.values()):
        from brink.drawdown import read_drawdown
        dd = read_drawdown(model)
        if dd is None or dd.method not in ("ace", "dww", "lk", "bbar"):
            reasons.append(f"rapid_drawdown_{dd.method if dd else 'unknown'}")
        elif not dd.line:      # (B-bar's complete drawdown without a line: not needed yet)
            reasons.append("rapid_drawdown_without_drawdown_line")
        elif any(m.undrained and m.envelope_type != 0 for m in dd.materials.values()):
            reasons.append("rapid_drawdown_kc_envelope")
        elif model.seismic or model.supports() or model.noncircular_surfaces():
            reasons.append("rapid_drawdown_with_other_features")
    # Water-pressure grids are interpolated since 29 Nov 2026 (brink/
    # poregrid.py: thin plate spline and TIN, as documented); another
    # interpolation method is a reason to skip.
    from brink.slimmodel import GRID_METHODS, _interp_code
    from brink.poregrid import INTERP_CODES
    # "water: groundwater" = pore pressures from Slide's finite-element seepage
    # analysis.  The water line drawn in such a model is not the pore-pressure
    # field, so analysing it with that line is wrong (#038 gave 0.47 against
    # 1.621, #071 1.31 against 1.141, until 27 Nov 2026).  Refused.
    water = ""
    for line in model.raw_sections.get("model description", []):
        if line.strip().startswith("water:"):
            water = line.split(":", 1)[1].strip().lower()
            break
    if water == "groundwater":
        # since 8 Dec 2026 the model's seepage deck is solved by rift
        # (brink.fepore); refused only without rift or without a deck
        try:
            from rift.slide_io import has_deck
            if not has_deck(model.path):
                reasons.append("fe_seepage_no_deck")
        except ImportError:
            reasons.append("fe_seepage_pore_pressure")
    elif water in GRID_METHODS and _interp_code(model) not in INTERP_CODES:
        reasons.append("pore_pressure_grid_interpolation")
    # reinforcement and tension-crack polylines are implemented; they are no
    # longer grounds for skipping.
    low = fname.lower()
    polylines = model.noncircular_surfaces()
    has_grid = bool(model.grids) or bool(model.specified_circles) or bool(polylines)
    # A non-circular model whose search is the block or path search is run
    # (implemented 29 Nov 2026).  Until 8 Dec 2026 this file-name rule fired
    # first and skipped 12 such files (#014, #016, #017, #039, #043, ...).
    # Slide's non-circular Auto Refine is undocumented: refused, by name.
    kind = noncircular_search_kind(model)
    # OPEN (9 Dec 2026): a model with surface type non-circular Auto Refine
    # that also keeps a grid (#107 Cohesion and Mesh, #108 Mesh) is run here
    # with the circular grid search.  The manual's published values for #107
    # Mesh (1.378) and #108 Mesh (1.835) match that circular search (1.3717,
    # 1.8338), but the owner's solve of #108 Mesh in Slide 9.019 searched
    # non-circular surfaces and gave Bishop 1.52193.  Which mechanism the
    # manual tabulates is asked in the Rocscience questions; until answered
    # these results stand as circular-search results (stated in the report).
    if not has_grid and kind not in ("block", "path"):
        if kind == "autorefine":
            reasons.append("noncircular_autorefine")
        elif any(h in low for h in NONCIRC_HINTS):
            reasons.append("noncircular_search")
    # A reinforced wall (nailed / tieback / geotextile face) with no circular
    # search defined in the model is analysed by Slide on a *planar wedge*: the
    # published factor of safety belongs to that mechanism, so a circular search
    # cannot reproduce it and is not attempted.
    # A reinforced wall with no circular search defined is analysed on a swept
    # planar mechanism (verification/wedge.py), so it is no longer skipped.
    # Strength model of every material that is actually used by a cell.
    # Slide type codes: 0 Mohr-Coulomb; 1 undrained (ctype 0 constant c; ctype
    # 1/2 c varying with depth below the layer top / a datum at rate dc,
    # implemented since 27 Nov 2026, see slimmodel.cu_profile); 3 infinite strength
    # (slip-surface exclusion, handled); others (11 power curve, 13 discrete
    # function ...) are envelopes this engine lacks.  Until 27 Nov 2026 these
    # were read as constant c (or c = phi = 0) without a warning.
    used = {c[1] for c in model.cells}
    for name, m in model.materials.items():
        if name not in used:
            continue
        t = str(m.raw.get("type", "0"))
        if t == "1":
            try:
                cu_profile(model, name)
            except UnsupportedModel:
                reasons.append("undrained_strength_profile")
        elif t == "11" and float(m.raw.get("wav", 0.0) or 0.0) == 0.0:
            pass        # power curve: implemented since 29 Nov 2026
        elif t == "15":
            # Anisotropic Linear: implemented since 9 Dec 2026
            # (geometry.aniso_linear, slimmodel.aniso_linear_params)
            try:
                from brink.slimmodel import aniso_linear_params
                aniso_linear_params(model, m)
            except UnsupportedModel:
                reasons.append("anisotropic_linear_input")
        elif t not in ("0", "1", "3"):
            reasons.append("non_mohr_coulomb_strength")
    # ``STYPE`` (General, Sand, Silt, Clay ...) is the soil type of Slide's
    # "Simple" hydraulic function, a groundwater property, not a strength
    # envelope.  Until 8 Dec 2026 a non-General value was refused as a
    # non-Mohr-Coulomb strength (#102_2, #102_3: Silt); it now only matters
    # for the seepage solution (brink.fepore warns about the Simple function).
    # Weak layers (9 Dec 2026; brink.weaklayer) with the block and path
    # searches.  Refused: circular surfaces (clipping a circle is not
    # implemented), other non-circular searches, and an unknown handling code.
    if [l for l in model.raw_sections.get("weak layers", []) if l.strip()]:
        if noncircular_search_kind(model) not in ("block", "path"):
            reasons.append("weak_layers_without_block_or_path_search")
        if weak_layer_handling(model) not in ("snap", "automatic"):
            reasons.append("weak_layer_handling")
    # An Anisotropic Surface used by a material other than Anisotropic Linear
    # (e.g. Generalized Anisotropic) is still refused (9 Dec 2026).
    if [l for l in model.raw_sections.get("anisotropic surfaces", []) if l.strip()]:
        if any(str(m.raw.get("type", "0")) != "15" and str(m.raw.get("aniso_surface", "-1")).strip()
               not in ("-1", "") for n_, m in model.materials.items() if n_ in used):
            reasons.append("anisotropic_strength")
    # Pile failure modes: ``pile_failure`` 0 = shear, 1 = Ito & Matsui (#106,
    # Cai & Ugai 2000), 2 = EFW, all implemented since 9 Dec 2026 (refused
    # 8 Dec as pile_lateral_pressure).  Other codes, or an unread force
    # location, are still refused.
    try:
        piles = [s for s in model.supports() if s.kind == "pile"]
    except Exception:  # noqa: BLE001
        piles = []
    if any(s.pile_mode not in ("shear", "ito_matsui", "efw")
           or s.force_location not in ("intersection", "centroid") for s in piles):
        reasons.append("pile_lateral_pressure")
    return list(dict.fromkeys(reasons))


#: Use brink.autorefine for models Slide searched with Auto Refine.
#: OFF (28 Nov 2026): on the 31 simple auto-refine models with a published
#: Bishop value, the implementation of the documented algorithm meets the
#: acceptance rule on 6, the synthesised grid on 15
#: (verification/check_autorefine.py); Slide's own Auto Refine reaches lower
#: circles than ours (#074: +12 % vs grid +0.1 %).  Not used until the
#: difference is understood.
USE_AUTO_REFINE = True
#: Slope Search (circularsearch: 1) from the documented description
#: (brink/slopesearch.py, 1 Dec 2026); False = synthesised grid as before
#: Auto Refine with two sets of Slope Limits (1 Dec 2026, user decision):
#: observed rule, see brink.autorefine._auto_refine_sets
#: Automatic axis for Bishop/Ordinary on non-circular surfaces without a
#: model axis (1 Dec 2026, user decision): OBSERVED rule, see auto_axis
USE_AUTO_AXIS = True
USE_AUTO_REFINE_TWO_SETS = True
USE_SLOPE_SEARCH = True
#: Invalid-surface checks documented in the Slide2 help ("Summary of Error
#: Codes", read 3 Dec 2026), applied to each sliding mass before any method
#: is solved (3 Dec 2026):
#:   -106  average slice width < 0.0001 x maximum horizontal extent of the
#:         soil region ("a slip surface only intersects a very small portion
#:         of the slope, or ... a nearly vertical slip surface");
#:   -108  |total driving moment (circles) or driving force (non-circular)|
#:         < 0.1, in model units ("to stop extremely high safety factors
#:         from tiny driving forces").
#: On Slide's solved #072 case 1(b): all 9 of Slide's -106 circles fall
#: below the width limit and none of 3388 accepted ones; 40 of its 42 -108
#: circles have |M| < 0.1 (our engine returned F up to 1e16 on them); the
#: other two (|M| = 70 and 4547 lb-ft, our F 31564 and 2178) are not
#: explained.  Negative driving (Slide -107) was already refused by the
#: solvers (no_driving_mass).
SLIDE_INVALID_CHECKS = True
DRIVING_MIN = 0.1
SLICE_WIDTH_MIN_FRAC = 1e-4


def slope_limits(model) -> list[tuple[float, float]] | None:
    """Slope Limits of the model as (x, y) points: two (one set) or four (two
    sets, separate ranges for the two ends of a slip surface)."""
    import re as _re
    for line in model.raw_sections.get("slope limits", []):
        pts = _re.findall(r"x\d:\s*([-\d.eE+]+)\s+y\d:\s*([-\d.eE+]+)", line)
        if pts:
            return [(float(a), float(b)) for a, b in pts]
    return None


def _doc_key(model, key: str) -> str | None:
    for lines in model.raw_sections.values():
        for line in lines:
            st = line.strip()
            if st.startswith(key + ":"):
                return st.split(":", 1)[1].strip()
    return None


def noncircular_search_kind(model) -> str | None:
    """Non-circular search method of a non-circular model (file key
    ``search``: 0 block, 1 path, 5 auto refine, 6 particle swarm; consistent
    with the manual for #7, #9 (block), #18, #19, #41, #46, #63 (path) and
    #104, #105 (particle swarm, the only files with code 6))."""
    if surface_mode(model) != 1:
        return None
    return {"0": "block", "1": "path", "5": "autorefine", "6": "pso"}.get(_doc_key(model, "search"))


def surface_mode(model) -> int | None:
    """Slide's surface type of the model: 0 circular, 1 non-circular (file
    key ``mode``); None if absent."""
    for lines in model.raw_sections.values():
        for line in lines:
            st = line.strip()
            if st.startswith("mode:"):
                try:
                    return int(float(st.split(":", 1)[1]))
                except ValueError:
                    return None
    return None


def min_surface_depth(model) -> float | None:
    """Minimum Depth slip-surface filter (Slide2 help, Surface Options: "the
    MAXIMUM slice height for a slip surface must be GREATER than the Minimum
    Depth value", slice height measured vertically from the slip surface to
    the ground surface; otherwise the surface is not analysed).  Stored as
    ``depth:`` in the section of the active search (#037 grid 2, #046-stage2
    path 5, #058 grid 25, #073 auto refine 20; the manual names it for #37
    and #46).  None when absent or not positive."""
    if surface_mode(model) == 1:
        sec = {"block": "block search", "path": "path search",
               "autorefine": "autoslope search"}.get(noncircular_search_kind(model))
    else:
        sec = {0: "grid search", 2: "maxcoverage search"}.get(model.circular_search())
    for line in model.raw_sections.get(sec, []) if sec else []:
        st = line.strip()
        if st.startswith("depth:"):
            try:
                v = float(st.split(":", 1)[1])
            except ValueError:
                return None
            return v if v > 0 else None
    return None


def max_slice_height(ground, circle, sl) -> float:
    """Largest vertical height between the slip surface and the ground
    surface over the slices, taken at the slice midpoints and at the slice
    sides.  (Reading of the help's "maximum slice height": on Slide's solved
    #073 the sides-and-midpoints maximum separates the 121 circles Slide
    analysed in its first Auto Refine iteration (all > 20.009) from the
    shallower ones it did not; midpoints alone put one analysed circle at
    19.64.)"""
    xe = np.concatenate([sl.x_mid - 0.5 * sl.b, [sl.x_mid[-1] + 0.5 * sl.b[-1]]])
    he = np.asarray(ground.y_top(xe)) - np.asarray(circle.y_lower(xe))
    return float(max(np.max(sl.y_top - sl.y_base), np.max(he)))


#: vertex-doubling rounds after the optimisation of a non-circular search
#: (brink.pathsearch.refine_surface; 0 = off, the behaviour until 9 Dec 2026)
REFINE_ROUNDS = 3

#: local optimiser of a non-circular search's critical surfaces: "walk"
#: (Monte-Carlo random walk, brink.pathsearch.optimize_surface; until 10 Dec
#: 2026) or "bobyqa" (brink.bobyqa via pathsearch.bobyqa_surface; the
#: Slide2 help names BOBYQA for its Surface Altering optimisation)
LOCAL_OPTIMISER = "walk+bobyqa"
#: Optimize Surfaces "Total Concave Angle" (use_total_concave_angle /
#: total_concave_angle).  The help does not define it; brink's reading (sum of
#: the concave angles over all vertices, question 29) is a guess and made
#: #087-2 Bishop worse (-0.4% -> +2.8%), so it is read and recorded but NOT
#: applied until Rocscience confirms the definition (owner's decision,
#: 12 Dec 2026).  The documented Maximum Concave Angle stays applied.
APPLY_TOTAL_CONCAVE_ANGLE = False
#: start surfaces per method for the local optimiser.  "bobyqa" alone from
#: 10 starts was tried on #105 on 10 Dec 2026 and gave higher minima than the
#: walk (UMO Bishop 0.9923 against 0.9864): from the swarm's 8-vertex
#: surfaces BOBYQA settles in the nearest local minimum, the walk's large
#: random steps reach lower ones.  "walk+bobyqa": the walk and its vertex
#: refinement as before, then BOBYQA from the method's final surface.
NC_STARTS = {"walk": 5, "bobyqa": 10, "walk+bobyqa": 5}
#: evaluation limit of one BOBYQA run
BOBYQA_MAXFUN = 3000

#: methods that drive a particle swarm of their own (brink.pso; Janbu's swarm
#: always runs and supplies the screened surfaces).  Tried on #105 on 10 Dec
#: 2026 with ("janbu", "bishop", "spencer", "gle"): 3x the time, Bishop
#: 0.9864 -> 0.9829, GLE 1.0401 -> 1.0324, Spencer 1.0976 -> 1.1084
#: (published 0.976, 1.015, 1.084): no consistent gain, so off
SWARM_METHODS = ("janbu",)

#: seed of the non-circular searches (reproducible; not Slide's sequence)
NC_SEED = 20261129
#: fixed sub-stream of the surface optimiser per method (independent of which
#: other methods are optimised, and in which order)
NC_OPT_STREAM = {"janbu": 1, "spencer": 2, "gle": 3, "bishop": 4, "fellenius": 5}


def _noncircular_search(out, model, ground, evaluate, t0, bspec, generate,
                        n_target=None, search_name="block", swarm=False):
    """Run a non-circular search: generate surfaces, Janbu on each, Spencer and
    GLE on those within MP_SCREEN of the Janbu minimum; each method keeps its
    own minimum (as the grid search does).  ``swarm``: the surfaces are the
    personal bests of a particle swarm driven by Janbu simplified
    (brink.pso, 10 Dec 2026) instead of ``generate``."""
    from brink.lem import surface_ground_interval
    from brink.weaklayer import cases as weak_cases
    rng = np.random.default_rng(NC_SEED)
    lims = limit_ranges(model)
    n_target = n_target or bspec.samples
    handling = weak_layer_handling(model)
    recs = []
    tries = 0
    n_ok = 0            # trial surfaces with at least one valid case
    swarm_stats = None
    swarm_best = {}
    if swarm:
        from brink.pso import pso_search

        def fs_of(m_):
            def fs(sf):
                iv_ = surface_ground_interval(ground, sf)
                if iv_ is None:
                    return None
                return (evaluate(sf, iv_, methods=(m_,)) or {}).get(m_)
            return fs
        found, swarm_stats = pso_search(fs_of("janbu"), ground, bspec, lims, rng)
        # a swarm of its own for each further method (SWARM_METHODS): each
        # method keeps its own minimum, and on #105 the Janbu-driven swarm
        # left Bishop and Spencer about 1% above surfaces that exist
        for m_ in SWARM_METHODS:
            if m_ == "janbu":
                continue
            f_m, _ = pso_search(fs_of(m_), ground, bspec, lims,
                                np.random.default_rng([NC_SEED, NC_OPT_STREAM[m_], 7]))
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
        surf0 = generate(ground, bspec, lims, rng)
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
        out.update(status="no_valid_surface", reasons=[f"{search_name}_search_no_valid_surface"])
        return out
    best = {"janbu": min(recs, key=lambda r: r[2]["janbu"])}
    jmin = best["janbu"][2]["janbu"]
    vals = {"janbu": jmin}
    crit = {"janbu": best["janbu"][0]}
    cand = [r for r in recs if r[2]["janbu"] <= jmin * (1.0 + MP_SCREEN)]
    for surf, iv, _ in cand:
        v = evaluate(surf, iv, methods=("spencer", "gle")) or {}
        for m_ in ("spencer", "gle", "bishop", "fellenius"):
            f_ = v.get(m_)
            if f_ is not None and np.isfinite(f_) and f_ > 0 and (m_ not in vals or f_ < vals[m_]):
                vals[m_], crit[m_] = f_, surf
    for m_, (sf, f_) in swarm_best.items():
        if m_ not in vals or f_ < vals[m_]:
            vals[m_], crit[m_] = f_, sf
    # Monte-Carlo optimisation of each method's critical surface (Slide2 help,
    # Optimize Surfaces) when the model's search asks for it
    cmax = ctot = ctot_read = None
    if getattr(bspec, "optimize", False):
        from brink.pathsearch import (bobyqa_surface, max_concave_angle, optimize_concave_limit,
                                           optimize_total_concave_limit, total_concave_angle,
                                           optimize_surface, refine_bobyqa, refine_surface)
        # Use checks / Maximum Concave Angle (Slide2 help, Optimize Surfaces;
        # since 2 Dec 2026: before, the optimiser made surfaces concave by up
        # to 69 deg in #087-2..#094-2, where the search is Convex Surfaces Only)
        cmax = optimize_concave_limit(model, bool(getattr(bspec, "convex", False)))
        # Total Concave Angle (10 Dec 2026; read as the sum, question 29):
        # recorded always, applied only with APPLY_TOTAL_CONCAVE_ANGLE
        ctot_read = optimize_total_concave_limit(model, bool(getattr(bspec, "convex", False)))
        ctot = ctot_read if APPLY_TOTAL_CONCAVE_ANGLE else None

        def as_case(sf, act):
            # an optimised surface keeps the on/off states of its case and is
            # clipped by its active layers again (help, Weak Layer: optimisation
            # "while maintaining constant the states of the weak layers")
            if act is None or not getattr(ground, "weak_layers", None):
                return sf
            from brink.weaklayer import clip
            from brink.geometry import PolylineSurface
            Q = clip(sf.points, ground, list(act))
            if Q is None:
                return None
            s_ = PolylineSurface(Q)
            s_.weak_active = act
            return s_

        def fs_for(m_, act=None):
            def fs(sf):
                sf = as_case(sf, act)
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
                from brink.gridsearch import within_slope_limits
                if lims and not within_slope_limits((P[0, 0], P[-1, 0]), lims):
                    return None
                iv_ = surface_ground_interval(ground, sf)
                if iv_ is None:
                    return None
                v_ = evaluate(sf, iv_, methods=(m_,)) or {}
                f_ = v_.get(m_)
                return f_ if f_ is not None and np.isfinite(f_) and f_ > 0 else None
            return fs
        # start from the best few surfaces of each method (Janbu ranking for
        # Spencer/GLE among the screened ones), ends sliding along the ground
        n_starts = NC_STARTS[LOCAL_OPTIMISER]
        ranked = sorted(recs, key=lambda r: r[2]["janbu"])[:n_starts]
        for m_ in list(crit):
            # each method draws from its own random stream (3 Dec 2026): with
            # one shared stream a change in one method's optimisation changed
            # the numbers, and so the optimised minimum, of the methods after it
            rng_m = np.random.default_rng([NC_SEED, NC_OPT_STREAM[m_]])
            starts = [crit[m_]] + [r[0] for r in ranked if r[0] is not crit[m_]][:n_starts - 1]
            for st in starts:
                P = st.points
                act = getattr(st, "weak_active", None)
                if LOCAL_OPTIMISER == "bobyqa":
                    seg = float(np.mean(np.hypot(*np.diff(P, axis=0).T)))
                    s2, f2, _r = bobyqa_surface(st, fs_for(m_, act), ground, 0.2 * seg, 1e-3,
                                                maxfun=BOBYQA_MAXFUN)
                else:
                    step0 = 0.5 * float(np.max(np.hypot(*np.diff(P, axis=0).T)))
                    s2, f2 = optimize_surface(st, fs_for(m_, act), rng_m, step0, ground=ground)
                if f2 is not None and f2 < vals[m_]:
                    vals[m_], crit[m_] = f2, as_case(s2, act)
            # vertex refinement of the method's best surface (9 Dec 2026;
            # brink.pathsearch.refine_surface / refine_bobyqa): midpoints
            # inserted and the optimisation continued, up to 3 rounds
            c_ = crit[m_]
            act = getattr(c_, "weak_active", None)
            if LOCAL_OPTIMISER == "bobyqa":
                s2, f2 = refine_bobyqa(c_, vals[m_], fs_for(m_, act), ground, refine=REFINE_ROUNDS,
                                       maxfun=BOBYQA_MAXFUN)
            else:
                step0 = 0.5 * float(np.max(np.hypot(*np.diff(c_.points, axis=0).T)))
                s2, f2 = refine_surface(c_, vals[m_], fs_for(m_, act), rng_m, step0,
                                        refine=REFINE_ROUNDS, ground=ground)
            if f2 is not None and f2 < vals[m_]:
                vals[m_], crit[m_] = f2, as_case(s2, act)
            if LOCAL_OPTIMISER == "walk+bobyqa":
                c_ = crit[m_]
                act = getattr(c_, "weak_active", None)
                seg = float(np.mean(np.hypot(*np.diff(c_.points, axis=0).T)))
                s2, f2, _r = bobyqa_surface(c_, fs_for(m_, act), ground, 0.2 * seg, 1e-3,
                                            maxfun=BOBYQA_MAXFUN, f0=vals[m_])
                if f2 is not None and f2 < vals[m_]:
                    vals[m_], crit[m_] = f2, as_case(s2, act)
    # every method on every method's critical surface (9 Dec 2026): a method
    # keeps the lowest of them.  Slide evaluates all methods on every
    # surface; here the screen and the per-method optimisation could leave a
    # method on a worse surface than another method found (#109: Bishop
    # 3.76 on its own surface, 1.79 on Janbu's optimised one).
    for c in list({id(c): c for c in crit.values()}.values()):
        iv_ = surface_ground_interval(ground, c)
        if iv_ is None:
            continue
        v_ = evaluate(c, iv_) or {}
        for m_ in list(vals):
            f_ = v_.get(m_)
            if f_ is not None and np.isfinite(f_) and f_ > 0 and f_ < vals[m_]:
                vals[m_], crit[m_] = f_, c
    lead = crit.get("spencer", crit["janbu"])
    out.update(
        status="ok", search=search_name,
        best={"surface": lead.points.tolist(), "values": dict(vals),
              "critical_by_method": {m_: {"surface": c.points.tolist(), "F": vals[m_],
                                          **({"weak_layers_on": list(c.weak_active)}
                                             if getattr(c, "weak_active", None) is not None else {})}
                                     for m_, c in crit.items()}},
        **({"weak_layers": {"n": len(ground.weak_layers), "handling": handling}}
           if getattr(ground, "weak_layers", None) else {}),
        grid={"search": search_name, "surfaces": len(recs), "attempted": tries,
              "mp_screen": MP_SCREEN, "mp_surfaces": len(cand),
              "samples": n_target, "optimize_in_model": bspec.optimize,
              "convex_only": bool(getattr(bspec, "convex", False)),
              "optimize_max_concave_deg": cmax,
              "optimize_total_concave_deg": ctot_read if getattr(bspec, "optimize", False) else None,
              "optimize_total_concave_applied": (ctot is not None) if getattr(bspec, "optimize", False) else None,
              "vertex_refine_rounds": REFINE_ROUNDS if getattr(bspec, "optimize", False) else 0,
              **({"local_optimiser": LOCAL_OPTIMISER, "local_starts": NC_STARTS[LOCAL_OPTIMISER],
                  **({"bobyqa_maxfun": BOBYQA_MAXFUN, "bobyqa_rhobeg": "0.2 x mean segment",
                      "bobyqa_rhoend": 1e-3} if "bobyqa" in LOCAL_OPTIMISER else {})}
                 if getattr(bspec, "optimize", False) else {}),
              **({"swarm": {"particles": bspec.n_particles, "vertices": bspec.n_vertices,
                            "max_iterations": bspec.max_iter, "initial": bspec.n_init,
                            "unimodal": bspec.unimodal, "iterations": swarm_stats["iterations"],
                            "evaluations": swarm_stats["evaluations"],
                            "best_after_swarm": swarm_stats["best_history"][-1]}}
                 if swarm_stats else {})})
    out["seconds"] = time.time() - t0
    return out


def weak_layer_handling(model) -> str:
    """Slide's Weak Layer Handling (``weak_layer_handling``): 0 = Always snap
    to highest layer, 1 = Automatic case generation (assumed from the help's
    default and the newer files; brink.weaklayer)."""
    v = _doc_key(model, "weak_layer_handling")
    return {"0": "snap", "1": "automatic", None: "snap"}.get(v, f"code {v}")


def _within_limits(surf, lims) -> bool:
    """The ends of a (clipped) surface within the slope limits."""
    from brink.gridsearch import within_slope_limits
    P = surf.points
    return within_slope_limits((P[0, 0], P[-1, 0]), lims)


def limit_ranges(model) -> tuple:
    """Slope limits as x-ranges for :class:`brink.gridsearch.GridSpec`:
    ``((xa, xb),)`` for one set, ``((x1, x2), (x3, x4))`` for two, ``()``
    when the model has none."""
    pts = slope_limits(model)
    if not pts:
        return ()
    if len(pts) == 2:
        return (tuple(sorted((pts[0][0], pts[1][0]))),)
    if len(pts) == 4:
        return (tuple(sorted((pts[0][0], pts[1][0]))),
                tuple(sorted((pts[2][0], pts[3][0]))))
    raise ValueError(f"slope limits with {len(pts)} points")


def auto_axis(ground, surf):
    """Moment axis of a non-circular surface when the model defines none:
    on the perpendicular bisector of the line joining the surface's two ends
    on the ground, above it, at a distance equal to that line's length.
    OBSERVED, not documented (the help only says Slide2 computes an axis for
    each surface): Slide's solved #025, #026, #040, #043 and #050 all follow
    it to 1e-8; with it, Bishop on #040 is 1.02416 as in Slide (1 Dec 2026,
    adopted by the project owner; support question 23).  Returns
    (x, y, chord length) or None."""
    from brink.lem import surface_ground_interval
    iv = surface_ground_interval(ground, surf)
    if iv is None:
        return None
    xa, xb = iv
    A = np.array([xa, float(surf.y_lower(np.array([xa]))[0])])
    B = np.array([xb, float(surf.y_lower(np.array([xb]))[0])])
    t = B - A
    L = float(np.hypot(*t))
    if L <= 1e-9:
        return None
    n = np.array([-t[1], t[0]]) / L
    if n[1] < 0.0:
        n = -n
    c = 0.5 * (A + B) + L * n
    return float(c[0]), float(c[1]), L


def auto_refine_params(model) -> dict:
    """Auto Refine parameters of the CIRCULAR search: section ``maxcoverage
    search`` of the model file (shown by a solved model whose circular Auto
    Refine was set to 4/2/3, 30 Nov 2026); ``autoslope search`` holds the
    non-circular Auto Refine's.  (Until then the latter was read; every
    verification model has the defaults 10/10/10/50 in both.)  The help's
    defaults where a key is absent."""
    import re as _re
    txt = " ".join(model.raw_sections.get("maxcoverage search", []))
    def g(key, default):
        m = _re.search(key + r":\s*([-\d.eE+]+)", txt)
        return float(m.group(1)) if m else default
    return {"divisions": int(g("divisionsalong", 10)),
            "circles_per_division": int(g("circlesperdiv", 10)),
            "iterations": int(g("iterations", 10)),
            "percent_kept": g("percentkept", 50.0)}


def _auto_refine_analysis(out, model, ground, lims, evaluate, ALL, t0):
    """Auto Refine search (brink/autorefine.py), as Slide's solved models
    show it (30 Nov 2026; adopted by the project owner): ONE refinement,
    ranked by Bishop (the first method of Slide's list), every method
    evaluated on the circles it generates and reporting its own minimum over
    them.  Bishop, Fellenius, Janbu (and force methods) on every circle;
    Spencer/GLE on the circles within MP_SCREEN of the Bishop minimum, as in
    the grid search.  (Until 30 Nov 2026: one refinement per method, ranked
    by the average; not adopted.)"""
    from brink import Circle
    from brink.autorefine import AutoRefineSpec, auto_refine
    p = auto_refine_params(model)
    sets = ((lims[0], lims[1]), (lims[2], lims[3])) if len(lims) == 4 else None
    spec = AutoRefineSpec(lims[0][0], lims[1][0], **p, sets=sets)
    cheap = tuple(m_ for m_ in ALL if m_ not in ("spencer", "gle"))
    r = auto_refine(ground, spec, "bishop", lambda c: evaluate(c, None, methods=cheap))
    recs = [x for x in r.records if x.values]
    critical = {}
    for m_ in cheap:
        ok = [(x.circle, x.values.get(m_)) for x in recs
              if x.values.get(m_) is not None and np.isfinite(x.values[m_]) and x.values[m_] > 0]
        if ok:
            critical[m_] = min(ok, key=lambda t_: t_[1])
    n_mp = 0
    if "bishop" in critical:
        f_cut = critical["bishop"][1] * (1.0 + MP_SCREEN)
        for x in recs:
            fb_ = x.values.get("bishop")
            if fb_ is None or not np.isfinite(fb_) or not 0 < fb_ <= f_cut:
                continue
            n_mp += 1
            v_ = evaluate(x.circle, None, methods=("spencer", "gle")) or {}
            for m_ in ("spencer", "gle"):
                f_ = v_.get(m_)
                if f_ is not None and np.isfinite(f_) and f_ > 0 and                         (m_ not in critical or f_ < critical[m_][1]):
                    critical[m_] = (x.circle, f_)
    info = {"method": ("auto refine, two sets of slope limits (OBSERVED rule from Slide's "
                       "#087-1, not documented)" if sets else
                       "auto refine (Slide2 help; ranking and angles from Slide's output)"), **p,
            "slope_limits": [list(l) for l in lims], "circles": len(r.records),
            "circles_valid": len(recs), "mp_screen": MP_SCREEN, "mp_circles": n_mp}
    if "bishop" not in critical:
        out.update(status="no_valid_surface", autorefine=info)
        out["seconds"] = time.time() - t0
        return out
    cb, fb = critical["bishop"]
    vals_bishop_circle = evaluate(cb)
    vals = dict(vals_bishop_circle or {})
    vals["status"] = dict((vals_bishop_circle or {}).get("status", {}))
    crit_out = {}
    for m_, (c, f_) in critical.items():
        v_ = evaluate(c, None, methods=ALL)
        if v_ is None or v_.get(m_) is None:
            continue
        vals[m_] = v_[m_]
        vals["status"][m_] = v_["status"].get(m_, "converged")
        crit_out[m_] = {"center": [c.xc, c.yc], "radius": c.R, "F": v_[m_]}
    for m_ in ALL:
        if m_ not in crit_out:
            vals[m_] = None
    admissible = vals.get("bishop") is not None and np.isfinite(vals["bishop"])         and vals["bishop"] > 0
    out.update(status="ok" if admissible else "no_valid_surface", autorefine=info,
               best={"center": [cb.xc, cb.yc], "radius": cb.R, "bishop_search": fb,
                     "values": vals, "critical_by_method": crit_out,
                     "values_on_bishop_circle": vals_bishop_circle})
    out["seconds"] = time.time() - t0
    return out


def synth_grid(model, ground) -> dict | None:
    """Centre box for models that use Slide's adaptive ("auto refine") search.

    Those models carry no explicit grid, so one is synthesised from the slope
    limits: centres over the middle 60 % of the limit span in x, and from the
    crest up to 1.2 slope heights above it in y, on a 20 x 20 interval grid with
    the model's own radius increment.  This is *not* Slide's algorithm (which is
    proprietary); it is documented so the comparison can be read correctly.
    """
    # All limit points (one or two sets).  Until 29 Nov 2026 only the first
    # two were read, so with two sets the box covered the first range only.
    pts = slope_limits(model)
    if not pts:
        return None
    xs = [p[0] for p in pts]
    xa, xb = min(xs), max(xs)
    span = xb - xa
    ys = ground.surface[:, 1]
    H = float(ys.max() - ys.min())
    return {
        "x1": xa + 0.20 * span, "x2": xa + 0.80 * span,
        "y1": float(ys.max()) + 0.10 * H, "y2": float(ys.max()) + 1.30 * H,
        "nx": 20, "ny": 20, "synthesised": True,
    }


#: substitute grid: maximum number of box moves (29 Nov 2026, approved by the
#: project owner after #085, whose minimum lay on the edge of the first box)
MAX_EDGE_MOVES = 6


def _edge_direction(center, spec, tol: float = 1e-9) -> tuple[int, int]:
    """(-1/0/+1, -1/0/+1): the box edge(s) on which ``center`` lies."""
    x, y = center
    sx = -1 if abs(x - spec.x0) <= tol else (1 if abs(x - spec.x1) <= tol else 0)
    sy = -1 if abs(y - spec.y0) <= tol else (1 if abs(y - spec.y1) <= tol else 0)
    return sx, sy


def search_with_edge_moves(ground, spec, methods, evaluator):
    """Grid search on the substitute grid, moving the box while the Bishop
    minimum lies on its edge.

    Usual grid-search practice: a minimum on the boundary of the centre grid
    is not bracketed, so the grid is moved and the search repeated.  The box
    keeps its size and spacing and moves by half its span toward each edge
    the minimum touches (x and y independently).  It stops when the minimum is
    inside the box, when a move does not lower the minimum, or after
    ``MAX_EDGE_MOVES`` moves (recorded as ``bracketed: False``).  Records of
    all boxes are kept, so each method's minimum is over every circle
    evaluated.  This is the project's own rule, not Slide's auto refine.
    """
    from dataclasses import replace
    from brink import grid_search
    from brink.gridsearch import GridSearchResult
    merged = GridSearchResult(spec)
    boxes = []
    cur = spec
    prev_f = np.inf
    bracketed = False
    for k in range(MAX_EDGE_MOVES + 1):
        r = grid_search(ground, cur, methods=methods, evaluator=evaluator)
        merged.records.extend(r.records)
        merged.n_attempted += r.n_attempted
        merged.n_valid += r.n_valid
        merged.n_slivers += r.n_slivers
        merged.n_outside_limits += r.n_outside_limits
        merged.elapsed_s += r.elapsed_s
        b = r.best("bishop")
        f_k = b[1] if b is not None else np.inf
        boxes.append({"box": [cur.x0, cur.y0, cur.x1, cur.y1],
                      "bishop_min": None if not np.isfinite(f_k) else f_k})
        if b is None or f_k >= prev_f:
            bracketed = b is not None   # the moved box brackets the earlier minimum
            break
        prev_f = f_k
        sx, sy = _edge_direction(b[0].center, cur)
        if (sx, sy) == (0, 0):
            bracketed = True
            break
        hx, hy = 0.5 * (cur.x1 - cur.x0), 0.5 * (cur.y1 - cur.y0)
        cur = replace(cur, x0=cur.x0 + sx * hx, x1=cur.x1 + sx * hx,
                      y0=cur.y0 + sy * hy, y1=cur.y1 + sy * hy)
    return merged, {"boxes": boxes, "bracketed": bracketed}


def analyse(path: str, quick_slices: int | None = None) -> dict:
    from brink import Circle, GridSpec, grid_search
    from brink.geometry import (circle_ground_interval, circle_ground_runs,
                                     split_at_touch_points)
    from brink.lem import (bishop_solve, build_slices, fellenius_solve,
                                janbu_corrected_solve, janbu_simplified_solve,
                                morgenstern_price_solve)
    from brink.slim import read_slim
    from brink.slimmodel import UnsupportedModel, build_ground

    t0 = time.time()
    out: dict = {"file": os.path.basename(path), "status": None}
    try:
        model = read_slim(path)
    except OSError as exc:
        # the file could not be read (e.g. network drive gone): not a result
        out.update(status="read_error", error=f"{type(exc).__name__}: {exc}")
        return out
    except Exception as exc:  # noqa: BLE001
        out.update(status="parse_failure", error=f"{type(exc).__name__}: {exc}")
        return out

    out.update(
        name=model.name, units=model.units, direction=model.direction,
        slices=model.slices, rinc=model.rinc, seismic=model.seismic,
        n_materials=len({c[1] for c in model.cells}),
        n_cells=len(model.cells),
    )

    reasons = unsupported_reasons(model, os.path.basename(path))
    if reasons:
        out.update(status="skipped", reasons=reasons)
        return out

    from brink.drawdown import read_drawdown
    dd_spec = read_drawdown(model)
    try:
        ground = build_ground(model, allow_drawdown=dd_spec is not None)
        # rapid drawdown: the same model with the drawdown line as its water
        # table gives the after-drawdown pore pressures and ponded water
        ground_after = None if dd_spec is None else build_ground(
            dataclasses.replace(model, water_table=dd_spec.line), allow_drawdown=True)
        if ground_after is not None:
            # unit weights: the model's Water Table, i.e. the initial level
            # (Slide2 help, Unit Weight; Slide's #099_2 slice weights agree)
            ground_after.weight_table = ground.weight_table
    except UnsupportedModel as exc:
        out.update(status="skipped", reasons=[f"model_build: {exc}"])
        return out
    # pore pressures from rift's seepage solution (brink.fepore): record how
    # they were obtained, and whether they can stand for Slide's
    if getattr(ground.pore_grid, "info", None) is not None:
        out["seepage"] = dict(ground.pore_grid.info)

    # Water above the ground surface (reservoir / ponding): its pressure on the
    # ground is applied per slice by lem.ponded_loads (since 27 Nov 2026; before
    # that such models were refused, and before that analysed without the load,
    # which biased #029, #042, #072, #076, #077 ... low).  The length is
    # recorded so each report states that the model has ponded water.
    from brink.geometry import ponded_length
    out["ponded_length"] = round(float(ponded_length(ground)), 3)

    out["direction_source"] = getattr(ground, "direction_source", "geometry")
    # The model's own number of slices, as Slide uses it (30 Nov 2026, with
    # Slide's slicing; until then at least 25 were used, which differed from
    # Slide on the 16 models with fewer, e.g. #096: 12)
    n_slices = quick_slices or max(int(model.slices), 1)

    from brink.lem import (crack_loads, in_crack_zone, ponded_loads,
                                surface_ground_interval, truncate_at_crack)
    from brink.loads import read_loads
    from brink.geometry import crosses_excluded
    from brink.reinforcement import apply_supports, resolve

    supports = model.supports()
    ext_points, ext_dist = read_loads(model)
    from brink.geometry import CompositeSurface, arc_above_base
    composite_on = any(l.strip() == "composite: 1"
                       for l in model.raw_sections.get("grid search", []))
    # axis point for moment equilibrium on non-circular surfaces (Slide2 help,
    # "Add Axis"; model key ``axis: x,y`` under "noncircular analysis")
    nc_axis = None
    for l in model.raw_sections.get("noncircular analysis", []):
        if l.strip().startswith("axis:"):
            try:
                nc_axis = tuple(float(v) for v in l.split(":", 1)[1].replace(",", " ").split()[:2])
            except ValueError:
                nc_axis = None
    out["composite_surfaces"] = composite_on

    ALL = ("bishop", "fellenius", "spencer", "gle", "janbu")
    # the force-equilibrium methods the model asks for (file key ``methods``,
    # a bit mask: 2 Bishop, 16 Corps #1, 32 Corps #2, 64 Lowe-Karafiath;
    # #095's solved file names its method "corp of eng#1"); for every model
    # since 30 Nov 2026 (drawdown models only before)
    bits = int(_doc_key(model, "methods") or 0)
    ALL = ALL + tuple(k for b, k in ((16, "corps1"), (32, "corps2"),
                                     (64, "lowe_karafiath")) if bits & b)
    # Janbu simplified when the model asks for it (bit 4; the bit mask read
    # from Slide's solved files, 1 Dec 2026: 1 Ordinary, 2 Bishop, 4 Janbu
    # simplified, 8 Spencer, 128 GLE, 256 Janbu corrected).  #040 and #043
    # publish Janbu simplified; until 1 Dec 2026 our Janbu corrected was
    # compared with it.
    if bits & 4:
        ALL = ALL + ("janbu_simpl",)
    if dd_spec is not None:
        out["rapid_drawdown"] = {"method": dd_spec.method,
                                 "undrained": sorted(k for k, v in dd_spec.materials.items()
                                                     if v.undrained)}

    def _general_surface(surf):
        """Moment point for a non-circular surface: the model's axis if any,
        else a point above the middle of the surface (any point gives the same
        Spencer/GLE factor of safety)."""
        from brink.geometry import GeneralSurface
        pts = np.asarray(getattr(surf, "points"), dtype=float)
        L = float(np.hypot(*(pts[-1] - pts[0])))
        if nc_axis is not None:
            return GeneralSurface(surf, nc_axis[0], nc_axis[1], max(L, 1.0), axis_defined=True)
        if USE_AUTO_AXIS:
            ax = auto_axis(ground, surf)
            if ax is not None:
                return GeneralSurface(surf, ax[0], ax[1], ax[2], axis_defined=True,
                                      axis_source="observed automatic axis")
        return GeneralSurface(surf, float(pts[:, 0].mean()), float(pts[:, 1].max()) + 0.5 * L,
                              max(L, 1.0))

    crack_present = ground.crack_line is not None
    min_depth = min_surface_depth(model)
    if min_depth is not None:
        out["min_depth"] = min_depth
    # Corps of Engineers #1 with an interslice angle given in the model
    # (``corpeng_check: 1``, ``corpeng_val`` in degrees); otherwise the
    # documented line from the entrance to the exit of the slip surface
    corps1_angle = (float(_doc_key(model, "corpeng_val") or 0.0)
                    if (_doc_key(model, "corpeng_check") or "0").strip() == "1" else None)

    def _drawdown_evaluate(circle, iv, methods):
        """Staged rapid-drawdown analysis of one circle, per method
        (brink/drawdown.py); Fellenius and Janbu corrected are not run."""
        from brink.drawdown import staged_analysis
        if not isinstance(circle, Circle):
            return {**{k: None for k in ALL}, "status": {"bishop": "drawdown_noncircular"}}
        if ext_dist or crack_present:
            return {**{k: None for k in ALL},
                    "status": {"bishop": "drawdown_with_loads_or_crack_not_implemented"}}
        vals, status, stages, nsl = {}, {}, {}, None
        for m_ in methods:
            if m_ in ("fellenius", "janbu"):
                # not run: Janbu corrected has no base normals consistent with
                # its corrected F to take as consolidation stresses
                continue
            r = staged_analysis(dd_spec, ground, ground_after, circle, iv, m_, n_slices,
                                loads=list(ext_points) or None, corps1_angle=corps1_angle)
            vals[m_] = r["F"] if r.get("status") == "converged" else None
            status[m_] = r.get("status")
            stages[m_] = {k: r[k] for k in ("F1", "F2", "F3", "stage3_drained_slices")
                          if k in r}
            nsl = r.get("n_slices", nsl)
        return {**{k: vals.get(k) for k in ALL}, "status": status,
                "drawdown_stages": stages, "n_slices": nsl}

    _lim_cache = {}

    def _limit_x():
        if "v" not in _lim_cache:
            try:
                _lim_cache["v"] = limit_ranges(model)
            except Exception:  # noqa: BLE001
                _lim_cache["v"] = None
        return _lim_cache["v"]

    def evaluate(circle, interval=None, methods=ALL):
        iv = interval if interval is not None else circle_ground_interval(ground, circle)
        if iv is None:
            return None
        # An arc that touches the ground surface at a vertex inside its
        # interval bounds separate sliding masses (geometry.
        # split_at_touch_points): each piece is analysed and the lowest
        # value of each method kept (1 Dec 2026, #059).
        if isinstance(circle, Circle):
            # A circle meeting the ground more than twice bounds several
            # sliding masses (runs of the arc below the ground): each run whose
            # ends satisfy the Slope Limits is analysed and the lowest value of
            # each method kept, as for touching arcs (1 Dec 2026, #087-1: Slide
            # analysed the wall-to-crest run; support question on the rule).
            runs = circle_ground_runs(ground, circle)
            # circle_ground_runs drops runs cut off by the side of the model;
            # if the longest run was such a run, the remaining one is used.
            # A circle whose only run is cut off so is still analysed on it
            # (unchanged; open).
            _sc = 1e-6 * max(1.0, circle.R)
            if len(runs) > 1 or (len(runs) == 1 and (abs(runs[0][0] - iv[0]) > _sc or
                                                      abs(runs[0][1] - iv[1]) > _sc)):
                from brink.gridsearch import within_slope_limits as _wsl
                lim_x = _limit_x()
                ok_runs = [r_ for r_ in runs if not lim_x or _wsl(r_, lim_x)]
                base = ok_runs or [iv]
            else:
                base = [iv]
            pieces = [p_ for r_ in base for p_ in split_at_touch_points(ground, circle, r_)]
        else:
            pieces = [iv]
        if len(pieces) == 1:
            return _evaluate_piece(circle, pieces[0], methods)
        outs = [(p, _evaluate_piece(circle, p, methods)) for p in pieces]
        outs = [(p, o) for p, o in outs if o is not None]
        if not outs:
            return None
        res = {"status": {}, "pieces": [list(p) for p, _ in outs]}
        for k in ALL:
            cands = [(o[k], p, o) for p, o in outs
                     if o.get(k) is not None and np.isfinite(o[k])]
            if cands:
                v, p, o = min(cands, key=lambda t: t[0])
                res[k] = v
                res["status"][k] = (o.get("status") or {}).get(k, "converged")
                res.setdefault("piece_of", {})[k] = list(p)
            else:
                res[k] = None
        res["status"].setdefault("bishop", (outs[0][1].get("status") or {}).get("bishop"))
        # bookkeeping (slices, supports, warnings) of the piece giving Bishop's value
        ref = next((o for p, o in outs if list(p) == res.get("piece_of", {}).get("bishop")),
                   outs[0][1])
        for key in ("drawdown_stages", "n_slices", "n_supports", "support_application",
                    "support_force", "warnings"):
            if key in ref:
                res[key] = ref[key]
        return res

    soil_x = np.concatenate([r_.polygon[:, 0] for r_ in ground.regions])
    soil_extent = float(soil_x.max() - soil_x.min())

    def _invalid_surface(sl, circle, loads):
        """Slide2's documented invalid-surface checks (SLIDE_INVALID_CHECKS):
        the status string, or None when the sliding mass is admissible."""
        if float(np.mean(sl.b)) < SLICE_WIDTH_MIN_FRAC * soil_extent:
            return "slice_width_below_limit"
        from brink.lem import _loads_by_slice
        is_circ = isinstance(circle, Circle) or getattr(circle, "composite", False)
        # non-circular: the general-surface arms object the solvers use
        arm = circle if is_circ else _general_surface(circle)
        ld = (_loads_by_slice(sl, loads, arm, model.seismic, ext_dist)
              if (loads or model.seismic or ext_dist) else None)
        w = sl.weight + (ld.v_add if ld is not None else 0.0)
        if is_circ:
            # moment about the circle centre (composite: the slices' own arms)
            drive = circle.R * float(np.sum(w * sl.drive_sin)) + (ld.m_drive if ld is not None else 0.0)
        else:
            # driving force of the horizontal balance (Janbu)
            drive = float(np.sum(w * sl.sin_a / sl.cos_a)) + (
                ld.q_sum * sl.slide_sign if ld is not None else 0.0)
        if abs(drive) < DRIVING_MIN:
            return "driving_below_0.1"
        return None

    def _evaluate_piece(circle, iv, methods=ALL):
        # Composite surfaces (Slide Tutorial Manual, Composite Surfaces
        # Tutorial): a circle that goes below the lower edge of the External
        # Boundary conforms to it.  Without the option such a circle is
        # outside the model and not analysed (29 Nov 2026; until then a
        # specified circle below the base, #033, was analysed as if the
        # material continued below the model).
        if isinstance(circle, Circle) and not arc_above_base(ground, circle, *iv):
            if not composite_on or ground.bottom is None:
                return {**{k: None for k in ALL}, "status": {"bishop": "below_model_base"}}
            if supports:
                return {**{k: None for k in ALL},
                        "status": {"bishop": "composite_with_supports_not_implemented"}}
            circle = CompositeSurface(circle, ground.bottom)
        if dd_spec is not None:
            return _drawdown_evaluate(circle, iv, methods)
        iv, crack = truncate_at_crack(ground, circle, iv)
        if in_crack_zone(ground, circle, iv):
            # wholly inside the tension-crack zone: no sliding base
            return {**{k: None for k in ALL},
                    "status": {"bishop": "inside_crack_zone"}}
        loads = list(crack_loads(ground, crack)) if crack else []
        loads += ext_points
        resolved = resolve(supports, circle, ground) if supports else []
        if resolved and isinstance(circle, Circle):
            # only elements crossing the analysed run of the arc (1 Dec 2026:
            # crossings were taken on the whole circle, #087-1)
            eps_ = 1e-9 * max(1.0, abs(iv[1] - iv[0]))
            # and on the LOWER arc: an element above the centre can meet the
            # upper half of the circle inside the run's x-range (a run ending
            # at the horizontal diameter with a tension crack, reverse
            # curvature), which is not the slip surface
            resolved = [r_ for r_ in resolved if iv[0] - eps_ <= r_.point[0] <= iv[1] + eps_
                        and r_.point[1] <= circle.yc + eps_]
        sl = build_slices(ground, circle, n_slices=n_slices, interval=iv)
        if sl is None:
            return None
        if min_depth is not None and max_slice_height(ground, circle, sl) <= min_depth:
            # Minimum Depth filter of the model's search (Slide2 help)
            return {**{k: None for k in ALL},
                    "status": {"bishop": "below_minimum_depth"}}
        if crosses_excluded(ground, sl.x_mid, sl.y_base):
            # passes through an infinite-strength zone: not a candidate surface
            return {**{k: None for k in ALL},
                    "status": {"bishop": "crosses_infinite_strength"}}
        # active supports enter as external forces; passive ones split into a
        # normal force and extra base shear resistance (reinforcement.apply_supports)
        sl, sup_loads = apply_supports(sl, resolved, circle, ground.slide_sign)
        loads += sup_loads
        loads += ponded_loads(ground, sl, circle)     # water standing on the slope
        loads = loads or None
        if SLIDE_INVALID_CHECKS:
            bad = _invalid_surface(sl, circle, loads)
            if bad is not None:
                return {**{k: None for k in ALL}, "status": {"bishop": bad}}
        # Bishop and Fellenius take moments about a circle centre, and
        # Morgenstern--Price / Spencer in this engine do too, so they are only
        # evaluated on a circular surface.  On a general surface the moment
        # equation would need the base-force arms (Fredlund & Krahn), which is
        # not implemented: reporting a number there would be wrong.
        # circles, and composite surfaces (moments about the circle centre with
        # each slice's own arms, lem.general_arms; 29 Nov 2026)
        is_circle = isinstance(circle, Circle) or getattr(circle, "composite", False)
        kw = dict(circle=circle, kh=model.seismic, loads=loads, distributed=ext_dist)
        sols = {}
        msurf = None if is_circle else _general_surface(circle)
        if not is_circle:
            # Non-circular surface (29 Nov 2026): Spencer and GLE with general
            # moment arms about any point (their F does not depend on it);
            # Bishop and Fellenius only about the model's axis point, since
            # Slide's automatic axis is not documented.
            kwg = dict(kw, circle=msurf)
            js_seed = janbu_simplified_solve(sl, loads=loads, circle=msurf, kh=model.seismic,
                                             distributed=ext_dist)
            seed = js_seed.F
            if msurf.axis_defined:
                sols["bishop"] = bishop_solve(sl, **kwg)
                if "fellenius" in methods:
                    sols["fellenius"] = fellenius_solve(sl, **kwg)
            if "spencer" in methods:
                sols["spencer"] = morgenstern_price_solve(sl, "constant", f_seed=seed, **kwg)
            if "gle" in methods:
                sols["gle"] = morgenstern_price_solve(sl, "half_sine", f_seed=seed, **kwg)
        if is_circle:
            sols["bishop"] = bishop_solve(sl, **kw)
            fb = sols["bishop"].F
            if "fellenius" in methods:
                sols["fellenius"] = fellenius_solve(sl, **kw)
            # (Until 27 Nov 2026 Spencer/GLE were not passed the distributed
            # loads that Bishop and Janbu carried.)
            if "spencer" in methods:
                sols["spencer"] = morgenstern_price_solve(sl, "constant", f_seed=fb, **kw)
            if "gle" in methods:
                sols["gle"] = morgenstern_price_solve(sl, "half_sine", f_seed=fb, **kw)
        if "janbu_simpl" in methods or "janbu" in methods:
            # solved once; Janbu corrected reuses it (2 Dec 2026, speed-up)
            js = js_seed if not is_circle else janbu_simplified_solve(
                sl, loads=loads, circle=circle, kh=model.seismic, distributed=ext_dist)
            if "janbu_simpl" in methods:
                sols["janbu_simpl"] = js
        if "janbu" in methods:
            # (a non-circular surface goes in with its moment point, which the
            # moment of a seismic or other horizontal load needs)
            sols["janbu"] = janbu_corrected_solve(sl, circle if is_circle else msurf,
                                                  kh=model.seismic, loads=loads,
                                                  distributed=ext_dist, simplified=js)
        # force-equilibrium methods the model asks for (Corps #1/#2, Lowe-
        # Karafiath; lem.force_inclination_solve), on every surface type
        from brink.lem import force_inclination_solve, interslice_inclinations
        surf_ = circle if is_circle else msurf
        for m_ in ("corps1", "corps2", "lowe_karafiath"):
            if m_ in methods:
                tan_ = interslice_inclinations(m_, sl, circle, ground, corps1_angle)
                sols[m_] = force_inclination_solve(sl, tan_, loads=loads, circle=surf_,
                                                   kh=model.seismic, distributed=ext_dist)
        warn = {k: list(s.warnings) for k, s in sols.items() if s.warnings}
        return {
            **{k: (sols[k].F if k in sols else None) for k in ALL},
            "status": {k: s.status.value for k, s in sols.items()},
            **({"warnings": warn} if warn else {}),
            "n_slices": sl.n_slices,
            "n_supports": len(resolved),
            **({"support_application": sorted({"active" if r.active else "passive"
                                               for r in resolved})} if resolved else {}),
            "support_force": round(sum(r.force for r in resolved), 2) if resolved else 0.0,
        }

    # ---- specified non-circular surface(s): no search
    # Only when the model defines nothing else.  Several models store the
    # *results* of a search in the same section (the six swept planes of #48, for
    # instance); those are used when they are the only definition available, but
    # they must not override a prescribed circle.
    polylines = model.noncircular_surfaces()
    # A model whose surface type is non-circular (file key ``mode: 1``; it
    # agrees with every file named circular / non-circular in the set)
    # analyses its non-circular surfaces, not circles it also stores (#025:
    # Slide's result is on the polyline; until 29 Nov 2026 the circle was
    # analysed).
    if polylines and (surface_mode(model) == 1
                      or (not model.grids and not model.specified_circles)):
        cases = []
        for pl in polylines:
            surf = pl.with_ends_on_ground(ground)
            iv = surface_ground_interval(ground, surf)
            vals = None
            if iv is not None:
                vals = evaluate(surf, iv)
            cases.append({"surface": [[float(x), float(y)] for x, y in surf.points],
                          "values": vals})
        ok = [c for c in cases if c["values"] and np.isfinite(c["values"].get("janbu", np.nan))
              and c["values"]["janbu"] > 0]
        out.update(status="ok" if ok else "no_valid_surface", specified_noncircular=cases,
                   best=min(ok, key=lambda c: c["values"]["janbu"]) if ok else None)
        out["seconds"] = time.time() - t0
        return out

    # ---- non-circular block search (29 Nov 2026; brink/blocksearch.py)
    if noncircular_search_kind(model) == "block" and not polylines:
        from brink.blocksearch import generate, read_block_search
        bspec = read_block_search(model)
        if bspec is not None:
            return _noncircular_search(out, model, ground, evaluate, t0, bspec, generate)

    # ---- non-circular path search (29 Nov 2026; brink/pathsearch.py)
    if noncircular_search_kind(model) == "path" and not polylines:
        from brink.pathsearch import generate_path, read_path_search
        pspec = read_path_search(model, ground, limit_ranges(model), n_slices)
        return _noncircular_search(out, model, ground, evaluate, t0, pspec,
                                   lambda g_, sp_, lim_, rng_: generate_path(g_, sp_, lim_, rng_),
                                   search_name="path")

    # ---- non-circular particle swarm search (10 Dec 2026; brink/pso.py).
    # Until 10 Dec 2026 these models (#104, #105) ran the circular grid they
    # also keep, and their published values were marked "other surface type".
    if noncircular_search_kind(model) == "pso" and not polylines:
        from brink.pso import read_pso_search
        return _noncircular_search(out, model, ground, evaluate, t0, read_pso_search(model),
                                   None, search_name="particle swarm", swarm=True)

    # ---- specified circle(s): no search
    if model.specified_circles:
        cases = []
        for (xc, yc, r) in model.specified_circles:
            c = Circle(xc, yc, r)
            vals = evaluate(c)
            cases.append({"center": [xc, yc], "radius": r,
                          "values": vals,
                          "interval": None if vals is None else None})
        # a circle counts only if Bishop returned an admissible value there;
        # min() over nan values is undefined, and a failed solve is not a result
        ok = [c for c in cases if c["values"] and c["values"]["bishop"] is not None
              and np.isfinite(c["values"]["bishop"]) and c["values"]["bishop"] > 0]
        # A circle that meets the ground only on its upper half (beyond the
        # horizontal diameter) curls back up at its end; the engine models
        # the lower half-circle only, so such a circle is not supported
        # (29 Nov 2026; before, it was cut off by a vertical side without
        # shear: #030, 1.35 against 1.66 published).
        def _exits_above_centre(xc, yc, r):
            for xe in (xc - r, xc + r):
                if ground.x_min < xe < ground.x_max and \
                        float(ground.y_top(np.array([xe]))[0]) > yc + 1e-6 * max(1.0, r):
                    return True
            return False
        if not ok and any(_exits_above_centre(c["center"][0], c["center"][1], c["radius"])
                          for c in cases):
            out.update(status="skipped", reasons=["circle_exits_above_centre"],
                       specified=cases)
            out["seconds"] = time.time() - t0
            return out
        out.update(status="ok" if ok else "no_valid_surface",
                   specified=cases,
                   best=None if not ok else min(ok, key=lambda c: c["values"]["bishop"]))
        out["seconds"] = time.time() - t0
        return out

    has_grid = bool(model.grids) or bool(model.specified_circles)

    # ---- Slide's Auto Refine search (circularsearch: 2), as documented in the
    # Slide2 online help (brink/autorefine.py).  Since 28 Nov 2026; before,
    # these models were searched on the model's grid or a synthesised one.
    # Two sets of slope limits (separate entry/exit ranges) are not covered
    # by the help's description of this search; such models keep the
    # synthesised grid, and the record says so.
    autoref_note = None
    if USE_AUTO_REFINE and model.circular_search() == 2 and not model.specified_circles:
        lims = slope_limits(model)
        if lims is None:
            autoref_note = "no slope limits in the model"
        elif len(lims) == 4 and USE_AUTO_REFINE_TWO_SETS:
            # two sets of slope limits: OBSERVED rule (autorefine._auto_refine_sets;
            # Slide's #087-1/#092-1, adopted by the project owner 1 Dec 2026)
            return _auto_refine_analysis(out, model, ground, lims, evaluate, ALL, t0)
        elif len(lims) != 2:
            autoref_note = "two sets of slope limits (not covered by the documented search)"
        else:
            return _auto_refine_analysis(out, model, ground, lims, evaluate, ALL, t0)

    # ---- reinforced wall: swept planar mechanism
    # Only a *reinforced* wall is a planar mechanism.  A plain slope with no
    # search defined uses the synthesised circular grid below.
    # (28 Nov 2026) Only when the model declares a *grid* search but carries no
    # grid (#047).  Until then every reinforced model without a grid went here,
    # including #085--#094, which Slide searched with circles (auto refine /
    # slope search; the manual tabulates circular and non-circular results);
    # the wedge minimum there was a face sliver (#087: theta = 84 deg, no
    # reinforcement crossed, 0.918) reported as "ok".  They now use the
    # synthesised circular grid like every other model without a grid.
    if not has_grid and supports and model.circular_search() in (0, None):
        from verification.wedge import best as wedge_best
        from verification.wedge import sweep
        ws = sweep(ground, supports, n_slices=n_slices, points=ext_points,
                   distributed=ext_dist)
        wb = wedge_best(ws)
        if wb is None:
            out.update(status="no_valid_surface", reasons=["wedge_sweep_empty"])
            return out
        vals = {"bishop": None, "fellenius": None, "spencer": None, "gle": None,
                "janbu": wb.janbu, "janbu_simplified": wb.janbu_simplified,
                "n_slices": n_slices, "n_supports": wb.n_supports,
                "support_force": round(wb.force, 2)}
        out.update(
            status="ok",
            mechanism="planar wedge (swept)",
            best={"surface": [[float(wb.pivot[0]), float(wb.pivot[1])],
                              [float(wb.exit[0]), float(wb.exit[1])]],
                  "theta_deg": wb.theta_deg, "values": vals},
            wedge_sweep=[{"theta": r.theta_deg, "janbu": r.janbu,
                          "janbu_simple": r.janbu_simplified,
                          "n_sup": r.n_supports, "force": r.force} for r in ws],
        )
        out["seconds"] = time.time() - t0
        return out

    # ---- centre-grid search
    gd = model.grids[0] if model.grids else synth_grid(model, ground)
    if gd is None:
        out.update(status="skipped", reasons=["no_search_geometry"])
        return out
    # Search focus objects declared in the model (point: circles through it;
    # line with tangent: circles tangent to it).  Ignored before 27 Nov 2026,
    # which let the search wander to circles the model excludes (#028, #072,
    # #077, #079 ...).  An object type whose meaning is not documented is a
    # reason to skip, not to guess.
    from brink.gridsearch import FocusLine, FocusPoint
    focus = []
    for fo in model.search_focus():
        if fo["type"] == "point" and len(fo["points"]) == 1:
            focus.append(FocusPoint(*fo["points"][0]))
        elif fo["type"] == "line" and fo["tangent"] and len(fo["points"]) == 2:
            focus.append(FocusLine(fo["points"][0], fo["points"][1]))
        else:
            out.update(status="skipped",
                       reasons=[f"search_focus_{fo['type']}{'_tangent' if fo['tangent'] else ''}"])
            return out
    # Slope-limit filter (documented; see gridsearch.within_slope_limits).
    # Not applied before 29 Nov 2026 (progress-2026-11-29c).
    spec = GridSpec(gd["x1"], gd["x2"], gd["y1"], gd["y2"],
                    gd["nx"], gd["ny"], model.rinc + 1, n_slices, focus=tuple(focus),
                    limits=limit_ranges(model), composite=composite_on)
    # The search evaluates exactly the problem that is reported (loads,
    # supports, seismic, slicing); until 27 Nov 2026 it searched the bare slope
    # and only the chosen circle saw the loads.
    # Every analysis method has its own global minimum over the same grid
    # circles ("the global minimum surface for each analysis method will not
    # necessarily be the same surface", Slide User's Guide, Quick Start
    # Tutorial).  Until 27 Nov 2026 only Bishop was searched and the other
    # methods were evaluated on the Bishop-critical circle, which can only
    # over-estimate their minima.
    # Bishop, Fellenius and Janbu (about 1 ms per circle) are evaluated on
    # every circle.  Spencer and GLE (iterative, about 50 ms) are evaluated on
    # every circle whose Bishop F is within MP_SCREEN of the Bishop minimum;
    # published Spencer/GLE minima lie within a few per cent of Bishop's, and
    # the screen's exactness is checked against an unscreened search
    # (verification/check_mp_screen.py).
    cheap = ("bishop", "fellenius", "janbu")
    # rapid drawdown: the model's force-equilibrium methods on every circle too
    cheap = cheap + tuple(m_ for m_ in ALL if m_ in ("corps1", "corps2", "lowe_karafiath",
                                                     "janbu_simpl"))
    ev_cheap = lambda c, iv: evaluate(c, iv, methods=cheap)  # noqa: E731
    use_slope = (USE_SLOPE_SEARCH and model.circular_search() == 1 and not model.grids
                 and not model.specified_circles and not focus)
    if use_slope:
        from brink.slopesearch import read_slope_search, slope_search
        sspec = read_slope_search(model, limit_ranges(model), ground, n_slices)
        res, moves = slope_search(ground, sspec, cheap, ev_cheap), None
    elif gd.get("synthesised"):
        res, moves = search_with_edge_moves(ground, spec, cheap, ev_cheap)
    else:
        res, moves = grid_search(ground, spec, methods=cheap, evaluator=ev_cheap), None
    best = res.best("bishop")
    by_method = {}
    if best is not None:
        for m_ in cheap:
            b_m = res.best(m_)
            if b_m is not None:
                by_method[m_] = (b_m[0].center, b_m[0].radius, b_m[1])
        f_cut = best[1] * (1.0 + MP_SCREEN)
        cand = [r for r in res.records if np.isfinite(r.bishop) and 0 < r.bishop <= f_cut]
        # The circles are independent: evaluated on MP_THREADS threads (the
        # compiled kernels release the GIL), the results taken in the
        # original order, so the minimum chosen is the same (2 Dec 2026).
        def _mp_eval(r):
            return evaluate(Circle(r.center[0], r.center[1], r.radius), None,
                            methods=("spencer", "gle"))
        if MP_THREADS > 1 and len(cand) > 1:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=MP_THREADS) as tp:
                mp_vals = list(tp.map(_mp_eval, cand))
        else:
            mp_vals = [_mp_eval(r) for r in cand]
        for r, v_ in zip(cand, mp_vals):
            for m_ in ("spencer", "gle"):
                f_ = (v_ or {}).get(m_)
                if f_ is not None and np.isfinite(f_) and f_ > 0 and \
                        (m_ not in by_method or f_ < by_method[m_][2]):
                    by_method[m_] = (r.center, r.radius, f_)
        mp_screened = len(cand)
    grid_info = {"box": [gd["x1"], gd["y1"], gd["x2"], gd["y2"]],
                 "nx": gd["nx"], "ny": gd["ny"],
                 "radii": "focus" if focus else model.rinc + 1,
                 "focus": [{"type": "point", "xy": [f.x, f.y]} if isinstance(f, FocusPoint)
                           else {"type": "line_tangent", "a": list(f.a), "b": list(f.b)}
                           for f in focus],
                 "attempted": res.n_attempted, "valid": res.n_valid,
                 "slivers": res.n_slivers, "seconds": res.elapsed_s,
                 "slope_limits": [list(r) for r in spec.limits],
                 "outside_limits": res.n_outside_limits,
                 "outside_model": res.n_outside_model,
                 "bishop_status_counts": res.status_counts()}
    if use_slope:
        grid_info.update(search="slope search", samples=sspec.samples, seed=sspec.seed,
                         toe_left=sspec.toe_left, box=None, nx=None, ny=None, radii=None)
    if autoref_note:
        grid_info["autorefine_not_used"] = autoref_note
    if moves is not None:
        grid_info["edge_moves"] = moves
    if best is None:
        out.update(status="no_valid_surface", grid=grid_info)
        out["seconds"] = time.time() - t0
        return out
    rec, fos = best
    circle = Circle(rec.center[0], rec.center[1], rec.radius)
    vals_bishop_circle = evaluate(circle)
    admissible = bool(vals_bishop_circle) and vals_bishop_circle.get("bishop") is not None \
        and np.isfinite(vals_bishop_circle["bishop"]) and vals_bishop_circle["bishop"] > 0
    # each method's value and status come from a fresh evaluation of that
    # method's own critical circle
    vals = dict(vals_bishop_circle or {})
    vals["status"] = dict((vals_bishop_circle or {}).get("status", {}))
    critical = {}
    for m_, (cen, rad, f_) in by_method.items():
        v_ = evaluate(Circle(cen[0], cen[1], rad), None, methods=ALL)
        if v_ is None or v_.get(m_) is None:
            continue
        vals[m_] = v_[m_]
        vals["status"][m_] = v_["status"].get(m_, "converged")
        critical[m_] = {"center": list(cen), "radius": rad, "F": v_[m_]}
    for m_ in ALL:          # a method with no admissible circle has no value
        if m_ not in critical:
            vals[m_] = None
    grid_info["mp_screen"] = MP_SCREEN
    grid_info["mp_circles"] = mp_screened
    out.update(
        status="ok" if admissible else "no_valid_surface",
        grid=grid_info,
        best={"center": list(rec.center), "radius": rec.radius,
              "bishop_search": fos, "values": vals,
              "critical_by_method": critical,
              "values_on_bishop_circle": vals_bishop_circle},
    )
    out["seconds"] = time.time() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=DEFAULT_DIR)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default="", help="comma-separated problem numbers")
    ap.add_argument("--slices", type=int, default=0)
    ap.add_argument("--resume", action="store_true",
                    help="skip models whose per-file result already exists")
    ap.add_argument("--newer-than", default="",
                    help="skip models whose per-file result is newer than this file "
                         "(resume an interrupted full re-run)")
    ap.add_argument("--supported-only", action="store_true",
                    help="skip models with features the engine lacks (decided up front)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from brink.slim import list_models

    files = list_models(args.dir)
    if args.only:
        want = {s.strip() for s in args.only.split(",") if s.strip()}
        # "7" and "007" both select #007 (until 10 Dec 2026 only the padded
        # form matched, and an unpadded list silently selected nothing)
        pat = re.compile(r"#0*(%s)(?!\d)" % "|".join(str(int(w)) for w in want if w.isdigit()))
        files = [f for f in files if pat.search(f)]
    if args.limit:
        files = files[: args.limit]
    OUT.mkdir(parents=True, exist_ok=True)
    one = OUT / "one"
    one.mkdir(exist_ok=True)

    if args.resume:
        have = {p.stem for p in one.glob("*.json")}
        before = len(files)
        files = [f for f in files if Path(f).stem not in have]
        print(f"resume: {before - len(files)} already done, {len(files)} to go")
    if args.newer_than:
        t_ref = os.path.getmtime(args.newer_than)
        done = {p.stem for p in one.glob("*.json") if p.stat().st_mtime > t_ref}
        before = len(files)
        files = [f for f in files if Path(f).stem not in done]
        print(f"newer-than: {before - len(files)} already re-run, {len(files)} to go")

    if args.supported_only:
        from brink.slim import read_slim as _read
        keep = []
        for f in files:
            try:
                keep.append(f) if not unsupported_reasons(_read(f), os.path.basename(f)) else None
            except Exception:  # noqa: BLE001
                pass
        print(f"supported-only: {len(keep)} of {len(files)} models")
        files = keep

    # Longest first (30 Nov 2026): order by the previous run's time of each
    # file (results/slim/one/*.json), so the slow models start at once and do
    # not leave the other workers idle at the end; unknown files go first.
    def _prev_seconds(f):
        try:
            return float(json.loads((one / (Path(f).stem + ".json")).read_text())
                         .get("seconds") or 0.0)
        except Exception:  # noqa: BLE001
            return float("inf")
    files = sorted(files, key=_prev_seconds, reverse=True)

    print(f"{len(files)} model files, {args.jobs} workers")

    results = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futs = {pool.submit(analyse, f, args.slices or None): f for f in files}
        for i, fut in enumerate(as_completed(futs), 1):
            f = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                r = {"file": os.path.basename(f), "status": "crash",
                     "error": f"{type(exc).__name__}: {exc}",
                     "trace": traceback.format_exc()[-800:]}
            results.append(r)
            try:
                if r.get("status") == "read_error":
                    raise OSError("unreadable model file: keep the previous result")
                (one / (Path(r["file"]).stem + ".json")).write_text(
                    json.dumps(r, indent=1))
            except Exception:  # noqa: BLE001
                pass
            tag = r.get("status")
            extra = ""
            if tag == "ok" and r.get("best") and r["best"].get("values"):
                v = r["best"]["values"]

                def _f(key):
                    x = v.get(key)
                    return "  --  " if x is None or not np.isfinite(x) else f"{x:6.4f}"

                extra = f"B={_f('bishop')} S={_f('spencer')} G={_f('gle')} J={_f('janbu')}"
            elif tag == "skipped":
                extra = ",".join(r.get("reasons", []))
            print(f"[{i:3d}/{len(files)}] {r['file'][:52]:52s} {tag:18s} {extra}", flush=True)

    n_read = sum(1 for r in results if r.get("status") == "read_error")
    if n_read:
        (OUT / "batch_incomplete.json").write_text(json.dumps(results, indent=1))
        print(f"\n{n_read} model files could not be read: batch.json NOT overwritten; "
              f"this run is in {OUT / 'batch_incomplete.json'}")
        sys.exit(2)
    (OUT / "batch.json").write_text(json.dumps(results, indent=1))
    n_ok = sum(1 for r in results if r.get("status") == "ok")
    print(f"\n{n_ok}/{len(results)} analysed, {time.time() - t0:.0f}s total")
    print(f"wrote {OUT / 'batch.json'}")


if __name__ == "__main__":
    main()
