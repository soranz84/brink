"""Path search and Monte-Carlo surface optimisation (non-circular surfaces).

Path search -- Slide2 help, "Path Search" (read 29 Nov 2026).  Documented
there and implemented as stated:

* start points random on the slope surface, in the range of the Slope Limits
  closest to the toe (one set of limits: its half nearest the toe; two sets:
  the set nearest the toe);
* the first segment at a random "Initial Angle at Toe" between 45 degrees
  below the horizontal and (beta - 5) degrees, beta the slope angle at the
  start point, always from the toe toward the crest;
* segments of length ``segment_length`` (help: "approximately 0.3H, where H
  is the maximum height of the slope" is recommended; used here);
* the end point must meet the ground within the Slope Limits, else the
  surface is discarded; at most ``n_slices`` segments.

How Slide chooses the later segment angles is not documented (the help says
the algorithm is modelled on XSTABL's "Irregular Surface Search", with
modifications).  Here each later segment turns upward from the previous one
by a random angle in [0, 30] degrees, which keeps the surface kinematically
admissible (no reversal of direction).  This is the project's own choice; the
search is checked by the minimum it finds, not by the surfaces it draws.

Optimisation -- Slide2 help, "Optimize Surfaces", Monte Carlo ("random
walking", Greco 1996): one vertex of the current surface is moved in a
random direction; a lower factor of safety replaces the surface, otherwise
the next vertex is tried; the step is reduced by the Step Reduction Factor
(0.5) when no vertex improves; the search stops when the step falls below
a tolerance or after the maximum number of iterations.
"""
from __future__ import annotations

import math

import numpy as np

from .blocksearch import _ray_to_ground
from .geometry import PolylineSurface


class PathSearchSpec:
    def __init__(self, samples: int, optimize: bool, seg_len: float, n_max: int,
                 start_range: tuple, end_limits: tuple, toe_left: bool,
                 convex: bool = False):
        self.samples, self.optimize, self.seg_len = samples, optimize, seg_len
        self.n_max, self.start_range, self.end_limits = n_max, start_range, end_limits
        self.toe_left = toe_left
        # "Convex Surfaces Only" (Slide2 help, Path Search: "the effect on both
        # the Block Search and the Path Search is the same": a non-convex
        # surface is discarded).  Read since 2 Dec 2026.
        self.convex = convex


def max_concave_angle(pts: np.ndarray) -> float:
    """Largest concave angle (degrees) between adjacent segments: where the
    slope of the surface decreases from left to right, i.e. the external
    angle is below 180 degrees (Slide2 help, Block Search).  0 for a convex
    surface."""
    a = np.degrees(np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])))
    d = np.diff(a)
    return float(max(0.0, -d.min())) if d.size else 0.0


def total_concave_angle(pts: np.ndarray) -> float:
    """Sum (degrees) of the concave angles between adjacent segments (see
    :func:`max_concave_angle`); 0 for a convex surface."""
    a = np.degrees(np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0])))
    d = np.diff(a)
    return float(np.sum(np.maximum(0.0, -d))) if d.size else 0.0


def optimize_total_concave_limit(model, search_convex: bool) -> float | None:
    """The model's Total Concave Angle of optimised surfaces (None if not
    set; 10 Dec 2026), read under the same conditions as the Maximum Concave
    Angle (Convex Surfaces Only and Use checks).  The model keys
    ``total_concave_angle`` and ``use_total_concave_angle`` (Optimize
    Surfaces) are not described in the help text read (support question
    29).  Read as the sum of the concave angles it was applied from 10 to
    11 Dec 2026; since 12 Dec 2026 it is only recorded.  Slide's own solved
    files contradict that reading (16 Dec 2026, GitHub issue #6,
    verification/total_concave_check.py): with a total of 2 degrees, 10 of
    the 12 Bishop/Spencer/GLE minima of #087-2, #090-2, #091-2 and #094-2
    have concave angles summing to 2.4-12 degrees (each angle at most 1.85)."""
    kv = {}
    for l in model.raw_sections.get("optimize surfaces", []):
        if ":" in l:
            k, v = l.split(":", 1)
            kv[k.strip()] = v.strip()
    if not search_convex or kv.get("use_checks", "0") != "1":
        return None
    if kv.get("use_total_concave_angle", "0") == "1":
        return float(kv.get("total_concave_angle", "0"))
    return None


#: Concave-angle limit (degrees) of optimised surfaces when Use checks is on
#: but neither Maximum Concave Angle nor Convex Surfaces Only is ticked
#: (29 Dec 2026, decided by the project owner).  brink's choice, not a
#: documented Slide rule: in Slide's solved #078 case 3b (the only such model
#: that brink optimises) no optimised surface has a concave angle above 2.4
#: degrees, while brink's had 81 and 115 degrees without a limit.
UNTICKED_CONCAVE_LIMIT = 2.0


def optimize_concave_limit(model, search_convex: bool) -> float | None:
    """Concave-angle limit for surfaces made by Optimize Surfaces, or None.

    Slide2 help, Optimize Surfaces: with "Use checks" the optimisation uses
    the Surface Options settings of the search, among them Concave Surfaces;
    "Maximum Concave Angle" then allows concave angles up to that value ("If
    this checkbox is not selected, then concave angles will not be allowed").
    A ticked Maximum Concave Angle applies whether or not the search's Convex
    Surfaces Only option is set (29 Dec 2026, decided by the project owner;
    from 2 to 29 Dec 2026 only with that option).  OBSERVED in Slide's solved
    files with the option off and a limit of 2 degrees: no surface of #085
    (active and passive), #041, #063, #073 and #075 has a concave angle above
    2.8 degrees, while brink's optimiser made 87 degree steps with concave
    angles of 49 degrees (#085 active).  With Maximum Concave Angle not
    ticked, no concave angle is allowed if Convex Surfaces Only is set;
    without it UNTICKED_CONCAVE_LIMIT applies.  The model's "Total Concave Angle" is not
    documented in the help text read; see
    :func:`optimize_total_concave_limit` (recorded, not applied)."""
    kv = {}
    for l in model.raw_sections.get("optimize surfaces", []):
        if ":" in l:
            k, v = l.split(":", 1)
            kv[k.strip()] = v.strip()
    if kv.get("use_checks", "0") != "1":
        return None
    if kv.get("use_max_concave_angle", "0") == "1":
        return float(kv.get("max_concave_angle", "0"))
    return 0.0 if search_convex else UNTICKED_CONCAVE_LIMIT


def read_path_search(model, ground, limits: tuple, n_slices: int) -> PathSearchSpec:
    kv = {}
    for l in model.raw_sections.get("path search", []):
        if ":" in l:
            k, v = l.split(":", 1)
            kv[k.strip()] = v.strip()
    return path_spec(ground, limits, n_slices, samples=int(float(kv.get("samples", 100))),
                     optimize=kv.get("optimize", "0") == "1", convex=kv.get("convex", "0") == "1")


def path_spec(ground, limits: tuple, n_slices: int, samples: int, optimize: bool,
              convex: bool = False, seg_len: float | None = None) -> PathSearchSpec:
    """The path search's specification from the slope limits (x ranges; ()
    for the whole ground surface).  ``seg_len`` None: 0.3 H, H the height of
    the ground surface (highest minus lowest point)."""
    xs = ground.surface[:, 0]
    if not limits:
        limits = ((float(xs[0]), float(xs[-1])),)
    rngs = [tuple(sorted(r)) for r in limits]
    # the toe is the lower end of the slope within the limits
    lo_x, hi_x = min(r[0] for r in rngs), max(r[1] for r in rngs)
    toe_left = float(ground.y_top(np.array([lo_x]))[0]) < float(ground.y_top(np.array([hi_x]))[0])
    if len(rngs) == 1:
        a, b = rngs[0]
        start = (a, 0.5 * (a + b)) if toe_left else (0.5 * (a + b), b)
    else:
        start = min(rngs, key=lambda r: r[0]) if toe_left else max(rngs, key=lambda r: r[1])
    H = float(ground.surface[:, 1].max() - ground.surface[:, 1].min())
    return PathSearchSpec(samples=int(samples), optimize=bool(optimize),
                          seg_len=0.3 * H if seg_len is None else float(seg_len), n_max=n_slices,
                          start_range=start, end_limits=tuple(rngs), toe_left=toe_left,
                          convex=bool(convex))


def _slope_angle(ground, x: float, toe_left: bool) -> float:
    """Slope angle (degrees, rising away from the toe) of the ground at x."""
    S = ground.surface
    i = int(np.clip(np.searchsorted(S[:, 0], x, side="right") - 1, 0, len(S) - 2))
    dx, dy = S[i + 1, 0] - S[i, 0], S[i + 1, 1] - S[i, 1]
    a = math.degrees(math.atan2(dy, dx))
    return a if toe_left else -a


#: Start points of the path search drawn uniformly along the LENGTH of the
#: ground surface within the start range (3 Dec 2026), so that a vertical or
#: steep face, which is part of the slope surface (help: start points "on the
#: slope surface"), can be drawn.  False: uniform in x (before), which never
#: starts on a vertical face; Slide's critical surfaces of the walls #090-2 and
#: #093-2 all start on the face just above its toe.
PATH_START_ALONG_SURFACE = True


def _start_on_surface(ground, x_range, toe_left: bool, rng):
    """A point drawn uniformly along the ground polyline between x_range,
    with the slope angle (degrees, rising away from the toe) of its segment."""
    S = np.asarray(ground.surface, float)
    a, b = float(min(x_range)), float(max(x_range))
    tol = 1e-6 * max(1.0, b - a)
    if b - a <= tol:
        # a single start point (slope limits of zero width, e.g. #063)
        return (np.array([a, float(ground.y_top(np.array([a]))[0])]),
                _slope_angle(ground, a, toe_left))
    segs = []
    for (x1, y1), (x2, y2) in zip(S[:-1], S[1:]):
        if x2 - x1 <= tol:
            # (near-)vertical face: the ground keeps x strictly increasing, so a
            # vertical face is stored as x -> x + 1e-8; whole face if at the range
            if not (a - tol <= x1 and x2 <= b + tol):
                continue
            t1, t2 = 0.0, 1.0
        else:
            lo, hi = max(a, x1), min(b, x2)
            if hi - lo <= 1e-12:
                continue
            t1, t2 = (lo - x1) / (x2 - x1), (hi - x1) / (x2 - x1)
        p1 = np.array([x1 + t1 * (x2 - x1), y1 + t1 * (y2 - y1)])
        p2 = np.array([x1 + t2 * (x2 - x1), y1 + t2 * (y2 - y1)])
        ln = float(np.hypot(*(p2 - p1)))
        if ln > 1e-12:
            segs.append((p1, p2, ln))
    if not segs:
        return None, None
    L = np.cumsum([s_[2] for s_ in segs])
    u = rng.random() * L[-1]
    j = int(min(np.searchsorted(L, u, side="right"), len(segs) - 1))
    p1, p2, ln = segs[j]
    t = (u - (L[j] - ln)) / ln
    p = p1 + t * (p2 - p1)
    d = p2 - p1                                  # along +x (or up/down a vertical face)
    if not toe_left:
        d = -d                                   # oriented away from the toe
    beta = math.degrees(math.atan2(d[1], abs(d[0])))
    return p, beta


def generate_path(ground, spec: PathSearchSpec, limits, rng) -> PolylineSurface | None:
    from .gridsearch import within_slope_limits
    s = 1.0 if spec.toe_left else -1.0          # +1: moving toward +x from the toe
    if PATH_START_ALONG_SURFACE:
        p, beta = _start_on_surface(ground, spec.start_range, spec.toe_left, rng)
        if p is None:
            return None
    else:
        x0 = spec.start_range[0] + rng.random() * (spec.start_range[1] - spec.start_range[0])
        p = np.array([x0, float(ground.y_top(np.array([x0]))[0])])
        beta = _slope_angle(ground, x0, spec.toe_left)
    ang = -45.0 + rng.random() * ((beta - 5.0) + 45.0)     # local angle, toward the crest
    pts = [p]
    for k in range(spec.n_max):
        a = math.radians(ang)
        d = np.array([s * math.cos(a), math.sin(a)])
        q = p + spec.seg_len * d
        # does this segment leave the soil?  (first ground crossing along it)
        if k > 0 or ang > 0:
            hit = _ray_to_ground(ground, p, math.degrees(math.atan2(d[1], d[0])))
            if hit is not None and np.hypot(*(hit - p)) <= spec.seg_len:
                pts.append(hit)
                P = np.array(pts)
                if not spec.toe_left:
                    P = P[::-1]
                if np.any(np.diff(P[:, 0]) <= 1e-9):
                    return None
                if limits and not within_slope_limits((P[0, 0], P[-1, 0]), limits):
                    return None
                if spec.convex and max_concave_angle(P) > 1e-9:
                    return None
                return PolylineSurface(P)
        if q[1] > float(ground.y_top(np.array([q[0]]))[0]) + 1e-9 and k == 0:
            return None                          # first segment out of the soil
        if q[1] < ground.base_y:
            return None
        pts.append(q)
        p = q
        ang = min(ang + rng.random() * 30.0, 89.0)
    return None


def _midpoints(P: np.ndarray) -> np.ndarray:
    """P with a vertex inserted at the midpoint of every segment."""
    M = 0.5 * (P[:-1] + P[1:])
    out = np.empty((2 * len(P) - 1, 2))
    out[0::2] = P
    out[1::2] = M
    return out


def optimize_surface(surf: PolylineSurface, fs, rng, step0: float,
                     max_iter: int = 600, tol: float = 1e-4, reduction: float = 0.5,
                     ground=None, refine: int = 0, max_vertices: int = 33):
    """Monte-Carlo random walking (help: Optimize Surfaces; Greco 1996).
    ``fs(surface) -> F or None``.  Inner vertices move in a random direction;
    with ``ground``, the two end points move along the ground surface (the
    surface's exits).  Returns (surface, F).

    ``refine`` (brink's own refinement, 9 Dec 2026; the Slide2 help does not
    say whether or how its optimisation adds vertices): after the walk has
    converged, a vertex is inserted at the midpoint of every segment (the
    surface and its F are unchanged, the new vertices are collinear) and the
    walk continues from half the initial step, with a fresh ``max_iter``.  This
    is repeated up to ``refine`` times, while the number of vertices stays at
    most ``max_vertices`` and the previous round improved F.  A surface with
    few vertices cannot follow a curved critical mechanism (#109: Slide's
    critical surface has 32 vertices)."""
    best, fbest = _walk(surf, fs, rng, step0, max_iter, tol, reduction, ground)
    if fbest is None:
        return surf, None
    return refine_surface(best, fbest, fs, rng, step0, refine, max_iter, tol, reduction,
                          ground, max_vertices)


def refine_surface(best: PolylineSurface, fbest: float, fs, rng, step0: float, refine: int = 3,
                   max_iter: int = 600, tol: float = 1e-4, reduction: float = 0.5,
                   ground=None, max_vertices: int = 33):
    """The vertex-doubling rounds of :func:`optimize_surface` on an already
    optimised surface (``best`` with factor of safety ``fbest``)."""
    step = step0
    for _ in range(refine):
        P = _midpoints(best.points)
        if len(P) > max_vertices:
            break
        step *= 0.5
        b2, f2 = _walk(PolylineSurface(P), fs, rng, step, max_iter, tol, reduction, ground)
        if f2 is None or f2 >= fbest - 1e-9:
            break
        best, fbest = b2, f2
    return best, fbest


def bobyqa_surface(surf: PolylineSurface, fs, ground, rhobeg: float, rhoend: float = 1e-3,
                   maxfun: int = 3000, f0: float | None = None, x_range=None):
    """Optimise a polyline surface with :func:`brink.bobyqa.bobyqa` (10 Dec
    2026; the Slide2 help names BOBYQA (Powell 2009) for its Surface
    Altering optimisation but does not state the variables; these are
    brink's own).  Variables, all in model length units: the x of the two
    ends, which move along the ground surface, and x and y of every inner
    vertex.  Bounds: ``x_range`` (default the ground's extent) for every x,
    ``ground.base_y`` and the highest ground point for every y.  A surface
    whose x do not increase, or that ``fs`` rejects, is inadmissible
    (``None``).  Returns (surface, F, BobyqaResult)."""
    from brink.bobyqa import bobyqa
    P0 = surf.points
    k = len(P0)
    if x_range is None:
        gx = np.asarray(ground.surface)[:, 0]
        x_range = (float(gx.min()), float(gx.max()))
    ytop = float(np.max(ground.y_top(np.linspace(x_range[0], x_range[1], 201))))

    def unpack(z):
        P = np.empty((k, 2))
        P[0] = (z[0], float(ground.y_top(np.array([z[0]]))[0]))
        P[-1] = (z[1], float(ground.y_top(np.array([z[1]]))[0]))
        P[1:-1] = z[2:].reshape(-1, 2)
        return P

    def obj(z):
        P = unpack(z)
        if np.any(np.diff(P[:, 0]) <= 1e-9):
            return None
        return fs(PolylineSurface(P))

    z0 = np.concatenate([[P0[0, 0], P0[-1, 0]], P0[1:-1].ravel()])
    lo = np.empty_like(z0)
    hi = np.empty_like(z0)
    lo[:2], hi[:2] = x_range
    lo[2::2], hi[2::2] = x_range
    lo[3::2], hi[3::2] = ground.base_y, ytop
    z0 = np.clip(z0, lo, hi)
    res = bobyqa(obj, z0, lo, hi, rhobeg, rhoend, maxfun=maxfun, f0=f0)
    if res.f is None:
        return surf, None, res
    return PolylineSurface(unpack(res.x)), res.f, res


def refine_bobyqa(best: PolylineSurface, fbest: float, fs, ground, refine: int = 3,
                  max_vertices: int = 33, rhoend: float = 1e-3, maxfun: int = 3000):
    """Vertex doubling with :func:`bobyqa_surface` (10 Dec 2026): as
    :func:`refine_surface`, with BOBYQA in place of the random walk.  Each
    round inserts the segment midpoints and optimises from ``rhobeg`` = 0.2
    of the mean segment length; rounds stop when the vertex count would
    exceed ``max_vertices`` or a round does not lower F."""
    for _ in range(refine):
        P = _midpoints(best.points)
        if len(P) > max_vertices:
            break
        seg = float(np.mean(np.hypot(*np.diff(P, axis=0).T)))
        b2, f2, _r = bobyqa_surface(PolylineSurface(P), fs, ground, 0.2 * seg, rhoend,
                                    maxfun=maxfun, f0=fbest)
        if f2 is None or f2 >= fbest - 1e-9:
            break
        best, fbest = b2, f2
    return best, fbest


def _walk(surf, fs, rng, step0, max_iter, tol, reduction, ground, f0=None):
    best = surf
    fbest = fs(surf) if f0 is None else f0
    if fbest is None:
        return surf, None
    step = step0
    it = 0
    while step > tol * max(1.0, step0) and it < max_iter:
        improved = False
        idx = list(range(1, len(best.points) - 1))
        if ground is not None:
            idx = [0] + idx + [len(best.points) - 1]
        for i in idx:
            it += 1
            P = best.points.copy()
            if i in (0, len(P) - 1):
                x = P[i, 0] + step * (1.0 if rng.random() < 0.5 else -1.0)
                P[i] = (x, float(ground.y_top(np.array([x]))[0]))
            else:
                th = rng.random() * 2 * math.pi
                P[i] = P[i] + step * np.array([math.cos(th), math.sin(th)])
            if np.any(np.diff(P[:, 0]) <= 1e-9):
                continue
            cand = PolylineSurface(P)
            f = fs(cand)
            if f is not None and f < fbest - 1e-9:
                best, fbest, improved = cand, f, True
        if not improved:
            step *= reduction
    return best, fbest
