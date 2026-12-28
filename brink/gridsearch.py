"""Slide-style grid search for the critical circular slip surface.

Reproduces the search described in the Slide verification manual: a regular
grid of slip-circle *centres* (``n_x`` x ``n_y`` points over a given rectangle),
with ``n_radii`` trial radii per centre, for a total of ``n_x * n_y * n_radii``
candidate circles (20 x 20 cells of grid *intervals* => 21 x 21 = 441 centres;
441 x 11 = 4851 surfaces, matching the manual for Verification Problem #1).

Slide does not disclose how the 11 radii per centre are chosen.  Here they are
spread uniformly between the grazing radius (the smallest circle that still
touches the ground surface) and the largest radius for which the arc still
enters and exits the ground inside the modelled domain and clears the domain
base.  This is deterministic, documented, and covers the published critical
surface for VP1.

**Search focus.**  A model may declare focus objects (Slide2 verification
manual, problems #20, #37, #59).  With a focus point, each centre gets the one
circle through that point; with a focus line marked tangent, the one circle
tangent to the line, provided the foot of the perpendicular from the centre
lies on the segment (otherwise that centre contributes no circle for that
line).  The radius increment is then not used.  One circle per centre per focus
object.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .geometry import Circle, Ground, arc_above_base, circle_ground_interval
from .lem import (
    bishop,
    bishop_solve,
    build_slices,
    crack_loads,
    fellenius,
    janbu_corrected,
    morgenstern_price,
    truncate_at_crack,
    in_crack_zone,
    ponded_loads,
)


#: method keys carried in CircleResult.extra
EXTRA_METHODS = ("corps1", "corps2", "lowe_karafiath", "janbu_simpl")


@dataclass
class GridSpec:
    """Rectangular centre grid with ``(nx+1) x (ny+1)`` nodes (``nx`` cells)."""

    x0: float
    x1: float
    y0: float
    y1: float
    nx: int = 20  # grid *intervals* in x
    ny: int = 20  # grid *intervals* in y
    n_radii: int = 11
    n_slices: int = 50
    # Minimum area of the sliding mass (m^2 per m run).  Circles that enclose a
    # thinner sliver than this are rejected: their factor of safety is dominated
    # by slice-discretisation noise and they are not physically meaningful
    # mechanisms.  Commercial codes expose the same filter (OGR Slip2D uses
    # 0.5 m^2 for the ACADS cases; Slide has a "minimum slip surface area").
    min_area: float = 0.5
    #: focus objects: ``FocusPoint`` / ``FocusLine``; empty -> radius increment
    focus: tuple = ()
    #: slope limits as x-ranges: ``()`` (no filter), ``((xa, xb),)`` (one set:
    #: both ends of the arc within it) or ``((xa, xb), (xc, xd))`` (two sets:
    #: one end in each).  See :func:`within_slope_limits`.
    limits: tuple = ()
    #: Slide's Composite Surfaces option (circles below the lower boundary
    #: conform to it; geometry.CompositeSurface); the evaluator builds them
    composite: bool = False
    #: How the radii at a centre are chosen (without focus objects):
    #: ``"slope_surface"`` (default since 30 Nov 2026) -- Slide2 help, Grid
    #: Search: minimum and maximum radius "based on the distances from the
    #: slip center to the slope surface" (the External Boundary between the
    #: Slope Limits; the help's figure: minimum = shortest distance to it,
    #: maximum = distance to its nearer end), ``n_radii`` circles; the range is
    #: trimmed by 5 % at each end as in Slide's output (``slope_surface_radii``;
    #: adopted by the project owner, 30 Nov 2026); with two sets of slope
    #: limits ``two_set_radii``.  ``"model"``: the former
    #: rule, from grazing the ground to the largest circle inside the model.
    radius_rule: str = "slope_surface"

    @property
    def centers(self) -> np.ndarray:
        xs = np.linspace(self.x0, self.x1, self.nx + 1)
        ys = np.linspace(self.y0, self.y1, self.ny + 1)
        return np.array([(x, y) for y in ys for x in xs])


def sliding_area(ground: Ground, circle: Circle, interval: tuple[float, float],
                 n: int = 120) -> float:
    """Area of the mass between the arc and the ground surface, in m^2."""
    x = np.linspace(interval[0], interval[1], n)
    h = ground.y_top(x) - circle.y_lower(x)
    return float(np.trapezoid(np.maximum(0.0, h), x))


def _grazing_radius(ground: Ground, c: np.ndarray) -> float:
    """Distance from the grid centre to the nearest point of the ground surface."""
    pts = ground.surface
    # distance from point to each polyline segment
    best = np.inf
    p = c
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        t = np.dot(p - a, ab) / np.dot(ab, ab)
        t = np.clip(t, 0.0, 1.0)
        d = np.linalg.norm(p - (a + t * ab))
        best = min(best, d)
    # also consider the domain base
    best = min(best, abs(c[1] - ground.base_y))
    return float(best)


@dataclass(frozen=True)
class FocusPoint:
    """Every trial circle passes through ``(x, y)``."""
    x: float
    y: float


@dataclass(frozen=True)
class FocusLine:
    """Every trial circle is tangent to the segment ``a``--``b``."""
    a: tuple[float, float]
    b: tuple[float, float]


def focus_radius(center: np.ndarray, focus) -> float | None:
    """Radius of the circle about ``center`` that satisfies ``focus``."""
    c = np.asarray(center, dtype=float)
    if isinstance(focus, FocusPoint):
        return float(np.hypot(c[0] - focus.x, c[1] - focus.y))
    if isinstance(focus, FocusLine):
        a, b = np.asarray(focus.a, float), np.asarray(focus.b, float)
        ab = b - a
        t = float(np.dot(c - a, ab) / np.dot(ab, ab))
        if t < 0.0 or t > 1.0:
            return None          # tangency point would lie off the segment
        return float(np.linalg.norm(c - (a + t * ab)))
    raise TypeError(f"unknown focus object {focus!r}")


def circle_in_domain(ground: Ground, circle: Circle, on_edge_ok: bool = False,
                     ignore_base: bool = False) -> bool:
    """Arc enters and exits the ground inside [x_min, x_max] and clears the base.

    ``on_edge_ok`` admits an exit exactly on the model's end boundary (to
    round-off): a focus point at a toe that is also the model's corner (#061).
    """
    interval = circle_ground_interval(ground, circle)
    if interval is None:
        return False
    xa, xb = interval
    eps = (-1e-9 * (ground.x_max - ground.x_min)) if on_edge_ok else 1e-6
    if xa < ground.x_min + eps or xb > ground.x_max - eps:
        return False
    if on_edge_ok:
        # An end on the model boundary is admitted only if the arc meets the
        # ground surface there (the corner itself).  The ground interval is
        # clipped to the model, so an arc that runs into the vertical end
        # boundary *below* the surface also ends at x_min / x_max -- its
        # sliding mass is cut off by the boundary, which is not admissible.
        # Until 27 Nov 2026 such circles were admitted (#037-2, #078: minima
        # 30-35 % low on circles leaving the model through its side).
        if cut_by_model_side(ground, circle, interval):
            return False
    # with composite surfaces a circle below the base conforms to it
    return True if ignore_base else arc_above_base(ground, circle, xa, xb)


def cut_by_model_side(ground: Ground, circle: Circle, interval: tuple[float, float]) -> bool:
    """Does the arc run into a vertical side of the model below the ground
    surface at an end of ``interval``?  The sliding mass is then cut off by
    the boundary and its factor of safety is meaningless."""
    tol = 1e-6 * max(1.0, ground.y_max - ground.base_y)
    for x_end, x_bound in zip(interval, (ground.x_min, ground.x_max)):
        if abs(x_end - x_bound) < 1e-6 * (ground.x_max - ground.x_min):
            gap = float(ground.y_top(np.array([x_end]))[0] - circle.y_lower(x_end))
            if gap > tol:
                return True
    return False


def run_within_limits(ground, circle, interval, limits):
    """The run of the arc below the ground to analyse under the Slope Limits:
    ``interval`` (the longest run) if its ends satisfy them, otherwise another
    run of the same circle that does (a circle meeting the ground four times
    has two; #087-1: Slide analyses the wall-to-crest run, x 6.0 to 11.19,
    beside a bench run, 1 Dec 2026), else None."""
    if not limits or within_slope_limits(interval, limits):
        return interval
    from .geometry import circle_ground_runs
    for r in circle_ground_runs(ground, circle):
        if within_slope_limits(r, limits):
            return r
    return None


def within_slope_limits(interval: tuple[float, float], limits: tuple,
                        tol: float = 1e-6) -> bool:
    """Do both ends of the arc lie within the slope limits?

    Slide User's Guide, Quick Start Tutorial, "Slope Limits" (pp. 14--16):
    "All slip surfaces must intersect the External Boundary, within the Slope
    Limits.  If the start and end points of a slip surface are NOT within the
    Slope Limits, then the slip surface is discarded (ie. not analyzed)", and
    two sets of limits "define allowable ranges for slip surface starting and
    ending points".  Which set holds the starting point is not stated, so with
    two sets either assignment is accepted.  The limits are taken as ranges of
    x (the limit points lie on the ground surface).  ``interval`` is the
    arc's intersection with the ground (before any tension-crack truncation);
    ``tol`` is relative to the larger range width.
    """
    if not limits:
        return True
    xa, xb = interval
    rngs = [tuple(sorted(r)) for r in limits]
    eps = tol * max(1.0, max(r[1] - r[0] for r in rngs))

    def inside(x, r):
        return r[0] - eps <= x <= r[1] + eps

    if len(rngs) == 1:
        return inside(xa, rngs[0]) and inside(xb, rngs[0])
    if len(rngs) == 2:
        a, b = rngs
        return (inside(xa, a) and inside(xb, b)) or (inside(xa, b) and inside(xb, a))
    raise ValueError(f"slope limits must be one or two ranges, got {limits!r}")


def _max_valid_radius(ground: Ground, center: np.ndarray, r_lo: float,
                      ignore_base: bool = False) -> float | None:
    """Largest radius for which the circle is valid inside the domain.

    Valid means: the arc enters and exits the ground inside [x_min, x_max] and
    stays above the domain base.  Validity is monotone decreasing in R beyond
    the grazing radius, so a bisection from a large cap works.
    """
    def valid(r: float) -> bool:
        return circle_in_domain(ground, Circle(center[0], center[1], r),
                                ignore_base=ignore_base)

    # find an upper bound that is invalid
    r = r_lo
    cap = r_lo + 1.0
    for _ in range(40):
        if not valid(cap):
            break
        r_lo = cap
        cap *= 1.5
    else:
        return None
    lo, hi = r_lo, cap
    for _ in range(26):
        mid = 0.5 * (lo + hi)
        if valid(mid):
            lo = mid
        else:
            hi = mid
    return lo


@dataclass
class CircleResult:
    center: tuple[float, float]
    radius: float
    n_slices: int
    bishop: float
    fellenius: float
    spencer: float
    gle: float
    janbu: float = float("nan")
    #: SolveStatus value of the Bishop solve on this circle ("converged" if ok)
    bishop_status: str = "converged"
    #: other methods' values (the force-equilibrium methods of rapid-drawdown
    #: models: corps1, corps2, lowe_karafiath; 30 Nov 2026)
    extra: dict = field(default_factory=dict)

    @property
    def valid(self) -> bool:
        return bool(np.isfinite(self.bishop) and self.bishop > 0.0)


def radii_for_center(ground: Ground, center: np.ndarray, n_radii: int,
                     composite: bool = False) -> np.ndarray:
    """``n_radii`` radii uniformly spanning [r_graze, r_max] for this centre.
    With ``composite``, circles below the base are admissible (they conform
    to the lower boundary), so r_max is limited by the model's ends only."""
    r_lo = _grazing_radius(ground, center) * 1.001 + 1e-6
    r_hi = _max_valid_radius(ground, center, r_lo, ignore_base=composite)
    if r_hi is None or r_hi <= r_lo:
        return np.array([])
    return np.linspace(r_lo, r_hi, n_radii)


#: fraction of the [minimum, maximum] radius range left out at each end; read
#: from Slide's solved files (#099_1, #100: at all 441 centres the radii are
#: d_min + (0.05 + 0.9 k/n)(d_max - d_min) to four digits); not in the help
SLOPE_RADIUS_TRIM = 0.05


def slope_surface(ground: Ground, limits: tuple = ()) -> np.ndarray:
    """The "slope surface" of the Slide2 help (Grid Search, Slope Limits): the
    ground between the outermost slope limits (the whole ground without
    limits), as a polyline."""
    S = ground.surface
    if limits:
        xa = min(r[0] for r in limits)
        xb = max(r[1] for r in limits)
    else:
        xa, xb = float(S[0, 0]), float(S[-1, 0])
    inner = S[(S[:, 0] > xa) & (S[:, 0] < xb)]
    ends = np.array([[xa, float(ground.y_top(np.array([xa]))[0])],
                     [xb, float(ground.y_top(np.array([xb]))[0])]])
    return np.vstack([ends[:1], inner, ends[1:]])


def slope_surface_radii(center: np.ndarray, surface: np.ndarray, n_radii: int,
                        trim: float = SLOPE_RADIUS_TRIM) -> np.ndarray:
    """Radii at a centre from its distances to the slope surface (Slide2
    help, Grid Search): ``d_min`` the shortest distance to the polyline,
    ``d_max`` the distance to its nearer end; ``n_radii`` equally spaced
    radii over [d_min, d_max] trimmed by ``trim`` of the range at each end."""
    p = np.asarray(center, dtype=float)
    a, b = surface[:-1], surface[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300),
                0.0, 1.0)
    d_min = float(np.min(np.hypot(*(a + t[:, None] * ab - p).T)))
    d_max = float(min(np.hypot(*(surface[0] - p)), np.hypot(*(surface[-1] - p))))
    if not d_max > d_min:
        return np.array([])
    span = d_max - d_min
    if n_radii == 1:
        return np.array([d_min + 0.5 * span])
    k = np.arange(n_radii)
    return d_min + (trim + (1.0 - 2.0 * trim) * k / (n_radii - 1)) * span


def _polyline_dist(p: np.ndarray, P: np.ndarray) -> float:
    a, b = P[:-1], P[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-300),
                0.0, 1.0)
    return float(np.min(np.hypot(*(a + t[:, None] * ab - p).T)))


def two_set_radii(center: np.ndarray, set1: np.ndarray, set2: np.ndarray,
                  n_radii: int) -> np.ndarray:
    """Radii with TWO sets of slope limits (one circle end in each), read from
    Slide's output (solved #013, all 441 centres; adopted with the slope-
    surface rule, 30 Nov 2026): from the larger of the distances to the two
    parts of the slope surface (the smallest circle reaching both) to the
    smaller of their far-end distances (the largest circle ending within
    both), ``n_radii`` equally spaced, no trim; an empty range gives the one
    circle at the lower bound."""
    p = np.asarray(center, dtype=float)
    d_lo = max(_polyline_dist(p, set1), _polyline_dist(p, set2))
    d_hi = min(float(np.max(np.hypot(*(set1 - p).T))), float(np.max(np.hypot(*(set2 - p).T))))
    if not d_hi > d_lo:
        return np.array([d_lo])
    return np.linspace(d_lo, d_hi, n_radii)


def focus_radii_for_center(ground: Ground, center: np.ndarray, focus: tuple) -> np.ndarray:
    """One radius per focus object; circles leaving the domain are dropped."""
    out = []
    for f in focus:
        r = focus_radius(center, f)
        if r is None or r <= 0.0:
            continue
        if circle_in_domain(ground, Circle(float(center[0]), float(center[1]), r),
                            on_edge_ok=True):
            out.append(r)
    return np.array(out)


def evaluate_circle(
    ground: Ground,
    circle: Circle,
    n_slices: int,
    methods: tuple[str, ...] = ("bishop", "fellenius", "spencer", "gle", "janbu"),
    interval: tuple[float, float] | None = None,
    align_boundaries: bool = True,
) -> dict[str, float]:
    """FoS of one circle for the requested methods (nan if not computable).

    If ``ground.crack_depth`` is set, the arc is truncated at the tension
    crack and the water load on the crack face is applied to every method.
    """
    if interval is None:
        interval = circle_ground_interval(ground, circle)
        if interval is None:
            return {m: float("nan") for m in methods}
        interval, crack = truncate_at_crack(ground, circle, interval)
    else:
        interval, crack = truncate_at_crack(ground, circle, interval)
    if in_crack_zone(ground, circle, interval):
        return {**{m: float("nan") for m in methods}, "bishop_status": "inside_crack_zone"}
    loads = list(crack_loads(ground, crack)) if crack else []
    sl = build_slices(ground, circle, n_slices=n_slices, interval=interval,
                      align_boundaries=align_boundaries)
    out = {}
    if sl is None:
        return {**{m: float("nan") for m in methods}, "bishop_status": "no_slices"}
    loads = (loads + ponded_loads(ground, sl, circle)) or None
    from .lem import DRIVING_MIN, driving_term
    if abs(driving_term(sl, circle, loads=loads)) < DRIVING_MIN:
        # Slide's check -108 (lem.DRIVING_MIN; 16 Dec 2026)
        return {**{m: float("nan") for m in methods}, "bishop_status": "driving_below_limit"}
    if "fellenius" in methods:
        out["fellenius"] = fellenius(sl, loads=loads, circle=circle)
    f_bishop = np.nan
    if "bishop" in methods or "spencer" in methods or "gle" in methods:
        sol = bishop_solve(sl, loads=loads, circle=circle)
        f_bishop = sol.F
        out["bishop_status"] = sol.status.value
    if "bishop" in methods:
        out["bishop"] = f_bishop
    seed = f_bishop if np.isfinite(f_bishop) else None
    if "spencer" in methods:
        out["spencer"] = morgenstern_price(sl, f_kind="constant", f_seed=seed, loads=loads, circle=circle)
    if "gle" in methods:
        out["gle"] = morgenstern_price(sl, f_kind="half_sine", f_seed=seed, loads=loads, circle=circle)
    if "janbu" in methods:
        out["janbu"] = janbu_corrected(sl, circle, loads=loads)[0]
    return out


@dataclass
class GridSearchResult:
    spec: GridSpec
    records: list[CircleResult] = field(default_factory=list)
    n_attempted: int = 0
    n_valid: int = 0
    n_slivers: int = 0
    #: circles discarded because an end lies outside the slope limits
    n_outside_limits: int = 0
    #: circles discarded because they leave the model through its side
    #: boundary below the ground surface (circle_in_domain)
    n_outside_model: int = 0
    elapsed_s: float = 0.0

    def best(self, method: str):
        best = None
        for rec in self.records:
            v = getattr(rec, method) if hasattr(rec, method) and method != "extra"                 else rec.extra.get(method, float("nan"))
            # a non-finite or non-positive value is a failed analysis of that
            # circle, never a candidate for the minimum
            if not np.isfinite(v) or v <= 0.0:
                continue
            if best is None or v < best[1]:
                best = (rec, v)
        return best

    def status_counts(self) -> dict[str, int]:
        """How many evaluated circles ended in each Bishop solver status."""
        counts: dict[str, int] = {}
        for rec in self.records:
            counts[rec.bishop_status] = counts.get(rec.bishop_status, 0) + 1
        return counts


def grid_search(
    ground: Ground,
    spec: GridSpec,
    methods: tuple[str, ...] = ("bishop", "fellenius", "spencer", "gle", "janbu"),
    progress: Callable[[int, int], None] | None = None,
    align_boundaries: bool = True,
    evaluator: Callable[[Circle, tuple[float, float]], dict | None] | None = None,
) -> GridSearchResult:
    """Evaluate every trial circle of ``spec`` and keep the records.

    ``evaluator(circle, interval)``, if given, replaces :func:`evaluate_circle`.
    A caller whose problem has loads, supports or a seismic coefficient must
    pass the same evaluation it uses for the reported value; otherwise the
    search minimises a different problem from the one reported.  It returns a
    dict with method values and a ``"status"`` dict of SolveStatus values (or
    ``None`` when the circle yields no slices).
    """
    result = GridSearchResult(spec=spec)
    t0 = time.time()
    centers = spec.centers
    surf = sets = None
    if spec.radius_rule == "slope_surface":
        if len(spec.limits) == 2:
            sets = [slope_surface(ground, (lim,)) for lim in spec.limits]
        else:
            surf = slope_surface(ground, spec.limits)
    for i, center in enumerate(centers):
        if spec.focus:
            radii = focus_radii_for_center(ground, center, spec.focus)
        elif sets is not None:
            radii = two_set_radii(center, sets[0], sets[1], spec.n_radii)
        elif surf is not None:
            radii = slope_surface_radii(center, surf, spec.n_radii)
        else:
            radii = radii_for_center(ground, center, spec.n_radii, composite=spec.composite)
        for r in radii:
            result.n_attempted += 1
            circle = Circle(float(center[0]), float(center[1]), float(r))
            interval = circle_ground_interval(ground, circle)
            if interval is None:
                continue
            # A circle that runs into the model's vertical side below the
            # ground has its sliding mass cut off by the boundary: not a
            # mechanism.  Until 1 Dec 2026 only radii_for_center applied this
            # check; the slope-surface radius rules (one and two sets of
            # limits) did not, and #052-3 (two sets) reported a circle leaving
            # the model 6 m below the ground at x = -20 (Bishop 1.657 against
            # 1.804).
            if not circle_in_domain(ground, circle, on_edge_ok=True, ignore_base=True):
                result.n_outside_model += 1
                continue
            if spec.limits:
                interval = run_within_limits(ground, circle, interval, spec.limits)
                if interval is None:
                    result.n_outside_limits += 1
                    continue
            if not spec.composite and not arc_above_base(ground, circle, *interval):
                continue
            if spec.min_area > 0.0 and sliding_area(ground, circle, interval) < spec.min_area:
                result.n_slivers += 1
                continue
            if evaluator is not None:
                vals = evaluator(circle, interval) or {"bishop_status": "no_slices"}
                vals = {**{k: (v if v is not None else float("nan"))
                           for k, v in vals.items() if k in methods},
                        "bishop_status": (vals.get("status") or {}).get(
                            "bishop", vals.get("bishop_status", "not_evaluated"))}
            else:
                vals = evaluate_circle(ground, circle, spec.n_slices, methods,
                                       interval=interval,
                                       align_boundaries=align_boundaries)
            rec = CircleResult(
                center=(float(center[0]), float(center[1])),
                radius=float(r),
                n_slices=spec.n_slices,
                bishop=vals.get("bishop", float("nan")),
                fellenius=vals.get("fellenius", float("nan")),
                spencer=vals.get("spencer", float("nan")),
                gle=vals.get("gle", float("nan")),
                janbu=vals.get("janbu", float("nan")),
                bishop_status=vals.get("bishop_status", "not_evaluated"),
                extra={k: v for k, v in vals.items() if k in EXTRA_METHODS},
            )
            result.records.append(rec)
            if rec.valid:
                result.n_valid += 1
        if progress is not None:
            progress(i + 1, len(centers))
    result.elapsed_s = time.time() - t0
    return result
