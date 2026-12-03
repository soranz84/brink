"""Auto Refine search for circular slip surfaces.

Implements the search as Rocscience documents it for Slide2 (online help,
"Auto Refine Search" for circular surfaces, read 28 Nov 2026; the program
itself was not consulted):

1. The ground surface between the Slope Limits is divided into
   ``divisions`` parts of equal length, measured ALONG the surface polyline.
2. For each pair of divisions, a line joins their midpoints.  Circles are
   generated through both midpoints, with the tangent at the upper midpoint
   ranging from the direction of that line (minimum angle) to vertical
   (maximum angle), divided equally into ``circles_per_division`` angles,
   with "a small offset" from both ends (help figure: the fan of tangents is
   drawn at the upper point B, between the chord to A and the vertical).
3. The safety factors of these circles are computed and an average safety
   factor is recorded for each division.  That is one iteration.
4. The ``percent_kept`` divisions with the lowest average are kept; together
   they form a new slope polyline, and steps 1-3 repeat for ``iterations``
   iterations.  No convergence criterion: all iterations always run.

Circles per iteration: y * x (x - 1) / 2; total z times that (defaults
10, 10, 10: 4500 circles).

Interpretations where the help is silent (assumptions, stated in reports):

* The "small offset": the angles are the midpoints of ``circles_per_division``
  equal sub-intervals of the angular range.
* A division's average safety factor is the mean over the admissible
  circles that have that division as one of their two ends; a division with
  no admissible circle ranks last.
* The kept divisions, when not adjacent, are joined in their order along
  the slope; the next iteration divides their combined length.
* Several analysis methods: the refinement is run separately for each
  method, ranking divisions by that method's safety factors, so each method
  gets its own global minimum (as Slide reports one per method).

The global minimum of a method is the lowest admissible safety factor over
all circles generated for it in all iterations.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .geometry import Circle, Ground


@dataclass(frozen=True)
class AutoRefineSpec:
    x_left: float                 # slope limits (x coordinates on the ground surface)
    x_right: float
    divisions: int = 10
    circles_per_division: int = 10
    iterations: int = 10
    percent_kept: float = 50.0
    #: two (or more) sets of slope limits, each a pair of limit points
    #: ((x, y), (x, y)) on the ground surface; None: one set, (x_left,
    #: x_right).  See :func:`_auto_refine_sets`.
    sets: tuple | None = None

    def n_circles(self) -> int:
        x, y, z = self.divisions, self.circles_per_division, self.iterations
        return z * y * x * (x - 1) // 2


class _Surface:
    """Arc-length parametrisation of the ground surface polyline."""

    def __init__(self, ground: Ground):
        pts = np.asarray(ground.surface, dtype=float)
        seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        self.pts = pts
        self.s = np.concatenate([[0.0], np.cumsum(seg)])

    def s_of_x(self, x: float) -> float:
        return float(np.interp(x, self.pts[:, 0], self.s))

    def s_of_point(self, x: float, y: float) -> float:
        """Arc length of the surface point nearest (x, y): unlike
        :meth:`s_of_x` it tells the foot from the top of a vertical step
        (#087-1: a slope limit at the top of a wall, (8.4, 15))."""
        p = np.array([x, y], dtype=float)
        best, s_best = np.inf, 0.0
        for k in range(len(self.pts) - 1):
            a, b = self.pts[k], self.pts[k + 1]
            ab = b - a
            t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-300), 0.0, 1.0))
            d = float(np.hypot(*(p - (a + t * ab))))
            if d < best:
                best, s_best = d, float(self.s[k] + t * (self.s[k + 1] - self.s[k]))
        return s_best

    def point(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.s, self.pts[:, 0]),
                         np.interp(s, self.s, self.pts[:, 1])])


def _divide(pieces: list[tuple[float, float]], n: int) -> list[list[tuple[float, float]]]:
    """Split a list of arc-length intervals (in order, possibly with gaps)
    into n divisions of equal total length; each division is a list of
    sub-intervals (it can straddle a gap)."""
    total = sum(b - a for a, b in pieces)
    step = total / n
    out: list[list[tuple[float, float]]] = [[] for _ in range(n)]
    # walk the pieces, cutting at multiples of step of the cumulative length
    acc = 0.0
    for a, b in pieces:
        s = a
        while s < b - 1e-12:
            k = min(int((acc + 1e-12) // step), n - 1)
            room = (k + 1) * step - acc
            e = min(b, s + room) if k < n - 1 else b
            out[k].append((s, e))
            acc += e - s
            s = e
    return out


def _midpoint(div: list[tuple[float, float]]) -> float:
    """Arc-length position at half the division's length."""
    half = 0.5 * sum(b - a for a, b in div)
    for a, b in div:
        if half <= b - a + 1e-12:
            return a + half
        half -= b - a
    return div[-1][1]


def _merge(divs: list[list[tuple[float, float]]]) -> list[tuple[float, float]]:
    iv = sorted(p for d in divs for p in d)
    out: list[tuple[float, float]] = []
    for a, b in iv:
        if out and a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


#: Offset of the first and last tangent angle from the ends of the angular
#: range, as a fraction of the range.  The help: the range "is divided
#: equally according to the number of Circles Per Division.  A small offset
#: is actually used from the MINIMUM and MAXIMUM angles, so that valid
#: circles are generated" (the exact ends give a circle of infinite radius
#: and one tangent to the vertical).  Its size is not documented.
END_OFFSET = 0.01

#: How the tangent angles divide the range between the chord (0) and the
#: vertical (1).  Evidence: the critical circles printed in the verification
#: manual's figures lie at exactly 0.9000 (#074), 0.7000 (#082) and 0.4000
#: (#075) of that range: k/n with n = 10.  Which end carries the offset is
#: not determined by them.  Other values ("ends", the default before this
#: evidence) keep the earlier readings for comparison.
ANGLE_RULE = "k/n, k=1..n exact"


def circles_for_pair(A: np.ndarray, B: np.ndarray, n: int,
                     end_offset: float | None = None) -> list[Circle]:
    """Circles through A and B whose tangent at the upper point sweeps from
    the chord direction to vertical (downward): n angles dividing the range
    equally, ends included, the two ends moved inwards by ``end_offset``
    (fraction of the range).  ``end_offset=None`` uses END_OFFSET; a negative
    value selects the midpoints of n equal sub-intervals instead (the first
    reading tried, 28 Nov 2026)."""
    eo = END_OFFSET if end_offset is None else end_offset
    if A[1] > B[1]:
        A, B = B, A                       # B is the upper point
    u = A - B
    L = float(np.hypot(*u))
    if L <= 1e-9:
        return []
    th_u = math.atan2(u[1], u[0])         # direction from B to A
    th_d = -math.pi / 2.0                 # vertical, downward
    d_th = th_d - th_u
    if d_th > math.pi:
        d_th -= 2 * math.pi
    elif d_th < -math.pi:
        d_th += 2 * math.pi
    out = []
    if ANGLE_RULE == "k/n, k=1..n exact":
        # Slide's solved models (#014, #074 and two runs with 4 divisions,
        # 2 circles, 3 iterations; 30 Nov 2026): every listed circle is at
        # k/n for k = 1..n, the last one exactly at the vertical; none at 0
        fr = [k / n for k in range(1, n + 1)]
    elif ANGLE_RULE == "k/n, k=0..n-1":
        fr = [k / n if k else eo for k in range(n)]
    elif ANGLE_RULE == "k/n, k=1..n":
        fr = [k / n if k < n else 1.0 - eo for k in range(1, n + 1)]
    elif eo < 0 or n == 1:
        fr = [(k + 0.5) / n for k in range(n)]
    else:
        fr = [eo + (1.0 - 2.0 * eo) * k / (n - 1) for k in range(n)]
    for f in fr:
        th = th_u + f * d_th
        t = np.array([math.cos(th), math.sin(th)])
        nrm = np.array([-t[1], t[0]])
        den = 2.0 * float(np.dot(nrm, B - A))
        if abs(den) <= 1e-12:
            continue
        s = -L * L / den                  # centre = B + s * nrm, |centre - A| = |s|
        c = B + s * nrm
        out.append(Circle(float(c[0]), float(c[1]), abs(s)))
    return out


@dataclass
class AutoRefineRecord:
    circle: Circle
    iteration: int
    values: dict                          # method -> F or None


@dataclass
class AutoRefineResult:
    spec: AutoRefineSpec
    method: str
    records: list[AutoRefineRecord] = field(default_factory=list)

    def best(self) -> Optional[tuple[Circle, float]]:
        ok = [(r.circle, r.values.get(self.method)) for r in self.records
              if _ok(r.values.get(self.method))]
        return min(ok, key=lambda t: t[1]) if ok else None


def _ok(f) -> bool:
    return f is not None and np.isfinite(f) and f > 0


def admissible_circle(ground: Ground, c: Circle, min_area: float = 0.5) -> bool:
    """The trial-surface admission of the grid search, plus the model's side
    boundaries: the arc must enter and leave through the ground surface inside
    the model, clear the model base, and cut a sliding mass of at least
    ``min_area`` (the grid search's sliver filter).  The grid search limits
    its radii per centre so that circles cannot leave through the sides; an
    Auto Refine circle is fixed by two surface points and a tangent, so it
    needs the explicit check (first test on #082: without it, the minimum
    was a circle running out below the base and through the right boundary,
    Bishop 0.76 against the published 1.533)."""
    from .geometry import circle_ground_interval
    from .gridsearch import circle_in_domain, sliding_area
    if not circle_in_domain(ground, c, on_edge_ok=True):
        return False
    iv = circle_ground_interval(ground, c)
    return iv is not None and (min_area <= 0.0 or sliding_area(ground, c, iv) >= min_area)


#: How a division is ranked from the safety factors of the circles that end
#: in it.  The help says "average"; Slide's solved models select the
#: divisions with the lowest MINIMUM in 5 of 6 refinement steps checked (the
#: sixth, a tie of two divisions on one circle, fits the mean), and the mean
#: in 2 of 6 (30 Nov 2026; adopted by the project owner).
RANK = "min"


def auto_refine(ground: Ground, spec: AutoRefineSpec, method: str,
                evaluator: Callable[[Circle], Optional[dict]],
                min_area: float = 0.5) -> AutoRefineResult:
    """Run the Auto Refine search, ranking divisions by ``method``.
    ``evaluator(circle)`` returns a dict of safety factors (None if the circle
    is not a valid trial surface).  Circles that fail
    :func:`admissible_circle` are recorded with no values (they count as
    generated, as in Slide's circle count, but carry no safety factor)."""
    if spec.sets is not None and len(spec.sets) > 1:
        return _auto_refine_sets(ground, spec, method, evaluator, min_area)
    surf = _Surface(ground)
    xa, xb = sorted((spec.x_left, spec.x_right))
    pieces = [(surf.s_of_x(xa), surf.s_of_x(xb))]
    res = AutoRefineResult(spec, method)
    n = spec.divisions
    keep = max(1, int(round(n * spec.percent_kept / 100.0)))
    for it in range(spec.iterations):
        divs = _divide(pieces, n)
        mids = [surf.point(_midpoint(d)) for d in divs]
        sums = np.zeros(n)
        cnts = np.zeros(n, dtype=int)
        mins = np.full(n, np.inf)
        for i in range(n):
            for j in range(i + 1, n):
                # Failure direction: the mass slides away from the upper end B
                # (slide_sign +1: towards +x, so B must lie left of A).  A pair
                # whose upper point is on the downhill side describes sliding
                # against the model's failure direction; Slide analyses only
                # its declared direction, so such circles carry no safety
                # factor.  (Until this check, #074 -- an embankment whose slope
                # limits span both faces -- averaged in wrong-direction circles
                # with near-zero driving moment, Bishop up to 1e17, and the
                # refinement left the critical face.)
                P, Q = mids[i], mids[j]
                up, lo = (P, Q) if P[1] >= Q[1] else (Q, P)
                same_dir = ground.slide_sign * (lo[0] - up[0]) > 0
                for c in circles_for_pair(P, Q, spec.circles_per_division):
                    v = (evaluator(c) or {}) if same_dir and \
                        admissible_circle(ground, c, min_area) else {}
                    res.records.append(AutoRefineRecord(c, it, v))
                    f = v.get(method)
                    if _ok(f):
                        sums[i] += f; cnts[i] += 1
                        sums[j] += f; cnts[j] += 1
                        mins[i] = min(mins[i], f); mins[j] = min(mins[j], f)
        key = mins if RANK == "min" else np.where(cnts > 0, sums / np.maximum(cnts, 1), np.inf)
        order = np.argsort(key, kind="stable")[:keep]
        pieces = _merge([divs[k] for k in sorted(order)])
    return res


def _allocate(lengths: list[float], n: int) -> list[int]:
    """Divisions per set: ``floor(n L_k / L)`` for every set but the last, at
    least one each; the last set takes the rest.  OBSERVED, not documented:
    Slide's #087-1 and #092-1 (sets of 9.5 and 15.6 along the surface, 10
    divisions) put 3 and 7 (1 Dec 2026).  Rounding by horizontal extent
    (6.5, 15.6) gives the same split; the two readings are not separated by
    these files."""
    L = sum(lengths)
    out = [max(1, int(math.floor(n * l / L))) if L > 0 else 1 for l in lengths[:-1]]
    out.append(max(1, n - sum(out)))
    return out


def _auto_refine_sets(ground: Ground, spec: AutoRefineSpec, method: str,
                      evaluator: Callable[[Circle], Optional[dict]],
                      min_area: float = 0.5) -> AutoRefineResult:
    """Auto Refine with two sets of Slope Limits.  The help documents the
    search for one set only; this follows Slide's solved #087-1 and #092-1
    (1 Dec 2026; adopted by the project owner as an OBSERVED rule):

    * the divisions are laid over each set separately (equal length along the
      surface within a set), split between the sets by :func:`_allocate`;
    * circles are generated only for pairs of divisions in different sets
      (Slide generates all pairs, but a circle between two divisions of the
      same set fails the two-set Slope Limits rule and is not analysed);
    * divisions are ranked by their minimum safety factor (as for one set)
      and ``percent_kept`` of them are kept.

    Project choices where the solved files are not reproduced: in later
    iterations each set's kept divisions are divided again by length, the
    sets sharing the divisions by :func:`_allocate` (Slide re-split the five
    kept divisions of #087-1 into 3, 3, 2, 1, 1, a pattern also seen in the
    one-set #014, not derived); if a set loses all its divisions, its best
    one is kept in place of the worst kept division, so that cross-set pairs
    remain.  Every circle must also have one end in each set
    (``gridsearch.within_slope_limits``)."""
    from .geometry import circle_ground_interval
    from .gridsearch import run_within_limits
    surf = _Surface(ground)
    sets = [tuple(sorted((pa[0], pb[0]))) for pa, pb in spec.sets]    # x-ranges
    pieces = [[tuple(sorted((surf.s_of_point(*pa), surf.s_of_point(*pb))))]
              for pa, pb in spec.sets]
    res = AutoRefineResult(spec, method)
    n = spec.divisions
    keep = max(len(pieces), int(round(n * spec.percent_kept / 100.0)))
    for it in range(spec.iterations):
        counts = _allocate([sum(b - a for a, b in p) for p in pieces], n)
        divs, owner = [], []
        for k, (p, m) in enumerate(zip(pieces, counts)):
            for d in _divide(p, m):
                divs.append(d)
                owner.append(k)
        nd = len(divs)
        mids = [surf.point(_midpoint(d)) for d in divs]
        mins = np.full(nd, np.inf)
        for i in range(nd):
            for j in range(i + 1, nd):
                if owner[i] == owner[j]:
                    continue
                P, Q = mids[i], mids[j]
                up, lo = (P, Q) if P[1] >= Q[1] else (Q, P)
                same_dir = ground.slide_sign * (lo[0] - up[0]) > 0
                for c in circles_for_pair(P, Q, spec.circles_per_division):
                    v = {}
                    if same_dir and admissible_circle(ground, c, min_area):
                        iv = circle_ground_interval(ground, c)
                        if iv is not None and run_within_limits(ground, c, iv, sets) is not None:
                            v = evaluator(c) or {}
                    res.records.append(AutoRefineRecord(c, it, v))
                    f = v.get(method)
                    if _ok(f):
                        mins[i] = min(mins[i], f)
                        mins[j] = min(mins[j], f)
        order = list(np.argsort(mins, kind="stable")[:keep])
        for k in range(len(pieces)):
            if not any(owner[i] == k for i in order):
                best = min((i for i in range(nd) if owner[i] == k), key=lambda i: mins[i])
                order[-1] = best
                order.sort(key=lambda i: mins[i])
        pieces = [_merge([divs[i] for i in sorted(order) if owner[i] == k])
                  for k in range(len(pieces))]
    return res
