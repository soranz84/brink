"""Slope Search: random circular surfaces from points on the slope.

Slide2 help, "Slope Search" (read 1 Dec 2026): "The Slope Limits are used to
randomly generate TWO points on the slope which define the starting and
ending points of the slip surface"; "In order to define a slip circle, THREE
points are needed.  The third point for each slip circle is generated using
the Initial Angle at Toe."  The help also says the method is "very similar"
to the Path Search, whose documented rules are used where the Slope Search
page is silent:

* the toe-side point is random on the slope in the range of the Slope Limits
  nearest the toe (one set of limits: its half nearest the toe; two sets: the
  set nearest the toe);
* the Initial Angle at Toe is random between 45 degrees below the horizontal
  and (beta - 5) degrees, beta the slope angle at the toe-side point.

Project choices (not documented; recorded here and in the report):

* points are uniform in length along the ground surface (the help says
  "points on the slope"); Slide's #072 case 1(b) surfaces put the toe-side
  point in the toe half by length, as above;
* the second point is uniform along the slope from the toe-side point to the
  far end of the limits (two sets: within the other set);
* "generated using the Initial Angle at Toe" is read as: the circle through
  both points whose tangent at the toe-side point has that angle (two points
  and a tangent fix a circle).  Circles curving the wrong way (centre below
  the tangent) are discarded.

The number of surfaces is the model's ``samples`` (three-point search
section).  The generator is seeded (fixed seed), so a run is reproducible.
The result is a :class:`GridSearchResult`, so the batch treats it exactly as
a grid search (per-method minima, Spencer/GLE screening).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from .geometry import Circle, arc_above_base, circle_ground_interval
from .gridsearch import CircleResult, GridSearchResult, circle_in_domain, run_within_limits


@dataclass
class SlopeSearchSpec:
    samples: int
    limits: tuple               # x-ranges, as GridSpec.limits
    n_slices: int
    toe_left: bool
    seed: int = 20261201


def read_slope_search(model, limits: tuple, ground, n_slices: int) -> SlopeSearchSpec:
    kv = {}
    for line in model.raw_sections.get("threepoint search", []):
        if ":" in line:
            k, v = line.split(":", 1)
            kv[k.strip()] = v.strip()
    xs = ground.surface[:, 0]
    lim = limits or ((float(xs[0]), float(xs[-1])),)
    lo_x, hi_x = min(r[0] for r in lim), max(r[1] for r in lim)
    toe_left = float(ground.y_top(np.array([lo_x]))[0]) < float(ground.y_top(np.array([hi_x]))[0])
    return SlopeSearchSpec(samples=int(float(kv.get("samples", 5000))), limits=tuple(lim),
                           n_slices=n_slices, toe_left=toe_left)


class _Arc:
    """Ground surface parametrised by length."""

    def __init__(self, ground):
        S = ground.surface
        self.S = S
        self.cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(S, axis=0).T))])

    def s_of_x(self, x: float) -> float:
        # on a vertical step the length is ambiguous; take the lower end
        return float(np.interp(x, self.S[:, 0], self.cum))

    def point(self, s: float) -> np.ndarray:
        return np.array([np.interp(s, self.cum, self.S[:, 0]),
                         np.interp(s, self.cum, self.S[:, 1])])


def _ranges(spec: SlopeSearchSpec, arc: _Arc):
    """(toe range, far range) as length intervals along the ground."""
    rngs = [tuple(sorted((arc.s_of_x(a), arc.s_of_x(b)))) for a, b in spec.limits]
    if len(rngs) == 1:
        a, b = rngs[0]
        m = 0.5 * (a + b)
        return ((a, m), (a, b)) if spec.toe_left else ((m, b), (a, b))
    near = min(rngs, key=lambda r: r[0]) if spec.toe_left else max(rngs, key=lambda r: r[1])
    far = rngs[1] if near is rngs[0] else rngs[0]
    return near, far


def circle_from_toe(T: np.ndarray, angle_deg: float, U: np.ndarray, toe_left: bool):
    """Circle through T and U with tangent at T at ``angle_deg`` above the
    horizontal, heading from the toe into the slope; None if it curves the
    wrong way or is degenerate."""
    s = 1.0 if toe_left else -1.0
    a = math.radians(angle_deg)
    d = np.array([s * math.cos(a), math.sin(a)])
    n = np.array([-d[1], d[0]])
    if n[1] < 0.0:
        n = -n                              # normal toward the centre: upward
    w = U - T
    den = 2.0 * float(n @ w)
    if den <= 1e-12:
        return None
    r = float(w @ w) / den
    c = T + r * n
    return Circle(float(c[0]), float(c[1]), r)


def slope_search(ground, spec: SlopeSearchSpec, methods=("bishop",), evaluator=None,
                 progress=None) -> GridSearchResult:
    from .pathsearch import _slope_angle
    t0 = time.time()
    rng = np.random.default_rng(spec.seed)
    arc = _Arc(ground)
    near, far = _ranges(spec, arc)
    res = GridSearchResult(spec=spec)
    for k in range(spec.samples):
        res.n_attempted += 1
        sT = near[0] + rng.random() * (near[1] - near[0])
        T = arc.point(sT)
        if len(spec.limits) == 1:
            lo, hi = (sT, far[1]) if spec.toe_left else (far[0], sT)
        else:
            lo, hi = far
        sU = lo + rng.random() * (hi - lo)
        U = arc.point(sU)
        beta = _slope_angle(ground, float(T[0]), spec.toe_left)
        ang = -45.0 + rng.random() * ((beta - 5.0) + 45.0)
        if abs(sU - sT) < 1e-9:
            continue
        c = circle_from_toe(T, ang, U, spec.toe_left)
        if c is None:
            continue
        iv = circle_ground_interval(ground, c)
        if iv is None:
            continue
        if not circle_in_domain(ground, c, on_edge_ok=True, ignore_base=True):
            res.n_outside_model += 1
            continue
        if spec.limits:
            iv = run_within_limits(ground, c, iv, spec.limits)
            if iv is None:
                res.n_outside_limits += 1
                continue
        if not arc_above_base(ground, c, *iv):       # as the grid search
            continue
        vals = evaluator(c, iv) or {}
        rec = CircleResult(
            center=(c.xc, c.yc), radius=c.R, n_slices=spec.n_slices,
            bishop=_f(vals.get("bishop")), fellenius=_f(vals.get("fellenius")),
            spencer=_f(vals.get("spencer")), gle=_f(vals.get("gle")),
            janbu=_f(vals.get("janbu")),
            bishop_status=(vals.get("status") or {}).get("bishop", "not_evaluated"),
            extra={m: _f(vals.get(m)) for m in ("corps1", "corps2", "lowe_karafiath",
                                                "janbu_simpl")
                   if m in vals})
        res.records.append(rec)
        if rec.valid:
            res.n_valid += 1
        if progress is not None and (k + 1) % 500 == 0:
            progress(k + 1, spec.samples)
    res.elapsed_s = time.time() - t0
    return res


def _f(v) -> float:
    return float(v) if v is not None else float("nan")
