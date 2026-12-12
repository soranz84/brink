"""Block search for non-circular slip surfaces.

Slide2 help, "Block Search", "Block Search Objects", "Block Search Polyline"
(rocscience.com/help/slide2, read 29 Nov 2026):

* each window yields one random vertex inside it, each line one random vertex
  on it, each point exactly that point; a polyline yields TWO random points
  along it and the surface follows the polyline between them;
* the vertices are sorted by x and joined; from the leftmost and rightmost
  vertices the surface is projected up to the ground at the Left and Right
  Projection Angles (degrees counter-clockwise from +x; a random angle in
  [start, end] when a range is given);
* a surface must meet the ground within the Slope Limits; with "Convex
  Surfaces Only", a non-convex surface is discarded;
* the number of surfaces is the model's.

The random numbers are this project's own (numpy, fixed seed): the search is
reproducible, but it does not reproduce Slide's sequence of surfaces.  Its
minimum is therefore checked for convergence with the number of surfaces,
not expected to equal Slide's to the last digit.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

from .geometry import PolylineSurface


@dataclass
class BlockObject:
    kind: str                      # window | line | point | polyline
    pts: np.ndarray
    left_mode: str = "poly_random"
    right_mode: str = "poly_random"
    group: int = 1                 # Group ID (Multiple Groups)


@dataclass
class BlockSearchSpec:
    samples: int
    left: tuple[float, float]      # projection angle range, degrees CCW from +x
    right: tuple[float, float]
    convex: bool
    optimize: bool
    objects: list[BlockObject] = field(default_factory=list)
    #: Slide2 help, Block Search Polyline, Multiple Groups: "the Block Search
    #: will be carried out independently for EACH GROUP of Block Search
    #: objects" and "The total number of surfaces specified for the Block
    #: Search is divided equally among the number of groups" (9 Dec 2026):
    #: :func:`generate` takes the groups in turn.
    multiple_groups: bool = False
    _turn: int = 0

    def groups(self) -> list[list[BlockObject]]:
        if not self.multiple_groups:
            return [self.objects]
        ids = sorted({o.group for o in self.objects})
        return [[o for o in self.objects if o.group == g] for g in ids]


def read_block_search(model) -> BlockSearchSpec | None:
    """The model's ``block search`` section, or None without objects."""
    lines = [l.strip() for l in model.raw_sections.get("block search", []) if l.strip()]
    kv: dict[str, str] = {}
    objs: list[BlockObject] = []
    cur = None
    for l in lines:
        m = re.match(r"type:\s*(\w+)", l)
        if m:
            g = re.search(r"group_id:\s*(-?\d+)", l)
            cur = BlockObject(m.group(1).lower(), np.zeros((0, 2)),
                              group=int(g.group(1)) if g else 1)
            objs.append(cur)
            continue
        m = re.match(r"\d+\s+x:\s*([-\d.eE+]+)\s+y:\s*([-\d.eE+]+)", l)
        if m and cur is not None:
            cur.pts = np.vstack([cur.pts, [float(m.group(1)), float(m.group(2))]])
            continue
        if ":" in l:
            k, v = l.split(":", 1)
            k, v = k.strip(), v.strip()
            if cur is not None and k == "left_point":
                cur.left_mode = v
            elif cur is not None and k == "right_point":
                cur.right_mode = v
            elif cur is None:
                kv[k] = v
    if not objs:
        return None
    f = lambda k, d: float(kv.get(k, d))  # noqa: E731
    return BlockSearchSpec(
        samples=int(f("samples", 5000)),
        left=(f("leftstart", 135.0), f("leftend", 135.0)),
        right=(f("rightstart", 45.0), f("rightend", 45.0)),
        convex=kv.get("convex", "0") == "1",
        optimize=kv.get("optimize", "0") == "1",
        objects=objs,
        multiple_groups=kv.get("multiple_groups", "0") == "1")


def _point_on_polyline(pts: np.ndarray, s: float) -> tuple[np.ndarray, int]:
    """Point at arc-length fraction s in [0, 1] and the index of its segment."""
    seg = np.hypot(*np.diff(pts, axis=0).T)
    L = np.concatenate([[0.0], np.cumsum(seg)])
    t = s * L[-1]
    i = int(np.clip(np.searchsorted(L, t, side="right") - 1, 0, len(seg) - 1))
    u = 0.0 if seg[i] == 0 else (t - L[i]) / seg[i]
    return pts[i] + u * (pts[i + 1] - pts[i]), i


def _polyline_part(obj: BlockObject, rng) -> np.ndarray:
    """Two random points on a block-search polyline and the polyline between
    them (help: Any Line Segment / Left or Right Line Segment / End Point)."""
    P = obj.pts[np.argsort(obj.pts[:, 0], kind="stable")]
    nseg = len(P) - 1

    def pick(mode, side):
        if mode in ("poly_left_end", "left_end") or (mode.endswith("end") and side == "L"):
            return P[0].copy(), 0
        if mode in ("poly_right_end", "right_end") or (mode.endswith("end") and side == "R"):
            return P[-1].copy(), nseg - 1
        if "left_seg" in mode or mode == "poly_left":
            u = rng.random()
            return P[0] + u * (P[1] - P[0]), 0
        if "right_seg" in mode or mode == "poly_right":
            u = rng.random()
            return P[-2] + u * (P[-1] - P[-2]), nseg - 1
        return _point_on_polyline(P, rng.random())

    a, ia = pick(obj.left_mode, "L")
    b, ib = pick(obj.right_mode, "R")
    if a[0] > b[0]:
        (a, ia), (b, ib) = (b, ib), (a, ia)
    inner = [P[k] for k in range(ia + 1, ib + 1)]
    return np.array([a] + [q for q in inner if a[0] < q[0] < b[0]] + [b])


def _ray_to_ground(ground, p: np.ndarray, ang_deg: float) -> np.ndarray | None:
    """First crossing of the ray from p (inside the soil) at angle ang (CCW
    from +x) with the ground surface.

    Since 9 Dec 2026 also a ray pointing downwards: the projection ranges of
    #109 (135 to 225 deg, 45 to -45 deg) and #072 case 2 (95 to 265, -85 to
    85) include them, and Slide's solved #109 has surfaces whose end
    segment descends to a lower step of the wall face (e.g. from (17.916,
    8.002) to (16.770, 7.432), 206 deg).  A downward ray that never meets the
    ground gives no surface.  Until then such rays were discarded."""
    d = np.array([math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))])
    S = ground.surface
    best = None
    for k in range(len(S) - 1):
        a, b = S[k], S[k + 1]
        e = b - a
        den = d[0] * (-e[1]) - d[1] * (-e[0])
        if abs(den) < 1e-14:
            continue
        w = a - p
        t = (w[0] * (-e[1]) - w[1] * (-e[0])) / den
        u = (d[0] * w[1] - d[1] * w[0]) / den
        if t > 1e-9 and -1e-12 <= u <= 1 + 1e-12 and (best is None or t < best):
            best = t
    return None if best is None else p + best * d


def is_convex(pts: np.ndarray) -> bool:
    """External angle >= 180 deg at every vertex (Slide2 help, Convex
    Surfaces Only): the slope of the surface never decreases from left to
    right (a 'bowl')."""
    s = np.diff(pts[:, 1]) / np.maximum(np.diff(pts[:, 0]), 1e-15)
    return bool(np.all(np.diff(s) >= -1e-12))


def generate(ground, spec: BlockSearchSpec, limits, rng) -> PolylineSurface | None:
    from .gridsearch import within_slope_limits
    verts = []
    groups = spec.groups()
    objects = groups[spec._turn % len(groups)]
    spec._turn += 1
    for o in objects:
        if o.kind == "window":
            Q = o.pts
            # uniform point in the quadrilateral: split into two triangles by area
            cr = lambda u, v: u[0] * v[1] - u[1] * v[0]  # noqa: E731
            A1 = 0.5 * abs(cr(Q[1] - Q[0], Q[2] - Q[0]))
            A2 = 0.5 * abs(cr(Q[2] - Q[0], Q[3] - Q[0]))
            tri = (Q[0], Q[1], Q[2]) if rng.random() < A1 / (A1 + A2) else (Q[0], Q[2], Q[3])
            r1, r2 = rng.random(), rng.random()
            if r1 + r2 > 1:
                r1, r2 = 1 - r1, 1 - r2
            verts.append(tri[0] + r1 * (tri[1] - tri[0]) + r2 * (tri[2] - tri[0]))
        elif o.kind == "line":
            verts.append(o.pts[0] + rng.random() * (o.pts[1] - o.pts[0]))
        elif o.kind == "point":
            verts.append(o.pts[0].copy())
        elif o.kind == "polyline":
            verts.extend(list(_polyline_part(o, rng)))
    if not verts:
        return None
    V = np.array(verts)
    V = V[np.argsort(V[:, 0], kind="stable")]
    if np.any(np.diff(V[:, 0]) <= 1e-9):
        return None
    aL = spec.left[0] + rng.random() * (spec.left[1] - spec.left[0])
    aR = spec.right[0] + rng.random() * (spec.right[1] - spec.right[0])
    # an end vertex lying on the ground (e.g. a block-search point at the toe,
    # a line along the crest) is itself the exit: no projection from it
    tol = 1e-6 * max(1.0, float(np.ptp(ground.surface[:, 0])))
    on_L = abs(V[0][1] - float(ground.y_top(np.array([V[0][0]]))[0])) <= tol
    on_R = abs(V[-1][1] - float(ground.y_top(np.array([V[-1][0]]))[0])) <= tol
    pL = None if on_L else _ray_to_ground(ground, V[0], aL)
    pR = None if on_R else _ray_to_ground(ground, V[-1], aR)
    if ((not on_L and (pL is None or not pL[0] < V[0][0]))
            or (not on_R and (pR is None or not pR[0] > V[-1][0]))):
        return None
    pts = np.vstack(([] if on_L else [pL]) + [V] + ([] if on_R else [pR]))
    if pts.shape[0] < 2:
        return None
    if np.any(np.diff(pts[:, 0]) <= 1e-9):
        return None
    # every inner vertex at or below the ground surface
    if np.any(V[:, 1] > ground.y_top(V[:, 0]) + tol):
        return None
    if limits and not within_slope_limits((pts[0, 0], pts[-1, 0]), limits):
        return None
    if spec.convex and not is_convex(pts):
        return None
    return PolylineSurface(pts)
