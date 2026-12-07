"""Sarma's method with non-vertical slices (Sarma 1979).

Reference
---------
Sarma, S.K. (1979).  Stability analysis of embankments and slopes.
J. Geotech. Eng. Div. ASCE 105(GT12), 1511-1524.  The closed form used as an
independent check (``kc_closed_form``) is the one given by Hoek (1987),
General two-dimensional slope stability analysis, in Brown (ed.), Analytical
and Computational Methods in Engineering Rock Mechanics, Allen & Unwin,
pp. 95-128, and reproduced in the Slide2 help (Sarma Non-Vertical Slice
Method).

Method
------
The sliding mass is cut into wedges by straight interslice boundaries of any
inclination.  Every wedge base and every interslice boundary is at limiting
equilibrium with the same factor of safety F (strength c/F, tan(phi)/F).  A
horizontal acceleration K (force K W on every wedge, in the direction of
sliding) is applied; force equilibrium of each wedge (two equations) gives,
from the first wedge on, the base normal force and the interslice normal
force on the far side, both linear in K.  The condition that the last
interslice force vanishes gives the critical acceleration K_c(F).  The factor
of safety is the F at which K_c = 0 (Slide2 help, Factor of Safety
Calculation).  Moment equilibrium is not imposed (Sarma 1979: it only locates
the line of thrust, which is not computed here).

Conventions (this module)
-------------------------
* Geometry is mirrored, if needed, so that the mass slides towards -x; the
  results are independent of the mirroring.
* Base of wedge i: segment B_i -> B_{i+1} (x increasing), unit vector s,
  normal n = (-s_y, s_x) pointing into the wedge.  Base force on the wedge:
  N n + T s with T = (c l + (N - U) tan phi) / F  (shear opposes sliding).
* Interslice boundary j: segment from base point B_j to top point A_j on the
  ground, unit vector v (upwards), normal w = (v_y, -v_x) (towards +x).
  The wedge on its left (downslope) receives -E w - X v, the wedge on its
  right (upslope) +E w + X v, with
  X = (cbar d + (E - PW) tan phibar) / F: the upslope wedge moves down
  relative to the downslope one and the boundary shear resists it.
* E is a total normal force; U and PW are the pore-water forces on the base
  and on the boundary; N' = N - U and E' = E - PW are effective.
* E at the first and last boundary is zero.

Units: kN, m, kPa (any consistent set).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(16)


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------
def _polygon_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _vertical_chord(poly: np.ndarray, x: float) -> list[tuple[float, float]]:
    """Intervals of y inside ``poly`` on the vertical line through x (x must
    not coincide with a vertex x)."""
    ys = []
    n = poly.shape[0]
    for k in range(n):
        x1, y1 = poly[k]
        x2, y2 = poly[(k + 1) % n]
        if (x1 - x) * (x2 - x) < 0.0:
            ys.append(y1 + (x - x1) * (y2 - y1) / (x2 - x1))
    ys.sort()
    return [(ys[k], ys[k + 1]) for k in range(0, len(ys) - 1, 2)]


def _seg_cross_x(p: np.ndarray, q: np.ndarray) -> list[float]:
    """x of every proper crossing between the edges of two polygons."""
    out = []
    n, m = p.shape[0], q.shape[0]
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for k in range(m):
            c, d = q[k], q[(k + 1) % m]
            r = b - a
            s = d - c
            den = r[0] * s[1] - r[1] * s[0]
            if den == 0.0:
                continue
            t = ((c[0] - a[0]) * s[1] - (c[1] - a[1]) * s[0]) / den
            u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den
            if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
                out.append(a[0] + t * r[0])
    return out


def intersection_area(p: np.ndarray, q: np.ndarray) -> float:
    """Exact area of the intersection of two simple polygons.

    Between consecutive breakpoints (every vertex x of both polygons and the
    x of every edge crossing) the length of the vertical chord through the
    intersection is linear in x, so the midpoint rule is exact."""
    xs = np.concatenate([p[:, 0], q[:, 0], _seg_cross_x(p, q)])
    lo = max(p[:, 0].min(), q[:, 0].min())
    hi = min(p[:, 0].max(), q[:, 0].max())
    if hi <= lo:
        return 0.0
    xs = np.unique(np.clip(xs, lo, hi))
    area = 0.0
    for x0, x1 in zip(xs[:-1], xs[1:]):
        if x1 - x0 <= 0.0:
            continue
        xm = 0.5 * (x0 + x1)
        a = _vertical_chord(p, xm)
        b = _vertical_chord(q, xm)
        ln = 0.0
        for (a0, a1) in a:
            for (b0, b1) in b:
                ln += max(0.0, min(a1, b1) - max(a0, b0))
        area += ln * (x1 - x0)
    return area


def _ray_ground(ground, p: np.ndarray, angle_deg: float) -> np.ndarray:
    """First point where the ray from ``p`` at ``angle_deg`` (counter-clockwise
    from +x) meets the ground surface."""
    d = np.array([np.cos(np.radians(angle_deg)), np.sin(np.radians(angle_deg))])
    if d[1] <= 0.0:
        raise ValueError(f"slice angle {angle_deg} deg does not point upwards")
    S = ground.surface
    best = None
    for k in range(S.shape[0] - 1):
        a, b = S[k], S[k + 1]
        r = b - a
        den = d[0] * r[1] - d[1] * r[0]
        if den == 0.0:
            continue
        t = ((a[0] - p[0]) * r[1] - (a[1] - p[1]) * r[0]) / den
        u = ((a[0] - p[0]) * d[1] - (a[1] - p[1]) * d[0]) / den
        if t >= -1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
            if best is None or t < best:
                best = t
    if best is None:
        raise ValueError(f"slice boundary from {tuple(p)} at {angle_deg} deg misses the ground")
    return p + best * d


def _line_integral(f, a: np.ndarray, b: np.ndarray, breaks_x=()) -> float:
    """Integral of f(x, y) along the segment a -> b (Gauss, split at the
    given x and in 8 pieces)."""
    L = float(np.hypot(*(b - a)))
    if L == 0.0:
        return 0.0
    ts = [0.0, 1.0]
    if b[0] != a[0]:
        for xb in breaks_x:
            t = (xb - a[0]) / (b[0] - a[0])
            if 0.0 < t < 1.0:
                ts.append(t)
    ts = np.unique(np.concatenate([ts, np.linspace(0, 1, 9)]))
    total = 0.0
    for t0, t1 in zip(ts[:-1], ts[1:]):
        tm = 0.5 * (t0 + t1) + 0.5 * (t1 - t0) * _GAUSS_X
        pts = a[None, :] + tm[:, None] * (b - a)[None, :]
        total += 0.5 * (t1 - t0) * float(np.dot(_GAUSS_W, f(pts[:, 0], pts[:, 1])))
    return total * L


# ---------------------------------------------------------------------------
# wedge system
# ---------------------------------------------------------------------------
@dataclass
class Wedges:
    """Geometry and loads of a wedge system (already mirrored to slide -x)."""

    B: np.ndarray            # (n+1, 2) base points of the boundaries
    A: np.ndarray            # (n+1, 2) top points of the boundaries
    W: np.ndarray            # (n,) wedge weights
    U: np.ndarray            # (n,) base pore forces
    c: np.ndarray            # (n,) base cohesion
    tphi: np.ndarray         # (n,) base tan(phi)
    cs: np.ndarray           # (n+1,) boundary cohesion
    tphis: np.ndarray        # (n+1,) boundary tan(phi)
    PW: np.ndarray           # (n+1,) boundary pore forces
    Q: np.ndarray            # (n, 2) other external forces (ponded water)
    mirrored: bool = False
    info: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.W.shape[0]


def wedge_weight(ground, b0, b1, a0, a1) -> float:
    """Weight of the wedge with base b0 -> b1, boundaries b0-a0 and b1-a1
    and the ground surface between the tops a0 and a1 (exact polygon areas
    per material region; saturated unit weight below the weight table)."""
    S = ground.surface
    b0, b1, a0, a1 = (np.asarray(v, dtype=float) for v in (b0, b1, a0, a1))
    inner = S[(S[:, 0] < a1[0] - 1e-12) & (S[:, 0] > a0[0] + 1e-12)][::-1]
    poly = np.vstack([b0, b1, a1, *inner, a0])
    keep = [0]
    for k in range(1, poly.shape[0]):
        if np.hypot(*(poly[k] - poly[keep[-1]])) > 1e-12:
            keep.append(k)
    poly = poly[keep]
    if poly.shape[0] > 1 and np.hypot(*(poly[-1] - poly[0])) <= 1e-12:
        poly = poly[:-1]
    if poly.shape[0] < 3:
        return 0.0
    if _polygon_area(poly) < 0:
        poly = poly[::-1]
    g_unsat, g_sat = ground.unit_weights()
    wt = ground.weight_table
    w = 0.0
    for r, reg in enumerate(ground.regions):
        rp = np.asarray(reg.polygon, dtype=float)
        a = intersection_area(poly, rp)
        if a <= 0.0:
            continue
        if wt is not None and g_sat[r] != g_unsat[r]:
            lo = min(poly[:, 1].min(), rp[:, 1].min()) - 1.0
            below = np.vstack([np.asarray(wt, float), [[wt[-1, 0], lo], [wt[0, 0], lo]]])
            if _polygon_area(below) < 0:
                below = below[::-1]
            # exact when the wedge lies in one region; otherwise the part
            # below the table is shared among regions by area (approximation)
            a_below = intersection_area(poly, below) * a / max(_polygon_area(poly), 1e-300)
            w += g_unsat[r] * (a - a_below) + g_sat[r] * a_below
        else:
            w += g_unsat[r] * a
    return w * ground.mult_gamma


def _ponded_force(ground, a0, a1) -> np.ndarray:
    """Resultant of the ponded water pressure on the ground surface between
    the tops a0 and a1 (pressure normal to the ground, acting inwards)."""
    Q = np.zeros(2)
    if ground.phreatic is None:
        return Q
    S = ground.surface
    inner = S[(S[:, 0] < a1[0] - 1e-12) & (S[:, 0] > a0[0] + 1e-12)]
    pts = np.vstack([a0, inner if len(inner) else np.empty((0, 2)), a1])
    gw_x = tuple(ground.phreatic[:, 0])

    def p_w(x, y):
        return ground.gamma_w * np.maximum(0.0, ground.y_water(x) - y)
    for k in range(pts.shape[0] - 1):
        a_, b_ = pts[k], pts[k + 1]
        L = float(np.hypot(*(b_ - a_)))
        if L == 0.0:
            continue
        P = _line_integral(p_w, a_, b_, gw_x)
        t = (b_ - a_) / L
        Q += P * np.array([t[1], -t[0]])
    return Q


def _boundary_props(ground, b, a, strength=None) -> tuple[float, float, float]:
    """(PW, cbar, tan phibar) of the interslice boundary from base point b to
    top point a; ``strength`` = (c, phi in degrees) or None for the
    length-weighted average of the materials crossed."""
    gw_x = () if ground.phreatic is None else tuple(ground.phreatic[:, 0])
    PW = _line_integral(ground.pore_pressure_at, b, a, gw_x)
    d = float(np.hypot(*(a - b)))
    if strength is not None:
        return (PW, float(strength[0]) * ground.mult_c,
                float(np.tan(np.radians(strength[1]))) * ground.mult_tanphi)
    if d == 0.0:
        return PW, 0.0, 0.0
    m = 2000
    t = (np.arange(m) + 0.5) / m
    px = b[0] + t * (a[0] - b[0])
    py = b[1] + t * (a[1] - b[1])
    cc, tt = ground.strength_at(px, py)
    return PW, float(cc.mean()), float(tt.mean())


def _tops(ground, base, angles=None, tops=None) -> np.ndarray:
    n = base.shape[0] - 1
    A = base.copy()
    for j in range(1, n):
        if tops is not None:
            # a given top above the ground (e.g. at a ponded water level) is
            # brought down to the ground along the boundary: the water above
            # the ground acts as pressure on the ground surface
            t = np.asarray(tops[j], dtype=float)
            ang = np.degrees(np.arctan2(t[1] - base[j, 1], t[0] - base[j, 0]))
            A[j] = _ray_ground(ground, base[j], ang)
        elif angles is not None:
            A[j] = _ray_ground(ground, base[j], float(angles[j]))
        else:
            A[j] = np.array([base[j, 0], float(ground.y_top(base[j, 0]))])
    # the end boundaries have zero length (base points on the ground)
    A[0], A[n] = base[0], base[n]
    return A


def _check_tops(base, A) -> None:
    n = base.shape[0] - 1
    for j in range(1, n):
        if A[j, 1] < base[j, 1] - 1e-9:
            raise ValueError(f"boundary {j} has its top below its base")
    if np.any(np.diff(A[:, 0]) < -1e-9):
        raise ValueError("interslice boundaries cross each other")


def build_wedges(ground, base: np.ndarray, angles=None, tops=None,
                 side_strength=None) -> Wedges:
    """Wedge system on a polyline slip surface.

    ``base``: (n+1, 2) base points of the n+1 boundaries, x increasing
    (first and last on the ground surface).  The top of each interior
    boundary is given either by ``tops`` ((n+1, 2), first/last ignored) or by
    ``angles`` (degrees counter-clockwise from +x; the ray from the base
    point to the ground).  ``side_strength``: None = length-weighted average
    of the materials crossed (Slide2 help, Sarma Interslice Strength:
    c = sum c_i h_i / sum h_i, tan phi = sum tan phi_i h_i / sum h_i), or an
    (n+1, 2) array of (c, phi in degrees) per boundary.
    """
    base = np.asarray(base, dtype=float)
    n = base.shape[0] - 1
    if n < 1:
        raise ValueError("a wedge system needs at least two base points")
    if np.any(np.diff(base[:, 0]) <= 0.0):
        raise ValueError("base points must have increasing x")
    A = _tops(ground, base, angles, tops)
    _check_tops(base, A)
    W = np.array([wedge_weight(ground, base[i], base[i + 1], A[i], A[i + 1]) for i in range(n)])
    Q = np.array([_ponded_force(ground, A[i], A[i + 1]) for i in range(n)])
    # base strength: the material just inside the wedge at the base
    # mid-point (a base along a material boundary belongs to the sliding mass)
    mid = 0.5 * (base[:-1] + base[1:])
    sdir = np.diff(base, axis=0)
    sdir = sdir / np.hypot(*sdir.T)[:, None]
    probe = mid + 1e-6 * np.column_stack([-sdir[:, 1], sdir[:, 0]])
    c, tphi = ground.strength_at(probe[:, 0], probe[:, 1])
    # base pore force = pore pressure at the base mid-point x base length,
    # as for brink's vertical slices (and Slide's per-slice output)
    U = ground.pore_pressure_at(mid[:, 0], mid[:, 1]) * np.hypot(*np.diff(base, axis=0).T)
    props = [_boundary_props(ground, base[j], A[j],
                             None if side_strength is None else side_strength[j])
             for j in range(n + 1)]
    PW = np.array([p[0] for p in props])
    cs = np.array([p[1] for p in props])
    ts = np.array([p[2] for p in props])
    return Wedges(B=base, A=A, W=W, U=U, c=np.asarray(c, float), tphi=np.asarray(tphi, float),
                  cs=cs, tphis=ts, PW=PW, Q=Q, info={"side_strength": side_strength})


def mirror(wd: Wedges) -> Wedges:
    """Mirror a wedge system about x = 0 (reverses the wedge order)."""
    def mx(p):
        q = p[::-1].copy()
        q[:, 0] *= -1.0
        return q
    Q = wd.Q[::-1].copy()
    Q[:, 0] *= -1.0
    return Wedges(B=mx(wd.B), A=mx(wd.A), W=wd.W[::-1].copy(), U=wd.U[::-1].copy(),
                  c=wd.c[::-1].copy(), tphi=wd.tphi[::-1].copy(), cs=wd.cs[::-1].copy(),
                  tphis=wd.tphis[::-1].copy(), PW=wd.PW[::-1].copy(), Q=Q,
                  mirrored=not wd.mirrored, info=dict(wd.info))


# ---------------------------------------------------------------------------
# equilibrium
# ---------------------------------------------------------------------------
def _march(wd: Wedges, F: float):
    """Interslice normal forces as E_j = a_j + b_j K and base normals likewise."""
    n = wd.n
    Ea = np.zeros(n + 1)
    Eb = np.zeros(n + 1)
    Na = np.zeros(n)
    Nb = np.zeros(n)
    for i in range(n):
        B0, B1 = wd.B[i], wd.B[i + 1]
        l = float(np.hypot(*(B1 - B0)))
        s = (B1 - B0) / l
        nn = np.array([-s[1], s[0]])
        tb = wd.tphi[i] / F
        # left boundary (j = i), right boundary (j = i + 1)
        def side(j):
            d = float(np.hypot(*(wd.A[j] - wd.B[j])))
            if d == 0.0:
                v = np.array([0.0, 1.0])
            else:
                v = (wd.A[j] - wd.B[j]) / d
            w = np.array([v[1], -v[0]])
            ts = wd.tphis[j] / F
            return d, v, w, ts
        dL, vL, wL, tL = side(i)
        dR, vR, wR, tR = side(i + 1)
        # constant part (no N, no E_{i+1}, K excluded)
        const_a = ((wd.c[i] * l - wd.U[i] * wd.tphi[i]) / F) * s \
            + (Ea[i] * (wL + tL * vL)) + ((wd.cs[i] * dL - wd.PW[i] * wd.tphis[i]) / F) * vL \
            - ((wd.cs[i + 1] * dR - wd.PW[i + 1] * wd.tphis[i + 1]) / F) * vR \
            + np.array([0.0, -wd.W[i]]) + wd.Q[i]
        const_b = Eb[i] * (wL + tL * vL) + np.array([-wd.W[i], 0.0])
        # N (nn + tb s) - E_{i+1} (wR + tR vR) + const = 0
        M = np.column_stack([nn + tb * s, -(wR + tR * vR)])
        try:
            sol_a = np.linalg.solve(M, -const_a)
            sol_b = np.linalg.solve(M, -const_b)
        except np.linalg.LinAlgError:
            return None
        Na[i], Ea[i + 1] = sol_a
        Nb[i], Eb[i + 1] = sol_b
    return Ea, Eb, Na, Nb


def _march_last(wd: Wedges, Fs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """E at the last boundary, E = Ea + Eb K, for many F at once (the same
    equations as ``_march``, vectorised over F; 2x2 systems by Cramer's rule)."""
    Fs = np.asarray(Fs, dtype=float)
    n = wd.n
    d = np.hypot(*(wd.A - wd.B).T)
    v = np.where(d[:, None] > 0.0, (wd.A - wd.B) / np.where(d > 0, d, 1.0)[:, None],
                 np.array([0.0, 1.0]))
    w = np.column_stack([v[:, 1], -v[:, 0]])
    Sb = wd.cs * d - wd.PW * wd.tphis            # boundary strength terms x F
    Ea = np.zeros_like(Fs)
    Eb = np.zeros_like(Fs)
    for i in range(n):
        B0, B1 = wd.B[i], wd.B[i + 1]
        l = float(np.hypot(*(B1 - B0)))
        s = (B1 - B0) / l
        nn = np.array([-s[1], s[0]])
        tb = wd.tphi[i] / Fs
        tL = wd.tphis[i] / Fs
        tR = wd.tphis[i + 1] / Fs
        # columns of M: m1 = nn + tb s, m2 = -(wR + tR vR)
        m1x, m1y = nn[0] + tb * s[0], nn[1] + tb * s[1]
        m2x, m2y = -(w[i + 1, 0] + tR * v[i + 1, 0]), -(w[i + 1, 1] + tR * v[i + 1, 1])
        det = m1x * m2y - m1y * m2x
        Rb = (wd.c[i] * l - wd.U[i] * wd.tphi[i]) / Fs
        ca_x = Rb * s[0] + Ea * (w[i, 0] + tL * v[i, 0]) + Sb[i] / Fs * v[i, 0] \
            - Sb[i + 1] / Fs * v[i + 1, 0] + wd.Q[i, 0]
        ca_y = Rb * s[1] + Ea * (w[i, 1] + tL * v[i, 1]) + Sb[i] / Fs * v[i, 1] \
            - Sb[i + 1] / Fs * v[i + 1, 1] - wd.W[i] + wd.Q[i, 1]
        cb_x = Eb * (w[i, 0] + tL * v[i, 0]) - wd.W[i]
        cb_y = Eb * (w[i, 1] + tL * v[i, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            # second unknown (E_{i+1}) of M [N, E]^T = -c
            Ea = (m1x * (-ca_y) - m1y * (-ca_x)) / det
            Eb = (m1x * (-cb_y) - m1y * (-cb_x)) / det
    return Ea, Eb


def kc(wd: Wedges, F: float) -> float:
    """Critical horizontal acceleration (fraction of g) at factor of safety F."""
    m = _march(wd, F)
    if m is None or m[1][-1] == 0.0:
        return float("nan")
    Ea, Eb, _, _ = m
    return float(-Ea[-1] / Eb[-1])


def forces(wd: Wedges, F: float, K: float = 0.0) -> dict:
    """Base and interslice forces at (F, K) - for reporting and checks."""
    Ea, Eb, Na, Nb = _march(wd, F)
    E = Ea + Eb * K
    N = Na + Nb * K
    d = np.hypot(*(wd.A - wd.B).T)
    X = (wd.cs * d + (E - wd.PW) * wd.tphis) / F
    l = np.hypot(*np.diff(wd.B, axis=0).T)
    T = (wd.c * l + (N - wd.U) * wd.tphi) / F
    return {"E": E, "X": X, "N": N, "T": T, "N_eff": N - wd.U, "E_eff": E - wd.PW}


@dataclass
class SarmaResult:
    status: str                 # "converged" or a reason
    factor_of_safety: float | None
    kc_at_1: float | None
    iterations: int
    warnings: list = field(default_factory=list)
    forces: dict | None = None
    message: str = ""


def solve(wd: Wedges, tol: float = 1e-6, f_lo: float = 0.05, f_hi: float = 20.0,
          max_iter: int = 200) -> SarmaResult:
    """Factor of safety: the F with K_c(F) = 0 (bisection-safeguarded secant)."""
    k1 = kc(wd, 1.0)

    def g(F):
        return kc(wd, F)

    # Bracket the root nearest to F = 1 in the direction K_c(1) points
    # (Slide2 help: starting from F = 1 the strength is reduced until the
    # critical acceleration is zero; if K_c(1) < 0 the strength is increased).
    # K_c(F) need not be monotonic over the whole range: far from the solution
    # the wedge system can have further, inadmissible zeros (7 Dec 2026,
    # Sarma #005: a zero at F = 0.39 with tensile wedges besides the solution
    # 1.0906).
    # K_c = -Ea/Eb (E at the last boundary = Ea + Eb K) has poles where Eb
    # vanishes, which can sit close to its zero (Sarma #004 with water: pole
    # at F = 0.428, zero at 0.4339).  The walk therefore follows Ea in small
    # steps (0.25 %) and accepts a sign change of Ea only if it is a zero
    # (small |Ea| at the refined point) where K_c decreases through zero.
    def ea_eb(F):
        m = _march(wd, F)
        if m is None:
            return float("nan"), float("nan")
        return float(m[0][-1]), float(m[1][-1])

    scale = float(np.sum(wd.W)) + 1e-300
    up = np.isfinite(k1) and k1 > 0.0
    step = 1.0025 if up else 1.0 / 1.0025
    nsteps = int(np.ceil(np.log((f_hi if up else f_lo)) / np.log(step)))
    grid = step ** np.arange(0, nsteps + 1)
    ga, _gb = _march_last(wd, grid)
    br = None
    for k in range(len(grid) - 1):
        prev_F, F = grid[k], grid[k + 1]
        prev_a, a_ = ga[k], ga[k + 1]
        if np.isfinite(prev_a) and np.isfinite(a_) and (prev_a > 0.0) != (a_ > 0.0):
            lo, hi = min(prev_F, F), max(prev_F, F)
            # three rounds of 33-point refinement of the sign change
            for _ in range(3):
                xs = np.linspace(lo, hi, 33)
                ya, _ = _march_last(wd, xs)
                sc = np.flatnonzero(np.isfinite(ya[:-1]) & np.isfinite(ya[1:])
                                    & ((ya[:-1] > 0.0) != (ya[1:] > 0.0)))
                if sc.size == 0:
                    break
                lo, hi = xs[sc[0]], xs[sc[0] + 1]
            Fr = 0.5 * (lo + hi)
            eps = 1e-4 * Fr
            (ar, ab, am_, ap_), (br_, bb, bm, bp) = _march_last(
                wd, np.array([Fr, Fr, Fr - eps, Fr + eps]))
            k_below, k_above = -am_ / bm, -ap_ / bp
            if (abs(ar) < 1e-6 * scale and abs(br_) > 1e-9 * scale
                    and k_below > 0.0 > k_above):
                br = (lo, hi)
                break
    if br is None:
        return SarmaResult("no_root", None, k1 if np.isfinite(k1) else None, 0,
                           message=f"K_c(F) does not reach zero between F = 1 and "
                                   f"F = {f_hi if (np.isfinite(k1) and k1 > 0) else f_lo}")
    a, b = br
    ga, gb = g(a), g(b)
    it = 0
    while it < max_iter and b - a > tol * max(1.0, a):
        it += 1
        m = b - gb * (b - a) / (gb - ga) if gb != ga else 0.5 * (a + b)
        if not (a < m < b):
            m = 0.5 * (a + b)
        gm = g(m)
        if not np.isfinite(gm):
            m = 0.5 * (a + b)
            gm = g(m)
        if gm > 0.0:
            a, ga = m, gm
        else:
            b, gb = m, gm
        if abs(gm) < 1e-12:
            a = b = m
            break
    F = 0.5 * (a + b)
    fo = forces(wd, F)
    warn = []
    if np.any(fo["N_eff"] < -1e-6):
        warn.append("negative effective base normal force on wedge(s) "
                    + ", ".join(str(i + 1) for i in np.flatnonzero(fo["N_eff"] < -1e-6)))
    inner = fo["E_eff"][1:-1]
    if np.any(inner < -1e-6):
        warn.append("tensile effective interslice normal force on boundary(ies) "
                    + ", ".join(str(j + 2) for j in np.flatnonzero(inner < -1e-6)))
    return SarmaResult("converged", float(F), k1 if np.isfinite(k1) else None, it, warn, fo)


# ---------------------------------------------------------------------------
# independent check: closed form (Hoek 1987; Slide2 help)
# ---------------------------------------------------------------------------
def kc_closed_form(wd: Wedges, F: float) -> float:
    """K_c from the closed-form recursion of Sarma (1979) as given by Hoek
    (1987), with phi, cbar and phibar reduced by F.  Angles: alpha = base
    inclination (positive rising in the direction away from the toe),
    delta = boundary inclination from the vertical (positive when the top
    leans away from the toe; found by comparison with ``kc``, with which it
    then agrees to round-off on the verification wedges).  Used in the tests
    only; ``kc`` is the engine's evaluation."""
    n = wd.n
    a = np.zeros(n)
    p = np.zeros(n)
    e = np.zeros(n)
    phi = np.arctan(wd.tphi / F)
    phib = np.arctan(wd.tphis / F)
    l = np.hypot(*np.diff(wd.B, axis=0).T)
    d = np.hypot(*(wd.A - wd.B).T)
    alpha = np.arctan2(np.diff(wd.B[:, 1]), np.diff(wd.B[:, 0]))
    dx = wd.A[:, 0] - wd.B[:, 0]
    dy = wd.A[:, 1] - wd.B[:, 1]
    delta = np.where(d > 0, np.arctan2(dx, dy), 0.0)    # + leaning towards +x
    R = wd.c / F * l - wd.U * np.tan(phi)
    Sb = wd.cs / F * d - wd.PW * np.tan(phib)
    for i in range(n):
        q = np.cos(phi[i] - alpha[i] + phib[i + 1] - delta[i + 1]) / np.cos(phib[i + 1])
        a[i] = (wd.W[i] * np.sin(phi[i] - alpha[i]) + R[i] * np.cos(phi[i])
                + Sb[i + 1] * np.sin(phi[i] - alpha[i] - delta[i + 1])
                - Sb[i] * np.sin(phi[i] - alpha[i] - delta[i])) / q
        p[i] = wd.W[i] * np.cos(phi[i] - alpha[i]) / q
        e[i] = np.cos(phi[i] - alpha[i] + phib[i] - delta[i]) / np.cos(phib[i]) / q
    num = 0.0
    den = 0.0
    prod = 1.0
    for i in range(n - 1, -1, -1):
        num += a[i] * prod
        den += p[i] * prod
        prod *= e[i]
    return float(num / den)


# ---------------------------------------------------------------------------
# factor of safety in model coordinates; optimisation of the boundary angles
# ---------------------------------------------------------------------------
def factor_of_safety(ground, wd: Wedges, **kw) -> SarmaResult:
    """``solve`` in the model's own orientation (mirrored internally when the
    slope descends to the right, so that the mass slides towards -x)."""
    return solve(mirror(wd) if ground.slide_sign > 0 else wd, **kw)


def bisector_tops(ground, base: np.ndarray) -> np.ndarray:
    """Tops of the boundaries that bisect the angle between the bases of the
    two adjacent wedges (Slide2 help, Sarma Slice Angles: Bisection); a
    boundary at a straight part of the base is normal to it."""
    base = np.asarray(base, dtype=float)
    n = base.shape[0] - 1
    angles = [None] * (n + 1)
    for j in range(1, n):
        u1 = base[j - 1] - base[j]
        u2 = base[j + 1] - base[j]
        u1 /= np.hypot(*u1)
        u2 /= np.hypot(*u2)
        b = u1 + u2
        if np.hypot(*b) < 1e-9 or b[1] <= 0.0:
            s = base[j + 1] - base[j - 1]
            b = np.array([-s[1], s[0]])
            if b[1] < 0:
                b = -b
        angles[j] = float(np.degrees(np.arctan2(b[1], b[0])))
    A = _tops(ground, base, angles=angles)
    # crossing boundaries: "adjusted by sorting the top locations of the
    # slices" (Slide2 help, Sarma Slice Angles, Bisection)
    order = np.argsort(A[1:n, 0], kind="stable")
    A[1:n] = A[1:n][order]
    return A


def _segments_cross(p1, p2, q1, q2) -> bool:
    r, s = p2 - p1, q2 - q1
    den = r[0] * s[1] - r[1] * s[0]
    if den == 0.0:
        return False
    t = ((q1[0] - p1[0]) * s[1] - (q1[1] - p1[1]) * s[0]) / den
    u = ((q1[0] - p1[0]) * r[1] - (q1[1] - p1[1]) * r[0]) / den
    return 1e-9 < t < 1.0 - 1e-9 and 1e-9 < u < 1.0 - 1e-9


def optimise_angles(ground, base: np.ndarray, tops=None, side_strength=None,
                    fixed=None, max_sweeps: int = 30, rel_tol: float = 1e-7,
                    n_scan: int = 11, admissible_only: bool = True
                    ) -> tuple[Wedges, SarmaResult, dict]:
    """Critical set of interslice boundaries: the set of boundary angles that
    gives the lowest factor of safety (Slide2 help, Sarma Slice Angles,
    Optimized; Sarma 1979).

    Each free interior boundary is described by the x of its top on the
    ground; the factor of safety is minimised one boundary at a time (a scan
    of ``n_scan`` points between the neighbouring tops, then a bounded Brent
    search around the best one), in sweeps until a sweep lowers F by less
    than ``rel_tol`` (relative).  A boundary may not leave the sliding mass
    (its segment must reach the ground at its top and cross no other part of
    the base) and may not cross its neighbours.  Start: ``tops`` if given,
    else the bisecting boundaries.  ``fixed[j]`` keeps boundary j.

    With ``admissible_only`` (default) a set is accepted only if no wedge
    base and no interior boundary carries a tensile effective normal force
    (the acceptability conditions of Sarma 1979 and Hoek 1987); without it
    the minimum runs into wedge systems held together by tension.

    This is a local, deterministic search: it is not guaranteed to find the
    global minimum over all angle sets.
    """
    from scipy.optimize import minimize_scalar

    base = np.asarray(base, dtype=float)
    n = base.shape[0] - 1
    A = bisector_tops(ground, base) if tops is None else _tops(ground, base, tops=tops)
    _check_tops(base, A)
    fixed = [False] * (n + 1) if fixed is None else list(fixed)
    wd = build_wedges(ground, base, tops=A, side_strength=side_strength)
    ss = side_strength
    r = factor_of_safety(ground, wd)
    best = r.factor_of_safety if r.factor_of_safety is not None else np.inf
    if admissible_only and r.warnings:
        best = np.inf       # an inadmissible start: any admissible set improves on it
    evals = 1
    history = [best]

    def set_top(j, x):
        a = np.array([x, float(ground.y_top(x))])
        # the boundary must reach the ground first at its top ...
        ang = np.degrees(np.arctan2(a[1] - base[j, 1], a[0] - base[j, 0]))
        if ang <= 0.0 or ang >= 180.0:
            return None
        hit = _ray_ground(ground, base[j], ang)
        if np.hypot(*(hit - a)) > 1e-6 * max(1.0, np.hypot(*(a - base[j]))):
            return None
        # ... and cross no base segment other than its own two
        for k in range(n):
            if k in (j - 1, j):
                continue
            if _segments_cross(base[j], a, base[k], base[k + 1]):
                return None
        return a

    def trial(j, x):
        nonlocal evals
        a = set_top(j, x)
        if a is None:
            return np.inf, None
        A2 = wd.A.copy()
        A2[j] = a
        W2, Q2 = wd.W.copy(), wd.Q.copy()
        for i in (j - 1, j):
            W2[i] = wedge_weight(ground, base[i], base[i + 1], A2[i], A2[i + 1])
            Q2[i] = _ponded_force(ground, A2[i], A2[i + 1])
        PW2, cs2, ts2 = wd.PW.copy(), wd.cs.copy(), wd.tphis.copy()
        PW2[j], cs2[j], ts2[j] = _boundary_props(ground, base[j], a,
                                                 None if ss is None else ss[j])
        w2 = Wedges(B=base, A=A2, W=W2, U=wd.U, c=wd.c, tphi=wd.tphi, cs=cs2,
                    tphis=ts2, PW=PW2, Q=Q2, info=wd.info)
        evals += 1
        rr = factor_of_safety(ground, w2)
        if rr.factor_of_safety is None or (admissible_only and rr.warnings):
            return np.inf, w2
        return rr.factor_of_safety, w2

    for sweep in range(max_sweeps):
        start = best
        for j in range(1, n):
            if fixed[j]:
                continue
            lo = wd.A[j - 1, 0]
            hi = wd.A[j + 1, 0]
            if hi - lo <= 1e-9:
                continue
            pad = 1e-6 * (hi - lo)
            xs = np.linspace(lo + pad, hi - pad, n_scan)
            vals = [trial(j, x)[0] for x in xs]
            k = int(np.argmin(vals))
            if not np.isfinite(vals[k]):
                continue
            a_ = xs[max(k - 1, 0)]
            b_ = xs[min(k + 1, n_scan - 1)]
            res = minimize_scalar(lambda x: trial(j, x)[0], bounds=(a_, b_),
                                  method="bounded", options={"xatol": 1e-6 * (hi - lo)})
            cand = [(vals[k], xs[k])]
            if res.success and np.isfinite(res.fun):
                cand.append((float(res.fun), float(res.x)))
            fbest, xbest = min(cand)
            if fbest < best - 1e-12:
                f2, w2 = trial(j, xbest)
                if w2 is not None and f2 < best:
                    best, wd = f2, w2
        history.append(best)
        if not np.isfinite(best):
            break                    # no admissible set found from this start
        if np.isfinite(start) and start - best <= rel_tol * best:
            break
    r = factor_of_safety(ground, wd)
    info = {"sweeps": len(history) - 1, "evaluations": evals, "history": history,
            "start": "given tops" if tops is not None else "bisecting boundaries"}
    return wd, r, info
