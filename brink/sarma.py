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


def build_wedges(ground, base: np.ndarray, angles=None, tops=None,
                 side_strength=None, kh: float = 0.0) -> Wedges:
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
    for j in range(1, n):
        if A[j, 1] < base[j, 1] - 1e-9:
            raise ValueError(f"boundary {j} has its top below its base")
    if np.any(np.diff(A[:, 0]) < -1e-9):
        raise ValueError("interslice boundaries cross each other")

    S = ground.surface
    W = np.zeros(n)
    Q = np.zeros((n, 2))
    gw_x = () if ground.phreatic is None else tuple(ground.phreatic[:, 0])
    for i in range(n):
        W[i] = wedge_weight(ground, base[i], base[i + 1], A[i], A[i + 1])
        inner = S[(S[:, 0] < A[i + 1, 0] - 1e-12) & (S[:, 0] > A[i, 0] + 1e-12)][::-1]
        # ponded water on the top (pressure normal to the ground, inwards)
        if ground.phreatic is not None:
            pts = np.vstack([A[i], inner[::-1] if len(inner) else np.empty((0, 2)), A[i + 1]])
            for k in range(pts.shape[0] - 1):
                a_, b_ = pts[k], pts[k + 1]
                L = float(np.hypot(*(b_ - a_)))
                if L == 0.0:
                    continue
                def p_w(x, y):
                    return ground.gamma_w * np.maximum(0.0, ground.y_water(x) - y)
                P = _line_integral(p_w, a_, b_, gw_x)
                t = (b_ - a_) / L
                Q[i] += P * np.array([t[1], -t[0]])

    # base strength at the base mid-point; pore force on the base
    mid = 0.5 * (base[:-1] + base[1:])
    # base material: the one just inside the wedge (a base running along a
    # material boundary belongs to the material of the sliding mass)
    sdir = np.diff(base, axis=0)
    sdir = sdir / np.hypot(*sdir.T)[:, None]
    inward = np.column_stack([-sdir[:, 1], sdir[:, 0]])
    probe = mid + 1e-6 * inward
    c, tphi = ground.strength_at(probe[:, 0], probe[:, 1])
    # base pore force = pore pressure at the base mid-point x base length,
    # as for brink's vertical slices (and Slide's per-slice output)
    U = ground.pore_pressure_at(mid[:, 0], mid[:, 1]) * np.hypot(*np.diff(base, axis=0).T)
    PW = np.array([_line_integral(ground.pore_pressure_at, base[j], A[j], gw_x)
                   for j in range(n + 1)])
    cs = np.zeros(n + 1)
    ts = np.zeros(n + 1)
    for j in range(n + 1):
        d = float(np.hypot(*(A[j] - base[j])))
        if side_strength is not None:
            cs[j] = float(side_strength[j][0]) * ground.mult_c
            ts[j] = float(np.tan(np.radians(side_strength[j][1]))) * ground.mult_tanphi
        elif d > 0.0:
            m = 2000
            t = (np.arange(m) + 0.5) / m
            px = base[j, 0] + t * (A[j, 0] - base[j, 0])
            py = base[j, 1] + t * (A[j, 1] - base[j, 1])
            cc, tt = ground.strength_at(px, py)
            cs[j], ts[j] = float(cc.mean()), float(tt.mean())
    if kh:
        Q[:, 0] += 0.0  # seismic coefficient handled by the caller (not used)
    wd = Wedges(B=base, A=A, W=W, U=U, c=np.asarray(c, float), tphi=np.asarray(tphi, float),
                cs=cs, tphis=ts, PW=PW, Q=Q)
    return wd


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
    br = None
    prev_F = 1.0
    prev_a, _ = ea_eb(prev_F)
    F = prev_F
    while (F < f_hi) if up else (F > f_lo):
        F = F * step
        a_, b_ = ea_eb(F)
        if np.isfinite(prev_a) and np.isfinite(a_) and (prev_a > 0.0) != (a_ > 0.0):
            lo, hi = min(prev_F, F), max(prev_F, F)
            alo = ea_eb(lo)[0]
            for _ in range(80):
                mid = 0.5 * (lo + hi)
                am = ea_eb(mid)[0]
                if (am > 0.0) == (alo > 0.0):
                    lo, alo = mid, am
                else:
                    hi = mid
            Fr = 0.5 * (lo + hi)
            ar, brr = ea_eb(Fr)
            eps = 1e-4 * Fr
            k_below, k_above = g(Fr - eps), g(Fr + eps)
            if (abs(ar) < 1e-6 * scale and abs(brr) > 1e-9 * scale
                    and k_below > 0.0 > k_above):
                br = (lo, hi)
                break
        prev_F, prev_a = F, a_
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
