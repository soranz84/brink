"""Sarma's method with vertical slices (Sarma 1973).

Reference
---------
Sarma, S.K. (1973).  Stability analysis of embankments and slopes.
Geotechnique 23(3), 423-433.

Method (paper, eqs. 1-23)
-------------------------
The sliding mass is cut into n vertical slices.  Every slice base is at
limiting equilibrium with the strength reduced by F (c/F, tan(phi)/F).  The
interslice shear forces X_j on the verticals have a prescribed shape and an
unknown magnitude lambda (eq. 13).  A horizontal acceleration K (force K W on
every slice) is applied.  Force equilibrium of each slice gives, from the
first slice on, the base normal force and the interslice normal force E on
the far side.  Two conditions close the problem: no net force at the end of
the mass (eq. 1a: the effective normal force on the last vertical vanishes)
and moment equilibrium of the whole mass (eq. 11).  The paper solves them
for (lambda, K) at given F; the factor of safety is the F at which the
critical acceleration K_c vanishes (paper, end of "Formulation").  Here K = 0
is imposed and (F, lambda) are solved together, which is the same point.

Interslice shear shape (``interslice``)
---------------------------------------
* ``"1973"`` -- eqs. (26)-(28) of the paper, homogeneous form along each
  vertical (length-weighted averages c, phi, gamma of the vertical;
  R_u = P_w / (gamma H^2 / 2); alpha at the vertical = mean of the two
  adjacent base inclinations): X_j = lambda Q_j,
  Q_j = (K'_j - R_u) gamma H_j^2/2 tan(phi_j) + c_j H_j,
  K' = [1 - sin(beta)((1 - 2 R_u) sin(phi) + 4 c cos(phi)/(gamma H))] /
       (1 + sin(beta) sin(phi)),  beta = 2 alpha - phi.
* ``"uniform"`` -- the same uniform local factor of safety on every vertical,
  but with the actual interslice normal force (paper, appendix eqs. 41-42 with
  f(x) = 1): X_j = lambda [c_j H_j + (E_j - P_wj) tan(phi_j)], so 1/lambda is
  the local factor of safety F_L of eq. (24) on every vertical.  Slide2's
  solved file of its Sarma verification problem 8 has exactly this shape
  (X / [c H + (E - P_w) tan phi] = 0.65175 on all 49 interior verticals,
  8 Dec 2026); the paper's eq. (26) does not fit it.  Observed, not
  documented by Rocscience.  **The default** (adopted by the project owner,
  8 Dec 2026); ``"1973"`` stays available for comparison.

Assumptions of this implementation
----------------------------------
* The base normal force acts at the mid-point of the base (paper).
* Each slice weight acts at the centroid of the slice polygon (exact for a
  slice of one unit weight; with layers of different unit weight the
  centroid of the area is used -- an approximation recorded in the result).
* Ponded water acts on the slice tops as in ``brink.sarma`` (resultant at
  the mid-point of the top); water on an end vertical acts at the centre of
  its pressure distribution.
* Units: kN, m, kPa.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sarma import Wedges, _line_integral, build_wedges, mirror


def _polygon_centroid(p: np.ndarray) -> np.ndarray:
    x, y = p[:, 0], p[:, 1]
    a = x * np.roll(y, -1) - np.roll(x, -1) * y
    A = a.sum() / 2.0
    if abs(A) < 1e-14:
        return p.mean(axis=0)
    return np.array([((x + np.roll(x, -1)) * a).sum() / (6 * A),
                     ((y + np.roll(y, -1)) * a).sum() / (6 * A)])


@dataclass
class VerticalSlices:
    """A wedge system with vertical boundaries plus what Sarma 1973 needs."""

    wd: Wedges                 # already mirrored so that the mass slides to -x
    G: np.ndarray              # (n, 2) slice centroids (area)
    H: np.ndarray              # (n+1,) heights of the verticals
    gbar: np.ndarray           # (n+1,) mean unit weight along each vertical
    yPW: np.ndarray            # (n+1,) height of the water resultant on each vertical
    Pq: np.ndarray             # (n, 2) point of the ponded-water resultant per slice


def build_vertical(ground, xs, ybase=None, circle=None) -> VerticalSlices:
    """Vertical slices with boundaries at ``xs`` (increasing).

    The base points are ``(xs, ybase)``, or on ``circle`` = (xc, yc, R)
    (lower arc).  The verticals reach the ground surface.  The first and the
    last vertical may have a height (a surface that ends below the ground).
    """
    xs = np.asarray(xs, dtype=float)
    if ybase is None:
        xc, yc, R = circle
        ybase = yc - np.sqrt(np.maximum(R * R - (xs - xc) ** 2, 0.0))
    base = np.column_stack([xs, np.asarray(ybase, dtype=float)])
    tops = np.column_stack([xs, ground.y_top(xs)])
    tops = np.maximum(tops, base)
    wd = build_wedges(ground, base, tops=tops)
    # build_wedges gives the end boundaries zero length; Sarma (1973) allows
    # a vertical end face (e.g. a surface that leaves through a step)
    from .sarma import _boundary_props
    for j in (0, len(xs) - 1):
        wd.A[j] = tops[j]
        PW, cs, ts = _boundary_props(ground, base[j], tops[j])
        wd.PW[j], wd.cs[j], wd.tphis[j] = PW, cs, ts
    # weights again with the end faces (only the end slices change)
    from .sarma import wedge_weight
    for i in (0, wd.n - 1):
        wd.W[i] = wedge_weight(ground, base[i], base[i + 1], wd.A[i], wd.A[i + 1])
    H = wd.A[:, 1] - wd.B[:, 1]
    # mean unit weight and water-resultant height on each vertical
    g_un, _ = ground.unit_weights()
    gbar = np.zeros(len(xs))
    yPW = np.zeros(len(xs))
    for j, x in enumerate(xs):
        if H[j] <= 0:
            continue
        ys = wd.B[j, 1] + (np.arange(400) + 0.5) / 400 * H[j]
        k = ground.material_at(np.full_like(ys, x), ys)
        gbar[j] = float(np.mean(np.where(k >= 0, np.asarray(g_un)[np.maximum(k, 0)], 0.0)))
        u = ground.pore_pressure_at(np.full_like(ys, x), ys)
        yPW[j] = float((u * ys).sum() / u.sum()) if u.sum() > 0 else wd.B[j, 1]
    S = ground.surface
    G = []
    Pq = []
    for i in range(wd.n):
        inner = S[(S[:, 0] < wd.A[i + 1, 0] - 1e-12) & (S[:, 0] > wd.A[i, 0] + 1e-12)][::-1]
        poly = np.vstack([wd.B[i], wd.B[i + 1], wd.A[i + 1], *inner, wd.A[i]])
        G.append(_polygon_centroid(poly))
        Pq.append(0.5 * (wd.A[i] + wd.A[i + 1]))
    vs = VerticalSlices(wd=wd, G=np.array(G), H=H, gbar=gbar, yPW=yPW, Pq=np.array(Pq))
    if ground.slide_sign > 0:          # mass slides to +x: mirror to -x
        vs = _mirror(vs)
    return vs


def _mirror(vs: VerticalSlices) -> VerticalSlices:
    G = vs.G[::-1].copy(); G[:, 0] *= -1
    Pq = vs.Pq[::-1].copy(); Pq[:, 0] *= -1
    return VerticalSlices(wd=mirror(vs.wd), G=G, H=vs.H[::-1].copy(), gbar=vs.gbar[::-1].copy(),
                          yPW=vs.yPW[::-1].copy(), Pq=Pq)


def _shape(vs: VerticalSlices, interslice: str) -> tuple[np.ndarray, np.ndarray]:
    """X_j = lambda (a_j + b_j E_j); zero on the two end verticals, which
    are free faces (at most water on them)."""
    a, b = _shape_inner(vs, interslice)
    a[0] = a[-1] = b[0] = b[-1] = 0.0
    return a, b


def _shape_inner(vs: VerticalSlices, interslice: str) -> tuple[np.ndarray, np.ndarray]:
    wd = vs.wd
    H = np.maximum(vs.H, 0.0)
    if interslice == "uniform":
        return wd.cs * H - wd.PW * wd.tphis, wd.tphis.copy()
    if interslice == "1973":
        s = np.diff(wd.B, axis=0)
        # inclination of each base, positive where the base dips in the
        # direction of sliding (-x here): the base rises towards +x
        alpha = np.arctan2(s[:, 1], s[:, 0])
        aj = np.zeros(wd.n + 1)
        aj[1:-1] = 0.5 * (alpha[:-1] + alpha[1:])
        aj[0], aj[-1] = alpha[0], alpha[-1]
        phi = np.arctan(wd.tphis)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = vs.gbar
            Ru = np.where(H > 0, wd.PW / (g * H ** 2 / 2.0), 0.0)
            beta = 2.0 * aj - phi
            Kp = (1.0 - np.sin(beta) * ((1.0 - 2.0 * Ru) * np.sin(phi)
                                         + np.where(H > 0, 4.0 * wd.cs * np.cos(phi) / (g * H), 0.0))) \
                / (1.0 + np.sin(beta) * np.sin(phi))
            Q = np.where(H > 0, (Kp - Ru) * g * H ** 2 / 2.0 * wd.tphis + wd.cs * H, 0.0)
        return Q, np.zeros(wd.n + 1)
    raise ValueError(f"interslice must be '1973' or 'uniform', not {interslice!r}")


def _march(vs: VerticalSlices, F: float, lam: float, a: np.ndarray, b: np.ndarray, K: float = 0.0):
    """E, X at every vertical, N on every base, and the moment residual about
    the origin, for given (F, lambda, K).  Conventions of ``brink.sarma``:
    the mass slides to -x; the slice left of vertical j receives -E w - X v,
    the slice right of it +E w + X v, with v = (0, 1), w = (1, 0)."""
    wd = vs.wd
    n = wd.n
    E = np.zeros(n + 1)
    X = np.zeros(n + 1)
    N = np.zeros(n)
    E[0] = wd.PW[0]                    # effective normal force zero at the start
    X[0] = lam * (a[0] + b[0] * E[0])
    v = np.array([0.0, 1.0]); w = np.array([1.0, 0.0])
    for i in range(n):
        s = wd.B[i + 1] - wd.B[i]
        l = float(np.hypot(*s)); s = s / l
        nn = np.array([-s[1], s[0]])
        tb = wd.tphi[i] / F
        # base: N nn + T s, T = (c l + (N - U) tan phi) / F
        # left vertical (j = i): + E_i w + X_i v ; right (j = i + 1): - E w - X v
        # with X_{i+1} = lam (a + b E_{i+1})
        const = ((wd.c[i] * l - wd.U[i] * wd.tphi[i]) / F) * s + E[i] * w + X[i] * v \
            - lam * a[i + 1] * v + np.array([-K * wd.W[i], -wd.W[i]]) + wd.Q[i]
        M = np.column_stack([nn + tb * s, -(w + lam * b[i + 1] * v)])
        try:
            N[i], E[i + 1] = np.linalg.solve(M, -const)
        except np.linalg.LinAlgError:
            return None
        X[i + 1] = lam * (a[i + 1] + b[i + 1] * E[i + 1])
    # moment about the origin of all external forces (z component, x Fy - y Fx)
    l = np.hypot(*np.diff(wd.B, axis=0).T)
    s = np.diff(wd.B, axis=0) / l[:, None]
    nn = np.column_stack([-s[:, 1], s[:, 0]])
    T = (wd.c * l + (N - wd.U) * wd.tphi) / F
    fb = N[:, None] * nn + T[:, None] * s
    mid = 0.5 * (wd.B[:-1] + wd.B[1:])
    Mo = np.sum(mid[:, 0] * fb[:, 1] - mid[:, 1] * fb[:, 0])
    Mo += np.sum(vs.G[:, 0] * (-wd.W) - vs.G[:, 1] * (-K * wd.W))
    Mo += np.sum(vs.Pq[:, 0] * wd.Q[:, 1] - vs.Pq[:, 1] * wd.Q[:, 0])
    # water on the end verticals: +PW w on the first slice, -PW w on the last
    Mo += -vs.yPW[0] * wd.PW[0] - (-vs.yPW[-1] * wd.PW[-1])
    return E, X, N, T, Mo


@dataclass
class Sarma73Result:
    status: str
    factor_of_safety: float | None
    lam: float | None
    interslice: str
    warnings: list = field(default_factory=list)
    forces: dict | None = None
    message: str = ""


def solve(vs: VerticalSlices, interslice: str = "uniform", F0: float = 1.0, lam0: float = 0.5,
          tol: float = 1e-9, max_iter: int = 100) -> Sarma73Result:
    """Factor of safety (K_c = 0) and lambda: E' = 0 on the last vertical and
    moment equilibrium, by Newton's method with a finite-difference Jacobian."""
    a, b = _shape(vs, interslice)
    scale_f = max(1.0, float(np.sum(vs.wd.W)))
    scale_m = scale_f * max(1.0, float(np.ptp(vs.wd.B[:, 0])))

    def res(F, lam):
        m = _march(vs, F, lam, a, b)
        if m is None:
            return None
        E, X, N, T, Mo = m
        return np.array([(E[-1] - vs.wd.PW[-1]) / scale_f, Mo / scale_m])

    x = np.array([F0, lam0], dtype=float)
    for it in range(1, max_iter + 1):
        r = res(*x)
        if r is None or not np.all(np.isfinite(r)):
            return Sarma73Result("no_solution", None, None, interslice, message="singular slice system")
        if np.max(np.abs(r)) < tol:
            break
        J = np.zeros((2, 2))
        for k in range(2):
            h = 1e-7 * max(1.0, abs(x[k]))
            xp = x.copy(); xp[k] += h
            rp = res(*xp)
            if rp is None:
                return Sarma73Result("no_solution", None, None, interslice, message="singular slice system")
            J[:, k] = (rp - r) / h
        try:
            dx = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return Sarma73Result("no_solution", None, None, interslice, message="singular Jacobian")
        # damped step: keep F positive
        t = 1.0
        while x[0] + t * dx[0] <= 0.05 and t > 1e-4:
            t *= 0.5
        x = x + t * dx
    else:
        return Sarma73Result("not_converged", None, None, interslice,
                             message=f"no convergence in {max_iter} iterations")
    F, lam = float(x[0]), float(x[1])
    E, X, N, T, Mo = _march(vs, F, lam, a, b)
    wd = vs.wd
    warn = []
    Eeff = E - wd.PW
    if np.any(Eeff[1:-1] < -1e-6 * scale_f):
        warn.append("tension: negative effective interslice normal force on some verticals")
    if np.any(N - wd.U < -1e-6 * scale_f):
        warn.append("tension: negative effective base normal force on some slices")
    H = np.maximum(vs.H, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        FL = np.where(np.abs(X) > 1e-12, (wd.cs * H + Eeff * wd.tphis) / X, np.inf)
    if np.any((FL[1:-1] < 1.0) & np.isfinite(FL[1:-1])):
        warn.append("local factor of safety below 1 on some verticals (paper eq. 24)")
    out = {"E": E, "X": X, "N": N, "T": T, "E_eff": Eeff, "N_eff": N - wd.U, "F_local": FL}
    if wd.mirrored:
        out = {k: v[::-1].copy() for k, v in out.items()}
    return Sarma73Result("converged", F, lam, interslice, warn, out)
