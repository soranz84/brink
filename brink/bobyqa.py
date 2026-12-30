"""Bound-constrained derivative-free minimisation by quadratic interpolation
in a trust region (brink's own implementation, 10 Dec 2026).

The method follows the published description of BOBYQA (M. J. D. Powell,
"The BOBYQA algorithm for bound constrained optimization without
derivatives", Report DAMTP 2009/NA06, University of Cambridge, 2009) and of
the least Frobenius norm updating of quadratic models (M. J. D. Powell,
"Least Frobenius norm updating of quadratic models that satisfy
interpolation conditions", Math. Program. 100, 183-215, 2004).  No code was
copied from Powell's Fortran or from any other implementation; it is written
for clarity, not speed, and differs from Powell's algorithm where stated.

Algorithm
---------
* ``m = 2n + 1`` interpolation points.  The first is ``x0``; the others are
  ``x0 +- rhobeg e_i`` (shifted inside the bounds as in Powell's report:
  a coordinate on or near a bound gets both steps on the free side).
* The quadratic model ``Q(x_opt + d) = c + g.d + d.G.d/2`` interpolates ``f``
  at the ``m`` points.  When it is rebuilt, the change of ``G`` has the least
  Frobenius norm among all interpolating models (Powell 2004): with
  ``s_j = y_j - x_opt``,  ``G = G_old + sum_j lam_j s_j s_j^T``, where
  ``(lam, c', g')`` solve the ``(m+n+1)`` system
  ``[A 1 S; 1^T 0 0; S^T 0 0] [lam; c'; g'] = [f - Q_old(y); 0; 0]`` with
  ``A_ij = (s_i.s_j)^2 / 2``.  Powell updates the inverse of this matrix in
  ``O(m^2)`` per iteration; here it is solved directly (``O(m^3)``, which is
  negligible against a limit-equilibrium evaluation for ``n <= 70``).
* Trust-region step: ``min Q`` in ``||d|| <= delta`` and the bounds, by
  truncated conjugate gradients in which a variable that reaches a bound is
  fixed and the iteration restarted (the first stage of Powell's TRSBOX; his
  further search on the trust-region boundary is omitted).
* Ratio ``r = (f_opt - f_new) / (Q(0) - Q(d))`` and radius update as in the
  report: ``r <= 0.1``: ``delta = min(delta/2, ||d||)``; ``r <= 0.7``:
  ``delta = max(delta/2, ||d||)``; else ``delta = max(delta/2, 2||d||)``;
  ``delta <= 1.5 rho`` is set to ``rho``.
* The point replaced by a new one maximises
  ``|l_t(x_new)| max(1, ||y_t - x_opt||^2 / delta^2)`` (``l_t`` the Lagrange
  function of the minimum-norm interpolation; Powell uses the full
  denominator ``alpha beta + tau^2`` of his updating formula with the same
  distance weighting).
* Geometry step (in the spirit of Powell's ALTMOV, first stage only): when a
  step fails and a point lies farther than ``2 delta`` from ``x_opt``, the
  farthest point is moved to maximise ``|l_t|`` on the lines through
  ``x_opt`` and the other interpolation points, within a radius
  ``max(min(dist/10, delta), rho)`` and the bounds.
* ``rho`` (the resolution) is reduced as in the report: to ``rhoend`` when
  ``rho <= 16 rhoend``, to ``sqrt(rho rhoend)`` when ``rho <= 250 rhoend``,
  otherwise to ``rho / 10``; ``delta`` becomes ``max(rho_old/2, rho)``.
  The run ends at ``rhoend`` or ``maxfun``
  evaluations.

brink's own addition: ``f`` may return ``None`` (an inadmissible point, e.g.
a slip surface that leaves the soil).  Such a point never enters the
interpolation set; a failed trust-region step is treated as a step with
``r <= 0``, and a failed geometry step leaves the set unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class BobyqaResult:
    x: np.ndarray
    f: float
    nfev: int
    rho: float
    message: str
    history: list = field(default_factory=list)


def _kkt(S: np.ndarray) -> np.ndarray:
    m, n = S.shape
    W = np.zeros((m + n + 1, m + n + 1))
    W[:m, :m] = 0.5 * (S @ S.T) ** 2
    W[:m, m] = W[m, :m] = 1.0
    W[:m, m + 1:] = S
    W[m + 1:, :m] = S.T
    return W


def _pinv(K: np.ndarray) -> np.ndarray:
    """Pseudo-inverse; all NaN when its SVD does not converge, which LAPACK
    can report for a finite matrix too (#084 cz-0, 29 Dec 2026)."""
    try:
        return np.linalg.pinv(K, rcond=1e-12)
    except np.linalg.LinAlgError:
        return np.full(K.T.shape, np.nan)


def _trust_step(g, G, delta, lo, hi):
    """Approximate ``min g.d + d.G.d/2`` in ``||d|| <= delta``, ``lo <= d <= hi``
    (``lo <= 0 <= hi``) by truncated CG with bound fixing."""
    n = len(g)
    d = np.zeros(n)
    free = np.ones(n, bool)
    # variables on a bound with the gradient pushing outward stay fixed
    free &= ~((d <= lo + 1e-14) & (g > 0))
    free &= ~((d >= hi - 1e-14) & (g < 0))
    for _restart in range(n + 1):
        r = -(g + G @ d)
        r[~free] = 0.0
        p = r.copy()
        rr = float(r @ r)
        if rr <= 1e-30:
            return d
        hit_bound = False
        for _it in range(int(free.sum())):
            Gp = G @ p
            pGp = float(p @ Gp)
            # largest step to the trust-region boundary
            dp, pp, dd = float(d @ p), float(p @ p), float(d @ d)
            disc = dp * dp + pp * (delta * delta - dd)
            a_tr = (-dp + math.sqrt(max(disc, 0.0))) / pp if pp > 0 else 0.0
            # largest step to a bound
            with np.errstate(divide="ignore", invalid="ignore"):
                a_up = np.where(p > 0, (hi - d) / p, np.inf)
                a_lo = np.where(p < 0, (lo - d) / p, np.inf)
            a_b_all = np.minimum(a_up, a_lo)
            a_b_all[~free] = np.inf
            ib = int(np.argmin(a_b_all))
            a_b = float(a_b_all[ib])
            a_cg = rr / pGp if pGp > 0 else np.inf
            a = min(a_cg, a_tr, a_b)
            d = d + a * p
            if a == a_b and a_b <= a_tr:
                d[ib] = hi[ib] if p[ib] > 0 else lo[ib]
                free[ib] = False
                hit_bound = True
                break
            if a == a_tr:
                return d                      # on the trust-region boundary
            r = r - a * Gp
            r[~free] = 0.0
            rr_new = float(r @ r)
            if rr_new <= 1e-20 * max(1.0, float(g @ g)):
                return d
            p = r + (rr_new / rr) * p
            p[~free] = 0.0
            rr = rr_new
        if not hit_bound:
            return d
        if not free.any():
            return d
    return d


def bobyqa(f, x0, lower, upper, rhobeg: float, rhoend: float = 1e-6,
           maxfun: int | None = None, f0: float | None = None) -> BobyqaResult:
    """Minimise ``f`` (returns a float, or ``None`` when inadmissible) from
    ``x0`` within ``lower <= x <= upper``.  ``rhobeg``/``rhoend`` are the
    initial and final trust-region resolutions (in the units of ``x``).
    ``f0`` is ``f(x0)`` if already known."""
    x0 = np.asarray(x0, float).copy()
    lower = np.asarray(lower, float)
    upper = np.asarray(upper, float)
    n = len(x0)
    if np.any(upper - lower < 2 * rhobeg):
        rhobeg = max(min(rhobeg, 0.5 * float(np.min(upper - lower))), rhoend)
    x0 = np.clip(x0, lower, upper)
    m = 2 * n + 1
    maxfun = maxfun or 100 * (n + 1)
    nf = 0

    def call(x):
        nonlocal nf
        nf += 1
        v = f(x)
        if v is None or not np.isfinite(v):
            return None
        return float(v)

    fx0 = call(x0) if f0 is None else float(f0)
    if fx0 is None:
        return BobyqaResult(x0, None, nf, rhobeg, "f(x0) inadmissible")
    # initial points (Powell's shifted steps near the bounds)
    Y = [x0.copy()]
    F = [fx0]
    for i in range(n):
        lo_room, hi_room = x0[i] - lower[i], upper[i] - x0[i]
        if lo_room < rhobeg:
            steps = (rhobeg, 2 * rhobeg) if lo_room <= 0.5 * rhobeg else (rhobeg, -lo_room)
        elif hi_room < rhobeg:
            steps = (-rhobeg, -2 * rhobeg) if hi_room <= 0.5 * rhobeg else (-rhobeg, hi_room)
        else:
            steps = (rhobeg, -rhobeg)
        for s in steps:
            for frac in (1.0, 0.5, 0.25):
                y = x0.copy()
                y[i] = np.clip(x0[i] + frac * s, lower[i], upper[i])
                if abs(y[i] - x0[i]) < 1e-12 * max(1.0, rhobeg):
                    continue
                fy = call(y)
                if fy is not None:
                    Y.append(y)
                    F.append(fy)
                    break
    Y = np.array(Y)
    F = np.array(F)
    if len(Y) < n + 2:
        k = int(np.argmin(F))
        return BobyqaResult(Y[k], float(F[k]), nf, rhobeg,
                            "too few admissible initial points")
    m = len(Y)                    # 2n+1 unless initial points were inadmissible
    kopt = int(np.argmin(F))
    rho = delta = rhobeg
    # model about x_opt: c, g, G (G kept from the previous model)
    G = np.zeros((n, n))
    gq = np.zeros(n)
    cq = 0.0
    xc = Y[kopt].copy()           # centre of the stored model
    history = [float(F[kopt])]
    message = "rhoend reached"

    def build(G_old, g_old, c_old, xc_old, kopt):
        xo = Y[kopt]
        # old model re-centred at x_opt
        dc = xo - xc_old
        g0 = g_old + G_old @ dc
        c0 = c_old + g_old @ dc + 0.5 * dc @ G_old @ dc
        S = Y - xo
        r = F - (c0 + S @ g0 + 0.5 * np.einsum("ij,jk,ik->i", S, G_old, S))
        # the inverse of the KKT matrix gives the model and every Lagrange
        # function (Powell's H); it is formed afresh, not updated
        # (pseudo-inverse when points nearly coincide: the matrix is then
        # ill-conditioned and its inverse overflows; seen in the batch, 10 Dec)
        K = _kkt(S)
        with np.errstate(all="ignore"):
            try:
                W = np.linalg.inv(K)
                # (only non-finite values count as failure: near convergence
                # the matrix is legitimately badly scaled, ~rho^4)
                ok = bool(np.all(np.isfinite(W)))
            except np.linalg.LinAlgError:
                ok = False
            if not ok:
                W = _pinv(K)
            sol = W[:, :m] @ r
        if not np.all(np.isfinite(sol)):
            # give up the old model (the update cannot be computed)
            G_old = np.zeros_like(G_old)
            g0 = np.zeros_like(g0)
            c0 = 0.0
            with np.errstate(all="ignore"):
                W = _pinv(K)
                sol = W[:, :m] @ F
            if np.all(np.isfinite(W)):
                sol = np.nan_to_num(sol, nan=0.0, posinf=0.0, neginf=0.0)
            # else: no inverse at all; the linear model below is used
        lam, c1, g1 = sol[:m], sol[m], sol[m + 1:]
        with np.errstate(all="ignore"):
            Gn = G_old + (S.T * lam) @ S
        if not (np.all(np.isfinite(Gn)) and np.all(np.isfinite(g0 + g1))):
            # a degenerate model: a linear one through the points instead
            Gn = np.zeros_like(G_old)
            g1, *_ = np.linalg.lstsq(S, F - F[kopt], rcond=None)
            return Gn, g1, float(F[kopt]), xo.copy(), np.nan_to_num(W), S
        return Gn, g0 + g1, c0 + c1, xo.copy(), W, S

    def lagrange(W, S, x, xo):
        """Values at the points ``x`` (rows) of all Lagrange functions
        (``W`` the inverse KKT matrix): shape (len(x), m)."""
        dx = np.atleast_2d(x) - xo
        w = np.hstack([0.5 * (dx @ S.T) ** 2, np.ones((len(dx), 1)), dx])
        return w @ W[:m].T

    def next_rho(rho):
        if rho <= 16 * rhoend:
            return rhoend
        if rho <= 250 * rhoend:
            return math.sqrt(rho * rhoend)
        return 0.1 * rho

    loops = 0
    while True:
        # every pass evaluates f or reduces rho; the counter only guards that
        loops += 1
        if nf >= maxfun or loops > 4 * maxfun:
            message = "maxfun reached"
            break
        G, gq, cq, xc, W, S = build(G, gq, cq, xc, kopt)
        xo = Y[kopt]
        d = _trust_step(gq, G, delta, lower - xo, upper - xo)
        dn = float(np.linalg.norm(d))
        far = np.linalg.norm(S, axis=1)
        if dn < 0.5 * rho:
            # short step: improve the geometry or refine the resolution
            if far.max() > 2.0 * rho and _geometry_step(f, call, Y, F, W, S, kopt, far, delta,
                                                        rho, lower, upper, lagrange):
                kopt = int(np.argmin(F))
                continue
            if rho <= rhoend * (1 + 1e-12):
                break
            rho_old, rho = rho, next_rho(rho)
            delta = max(0.5 * rho_old, rho)
            continue
        pred = -(gq @ d + 0.5 * d @ G @ d)
        xn = np.clip(xo + d, lower, upper)
        fn = call(xn)
        if fn is None:
            ratio = -1.0
        else:
            ratio = (F[kopt] - fn) / pred if pred > 0 else -1.0
        if ratio <= 0.1:
            delta = min(0.5 * delta, dn)
        elif ratio <= 0.7:
            delta = max(0.5 * delta, dn)
        else:
            delta = max(0.5 * delta, 2.0 * dn)
        if delta <= 1.5 * rho:
            delta = rho
        if fn is not None:
            ell = lagrange(W, S, xn, xo)[0]
            wgt = np.maximum(1.0, (far / max(delta, rho)) ** 2)
            score = np.abs(ell) * wgt
            if fn >= F[kopt]:
                score[kopt] = -1.0
            t = int(np.argmax(score))
            if score[t] > 0:
                Y[t] = xn
                F[t] = fn
            if fn < F[kopt]:
                kopt = t
                history.append(fn)
        if ratio > 0.1:
            continue
        # a poor step: geometry, else a smaller rho
        far = np.linalg.norm(Y - Y[kopt], axis=1)
        if far.max() > 2.0 * delta:
            G, gq, cq, xc, W, S = build(G, gq, cq, xc, kopt)
            if _geometry_step(f, call, Y, F, W, S, kopt, far, delta, rho, lower, upper, lagrange):
                kopt = int(np.argmin(F))
                continue
        if delta > rho:
            continue
        if rho <= rhoend * (1 + 1e-12):
            break
        rho_old, rho = rho, next_rho(rho)
        delta = max(0.5 * rho_old, rho)
    k = int(np.argmin(F))
    return BobyqaResult(Y[k].copy(), float(F[k]), nf, rho, message, history)


def _geometry_step(f, call, Y, F, W, S, kopt, far, delta, rho, lower, upper, lagrange):
    """Move the interpolation point farthest from x_opt to where its Lagrange
    function is largest in magnitude on the lines through x_opt and the
    other points (radius ``max(min(dist/10, delta), rho)``, within bounds)."""
    t = int(np.argmax(far))
    if t == kopt:
        return False
    xo = Y[kopt]
    rad = max(min(0.1 * far[t], delta), rho)
    U = np.delete(Y, kopt, axis=0) - xo
    nu = np.linalg.norm(U, axis=1)
    U = U[nu > 0] / nu[nu > 0, None]
    X = np.vstack([np.clip(xo + a * U, lower, upper) for a in (rad, -rad, 0.5 * rad, -0.5 * rad)])
    X = X[np.linalg.norm(X - xo, axis=1) >= 0.1 * rho]
    if not len(X):
        return False
    v = np.abs(lagrange(W, S, X, xo)[:, t])
    best = X[int(np.argmax(v))]
    fb = call(best)
    if fb is None:
        return False
    Y[t] = best
    F[t] = fb
    return True
