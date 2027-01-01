"""Compiled inner loops of the Morgenstern--Price (Spencer, GLE) solver.

The two functions below are the slice march of :func:`brink.lem._march_flat`
and the many-lambda scan of :func:`brink.lem._E_vec`, written as plain
loops over float64 arrays so that numba can compile them.  They perform the
same floating-point operations in the same order as the Python versions
(no ``fastmath``), so the results agree to round-off; this is checked by
``tests/test_kernels.py`` against the Python implementation.

numba is installed with brink where it has ready-made packages
(``pyproject.toml``).  Without it ``HAVE_NUMBA`` is False and :mod:`brink.lem`
keeps using its pure-Python loops (same results, slower).
"""
from __future__ import annotations

import numpy as np

try:  # pragma: no cover - depends on the environment
    from numba import njit
    HAVE_NUMBA = True
except ImportError:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f


@njit(cache=True, nogil=True)
def march(ca, sa, W, u, c, t, l, H, fb, F, lam, N_out):
    """One slice march at (F, lambda).

    Returns ``(ok, sum(S) - sum(W sin a), E_closure)``; ``ok`` is False where
    a slice base degenerates (the Python version returns ``None``).  The
    effective base normals are written to ``N_out``.
    """
    n = ca.shape[0]
    E_prev = 0.0
    X_prev = 0.0
    invF = 1.0 / F
    S = np.empty(n)
    for i in range(n):
        A = ca[i] + sa[i] * t[i] * invF
        if A <= 1e-9:
            return False, 0.0, 0.0
        B = c[i] * l[i] * invF
        ca_l = ca[i] * l[i]
        R0 = W[i] + X_prev - u[i] * ca_l - B * sa[i]
        P = (ca[i] * t[i] * invF - sa[i]) / A
        k = lam * fb[i]
        C = E_prev + B * ca[i] - u[i] * sa[i] * l[i] + P * R0 + H[i]
        den = 1.0 + k * P
        if abs(den) <= 1e-12:
            return False, 0.0, 0.0
        X_i = k * C / den
        N_i = (R0 - X_i) / A
        S_i = B + t[i] * N_i * invF
        E_prev = E_prev + S_i * ca[i] - (N_i + u[i] * l[i]) * sa[i] + H[i]
        X_prev = X_i
        N_out[i] = N_i
        S[i] = S_i
    s_sum = 0.0
    w_sin = 0.0
    for i in range(n):
        s_sum += S[i]
        w_sin += W[i] * sa[i]
    return True, s_sum - w_sin, E_prev


@njit(cache=True, nogil=True)
def e_scan(ca, sa, W, u, c, t, l, H, fb, F, lams):
    """Closing interslice force E for each lambda in ``lams``; NaN where the
    march degenerates (as :func:`brink.lem._E_vec`)."""
    n = ca.shape[0]
    m = lams.shape[0]
    out = np.empty(m)
    invF = 1.0 / F
    for i in range(n):                     # lambda-independent degeneracy
        if ca[i] + sa[i] * t[i] * invF <= 1e-9:
            out[:] = np.nan
            return out
    for j in range(m):
        lam = lams[j]
        E_prev = 0.0
        X_prev = 0.0
        bad = False
        for i in range(n):
            A = ca[i] + sa[i] * t[i] * invF
            B = c[i] * l[i] * invF
            ca_l = ca[i] * l[i]
            R0 = W[i] + X_prev - u[i] * ca_l - B * sa[i]
            P = (ca[i] * t[i] * invF - sa[i]) / A
            k = lam * fb[i]
            C = E_prev + B * ca[i] - u[i] * sa[i] * l[i] + P * R0 + H[i]
            den = 1.0 + k * P
            if abs(den) <= 1e-12:
                bad = True
                break
            X_i = k * C / den
            N_i = (R0 - X_i) / A
            S_i = B + t[i] * N_i * invF
            E_prev = E_prev + S_i * ca[i] - (N_i + u[i] * l[i]) * sa[i] + H[i]
            X_prev = X_i
        out[j] = np.nan if bad else E_prev
    return out


@njit(cache=True, nogil=True)
def march_floor(ca, sa, W, u, c, t, l, H, fb, F, lam, N_out, S_out):
    """:func:`march` with the base shear strength floored at zero
    (lem.MP_STRENGTH_FLOOR): a slice whose strength c l + N' tan(phi) comes
    out negative is solved again with no base strength (c = tan(phi) = 0),
    so it carries no base shear.  Returns ``(ok, sum(S) - sum(W sin a),
    E_closure)``; N' and S are written to ``N_out`` and ``S_out``.  The same
    operations as lem._march_floor_py."""
    n = ca.shape[0]
    E_prev = 0.0
    X_prev = 0.0
    invF = 1.0 / F
    for i in range(n):
        A = ca[i] + sa[i] * t[i] * invF
        if A <= 1e-9:
            return False, 0.0, 0.0
        X_i = 0.0
        N_i = 0.0
        S_i = 0.0
        for floored in range(2):
            ti = t[i] if floored == 0 else 0.0
            ci = c[i] if floored == 0 else 0.0
            A = ca[i] + sa[i] * ti * invF
            B = ci * l[i] * invF
            R0 = W[i] + X_prev - u[i] * ca[i] * l[i] - B * sa[i]
            P = (ca[i] * ti * invF - sa[i]) / A
            k = lam * fb[i]
            C = E_prev + B * ca[i] - u[i] * sa[i] * l[i] + P * R0 + H[i]
            den = 1.0 + k * P
            if abs(den) <= 1e-12:
                return False, 0.0, 0.0
            X_i = k * C / den
            N_i = (R0 - X_i) / A
            S_i = B + ti * N_i * invF
            if floored == 1 or c[i] * l[i] + t[i] * N_i >= 0.0:
                break
        E_prev = E_prev + S_i * ca[i] - (N_i + u[i] * l[i]) * sa[i] + H[i]
        X_prev = X_i
        N_out[i] = N_i
        S_out[i] = S_i
    s_sum = 0.0
    w_sin = 0.0
    for i in range(n):
        s_sum += S_out[i]
        w_sin += W[i] * sa[i]
    return True, s_sum - w_sin, E_prev


@njit(cache=True, nogil=True)
def e_scan_floor(ca, sa, W, u, c, t, l, H, fb, F, lams):
    """Closing force E for each lambda with the strength floor
    (:func:`march_floor`); NaN where the march degenerates."""
    n = ca.shape[0]
    m = lams.shape[0]
    out = np.empty(m)
    N = np.empty(n)
    S = np.empty(n)
    for j in range(m):
        ok, r, E = march_floor(ca, sa, W, u, c, t, l, H, fb, F, lams[j], N, S)
        out[j] = E if ok else np.nan
    return out


@njit(cache=True, nogil=True)
def e_one(ca, sa, W, u, c, t, l, H, fb, F, lam):
    """(ok, E): closing force at one lambda; ok False where the march
    degenerates.  Same operations as :func:`march` (and :func:`e_scan`)."""
    n = ca.shape[0]
    invF = 1.0 / F
    E_prev = 0.0
    X_prev = 0.0
    for i in range(n):
        A = ca[i] + sa[i] * t[i] * invF
        if A <= 1e-9:
            return False, 0.0
        B = c[i] * l[i] * invF
        ca_l = ca[i] * l[i]
        R0 = W[i] + X_prev - u[i] * ca_l - B * sa[i]
        P = (ca[i] * t[i] * invF - sa[i]) / A
        k = lam * fb[i]
        C = E_prev + B * ca[i] - u[i] * sa[i] * l[i] + P * R0 + H[i]
        den = 1.0 + k * P
        if abs(den) <= 1e-12:
            return False, 0.0
        X_i = k * C / den
        N_i = (R0 - X_i) / A
        S_i = B + t[i] * N_i * invF
        E_prev = E_prev + S_i * ca[i] - (N_i + u[i] * l[i]) * sa[i] + H[i]
        X_prev = X_i
    return True, E_prev


@njit(cache=True, nogil=True)
def bracket_scan(ca, sa, W, u, c, t, l, H, fb, F, lam0, e0, direction, lam_max):
    """First sign change of E(lambda) stepping from ``lam0`` in ``direction``
    by 0.05 up to |lambda| <= ``lam_max``, skipping degenerate marches.

    The lambda sequence (repeated addition) and the sign-change rule are those
    of ``collect_brackets`` in :func:`brink.lem._solve_lambda`; the scan
    stops at the first bracket, as that loop does.  Returns (found, a, b).
    """
    lam = lam0 + direction * 0.05
    prev_lam = lam0
    prev_val = e0
    while abs(lam) <= lam_max:
        ok, val = e_one(ca, sa, W, u, c, t, l, H, fb, F, lam)
        if not ok:
            val = np.nan
        if val == val:
            if prev_val * val <= 0.0:
                if prev_lam < lam:
                    return True, prev_lam, lam
                return True, lam, prev_lam
            prev_lam = lam
            prev_val = val
        lam += direction * 0.05
    return False, 0.0, 0.0


# ---------------------------------------------------------------------------
# Brent's method for E(lambda) = 0 on a bracket.
#
# ``_brent_e`` follows the algorithm of SciPy's ``brentq`` (scipy/optimize/
# Zeros/brentq.c): the same steps, tests and update order, so that on the same
# function it visits the same iterates and returns the same root (checked
# against scipy.optimize.brentq in tests/test_kernels.py).  That code is
#
#   Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
#   All rights reserved.  Licensed under the BSD 3-Clause licence:
#   redistribution and use in source and binary forms, with or without
#   modification, are permitted provided that (1) redistributions of source
#   code retain the above copyright notice, this list of conditions and the
#   following disclaimer; (2) redistributions in binary form reproduce them
#   in the documentation; (3) neither the name of the copyright holder nor
#   the names of its contributors are used to endorse or promote derived
#   products without specific prior written permission.  THIS SOFTWARE IS
#   PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS
#   OR IMPLIED WARRANTIES ... ARE DISCLAIMED (full text: SciPy's LICENSE.txt).
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _brent_e(ca, sa, W, u, c, t, l, H, fb, F, xa, xb, xtol, rtol, maxiter):
    """Brent root of E(lambda) on [xa, xb].

    Returns (code, root): code 1 converged; 0 a march degenerated (SciPy
    run: the callback raised); 2 same signs (ValueError); 3 not converged in
    ``maxiter`` iterations (RuntimeError with disp=True).
    """
    xpre = xa
    xcur = xb
    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0
    ok, fpre = e_one(ca, sa, W, u, c, t, l, H, fb, F, xpre)
    if not ok:
        return 0, 0.0
    ok, fcur = e_one(ca, sa, W, u, c, t, l, H, fb, F, xcur)
    if not ok:
        return 0, 0.0
    if fpre == 0.0:
        return 1, xpre
    if fcur == 0.0:
        return 1, xcur
    if np.signbit(fpre) == np.signbit(fcur):
        return 2, 0.0
    for _ in range(maxiter):
        if fpre != 0.0 and fcur != 0.0 and np.signbit(fpre) != np.signbit(fcur):
            xblk = xpre
            fblk = fpre
            spre = xcur - xpre
            scur = spre
        if abs(fblk) < abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0.0 or abs(sbis) < delta:
            return 1, xcur
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)          # interpolate
            else:
                dpre = (fpre - fcur) / (xpre - xcur)                  # extrapolate
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre = scur                                            # good short step
                scur = stry
            else:
                spre = sbis                                            # bisect
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        ok, fcur = e_one(ca, sa, W, u, c, t, l, H, fb, F, xcur)
        if not ok:
            return 0, 0.0
    return 3, xcur


@njit(cache=True, nogil=True)
def lambda_root_floor(ca, sa, W, u, c, t, l, H, fb, F, xa, xb, xtol, rtol, maxiter):
    """Brent root of E(lambda) on [xa, xb] with the strength floor
    (:func:`march_floor`): the iteration of :func:`_brent_e` (SciPy's
    ``brentq``, licence above).  Returns (ok, root, E(root)); ok False where
    a march degenerates, the signs agree or the iterations run out."""
    n = ca.shape[0]
    N = np.empty(n)
    S = np.empty(n)
    xpre = xa
    xcur = xb
    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0
    ok, _r, fpre = march_floor(ca, sa, W, u, c, t, l, H, fb, F, xpre, N, S)
    if not ok:
        return False, 0.0, 0.0
    ok, _r, fcur = march_floor(ca, sa, W, u, c, t, l, H, fb, F, xcur, N, S)
    if not ok:
        return False, 0.0, 0.0
    if fpre == 0.0:
        return True, xpre, fpre
    if fcur == 0.0:
        return True, xcur, fcur
    if np.signbit(fpre) == np.signbit(fcur):
        return False, 0.0, 0.0
    for _ in range(maxiter):
        if fpre != 0.0 and fcur != 0.0 and np.signbit(fpre) != np.signbit(fcur):
            xblk = xpre
            fblk = fpre
            spre = xcur - xpre
            scur = spre
        if abs(fblk) < abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0.0 or abs(sbis) < delta:
            return True, xcur, fcur
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)          # interpolate
            else:
                dpre = (fpre - fcur) / (xpre - xcur)                  # extrapolate
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre = scur                                            # good short step
                scur = stry
            else:
                spre = sbis                                            # bisect
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        ok, _r, fcur = march_floor(ca, sa, W, u, c, t, l, H, fb, F, xcur, N, S)
        if not ok:
            return False, 0.0, 0.0
    return False, xcur, fcur


@njit(cache=True, nogil=True)
def lambda_root(ca, sa, W, u, c, t, l, H, fb, F, a, b, rtol):
    """The ``bisect`` step of :func:`brink.lem._solve_lambda` for one
    bracket [a, b]: Brent's method (``_brent_e``; xtol 1e-12, 100 iterations),
    and plain bisection (60 halvings) from the original bracket when Brent
    fails.  Returns (code, root, residual): code 0 no root (Python returns
    (None, None)); 1 root with residual E(root); 2 root whose E cannot be
    evaluated (Python: residual None)."""
    ok, fa = e_one(ca, sa, W, u, c, t, l, H, fb, F, a)
    if not ok:
        return 0, 0.0, 0.0
    ok_b, fb_ = e_one(ca, sa, W, u, c, t, l, H, fb, F, b)
    if ok_b and fa * fb_ <= 0.0:
        code, root = _brent_e(ca, sa, W, u, c, t, l, H, fb, F, a, b, 1e-12, rtol, 100)
        if code == 1:
            ok_r, res = e_one(ca, sa, W, u, c, t, l, H, fb, F, root)
            if ok_r:
                return 1, root, res
            return 2, root, 0.0
    for _ in range(60):
        mid = 0.5 * (a + b)
        ok_m, fm = e_one(ca, sa, W, u, c, t, l, H, fb, F, mid)
        if not ok_m:
            return 0, 0.0, 0.0
        if fa * fm <= 0.0:
            b = mid
        else:
            a = mid
            fa = fm
        if abs(b - a) < 1e-12:
            break
    root = 0.5 * (a + b)
    ok_r, res = e_one(ca, sa, W, u, c, t, l, H, fb, F, root)
    if ok_r:
        return 1, root, res
    return 2, root, 0.0


# ---------------------------------------------------------------------------
# Sum with numpy's rounding.  numpy's float64 ``np.sum`` of a contiguous 1-D
# array uses pairwise summation (blocks of 8 partial sums, recursive split
# above 128 elements); a plain loop rounds differently.  This reproduces it so
# that the compiled Bishop / Janbu iterations return numpy's bits (checked
# against np.sum in tests/test_kernels.py for every length up to 1000).
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _pw_leaf(a, lo, n):
    """numpy's pairwise_sum for n <= 128 (8 partial sums), elements lo..lo+n."""
    if n < 8:
        res = -0.0
        for i in range(lo, lo + n):
            res += a[i]
        return res
    r0 = a[lo]; r1 = a[lo + 1]; r2 = a[lo + 2]; r3 = a[lo + 3]
    r4 = a[lo + 4]; r5 = a[lo + 5]; r6 = a[lo + 6]; r7 = a[lo + 7]
    i = 8
    while i < n - (n % 8):
        r0 += a[lo + i]; r1 += a[lo + i + 1]; r2 += a[lo + i + 2]; r3 += a[lo + i + 3]
        r4 += a[lo + i + 4]; r5 += a[lo + i + 5]; r6 += a[lo + i + 6]; r7 += a[lo + i + 7]
        i += 8
    res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
    while i < n:
        res += a[lo + i]
        i += 1
    return res


@njit(cache=True, nogil=True)
def np_sum(a):
    """``np.sum(a)`` for a contiguous float64 vector, same rounding.

    numpy splits a block of more than 128 elements at n/2 (rounded down to a
    multiple of 8) and adds the two halves' sums.  The same tree is evaluated
    here without recursion (an explicit post-order stack): a recursive
    function made numba's on-disk cache crash on reload (29 Nov 2026)."""
    n = a.shape[0]
    if n <= 128:
        return _pw_leaf(a, 0, n)
    st_lo = np.empty(128, np.int64)
    st_n = np.empty(128, np.int64)
    st_v = np.empty(128, np.int64)
    vals = np.empty(128)
    sp = 0
    vp = 0
    st_lo[0] = 0; st_n[0] = n; st_v[0] = 0; sp = 1
    while sp > 0:
        sp -= 1
        lo = st_lo[sp]; m = st_n[sp]; vis = st_v[sp]
        if m <= 128:
            vals[vp] = _pw_leaf(a, lo, m)
            vp += 1
        elif vis == 0:
            m2 = m // 2
            m2 -= m2 % 8
            st_lo[sp] = lo; st_n[sp] = m; st_v[sp] = 1; sp += 1
            st_lo[sp] = lo + m2; st_n[sp] = m - m2; st_v[sp] = 0; sp += 1
            st_lo[sp] = lo; st_n[sp] = m2; st_v[sp] = 0; sp += 1
        else:
            r = vals[vp - 1]
            l_ = vals[vp - 2]
            vp -= 2
            vals[vp] = l_ + r
            vp += 1
    return vals[0]


# ---------------------------------------------------------------------------
# Bishop and Janbu-simplified fixed-point iterations (lem.bishop_solve,
# lem.janbu_simplified_solve): the same operations in the same order, sums
# with numpy's rounding.  Status codes: 0 converged, 1 m_alpha, 2 non-positive,
# 3 trivial root, 4 not converged.
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def bishop_iter(ca, sa, t, w_eff, resist_c, ul, driving, f, tol, max_iter, f_trivial):
    n = ca.shape[0]
    m_a = np.empty(n)
    tmp = np.empty(n)
    for it in range(1, max_iter + 1):
        bad = False
        for i in range(n):
            m_a[i] = ca[i] + sa[i] * t[i] / f
            if m_a[i] <= 1e-9:
                bad = True
        if bad:
            f *= 1.5
            if f > 1e6:
                return 1, f, it
            continue
        for i in range(n):
            n_eff = (w_eff[i] - resist_c[i] * sa[i] / f) / m_a[i]
            # shear strength of a base floored at zero (lem.STRENGTH_FLOOR);
            # ``ul`` is unused since that rule replaced the tension rule
            s_i = resist_c[i] + n_eff * t[i]
            tmp[i] = s_i if s_i > 0.0 else 0.0
        f_new = np_sum(tmp) / driving
        if not np.isfinite(f_new) or f_new <= 0.0:
            return 2, f_new, it
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            if f_new < f_trivial:
                return 3, f_new, it
            return 0, f_new, it
        f = 0.5 * (f + f_new)
    return 4, f, max_iter


@njit(cache=True, nogil=True)
def janbu_iter(cos2, tan_a, tphi, num, num_c, cl, ul, driving, f, tol, max_iter, f_trivial):
    n = cos2.shape[0]
    tmp = np.empty(n)
    for it in range(1, max_iter + 1):
        bad = False
        for i in range(n):
            d = cos2[i] * (1.0 + tan_a[i] * tphi[i] / f)
            if d <= 1e-9:
                bad = True
            # (c l + N' tan(phi)) / cos(a), the base shear strength floored
            # at zero (lem.STRENGTH_FLOOR; num_c, cl, ul unused since then)
            tmp[i] = num[i] / d
            if tmp[i] < 0.0:
                tmp[i] = 0.0
        if bad:
            f *= 1.5
            if f > 1e6:
                return 1, f, it
            continue
        f_new = np_sum(tmp) / driving
        if not np.isfinite(f_new) or f_new <= 0.0:
            return 2, f_new, it
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            if f_new < f_trivial:
                return 3, f_new, it
            return 0, f_new, it
        f = 0.5 * (f + f_new)
    return 4, f, max_iter


# ---------------------------------------------------------------------------
# Bisection of the circle / ground-surface crossing (geometry.
# circle_ground_interval.refine), with Ground.y_top_scalar inlined.
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def general_bishop_iter(ca, sa, t, w_eff, c_l, ul, r, g, swa, m_d, pm, f, tol, max_iter,
                        f_trivial, floor_vertical):
    """Bishop on a general (non-circular or composite) surface about a point
    (lem._general_solve): same operations and order, numpy's summation.
    ``swa`` = np.sum(w a) (constant), ``m_d`` the load moment, ``pm`` the
    passive moment.  ``floor_vertical``: a base whose strength is floored
    takes N' = w_eff / cos a (lem.GENERAL_FLOOR_VERTICAL_N).  Codes as
    bishop_iter, plus 5: no driving mass."""
    n = ca.shape[0]
    m_a = np.empty(n)
    tmp = np.empty(n)
    tmp2 = np.empty(n)
    for it in range(1, max_iter + 1):
        bad = False
        for i in range(n):
            m_a[i] = ca[i] + sa[i] * t[i] / f
            if m_a[i] <= 1e-9:
                bad = True
        if bad:
            f *= 1.5
            if f > 1e6:
                return 1, f, it
            continue
        for i in range(n):
            n_eff = (w_eff[i] - c_l[i] * sa[i] / f) / m_a[i]
            if floor_vertical and c_l[i] + n_eff * t[i] < 0.0:
                n_eff = w_eff[i] / ca[i]
            tmp2[i] = (n_eff + ul[i]) * g[i]
            s_i = c_l[i] + n_eff * t[i]
            # np.maximum(s, 0): NaN propagates
            tmp[i] = (0.0 if s_i < 0.0 else s_i) * r[i]
        d = ((swa + np_sum(tmp2)) + m_d) - pm
        if d <= 0:
            return 5, f, it
        f_new = (np_sum(tmp) - pm) / d
        if not np.isfinite(f_new) or f_new <= 0.0:
            return 2, f_new, it
        if abs(f_new - f) <= tol * max(1.0, abs(f_new)):
            if f_new < f_trivial:
                return 3, f_new, it
            return 0, f_new, it
        f = 0.5 * (f + f_new)
    return 4, f, max_iter


# ---------------------------------------------------------------------------
# Power-curve strength iteration (lem._with_envelope) for Bishop, Janbu
# simplified and Ordinary on a plain circle without external loads, seismic
# load or supports (2 Dec 2026): the whole fixed point on the base normal
# stress in one call, the same operations in the same order as the Python
# path (lem.power_curve_secant, lem._fellenius_solve, lem._bishop_solve,
# lem._janbu_simplified_solve, lem._check_m_alpha).  Checked bit for bit in
# tests/test_speed_identity.py.  Codes: 0 converged, 1 m_alpha, 2 non-
# positive, 3 trivial root, 4 not converged, 6 no driving mass, 7 m_alpha
# below the minimum.
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _fellenius_plain(ca, b, W, u, c_force, t, ds, n_out, tmp):
    n = ca.shape[0]
    for i in range(n):
        n_out[i] = (W[i] - u[i] * b[i]) * ca[i]
        tmp[i] = c_force[i] + n_out[i] * t[i]
    raw = np_sum(tmp)
    for i in range(n):
        tmp[i] = 0.0 if tmp[i] < 0.0 else tmp[i]
    res = np_sum(tmp)
    for i in range(n):
        tmp[i] = W[i] * ds[i]
    drv = np_sum(tmp)
    if raw <= 0.0:
        return 2, np.nan
    if drv <= 0:
        return 6, np.nan
    f = res / drv
    if not f > 0:
        return 2, np.nan
    return 0, f


@njit(cache=True, nogil=True)
def envelope_solve(method, ca, sa, b, W, u, ds, coh, tphi, env_a, env_b, env_c, env_d,
                   nl, tol, max_iter, f_trivial, env_tol, env_max, m_alpha_min,
                   use_m_alpha, n_out):
    """method 0 Bishop, 1 Janbu simplified, 2 Ordinary.  Returns (code, F,
    iterations, tensile) and the converged base normals in ``n_out``."""
    n = ca.shape[0]
    l = np.empty(n)
    for i in range(n):
        l[i] = b[i] / ca[i]
    sigma = np.empty(n)
    for i in range(n):
        v = (W[i] * ca[i] - u[i] * l[i]) / l[i]
        sigma[i] = 0.0 if v < 0.0 else v
    c_k = coh.copy()
    t_k = tphi.copy()
    cf = np.empty(n)
    tmp = np.empty(n)
    tmp2 = np.empty(n)
    nn = np.empty(n)
    ul = np.empty(n)
    w_eff = np.empty(n)
    tan_a = np.empty(n)
    cos2 = np.empty(n)
    num = np.empty(n)
    num_c = np.empty(n)
    any_nl = False
    for i in range(n):
        ul[i] = u[i] * l[i]
        tan_a[i] = sa[i] / ca[i]
        cos2[i] = ca[i] * ca[i]
        if nl[i]:
            any_nl = True
    for i in range(n):
        tmp[i] = W[i] * ds[i]
    drv_m = np_sum(tmp)                  # sum(w * drive_sin)
    for i in range(n):
        tmp[i] = W[i] * tan_a[i]
    drv_j = np_sum(tmp)                  # sum(w * tan a)
    for k in range(1, env_max + 1):
        for i in range(n):
            if nl[i]:
                d0 = env_d[i] if env_d[i] > 0.0 else 0.0
                tau0 = env_a[i] * d0 ** env_b[i] + env_c[i]
                if sigma[i] > 0.0:
                    s_ = sigma[i]
                    tau = env_a[i] * (s_ + d0) ** env_b[i] + env_c[i]
                    t_k[i] = (tau - tau0) / s_
                else:
                    t_k[i] = 0.0
                c_k[i] = tau0
        for i in range(n):
            cf[i] = c_k[i] * l[i]
        it = 1
        if method == 2:
            code, f = _fellenius_plain(ca, b, W, u, cf, t_k, ds, nn, tmp)
            if code != 0:
                return code, f, 0, False
        elif method == 0:
            if drv_m <= 0:
                return 6, np.nan, 0, False
            code, f0 = _fellenius_plain(ca, b, W, u, cf, t_k, ds, nn, tmp)
            f = f0 if np.isfinite(f0) else 1.0
            for i in range(n):
                w_eff[i] = W[i] - ul[i] * ca[i]
            code, f, it = bishop_iter(ca, sa, t_k, w_eff, cf, ul, drv_m, f, tol, max_iter,
                                      f_trivial)
            if code != 0:
                return code, f, it, False
            for i in range(n):
                nn[i] = (w_eff[i] - cf[i] * sa[i] / f) / (ca[i] + sa[i] * t_k[i] / f)
                tmp[i] = cf[i] + nn[i] * t_k[i]
            if np_sum(tmp) - 0.0 <= 0.0:
                return 2, np.nan, it, False
        else:
            if drv_j <= 0.0:
                return 6, np.nan, 0, False
            for i in range(n):
                num_c[i] = cf[i] * ca[i]
                num[i] = num_c[i] + (W[i] - u[i] * b[i]) * t_k[i]
            code, f0 = _fellenius_plain(ca, b, W, u, cf, t_k, ds, nn, tmp)
            if np.isfinite(f0):
                f = f0 if f0 > 0.5 else 0.5
            else:
                f = 1.0
            code, f, it = janbu_iter(cos2, tan_a, t_k, num, num_c, cf, ul, drv_j, f, tol,
                                     max_iter, f_trivial)
            if code != 0:
                return code, f, it, False
            for i in range(n):
                nn[i] = (W[i] - u[i] * b[i] - cf[i] * sa[i] / f) / (ca[i] + sa[i] * t_k[i] / f)
                tmp[i] = num[i] / (cos2[i] * (1.0 + tan_a[i] * t_k[i] / f))
            if np_sum(tmp) <= 0.0:
                return 2, np.nan, it, False
        if use_m_alpha and method != 2:
            mn = np.inf
            for i in range(n):
                m = ca[i] + sa[i] * t_k[i] / f
                if m < mn:
                    mn = m
            if mn < m_alpha_min:
                return 7, np.nan, it, False
        # next normal stress and convergence (lem._with_envelope)
        scale = 1.0
        err = 0.0
        tensile = False
        for i in range(n):
            tmp2[i] = nn[i] / l[i]
            if nl[i]:
                a_ = abs(tmp2[i])
                if a_ > scale:
                    scale = a_
                e_ = abs(tmp2[i] - sigma[i])
                if e_ > err or e_ != e_:     # np.max propagates NaN
                    err = e_
                if tmp2[i] < 0.0:
                    tensile = True
        if not any_nl:
            scale = 1.0
        if err <= env_tol * scale:
            for i in range(n):
                n_out[i] = nn[i]
            return 0, f, it, tensile
        for i in range(n):
            sigma[i] = tmp2[i] if k < 20 else 0.5 * (sigma[i] + tmp2[i])
    return 4, np.nan, env_max, False


@njit(cache=True, nogil=True)
def _y_top(xs, ys, x):
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo = 0
    hi = xs.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xs[mid] <= x:
            lo = mid
        else:
            hi = mid
    t = (x - xs[lo]) / (xs[hi] - xs[lo])
    return ys[lo] + t * (ys[hi] - ys[lo])


@njit(cache=True, nogil=True)
def refine_crossing(xs, ys, xc, yc, R2, x_in, x_out):
    lo = x_in
    hi = x_out
    d = lo - xc
    lo_in = _y_top(xs, ys, lo) - (yc - np.sqrt(max(0.0, R2 - d * d))) > 0.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        d = mid - xc
        if (_y_top(xs, ys, mid) - (yc - np.sqrt(max(0.0, R2 - d * d))) > 0.0) == lo_in:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------
# numpy-identical helpers for the circle / ground intersection
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def np_interp1(x, xp, fp):
    """``np.interp(x, xp, fp)`` for one float (xp increasing): numpy's rule,
    ``slope * (x - xp[j]) + fp[j]`` with ``fp[j]`` returned where x == xp[j]."""
    n = xp.shape[0]
    if x <= xp[0]:
        return fp[0]
    if x >= xp[n - 1]:
        return fp[n - 1]
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if xp[mid] <= x:
            lo = mid
        else:
            hi = mid
    if xp[lo] == x:
        return fp[lo]
    slope = (fp[lo + 1] - fp[lo]) / (xp[lo + 1] - xp[lo])
    return slope * (x - xp[lo]) + fp[lo]


@njit(cache=True, nogil=True)
def np_linspace(start, stop, num):
    """``np.linspace(start, stop, num)`` (endpoint=True): i * step + start, last = stop."""
    out = np.empty(num)
    if num == 1:
        out[0] = start
        return out
    div = num - 1
    delta = stop - start
    step = delta / div
    if step == 0.0:
        for i in range(num):
            out[i] = (i / div) * delta + start
    else:
        for i in range(num):
            out[i] = i * step + start
    out[num - 1] = stop
    return out


@njit(cache=True, nogil=True)
def ground_interval(gx, gy, xc, yc, R, n_scan, rev_ok=False):
    """geometry.circle_ground_interval for a Circle, compiled: the same scan
    (np.linspace + ground vertices, np.union1d), the same f = y_top - y_lower
    (np.interp, np.clip arithmetic), the same choice of the longest run, end
    check and bisection.  Returns (found, x_entry, x_exit)."""
    x_min = gx[0]
    x_max = gx[gx.shape[0] - 1]
    x_a = max(xc - R, x_min)
    x_b = min(xc + R, x_max)
    if x_b <= x_a:
        return False, 0.0, 0.0
    lin = np_linspace(x_a, x_b, n_scan)
    m = 0
    for k in range(gx.shape[0]):
        if gx[k] > x_a and gx[k] < x_b:
            m += 1
    xs = np.empty(n_scan + m)
    # merge the two sorted sequences, dropping equal values (np.union1d)
    i = 0
    k = 0
    nx = 0
    while i < n_scan or k < gx.shape[0]:
        if k < gx.shape[0] and not (gx[k] > x_a and gx[k] < x_b):
            k += 1
            continue
        if k >= gx.shape[0] or (i < n_scan and lin[i] <= gx[k]):
            v = lin[i]
            i += 1
        else:
            v = gx[k]
            k += 1
        if nx == 0 or v != xs[nx - 1]:
            xs[nx] = v
            nx += 1
    f = np.empty(nx)
    for j in range(nx):
        x = xs[j]
        xcl = min(max(x, x_min), x_max)
        d = (x - xc) / R
        d = min(max(d, -1.0), 1.0)
        f[j] = np_interp1(xcl, gx, gy) - (yc - R * np.sqrt(max(0.0, 1.0 - d * d)))
    best_len = 0
    best_i = -1
    best_j = -1
    j = 0
    while j < nx:
        if not f[j] > 0.0:
            j += 1
            continue
        e = j
        while e + 1 < nx and f[e + 1] > 0.0:
            e += 1
        if (e - j) > best_len:
            best_len = e - j
            best_i = j
            best_j = e
        j = e + 1
    if best_i < 0:
        return False, 0.0, 0.0
    tol_end = 1e-6 * max(1.0, R)
    if not rev_ok and ((best_i == 0 and xc - R > x_min and f[0] > tol_end) or
                       (best_j == nx - 1 and xc + R < x_max and f[nx - 1] > tol_end)):
        return False, 0.0, 0.0
    R2 = R * R
    x_entry = xs[best_i]
    if best_i > 0:
        x_entry = refine_crossing(gx, gy, xc, yc, R2, x_entry, xs[best_i - 1])
    x_exit = xs[best_j]
    if best_j < nx - 1:
        x_exit = refine_crossing(gx, gy, xc, yc, R2, x_exit, xs[best_j + 1])
    if x_exit - x_entry <= 1e-9:
        return False, 0.0, 0.0
    return True, x_entry, x_exit


@njit(cache=True, nogil=True)
def boundary_breaks(px, py, starts, xc, yc, R, x0, x1, band_lo, band_hi, use_band, skip):
    """lem._boundary_breaks for a Circle, compiled: polygon vertices inside
    (x0, x1), and the crossings of each polygon edge with the lower arc (129-point
    scan + 40 bisections), the same operations.  ``px, py``: all polygon
    vertices concatenated; ``starts``: index of each polygon's first vertex
    (with a final sentinel).  Returns the unsorted break list."""
    out = np.empty(64)
    nout = 0
    npoly = starts.shape[0] - 1
    for r in range(npoly):
        s0 = starts[r]
        s1 = starts[r + 1]
        nv = s1 - s0
        for k in range(nv):
            if skip[s0 + k]:
                continue
            ax = px[s0 + k]
            ay = py[s0 + k]
            bx = px[s0 + (k + 1) % nv]
            by = py[s0 + (k + 1) % nv]
            if ax == bx:
                # vertical boundary crossed by the arc (as lem._boundary_breaks)
                if x0 + 1e-9 < ax and ax < x1 - 1e-9:
                    d = (ax - xc) / R
                    d = -1.0 if d < -1.0 else (1.0 if d > 1.0 else d)
                    v = 1.0 - d * d
                    ys = yc - R * np.sqrt(v if v > 0.0 else 0.0)
                    if min(ay, by) - 1e-9 <= ys and ys <= max(ay, by) + 1e-9:
                        if nout == out.shape[0]:
                            tmp = np.empty(2 * nout)
                            tmp[:nout] = out
                            out = tmp
                        out[nout] = ax
                        nout += 1
                continue
            if ax < bx:
                lo = ax
                hi = bx
            else:
                lo = bx
                hi = ax
            lo = max(lo, x0)
            hi = min(hi, x1)
            if hi - lo <= 1e-9:
                continue
            if use_band:
                if min(ay, by) > band_hi or max(ay, by) < band_lo:
                    continue
            xs = np_linspace(lo, hi, 129)
            f = np.empty(129)
            for i in range(129):
                d = (xs[i] - xc) / R
                d = min(max(d, -1.0), 1.0)
                f[i] = (ay + (by - ay) * (xs[i] - ax) / (bx - ax)) - \
                    (yc - R * np.sqrt(max(0.0, 1.0 - d * d)))
            for i in range(128):
                s_i = np.sign(f[i])
                if s_i == 0.0 or s_i * np.sign(f[i + 1]) < 0.0:
                    a = xs[i]
                    b = xs[i + 1]
                    fa = f[i]
                    for _ in range(40):
                        m = 0.5 * (a + b)
                        d = (m - xc) / R
                        d = -1.0 if d < -1.0 else (1.0 if d > 1.0 else d)
                        v = 1.0 - d * d
                        fm = (ay + (by - ay) * (m - ax) / (bx - ax)) - \
                            (yc - R * np.sqrt(v if v > 0.0 else 0.0))
                        if fa * fm <= 0.0:
                            b = m
                        else:
                            a = m
                            fa = fm
                    xb = 0.5 * (a + b)
                    if x0 + 1e-9 < xb and xb < x1 - 1e-9:
                        if nout == out.shape[0]:
                            tmp = np.empty(2 * nout)
                            tmp[:nout] = out
                            out = tmp
                        out[nout] = xb
                        nout += 1
    return out[:nout]


@njit(cache=True, nogil=True)
def material_index(px, py, starts, bx0, bx1, by0, by1, x, y):
    """First pass of Ground.material_at: for each point the first region (in
    order) whose bounding box holds it and whose even-odd ray test says
    inside, -1 otherwise.  Same comparisons and crossing arithmetic as
    geometry._points_in_polygon."""
    n = x.shape[0]
    out = np.full(n, -1, dtype=np.int64)
    nreg = starts.shape[0] - 1
    for j in range(n):
        xj = x[j]
        yj = y[j]
        for r in range(nreg):
            if not (xj >= bx0[r] and xj <= bx1[r] and yj >= by0[r] and yj <= by1[r]):
                continue
            s0 = starts[r]
            nv = starts[r + 1] - s0
            inside = False
            for i in range(nv):
                x1 = px[s0 + i]
                y1 = py[s0 + i]
                x2 = px[s0 + (i + 1) % nv]
                y2 = py[s0 + (i + 1) % nv]
                if y1 == y2:
                    continue
                cond = (y1 > yj) != (y2 > yj)
                x_cross = x1 + (yj - y1) * (x2 - x1) / (y2 - y1)
                if cond and (xj < x_cross):
                    inside = not inside
            if inside:
                out[j] = r
                break
    return out


@njit(cache=True, nogil=True)
def boundary_breaks_poly(px, py, starts, sx, sy, x0, x1, skip):
    """lem._boundary_breaks for a PolylineSurface, compiled (30 Nov 2026):
    polygon vertices inside (x0, x1) and the crossings of each polygon edge
    with the surface (129-point scan + 40 bisections, the surface as
    ``np.interp`` held level beyond its ends), with the non-circular hit rule
    (a zero run along a coincident edge counts only at its end)."""
    out = np.empty(64)
    nout = 0
    npoly = starts.shape[0] - 1
    for r in range(npoly):
        s0 = starts[r]
        s1 = starts[r + 1]
        nv = s1 - s0
        for k in range(nv):
            if skip[s0 + k]:
                continue
            ax = px[s0 + k]
            ay = py[s0 + k]
            bx = px[s0 + (k + 1) % nv]
            by = py[s0 + (k + 1) % nv]
            if ax == bx:
                if x0 + 1e-9 < ax and ax < x1 - 1e-9:
                    ys = np_interp1(ax, sx, sy)
                    if min(ay, by) - 1e-9 <= ys and ys <= max(ay, by) + 1e-9:
                        if nout == out.shape[0]:
                            tmp = np.empty(2 * nout)
                            tmp[:nout] = out
                            out = tmp
                        out[nout] = ax
                        nout += 1
                continue
            if ax < bx:
                lo = ax
                hi = bx
            else:
                lo = bx
                hi = ax
            lo = max(lo, x0)
            hi = min(hi, x1)
            if hi - lo <= 1e-9:
                continue
            xs = np_linspace(lo, hi, 129)
            f = np.empty(129)
            for i in range(129):
                f[i] = (ay + (by - ay) * (xs[i] - ax) / (bx - ax)) - np_interp1(xs[i], sx, sy)
            for i in range(128):
                s_i = np.sign(f[i])
                s_n = np.sign(f[i + 1])
                if (s_i == 0.0 and s_n != 0.0) or s_i * s_n < 0.0:
                    a = xs[i]
                    b = xs[i + 1]
                    fa = f[i]
                    for _ in range(40):
                        m = 0.5 * (a + b)
                        fm = (ay + (by - ay) * (m - ax) / (bx - ax)) - np_interp1(m, sx, sy)
                        if fa * fm <= 0.0:
                            b = m
                        else:
                            a = m
                            fa = fm
                    xb = 0.5 * (a + b)
                    if x0 + 1e-9 < xb and xb < x1 - 1e-9:
                        if nout == out.shape[0]:
                            tmp = np.empty(2 * nout)
                            tmp[:nout] = out
                            out = tmp
                        out[nout] = xb
                        nout += 1
            # an edge that ENDS on the surface (16 Dec 2026, issue #4; as in
            # lem._boundary_breaks)
            if np.sign(f[127]) != 0.0 and np.sign(f[128]) == 0.0:
                xb = xs[128]
                if x0 + 1e-9 < xb and xb < x1 - 1e-9:
                    if nout == out.shape[0]:
                        tmp = np.empty(2 * nout)
                        tmp[:nout] = out
                        out = tmp
                    out[nout] = xb
                    nout += 1
    return out[:nout]


# ---------------------------------------------------------------------------
# lambda solve with the lambda-independent slice terms computed once per F
# (2 Dec 2026, speed only).  pre_f evaluates exactly the sub-expressions of
# e_one that do not involve lambda, E or X (same operands, same order), and
# e_one_p uses them: every march returns the same bits as e_one.  The *_p
# functions below are verbatim copies of _brent_e, lambda_root and
# solve_lambda with e_one replaced by e_one_p (tests/test_kernels.py).
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def pre_f(ca, sa, W, u, c, t, l, F):
    n = ca.shape[0]
    invF = 1.0 / F
    pre = np.empty((8, n))
    for i in range(n):
        A = ca[i] + sa[i] * t[i] * invF
        B = c[i] * l[i] * invF
        ca_l = ca[i] * l[i]
        pre[0, i] = A
        pre[1, i] = B
        pre[2, i] = u[i] * ca_l
        pre[3, i] = B * sa[i]
        # (unused where A <= 1e-9: e_one_p stops there, as e_one does)
        pre[4, i] = (ca[i] * t[i] * invF - sa[i]) / A if A > 1e-9 else 0.0
        pre[5, i] = B * ca[i]
        pre[6, i] = u[i] * sa[i] * l[i]
        pre[7, i] = u[i] * l[i]
    return pre, invF


@njit(cache=True, nogil=True)
def e_one_p(pre, ca, sa, W, t, H, fb, invF, lam):
    """e_one with the terms of pre_f: same operations, same order."""
    n = ca.shape[0]
    E_prev = 0.0
    X_prev = 0.0
    for i in range(n):
        A = pre[0, i]
        if A <= 1e-9:
            return False, 0.0
        P = pre[4, i]
        R0 = W[i] + X_prev - pre[2, i] - pre[3, i]
        k = lam * fb[i]
        C = E_prev + pre[5, i] - pre[6, i] + P * R0 + H[i]
        den = 1.0 + k * P
        if abs(den) <= 1e-12:
            return False, 0.0
        X_i = k * C / den
        N_i = (R0 - X_i) / A
        S_i = pre[1, i] + t[i] * N_i * invF
        E_prev = E_prev + S_i * ca[i] - (N_i + pre[7, i]) * sa[i] + H[i]
        X_prev = X_i
    return True, E_prev


#: lambda values of one scan marched together by e_block_p (12 Dec 2026)
SCAN_BLOCK = 8

#: Continue a lambda scan beyond a bracket that turns out to be a pole.
#: OFF (13 Dec 2026, tried and withdrawn the same day): a pole of E(lambda)
#: is where a slice's denominator D = A (1 + lambda f P) passes through zero,
#: so every root beyond a pole, seen from lambda = 0, has D < 0 on that slice
#: and is rejected by the denominator check (MP_D_MIN) anyway.  Continuing
#: found such roots, preferred them when they lay nearer 0 than the
#: admissible root on the other side, and so lost admissible solutions
#: (#043-circ: no Spencer/GLE on any of 3706 circles).  With the scan starting
#: at 0 (lem.MP_LAMBDA_FROM_ZERO) and stopping at the first pole on each side,
#: lambda(F) is the unique root in the pole-free interval around 0, where E is
#: monotone.  Kept as a switch for the record.  A compile-time constant of the
#: kernels: changing it recompiles them.
LAMBDA_SCAN_CONTINUE = False


@njit(cache=True, nogil=True)
def e_block_p(pre, ca, sa, W, t, H, fb, invF, lams, ok_out, e_out, Xw):
    """:func:`e_one_p` at several lambda at once (12 Dec 2026, speed).

    Each lane performs e_one_p's operations in the same order, so ``e_out[j]``
    is bitwise e_one_p's E at ``lams[j]`` wherever ``ok_out[j]``.  The march
    is a chain of dependent divisions from slice to slice; several
    independent chains keep the processor busy where one leaves it waiting
    (about 1 us per march of 30 slices alone).  A lane whose denominator
    vanishes is marked not ok (e_one_p returns there) and carried on with a
    dummy denominator; its value is not used.
    """
    n = ca.shape[0]
    m = lams.shape[0]
    for j in range(m):
        ok_out[j] = True
        e_out[j] = 0.0
        Xw[j] = 0.0
    for i in range(n):
        A = pre[0, i]
        if A <= 1e-9:
            for j in range(m):
                ok_out[j] = False
            return
        P = pre[4, i]
        Wi = W[i]
        p1 = pre[1, i]
        p2 = pre[2, i]
        p3 = pre[3, i]
        p5 = pre[5, i]
        p6 = pre[6, i]
        p7 = pre[7, i]
        Hi = H[i]
        fbi = fb[i]
        ti = t[i]
        cai = ca[i]
        sai = sa[i]
        for j in range(m):
            R0 = Wi + Xw[j] - p2 - p3
            k = lams[j] * fbi
            C = e_out[j] + p5 - p6 + P * R0 + Hi
            den = 1.0 + k * P
            if abs(den) <= 1e-12:
                ok_out[j] = False
                den = 1.0
            X_i = k * C / den
            N_i = (R0 - X_i) / A
            S_i = p1 + ti * N_i * invF
            e_out[j] = e_out[j] + S_i * cai - (N_i + p7) * sai + Hi
            Xw[j] = X_i


@njit(cache=True, nogil=True)
def _brent_e_p(pre, ca, sa, W, t, H, fb, invF, xa, xb, xtol, rtol, maxiter):
    """Brent root of E(lambda) on [xa, xb].

    Returns (code, root): code 1 converged; 0 a march degenerated (SciPy
    run: the callback raised); 2 same signs (ValueError); 3 not converged in
    ``maxiter`` iterations (RuntimeError with disp=True).
    """
    xpre = xa
    xcur = xb
    xblk = 0.0
    fblk = 0.0
    spre = 0.0
    scur = 0.0
    ok, fpre = e_one_p(pre, ca, sa, W, t, H, fb, invF, xpre)
    if not ok:
        return 0, 0.0
    ok, fcur = e_one_p(pre, ca, sa, W, t, H, fb, invF, xcur)
    if not ok:
        return 0, 0.0
    if fpre == 0.0:
        return 1, xpre
    if fcur == 0.0:
        return 1, xcur
    if np.signbit(fpre) == np.signbit(fcur):
        return 2, 0.0
    for _ in range(maxiter):
        if fpre != 0.0 and fcur != 0.0 and np.signbit(fpre) != np.signbit(fcur):
            xblk = xpre
            fblk = fpre
            spre = xcur - xpre
            scur = spre
        if abs(fblk) < abs(fcur):
            xpre = xcur
            xcur = xblk
            xblk = xpre
            fpre = fcur
            fcur = fblk
            fblk = fpre
        delta = (xtol + rtol * abs(xcur)) / 2
        sbis = (xblk - xcur) / 2
        if fcur == 0.0 or abs(sbis) < delta:
            return 1, xcur
        if abs(spre) > delta and abs(fcur) < abs(fpre):
            if xpre == xblk:
                stry = -fcur * (xcur - xpre) / (fcur - fpre)          # interpolate
            else:
                dpre = (fpre - fcur) / (xpre - xcur)                  # extrapolate
                dblk = (fblk - fcur) / (xblk - xcur)
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            if 2 * abs(stry) < min(abs(spre), 3 * abs(sbis) - delta):
                spre = scur                                            # good short step
                scur = stry
            else:
                spre = sbis                                            # bisect
                scur = sbis
        else:
            spre = sbis
            scur = sbis
        xpre = xcur
        fpre = fcur
        if abs(scur) > delta:
            xcur += scur
        else:
            xcur += delta if sbis > 0 else -delta
        ok, fcur = e_one_p(pre, ca, sa, W, t, H, fb, invF, xcur)
        if not ok:
            return 0, 0.0
    return 3, xcur


@njit(cache=True, nogil=True)
def lambda_root_p(pre, ca, sa, W, t, H, fb, invF, a, b, rtol):
    """The ``bisect`` step of :func:`brink.lem._solve_lambda` for one
    bracket [a, b]: Brent's method (``_brent_e``; xtol 1e-12, 100 iterations),
    and plain bisection (60 halvings) from the original bracket when Brent
    fails.  Returns (code, root, residual): code 0 no root (Python returns
    (None, None)); 1 root with residual E(root); 2 root whose E cannot be
    evaluated (Python: residual None)."""
    ok, fa = e_one_p(pre, ca, sa, W, t, H, fb, invF, a)
    if not ok:
        return 0, 0.0, 0.0
    ok_b, fb_ = e_one_p(pre, ca, sa, W, t, H, fb, invF, b)
    if ok_b and fa * fb_ <= 0.0:
        code, root = _brent_e_p(pre, ca, sa, W, t, H, fb, invF, a, b, 1e-12, rtol, 100)
        if code == 1:
            ok_r, res = e_one_p(pre, ca, sa, W, t, H, fb, invF, root)
            if ok_r:
                return 1, root, res
            return 2, root, 0.0
    for _ in range(60):
        mid = 0.5 * (a + b)
        ok_m, fm = e_one_p(pre, ca, sa, W, t, H, fb, invF, mid)
        if not ok_m:
            return 0, 0.0, 0.0
        if fa * fm <= 0.0:
            b = mid
        else:
            a = mid
            fa = fm
        if abs(b - a) < 1e-12:
            break
    root = 0.5 * (a + b)
    ok_r, res = e_one_p(pre, ca, sa, W, t, H, fb, invF, root)
    if ok_r:
        return 1, root, res
    return 2, root, 0.0


# ---------------------------------------------------------------------------
# Sum with numpy's rounding.  numpy's float64 ``np.sum`` of a contiguous 1-D
# array uses pairwise summation (blocks of 8 partial sums, recursive split
# above 128 elements); a plain loop rounds differently.  This reproduces it so
# that the compiled Bishop / Janbu iterations return numpy's bits (checked
# against np.sum in tests/test_kernels.py for every length up to 1000).
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def solve_lambda_p(pre, ca, sa, W, t, H, fb, invF, lam_hint, lam_max, scale):
    """:func:`solve_lambda_p_scalar` with each scan's steps marched
    SCAN_BLOCK at a time (:func:`e_block_p`; 12 Dec 2026, speed).

    A scan's next lambda values are the same sums lam + d * 0.05, formed in
    the same order, and their E values are bitwise e_one_p's; they are then
    consumed one by one exactly as before.  The brackets, their order and
    the root are therefore unchanged (tests/test_kernels.py compares the two
    functions); the steps marched beyond a scan's sign change are wasted
    work, cheap beside the latency they save.
    """
    lam_c = np.empty(4)
    prev_l = np.empty(4)
    prev_v = np.empty(4)
    dirs = np.empty(4)
    state = np.zeros(4, dtype=np.int64)     # 0 absent, 1 active, 2 found, 3 done (no bracket), 4 tried
    A = np.empty(4)
    B = np.empty(4)
    FL = np.empty(4)                        # far end of a found bracket and E there
    FV = np.empty(4)
    nb = SCAN_BLOCK
    buf_l = np.empty((4, nb))
    buf_v = np.empty((4, nb))
    buf_ok = np.empty((4, nb), dtype=np.bool_)
    buf_pos = np.zeros(4, dtype=np.int64)
    buf_n = np.zeros(4, dtype=np.int64)
    Xw = np.empty(nb)
    for p in range(2):
        if p == 1 and lam_hint == 0.0:
            break
        lam0 = lam_hint if p == 0 else 0.0
        ok, e0 = e_one_p(pre, ca, sa, W, t, H, fb, invF, lam0)
        if not ok:
            continue
        for d in range(2):
            k = 2 * p + d
            direction = 1.0 if d == 0 else -1.0
            dirs[k] = direction
            lam_c[k] = lam0 + direction * 0.05
            prev_l[k] = lam0
            prev_v[k] = e0
            state[k] = 1
    eps4 = 4.0 * 2.220446049250313e-16
    while True:
        best_lb = np.inf
        best_s = -1
        for k in range(4):
            if state[k] == 1:
                if abs(lam_c[k]) > lam_max:
                    state[k] = 3
                    continue
                m = 0.5 * (prev_l[k] + lam_c[k])
                lb = m if dirs[k] > 0 else -m
                if lb < 0.0:
                    lb = 0.0
                lb -= 1e-12
                if lb < best_lb:
                    best_lb = lb
                    best_s = k
        cand = -1
        cm = np.inf
        for k in range(4):
            if state[k] == 2:
                mk = abs(0.5 * (A[k] + B[k]))
                if mk < cm:
                    cm = mk
                    cand = k
        if cand >= 0 and (best_s < 0 or cm < best_lb):
            state[cand] = 4
            code, root, res = lambda_root_p(pre, ca, sa, W, t, H, fb, invF, A[cand], B[cand], eps4)
            if code == 1 and abs(res) < 1e-6 * scale:
                return root
            if LAMBDA_SCAN_CONTINUE:
                # a pole, not a root: the scan goes on beyond it
                state[cand] = 1
                prev_l[cand] = FL[cand]
                prev_v[cand] = FV[cand]
                lam_c[cand] = FL[cand] + dirs[cand] * 0.05
            continue
        if best_s < 0:
            return np.nan
        k = best_s
        lam = lam_c[k]
        if buf_pos[k] >= buf_n[k]:
            # the scan's next lambda values, formed as the scan forms them
            lj = lam
            for j in range(nb):
                buf_l[k, j] = lj
                lj = lj + dirs[k] * 0.05
            e_block_p(pre, ca, sa, W, t, H, fb, invF, buf_l[k], buf_ok[k], buf_v[k], Xw)
            buf_pos[k] = 0
            buf_n[k] = nb
        j = buf_pos[k]
        buf_pos[k] = j + 1
        val = buf_v[k, j] if buf_ok[k, j] else np.nan
        if val == val:
            if prev_v[k] * val <= 0.0:
                if prev_l[k] < lam:
                    A[k] = prev_l[k]
                    B[k] = lam
                else:
                    A[k] = lam
                    B[k] = prev_l[k]
                FL[k] = lam
                FV[k] = val
                state[k] = 2
                continue
            prev_l[k] = lam
            prev_v[k] = val
        lam_c[k] = lam + dirs[k] * 0.05


@njit(cache=True, nogil=True)
def solve_lambda_p_scalar(pre, ca, sa, W, t, H, fb, invF, lam_hint, lam_max, scale):
    """lem._solve_lambda in one compiled call, with the scans run lazily
    (30 Nov 2026).  Reference for :func:`solve_lambda_p` (one march per
    scan step).

    The reference (Python, and the first compiled version) scans E(lambda)
    in steps of 0.05 from the warm start, both directions, then from 0 (if the
    warm start is not 0), each scan stopping at its first sign change or at
    |lambda| > lam_max; the brackets are tried in order of increasing |mid|
    (stable: scan order on ties) and the first root with |E| < 1e-6 scale is
    returned.  Here the four scans advance step by step, always the one that
    could still give the smallest |mid|; a found bracket is tried as soon as
    no unfinished scan can give a smaller |mid| (strictly).  The brackets
    found, their order and the roots are therefore the same; only scan steps
    that could not change the answer are skipped (a scan away from the root
    used to run to |lambda| = lam_max, ~120 marches).

    With :data:`LAMBDA_SCAN_CONTINUE` (off; see there) a scan whose bracket
    fails (a pole) continues beyond it instead of stopping.
    """
    # scan state: origin, direction, current lambda, last valid (lam, E)
    lam_c = np.empty(4)
    prev_l = np.empty(4)
    prev_v = np.empty(4)
    dirs = np.empty(4)
    state = np.zeros(4, dtype=np.int64)     # 0 absent, 1 active, 2 found, 3 done (no bracket), 4 tried
    A = np.empty(4)
    B = np.empty(4)
    FL = np.empty(4)                        # far end of a found bracket and E there
    FV = np.empty(4)
    for p in range(2):
        if p == 1 and lam_hint == 0.0:
            break
        lam0 = lam_hint if p == 0 else 0.0
        ok, e0 = e_one_p(pre, ca, sa, W, t, H, fb, invF, lam0)
        if not ok:
            continue
        for d in range(2):
            k = 2 * p + d
            direction = 1.0 if d == 0 else -1.0
            dirs[k] = direction
            lam_c[k] = lam0 + direction * 0.05
            prev_l[k] = lam0
            prev_v[k] = e0
            state[k] = 1
    eps4 = 4.0 * 2.220446049250313e-16
    while True:
        # lower bound on |mid| of a bracket an active scan could still give
        best_lb = np.inf
        best_s = -1
        for k in range(4):
            if state[k] == 1:
                if abs(lam_c[k]) > lam_max:
                    state[k] = 3
                    continue
                m = 0.5 * (prev_l[k] + lam_c[k])
                lb = m if dirs[k] > 0 else -m
                if lb < 0.0:
                    lb = 0.0
                lb -= 1e-12
                if lb < best_lb:
                    best_lb = lb
                    best_s = k
        # the smallest found, untried bracket (stable: lowest scan index)
        cand = -1
        cm = np.inf
        for k in range(4):
            if state[k] == 2:
                mk = abs(0.5 * (A[k] + B[k]))
                if mk < cm:
                    cm = mk
                    cand = k
        if cand >= 0 and (best_s < 0 or cm < best_lb):
            state[cand] = 4
            code, root, res = lambda_root_p(pre, ca, sa, W, t, H, fb, invF, A[cand], B[cand], eps4)
            if code == 1 and abs(res) < 1e-6 * scale:
                return root
            if LAMBDA_SCAN_CONTINUE:
                # a pole, not a root: the scan goes on beyond it
                state[cand] = 1
                prev_l[cand] = FL[cand]
                prev_v[cand] = FV[cand]
                lam_c[cand] = FL[cand] + dirs[cand] * 0.05
            continue
        if best_s < 0:
            return np.nan
        # advance the scan with the smallest bound by one step (as bracket_scan)
        k = best_s
        lam = lam_c[k]
        ok, val = e_one_p(pre, ca, sa, W, t, H, fb, invF, lam)
        if not ok:
            val = np.nan
        if val == val:
            if prev_v[k] * val <= 0.0:
                if prev_l[k] < lam:
                    A[k] = prev_l[k]
                    B[k] = lam
                else:
                    A[k] = lam
                    B[k] = prev_l[k]
                FL[k] = lam
                FV[k] = val
                state[k] = 2
                continue
            prev_l[k] = lam
            prev_v[k] = val
        lam_c[k] = lam + dirs[k] * 0.05


@njit(cache=True, nogil=True)
def solve_lambda(ca, sa, W, u, c, t, l, H, fb, F, lam_hint, lam_max, scale):
    """lem._solve_lambda in one compiled call, with the scans run lazily
    (30 Nov 2026).

    The reference (Python, and the first compiled version) scans E(lambda)
    in steps of 0.05 from the warm start, both directions, then from 0 (if the
    warm start is not 0), each scan stopping at its first sign change or at
    |lambda| > lam_max; the brackets are tried in order of increasing |mid|
    (stable: scan order on ties) and the first root with |E| < 1e-6 scale is
    returned.  Here the four scans advance step by step, always the one that
    could still give the smallest |mid|; a found bracket is tried as soon as
    no unfinished scan can give a smaller |mid| (strictly).  The brackets
    found, their order and the roots are therefore the same; only scan steps
    that could not change the answer are skipped (a scan away from the root
    used to run to |lambda| = lam_max, ~120 marches).
    """
    pre, invF = pre_f(ca, sa, W, u, c, t, l, F)
    return solve_lambda_p(pre, ca, sa, W, t, H, fb, invF, lam_hint, lam_max, scale)


@njit(cache=True, nogil=True)
def lambda_follow(ca, sa, W, u, c, t, l, H, fb, F0, lam0, F1, lam1):
    """True if the root lambda(F) of E(lambda; F) = 0 that is ``lam0`` at F0
    runs continuously to ``lam1`` at F1 (1 Jan 2027, speed).

    The root is followed in equal steps of F: a prediction from the last two
    points, then the secant method on E.  A step counts only if the secant
    method settles close to the prediction; otherwise the whole way is tried
    again with steps four times smaller (4, 16, 64 steps).  False means only
    "not shown": the caller then bisects as before."""
    for n in (4, 16, 64):
        h = (F1 - F0) / n
        la = lam0                       # last point
        lb = lam0                       # the one before it
        slope_known = False
        ok = True
        for k in range(1, n + 1):
            F = F1 if k == n else F0 + k * h
            pre, invF = pre_f(ca, sa, W, u, c, t, l, F)
            guess = la + (la - lb) if slope_known else la
            x0 = guess
            g0, e0 = e_one_p(pre, ca, sa, W, t, H, fb, invF, x0)
            x1 = guess + 1e-4
            g1, e1 = e_one_p(pre, ca, sa, W, t, H, fb, invF, x1)
            if not (g0 and g1):
                ok = False
                break
            settled = False
            for _ in range(12):
                if e1 == e0:
                    settled = e1 == 0.0
                    break
                x2 = x1 - e1 * (x1 - x0) / (e1 - e0)
                if not abs(x2 - guess) <= 0.25:
                    break
                if abs(x2 - x1) <= 1e-9:
                    x1 = x2
                    settled = True
                    break
                x0 = x1
                e0 = e1
                x1 = x2
                g1, e1 = e_one_p(pre, ca, sa, W, t, H, fb, invF, x1)
                if not g1:
                    break
            # the first step has no slope yet: its change is limited only by
            # the 0.25 above; later ones must lie close to the prediction
            if not settled or (slope_known and abs(x1 - guess) > 0.02 + 0.5 * abs(la - lb)):
                ok = False
                break
            lb = la
            la = x1
            slope_known = True
        if ok:
            return abs(la - lam1) <= 1e-6 * max(1.0, abs(lam1))
    return False


@njit(cache=True, nogil=True)
def moment_at(ca, sa, W, u, c, t, l, H, fb, F, lam_hint, lam_max, scale, N_buf):
    """lem._moment_at without the load moment: (lambda, ok, sum(S) - sum(W sin
    a)) -- lambda from :func:`solve_lambda`, then one :func:`march`."""
    lam = solve_lambda(ca, sa, W, u, c, t, l, H, fb, F, lam_hint, lam_max, scale)
    if not np.isfinite(lam):
        return lam, False, np.nan
    ok, r0, E = march(ca, sa, W, u, c, t, l, H, fb, F, lam, N_buf)
    return lam, ok, r0


@njit(cache=True, nogil=True)
def moment_at_general(ca, sa, W, u, c, t, l, H, fb, F, lam_hint, lam_max, scale,
                      gr, ga, gg, m_drive, radius, N_buf):
    """lem._moment_at for general moment arms (composite / non-circular
    surfaces, lem.general_arms) in one call: lambda, the march, then
    (sum S r - sum W a - sum (N' + u l) g - M_loads) / R with
    S = (c l + N' tan phi) / F, the sums as numpy's (np_sum)."""
    lam = solve_lambda(ca, sa, W, u, c, t, l, H, fb, F, lam_hint, lam_max, scale)
    if not np.isfinite(lam):
        return lam, False, np.nan
    ok, r0, E = march(ca, sa, W, u, c, t, l, H, fb, F, lam, N_buf)
    if not ok:
        return lam, False, np.nan
    n = ca.shape[0]
    s1 = np.empty(n)
    s2 = np.empty(n)
    s3 = np.empty(n)
    for i in range(n):
        S = (c[i] * l[i] + t[i] * N_buf[i]) / F
        s1[i] = S * gr[i]
        s2[i] = W[i] * ga[i]
        s3[i] = (N_buf[i] + u[i] * l[i]) * gg[i]
    m = np_sum(s1) - np_sum(s2) - np_sum(s3) - m_drive
    return lam, True, m / radius


# ---------------------------------------------------------------------------
# Slicing (lem.build_slices; 1 Jan 2027, speed): the same operations in the
# same order as the numpy versions, sums with numpy's rounding.
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def webster_alloc(width, n_slices):
    """lem._webster_alloc: one slice per segment, each further one to the
    segment with the largest width / (slices + 0.5), the first on ties."""
    n = width.shape[0]
    alloc = np.ones(n, dtype=np.int64)
    for _ in range(n_slices - n):
        best = 0
        vb = width[0] / (alloc[0] + 0.5)
        for i in range(1, n):
            v = width[i] / (alloc[i] + 0.5)
            if v > vb:
                vb = v
                best = i
        alloc[best] += 1
    return alloc


@njit(cache=True, nogil=True)
def column_weight(px, py, starts, bx0, bx1, by0, by1, gam, gsat, same, ywt, x, y_lo, y_hi, m):
    """lem._column_weight with ``m`` samples per column: (ok, weight per unit
    width, centroid elevation).  ``ok`` is False where a sample is in no region
    at the first pass; the caller then takes the numpy version, which looks
    again next to the point.  ``same``: no saturated unit weights."""
    n = x.shape[0]
    w = np.empty(n)
    yc = np.empty(n)
    dw = np.empty(m)
    dwy = np.empty(m)
    yy = np.empty(m)
    xx = np.empty(m)
    for j in range(n):
        height = y_hi[j] - y_lo[j]
        for k in range(m):
            xx[k] = x[j]
            yy[k] = y_lo[j] + height * ((k + 0.5) / m)
        idx = material_index(px, py, starts, bx0, bx1, by0, by1, xx, yy)
        dy = height / m
        for k in range(m):
            r = idx[k]
            if r < 0:
                return False, w, yc
            if same:
                dw[k] = gam[r] * dy
            else:
                lo = y_lo[j] + height * ((k + 0.5) / m - 0.5 / m)
                b = (ywt[j] - lo) / (dy if dy > 0 else 1.0)
                b = min(max(b, 0.0), 1.0)
                dw[k] = (gam[r] + b * (gsat[r] - gam[r])) * dy
            dwy[k] = dw[k] * yy[k]
        w[j] = np_sum(dw)
        yc[j] = np_sum(dwy) / w[j] if w[j] > 1e-12 else 0.5 * (y_lo[j] + y_hi[j])
    return True, w, yc
