"""The compiled Morgenstern--Price kernels agree with the Python loops.

The kernels (brink/_kernels.py) perform the same operations in the same
order as lem._march_flat_py / lem._E_vec_py; agreement is required to 1e-12
relative (round-off), and degenerate marches must be flagged identically.
"""
import math

import numpy as np
import pytest

from brink import Circle, lem, _kernels


def _arrays(seed, n=30):
    rng = np.random.default_rng(seed)
    a = rng.uniform(-0.6, 1.1, n)                 # base inclination, rad
    return {
        "cos_a": np.cos(a), "sin_a": np.sin(a),
        "W": rng.uniform(5, 400, n), "u": rng.uniform(0, 40, n),
        "c": rng.uniform(0, 25, n), "t": np.tan(np.radians(rng.uniform(0, 38, n))),
        "l": rng.uniform(0.3, 2.0, n), "H": np.where(rng.random(n) < 0.1, rng.uniform(-50, 50, n), 0.0),
        "m_drive": rng.uniform(-100, 100), "radius": rng.uniform(5, 40),
    }


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_march_matches_python(seed, kind):
    arr = _arrays(seed)
    n = arr["cos_a"].size
    fb = np.ones(n) if kind == "constant" else np.sin(np.pi * np.linspace(0, 1, n + 1))[:n]
    for F in (0.6, 1.0, 1.4, 2.3):
        for lam in (-1.5, -0.3, 0.0, 0.25, 0.9, 2.0):
            ref = lem._march_flat_py(arr, F, lam, fb, want_normals=True)
            k = lem._kernel_arrays(arr)
            N = np.empty(n)
            ok, r0, E = _kernels.march(*k, np.ascontiguousarray(fb), F, lam, N)
            if ref is None:
                assert not ok
                continue
            assert ok
            r = r0 - arr["m_drive"] / arr["radius"]
            scale = float(np.sum(np.abs(arr["W"])))
            assert r == pytest.approx(ref[0], rel=1e-12, abs=1e-12 * scale)
            assert E == pytest.approx(ref[1], rel=1e-12, abs=1e-12 * scale)
            np.testing.assert_allclose(N, ref[2], rtol=1e-12, atol=1e-12 * scale)


@pytest.mark.parametrize("seed", range(12))
def test_lambda_scan_matches_python(seed):
    arr = _arrays(seed)
    n = arr["cos_a"].size
    fb = np.sin(np.pi * np.linspace(0, 1, n + 1))[:n]
    lams = np.arange(-6.0, 6.0, 0.05)
    for F in (0.7, 1.3, 2.0):
        ref = lem._E_vec_py(arr, F, lams, fb)
        got = _kernels.e_scan(*lem._kernel_arrays(arr), np.ascontiguousarray(fb), F, lams)
        assert np.array_equal(np.isnan(ref), np.isnan(got))
        ok = ~np.isnan(ref)
        np.testing.assert_allclose(got[ok], ref[ok], rtol=1e-12,
                                   atol=1e-12 * float(np.sum(arr["W"])))


def test_scalar_y_lower_matches_vector():
    c = Circle(3.7, 12.1, 9.3)
    for x in np.linspace(-8, 15, 401):
        assert lem._y_lower_scalar(c, float(x)) == float(c.y_lower(x))


def test_kernel_status_reported():
    assert isinstance(_kernels.HAVE_NUMBA, bool)


@pytest.fixture
def python_only(monkeypatch):
    def run(fn, *a, **k):
        monkeypatch.setattr(_kernels, "HAVE_NUMBA", False)
        try:
            return fn(*a, **k)
        finally:
            monkeypatch.undo()
    return run


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("seed", range(12))
def test_lambda_solve_identical_with_and_without_kernels(seed, python_only):
    arr = _arrays(seed)
    n = arr["cos_a"].size
    for fb in (np.ones(n), np.sin(np.pi * np.linspace(0, 1, n + 1))[:n]):
        for F in (0.8, 1.2, 1.9):
            for hint in (0.0, 0.4, -0.7):
                ref = python_only(lem._solve_lambda, dict(arr), F, fb, lam_hint=hint)
                got = lem._solve_lambda(dict(arr), F, fb, lam_hint=hint)
                assert (math.isnan(ref) and math.isnan(got)) or ref == got
                # the compiled moment residual (lambda + march in one call)
                r_ref = python_only(lem._moment_at, dict(arr), F, fb, hint)
                r_got = lem._moment_at(dict(arr), F, fb, hint)
                for x, y in zip(r_ref, r_got):
                    assert (math.isnan(x) and math.isnan(y)) or x == y


@pytest.mark.parametrize("seed", range(12))
def test_blocked_lambda_scan_identical_to_one_march_per_step(seed):
    """solve_lambda_p marches SCAN_BLOCK scan steps at once (12 Dec 2026,
    speed); it must return exactly what one march per step returns."""
    arr = _arrays(seed)
    n = arr["cos_a"].size
    ca, sa, W, u, c, t, l, H = lem._kernel_arrays(arr)
    scale = max(1.0, abs(float(arr["W"].sum())))
    lams = np.array([-0.9, -0.05, 0.0, 0.3, 0.35, 1.7, 5.98])
    for fb in (np.ones(n), np.ascontiguousarray(np.sin(np.pi * np.linspace(0, 1, n + 1))[1:])):
        for F in np.linspace(0.3, 3.0, 19):
            pre, invF = _kernels.pre_f(ca, sa, W, u, c, t, l, F)
            ok = np.empty(lams.size, dtype=bool)
            e = np.empty(lams.size)
            _kernels.e_block_p(pre, ca, sa, W, t, H, fb, invF, lams, ok, e, np.empty(lams.size))
            for j, lam in enumerate(lams):
                ok1, e1 = _kernels.e_one_p(pre, ca, sa, W, t, H, fb, invF, lam)
                assert ok[j] == ok1 and (not ok1 or e[j] == e1)
            for hint in (0.0, 0.37, -0.81, 2.5):
                a_ = _kernels.solve_lambda_p(pre, ca, sa, W, t, H, fb, invF, hint, 6.0, scale)
                b_ = _kernels.solve_lambda_p_scalar(pre, ca, sa, W, t, H, fb, invF, hint, 6.0, scale)
                assert (math.isnan(a_) and math.isnan(b_)) or a_ == b_


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_mp_solution_identical_on_vp03(python_only):
    """Spencer and GLE on VP03 circles: same F and status either way."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_vp03 import make_ground
    g = make_ground()
    for xc, yc, r in [(35.0, 45.0, 22.0), (38.0, 50.0, 27.0), (30.0, 40.0, 16.0)]:
        sl = lem.build_slices(g, Circle(xc, yc, r), 40)
        for kind in ("constant", "half_sine"):
            ref = python_only(lem.morgenstern_price_solve, sl, kind, circle=Circle(xc, yc, r))
            got = lem.morgenstern_price_solve(sl, kind, circle=Circle(xc, yc, r))
            assert ref.status == got.status
            assert (math.isnan(ref.F) and math.isnan(got.F)) or ref.F == got.F


@pytest.mark.parametrize("seed", range(12))
def test_brent_port_matches_scipy_brentq(seed):
    """The compiled Brent iteration returns exactly SciPy's brentq root on the
    same function and bracket (it follows SciPy's algorithm step by step)."""
    from scipy.optimize import brentq
    arr = _arrays(seed)
    n = arr["cos_a"].size
    k = lem._kernel_arrays(arr)
    eps4 = 4 * np.finfo(float).eps
    n_cmp = 0
    for fb in (np.ones(n), np.sin(np.pi * np.linspace(0, 1, n + 1))[:n]):
        fb = np.ascontiguousarray(fb)
        for F in (0.7, 1.0, 1.3, 2.0):
            lams = np.arange(-6.0, 6.0, 0.05)
            E = _kernels.e_scan(*k, fb, F, lams)
            for j in range(lams.size - 1):
                a, b = lams[j], lams[j + 1]
                if not (np.isfinite(E[j]) and np.isfinite(E[j + 1])) or E[j] * E[j + 1] > 0:
                    continue
                # widen the bracket so the iteration has work to do
                a2, b2 = a - 0.37, b + 0.21

                def f(x):
                    ok, v = _kernels.e_one(*k, fb, F, x)
                    if not ok:
                        raise ValueError("degenerate")
                    return v
                for lo, hi in ((a, b), (a2, b2)):
                    try:
                        ref = brentq(f, lo, hi, xtol=1e-12, rtol=eps4, maxiter=100)
                        ref_code = 1
                    except ValueError:
                        ref_code = None
                    except RuntimeError:
                        ref_code = 3
                    code, got = _kernels._brent_e(*k, fb, F, lo, hi, 1e-12, eps4, 100)
                    if ref_code is None:
                        assert code in (0, 2)
                    else:
                        assert code == ref_code
                        if code == 1:
                            assert got == ref
                            n_cmp += 1
    assert n_cmp > 0


def test_np_sum_matches_numpy_within_rounding():
    """The kernel sums in numpy's pairwise order.  numpy's own order depends
    on how it was built (SIMD unrolling): on GitHub's Windows runner with
    Python 3.10 one sum of 8193 terms differed by 1 ulp (3 Dec 2026), so
    bit-for-bit equality with np.sum cannot be guaranteed on every build.
    Required: agreement within a few units in the last place of the sum of
    absolute values (the bound for a reordered floating-point sum), and
    equality on almost all cases."""
    rng = np.random.default_rng(0)
    cases = list(range(0, 400)) + [1000, 4096, 8193]
    exact = 0
    for n in cases:
        a = rng.standard_normal(n) * 10 ** rng.uniform(-3, 6, n)
        k, r = _kernels.np_sum(a), np.sum(a)
        exact += bool(k == r)
        assert abs(k - r) <= 8 * np.spacing(max(np.sum(np.abs(a)), 1.0)), n
    assert exact >= len(cases) - 5


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_bishop_janbu_fellenius_identical_with_and_without_kernels(python_only):
    """Compiled Bishop / Janbu iterations and the compiled ground-crossing
    bisection return exactly the Python results on VP03 circles."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_vp03 import make_ground
    from brink.geometry import circle_ground_interval
    g = make_ground()
    rng = np.random.default_rng(5)
    for _ in range(60):
        c = Circle(rng.uniform(25, 45), rng.uniform(38, 60), rng.uniform(12, 35))
        iv_ref = python_only(circle_ground_interval, g, c)
        iv = circle_ground_interval(g, c)
        assert iv_ref == iv
        if iv is None:
            continue
        sl = lem.build_slices(g, c, 30, interval=iv)
        if sl is None:
            continue
        for solve in (lambda s: lem.bishop_solve(s, circle=c),
                      lambda s: lem.janbu_corrected_solve(s, c)):
            ref, got = python_only(solve, sl), solve(sl)
            assert ref.status == got.status and ref.iterations == got.iterations
            assert (math.isnan(ref.F) and math.isnan(got.F)) or ref.F == got.F


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_kernels_run_after_reload_from_cache():
    """A fresh interpreter loads the kernels from numba's on-disk cache.  A
    recursive kernel crashed exactly there (access violation, 29 Nov 2026)."""
    import subprocess, sys, pathlib
    code = ("import numpy as np; from brink import _kernels as K; "
            "a = np.linspace(0.5, 1.0, 40); "
            "r = K.bishop_iter(a, a * 0.3, a * 0.5, a * 50, a * 3, a * 0.0, 100.0, 1.0, 1e-12, 500, 1e-6); "
            "s = K.np_sum(np.arange(300.0)); print(r[0], s)")
    root = pathlib.Path(__file__).resolve().parent.parent
    for _ in range(2):           # the first run may compile, the second reloads
        out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True,
                             text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_geometry_kernels_identical(python_only):
    """Compiled circle/ground interval, material-boundary breaks and material
    lookup return exactly the Python results (random circles and points,
    including points on polygon vertices and edges)."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_vp03 import make_ground
    from brink.geometry import circle_ground_interval
    g = make_ground()
    rng = np.random.default_rng(21)
    x0, x1, y0, y1 = g.x_min, g.x_max, g.base_y, g.y_max
    L = x1 - x0
    n_iv = 0
    for _ in range(400):
        c = Circle(rng.uniform(x0 - 0.2 * L, x1 + 0.2 * L), rng.uniform(y0, y1 + L),
                   rng.uniform(0.02 * L, 1.5 * L))
        iv = circle_ground_interval(g, c)
        assert iv == python_only(circle_ground_interval, g, c)
        if iv is not None:
            n_iv += 1
            assert lem._boundary_breaks(g, c, *iv) == \
                python_only(lem._boundary_breaks, g, c, *iv)
    assert n_iv > 50
    pts = [rng.uniform([x0 - 1, y0 - 1], [x1 + 1, y1 + 1], (3000, 2))]
    for r in g.regions:
        P = r.polygon
        pts.append(P)
        pts.append(P + rng.uniform(0, 1, (len(P), 1)) * (np.roll(P, -1, 0) - P))
    Q = np.concatenate(pts)
    np.testing.assert_array_equal(g.material_at(Q[:, 0], Q[:, 1]),
                                  python_only(g.material_at, Q[:, 0], Q[:, 1]))


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_polyline_boundary_breaks_identical(python_only):
    """Compiled material-boundary breaks on polyline surfaces equal the Python
    scan exactly, including surfaces that run along a polygon edge (30 Nov 2026)."""
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_vp03 import make_ground
    from brink.geometry import PolylineSurface
    g = make_ground()
    rng = np.random.default_rng(23)
    x0, x1, y0, y1 = g.x_min, g.x_max, g.base_y, g.y_max
    edges = [(P[k], P[(k + 1) % len(P)]) for P in (r.polygon for r in g.regions)
             for k in range(len(P)) if P[k][0] != P[(k + 1) % len(P)][0]]
    n = 0
    for it in range(300):
        xs = np.sort(rng.uniform(x0, x1, 5))
        if np.any(np.diff(xs) < 1e-3 * (x1 - x0)):
            continue
        ys = rng.uniform(y0, y1, 5)
        if it % 3 == 0:                      # follow a polygon edge for a stretch
            a, b = edges[rng.integers(len(edges))]
            lo, hi = sorted((a[0], b[0]))
            xm = np.linspace(lo, hi, 4)[1:3]
            ym = a[1] + (b[1] - a[1]) * (xm - a[0]) / (b[0] - a[0])
            pts = np.c_[np.r_[lo - 1.0, xm, hi + 1.0], np.r_[ym[0] - 1, ym, ym[-1] - 1]]
        else:
            pts = np.c_[xs, ys]
        s = PolylineSurface(pts)
        u, v = float(pts[0, 0]), float(pts[-1, 0])
        assert lem._boundary_breaks(g, s, u, v) == python_only(lem._boundary_breaks, g, s, u, v)
        n += 1
    assert n > 200


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("seed", range(6))
def test_general_moment_identical_with_and_without_kernels(seed, python_only):
    """The compiled general-arm moment residual (composite / non-circular
    surfaces) equals the Python one exactly (30 Nov 2026)."""
    arr = _arrays(seed)
    n = arr["cos_a"].size
    rng = np.random.default_rng(100 + seed)
    arr["gen"] = {"r": rng.uniform(5, 15, n), "a": rng.uniform(-8, 8, n), "g": rng.uniform(-2, 2, n)}
    arr["radius"] = 12.0
    arr["m_drive"] = float(rng.uniform(-50, 50))
    for fb in (np.ones(n), np.sin(np.pi * np.linspace(0, 1, n + 1))[1:]):
        for F in (0.8, 1.2, 1.9):
            for hint in (0.0, 0.4, -0.7):
                r_ref = python_only(lem._moment_at, dict(arr), F, fb, hint)
                r_got = lem._moment_at(dict(arr), F, fb, hint)
                for x, y in zip(r_ref, r_got):
                    assert (math.isnan(x) and math.isnan(y)) or x == y


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_general_bishop_identical_with_and_without_kernels(python_only):
    """Compiled Bishop about a point (lem._general_solve, non-circular and
    composite surfaces) returns exactly the Python result: F, status and
    iteration count (2 Dec 2026), on VP03 slices about shifted axis points,
    with and without a seismic load moment (passive moment: not exercised)."""
    import sys, pathlib, types
    from dataclasses import replace
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from test_vp03 import make_ground
    from brink.geometry import circle_ground_interval
    g = make_ground()
    rng = np.random.default_rng(7)
    n_ok = n_fail = 0
    for _ in range(80):
        c = Circle(rng.uniform(25, 45), rng.uniform(38, 60), rng.uniform(12, 35))
        iv = circle_ground_interval(g, c)
        if iv is None:
            continue
        sl = lem.build_slices(g, c, 30, interval=iv)
        if sl is None:
            continue
        sl = replace(sl, tan_phi=sl.tan_phi * rng.uniform(0.2, 1.5))
        ax = types.SimpleNamespace(xc=c.xc + rng.uniform(-6, 6), yc=c.yc + rng.uniform(-6, 6),
                                   R=c.R, general=True, axis_defined=True, composite=False)
        kh = float(rng.choice([0.0, 0.15]))
        for method in ("bishop", "fellenius"):
            args = (sl, ax, method, 1e-12, 500, None, kh, None)
            ref, got = python_only(lem._general_solve, *args), lem._general_solve(*args)
            assert ref.status == got.status and ref.iterations == got.iterations
            assert (math.isnan(ref.F) and math.isnan(got.F)) or ref.F == got.F
            if ref.ok:
                assert np.array_equal(ref.normals, got.normals)
                n_ok += 1
            else:
                n_fail += 1
    assert n_ok > 40


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
@pytest.mark.parametrize("seed", range(8))
def test_precomputed_march_identical(seed):
    """e_one_p (lambda-independent terms precomputed per F, 2 Dec 2026)
    returns exactly e_one's (ok, E), and solve_lambda_p the same lambda as
    the pre-change solve_lambda path, for degenerate marches too."""
    arr = _arrays(seed)
    k = lem._kernel_arrays(arr)
    ca, sa, W, u, c, t, l, H = k
    n = ca.size
    for fb in (np.ones(n), np.sin(np.pi * np.linspace(0, 1, n + 1))[1:]):
        for F in (0.05, 0.3, 0.8, 1.3, 2.5):
            pre, invF = _kernels.pre_f(ca, sa, W, u, c, t, l, F)
            for lam in np.linspace(-6, 6, 97):
                r1 = _kernels.e_one(ca, sa, W, u, c, t, l, H, fb, F, lam)
                r2 = _kernels.e_one_p(pre, ca, sa, W, t, H, fb, invF, lam)
                assert r1[0] == r2[0]
                assert r1[1] == r2[1] or (math.isnan(r1[1]) and math.isnan(r2[1]))
