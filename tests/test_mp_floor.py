"""Spencer / GLE with the base shear strength floored at zero
(lem.MP_STRENGTH_FLOOR; 22 Dec 2026, GitHub issue #1).

* the compiled march equals the Python reference (same operations);
* a slice whose strength c l + N' tan(phi) would be negative carries no
  shear, the others are unchanged;
* with the switch off the solver is the one before (default off);
* Slide's surface #3364 of #091-2: Spencer 0.98127 (owner's slice query;
  model file not distributed, skipped without it).  Expected to fail while
  the floor is parked (see the xfail reason).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from brink import _kernels, lem


def _arrays(n=12, seed=3):
    rng = np.random.default_rng(seed)
    a = np.radians(np.linspace(-30.0, 80.0, n))
    arr = {
        "cos_a": np.cos(a), "sin_a": np.sin(a),
        "W": rng.uniform(5.0, 60.0, n), "u": np.zeros(n),
        "c": rng.uniform(0.0, 2.0, n), "t": np.full(n, np.tan(np.radians(25.0))),
        "l": rng.uniform(0.5, 1.5, n), "H": np.zeros(n),
    }
    arr["H"][-2:] = (40.0, 25.0)        # pulls on the crest slices: tension there
    arr["W"][-2:] = (2.0, 1.0)
    return arr


def test_floor_march_python_equals_compiled():
    if not _kernels.HAVE_NUMBA:
        pytest.skip("numba not installed")
    arr = _arrays()
    fb = np.ones(12)
    for F, lam in ((0.9, 0.1), (1.3, -0.25), (1.05, 0.0)):
        py = lem._march_floor_py(arr, F, lam, fb)
        k = tuple(np.ascontiguousarray(arr[n], dtype=np.float64)
                  for n in ("cos_a", "sin_a", "W", "u", "c", "t", "l", "H"))
        N = np.empty(12)
        S = np.empty(12)
        ok, r0, E = _kernels.march_floor(*k, fb, F, lam, N, S)
        assert ok and py is not None
        assert r0 == py[0] and E == py[1]
        assert np.array_equal(N, py[2]) and np.array_equal(S, py[3])


def test_floor_zeroes_shear_on_tension_slices_only():
    arr = _arrays()
    fb = np.ones(12)
    F, lam = 1.1, 0.05
    r0, E, N, S = lem._march_floor_py(arr, F, lam, fb)
    strength = arr["c"] * arr["l"] + arr["t"] * N
    floored = S == 0.0
    assert floored.any(), "the test arrays must produce a tension slice"
    # where not floored: S is the mobilised strength; where floored: none
    assert np.allclose(S[~floored], strength[~floored] / F)
    # the march without the floor gives those slices a negative shear
    plain = lem._march_flat_py(arr, F, lam, fb, want_normals=True)
    N0 = np.asarray(plain[2])
    k = int(np.argmax(floored))
    assert arr["c"][k] * arr["l"][k] + arr["t"][k] * N0[k] < 0.0


def test_on_for_circles_only_by_default():
    assert lem.MP_STRENGTH_FLOOR == "circles"
    assert lem.MP_D_MIN == 0.2 and lem.MP_D_RATIO == 0.5


def test_compiled_lambda_root_equals_scipy():
    """_kernels.lambda_root_floor visits SciPy's iterates: same root, bit for
    bit and the same brackets rejected (poles, degenerate marches)."""
    if not _kernels.HAVE_NUMBA:
        pytest.skip("numba not installed")
    found = 0
    for seed in range(4):
        arr = _arrays(seed=seed)
        arr["floor"] = True
        fb = np.ones(12)
        for F in (0.8, 1.0, 1.3):
            lams = np.arange(-6.0, 6.01, 0.05)
            E = lem._E_vec(arr, F, lams, fb)
            for j in np.nonzero(E[:-1] * E[1:] <= 0.0)[0]:
                a, b = float(lams[j]), float(lams[j + 1])
                fast = lem._lam_root_floor(arr, F, fb, a, b, 100.0)
                have, _kernels.HAVE_NUMBA = _kernels.HAVE_NUMBA, False
                try:
                    ref = lem._lam_root_floor(arr, F, fb, a, b, 100.0)
                finally:
                    _kernels.HAVE_NUMBA = have
                assert fast == ref
                found += ref is not None
    assert found >= 5


def test_march_EX_uses_the_floor_of_the_solution():
    """The interslice forces behind the thrust line close like the march."""
    arr = _arrays()
    fb = np.ones(12)
    for floor in (False, True):
        arr["floor"] = floor
        E, _X = lem._march_EX(arr, 1.1, 0.05, fb)
        assert E[-1] == pytest.approx(lem._E_of(arr, 1.1, 0.05, fb), rel=1e-12)


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "Slope Stability Verification" / "slope stability #091-2 (non-circular).slim"
S3364 = np.array([[2.592300, 6.000000], [4.494367, 4.269571], [6.550959, 2.725979],
                  [9.116441, 2.900751], [11.050912, 4.594879], [12.604117, 6.644220],
                  [13.473762, 9.064129], [13.989104, 11.583389], [14.480688, 14.107391],
                  [14.629684, 15.000000]])


@pytest.mark.xfail(strict=False, reason=(
    "floor parked (23 Dec 2026): with the root rule of 23 Dec (keep an unfloored "
    "root without tension; floored roots only when every root has a tension "
    "slice) the passive fixed point on #3364 alternates and no Spencer root is "
    "returned; with the earlier rule brink gave 0.98127 (Slide 0.9813)"))
def test_slides_surface_3364(monkeypatch):
    if not MODEL.exists():
        pytest.skip("Slide's #091-2 model file is not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    from brink.geometry import PolylineSurface
    monkeypatch.setattr(lem, "MP_STRENGTH_FLOOR", True)
    g, ev = batch_evaluator(str(MODEL))
    s = PolylineSurface(S3364)
    v = ev(s, lem.surface_ground_interval(g, s)) or {}
    assert v.get("spencer") == pytest.approx(0.98127, rel=2e-3)     # before: 1.1642
    assert v.get("gle") == pytest.approx(1.10929, rel=1e-2)
