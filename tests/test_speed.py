"""The faster paths of 1 Jan 2027 give bitwise the results of the former ones
on these cases (for the rare exceptions see lem.MP_BRANCH_FOLLOW):
compiled slicing (lem.SLICE_KERNELS) and following lambda(F) before bisecting
to a branch switch (lem.MP_BRANCH_FOLLOW)."""
import dataclasses

import numpy as np
import pytest

from brink import _kernels, lem
from brink.geometry import Circle, PolylineSurface
from brink.model import load

pytestmark = pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="needs numba")


def _ground(gamma_sat=False):
    """Two layers, a bench (ground corners inside slices) and a water table."""
    d = {"brink": "0.6", "units": "SI",
         "geometry": {"ground_surface": [[0, 10], [20, 10], [31.3, 15.2], [34.1, 15.4], [47, 22], [80, 22]],
                      "base_y": 0},
         "materials": {"fill": {"unit_weight": 18.5, "cohesion": 6, "friction_angle": 28},
                       "clay": {"unit_weight": 19.2, "cohesion": 11, "friction_angle": 21}},
         "regions": [{"material": "fill", "polygon": [[0, 7], [80, 9], [80, 22], [47, 22], [34.1, 15.4],
                                                      [31.3, 15.2], [20, 10], [0, 10]]},
                     {"material": "clay", "polygon": [[0, 0], [80, 0], [80, 9], [0, 7]]}],
         "water": {"water_table": [[0, 9], [30, 11], [80, 17]]},
         "analysis": {"methods": ["spencer"], "surface": {"type": "circle", "center": [30, 35], "radius": 27}}}
    if gamma_sat:
        d["materials"]["fill"]["unit_weight_saturated"] = 20.3
    return load(d).ground


def _surfaces(ground, n, seed=3):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        c = Circle(rng.uniform(22, 42), rng.uniform(24, 50), rng.uniform(12, 40))
        iv = lem.surface_ground_interval(ground, c)
        if iv is None or iv[1] - iv[0] < 6 or iv[0] < 1 or iv[1] > 79 or c.yc - c.R < 0.5:
            continue
        xs = np.concatenate([[iv[0]], np.sort(rng.uniform(*iv, 7)), [iv[1]]])
        out += [(c, iv), (PolylineSurface(np.column_stack([xs, c.y_lower(xs)])), iv)]
    return out


def _same(a, b):
    for f in dataclasses.fields(a):
        u, v = getattr(a, f.name), getattr(b, f.name)
        if isinstance(u, np.ndarray):
            assert u.tobytes() == v.tobytes(), f.name
        elif f.name != "sides":
            assert u == v or u is v, f.name


@pytest.mark.parametrize("gamma_sat", [False, True])
def test_compiled_slicing_is_the_same(monkeypatch, gamma_sat):
    g = _ground(gamma_sat)
    for surf, iv in _surfaces(g, 60):
        fast = lem.build_slices(g, surf, 37, iv)
        monkeypatch.setattr(lem, "SLICE_KERNELS", False)
        slow = lem.build_slices(g, surf, 37, iv)
        monkeypatch.setattr(lem, "SLICE_KERNELS", True)
        _same(fast, slow)


@pytest.mark.parametrize("kind", ["constant", "half_sine"])
def test_following_lambda_changes_no_result(monkeypatch, kind):
    """Same F, status, warnings and normals; and the shortcut is used."""
    g = _ground()
    connected = []
    real = _kernels.lambda_follow
    monkeypatch.setattr(_kernels, "lambda_follow", lambda *a: connected.append(real(*a)) or connected[-1])
    for surf, iv in _surfaces(g, 16):
        sl = lem.build_slices(g, surf, 30, iv)
        axis = surf if isinstance(surf, Circle) else None
        got = []
        for follow in (True, False):
            monkeypatch.setattr(lem, "MP_BRANCH_FOLLOW", follow)
            s = lem.morgenstern_price_solve(sl, kind, circle=axis)
            got.append((repr(s.F), s.status, s.warnings, None if s.normals is None else s.normals.tobytes()))
        assert got[0] == got[1]
    assert sum(connected) > 20


def test_a_real_switch_is_not_called_connected():
    """lambda_follow says yes only for the end it reaches: for a wrong lambda
    at the second F the answer is no."""
    g = _ground()
    surf, iv = _surfaces(g, 2)[0]
    sl = lem.build_slices(g, surf, 30, iv)
    arr = lem._mp_slice_arrays(sl, circle=surf)
    f = np.ones(sl.n_slices)
    F0 = lem.bishop(sl, circle=surf)
    k = lem._kernel_arrays(arr)
    l0, l1 = (lem._solve_lambda(arr, F, f) for F in (F0, 1.05 * F0))
    assert np.isfinite(l0) and np.isfinite(l1)
    assert _kernels.lambda_follow(*k, f, F0, l0, 1.05 * F0, l1)
    assert not _kernels.lambda_follow(*k, f, F0, l0, 1.05 * F0, l1 + 0.3)
