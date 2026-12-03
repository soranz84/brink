"""Speed-ups that must not change a single bit (2 Dec 2026).

Each fast path is compared with the code it shortcuts, on real verification
models, by exact equality.
"""
import pathlib

import numpy as np
import pytest

from slidevibes import Circle, lem
from slidevibes.geometry import circle_ground_interval

SLIM = pathlib.Path(__file__).resolve().parents[2] / "Slope Stability Verification"


def _ground(name):
    from slidevibes.slim import read_slim
    from slidevibes.slimmodel import build_ground
    p = SLIM / name
    if not p.exists():
        pytest.skip(f"{name} not available")
    return build_ground(read_slim(str(p)))


def _circles(g, rng, n):
    x0, x1 = float(g.surface[0, 0]), float(g.surface[-1, 0])
    y0, y1 = float(g.surface[:, 1].min()), float(g.surface[:, 1].max())
    L = x1 - x0
    for _ in range(n):
        c = Circle(rng.uniform(x0, x1), rng.uniform(y1, y1 + L), 0.0)
        c = Circle(c.xc, c.yc, rng.uniform(c.yc - y1 + 0.05 * L, c.yc - y0 + 0.3 * L))
        iv = circle_ground_interval(g, c)
        if iv is not None:
            yield c, iv


@pytest.mark.parametrize("name", ["slope stability #042-circular.slim",
                                  "slope stability #065-circular.slim",
                                  "slope stability #069-circular.slim",
                                  "slope stability #092-1 (circular).slim"])
def test_ponded_fast_path_identical(name, monkeypatch):
    g = _ground(name)
    rng = np.random.default_rng(3)
    n_loads = 0
    for c, iv in _circles(g, rng, 60):
        for ns in (25, 50):
            sl = lem.build_slices(g, c, ns, interval=iv)
            if sl is None:
                continue
            got = lem.ponded_loads(g, sl, c)
            monkeypatch.setattr(lem, "PONDED_FAST_PATH", False)
            ref = lem.ponded_loads(g, sl, c)
            monkeypatch.undo()
            assert got == ref
            n_loads += len(ref)
    assert n_loads > 0


@pytest.mark.parametrize("name", ["slope stability #044-powercurve.slim",
                                  "slope stability #045-powercurve.slim",
                                  "slope stability #061-powercurve.slim"])
def test_envelope_kernel_identical(name, monkeypatch):
    """Compiled power-curve iteration (lem._envelope_fast) = the Python
    _with_envelope path: F, status, iterations, warnings and base normals."""
    from slidevibes import _kernels
    if not _kernels.HAVE_NUMBA:
        pytest.skip("numba not installed")
    g = _ground(name)
    rng = np.random.default_rng(11)
    solvers = {
        "bishop": lambda sl, c: lem.bishop_solve(sl, circle=c),
        "janbu": lambda sl, c: lem.janbu_simplified_solve(sl, circle=c),
        "ordinary": lambda sl, c: lem.fellenius_solve(sl, circle=c),
    }
    n_conv, n_fast, statuses = 0, 0, set()
    for c, iv in _circles(g, rng, 120):
        sl = lem.build_slices(g, c, 30, interval=iv)
        if sl is None or sl.envelope is None:
            continue
        n_fast += lem._envelope_fast(sl, "bishop", 1e-12, 500, c, None, 0.0, None,
                                     None) is not None
        for key, solve in solvers.items():
            got = solve(sl, c)
            monkeypatch.setattr(lem, "ENVELOPE_KERNEL", False)
            ref = solve(sl, c)
            monkeypatch.undo()
            statuses.add(ref.status)
            assert (got.status, got.iterations, got.warnings) == \
                (ref.status, ref.iterations, ref.warnings), key
            assert (np.isnan(ref.F) and np.isnan(got.F)) or got.F == ref.F, key
            if ref.ok:
                n_conv += 1
                assert np.array_equal(got.normals, ref.normals), key
    assert n_conv > 50 and n_fast > 20      # the compiled path did run


def test_crack_truncation_composite_scalar_path_identical():
    """truncate_at_crack on composite surfaces: the scalar bisection path
    equals the generic vector path (a proxy without the composite flag)."""
    from slidevibes.geometry import CompositeSurface
    g = _ground("slope stability #057-slope3-composite.slim")
    if g.crack_line is None or g.bottom is None:
        pytest.skip("model has no crack line / bottom")

    class Proxy:
        def __init__(self, s):
            self.s = s

        def y_lower(self, x):
            return self.s.y_lower(x)

    rng = np.random.default_rng(5)
    n_cut = 0
    for c, iv in _circles(g, rng, 300):
        cs = CompositeSurface(c, g.bottom)
        got = lem.truncate_at_crack(g, cs, iv)
        ref = lem.truncate_at_crack(g, Proxy(cs), iv)
        assert got[0] == ref[0]
        assert (got[1] is None) == (ref[1] is None)
        if got[1] is not None:
            assert (got[1].x, got[1].y_arc, got[1].y_top, got[1].side) == \
                (ref[1].x, ref[1].y_arc, ref[1].y_top, ref[1].side)
            n_cut += 1
    assert n_cut > 20
