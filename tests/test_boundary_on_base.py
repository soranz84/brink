"""A material boundary that ends on a polyline slip surface is a slice edge
(16 Dec 2026, GitHub issue #4).  The crossing test counted an edge starting
on the surface but not one ending on it, so a sloping boundary met at its
lower vertex by a surface running along the model base was missed: the
slice across it took one material on both sides (Slide's #077: Bishop
1.4277 on the base against 1.4608 a millionth of a foot above)."""
from __future__ import annotations

import numpy as np
import pytest

from brink import _kernels, lem
from brink.geometry import GeneralSurface, Ground, Material, PolylineSurface, Region

# an embankment whose toe is the model's edge (as #077): a weak core on the
# left, a strong shell on the right; their boundary slopes down to the base
# at x = 60, and both polygons list that edge ENDING on the base
SURF = np.array([[0, 20], [40, 20], [80, 0]], float)
CORE = Region(Material("core", 18.0, 0.0, 20.0),
              np.array([[0, 20], [30, 20], [60, 0], [0, 0]], float))
SHELL = Region(Material("shell", 20.0, 0.0, 38.0),
               np.array([[80, 0], [40, 20], [30, 20], [60, 0]], float))


def _ground():
    return Ground(SURF, [CORE, SHELL], base_y=0.0)


def _surface(dy=0.0):
    # down through the core, then along the base past the boundary to the toe
    return PolylineSurface(np.array([[20, 20], [45, 8], [55, dy], [75, dy], [80, 0]], float))


@pytest.mark.parametrize("compiled", [False, True])
def test_boundary_ending_on_the_surface_is_a_break(monkeypatch, compiled):
    if compiled and not _kernels.HAVE_NUMBA:
        pytest.skip("numba not installed")
    monkeypatch.setattr(_kernels, "HAVE_NUMBA", compiled)
    g = _ground()
    s = _surface()
    br = lem._boundary_breaks(g, s, *lem.surface_ground_interval(g, s))
    assert any(abs(b - 60.0) < 1e-6 for b in br), br


def test_no_jump_when_the_surface_leaves_the_base():
    g = _ground()
    f = []
    for dy in (0.0, 1e-6):
        s = _surface(dy)
        sl = lem.build_slices(g, s, n_slices=30, interval=lem.surface_ground_interval(g, s))
        arm = GeneralSurface(s, 40.0, 60.0, 60.0)
        f.append(lem.janbu_simplified_solve(sl, circle=arm).F)
    # without the fix the two differ by 2.2%; with it by 9e-5 (on the base the
    # stretch along the base edge adds its own slice edge, a slightly
    # different slicing): 0.1% separates the two cases with a wide margin
    assert np.isfinite(f[0]) and f[0] == pytest.approx(f[1], rel=1e-3)
