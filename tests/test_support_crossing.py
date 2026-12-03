"""Exact support/polyline crossing against the sampled reference (30 Nov 2026)."""
import numpy as np

from slidevibes.geometry import PolylineSurface
from slidevibes.reinforcement import (_segment_crossing, _segment_crossing_sampled)


class _OnlyYLower:
    """The same surface seen only through y_lower (forces the sampled path)."""

    def __init__(self, s):
        self.s = s

    def y_lower(self, x):
        return self.s.y_lower(x)


def test_exact_crossing_matches_sampled_reference():
    rng = np.random.default_rng(7)
    n_hit = 0
    for _ in range(300):
        xs = np.sort(rng.uniform(0, 50, 6))
        if np.any(np.diff(xs) < 0.5):
            continue
        surf = PolylineSurface(np.c_[xs, rng.uniform(0, 20, 6)])
        a = rng.uniform([-5, -5], [55, 25])
        b = a + rng.uniform([-20, -20], [20, 20])
        t1 = _segment_crossing(surf, tuple(a), tuple(b))
        t0 = _segment_crossing_sampled(_OnlyYLower(surf), tuple(a), tuple(b))
        if t0 is None:
            # the sampled scan can only miss a pair of crossings closer than 1/400
            if t1 is not None:
                p = a + t1 * (b - a)
                assert abs(p[1] - surf.y_lower(p[0])) < 1e-9
            continue
        n_hit += 1
        assert t1 is not None
        assert abs(t1 - t0) < 1e-9
    assert n_hit > 50


def test_vertical_element_and_end_cases():
    surf = PolylineSurface(np.array([[0.0, 10.0], [10.0, 0.0], [20.0, 10.0]]))
    t = _segment_crossing(surf, (10.0, 5.0), (10.0, -5.0))      # vertical, through vertex
    assert abs(t - 0.5) < 1e-12
    assert _segment_crossing(surf, (10.0, 5.0), (12.0, 4.0)) is None   # wholly above
    assert _segment_crossing(surf, (5.0, 5.0), (8.0, 0.0)) == 0.0      # head on the surface
