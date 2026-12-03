"""Path search start points drawn along the ground surface (adopted 3 Dec
2026, project owner): Slide2 help, Path Search, start points "on the slope
surface"; a vertical face is part of it.  Slide's critical surfaces of the
walls #090-2 and #093-2 all start on the face just above its toe."""
import numpy as np
import pytest

from brink import pathsearch as ps
from brink.geometry import Ground, Material, Region


def _wall(toe_left=True):
    # 9 m vertical face at x = 6; 8 m of level ground in front of it
    S = np.array([[-2, 6], [6, 6], [6 + 1e-8, 15], [24, 15]], float)
    if not toe_left:
        S = np.array([[-24, 15], [-6 - 1e-8, 15], [-6, 6], [2, 6]], float)
    poly = np.vstack([S, [[S[-1, 0], 0], [S[0, 0], 0]]])
    return Ground(surface=S, regions=[Region(Material("s", 18, 0, 30), poly)], base_y=0)


def test_start_points_reach_the_vertical_face_in_proportion_to_its_length():
    g = _wall()
    rng = np.random.default_rng(0)
    pts = [ps._start_on_surface(g, (-2.0, 6.0), True, rng) for _ in range(20000)]
    on_face = np.mean([abs(p[0] - 6.0) < 1e-7 and p[1] > 6.0 + 1e-9 for p, _ in pts])
    assert on_face == pytest.approx(9.0 / 17.0, abs=0.015)   # 9 m face of 8 + 9 m
    betas = {round(b, 6) for p, b in pts}
    assert betas <= {0.0, 90.0}


def test_start_points_mirror_for_a_toe_on_the_right():
    g = _wall(toe_left=False)
    rng = np.random.default_rng(1)
    pts = [ps._start_on_surface(g, (-6.0, 2.0), False, rng) for _ in range(5000)]
    face = [b for p, b in pts if abs(p[0] + 6.0) < 1e-7 and p[1] > 6.0 + 1e-9]
    assert face and all(b == pytest.approx(90.0) for b in face)
    assert all(b == pytest.approx(0.0) for p, b in pts if p[1] == pytest.approx(6.0) and p[0] > -6.0 + 1e-7)


def test_uniform_in_x_never_starts_on_the_face():
    """The earlier rule (flag off), for the record."""
    g = _wall()
    spec = ps.PathSearchSpec(samples=1, optimize=False, seg_len=2.7, n_max=10,
                             start_range=(-2.0, 6.0), end_limits=((-2.0, 24.0),),
                             toe_left=True, convex=False)
    old = ps.PATH_START_ALONG_SURFACE
    try:
        ps.PATH_START_ALONG_SURFACE = False
        rng = np.random.default_rng(2)
        starts = [s.points[0] for s in (ps.generate_path(g, spec, ((-2.0, 24.0),), rng)
                                        for _ in range(3000)) if s is not None]
    finally:
        ps.PATH_START_ALONG_SURFACE = old
    assert starts and not any(abs(p[0] - 6.0) < 1e-7 and p[1] > 6.0 + 1e-9 for p in starts)


def test_a_start_range_of_zero_width_is_a_fixed_start_point():
    """#063: slope limits (35.6, 35.6); the first version drew no point at all
    and the search found no surface."""
    g = _wall()
    p, beta = ps._start_on_surface(g, (2.0, 2.0), True, np.random.default_rng(0))
    assert p == pytest.approx([2.0, 6.0]) and beta == pytest.approx(0.0)
