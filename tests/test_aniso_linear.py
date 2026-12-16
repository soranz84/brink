"""Anisotropic Linear strength model (9 Dec 2026).

Slide2 help, "Anisotropic Linear": t = (|alpha| - A) / (B - A); c and tan(phi)
are c1, tan phi1 for t <= 0, c2, tan phi2 for t >= 1 and linear in t between.
"""
import numpy as np
import pytest

from brink.geometry import Material, aniso_linear, anisotropy_direction

BED = Material("rock", gamma=26.0, c=10.0, phi=15.0, aniso=(20.0, 25.0, 5.0, 10.0, 0.0))


def _cp(base, mat=BED, x=0.0, y=0.0):
    c, t = aniso_linear(mat, np.array([base]), np.array([x]), np.array([y]))
    return float(c[0]), float(np.degrees(np.arctan(t[0])))


def test_bedding_rock_mass_and_linear_transition():
    assert _cp(0.0) == pytest.approx((10.0, 15.0))         # along the bedding
    assert _cp(4.9) == pytest.approx((10.0, 15.0))         # |alpha| <= A
    assert _cp(-10.0) == pytest.approx((20.0, 25.0))       # |alpha| >= B
    assert _cp(60.0) == pytest.approx((20.0, 25.0))
    c, phi = _cp(7.5)                                      # t = 0.5
    assert c == pytest.approx(15.0)
    tan_mid = 0.5 * (np.tan(np.radians(15.0)) + np.tan(np.radians(25.0)))
    assert phi == pytest.approx(np.degrees(np.arctan(tan_mid)))   # tan phi linear, not phi


def test_alpha_is_the_acute_angle():
    # a base at 175 deg is 5 deg from horizontal bedding; at 100 deg it is 80 deg
    assert _cp(175.0) == pytest.approx((10.0, 15.0))
    assert _cp(-172.5)[0] == pytest.approx(15.0)
    mat = Material("r", 26.0, 10.0, 15.0, aniso=(20.0, 25.0, 5.0, 10.0, 30.0))
    assert _cp(-150.0, mat) == pytest.approx((10.0, 15.0))  # -150 is parallel to 30


def test_anisotropic_surface_direction_from_nearest_segment():
    S = ((0.0, 0.0), (10.0, 0.0), (20.0, 10.0))           # 0 deg, then 45 deg
    d = anisotropy_direction(S, np.array([5.0, 18.0]), np.array([-2.0, 6.0]))
    assert d == pytest.approx([0.0, 45.0])
    mat = Material("r", 26.0, 10.0, 15.0, aniso=(20.0, 25.0, 5.0, 10.0, S))
    assert _cp(45.0, mat, 18.0, 6.0) == pytest.approx((10.0, 15.0))
    assert _cp(45.0, mat, 5.0, -2.0) == pytest.approx((20.0, 25.0))


def test_vertex_tie_takes_the_later_segment():
    """A point whose nearest point on the surface is a vertex takes the later
    segment (observed in Slide's solved #105, adopted 9 Dec 2026)."""
    S = ((0.0, 0.0), (10.0, 0.0), (20.0, -10.0))          # 0 deg, then -45 deg
    # above the bend: the vertex (10, 0) is the nearest point of both
    # segments, 5 m away
    assert anisotropy_direction(S, np.array([10.0]), np.array([5.0]))[0] == pytest.approx(-45.0)
    # not a tie: nearer to the first segment
    assert anisotropy_direction(S, np.array([5.0]), np.array([1.0]))[0] == pytest.approx(0.0)


def test_a_tie_is_geometric_not_a_tolerance():
    """(16 Dec 2026, issue #2) A point on the normal to the first segment at
    its end vertex, a hair inside the first segment's range, is nearer to
    the first segment and takes it, however small the difference; only where
    the vertex is the nearest point of both segments (the wedge beyond the
    bend) does the later one win.  Slide's query of brink's #105 surface: a
    base midpoint 1.6e-10 m nearer to the earlier segment took the earlier
    one; until then brink's tolerance of 1e-9 x 20 m gave the later."""
    S = ((0.0, 0.0), (10.0, 0.0), (20.0, -10.0))
    # the point (10 - 1e-9, 5): projection inside the first segment
    assert anisotropy_direction(S, np.array([10.0 - 1e-9]), np.array([5.0]))[0] == pytest.approx(0.0)
    # in the wedge (nearest point of both = the vertex): the later segment
    assert anisotropy_direction(S, np.array([10.0 + 1e-9]), np.array([5.0]))[0] == pytest.approx(-45.0)
    assert anisotropy_direction(S, np.array([10.0]), np.array([5.0]))[0] == pytest.approx(-45.0)


def test_a_not_below_b_is_refused():
    with pytest.raises(ValueError):
        _cp(0.0, Material("r", 26.0, 10.0, 15.0, aniso=(20.0, 25.0, 10.0, 5.0, 0.0)))
