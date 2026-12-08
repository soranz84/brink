"""Pore pressures from a finite-element seepage solution (brink.fepore)."""
import numpy as np
import pytest

from brink.fepore import FEPoreField
from brink.geometry import Ground, Material, Region


def _field(head_fn, gamma_w=9.81):
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    return FEPoreField(xy, tris, head_fn(xy[:, 0], xy[:, 1]), gamma_w)


def test_linear_head_is_interpolated_exactly_and_suction_is_dropped():
    f = _field(lambda x, y: 8.0 - 0.1 * x + 0.0 * y)
    x = np.array([1.0, 5.0, 9.0, 5.0])
    y = np.array([1.0, 2.0, 0.5, 9.0])
    u = f.pore_pressure(x, y)
    expect = 9.81 * np.maximum(8.0 - 0.1 * x - y, 0.0)
    assert np.allclose(u, expect, atol=1e-9)
    assert u[3] == 0.0                     # above the phreatic surface: no suction


def test_outside_the_mesh_the_pore_pressure_is_zero():
    f = _field(lambda x, y: 20.0 + 0 * x)
    assert f.pore_pressure([15.0], [1.0])[0] == 0.0


def test_suction_adds_cohesion_with_phi_b_only():
    f = _field(lambda x, y: 4.0 + 0 * x)
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    for phi_b, expect in ((15.0, 9.81 * 3.0 * np.tan(np.radians(15.0))), (0.0, 0.0)):
        reg = Region(Material("s", 20.0, 5.0, 30.0, phi_b=phi_b), poly)
        reg.water_surface = "grid"
        g = Ground(surface=np.array([[0.0, 10.0], [10.0, 10.0]]), regions=[reg],
                   base_y=0.0, pore_grid=f)
        # at y = 7: h - y = -3 m, suction 3 gamma_w; no pore pressure
        assert g.pore_pressure_at([5.0], [7.0])[0] == 0.0
        assert g.suction_cohesion_at([5.0], [7.0])[0] == pytest.approx(expect)
        # below the phreatic surface there is no suction
        assert g.suction_cohesion_at([5.0], [2.0])[0] == 0.0


def test_ground_does_not_clip_a_seepage_field_at_the_drawn_water_table():
    f = _field(lambda x, y: 8.0 + 0 * x)
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    reg = Region(Material("s", 20.0, 5.0, 30.0), poly)
    reg.water_surface = "grid"
    g = Ground(surface=np.array([[0.0, 10.0], [10.0, 10.0]]), regions=[reg], base_y=0.0,
               phreatic=np.array([[0.0, 2.0], [10.0, 2.0]]), pore_grid=f)
    # at y = 5 the drawn water table (y = 2) is below the point, but the
    # seepage solution (h = 8) gives u = 9.81 * 3
    assert g.pore_pressure_at([5.0], [5.0])[0] == pytest.approx(9.81 * 3.0)
