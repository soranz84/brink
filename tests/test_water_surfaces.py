"""Per-material water surfaces (Slide2 help, "Water Parameters" and "Add
Piezometric Line"): u = gamma_w * h * Hu, h the vertical distance up to the
material's water surface (water table or piezometric line), Hu a value or
Auto = cos^2(inclination of the surface above the point); no water surface ->
u = 0; a surface that does not extend over the point -> no factor of safety."""
import numpy as np
import pytest

from slidevibes import Circle
from slidevibes.geometry import Ground, Material, Region
from slidevibes.lem import bishop, build_slices

GW = 9.81
SURF = np.array([[0.0, 10.0], [10.0, 10.0], [20.0, 20.0], [40.0, 20.0]])
UPPER = np.array([[0, 5], [40, 5], [40, 20], [20, 20], [10, 10], [0, 10]], float)
LOWER = np.array([[0, -10], [40, -10], [40, 5], [0, 5]], float)
WT = np.array([[0.0, 8.0], [40.0, 16.0]])          # inclined, slope 0.2
PZ = np.array([[0.0, 12.0], [40.0, 12.0]])         # horizontal


def ground(lines=None, upper=("wt", 1.0), lower=("wt", 1.0), phreatic=WT):
    ru = Region(Material("upper", 18.0, 5.0, 30.0), UPPER,
                water_surface=upper[0], hu=upper[1])
    rl = Region(Material("lower", 19.0, 10.0, 25.0), LOWER,
                water_surface=lower[0], hu=lower[1])
    return Ground(surface=SURF, regions=[ru, rl], base_y=-10.0, phreatic=phreatic,
                  gamma_w=GW, water_lines=lines)


def test_same_as_single_water_table_when_all_on_it_with_hu_1():
    x = np.linspace(1, 39, 25)
    y = np.full_like(x, 3.0) + 0.1 * x
    legacy = ground().pore_pressure_at(x, y)
    per_mat = ground({"wt": WT}).pore_pressure_at(x, y)
    np.testing.assert_allclose(per_mat, legacy, rtol=0, atol=1e-12)


def test_piezo_line_none_and_custom_hu():
    g = ground({"wt": WT, "pz1": PZ}, upper=("pz1", 0.5), lower=(None, 1.0))
    u = g.pore_pressure_at(np.array([5.0, 5.0]), np.array([7.0, 0.0]))
    assert u[0] == pytest.approx(GW * 0.5 * (12.0 - 7.0))     # upper: piezo, Hu 0.5
    assert u[1] == 0.0                                          # lower: no water surface


def test_auto_hu_is_cos_squared_of_surface_inclination():
    g = ground({"wt": WT}, upper=("wt", None), lower=("wt", None))
    x, y = np.array([20.0]), np.array([2.0])
    h = (8.0 + 0.2 * 20.0) - 2.0
    assert g.pore_pressure_at(x, y)[0] == pytest.approx(GW * h / (1.0 + 0.2 ** 2))


def test_above_the_surface_is_dry():
    g = ground({"pz1": PZ}, upper=("pz1", 1.0), lower=("pz1", 1.0), phreatic=None)
    assert g.pore_pressure_at(np.array([30.0]), np.array([15.0]))[0] == 0.0


def test_surface_not_spanning_the_slice_gives_no_result():
    short = np.array([[0.0, 12.0], [15.0, 12.0]])
    g = ground({"pz1": short}, upper=("pz1", 1.0), lower=("pz1", 1.0), phreatic=None)
    assert np.isnan(g.pore_pressure_at(np.array([30.0]), np.array([8.0]))[0])
    c = Circle(14.0, 32.0, 23.0)          # arc spans x beyond 15
    assert build_slices(g, c, 30) is None
    ok = ground({"pz1": PZ}, upper=("pz1", 1.0), lower=("pz1", 1.0), phreatic=None)
    sl = build_slices(ok, c, 30)
    assert sl is not None and np.isfinite(bishop(sl, circle=c))
