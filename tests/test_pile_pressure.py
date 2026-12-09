"""Lateral-pressure piles: equivalent fluid weight (Slide2 help, "Pile /
Micro Pile", EFW) and Ito & Matsui (1975), brink.supportcap and
brink.reinforcement._pile_pressure_force.

The EFW cases are hand calculations of the help's text equations; the
Ito-Matsui cases check the closed form against limits that follow from the
paper itself (phi -> 0 gives Eq. 23, c = 0 gives Eq. 14, no pile gives no
force).  Neither is a comparison with Slide: #106 (Ito-Matsui) is checked in
the verification batch.
"""
import math

import pytest

from brink.reinforcement import Support, _pile_pressure_force
from brink.supportcap import ito_matsui_p, pile_efw_force


def test_efw_trapezoid_hand_calculation():
    # c = 10 kPa at the top, efw = 20 kN/m3, H = 4 m, S = 2 m:
    # P = 10*4 + 20*16/2 = 200, F = P/S = 100 kN/m;
    # centroid (10*16/2 + 20*64/3)/200 = 2.5333 m below the top
    F, z = pile_efw_force(4.0, 10.0, 20.0, spacing=2.0)
    assert F == pytest.approx(100.0, abs=1e-12)
    assert z == pytest.approx((80.0 + 20.0 * 64.0 / 3.0) / 200.0, abs=1e-12)


def test_efw_triangle_centroid_at_two_thirds():
    F, z = pile_efw_force(6.0, 0.0, 18.0)
    assert F == pytest.approx(18.0 * 36.0 / 2.0)
    assert z == pytest.approx(4.0)


def test_efw_no_length_no_force():
    assert pile_efw_force(0.0, 10.0, 20.0) == (0.0, 0.0)


def test_efw_pile_force_and_location():
    # vertical pile from (0, 10) to (0, 0), crossed at y = 6: H = 4
    s = Support(head=(0.0, 10.0), tip=(0.0, 0.0), kind="pile", pile_mode="efw",
                top_pressure=10.0, efw=20.0, spacing=2.0, force_location="centroid")
    F, at = _pile_pressure_force(s, None, (0.0, 6.0))
    assert F == pytest.approx(100.0)
    assert at[1] == pytest.approx(10.0 - (80.0 + 20.0 * 64.0 / 3.0) / 200.0)
    s.force_location = "intersection"
    F2, at2 = _pile_pressure_force(s, None, (0.0, 6.0))
    assert F2 == pytest.approx(100.0) and at2[1] == pytest.approx(6.0)


def test_efw_pile_top_is_the_higher_end():
    # same pile entered tip-first: the top is still y = 10
    s = Support(head=(0.0, 0.0), tip=(0.0, 10.0), kind="pile", pile_mode="efw",
                top_pressure=10.0, efw=20.0, spacing=2.0)
    F, _ = _pile_pressure_force(s, None, (0.0, 6.0))
    assert F == pytest.approx(100.0)


def test_ito_matsui_phi_zero_limit_is_eq23():
    c, sv, D1, D2 = 20.0, 100.0, 2.4, 1.6
    p0 = ito_matsui_p(c, 0.0, sv, D1, D2)
    eq23 = (c * (D1 * (3.0 * math.log(D1 / D2) + (D1 - D2) / D2 * math.tan(math.pi / 8))
                 - 2.0 * (D1 - D2)) + sv * (D1 - D2))
    assert p0 == pytest.approx(eq23, rel=1e-12)
    # Eq. 13 approaches Eq. 23 continuously
    assert ito_matsui_p(c, 0.001, sv, D1, D2) == pytest.approx(p0, rel=1e-3)


def test_ito_matsui_cohesionless_is_eq14():
    phi, sv, D1, D2 = 30.0, 150.0, 3.2, 2.4
    f = math.radians(phi)
    N = math.tan(math.pi / 4 + f / 2) ** 2
    A = math.sqrt(N) * math.tan(f) + N - 1
    eq14 = sv / N * (D1 * (D1 / D2) ** A
                     * math.exp((D1 - D2) / D2 * N * math.tan(f) * math.tan(math.pi / 8 + f / 4))
                     - D2)
    assert ito_matsui_p(0.0, phi, sv, D1, D2) == pytest.approx(eq14, rel=1e-12)


@pytest.mark.parametrize("c,phi", [(10.0, 20.0), (0.0, 35.0), (25.0, 0.0)])
def test_ito_matsui_no_pile_no_force(c, phi):
    # D2 -> D1 (pile diameter -> 0): p -> 0
    assert abs(ito_matsui_p(c, phi, 80.0, 2.0, 2.0 - 1e-9)) < 1e-6


def test_ito_matsui_grows_with_pile_diameter_and_stress():
    a = ito_matsui_p(10.0, 25.0, 50.0, 2.4, 1.6)
    b = ito_matsui_p(10.0, 25.0, 50.0, 2.4, 1.2)
    c = ito_matsui_p(10.0, 25.0, 100.0, 2.4, 1.6)
    assert 0.0 < a < b and a < c


def test_ito_matsui_rejects_pile_wider_than_spacing():
    with pytest.raises(ValueError, match="D2"):
        ito_matsui_p(10.0, 20.0, 50.0, 0.8, -0.1)


def test_unknown_force_location_refused():
    s = Support(head=(0.0, 10.0), tip=(0.0, 0.0), kind="pile", pile_mode="efw",
                efw=20.0, force_location="loc_flag 7")
    with pytest.raises(ValueError, match="location"):
        _pile_pressure_force(s, None, (0.0, 6.0))
