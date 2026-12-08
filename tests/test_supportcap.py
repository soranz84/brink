"""Hand calculations of the Slide2 verification manual (#110, #111) against
brink.supportcap."""
import pytest

from brink.supportcap import efp_wall_force, helical_capacity

# Table 111.1: distance from the anchor head (m) -> pullout (shallow,
# individual bearing, cylindrical shear), stripping (same), min, mode
TABLE_111_1 = [
    (0.0, (245.1029, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (0.5, (220.5926, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (1.0, (196.0823, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (1.5, (171.5720, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (2.0, (147.0617, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (2.5, (122.5515, 275.3961, 189.8399), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (3.0, (98.0412, 183.5974, 140.8193), (80.0, 80.0, 80.0), 80.0, "stripping"),
    (3.5, (73.5309, 183.5974, 140.8193), (104.5103, 171.7987, 171.7987), 73.5309, "pullout"),
    (4.0, (49.0206, 91.7987, 91.7987), (129.0206, 171.7987, 171.7987), 49.0206, "pullout"),
    (4.5, (24.5103, 91.7987, 91.7987), (153.5309, 263.5974, 220.8193), 24.5103, "pullout"),
    (5.0, (0.0, 0.0, 0.0), (178.0412, 263.5974, 220.8193), 0.0, "pullout"),
]
# anchor from (7.5, 7.5) to (12.5, 7.5); helices at 10.5, 11.5, 12.5 (3, 4, 5 m
# from the head), d = 0.2 m, shaft 0.1 m; c = 15 kPa, phi = 35 deg, 4.5 m of
# soil at 20 kN/m3 above it (q' = 90 kPa); H = 80 kN, T = 85 kN, S = 1 m
KW = dict(helices=[3.0, 4.0, 5.0], d_helix=0.2, d_shaft=0.1, c=15.0, phi_deg=35.0,
          q=90.0, head_capacity=80.0, tensile=85.0, spacing_out_of_plane=1.0)
KEYS = ("shallow", "individual_bearing", "cylindrical_shear")


@pytest.mark.parametrize("s, pull, strip, applied, mode", TABLE_111_1)
def test_helical_anchor_table_111_1(s, pull, strip, applied, mode):
    r = helical_capacity(s, **KW)
    for k, v in zip(KEYS, pull):
        assert r.pullout[k] == pytest.approx(v, abs=5e-4)
    for k, v in zip(KEYS, strip):
        assert r.stripping[k] == pytest.approx(v, abs=5e-4)
    assert r.tensile == 85.0
    assert r.applied == pytest.approx(applied, abs=5e-4)
    assert r.mode == mode


def test_helical_anchor_intermediate_values():
    # manual 111.4: tau = 78.0187, N_q = 33.2961, N_c = 46.1236
    r = helical_capacity(3.5, **KW)
    assert r.tau == pytest.approx(78.0187, abs=5e-5)
    assert r.Nq == pytest.approx(33.2961, abs=5e-5)
    assert r.Nc == pytest.approx(46.1236, abs=5e-5)
    assert r.helix_area == pytest.approx(0.02356, abs=5e-6)


def test_efp_wall_force_is_the_area_of_the_profile():
    # manual #110: 5 ft wall, 0 at the top to 125 psf at the bottom -> 312.5
    P, z = efp_wall_force(5.0, [0.0, 1.0], [0.0, 125.0])
    assert P == pytest.approx(312.5, rel=1e-12)
    assert z == pytest.approx(5.0 * 2.0 / 3.0, rel=1e-12)
