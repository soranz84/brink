"""Saturated unit weight below the Water Table (Slide2 help, Unit Weight; 30 Nov 2026)."""
import numpy as np
import pytest

from slidevibes import lem
from slidevibes.geometry import Ground, Material, Region

POLY = np.array([[0, -10], [50, -10], [50, 10], [0, 10]], float)
SURF = np.array([[0.0, 10.0], [50.0, 10.0]])


def _ground(gsat, wt_y=3.3):
    m = Material("s", 18.0, 5.0, 30.0, gamma_sat=gsat)
    return Ground(surface=SURF, regions=[Region(m, POLY)], base_y=-10.0,
                  phreatic=np.array([[0.0, wt_y], [50.0, wt_y]]))


def test_column_split_exactly_at_water_table():
    g = _ground(21.0)
    w, _ = lem._column_weight(g, np.array([25.0]), np.array([-2.0]), np.array([10.0]))
    assert w[0] == pytest.approx(18.0 * (10 - 3.3) + 21.0 * (3.3 + 2.0), rel=1e-12)


def test_no_saturated_weight_is_unchanged():
    g = _ground(None)
    w, _ = lem._column_weight(g, np.array([25.0]), np.array([-2.0]), np.array([10.0]))
    assert w[0] == pytest.approx(18.0 * 12.0, rel=1e-12)


def test_weight_table_kept_separately_from_phreatic():
    g = _ground(21.0)
    g.phreatic = np.array([[0.0, -5.0], [50.0, -5.0]])   # e.g. a drawdown line
    w, _ = lem._column_weight(g, np.array([25.0]), np.array([-2.0]), np.array([10.0]))
    assert w[0] == pytest.approx(18.0 * 6.7 + 21.0 * 5.3, rel=1e-12)
