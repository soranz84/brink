"""Partly filled tension cracks (Ground.crack_water_level, 2 Dec 2026).

The water force on the crack face is gamma_w h^2 / 2 at h/3 above the crack
bottom, h being the water height in the crack, clipped to the crack depth.
Before 2 Dec 2026 the model types "depth", "piezo" and "intersect" were read
as a dry crack.
"""
from __future__ import annotations

import pathlib
import sys


import numpy as np
import pytest

from brink.lem import CrackInfo, crack_loads, crack_water_height

CRACK = CrackInfo(x=10.0, y_arc=15.0, y_top=30.0, side="right")


class _G:
    gamma_w = 9.81
    crack_water = False
    crack_water_level = None

    def pore_pressure_at(self, x, y):
        # water table at y = 18.75 (hydrostatic)
        return np.maximum(9.81 * (18.75 - np.asarray(y)), 0.0)


def _g(level, full=False):
    g = _G()
    g.crack_water_level = level
    g.crack_water = full
    return g


def test_dry_crack_has_no_load():
    assert crack_loads(_g(None), CRACK) == []


@pytest.mark.parametrize("level", [
    ("depth", 3.75),
    ("line", np.array([[0.0, 18.75], [60.0, 18.75]])),
    ("intersect", None),
])
def test_partly_filled_crack_force(level):
    h = 3.75
    assert crack_water_height(_g(level), CRACK) == pytest.approx(h, abs=1e-12)
    (ld,) = crack_loads(_g(level), CRACK)
    assert abs(ld.fx) == pytest.approx(0.5 * 9.81 * h * h, rel=1e-12)
    assert ld.y == pytest.approx(15.0 + h / 3.0, rel=1e-12)
    assert ld.fx < 0.0          # crack on the crest side to the right: pushes to -x


def test_level_is_clipped_to_the_crack():
    assert crack_water_height(_g(("depth", 40.0)), CRACK) == pytest.approx(15.0)
    assert crack_water_height(_g(("line", np.array([[0.0, 5.0], [60.0, 5.0]]))), CRACK) == 0.0
    assert crack_loads(_g(("depth", 0.0)), CRACK) == []


def test_full_crack_unchanged():
    (ld,) = crack_loads(_g(None, full=True), CRACK)
    assert abs(ld.fx) == pytest.approx(0.5 * 9.81 * 15.0 ** 2)


SLIM = pathlib.Path(__file__).resolve().parents[2] / "Slope Stability Verification"


@pytest.mark.skipif(not SLIM.is_dir(), reason="verification models not available")
@pytest.mark.parametrize("fname, method, ref", [
    # manual Table 53.2 (Slide, RocPlane, Priest 1993: 1.049)
    ("slope stability #053.slim", "janbu_simpl", 1.049),
    # manual 27.4, second table (6 ft of water in the 11-ft crack)
    ("slope stability #027-4.slim", "bishop", 1.511),
    ("slope stability #027-4.slim", "spencer", 1.510),
])
def test_partly_filled_crack_models(fname, method, ref):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "verification"))
    import run_slim_batch as rsb
    v = rsb.analyse(str(SLIM / fname))["best"]["values"][method]
    assert abs(v - ref) <= max(0.005, 0.005 * ref)
