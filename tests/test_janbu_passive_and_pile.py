"""Janbu with passive supports and the micro-pile force direction (3 Dec 2026).

Two observed rules, read from Slide's solved #048 and #049 (not documented in
the material available to the project; adopted by the project owner on
3 Dec 2026; flags lem.JANBU_PASSIVE_HORIZONTAL and
reinforcement.PILE_PARALLEL_TO_SURFACE):

* Janbu, passive support: the full support vector acts on its slice; only
  its horizontal component moves to the resisting side of the horizontal
  force balance.
* Micro-pile (``mpforcedirection: 0``): the shear force acts parallel to the
  slip surface, against sliding.

#054 was not used to find either rule and checks the pile rule independently.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

from brink import lem, reinforcement
from brink.geometry import PolylineSurface
from brink.reinforcement import Support, resolve

SLIM = pathlib.Path(__file__).resolve().parents[2] / "Slope Stability Verification"


class _Ground:
    slide_sign = -1.0      # mass slides towards -x

    @staticmethod
    def y_top(x):
        return np.full(np.shape(x), 40.0)   # ground surface above the pile head


def test_pile_force_parallel_to_surface_against_sliding():
    # plane rising to the right at 42.4 deg (as #049); the mass slides down-left
    surf = PolylineSurface(np.array([[0.0, 0.0], [35.962, 32.839]]))
    pile = Support(head=(10.0, 30.0), tip=(10.0, -6.0), kind="pile", shear=5900.0,
                   active=True, pile_direction=0)
    (r,) = resolve([pile], surf, _Ground())
    t = np.array([35.962, 32.839]) / np.hypot(35.962, 32.839)
    assert np.allclose(r.direction, t)          # up the slope: resists sliding
    assert r.force == pytest.approx(5900.0)


def test_unknown_pile_direction_is_refused():
    surf = PolylineSurface(np.array([[0.0, 0.0], [35.962, 32.839]]))
    pile = Support(head=(10.0, 30.0), tip=(10.0, -6.0), kind="pile", shear=5900.0,
                   pile_direction=1)
    with pytest.raises(ValueError):
        resolve([pile], surf, _Ground())


def test_flags_on():
    assert lem.JANBU_PASSIVE_HORIZONTAL
    assert reinforcement.PILE_PARALLEL_TO_SURFACE


@pytest.mark.skipif(not SLIM.is_dir(), reason="verification models not available")
@pytest.mark.parametrize("fname, method, ref", [
    # manual Table 48 (Janbu, passive nails; minimum over the swept planes)
    ("slope stability #048.slim", "janbu", 0.922),
    # manual Table 49 (active tiebacks and a micro-pile)
    ("slope stability #049.slim", "janbu_simpl", 1.446),
    ("slope stability #049.slim", "janbu", 1.479),
    # manual Table 54 (passive micro-pile), independent of the rules' evidence
    ("slope stability #054-with pile.slim", "bishop", 1.193),
])
def test_models(fname, method, ref):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "verification"))
    import run_slim_batch as rsb
    v = rsb.analyse(str(SLIM / fname))["best"]["values"][method]
    assert abs(v - ref) <= max(0.005, 0.005 * ref)
