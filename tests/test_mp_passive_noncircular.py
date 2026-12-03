"""Spencer / GLE with passive supports on a non-circular surface
(lem.MP_PASSIVE_HORIZONTAL; observed in Slide's solved #087-2, adopted by the
project owner on 3 Dec 2026): supports on the resisting side of both the
horizontal force balance (H / F) and the moment balance about the surface's
axis (M_sup / F).  Slide's surface #5031 of #087-2 (20 vertices):
Spencer 1.07484, GLE 1.07506; before (T_N / T_S split) 1.0436 / 1.0465.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
F087 = ROOT.parent / "slide_runs" / "2026-12-03" / "slope stability #087-2 (non-circular).slim"

S5031 = np.array([
    [6.000000, 6.000000], [6.594232, 6.079657], [7.188465, 6.156656], [7.805516, 6.582404],
    [8.422567, 7.007767], [8.996281, 7.689641], [9.570660, 8.373323], [10.038668, 8.916569],
    [10.506671, 9.453487], [10.919913, 9.913584], [11.333159, 10.402283], [11.746425, 10.876574],
    [12.159681, 11.345092], [12.543725, 11.774199], [12.927932, 12.190071], [13.525610, 12.816136],
    [14.165942, 13.464520], [14.469228, 13.761029], [14.740630, 14.016889], [15.301333, 15.000000]])


def test_flag_on():
    from slidevibes import lem
    assert lem.MP_PASSIVE_HORIZONTAL


@pytest.mark.skipif(not F087.is_file(), reason="solved Slide file not available")
def test_slide_087_2_surface_5031():
    sys.path.insert(0, str(ROOT / "verification"))
    import run_slim_batch as rsb
    from slidevibes import lem
    from slidevibes.geometry import PolylineSurface

    class Stop(Exception):
        pass
    cap = {}

    def fake(out, model, ground, evaluate, *a, **k):
        cap["g"], cap["ev"] = ground, evaluate
        raise Stop
    real = rsb._noncircular_search
    rsb._noncircular_search = fake
    try:
        rsb.analyse(str(F087))
    except Stop:
        pass
    finally:
        rsb._noncircular_search = real
    s = PolylineSurface(S5031)
    v = cap["ev"](s, lem.surface_ground_interval(cap["g"], s))
    assert v["bishop"] == pytest.approx(1.07772, rel=0.0005)
    assert v["spencer"] == pytest.approx(1.07484, rel=0.001)
    assert v["gle"] == pytest.approx(1.07506, rel=0.001)
