"""Bishop on a non-circular surface: a slice whose base strength is floored
at zero takes its normal force from vertical equilibrium alone
(lem.GENERAL_FLOOR_VERTICAL_N; observed in Slide, adopted 21 Dec 2026,
GitHub issue #1).  Checked on Slide's surface #3565 of #087-2 (model file
and the owner's slice query not distributed: skipped without them)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from brink import _kernels, lem

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "Slope Stability Verification" / "slope stability #087-2 (non-circular).slim"
S3565 = np.array([[6.0, 6.202965], [7.507125, 8.286428], [8.59949, 10.614299],
                  [9.391976, 13.060564], [9.811079, 15.0]])
SLIDE_BISHOP = 1.10994
#: Slide's base normal forces on the three top slices (owner's query)
SLIDE_N_TOP = (-10.491, -18.188, -25.884)


def _bishop(compiled: bool, monkeypatch, flag: bool = True):
    if not MODEL.exists():
        pytest.skip("Slide's #087-2 model file is not available")
    if compiled and not _kernels.HAVE_NUMBA:
        pytest.skip("numba not installed")
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    from brink.geometry import PolylineSurface
    monkeypatch.setattr(_kernels, "HAVE_NUMBA", compiled)
    monkeypatch.setattr(lem, "GENERAL_FLOOR_VERTICAL_N", flag)
    cap = []
    real = lem.bishop_solve

    def spy(*a, **k):
        s = real(*a, **k)
        cap.append(s)
        return s
    monkeypatch.setattr(lem, "bishop_solve", spy)
    g, ev = batch_evaluator(str(MODEL))
    s = PolylineSurface(S3565)
    v = (ev(s, lem.surface_ground_interval(g, s)) or {}).get("bishop")
    return v, next(c for c in cap if c.ok)


@pytest.mark.parametrize("compiled", [False, True])
def test_reproduces_slides_surface_3565(monkeypatch, compiled):
    v, sol = _bishop(compiled, monkeypatch)
    assert v == pytest.approx(SLIDE_BISHOP, rel=2e-4)
    # the three top slices: N' from vertical equilibrium, as Slide's query
    assert np.asarray(sol.normals[-3:]) == pytest.approx(SLIDE_N_TOP, rel=0.02)


def test_compiled_equals_python_and_the_old_form_differs(monkeypatch):
    a, _ = _bishop(False, monkeypatch)
    b, _ = _bishop(True, monkeypatch) if _kernels.HAVE_NUMBA else (a, None)
    assert a == b
    old, _ = _bishop(False, monkeypatch, flag=False)
    assert old == pytest.approx(1.17556, rel=1e-4)      # brink until 21 Dec 2026: +5.9%
