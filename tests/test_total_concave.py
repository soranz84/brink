"""Slide's "Total Concave Angle" is not the sum of the concave angles
(GitHub issue #6, 16 Dec 2026): on Slide's own solved #087-2 (total 2,
maximum 2) the minimum surfaces keep every concave angle below 2 degrees
while their concave angles add up to far more.  brink records the setting
and does not apply it.  Skipped where the solved file is not available (it
is not distributed)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOLVED = ROOT.parent / "slide_runs" / "2026-12-03" / "slope stability #087-2 (non-circular).slim"


def test_readings_of_a_polyline():
    sys.path.insert(0, str(ROOT / "verification"))
    from total_concave_check import readings
    # inclinations 0, -2, -4, 0 degrees: two concave kinks of 2, one convex of 4
    a = np.radians([0.0, -2.0, -4.0, 0.0])
    P = np.vstack([[0.0, 0.0], np.cumsum(np.c_[np.cos(a), np.sin(a)], axis=0)])
    r = readings(P)
    assert r["max"] == pytest.approx(2.0) and r["sum"] == pytest.approx(4.0)
    assert r["run"] == pytest.approx(4.0) and r["any_pair"] == pytest.approx(4.0)
    assert r["net"] == 0.0


def test_slide_minima_obey_the_maximum_not_the_sum():
    if not SOLVED.exists():
        pytest.skip("Slide's solved #087-2 is not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from total_concave_check import check
    r = check(SOLVED)
    assert r["settings"]["total_concave_angle"] == "2" and r["settings"]["use_total_concave_angle"] == "1"
    for m in ("bishop simplified", "spencer", "gle/morgenstern-price"):
        v = r["minima"][m]
        assert v["max"] <= 2.0 and v["sum"] > 5.0


def test_batch_does_not_apply_it():
    sys.path.insert(0, str(ROOT / "verification"))
    import run_slim_batch as rsb
    assert rsb.APPLY_TOTAL_CONCAVE_ANGLE is False
