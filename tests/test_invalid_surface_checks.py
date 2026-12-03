"""Slide2's documented invalid-surface checks (run_slim_batch.SLIDE_INVALID_CHECKS,
3 Dec 2026; Slide2 help, "Summary of Error Codes"):

  -106  average slice width < 0.0001 x maximum horizontal extent of the soil
  -108  |total driving moment| < 0.1 (model units)

Circles taken from Slide's solved #072 case 1(b): Slide rejected the first two
with -108 and -106 (our engine returned F = 4.4e13 and 2.11 before); the
third is Slide's critical circle (Bishop 1.30615).
"""
from __future__ import annotations

import math
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SLIM = ROOT.parent / "Slope Stability Verification"
F072 = SLIM / "slope stability #072_-_duncan_page101_figure_6-39_case1b_circular.slim"


@pytest.fixture(scope="module")
def ev072():
    if not F072.is_file():
        pytest.skip("verification models not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from verification.compare_slide_circles import batch_evaluator
    _ground, ev = batch_evaluator(str(F072))
    return ev


def _bishop(ev, xc, yc, r):
    from slidevibes.geometry import Circle
    return (ev(Circle(xc, yc, r)) or {})


def test_tiny_driving_moment_is_rejected(ev072):
    out = _bishop(ev072, 16.76, 238.52, 14.922)       # Slide: -108
    v = out.get("bishop")
    assert v is None or not math.isfinite(v)


def test_narrow_slices_are_rejected(ev072):
    out = _bishop(ev072, 523.74, 301.87, 1.111)       # Slide: -106
    v = out.get("bishop")
    assert v is None or not math.isfinite(v)


def test_critical_circle_still_valid(ev072):
    out = _bishop(ev072, 739.757587114129, 252.446868905456, 28.7340539341856)
    assert out["bishop"] == pytest.approx(1.30615, rel=0.005)
