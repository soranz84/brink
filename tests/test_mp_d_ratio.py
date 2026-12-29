"""The denominator limit of Spencer and GLE on circles (lem.MP_D_RATIO, 29 Dec
2026) on Slide's critical circle of #012 (model file not distributed, skipped
without it): D = 0.198-0.199 with m_alpha = 0.21; Slide 1.0790 (Spencer) and
1.0769 (GLE).  Rejected with the rule off or with a ratio above its own.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from brink import Circle, lem

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT.parent / "Slope Stability Verification" / "slope stability #012.slim"
CRITICAL = Circle(25.19319818767, 15.282899241975, 7.71543696009916)


@pytest.fixture(scope="module")
def evaluate():
    if not MODEL.exists():
        pytest.skip("Slide's #012 model file is not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    return batch_evaluator(str(MODEL))[1]


def test_slides_critical_circle_of_012(evaluate):
    v = evaluate(CRITICAL, None)
    assert v["spencer"] == pytest.approx(1.0790, rel=3e-3)       # brink 1.0766
    assert v["gle"] == pytest.approx(1.0769, rel=3e-3)           # brink 1.0745


def test_rule_off_rejects_it(evaluate, monkeypatch):
    monkeypatch.setattr(lem, "MP_D_RATIO", None)
    v = evaluate(CRITICAL, None)
    assert v["spencer"] is None or not np.isfinite(v["spencer"])


def test_ratio_above_the_circles_own_rejects_it(evaluate, monkeypatch):
    # D / m_alpha is about 0.92 on this circle
    monkeypatch.setattr(lem, "MP_D_RATIO", 0.99)
    v = evaluate(CRITICAL, None)
    assert v["spencer"] is None or not np.isfinite(v["spencer"])


def test_floor_creates_no_solution(monkeypatch):
    """#038-1: on this circle Spencer has no root without the floor.  The wider
    search with the floor finds one (1.5694, Bishop 1.6164); Slide rejects
    such circles (report, 29 Dec 2026), so it is not used."""
    model = MODEL.parent / "slope stability #038-1 (h=61m).slim"
    if not model.exists():
        pytest.skip("Slide's #038-1 model file is not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    ev = batch_evaluator(str(model))[1]
    circle = Circle(48.03784455814885, 53.26042629527176, 12.990988615140779)
    v = ev(circle, None)
    assert v["bishop"] == pytest.approx(1.6164, abs=1e-3)
    assert v["spencer"] is None or not np.isfinite(v["spencer"])
    monkeypatch.setattr(lem, "MP_STRENGTH_FLOOR", True)
    assert ev(circle, None)["spencer"] == pytest.approx(1.5694, abs=1e-3)


def test_floor_does_not_jump_to_another_root():
    """#092-1: next to brink's root (1.2577, lambda -5.12) there is none with
    the floor; the wider search returned 0.7029 (lambda +3.02, Bishop 1.2076)."""
    model = MODEL.parent / "slope stability #092-1 (circular).slim"
    if not model.exists():
        pytest.skip("Slide's #092-1 model file is not available")
    sys.path.insert(0, str(ROOT / "verification"))
    from compare_slide_circles import batch_evaluator
    ev = batch_evaluator(str(model))[1]
    v = ev(Circle(-25.617778208458624, 36.81195125965039, 43.26174167802747), None)
    assert v["spencer"] == pytest.approx(1.2577, abs=1e-3)
