"""Slope-limit filter of the grid search (Slide User's Guide, Quick Start
Tutorial, "Slope Limits", pp. 14--16): both ends of a trial arc must lie
within the limits; with two sets, one end in each."""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from slidevibes import Circle, GridSpec, grid_search
from slidevibes.geometry import circle_ground_interval
from slidevibes.gridsearch import within_slope_limits

sys.path.insert(0, str(Path(__file__).parent))
from test_vp03 import make_ground  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from verification.run_slim_batch import limit_ranges, synth_grid  # noqa: E402


def test_one_set_both_ends_inside():
    assert within_slope_limits((2.0, 8.0), ((0.0, 10.0),))
    assert not within_slope_limits((-1.0, 8.0), ((0.0, 10.0),))
    assert not within_slope_limits((2.0, 10.5), ((0.0, 10.0),))
    assert within_slope_limits((0.0, 10.0), ((10.0, 0.0),))      # ends on the limits, unsorted


def test_two_sets_one_end_in_each():
    lims = ((0.0, 6.5), (8.4, 24.0))
    assert within_slope_limits((3.0, 12.0), lims)
    assert not within_slope_limits((7.2, 7.8), lims)       # #090's sliver: in neither set
    assert not within_slope_limits((1.0, 5.0), lims)       # both ends in the first set
    assert not within_slope_limits((9.0, 20.0), lims)      # both ends in the second set


def test_no_limits_no_filter():
    assert within_slope_limits((-1e6, 1e6), ())


def test_grid_search_discards_and_counts():
    g = make_ground()
    # the filter on a fixed set of circles: the former radius rule, whose
    # radii do not depend on the limits (with the slope-surface rule, the
    # default since 30 Nov 2026, the limits also set the radii)
    base = GridSpec(25.0, 40.0, 40.0, 55.0, 4, 4, 5, 20, radius_rule="model")
    free = grid_search(g, base, methods=("bishop",))
    assert free.n_outside_limits == 0
    xs = [circle_ground_interval(g, Circle(r.center[0], r.center[1], r.radius))
          for r in free.records]
    lo = float(np.median([x[0] for x in xs]))     # a limit that cuts the set
    lim = ((lo, 1e3),)
    cut = grid_search(g, GridSpec(25.0, 40.0, 40.0, 55.0, 4, 4, 5, 20, limits=lim,
                                       radius_rule="model"),
                      methods=("bishop",))
    assert cut.n_attempted == free.n_attempted
    assert 0 < cut.n_outside_limits
    # a circle is kept if one of its runs below the ground lies within the
    # limits (since 1 Dec 2026 not only its longest run:
    # gridsearch.run_within_limits)
    from slidevibes.geometry import circle_ground_runs

    def admissible(r):
        c = Circle(r.center[0], r.center[1], r.radius)
        return any(within_slope_limits(x, lim) for x in circle_ground_runs(g, c))
    kept = {(r.center, r.radius) for r in cut.records}
    # every kept circle has a run within the limits ...
    assert kept <= {(r.center, r.radius) for r in free.records if admissible(r)}
    # ... and every circle whose longest run is within them is kept (an
    # admissible second run may still be a sliver, removed by min_area)
    assert {(r.center, r.radius) for r, x in zip(free.records, xs)
            if within_slope_limits(x, lim)} <= kept


def _model(line):
    return SimpleNamespace(raw_sections={"slope limits": [line]})


def test_limit_ranges_one_and_two_sets():
    assert limit_ranges(_model("x1: 20 y1: 25 x2: 70 y2: 35")) == ((20.0, 70.0),)
    assert limit_ranges(_model("x1: 0 y1: 6 x2: 6.5 y2: 9 x3: 8.4 y3: 15 x4: 24 y4: 15")) == \
        ((0.0, 6.5), (8.4, 24.0))
    assert limit_ranges(SimpleNamespace(raw_sections={})) == ()


def test_synth_grid_spans_both_sets():
    ground = SimpleNamespace(surface=np.array([[0.0, 6.0], [10.0, 15.0], [24.0, 15.0]]))
    gd = synth_grid(_model("x1: 0 y1: 6 x2: 6.5 y2: 9 x3: 8.4 y3: 15 x4: 24 y4: 15"), ground)
    assert gd["x1"] == pytest.approx(0.2 * 24.0) and gd["x2"] == pytest.approx(0.8 * 24.0)
