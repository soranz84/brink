"""Slices per segment on non-circular surfaces (lem.NONCIRC_SLICE_ALLOCATION,
23 Dec 2026): the Webster divisor method reproduces Slide's slice counts on
the specified surfaces #091-2 #2346 and #093-2 #2140 (Slide's slice queries;
segment ends at the surface vertices and the material crossing, x in m, read
from the queries), where the rounding rule used before did not."""
import numpy as np
import pytest

from brink import lem

CASES = {
    # surface: (segment ends, Slide's slices per segment), 25 slices
    "#091-2 #2346": ([2.5395, 4.3611, 6.8964, 9.1171, 10.0151, 10.8849, 12.2601, 13.5864,
                      14.6266, 15.0273], [3, 5, 4, 2, 2, 3, 3, 2, 1]),
    "#093-2 #2140": ([1.1495, 3.6442, 6.2146, 7.0356, 8.1789, 9.6788, 11.0910, 12.3495,
                      12.9460], [5, 6, 2, 2, 3, 3, 3, 1]),
}


def _counts(edges, ends):
    return [int(np.sum((edges[:-1] >= a - 1e-9) & (edges[:-1] < b - 1e-9)))
            for a, b in zip(ends[:-1], ends[1:])]


@pytest.mark.parametrize("name", ["#091-2 #2346", "#093-2 #2140"])
def test_webster_matches_slide(name):
    ends, slide = CASES[name]
    edges = lem._edges_with_breaks(ends[0], ends[-1], 25, ends[1:-1], "webster")
    assert len(edges) == 26
    assert _counts(edges, ends) == slide
    old = lem._edges_with_breaks(ends[0], ends[-1], 25, ends[1:-1], "round")
    assert _counts(old, ends) != slide


def test_webster_gives_every_segment_a_slice_and_keeps_the_count():
    w = np.array([0.01, 5.0, 0.02, 3.0])
    a = lem._webster_alloc(w, 10)
    assert a.sum() == 10 and a.min() >= 1


def test_allocation_switch():
    assert lem.NONCIRC_SLICE_ALLOCATION == "webster"
    with pytest.raises(ValueError):
        lem._edges_with_breaks(0.0, 1.0, 5, [0.5], "other")
