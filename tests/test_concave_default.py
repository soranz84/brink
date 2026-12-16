"""Default concave-angle limit of optimised non-circular surfaces (format
0.6, 16 Dec 2026, issue #5): 5 degrees unless the model sets a value (null:
no limit) or convex_only; formats 0.3 to 0.5 keep no limit."""
import pytest

from brink import analysis, model
from brink.analysis import DEFAULT_MAX_CONCAVE_ANGLE


def _base(ver="0.6", **surface) -> dict:
    s = {"type": "path_search", "surfaces": 200, "optimize": False, "seed": 3,
         "slope_limits": [[11, 20], [32, 48]], **surface}
    return {"brink": ver, "units": "SI",
            "geometry": {"ground_surface": [[0, 0], [10, 0], [30, 10], [50, 10]], "base_y": -10},
            "materials": {"soil": {"unit_weight": 19.0, "cohesion": 5.0, "friction_angle": 25.0}},
            "regions": [{"material": "soil",
                         "polygon": [[0, -10], [50, -10], [50, 10], [30, 10], [10, 0], [0, 0]]}],
            "analysis": {"methods": ["janbu_corrected"], "surface": s}}


@pytest.mark.parametrize("ver, surface, want, source", [
    ("0.6", {}, DEFAULT_MAX_CONCAVE_ANGLE, "default (format 0.6)"),
    ("0.6", {"max_concave_angle": None}, None, "model"),
    ("0.6", {"max_concave_angle": 12.5}, 12.5, "model"),
    ("0.6", {"convex_only": True}, 0.0, "convex_only"),
    ("0.3", {}, None, "none (format 0.3)"),
    ("0.5", {}, None, "none (format 0.5)"),
])
def test_limit_and_its_source(ver, surface, want, source):
    out = analysis.run(model.load(_base(ver, **surface)))
    assert out["search"]["max_concave_angle"] == want
    assert out["search"]["max_concave_angle_source"] == source


def test_default_value():
    assert DEFAULT_MAX_CONCAVE_ANGLE == 5.0
