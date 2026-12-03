"""Minimum Depth slip-surface filter (Slide2 help, Surface Options; key
``depth:`` of the active search section; adopted 1 Dec 2026 from #073)."""
import sys
from pathlib import Path

import numpy as np
import pytest

from slidevibes import Circle
from slidevibes.geometry import Ground, Material, Region
from slidevibes.lem import build_slices

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
MODELS = ROOT.parent / "Slope Stability Verification"


def test_max_slice_height_on_a_flat_ground():
    from run_slim_batch import max_slice_height
    S = np.array([[0.0, 10.0], [100.0, 10.0]])
    g = Ground(surface=S, regions=[Region(Material("s", 18, 5, 30),
               np.array([[0, -50], [100, -50], [100, 10], [0, 10]], float))], base_y=-50)
    c = Circle(50.0, 30.0, 26.0)                  # lowest point y = 4, depth 6
    sl = build_slices(g, c, 25)
    h = max_slice_height(g, c, sl)
    assert h <= 6.0 + 1e-9 and h > 5.9


@pytest.mark.parametrize("name,depth", [
    ("slope stability #073_-_duncan_page118_figure_7-9.slim", 20.0),
    ("slope stability #058-slope4.slim", 25.0),
    ("slope stability #037-1 (Back Analysis Reinf. Force).slim", 2.0),
    ("slope stability #001.slim", None),
])
def test_min_depth_read_from_the_active_search(name, depth):
    p = MODELS / name
    if not p.exists():
        pytest.skip("verification model not available")
    from run_slim_batch import min_surface_depth
    from slidevibes.slim import read_slim
    assert min_surface_depth(read_slim(str(p))) == depth
