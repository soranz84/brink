"""Grid-search radii from the slope surface (Slide2 help, Grid Search; 5 %
trim from Slide's output, adopted 30 Nov 2026)."""
import zipfile
from pathlib import Path

import numpy as np
import pytest

from slidevibes.gridsearch import slope_surface, slope_surface_radii
from slidevibes.geometry import Ground, Material, Region

RUNS = Path(__file__).resolve().parents[2] / "slide_runs"


def test_radii_rule_on_a_simple_slope():
    S = np.array([[0.0, 0.0], [30.0, 10.0], [50.0, 10.0]])
    g = Ground(surface=S, regions=[Region(Material("s", 18, 5, 30),
               np.array([[0, -10], [50, -10], [50, 10], [30, 10], [0, 0]], float))], base_y=-10)
    surf = slope_surface(g)
    r = slope_surface_radii(np.array([20.0, 40.0]), surf, 11)
    d_min = abs((10 / 30) * 20.0 - 40.0) / np.hypot(1, 10 / 30)    # to the face
    d_max = min(np.hypot(20, 40), np.hypot(30, 30))
    np.testing.assert_allclose(r, d_min + (0.05 + 0.09 * np.arange(11)) * (d_max - d_min))


@pytest.mark.parametrize("stem,folder", [("099_1", "2026-11-30"), ("100", "2026-11-30b")])
def test_radii_equal_slides_on_every_centre(stem, folder):
    """Slide's solved files list the radii tried at every centre."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
    from run_slim_batch import limit_ranges
    from slidevibes.slim import read_slim
    from slidevibes import slimmodel
    solved = RUNS / folder / f"slope stability #{stem}.slim"
    model = Path(__file__).resolve().parents[2] / "Slope Stability Verification" / f"slope stability #{stem}.slim"
    if not solved.exists() or not model.exists():
        pytest.skip("solved model not available")
    m = read_slim(str(model))
    g = slimmodel.build_ground(m, allow_drawdown=True)
    surf = slope_surface(g, limit_ranges(m))
    L = zipfile.ZipFile(solved).read(next(n for n in zipfile.ZipFile(solved).namelist()
                                          if n.endswith(".s01"))).decode("latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("* surface center xc,yc")) + 2
    n_checked = 0
    while i < len(L) and not L[i].startswith("*"):
        v = L[i].split()
        if len(v) == 3:
            n = int(v[2])
            rs = np.array([float(L[i + 1 + k].split()[0]) for k in range(n)])
            ours = slope_surface_radii(np.array([float(v[0]), float(v[1])]), surf, n)
            np.testing.assert_allclose(ours, rs, rtol=1e-6)
            n_checked += 1
            i += n + 1
        else:
            i += 1
    assert n_checked == 441


def test_two_set_radii_equal_slides_on_every_centre():
    """#013 (two sets of slope limits), solved by Slide with a circular grid
    search (supplied 30 Nov 2026): radii at all 441 centres."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verification"))
    from run_slim_batch import limit_ranges
    from slidevibes.gridsearch import two_set_radii
    from slidevibes.slim import read_slim
    from slidevibes import slimmodel
    solved = RUNS / "2026-11-30c" / "slope stability #013.slim"
    if not solved.exists():
        pytest.skip("solved model not available")
    m = read_slim(str(solved))
    g = slimmodel.build_ground(m)
    lims = limit_ranges(m)
    sets = [slope_surface(g, (lim,)) for lim in lims]
    L = zipfile.ZipFile(solved).read(next(n for n in zipfile.ZipFile(solved).namelist()
                                          if n.endswith(".s01"))).decode("latin-1").splitlines()
    i = next(k for k, l in enumerate(L) if l.startswith("* surface center xc,yc")) + 2
    n_checked = 0
    while i < len(L) and not L[i].startswith("*"):
        v = L[i].split()
        if len(v) == 3:
            n = int(v[2])
            rs = np.array([float(L[i + 1 + k].split()[0]) for k in range(n)])
            ours = two_set_radii(np.array([float(v[0]), float(v[1])]), sets[0], sets[1], n)
            if ours.size == 1:          # one circle; Slide lists it n times
                ours = np.full(n, ours[0])
            np.testing.assert_allclose(ours, rs, rtol=1e-6)
            n_checked += 1
            i += n + 1
        else:
            i += 1
    assert n_checked == 441
