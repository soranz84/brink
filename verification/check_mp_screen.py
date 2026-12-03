"""Check that screening Spencer/GLE by Bishop F does not change their grid minima.

For each model given, evaluates Spencer and GLE on EVERY grid circle (no
screen) and compares their minima with the minima over the circles kept by
the screen used in run_slim_batch.py (Bishop F <= (1 + MP_SCREEN) * min).
Simple models only (no supports, loads, seismic, focus): the library's
evaluate_circle is then exactly the batch evaluation.

    python verification/check_mp_screen.py "#003" "#024" ...
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT.parent / "Slope Stability Verification"


def check(tag: str) -> dict:
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from slidevibes.gridsearch import GridSpec, grid_search
    from slidevibes.slim import read_slim
    from slidevibes.slimmodel import build_ground
    from verification.run_slim_batch import MP_SCREEN
    m = read_slim(str(MODELS / f"slope stability {tag}.slim"))
    g = build_ground(m)
    if not m.grids:
        return {"model": tag, "skipped": "no grid in the model (not a grid search)"}
    gd = m.grids[0]
    spec = GridSpec(gd["x1"], gd["x2"], gd["y1"], gd["y2"], gd["nx"], gd["ny"],
                    m.rinc + 1, max(m.slices, 25))
    res = grid_search(g, spec, methods=("bishop", "spencer", "gle"))
    recs = [r for r in res.records if np.isfinite(r.bishop) and r.bishop > 0]
    fb = min(r.bishop for r in recs)
    out = {"model": tag, "circles": len(recs), "screen": MP_SCREEN}
    for meth in ("spencer", "gle"):
        allv = [getattr(r, meth) for r in recs if np.isfinite(getattr(r, meth))
                and getattr(r, meth) > 0]
        scr = [getattr(r, meth) for r in recs if r.bishop <= fb * (1 + MP_SCREEN)
               and np.isfinite(getattr(r, meth)) and getattr(r, meth) > 0]
        out[meth] = {"all": min(allv), "screened": min(scr),
                     "kept": sum(1 for r in recs if r.bishop <= fb * (1 + MP_SCREEN))}
        # how far above the Bishop minimum (relative) was the circle of the
        # unscreened minimum?
        r_min = min((r for r in recs if np.isfinite(getattr(r, meth))
                     and getattr(r, meth) > 0), key=lambda r: getattr(r, meth))
        out[meth]["bishop_ratio_at_min"] = r_min.bishop / fb
    return out


if __name__ == "__main__":
    tags = sys.argv[1:] or ["#003", "#024", "#019", "#014-circular"]
    with ProcessPoolExecutor(min(8, len(tags))) as ex:
        for fut in as_completed([ex.submit(check, t) for t in tags]):
            print(json.dumps(fut.result()), flush=True)
