"""Bishop global minimum: Auto Refine search vs the batch's grid result vs published.

Simple models only (no supports, external loads or seismic): the library's
evaluate_circle is then the batch evaluation.  Used to judge the Auto Refine
implementation before it replaces the grid in the batch.

    python verification/check_autorefine.py
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT.parent / "Slope Stability Verification"


def run(fname: str) -> dict:
    import numpy as np
    sys.path.insert(0, str(ROOT))
    from slidevibes.autorefine import AutoRefineSpec, auto_refine
    from slidevibes.gridsearch import evaluate_circle
    from slidevibes.slim import read_slim
    from slidevibes.slimmodel import build_ground
    from verification.run_slim_batch import auto_refine_params, slope_limits
    m = read_slim(str(MODELS / fname))
    g = build_ground(m)
    lims = slope_limits(m)
    n = max(m.slices, 25)
    spec = AutoRefineSpec(lims[0][0], lims[1][0], **auto_refine_params(m))
    r = auto_refine(g, spec, "bishop",
                    lambda c: evaluate_circle(g, c, n, methods=("bishop",)))
    b = r.best()
    return {"file": fname, "auto_refine": None if b is None else b[1],
            "valid": sum(1 for x in r.records if x.values), "circles": len(r.records)}


def main() -> None:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "verification"))
    from coverage_stats import PUB, PUBFILE, problem_of
    from slidevibes.slim import read_slim
    from verification.run_slim_batch import slope_limits
    batch = {r["file"]: r for r in json.loads((ROOT / "results/slim/batch.json").read_text())}
    pub = {int(k): v for k, v in json.loads(PUB.read_text()).items()}
    bf = {k: v for k, v in json.loads(PUBFILE.read_text()).items() if not k.startswith("_")}
    todo = []
    for f, r in batch.items():
        if r["status"] != "ok" or r.get("mechanism"):
            continue
        m = read_slim(str(MODELS / f))
        if m.circular_search() != 2 or m.supports() or m.seismic or m.specified_circles:
            continue
        lims = slope_limits(m)
        if lims is None or len(lims) != 2:
            continue
        p = (bf.get(f.replace("slope stability ", "")) or pub.get(problem_of(f), {})).get("bishop")
        if p is None:
            continue
        todo.append((f, p, ((r.get("best") or {}).get("values") or {}).get("bishop")))
    with ProcessPoolExecutor(8) as ex:
        futs = {ex.submit(run, f): (f, p, gb) for f, p, gb in todo}
        for fu in as_completed(futs):
            f, p, gb = futs[fu]
            try:
                o = fu.result()
            except Exception as e:  # noqa: BLE001
                print(json.dumps({"file": f, "error": repr(e)}), flush=True)
                continue
            o.update(published=p, grid=gb)
            print(json.dumps(o), flush=True)


if __name__ == "__main__":
    main()
