"""Our factors of safety on the circles of a solved Slide model (.s01).

Engine check independent of any search: every circle Slide analysed is
evaluated with the batch's own evaluator (same crack, loads, water, slicing)
and compared method by method with Slide's value for that circle.

    python verification/compare_slide_circles.py <solved.slim> [out.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))


def batch_evaluator(slim_path: str):
    """The evaluator that run_slim_batch.analyse builds for this model,
    captured by intercepting its grid search."""
    import brink
    from verification import run_slim_batch as rsb
    captured = {}

    class _Stop(Exception):
        pass

    def fake_grid_search(ground, spec, methods=(), evaluator=None, **kw):
        captured["ground"], captured["evaluator"] = ground, evaluator
        raise _Stop

    def fake_auto_refine(ground, spec, method, evaluator, **kw):
        # Auto Refine models (1 Dec 2026, #085): evaluator(c) wraps evaluate
        captured["ground"], captured["evaluator"] = ground, evaluator
        raise _Stop

    def fake_slope_search(ground, spec, methods=(), evaluator=None, **kw):
        # Slope Search models (3 Dec 2026, #072)
        captured["ground"], captured["evaluator"] = ground, evaluator
        raise _Stop

    def fake_noncircular(out, model, ground, evaluate, *a, **kw):
        # non-circular searches (10 Dec 2026, particle swarm #104/#105): the
        # full evaluate is passed directly
        captured["ground"], captured["full"] = ground, evaluate
        raise _Stop

    import brink.autorefine as ar
    import brink.slopesearch as ss
    real, real_ar, real_ss = brink.grid_search, ar.auto_refine, ss.slope_search
    real_nc = rsb._noncircular_search
    brink.grid_search = fake_grid_search
    ar.auto_refine = fake_auto_refine
    ss.slope_search = fake_slope_search
    rsb._noncircular_search = fake_noncircular
    try:
        rsb.analyse(slim_path)
    except _Stop:
        pass
    finally:
        brink.grid_search, ar.auto_refine, ss.slope_search = real, real_ar, real_ss
        rsb._noncircular_search = real_nc
    if "full" in captured:
        fn = captured["full"]
        return captured["ground"], (lambda c, iv=None: fn(c, iv))
    if "evaluator" not in captured:
        raise RuntimeError("the model does not reach a search; cannot capture its evaluator")
    # the grid search gets `lambda c, iv: evaluate(c, iv, methods=cheap)`; the
    # full evaluate (all methods) is the function in that lambda's closure
    for cell in captured["evaluator"].__closure__ or ():
        fn = cell.cell_contents
        if callable(fn) and getattr(fn, "__name__", "") == "evaluate":
            return captured["ground"], (lambda c, iv=None: fn(c, iv))
    raise RuntimeError("full evaluator not found")


def main() -> None:
    import numpy as np
    from slide_s01 import read_s01
    from brink import Circle
    path = sys.argv[1]
    d = read_s01(path)
    ground, ev = batch_evaluator(path)
    rows = []
    methods = [m for m in ("fellenius", "bishop", "janbu", "janbu_simpl", "spencer", "gle") if m in d["methods"]]
    for c in d["circles"]:
        v = ev(Circle(c["xc"], c["yc"], c["r"]), None) or {}
        rows.append({"xc": c["xc"], "yc": c["yc"], "r": c["r"],
                     "slide": {m: c["fs"][m] for m in methods},
                     "ours": {m: v.get(m) for m in methods}})
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if out:
        out.write_text(json.dumps(rows))
    for m in methods:
        rel = [r["ours"][m] / r["slide"][m] - 1 for r in rows
               if r["ours"][m] is not None and np.isfinite(r["ours"][m]) and 0 < r["slide"][m] < 50]
        rel = np.array(rel)
        lo = [r for r in rows if 0 < r["slide"][m] < 2.5 and r["ours"][m] is not None
              and np.isfinite(r["ours"][m])]
        rl = np.array([r["ours"][m] / r["slide"][m] - 1 for r in lo])
        if rel.size == 0 or rl.size == 0:
            print(f"{m:8s} no comparable circles")
            continue
        print(f"{m:8s} n={rel.size:5d}  median {np.median(rel)*100:+.2f} %  "
              f"|d|<0.5 %: {np.mean(np.abs(rel) < 0.005)*100:.0f} %   "
              f"F_slide<2.5: n={rl.size} median {np.median(rl)*100:+.2f} % "
              f"p95 |d| {np.percentile(np.abs(rl), 95)*100:.2f} %")


if __name__ == "__main__":
    main()
