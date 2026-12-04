"""Diagnostic of the flagged comparisons: is the difference the search?

For every flagged method-level comparison of the ledger (primary model file
per problem) on a circular file, brink's critical circle of that method is
taken from the batch and the method's factor of safety is minimised locally
around it (Nelder-Mead over centre and radius) with the batch's own evaluator
(same water, loads, supports, slicing).  Classification:

* "search (resolved)": the refined minimum meets the published value within
  the acceptance rule -> the difference is search resolution;
* "search (overshoot)": the refined minimum is below the published value by
  more than the rule -> brink's evaluator finds lower circles near its own
  critical one than the reference search reported;
* "not search": the refined minimum stays above the published value beyond
  the rule -> engine or convention (needs a solved reference file).

The evaluator does not apply the model's slope limits or search filters to
the refined circles; a refined value is therefore a lower bound of what the
model's search could return.  Nothing here changes the engine or the ledger.

    python verification/refine_diagnostic.py [batch.json] [out.json]
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

from compare_methods import comparisons  # noqa: E402
from coverage_stats import pick_primary, problem_of  # noqa: E402


def rule(pub: float) -> float:
    return max(0.005, 0.005 * abs(pub))


def main() -> None:
    from brink import Circle
    from compare_slide_circles import batch_evaluator
    import run_slim_batch as rsb
    bpath = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "slim" / "batch.json"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "results" / "refine_diagnostic.json"
    batch = json.loads(bpath.read_text())
    comp = comparisons(batch)
    by_problem = defaultdict(list)
    for r in batch:
        p = problem_of(r["file"])
        if p is not None:
            by_problem[p].append(r)
    rows = []
    cache = {}
    for (p, m), (f, pub, ok) in sorted(comp.items()):
        if ok or f is None:
            continue
        rec = pick_primary(by_problem[p])
        crit = (rec.get("best") or {}).get("critical_by_method", {}).get(m) or {}
        row = {"problem": p, "method": m, "file": rec["file"], "brink": f, "published": pub}
        if "center" not in crit:
            row["class"] = "non-circular (not diagnosed here)"
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        path = str(Path(rsb.DEFAULT_DIR) / rec["file"])
        try:
            if path not in cache:
                cache[path] = batch_evaluator(path)
            ground, ev = cache[path]
        except Exception as e:  # noqa: BLE001 - reported
            row.update({"class": "evaluator not captured", "error": f"{type(e).__name__}: {e}"})
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue
        c0 = np.array([crit["center"][0], crit["center"][1], crit["radius"]], float)
        seen = {}

        def fs(x):
            key = tuple(np.round(x, 9))
            if key not in seen:
                v = (ev(Circle(*map(float, x)), None) or {}).get(m)
                seen[key] = v if (v is not None and math.isfinite(v) and v > 0) else 1e6
            return seen[key]
        f0 = fs(c0)
        step = 0.05 * c0[2]
        simplex = np.array([c0, c0 + [step, 0, 0], c0 + [0, step, 0], c0 + [0, 0, step]])
        res = minimize(fs, c0, method="Nelder-Mead",
                       options={"initial_simplex": simplex, "maxfev": 300, "xatol": 1e-4, "fatol": 1e-7})
        fr = float(min(seen.values()))
        d = fr - pub
        cls = ("search (resolved)" if abs(d) <= rule(pub) else
               "search (overshoot)" if d < -rule(pub) else "not search")
        row.update({"brink_on_its_circle": None if f0 >= 1e6 else f0, "refined": fr,
                    "refined_d_percent": 100 * d / pub, "evaluations": len(seen),
                    "refined_circle": [float(v) for v in res.x], "class": cls})
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("problem", "method", "brink", "refined", "published", "class")}),
              flush=True)
    out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    counts = defaultdict(int)
    for r in rows:
        counts[r["class"]] += 1
    print(dict(counts))


if __name__ == "__main__":
    main()
