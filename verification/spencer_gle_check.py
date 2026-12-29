"""Spencer against GLE and GLE against Spencer on every non-circular critical surface
of the batch (brink.convergence.spencer_gle_check and gle_spencer_check,
29 Dec 2026).

For each model of results/slim/batch.json with a non-circular search, all
methods are solved on the stored critical surface of Spencer and on that of
GLE (no new search) and the checks of brink's own analyses are applied.  A
stored factor that is not reproduced on its surface is reported.  Models with
a given surface have both methods on that surface in the batch already.

    python verification/spencer_gle_check.py [WORKERS]

needs the Slide model files (not published) and writes
results/spencer_gle_check.json and results/gle_spencer_check.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
MODELS = Path(os.environ.get("SLIDE_MODELS", ROOT.parent / "Slope Stability Verification"))
OTHER = {"spencer": "gle", "gle": "spencer"}


def fin(v):
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def on_stored_surfaces(entry: dict) -> dict:
    """Bishop, Janbu, Spencer and GLE on the stored critical surface of
    Spencer and on that of GLE: {method whose surface it is: factors}."""
    from brink.geometry import PolylineSurface
    from brink.lem import surface_ground_interval
    from verification import run_slim_batch as rsb
    found: dict = {}

    def probe(out, model, ground, evaluate, t0, *a, **k):
        for m in OTHER:
            c = entry["best"]["critical_by_method"].get(m)
            if c is None:
                continue
            s = PolylineSurface(np.asarray(c["surface"], float))
            if "weak_layers_on" in c:
                s.weak_active = tuple(c["weak_layers_on"])
            v = evaluate(s, surface_ground_interval(ground, s)) or {}
            found[m] = {q: fin(v.get(q)) for q in ("bishop", "janbu", "spencer", "gle")}
        out.update(status="probe")
        return out

    rsb._noncircular_search = probe      # this process only
    rsb.analyse(str(MODELS / entry["file"]))
    return found


def report(m: str, items: list, pub: dict, byf: dict) -> None:
    """Check method ``m`` against the other one; write and print the table."""
    from brink.convergence import gle_spencer_check, spencer_gle_check
    check, o = (spencer_gle_check if m == "spencer" else gle_spencer_check), OTHER[m]
    pk, rk = f"published_{m}", f"{o}_factor_of_safety"
    rows = []
    for e, r, kind in items:
        name = e["file"].replace("slope stability ", "")
        v = e["best"]["values"]
        if fin(v.get(m)) is None:
            continue
        q = byf.get(name) or pub.get(str(int(re.match(r"#(\d+)", name).group(1)))) or {}
        r = r.get(m, {}) if kind == "search" else r
        chk = check(v[m], fin(r.get(o)), fin(v.get(o)))
        rows.append({"file": name, "surface": kind, m: v[m], pk: fin(q.get(m)),
                     "reproduced": fin(r.get(m)) is not None and abs(r[m] / v[m] - 1) < 1e-4,
                     f"{o}_minimum": fin(v.get(o)),
                     "on_surface": {k: fin(r.get(k)) for k in ("bishop", "janbu", o)},
                     **chk, "warns": chk["warning"] is not None})
    rows.sort(key=lambda x: (x["ratio"] is None, x["ratio"] or 0.0))
    (ROOT / "results" / f"{m}_{o}_check.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")

    def dev(x):
        return (x[m] / x[pk] - 1) * 100 if x[pk] else None

    def line(x):
        return (f"{x['file'][:56]:56s} {m} {x[m]:.4f}  {o} {x[rk] or 0:.4f}  ratio {x['ratio'] or 0:.3f} "
                f"({x['compared_with']})  published {x[pk]}  "
                f"{'' if dev(x) is None else '%+.1f%%' % dev(x)}")

    print(f"\n=== {m} against {o}: {len(rows)} models; {sum(not x['reproduced'] for x in rows)} not "
          f"reproduced; {sum(x['compared_with'] == 'same_surface' for x in rows)} compared on the same "
          f"surface, {sum(x['compared_with'] == o + '_minimum' for x in rows)} with the minimum of {o}, "
          f"{sum(x['compared_with'] is None for x in rows)} not comparable")
    print("warning:")
    for x in rows:
        if x["warns"]:
            print(" ", line(x))
    print("no warning, five lowest ratios:")
    for x in [x for x in rows if not x["warns"] and x["ratio"]][:5]:
        print(" ", line(x))
    print(f"no warning, but {m} more than 5% below its published value:")
    for x in rows:
        if not x["warns"] and dev(x) is not None and dev(x) < -5:
            print(" ", line(x))


def main() -> None:
    batch = json.loads((ROOT / "results" / "slim" / "batch.json").read_text())
    pub = json.loads((ROOT / "results" / "published.json").read_text())
    byf = json.loads((ROOT / "results" / "published_by_file.json").read_text())
    nc = [e for e in batch if e["status"] == "ok" and (e.get("best") or {}).get("radius") is None]
    search = [e for e in nc if OTHER.keys() & (e["best"].get("critical_by_method") or {}).keys()]
    given = [e for e in nc if e not in search]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        solved = list(p.map(on_stored_surfaces, search, chunksize=2))
    items = [(e, r, "search") for e, r in zip(search, solved)]
    items += [(e, e["best"].get("values") or {}, "given") for e in given]
    for m in OTHER:
        report(m, items, pub, byf)


if __name__ == "__main__":
    main()
