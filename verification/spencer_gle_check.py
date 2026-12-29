"""Spencer against GLE on every non-circular critical surface of the batch
(brink.convergence.spencer_gle_check, 29 Dec 2026).

For each model of results/slim/batch.json with a non-circular search, all
methods are solved on the stored Spencer-critical surface (no new search) and
the check of brink's own analyses is applied.  A stored factor that is not
reproduced on its surface is reported.  Models with a given surface have both
methods on that surface in the batch already.

    python verification/spencer_gle_check.py [WORKERS]

needs the Slide model files (not published) and writes
results/spencer_gle_check.json.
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
OUT = ROOT / "results" / "spencer_gle_check.json"


def fin(v):
    return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else None


def on_stored_surface(entry: dict) -> dict:
    """Bishop, Janbu, Spencer and GLE on the stored Spencer-critical surface."""
    from brink.geometry import PolylineSurface
    from brink.lem import surface_ground_interval
    from verification import run_slim_batch as rsb
    found: dict = {}
    c = entry["best"]["critical_by_method"]["spencer"]

    def probe(out, model, ground, evaluate, t0, *a, **k):
        s = PolylineSurface(np.asarray(c["surface"], float))
        if "weak_layers_on" in c:
            s.weak_active = tuple(c["weak_layers_on"])
        v = evaluate(s, surface_ground_interval(ground, s)) or {}
        found.update({m: fin(v.get(m)) for m in ("bishop", "janbu", "spencer", "gle")})
        out.update(status="probe")
        return out

    rsb._noncircular_search = probe      # this process only
    rsb.analyse(str(MODELS / entry["file"]))
    return found


def main() -> None:
    from brink.convergence import spencer_gle_check
    batch = json.loads((ROOT / "results" / "slim" / "batch.json").read_text())
    pub = json.loads((ROOT / "results" / "published.json").read_text())
    byf = json.loads((ROOT / "results" / "published_by_file.json").read_text())
    nc = [e for e in batch if e["status"] == "ok" and (e.get("best") or {}).get("radius") is None]
    search = [e for e in nc if "spencer" in (e["best"].get("critical_by_method") or {})]
    given = [e for e in nc if e not in search and fin((e["best"].get("values") or {}).get("spencer"))]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as p:
        solved = list(p.map(on_stored_surface, search, chunksize=2))
    rows = []
    for e, r in [*zip(search, solved), *((e, e["best"]["values"]) for e in given)]:
        name = e["file"].replace("slope stability ", "")
        v = e["best"]["values"]
        q = byf.get(name) or pub.get(str(int(re.match(r"#(\d+)", name).group(1)))) or {}
        chk = spencer_gle_check(v["spencer"], fin(r.get("gle")), fin(v.get("gle")))
        rows.append({"file": name, "surface": "search" if e in search else "given",
                     "spencer": v["spencer"], "published_spencer": fin(q.get("spencer")),
                     "reproduced": fin(r.get("spencer")) is not None
                     and abs(r["spencer"] / v["spencer"] - 1) < 1e-4,
                     "gle_minimum": fin(v.get("gle")),
                     "on_surface": {m: fin(r.get(m)) for m in ("bishop", "janbu", "gle")},
                     **chk, "warns": chk["warning"] is not None})
    rows.sort(key=lambda x: (x["ratio"] is None, x["ratio"]))
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    dev = lambda x: ((x["spencer"] / x["published_spencer"] - 1) * 100  # noqa: E731
                     if x["published_spencer"] else None)
    print(len(rows), "models;", sum(not x["reproduced"] for x in rows), "not reproduced;",
          sum(x["compared_with"] == "same_surface" for x in rows), "compared on the same surface,",
          sum(x["compared_with"] == "gle_minimum" for x in rows), "with GLE's minimum,",
          sum(x["compared_with"] is None for x in rows), "not comparable")
    line = lambda x: (f"{x['file'][:56]:56s} S {x['spencer']:.4f}  GLE {x['gle_factor_of_safety'] or 0:.4f}"  # noqa: E731
                      f"  ratio {x['ratio'] or 0:.3f} ({x['compared_with']})  published "
                      f"{x['published_spencer']}  {'' if dev(x) is None else '%+.1f%%' % dev(x)}")
    print("\nwarning:")
    for x in rows:
        if x["warns"]:
            print(line(x))
    print("\nno warning, five lowest ratios:")
    for x in [x for x in rows if not x["warns"] and x["ratio"]][:5]:
        print(line(x))
    print("\nno warning, but Spencer more than 5% below its published value:")
    for x in rows:
        if not x["warns"] and dev(x) is not None and dev(x) < -5:
            print(line(x))


if __name__ == "__main__":
    main()
