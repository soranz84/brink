"""Classical baseline for tasks B1 and B2 (experiments/agent_sessions/tasks):
COBYLA over the four nail lengths, brink as the mechanics.

    python experiments/nail_design/cobyla_baseline.py --mode fs   [--budget 40]
    python experiments/nail_design/cobyla_baseline.py --mode beta [--budget 40]

minimise   sum(L_i) / spacing                 (m of nail per m run of slope)
subject to fs:   F_Spencer(L) >= 1.5          (refined grid search)
           beta: beta(L) >= 3.8 and brink's search check at the design point
                 consistent (otherwise the constraint counts as violated)
           4 <= L_i <= L_max,i                (nails end above the firm base)

Model: brink/examples/nail_design_case.yaml.  Start: every row 8 m.  Every
analysis is appended to runs/cobyla_<mode>_<UTC>.jsonl; the best feasible
design and the number of analyses are printed.  A design is analysed once
(COBYLA's objective and constraint calls are cached).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import yaml
from scipy.optimize import minimize

import brink.api as b

HERE = Path(__file__).resolve().parent
CASE = HERE.parents[1] / "brink" / "examples" / "nail_design_case.yaml"
SPACING = 1.5
LO = np.full(4, 4.0)
HI = np.array([40.0, 40.0, 32.5, 23.0])     # the longest nails above the firm base


def model_for(lengths, base, mode):
    d = copy.deepcopy(base)
    for n, L in zip(d["supports"], lengths):
        n["length"] = float(L)
    if mode == "fs":
        d.pop("reliability", None)
    return d


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fs", "beta"], required=True)
    ap.add_argument("--budget", type=int, default=40)
    a = ap.parse_args()
    target = 1.5 if a.mode == "fs" else 3.8
    base = yaml.safe_load(CASE.read_text(encoding="utf-8"))
    out_dir = HERE / "runs"
    out_dir.mkdir(exist_ok=True)
    log = out_dir / f"cobyla_{a.mode}_{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    cache: dict = {}

    def analyse(x):
        x = np.clip(np.asarray(x, float), LO, HI)
        key = tuple(np.round(x, 6))
        if key in cache:
            return cache[key]
        if len(cache) >= a.budget:
            raise StopIteration
        t = time.time()
        r = b.run(model_for(x, base, a.mode))
        rec = {"n": len(cache) + 1, "lengths": list(map(float, x)), "status": r["status"],
               "spencer": r["results"]["spencer"]["factor_of_safety"],
               "bishop": r["results"]["bishop"]["factor_of_safety"],
               "warnings": r["warnings"], "seconds": None}
        if a.mode == "beta":
            rel = r["reliability"]
            rec.update(beta=rel.get("beta"), consistent=rel.get("search_check_consistent"),
                       reliability_status=rel.get("status"), surface_updates=rel.get("surface_updates"))
            ok = rel.get("beta") is not None and rel.get("search_check_consistent")
            rec["value"] = rel["beta"] if ok else None
        else:
            rec["value"] = rec["spencer"]
        rec["seconds"] = round(time.time() - t, 1)
        with log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        cache[key] = rec
        print(f"{rec['n']:3d} L={np.round(x, 2).tolist()} value={rec['value']} ({rec['seconds']} s)", flush=True)
        return rec

    def cost(x):
        return float(np.sum(np.clip(x, LO, HI))) / SPACING

    def margin(x):
        v = analyse(x)["value"]
        return (v if v is not None else 0.0) - target

    cons = [{"type": "ineq", "fun": margin}]
    cons += [{"type": "ineq", "fun": (lambda x, i=i: x[i] - LO[i])} for i in range(4)]
    cons += [{"type": "ineq", "fun": (lambda x, i=i: HI[i] - x[i])} for i in range(4)]
    try:
        minimize(cost, np.full(4, 8.0), method="COBYLA", constraints=cons,
                 options={"rhobeg": 4.0, "maxiter": 10 * a.budget, "tol": 1e-3})
    except StopIteration:
        pass
    feas = [r for r in cache.values() if r["value"] is not None and r["value"] >= target]
    best = min(feas, key=lambda r: sum(r["lengths"])) if feas else None
    print(json.dumps({"mode": a.mode, "analyses": len(cache), "log": log.name,
                      "best": None if best is None else {
                          "lengths": best["lengths"], "nail_m_per_m": sum(best["lengths"]) / SPACING,
                          "value": best["value"], "spencer": best["spencer"], "bishop": best["bishop"]}},
                     indent=1))


if __name__ == "__main__":
    main()
