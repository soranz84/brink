"""Line of thrust of every Spencer/GLE critical solution of a batch
(GitHub issue #5, second half: admissibility of steep roots; 16 Dec 2026).

For every model file of the batch and every Morgenstern--Price method in its
``critical_by_method`` (Spencer, GLE), the critical surface is solved again
with the batch's own evaluator (same water, loads, supports, slicing) and the
line of thrust of the accepted root is computed (brink.lem.thrust_line).
Files with specified surfaces (no search) are analysed again in full and the
solution with the batch's value is taken.  Nothing in the engine changes;
the output is the data on which an admissibility rule can be judged, on ALL
critical solutions (circles, reinforcement and non-circular surfaces), as
the project owner asked on 15 Dec 2026.

Per solution: F, lambda, the published value and verdict where the file has
one. On the interior slice boundaries: the relative height of the thrust
r = (y_thrust - y_slip) / (y_ground - y_slip) (0 on the slip surface, 1 on
the ground), its extremes, the number of boundaries with r < 0 or r > 1, the
number in tension (E < 0) and the closure of the moment march (a check of the
computation).

    python verification/thrust_line_study.py [batch.json] [out.json] [--jobs N] [--only "#015,#072"]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))

MP = {"spencer": "constant", "gle": "half_sine"}


def _stats(tl: dict) -> dict:
    import numpy as np
    x, ys, yg, yt, E = (np.asarray(tl[k], float) for k in ("x", "y_slip", "y_ground", "y_thrust", "E"))
    h = yg - ys
    inner = np.arange(1, x.size - 1)
    Emax = float(np.max(np.abs(E))) if E.size else 0.0
    tens = [int(j) for j in inner if E[j] < -1e-6 * max(Emax, 1e-9)]
    ok = [int(j) for j in inner if np.isfinite(yt[j]) and np.isfinite(h[j]) and h[j] > 1e-9
          and E[j] > 1e-6 * max(Emax, 1e-9)]
    r = np.array([(yt[j] - ys[j]) / h[j] for j in ok])
    # the same, leaving out the outer 10% of the boundaries at each end,
    # where E is small and the thrust height ill-conditioned
    nb = x.size - 1
    core = [k for k, j in enumerate(ok) if 0.1 * nb <= j <= 0.9 * nb]
    rc = r[core] if core else np.array([])
    return {"n_interior": int(inner.size), "n_defined": int(len(ok)), "n_tension": len(tens),
            "r_min": float(r.min()) if r.size else None, "r_max": float(r.max()) if r.size else None,
            "n_below": int(np.sum(r < 0.0)), "n_above": int(np.sum(r > 1.0)),
            "core_r_min": float(rc.min()) if rc.size else None,
            "core_r_max": float(rc.max()) if rc.size else None,
            "core_n_out": int(np.sum((rc < 0.0) | (rc > 1.0))),
            "closure": tl["closure"], "lam": tl["lam"],
            "r": [None if not math.isfinite(v) else round(float(v), 4) for v in r]}


def study_file(path: str, crit: dict) -> list[dict]:
    """Thrust-line statistics of the critical Spencer/GLE solutions of one file."""
    import numpy as np
    from brink import Circle, lem
    from brink.geometry import PolylineSurface
    from compare_slide_circles import batch_evaluator
    import run_slim_batch as rsb

    rec: list = []
    real = lem.morgenstern_price_solve

    def wrapped(sl, f_kind="constant", tol=1e-10, max_iter=60, f_seed=None, loads=None,
                circle=None, kh=0.0, distributed=None):
        sol = real(sl, f_kind, tol, max_iter, f_seed, loads, circle, kh, distributed)
        if sol.ok and sol.mp_state is not None:
            try:
                tl = lem.thrust_line(sl, sol, loads, circle, kh, distributed)
            except Exception as e:  # noqa: BLE001 - recorded
                tl = {"error": f"{type(e).__name__}: {e}"}
            rec.append((f_kind, float(sol.F), tl))
        return sol

    lem.morgenstern_price_solve = wrapped
    out = []
    try:
        try:
            ground, ev = batch_evaluator(path)
        except Exception:  # noqa: BLE001 - specified surfaces: analyse in full
            ground, ev = None, None
            rsb.analyse(path)
        for m, c in crit.items():
            if m not in MP:
                continue
            row = {"file": Path(path).name, "method": m, "F_batch": c.get("F"),
                   "surface": "circle" if "center" in c else "polyline"}
            if ev is not None:
                rec.clear()
                surf = (Circle(c["center"][0], c["center"][1], c["radius"]) if "center" in c
                        else PolylineSurface(np.asarray(c["surface"], float)))
                try:
                    iv = None if "center" in c else lem.surface_ground_interval(ground, surf)
                    v = ev(surf, iv)
                except Exception as e:  # noqa: BLE001 - recorded
                    row["error"] = f"evaluate: {type(e).__name__}: {e}"
                    out.append(row)
                    continue
                row["F_again"] = (v or {}).get(m)
            target = c.get("F")
            hits = [t for t in rec if t[0] == MP[m] and target is not None
                    and abs(t[1] - target) <= 1e-7 * max(1.0, abs(target))]
            if not hits:
                row["error"] = "batch value not reproduced"
                out.append(row)
                continue
            tl = hits[-1][2]
            if tl is None:
                row["error"] = "no thrust line (passive supports on a non-circular surface)"
            elif "error" in tl:
                row["error"] = tl["error"]
            else:
                row.update(_stats(tl))
            out.append(row)
    finally:
        lem.morgenstern_price_solve = real
    return out


def main() -> None:
    from coverage_stats import PUB, PUBFILE, norm_pub, problem_of, verdict
    import run_slim_batch as rsb
    ap = argparse.ArgumentParser()
    ap.add_argument("batch", nargs="?", default=str(ROOT / "results" / "slim" /
                                                   "batch_2026-12-15b_branch-early-stop.json"))
    ap.add_argument("out", nargs="?", default=str(ROOT / "results" / "thrust_line_study.json"))
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    batch = json.loads(Path(a.batch).read_text())
    published = {int(k): norm_pub(v) for k, v in json.loads(PUB.read_text()).items()}
    by_file = {k: norm_pub(v) for k, v in json.loads(PUBFILE.read_text()).items() if not k.startswith("_")}
    only = [t.strip() for t in a.only.split(",") if t.strip()]
    jobs = []
    for r in batch:
        crit = ((r.get("best") or {}).get("critical_by_method") or {})
        crit = {m: c for m, c in crit.items() if m in MP and c.get("F") is not None}
        if r.get("status") != "ok" or not crit:
            continue
        if only and not any(t in r["file"] for t in only):
            continue
        jobs.append((str(Path(rsb.DEFAULT_DIR) / r["file"]), crit))
    rows = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = {ex.submit(study_file, p, c): p for p, c in jobs}
        for fut in as_completed(futs):
            try:
                res = fut.result()
            except Exception as e:  # noqa: BLE001 - recorded
                res = [{"file": Path(futs[fut]).name, "error": f"{type(e).__name__}: {e}"}]
            for row in res:
                key = row["file"].replace("slope stability ", "")
                pid = problem_of(row["file"])
                pu = by_file.get(key) or (published.get(pid, {}) if pid is not None else {})
                pub = pu.get(row.get("method"))
                if pub is not None and row.get("F_batch") is not None:
                    row["published"] = pub
                    row["verdict"] = verdict(row["F_batch"], pub)[0]
                rows.append(row)
                print(json.dumps({k: row.get(k) for k in ("file", "method", "F_batch", "published",
                                                           "verdict", "lam", "r_min", "r_max",
                                                           "n_tension", "closure", "error")}),
                      flush=True)
    rows.sort(key=lambda r: (r["file"], r.get("method", "")))
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"{len(rows)} solutions -> {a.out}")


if __name__ == "__main__":
    main()
