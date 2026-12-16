"""What does Slide's "Total Concave Angle" limit? (GitHub issue #6, 16 Dec 2026)

Slide's Optimize Surfaces sets ``total_concave_angle: 2`` with
``use_total_concave_angle: 1`` (next to ``max_concave_angle: 2``) in
#087-2 to #094-2, #104 and #105; the help does not define it.  brink read
it as the sum of the concave angles and applied it from 10 to 11 Dec 2026;
since 12 Dec it is read and recorded but not applied.

Here the surfaces of Slide's own solved files (project owner's solves,
``slide_runs/``; read at run time, never redistributed) are measured: every
surface of the results file (.s01), the optimised ones (numbered after the
search's surfaces) and each method's minimum.  Candidate readings of the
limit, in degrees, per surface (inclination falling from left to right is
concave):

* ``max``: the largest concave angle between adjacent segments (the
  documented Maximum Concave Angle);
* ``sum``: the sum of the concave angles (brink's former reading);
* ``run``: the largest sum over consecutive concave vertices;
* ``any_pair``: the largest fall of the inclination between any two segments;
* ``net``: the fall from the first to the last segment.

    python verification/total_concave_check.py [out.json]
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
RUNS = ROOT.parent / "slide_runs"
FILES = ["2026-12-03/slope stability #087-2 (non-circular).slim",
         "2026-12-03/slope stability #090-2 (non-circular) solved.slim",
         "2026-12-02/slope stability #091-2 (non-circular).slim",
         "2026-12-01d/slope stability #094-2 (non-circular).slim"]
READINGS = ("max", "sum", "run", "any_pair", "net")


def surfaces(path) -> tuple[list[str], list[tuple[int, dict, np.ndarray]]]:
    """(method names, [(surface number, {method: F}, vertices)]) of a solved
    .slim's results file: blocks '* surface#', '* data (xc,yc,r,#vertices,
    fs all methods,b1)', '* surface coordinates (x1,y1,x2,y2...)'."""
    z = zipfile.ZipFile(path)
    name = next(x for x in z.namelist() if x.endswith(".s01"))
    L = z.read(name).decode("latin-1").splitlines()
    meths, out, i, k = [], [], 0, 0
    while i < len(L):
        s = L[i].strip()
        if s == "* Number of analysis types":
            k = int(L[i + 1]); i += 2; continue
        if s == "* Analysis names":
            meths = [L[i + 1 + j].strip().lower() for j in range(k)]; i += 1 + k; continue
        if s.startswith("* surface#"):
            num = int(L[i + 1].split()[0])
            d = [float(t) for t in L[i + 3].split()]
            nv = int(d[3])
            fs = dict(zip(meths, d[4:4 + len(meths)]))
            c = [float(t) for t in L[i + 5].split()]
            j = i + 6
            while len(c) < 2 * nv:
                c += [float(t) for t in L[j].split()]; j += 1
            out.append((num, fs, np.array(c[:2 * nv]).reshape(-1, 2)))
            i = j; continue
        i += 1
    return meths, out


def readings(P: np.ndarray) -> dict:
    a = np.degrees(np.arctan2(np.diff(P[:, 1]), np.diff(P[:, 0])))
    d = np.diff(a)
    conc = np.maximum(0.0, -d)
    run = best = 0.0
    for c in conc:
        run = run + c if c > 0 else 0.0
        best = max(best, run)
    drop = max((a[i] - a[j] for i in range(a.size) for j in range(i + 1, a.size)), default=0.0)
    return {"max": float(conc.max(initial=0.0)), "sum": float(conc.sum()), "run": float(best),
            "any_pair": float(max(0.0, drop)), "net": float(max(0.0, -d.sum()))}


def check(path: Path) -> dict:
    from brink.slim import read_slim
    kv = {}
    for l in read_slim(str(path)).raw_sections.get("optimize surfaces", []):
        if ":" in l:
            a, b = l.split(":", 1)
            kv[a.strip()] = b.strip()
    meths, S = surfaces(path)
    n_search = max(n for n, _, _ in S if n <= 5000)
    opt = [(n, fs, P) for n, fs, P in S if n > n_search]
    R = [readings(P) for _, _, P in opt]
    out = {"file": path.name,
           "settings": {k: kv.get(k) for k in ("use_checks", "max_concave_angle", "use_max_concave_angle",
                                               "total_concave_angle", "use_total_concave_angle")},
           "surfaces": len(S), "optimised": len(opt),
           "optimised_readings": {k: {"max": max(r[k] for r in R),
                                      "share_above_2": float(np.mean([r[k] > 2.001 for r in R]))}
                                  for k in READINGS},
           "minima": {}}
    for m in meths:
        ok = [(fs[m], n, P) for n, fs, P in S if 0 < fs.get(m, -1) < 1e3]
        if ok:
            f, n, P = min(ok, key=lambda t: t[0])
            out["minima"][m] = {"surface": n, "F": f, "vertices": len(P), **readings(P)}
    return out


def main() -> None:
    dest = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "total_concave_check.json"
    rows = [check(RUNS / f) for f in FILES if (RUNS / f).exists()]
    for r in rows:
        print(f"\n{r['file']}: {r['surfaces']} surfaces, {r['optimised']} optimised; {r['settings']}")
        for k, v in r["optimised_readings"].items():
            print(f"  {k:9s} largest {v['max']:7.3f}  share above 2 deg {v['share_above_2']:.2f}")
        for m, v in r["minima"].items():
            print(f"  minimum {m:22s} #{v['surface']} F {v['F']:.5f}  max {v['max']:.3f}  "
                  f"sum {v['sum']:.3f}")
    dest.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"\n{len(rows)} files -> {dest}")


if __name__ == "__main__":
    main()
