"""Candidate admissibility rules judged on the thrust-line study (issue #5).

Reads results/thrust_line_study.json (verification/thrust_line_study.py) and
counts, for each candidate rule, how many critical Spencer/GLE solutions it
would reject among:

* "match": solutions with a published value whose verdict is pass;
* "low": solutions more than 5% BELOW their published value (the spurious
  minima of issue #5 are of this kind);
* "other": solutions flagged within 5% or above it; solutions without a
  published value.

A rule is acceptable only if it rejects no "match" solution.  Nothing is
changed in the engine.

    python verification/thrust_line_rules.py [study.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def group(r: dict) -> str:
    pub, f = r.get("published"), r.get("F_batch")
    if pub is None or f is None:
        return "other"
    if r.get("verdict") == "pass":
        return "match"
    return "low" if f < 0.95 * pub else "other"


def frac_inside(r: dict, lo=0.0, hi=1.0) -> float | None:
    v = [x for x in (r.get("r") or []) if x is not None]
    return None if not v else sum(lo <= x <= hi for x in v) / len(v)


RULES = {
    "core thrust inside (outer 10% excluded)":
        lambda r: r.get("core_n_out", 0) > 0,
    "fewer than half of the boundaries inside":
        lambda r: (frac_inside(r) is not None and frac_inside(r) < 0.5),
    "no boundary inside":
        lambda r: (frac_inside(r) is not None and frac_inside(r) == 0.0),
    "median thrust below the slip surface":
        lambda r: (bool(r.get("r")) and sorted(x for x in r["r"] if x is not None)[
            len([x for x in r["r"] if x is not None]) // 2] < 0.0),
    "|lambda| > 1":
        lambda r: r.get("lam") is not None and abs(r["lam"]) > 1.0,
}


def main() -> None:
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "thrust_line_study.json"
    rows = [r for r in json.loads(path.read_text()) if "error" not in r]
    errs = [r for r in json.loads(path.read_text()) if "error" in r]
    n = {g: sum(group(r) == g for r in rows) for g in ("match", "low", "other")}
    print(f"{len(rows)} solutions with a thrust line ({n}); {len(errs)} without:")
    for e in errs:
        print("   ", e["file"], e.get("method"), e["error"])
    for name, rule in RULES.items():
        hit = [r for r in rows if rule(r)]
        print(f"\n{name}: rejects " + ", ".join(
            f"{g} {sum(group(r) == g for r in hit)}/{n[g]}" for g in n))
        for r in hit:
            if group(r) in ("match", "low"):
                print(f"    {group(r):5s} {r['file'][16:70]:55s} {r['method']:7s} F {r['F_batch']:.4f} "
                      f"pub {r.get('published')} lam {r['lam']:.2f} inside {frac_inside(r):.2f} "
                      f"core [{r.get('core_r_min')}, {r.get('core_r_max')}]")


if __name__ == "__main__":
    main()
