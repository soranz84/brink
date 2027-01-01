"""Everything on the website that brink computes; run again when the numbers
could change.  Each part can run alone, the non-circular search takes about
ten minutes and the rest about one:

    python website/make_data.py [slope] [verification] [first-slope] [soil-nails] ...

* data/slope.json         Bishop's factor of safety of every trial centre of
                          examples/first-slope.yaml: the lowest over its radii,
                          as in the grid search itself, and the final result
* data/verification.json  every comparison with the Slide2 verification manual
* data/<name>.html, .png, .json  the example reports, their figures and key values
"""
from __future__ import annotations

import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "data"
sys.path[:0] = [str(ROOT), str(ROOT / "verification")]
SLOPE = HERE / "examples" / "first-slope.yaml"
EXAMPLES = {"first-slope": SLOPE,
            "soil-nails": ROOT / "brink" / "examples" / "nail_design_case.yaml",
            "non-circular": ROOT / "brink" / "examples" / "acads_1a_noncircular.yaml",
            "seepage": ROOT / "brink" / "examples" / "seepage_slope.yaml"}


def centres_at(y: float) -> list:
    """[x, y, lowest Bishop F, its radius, circles analysed] of a row of centres."""
    from brink.gridsearch import GridSpec, grid_search
    from brink.model import load
    m = load(str(SLOPE))
    a = m.data["analysis"]
    s = a["surface"]
    spec = GridSpec(x0=s["x"][0], x1=s["x"][1], y0=y, y1=y, nx=s["intervals"][0], ny=0,
                    n_radii=s["radii"], n_slices=a["slices"], min_area=s["min_area"])
    best, n = {}, {}
    for r in grid_search(m.ground, spec, methods=("bishop",)).records:
        if not r.valid or not math.isfinite(r.bishop):
            continue
        c = r.center
        n[c] = n.get(c, 0) + 1
        if c not in best or r.bishop < best[c][0]:
            best[c] = (r.bishop, r.radius)
    return [[c[0], c[1], round(f, 8), round(rad, 4), n[c]] for c, (f, rad) in sorted(best.items())]


def report(name: str) -> dict:
    import brink.api as b
    path = EXAMPLES[name]
    r = b.run(str(path))
    b.report(str(path), r, OUT / f"{name}.html")
    b.plot(str(path), r, OUT / f"{name}.png")
    (OUT / f"{name}.json").write_text(json.dumps(
        {"name": name, "status": r["status"], "version": r["brink_version"],
         "search": {k: r["search"].get(k) for k in ("centres", "surfaces_analysed")},
         "results": {m: {"F": x["factor_of_safety"] if x["converged"] else None,
                         "surface": {k: (x.get("critical_surface") or {}).get(k)
                                     for k in ("center", "radius", "x_left", "x_right")}}
                     for m, x in r["results"].items()}}, indent=1), encoding="utf-8")
    return f"{name}: {r['status']} " + str({m: x["factor_of_safety"] for m, x in r["results"].items()})


def verification() -> list:
    from compare_methods import NAMES, comparisons
    comp = comparisons(json.loads((ROOT / "results" / "slim" / "batch.json").read_text()))
    return [[pid, NAMES[m].replace("\\", ""), pub, round(ours, 4), bool(ok)]
            for (pid, m), (ours, pub, ok) in sorted(comp.items())]


def slope() -> str:
    import yaml
    d = yaml.safe_load(SLOPE.read_text(encoding="utf-8"))
    s = d["analysis"]["surface"]
    n = s["intervals"][1]
    ys = [s["y"][0] + (s["y"][1] - s["y"][0]) * i / n for i in range(n + 1)]
    with ProcessPoolExecutor(4) as ex:
        grid = [row for part in ex.map(centres_at, ys) for row in part]
    (OUT / "slope.json").write_text(json.dumps(
        {"ground": d["geometry"]["ground_surface"], "base": d["geometry"]["base_y"], "x": s["x"],
         "y": s["y"], "n": s["intervals"], "centres": grid}, separators=(",", ":")), encoding="utf-8")
    return f"{len(grid)} centres, {sum(c[4] for c in grid)} circles, lowest {min(grid, key=lambda c: c[2])}, " \
           f"highest F {max(c[2] for c in grid)}"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for part in sys.argv[1:] or ["slope", "verification", *EXAMPLES]:
        if part == "slope":
            print(slope())
        elif part == "verification":
            v = verification()
            (OUT / "verification.json").write_text(json.dumps(v, separators=(",", ":")), encoding="utf-8")
            print(sum(r[4] for r in v), "of", len(v), "published values reproduced")
        else:
            print(report(part))


if __name__ == "__main__":
    main()
