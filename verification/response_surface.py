"""Probabilistic verification: Rocscience "Stochastic Response Surface
Verification Examples" (Slide2), against brink's sampling with a search of
the critical surface for each sample (format 0.6, reliability.sampling).

The document publishes, for six examples, Slide2's "Overall Slope"
probabilistic results (the critical surface searched again for every
sample) with Latin hypercube sampling and with its response surface:
probability of failure P_f and mean factor of safety.  It gives no
coordinates.  Examples 1 and 5 use the slope of Slide's Quick Start
tutorial (Slide User's Guide 2002, pp. 10 and 18: external boundary
(0,0) (130,0) (130,50) (80,50) (50,30) (0,30), unit weight 19 kN/m3,
Mohr-Coulomb); the published deterministic Bishop factors (1.144 with
c = 5 kPa, 1.294 with c = 10 kPa, phi = 30 deg) confirm the geometry within
0.4% and 0.8% (brink's circles against Slide's non-circular surfaces).
Examples 2, 3, 4 and 6 need their model files, which Rocscience does not
distribute: they are listed as not comparable.

Settings of brink (assumptions, recorded in the table):
* circular surfaces: a 10 x 10 grid of centres (x 0-110 m, y 50-150 m),
  6 radii, local refinement of the best circle (checked against a 20 x 20
  grid with 11 radii within 0.015% on seven strength pairs); Slide searched
  non-circular surfaces (cuckoo search / particle swarm, surface altering);
* Bishop simplified, 25 slices (Slide's second method in Example 5 is Janbu
  simplified without correction, which brink does not have);
* Slide's "relative minimum/maximum" r_lo, r_hi become minimum = mean - r_lo,
  maximum = mean + r_hi; truncated distributions are the parent distribution
  conditioned on [minimum, maximum] (Slide's definition is not documented);
* correlation (Example 5): -0.5 between c and phi applied to the underlying
  standard normals (Nataf without adjustment; Slide's method is not
  documented);
* Latin hypercube, 1000 samples (Slide: 100), fixed seed.

Acceptance (agreed 25 Dec 2026): brink's P_f inside the 95% (Wilson)
interval of Slide's Latin hypercube estimate from its 100 samples;
brink's mean F, scaled by the ratio of the deterministic factors
(Slide/brink: removes the offset of circles against non-circular surfaces),
within two standard errors of Slide's mean (standard error of both means
from brink's standard deviation of F).

    python verification/response_surface.py [--samples 1000] [--only ex1,ex5u,ex5c]
    python verification/response_surface.py --table-only
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import brink.api as api                                             # noqa: E402
from brink.reliability import wilson                                # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "response_surface.json"
TEX = ROOT / "report" / "tables" / "response_surface.tex"
SEED = 20261225

TUTORIAL1 = {
    "brink": "0.6", "units": "SI",
    "geometry": {"ground_surface": [[0, 30], [50, 30], [80, 50], [130, 50]], "base_y": 0},
    "materials": {"soil": {"unit_weight": 19, "cohesion": 5, "friction_angle": 30}},
    "regions": [{"material": "soil",
                 "polygon": [[0, 30], [50, 30], [80, 50], [130, 50], [130, 0], [0, 0]]}],
    "analysis": {"methods": ["bishop"], "slices": 25,
                 "surface": {"type": "grid_search", "x": [0, 110], "y": [50, 150],
                             "intervals": [10, 10], "radii": 6, "refine": True,
                             "refine_evaluations": 150}},
}

#: published values (Stochastic Response Surface Verification Examples):
#: Latin hypercube (LHS) and response surface (RS) results of Slide2
CASES = {
    "ex1": {
        "title": "Example 1, worst case: uniform c and phi",
        "case": "1",
        "cohesion": 5,
        "variables": [
            {"parameter": "cohesion", "material": "soil", "distribution": "uniform",
             "minimum": 1, "maximum": 95},            # mean 5, rel. min 4, rel. max 90
            {"parameter": "friction_angle", "material": "soil", "distribution": "uniform",
             "minimum": 5, "maximum": 55}],           # mean 30, rel. min/max 25
        "correlations": [],
        "slide_det": 1.144,
        "lhs": {"samples": 100, "evaluated": 100, "pf": 0.09, "mean": 2.139},
        "rs": {"samples": 100, "evaluated": 97, "pf": 0.09278, "mean": 2.125},
    },
    "ex5u": {
        "title": "Example 5, lognormal c and phi, uncorrelated",
        "case": "5",
        "cohesion": 10,
        "variables": [
            {"parameter": "cohesion", "material": "soil", "distribution": "lognormal",
             "standard_deviation": 3, "minimum": 1, "maximum": 19},    # rel. min/max 9
            {"parameter": "friction_angle", "material": "soil", "distribution": "lognormal",
             "standard_deviation": 10, "minimum": 0, "maximum": 60}],  # rel. min/max 30
        "correlations": [],
        "slide_det": 1.294,
        "lhs": {"samples": 100, "evaluated": 100, "pf": 0.25, "mean": 1.308},
        "rs": {"samples": 100, "evaluated": 100, "pf": 0.24, "mean": 1.314},
    },
    "ex5c": {
        "title": "Example 5, lognormal c and phi, correlation -0.5",
        "case": r"5, $\rho=-0.5$",
        "cohesion": 10,
        "variables": None,                     # as ex5u
        "correlations": [{"variables": ["soil.cohesion", "soil.friction_angle"],
                          "coefficient": -0.5}],
        "slide_det": 1.294,
        "lhs": {"samples": 100, "evaluated": 100, "pf": 0.21, "mean": 1.303},
        "rs": {"samples": 100, "evaluated": 100, "pf": 0.21, "mean": 1.312},
    },
}
CASES["ex5c"]["variables"] = CASES["ex5u"]["variables"]

NOT_COMPARABLE = [
    ("Example 2", "weak layer, random distributed load (GLE)"),
    ("Example 3", "Sugar Creek, random water table (GLE)"),
    ("Example 4", "Tutorial 27, 12 correlated variables (Spencer)"),
    ("Example 6", "tiebacks with random bond strength, spacing, capacity (Bishop)"),
]


def model(cid: str, samples: int) -> dict:
    c = CASES[cid]
    d = copy.deepcopy(TUTORIAL1)
    d["title"] = f"Response Surface verification, {c['title']} (Tutorial 1 slope)"
    d["materials"]["soil"]["cohesion"] = c["cohesion"]
    rel = {"method": "bishop", "form": False, "seed": SEED,
           "variables": copy.deepcopy(c["variables"]),
           "sampling": {"samples": samples, "scheme": "latin_hypercube", "surface": "search"}}
    if c["correlations"]:
        rel["correlations"] = copy.deepcopy(c["correlations"])
    d["reliability"] = rel
    return d


def run(cid: str, samples: int) -> dict:
    t = time.time()
    r = api.run(model(cid, samples))
    if r.get("status") == "invalid_input":
        raise SystemExit(f"{cid}: {r['issues']}")
    s = r["reliability"]["sampling"]
    out = {"status": r["status"], "f_det": r["results"]["bishop"]["factor_of_safety"],
           "warnings": r["warnings"], "elapsed_s": round(time.time() - t, 1),
           "brink_version": r["brink_version"], "sha256": r["input"]["sha256"],
           "sampling": s}
    print(f"{cid}: F_det {out['f_det']:.4f}  P_f {s.get('probability_of_failure')}  "
          f"mean {s.get('mean_factor_of_safety')}  ({out['elapsed_s']} s)", flush=True)
    return out


def assess(cid: str, b: dict) -> dict:
    c = CASES[cid]
    s = b["sampling"]
    lhs = c["lhs"]
    n_s = lhs["evaluated"]
    lo, hi = wilson(round(lhs["pf"] * n_s), n_s)
    pf_b = s["probability_of_failure"]
    pf_ok = lo <= pf_b <= hi
    scale = c["slide_det"] / b["f_det"]
    mean_scaled = s["mean_factor_of_safety"] * scale
    sd = s["sd_factor_of_safety"]
    se = math.sqrt(sd ** 2 / n_s + sd ** 2 / s["evaluated"])
    mean_ok = abs(mean_scaled - lhs["mean"]) <= 2 * se
    return {"slide_pf_95": [lo, hi], "pf_ok": pf_ok, "scale": scale,
            "mean_scaled": mean_scaled, "se": se, "mean_ok": mean_ok,
            "verdict": "pass" if pf_ok and mean_ok else "FAIL"}


def table(res: dict) -> str:
    rows = []
    for cid, c in CASES.items():
        if cid not in res:
            rows.append(f"{c['case']} & \\multicolumn{{8}}{{l}}{{not run}} \\\\")
            continue
        b, a = res[cid], res[cid]["assessment"]
        s = b["sampling"]
        lo, hi = a["slide_pf_95"]
        rows.append(
            f"{c['case']} & {c['slide_det']:.3f} & {b['f_det']:.3f} & "
            f"{100 * c['lhs']['pf']:.0f}\\% ({100 * lo:.0f}--{100 * hi:.0f}\\%) & "
            f"{100 * c['rs']['pf']:.1f}\\% & {100 * s['probability_of_failure']:.1f}\\% & "
            f"{c['lhs']['mean']:.3f} & {s['mean_factor_of_safety']:.3f} ({a['mean_scaled']:.3f}) "
            f"$\\pm${2 * a['se']:.3f} & {a['verdict']} \\\\")
    nc = "; ".join(f"{e} ({w})" for e, w in NOT_COMPARABLE)
    n = next((r["sampling"]["samples"] for r in res.values()), "--")
    return (
        "% generated by verification/response_surface.py -- do not edit by hand\n"
        "\\begin{table}[ht]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
        "\\caption{Rocscience's Stochastic Response Surface Verification Examples (Slide2, "
        "``Overall Slope'': critical surface searched again for each sample) against brink's "
        f"sampling with a search for each sample (format 0.6; Latin hypercube, {n} samples; "
        "Bishop; circles, 10$\\times$10 grid with 6 radii and refinement; Slide: non-circular "
        "surfaces, 100 Latin hypercube samples).  Slope of Slide's Quick Start tutorial.  "
        "Example 1: uniform $c$ and $\\varphi$; Example 5: truncated lognormal $c$ and "
        "$\\varphi$, uncorrelated or with correlation $\\rho=-0.5$.  "
        "$P_f$ Slide with the 95\\% (Wilson) interval of its 100 samples; mean $F$ brink with, "
        "in brackets, the value scaled by the ratio of the deterministic factors and the "
        "allowance of two standard errors.  Pass: brink's $P_f$ inside Slide's interval and "
        "the scaled mean within the allowance.  Not comparable (model files not distributed): "
        f"{nc}.}}\\label{{tab:response-surface}}\n"
        "\\begin{tabular}{@{}lrrrrrrrl@{}}\\toprule\n"
        "Example & \\multicolumn{2}{c}{deterministic $F$} & \\multicolumn{3}{c}{$P_f$} & "
        "\\multicolumn{2}{c}{mean $F$} & \\\\\n"
        "& Slide & brink & Slide LHS & Slide RS & brink & Slide LHS & brink & \\\\\\midrule\n"
        + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\\end{table}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--only", default="")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if not a.table_only:
        for cid in [s for s in a.only.split(",") if s] or list(CASES):
            res[cid] = run(cid, a.samples)
            res[cid]["assessment"] = assess(cid, res[cid])
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for cid in res:
        res[cid]["assessment"] = assess(cid, res[cid])
        aa = res[cid]["assessment"]
        print(cid, aa["verdict"], f"P_f ok {aa['pf_ok']}, mean ok {aa['mean_ok']} "
              f"(scaled {aa['mean_scaled']:.4f} vs {CASES[cid]['lhs']['mean']}, 2SE {2 * aa['se']:.4f})")
    TEX.write_text(table(res), encoding="utf-8")


if __name__ == "__main__":
    main()
