"""Probabilistic analyses against published (non-commercial) reference values.

Cases selected from cSlope's verification set (github.com/ZilanCiftci/
cslope, packages/engine/src/verification/reliability-cases.ts, MIT licence;
read 26 Dec 2026), re-encoded here in brink's input format; example 1 is
rebuilt from Ireland (1954) since 28 Dec 2026 (see CX1).  Only reference
values from the papers are used, never a commercial program's output:

* Chowdhury & Xu (1995), Geotechnical system reliability of slopes,
  Reliability Engineering and System Safety 47(3) 141-151 (P_f and F
  checked against the paper's Tables 1(b) and 6(b), 28 Dec 2026):
  example 1 (Ireland's Congress Street cut, three undrained clays with normal
  strengths; circles tangent to the base of clay 2 and of clay 3) and
  example 5 (embankment on soft clay; circles tangent to the fill-clay
  interface and to the base of the clay).  Their probabilities of failure
  assume a normal distribution of F: P_f = Phi((1 - mean F) / sd F).
  brink: Bishop on the given circle, 10000 Latin hypercube samples; the same
  normal-F P_f from brink's sample mean and standard deviation (the fraction
  of samples with F < 1 is reported as well).
* Li & Lumb (1987) slope, Hassan & Wolff (1999), J. Geotech. Geoenviron.
  Eng. 125(4), Table 7, surface A: reliability index 2.336 from the Taylor
  series (F at the mean plus and minus one standard deviation of each
  variable in turn, lognormal index of their eq. 4).  brink: the same Taylor
  series of brink's Bishop factors on the circle through cSlope's polyline
  of that surface (this checks brink's deterministic sensitivities; the
  Taylor series is computed here, it is not a brink feature).

Acceptance (stated before the runs; cSlope's tolerances): normal-F P_f
within 0.02 of the paper's; Taylor beta within 0.03.

Not included: Duncan (2000) LASH (needs a random gradient of the undrained
strength, which brink's variables do not cover); Hassan & Wolff's Cannon
Dam circles (their Taylor indices with correlated variables cannot be
reproduced unambiguously).

    python verification/probabilistic_literature.py [--samples 10000] [--only cx1a,...]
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

import numpy as np
from scipy.stats import norm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import brink.api as api                                             # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "probabilistic_literature.json"
TEX = ROOT / "report" / "tables" / "probabilistic_literature.tex"
SEED = 20261226

# --- Chowdhury & Xu example 1: Congress Street cut (undrained, phi = 0) -----
# Geometry from Ireland (1954), Geotechnique 4(4) 163-168, Fig. 1 and Fig. 4,
# converted from feet (crest at x = 0): crest +15 ft; upper slope 24 ft wide
# down to a 6 ft bench at -2.6 ft; lower slope 39.5 ft wide (63 ft to the
# centre line less 23.5 ft of cut floor) down to the floor at -31.75 ft.
# Strata: sand and fill above +4 ft, clays +4 to -10, -10 to -30 and -30 to
# -40 ft, stiff clay below.  Unit weights of Fig. 4: 110 pcf (sand), 132 pcf
# (upper clay), 128 pcf (the others).  C&X (1995) give only the layer
# thicknesses; the cSlope reconstruction used before 28 Dec 2026 (other slope
# profile, unit weights 21-22 kN/m3) gave F 1.3% above the paper's.
CX1 = {
    "brink": "0.6", "units": "SI",
    "geometry": {"ground_surface": [[-36.576, 4.572], [0.0, 4.572], [7.3152, -0.7925],
                                    [9.144, -0.7925], [21.1836, -9.6774], [48.768, -9.6774]],
                 "base_y": -18.288},
    "materials": {
        # the sand cap has no strength in the paper ("neglected", as by Ireland
        # and Oka & Wu); brink refuses a material without strength: 0.001 kPa
        "sand": {"unit_weight": 17.28, "cohesion": 0.001, "friction_angle": 0},
        "clay1": {"unit_weight": 20.735, "cohesion": 55, "friction_angle": 0},
        "clay2": {"unit_weight": 20.107, "cohesion": 43, "friction_angle": 0},
        "clay3": {"unit_weight": 20.107, "cohesion": 56, "friction_angle": 0},
        # not given; no circle of the check reaches it
        "stiff": {"unit_weight": 20.107, "cohesion": 500, "friction_angle": 0}},
    "regions": [
        {"material": "sand", "polygon": [[-36.576, 4.572], [0.0, 4.572], [4.572, 1.2192],
                                         [-36.576, 1.2192]]},
        {"material": "clay1", "polygon": [[-36.576, 1.2192], [4.572, 1.2192], [7.3152, -0.7925],
                                          [9.144, -0.7925], [12.2004, -3.048], [-36.576, -3.048]]},
        {"material": "clay2", "polygon": [[-36.576, -3.048], [12.2004, -3.048], [20.4608, -9.144],
                                          [-36.576, -9.144]]},
        {"material": "clay3", "polygon": [[-36.576, -9.144], [20.4608, -9.144], [21.1836, -9.6774],
                                          [48.768, -9.6774], [48.768, -12.192],
                                          [-36.576, -12.192]]},
        {"material": "stiff", "polygon": [[-36.576, -12.192], [48.768, -12.192],
                                          [48.768, -18.288], [-36.576, -18.288]]}],
    "analysis": {"methods": ["bishop"], "slices": 60, "failure_direction": "left_to_right"},
}
CX1_VARS = [{"parameter": "cohesion", "material": m, "distribution": "normal",
             "standard_deviation": s, "minimum": 0.0}
            for m, s in (("clay1", 20.4), ("clay2", 8.2), ("clay3", 13.2))]

# --- Chowdhury & Xu example 5: embankment on soft clay ---------------------
CX5 = {
    "brink": "0.6", "units": "SI",
    "geometry": {"ground_surface": [[0, 15], [30, 15], [55, 25], [60, 25], [80, 15], [90, 15]],
                 "base_y": 0},
    "materials": {
        "fill": {"unit_weight": 20, "cohesion": 10, "friction_angle": 12},
        "clay": {"unit_weight": 18, "cohesion": 40, "friction_angle": 0},
        "hard": {"unit_weight": 20, "cohesion": 1000, "friction_angle": 0}},
    "regions": [
        {"material": "fill", "polygon": [[30, 15], [55, 25], [60, 25], [80, 15]]},
        {"material": "clay", "polygon": [[0, 15], [90, 15], [90, 5], [0, 5]]},
        {"material": "hard", "polygon": [[0, 5], [90, 5], [90, 0], [0, 0]]}],
    # the circles cut the left face; 'auto' would take the steeper right face
    "analysis": {"methods": ["bishop"], "slices": 60, "failure_direction": "right_to_left"},
}
CX5_VARS = [
    {"parameter": "cohesion", "material": "fill", "distribution": "normal",
     "standard_deviation": 2, "minimum": 0.0},
    {"parameter": "friction_angle", "material": "fill", "distribution": "normal",
     "standard_deviation": 3},
    {"parameter": "cohesion", "material": "clay", "distribution": "normal",
     "standard_deviation": 8, "minimum": 0.0}]

#: sampling cases: model, variables, circle (centre, radius), paper P_f
#: (normal distribution of F) and paper F, both from the paper itself
#: (checked 28 Dec 2026): Table 1(b) "critical slip surface" of layer 2 and
#: layer 3 (example 1), Table 6(b) of layer 1 and layer 2 (example 5).
#: Example 1 circles: the paper does not give them.  For phi = 0 the factor
#: of safety on a fixed circle is F = sum a_j c_j; the paper's examples 1-3
#: (three strength sets on the same circles) give the coefficients a_j of its
#: circles.  On Ireland's geometry the circles below, tangent to the base of
#: clay 2 (-30 ft) and of clay 3 (-40 ft), have those coefficients: they
#: reproduce the paper's F of examples 1, 2 and 3 within 0.25% (clay 2; three
#: values, two centre coordinates) and 0.56% (clay 3).  brink's own minimum
#: among tangent circles is 3.7% lower for clay 2 (the paper took the lowest
#: of six trial circles) and 0.6% lower for clay 3.  Found with a scratch
#: search on 28 Dec 2026 (not part of this script).
CASES = {
    "cx1a": {"title": "C\\&X ex.~1, circle to the base of clay 2", "model": CX1, "vars": CX1_VARS,
             "circle": ([10.5059, 21.9769], 31.1209), "pf": 0.26592, "F": 1.1178},
    "cx1b": {"title": "C\\&X ex.~1, circle to the base of clay 3", "model": CX1, "vars": CX1_VARS,
             "circle": ([11.1866, 9.6096], 21.8016), "pf": 0.27389, "F": 1.1088},
    "cx5a": {"title": "C\\&X ex.~5, circle to the fill--clay interface", "model": CX5,
             "vars": CX5_VARS, "circle": ([37.369, 42.429], 27.429), "pf": 0.20225, "F": 1.1625},
    "cx5b": {"title": "C\\&X ex.~5, circle to the base of the clay", "model": CX5,
             "vars": CX5_VARS, "circle": ([40.256, 29.437], 24.437), "pf": 0.19733, "F": 1.1479},
}
PF_TOL = 0.02

# --- Li & Lumb (1987) slope, Hassan & Wolff (1999) surface A ---------------
LL_POINTS = np.array([[5, 5], [11.526, 7.0478], [17.8133, 15]])   # ends and middle of cSlope's polyline
LL = {
    "brink": "0.6", "units": "SI",
    "geometry": {"ground_surface": [[0, 5], [5, 5], [15, 15], [20, 15]], "base_y": 0},
    "materials": {"soil": {"unit_weight": 18, "cohesion": 18, "friction_angle": 30}},
    "regions": [{"material": "soil", "polygon": [[0, 5], [5, 5], [15, 15], [20, 15], [20, 0], [0, 0]]}],
    "water": {"ru": 0.2},
    "analysis": {"methods": ["bishop"], "slices": 40},
}
#: (parameter, sd) with phi' +- 2.481 deg: tan(phi') with a COV of 10% (cSlope's conversion)
LL_VARS = [("cohesion", 3.6), ("unit_weight", 0.9), ("friction_angle", 2.481), ("ru", 0.02)]
LL_BETA = 2.336
BETA_TOL = 0.03


def circle_through(p: np.ndarray) -> tuple[list[float], float]:
    (x1, y1), (x2, y2), (x3, y3) = p
    a = np.array([[x2 - x1, y2 - y1], [x3 - x1, y3 - y1]], float) * 2
    b = np.array([x2 ** 2 - x1 ** 2 + y2 ** 2 - y1 ** 2, x3 ** 2 - x1 ** 2 + y3 ** 2 - y1 ** 2])
    c = np.linalg.solve(a, b)
    return [float(c[0]), float(c[1])], float(math.hypot(c[0] - x1, c[1] - y1))


def bishop_of(data: dict) -> float:
    r = api.run(data)
    if r.get("status") == "invalid_input":
        raise SystemExit(f"invalid model: {r['issues']}")
    m = r["results"]["bishop"]
    if not m.get("converged"):
        raise RuntimeError(f"Bishop did not converge: {m}")
    return float(m["factor_of_safety"])


def run_sampling(cid: str, n: int) -> dict:
    c = CASES[cid]
    d = copy.deepcopy(c["model"])
    d["analysis"]["surface"] = {"type": "circle", "center": c["circle"][0], "radius": c["circle"][1]}
    d["reliability"] = {"method": "bishop", "variables": copy.deepcopy(c["vars"]), "form": False,
                        "sampling": {"samples": n, "scheme": "latin_hypercube", "surface": "fixed"},
                        "seed": SEED}
    t0 = time.time()
    r = api.run(d)
    if r.get("status") == "invalid_input":
        raise SystemExit(f"{cid}: {r['issues']}")
    rel = r["reliability"]
    s = rel["sampling"]
    mean, sd = s["mean_factor_of_safety"], s["sd_factor_of_safety"]
    pf_normal = float(norm.cdf((1.0 - mean) / sd))
    return {"status": rel.get("status"), "F_means": rel.get("factor_of_safety_at_means"),
            "mean": mean, "sd": sd, "pf_normal": pf_normal,
            "pf_fraction": s["probability_of_failure"], "evaluated": s["evaluated"],
            "samples": s["samples"], "warnings": r.get("warnings", []),
            "F_bishop": r["results"]["bishop"]["factor_of_safety"],
            "pass": abs(pf_normal - c["pf"]) <= PF_TOL,
            "brink_version": r["brink_version"], "sha256": r["input"]["sha256"],
            "elapsed_s": round(time.time() - t0, 1)}


def run_taylor() -> dict:
    centre, radius = circle_through(LL_POINTS)
    base = copy.deepcopy(LL)
    base["analysis"]["surface"] = {"type": "circle", "center": centre, "radius": radius}
    f0 = bishop_of(base)
    terms = []
    for p, sd in LL_VARS:
        fs = []
        for sgn in (1, -1):
            d = copy.deepcopy(base)
            if p == "ru":
                d["water"]["ru"] = LL["water"]["ru"] + sgn * sd
            else:
                d["materials"]["soil"][p] = LL["materials"]["soil"][p] + sgn * sd
            fs.append(bishop_of(d))
        terms.append({"parameter": p, "sd": sd, "F_plus": fs[0], "F_minus": fs[1],
                      "dF": (fs[0] - fs[1]) / 2})
    sdF = math.sqrt(sum(t["dF"] ** 2 for t in terms))
    V = sdF / f0
    beta = math.log(f0 / math.sqrt(1 + V * V)) / math.sqrt(math.log(1 + V * V))
    return {"circle": {"center": centre, "radius": radius}, "F": f0, "terms": terms, "sd_F": sdF,
            "beta": beta, "reference": LL_BETA, "pass": abs(beta - LL_BETA) <= BETA_TOL}


def table(res: dict) -> str:
    rows = []
    for cid, c in CASES.items():
        b = res.get(cid)
        if not b:
            continue
        fref = f"{c['F']:.4f}" if c["F"] else "--"
        rows.append(f"{cid[2:]} & {fref} & {b['F_means']:.3f} & {b['mean']:.3f} & {b['sd']:.3f} & "
                    f"{100 * c['pf']:.2f}\\% & {100 * b['pf_normal']:.2f}\\% & "
                    f"{100 * b['pf_fraction']:.2f}\\% & {'pass' if b['pass'] else 'FAIL'} \\\\")
    t = res.get("ll")
    n = next((res[k]["samples"] for k in CASES if k in res), "--")
    # short case key in the table (the full titles do not fit), listed here
    keys = "; ".join(f"{cid[2:]}: {c['title'].split(', ', 1)[1]}" for cid, c in CASES.items())
    out = ("% generated by verification/probabilistic_literature.py -- do not edit by hand\n"
           "\\begin{table}[ht]\\centering\\small\\setlength{\\tabcolsep}{4pt}\n"
           "\\caption{Probabilistic analyses against published values (example 1 rebuilt from "
           "Ireland 1954, example 5 and Li \\& Lumb re-encoded from cSlope's verification set). "
           "Chowdhury \\& Xu (1995), example and circle ("
           f"{keys}): Bishop on the given circle, "
           f"{n} Latin hypercube samples; $P_f$ (normal) $=\\Phi((1-\\bar F)/s_F)$ as in the paper, "
           "$P_f$ (fraction) the share of samples with $F<1$. Pass: normal $P_f$ within 0.02 of "
           "the paper's.}\\label{tab:prob-literature}\n"
           "\\begin{tabular}{@{}lrrrrrrrl@{}}\\toprule\n"
           "Case & $F$ paper & $F$ at means & $\\bar F$ & $s_F$ & $P_f$ paper & $P_f$ (normal) & "
           "$P_f$ (fraction) & \\\\\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n")
    if t:
        out += ("\n\\medskip\nLi \\& Lumb (1987) slope, Hassan \\& Wolff (1999) surface A, Taylor "
                f"series of brink's Bishop factors: $F={t['F']:.3f}$, $s_F={t['sd_F']:.3f}$, "
                f"$\\beta={t['beta']:.3f}$ against {t['reference']:.3f} "
                f"({'pass' if t['pass'] else 'FAIL'}, tolerance 0.03).\n")
    return out + "\\end{table}\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=10000)
    ap.add_argument("--only", default="")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    if not a.table_only:
        for cid in [s for s in a.only.split(",") if s] or [*CASES, "ll"]:
            res[cid] = run_taylor() if cid == "ll" else run_sampling(cid, a.samples)
            print(cid, json.dumps({k: v for k, v in res[cid].items() if k != "terms"}), flush=True)
            OUT.parent.mkdir(parents=True, exist_ok=True)
            OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    # verdicts against the current reference values (they may have been
    # corrected after the run; the sampled results do not depend on them)
    for cid, c in CASES.items():
        if cid in res:
            res[cid].update({"pf_paper": c["pf"], "F_paper": c["F"],
                             "pass": abs(res[cid]["pf_normal"] - c["pf"]) <= PF_TOL})
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    TEX.write_text(table(res), encoding="utf-8")


if __name__ == "__main__":
    main()
