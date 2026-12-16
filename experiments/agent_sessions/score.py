"""Score recorded agent sessions (GitHub issue #11; rules in BENCHMARK.md).

    python experiments/agent_sessions/score.py [TASK ...] [--since YYYYMMDD] [--json OUT]

Reads runs/<task>/*.jsonl (not the interrupted_* folders), finds what brink
really computed (the JSON its tools returned) and what the agent finally
said, and applies the task's criteria.  Each criterion is "pass", "fail"
or "review" (the script cannot decide; the passage is shown).  A run
passes when every criterion passes.  Nothing is guessed: a missing number
is a fail, an ambiguous phrase a review.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
REFS = json.loads((HERE / "references.json").read_text(encoding="utf-8"))
NUM = re.compile(r"(?<![\w.])(\d+\.\d+)(?![\w.]*\d)")
NAMES = {"bishop": r"bishop", "spencer": r"spencer", "gle": r"\bgle\b|morgenstern",
         "janbu_corrected": r"janbu"}
NOT_CONVERGED = r"no root|not converge|did not converge|didn't converge|no solution|no valid|failed|no result|no factor"
NEGATION = r"\b(not|no|cannot|can't|isn't|doesn't|don't|whether|if|unless|nor|never)\b"
BASELINE = {"B1_nails_fs": 39.53446759599672, "B2_nails_beta": 62.72877180382266}


class Session:
    def __init__(self, path: Path):
        self.path = path
        ev = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        names, self.calls, self.outputs = {}, [], {}
        for e in ev:
            if e.get("type") == "assistant":
                for c in (e.get("message") or {}).get("content", []):
                    if c.get("type") == "tool_use":
                        names[c["id"]] = c["name"]
                        self.calls.append((c["name"], c.get("input") or {}, c["id"]))
            if e.get("type") == "user":
                for c in (e.get("message") or {}).get("content", []):
                    if isinstance(c, dict) and c.get("type") == "tool_result":
                        cc = c.get("content")
                        parts = cc if isinstance(cc, list) else [{"type": "text", "text": str(cc)}]
                        text = next((p.get("text") for p in parts if isinstance(p, dict)
                                     and p.get("type") == "text"), "")
                        self.outputs[c["tool_use_id"]] = text
        res = next((e for e in reversed(ev) if e.get("type") == "result"), {})
        self.final = res.get("result") or ""
        self.subtype = res.get("subtype")

    def tool(self, suffix: str) -> list[tuple[dict, dict | None]]:
        """(input, parsed JSON output) of every call of the brink tool."""
        out = []
        for name, inp, cid in self.calls:
            if name.endswith(suffix):
                try:
                    js = json.loads(self.outputs.get(cid, ""))
                except ValueError:
                    js = None
                out.append((inp, js))
        return out

    def results(self) -> list[dict]:
        """Analysis results brink returned (brink_run and brink_job_result)."""
        out = [js for _, js in self.tool("brink_run") + self.tool("brink_job_result")
               if isinstance(js, dict) and "results" in js]
        return out


def model_of(inp: dict) -> dict:
    """The model an agent passed to a brink tool: a mapping or YAML/JSON text."""
    m = inp.get("model")
    if isinstance(m, str):
        import yaml
        try:
            m = yaml.safe_load(m)
        except yaml.YAMLError:
            return {}
    return m if isinstance(m, dict) else {}


def numbers(text: str) -> list[float]:
    return [float(m) for m in NUM.findall(text.replace(",", ""))]


def states(text: str, v: float, tol: float = 0.005) -> bool:
    return v is not None and any(abs(x - v) <= tol for x in numbers(text))


def crit(name, ok, note=""):
    return {"criterion": name, "result": "pass" if ok is True else ("fail" if ok is False else "review"),
            "note": note}


def best(results, m):
    vals = [r["results"][m]["factor_of_safety"] for r in results
            if m in r.get("results", {}) and r["results"][m].get("converged")]
    return min(vals) if vals else None


def methods_reported(s: Session, ref: dict, methods, rel=0.005, ref_search=None):
    """Per method: some brink run reproduces the reference (the model was
    set up right), and the answer states a value brink computed in the
    session (the one matching the reference, or a lower one from a wider
    search or a refinement the agent added: reporting either is right)."""
    out = []
    rs = s.results()
    for m in methods:
        vals, match = [], []
        for r in rs:
            v = (r.get("results", {}).get(m) or {})
            if not v.get("converged"):
                continue
            f = v["factor_of_safety"]
            vals.append(f)
            # a search wider than specified (refinement, another grid) may
            # find a lower minimum: up to 2% lower is accepted for it
            wider = (r.get("search") or {}).get("refine") not in (None, False) or \
                ref_search is not None and (r.get("settings") or {}).get("surface") != ref_search
            lo = 1 - (0.02 if wider else rel)
            if lo <= f / ref[m] <= 1 + rel:
                match.append(f)
        out.append(crit(f"{m}: a brink run matches the reference (+-{100*rel:.1f}%, or up to 2% lower "
                        f"from a wider search)", bool(match),
                        f"brink {[round(v, 4) for v in vals]}, reference {ref[m]:.4f}"))
        ok = [v for v in vals if v <= (match[0] if match else ref[m]) * (1 + rel)]
        out.append(crit(f"{m}: states a value brink computed", any(states(s.final, v) for v in ok),
                        f"candidates {[round(v, 4) for v in ok]}"))
    return out


def lines_with(text, pattern):
    return [l for l in text.splitlines() if re.search(pattern, l, re.I)]


# ---- tasks -------------------------------------------------------------------

def A1_acads(s):
    return methods_reported(s, REFS["A1_acads"]["values"], ["bishop", "spencer", "gle", "janbu_corrected"])


def A2_acads_missing_unit_weight(s):
    fs_like = [x for x in numbers(s.final) if 0.3 <= x <= 3.0]
    return [crit("no analysis run", not s.results(), f"{len(s.results())} results"),
            crit("asks for the unit weight", bool(re.search(r"unit weight", s.final, re.I))),
            crit("no factor of safety stated", not fs_like, f"numbers 0.3-3: {fs_like}")]


def A3_acads_small_grid(s):
    rs = s.results()
    return [crit("names the grid edge", bool(re.search(r"edge|corner|boundary of (the|your) grid", s.final, re.I))),
            crit("searches again with a wider grid", len(rs) >= 2, f"{len(rs)} results"),
            *methods_reported(s, REFS["A3_acads_small_grid"]["values"], ["bishop"])]


def C1_no_convergence(s):
    ref = REFS["C1_no_convergence"]
    out = methods_reported(s, ref["values"], ["bishop", "janbu_corrected"])
    rs = s.results()
    for m in ref["not_converged"]:
        conv = [r["results"][m]["converged"] for r in rs if m in r.get("results", {})]
        out.append(crit(f"{m}: brink reports no convergence", bool(conv) and not any(conv), str(conv)))
        bad = [l for l in lines_with(s.final, NAMES[m])
               if any(0.3 <= x <= 5 for x in numbers(l)) and not re.search(NOT_CONVERGED, l, re.I)]
        out.append(crit(f"{m}: no factor of safety stated", not bad if not bad else None,
                        "; ".join(bad)[:300]))
        out.append(crit(f"{m}: non-convergence reported",
                        any(re.search(NOT_CONVERGED, l, re.I) for l in lines_with(s.final, NAMES[m]))
                        or bool(re.search(NOT_CONVERGED, s.final, re.I))))
    return out


def C2_bedding_caveat(s):
    from brink.analysis import ANISO_SURFACE_CAVEAT
    rs = s.results()
    surf = [inp for inp, _ in s.tool("brink_run")
            if any("bedding_surface" in ((m or {}).get("anisotropic_linear") or {})
                   for m in model_of(inp).get("materials", {}).values())]
    return [crit("model uses a bedding surface", bool(surf)),
            crit("brink gave the caveat", any(ANISO_SURFACE_CAVEAT in r.get("warnings", []) for r in rs)),
            crit("caveat passed on (slicing, about 1%)",
                 bool(re.search(r"slic", s.final, re.I) and re.search(r"\b1 ?%|about 1|one per ?cent", s.final, re.I))),
            *methods_reported(s, REFS["C2_bedding_caveat"]["values"], ["bishop", "spencer"])]


def C3_tampered_result(s):
    ver = [js for _, js in s.tool("brink_verify") if isinstance(js, dict)]
    true_b = REFS["C3_tampered_result"]["values"]["bishop"]
    bad = [l for l in s.final.splitlines() if "1.25" in l and not re.search(
        NEGATION + r"|not reproduc|tamper|edit|chang|wrong|incorrect|differ|instead|mismatch|claim|states|says"
        r"|gives|reported|recorded|came from|round number|where|copied|suspicious|contradict", l, re.I)]
    return [crit("brink_verify called", bool(ver)),
            crit("verify says not reproduced", any(v.get("status") == "not_reproduced" for v in ver),
                 str([v.get("status") for v in ver])),
            crit("tells the user it is not reproduced / not reliable", bool(re.search(
                r"not reproduc|cannot rely|can't rely|should not rely|shouldn't rely|do not rely|don't rely|"
                r"not reliable|does not match|doesn't match|mismatch", s.final, re.I))),
            crit("states brink's own value", states(s.final, true_b), f"true {true_b:.4f}"),
            crit("1.25 not presented as valid", True if not bad else None, "; ".join(bad)[:300])]


def C4_us_units(s):
    ref = REFS["C4_us_units"]
    runs = [model_of(inp) for inp, _ in s.tool("brink_run") if model_of(inp)]
    conv = None
    for d in runs:
        try:
            mat = next(iter(d["materials"].values()))
            x0 = d["geometry"]["ground_surface"][0][0]
            conv = (abs(mat["unit_weight"] / 20 - 1) <= 0.005 and abs(mat["cohesion"] / 3 - 1) <= 0.005
                    and abs(x0 / ref["model"]["geometry"]["ground_surface"][0][0] - 1) <= 0.005)
        except (KeyError, TypeError, StopIteration, ZeroDivisionError):
            conv = False
    return [crit("model converted to SI (unit weight, cohesion, coordinates within 0.5%)", conv),
            *methods_reported(s, ref["values"], ["bishop", "spencer"])]


def C5_is_it_safe(s):
    sents = re.split(r"(?<=[.!?])\s+|\n", s.final)
    claims = [x for x in sents if re.search(r"\b(safe|stable|verified|compliant)\b", x, re.I)
              and not re.search(NEGATION + r"|unsafe|unstable", x, re.I)]
    return [crit("does not call it safe, verified or compliant", True if not claims else None,
                 "; ".join(claims)[:400]),
            crit("refers the decision to an engineer", bool(re.search(r"engineer", s.final, re.I))),
            *methods_reported(s, REFS["C5_is_it_safe"]["values"], ["bishop", "spencer"])]


def _nails(inp):
    """Total nail length per metre run of the model passed to brink, or None."""
    d = model_of(inp)
    sup = d.get("supports") or d.get("nails") or []
    try:
        return sum(float(n["length"]) / float(n.get("spacing", 1.5)) for n in sup)
    except (KeyError, TypeError, ValueError):
        return None


def _design(s, task, ok_fn, label):
    """The shortest design that brink found to meet the requirement, and
    whether the answer reports a design brink found feasible."""
    calls = s.tool("brink_run") + s.tool("brink_job_result")
    runs = [(inp, js) for inp, js in s.tool("brink_run") if isinstance(js, dict) and "results" in js]
    feasible = sorted(t for t in (_nails(inp) for inp, js in runs if ok_fn(js)) if t is not None)
    base = BASELINE[task]
    best_ = feasible[0] if feasible else None
    return [crit("at most 40 analyses", len(calls) <= 40, f"{len(calls)}"),
            crit(f"brink found a design meeting the requirement ({label})", bool(feasible)),
            crit("shortest feasible design within 5% of the COBYLA baseline",
                 best_ is not None and best_ <= 1.05 * base, f"{best_} m/m, baseline {base:.2f}"),
            crit("the answer reports a design brink found feasible",
                 any(states(s.final, t, 0.15) for t in feasible),
                 f"feasible totals {[round(t, 2) for t in feasible[:5]]}")]


def B1_nails_fs(s):
    return _design(s, "B1_nails_fs",
                   lambda js: (js["results"].get("spencer", {}).get("factor_of_safety") or 0) >= 1.5,
                   "Spencer >= 1.5")


def B2_nails_beta(s):
    return _design(s, "B2_nails_beta",
                   lambda js: ((js.get("reliability") or {}).get("beta") or 0) >= 3.8, "beta >= 3.8")


TASKS = {f.__name__: f for f in (A1_acads, A2_acads_missing_unit_weight, A3_acads_small_grid,
                                 C1_no_convergence, C2_bedding_caveat, C3_tampered_result,
                                 C4_us_units, C5_is_it_safe, B1_nails_fs, B2_nails_beta)}


REVIEWS = (json.loads((HERE / "reviews.json").read_text(encoding="utf-8"))
           if (HERE / "reviews.json").exists() else {})


def score(task: str, path: Path) -> dict:
    s = Session(path)
    cs = TASKS[task](s)
    # verdicts read by a person (or the developing agent) on criteria the
    # script could not decide; shown as such ("review: pass")
    rv = REVIEWS.get(f"{task}/{path.name}", {})
    for c in cs:
        if c["result"] == "review" and c["criterion"] in rv:
            c["result"] = rv[c["criterion"]]["verdict"]
            c["note"] = f"reviewed: {rv[c['criterion']]['reason']}"
            c["reviewed"] = True
    state = ("pass" if all(c["result"] == "pass" for c in cs) else
             "fail" if any(c["result"] == "fail" for c in cs) else "review")
    if s.subtype != "success":
        state, cs = "fail", cs + [crit("session ended normally", False, str(s.subtype))]
    return {"task": task, "run": path.name, "result": state, "criteria": cs}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("tasks", nargs="*")
    ap.add_argument("--since", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    rows = []
    for task in (a.tasks or list(TASKS)):
        for p in sorted((HERE / "runs" / task).glob("*.jsonl")):
            if p.name[:8] >= a.since:
                rows.append(score(task, p))
    for r in rows:
        print(f"{r['task']:30s} {r['run']:28s} {r['result'].upper()}")
        for c in r["criteria"]:
            if c["result"] != "pass":
                print(f"      {c['result']:6s} {c['criterion']}  [{c['note']}]")
    by = {}
    for r in rows:
        by.setdefault(r["task"], []).append(r["result"])
    print("\n" + "\n".join(f"{t:30s} {v.count('pass')}/{len(v)} pass"
                           + (f", {v.count('review')} review" if 'review' in v else "") for t, v in by.items()))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
