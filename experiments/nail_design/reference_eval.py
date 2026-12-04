"""Reference ("cold") evaluation of nail designs for the paper: every final
design, whoever produced it (COBYLA or an agent session), is analysed again
with one common, finer search, so that the reported numbers are comparable.

    python experiments/nail_design/reference_eval.py designs.json out.json

designs.json: [{"label": ..., "mode": "fs"|"beta", "lengths": [L1, L2, L3, L4]}, ...]

Reference settings (stated in the paper): grid 24 x 24 centres x 21 radii over
the model's grid ranges, multi-start refinement with up to 400 evaluations per
start, 40 slices; for "beta" designs FORM with surface updates and importance
sampling (1000 samples) at the design point of the governing surface.
"""
from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import yaml

import brink.api as b

CASE = Path(__file__).resolve().parents[2] / "brink" / "examples" / "nail_design_case.yaml"
SPACING = 1.5


def reference_model(lengths, mode):
    d = yaml.safe_load(CASE.read_text(encoding="utf-8"))
    for n, L in zip(d["supports"], lengths):
        n["length"] = float(L)
    d["analysis"]["surface"].update(intervals=[24, 24], radii=21, refine=True, refine_evaluations=400)
    if mode == "fs":
        d.pop("reliability", None)
    else:
        d["reliability"]["importance_samples"] = 1000
    return d


def main() -> None:
    designs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = []
    for dsg in designs:
        t = time.time()
        r = b.run(reference_model(dsg["lengths"], dsg["mode"]))
        rec = {**dsg, "nail_m_per_m": sum(dsg["lengths"]) / SPACING, "status": r["status"],
               "spencer": r["results"]["spencer"]["factor_of_safety"],
               "bishop": r["results"]["bishop"]["factor_of_safety"],
               "spencer_surface": r["results"]["spencer"]["critical_surface"],
               "warnings": r["warnings"], "brink_version": r["brink_version"],
               "input_sha256": r["input"]["sha256"]}
        if dsg["mode"] == "beta":
            rel = r["reliability"]
            rec.update(beta=rel.get("beta"), consistent=rel.get("search_check_consistent"),
                       surface_updates=rel.get("surface_updates"),
                       importance_sampling=rel.get("importance_sampling"))
        rec["seconds"] = round(time.time() - t, 1)
        out.append(rec)
        print(json.dumps({k: rec.get(k) for k in ("label", "nail_m_per_m", "spencer", "beta", "consistent")}),
              flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
