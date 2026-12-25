"""Re-check a brink result from the inputs it records (GitHub issue #10).

    brink verify RESULT.json MODEL.yaml [--surfaces-only]

A result records the brink version, the SHA-256 of its input and every
search and solver setting.  Given the result and the model, this module

1. checks that the model is the one the result came from (its hash);
2. solves every method again on the critical surface the result reports,
   with the same slices, water, loads and supports (fast; independent of
   the search): the factor of safety must agree to ``SURFACE_RTOL``;
3. unless ``surfaces_only``, runs the whole analysis again (search,
   refinement, reliability) and compares the status, factor of safety and
   critical surface of every method, the reliability index and the
   settings, to ``RERUN_RTOL``.

The answer says "reproduced" only when every check passed; otherwise it
lists what differs.  It does not say whether the result is correct, only
whether this installation of brink computes the same from the same input:
a check of the result's provenance and of determinism, not a verification
of the method.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from . import __version__

#: relative tolerance of the factor of safety re-solved on the recorded
#: critical surface (same code path; the Spencer/GLE root tolerance is 1e-10)
SURFACE_RTOL = 1e-8
#: relative tolerance of the full re-run (factors of safety, reliability
#: index); critical-surface coordinates to this fraction of the model width.
#: Same version and settings give identical numbers on one computer; the
#: tolerance allows for round-off differences between platforms.
RERUN_RTOL = 1e-6


def _hashes(model) -> tuple[dict, object]:
    """(hashes of the model as given, loaded Model).  "file": the bytes of a
    file or of the text (what ``brink run FILE`` records); "content": the
    parsed mapping as sorted JSON (what the API and MCP record for a mapping
    or text).  Raises ModelError for an invalid model."""
    import yaml
    from .api import _load
    h, data = {}, None
    if isinstance(model, dict):
        data = model
    elif isinstance(model, str) and "\n" in model:
        h["file"] = hashlib.sha256(model.encode()).hexdigest()
        try:
            data = yaml.safe_load(model)
        except yaml.YAMLError:
            data = None
    elif isinstance(model, (str, Path)) and Path(model).exists():
        raw = Path(model).read_bytes()
        h["file"] = hashlib.sha256(raw).hexdigest()
        try:
            data = yaml.safe_load(raw.decode("utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError):
            data = None
    if isinstance(data, dict):
        h["content"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return h, _load(model)


def _rel(a, b) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _model_width(m) -> float:
    xs = m.ground.surface[:, 0]
    return float(xs.max() - xs.min()) or 1.0


def _surface_diff(s1, s2) -> float | None:
    """Largest coordinate difference of two surface descriptions (m), None
    when they are not comparable (different type or number of points)."""
    if s1 is None or s2 is None:
        return 0.0 if s1 is s2 else None
    if s1.get("type") != s2.get("type"):
        return None
    if s1["type"] == "circle":
        return max(abs(s1["center"][0] - s2["center"][0]), abs(s1["center"][1] - s2["center"][1]),
                   abs(s1["radius"] - s2["radius"]))
    p1, p2 = s1.get("points") or [], s2.get("points") or []
    if len(p1) != len(p2):
        return None
    return max((abs(a - b) for q1, q2 in zip(p1, p2) for a, b in zip(q1, q2)), default=0.0)


def resolve_surface(m, method: str, surf: dict) -> dict:
    """``method``'s result on a recorded critical surface, by the code path
    that :func:`brink.analysis.run` used for it."""
    import numpy as np
    from .analysis import solve_circle, solve_surface
    from .geometry import Circle, PolylineSurface
    a = m.data["analysis"]
    s = a["surface"]
    sup = list(m.supports or [])
    if surf["type"] == "circle":
        c = Circle(float(surf["center"][0]), float(surf["center"][1]), float(surf["radius"]))
        limits = ((tuple(s["slope_limits"]),) if s["type"] == "grid_search" and "slope_limits" in s
                  else ())
        r, _ = solve_circle(m.ground, c, a["slices"], [method], limits, sup)
        return r[method]
    ps = PolylineSurface(np.asarray(surf["points"], float))
    if surf.get("weak_layers_on") is not None:
        ps.weak_active = tuple(int(k) for k in surf["weak_layers_on"])
    r, _ = solve_surface(m.ground, ps, a["slices"], [method], a.get("axis"), sup,
                         sarma=a.get("sarma"))
    return r[method]


def verify(result: dict, model, surfaces_only: bool = False, processes: int | None = 1) -> dict:
    """Check ``result`` (a dict as written by ``brink run``) against
    ``model`` (path, text or mapping).  See the module docstring."""
    from .model import ModelError
    out = {"brink_version": __version__, "status": None,
           "tolerances": {"critical_surface_rel": SURFACE_RTOL, "rerun_rel": RERUN_RTOL},
           "warnings": []}
    rec_in = (result or {}).get("input") or {}
    if not isinstance(result, dict) or "results" not in result or "sha256" not in rec_in:
        out.update(status="invalid_result",
                   message="not a brink result: it needs 'results' and 'input.sha256' "
                           "(the JSON written by brink run)")
        return out
    out["recorded"] = {"brink_version": result.get("brink_version"), "status": result.get("status"),
                       "input_sha256": rec_in["sha256"], "input_file": rec_in.get("file")}
    try:
        hashes, m = _hashes(model)
    except ModelError as e:
        out.update(status="invalid_input", issues=[i.as_dict() for i in e.issues])
        return out
    matched = [k for k, v in hashes.items() if v == rec_in["sha256"]]
    out["input"] = {"file": m.source, "sha256": hashes, "matches_recorded": matched[0] if matched else None}
    if not matched:
        out.update(status="input_mismatch",
                   message="the model is not the input of this result: its SHA-256 differs from "
                           "the recorded input.sha256 (as file bytes and as content). Nothing "
                           "was compared.")
        return out
    if result.get("brink_version") != __version__:
        out["warnings"].append(
            f"the result was computed by brink {result.get('brink_version')}, this is brink "
            f"{__version__}: differences can come from changes between the versions")
    ok_all = True

    # 1. every method again on its recorded critical surface
    surf_checks = {}
    for meth, r in result["results"].items():
        surf = r.get("critical_surface")
        if not r.get("converged") or surf is None:
            surf_checks[meth] = {"checked": False, "reason": "no converged result to check"}
            continue
        try:
            r2 = resolve_surface(m, meth, surf)
        except Exception as e:  # noqa: BLE001 - reported
            surf_checks[meth] = {"checked": False, "ok": False, "reason": f"{type(e).__name__}: {e}"}
            ok_all = False
            continue
        f1, f2 = r["factor_of_safety"], r2.get("factor_of_safety")
        ok = bool(r2.get("converged")) and f2 is not None and _rel(f1, f2) <= SURFACE_RTOL
        surf_checks[meth] = {"checked": True, "ok": ok, "recorded": f1, "recomputed": f2,
                             "rel_diff": None if f2 is None else _rel(f1, f2),
                             "status": r2.get("status")}
        ok_all &= ok
    out["critical_surfaces"] = surf_checks

    # 2. the whole analysis again
    if surfaces_only:
        out["rerun"] = {"done": False, "reason": "surfaces_only"}
        out["warnings"].append("only the critical surfaces were checked; the search that found "
                               "them was not repeated")
    else:
        from .analysis import run
        new = run(m, processes=processes)
        width = _model_width(m)
        meths = {}
        for meth, r in result["results"].items():
            n = new["results"].get(meth)
            if n is None:
                meths[meth] = {"ok": False, "reason": "method not in the re-run"}
                ok_all = False
                continue
            row = {"converged": [r.get("converged"), n.get("converged")],
                   "status": [r.get("status"), n.get("status")]}
            ok = r.get("converged") == n.get("converged") and r.get("status") == n.get("status")
            f1, f2 = r.get("factor_of_safety"), n.get("factor_of_safety")
            if f1 is not None and f2 is not None:
                row.update(recorded=f1, recomputed=f2, rel_diff=_rel(f1, f2))
                ok &= _rel(f1, f2) <= RERUN_RTOL
            elif (f1 is None) != (f2 is None):
                ok = False
            d = _surface_diff(r.get("critical_surface"), n.get("critical_surface"))
            row["surface_max_diff_m"] = d
            ok &= d is not None and d <= RERUN_RTOL * width
            row["ok"] = bool(ok)
            meths[meth] = row
            ok_all &= bool(ok)
        rr = {"done": True, "status": [result.get("status"), new.get("status")], "methods": meths}
        if result.get("status") != new.get("status"):
            ok_all = False
        rel1, rel2 = result.get("reliability"), new.get("reliability")
        if rel1 is not None or rel2 is not None:
            b1 = (rel1 or {}).get("beta")
            b2 = (rel2 or {}).get("beta")
            ok = (b1 is None) == (b2 is None) and (b1 is None or _rel(b1, b2) <= RERUN_RTOL)
            rr["reliability_beta"] = {"recorded": b1, "recomputed": b2, "ok": bool(ok)}
            ok_all &= bool(ok)
            s1 = ((rel1 or {}).get("sampling") or {})
            s2 = ((rel2 or {}).get("sampling") or {})
            if s1 or s2:
                # sampling (format 0.6): the same seed gives the same samples
                m1, m2 = s1.get("mean_factor_of_safety"), s2.get("mean_factor_of_safety")
                ok = (s1.get("failures") == s2.get("failures")
                      and (m1 is None) == (m2 is None) and (m1 is None or _rel(m1, m2) <= RERUN_RTOL))
                rr["reliability_sampling"] = {"recorded": [s1.get("failures"), m1],
                                              "recomputed": [s2.get("failures"), m2], "ok": bool(ok)}
                ok_all &= bool(ok)
        diff = sorted(k for k in set(result.get("settings", {})) | set(new.get("settings", {}))
                      if result.get("settings", {}).get(k) != new.get("settings", {}).get(k))
        rr["settings_differ"] = diff
        if diff:
            ok_all = False
        w1, w2 = set(result.get("warnings", [])), set(new.get("warnings", []))
        rr["warnings_only_recorded"] = sorted(w1 - w2)
        rr["warnings_only_recomputed"] = sorted(w2 - w1)
        rr["elapsed_s"] = new.get("elapsed_s")
        out["rerun"] = rr
    out["status"] = "reproduced" if ok_all else "not_reproduced"
    out["message"] = (
        "this installation of brink computes the recorded results from this input"
        + (" (critical surfaces only)" if surfaces_only else "")
        + ". This checks provenance and determinism, not the correctness of the method."
        if ok_all else
        "the result is NOT reproduced: see the entries with ok = false. Do not rely on the "
        "recorded values until the difference is explained.")
    return out
