"""Read the circular-surface results of a Slide results file (.s01, inside a
solved .slim archive).

Only the documented-looking header of each block is used: the block
``* Three Point Surfaces (xc,yc,r,yleft,x1,y1,x2,y2,yright,fs1,fs2,...,b1)``
lists one surface per line with the analysis methods in the order of
``* Analysis names``.  Used as reference values (factors of safety of given
circles), never to infer Slide's search rules.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

METHOD_KEYS = {"bishop simplified": "bishop", "janbu simplified": "janbu_simpl",
               "janbu corrected": "janbu", "spencer": "spencer",
               "gle/morgenstern-price": "gle", "ordinary/fellenius": "fellenius"}


def read_s01(slim_path: str | Path) -> dict:
    z = zipfile.ZipFile(slim_path)
    name = next(n for n in z.namelist() if n.endswith(".s01"))
    lines = z.read(name).decode("latin-1").splitlines()
    out: dict = {"methods": [], "circles": []}
    i = 0
    while i < len(lines):
        ln = lines[i].strip()
        if ln == "* Number of analysis types":
            n = int(lines[i + 1]); i += 2
            continue
        if ln == "* Analysis names":
            out["methods"] = [METHOD_KEYS.get(lines[i + 1 + k].strip().lower(),
                                              lines[i + 1 + k].strip()) for k in range(n)]
            i += 1 + n
            continue
        if ln.startswith("* surface center xc,yc"):
            # grid search: "xc yc n" then n lines "r yleft x1 y1 x2 y2 yright
            # fs1 fs2 ..." (1 Dec 2026, #020)
            i += 1
            if i < len(lines) and lines[i].strip().startswith("*"):
                i += 1                                  # "*   all circles (...)"
            m = len(out["methods"])
            while i < len(lines) and not lines[i].startswith(("*", "$")):
                try:
                    xc, yc, nc = lines[i].split()[:3]
                    xc, yc, nc = float(xc), float(yc), int(float(nc))
                except ValueError:
                    break
                for k in range(nc):
                    v = [float(t) for t in lines[i + 1 + k].split()]
                    r, yl, x1, y1, x2, y2, yr = v[:7]
                    out["circles"].append({"xc": xc, "yc": yc, "r": r,
                                           "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                           "fs": dict(zip(out["methods"], v[7:7 + m]))})
                i += 1 + nc
            continue
        if ln.startswith("* Three Point Surfaces"):
            i += 1
            m = len(out["methods"])
            while i < len(lines) and not lines[i].startswith(("*", "$")):
                try:
                    v = [float(t) for t in lines[i].split()]
                except ValueError:
                    break
                if len(v) >= 9 + m:
                    xc, yc, r, yl, x1, y1, x2, y2, yr = v[:9]
                    out["circles"].append({"xc": xc, "yc": yc, "r": r,
                                           "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                                           "fs": dict(zip(out["methods"], v[9:9 + m]))})
                i += 1
            continue
        i += 1
    return out
