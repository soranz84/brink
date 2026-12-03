"""Verification Problem #48: factor of safety against failure-plane angle.

Evaluates the six planes stored in the published model file with SlideVibes'
Janbu (force equilibrium; f0 = 1 on a plane) under both support-force
application types, and plots them with the two columns of the manual's
Table 48.3 (Slide, and the original reference Sheahan 2003).  Writes
``report/figs/vp048_planes.pdf`` and ``results/vp048_planes.json``.

    python verification/make_figure_vp048.py --dir <slim dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

#: Rocscience (2022), Slide2 Slope Stability Verification Manual, Table 48.3.
#: Plane angle (deg) -> (Slide, Sheahan 2003).  Cited, not computed.
TABLE_48_3 = {45: (1.123, 1.176), 50: (1.043, 1.070), 55: (0.989, 0.989),
              60: (0.945, 0.929), 65: (0.922, 0.893), 70: (0.923, 0.887)}


def evaluate(slim_dir: str) -> list[dict]:
    from slidevibes.lem import build_slices, janbu_simplified, surface_ground_interval
    from slidevibes.loads import read_loads
    from slidevibes.reinforcement import apply_supports, resolve
    from slidevibes.slim import read_slim
    from slidevibes.slimmodel import build_ground

    f = [p for p in glob.glob(str(Path(slim_dir) / "*.slim")) if "#048" in p][0]
    m = read_slim(f)
    g = build_ground(m)
    pts, dist = read_loads(m)
    rows = []
    for pl in m.noncircular_surfaces():
        surf = pl.with_ends_on_ground(g)
        p0, p1 = surf.points[0], surf.points[-1]
        theta = float(np.degrees(np.arctan2(abs(p1[1] - p0[1]), abs(p1[0] - p0[0]))))
        iv = surface_ground_interval(g, surf)
        row = {"theta": round(theta, 2), "n_points": int(surf.points.shape[0])}
        for label, act in (("passive", False), ("active", True)):
            sups = [replace(s, active=act) for s in m.supports()]
            sl = build_slices(g, surf, n_slices=max(m.slices, 25), interval=iv)
            res = resolve(sups, surf, g)
            sl2, ld = apply_supports(sl, res, surf, g.slide_sign)
            row[label] = janbu_simplified(sl2, loads=(ld + list(pts)) or None,
                                          distributed=dist or None)
        k = int(round(theta))
        row["slide"], row["sheahan"] = TABLE_48_3.get(k, (None, None))
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory with the .slim files")
    args = ap.parse_args()
    rows = evaluate(args.dir)
    (ROOT / "results" / "vp048_planes.json").write_text(json.dumps(rows, indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = [r["theta"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(th, [r["slide"] for r in rows], "s-", color="0.35", label="Slide (Table 48.3)")
    ax.plot(th, [r["sheahan"] for r in rows], "^--", color="0.6", label="Sheahan 2003 (Table 48.3)")
    ax.plot(th, [r["passive"] for r in rows], "o-", color="#1f5fa8",
            label="SlideVibes, passive (as declared)")
    ax.plot(th, [r["active"] for r in rows], "o:", color="#c0504d", mfc="none",
            label="SlideVibes, if treated as active")
    ax.set_xlabel("failure-plane angle (deg)")
    ax.set_ylabel("factor of safety (Janbu)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    out = ROOT / "report" / "figs" / "vp048_planes.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    for r in rows:
        print(r)
    print("wrote", out)


if __name__ == "__main__":
    main()
