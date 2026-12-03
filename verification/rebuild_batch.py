"""Rebuild results/slim/batch.json from the per-file results in results/slim/one/.

``run_slim_batch.py --only ...`` writes batch.json with the subset it ran;
the per-file JSONs keep every model's latest result, so the full batch is
their union.

    python verification/rebuild_batch.py
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "results" / "slim"


def main() -> None:
    rows = [json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((OUT / "one").glob("*.json"))]
    rows.sort(key=lambda r: r["file"])
    (OUT / "batch.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"batch.json rebuilt from {len(rows)} per-file results")


if __name__ == "__main__":
    main()
