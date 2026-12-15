"""Piles in brink's own input format (format 0.6): Slide2 Verification
Problems #54 (a passive shear pile) and #106 (Cai & Ugai 2000: a row of
piles failing by the lateral pressure of Ito & Matsui 1975, four spacings,
force at the centroid of the pressure diagram), converted from Slide's model
files to brink's format (verification/geotextiles_native.native_from_slim;
the files are Rocscience's, read at run time, not redistributed) and analysed
on the verification batch's critical circle of every method.  Compared with
the batch on the same circle (the same engine through Slide's file: the
format must reproduce it) and with the manual's published values.

#049 (shear piles with anchors) is not included: its batch result is not on
a circle of a grid (no critical circle recorded to compare on).

    python verification/piles_native.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from verification.geotextiles_native import ROOT, compare     # noqa: E402

FILES = ["slope stability #054-with pile.slim",
         "slope stability #106 [Group 1 - D1-D3=2].slmd",
         "slope stability #106 [Group 1 - D1-D3=3].slmd",
         "slope stability #106 [Group 1 - D1-D3=4].slmd",
         "slope stability #106 [Group 1 - D1-D3=6].slmd"]
DIRS = [ROOT.parent / "slide_runs", ROOT.parent / "Slope Stability Verification"]


def main() -> None:
    compare(FILES, DIRS, ROOT / "results" / "piles_native.json",
            ROOT / "report" / "tables" / "piles_native.tex",
            "Piles in brink's own input format: Slide2 Verification \\#54 (shear pile) and \\#106 "
            "(Ito \\& Matsui lateral pressure, spacing/diameter 2, 3, 4 and 6) converted from "
            "Slide's model files (\\texttt{verification/piles\\_native.py}), on the verification "
            "batch's critical circle of each method; piles: piles crossing that circle.  "
            "$\\Delta$: brink/reference $-$ 1.", "tab:piles-native", "Piles")


if __name__ == "__main__":
    main()
