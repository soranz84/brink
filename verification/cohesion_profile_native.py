"""Cohesion varying with depth in brink's own input format (format 0.6,
'cohesion_profile'): the Slide2 Verification Problems whose materials have an
undrained strength rising (or falling) with depth below the top of their
layer, converted from Slide's model files (Rocscience's; read at run time,
not redistributed; imperial models converted to SI) and analysed on the
verification batch's critical circle of every method.  Compared with the
batch on the same circle (the same engine through Slide's file: the format
must reproduce it) and with the manual's published values.

#031 also has a geosynthetic, #073 a dry tension crack.  The non-circular
variants of #073, #083 and #084 are not included (the comparison is on
circles).  #030-1 and #030-2 (a cohesion falling with depth in one clay)
are not included: Slide's specified circle ends at the bottom of its lower
half, still below the ground, which only Slide's "tension crack for reverse
curvature" option admits; that option is not in the format, so brink's run
reports surface_misses_ground (16 Dec 2026).

    python verification/cohesion_profile_native.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from verification.geotextiles_native import ROOT, compare     # noqa: E402

FILES = ["slope stability #023.slim",
         "slope stability #031-1.slim", "slope stability #031-2.slim",
         "slope stability #073_-_duncan_page118_figure_7-9.slim",
         "slope stability #083_-_duncan_page230_figure_14-20b_profile-I.slim",
         "slope stability #084_-_duncan_page244_figure_15-9_cz-5.slim",
         "slope stability #084_-_duncan_page244_figure_15-9_cz-10.slim",
         "slope stability #084_-_duncan_page244_figure_15-9_cz-15.slim"]
DIRS = [ROOT.parent / "slide_runs", ROOT.parent / "Slope Stability Verification"]


def main() -> None:
    compare(FILES, DIRS, ROOT / "results" / "cohesion_profile_native.json",
            ROOT / "report" / "tables" / "cohesion_profile_native.tex",
            "Cohesion varying with depth in brink's own input format: Slide2 Verification "
            "problems with an undrained strength rising with depth below the top of the layer, "
            "converted from Slide's model files "
            "(\\texttt{verification/cohesion\\_profile\\_native.py}; \\#73 converted from imperial "
            "units), on the verification batch's critical circle of each method; layers: "
            "geosynthetics crossing that circle.  $\\Delta$: brink/reference $-$ 1.",
            "tab:cohesion-profile-native", "Layers")


if __name__ == "__main__":
    main()
