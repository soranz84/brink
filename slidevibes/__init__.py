"""slidevibes - an open-source limit-equilibrium slope-stability engine.

Started as a clean-room reimplementation motivated by the Rocscience Slide
verification manual.  See README.md and report/ for scope and verification.
"""

__version__ = "0.1.0"

from .geometry import Circle, Ground, Material, Region  # noqa: F401
from .lem import bishop, fellenius, morgenstern_price, build_slices  # noqa: F401
from .gridsearch import GridSpec, grid_search  # noqa: F401
