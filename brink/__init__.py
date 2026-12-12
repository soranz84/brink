"""brink - an open-source limit-equilibrium slope-stability engine.

Started as a clean-room reimplementation motivated by the Rocscience Slide
verification manual.  See README.md and report/ for scope and verification.
"""

__version__ = "0.2.0"

# One BLAS thread (12 Dec 2026), set before numpy is loaded, as the
# verification batch does.  The local optimisation of non-circular surfaces
# (BOBYQA's small matrix inverses) rounds differently with a different number
# of BLAS threads, so its result depended on the computer (ACADS 1(a) path
# search: Spencer 0.9795166 with 8 threads, 0.9795173 with 1); several
# threads per process also slowed parallel runs down.  A value the user set is
# kept.  brink.ncsearch also limits BLAS at run time when numpy was loaded
# before brink (threadpoolctl, if installed).
import os as _os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

from .geometry import Circle, Ground, Material, Region  # noqa: F401
from .lem import bishop, fellenius, morgenstern_price, build_slices  # noqa: F401
from .gridsearch import GridSpec, grid_search  # noqa: F401
