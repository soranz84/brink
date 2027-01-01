"""brink - an open-source limit-equilibrium slope-stability engine.

Started as a clean-room reimplementation motivated by the Rocscience Slide
verification manual.  See README.md and report/ for scope and verification.
"""

__version__ = "0.4.3"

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

# The engine is loaded on first use (31 Dec 2026).  Loading it (numba, SciPy)
# takes seconds and an agent client gives up on an MCP server that does not
# answer its first message in time.  ``brink.bishop``, ``from brink import
# Circle`` and ``brink.lem`` work as before.
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
    from .geometry import Circle, Ground, Material, Region
    from .gridsearch import GridSpec, grid_search
    from .lem import bishop, build_slices, fellenius, morgenstern_price

_LAZY = {"Circle": "geometry", "Ground": "geometry", "Material": "geometry",
         "Region": "geometry", "bishop": "lem", "fellenius": "lem",
         "morgenstern_price": "lem", "build_slices": "lem",
         "GridSpec": "gridsearch", "grid_search": "gridsearch"}
_LAZY_MODULES = ("_kernels", "geometry", "gridsearch", "lem")

__all__ = ["Circle", "GridSpec", "Ground", "Material", "Region", "bishop",
           "build_slices", "fellenius", "grid_search", "morgenstern_price"]


def __getattr__(name):
    from importlib import import_module
    if name in _LAZY:
        value = getattr(import_module(f"{__name__}.{_LAZY[name]}"), name)
        globals()[name] = value
        return value
    if name in _LAZY_MODULES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY, *_LAZY_MODULES})
