"""The MCP server and a validation do not load the solver (numba, SciPy):
loading takes seconds and an agent client gives up on a slow server."""
import subprocess
import sys

import pytest

HEAVY = "[m for m in ('numba', 'scipy', 'matplotlib', 'brink.lem') if m in sys.modules]"


def _fresh(code: str) -> str:
    r = subprocess.run([sys.executable, "-c", "import sys\n" + code],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def test_server_starts_without_the_engine():
    pytest.importorskip("mcp")
    assert _fresh(f"from brink.mcp_server import build_server; build_server(); print({HEAVY})") == "[]"


def test_validation_without_the_solver():
    assert _fresh(
        "from importlib import resources\nfrom brink import api\n"
        "m = resources.files('brink').joinpath('examples/acads_1a.yaml').read_text(encoding='utf-8')\n"
        f"print(api.validate(m)['status'], {HEAVY})") == "valid []"


def test_public_names_still_work():
    assert _fresh(
        "import brink\n"
        "assert brink.lem.bishop is brink.bishop\n"
        "assert brink.gridsearch.grid_search is brink.grid_search\n"
        "from brink import *\n"
        "assert Circle is brink.geometry.Circle and set(brink.__all__) <= set(dir(brink))\n"
        "assert not hasattr(brink, 'no_such_name')\n"
        "import os; print(os.environ['OPENBLAS_NUM_THREADS'])") != ""
