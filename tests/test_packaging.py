"""What PyPI and the MCP registry require stays consistent (pyproject.toml,
server.json, README.md).  verification/check_installed.py tests the wheel."""
import json
import re
from pathlib import Path

import brink

ROOT = Path(__file__).resolve().parents[1]
SERVER = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
PYPROJECT = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_one_version():
    v = re.search(r'^version = "(.+)"', PYPROJECT, re.M).group(1)
    assert v == brink.__version__ == SERVER["version"] == SERVER["packages"][0]["version"]


def test_registry_entry_names_the_package():
    name = re.search(r'^name = "(.+)"', PYPROJECT, re.M).group(1)
    assert SERVER["packages"][0]["identifier"] == name
    assert re.search(rf"^{name} = \"brink.cli:main\"", PYPROJECT, re.M)      # uvx <name>
    assert f"<!-- mcp-name: {SERVER['name']} -->" in README                  # proof of ownership
    assert len(SERVER["description"]) <= 100


def test_readme_links_work_outside_github():
    links = re.findall(r'(?:src|srcset)="([^"]+)"|\]\(([^)\s]+)\)', README)
    assert not [a or b for a, b in links if not (a or b).startswith(("https://", "#"))]
