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


def test_claude_code_plugin():
    """The plugin starts the brink version it was released with."""
    plugin = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text(encoding="utf-8"))
    assert plugin["version"] == brink.__version__
    assert plugin["mcpServers"]["brink"]["args"] == [f"brink-slope=={brink.__version__}", "mcp"]
    (entry,) = market["plugins"]
    assert entry["name"] == plugin["name"] and entry["source"] == "./"
    assert "version" not in entry                # plugin.json alone decides


def test_links_of_the_skill_and_llms_txt():
    skill = ROOT / "skills" / "brink"
    text = (skill / "SKILL.md").read_text(encoding="utf-8")
    linked = set(re.findall(r"\]\((references/[^)]+)\)", text))
    assert linked == {f"references/{p.name}" for p in (skill / "references").glob("*.md")}
    assert len(text) < 10_000                    # the core page stays short
    llms = (ROOT / "llms.txt").read_text(encoding="utf-8")
    base = "https://raw.githubusercontent.com/soranz84/brink/main/"
    own = [u[len(base):] for u in re.findall(r"\]\(([^)]+)\)", llms) if u.startswith(base)]
    assert own and all((ROOT / p).is_file() for p in own)


def test_registry_entry_names_the_package():
    name = re.search(r'^name = "(.+)"', PYPROJECT, re.M).group(1)
    assert SERVER["packages"][0]["identifier"] == name
    assert re.search(rf"^{name} = \"brink.cli:main\"", PYPROJECT, re.M)      # uvx <name>
    assert f"<!-- mcp-name: {SERVER['name']} -->" in README                  # proof of ownership
    assert len(SERVER["description"]) <= 100


def test_readme_links_work_outside_github():
    links = re.findall(r'(?:src|srcset)="([^"]+)"|\]\(([^)\s]+)\)', README)
    assert not [a or b for a, b in links if not (a or b).startswith(("https://", "#"))]
