"""Builds the website into website/_site (not committed):

    uv run --with markdown python website/build.py

The documentation pages are the Markdown files in docs/, llms.txt is the one
at the top of the repository and the numbers come from website/data
(website/make_data.py).  The site loads nothing from other servers.
"""
from __future__ import annotations

import html
import json
import re
import shutil
import struct
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SITE = HERE / "_site"
URL = "https://soranz84.github.io/brink/"
GITHUB = "https://github.com/soranz84/brink"
DOCS = [("usage", "Using brink", ROOT / "docs/usage.md"), ("methods", "Methods", ROOT / "docs/methods.md"),
        ("verification", "Verification", ROOT / "docs/verification.md"),
        ("development", "Development", ROOT / "docs/development.md"), ("changelog", "Changelog", ROOT / "CHANGELOG.md")]
EXAMPLES = [
    ("first-slope", "Silty clay slope", "The slope above: 10 m high, 1V:2H, dry."),
    ("soil-nails", "Slope with soil nails", "Passive nails, pore pressure and the probability of failure."),
    ("non-circular", "Non-circular slip surface", "Path search with local optimisation on the ACADS 1(a) benchmark slope."),
    ("seepage", "Slope with seepage", "Pore pressures from a finite-element seepage solution.")]
LABEL = {"bishop": "Bishop", "spencer": "Spencer", "gle": "GLE", "janbu_corrected": "Janbu corrected"}


def nav(up: str) -> str:
    return (f'<a href="{up or "./"}" aria-label="brink, start page"><img src="{up}assets/brink-logo.svg" alt="brink" width="168" height="56"></a>'
            f'<nav aria-label="Main"><a href="{up}index.html#examples">Examples</a><a href="{up}index.html#verification">Verification</a>'
            f'<a href="{up}docs/usage.html">Documentation</a><a href="{GITHUB}">GitHub</a></nav>')


def footer(up: str) -> str:
    return f'''<footer><div class="wrap cols">
<div><h2>Cite brink</h2><p>Every release is archived on Zenodo: <a href="https://doi.org/10.5281/zenodo.24822380">10.5281/zenodo.24822380</a>. GitHub shows the reference under “Cite this repository”.</p></div>
<div><h2>Help and licence</h2><p><a href="{GITHUB}/issues">Open an issue</a> if you find a problem or a slope brink gets wrong. brink is free under the <a href="{GITHUB}/blob/main/LICENSE">MIT licence</a>. It is an independent implementation, not affiliated with Rocscience Inc.</p></div>
<div><h2>Funding</h2><p>Funded by the European Union under the Marie Skłodowska-Curie Actions Staff Exchanges project 101182689 <a href="https://grid.boku.ac.at">GRID</a>. Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the European Research Executive Agency (REA). Neither the European Union nor the granting authority can be held responsible for them.</p></div>
</div></footer>'''


def fill(text: str, values: dict) -> str:
    out = re.sub(r"\{\{([A-Z]+)\}\}", lambda m: str(values[m.group(1)]), text)
    return out


def script(text: str) -> str:
    return text.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")


def features() -> str:
    """The table of the README, so both say the same."""
    md = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| \*\*(.+?)\*\* \| (.+?) \|$", md, re.M)
    assert len(rows) >= 6, "table 'What it can do' not found in README.md"
    return "".join(f"<tr><th scope='row'>{html.escape(a)}</th><td>{markdown.markdown(b)[3:-4]}</td></tr>" for a, b in rows)


def examples() -> str:
    out = []
    for name, title, text in EXAMPLES:
        r = json.loads((HERE / "data" / f"{name}.json").read_text(encoding="utf-8"))
        F = ", ".join(f"{LABEL[m]} {x['F']:.3f}" if x["F"] is not None else f"{LABEL[m]} no result"
                      for m, x in r["results"].items())
        out.append(f'<a href="examples/{name}.html"><span class="pic"><img src="examples/{name}.png" alt="Figure of the result: {html.escape(title)}" loading="lazy"></span>'
                   f"<h3>{html.escape(title)}</h3><p>{html.escape(text)} {F}.</p></a>")
    return "".join(out)


def doc_page(name: str, title: str, path: Path) -> str:
    md = path.read_text(encoding="utf-8")
    md = re.sub(r"^\[README\]\(.*\n", "", md, flags=re.M)          # the page has its own menu
    for n, _, p in DOCS:
        md = md.replace(f"{GITHUB}/blob/main/{p.relative_to(ROOT).as_posix()}", f"{n}.html")
    body = markdown.markdown(md, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    body = body.replace("<table>", '<div class="tablewrap"><table>').replace("</table>", "</table></div>")
    side = "".join(f'<a href="{n}.html"{" aria-current=page" if n == name else ""}>{t}</a>' for n, t, _ in DOCS)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{title} | brink</title><meta name="description" content="{title}: documentation of brink, open-source slope stability">'
            f'<link rel="canonical" href="{URL}docs/{name}.html"><link rel="icon" href="../assets/brink-icon.svg" type="image/svg+xml">'
            f'<link rel="stylesheet" href="../assets/style.css"></head><body><a class="skip" href="#text">Skip to the content</a>'
            f'<div class="docbar"><div class="wrap bar">{nav("../")}</div></div>'
            f'<div class="wrap doc"><aside><nav aria-label="Documentation">{side}</nav></aside><article id="text">{body}</article></div>'
            f'{footer("../")}</body></html>')


def check_links() -> None:
    """Every link and picture inside the site must exist, its #part too."""
    bad = []
    for f in [SITE / "index.html", *(SITE / "docs").glob("*.html")]:
        for link in re.findall(r'(?:href|src)="([^"]+)"', f.read_text(encoding="utf-8")):
            if re.match(r"[a-z]+:", link):
                continue
            target, _, part = link.partition("#")
            to = (f.parent / target).resolve() if target else f
            to = to / "index.html" if to.is_dir() else to
            if not to.exists() or (part and f'id="{part}"' not in to.read_text(encoding="utf-8")):
                bad.append(f"{f.name}: {link}")
    if bad:
        raise SystemExit("links that lead nowhere:\n" + "\n".join(bad))


def main() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "docs").mkdir(parents=True)
    (SITE / "examples").mkdir()
    shutil.copytree(HERE / "assets", SITE / "assets")
    for f in ("brink-logo.svg", "brink-icon.svg"):
        shutil.copy(ROOT / "docs/logo" / f, SITE / "assets")
    gif = ROOT / "docs/img/brink-demo.gif"
    shutil.copy(gif, SITE / "assets")
    shutil.copy(ROOT / "llms.txt", SITE)
    for name, _, _ in EXAMPLES:
        for ext in ("html", "png"):
            shutil.copy(HERE / "data" / f"{name}.{ext}", SITE / "examples")
    for name, title, path in DOCS:
        (SITE / "docs" / f"{name}.html").write_text(doc_page(name, title, path), encoding="utf-8")
    slope = (HERE / "data/slope.json").read_text(encoding="utf-8")
    ver = (HERE / "data/verification.json").read_text(encoding="utf-8")
    v = json.loads(ver)
    w, h = struct.unpack("<HH", gif.read_bytes()[6:10])
    page = fill((HERE / "index.html").read_text(encoding="utf-8"), {
        "URL": URL, "NAV": nav(""), "FOOTER": footer(""), "EXAMPLES": examples(), "FEATURES": features(),
        "CENTRES": len(json.loads(slope)["centres"]), "SLOPE": script(slope), "VER": script(ver),
        "OK": sum(r[4] for r in v), "ALL": len(v), "FAR": sum(abs(r[3] / r[2] - 1) > 0.06 for r in v),
        "GIFH": round(1200 * h / w)})
    (SITE / "index.html").write_text(page, encoding="utf-8")
    pages = ["", *(f"docs/{n}.html" for n, _, _ in DOCS), *(f"examples/{n}.html" for n, _, _ in EXAMPLES)]
    (SITE / "sitemap.xml").write_text('<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'
                                      + "".join(f"<url><loc>{URL}{p}</loc></url>" for p in pages) + "</urlset>\n", encoding="utf-8")
    (SITE / ".nojekyll").touch()
    check_links()
    print(f"{SITE / 'index.html'}: {len(pages)} pages, {sum(f.stat().st_size for f in SITE.rglob('*') if f.is_file()) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
