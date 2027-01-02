"""Collects the pages of the documentation website from the files of the repository, so nothing is written twice:

    python website/build.py                    writes website/pages/
    mkdocs serve -f website/mkdocs.yml         shows the site on this computer

Only the tool reference is made here, from the descriptions that the server gives to an assistant. Needs PyYAML, not the climate packages.
"""
import ast
import re
import shutil
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
PAGES = ROOT / "website" / "pages"
GITHUB = "https://github.com/YonSci/climate-analysis-mcp/blob/main/"
TOP = {"README.md": "index.md", "USER_GUIDE.md": "user-guide.md", "CHANGELOG.md": "changelog.md", "ROADMAP.md": "roadmap.md", "CONTRIBUTING.md": "contributing.md", "SECURITY.md": "security.md"}


def target(link: str, folder: str) -> str:
    """Where a link of a page in `folder` of the repository leads on the site. A file that is no page of the site is shown on GitHub."""
    path, _, part = link.partition("#")
    there = (ROOT / folder / path).resolve().relative_to(ROOT).as_posix()
    if not (ROOT / there).exists():
        raise ValueError(f"The link {link} leads nowhere.")
    part = f"#{part}" if part else ""
    if there in TOP:
        return TOP[there] + part
    return there.removeprefix("docs/") + part if there.startswith("docs/") and (ROOT / there).is_file() else GITHUB + there + part


def convert(text: str, folder: str) -> str:
    return re.sub(r"(\]\()(?!https?:|mailto:|#)([^)\s]+)(\))", lambda m: m[1] + target(m[2], folder) + m[3], text)


def tools() -> dict[str, tuple[str, str]]:
    """Name, call and description of every tool, read from server.py without starting it."""
    out = {}
    for f in ast.parse((ROOT / "server.py").read_text(encoding="utf-8")).body:
        if isinstance(f, ast.FunctionDef) and any(isinstance(d, ast.Name) and d.id == "tool" for d in f.decorator_list):
            out[f.name] = f"{f.name}({ast.unparse(f.args)})", ast.get_docstring(f) or ""
    return out


def tool_page() -> str:
    known = tools()
    out = ["# Tools", "", f"The {len(known)} tools of the server by module, with the description that the assistant reads. You do not call them yourself: ask in plain language, and the assistant chooses.", ""]
    for m in yaml.safe_load((ROOT / "climate" / "modules.yaml").read_text(encoding="utf-8"))["modules"]:
        out += [f"## {m['id']} {m['name']}", ""]
        for name in m["tools"]:
            call, text = known.pop(name)
            out += [f"### {name}", "", "```python", call, "```", "", *(re.sub(r"([<>*_\[\]])", r"\\\1", q.strip()) + "\n" for q in text.split("\n") if q.strip())]
    if known:
        raise ValueError(f"Tools without a module: {', '.join(known)}")
    return "\n".join(out)


def main():
    shutil.rmtree(PAGES, ignore_errors=True)
    PAGES.mkdir(parents=True)
    for name, new in TOP.items():
        (PAGES / new).write_text(convert((ROOT / name).read_text(encoding="utf-8"), "."), encoding="utf-8")
    for f in sorted((ROOT / "docs").rglob("*")):
        to = PAGES / f.relative_to(ROOT / "docs")
        if f.suffix == ".md":
            to.parent.mkdir(parents=True, exist_ok=True)
            to.write_text(convert(f.read_text(encoding="utf-8"), f.parent.relative_to(ROOT).as_posix()), encoding="utf-8")
        elif f.is_file():
            to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, to)
    (PAGES / "tools.md").write_text(tool_page(), encoding="utf-8")
    print(f"{len(list(PAGES.rglob('*.md')))} pages in {PAGES}")


if __name__ == "__main__":
    main()
