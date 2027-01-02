"""The project keeps to its seven modules: each tool and each file has one place, and the documentation says the same as the code."""
import asyncio, re
from pathlib import Path
import server
from climate import modules

ROOT = Path(modules.__file__).resolve().parent
M = modules.load()["modules"]


def test_seven_modules_with_known_states():
    assert [m["id"] for m in M] == [f"0{i}" for i in range(1, 8)]
    assert all(state in modules.STATES and text for m in M for state, text in m["parts"].values())


def test_every_tool_belongs_to_one_module():
    placed = [t for m in M for t in m["tools"]]
    assert len(placed) == len(set(placed)) and set(placed) == {t.name for t in asyncio.run(server.mcp.list_tools())}


def test_every_file_belongs_to_one_module():
    placed = [f for m in M for f in m["files"]] + modules.load()["shared"]
    there = {f.stem for f in ROOT.glob("*.py")} | {d.name for d in ROOT.iterdir() if (d / "__init__.py").exists()}
    assert len(placed) == len(set(placed)) and set(placed) == there


def test_documentation_follows_the_modules():
    docs = ROOT.parent
    for name, text in modules.PAGES.items():
        assert (docs / "docs" / name).read_text(encoding="utf-8") == text(), "Run: python -m climate.modules"
    front = (docs / "README.md").read_text(encoding="utf-8"); from climate import __version__, registry, regions; from climate.report.request import TEMPLATES
    counts = re.search(r"^\| (\d+) \| (\d+) \| (\d+) \| (\d+) \|", front, re.M).groups(); assert [int(q) for q in counts] == [sum(len(m["tools"]) for m in M), len(registry.all_indicators()), len(TEMPLATES), len(regions.countries())]
    assert f"version-{__version__}-" in front and f"## {__version__} " in (docs / "CHANGELOG.md").read_text(encoding="utf-8") and f'version: "{__version__}"' in (docs / "CITATION.cff").read_text(encoding="utf-8")
    for link in re.findall(r"\]\((?!http|#)([^)#]+)", front): assert (docs / link).exists(), link
    text = (docs / "README.md").read_text(encoding="utf-8"); text = text[text.index("## The thirty-seven tools"):text.index("## Quality and checks")]
    parts = re.split(r"^### ", text, flags=re.M)[1:]
    assert [p.split("\n")[0] for p in parts] == [f"{m['id']} {m['name']}" for m in M]
    for p, m in zip(parts, M):
        assert {t for row in re.findall(r"^\| (`.*?) \|", p, re.M) for t in re.findall(r"`(\w+)`", row)} == set(m["tools"]), m["name"]


def test_the_assistant_is_told_what_is_missing():
    o = modules.overview(); assert len(o) == 7 and "Forecasts" in o["01 Data integration and management"]["not_or_partly_built"]
