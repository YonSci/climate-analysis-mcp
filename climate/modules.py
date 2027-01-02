"""The seven modules of the project, from modules.yaml: which tools and files belong to each, and what is built.

    python -m climate.modules        writes docs/architecture.md and docs/indicators.md
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
STATES = ("built", "partly", "missing")


@lru_cache(1)
def load() -> dict:
    return yaml.safe_load((ROOT / "modules.yaml").read_text(encoding="utf-8"))


def overview() -> dict:
    """Tools and open points of each module, short enough for an assistant."""
    return {f"{m['id']} {m['name']}": {"tools": m["tools"], "not_or_partly_built": {k: text for k, (state, text) in m["parts"].items() if state != "built"}} for m in load()["modules"]}


def page() -> str:
    d = load()
    out = ["# Architecture", "", f"**{d['position']}.** The project has seven modules. Each tool and each program file belongs to one of them, and a test checks that.", "",
           "*This page is written by `python -m climate.modules` from `climate/modules.yaml`. Change that file, not this page.*", "",
           "```mermaid", "flowchart LR", *(f'    M{m["id"]}["{m["id"]} {m["name"]}"]' for m in d["modules"]),
           "    M01 --> M02 --> M03 --> M05", "    M02 --> M04 --> M05", "    M03 --> M06", "    M04 --> M06", "    M05 --> M06 --> M07", "```", ""]
    for m in d["modules"]:
        out += [f"## {m['id']} {m['name']}", "", f"{m['purpose']}.", "", "| Part | State | What there is |", "|---|---|---|", *(f"| {k} | {state} | {text} |" for k, (state, text) in m["parts"].items()), "",
                "**Tools:** " + ", ".join(f"`{t}`" for t in m["tools"]), "", "**Files:** " + ", ".join("`climate/report/`" if f == "report" else f"`climate/{f}.py`" for f in m["files"]), ""]
    return "\n".join(out + ["Used by all modules: " + ", ".join(f"`climate/{f}.py`" for f in d["shared"]) + " and `server.py`, which only passes requests on.", ""])


def indicators() -> str:
    """The catalogue of indicators, from indicators.yaml."""
    from .registry import all_indicators
    known, cell = all_indicators(), lambda t: str(t).replace("|", "\\|").replace("\n", " ").strip()
    known = list(known.values()) if isinstance(known, dict) else list(known)
    out = ["# Indicators", "", f"The {len(known)} entries of the registry, with their unit, the data they need and the source of the definition. The tool `get_indicator_definition` gives the formula and the limits of each.", "",
           "*This page is written by `python -m climate.modules` from `climate/indicators.yaml`.*", ""]
    for c in dict.fromkeys(i.category for i in known):
        out += [f"## {c.replace('_', ' ').capitalize()}", "", "| Id | Name | Unit | Data | Reference |", "|---|---|---|---|---|",
                *(f"| `{i.id}` | {cell(i.name)} | {cell(i.units)} | {', '.join(i.required_variables)} | {cell(i.reference)} |" for i in known if i.category == c), ""]
    return "\n".join(out + ["Data: `pr` rainfall, `tasmax` and `tasmin` daily maximum and minimum temperature, `tas` mean temperature, `tdew` dew point, `vp` vapour pressure, `swvl` soil moisture, `ndvi` greenness of the vegetation.", ""])


PAGES = {"architecture.md": page, "indicators.md": indicators}


if __name__ == "__main__":
    for name, text in PAGES.items():
        f = ROOT.parent / "docs" / name
        f.write_text(text(), encoding="utf-8", newline="\n")
        print(f)
