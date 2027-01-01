"""The seven modules of the project, from modules.yaml: which tools and files belong to each, and what is built.

    python -m climate.modules        writes docs/architecture.md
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


if __name__ == "__main__":
    f = ROOT.parent / "docs" / "architecture.md"
    f.write_text(page(), encoding="utf-8", newline="\n")
    print(f)
