"""A small view of the stored results of one report, for an assistant that writes the optional section "Synthesis (AI-assisted)".

Nothing is calculated here. The ids, values, tests and flags are those of statistics.csv and audit/evidence.json, and every value is
written by the same function that fills the sentences of the report."""
from __future__ import annotations

import json
from functools import cached_property
from pathlib import Path

import yaml

from . import check
from .evidence import NAME, SEASON_NAME, SHORT, Builder
from .story import Writer

WORDS = yaml.safe_load((Path(__file__).parent / "vocabulary.yaml").read_text(encoding="utf-8"))
MAX_BYTES = 15_000                              # of the whole answer, as the server sends it
COMPANIONS = ("_p", "_low", "_high")            # shown with the value they belong to
ORDER = ("trend", "change", "change_pct", "ref", "recent", "area_up", "area_down")
LATER = ("trend_pct", "change_pct", "change_sd", "sd", "area_tested", "area_untested", "area_none", "area_no_data")     # the first to go when the room is short
PERIODS = ("base", "new", "trend", "check")


class Saved:
    """The records of a saved report, with the two members that Builder.strength needs."""
    def __init__(self, folder: Path):
        load = lambda n: json.loads((Path(folder) / "audit" / n).read_text(encoding="utf-8"))
        self.state = load("validation.json")["state"]
        if self.state == "blocked":
            raise ValueError("This report was blocked and has no results to interpret.")
        self.audit, self.report = load("evidence.json"), load("report.json")
        self.study = self.report["study"]
        if "detected" not in self.audit:
            raise ValueError("This report was made by an older version, without the record of detected trends. Make it again with generate_report.")
        self.results, self.detected, self.ev = check.read_statistics(Path(folder) / "statistics.csv"), self.audit["detected"], self
        self.writer = Writer(self, self.audit["settings"])

    def v(self, id: str) -> float:
        return self.results[id].value

    @cached_property
    def known(self) -> set[str]:
        return set(every(self))

    @cached_property
    def section(self) -> dict[str, str]:
        """The section in which each sentence of the report stands, without its number."""
        out, now = {}, ""
        for b in self.report["blocks"]:
            if b["type"] == "heading":
                now = b["text"].split(" ", 2 if b["text"].startswith("Annex") else 1)[-1]
            out |= {c: now for x in (b, *b.get("items", [])) if isinstance(x, dict) for c in x.get("claims", [])}
        return out

    def show(self, id: str, how: str = "") -> str:
        return self.writer.fill("{x" + (":" + how if how else "") + "}", {"x": id})[0]


def _companion(id: str, results: dict) -> bool:
    """p-values and limits, and the repeated trend from the later start year, which is behind the status 'sensitive'."""
    return ".trend_check" in id or any(id.endswith(c) and id.removesuffix(c) in results for c in COMPANIONS)


def register(s: Saved) -> str:
    """technical or policy, from the audience of the report."""
    return WORDS["registers"][s.study.get("audience", "technical")]


def status(s: Saved, id: str) -> str:
    trend = id.removesuffix("_pct") if id.endswith(".trend_pct") else id
    if s.results[id].value is None or s.results[trend].value is None:
        return "withheld"
    return {"none": "not_detected", "firm": "detected", "weak": "sensitive"}[Builder.strength(s, trend)] if trend in s.detected else "descriptive"


def label(r) -> str:
    """'Trend in annual rainfall, Eastern Africa, 1981–2025'."""
    what, own = r.id.rsplit(".", 1)[1], r.id.split(".")[0]
    form = WORDS["labels"].get("trend" if own == "gauges" and r.kind == "trend" else what)
    seasonal, rest = r.season in SEASON_NAME and r.indicator in ("rainfall", "rainfall_cv", "tmax", "tmin", "tmean"), []
    if form and r.indicator in NAME and own not in ("drought", "SPI12_area", "place", "month", "cycle", "period", "normal", "event", "scales"):
        name = NAME[r.indicator]
        name = name if name[:2].isupper() else name[0].lower() + name[1:]
        if seasonal:
            name = f"{SEASON_NAME[r.season]} {name}" if r.indicator != "rainfall_cv" else name.removesuffix("rainfall") + f"{SEASON_NAME[r.season]} rainfall"
        text = form.replace("{x}", name)
        rest = [] if r.season in SEASON_NAME else [r.season]
    else:
        text = r.statistic[0].upper() + r.statistic[1:]
        rest = [r.season] if own in ("cycle", "onset") else []
    return ", ".join([text, r.place_name, *rest, r.period] + ([r.note] if own == "gauges" and r.note else []))


def fact(s: Saved, id: str) -> dict:
    r = s.results[id]
    f = {"id": id, "label": label(r), "display": s.show(id) if r.value is not None else r.display}
    has = lambda c: id + c in s.results and s.results[id + c].value is not None
    if r.value is not None and has("_p"):
        f["p"] = s.show(id + "_p", "p")
    if r.value is not None and has("_low") and has("_high"):
        f["interval"] = f"{s.show(id + '_low', 'num')} to {s.show(id + '_high')}"
    f["status"] = status(s, id)
    if r.coverage_pct is not None:
        f["coverage"] = round(r.coverage_pct)
    return f


def every(s: Saved) -> list[str]:
    """The ids that a sentence may be built on. Figures of an exposure file are not results of this program and are left out."""
    return [i for i, r in s.results.items() if not _companion(i, s.results) and r.indicator != "exposure"]


def limitations(s: Saved) -> list[dict]:
    """The limits that the report itself states, with the ids of their sentences."""
    return [{"id": c["id"], "text": c["text"]} for c in s.audit["claims"] if c["kind"] in ("limitation", "gap")]


def _choose(s: Saved, ids: list[str], topics: list[str]) -> list[str]:
    """Topics of one kind add up, topics of different kinds narrow the choice: rainfall + Kenya + Ethiopia = rainfall in both countries."""
    kinds = {"indicator": lambda r: (r.indicator, NAME.get(r.indicator, ""), SHORT.get(r.indicator, "")), "place": lambda r: (r.place, r.place_name), "season": lambda r: (r.season, SEASON_NAME.get(r.season, ""))}
    known = {k: {w.casefold() for i in ids for w in f(s.results[i]) if w} for k, f in kinds.items()}
    want = {}
    for t in (t.strip().casefold() for t in topics):
        kind = next((k for k in kinds if t in known[k]), None)
        if not kind:
            raise ValueError(f"Unknown topic {t!r}. Give indicators ({', '.join(sorted({s.results[i].indicator for i in ids}))}), places or seasons of this report.")
        want.setdefault(kind, set()).add(t)
    return [i for i in ids if all(w & {x.casefold() for x in kinds[k](s.results[i])} for k, w in want.items())]


def size(x) -> int:
    return len(json.dumps(x, ensure_ascii=False, indent=2).encode("utf-8"))


def view(folder: Path, topics: list[str] | None = None) -> dict:
    """The answer of get_report_evidence. Without topics: the results that the text of the report uses, the main values first."""
    s = Saved(folder)
    ids, used = every(s), list(dict.fromkeys(i for c in s.audit["claims"] for i in c["used"]))
    if topics:
        named = {s.results[i].place for i in used if i in s.results}
        rank = lambda i: (s.results[i].place not in named, ORDER.index(w) if (w := i.rsplit(".", 1)[1]) in ORDER else len(ORDER))
        chosen = sorted(_choose(s, ids, topics), key=rank)
    else:
        allowed = set(ids)
        chosen = sorted((i for i in used if i in allowed), key=lambda i: i.rsplit(".", 1)[1] in LATER)
    places = list(dict.fromkeys(s.results[i].place_name for i in ids))
    out = {"report_id": Path(folder).name, "state": s.state, "register": register(s), "rules": WORDS["rules"], "status": WORDS["status"], "linking": WORDS["linking"],
           "periods": {f"{{cfg:{k}}}": s.audit["settings"][k] for k in PERIODS if k in s.audit["settings"]},
           "topics": {"indicators": list(dict.fromkeys(s.results[i].indicator for i in ids)), "places": places if len(places) <= 15 else places[:8] + [f"and {len(places) - 8} more, by name"],
                      "seasons": [q for q in dict.fromkeys(s.results[i].season for i in ids) if q in SEASON_NAME]},
           "limitations": limitations(s), "facts": [], "not_shown": len(ids)}
    room = MAX_BYTES - size(out) - 200                                      # 200: the note below
    for i in chosen:
        f = fact(s, i)
        room -= size([[f]])
        if room < 0:
            break
        out["facts"].append(f)
    out["not_shown"] = len(ids) - len(out["facts"])
    if out["not_shown"]:
        out["note"] = "Ask again with topics (indicators, places, seasons) for other results of this report. Every id of the report may be used."
    return out
