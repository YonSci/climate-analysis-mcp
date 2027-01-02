"""The text of a report, written by rules from the evidence records.

A sentence never holds a number of its own. It names records in braces, for example "{r.change:abs} lower", and the number, its
unit and its direction are filled in from the record. A digit outside the braces is an error, except in the names listed in NAMES.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .. import __version__, analysis, captions, livestock, onset, regions, registry
from ..drought import MONTHS
from ..config import ARID_MM, DISCLAIMER, RES, SEASON_MM
from . import descriptive, stats
from .evidence import ADDED, DEFINITION, LEVELS_OF, NAME, SEASON_NAME, SHORT, Builder
from .request import VARIABILITY

NAMES = re.compile("|".join(sorted((re.escape(t) for t in {*NAME.values(), *SHORT.values()} if re.search(r"\d", t)), key=len, reverse=True)) + r"|SPI-12|SPEI-12|SPI-3|AgERA5|ERA5|12-month|CHIRPS v3\.0|km²|\bA4\b", re.IGNORECASE)
FIELD = re.compile(r"\{([^{}:]+)(?::([^{}]*))?\}")
REFS = yaml.safe_load((Path(__file__).parent / "references.yaml").read_text(encoding="utf-8"))


class Writer:
    """Fills sentences from records and settings and keeps the link between both."""
    def __init__(self, ev, settings: dict):
        self.ev, self.cfg, self.claims, self.cited = ev, settings, [], []

    def fill(self, template: str, r: dict) -> tuple[str, list[str], list[str]]:
        used, conf = [], []

        def one(m):
            key, how = m[1], m[2]
            if key in ("fig", "tab"):
                return m[0]                                      # numbered when the report is complete
            if key == "cite":
                return "[" + ", ".join(str(self.cite(k)) for k in how.split(",")) + "]"
            if key == "cfg":
                conf.append(how)
                return str(self.cfg[how])
            rec = self.ev.results[r.get(key, key)]
            if rec.value is None:
                raise RuntimeError(f"A sentence needs {rec.id}, which was withheld.")
            used.append(rec.id)
            u = stats.unit_text(rec.unit, rec.per_decade)
            if rec.unit == "%" and rec.per_decade and "trend_pct" not in rec.id:         # the trend of a share
                u = "percentage points per decade"
            join = lambda t: f"{t}\u00a0{u}" if u and rec.unit in ("mm", "degC", "%", "days") else f"{t} {u}".strip()
            if how is None:
                return join(rec.display)
            if how == "abs":
                return join(stats.show(rec.value, rec.unit, rec.kind, absolute=True))
            if how == "num":
                return rec.display
            if how == "p":
                return f"p\u00a0{rec.display[0]}\u00a0{rec.display[1:]}" if rec.display[0] == "<" else f"p\u00a0=\u00a0{rec.display}"
            if how == "place":
                return rec.place_name
            if how == "period":
                return rec.period
            up, down, same = how.split("|")                      # direction words, chosen from the number that is shown
            shown = rec.display.replace(",", "").lstrip("+−")
            return same if not shown.strip("0.") else up if rec.value > 0 else down
        return FIELD.sub(one, template), used, conf

    def say(self, template: str, kind="observation", tags=(), **r) -> dict:
        bare = NAMES.sub("", FIELD.sub("", template))
        if re.search(r"\d", bare):
            raise RuntimeError(f"A number stands outside the records: {template!r}")
        text, used, conf = self.fill(template, r)
        c = {"id": f"C{len(self.claims) + 1:03d}", "template": template, "results": {k: v for k, v in r.items()}, "used": list(dict.fromkeys(used)), "settings": list(dict.fromkeys(conf)),
             "kind": kind, "tags": list(tags), "text": text}
        self.claims.append(c)
        return {"type": "p", "claim": c["id"], "text": text}

    def cite(self, key: str) -> int:
        if key not in self.cited:
            self.cited.append(key)
        return self.cited.index(key) + 1


def settings(s: dict, b: Builder) -> dict:
    span = descriptive.span
    return {"base": span(s["baseline"]), "new": span(s["comparison"]), "trend": span(s["trend_period"]), "check": f"{s['check_trend_start']}–{s['trend_period'][1]}", "check_start": s["check_trend_start"],
            "end": s["trend_period"][1], "arid": f"{ARID_MM:.0f}\u00a0mm", "season_mm": f"{SEASON_MM:.0f}\u00a0mm", "grid": f"{RES}°", "cover": f"{s['min_coverage_pct']:.0f}\u00a0%", "fdr": "10\u00a0%",
            "conf": "95\u00a0%", "months": 12 * (s["comparison"][1] - s["comparison"][0] + 1), "months_ref": 12 * (s["baseline"][1] - s["baseline"][0] + 1) - 11, "wet": "1\u00a0mm", "m1": "−1", "m15": "−1.5", "m2": "−2",
            "spi_low": "−3", "ref_years": s["baseline"][1] - s["baseline"][0] + 1, "tests": b.family.get("main", 0), "tests_annex": b.family.get("annex", 0), "infilled": "1981, 1982 and 1984", "gauges_from": 1990,
            "zero": "0", "region": the(s["region_name"]), "version": __version__, "month_limit": "75\u00a0mm", "p_check": "0.05", "daily": "5-day", "on_mm": f"{onset.START_MM:.0f}\u00a0mm", "on_days": onset.START_DAYS, "on_dry": onset.DRY_RUN, "on_look": onset.LOOK, "store": f"{onset.STORE:.0f}\u00a0mm", "conf90": "90\u00a0%", "y2": "2-year", "y20": "20-year", "y50": "50-year", "month_years": getattr(b, "month_years", 0), "half": "50\u00a0%", "max": 365, "albers": "ESRI:102022", "area_proj": "EPSG:6933",
            "new_years": s["comparison"][1] - s["comparison"][0] + 1, "calibration": span(analysis.BASE), "event": event_label(s), "event_years": getattr(b, "event_years", 0), "event_ref": getattr(b, "event_ref", "")}


def event_label(s) -> str:
    from .. import event
    return event.label(*event.dates(s["dates"])) if s.get("dates") else ""


def the(name: str) -> str:
    return "the " + name if name.startswith(("Democratic Republic", "Central African", "United Republic", "Sahel", "Box", "Gambia", "Comoros", "Niger ", "Sudan and")) else name


def short(key) -> str:
    """'Mar–May' for tables."""
    return "–".join(m[:3] for m in SEASON_NAME[key].split("–"))


def seasons_text(keys) -> str:
    t = [SEASON_NAME[k] for k in keys if k != "annual"]
    return ", ".join(t[:-1]) + (" and " if len(t) > 1 else "") + t[-1] if t else ""


class Story:
    def __init__(self, b: Builder):
        self.b, self.ev, self.s, self.p = b, b.ev, b.s, b.p
        self.w = Writer(b.ev, settings(b.s, b))
        self.blocks, self.findings, self.n, self.tables, self.figures = [], [], [0, 0], [], []
        self.where = the(b.s["region_name"])
        self.many = len(b.p.main) > 1
        self.brief = b.s["profile"] == "brief"

    # -------------------------------------------------------- building blocks
    def head(self, text, level=1, annex=False):
        if annex and level == 1:
            self.letter = chr(ord(getattr(self, "letter", "@")) + 1)
            no, self.n[1] = f"Annex {self.letter}.", 0
        elif level == 1:
            self.n = [self.n[0] + 1, 0]
            no = f"{self.n[0]}."
        else:
            self.n[1] += 1
            no = f"{getattr(self, 'letter', None) or self.n[0]}.{self.n[1]}"
        self.blocks.append({"type": "heading", "level": level, "text": f"{no} {text}", "id": f"s{len(self.blocks)}"})

    def add(self, *blocks):
        self.blocks += [q for q in blocks if q]

    def para(self, *claims):
        """Several sentences as one paragraph."""
        c = [q for q in claims if q]
        if c:
            self.blocks.append({"type": "p", "claims": [q["claim"] for q in c], "text": " ".join(q["text"] for q in c)})

    def bullets(self, claims, ordered=False):
        if claims:
            self.blocks.append({"type": "list", "items": [{"claims": [c["claim"]], "text": c["text"]} for c in claims], "ordered": ordered})

    def box(self, title, claims, kind="note"):
        if claims:
            self.blocks.append({"type": "box", "kind": kind, "title": title, "items": [{"claims": [c["claim"]], "text": c["text"]} for c in claims]})

    def table(self, key, caption, columns, rows, notes, wide=False):
        """Cells are texts, or ('r', id[, how]) for a number of the evidence."""
        if not rows:
            return
        cells, used = [], []
        for row in rows:
            line = []
            for c in row:
                if isinstance(c, tuple):
                    r = self.ev.results.get(c[1])
                    line.append(stats.MISSING if r is None or r.value is None else r.display if len(c) < 3 else self.w.fill("{x:" + c[2] + "}", {"x": c[1]})[0])
                    used += [c[1]] if r else []
                else:
                    line.append(str(c))
            cells.append(line)
        t = {"type": "table", "id": key, "caption": self.w.fill(caption, {})[0], "columns": columns, "rows": cells, "notes": self.w.fill(notes, {})[0], "results": used, "wide": wide,
             "cells": [[c[1] if isinstance(c, tuple) else None for c in row] for row in rows]}
        self.tables.append(key)
        self.blocks.append(t)

    def shown_data(self, draw) -> set:
        """The input variables behind the maps or lines of one figure; all of the report if a name is not known."""
        fixed = {"rainfall": ["pr"], "drought": ["pr"], "dry_spells": ["pr"], "onset": ["pr"], "tmax": ["tasmax"], "tmin": ["tasmin"], "tmean": ["tas"]}
        keys = [q[0] for q in draw.get("panels", [])] + draw.get("stems", []) + ([draw["stem"]] if "stem" in draw else []) + (["rainfall"] if draw.get("kind") == "cycle" else [])
        out, every = set(), set(self.b.inventory)
        for k in keys:
            k = k.split(".")[0].removeprefix("levels_").removesuffix("_area")
            out |= set(fixed.get(k) or (registry.annual()[k].required_variables if k in registry.annual() else every))
        return out & every or every

    def figure(self, key, caption, alt, credit, **draw):
        self.figures.append(key)
        credit = self.credit(self.shown_data(draw))
        self.blocks.append({"type": "figure", "id": key, "caption": self.w.fill(caption, {})[0], "alt": self.w.fill(alt, {})[0], "credit": credit, "draw": draw})

    # -------------------------------------------------------- help for sentences
    def has(self, *ids):
        return all(self.ev.ok(i) for i in ids)

    def uses(self, k):
        return k in self.s["indicators"] and k not in {g["indicator"] for g in self.ev.gaps if g["season"] is None}

    def strongest(self, stem: str, sign: int, places=None, need=("firm",), by="trend_pct"):
        """Places where a trend was detected, the largest first."""
        out = []
        for q in places or self.p.main[1:] or self.p.main:
            at = f"{stem}.{q}"
            if self.has(f"{at}.trend", f"{at}.{by}") and self.b.strength(f"{at}.trend") in need and self.ev.v(f"{at}.trend") * sign > 0:
                out.append((abs(self.ev.v(f"{at}.{by}")), at))
        return [at for _, at in sorted(out, reverse=True)]

    def trend_sentence(self, at, what, kind="observation"):
        """One sentence on a trend of an area mean, worded by the strength of the evidence."""
        if not self.has(f"{at}.trend", f"{at}.trend_low"):
            return None
        s = self.b.strength(f"{at}.trend")
        k = dict(t=f"{at}.trend", lo=f"{at}.trend_low", hi=f"{at}.trend_high", p=f"{at}.trend_p", c=f"{at}.trend_check", cp=f"{at}.trend_check_p")
        rng = "({cfg:conf} interval {lo:num} to {hi:num}, {p:p})"
        if s == "none":
            return self.w.say(f"{what} shows no trend that can be separated from year-to-year variation: {{t}} {rng} over {{cfg:trend}}.", kind, **k)
        tail = "The trend also appears from {cfg:check_start} on: {c}, {cp:p}." if s == "firm" else "From {cfg:check_start} on the trend is weaker or uncertain: {c}, {cp:p}."
        return self.w.say(f"{what} {{t:increased|decreased|did not change}} by {{t:abs}} {rng} over {{cfg:trend}}. {tail}", kind, **k)

    def finding(self, claim, **k):
        if claim:
            self.findings.append({**claim, **k})
        return claim

    # -------------------------------------------------------- the findings of the summary, by fixed rules
    def summarise(self):
        w, ev, main = self.w, self.ev, "all"
        a = f"rainfall.annual.{main}"
        if self.has(f"{a}.ref", f"{a}.change") if self.uses("rainfall") else False:
            s = self.b.strength(f"{a}.trend")
            k = dict(ref=f"{a}.ref", new=f"{a}.recent", d=f"{a}.change", pct=f"{a}.change_pct", t=f"{a}.trend", lo=f"{a}.trend_low", hi=f"{a}.trend_high", p=f"{a}.trend_p", up=f"{a}.area_up", down=f"{a}.area_down")
            mean = "Mean annual rainfall over " + self.where + " was {new} in {cfg:new}, {d:abs} {d:more|less|different} than in {cfg:base} ({pct}). "
            if s == "none":
                mean += "No trend is detected for the whole area over {cfg:trend} ({t}, {cfg:conf} interval {lo:num} to {hi:num})"
            else:
                mean += "Over {cfg:trend} it {t:increased|decreased|did not change} by {t:abs} ({cfg:conf} interval {lo:num} to {hi:num}, {p:p})"
            if self.has(f"{a}.area_up", f"{a}.area_down") and (ev.v(f"{a}.area_up") + ev.v(f"{a}.area_down") >= 1):
                u, v = ev.v(f"{a}.area_up") >= 0.05, ev.v(f"{a}.area_down") >= 0.05
                mean += (", but " if s == "none" else "; ") + ("{up} of the tested area became significantly wetter and {down} significantly drier" if u and v else "{up} of the tested area became significantly wetter and none significantly drier" if u else "{down} of the tested area became significantly drier and none significantly wetter")
            self.finding(w.say(mean + " ({tab:key}, {fig:trend}).", tags=["rain"], **k), topic="rain")
        if self.many and self.uses("rainfall"):
            up, down = self.strongest("rainfall.annual", 1), self.strongest("rainfall.annual", -1)
            bits, k = [], {}
            for tag, hit, word in (("a", up, "rose"), ("b", down, "fell")):
                if hit:
                    k |= {f"{tag}t": f"{hit[0]}.trend", f"{tag}p": f"{hit[0]}.trend_pct", f"{tag}v": f"{hit[0]}.trend_p"}
                    bits.append(f"{word} most clearly in {{{tag}t:place}}, by {{{tag}t:abs}} ({{{tag}p}}, {{{tag}v:p}})")
            if bits:
                self.finding(w.say("Annual rainfall " + " and ".join(bits) + " over {cfg:trend}. " + ("Both trends remain" if len(bits) == 2 else "The trend remains") + " when the calculation starts in {cfg:check_start} ({tab:places}).", tags=["rain", "contrast"], **k), topic="contrast")
        if self.uses("R95p") and self.has("R95p.annual.all.trend"):
            a, r5 = "R95p.annual.all", "Rx5day.annual.all"
            if self.b.strength(f"{a}.trend") != "none":
                k = dict(t=f"{a}.trend", pct=f"{a}.trend_pct", p=f"{a}.trend_p")
                t = "Rain on very wet days {t:increased|decreased|did not change} by {t:abs} ({pct}, {p:p}) over {cfg:trend}"
                if self.uses("Rx5day") and self.has(f"{r5}.trend"):
                    k |= dict(x=f"{r5}.trend", xp=f"{r5}.trend_p")
                    t += ", while the wettest five days of the year show no detected trend ({x}, {xp:p})" if self.b.strength(f"{r5}.trend") == "none" else "; the wettest five days of the year {x:increased|decreased|did not change} by {x:abs} ({xp:p})"
                self.finding(w.say(t + ". Daily amounts in CHIRPS are less certain than totals, so this needs confirmation from rain gauges ({tab:extremes}).", tags=["extremes"], **k), topic="extremes")
        if self.uses("CDD") and self.has("CDD.annual.all.trend") and len(self.findings) < 3:
            a = "CDD.annual.all"
            self.finding(w.say("The longest dry spell of the year lasted {n} on average in {cfg:new}, compared with {r} in the reference period; " + ("no trend is detected" if self.b.strength(f"{a}.trend") == "none" else "it {t:lengthened|shortened|did not change} by {t:abs} ({p:p})") + " ({tab:extremes}).",
                               tags=["dry"], n=f"{a}.recent", r=f"{a}.ref", t=f"{a}.trend", p=f"{a}.trend_p"), topic="dry")
        if self.uses("SPI12") and self.has("drought.all.recent"):
            k = dict(n="drought.all.recent", r="drought.all.ref", d="drought.all.change")
            t = "In {cfg:new}, {n} of the months were in drought (SPI-12 of {cfg:m1} or lower), compared with {r} in the reference period, a change of {d}"
            others = [q for q in self.p.main[1:] if self.has(f"drought.{q}.change")]
            if len(others) > 1:
                hi, lo = max(others, key=lambda q: ev.v(f"drought.{q}.change")), min(others, key=lambda q: ev.v(f"drought.{q}.change"))
                if ev.v(f"drought.{hi}.change") > 0:
                    k |= dict(hn=f"drought.{hi}.recent", hr=f"drought.{hi}.ref")
                    t += ". The share rose most in {hn:place}, from {hr} to {hn}"
                    if ev.v(f"drought.{lo}.change") < 0:
                        k |= dict(ln=f"drought.{lo}.recent", lr=f"drought.{lo}.ref")
                        t += ", and fell most in {ln:place}, from {lr} to {ln}"
            self.finding(w.say(t + ". The difference between the periods was not tested for significance ({tab:drought}).", tags=["drought"], **k), topic="drought")
        if self.uses("SPEI12") and self.has("SPEI12.annual.all.trend"):
            a = "SPEI12.annual.all"
            self.finding(w.say("With evaporation counted as well, the yearly SPEI-12 " + ("shows no detected trend ({p:p})" if self.b.strength(f"{a}.trend") == "none" else "{t:rose|fell|did not change} by {t:abs} ({p:p})") + ", from {r:num} on average in the reference period to {n:num} in {cfg:new}. Negative values are drier than normal ({tab:extremes}).",
                               tags=["drought"], t=f"{a}.trend", p=f"{a}.trend_p", r=f"{a}.ref", n=f"{a}.recent"), topic="spei", stem=a)
        if self.uses("rainfall_cv") and self.has("rainfall_cv.annual.all.change", "rainfall_cv.annual.all.area_up") and len(self.findings) < 5:
            a = "rainfall_cv.annual.all"
            none = ev.v(f"{a}.area_up") + ev.v(f"{a}.area_down") < 0.05
            self.finding(w.say("Annual rainfall did not become detectably more or less variable: the average year-to-year variation was {r} of the mean in the reference period and {n} in {cfg:new}, and no grid cell shows a significant change ({tab:cv})." if none else
                               "Year-to-year variation of annual rainfall was {r} of the mean in the reference period and {n} in {cfg:new}; it increased significantly on {u} and decreased on {d} of the tested area ({tab:cv}).",
                               tags=["cv"], r=f"{a}.ref", n=f"{a}.recent", u=f"{a}.area_up", d=f"{a}.area_down"), topic="cv")
        for t in ("tmean", "tmax", "tmin"):
            if self.uses(t) and self.has(f"{t}.annual.all.trend") and len(self.findings) < 5:
                a = f"{t}.annual.all"
                self.finding(w.say(f"The {NAME[t].lower()} was {{d:abs}} {{d:higher|lower|different}} in {{cfg:new}} than in {{cfg:base}}; " + ("no trend is detected" if self.b.strength(f"{a}.trend") == "none" else "it {t:rose|fell|did not change} by {t:abs} ({p:p})") + ".",
                                   tags=["heat"], d=f"{a}.change", t=f"{a}.trend", p=f"{a}.trend_p"), topic="heat" if "heat" not in {f["topic"] for f in self.findings} else "heat2", stem=a)
        for k in ("TX90p", "HWF", "TXge35", "TN90p", "TXx", "WSDI"):
            a = f"{k}.annual.all"
            if self.uses(k) and self.has(f"{a}.trend") and len(self.findings) < 6 and not any(f.get("stem", "").startswith(("TX", "TN", "HW", "WS")) for f in self.findings):
                self.finding(w.say(f"{NAME[k]}: {{n}} on average in {{cfg:new}} and {{r}} in the reference period; " + ("no trend is detected over {cfg:trend} ({p:p})" if self.b.strength(f"{a}.trend") == "none" else "the trend over {cfg:trend} is {t} ({p:p})") + " ({tab:extremes}).", tags=["heat"], n=f"{a}.recent", r=f"{a}.ref", t=f"{a}.trend", p=f"{a}.trend_p"), topic="heat", stem=a)
        for z, name, _ in getattr(self.b, "onset_zones", [])[:1] if self.uses("onset") else []:
            r = f"onset.zone{z}"
            if self.has(f"{r}.onset_ref", f"{r}.onset_recent"):
                self.finding(w.say(f"The main rains of the zone {name} started on {{b}} on average in {{cfg:new}}, compared with {{a}} in the reference period. The difference was not tested ({{tab:onset}}).", tags=["season"], a=f"{r}.onset_ref", b=f"{r}.onset_recent"), topic="season")
        if self.uses("THI79") and self.has("THI79.annual.all.trend"):
            a = "THI79.annual.all"
            flat = self.b.strength(f"{a}.trend") == "none"
            self.finding(w.say("Dairy cattle, goats and pigs face high heat stress on {n} a year on average over the area in {cfg:new}, compared with {r} in the reference period; " + ("no trend is detected ({p:p})" if flat else "the number {t:rose|fell|did not change} by {t:abs} ({p:p})") + ". Native breeds stand more heat than the limit assumes ({tab:species}).", tags=["livestock"], n=f"{a}.recent", r=f"{a}.ref", t=f"{a}.trend", p=f"{a}.trend_p"), topic="livestock", stem=a)
            others = [q for q in self.p.main[1:] if self.has(f"THI79.annual.{q}.recent")]
            if len(others) > 1:
                hi = max(others, key=lambda q: ev.v(f"THI79.annual.{q}.recent"))
                self.finding(w.say("Among the regions, {x:place} has the most days of high heat stress for dairy cattle, goats and pigs: {x} a year, compared with {r} in the reference period.", tags=["livestock"], x=f"THI79.annual.{hi}.recent", r=f"THI79.annual.{hi}.ref"), topic="livestock_place")
        if self.uses("return_levels") and "Rx1day" in getattr(self.b, "level_keys", []):
            self.finding(w.say("A wettest day of {b} is reached on average once in twenty years in a grid cell ({cfg:conf90} interval {lo:num} to {hi:num}). This is not design rainfall ({tab:levels}).", tags=["levels"], b="levels.Rx1day.all.y20", lo="levels.Rx1day.all.y20_low", hi="levels.Rx1day.all.y20_high"), topic="levels")
        if not self.findings:                        # indices only
            for k in self.s["indicators"]:
                a = f"{k}.annual.all"
                if k != "rainfall_cv" and self.has(f"{a}.trend") and len(self.findings) < 5:
                    self.finding(w.say(f"{NAME[k]}: {{n}} in {{cfg:new}} and {{r}} in the reference period; " + ("no trend is detected over {cfg:trend} ({p:p})." if self.b.strength(f"{a}.trend") == "none" else "{t} over {cfg:trend} ({p:p})."), n=f"{a}.recent", r=f"{a}.ref", t=f"{a}.trend", p=f"{a}.trend_p"), topic="index", stem=a)
        if not self.findings:
            self.finding(self.answer(), topic="scope")

        first = {"drought": ("drought", "spei"), "agricultural": ("season",), "extremes": ("extremes", "levels"), "temperature": ("heat",), "livestock": ("livestock", "livestock_place")}.get(self.s.get("template"), ())
        self.findings.sort(key=lambda q: first.index(q["topic"]) if q["topic"] in first else len(first))

    def answer(self):
        """The direct answer to the central question, from the tests only."""
        b, w = self.b, self.w
        kind = self.s.get("template")
        if kind == "drought" and self.has("drought.all.recent", "drought.all.ref"):
            t, k = f"In {{cfg:new}}, {{n}} of the months over {self.where} were in drought by rainfall alone (SPI-12 of {{cfg:m1}} or lower), compared with {{r}} in the reference period.", dict(n="drought.all.recent", r="drought.all.ref")
            if self.has("drought.all.longest", "drought.all.recovery"):
                t, k = t + " The longest event of a cell lasted {l} on average, and recovery from the lowest value took {c}.", k | dict(l="drought.all.longest", c="drought.all.recovery")
            if self.uses("SPEI12") and self.has("SPEI12.annual.all.trend"):
                t += " With evaporation counted as well (SPEI-12), " + ("no trend is detected." if b.strength("SPEI12.annual.all.trend") == "none" else "conditions became {s:wetter|drier|neither wetter nor drier} over {cfg:trend}.")
                k["s"] = "SPEI12.annual.all.trend"
            return w.say(t + " The evidence comes from gridded data, not from records of single weather stations.", "answer", **k)
        if kind == "livestock" and self.has("THI79.annual.all.trend"):
            r = dict(a="THI79.annual.all.recent", b="THI79.annual.all.ref", t="THI79.annual.all.trend")
            t = f"Over {self.where}, high heat stress for dairy cattle, goats and pigs occurs on {{a}} a year on average in {{cfg:new}}, compared with {{b}} in {{cfg:base}}"
            t += ", and no trend is detected." if b.strength(r["t"]) == "none" else ", and the number {t:rises|falls|does not change} over {cfg:trend}."
            if self.has("THI82.annual.all.recent"):
                t, r["c"] = t + " For beef cattle, whose limit is higher, there are {c} a year.", "THI82.annual.all.recent"
            return w.say(t + " The limits are general ones; native breeds and animals with shade and water suffer less.", "answer", **r)
        means = ""
        if kind in ("climatology", "country_profile") and self.has("rainfall.annual.all.ref", "tmean.annual.all.ref"):
            means = f"In {{cfg:base}}, {self.where} had {{mr}} of rain a year and a mean temperature of {{mt}} on average. "
        hot = next((k for k in ("tmean", "tmax", "tmin") if self.uses(k) and self.has(f"{k}.annual.all.trend")), None)
        if not self.uses("rainfall") and hot and kind != "trend":
            t = f"{hot}.annual.all.trend"
            return w.say(f"{NAME[hot]} over {self.where} " + ("shows no trend that can be separated from year-to-year variation." if b.strength(t) == "none" else "{t:increased|decreased|did not change} over {cfg:trend}, by {t:abs}.")
                         + " The evidence comes from reanalysis data, not from records of single weather stations.", "answer", t=t)
        if not self.uses("rainfall") or kind in ("climatology", "trend", "country_profile", "agricultural", "hydroclimate", "extremes", "risk_evidence", "livestock", "climate_change"):
            low = lambda keys: (lambda n: n[0] if len(n) == 1 else ", ".join(n[:-1]) + " and " + n[-1])([NAME[k][0].lower() + NAME[k][1:] for k in keys])
            tested = [k for k in self.s["indicators"] if self.has(f"{k}.annual.all.trend") and k not in ("SPI12", "rainfall_cv")]
            up = [k for k in tested if b.strength(f"{k}.annual.all.trend") != "none"]
            flat = [k for k in tested if k not in up]
            if tested:
                return w.say(means + (f"Over {self.where}, a trend over {{cfg:trend}} is detected for {low(up)}. " if up else "")
                             + (f"No trend that can be separated from year-to-year variation is found for {low(flat)}." if flat else "")
                             + " The evidence comes from gridded data, not from records of single weather stations.", "answer", **(dict(mr="rainfall.annual.all.ref", mt="tmean.annual.all.ref") if means else {}))
            return w.say(f"This report describes {low(self.s['indicators'])} over {self.where}. It compares {{cfg:new}} with {{cfg:base}}.", "scope")
        s = b.strength("rainfall.annual.all.trend")
        up, down = self.strongest("rainfall.annual", 1), self.strongest("rainfall.annual", -1)
        names = lambda q: " and ".join(self.ev.results[f"{x}.trend"].place_name for x in q[:3]) if len(q) < 3 else ", ".join(self.ev.results[f"{x}.trend"].place_name for x in q[:3])
        if self.many and (up or down):
            t = "Rainfall has changed in parts of " + self.where + (" rather than across all of it" if s == "none" else "") + ". "
            t += (f"Annual rainfall increased in {names(up)}" if up else "No region shows a detected increase") + (f" and decreased in {names(down)}" if down else ", and no region shows a detected decrease") + ". "
        elif s == "none":
            t = "Annual rainfall over " + self.where + " shows no trend that can be separated from year-to-year variation. "
        else:
            t = "Annual rainfall over " + self.where + " {t:increased|decreased|did not change} over {cfg:trend}. "
        if self.boxes_text() == "congo":
            t += "The increase in the Sahel is confirmed by rain-gauge data. The size of the decrease is uncertain: much of it lies in the Congo Basin, where few gauges report."
        else:
            t += "The evidence comes from one satellite and gauge product and has the limits described in this report."
        return w.say(t, "answer", t="rainfall.annual.all.trend")

    def boxes_text(self):
        k = {x[0] for x in getattr(self.b, "boxes", [])}
        if {"box_congo_basin", "box_sahel"} <= k:
            g = lambda n: self.ev.v(f"gauges.{n}")
            if g("box_sahel.gpcc") > 0 and g("box_sahel.gpcc_p") < 0.05 and abs(g("box_congo_basin.gpcc")) < 0.75 * abs(g("box_congo_basin.chirps")):
                return "congo"
        return ""

    # -------------------------------------------------------- the report
    def write(self) -> list[dict]:
        w, s, ev = self.w, self.s, self.ev
        credit = self.credit()
        if s.get("template") == "bulletin":
            return self.bulletin(credit)
        if s.get("form"):
            return descriptive.write(self)
        self.summarise()
        self.head("Executive summary")
        self.para(self.answer())
        rows, base, new = [], s["baseline"], s["comparison"]
        for k in s["indicators"]:
            if k in ("dry_spells", "onset", "return_levels", "SPI12", "SPEI12", "drought_scales") or not self.has(f"{k}.annual.all.ref"):
                continue
            r = f"{k}.annual.all"
            rows.append([SHORT[k] if k != "rainfall" else "Annual rainfall", stats.unit_text(ev.results[f"{r}.ref"].unit) if k != "rainfall_cv" else "% of mean", ("r", f"{r}.ref"), ("r", f"{r}.recent"), ("r", f"{r}.change"),
                         ("r", f"{r}.trend") if k != "rainfall_cv" else "–", {"firm": "yes", "weak": "yes, sensitive to start", "none": "no"}[self.b.strength(f"{r}.trend")] if k != "rainfall_cv" else "–", ("r", f"{r}.ref", "num")])
            rows[-1][-1] = f"{ev.results[f'{r}.ref'].coverage_pct:.0f}"
        if self.uses("SPI12") and self.has("drought.all.ref"):
            rows.append(["Months in drought (SPI-12 ≤ −1)", "% of months", ("r", "drought.all.ref"), ("r", "drought.all.recent"), ("r", "drought.all.change"), "–", "–", f"{ev.results['drought.all.ref'].coverage_pct:.0f}"])
        self.table("key", f"Key statistics for {self.where}", ["Indicator", "Unit", f"{base[0]}–{base[1]}", f"{new[0]}–{new[1]}", "Change", "Trend per decade", "Trend detected", "Area covered, %"], rows,
                   "Area-weighted means. Changes are calculated from unrounded values, so they can differ from the difference of the rounded means; changes of values in % are percentage points. Trend: Sen’s slope over {cfg:trend}. “Detected” allows for {cfg:tests} tests at a false discovery rate of {cfg:fdr}. "
                   "Area covered: share of the land with a valid value" + ("; dry areas below {cfg:arid} of rain a year are left out of drought and variability." if self.s["subject"] != "temperature" else "."))
        self.para(self.limitation())
        self.para(self.implication_line())
        self.head("Key findings")
        self.bullets(self.findings, True)
        if self.brief:
            self.rain_figures(credit)
            if not self.uses("rainfall"):
                self.heat_figures(credit)
            self.onset_part(credit)
            self.levels_part(credit)
            self.exposure_part()
            self.gap_box()
            self.implications()
            self.conclusions()
            self.references()
            return self.number()
        self.context()
        self.study_area()
        self.data()
        self.methodology()
        self.climatology(credit)
        if self.uses("rainfall_cv"):
            self.variability(credit)
        self.extremes(credit)
        self.trends(credit)
        self.validation()
        self.confidence()
        if self.many and self.uses("rainfall"):
            self.head("Regional and country comparisons")
            self.places_text()
        self.exposure_part()
        self.sectors()
        self.implications()
        self.limitations()
        self.conclusions()
        self.references()
        if s["include_annex"]:
            self.annexes()
        return self.number()

    def credit(self, only=None):
        names = [captions.SOURCES[k] for k in dict.fromkeys(v["source"] for n, v in self.b.inventory.items() if only is None or n in only)]
        return {"data": "Data: " + "; ".join(f"{n['name']} (doi:{n['doi']})" for n in names) + ".", "map": f"Boundaries: UN Geospatial. Lakes: Natural Earth.{regions.credit(self.s['region_id'])} Projection: Africa Albers Equal Area Conic. {DISCLAIMER}"}

    def limitation(self):
        w = self.w
        if self.boxes_text() == "congo":
            return w.say("Main limitation: in the Congo Basin, CHIRPS shows a trend of {a}, but the gauge-only GPCC data show {b}, and {c} when gaps are filled with station normals. The drying there is not established.", "limitation",
                         a="gauges.box_congo_basin.chirps", b="gauges.box_congo_basin.gpcc", c="gauges.box_congo_basin.infilled")
        if any(v["source"] == "CHIRPS" for v in self.b.inventory.values()):
            return w.say("Main limitation: the results rest on one rainfall product. No comparison with weather stations was made for this report, and satellite data are missing for all or part of {cfg:infilled}.", "limitation")
        if self.s["template"] == "livestock":
            return w.say("Main limitation: the daily mean temperature is estimated from the highest and lowest value, so the days of heat stress are probably too many in humid places. The results were not compared with weather stations for this report.", "limitation")
        return w.say("Main limitation: the results rest on reanalysis data and were not compared with weather stations for this report.", "limitation")

    def implication_line(self):
        t = {f["topic"] for f in self.findings}
        if "drought" in t and self.many:
            return self.w.say("Implication: averages for the whole area hide opposite regional changes, so water and agriculture planning should use the regional results and check them against national station records.", "implication")
        return self.w.say("Implication: planning should allow for the full range of year-to-year variation shown here, and use national station records before changing design values or thresholds.", "implication")

    def context(self):
        w, s = self.w, self.s
        self.head("Introduction and objectives")
        ann = "annual totals" + (f" and the seasons {seasons_text(s['seasons'])}" if len(s["seasons"]) > 1 else "")
        q = s["question"].rstrip()
        self.blocks.append({"type": "quote", "text": f"Central question: {q}"})
        self.para(w.say(f"The report covers {self.where}. It describes mean conditions in the reference period {{cfg:base}}, compares them with {{cfg:new}}, and tests trends over {{cfg:trend}}. Rainfall is examined for {ann}.", "scope") if self.uses("rainfall") else w.say(f"The report covers {self.where}. It compares {{cfg:new}} with the reference period {{cfg:base}} and tests trends over {{cfg:trend}}.", "scope"),
                  w.say("Results for regions are area-weighted means. A trend of a regional mean and the share of land with a significant local trend answer different questions, so both are given and named.", "method"))
        if "DJF" in s["seasons"]:
            self.para(w.say("The season December–February is named after the year of its January and February, so its first complete season ends in the second year of the record. December belongs to both October–December and December–February, so the seasons can not be added up to a year." if "OND" in s["seasons"] else
                            "The season December–February is named after the year of its January and February, so its first complete season ends in the second year of the record.", "method"))
        if s["region_id"] == "africa":
            self.para(w.say("Regions are the five subregions of the United Nations Economic Commission for Africa. They follow country membership, not climate: the Democratic Republic of the Congo belongs to Eastern Africa, and Mauritania and Sudan to North Africa. Western Sahara belongs to no subregion; it is part of the results for Africa only.", "scope"))

    def study_area(self):
        w, b = self.w, self.b
        self.head("Study area")
        self.para(w.say(self.where[0].upper() + self.where[1:] + " covers {a} in the map data of the United Nations, including lakes. Area means in this report refer to this area.", "scope", a="place.all.area"))
        if getattr(b, "zone_rows", []):
            self.para(w.say("Rainfall seasons follow the zones in {tab:area}. The months are fixed for each zone and are used for results inside the rainy season.", "scope"))
            self.table("area", "Rainfall zones of the area", ["Zone", "Share of the area, %", "Main rainy season", "Second rainy season"], [[n, ("r", f"place.zone{z}.share"), m, q] for z, n, m, q in b.zone_rows], "Zones with less than one percent of the area are left out. Zones are defined by country and rainfall cycle for this project, not by an official source.")

    def methodology(self):
        w, s = self.w, self.s
        self.head("Methodology")
        self.para(w.say("The mean of {cfg:new} is compared with the reference period {cfg:base}. Trends over {cfg:trend} are Sen’s slopes {cite:sen} with a Mann–Kendall test {cite:mann} corrected for autocorrelation {cite:hamed}.", "method"),
                  w.say("A trend is called detected when it passes the test after allowing for the number of tests {cite:bh}, and firm when it also holds from {cfg:check_start} on.", "method"),
                  w.say("Means of areas are weighted by the exact overlap of grid cells with the area. Results are withheld where less than {cfg:cover} of the eligible area has data." + (" Definitions of all indicators and the details of the tests are in the annex." if s["include_annex"] else ""), "method"))

    def climatology(self, credit):
        w, s, ev = self.w, self.s, self.ev
        temps = [t for t in VARIABILITY[1:] if self.uses(t) and self.has(f"{t}.annual.all.ref")]
        if not (self.uses("rainfall") or temps or self.uses("onset")):
            return
        self.head("Climatology")
        if self.uses("rainfall"):
            self.head("Mean rainfall", 2)
            self.rain_means(credit)
        if self.uses("rainfall") and self.has(*(f"cycle.ref.m{k}" for k in range(1, 13))):
            self.head("Rainfall over the year", 2)
            wet, dry = (f(range(1, 13), key=lambda k: ev.v(f"cycle.ref.m{k}")) for f in (max, min))
            self.para(w.say(f"In the reference period, {MONTHS[wet - 1]} was the wettest month with {{a}} on average over the area, and {MONTHS[dry - 1]} the driest with {{b}} ({{fig:cycle}}). An average over a large area mixes places with different seasons.", a=f"cycle.ref.m{wet}", b=f"cycle.ref.m{dry}"))
            self.figure("cycle", "Mean rainfall of each month in {cfg:base} and {cfg:new}, area mean.", f"Bar chart of the mean monthly rainfall over {self.where} in two periods.", credit, kind="cycle")
            if s["profile"] == "technical":
                self.table("cycle", "Mean monthly rainfall", ["Month", "Ref., mm", "Recent, mm"], [[MONTHS[k - 1], ("r", f"cycle.ref.m{k}"), ("r", f"cycle.recent.m{k}")] for k in range(1, 13)], "Reference {cfg:base}, recent {cfg:new}. Differences of single months were not tested.")
        if temps:
            self.head("Mean temperature", 2)
            for t in temps:
                self.para(w.say(f"The {NAME[t].lower()} over " + self.where + " was {r} in {cfg:base} and {n} in {cfg:new}, a change of {d}.", r=f"{t}.annual.all.ref", n=f"{t}.annual.all.recent", d=f"{t}.annual.all.change"))
        self.onset_part(credit)

    def onset_part(self, credit):
        w, ev, zones = self.w, self.ev, getattr(self.b, "onset_zones", [])
        if not (self.uses("onset") and zones):
            return
        self.head("Start and end of the rainy season", 1 if self.brief else 2)
        self.para(w.say("The season starts on the first wet day from which {cfg:on_days} days bring at least {cfg:on_mm} and no {cfg:on_dry} dry days in a row follow within {cfg:on_look} days {cite:sivakumar}. It ends when a soil store of at most {cfg:store} is empty. The thresholds are the same everywhere and are not those of a crop or a national service.", "method"))
        for z, name, _ in zones[:4]:
            r = f"onset.zone{z}"
            if self.has(f"{r}.onset_ref", f"{r}.onset_recent"):
                t = f"{name}: the main rains started on {{b}} on average in {{cfg:new}}, compared with {{a}} in the reference period"
                k = dict(a=f"{r}.onset_ref", b=f"{r}.onset_recent")
                if self.has(f"{r}.length_recent", f"{r}.length_change"):
                    t += ", and lasted {l}, {c:abs} {c:longer|shorter|different} than before"
                    k |= dict(l=f"{r}.length_recent", c=f"{r}.length_change")
                self.para(w.say(t + ".", **k))
        self.para(w.say("Dates are area means and hide local differences. The changes were not tested; the maps of this analysis give a test for each cell. Daily amounts in CHIRPS are {cfg:daily} totals divided over days, so dates are uncertain by several days.", "limitation"))
        x = lambda z, *q: [("r", f"onset.zone{z}.{i}") for i in q]
        self.table("onset", "Start, end and length of the main rainy season", ["Rainfall zone", "Start, ref.", "Start, recent", "End, ref.", "End, recent", "Length, ref., days", "Length, recent, days", "False starts, % of seasons", "No start, % of seasons"],
                   [[n, *x(z, "onset_ref", "onset_recent", "cessation_ref", "cessation_recent", "length_ref", "length_recent", "false_onset", "no_onset")] for z, n, m in zones],
                   "Reference {cfg:base}, recent {cfg:new}. n/a: fewer than half of the cells of the zone have a date in two thirds of the seasons. False start: enough rain, followed by a long dry spell. The length is the mean of the yearly lengths, so it can differ from the days between the two mean dates.")
        if not self.brief:
            self.figure("onset", "Mean start of the main rainy season in {cfg:new} and change in its length since {cfg:base}. Hatched areas, where present, have no main rainy season in the fixed months or too few seasons with a date.", f"Two maps of {self.where}: mean start of the rains, and change in the length of the season.", credit, kind="maps", panels=[["onset", "onset", None], ["onset", "length_change", None]])

    def levels_part(self, credit):
        w, keys = self.w, getattr(self.b, "level_keys", [])
        if not (self.uses("return_levels") and keys):
            return
        self.head("Rare events", 1 if self.brief else 2)
        self.para(w.say("A return level is reached or passed on average once in the given number of years. It was estimated in every cell with a generalised extreme value distribution {cite:hosking} and then averaged over the area; it is not the level of the area mean, and not a forecast.", "method"))
        for k in keys:
            q = f"levels.{k}.all"
            self.para(w.say(("The wettest day of the year reaches {a} once in two years and {b} once in twenty years on average over the cells" if k == "Rx1day" else "The hottest day of the year reaches {a} once in two years and {b} once in twenty years on average over the cells, in the climate of {cfg:end}")
                            + " ({cfg:conf90} interval of the second value {lo:num} to {hi:num}).", a=f"{q}.y2", b=f"{q}.y20", lo=f"{q}.y20_low", hi=f"{q}.y20_high"))
        self.para(w.say("CHIRPS smooths heavy rain in space, so these levels are lower than those of rain gauges and must not be used as design rainfall.", "limitation") if "Rx1day" in keys else None)
        self.table("levels", "Return levels", ["Index", "Region", "Unit", "2 years", "10 years", "20 years", "90 % interval, 20 years", "50 years"],
                   [[SHORT[k], self.p.names[q], stats.unit_text(self.ev.results[f"levels.{k}.{q}.y2"].unit), *(("r", f"levels.{k}.{q}.y{n}") for n in (2, 10, 20)), self.interval(f"levels.{k}.{q}", "y20"), ("r", f"levels.{k}.{q}.y50")] for k in keys for q in (self.p.main if len(self.p.main) < 8 else self.p.main[:1])],
                   "Area means of the levels of single cells, fitted to {cfg:trend}. Temperatures were first moved along their trend to {cfg:end}; rainfall was not.")
        if not self.brief:
            self.figure("levels", "Values reached or passed on average once in twenty years.", f"Maps of {self.where} with the value of the yearly extremes that is reached once in twenty years.", credit, kind="maps", panels=[[f"levels_{k}", "level_20", None] for k in keys])

    def exposure_part(self):
        w, s, rows = self.w, self.s, getattr(self.b, "exposure_rows", [])
        if s.get("template") != "risk_evidence":
            return
        self.head("Exposure and vulnerability")
        if rows:
            self.para(w.say("The figures in {tab:exposure} were supplied with the request and come from the sources named there. They were not checked. They stand next to the hazard results and were not combined with them: this report gives no risk index and no ranking of risk.", "scope"))
            self.table("exposure", "Exposure and vulnerability data supplied for this report", ["Place", "Indicator", "Value", "Unit", "Year", "Source"], [[q["place"], q["indicator"], ("r", i), q["unit"], q["year"], q["source"]] for i, q in rows], "Not produced by the climate tools. Check definitions and years before joining these figures with the hazard results.")
        else:
            self.para(w.say("No exposure or vulnerability data were supplied. This report gives evidence on hazards only, and is not a risk assessment: risk also depends on who and what is exposed, and how vulnerable they are.", "limitation"))

    def data(self):
        w, s, ev, b = self.w, self.s, self.ev, self.b
        self.head("Data sources and quality")
        name = {"pr": ("Rainfall", "mm/day"), "tasmax": ("Daily maximum temperature", "°C"), "tasmin": ("Daily minimum temperature", "°C"), "tas": ("Mean temperature", "°C"), "tdew": ("Dew point", "°C"), "swvl": ("Soil moisture", "%"), "vp": ("Vapour pressure", "hPa")}
        cite = {"CHIRPS": "chirps", "AgERA5": "agera5", "ERA5": "era5"}
        rows = [[name[n][0], f"{captions.SOURCES[v['source']]['name']} [{w.cite(cite[v['source']])}]", "monthly" if n in ("tas", "tdew", "swvl") else "daily", v["years"], f"{RES}°", f"{v['missing_pct']:.2f}"] for n, v in b.inventory.items()]
        self.table("data", "Data used", ["Variable", "Product", "Time step", "Years", "Grid", "Missing on land, %"], rows, "All yearly files passed the checks for missing, repeated or unordered days, units, plausible values, grid and constant land cells. Missing on land: values without data in the worst year, including coastal cells.")
        cov = []
        for k in s["indicators"]:
            r = ev.results.get(f"{k}.annual.all.ref")
            if r is None:
                continue
            t = ev.results.get(f"{k}.annual.all.trend")
            cov.append([SHORT[k], r.period, str(r.n), ev.results[f"{k}.annual.all.recent"].period, str(ev.results[f"{k}.annual.all.recent"].n), t.period if t else "–", f"{r.coverage_pct:.1f}", f"{r.eligible_coverage_pct:.1f}"])
        self.table("coverage", f"Years and area behind the annual results for {self.where}", ["Indicator", "Reference", "n", "Recent", "n", "Trend", "Area covered, %", "Eligible area covered, %"], cov,
                   "n: years used. Eligible area: land to which the definition applies" + (", for example at least {cfg:arid} of rain a year for SPI-12" if s["subject"] != "temperature" else "") + ". Results are withheld where less than {cfg:cover} of the eligible area has data.")
        self.gap_box()

    def gap_box(self):
        """What is missing, withheld or weak. Every report has it, also a brief."""
        w, s, ev, b = self.w, self.s, self.ev, self.b
        gaps = [w.say(f"Not available: {NAME[g['indicator']]}" + (f", {SEASON_NAME[g['season']]}" if g["season"] else "") + (". There are no data for these years on this computer." if "is missing for" in g["reason"] else ". The reason is given in the validation file of this report."), "gap") for g in ev.gaps]
        held = {}
        for g in ev.withheld:
            held.setdefault(g["place"], set()).add(g["indicator"])
        if held:
            who = sorted(self.p.names[k] for k in held if k != "all")
            few = "area below the coverage limit of {cfg:cover}, or a definition that does not apply there"
            gaps.append(w.say(f"Withheld for some or all indicators: {', '.join(who)}. Reason: {few}." if who else f"Withheld for {self.where}: {', '.join(SHORT[i] for i in sorted(held['all']))}. Reason: {few}.", "gap"))
        if any(v["source"] == "CHIRPS" for v in b.inventory.values()):
            gaps.append(w.say("Satellite data are missing for all or part of {cfg:infilled}; CHIRPS uses ERA5 rainfall there." + ("" if s.get("template") == "bulletin" or s.get("form") else " Trends are therefore repeated from {cfg:check_start}."), "gap"))
            if s["region_id"] in ("africa", "cod", "sro_central", "sro_eastern"):
                gaps.append(w.say("The number of rain gauges used by CHIRPS in the Congo Basin has fallen to a small fraction since {cfg:gauges_from}.", "gap"))
        gaps.append(w.say("No comparison with national weather station records was made.", "gap"))
        if any(v["source"] == "CHIRPS" for v in b.inventory.values()) and any(self.uses(k) for k in ("CDD", "Rx5day", "R95p", "dry_spells")):
            gaps.append(w.say("Daily amounts in CHIRPS are {cfg:daily} totals divided over the days with ERA5 timing. Dry spells and heavy-rain figures are less certain than monthly or annual totals.", "gap"))
        self.box("Coverage and gaps", gaps, "warning")

    def rain_figures(self, credit):
        s = self.s
        if not self.uses("rainfall"):
            return
        self.figure("trend", f"Annual rainfall, {self.where}: change from {{cfg:base}} to {{cfg:new}} and trend over {{cfg:trend}}. Dots mark significant trends, one dot for each block of cells one degree wide that has at least one significant cell; a dot does not mean that the whole block is significant.",
                    f"Two maps of {self.where}. Left: relative change in mean annual rainfall between the two periods. Right: trend in annual rainfall with dots where it is significant.", credit, kind="maps",
                    panels=[["rainfall.annual", "change_pct", None], ["rainfall.annual", "slope_per_decade", None]])
        self.figure("series", f"Annual rainfall as a difference from the {{cfg:base}} mean, in % of that mean. The grey band marks the reference period. A line is drawn only where a trend is detected.",
                    "Bar charts of yearly rainfall differences for " + self.where + (" and its regions" if self.many else "") + ".", credit, kind="series", stem="rainfall.annual", places=self.p.main[:6])

    def rain_means(self, credit):
        w, s, ev, p = self.w, self.s, self.ev, self.p
        a = "rainfall.annual.all"
        if self.has(f"{a}.ref"):
            self.para(w.say("Mean annual rainfall over " + self.where + " was {r} in {cfg:base} and {n} in {cfg:new}. The change of {d} ({pct}) equals {sd:abs} of the yearly values, which is "
                            + ("small" if abs(ev.v(f"{a}.change_sd")) < 0.5 else "moderate" if abs(ev.v(f"{a}.change_sd")) < 1 else "large") + " compared with normal year-to-year variation. The comparison covers " + ("nearly all" if ev.results[f"{a}.ref"].coverage_pct > 99 else "most") + " of the land area ({fig:means}).",
                            r=f"{a}.ref", n=f"{a}.recent", d=f"{a}.change", pct=f"{a}.change_pct", sd=f"{a}.change_sd"))
        self.figure("means", f"Mean annual rainfall over {self.where} in the reference period and in {{cfg:new}}, on one scale.", f"Two maps of {self.where} with mean annual rainfall in the two periods, on the same colour scale.", credit, kind="maps",
                    panels=[["rainfall.annual", "mean", None], ["rainfall.annual", "mean_recent", None]], shared=True)
        if self.has(f"{a}.change_pct") and abs(ev.v(f"{a}.change_pct")) < 10:
            self.para(w.say("The two maps look alike because the change is small next to the differences between dry and wet areas. {fig:trend} shows the change itself.", "interpretation"))

    def trends(self, credit):
        w, s, ev = self.w, self.s, self.ev
        temps = [t for t in VARIABILITY[1:] if self.uses(t) and self.has(f"{t}.annual.all.ref")]
        if not (self.uses("rainfall") or temps):
            return
        self.head("Trends and period comparisons")
        if self.uses("rainfall"):
            self.rain_trends(credit)
        for t in temps:
            self.temperature(t, credit)

    def rain_trends(self, credit):
        w, s, ev = self.w, self.s, self.ev
        a = "rainfall.annual.all"
        self.head("Annual rainfall", 2)
        self.para(self.trend_sentence(a, "Mean annual rainfall over " + self.where))
        if self.has(f"{a}.area_up"):
            self.para(w.say(("All land was tested. Rainfall" if ev.v(f"{a}.area_tested") > 99.9 else "Of the land area, {t} was tested; the rest is too dry or has no data. Within the tested area, rainfall") + (" increased significantly on {u} and decreased significantly on {d} of the tested area" if ev.v(f"{a}.area_up") >= 0.05 and ev.v(f"{a}.area_down") >= 0.05 else " increased significantly on {u} of the tested area and decreased significantly nowhere" if ev.v(f"{a}.area_up") >= 0.05 else " decreased significantly on {d} of the tested area and increased significantly nowhere" if ev.v(f"{a}.area_down") >= 0.05 else " changed significantly nowhere") + "; {n} shows no detected trend.", t=f"{a}.area_tested", u=f"{a}.area_up", d=f"{a}.area_down", n=f"{a}.area_none"))
        self.rain_figures(credit)
        if len(s["seasons"]) > 1:
            self.seasons(credit)

    def places_text(self):
        w, ev, p = self.w, self.ev, self.p
        up, down = self.strongest("rainfall.annual", 1, need=("firm", "weak")), self.strongest("rainfall.annual", -1, need=("firm", "weak"))
        for hit in [*up[:2], *down[:2]]:
            self.para(self.trend_sentence(hit, f"In {the(ev.results[f'{hit}.trend'].place_name)}, annual rainfall"))
        x = "rainfall.annual.sro_eastern_without_cod"
        if self.has(f"{x}.trend") and any(h.endswith("sro_eastern") for h in down):
            self.para(w.say("This depends on one country. Without the Democratic Republic of the Congo, the trend in Eastern Africa is {t} ({p:p}); in the Democratic Republic of the Congo alone it is {c} ({cp:p}).", "evidence", t=f"{x}.trend", p=f"{x}.trend_p", c="rainfall.annual.cod.trend", cp="rainfall.annual.cod.trend_p"))
        quiet = [p.names[q] for q in p.main[1:] if self.has(f"rainfall.annual.{q}.trend") and self.b.strength(f"rainfall.annual.{q}.trend") == "none"]
        if quiet:
            self.para(w.say(f"No trend is detected in the regional mean of {', '.join(quiet[:-1]) + ' and ' + quiet[-1] if len(quiet) > 1 else quiet[0]}. A regional mean can hide opposite local changes, which {{tab:places}} shows as areas." if len(quiet) < 8 else "In the other places no trend is detected in the mean ({tab:places})."))
        rows = []
        for q in p.main:
            r = f"rainfall.annual.{q}"
            if f"{r}.ref" in ev.results:
                rows.append([p.names[q], ("r", f"{r}.ref"), ("r", f"{r}.recent"), ("r", f"{r}.change_pct"), ("r", f"{r}.trend"), self.interval(r), ("r", f"{r}.trend_p"), self.word(r), ("r", f"{r}.area_tested"), ("r", f"{r}.area_up"), ("r", f"{r}.area_down")])
        self.table("places", "Annual rainfall by region", ["Region", "Ref. mean, mm", "Recent mean, mm", "Change, %", "Trend, mm/decade", "95 % interval", "p", "Detected", "Area tested, %", "Wetter, % of tested", "Drier, % of tested"], rows,
                   "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}. Trend, interval and p belong to the regional mean. Areas come from the tests of single grid cells: tested area as a share of the land, wetter and drier as shares of the tested area. "
                   "“Sensitive” means that the trend is detected in the full period but not confirmed from {cfg:check_start} on.")

    def interval(self, r, what="trend"):
        a, b = self.ev.results.get(f"{r}.{what}_low"), self.ev.results.get(f"{r}.{what}_high")
        return f"{a.display} to {b.display}" if a and a.value is not None else stats.MISSING

    def word(self, r):
        return {"firm": "yes", "weak": "sensitive", "none": "no"}[self.b.strength(f"{r}.trend")] if self.has(f"{r}.trend") else stats.MISSING

    def seasons(self, credit):
        w, s, ev, p = self.w, self.s, self.ev, self.p
        self.head("Seasonal rainfall", 2)
        sea = [q for q in s["seasons"] if q != "annual"]
        hits = [(q, at) for q in sea for sign in (1, -1) for at in self.strongest(f"rainfall.{q}", sign, need=("firm",))]
        hits.sort(key=lambda x: -abs(ev.v(f"{x[1]}.trend_pct")))
        if hits:
            for q, at in hits[:3]:
                self.para(self.trend_sentence(at, f"{SEASON_NAME[q]} rainfall in {the(ev.results[f'{at}.trend'].place_name)}"))
        else:
            self.para(w.say("No seasonal trend of a regional mean is detected that also holds from {cfg:check_start} on."))
        quiet = [q for q in sea if self.has(f"rainfall.{q}.all.area_up") and ev.v(f"rainfall.{q}.all.area_up") + ev.v(f"rainfall.{q}.all.area_down") < 0.5]
        if quiet:
            self.para(w.say(f"In {seasons_text(quiet)} almost no tested land shows a significant trend. This is not proof that nothing changed: seasonal rainfall varies strongly from year to year, which makes small changes hard to detect.", "interpretation"))
        rows = []
        for q in sea:
            for k in p.main if len(p.main) < 8 else p.main[:1]:
                r = f"rainfall.{q}.{k}"
                if f"{r}.ref" in ev.results:
                    rows.append([short(q), p.names[k], ("r", f"{r}.ref"), ("r", f"{r}.recent"), ("r", f"{r}.change"), ("r", f"{r}.trend"), self.interval(r), self.word(r), ("r", f"{r}.area_up"), ("r", f"{r}.area_down")])
        self.table("seasons_t", "Seasonal rainfall", ["Season", "Region", "Ref. mean, mm", "Recent mean, mm", "Change, mm", "Trend, mm/decade", "95 % interval", "Detected", "Wetter, % of tested", "Drier, % of tested"], rows, "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}; “sensitive” means that the trend is not confirmed from {cfg:check_start} on. Wetter and drier: area with a significant trend, as a share of the area tested." if self.many else "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}. Wetter and drier: area with a significant trend, as a share of the area tested.")
        self.figure("seasons", "Trend in seasonal rainfall over {cfg:trend}, on one scale. Dots mark significant trends as in {fig:trend}. The season December–February starts one year later." if "DJF" in sea else "Trend in seasonal rainfall over {cfg:trend}, on one scale. Dots mark significant trends as in {fig:trend}.",
                    f"Small maps of {self.where} with the rainfall trend of each season on one colour scale.", credit, kind="maps", panels=[[f"rainfall.{q}", "slope_per_decade", None] for q in sea], shared=True)
        if len(rows) <= 14 and rows:                    # a short table fits below the maps; a long one fills the page before them
            self.blocks[-2:] = self.blocks[:-3:-1]

    def variability(self, credit):
        w, s, ev, p = self.w, self.s, self.ev, self.p
        a = "rainfall_cv.annual.all"
        if not self.has(f"{a}.ref"):
            return
        self.head("Year-to-year variability")
        self.para(w.say("On average, annual rainfall in a grid cell varied by {r} of its mean in the reference period and by {n} in {cfg:new}, a difference of {d}. A significant increase is found on {u} and a significant decrease on {k} of the tested area.", r=f"{a}.ref", n=f"{a}.recent", d=f"{a}.change", u=f"{a}.area_up", k=f"{a}.area_down") if ev.v(f"{a}.area_up") + ev.v(f"{a}.area_down") > 0 else
                  w.say("On average, annual rainfall in a grid cell varied by {r} of its mean in the reference period and by {n} in {cfg:new}, a difference of {d}. No grid cell shows a significant change.", r=f"{a}.ref", n=f"{a}.recent", d=f"{a}.change"),
                  w.say("The recent period is shorter than the reference period, and variation estimated from few years is uncertain, so a change needs to be large to be detected.", "interpretation"))
        self.figure("cv", "Year-to-year variability of annual rainfall in the reference period (coefficient of variation) and its change in {cfg:new}. Hatched areas, where present, have less than {cfg:arid} of rain a year.", f"Two maps of {self.where}: the coefficient of variation of annual rainfall, and its change.", credit, kind="maps",
                    panels=[["rainfall.annual", "cv", None], ["rainfall.annual", "cv_change", None]])
        rows = [[p.names[q], *(("r", f"rainfall_cv.annual.{q}.{x}") for x in ("ref", "recent", "change", "area_up", "area_down")), f"{ev.results[f'rainfall_cv.annual.{q}.ref'].coverage_pct:.0f}"] for q in p.main if f"rainfall_cv.annual.{q}.ref" in ev.results]
        self.table("cv", "Year-to-year variability of annual rainfall", ["Region", "Ref., % of mean", "Recent, % of mean", "Change, percentage points", "More variable, % of tested", "Less variable, % of tested", "Area covered, %"], rows,
                   "Area mean of the coefficient of variation of each cell. Significance: permutation test for each cell, false discovery rate {cfg:fdr}.")

    def temperature(self, t, credit):
        w, ev, p = self.w, self.ev, self.p
        a = f"{t}.annual.all"
        if not self.has(f"{a}.ref"):
            return
        self.head(NAME[t], 2)
        self.para(w.say("A significant warming trend is found on " + ("{u} and a significant cooling trend on {k} of the tested area." if ev.v(f"{a}.area_down") >= 0.05 else "{u} of the tested area, and a significant cooling trend nowhere."), u=f"{a}.area_up", k=f"{a}.area_down") if self.has(f"{a}.area_up", f"{a}.area_down") else None, self.trend_sentence(a, f"The {NAME[t].lower()} over " + self.where))
        self.figure(t, f"{NAME[t]}: mean in the reference period and trend over {{cfg:trend}}.", f"Two maps of {self.where}: mean and trend.", credit, kind="maps", panels=[[f"{t}.annual", "mean", None], [f"{t}.annual", "slope_per_decade", None]])
        rows = [[SEASON_NAME[q].capitalize() if q == "annual" else SEASON_NAME[q], p.names[k], *(("r", f"{t}.{q}.{k}.{x}") for x in ("ref", "recent", "change", "sd", "trend")), self.interval(f"{t}.{q}.{k}"), self.word(f"{t}.{q}.{k}")] for q in self.s["seasons"] for k in (p.main if len(p.main) < 8 else p.main[:1]) if f"{t}.{q}.{k}.ref" in ev.results]
        self.table(f"{t}_t", NAME[t], ["Season", "Region", "Ref. mean, °C", "Recent mean, °C", "Change, °C", "Year-to-year SD, °C", "Trend, °C/decade", "95 % interval", "Detected"], rows, "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}. SD: standard deviation of the yearly values in the reference period.")

    def extremes(self, credit):
        w, s, ev, p, b = self.w, self.s, self.ev, self.p, self.b
        kind = lambda *c: [k for k in s["indicators"] if k in registry.annual() and registry.get(k).category in c and self.uses(k) and f"{k}.annual.all.ref" in ev.results]
        wet, dry = kind("rainfall_extremes"), kind("persistence")
        hot = kind("temperature_extremes", "heat_and_cold_spells", "temperature_variability", "human_heat", "compound")
        farm = kind("livestock_heat")
        other = kind("agricultural_climate", "water_balance") + [k for k in ("SPEI12",) if self.uses(k)]
        zones = getattr(b, "zones", []) if self.uses("dry_spells") else []
        if not (wet or dry or hot or other or farm or zones or self.uses("SPI12") or self.uses("return_levels")):
            return
        self.head("Climate extremes" if not other else "Extremes and water balance")
        if wet:
            self.head("Heavy rain", 2)
            for k in ("R95p", "Rx5day", "PRCPTOT"):
                if k in wet:
                    self.para(self.trend_sentence(f"{k}.annual.all", {"R95p": "Rain on very wet days", "Rx5day": "The rainfall of the wettest five days of the year", "PRCPTOT": "Rain on all wet days"}[k] + " over " + self.where))
            if {"R95p", "Rx5day"} <= set(wet) and b.strength("R95p.annual.all.trend") != b.strength("Rx5day.annual.all.trend"):
                self.para(w.say("The two heavy-rain measures do not agree. Rain on very wet days counts how much of the year’s rain falls on days above a fixed local limit. The wettest five days measure one event a year. More frequent wet days above the limit can raise the first without raising the second. "
                                "A change in how daily amounts were estimated over time could have the same effect, and this report can not separate the two.", "interpretation"))
            for k in ("R95p", "Rx5day"):
                if k in wet and self.many:
                    hit = self.strongest(f"{k}.annual", 1) + self.strongest(f"{k}.annual", -1)
                    if hit:
                        names = ", ".join(f"{ev.results[f'{h}.trend'].place_name} ({{h{i}}})" for i, h in enumerate(hit[:4]))
                        self.para(w.say(f"Regional trends in {NAME[k][0].lower() + NAME[k][1:]} that also hold from {{cfg:check_start}} on: {names}.", **{f"h{i}": f"{h}.trend" for i, h in enumerate(hit[:4])}))
        both = [k for k in ("Rx5day", "CDD") if k in wet + dry]
        if both:
            self.figure("extremes", " and ".join({"Rx5day": "Mean rainfall of the wettest five days of the year", "CDD": "mean longest dry spell of the year" if len(both) > 1 else "Mean longest dry spell of the year"}[k] for k in both) + ", {cfg:new}." + (" Dry spells continue across the end of the year." if "CDD" in both else ""),
                        f"Maps of {self.where} with the mean of {' and '.join(NAME[k].lower() for k in both)}.", credit, kind="maps", panels=[[k, k, s["comparison"]] for k in both])
        if "CDD" in dry:
            self.head("Longest dry spell of the year", 2)
            self.para(self.trend_sentence("CDD.annual.all", "The longest dry spell of the year over " + self.where))
            if self.many and (hit := self.strongest("CDD.annual", 1, need=("firm", "weak"), by="trend") + self.strongest("CDD.annual", -1, need=("firm", "weak"), by="trend")):
                for h in hit[:2]:
                    self.para(self.trend_sentence(h, f"In {the(ev.results[f'{h}.trend'].place_name)}, the longest dry spell"))
            self.para(w.say("In most of the continent this measure describes the length of the dry season, not breaks in the rains." if s["region_id"] == "africa" else "Where the year has a long dry season, this measure describes its length, not breaks in the rains.", "interpretation"))
        for title, keys in (("Heat and cold", hot), ("Growing conditions and water balance", other)):
            if keys:
                self.head(title, 2)
                for k in keys[:6]:
                    if k != "SPEI12":
                        self.para(self.trend_sentence(f"{k}.annual.all", f"The indicator “{NAME[k]}”, averaged over {self.where},"))
                if title.startswith("Heat"):
                    self.heat_figures(credit)
                elif {"PET", "WB"} & set(keys):
                    self.para(w.say("Evaporative demand comes from daily temperatures only (Hargreaves formula); changes in wind, humidity and radiation are not included.", "limitation"))
                    self.figure("water", "Potential evapotranspiration and rainfall minus potential evapotranspiration, mean of {cfg:new}.", f"Maps of {self.where} with the evaporative demand and the water balance.", credit, kind="maps", panels=[[k, k, s["comparison"]] for k in ("PET", "WB") if k in keys])
        rows = []
        for k in wet + dry + hot + other + [q for q in farm if q in ("THI79", "THI79L", "THIx")]:
            for q in p.main if len(p.main) < 8 and not self.brief else p.main[:1]:
                r = f"{k}.annual.{q}"
                if f"{r}.ref" in ev.results:
                    rows.append([SHORT[k], p.names[q], stats.unit_text(ev.results[f"{r}.ref"].unit), ("r", f"{r}.ref"), ("r", f"{r}.recent"), ("r", f"{r}.change"), ("r", f"{r}.trend"), self.interval(r), ("r", f"{r}.trend_p"), self.word(r)])
        if self.many and len(p.main) < 8:
            self.figure("forest", "Trends over {cfg:trend} with {cfg:conf} intervals, relative to the reference mean. Filled marks: trend detected. Open marks: not detected. An interval can lie on one side of zero although no trend is detected, because the test allows for the number of comparisons.", "Chart of trends with confidence intervals for " + ", ".join(SHORT[k] for k in (["rainfall"] if self.uses("rainfall") else []) + [q for q in wet if q in ("R95p", "Rx5day", "PRCPTOT")]) + " in each region.",
                        credit, kind="forest", stems=(["rainfall.annual"] if self.uses("rainfall") else []) + [f"{q}.annual" for q in ("R95p", "Rx5day") if q in wet])
        self.table("extremes", "Indices of heavy rain and dry spells" if not hot + other + farm else "Annual indices", ["Index", "Region", "Unit", "Ref. mean", "Recent mean", "Change", "Trend per decade", "95 % interval", "p", "Detected"], rows, "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}, of the area mean of yearly values. Definitions are in the annex." if s["include_annex"] else "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}, of the area mean of yearly values.")
        if zones:
            self.head("Dry spells inside the rainy season", 2)
            self.para(w.say("Breaks in the rains matter more for rainfed crops than the length of the dry season. They are counted inside fixed months for each rainfall zone ({tab:zones}).", "scope"))
            hit = sorted([(z, n) for z, n, _ in zones if b.strength(f"dry_spells.zone{z}.trend") != "none"], key=lambda q: -abs(ev.v(f"dry_spells.zone{q[0]}.trend")))
            for z, n in hit[:3]:
                self.para(self.trend_sentence(f"dry_spells.zone{z}", f"{n}: the longest dry spell of the main rains"))
            if not hit:
                self.para(w.say("No trend is detected in any zone."))
            elif len(hit) < len(zones):
                self.para(w.say("No trend is detected in the other zones."))
            self.table("zones", "Longest dry spell in the main rainy season", ["Rainfall zone", "Months", "Ref., days", "Recent, days", "Change, days", "Trend, days/decade", "95 % interval", "p", "Detected"],
                       [[n, m, *(("r", f"dry_spells.zone{z}.{x}") for x in ("ref", "recent", "change", "trend")), self.interval(f"dry_spells.zone{z}"), ("r", f"dry_spells.zone{z}.trend_p"), self.word(f"dry_spells.zone{z}")] for z, n, m in zones],
                       "Area means of the cells in the zone where the months are a rainy season. Zones with less than one percent of the area are left out.")
            self.figure("spells", "Longest dry spell in the main rainy season: change from {cfg:base} to {cfg:new}, and trend over {cfg:trend}. Hatched areas, where present, have no main rainy season in the fixed months or less than {cfg:month_limit} of rain in them. Values can jump at zone borders, because the months change there.",
                        f"Two maps of {self.where}: change and trend of the longest dry spell in the main rainy season.", credit, kind="maps", panels=[["dry_spells", "longest_change", None], ["dry_spells", "longest_slope_per_decade", None]])
        self.levels_part(credit)
        if farm:
            self.livestock(credit, farm)
        if self.uses("SPI12"):
            self.drought(credit)
        if getattr(b, "scales", []):
            self.drought_scales(credit)

    def livestock(self, credit, farm):
        """Days of heat stress by species. The limits are those of livestock.py."""
        w, ev = self.w, self.ev
        self.head("Heat stress of livestock", 2)
        self.para(w.say("Heat stress is judged by the temperature-humidity index of the day (THI), from the temperature and humidity of the whole day {cite:thom}. The daily mean temperature is the middle of the highest and the lowest value. Every species has its own limits {cite:thornton}, shown in {tab:species}. Indices made for people are not used.", "method"))
        for k in [k for k in ("THI79", "THI72", "THI82", "THI79L") if k in farm]:
            self.para(self.trend_sentence(f"{k}.annual.all", f"The indicator “{NAME[k]}”, averaged over {self.where},"))
        rows = []
        for name, limits in livestock.LIMITS.items():
            for level, limit in zip(livestock.LEVELS, limits):
                k = livestock.index_of(limit)
                if k in farm:
                    r = f"{k}.annual.all"
                    rows.append([name, level, str(limit), *(("r", f"{r}.{x}") for x in ("ref", "recent", "change", "trend")), self.word(r)])
        self.table("species", "Days of heat stress by species, mean over the area", ["Animals", "Level from", "THI from", "Ref., days/year", "Recent, days/year", "Change, days", "Trend, days/decade", "Detected"], rows,
                   "Reference {cfg:base}, recent {cfg:new}, trend {cfg:trend}. Each level includes the higher ones. Animals with the same limit have the same numbers. Limits after Thornton and others. Levels without a calculated index are left out.")
        have = [k for k in ("THI79", "THI72", "THI84", "THI79L") if k in farm and k in self.b.maps][:2]
        if have:
            self.figure("farm", " and ".join(NAME[k] for k in have) + ", mean of {cfg:new}.", f"Maps of {self.where} with days of heat stress of livestock.", credit, kind="maps", panels=[[k, k, self.s["comparison"]] for k in have])
        if self.many:
            self.table("farm_p", "Days of high heat stress by region", ["Region", *(x for k in ("THI79", "THI82") if k in farm for x in (f"{'Dairy cattle, goats, pigs' if k == 'THI79' else 'Beef cattle'}, ref.", "Recent", "Change"))],
                       [[self.p.names[q], *(("r", f"{k}.annual.{q}.{x}") for k in ("THI79", "THI82") if k in farm for x in ("ref", "recent", "change"))] for q in self.p.main], "Days a year, area means. Reference {cfg:base}, recent {cfg:new}.")
        self.box("How to read these days", [
            w.say("The limits are general ones for a species. Breed matters: native tropical breeds stand more heat than the temperate breeds behind most studies, so for them these days overstate the stress.", "limitation"),
            w.say("Shade, water, housing, feeding times, coat and habituation also decide how much an animal suffers. They are not included.", "limitation"),
            w.say("The daily mean temperature is estimated from the highest and lowest value. In humid places this is often warmer than the true mean, so the number of days is probably too high there. Use the days to compare places and periods, not as exact counts.", "limitation"),
            w.say("The index has no wind and no sunshine, and the mean of a day hides the hottest hours and cool nights.", "limitation"),
            w.say(f"No limits were found for {livestock.NOT_COVERED}. They are not assessed.", "limitation"),
            w.say("These are days with a hazard, averaged over land. They are not numbers of animals, deaths or lost milk.", "limitation")], "note")

    def drought_scales(self, credit):
        """The same question for several timescales, because drought of one month and of two years are different things."""
        w, ev, b = self.w, self.ev, self.b
        ok = [(i, n) for i, n in b.scales if self.has(f"scales.{i}{n}.all.change", f"scales.{i}{n}.all.recent")]
        if not ok:
            return
        self.head("Drought over several timescales", 2)
        at = lambda q: f"scales.{q[0]}{q[1]}.all"
        rain = [q for q in ok if q[0] == "SPI"]
        self.para(w.say("Drought of one to three months dries the soil and hurts crops and pasture. Over six to twelve months it reaches rivers and reservoirs, and over two years groundwater and large lakes. One timescale can not stand for all ({tab:scales}).", "scope"))
        if len(rain) > 1:
            ups = sum(ev.v(f"{at(q)}.change") > 0 for q in rain)
            hi = max(rain, key=lambda q: ev.v(f"{at(q)}.change"))
            lo = min(rain, key=lambda q: ev.v(f"{at(q)}.change"))
            months = {1: "one month", 3: "three months", 6: "six months", 12: "twelve months", 24: "twenty-four months"}
            t = "By rainfall alone, the share of months in drought " + ("rose at every timescale" if ups == len(rain) else "did not rise at any timescale" if not ups else "rose at some timescales and not at others")
            self.para(w.say(t + f": the change lies between {{a}} over {months[lo[1]]} and {{b}} over {months[hi[1]]}. The differences between the periods were not tested.", a=f"{at(lo)}.change", b=f"{at(hi)}.change"))
        if ("SPI", 12) in ok and ("SPEI", 12) in ok:
            self.para(w.say("With evaporation counted as well, the change over twelve months is {e}, compared with {r} by rainfall alone.", e="scales.SPEI12.all.change", r="scales.SPI12.all.change"))
        self.table("scales", f"Months in drought by timescale, {self.where}", ["Index", "Months added up", "Ref., % of months", "Recent, % of months", "Change, points", "Severe, %", "Extreme, %", "Longest event, months"],
                   [[i, str(n), *(("r", f"{at((i, n))}.{x}") for x in ("ref", "recent", "change", "severe", "extreme", "longest"))] for i, n in ok],
                   "SPI: rainfall. SPEI: rainfall minus evapotranspiration (Hargreaves formula). In drought: index of {cfg:m1} or lower; severe {cfg:m15}, extreme {cfg:m2}. Severe, extreme and longest event: {cfg:new}. Reference {cfg:base}, recent {cfg:new}.")
        if self.many:
            self.table("scales_p", "Change of the months in drought by region and timescale", ["Region", *(f"{i}-{n}" for i, n in ok)], [[self.p.names[q], *(("r", f"scales.{i}{n}.{q}.change") for i, n in ok)] for q in self.p.main], "Percentage points, {cfg:new} minus {cfg:base}.")
        two = [k for k in ("SPI3_drought", "SPI24_drought") if k in b.maps]
        self.figure("scales", "Change of the share of months in drought from {cfg:base} to {cfg:new}, for rainfall of three months (left) and of two years (right). The differences were not tested.", f"Two maps of {self.where}: change of the months in drought for a short and a long timescale.", credit, kind="maps", panels=[[k, "change_pct_months_le_1", None] for k in two])

    def heat_figures(self, credit):
        have = [k for k in ("TX90p", "HWF", "TXge35", "TXx", "TN90p", "WSDI") if self.uses(k) and k in self.b.maps][:2]
        if have:
            self.figure("heat", " and ".join(NAME[k] for k in have) + ", mean of {cfg:new}.", f"Maps of {self.where}: " + " and ".join(NAME[k][0].lower() + NAME[k][1:] for k in have) + ".", credit, kind="maps", panels=[[k, k, self.s["comparison"]] for k in have])

    def drought(self, credit):
        w, s, ev, p = self.w, self.s, self.ev, self.p
        if not self.has("drought.all.ref"):
            return
        self.head("Drought", 2)
        self.para(w.say("Drought is measured with the SPI-12, which compares each 12-month rainfall total with the same months of the reference period. A month counts as drought at {cfg:m1} or lower {cite:mckee,wmo}. About one month in six is expected below this limit in the reference period by definition.", "method"),
                  w.say("In {cfg:new}, {n} of the months were in drought, compared with {r} in the reference period. Severe drought ({cfg:m15} or lower) took {v} and extreme drought ({cfg:m2} or lower) {x} of the months; these shares are part of the first one, not additions to it.", n="drought.all.recent", r="drought.all.ref", v="drought.all.severe", x="drought.all.extreme"))
        others = [q for q in p.main[1:] if self.has(f"drought.{q}.change")]
        up, down = ([q for q in sorted(others, key=lambda q: -sg * ev.v(f"drought.{q}.change")) if sg * ev.v(f"drought.{q}.change") >= 3][:3] for sg in (1, -1))
        for hit, word in ((up, "more"), (down, "less")):
            if hit:
                t = ", ".join(f"{{n{i}:place}} (from {{r{i}}} to {{n{i}}})" for i in range(len(hit)))
                self.para(w.say(f"Months in drought were {word} frequent than in the reference period in {t}.", **{f"n{i}": f"drought.{q}.recent" for i, q in enumerate(hit)}, **{f"r{i}": f"drought.{q}.ref" for i, q in enumerate(hit)}))
        self.para(w.say("Drought events are counted separately. An event starts when SPI-12 falls below {cfg:zero}, has to reach {cfg:m1}, and ends when SPI-12 is {cfg:zero} or more. A cell had {e} on average in {cfg:new}, and the longest event of a cell lasted {l} on average.", e="drought.all.events", l="drought.all.longest"),
                  w.say("Neighbouring 12-month totals share most of their months, so the monthly values are not independent, and the difference between the periods was not tested.", "limitation"))
        self.figure("drought", "Share of months in drought (SPI-12 of {cfg:m1} or lower) in {cfg:new}, and its change from the reference period. Hatched areas, where present, have less than {cfg:arid} of rain a year.", f"Two maps of {self.where}: share of months in drought, and its change.", credit, kind="maps",
                    panels=[["drought", "pct_months_le_1", None], ["drought", "change_pct_months_le_1", None]])
        if self.has("SPI12_area.annual.all.peak"):
            self.para(w.say("At the end of {cfg:end}, {l} of the area with enough rain was in drought. The largest share of the record was {k}, in {k:period} ({fig:area}).", l="SPI12_area.annual.all.last", k="SPI12_area.annual.all.peak"))
            self.figure("area", "Area with a December SPI-12 of {cfg:m1} or lower, in % of the area with at least {cfg:arid} of rain a year. The value describes the rainfall of January to December. The grey band marks the reference period.", "Bar charts of the area in drought at the end of each year.", credit, kind="area", stem="SPI12_area.annual", places=p.main[:6])
        rows = [[p.names[q], *(("r", f"drought.{q}.{x}") for x in ("ref", "recent", "change", "severe", "extreme")), f"{ev.results[f'drought.{q}.ref'].coverage_pct:.0f}"] for q in p.main if f"drought.{q}.ref" in ev.results]
        self.table("drought", "Drought frequency from monthly SPI-12", ["Region", "Ref., % of months", "Recent, % of months", "Change, percentage points", "Severe, % of months", "Extreme, % of months", "Area covered, %"], rows,
                   "Reference: {cfg:months_ref} months, because the first 12-month total ends in December of the first year. Recent: {cfg:months} months. Severe and extreme are part of the recent share. Area with less than {cfg:arid} of rain a year is not covered.")
        if self.has("drought.all.recovery"):
            self.para(w.say("From the lowest SPI-12 of an event to its end, recovery took {r} on average. Events that had not ended by {cfg:end} are not included, so this value can be too low.", r="drought.all.recovery"))
        self.table("events", "Duration, severity and recovery of drought events", ["Region", "Events per cell", "Longest event, months", "Severity of the worst event", "Recovery, months"], [[p.names[q], *(("r", f"drought.{q}.{x}") for x in ("events", "longest", "worst", "recovery"))] for q in p.main if f"drought.{q}.events" in ev.results],
                   "Events with a drought month in {cfg:new}, counted with their whole length; means over the cells of the region. Severity: sum of SPI-12 below zero over the months of the event. Recovery: months from the lowest value to the first month at zero or above, over the events that ended.")

    def validation(self):
        w, ev, b = self.w, self.ev, self.b
        self.head("Cross-dataset validation")
        if not getattr(b, "boxes", []):
            self.para(w.say("No comparison with a second data set or with station records is stored for this area, so the results rest on the products named above. Comparisons made for other parts of Africa do not answer the question for this area.", "limitation"))
        else:
            self.para(w.say("CHIRPS combines satellite data and rain gauges {cite:chirps}. GPCC uses rain gauges only {cite:gpcc}. The two share some gauges, so they are not fully independent. A stored comparison for {x:period} shows where they agree ({tab:gauges}).", "method", x=f"gauges.{b.boxes[0][0]}.chirps"))
            for key, name, _ in b.boxes:
                g = f"gauges.{key}"
                k = dict(a=f"{g}.chirps", b=f"{g}.gpcc", c=f"{g}.infilled", r=f"{g}.corr")
                sig = lambda q: ev.v(f"{g}.{q}_p") < 0.05
                same = ev.v(f"{g}.chirps") * ev.v(f"{g}.gpcc") > 0
                ratio = ev.v(f"{g}.gpcc") / ev.v(f"{g}.chirps")
                if sig("chirps") and sig("gpcc") and same and 0.75 <= ratio <= 1.33:
                    t = f"{name}: both data sets show a similar trend ({{a}} in CHIRPS, {{b}} in GPCC), and their yearly totals agree closely (correlation {{r:num}}). This trend is well supported."
                elif sig("chirps") and same:
                    t = f"{name}: the data sets agree on the direction but not on the size ({{a}} in CHIRPS, {{b}} in GPCC, {{c}} when gaps are filled with station normals; correlation {{r:num}}). The size of the trend is not established."
                else:
                    t = f"{name}: the data give no common trend ({{a}} in CHIRPS, {{b}} in GPCC; correlation {{r:num}})."
                self.para(w.say(t, "evidence", **k))
            self.table("gauges", "Annual rainfall trends in CHIRPS and in gauge-only data", ["Area", "CHIRPS, mm/decade", "p", "GPCC, mm/decade", "p", "GPCC, gaps filled, mm/decade", "p", "Correlation"],
                       [[ev.results[f"gauges.{k}.chirps"].place_name, *(x for t in ("chirps", "gpcc", "infilled") for x in (("r", f"gauges.{k}.{t}"), f"{ev.v(f'gauges.{k}.{t}_p'):.2f}" if ev.v(f"gauges.{k}.{t}_p") >= 0.005 else "<0.01")), ("r", f"gauges.{k}.corr")] for k, *_ in b.boxes],
                       "Boxes in degrees, one-degree grid. The areas are not the regions of {tab:places}." if self.many else "Boxes in degrees, one-degree grid.")

    def confidence(self):
        """How well each finding is supported, by fixed rules."""
        w, b, rows = self.w, self.b, []
        stems = {"rain": "rainfall.annual.all", "extremes": "R95p.annual.all", "dry": "CDD.annual.all"}
        checked = self.boxes_text() == "congo"
        word = {"firm": "trend detected, also from the later start year", "weak": "trend detected in the full period only", "none": "no trend detected"}
        for i, f in enumerate(self.findings):
            t = f["topic"]
            stem = f.get("stem") or stems.get(t)
            if t == "contrast":
                stat, data, c = "trends detected in regional means, also from the later start year", "one rainfall product; gauges support the Sahel, not the size in the Congo Basin" if checked else "one rainfall product, yearly totals", "medium"
            elif t in ("drought", "season"):
                stat, data, c = "difference of periods, not tested", "one rainfall product, monthly totals" if t == "drought" else "daily values of one rainfall product", "low"
            elif t == "cv":
                stat, data, c = "test in every cell", "one rainfall product, yearly totals", "medium"
            elif t == "levels":
                stat, data, c = "distribution fitted to few decades", "daily values of one product", "low"
            elif stem and self.has(f"{stem}.trend"):
                s = b.strength(f"{stem}.trend")
                k = stem.split(".")[0]
                daily = k in registry.annual() and "pr" in registry.get(k).required_variables
                stat, data = word[s], "daily values of one rainfall product" if daily else "one rainfall product and reanalysis temperature" if t == "spei" else "one reanalysis product" if k != "rainfall" else "one rainfall product, yearly totals"
                c = "low" if daily or s == "weak" else "medium"
            else:
                continue
            rows.append([f"Finding\u00a0{i + 1}", stat, data, c])
        if not rows:
            return
        self.head("Uncertainty and confidence")
        self.para(w.say("{tab:confidence} grades each key finding by fixed rules. No finding is graded high, because none was confirmed with national station records. A low grade does not mean that the finding is wrong, but that it needs confirmation before it is used for a decision.", "method"))
        self.table("confidence", "Support for the key findings", ["Finding", "Statistical evidence", "Data behind it", "Confidence"], rows, "Medium: a tested result from yearly means or totals. Low: a result from daily rainfall, a trend that depends on the start year, a fitted rare event or a difference that was not tested. The grades are rules of this program, not the judgement of an expert.")

    def limitations(self):
        w, s, ev, b = self.w, self.s, self.ev, self.b
        rain = any(v["source"] == "CHIRPS" for v in b.inventory.values())
        self.head("Limitations")
        items = []
        if rain:
            items.append(w.say("Changes in the data themselves: the mix of satellites and gauges in CHIRPS changed over time. Trends are repeated from {cfg:check_start} to test the influence of the earliest years, which does not remove later changes.", "limitation"))
        if any(self.uses(k) for k in ("R95p", "Rx5day", "CDD", "dry_spells")):
            items.append(w.say("Daily values: the timing of rain within {cfg:daily} periods comes from ERA5. Results on heavy rain and dry spells need confirmation from daily station records.", "limitation"))
        if self.uses("SPI12"):
            items.append(w.say("Drought index: SPI-12 uses rainfall only and does not include evaporation, soil moisture or water use. Values below {cfg:spi_low} can not be graded with {cfg:ref_years} reference years.", "limitation"))
        if self.uses("dry_spells"):
            items.append(w.say("Fixed seasons: the months of the rainy season do not move with early or late rains, and suit some border areas between zones badly, for example the north of the Democratic Republic of the Congo." if s["region_id"] in ("africa", "cod", "sro_central") else "Fixed seasons: the months of the rainy season do not move with early or late rains.", "limitation"))
        if self.uses("tmean") and (self.uses("tmax") or self.uses("tmin")):
            items.append(w.say("Two temperature sources: mean temperature comes from ERA5, maximum and minimum temperature from AgERA5. Their trends differ in some regions, so do not compare the trend of one with that of another.", "limitation"))
        items.append(w.say("Tests: a trend that is not detected may still exist. The tests describe the past record; they do not show causes and do not predict the future climate.", "limitation"))
        items.append(w.say("Period differences: the change between the two periods is reported as a size. It was not tested; the trend tests answer a different question.", "limitation"))
        self.bullets(items)

    def sectors(self):
        """Which findings matter for which sector. The words are fixed; nothing is said about impacts."""
        t, rows = {f["topic"]: f"Finding\u00a0{i + 1}" for i, f in enumerate(self.findings)}, []
        def add(sector, topics, why, lack):
            hit = sorted((t[k] for k in topics if k in t), key=lambda n: (len(n), n))
            if hit:
                rows.append([sector, ", ".join(hit), why, lack])
        add("Water resources", ("rain", "contrast", "drought", "spei", "cv"), "Yearly and multi-month rainfall feeds rivers, reservoirs and groundwater", "Streamflow, storage, water use")
        add("Agriculture and livestock", ("rain", "contrast", "dry", "season", "drought", "spei", "cv"), "Rainfed crops and pasture depend on the amount and timing of rain", "Crop calendars, soils, yields, pasture data")
        add("Disaster risk management", ("extremes", "drought", "spei", "levels", "heat"), "Frequency of hazards guides monitoring and preparedness", "Exposure, vulnerability, loss records")
        add("Infrastructure", ("extremes", "levels"), "Heavy rain is a load on roads, drainage and dams", "Daily and sub-daily gauge data")
        add("Livestock production", ("livestock",), "Heat lowers feed intake, milk, growth and fertility of animals", "Herd sizes and breeds, shade and water, milk and mortality records")
        add("Health", ("heat",), "Heat affects health and work outdoors", "Station temperature and humidity, health data")
        if rows:
            self.head("Sectoral implications")
            self.para(self.w.say("{tab:sectors} shows which findings are relevant for which sector. This report has no data on impacts, so it does not say how large effects in a sector were.", "scope"))
            self.table("sectors", "Findings by sector", ["Sector", "Findings", "Why they matter", "Data needed to assess effects"], rows, "Findings are numbered as in the key findings.")

    def implications(self):
        w, ev = self.w, self.ev
        t = {f["topic"]: f for f in self.findings}
        names = {f["claim"]: f"Finding\u00a0{i + 1}" for i, f in enumerate(self.findings)}
        rows, own = [], []
        add = lambda topic, action, who, need: topic in t and rows.append([names[t[topic]["claim"]], action, who, need])
        if self.many:
            add("contrast", "Use regional instead of area-wide averages when reviewing rainfall assumptions in water and agriculture plans", "National water and agriculture ministries, river basin organisations", "National station records, streamflow, crop calendars")
        else:
            add("rain", "Check rainfall assumptions in current water and agriculture plans against the recent mean and range", "National water and agriculture ministries", "National station records, streamflow, crop calendars")
        add("extremes", "Test the heavy-rain signal with daily and sub-daily gauge data before changing design rainfall or flood thresholds", "Meteorological services, road and drainage authorities", "Quality-controlled daily station data, flood records, exposure")
        rose = any(self.has(f"drought.{q}.change") and ev.v(f"drought.{q}.change") > 0 for q in self.p.main)
        add("drought", "Review drought monitoring and preparedness first where the share of months in drought rose" if rose and self.many else "Review drought monitoring and preparedness, as the share of months in drought rose" if rose else
            "Keep drought preparedness in place: the lower share of drought months was not tested and may not last", "Drought and disaster risk management agencies", "Soil moisture, reservoir levels, vulnerability and exposure data")
        add("dry", "Include the length of the dry season in water storage planning", "Water utilities, livestock services", "Reservoir and groundwater records")
        add("cv", "Plan for the present range of year-to-year rainfall; a change in variability is not shown", "Planning and finance ministries, insurers", "Longer station records")
        add("livestock", "Plan shade, water and working hours for animals first where days of high heat stress are frequent or rising, and test the limits with local breeds", "Livestock and veterinary services, producer organisations", "Breeds, housing, milk and mortality records, station humidity")
        add("heat", "Compare the warming with station records before setting heat thresholds", "Meteorological and health services", "Station temperature, health data")
        self.head("Evidence-based recommendations")
        self.para(w.say("These recommendations are options that follow from the findings; they were not tested for cost or effect. Climate data alone do not show losses, food insecurity or vulnerability.", "implication"))
        rows.sort(key=lambda q: q[0])
        self.table("actions", "Possible actions linked to the findings", ["Based on", "Possible action", "Who could act", "Evidence still needed"], rows, "Findings are numbered as in the key findings.")

    def conclusions(self):
        w, ev, b = self.w, self.ev, self.b
        self.head("Conclusions")
        self.para(self.answer())
        firm = [(abs(ev.v(f"{k}.change_sd")) if self.has(f"{k}.change_sd") else 0, k) for k in (x.removesuffix(".trend") for x in b.detected) if b.strength(f"{k}.trend") == "firm" and k.startswith("rainfall.annual") and k.split(".")[-1] in self.p.main]
        if self.boxes_text() == "congo":
            self.para(w.say("Best supported result: annual rainfall in the Sahel increased, with {a} in CHIRPS and {b} in gauge-only data over {a:period}.", "conclusion", a="gauges.box_sahel.chirps", b="gauges.box_sahel.gpcc"))
            self.para(w.say("Most important open question: how strong the drying of the Congo Basin really is. More gauge data from the region are needed to answer it.", "conclusion"))
        else:
            if firm:
                k = max(firm)[1]
                self.para(w.say("Best supported result: the trend in annual rainfall of {t} in {t:place}, which also holds from {cfg:check_start} on.", "conclusion", t=f"{k}.trend"))
            self.para(w.say("Most important open question: whether national station records confirm these results.", "conclusion"))

    def references(self):
        w = self.w
        if any(v["source"] == "CHIRPS" for v in self.b.inventory.values()):
            w.cite("chirps")
        for source, key in (("AgERA5", "agera5"), ("ERA5", "era5")):        # a brief has no table of data, but its sources belong here too
            if any(v["source"] == source for v in self.b.inventory.values()):
                w.cite(key)
        if self.s["template"] == "livestock":
            w.cite("thom")
            w.cite("thornton")
        if self.s["include_annex"] and not self.brief:
            for k in ("sen", "mann", "hamed", "bh", "wilks"):
                w.cite(k)
        else:
            for k in ("sen", "hamed", "bh"):
                w.cite(k)
        w.cite("un")
        self.head("References")
        self.blocks.append({"type": "refs"})
        self.after_refs = len(w.cited)

    def annexes(self):
        w, s, ev, p, b = self.w, self.s, self.ev, self.p, self.b
        self.head("Definitions and methods", annex=True)
        self.table("definitions", "Definitions of the indicators", ["Indicator", "Definition", "Unit"], [[SHORT[k], DEFINITION[k], "% of mean" if k == "rainfall_cv" else stats.unit_text(self.unit_of(k)) or "standard units"] for k in s["indicators"] if self.uses(k)], "Definitions follow the program code of the server.")
        self.bullets([
            w.say("Area means: sum of value times area of overlap between cell and region, divided by the sum of these areas, calculated from the exact shapes in an equal-area projection ({cfg:area_proj}). Only cells with a value in all years are used, so a change in coverage can not look like a change in climate.", "method"),
            w.say("Trend: Sen’s slope {cite:sen}, the median of all pairwise slopes, from the real years. Test: Mann–Kendall {cite:mann} with the correction of Hamed and Rao for autocorrelation {cite:hamed}, which may only widen the variance. The {cfg:conf} interval uses the same variance.", "method"),
            w.say("Many tests: Benjamini–Hochberg procedure {cite:bh} at a false discovery rate of {cfg:fdr}, a level suggested for spatially correlated fields {cite:wilks}. It is applied separately to the cells of each map" + (", to the {cfg:tests} regional trends of the main text, and to the {cfg:tests_annex} country trends of the annex." if b.family.get("annex") else " and to the {cfg:tests} regional trends of the main text."), "method"),
            w.say("A regional trend is called detected when it passes this test. It is called firm when it keeps its sign with a p-value below {cfg:p_check} from {cfg:check_start} on; otherwise the tables call it sensitive.", "method"),
            w.say("Rainfall trends of cells are tested where the reference mean is at least {cfg:arid} a year and {cfg:season_mm} in the season.", "method"),
            w.say("Maps: Africa Albers Equal Area Conic projection ({cfg:albers}), grid {cfg:grid}, no smoothing or interpolation. Significance dots are thinned after the tests; the areas in the tables use all cells.", "method")])
        if p.annex and self.uses("rainfall"):
            self.head("Countries", annex=True)
            rows = []
            for q in sorted((k for k in p.annex if len(k) == 3), key=lambda k: p.names[k]):
                r = f"rainfall.annual.{q}"
                if f"{r}.ref" in ev.results:
                    rows.append([p.names[q], ("r", f"{r}.ref"), ("r", f"{r}.recent"), ("r", f"{r}.change_pct"), ("r", f"{r}.trend"), self.interval(r), self.word(r), *([("r", f"drought.{q}.ref"), ("r", f"drought.{q}.recent")] if self.uses("SPI12") else []), f"{ev.results[f'{r}.ref'].eligible_coverage_pct:.0f}"])
            self.table("countries", "Annual rainfall" + (" and drought" if self.uses("SPI12") else "") + " by country", ["Country or area", "Ref. mean, mm", "Recent mean, mm", "Change, %", "Trend, mm/decade", "95 % interval", "Detected", *(["Drought, ref., % of months", "Drought, recent, % of months"] if self.uses("SPI12") else []), "Data coverage, %"], rows,
                       "n/a: withheld because too little of the area has data, or because the definition does not apply. Small islands are described by a few coastal cells. Many countries were tested; “detected” allows for this. Names and areas follow the United Nations map data.", wide=True)
        self.head("Checks and reproduction", annex=True)
        groups = {}
        for c in ev.checks:
            groups.setdefault(c["rule"].split(",")[0].replace("Input files of", "Input files:"), []).append(c)
        self.table("checks", "Checks of the input and the results", ["Check", "What must hold", "Cases", "Passed"], [[k, v[0]["expected"][0].upper() + v[0]["expected"][1:], str(len(v)), str(sum(c["status"] == "passed" for c in v))] for k, v in groups.items()],
                   "Checks of the text and of the three editions run after this page is made; their results are in validation.json.")
        if s["mode"] == "existing":
            more = any(x.get("used_as") == ADDED for x in ev.files.values())
            self.para(w.say("This report was made from result files chosen in the request. " + ("Other stored results were also needed; the file manifest.json names them as additional." if more else "No other results were used."), "method"))
        self.para(w.say("Every number in this report has a record in the file statistics.csv, with place, period, unit, number of years, coverage and source file. The files evidence.json, manifest.json and validation.json in the audit folder link each sentence to these records and list the input files, settings and versions.", "method"),
                  w.say("Tool version: {cfg:version}. To make the report again, run the command stored in manifest.json with the request saved next to it.", "method"))

    def unit_of(self, k) -> str:
        """Unit of an indicator. One without a known unit is an error, not a guess."""
        fixed = {"rainfall": "mm", "dry_spells": "days", "onset": "dates; length in days", "drought_scales": "% of months", "return_levels": "unit of the index", "SPI12": "1", "SPEI12": "1", **dict.fromkeys(("tmax", "tmin", "tmean"), "degC")}
        r = self.ev.results.get(f"{k}.annual.all.ref")
        return fixed[k] if k in fixed else r.unit if r else registry.get(k).units

    def bulletin(self, credit):
        w, s, ev, b = self.w, self.s, self.ev, self.b
        name = f"{MONTHS[int(s['month'][5:]) - 1]} {s['month'][:4]}"
        base = f"{s['baseline'][0]}–{s['baseline'][1]}"
        a, places = "month.all", getattr(b, "month_places", [])
        if "all" not in places:
            raise ValueError("Too little of the area has data for this month.")
        first = w.say("In {t:period}, " + self.where + " received {t} of rain on average, {d:abs} {d:more|less|different} than the normal of {n}" + (" ({p} of normal)" if self.has(f"{a}.pct") else "") + ". This is number {r:num} of {cfg:month_years} years, counted from the driest.", "answer", t=f"{a}.total", d=f"{a}.anomaly", n=f"{a}.normal", p=f"{a}.pct", r=f"{a}.rank")
        self.finding(first, topic="rain")
        if self.has(f"{a}.warm"):
            self.finding(w.say("The mean temperature of {x:period} was {x:abs} {x:above|below|equal to} normal.", x=f"{a}.warm"), topic="heat")
        if self.has(f"{a}.dry3"):
            self.finding(w.say("At the end of the month, {x} of the area with a value was in drought by the rainfall of three months (SPI-3 of {cfg:m1} or lower).", x=f"{a}.dry3"), topic="drought")
        self.head("Executive summary")
        self.bullets(self.findings, True)
        hits = [q for q in places[1:] if self.has(f"month.{q}.pct")]
        if len(hits) > 1:
            hi, lo = (f(hits, key=lambda q: ev.v(f"month.{q}.pct")) for f in (max, min))
            self.para(w.say("Relative to normal, {h:place} was the wettest region with {h} of normal rainfall, and {l:place} the driest with {l}.", h=f"month.{hi}.pct", l=f"month.{lo}.pct"))
        self.head("Rainfall and temperature" if self.has(f"{a}.warm") else "Rainfall")
        self.table("month", f"{name} by region", ["Region", "Rainfall, mm", "Normal, mm", "Difference, mm", "% of normal", "Rank from the driest", "Area with SPI-3 ≤ −1, %", *(["Temperature minus normal, °C"] if self.has(f"{a}.warm") else [])],
                   [[self.p.names[q], *(("r", f"month.{q}.{x}") for x in ("total", "normal", "anomaly", "pct", "rank", "dry3", *(["warm"] if self.has(f"{a}.warm") else [])))] for q in places], f"Normal: mean of the same month in {base}. Rank among {{cfg:month_years}} years. No percentage is given where the normal is below a few millimetres.")
        self.figure("month", f"Rainfall of {name} in percent of the {base} normal, and rainfall anomaly of the three months ending then (SPI-3). Hatched areas, where present, are usually dry at this time.", f"Two maps of {self.where}: rainfall in percent of normal, and SPI-3.", credit, kind="maps", panels=[["month", "percent_of_normal", None], ["month", "spi_3", None]])
        self.gap_box()
        self.head("Notes")
        self.bullets([*([] if self.has(f"{a}.warm") else [w.say("The temperature of the month is not included, because the data are not on this computer.", "limitation")]), w.say("The bulletin describes one month. It is not a forecast, and one month says nothing about a trend.", "limitation"), w.say("The latest months of CHIRPS and ERA5 can still change when the providers revise them.", "limitation")])
        w.cite("chirps")
        w.cite("mckee")
        if self.has(f"{a}.warm"):
            w.cite("era5")
        self.head("References")
        self.blocks.append({"type": "refs"})
        return self.number()

    # -------------------------------------------------------- numbering
    def number(self) -> list[dict]:
        from collections import Counter
        no, count = {}, Counter()
        for b in self.blocks:
            if b["type"] in ("table", "figure"):
                count[b["type"]] += 1
                b["number"] = count[b["type"]]
                no[("tab" if b["type"] == "table" else "fig", b["id"])] = f"{'Table' if b['type'] == 'table' else 'Figure'}\u00a0{b['number']}"

        def put(t):
            t = re.sub(r"\s*\(\{(?:fig|tab):([a-z_0-9]+)\}(?:, \{(?:fig|tab):([a-z_0-9]+)\})?\)", lambda m: self._cross(m, no), t)
            return re.sub(r"\{(fig|tab):([a-z_0-9]+)\}", lambda m: no.get((m[1], m[2]), "the tables"), t)
        for b in self.blocks:
            for k in ("text", "caption", "notes", "alt"):
                if k in b:
                    b[k] = put(b[k])
            for i in b.get("items", []):
                i["text"] = put(i["text"])
        for c in self.w.claims:
            c["text"] = put(c["text"])
        self.numbers = {f"{a}:{b}": t for (a, b), t in no.items()}
        for b in self.blocks:
            if b["type"] == "refs":
                b["items"] = [{"n": i + 1, "key": k, "text": REFS[k]["text"], "doi": REFS[k]["doi"]} for i, k in enumerate(self.w.cited)]
        return self.blocks

    @staticmethod
    def _cross(m, no):
        """A reference in brackets; a figure or table that is not in this profile is left out with its brackets."""
        keep = [no[(k, i)] for k, i in re.findall(r"\{(fig|tab):([a-z_0-9]+)\}", m[0]) if (k, i) in no]
        return f" ({', '.join(keep)})" if keep else ""
