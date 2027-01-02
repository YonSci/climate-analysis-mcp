"""What a report may ask for: options, their checks and the defaults that are recorded with every run."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ..drought import MONTHS
from .. import analysis, indices, rainy_season, regions, registry
from ..config import BASE, DATA, OUTPUTS, SEASONS

INDEX_KEYS = tuple(k for k in indices.INDICES if k != "CDDcal" and not registry.get(k).gaps)       # an index with empty years gives no area mean
VARIABILITY = ("rainfall", "tmax", "tmin", "tmean")
INDICATORS = ("rainfall", "rainfall_cv", "tmax", "tmin", "tmean", "dry_spells", "onset", "return_levels", "drought_scales", *INDEX_KEYS)
LEVELS_OF = ("Rx1day", "TXx")                       # the indices behind "return_levels"
TEMPLATES = yaml.safe_load(Path(__file__).with_name("templates.yaml").read_text(encoding="utf-8"))
FORMS = {k: t["form"] for k, t in TEMPLATES.items() if "form" in t}          # templates that describe a period and test nothing (descriptive.py)
SCALES = (("SPI", 1), ("SPI", 3), ("SPI", 6), ("SPI", 12), ("SPI", 24), ("SPEI", 3), ("SPEI", 12))          # of "drought_scales"
ALIASES = {"totalrainfall": "rainfall", "rain": "rainfall", "precipitation": "rainfall", "cv": "rainfall_cv", "rainfallvariability": "rainfall_cv",
           "wetdayrainfall": "PRCPTOT", "longestdryspell": "CDD", "maximumfivedayrainfall": "Rx5day", "drought": "SPI12", "spi": "SPI12", "verywetdays": "R95p",
           "rainyseasondryspells": "dry_spells"}
PROFILES = {"brief": ("rainfall", "rainfall_cv", "Rx5day", "CDD", "SPI12"),
            "assessment": ("rainfall", "rainfall_cv", "PRCPTOT", "CDD", "Rx5day", "R95p", "SPI12", "dry_spells"),
            "technical": ("rainfall", "rainfall_cv", "PRCPTOT", "R1mm", "SDII", "R20mm", "CDD", "Rx5day", "R95p", "R95pTOT", "SPI12", "dry_spells")}

HEAT = ("tmean", "tmax", "tmin", "TXx", "TXge35", "WSDI")
HEAT_PROFILES = {"brief": ("tmean", "TXge35"), "assessment": HEAT, "technical": HEAT}
TEXT = {        # subject: default title and question
    "rainfall": ("Rainfall variability, extremes and drought", "Where and when have rainfall patterns changed, how large are the changes, and how reliable is the evidence?"),
    "temperature": ("Temperature change and heat", "Where and when have temperatures changed, how large are the changes, and how reliable is the evidence?"),
    "both": ("Rainfall and temperature change", "Where and when have rainfall and temperature changed, how large are the changes, and how reliable is the evidence?")}


def subject_of(ind) -> str:
    """What the indicators are about, by the data they need."""
    wet = [k for k in ind if "pr" in variables(k)]
    dry = [k for k in ind if set(variables(k)) - {"pr"} and k not in ("SPEI12", "WB", "AI", "PET", "PETpm", "WBpm", "AIpm", "return_levels", "HDM", "drought_scales")]
    return "both" if wet and dry else "temperature" if dry else "rainfall"


def last_year(names, allow_partial: bool) -> int:
    """The last year on disk of the variables a report needs. An incomplete report does not wait for a variable without any data."""
    have = [n for n in names if analysis.years_on_disk(n)] if allow_partial else names
    return analysis.last_year(have or names)


class ReportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = Field(None, max_length=160)
    question: str | None = Field(None, max_length=400)
    mode: Literal["analyze", "existing"] = "analyze"
    results: list[str] | None = None                    # existing mode: result files below outputs/, or job ids
    region: str | None = None
    baseline: tuple[int, int] | None = None
    comparison: tuple[int, int] | None = None
    trend_period: tuple[int, int] | None = None
    seasons: list[str] | None = None
    indicators: list[str] | None = None
    subject: Literal["rainfall", "temperature", "both"] | None = None        # which standard indicators, when none are named
    template: Literal[tuple(TEMPLATES)] | None = None                       # a domain template: indicators, seasons, title and question
    month: str | None = Field(None, pattern=r"^\d{4}-(0[1-9]|1[0-2])$")      # bulletin only: the month, default the last on disk
    period: tuple[int, int] | None = None               # recent_conditions and period_comparison: first and last year of the period described
    reference: tuple[int, int] | None = None            # period_comparison only: first and last year of the period it is compared with
    dates: tuple[str, str] | None = None                # event only: first and last day, YYYY-MM-DD
    exposure: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]+$")         # risk_evidence only: name of a file data/exposure/NAME.csv
    audience: Literal["technical_and_policy", "technical", "policy"] = "technical_and_policy"
    profile: Literal["brief", "assessment", "technical"] = "assessment"
    formats: list[Literal["pdf", "html", "docx"]] = ["pdf", "html", "docx"]
    language: Literal["en"] = "en"
    allow_partial: bool = True
    map_style: Literal["publication"] = "publication"
    include_annex: bool = True
    min_coverage_pct: float = Field(80.0, ge=0, le=100)
    check_trend_start: int = 1985                       # trends are repeated from this year, because early CHIRPS years lack satellite data


EXPOSURE = ("place", "indicator", "value", "unit", "year", "source")


def exposure_file(name: str) -> Path:
    return DATA / "exposure" / f"{name}.csv"


def _key(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def indicator(name: str) -> str:
    known = {_key(k): k for k in INDICATORS}
    k = known.get(_key(name)) or ALIASES.get(_key(name))
    if not k:
        raise ValueError(f"Unknown indicator {name!r}. Use some of: {', '.join(INDICATORS)}.")
    return k


def season(name: str) -> str:
    k = {_key(s): s for s in ("annual", *SEASONS)}.get(_key(name))
    if not k:
        raise ValueError(f"Unknown season {name!r}. Use some of: annual, {', '.join(SEASONS)}.")
    return k


def variables(ind: str) -> list[str]:
    if ind in VARIABILITY:
        return [analysis.VARIABLES[ind]]
    if ind == "return_levels":
        return sorted(indices.required_variables(LEVELS_OF))
    if ind == "drought_scales":
        return ["pr", "tasmax", "tasmin"]
    return ["pr"] if ind in ("rainfall_cv", "dry_spells", "onset", "month") else sorted(indices.required_variables([ind]))


def _files_of(results) -> list:
    """Existing results as files. Job ids are read from the job store."""
    from .. import jobs
    out = []
    for x in results:
        if x.isalnum() and (jobs.JOBS / f"{x}.json").exists():
            j = jobs.status(x)
            if j["state"] != "finished" or "result" not in j:
                raise ValueError(f"Job {x} has no finished result (state: {j['state']}).")
            r = j["result"]
            found = [r["grid_file"]] if "grid_file" in r else [v["file"] for v in r.get("indices", {}).values()]
            if not found:
                raise ValueError(f"Job {x} ({j['kind']}) holds no result a report can use.")
            out += found
        else:
            out.append(x)
    files = []
    for x in out:
        f = (OUTPUTS / x).resolve()
        if OUTPUTS.resolve() not in f.parents or f.suffix != ".nc" or not f.is_file():
            raise ValueError(f"No such result: {x!r}. Give a .nc file below {OUTPUTS.name}/ as listed by list_available, or the id of a finished job.")
        files.append(f)
    return list(dict.fromkeys(files))


def _scope(files) -> dict:
    """Region, years, seasons and indicators of existing results; results that do not belong together are refused."""
    import xarray as xr
    places, spans, ind, sea, trends, bases = set(), set(), [], [], set(), set()
    for f in files:
        with xr.open_dataset(f) as d:
            a, names = dict(d.attrs), list(d.data_vars)
        s, sub = json.loads(a.get("settings", "{}")), a.get("variable")
        places.add(f.parent.name)
        bases.add(s.get("baseline") or "1981-2010")
        spans.add(a.get("input_years"))
        if f.parent.parent.name == "indices":
            if s.get("rainfall_year_start", 1) != 1 or s.get("wet_months"):
                raise ValueError(f"{f.name} was made with other settings (rainfall_year_start or wet_months), which reports do not support.")
            ind.append(names[0])
        elif sub == "SPI12":
            ind.append("SPI12")
        elif sub == "dry_spells" or f.name.startswith("dry_spells"):
            if s.get("season") != "main":
                raise ValueError(f"{f.name}: reports use the main rainy season.")
            ind.append("dry_spells")
        elif sub in VARIABILITY:
            if s.get("trend_method") != "hamed_rao" or s.get("rainfall_year_start", 1) != 1:
                raise ValueError(f"{f.name} was made with other settings; reports need trend_method hamed_rao and calendar years.")
            ind += [sub, "rainfall_cv"] if sub == "rainfall" else [sub]
            sea.append(s["season"])
            trends.add(s["trend_years"])
        else:
            raise ValueError(f"{f.name} is not a result a report can use.")
    if len(places) > 1 or len(spans) > 1:
        raise ValueError(f"The results do not belong together: regions {sorted(places)}, years {sorted(map(str, spans))}. Give results of one region and one period.")
    start, end = (int(y) for y in spans.pop().split("-"))
    if any(int(t[:4]) > start + 1 for t in trends):
        raise ValueError("Results with a shortened trend period can not be reported on their own; use the full period, reports repeat the trend from a later year themselves.")
    place = places.pop()
    if place.startswith("box_"):
        raise ValueError("Existing results of a box can not be reported, because the file does not keep its corners. Use mode 'analyze' with region 'bbox:...'.")
    if len(bases) > 1 or bases != {"{}-{}".format(*BASE)}:
        raise ValueError(f"These results have the baseline {' and '.join(sorted(bases))}. Give baseline with the same years, and results of one baseline only.")
    return {"region": place, "start": start, "end": end, "indicators": list(dict.fromkeys(ind)), "seasons": sorted(set(sea), key=["annual", *SEASONS].index)}


def _years(q, what, first, last, least=1) -> list[int]:
    a, b = q
    if not first <= a <= b <= last:
        raise ValueError(f"{what} {a}-{b} is not inside the complete years on disk, {first}-{last}.")
    if b - a + 1 < least:
        raise ValueError(f"{what} {a}-{b} is too short; it needs at least {least} years.")
    return [a, b]


def _described(req: ReportRequest) -> dict:
    """Reports that describe a period: normals, recent conditions, two free periods, one event. No trend is tested, so the limits for trends do not apply."""
    from .. import event
    t, form = TEMPLATES[req.template], FORMS[req.template]
    if req.mode != "analyze" or req.results:
        raise ValueError(f"The template {req.template} calculates its own results; leave out mode and results.")
    if not req.region:
        raise ValueError("Give a region: 'Africa', a country, a country group or 'bbox:south,west,north,east'.")
    if req.subject:
        raise ValueError("Give a template or a subject, not both.")
    use = {"normals": "baseline", "recent": "period and baseline", "periods": "period and reference", "event": "dates"}[form]
    for name, forms in (("comparison", ()), ("trend_period", ()), ("month", ()), ("exposure", ()), ("period", ("recent", "periods")), ("reference", ("periods",)), ("dates", ("event",))):
        if getattr(req, name) is not None and form not in forms:
            raise ValueError(f"{name} does not belong to the template {req.template}, which uses {use}.")
    if form == "event" and (req.indicators or req.seasons):
        raise ValueError("The event report has fixed content; leave out indicators and seasons.")
    if not req.formats:
        raise ValueError("Give at least one format: pdf, html or docx.")
    allowed = ("rainfall", "tmean", "tmax", "tmin") if form == "normals" else tuple(k for k in INDICATORS if k not in ("rainfall_cv", "dry_spells", "onset", "return_levels", "drought_scales"))
    ind = list(dict.fromkeys(indicator(k) for k in (req.indicators or (t.get("brief") if req.profile == "brief" else None) or t["indicators"])))
    if wrong := [k for k in ind if k not in allowed]:
        raise ValueError(f"{', '.join(wrong)}: not possible in the template {req.template}. Use some of: {', '.join(allowed)}.")
    sea = sorted({"annual", *(season(q) for q in (req.seasons or t.get("seasons") or ["annual"]))}, key=["annual", *SEASONS].index)
    if req.baseline and tuple(req.baseline) != BASE:
        raise ValueError(f"baseline {req.baseline[0]}-{req.baseline[1]} is not supported here; the results use {BASE[0]}-{BASE[1]}. The baseline is set when the process starts: use the option baseline of generate_report or of the command line.")
    rid, label, iso = regions.resolve(req.region)
    if regions.is_point(rid):
        raise ValueError("A report needs an area, not a single place. compare_regions makes the profile of a place.")
    days, first, ref = None, min(1981, BASE[0]), list(BASE)
    if form == "normals":
        now, end, title = list(BASE), BASE[1], f"{t['title']} {BASE[0]}–{BASE[1]}"
    elif form == "event":
        if not req.dates:
            raise ValueError("The event report needs dates: the first and the last day, for example ['2024-04-20', '2024-05-10'].")
        a, b = event.dates(req.dates)
        if a.year < BASE[0]:
            raise ValueError(f"The event must begin in {BASE[0]} or later, the first year of the baseline.")
        days, now, end, title = [str(a), str(b)], [a.year, b.year], max(b.year, BASE[1]), f"{t['title']} {event.label(a, b)}"
    else:
        end = last_year(sorted({v for k in ind for v in variables(k)}), req.allow_partial)
        if form == "recent":
            now = _years(req.period or (max(end - 4, BASE[1] + 1), end), "The period", first, end)
            if now[0] <= BASE[1]:
                raise ValueError(f"Recent conditions are years after the baseline {BASE[0]}-{BASE[1]}. For other periods use the template period_comparison.")
            if now[1] - now[0] + 1 > 9:
                raise ValueError("Recent conditions are 1 to 9 years. For longer periods use the template climate_change or period_comparison.")
        else:
            if not (req.period and req.reference):
                raise ValueError("The period comparison needs period and reference, two years each, for example period [2016, 2025] and reference [1991, 2010].")
            now, ref = _years(req.period, "The period", first, end), _years(req.reference, "The reference", first, end, 5)
            if now == ref:
                raise ValueError("period and reference are the same years.")
        years = lambda q: f"{q[0]}–{q[1]}" if q[0] != q[1] else str(q[0])
        title = f"{t['title']} {years(now)}" + (f" and {years(ref)}" if form == "periods" else "")
    return {"region": req.region, "region_id": rid, "subject": subject_of(ind), "region_name": label, "iso3": iso, "mode": "analyze", "files": [], "baseline": ref, "comparison": now, "trend_period": [first if form != "normals" else BASE[0], end],
            "check_trend_start": req.check_trend_start, "seasons": sea, "indicators": ind, "audience": req.audience, "profile": req.profile, "formats": list(dict.fromkeys(req.formats)), "language": req.language, "allow_partial": req.allow_partial,
            "map_style": req.map_style, "include_annex": req.include_annex and req.profile != "brief", "min_coverage_pct": req.min_coverage_pct, "template": req.template, "form": form, "dates": days, "kicker": t["kicker"], "month": None, "exposure": None,
            "title": (req.title or "").strip() or f"{title}: {'Africa' if rid == 'africa' else label}", "question": (req.question or "").strip() or t["question"]}


def resolve(req: ReportRequest) -> dict:
    """The request with every default filled in. Conflicting or impossible options are refused with the reason."""
    if req.template in FORMS:
        return _described(req)
    for name, kind in (("period", "recent_conditions and period_comparison"), ("reference", "period_comparison"), ("dates", "event")):
        if getattr(req, name) is not None:
            raise ValueError(f"{name} belongs to the template {kind}.")
    if req.mode == "existing":
        if not req.results:
            raise ValueError("mode 'existing' needs results: result files or job ids. Use mode 'analyze' to calculate them.")
        given = [k for k in ("region", "seasons", "indicators", "subject", "template") if getattr(req, k) is not None]
        if given:
            raise ValueError(f"mode 'existing' takes {', '.join(given)} from the results; leave them out, or use mode 'analyze'.")
        files = _files_of(req.results)
        x = _scope(files)
        region, start, end, ind, sea = x["region"], x["start"], x["end"], x["indicators"], x["seasons"]
    else:
        if req.results:
            raise ValueError("results can only be given with mode 'existing'.")
        if not req.region:
            raise ValueError("Give a region: 'Africa', a country, a country group or 'bbox:south,west,north,east'.")
        files, region = [], req.region
        if req.indicators and req.subject:
            raise ValueError("Give indicators or a subject, not both.")
        if req.template and req.subject:
            raise ValueError("Give a template or a subject, not both.")
        t = TEMPLATES.get(req.template, {})
        if req.template == "bulletin" and (req.indicators or req.seasons):
            raise ValueError("The bulletin has fixed content; leave out indicators and seasons.")
        rain, hot = PROFILES[req.profile], HEAT_PROFILES[req.profile]
        usual = {"temperature": hot, "both": (*rain, *hot)}.get(req.subject, rain)
        usual = t.get("brief" if req.profile == "brief" else "indicators") or usual
        ind = list(dict.fromkeys(k if k == "month" else indicator(k) for k in (req.indicators or usual)))
        sea = list(dict.fromkeys(season(s) for s in (req.seasons or t.get("seasons") or ["annual", "MAM", "JJAS", "OND", "DJF"])))
        start = BASE[0]
        end = req.trend_period[1] if req.trend_period else req.comparison[1] if req.comparison else last_year(sorted({v for k in ind for v in variables(k)}), req.allow_partial)
    if not ind:
        raise ValueError("Give at least one indicator.")
    rid, label, iso = regions.resolve(region)
    if regions.is_point(rid):
        raise ValueError("A report needs an area, not a single place. compare_regions makes the profile of a place.")
    for name, given, want in (("baseline", req.baseline, BASE), ("comparison", req.comparison, (BASE[1] + 1, end)), ("trend_period", req.trend_period, (start, end))):
        if given and tuple(given) != want:
            raise ValueError(f"{name} {given[0]}-{given[1]} is not supported here; the results use {want[0]}-{want[1]}. "
                             + ("The baseline is set when the process starts: use the option baseline of generate_report or of the command line." if name == "baseline" else "Comparison and trend must end in the same year and follow the baseline."))
    if end - BASE[1] < 10:
        raise ValueError(f"The comparison period after the baseline needs at least 10 years; after {BASE[1]} there are {max(end - BASE[1], 0)}. A report can use a baseline that ends in {end - 10} or earlier. For shorter or other periods use the template recent_conditions or period_comparison, which describe and do not test.")
    if BASE[0] >= req.check_trend_start:
        raise ValueError(f"A report needs a baseline that begins before {req.check_trend_start}, because it repeats the trends from that year.")
    if not start < req.check_trend_start <= end - 15:
        raise ValueError(f"check_trend_start must lie between {start + 1} and {end - 15}.")
    if not req.formats:
        raise ValueError("Give at least one format: pdf, html or docx.")
    if "rainfall_cv" in ind and "rainfall" not in ind:
        ind = ["rainfall", *ind]
    if set(ind) & set(VARIABILITY) and "annual" not in sea and req.mode == "analyze":
        sea = ["annual", *sea]                          # annual values carry the summary
    sea = sorted(sea, key=["annual", *SEASONS].index)
    subject, t = subject_of(ind), TEMPLATES.get(req.template, {})
    if t.get("one_country") and (len(iso) != 1 or regions.is_shape(iso)):
        raise ValueError("A country profile needs one country as region.")
    if req.month and req.template != "bulletin" or req.exposure and req.template != "risk_evidence":
        raise ValueError("month belongs to the template 'bulletin' and exposure to the template 'risk_evidence'.")
    month = (req.month or analysis.last_month("pr")) if req.template == "bulletin" else None
    if month and month[:4] < str(BASE[1] + 1):
        raise ValueError(f"The bulletin compares a month after {BASE[1]} with {BASE[0]}-{BASE[1]}.")
    if req.exposure and not exposure_file(req.exposure).is_file():
        raise ValueError(f"No such file: {exposure_file(req.exposure)}. It needs the columns {', '.join(EXPOSURE)}.")
    title, question = (t["title"], t["question"]) if t else TEXT[subject]
    if month:
        title = f"{title} {MONTHS[int(month[5:]) - 1]} {month[:4]}"
    return {"region": region, "region_id": rid, "subject": subject, "region_name": label, "iso3": iso, "mode": req.mode, "files": [f.relative_to(OUTPUTS.resolve()).as_posix() for f in files],
            "baseline": list(BASE), "comparison": [BASE[1] + 1, end], "trend_period": [start, end], "check_trend_start": req.check_trend_start, "seasons": sea,
            "indicators": ind, "audience": req.audience, "profile": req.profile, "formats": list(dict.fromkeys(req.formats)), "language": req.language, "allow_partial": req.allow_partial,
            "map_style": req.map_style, "include_annex": req.include_annex and req.profile != "brief", "min_coverage_pct": req.min_coverage_pct,
            "template": req.template, "kicker": t.get("kicker"), "month": month, "exposure": req.exposure,
            "title": (req.title or "").strip() or f"{title}: {'Africa' if rid == 'africa' else label}",
            "question": (req.question or "").strip() or question}


def check(given: dict) -> None:
    """Refuses a wrong request before a job starts."""
    resolve(ReportRequest(**given))


ZONE_NAMES = [z[0] for z in rainy_season.ZONES]
