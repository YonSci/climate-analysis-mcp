"""What a report may ask for: options, their checks and the defaults that are recorded with every run."""
from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .. import analysis, indices, rainy_season, regions
from ..config import BASELINE, OUTPUTS, SEASONS

BASE = (int(BASELINE[0][:4]), int(BASELINE[1][:4]))
INDEX_KEYS = tuple(k for k in indices.INDICES if k != "CDDcal")
VARIABILITY = ("rainfall", "tmax", "tmin", "tmean")
INDICATORS = ("rainfall", "rainfall_cv", "tmax", "tmin", "tmean", "dry_spells", *INDEX_KEYS)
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
    hot = [k in HEAT for k in ind]
    return "temperature" if all(hot) else "both" if any(hot) else "rainfall"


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
    audience: Literal["technical_and_policy", "technical", "policy"] = "technical_and_policy"
    profile: Literal["brief", "assessment", "technical"] = "assessment"
    formats: list[Literal["pdf", "html", "docx"]] = ["pdf", "html", "docx"]
    language: Literal["en"] = "en"
    allow_partial: bool = True
    map_style: Literal["publication"] = "publication"
    include_annex: bool = True
    min_coverage_pct: float = Field(80.0, ge=0, le=100)
    check_trend_start: int = 1985                       # trends are repeated from this year, because early CHIRPS years lack satellite data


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
    return ["pr"] if ind in ("rainfall_cv", "dry_spells") else sorted(indices.required_variables([ind]))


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
    places, spans, ind, sea, trends = set(), set(), [], [], set()
    for f in files:
        with xr.open_dataset(f) as d:
            a, names = dict(d.attrs), list(d.data_vars)
        s, sub = json.loads(a.get("settings", "{}")), a.get("variable")
        places.add(f.parent.name)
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
    return {"region": place, "start": start, "end": end, "indicators": list(dict.fromkeys(ind)), "seasons": sorted(set(sea), key=["annual", *SEASONS].index)}


def resolve(req: ReportRequest) -> dict:
    """The request with every default filled in. Conflicting or impossible options are refused with the reason."""
    if req.mode == "existing":
        if not req.results:
            raise ValueError("mode 'existing' needs results: result files or job ids. Use mode 'analyze' to calculate them.")
        given = [k for k in ("region", "seasons", "indicators", "subject") if getattr(req, k) is not None]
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
        rain, hot = PROFILES[req.profile], HEAT_PROFILES[req.profile]
        usual = {"temperature": hot, "both": (*rain, *hot)}.get(req.subject, rain)
        ind = list(dict.fromkeys(indicator(k) for k in (req.indicators or usual)))
        sea = list(dict.fromkeys(season(s) for s in (req.seasons or ["annual", "MAM", "JJAS", "OND", "DJF"])))
        start = BASE[0]
        end = req.trend_period[1] if req.trend_period else req.comparison[1] if req.comparison else last_year(sorted({v for k in ind for v in variables(k)}), req.allow_partial)
    if not ind:
        raise ValueError("Give at least one indicator.")
    rid, label, iso = regions.resolve(region)
    for name, given, want in (("baseline", req.baseline, BASE), ("comparison", req.comparison, (BASE[1] + 1, end)), ("trend_period", req.trend_period, (start, end))):
        if given and tuple(given) != want:
            raise ValueError(f"{name} {given[0]}-{given[1]} is not supported here; the results use {want[0]}-{want[1]}. "
                             + ("The baseline is fixed in climate/config.py." if name == "baseline" else "Comparison and trend must end in the same year and follow the baseline."))
    if end - BASE[1] < 10:
        raise ValueError(f"The comparison period {BASE[1] + 1}-{end} needs at least 10 years.")
    if not start < req.check_trend_start <= end - 15:
        raise ValueError(f"check_trend_start must lie between {start + 1} and {end - 15}.")
    if not req.formats:
        raise ValueError("Give at least one format: pdf, html or docx.")
    if "rainfall_cv" in ind and "rainfall" not in ind:
        ind = ["rainfall", *ind]
    if set(ind) & set(VARIABILITY) and "annual" not in sea and req.mode == "analyze":
        sea = ["annual", *sea]                          # annual values carry the summary
    sea = sorted(sea, key=["annual", *SEASONS].index)
    subject = subject_of(ind)
    return {"region": region, "region_id": rid, "subject": subject, "region_name": label, "iso3": iso, "mode": req.mode, "files": [f.relative_to(OUTPUTS.resolve()).as_posix() for f in files],
            "baseline": list(BASE), "comparison": [BASE[1] + 1, end], "trend_period": [start, end], "check_trend_start": req.check_trend_start, "seasons": sea,
            "indicators": ind, "audience": req.audience, "profile": req.profile, "formats": list(dict.fromkeys(req.formats)), "language": req.language, "allow_partial": req.allow_partial,
            "map_style": req.map_style, "include_annex": req.include_annex and req.profile != "brief", "min_coverage_pct": req.min_coverage_pct,
            "title": (req.title or "").strip() or f"{TEXT[subject][0]}: {'Africa' if rid == 'africa' else label}",
            "question": (req.question or "").strip() or TEXT[subject][1]}


ZONE_NAMES = [z[0] for z in rainy_season.ZONES]
