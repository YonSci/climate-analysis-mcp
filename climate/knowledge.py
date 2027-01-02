"""What an indicator means, where data come from, how far a value can be trusted, and which results are on this computer. Reads only; calculates no climate values."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import analysis, compare, fields, indices, quality, regions, registry, vegetation
from .config import BASE, DATA, NOT_MAPPED, OUTPUTS, year_file, open_data


@lru_cache(1)
def facts() -> dict:
    return yaml.safe_load(Path(__file__).with_name("knowledge.yaml").read_text(encoding="utf-8"))


def _dataset_of(v) -> str:
    return registry.dataset_of(v)


# ------------------------------------------------------------------ definitions and data sets

def definition(indicator: str) -> dict:
    """Everything the registry and the notes know about one indicator."""
    every, extra = registry.all_indicators(), facts()["formulas"]
    known = {k.lower(): k for k in (*every, *extra)}
    k = known.get(indicator.strip().lower().replace("-", "").replace(" ", "_"))
    if not k:
        near = [n for n in known.values() if indicator.lower()[:3] in n.lower() or (n in every and indicator.lower() in every[n].name.lower())][:8]
        raise ValueError(f"Unknown indicator {indicator!r}." + (f" Similar: {', '.join(near)}." if near else "") + " list_indicators names all of them.")
    more, i = extra.get(k, {}), every.get(k)
    base = {"id": k} | ({a: b for a, b in i.model_dump(exclude={"map", "engine", "id", "definition", "excluded"}, exclude_none=True).items() if b not in ("", {})} if i else {}) | {a: b for a, b in more.items() if b}
    base.setdefault("definition", i.definition if i else "")
    names = [v for v in base.get("required_variables", []) if v not in ("index", "utci")]
    limits = []
    if k in analysis.DAILY_LIMITED or k in ("dry_spells", "season_onset"):
        limits.append("Rests on daily rainfall, whose timing within five days comes from ERA5: less certain than totals.")
    if i and i.calibrated or k in ("SPI", "SPEI", "SSMI"):
        limits.append(f"Depends on the baseline ({BASE[0]}-{BASE[1]} unless another one is asked for): the same year gets another value with another baseline.")
    if i and i.excluded:
        limits.append("No value: " + i.excluded.format(b=f"{BASE[0]}-{BASE[1]}") + ".")
    if k in ("SPI12", "SPEI12", "SPI", "SPEI"):
        limits.append("No value where the baseline has less than 100 mm of rain a year. 30 years can not grade values beyond 3.")
    if k in ("PET", "WB", "AI", "SPEI", "SPEI12"):
        limits.append("Evapotranspiration is estimated from temperature only (Hargreaves), without wind, humidity and radiation.")
    if k in ("PETpm", "WBpm", "AIpm"):
        limits.append("FAO-56 Penman-Monteith with temperature and humidity from data, but radiation estimated from the daily temperature range and a wind of 2 m/s everywhere.")
    if "swvl" in names:
        limits.append("Left out below 600 mm of rain a year, because ERA5 soil moisture has breaks there.")
    if k == "return_levels":
        limits.append("Not longer than 50 years, and not design rainfall: the record has about 45 years and CHIRPS smooths heavy rain.")
    used = {_dataset_of(v): None for v in names}
    if "ndvi" in names:
        limits.append("Greenness, not the amount or quality of forage. 1982 to 2022 only. Cloudy forest has many filled-in values.")
    ready = bool(names) and all(vegetation.file().exists() if v == "ndvi" else analysis.years_on_disk(v) for v in names)
    return base | {"data_sets": list(used), "limitations": limits, "can_be_calculated_now": "for the indices whose data are on disk" if k == "return_levels" else ready and not (i and i.engine == "none"), "more": "get_dataset_metadata describes the data; assess_data_confidence grades them for a region."}


def dataset(name: str) -> dict:
    """Source, coverage, version and known problems of one data set, with what is on this computer."""
    d = facts()["datasets"]
    if name not in d:
        raise ValueError(f"Unknown data set {name!r}. Use one of {', '.join(d)}.")
    disk = {}
    for v in d[name]["variables"]:
        years = analysis.years_on_disk(v)
        disk[v] = {"complete_years": analysis._spans(years) or "none", "part_years": analysis.part_years(v) or None, "checks": _checked(v, years)}
        if years:
            with open_data(year_file(v, years[-1])) as f:
                disk[v] |= {"steps": "daily" if f.sizes["time"] > 12 else "monthly", "cells": f"{f.sizes['latitude']} x {f.sizes['longitude']}", "south_west_north_east": [float(f.latitude[0]), float(f.longitude[0]), float(f.latitude[-1]), float(f.longitude[-1])]}
    return {"id": name, **d[name], "on_this_computer": {v: {a: b for a, b in q.items() if b is not None} for v, q in disk.items()}}


def _checked(v, years) -> str:
    """The stored result of the file checks; nothing is read again here."""
    try:
        known = json.loads((DATA / "africa" / "qc.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    good = {y: q for y in years if (q := known.get(f"{v}_{y}")) and q["file"] == quality.stamp(year_file(v, y))}
    if not years:
        return "no files"
    if bad := quality.problems(v, good):
        return f"problems: {'; '.join(bad[:3])}"
    return "all files passed" if len(good) == len(years) else f"{len(good)} of {len(years)} files checked and passed; run check_data for the rest"


# ------------------------------------------------------------------ confidence

GAUGES, AGREES = (50, 20), (0.8, 0.6)          # % of land with gauges, correlation: at least the first = good, below the second = weak
FEW_CELLS = 10
ORDER = ("good", "limited", "weak")


def confidence(region: str, indicator: str = "rainfall", season: str = "annual", months=None) -> dict:
    """Grades of five questions by fixed rules, and the lowest of them as a whole. Never 'high', because nothing was compared with national stations."""
    rid, label, iso = regions.resolve(region)
    i = registry.all_indicators().get(indicator)
    if indicator not in compare.BASIC and (not i or i.engine == "none" or indicator == "return_levels"):
        raise ValueError(f"Unknown indicator {indicator!r}. Use rainfall, tmax, tmin, tmean or an indicator of list_indicators.")
    names = [compare.BASIC[indicator][0]] if indicator in compare.BASIC else list(i.required_variables)
    analysis.last_year(names)
    rows, rain = [], "pr" in names
    say = lambda q, grade, why: rows.append({"question": q, "grade": grade, "reason": why})
    state = {v: _checked(v, analysis.years_on_disk(v)) for v in names}
    bad = [f"{v}: {t}" for v, t in state.items() if t != "all files passed"]
    say("Are the files complete and plausible?", "weak" if any("problems" in t for t in bad) else "limited" if bad else "good", "; ".join(bad) or f"All files of {', '.join(names)} passed the checks.")
    daily = indicator in analysis.DAILY_LIMITED or indicator in ("dry_spells", "season_onset") or bool(i and rain and i.category in ("compound",) and "vp" in names)
    if "swvl" in names:
        say("Does the product measure this quantity well?", "weak", "Soil moisture is a model value of ERA5 with breaks in 2000, 2010 and 2015.")
    elif daily:
        say("Does the product measure this quantity well?", "weak", "It rests on daily rainfall. CHIRPS daily amounts are five-day totals divided with ERA5 timing.")
    elif rain:
        say("Does the product measure this quantity well?", "good", "It rests on totals of a month or longer, the strongest part of CHIRPS." + (" Evapotranspiration is estimated from temperature only." if "tasmin" in names else ""))
    elif "vp" in names:
        say("Does the product measure this quantity well?", "limited", "The humidity at the hottest hour is estimated from the mean of the day.")
    else:
        say("Does the product measure this quantity well?", "good", "Temperature of a reanalysis, averaged over cells of about 28 km.")
    test = "rainfall" if rain else "tmean" if indicator in ("tmean", "tmax", "tmin") else None
    second = None
    try:
        if test:
            second = fields.compare_datasets(region, test, season, months)
    except ValueError as e:
        why = str(e)
    if rain and second and (g := second.get("area_with_gauges_pct")):
        when, x = list(g.items())[-1]
        say("Do rain gauges support the data?", ORDER[(x < GAUGES[0]) + (x < GAUGES[1])], f"{x:g} % of the land lay in cells of 1 degree with a gauge in at least half of the months of {when}, against {list(g.values())[0]:g} % in 1981-1990 (GPCC).")
    elif rain:
        say("Do rain gauges support the data?", "limited", f"Not known. {why if not second else ''}".strip())
    if second:
        c, t = second["agreement"]["correlation_of_yearly_values"], second["agreement"]["trends"]
        grade = (c < AGREES[0]) + (c < AGREES[1])
        grade = max(grade, 1) if test == "tmean" or "opposite" in t or "do not overlap" in t else grade
        say("Does a second data set agree?", ORDER[grade], f"{' and '.join(fields.AGREE[test])}: yearly values of {test} correlate at {c:.2f}. {t}" + (" The two are not independent." if test == "tmean" else ""))
    else:
        say("Does a second data set agree?", "limited", "No comparison: " + (why if test else "only one data set for this quantity."))
    with open_data(year_file(names[0], analysis.years_on_disk(names[0])[0])) as f:
        near = compare._cut(f[["latitude", "longitude"]].load(), iso)
    n = int((regions.region_weights(iso, near)[0] > 0).sum())
    say("Is the region large enough for the grid?", "good" if n >= FEW_CELLS else "limited", f"{n} cells of 0.25 degrees touch it." + ("" if n >= FEW_CELLS else " Local terrain, coasts and towns are not resolved."))
    say("Was it compared with national weather stations?", "limited", "No. This is why the confidence is never called high.")
    worst = max(ORDER.index(q["grade"]) for q in rows)
    return {"region": label, "indicator": indicator, "confidence": "low" if worst == 2 else "medium", "decided_by": [q["question"] for q in rows if q["grade"] == "weak"] or "no weak point, but no comparison with stations", "questions": rows,
            "how": f"Fixed rules of this program, not the judgement of an expert: one weak point makes the confidence low. Gauges: good from {GAUGES[0]} % of the land, weak below {GAUGES[1]} %. Correlation: good from {AGREES[0]}, weak below {AGREES[1]}.",
            "note": "The grade is about the data, not about a single result: a trend also needs its own test. Low does not mean wrong; it means that the result needs confirmation before it is used for a decision."}


# ------------------------------------------------------------------ results on this computer

def _look(f: Path) -> dict | None:
    import netCDF4
    try:
        with netCDF4.Dataset(f) as d:
            a = {k: d.getncattr(k) for k in d.ncattrs()}
            shown = [v for v in d.variables if v not in d.dimensions and v != "exclusion"]
            a.setdefault("region", next((d[v].region for v in shown if "region" in d[v].ncattrs()), f.parent.name))
    except (OSError, RuntimeError, AttributeError):
        return None                                                     # a file that is being written, or not one of ours
    s = json.loads(a.get("settings", "{}"))
    kind = f.relative_to(OUTPUTS).parts[0]
    base = a.get("baseline", "") if kind == "anomaly" else "" if kind in ("climatology", "trend", "datasets") else s.get("baseline", "")        # the first compares with free years, the others use no baseline
    what = a.get("index") or s.get("index") or a.get("variable") or shown[0]
    return {"kind": kind, "region": a["region"], "indicator": str(what), "season": a.get("season", "annual"), "years": a.get("years") or a.get("input_years", ""), "baseline": base, "variables": [v for v in shown if v not in NOT_MAPPED],
            "id": a.get("signature", ""), "created": a.get("created", ""), "path": str(f), "_attrs": a}


def results(text: str | None = None, region: str | None = None, indicator: str | None = None, kind: str | None = None, limit: int = 20) -> dict:
    """Result files that fit, newest first. All words of text must appear in the description of a file."""
    want = regions.resolve(region) if region else None
    found, words, kinds = [], (text or "").lower().split(), {}
    for f in OUTPUTS.rglob("*.nc"):
        if want and f.parent.name != want[0]:
            continue
        q = _look(f)
        if not q:
            continue
        kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
        if kind and q["kind"] != kind or indicator and q["indicator"].lower() != indicator.lower():
            continue
        line = " ".join(str(v) for k, v in q.items() if k != "_attrs").lower()
        if all(w in line for w in words):
            found.append(q)
    found.sort(key=lambda q: q["created"], reverse=True)
    limit = max(1, min(int(limit), 40))
    out = [{k: v for k, v in q.items() if k not in ("_attrs", "variables") and v != ""} | {"path": str(Path(q["path"]).relative_to(OUTPUTS)).replace("\\", "/")} for q in found[:limit]]
    from .report import engine
    names = [q for q in engine.list_reports() if not words or all(w in json.dumps(q, ensure_ascii=False).lower() for w in words)] if not (indicator or kind or region) else []
    return {"found": len(found), "shown": len(out), "output_folder": str(OUTPUTS), "results": out, "kinds": kinds, **({"reports": names[:5]} if names else {}), "next": "Give one id or path as result to see its values, origin and checksum."}


def result(which: str) -> dict:
    """One stored result: what it holds, where it came from, and whether file and input data are still the same."""
    p = Path(which) if Path(which).is_absolute() else OUTPUTS / which
    if not p.suffix:
        hits = [q["path"] for f in OUTPUTS.rglob("*.nc") if (q := _look(f)) and q["id"] == which]
        if not hits:
            raise ValueError(f"No result has the id {which!r}. Search without result first.")
        p = Path(hits[0])
    from . import maps
    p, ds = maps.open_result(str(p))
    q, a = _look(p), ds.attrs
    iso = regions.resolve(p.parent.name)[2]
    w = regions.region_weights(iso, ds)[0].reshape(ds.sizes["latitude"], ds.sizes["longitude"])
    values = []
    for v in q["variables"][:15]:
        x = ds[v]
        years = ""
        if "time" in x.dims:
            t = x.time.dt.year.values
            years, x = f", mean of {t[0]}-{t[-1]}", x.mean("time")
        if x.dims != ("latitude", "longitude") or not np.issubdtype(x.dtype, np.number):
            continue
        ok = np.isfinite(x.values) & (w > 0)
        if ok.any():
            values.append({"variable": v, "meaning": str(ds[v].attrs.get("long_name", "")) + years, "units": ds[v].attrs.get("units", ""), "area_mean": analysis.r((x.values[ok] * w[ok]).sum() / w[ok].sum(), 3), "lowest_cell": analysis.r(x.values[ok].min(), 3), "highest_cell": analysis.r(x.values[ok].max(), 3),
                           "area_with_values_pct": analysis.coverage(w.ravel(), ok, iso)})
    same = "unknown"
    if a.get("input_sha256") and a.get("input_variables"):
        lo, hi = (int(y) for y in a["input_years"].split("-"))
        names = a["input_variables"].split(", ")
        if all(year_file(n, y).exists() for n in names for y in range(lo, hi + 1)):
            now = hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(quality.checksums(names, range(lo, hi + 1)).items())).encode()).hexdigest()
            same = "unchanged since the calculation" if now == a["input_sha256"] else "changed since the calculation: calculate it again before use"
        else:
            same = "some input files are no longer on this computer"
    return {**{k: v for k, v in q.items() if k not in ("_attrs", "variables")}, "values": values, "origin": {k: a[k] for k in ("source", "tool", "code_commit", "input_files_written") if k in a}, "settings": json.loads(a.get("settings", "{}")), "input_data": same, "file_sha256": quality.file_sha256(p),
            "written": datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M"), "note": "A result file is replaced as a whole only when it is calculated again with the same settings. Compare file_sha256 with an earlier answer to see whether it is the same file."}
