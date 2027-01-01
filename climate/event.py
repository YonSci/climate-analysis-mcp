"""One event: rainfall and temperature between two dates, against the same dates of the baseline years. Used by the event report."""
from __future__ import annotations

import json
from datetime import date, timedelta

import numpy as np
import pandas as pd
import xarray as xr

from . import analysis, compare, download, drought, quality, regions
from .config import BASE, BASE_TAG, OUTPUTS, current_file, open_data, year_file

LONGEST = 366           # days
WET = 1.0               # mm: a day with less is a dry day
NAMES = {"tasmax": ("tmax", "maximum"), "tasmin": ("tmin", "minimum")}


def dates(given) -> tuple[date, date]:
    try:
        a, b = (date.fromisoformat(str(q)) for q in given)
    except (TypeError, ValueError):
        raise ValueError("dates must be two days, for example ['2024-04-20', '2024-05-10'].") from None
    if b < a:
        raise ValueError(f"The last day {b} is before the first day {a}.")
    if (b - a).days + 1 > LONGEST:
        raise ValueError(f"An event can have at most {LONGEST} days; {a} to {b} has {(b - a).days + 1}. For longer times use template 'recent_conditions'.")
    return a, b


def label(a: date, b: date) -> str:
    day = lambda d, y=True: f"{d.day} {d:%B}" + (f" {d.year}" if y else "")
    return day(a) if a == b else f"{day(a, a.year != b.year)} to {day(b)}"


def last_day(name) -> date:
    """The last day on disk, also of a year that is not complete."""
    return (pd.Period(analysis.last_month(name)).end_time).date()


def moved(a: date, years: int) -> date:
    """The same calendar day in another year; 29 February becomes 28 February."""
    return date(a.year + years, a.month, 28 if (a.month, a.day) == (2, 29) else a.day)


def daily(name, a: date, b: date, cut) -> xr.DataArray:
    """Every day from a to b, from files that passed the checks."""
    parts = []
    for y in range(a.year, b.year + 1):
        if y in analysis.years_on_disk(name):
            analysis.checked([name], y, y)
            f = year_file(name, y)
        else:
            n = download.months_on_disk(name, y)
            if not n:
                raise ValueError(f"{name} is missing for {y}. Call download_data first.")
            if bad := quality.problems(name, {y: quality.inspect(name, y, n)}):
                raise ValueError(f"The data of {y} did not pass the checks: {'; '.join(bad[:3])}")
            f = current_file(name, y)
        with open_data(f, True) as d:
            parts.append(cut(d.sel(time=slice(str(a), f"{b}T23:59"))).load())
    x = xr.concat(parts, "time") if len(parts) > 1 else parts[0]
    if x.sizes["time"] != (b - a).days + 1:
        raise ValueError(f"{name} has {x.sizes['time']} of the {(b - a).days + 1} days from {a} to {b}.")
    return x.transpose("time", "latitude", "longitude")


def analyze_event(first, last, region="Africa", progress=None) -> dict:
    """Totals and dry days of rain, and mean temperatures, for the days of the event and the same days of every other year since the first of the baseline.
    Normal is the mean over the baseline years without the year of the event itself."""
    a, b = dates((first, last))
    rid, name_, iso = regions.resolve(region)
    n, lowest = (b - a).days, BASE[0]
    if a.year < lowest or b > last_day("pr"):
        raise ValueError(f"The event must lie between {lowest}-01-01 and {last_day('pr')}, the last day of rainfall on disk.")
    cut, years = (lambda x: compare._cut(x, iso)), list(range(lowest, a.year + 1))
    names = ["pr"] + [k for k in ("tasmax", "tasmin") if analysis.years_on_disk(k) and last_day(k) >= b and min(analysis.years_on_disk(k)) <= lowest]
    got = {k: [] for k in ("total", "dry", *(NAMES[k][0] for k in names[1:]))}
    for j, y in enumerate(years):
        p = moved(a, y - a.year)
        q = p + timedelta(days=n)
        x = daily("pr", p, q, cut)
        got["total"].append(x.sum("time", skipna=False).values)
        got["dry"].append((x < WET).sum("time").where(x.notnull().all("time")).values)
        if y == a.year:
            rain = x
        for k in names[1:]:
            t = daily(k, p, q, cut)
            got[NAMES[k][0]].append(t.mean("time", skipna=False).values)
            if y == a.year and k == "tasmax":
                hot = t
        if progress:
            progress(j + 1, len(years))
    v = {k: np.stack(x).astype("float64") for k, x in got.items()}
    y = np.array(years)
    ref = (y <= BASE[1]) & (y != a.year)
    w = regions.region_weights(iso, rain)[0].reshape(rain.shape[1:])
    inside = (w > 0) & np.logical_and.reduce([np.isfinite(x).all(0) for x in v.values()])
    when, span = label(a, b), f"{BASE[0]}-{BASE[1]}" + (f" without {a.year}" if a.year <= BASE[1] else "")
    ds = xr.Dataset(coords={k: rain[k] for k in ("latitude", "longitude")})
    put = lambda k, q, unit, text: ds.__setitem__(k, (("latitude", "longitude"), np.where(inside, q, np.nan).astype("float32"), {"units": unit, "long_name": text, "period": when}))
    normal = v["total"][ref].mean(0)
    dry = normal < drought.least_mm(1)
    put("total", v["total"][-1], "mm", f"Rainfall, {when}")
    put("normal", normal, "mm", f"Mean rainfall of the same days, {span}")
    put("anomaly", v["total"][-1] - normal, "mm", f"Rainfall minus normal, {when}")
    put("percent_of_normal", np.where(dry, np.nan, 100 * v["total"][-1] / np.where(dry, 1, normal)), "%", f"Rainfall in percent of normal, {when}")
    put("wettest_day", rain.max("time").values, "mm", f"Wettest day, {when}")
    if "tmax" in v:
        put("temperature_anomaly", v["tmax"][-1] - v["tmax"][ref].mean(0), "degC", f"Mean daily maximum temperature minus normal, {when}")
        put("hottest_day", hot.max("time").values, "degC", f"Highest daily maximum temperature, {when}")
    ds = analysis.with_reasons(ds, inside, DRY_SEASON=dry & inside)
    whole = [k for k in names if b.year in analysis.years_on_disk(k)]
    target = {k: year_file(k, b.year) if k in whole else current_file(k, b.year) for k in names}
    info = analysis.provenance(names, lowest, b.year if whole == names else b.year - 1, also=[f for k, f in target.items() if k not in whole], analysis="one event", first=str(a), last=str(b), region=rid)
    info["input_years"] = f"{lowest}-{b.year}"
    info["target_files"] = json.dumps({k: {"file": f.name, "sha256": quality.file_sha256(f)} for k, f in target.items()})
    if whole != names:
        info["preliminary"] = "The year is not complete."
    ds.attrs = {"region": name_, "variable": "event", "season": when, "baseline": span, **info}
    path = analysis.save(ds, OUTPUTS / "events" / rid / f"event_{a}_{b}{BASE_TAG}.nc")
    return {"grid_file": path, "label": when, "years": y, "reference": ref, "span": span, "values": v, "inside": inside, "rain": rain, "grid": ds, "names": names}
