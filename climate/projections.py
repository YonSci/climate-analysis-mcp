"""Projected change of climate indices from one CMIP6 model: 2041-2070 (SSP5-8.5) against 1981-2010 of the same model.

    python -m climate.projections MRI-ESM2-0

A model is only compared with its own past. A daily temperature above the highest one ever measured (56.7 degC, Death Valley 1913, WMO) is suspicious, but a
warmer future may pass that record. It is therefore compared with its own month: where it fits, it is kept and flagged; where it lies far above the days around it,
it is a fault of the data set and counts as missing. The files stay as they are, and every suspicious value is listed with its original number. A year in which a cell has such a day has no value there in indices
that use this temperature, because one absent day can hide the hottest day or break a heat wave. The number removed stands in every result.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd
import xarray as xr

from . import analysis, cmip6, compare, indices, regions
from .config import ARID_MM, OUTPUTS, UNITS, open_data

METHOD = 2                      # raise it when a calculation here changes
HIGHEST = 56.7                  # degC; values above it are examined
RISE = 6.0                      # degC above the median of the 15 days before and after: 99 % of the days above 49 degC in AgERA5 (15 years of 1981-2023) stay below 5.9
AROUND = 15                     # days
FEW = 0.8                       # share of the 30 years that must have a value
PAST, FUTURE = cmip6.PERIODS["historical"], cmip6.PERIODS["ssp585"]
SHIFT = 28                      # 2041 is calculated as 2013: the same leap years, so one unbroken record can be given to the usual index code
FILLER = {2011: 2009, 2012: 2008}                   # between the two periods; no result uses these years
LAST = FUTURE[1] - SHIFT
BASIC = {"rainfall": ("pr", "mm"), "tmax": ("tasmax", "degC"), "tmin": ("tasmin", "degC")}
USUAL = ("rainfall", "tmax", "tmin", "Rx5day", "R20mm", "CDD", "R95pTOT", "TXx", "TXge35", "TR20", "WSDI")
KNOWN = {                       # behaviour of single models that a reader must know
    "MRI-ESM2-0": "In this model the central Congo Basin (about 4°S-3°N, 18-28°E) becomes abruptly hotter and drier around 2033 under SSP5-8.5, in blocks of the coarse grid of the model. "
                  "Alinaghi and others (2026, preprint, arXiv:2608.07325) report the abrupt drying in the same run and could not settle its cause. Do not take the change there as established unless other models show it.",
    "MPI-ESM1-2-HR": "In this model days hardly warm in and around the Congo Basin and along the Guinea coast under SSP5-8.5, while nights do. North of the basin (about 3.5-6°N, 21-27°E) the hottest day of the year is about 3.5 °C cooler in 2041-2070 than in 1981-2010, "
                     "and January and February are cooler by day although their rain hardly changes. The files of NASA hold these values; the cause was not found. Do not take the cooling there as established unless other models show it."}
BLOCK = 37, 42                  # cells, half chunks of the files


def needs(k) -> list[str]:
    return [BASIC[k][0]] if k in BASIC else sorted(indices.required_variables([k]))


def unit(k) -> str:
    return BASIC[k][1] if k in BASIC else indices.INDICES[k][2]


def origin(year: int) -> tuple[str, int]:
    """Scenario and true year of a year of the joined record."""
    year = FILLER.get(year, year)
    return ("historical", year) if year <= PAST[1] else ("ssp585", year + SHIFT)


def load(model, names, sy, sx) -> tuple[xr.Dataset, dict]:
    """Daily values of one block, 1981-2010 and then 2041-2070, and for each temperature the removed days: (years, latitude, longitude).
    attrs["flags"] lists every value above HIGHEST: variable, year, day of the year, row, column, original value, median of the days around it, kept or not."""
    short = cmip6.MODELS[model][2] == "noleap"              # the calculation then runs in the 365-day calendar of the model; no day is invented
    time = xr.date_range(f"{PAST[0]}-01-01", f"{LAST}-12-31", calendar="noleap", use_cftime=True) if short else pd.date_range(f"{PAST[0]}-01-01", f"{LAST}-12-31")
    out, removed, coords, flags = {}, {}, {}, []
    for n in names:
        v, k, starts = None, 0, []
        for y in range(PAST[0], LAST + 1):
            with open_data(cmip6.file(model, *_at(origin(y), n)), True) as f:
                x = f.isel(latitude=sy, longitude=sx).load()
            if len(x) != 365 + (not short and pd.Timestamp(f"{y}-01-01").is_leap_year):
                raise ValueError(f"{model}, {n} {origin(y)[1]}: {len(x)} days do not fit the calendar of the model.")
            coords = coords or {"latitude": x.latitude, "longitude": x.longitude}
            v = np.empty((len(time), *x.shape[1:]), "float32") if v is None else v
            v[k:k + len(x)] = x.values
            starts.append(k)
            k += len(x)
        if n != "pr":
            bad, found = faults(v)
            bridge(v, bad)
            removed[n] = np.add.reduceat(bad, starts, 0, dtype=int)
            for t, i, j, value, middle, keep in found:
                q = int(np.searchsorted(starts, t, "right")) - 1
                if PAST[0] + q not in FILLER:
                    flags.append((n, origin(PAST[0] + q)[1], t - starts[q] + 1, i, j, value, middle, keep))
        out[n] = (("time", "latitude", "longitude"), v, {"units": UNITS[n]})
    return xr.Dataset(out, coords={"time": time, **coords}, attrs={"flags": flags}), removed


def _at(where, name):
    return where[0], name, where[1]


def faults(v) -> tuple[np.ndarray, list]:
    """Which values of (day, row, column) are faults, and all values above HIGHEST: (day, row, column, value, median around it, kept)."""
    bad, found = np.zeros(v.shape, bool), []
    for t, i, j in np.argwhere(v > HIGHEST):
        a = max(t - AROUND, 0)
        near = np.delete(v[a:t + AROUND + 1, i, j], t - a)
        near = near[np.isfinite(near)]
        middle = float(np.median(near)) if len(near) else np.nan
        keep = bool(middle <= HIGHEST and v[t, i, j] - middle <= RISE)
        bad[t, i, j] = not keep
        found.append((int(t), int(i), int(j), float(v[t, i, j]), middle, keep))
    return bad, found


def bridge(v, bad):
    """Puts the mean of the nearest good days in the place of faults, so that the index code can run. Results of these years are discarded.
    A cell without any good day becomes empty."""
    for i, j in np.argwhere(bad.any(0)):
        x = v[:, i, j]
        good = np.flatnonzero(~bad[:, i, j])
        if not len(good):
            x[:] = np.nan
            continue
        at = np.flatnonzero(bad[:, i, j])
        p = np.searchsorted(good, at)
        x[at] = (x[good[np.maximum(p - 1, 0)]] + x[good[np.minimum(p, len(good) - 1)]]) / 2


def yearly(d, k) -> xr.DataArray:
    """Rainfall total (of 365.25 days) or mean temperature of every year."""
    x = d[BASIC[k][0]]
    y = x.groupby("time.year").mean("time", skipna=False)
    return (y * 365.25 if k == "rainfall" else y).astype("float32")


def block(d, which, removed) -> dict[str, xr.DataArray]:
    """Yearly values of both periods with their true years; years with a removed day have none where the index uses that temperature."""
    out, years = {}, range(PAST[0], LAST + 1)
    ok = {n: d[n].notnull().all("time") for n in d.data_vars}
    for group in sorted({tuple(needs(k)) for k in which}):
        keys = [k for k in which if tuple(needs(k)) == group]
        good = ok[group[0]]
        for n in group[1:]:
            good = good & ok[n]
        if not bool(good.any()):
            continue
        res = {k: yearly(d, k).where(good) for k in keys if k in BASIC}
        if rest := [k for k in keys if k not in BASIC]:
            for k, x in indices.compute_grid(d, valid=good, which=rest).items():
                res[k] = x.assign_coords(time=x.time.dt.year.values).rename(time="year")
        for k, x in res.items():
            x = x.reindex(year=list(years))
            for n in group:
                if n in removed:
                    x = x.where(xr.DataArray(removed[n] == 0, dims=("year", "latitude", "longitude")))
            if k not in BASIC and indices._ALL[k].carries_over:          # a spell that began before 2041 is cut by the join
                x.loc[{"year": FUTURE[0] - SHIFT}] = np.nan
            x = x.sel(year=[y for y in years if y not in FILLER])
            out[k] = x.assign_coords(year=[origin(int(y))[1] for y in x.year])
    return out


def _mean(x, a, b):
    q = x.sel(year=slice(a, b))
    return q.mean("year").where(q.notnull().sum("year") >= FEW * (b - a + 1))


def _stamp(model, names) -> dict:
    return {f"{s}_{n}_{y}": [(f := cmip6.file(model, s, n, y)).stat().st_size, int(f.stat().st_mtime)] for n in names for s, (a, b) in cmip6.PERIODS.items() for y in range(a, b + 1)}


def missing(model, names) -> list[str]:
    return [f"{n} {y}" for n in names for s, (a, b) in cmip6.PERIODS.items() for y in range(a, b + 1) if not cmip6.file(model, s, n, y).exists()]


def rule(counts: dict, kept: int = 0) -> str:
    """The sentence about removed and kept values that goes with every temperature result."""
    n = sum(counts.values())
    stay = f"{kept:,} daily temperatures above {HIGHEST} °C, the highest ever measured, were kept, because they are at most {RISE:.0f} °C above the middle of the 30 days around them."
    if not n:
        return stay if kept else f"No daily temperature used here is above {HIGHEST} °C, the highest ever measured."
    each = "; ".join(f"{k}: {v:,}" for k, v in counts.items())
    return (f"{n:,} daily temperatures above {HIGHEST} °C, the highest ever measured, were treated as missing ({each}), because they are more than {RISE:.0f} °C above the middle of the 30 days around them. "
            "A year with such a day has no value in that cell. Faulty values below this limit can not be recognised and remain." + (" " + stay if kept else ""))


def result(k, x, model, removed, region="Africa", land=None, kept=None) -> xr.Dataset:
    """The file of one index: mean of both periods, change, and the removed days of each cell."""
    then, now = _mean(x, *PAST), _mean(x, *FUTURE)
    a, b = "-".join(map(str, PAST)), "-".join(map(str, FUTURE))
    u, against = unit(k), f"{b} minus {a}"
    ds = xr.Dataset({"mean_historical": then.assign_attrs(units=u, long_name=f"Mean {a}", period=a), "mean_future": now.assign_attrs(units=u, long_name=f"Mean {b}", period=b),
                     "change": (now - then).assign_attrs(units=u, long_name=against, period=f"{b}_vs_{a}")})
    seen, why, text = x.notnull().any("year").values if land is None else land, {}, None
    if k == "rainfall":
        why = {"ARID": then.values < ARID_MM}
        ds["change_pct"] = (100 * (now - then) / then).where(then >= ARID_MM).assign_attrs(units="%", long_name=against, period=f"{b}_vs_{a}")
    if k.startswith("R95"):
        why = {"FEW_WET_DAYS": ~np.isfinite(x.values).any(0)}
    counts = {}
    if mine := [n for n in needs(k) if n in removed]:
        cut = {p: sum(removed[n].sel(year=slice(*q)).sum("year") for n in mine) for p, q in (("historical", PAST), ("future", FUTURE))}
        counts = {a: int(cut["historical"].sum()), b: int(cut["future"].sum())}
        for p, q in cut.items():
            ds[f"days_removed_{p}"] = q.astype("int32").assign_attrs(units="1", long_name=f"Daily temperatures above {HIGHEST} degC that do not fit their month, treated as missing")
        if (faults := seen & ~np.isfinite(ds.change.values) & (sum(cut.values()).values > 0)).any():
            why["OTHER"], text = faults, f"more than {(1 - FEW) * 30:.0f} of 30 years with a temperature above {HIGHEST} °C"
    ds = analysis.with_reasons(ds, seen, **why)
    member = cmip6.MODELS[model][0]
    ds.attrs = {"region": region, "variable": "projection", "index": k, "season": "annual", "baseline": a, "model": model, "scenario": "SSP5-8.5",
                "source": f"NASA NEX-GDDP-CMIP6 v2.0, {model} {member}, historical and SSP5-8.5, daily, bias-adjusted, 0.25 degree", "doi": "10.7917/OFSG3345", "licence": "CC-BY 4.0",
                "input_variables": ", ".join(needs(k)), "input_years": f"{a} and {b}", "settings": json.dumps({"baseline": a, "highest_temperature": HIGHEST, "largest_rise_above_month": RISE, "method": METHOD}),
                "tool": f"Africa climate tools {analysis.__version__}", "created": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
                "years_with_values": f"at least {FEW:.0%} of the years of each period", **analysis.code_version()}
    if cmip6.MODELS[model][2] == "noleap":
        ds.attrs["calendar"] = "365 days in every year: the model has no 29 February"
    if model in KNOWN:
        ds.attrs["model_note"] = KNOWN[model]
    if text:
        ds.attrs["excluded_text"] = text
    if counts:
        ds.attrs |= {"values_removed": sum(counts.values()), "values_above_record_kept": (stay := sum((kept or {}).get(n, 0) for n in mine)), "values_removed_text": rule(counts, stay)}
    return ds


def output(model, k):
    return OUTPUTS / "projections" / "africa" / f"{k}_{model}_ssp585_{FUTURE[0]}-{FUTURE[1]}_vs_{PAST[0]}-{PAST[1]}.nc"


def plan(model: str, indicators=None) -> tuple[list[str], list[str]]:
    """Refuses a wrong request before a job starts; else the indicators and the variables they need."""
    if model not in cmip6.MODELS:
        raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(cmip6.MODELS)}.")
    which = list(dict.fromkeys(indicators or USUAL))
    if bad := [k for k in which if k not in BASIC and (k not in indices.INDICES or not set(needs(k)) <= set(cmip6.VARIABLES))]:
        raise ValueError(f"{', '.join(bad)} can not be calculated from rainfall, Tmax and Tmin of a model.")
    names = sorted({n for k in which for n in needs(k)})
    if gone := missing(model, names):
        raise ValueError(f"{len(gone)} daily files of {model} are missing ({', '.join(gone[:4])}{' ...' if len(gone) > 4 else ''}). Download them first: python -m climate.cmip6 {model}")
    return which, names


def compute_projection(model: str, indicators=None, progress=None) -> dict:
    """Change of yearly indices for all of Africa from the daily files of one model."""
    which, names = plan(model, indicators)
    before = _stamp(model, names)
    with open_data(cmip6.file(model, "historical", names[0], PAST[0])) as f:
        full = f[["latitude", "longitude"]].load()
    ny, nx = full.sizes["latitude"], full.sizes["longitude"]
    land = regions.region_weights(regions.resolve("Africa")[2], full).reshape(ny, nx) > 0
    true = [y for p in (PAST, FUTURE) for y in range(p[0], p[1] + 1)]
    empty = lambda t, fill: xr.DataArray(np.full((len(true), ny, nx), fill, t), dims=("year", "latitude", "longitude"), coords={"year": true, "latitude": full.latitude, "longitude": full.longitude})
    out, removed = {k: empty("float32", np.nan) for k in which}, {n: empty("int32", 0) for n in names if n != "pr"}
    flags = []
    cuts = lambda n, step: [slice(i, min(i + step, n)) for i in range(0, n, step)]
    blocks = [(a, b) for a in cuts(ny, BLOCK[0]) for b in cuts(nx, BLOCK[1]) if land[a, b].any()]
    for i, (a, b) in enumerate(blocks):
        d, lost = load(model, names, a, b)
        flags += [(model, n, y, t, float(d.latitude[p]), float(d.longitude[q]), value, middle, "kept" if keep else "removed") for n, y, t, p, q, value, middle, keep in d.attrs.pop("flags") if land[a, b][p, q]]
        for n in d.data_vars:
            d[n] = d[n].where(xr.DataArray(land[a, b], dims=("latitude", "longitude")))
        for k, x in block(d, which, lost).items():
            out[k].values[:, a, b] = x.values
        keep = [y not in FILLER for y in range(PAST[0], LAST + 1)]
        for n, q in lost.items():
            removed[n].values[:, a, b] = np.where(land[a, b], q[keep], 0)
        if progress:
            progress(i + 1, len(blocks))
    covered = {}
    for n in names:                                                         # cells with input data: the same on every day, which the download checks
        with open_data(cmip6.file(model, "historical", n, PAST[0]), True) as f:
            covered[n] = np.isfinite(f.isel(time=0).values)
    if _stamp(model, names) != before:
        raise RuntimeError("The daily files changed during the calculation. Start it again.")
    listed = output(model, "x").parent / f"temperatures_above_{HIGHEST}_{model}.csv"
    listed.parent.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(flags, columns=["model", "variable", "year", "day_of_year", "latitude", "longitude", "value_degC", "median_of_days_around_degC", "decision"])
    table.sort_values(["variable", "year", "day_of_year", "latitude", "longitude"]).round(2).to_csv(listed, index=False)
    kept = table[table.decision == "kept"].variable.value_counts().to_dict()
    rows, files, notes = [], {}, {}
    for k in which:
        ds = result(k, out[k], model, removed, land=land & covered[needs(k)[0]], kept=kept)
        files[k] = analysis.save(ds, output(model, k))
        years = out[k].assign_attrs(units=unit(k)).to_dataset(name=k)                   # kept after the daily files are gone, to join the models later
        years.attrs = {q: v for q, v in ds.attrs.items() if q != "variable"} | {"content": "value of every year"}
        analysis.save(years, output(model, k).parent / "yearly" / f"{k}_{model}_ssp585_yearly.nc")
        iso = regions.resolve("Africa")[2]
        two = xr.concat([ds.mean_historical, ds.mean_future], pd.Index([PAST[0], FUTURE[0]], name="year"))
        s, cover = compare._mean(two, iso)
        then, now = (float(q) for q in s) if s is not None else (np.nan, np.nan)
        rows.append([k, unit(k), analysis.r(then), analysis.r(now), analysis.r(now - then), analysis.r(100 * (now / then - 1), 1) if k in ("rainfall", "Rx5day") and then > 0 else None, cover, ds.attrs.get("values_removed", 0)])
        if "values_removed_text" in ds.attrs:
            notes[k] = ds.attrs["values_removed_text"]
    return {"region": "Africa", "model": model, "scenario": "SSP5-8.5", "periods": f"{FUTURE[0]}-{FUTURE[1]} against {PAST[0]}-{PAST[1]} of the same model",
            "columns": ["indicator", "unit", "mean_historical", "mean_future", "change", "change_pct", "area_with_values_pct", "daily_values_removed"], "rows": rows, "grid_files": files,
            "map_variables": ["change", "change_pct (rainfall)", "mean_historical", "mean_future"], "values_removed": notes, "suspicious_temperatures": {"above_record": len(table), "kept": sum(kept.values()), "list": str(listed)},
            **({"model_note": KNOWN[model]} if model in KNOWN else {}),
            "reading": "One model and one run: the size and even the sign of a change, above all of rainfall, can differ in other models. The change was not tested. SSP5-8.5 is a scenario with very high emissions, not a forecast."}


if __name__ == "__main__":
    print(json.dumps(compute_projection(sys.argv[1], sys.argv[2:] or None, lambda a, b: print(a, "of", b, file=sys.stderr, flush=True)), indent=1))
