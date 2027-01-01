"""Climatology, anomaly and trend for free years and months, series, two data sets side by side, and extremes that come together.

Everything rests on the calculations of the other modules: analysis.yearly (values of every year), compare (regional means and index files),
variability (tests) and drought (SPI). This module only puts them together for a free choice of years, months and regions.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import xarray as xr

from . import analysis, compare, drought, indices, names, regions, variability
from .config import ARID_MM, BASE, BASE_TAG, BASELINE, DATA, MONTHLY, MONTH_NAMES, OUTPUTS, SEASON_MM, open_data, season_name, year_file

BASIC, r = compare.BASIC, analysis.r
SUBJECTS = ("year_anomaly", "free_trend", "dataset_difference", "compound")        # map styles in maps.extra
NORMAL, LEAST_TREND, SHORT_TREND = 30, 10, 30                                      # years
AGREE = {"rainfall": ("CHIRPS v3.0", "GPCC v2025"), "tmean": ("ERA5", "AgERA5 (mean of Tmax and Tmin)")}


# ------------------------------------------------------------------ the request

def _span(years, what, end, least=1) -> tuple[int, int]:
    try:
        a, b = (int(y) for y in years)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be two years, for example [1991, 2020].") from None
    if not 1981 <= a <= b <= end:
        raise ValueError(f"The {what} {a}-{b} is not inside the data, which cover 1981-{end}.")
    if b - a + 1 < least:
        raise ValueError(f"The {what} {a}-{b} is too short; it needs at least {least} years.")
    return a, b


def plan(region, indicators=None, season="annual", months=None, end_year=None) -> dict:
    """Region, indicators and season, checked before any work starts. months, if given, takes the place of season."""
    if months:
        if season != "annual":
            raise ValueError("Give either season or months.")
        season = season_name(months)
    ask = compare.plan([region], indicators or ["rainfall"], "annual", min(1981, BASE[0]), None)
    end = min(end_year or ask["end_year"], ask["end_year"])
    if season != "annual":
        analysis.season_months(season)
        if odd := [k for k in ask["indicators"] if k not in BASIC]:
            raise ValueError(f"{', '.join(odd)} is an index of the full year, so it has no season. Leave season and months out, or ask for rainfall, tmax, tmin or tmean.")
    return {"place": ask["places"][0], "indicators": ask["indicators"], "season": season, "end_year": end, "data_end": ask["end_year"]}


def _values(k, place, season, end) -> xr.DataArray:
    """The value of every year in the cells of the region that have all years."""
    given, rid, label, iso = place
    near = lambda x: compare._cut(x, iso)
    x = analysis.yearly(BASIC[k][0], season, 1981, end, cut=near) if k in BASIC else compare._index_field(k, given, rid, iso, 1981, end)
    if np.isnan(x.values[0]).all():
        x = x.isel(year=slice(1, None))                                             # spells and seasons that run over the year end have no first year
    w = regions.region_weights(iso, x)[0].reshape(x.shape[1:])
    return x.where(xr.DataArray(w > 0, dims=("latitude", "longitude")))


def _unit(k) -> str:
    return BASIC[k][1] if k in BASIC else indices.INDICES[k][2]


def _inputs(k) -> list[str]:
    return [BASIC[k][0]] if k in BASIC else sorted(indices.required_variables([k]))


def _dry(k, iso, season, mean, a, b):
    """Rainfall: cells too dry for a ratio or a test, by the mean of the year and of the season over the same years."""
    if k != "rainfall":
        return None, None
    year = analysis.yearly("pr", "annual", 1981, b, cut=lambda x: compare._cut(x, iso)).sel(year=slice(a, b)).mean("year")
    return (year < ARID_MM).values, (mean < SEASON_MM).values


def _reasons(ds, seen, arid, dry):
    return analysis.with_reasons(ds, seen, **({} if arid is None else {"ARID": arid, "DRY_SEASON": dry}))


def _save(ds, kind, k, place, season, name, end, **settings) -> str:
    """One result file with its origin. The indicator is in the attribute `index`; `variable` names the map style."""
    _, rid, label, _ = place
    ds.attrs = {"region": label, "season": season, "index": k, **ds.attrs, **analysis.provenance(_inputs(k), 1981, end, analysis=kind, indicator=k, season=season, region=rid, **settings)}
    return analysis.save(ds, OUTPUTS / kind.replace(" ", "_") / rid / f"{names.slug(k, 30) if k not in BASIC else k}_{names.slug(season)}_{name}{BASE_TAG}.nc")


def _regional(field, iso, k, notes):
    s, cover = compare._mean(field, iso)
    if s is None or cover < compare.MIN_COVERAGE:
        notes[k] = f"Less than {compare.MIN_COVERAGE:.0f} % of the land has values in all years, so no regional value is given."
        return None, cover
    return s, cover


def _notes(ind, first) -> dict:
    out = {}
    if set(ind) & set(analysis.DAILY_LIMITED):
        out["daily"] = "Daily rainfall timing comes from ERA5, so indices of heavy rain and dry spells are less certain than totals."
    if "rainfall" in ind and first < 1985:
        out["early"] = "CHIRPS holds ERA5 rainfall for all of 1981 and about half of 1982 and 1984, so rainfall of these years is less certain."
    if set(ind) & indices.CALIBRATED:
        out["calibration"] = f"Percentiles, SPI and SPEI in the indices keep the baseline {BASE[0]}-{BASE[1]}."
    return out


# ------------------------------------------------------------------ climatology, anomaly, trend

def plan_climatology(region, indicators=None, period=None, season="annual", months=None) -> dict:
    ask = plan(region, indicators, season, months)
    return ask | {"period": _span(period or BASE, "period", ask["end_year"], 10)}


def compute_climatology(region="Africa", indicators=None, period=None, season="annual", months=None, progress=None) -> dict:
    """Mean, spread and usual range over free years and months."""
    ask = plan_climatology(region, indicators, period, season, months)
    place, season, (a, b), end = ask["place"], ask["season"], ask["period"], ask["data_end"]
    iso, rid, rows, files, notes, cycle = place[3], place[1], [], {}, _notes(ask["indicators"], ask["period"][0]), {}
    for i, k in enumerate(ask["indicators"]):
        x = _values(k, place, season, end).sel(year=slice(a, b))
        seen = x.notnull().all("year").values
        q, unit = x.where(xr.DataArray(seen, dims=("latitude", "longitude"))), _unit(k)
        mean, sd, when = q.mean("year"), q.std("year", ddof=1), f"{a}-{b}"
        if k in BASIC:
            ds = xr.Dataset({"mean": mean.assign_attrs(units=unit, long_name=f"Mean {when}", period=when), "std": sd.assign_attrs(units=unit, long_name="Interannual standard deviation", period=when)})
            arid, dry = _dry(k, iso, season, mean, a, b)
            if k == "rainfall":
                ds["cv"] = (100 * sd / mean).where(xr.DataArray(~arid & ~dry, dims=mean.dims)).assign_attrs(units="%", long_name="Coefficient of variation", period=when)
            ds.attrs = {"variable": k, "baseline": when, "baseline_years_used": when, "years": when}
            files[k] = _save(_reasons(ds, seen, arid, dry), "climatology", k, place, season, when, end, period=when)
            m = xr.concat([compare._cut(analysis._monthly(BASIC[k][0], y), iso).assign_coords(year=y) for y in range(a, b + 1)], "year")
            if k != "rainfall":
                m = m / xr.DataArray([[pd.Period(f"{y}-{n:02d}").days_in_month for n in m.month.values] for y in m.year.values], dims=("year", "month"), coords={"year": m.year, "month": m.month})
            m, _ = compare._mean(m, iso)
            if m is not None:
                cycle[k] = [r(v, 1) for v in m.mean("year").values]
        else:
            files[k] = _index_path(k, place, end)
        s, cover = _regional(x, iso, k, notes)
        if s is not None:
            v = s.dropna("year").values
            sdv = float(v.std(ddof=1))
            rows.append([k, unit, len(v), r(v.mean()), r(sdv), r(100 * sdv / v.mean(), 1) if unit == "mm" and v.mean() > 0 else None, r(np.quantile(v, .1)), r(np.quantile(v, .9)), cover])
        if progress:
            progress(i + 1, len(ask["indicators"]))
    if b - a + 1 < NORMAL:
        notes["short"] = f"{b - a + 1} years; a climatological normal needs {NORMAL}. Call it the mean of these years, not the normal."
    if any(k not in BASIC for k in files):
        notes["maps"] = f"The file of an index holds every year: give make_map start_year={a} and end_year={b}."
    return {"region": place[2], "period": f"{a}-{b}", "season": season, "columns": ["indicator", "unit", "years", "mean", "standard_deviation", "cv_pct", "dry_or_cool_year_10pct", "wet_or_warm_year_90pct", "area_with_values_pct"],
            "rows": rows, **({"mean_of_each_month_january_to_december": cycle} if cycle else {}), "grid_files": files, "notes": notes}


def _index_path(k, place, end) -> str:
    """The file that compare._index_field has read: the region's own, else that of Africa."""
    f = analysis.index_file(k, place[1], 1981, end, 1, None)
    return str(f if f.exists() else analysis.index_file(k, "africa", 1981, end, 1, None))


def plan_anomaly(region, year, indicators=None, reference=None, season="annual", months=None) -> dict:
    ask = plan(region, indicators, season, months)
    if not 1981 <= int(year) <= ask["end_year"]:
        raise ValueError(f"The year {year} is not complete on disk; the data cover 1981-{ask['end_year']}. For a finished month of the present year use analyze_month.")
    return ask | {"year": int(year), "reference": _span(reference or BASE, "reference", ask["end_year"], 10)}


def compute_anomaly(region, year, indicators=None, reference=None, season="annual", months=None, progress=None) -> dict:
    """One year, season or month against the mean of a reference period."""
    ask = plan_anomaly(region, year, indicators, reference, season, months)
    place, season, (a, b), end, year = ask["place"], ask["season"], ask["reference"], ask["data_end"], ask["year"]
    iso, rows, files, notes = place[3], [], {}, _notes(ask["indicators"], a)
    for i, k in enumerate(ask["indicators"]):
        x, unit = _values(k, place, season, end), _unit(k)
        if year not in x.year.values:
            raise ValueError(f"{k} has no value for {season} {year}, because it needs months of {year - 1}.")
        ref, now = x.sel(year=slice(a, b)), x.sel(year=year, drop=True)
        seen = (ref.notnull().all("year") & now.notnull()).values
        here = xr.DataArray(seen, dims=now.dims)
        mean, sd, vs = ref.mean("year").where(here), ref.std("year", ddof=1).where(here), f"{year}_vs_{a}-{b}"
        arid, dry = _dry(k, iso, season, mean, a, b)
        diff, against = (now - mean).where(here), f"{year} minus {a}-{b}"
        ds = xr.Dataset({"anomaly": diff.assign_attrs(units=unit, long_name=against, period=vs),
                         "anomaly_sd": (diff / sd.where(sd > 0)).assign_attrs(units="1", long_name=f"{against}, in standard deviations of {a}-{b}", period=vs)})
        if k == "rainfall":
            wet = xr.DataArray(~arid & ~dry, dims=now.dims)
            ds["anomaly_pct"] = (100 * diff / mean).where(wet).assign_attrs(units="%", long_name=against, period=vs)
            ds["anomaly_sd"] = ds.anomaly_sd.where(wet)
        ds.attrs = {"variable": "year_anomaly", "baseline": f"{a}-{b}", "years": str(year)}
        files[k] = _save(_reasons(ds, seen, arid, dry), "anomaly", k, place, season, vs, end, year=year, reference=f"{a}-{b}")
        s, cover = _regional(x, iso, k, notes)
        if s is not None:
            s = s.dropna("year")
            v, m, d = float(s.sel(year=year)), float(s.sel(year=slice(a, b)).mean()), float(s.sel(year=slice(a, b)).std(ddof=1))
            rows.append([k, unit, r(v), r(m), r(v - m), r(100 * (v / m - 1), 1) if unit == "mm" and m > 0 else None, r((v - m) / d, 1) if d > 0 else None, f"{int((s.values < v).sum()) + 1} of {s.sizes['year']}", cover])
        if progress:
            progress(i + 1, len(ask["indicators"]))
    notes["reading"] = "The rank counts from the lowest of all years. One year says nothing about a trend, and an anomaly is not a test."
    if a <= year <= b:
        notes["overlap"] = f"{year} is one of the years of the reference."
    return {"region": place[2], "year": year, "season": season, "reference": f"{a}-{b}", "columns": ["indicator", "unit", "value", "reference_mean", "difference", "difference_pct", "difference_in_sd", "rank_from_lowest", "area_with_values_pct"],
            "rows": rows, "grid_files": files, "map_variables": ["anomaly", "anomaly_sd", "anomaly_pct (rainfall)"], "notes": notes}


def plan_trend(region, indicators=None, start_year=1981, end_year=None, season="annual", months=None) -> dict:
    ask = plan(region, indicators, season, months)
    return ask | {"years": _span([start_year, end_year or ask["end_year"]], "trend period", ask["end_year"], LEAST_TREND)}


def compute_trend(region="Africa", indicators=None, start_year=1981, end_year=None, season="annual", months=None, trend_method="hamed_rao", progress=None) -> dict:
    """Sen's slope and Mann-Kendall test for free years and months, of rainfall, temperature or a yearly index."""
    ask = plan_trend(region, indicators, start_year, end_year, season, months)
    place, season, (a, b), end = ask["place"], ask["season"], ask["years"], ask["data_end"]
    iso, rows, files, notes, others = place[3], [], {}, _notes(ask["indicators"], a), {}
    for i, k in enumerate(ask["indicators"]):
        x, unit = _values(k, place, season, end).sel(year=slice(a, b)), _unit(k)
        if x.sizes["year"] < LEAST_TREND:
            raise ValueError(f"{k} has only {x.sizes['year']} years with values in {a}-{b}; a trend needs at least {LEAST_TREND}.")
        seen, mean = x.notnull().all("year").values, x.mean("year", skipna=False)
        t = variability.trend(x, trend_method)
        years = f"{int(x.year[0])}-{int(x.year[-1])}"
        arid, dry = _dry(k, iso, season, mean, a, b)
        tested = np.isfinite(t.p_value.values) & (True if arid is None else ~arid & ~dry)
        sig, limit = variability.fdr(t.p_value.values, tested)
        ds = xr.Dataset({"slope_per_decade": t.slope_per_decade.assign_attrs(units=f"{unit}/decade", long_name=f"Sen's slope {years}", period=years),
                         "p_value": t.p_value.assign_attrs(units="1", long_name=f"Mann-Kendall p-value ({trend_method})"),
                         "significant": (mean.dims, np.where(tested, sig, -1).astype("int8"), {"long_name": "Significant trend after false discovery rate correction (10 %)", "p_limit": limit, "flag_values": "-1 not tested, 0 no, 1 yes"})})
        for q in ("slope_low", "slope_high"):
            if q in t:
                ds[q] = t[q].assign_attrs(units=f"{unit}/decade", long_name=f"{'Lower' if q == 'slope_low' else 'Upper'} 95 % confidence limit of Sen's slope", period=years)
        if k == "rainfall":
            ds["slope_pct_per_decade"] = (100 * ds.slope_per_decade / mean).where(xr.DataArray(~arid & ~dry, dims=mean.dims)).assign_attrs(units="%/decade", long_name=f"Sen's slope {years} as a share of the mean", period=years)
        ds.attrs = {"variable": "free_trend", "baseline": years, "years": years}
        files[k] = _save(_reasons(ds, seen, arid, dry), "trend", k, place, season, f"{a}-{b}_{trend_method}", end, trend_years=years, trend_method=trend_method)
        s, cover = _regional(x, iso, k, notes)
        w = regions.region_weights(iso, x)[0].reshape(seen.shape)
        part = lambda q: r(100 * w[q].sum() / w[tested].sum(), 1) if tested.any() else None
        up = ds.slope_per_decade.values > 0
        if s is not None:
            s = s.dropna("year")
            u = variability.trend(s, trend_method)
            lim = variability.sen_interval(s.values, s.year.values)
            rows.append([k, unit, years, r(u.slope_per_decade, 3), r(lim["low"], 3), r(lim["high"], 3), analysis._p(u.p_value), part((sig == 1) & tested & up), part((sig == 1) & tested & ~up), cover])
            if s.sizes["year"] >= 20:
                others[k] = [{"years": f"{q}-{b}", "per_decade": r(z["slope"], 3), "p": analysis._p(z["p"])} for q in range(a + 5, min(a + 11, b - 18), 5) for z in [variability.sen_interval(s.sel(year=slice(q, b)).values, s.sel(year=slice(q, b)).year.values)]]
        if progress:
            progress(i + 1, len(ask["indicators"]))
    n = b - a + 1
    if n < SHORT_TREND:
        notes["short"] = f"{n} years: slow natural swings can make or hide such a trend. Do not present it as climate change."
    notes["test"] = "p is for the regional mean and is not corrected for several indicators. The shares of area are significant at a false discovery rate of 10 % and refer to the tested area. If the years were chosen after looking at the data, p is too small."
    return {"region": place[2], "season": season, "method": trend_method, "columns": ["indicator", "unit", "years", "trend_per_decade", "low_95", "high_95", "p_value", "area_significant_increase_pct", "area_significant_decrease_pct", "area_with_values_pct"],
            "rows": rows, "later_start": others, "grid_files": files, "notes": notes}


# ------------------------------------------------------------------ series

DAILY = {"rainfall": "pr", "tmax": "tasmax", "tmin": "tasmin"}
SERIES_MOST = 20


def plan_series(region_list, indicators=None, frequency="monthly", start_year=1981, end_year=None) -> dict:
    ind = list(dict.fromkeys(indicators or ["rainfall"]))
    known = DAILY if frequency == "daily" else BASIC
    if frequency not in ("daily", "monthly"):
        raise ValueError("frequency must be 'daily' or 'monthly'. Yearly and seasonal values come from compare_regions.")
    if bad := [k for k in ind if k not in known]:
        raise ValueError(f"{', '.join(bad)} has no {frequency} series. Use {', '.join(known)}." + (" Yearly indices come from compare_regions." if set(bad) & set(indices.INDICES) else ""))
    places = {q[0]: (g, *q) for g in dict.fromkeys(region_list) for q in [regions.resolve(g)]}
    if not 1 <= len(places) <= SERIES_MOST:
        raise ValueError(f"Give 1 to {SERIES_MOST} regions.")
    used = [BASIC[k][0] for k in ind]
    end = end_year or analysis.last_year(used)
    analysis.need(used, start_year, end)
    if any(k in MONTHLY for k in used) and frequency == "daily":
        raise ValueError("ERA5 mean temperature is monthly.")
    return {"places": list(places.values()), "indicators": ind, "years": (start_year, end)}


def extract_timeseries(region_list, indicators=None, frequency="monthly", start_year=1981, end_year=None, work=None, progress=None) -> dict:
    """Daily or monthly means of regions or places as one CSV file."""
    ask = plan_series(region_list, indicators, frequency, start_year, end_year)
    places, ind, (a, b) = ask["places"], ask["indicators"], ask["years"]
    analysis.checked([DAILY[k] if frequency == "daily" else BASIC[k][0] for k in ind], a, b)
    cols, notes, step, total = {}, {}, 0, len(ind) * (b - a + 1)
    near = lambda x: compare._cut(x, *(p[3] for p in places))
    for k in ind:
        parts = []
        for y in range(a, b + 1):
            if frequency == "daily":
                with open_data(year_file(DAILY[k], y), True) as f:
                    x = near(f).load()
            else:
                m = near(analysis._monthly(BASIC[k][0], y))
                x = m.rename(month="time").assign_coords(time=pd.to_datetime([f"{y}-{n:02d}-01" for n in m.month.values]))
                if k != "rainfall":
                    x = x / x.time.dt.days_in_month
            parts.append([(p, *compare._mean(x, p[3])) for p in places])
            step += 1
            if progress:
                progress(step, total)
        for i, p in enumerate(places):
            got = [q[i] for q in parts]
            cover = min(c for _, _, c in got)
            if any(s is None for _, s, _ in got) or cover < compare.MIN_COVERAGE:
                notes[f"{p[2]}, {k}"] = f"Less than {compare.MIN_COVERAGE:.0f} % of the land has values, so there is no series."
                continue
            cols[f"{p[2]} | {k} ({'mm' if k == 'rainfall' else 'degC'})"] = xr.concat([s for _, s, _ in got], "time").to_series()
    if not cols:
        raise ValueError("None of these regions has a value.")
    t = pd.DataFrame(cols)
    t.index = t.index.strftime("%Y-%m-%d" if frequency == "daily" else "%Y-%m")
    folder = OUTPUTS / "series" / names.work_folder(work, places[0][2] if len(places) == 1 else f"{len(places)} regions", "series")
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{names.today()}_{folder.name[11:]}_{frequency}_{a}-{b}"
    f = folder / f"{stem}.csv"
    t.round(3).to_csv(f, index_label="date", encoding="utf-8-sig")
    if any(regions.is_point(p[1]) for p in places):
        notes["places"] = "The values of a place are those of its grid cell of 0.25 degrees (about 28 km), not of a station."
    if frequency == "daily" and "rainfall" in ind:
        notes["daily"] = "CHIRPS daily amounts are 5-day totals divided with ERA5 timing. A regional mean also smooths rain: do not count wet days or dry spells from it; use the indices."
    info = analysis.provenance([BASIC[k][0] for k in ind], a, b, analysis="series", frequency=frequency, regions=[p[1] for p in places], indicators=ind)
    (folder / f"{stem}_about.json").write_text(json.dumps({"regions": [p[2] for p in places], "notes": notes, **info}, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"folder": str(folder), "file": f.name, "frequency": frequency, "years": f"{a}-{b}", "rows": len(t), "series": [{"name": c, "mean": r(v.mean()), "lowest": [v.idxmin(), r(v.min())], "highest": [v.idxmax(), r(v.max())]} for c, v in t.items()][:30], "notes": notes}


# ------------------------------------------------------------------ two data sets

def gpcc_file():
    return DATA / "raw" / "compare" / "gpcc_africa.nc"                              # made by gpcc.download


def pair(k, season, iso=None) -> dict:
    """Two data sets for the same quantity, as values of every year on the 0.25 degree grid. GPCC has cells of 1 degree, so there CHIRPS is averaged first and every
    small cell repeats the value of its large one."""
    if k == "tmean":
        end = analysis.last_year(["tas", "tasmax", "tasmin"])
        cut = (lambda x: x) if iso is None else (lambda x: compare._cut(x, iso))
        one = analysis.yearly("tas", season, 1981, end, cut=cut)
        two = (analysis.yearly("tasmax", season, 1981, end, cut=cut) + analysis.yearly("tasmin", season, 1981, end, cut=cut)) / 2
        return {"one": one, "two": two, "inputs": ["tas", "tasmax", "tasmin"], "end": end, "gauged": None,
                "second": "; second data set: AgERA5 v2.0, mean of the daily maximum and minimum", "limit": "AgERA5 is made from ERA5, so the two are not independent, and the mean of maximum and minimum is not the mean of all hours."}
    if k != "rainfall":
        raise ValueError(f"There are two data sets for rainfall and tmean only, not for {k}.")
    f = gpcc_file()
    if not f.exists():
        raise ValueError(f"The gauge data are not on this computer. Run download_data with dataset='gpcc' (about 180 MB, some minutes).")
    with open_data(f) as g:
        g = g.load()
    t = pd.date_range("1981-01-01", periods=g.sizes["time"], freq="MS")
    g = g.rename(lat="latitude", lon="longitude").assign_coords(time=t) if "lat" in g.dims else g
    end = min(int(t[-1].year) - (t[-1].month < 12), analysis.last_year(["pr"]))             # whole years only
    one = analysis.yearly("pr", season, 1981, end)
    if one.sizes["latitude"] % 4 or one.sizes["longitude"] % 4:
        raise ValueError("The comparison with GPCC needs the full Africa grid.")
    big = one.coarsen(latitude=4, longitude=4)
    small = big.mean().where(one.notnull().all("year").coarsen(latitude=4, longitude=4).sum() >= 8)
    if not (np.allclose(small.latitude, g.latitude) and np.allclose(small.longitude, g.longitude)):
        raise ValueError("The cells of GPCC do not match the grid of CHIRPS.")
    months = range(1, 13) if season == "annual" else analysis.season_months(season)
    before = [] if season == "annual" else analysis.previous_year_months(season)
    q = g.precip.isel(time=np.isin(t.month, list(months)))
    label = xr.DataArray(q.time.dt.year.values + np.isin(q.time.dt.month.values, before), dims="time", name="year")
    two = q.assign_coords(year=label).groupby("year").sum("time", skipna=False).sel(year=one.year)
    if season == "annual":
        two = two / xr.DataArray([366 if pd.Timestamp(f"{y}-01-01").is_leap_year else 365 for y in two.year.values], dims="year", coords={"year": two.year}) * 365.25

    def fine(x):
        v = np.repeat(np.repeat(x.transpose(..., "latitude", "longitude").values, 4, -2), 4, -1)
        return xr.DataArray(v, dims=(*x.dims[:-2], "latitude", "longitude"), coords={**({"year": x.year} if "year" in x.dims else {}), "latitude": one.latitude, "longitude": one.longitude}).where(one.isel(year=0, drop=True).notnull())
    gauge = lambda a, b: fine(((g.gauge.sel(time=slice(str(a), str(b))) >= 1).mean("time") >= 0.5).astype("float32"))
    return {"one": fine(small), "two": fine(two), "inputs": ["pr"], "end": end, "gauged": {"1981-1990": gauge(1981, 1990), f"{end - 9}-{end}": gauge(end - 9, end)},
            "second": "; second data set: GPCC monthly analysis v2025 (rain gauges only, 1°), Deutscher Wetterdienst", "limit": "CHIRPS and GPCC share some gauges, so they are not fully independent. GPCC fills cells without gauges from their surroundings, so agreement there proves little."}


def gauged_area(p, iso) -> dict:
    """Share of the land in cells of 1 degree with at least one gauge in half of the months."""
    if not p["gauged"]:
        return {}
    out = {}
    for when, x in p["gauged"].items():
        w = regions.region_weights(iso, x)[0]
        out[when] = r(100 * (np.nan_to_num(x.values.ravel()) * w).sum() / max(w[np.isfinite(x.values.ravel())].sum(), 1e-9), 1)
    return out


MEAN_DIFF = 10, 25                                                                 # percent: good up to the first, weak above the second
SUPPORT = ("weakly supported", "partly supported", "better supported")


def _overlap(one, two) -> np.ndarray:
    """Cells in which the 95 % intervals of the two trends overlap. Cells of 1 degree repeat their values, so each series is tested once."""
    y = one.year.values.astype(float)
    v = np.concatenate([one.values, two.values]).reshape(2 * len(y), -1)
    at = np.flatnonzero(np.isfinite(v).all(0))
    u, back = np.unique(v[:, at].astype("float32"), axis=1, return_inverse=True)
    out, good = np.zeros(v.shape[1], bool), np.zeros(u.shape[1], bool)
    for k in range(0, u.shape[1], 2000):
        a, b = (variability._hamed_rao(q[:, k:k + 2000].astype("float64"), y, level=0.95) for q in (u[:len(y)], u[len(y):]))
        good[k:k + 2000] = (a[2] <= b[3]) & (b[2] <= a[3])
    out[at] = good[np.ravel(back)]
    return out.reshape(one.shape[1:])


def reliability(ds, gauged, one, two, good) -> dict[str, np.ndarray]:
    """How well other data support the rainfall of a cell: four questions, each 2 (good), 1 or 0 (weak), and the lowest of them. The limits of gauges and correlation are those of assess_data_confidence."""
    from .knowledge import AGREES
    early, late = (np.nan_to_num(x.sel(latitude=ds.latitude, longitude=ds.longitude).values) > 0.5 for x in gauged.values())
    c, d = ds.correlation.values, np.abs(ds.difference_pct.values)
    with np.errstate(invalid="ignore"):
        q = {"gauges": np.where(late, 2, np.where(early, 1, 0)), "correlation": (c >= AGREES[0]).astype(int) + (c >= AGREES[1]), "mean": (d <= MEAN_DIFF[0]).astype(int) + (d <= MEAN_DIFF[1]), "trend": 1 + _overlap(one, two).astype(int)}
    q["all"] = np.minimum.reduce(list(q.values()))
    return {k: np.where(good, v, np.nan).astype("float32") for k, v in q.items()}


def _corr(a, b):
    a, b = a - a.mean("year"), b - b.mean("year")
    d = np.sqrt((a ** 2).sum("year") * (b ** 2).sum("year"))
    return (a * b).sum("year") / d.where(d > 0)


def compare_datasets(region="Africa", indicator="rainfall", season="annual", months=None, start_year=1981, end_year=None, progress=None) -> dict:
    """Agreement and differences of two data sets for the same quantity."""
    if indicator not in AGREE:
        raise ValueError(f"There are two data sets for {' and '.join(AGREE)} only.")
    ask = plan(region, [indicator], season, months)
    place, season, k = ask["place"], ask["season"], indicator
    _, rid, label, iso = place
    p = pair(k, season, iso)
    a, b = _span([start_year, end_year or p["end"]], "period", p["end"], LEAST_TREND)
    one, two = (compare._cut(p[q], iso).sel(year=slice(a, b)) for q in ("one", "two"))
    w = xr.DataArray(regions.region_weights(iso, one)[0].reshape(one.shape[1:]) > 0, dims=("latitude", "longitude"))
    seen = one.notnull().all("year") & two.notnull().all("year") & w
    one, two = one.where(seen), two.where(seen)
    if not bool(seen.any()):
        raise ValueError(f"The two data sets have no common cells in {label}.")
    if progress:
        progress(1, 3)
    unit, (n1, n2) = BASIC[k][1], AGREE[k]
    m1, m2, when = one.mean("year"), two.mean("year"), f"{int(one.year[0])}-{int(one.year[-1])}"
    ds = xr.Dataset({"difference": (m1 - m2).assign_attrs(units=unit, long_name=f"{n1} minus {n2}, mean {when}", period=when), "correlation": _corr(one, two).assign_attrs(units="1", long_name=f"Correlation of the yearly values, {when}", period=when)})
    arid = dry = None
    if k == "rainfall":
        arid, dry = _dry(k, iso, season, m1, a, b)
        good = xr.DataArray(~arid & ~dry, dims=m1.dims)
        ds["difference_pct"] = (100 * (m1 - m2) / m2.where(m2 > 0)).where(good).assign_attrs(units="%", long_name=f"{n1} minus {n2}, mean {when}", period=when)
        ds["correlation"] = ds.correlation.where(good)
        support = reliability(ds, p["gauged"], one, two, good.values & seen.values)
        ds["reliability"] = (m1.dims, support["all"], {"units": "class", "long_name": "Support of the rainfall data by rain gauges and a second data set: " + ", ".join(f"{i} {t}" for i, t in enumerate(SUPPORT)), "period": when})
        ds["gauge_support"] = (m1.dims, support["gauges"], {"units": "class", "long_name": f"Rain gauge in the cell of 1 degree: 2 in {list(p['gauged'])[-1]}, 1 only in 1981-1990, 0 in neither", "period": when})
    ds.attrs = {"variable": "dataset_difference", "baseline": when, "years": when, "second_source": p["second"], "datasets": f"{n1}; {n2}"}
    ds = _reasons(ds, seen.values, arid, dry)
    _, rid, label, _ = place
    ds.attrs |= {"region": label, "season": season, "index": k, **analysis.provenance(p["inputs"], 1981, p["end"], analysis="data set comparison", indicator=k, season=season, region=rid, period=when)}
    if k == "rainfall":
        from .quality import file_sha256
        ds.attrs["second_sha256"] = file_sha256(gpcc_file())
    f = analysis.save(ds, OUTPUTS / "datasets" / rid / f"{k}_{names.slug(season)}_{when}{BASE_TAG}.nc")
    if progress:
        progress(2, 3)
    s, cover = compare._mean(one, iso)
    u, _ = compare._mean(two, iso)
    t1, t2 = (variability.sen_interval(q.values, q.year.values) for q in (s, u))
    d = s.values - u.values
    trend = lambda n, m, t: [n, r(m), r(t["slope"], 3), r(t["low"], 3), r(t["high"], 3), analysis._p(t["p"])]
    alike = "the same sign, and the intervals overlap" if t1["slope"] * t2["slope"] > 0 and t1["low"] <= t2["high"] and t2["low"] <= t1["high"] else "the same sign, but intervals that do not overlap" if t1["slope"] * t2["slope"] > 0 else "opposite signs"
    out = {"region": label, "indicator": k, "season": season, "years": when, "unit": unit, "columns": ["data_set", "mean", "trend_per_decade", "low_95", "high_95", "p_value"], "rows": [trend(n1, s.mean(), t1), trend(n2, u.mean(), t2)],
           "agreement": {"mean_difference": r(d.mean()), **({"mean_difference_pct": r(100 * d.mean() / float(u.mean()), 1)} if k == "rainfall" and float(u.mean()) > 0 else {}), "typical_difference_of_a_year": r(np.sqrt((d ** 2).mean())),
                         "correlation_of_yearly_values": r(np.corrcoef(s.values, u.values)[0, 1]), "trends": f"The trends have {alike}."},
           "area_compared_pct": cover, "grid_file": f, "map_variables": [v for v in ds.data_vars], "notes": {"independence": p["limit"], "reading": "Agreement shows that a result does not hang on one data set. It does not show that either is right."}}
    if g := gauged_area(p, iso):
        out["area_with_gauges_pct"] = g
        ww = w.values * regions.region_weights(iso, one)[0].reshape(w.shape)
        part = lambda q: r(100 * float(ww[q].sum() / ww[np.isfinite(support["all"])].sum()), 1)
        if np.isfinite(support["all"]).any():
            out["reliability"] = {"area_pct": {t: part(support["all"] == i) for i, t in enumerate(SUPPORT)}, "area_weak_pct_by_question": {k: part(support[k] == 0) for k in ("gauges", "correlation", "mean")} | {"trend intervals do not overlap": part(support["trend"] == 1)},
                                  "how": f"Fixed rules, the weakest of four points decides. Gauges: good if the cell of 1 degree has one now, weak if it had none in 1981-1990 either. Correlation as in assess_data_confidence. Means: good within {MEAN_DIFF[0]} %, weak beyond {MEAN_DIFF[1]} %. Trends: partly supported at most if the 95 % intervals do not overlap. Map it with variable='reliability'."}
        out["notes"]["cells"] = "Both are compared on cells of 1 degree; in the file, 16 small cells share one value. area_with_gauges: cells with at least one gauge in half of the months."
    if progress:
        progress(3, 3)
    return out


# ------------------------------------------------------------------ extremes that come together

EVENTS = {"hot_dry": ("Hot and dry", "dry", "SPI-{n} of -1 or lower"), "hot_wet": ("Hot and wet", "wet", "SPI-{n} of +1 or higher")}
HOT_PCT = 90


def plan_compound(region, event="hot_dry", scale=3, end_year=None) -> dict:
    if event not in EVENTS:
        raise ValueError(f"event must be one of {', '.join(EVENTS)}.")
    if scale not in (1, 3, 6, 12):
        raise ValueError("scale must be 1, 3, 6 or 12 months.")
    place = (region, *regions.resolve(region))
    end = end_year or analysis.last_year(["pr", "tasmax"])
    analysis.need(["pr", "tasmax"], 1981, end)
    if end < BASE[1] + 5:
        raise ValueError(f"At least five years after the baseline {BASE[0]}-{BASE[1]} are needed.")
    return {"place": place, "end_year": end}


def analyze_compound_events(region="Africa", event="hot_dry", scale=3, end_year=None, progress=None) -> dict:
    """Months that are hot and dry (or hot and wet) at the same place: how often, how that changed, and what each part contributes."""
    ask = plan_compound(region, event, scale, end_year)
    place, end = ask["place"], ask["end_year"]
    analysis.checked(["pr", "tasmax"], 1981, end)
    _, rid, label, iso = place
    stack = lambda v: xr.concat([(lambda m: m.rename(month="time").assign_coords(time=pd.to_datetime([f"{y}-{n:02d}-01" for n in m.month.values])))(compare._cut(analysis._monthly(v, y), iso)) for y in range(1981, end + 1)], "time").astype("float32")
    rain, heat = stack("pr"), stack("tasmax")
    heat = heat / heat.time.dt.days_in_month
    w = regions.region_weights(iso, rain)[0].reshape(rain.shape[1:])
    seen = (w > 0) & rain.notnull().all("time").values & heat.notnull().all("time").values
    if not seen.any():
        raise ValueError(f"{label} has no land cells with complete data.")
    here = xr.DataArray(seen, dims=("latitude", "longitude"))
    spi = drought.monthly_spi(rain.where(here), scale).values
    arid = np.nansum(rain.sel(time=slice(*BASELINE)).values, 0) / (BASE[1] - BASE[0] + 1) < ARID_MM
    spi[:, arid | ~seen] = np.nan
    if progress:
        progress(1, 3)
    t = pd.DatetimeIndex(rain.time.values)
    old, new, h = (t.year >= BASE[0]) & (t.year <= BASE[1]), t.year > BASE[1], heat.values
    hot = np.zeros(h.shape, bool)
    for m in range(1, 13):
        i = t.month == m
        hot[i] = h[i] > np.quantile(h[i & old], HOT_PCT / 100, axis=0)
    ok = np.isfinite(spi)
    part = ok & ((spi <= -1) if event == "hot_dry" else (spi >= 1))
    both, hot = part & hot, hot & ok
    share = lambda q, when: np.where((n := ok[when].sum(0)) >= 0.25 * when.sum(), 100 * q[when].sum(0) / np.maximum(n, 1), np.nan)
    b0, b1, h0, h1, p0, p1 = (share(q, z) for q in (both, hot, part) for z in (old, new))
    x0, x1 = f"{BASE[0]}-{BASE[1]}", f"{BASE[1] + 1}-{end}"
    dims, coords = ("latitude", "longitude"), {k: rain[k] for k in ("latitude", "longitude")}
    put = lambda v, text, when, unit="%": xr.DataArray(v.astype("float32"), dims=dims, coords=coords, attrs={"units": unit, "long_name": text, "period": when})
    name, word, rule = EVENTS[event]
    ds = xr.Dataset({"share_baseline": put(b0, f"{name} months, {x0}", x0), "share_recent": put(b1, f"{name} months, {x1}", x1), "share_change": put(b1 - b0, f"{name} months, {x1} minus {x0}", f"{x1}_vs_{x0}", "percentage points")})
    gone = np.isnan(b0)
    ds = analysis.with_reasons(ds, seen, ARID=arid, DRY_SEASON=gone)
    ds.attrs = {"variable": "compound", "index": event, "scale": scale, "region": label, "season": "annual", "baseline": x0,
                **analysis.provenance(["pr", "tasmax"], 1981, end, analysis="compound events", event=event, scale=scale, region=rid)}
    f = analysis.save(ds, OUTPUTS / "compound" / rid / f"{event}_SPI{scale}_1981-{end}{BASE_TAG}.nc")
    if progress:
        progress(2, 3)
    use = np.isfinite(b0) & np.isfinite(b1)
    if not use.any():
        raise ValueError(f"No cell of {label} has enough months with an SPI-{scale}.")
    mean = lambda q: float((q[use] * w[use]).sum() / w[use].sum())
    years = np.arange(BASE[0], end + 1)
    yearly = np.array([(100 * (both[t.year == y] * w)[:, use].sum() / max((ok[t.year == y] * w)[:, use].sum(), 1e-9)) for y in years])
    csv = OUTPUTS / "compound" / rid / f"{event}_SPI{scale}_1981-{end}{BASE_TAG}_years.csv"
    pd.DataFrame({"year": years, "share_of_months_pct": yearly.round(2)}).to_csv(csv, index=False)
    trend = variability.sen_interval(yearly, years)
    row = lambda text, a, b: [text, r(mean(a), 1), r(mean(b), 1), r(mean(b) - mean(a), 1)]
    chance = lambda a, b: a * b / 100
    ratio = lambda a, z: r(mean(a) / mean(z), 1) if mean(z) > 0 else None
    return {"region": label, "event": event, "definition": f"Months with a mean daily maximum temperature above the {HOT_PCT}th percentile of the same calendar month in {x0} and an {rule.format(n=scale)}. Months of a dry season do not count" + (", and land below 100 mm of rain a year is left out." if arid.any() else "."),
            "columns": ["share_of_months_pct", x0, x1, "difference"], "rows": [row(f"{name.lower()} together", b0, b1), row("hot", h0, h1), row(word, p0, p1), row("expected together if heat and rain were independent", chance(h0, p0), chance(h1, p1))],
            "times_more_often_than_by_chance": {x0: ratio(b0, chance(h0, p0)), x1: ratio(b1, chance(h1, p1))}, "trend_of_the_yearly_share_per_decade": r(trend["slope"], 2), "trend_p_value": analysis._p(trend["p"]),
            "area_with_values_pct": analysis.coverage(w.ravel(), use, iso), "grid_file": f, "series_file": str(csv), "map_variables": list(ds.data_vars),
            "notes": {"reading": f"Hot is measured against {x0}, so warming alone makes hot months, and with them joint events, more frequent. Compare the rows to see which part changed.", "test": "The differences between the periods are not tested. Only the trend of the yearly share is.",
                      "thresholds": "Whole months at one place. Short heatwaves and flash droughts are not seen, and nothing is said about damage."}}
