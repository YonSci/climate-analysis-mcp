"""Annual extreme indices. Names, units and needs come from the registry (indicators.yaml).

Nine indices have the settings of the earlier Ghana and Zambia district notebooks. Those with their own code are calculated here, the others by
the methods of methods.py. Everything works on daily `pr` (mm/day), `tasmax` and `tasmin` (degC), and `vp` (hPa) for humid heat.
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import nullcontext
from multiprocessing import get_context

import numpy as np
import pandas as pd
import xarray as xr

from . import methods, registry
from .config import BASELINE, UNITS

SPAWN = get_context("spawn")            # fresh workers, as on Windows: copying a process that has threads can lock up on Linux

_ALL = registry.annual()
INDICES = {k: (i.category, i.name, i.units) for k, i in _ALL.items()}
NOTEBOOK = ("SPI12", "SPEI12", "CDDcal", "TXx", "TXge35", "WSDI", "PRCPTOT", "R95pTOT", "Rx5day")
RAIN_KEYS = tuple(k for k, i in _ALL.items() if i.year == "rainfall")          # those that follow rainfall_year_start
CALIBRATED = {k for k, i in _ALL.items() if i.calibrated}
# A definition that changes gets a higher method_version in the registry: result files made with an older one are then calculated again.
VERSION = {k: i.method_version for k, i in _ALL.items() if i.method_version > 1}
MIN_WET_DAYS = 100      # baseline wet days needed for a usable 95th percentile
_MON = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


def required_variables(which) -> set[str]:
    return {v for k in which for v in _ALL[k].required_variables}


def season_year(time, season_start: int = 1) -> np.ndarray:
    """Rainfall year of each time stamp, labelled by the year in which it ends."""
    t = methods.dates(time)
    return np.asarray(t.year + ((t.month >= season_start) & (season_start > 1)).astype(int))


def complete_years(time, season_start: int = 1) -> tuple[int, int]:
    """First and last rainfall year fully covered by a daily time axis."""
    t = methods.dates(time)
    first, last = (int(y) for y in season_year(t[[0, -1]], season_start))
    if (t[0].month, t[0].day) != (season_start, 1):
        first += 1
    end = t[-1] + pd.Timedelta(days=1)
    if (end.month, end.day) != (season_start, 1):
        last -= 1
    if last < first:
        raise ValueError("The data do not cover one complete year.")
    return first, last


def check_days(time):
    """The indices need every day: a hidden gap would shorten or join spells and lower totals."""
    t = methods.dates(time)
    if isinstance(t, xr.CFTimeIndex):
        if not all(b - a == pd.Timedelta(days=1) for a, b in zip(t[:-1], t[1:])):
            raise ValueError("The daily data have missing, repeated or unordered days.")
        return
    t = t.normalize()
    if len(t) != (t[-1] - t[0]).days + 1 or not (np.diff(t.values) == np.timedelta64(1, "D")).all():
        raise ValueError("The daily data have missing, repeated or unordered days.")


def _days(da):
    if np.issubdtype(da.dtype, np.timedelta64):
        return (da / np.timedelta64(1, "D")).astype("float32")
    return da


def log_logistic_index(x, ref):
    """Standardised values of x (years, cells) from a three-parameter log-logistic distribution fitted to ref by L-moments.

    This is the SPEI method (Vicente-Serrano and others 2010; unbiased weights as in Begueria and others 2014). The distribution has a
    limit on one side; values beyond it, and all others beyond 3, are set to 3 or -3, which 30 years can not grade.
    """
    from scipy.special import ndtri
    s, n = np.sort(np.asarray(ref, "float64"), 0), len(ref)
    i = np.arange(n)[:, None]
    b0, b1, b2 = s.mean(0), (i / (n - 1) * s).mean(0), (i * (i - 1) / ((n - 1) * (n - 2)) * s).mean(0)
    l2 = 2 * b1 - b0
    with np.errstate(all="ignore"):
        k = -(6 * b2 - 6 * b1 + b0) / l2
        k = np.where(np.abs(k) < 1e-6, 1e-6, k)
        q = k * np.pi / np.sin(k * np.pi)
        scale = l2 / q
        y = -np.log(np.maximum(1 - k * (np.asarray(x, "float64") - (b0 - scale * (1 - q) / k)) / scale, 0)) / k
        z = np.clip(ndtri(1 / (1 + np.exp(-y))), -3, 3)
    return np.where((l2 > 0) & (np.abs(k) < 1), z, np.nan)


def compute_annual_indices(d: xr.Dataset, which=None, season_start: int = 1, wet_months=None,
                           cal=BASELINE, notebook: bool = False) -> dict[str, xr.DataArray]:
    """Annual indices for an in-memory dataset. `season_start=7` gives July-June rainfall years.

    `wet_months` limits the dry-spell search to those months (None = whole year).
    Heat indices always use calendar years.
    SPI and SPEI use 12-month totals, and SPI a gamma distribution that starts at zero.
    `notebook=True` repeats the district notebooks, only to compare with them: means of monthly means, a fitted lower
    limit for SPI (later years below it get an impossible -8.2), a maximum-likelihood fit for SPEI with the same fault, and days
    strictly above 35 degC.
    """
    from xclim.core.calendar import percentile_doy
    from xclim.indicators import atmos
    from xclim.indices import (dry_spell_max_length, max_n_day_precipitation_amount, prcptot,
                               standardized_precipitation_evapotranspiration_index as SPEI,
                               standardized_precipitation_index as SPI, tx_max, water_budget)

    which = list(which or [k for k in INDICES if required_variables([k]) <= set(d.data_vars)])
    unknown = set(which) - set(INDICES)
    if unknown:
        raise ValueError(f"Unknown index {sorted(unknown)}. Use one of {list(INDICES)}.")
    missing = required_variables(which) - set(d.data_vars)
    if missing:
        raise ValueError(f"Missing variables {sorted(missing)} for {which}.")
    check_days(d.time.values)
    if wet_months is not None and not (wet_months and set(wet_months) <= set(range(1, 13))):
        raise ValueError("wet_months must list at least one month between 1 and 12.")
    d = d.copy()
    for v in required_variables(which):
        d[v] = d[v].assign_attrs(units=UNITS[v])

    rfreq = "YS" if season_start == 1 else f"YS-{_MON[season_start - 1]}"
    spi_month = 12 if season_start == 1 else season_start - 1
    # Only the month that closes the rainfall year is used, so only that month's distribution is fitted.
    std = dict(freq="MS" if notebook else None, window=12, method="ML", cal_start=cal[0], cal_end=cal[1], month=spi_month)
    # Monthly totals, so that long and short months count by their days (the unit only labels the values).
    total = lambda x: x if notebook else x.resample(time="MS").sum("time", skipna=False).assign_attrs(x.attrs)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if "SPI12" in which:
            x = SPI(total(d.pr), dist="gamma", fitkwargs={} if notebook else {"floc": 0}, **std)
            out["SPI12"] = x.where(x.time.dt.month == spi_month, drop=True)
        if "SPEI12" in which:
            # AgERA5 has a few days with Tmin above Tmax: they count as days without a temperature range (no evaporation in this formula).
            low = d.tasmin if notebook else np.minimum(d.tasmin, d.tasmax).assign_attrs(d.tasmin.attrs)
            wb = water_budget(pr=d.pr, tasmin=low, tasmax=d.tasmax, method="HG85")
            if notebook:
                x = SPEI(total(wb), dist="fisk", **std)
                out["SPEI12"] = x.where(x.time.dt.month == spi_month, drop=True)
            else:
                m = total(wb).transpose("time", ...).astype("float64")
                x = m.copy(data=np.concatenate([np.full((11, *m.shape[1:]), np.nan), np.lib.stride_tricks.sliding_window_view(m.values, 12, axis=0).sum(-1)]))
                x = x.isel(time=slice(11, None))
                x = x.isel(time=np.flatnonzero(x.time.dt.month == spi_month))
                out["SPEI12"] = x.copy(data=log_logistic_index(x.values, x.sel(time=slice(*cal)).values))
        pr = d.get("pr")
        if wet_months is not None and pr is not None:      # days outside the rainy season can not be dry days
            pr = pr.where(pr.time.dt.month.isin(list(wet_months)), 999.0).assign_attrs(units="mm/day")
        if "CDDcal" in which:
            out["CDDcal"] = dry_spell_max_length(pr, thresh="1.0 mm", window=1, op="sum", freq=rfreq)
        if "CDD" in which:
            # Length so far of the dry spell on each day, with its true start; 365 means a full year or longer.
            dry = (pr < 1.0).values
            ax = d.pr.get_axis_num("time")
            c = np.cumsum(dry, axis=ax)
            run = c - np.maximum.accumulate(np.where(dry, 0, c), axis=ax)
            out["CDD"] = d.pr.copy(data=np.minimum(run, 365)).resample(time=rfreq).max()
        if "TXx" in which:
            out["TXx"] = tx_max(d.tasmax, freq="YS")
        if "TXge35" in which:
            out["TXge35"] = atmos.tx_days_above(tasmax=d.tasmax, thresh="35 degC", freq="YS", op=">" if notebook else ">=")
        if "WSDI" in which:
            tx90 = percentile_doy(d.tasmax.sel(time=slice(*cal)), per=90).sel(percentiles=90)
            out["WSDI"] = atmos.warm_spell_duration_index(tasmax=d.tasmax, tasmax_per=tx90, window=6, freq="YS")
        if "PRCPTOT" in which:
            out["PRCPTOT"] = prcptot(d.pr, thresh="1 mm/day", freq=rfreq)
        if {"R95pTOT", "R95p"} & set(which):
            base = d.pr.sel(time=slice(*cal))
            p95 = base.where(base >= 1.0).quantile(0.95, dim="time", skipna=True).drop_vars("quantile")
            enough = (base >= 1.0).sum("time") >= MIN_WET_DAYS
            heavy = d.pr.where(d.pr > p95, 0.0).resample(time=rfreq).sum().where(enough)
            out["R95p"] = heavy
            if "R95pTOT" in which:                          # share of the rain on days with 1 mm or more
                wet = d.pr.where(d.pr >= 1.0, 0.0).resample(time=rfreq).sum()
                out["R95pTOT"] = 100.0 * heavy / wet.where(wet > 0)
        if "Rx5day" in which:
            out["Rx5day"] = max_n_day_precipitation_amount(d.pr, window=5, freq=rfreq)

        if {"R1mm", "R20mm", "SDII"} & set(which):
            wet = d.pr >= 1.0
            days = wet.resample(time=rfreq).sum()
            out["R1mm"], out["R20mm"] = days, (d.pr >= 20.0).resample(time=rfreq).sum()
            out["SDII"] = d.pr.where(wet, 0.0).resample(time=rfreq).sum() / days.where(days > 0)

    blocks = {}
    for k in which:
        if (i := _ALL[k]).engine == "registry":
            start = season_start if k in RAIN_KEYS else 1
            b = blocks[start] = blocks.get(start) or methods.Block(d, start, cal)
            like = d[i.required_variables[0]].transpose("time", ...)
            v = methods.METHODS[i.method](b, **i.parameters)
            whole = np.logical_and.reduce([np.isfinite(b.v(n)).all(0) for n in i.required_variables])
            out[k] = like.isel(time=b.first).copy(data=np.where(whole, v, np.nan).reshape(-1, *like.shape[1:]))

    for k in which:
        start = season_start if k in RAIN_KEYS else 1
        first, last = complete_years(d.time.values, start)
        if _ALL[k].carries_over and (k != "CDD" or wet_months is None or start in wet_months):
            first += 1          # a dry spell that began before the record would be cut short in its first year
            if first > last:
                raise ValueError(f"{k} needs at least two years: the first year of the data can not be used.")
        x = _days(out[k])
        x = x.assign_coords(time=pd.to_datetime([f"{y}-01-01" for y in season_year(x.time.values, start)]))
        cat, name, units = INDICES[k]
        x = x.sel(time=slice(str(first), str(last))).astype("float32").rename(k)
        x.attrs = {"long_name": name, "units": units, "category": cat, "baseline": f"{cal[0]} to {cal[1]}",
                   "year": "calendar year" if start == 1 else f"rainfall year from month {start}, labelled by end year"}
        out[k] = x
    return {k: out[k] for k in which}


def valid_cells(d: xr.Dataset) -> xr.DataArray:
    """Land cells with a complete record. Cells with no rain in the whole record are filled sea cells."""
    ok = None
    for v in d.data_vars:
        good = d[v].notnull().all("time")
        ok = good if ok is None else ok & good
    return ok & (d["pr"].sum("time") > 0) if "pr" in d else ok


def _work(args):
    d, kw = args
    res = compute_annual_indices(d, **kw)
    return {k: (v.time.values, v.transpose("time", "cell").values, v.attrs) for k, v in res.items()}


def compute_grid(d: xr.Dataset, valid: xr.DataArray | None = None, workers: int = 1,
                 cells_per_task: int = 200, progress=None, executor=None, **kw) -> dict[str, xr.DataArray]:
    """Indices for every valid cell of a (time, latitude, longitude) dataset, in parallel processes."""
    which = list(kw.get("which") or [k for k in INDICES if required_variables([k]) <= set(d.data_vars)])
    d = d[sorted(required_variables(which))].transpose("time", "latitude", "longitude")
    valid = valid_cells(d) if valid is None else valid
    iy, ix = np.nonzero(valid.values)
    if not len(iy):
        raise ValueError("No valid grid cells in this dataset.")
    chunks = [slice(i, i + cells_per_task) for i in range(0, len(iy), cells_per_task)]
    lat, lon = d.latitude.values, d.longitude.values
    lat_attrs = {"units": "degrees_north", "standard_name": "latitude"}

    def tasks():
        for s in chunks:
            sel = d.isel(latitude=xr.DataArray(iy[s], dims="cell"), longitude=xr.DataArray(ix[s], dims="cell")).load()
            sel["latitude"].attrs = lat_attrs
            yield sel, kw

    out = {}

    def store(s, res):
        for k, (time, vals, attrs) in res.items():
            if k not in out:
                out[k] = xr.DataArray(np.full((len(time), len(lat), len(lon)), np.nan, "float32"), name=k, attrs=attrs,
                                      dims=("time", "latitude", "longitude"),
                                      coords={"time": time, "latitude": lat, "longitude": lon})
            out[k].values[:, iy[s], ix[s]] = vals

    if workers <= 1 and executor is None:
        for n, (s, t) in enumerate(zip(chunks, tasks()), 1):
            store(s, _work(t))
            if progress:
                progress(n, len(chunks))
        return out
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")       # inherited by the workers
    # Submit a few tasks at a time so that the whole grid is never queued in memory.
    with (nullcontext(executor) if executor else ProcessPoolExecutor(workers, mp_context=SPAWN)) as ex:
        todo, pending, n = zip(chunks, tasks()), {}, 0
        while True:
            while len(pending) < 2 * workers and (item := next(todo, None)) is not None:
                pending[ex.submit(_work, item[1])] = item[0]
            if not pending:
                return out
            for f in wait(pending, return_when=FIRST_COMPLETED).done:
                store(pending.pop(f), f.result())
                n += 1
                if progress:
                    progress(n, len(chunks))
