"""Drought frequency, severity and duration from monthly SPI-12."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy import special

from .config import BASELINE

NAMES = {
    "pct_months_le_1": ("Months in moderate or worse drought", "% of months"),
    "pct_months_le_1_5": ("Months in severe or worse drought", "% of months"),
    "pct_months_le_2": ("Months in extreme drought", "% of months"),
    "change_pct_months_le_1": ("Change in the share of months in drought", "percentage points"),
    "minimum": ("Lowest monthly SPI-12", "1"),
    "minimum_year": ("Year of the lowest monthly SPI-12", "year"),
    "minimum_month": ("Month of the lowest monthly SPI-12", "month"),
    "events": ("Number of distinct SPI-12 drought events", "events"),
    "longest_event": ("Duration of the longest SPI-12 drought event", "months"),
    "longest_event_start": ("Start of the longest drought event", "year and month, YYYYMM"),
    "longest_event_end": ("Last month of the longest drought event", "year and month, YYYYMM"),
    "longest_event_mean": ("Mean SPI-12 during the longest drought event", "1"),
    "longest_event_minimum": ("Lowest SPI-12 during the longest drought event", "1"),
    "max_severity": ("Severity of the worst SPI-12 drought event", "sum of SPI-12 below zero"),
    "ongoing": ("In a drought event at the end of the period", "1 = yes"),
    "longest_drought": ("Longest run of months with SPI-12 of -1 or lower", "months"),
    "mean": ("Mean monthly SPI-12", "1"),
    "latest": ("SPI-12 at the end of the period", "1"),
}
DATES = ("minimum_year", "minimum_month", "longest_event_start", "longest_event_end")       # no meaningful area mean


def _gamma_ml(x):
    """Maximum-likelihood gamma starting at zero for each column (years, cells): shape, scale, share of zeros."""
    pos = x > 0
    n = pos.sum(0)
    mean = np.where(pos, x, 0).sum(0) / np.maximum(n, 1)
    s = np.log(np.where(mean > 0, mean, 1)) - np.where(pos, np.log(np.where(pos, x, 1)), 0).sum(0) / np.maximum(n, 1)
    ok = (n >= 10) & (s > 1e-6)      # below this the totals vary by less than 0.2 % from year to year: no fit, and the steps below run away
    s = np.where(ok, s, 1.0)
    k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
    for _ in range(8):          # Newton steps on log(k) - digamma(k) = s
        k = k - (np.log(k) - special.digamma(k) - s) / (1 / k - special.polygamma(1, k))
    return np.where(ok, k, np.nan), np.where(ok, mean / k, np.nan), 1 - n / len(x)


def monthly_spi12(total: xr.DataArray, cal=BASELINE) -> xr.DataArray:
    """SPI-12 of every month from monthly rainfall totals (time, latitude, longitude); every calendar month has its own fit."""
    t = pd.DatetimeIndex(total.time.values)
    total = total.transpose("time", ...)
    land = np.isfinite(total.values).all(0)
    v = total.values[:, land].astype("float64")
    c = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
    x = np.full(v.shape, np.nan)
    x[11:] = np.maximum(c[12:] - c[:-12], 0)
    spi = np.full(v.shape, np.nan)
    base = (t >= cal[0]) & (t <= cal[1])
    for m in range(1, 13):
        i = t.month == m
        ref = x[i & base]
        k, scale, zero = _gamma_ml(ref[np.isfinite(ref[:, 0])] if ref.size else ref)
        spi[i] = np.clip(special.ndtri(zero + (1 - zero) * special.gammainc(k, x[i] / scale)), -8.21, 8.21)
    out = np.full(total.shape, np.nan, "float32")
    out[:, land] = spi
    return xr.DataArray(out, dims=total.dims, coords=total.coords, name="SPI12", attrs={"units": "1"})


def events(v, first: int, stamp) -> dict:
    """Drought events of McKee et al. (1993) and the WMO SPI guide: SPI is below zero without a break and reaches -1; the event
    ends when SPI is zero or more. An event counts if SPI is -1 or lower in at least one month from index `first` on. Its whole length
    counts, also the part before `first`. `v` is (month, cell...) for the whole record, `stamp` a number for each month.
    """
    shape = v.shape[1:]
    n, length, severity = (np.zeros(shape, "float32") for _ in range(3))                # results
    total, start, end, mean, low = (np.full(shape, np.nan, "float64") for _ in range(5))
    total[:] = 0
    run, depth, begin = np.zeros(shape, "int32"), np.zeros(shape), np.zeros(shape, "int64")      # the spell going on
    worst, hit = np.zeros(shape), np.zeros(shape, bool)

    def close(done, last):
        """Book the events that ended in month index `last`."""
        done = done & hit
        n[done] += 1
        severity[done] = np.maximum(severity[done], depth[done])
        total[done] += run[done]
        best = done & (run > length)
        length[best], start[best], end[best] = run[best], begin[best], stamp[last]
        mean[best], low[best] = -depth[best] / run[best], worst[best]

    for i, x in enumerate(v):
        below = x < 0
        close(~below & (run > 0), i - 1)
        begin = np.where(below & (run == 0), stamp[i], begin)
        run = np.where(below, run + 1, 0)
        depth = np.where(below, depth - np.where(below, x, 0), 0)
        worst = np.where(below, np.minimum(worst, np.where(below, x, 0)), 0)
        hit = below & (hit | ((x <= -1) & (i >= first)))
    ongoing = hit.copy()
    close(run > 0, len(v) - 1)
    return {"events": n, "longest_event": length, "longest_event_start": start, "longest_event_end": end, "longest_event_mean": mean,
            "longest_event_minimum": low, "max_severity": severity, "ongoing": ongoing.astype("float32"), "event_months": total}


def extent(spi: xr.DataArray, w) -> pd.DataFrame:
    """Share of the area (%) with SPI-12 of -1, -1.5 and -2 or lower in every month. w: area of each cell inside the region."""
    v = spi.values.reshape(spi.sizes["time"], -1)
    ok = np.isfinite(v).any(0) & (np.asarray(w) > 0)
    v, w = v[:, ok], np.asarray(w, float)[ok]
    has = np.isfinite(v).all(1)
    out = {k: np.where(has, 100 * ((v <= x) @ w) / w.sum() if len(w) else np.nan, np.nan) for k, x in (("pct_area_le_1", -1), ("pct_area_le_1_5", -1.5), ("pct_area_le_2", -2))}
    return pd.DataFrame(out, index=pd.DatetimeIndex(spi.time.values).strftime("%Y-%m"))


def _longest(dry):
    run = best = np.zeros(dry.shape[1:], "float32")
    for x in dry:
        run = np.where(x, run + 1, 0)
        best = np.maximum(best, run)
    return best


def check(s, out, event_months, land):
    """Relations that must hold in every cell; a violation means a programming error, so nothing is saved."""
    v, g = s.values[:, land], lambda k: np.asarray(out[k])[land]
    m1, m15, m2 = ((v <= x).sum(0) for x in (-1, -1.5, -2))
    rules = {
        "recent months are complete": np.isfinite(v).all(),
        "share of months follows the counts": np.allclose(g("pct_months_le_1") / 100 * len(v), m1, atol=1e-3),
        "shares are ordered": (g("pct_months_le_2") <= g("pct_months_le_1_5") + 1e-4).all() and (g("pct_months_le_1_5") <= g("pct_months_le_1") + 1e-4).all(),
        "the minimum agrees with the shares": ((g("minimum") <= -1) == (m1 > 0)).all() and ((g("minimum") <= -2) == (m2 > 0)).all(),
        "no event without a drought month and the reverse": ((g("events") == 0) == (m1 == 0)).all(),
        "drought months fit inside the events": (m1 <= event_months[land]).all(),
        "events fit in number x longest duration": (event_months[land] <= g("events") * g("longest_event") + 1e-3).all(),
        "the longest run fits inside the longest event": (g("longest_drought") <= g("longest_event")).all(),
        "the latest value is the last month": np.allclose(g("latest"), v[-1]),
    }
    bad = [k for k, ok in rules.items() if not ok]
    if bad:
        raise RuntimeError(f"The drought results contradict each other: {'; '.join(bad)}.")


def summary(spi: xr.DataArray, start: int, end: int, cal=BASELINE) -> xr.Dataset:
    s = spi.sel(time=slice(str(start), str(end)))
    b = spi.sel(time=slice(*cal))
    v = s.values
    land = np.isfinite(v).all(0)
    share = lambda q, lim: 100 * (q <= lim).sum("time") / q.notnull().sum("time").where(lambda n: n > 0)
    out = {"pct_months_le_1": share(s, -1), "pct_months_le_1_5": share(s, -1.5), "pct_months_le_2": share(s, -2),
           "change_pct_months_le_1": share(s, -1) - share(b, -1), "minimum": s.min("time"), "mean": s.mean("time"),
           "latest": s.isel(time=-1, drop=True)}
    out["longest_drought"] = out["mean"].copy(data=_longest(v <= -1))
    full, t = spi.sel(time=slice(None, str(end))), pd.DatetimeIndex(spi.sel(time=slice(None, str(end))).time.values)
    e = events(full.values, len(t) - len(v), (t.year * 100 + t.month).values)
    out |= {k: out["mean"].copy(data=e[k]) for k in NAMES if k in e}
    at = np.where(land, np.nanargmin(np.where(np.isfinite(v), v, 99), 0), 0)
    when = pd.DatetimeIndex(s.time.values)
    out["minimum_year"], out["minimum_month"] = (out["mean"].copy(data=a[at].astype("float32")) for a in (when.year.values, when.month.values))
    check(s, out, e["event_months"], land)
    ds = xr.Dataset({k: out[k].where(land).astype("float64" if k in DATES else "float32") for k in NAMES})
    for k, (name, units) in NAMES.items():
        ds[k].attrs = {"long_name": name, "units": units}
    return ds
