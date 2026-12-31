"""Drought frequency, severity and duration from monthly SPI, SPEI or soil moisture (SSMI) over 1 to 48 months."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import xarray as xr
from scipy import special

from .config import ARID_MM, BASE, BASELINE

SCALES = (1, 3, 6, 9, 12, 24, 48)
MAX_ZERO = 0.10         # with more rainless totals than this in the baseline, even a rainless month would hardly count as drought (-1.28)
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def scale_of(name) -> int | None:
    """Number of months of a drought index: 3 for 'SPI3', 'SPEI3' or 'SSMI3'; None for anything else."""
    m = re.fullmatch(r"(?:SPI|SPEI|SSMI)(\d+)", str(name))
    return int(m[1]) if m else None


FAMILY = {"SPI": "rainfall", "SPEI": "rainfall minus potential evapotranspiration", "SSMI": "soil moisture (0-1 m)"}


def label(name) -> str:
    """'SPEI-3' for 'SPEI3'."""
    return re.sub(r"(?<=I)(?=\d)", "-", str(name))


def window(n: int, month: int) -> str:
    """The months behind one value: 'July-September' for 3 months to September."""
    return MONTHS[month - 1] if n == 1 else f"{MONTHS[(month - n) % 12]}-{MONTHS[month - 1]}" if n <= 12 else f"the {n} months to {MONTHS[month - 1]}"


def least_mm(n: int) -> float:
    """Mean rainfall the n months need: 25 mm for 3 months, 100 mm for 12, so one rule for all lengths."""
    return ARID_MM * n / 12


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
    "recovery": ("Mean time from the lowest SPI-12 of a drought event to its end", "months"),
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


def baseline_note(n: int) -> str:
    """Months of the baseline with an n-month total. The record begins in 1981, so a baseline from 1981 lacks the first totals."""
    a, b = BASE
    first = 1981 + (n - 1) // 12
    lost = max(12 * 1981 + n - 1 - 12 * a, 0)
    held = f"The baseline {a}-{b} has {12 * (b - a + 1) - lost} months"
    return held + (f", because the first {n}-month total ends in {MONTHS[(n - 1) % 12]} {first}." if lost else ".")


def monthly_spi(total: xr.DataArray, n: int = 12, cal=BASELINE) -> xr.DataArray:
    """SPI over n months for every month from monthly rainfall totals (time, latitude, longitude); every calendar month has its own fit.

    Below 12 months a calendar month has no value where its n months are a dry season: a baseline mean below least_mm(n), or
    more than MAX_ZERO of the baseline totals without rain. There a few millimetres would decide between drought and wetness.
    Values are limited to -3 to 3, which 30 years can not grade; SPI-12 keeps its unlimited values, as in earlier results.
    """
    if n not in SCALES:
        raise ValueError(f"The SPI is available for {', '.join(map(str, SCALES))} months; got {n}.")
    t = pd.DatetimeIndex(total.time.values)
    total = total.transpose("time", ...)
    land = np.isfinite(total.values).all(0)
    v = total.values[:, land].astype("float64")
    c = np.concatenate([np.zeros((1, v.shape[1])), np.cumsum(v, 0)])
    x = np.full(v.shape, np.nan)
    x[n - 1:] = np.maximum(c[n:] - c[:-n], 0)
    if n < 12:
        x[x < 1e-6] = 0                         # rounding of the running sum
    spi, top = np.full(v.shape, np.nan), 8.21 if n == 12 else 3.0
    base = (t >= cal[0]) & (t <= cal[1])
    for m in range(1, 13):
        i = t.month == m
        ref = x[i & base]
        ref = ref[np.isfinite(ref[:, 0])] if ref.size else ref
        k, scale, zero = _gamma_ml(ref)
        if n < 12:
            k = np.where((ref.mean(0) >= least_mm(n)) & (zero <= MAX_ZERO), k, np.nan)
        spi[i] = np.clip(special.ndtri(zero + (1 - zero) * special.gammainc(k, x[i] / scale)), -top, top)
    out = np.full(total.shape, np.nan, "float32")
    out[:, land] = spi
    return xr.DataArray(out, dims=total.dims, coords=total.coords, name=f"SPI{n}", attrs={"units": "1"})


def monthly_index(total: xr.DataArray, n: int, family: str, cal=BASELINE, block: int = 4000) -> xr.DataArray:
    """SPEI or SSMI over n months: a log-logistic distribution for each calendar month, fitted to the baseline by L-moments as for SPEI-12 (values within -3 to 3).
    A sum of soil moisture over n months ranks as its mean does."""
    from .indices import log_logistic_index
    if n not in SCALES or family not in ("SPEI", "SSMI"):
        raise ValueError(f"Use SPEI or SSMI and {', '.join(map(str, SCALES))} months.")
    t, total = pd.DatetimeIndex(total.time.values), total.transpose("time", ...)
    v = total.values.reshape(len(t), -1)
    out, land = np.full(v.shape, np.nan, "float32"), np.nonzero(np.isfinite(v).all(0))[0]
    base = np.asarray((t >= cal[0]) & (t <= cal[1]))
    for a in range(0, len(land), block):
        c = land[a:a + block]
        s = np.concatenate([np.zeros((1, len(c))), np.cumsum(v[:, c], 0, dtype="float64")])
        x = np.full((len(t), len(c)), np.nan)
        x[n - 1:] = s[n:] - s[:-n]
        z = np.full(x.shape, np.nan)
        for m in range(1, 13):
            i = np.nonzero(np.asarray(t.month == m) & np.isfinite(x[:, 0]))[0]
            z[i] = log_logistic_index(x[i], x[i[base[i]]])
        out[:, c] = z
    return xr.DataArray(out.reshape(total.shape), dims=total.dims, coords=total.coords, name=f"{family}{n}", attrs={"units": "1"})


def monthly_spi12(total: xr.DataArray, cal=BASELINE) -> xr.DataArray:
    return monthly_spi(total, 12, cal)


def events(v, first: int, stamp) -> dict:
    """Drought events of McKee et al. (1993) and the WMO SPI guide: SPI is below zero without a break and reaches -1; the event
    ends when SPI is zero or more, or when a dry season without values begins (below 12 months). An event counts if SPI is -1 or lower in at least one month from index `first` on. Its whole length
    counts, also the part before `first`. `v` is (month, cell...) for the whole record, `stamp` a number for each month.
    """
    shape = v.shape[1:]
    n, length, severity = (np.zeros(shape, "float32") for _ in range(3))                # results
    total, start, end, mean, low = (np.full(shape, np.nan, "float64") for _ in range(5))
    total[:] = 0
    run, depth, begin = np.zeros(shape, "int32"), np.zeros(shape), np.zeros(shape, "int64")      # the spell going on
    worst, hit = np.zeros(shape), np.zeros(shape, bool)
    since, back, ended = np.zeros(shape, "int32"), np.zeros(shape), np.zeros(shape)               # months since the lowest value; their sum over the ended events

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
        over = ~below & (run > 0) & hit & np.isfinite(x)           # recovered, not only cut off by a dry season
        back[over] += since[over] + 1
        ended[over] += 1
        close(~below & (run > 0), i - 1)
        begin = np.where(below & (run == 0), stamp[i], begin)
        run = np.where(below, run + 1, 0)
        depth = np.where(below, depth - np.where(below, x, 0), 0)
        since = np.where(below & (np.where(below, x, 0) >= worst), since + 1, 0)
        worst = np.where(below, np.minimum(worst, np.where(below, x, 0)), 0)
        hit = below & (hit | ((x <= -1) & (i >= first)))
    ongoing = hit.copy()
    close(run > 0, len(v) - 1)
    return {"events": n, "longest_event": length, "longest_event_start": start, "longest_event_end": end, "longest_event_mean": mean,
            "longest_event_minimum": low, "max_severity": severity, "ongoing": ongoing.astype("float32"), "event_months": total, "recovery": np.where(ended > 0, back / np.maximum(ended, 1), np.nan)}


def extent(spi: xr.DataArray, w) -> pd.DataFrame:
    """Share of the area with a value in that month (%) with SPI of -1, -1.5 and -2 or lower, for every month; and that area as a share
    of the area that has values in any month. w: area of each cell inside the region."""
    v = spi.values.reshape(spi.sizes["time"], -1)
    ok = np.isfinite(v).any(0) & (np.asarray(w) > 0)
    v, w = v[:, ok], np.asarray(w, float)[ok]
    area = np.isfinite(v) @ w if len(w) else np.zeros(len(v))
    part = np.where(area > 0, area, np.nan)
    out = {k: 100 * ((v <= x) @ w) / part if len(w) else part for k, x in (("pct_area_le_1", -1), ("pct_area_le_1_5", -1.5), ("pct_area_le_2", -2))}
    out["pct_area_with_value"] = 100 * area / w.sum() if len(w) else area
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
    n, month = np.isfinite(v).sum(0), pd.DatetimeIndex(s.time.values).month.values
    whole = all((np.isfinite(q := v[month == m]).all(0) | np.isnan(q).all(0)).all() for m in np.unique(month))
    rules = {
        "every calendar month has a value in all years or in none": whole and (n > 0).all(),
        "share of months follows the counts": np.allclose(g("pct_months_le_1") / 100 * n, m1, atol=1e-3),
        "shares are ordered": (g("pct_months_le_2") <= g("pct_months_le_1_5") + 1e-4).all() and (g("pct_months_le_1_5") <= g("pct_months_le_1") + 1e-4).all(),
        "the minimum agrees with the shares": ((g("minimum") <= -1) == (m1 > 0)).all() and ((g("minimum") <= -2) == (m2 > 0)).all(),
        "no event without a drought month and the reverse": ((g("events") == 0) == (m1 == 0)).all(),
        "drought months fit inside the events": (m1 <= event_months[land]).all(),
        "events fit in number x longest duration": (event_months[land] <= g("events") * g("longest_event") + 1e-3).all(),
        "the longest run fits inside the longest event": (g("longest_drought") <= g("longest_event")).all(),
        "the latest value is the last month": np.allclose(g("latest"), v[-1], equal_nan=True),
    }
    bad = [k for k, ok in rules.items() if not ok]
    if bad:
        raise RuntimeError(f"The drought results contradict each other: {'; '.join(bad)}.")


def summary(spi: xr.DataArray, start: int, end: int, cal=BASELINE, n: int = 12, family: str = "SPI") -> xr.Dataset:
    s = spi.sel(time=slice(str(start), str(end)))
    b = spi.sel(time=slice(*cal))
    v = s.values
    land = np.isfinite(v).any(0)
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
        ds[k].attrs = {"long_name": name.replace("SPI-12", f"{family}-{n}"), "units": units.replace("SPI-12", f"{family}-{n}")}
    if n < 12 and family == "SPI":
        got = s.notnull().groupby("time.month").all().sum("month").where(land).astype("float32")
        ds["months_used"] = got.assign_attrs(long_name="Calendar months with a value; the others are a dry season", units="months of the year")
    return ds
