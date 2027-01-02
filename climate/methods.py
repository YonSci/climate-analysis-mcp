"""The calculations named in indicators.yaml. Every method takes a Block of daily data and the parameters of the entry and gives one
value per year and cell; it works on the continuous daily series, so spells are never cut at the end of a year.
"""
from __future__ import annotations

import operator
from functools import cached_property

import numpy as np
import pandas as pd
import xarray as xr

OPS = {">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
WINDOW = 5                                          # days around a calendar day for percentiles (ETCCDI)


def dates(time):
    """The days as an index: the usual calendar, or the calendar without 29 February of some climate models."""
    time = np.asarray(time)
    return xr.CFTimeIndex(time) if time.dtype == object else pd.DatetimeIndex(time)


class Block:
    """Daily values (time, cell) with the first day of every year. `start` is the first month of the year."""
    def __init__(self, d, start: int, cal):
        self.d, self.t = d, dates(d.time.values)
        self.cal, self._v, self._limits = cal, {}, {}
        day = self.t.year * 10000 + self.t.month * 100 + self.t.day
        self.base = np.asarray((day >= int(pd.Timestamp(cal[0]).strftime("%Y%m%d"))) & (day <= int(pd.Timestamp(cal[1]).strftime("%Y%m%d"))))
        self.first = self.starts(start)

    def starts(self, month: int) -> np.ndarray:
        """Index of the first day of every year; a part year at the beginning counts as one."""
        return np.unique(np.r_[0, np.nonzero((self.t.month == month) & (self.t.day == 1))[0]])

    def v(self, name) -> np.ndarray:
        if name not in self._v:
            x = self.d[name].transpose("time", ...).values
            self._v[name] = x.reshape(len(x), -1)
        return self._v[name]

    def total(self, x):
        return np.add.reduceat(x, self.first, 0, dtype="float64")

    def most(self, x):
        return np.maximum.reduceat(x, self.first, 0)

    def least(self, x):
        return np.minimum.reduceat(x, self.first, 0)

    @property
    def days(self):
        return np.diff(np.r_[self.first, len(self.t)])[:, None]

    @cached_property
    def pet(self) -> np.ndarray:
        """Hargreaves evapotranspiration in mm a day. AgERA5 has a few days with Tmin above Tmax: no range, so no evaporation in this formula."""
        from xclim.indices import potential_evapotranspiration
        low = np.minimum(self.d.tasmin, self.d.tasmax).assign_attrs(units="degC")
        x = potential_evapotranspiration(tasmin=low, tasmax=self.d.tasmax.assign_attrs(units="degC"), method="HG85").transpose("time", ...).values
        return x.reshape(len(x), -1) * 86400

    @cached_property
    def pet_fao(self) -> np.ndarray:
        """FAO-56 Penman-Monteith evapotranspiration in mm a day."""
        from . import evaporation
        one = self.d.tasmax.isel(time=0, drop=True)
        lat, lon = (np.broadcast_arrays(xr.broadcast(self.d[k], one)[0].transpose(*one.dims).values, one.values)[0].ravel() for k in ("latitude", "longitude"))
        day = np.asarray(self.t.dayofyear)[:, None]
        return evaporation.penman_monteith(self.v("tasmax"), self.v("tasmin"), self.v("vp"), day, lat, evaporation.elevation(lat, lon)).astype("float32")

    @cached_property
    def thi(self) -> np.ndarray:
        """Temperature-humidity index of farm animals for every day."""
        from . import livestock
        return livestock.daily(self.v("tasmax"), self.v("tasmin"), self.v("vp"))

    def limit(self, name, percentile) -> np.ndarray:
        """The percentile of the calendar day for every day of the record (time, cell)."""
        if (name, percentile) not in self._limits:
            self._limits[name, percentile] = daily_limits(self.v(name), self.t, self.base, percentile)
        return self._limits[name, percentile]


def _order_stat(n: int, q: float):
    """Lower rank (from 0) and weight of the median-unbiased quantile (type 8 of Hyndman and Fan)."""
    h = (n + 1 / 3) * q + 1 / 3
    j = int(np.clip(np.floor(h), 1, n - 1))
    return j - 1, float(np.clip(h - j, 0, 1))


def daily_limits(v, t, base, percentile) -> np.ndarray:
    """Percentile of each calendar day from a 5-day window over the baseline years.

    A year inside the baseline gets the percentile of the other years. With its own values in the sample, a baseline year would exceed the
    limit less often than any later year, which looks like a jump at the end of the baseline (Zhang and others 2005; their bootstrap
    repeats one of the other years in place of the year left out and gives nearly the same). 29 February uses the limit of 28 February.
    """
    leap = (t.month == 2) & (t.day == 29)
    late = 0 if isinstance(t, xr.CFTimeIndex) else t.is_leap_year & (t.month > 2)
    day = np.asarray(t.dayofyear) - 1 - late - leap                                 # 0-364
    rows = np.nonzero(base & ~leap)[0]
    years = np.unique(np.asarray(t.year)[rows])
    ny = len(years)
    if len(rows) != 365 * ny:
        raise ValueError("Percentiles need complete baseline years.")
    if ny < 10:
        raise ValueError("Percentiles need at least 10 baseline years.")
    b, q = v[rows], percentile / 100
    n, half = WINDOW * ny, WINDOW // 2
    (j, g), (jo, go) = _order_stat(n, q), _order_stat(n - WINDOW, q)
    cell = np.arange(v.shape[1])
    whole, without = np.empty((365, v.shape[1]), "float32"), np.empty((ny, 365, v.shape[1]), "float32")
    offset = np.arange(ny)[:, None] * 365 + np.arange(-half, half + 1)[None]        # block of days of each year
    for d in range(365):
        a = b[(offset + d).ravel() % len(b)]
        order = np.argsort(a, 0, kind="stable")
        s = np.take_along_axis(a, order, 0)
        whole[d] = s[j] + g * (s[j + 1] - s[j])
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(n)[:, None], 0)
        gone = np.sort(rank.reshape(ny, WINDOW, -1), 1)                             # places of the 5 values left out
        low, high = np.full((ny, len(cell)), jo), np.full((ny, len(cell)), jo + 1)
        for k in range(WINDOW):                                                     # step over them
            low, high = low + (gone[:, k] <= low), high + (gone[:, k] <= high)
        x = s[low, cell]
        without[:, d] = x + go * (s[high, cell] - x)
    out = whole[day]
    for i, y in enumerate(years):
        k = np.nonzero(base & (t.year == y))[0]
        out[k] = without[i][day[k]]
    return out


def run_so_far(on: np.ndarray) -> np.ndarray:
    """Length of the unbroken run up to every day."""
    c = np.cumsum(on, 0, dtype="int32")
    return c - np.maximum.accumulate(np.where(on, 0, c), 0)


def in_run(on: np.ndarray, least: int) -> np.ndarray:
    """Days that belong to a run of at least `least` days."""
    return on & (run_so_far(on) + run_so_far(on[::-1])[::-1] - 1 >= least)


# ------------------------------------------------------------------ methods

def maximum_n_day_total(b: Block, days: int):
    x = b.v("pr")
    if days > 1:                                    # windows end inside the year and may begin before it
        c = np.cumsum(np.concatenate([np.zeros((days, x.shape[1])), x]), 0, dtype="float64")
        x = c[days:] - c[:-days]
    return b.most(x)


def count_days(b: Block, variable: str, op: str, threshold: float):
    return b.total(OPS[op](b.v(variable), threshold))


def percentile_total(b: Block, percentile: float, share: bool, min_wet_days: int):
    x = b.v("pr")
    ref = x[b.base]
    wet = ref >= 1
    enough = wet.sum(0) >= min_wet_days
    s = np.sort(np.where(wet, ref, np.inf), 0)      # wet days first, then linear interpolation between order statistics
    h = (np.maximum(wet.sum(0), 1) - 1) * percentile / 100
    i, c = np.floor(h).astype(int), np.arange(x.shape[1])
    top = np.minimum(i + 1, np.maximum(wet.sum(0) - 1, 0))
    with np.errstate(invalid="ignore"):
        limit = s[i, c] + (h - i) * (s[top, c] - s[i, c])
        heavy = b.total(np.where(x > limit, x, 0))
        if share:
            rain = b.total(np.where(x >= 1, x, 0))
            heavy = 100 * heavy / np.where(rain > 0, rain, np.nan)
    return np.where(enough, heavy, np.nan)


def longest_spell(b: Block, variable: str, op: str, threshold: float):
    return np.minimum(b.most(run_so_far(OPS[op](b.v(variable), threshold))), 365)


def spell_count(b: Block, variable: str, op: str, threshold: float, min_days: int):
    return b.total(run_so_far(OPS[op](b.v(variable), threshold)) == min_days)


def annual_extreme(b: Block, variable: str, how: str):
    return (b.most if how == "max" else b.least)(b.v(variable))


def _beyond(b, variable, percentile):
    x, lim = b.v(variable), b.limit(variable, percentile)
    return x > lim if percentile > 50 else x < lim


def percentile_days(b: Block, variable: str, percentile: float):
    return 100 * b.total(_beyond(b, variable, percentile)) / b.days


def percentile_spell_days(b: Block, variable: str, percentile: float, min_days: int):
    return b.total(in_run(_beyond(b, variable, percentile), min_days))


def heatwave(b: Block, variable: str, percentile: float, min_days: int, measure: str):
    hot = _beyond(b, variable, percentile)
    if measure == "number":
        return b.total(run_so_far(hot) == min_days)
    if measure == "longest":
        run = run_so_far(hot)
        return b.most(np.where(run >= min_days, run, 0))
    on = in_run(hot, min_days)
    n = b.total(on)
    if measure == "days":
        return n
    if measure == "intensity":
        return b.total(np.where(on, b.v(variable) - b.limit(variable, percentile), 0)) / np.where(n > 0, n, np.nan)
    raise ValueError(f"Unknown measure {measure!r}.")


def diurnal_range(b: Block):
    return b.total(np.maximum(b.v("tasmax") - b.v("tasmin"), 0)) / b.days


def growing_degree_days(b: Block, base: float, cap: float):
    return b.total((np.clip(b.v("tasmax"), base, cap) + np.clip(b.v("tasmin"), base, cap)) / 2 - base)


def water_balance(b: Block, measure: str, formula: str = "hargreaves"):
    pet = b.total({"hargreaves": lambda: b.pet, "penman_monteith": lambda: b.pet_fao}[formula]())
    if measure == "pet":
        return pet
    rain = b.total(b.v("pr"))
    return rain - pet if measure == "balance" else rain / np.where(pet > 0, pet, np.nan)


def saturation(t):
    """Saturation vapour pressure over water in hPa (FAO 56)."""
    return 6.108 * np.exp(17.27 * t / (t + 237.3))


def heat_index(t, rh):
    """Heat index in degC of the US National Weather Service: the simple formula below 80 degF, else Rothfusz with both corrections."""
    f = np.asarray(t, "float64") * 1.8 + 32
    simple = 0.5 * (f + 61 + (f - 68) * 1.2 + rh * 0.094)
    full = (-42.379 + 2.04901523 * f + 10.14333127 * rh - 0.22475541 * f * rh - 6.83783e-3 * f ** 2 - 5.481717e-2 * rh ** 2
            + 1.22874e-3 * f ** 2 * rh + 8.5282e-4 * f * rh ** 2 - 1.99e-6 * f ** 2 * rh ** 2)
    full = full - np.where((rh < 13) & (f >= 80) & (f <= 112), (13 - rh) / 4 * np.sqrt(np.maximum(17 - np.abs(f - 95), 0) / 17), 0)
    full = full + np.where((rh > 85) & (f >= 80) & (f <= 87), (rh - 85) / 10 * (87 - f) / 5, 0)
    return (np.where((simple + f) / 2 < 80, (simple + f) / 2, full) - 32) / 1.8


def wet_bulb(t, rh):
    """Wet-bulb temperature in degC at sea-level pressure (Stull 2011), made for a relative humidity of 5 to 99 %."""
    r = np.clip(rh, 5, 99)
    return (t * np.arctan(0.151977 * np.sqrt(r + 8.313659)) + np.arctan(t + r) - np.arctan(r - 1.676331) + 0.00391838 * r ** 1.5 * np.arctan(0.023101 * r) - 4.686035)


def humid_heat(b: Block, measure: str, how: str, threshold: float | None = None):
    t = b.v("tasmax")
    rh = np.clip(100 * b.v("vp") / saturation(t), 0, 100)
    x = {"heat_index": heat_index, "wet_bulb": wet_bulb}[measure](t, rh)
    return b.most(x) if how == "max" else b.total(x >= threshold)


def livestock_heat(b: Block, how: str, threshold: float | None = None):
    """The temperature-humidity index of farm animals (livestock.py): highest value, days, longest run or mean excess."""
    x = b.thi
    if how == "max":
        return b.most(x)
    on = x >= threshold
    if how == "longest":
        return np.minimum(b.most(run_so_far(on)), 365)
    n = b.total(on)
    return n if how == "count" else b.total(np.where(on, x - threshold, 0)) / np.where(n > 0, n, np.nan)


def hot_dry_months(b: Block, hot: float, dry: float):
    """Months in the hottest and in the driest part of the same calendar months of the baseline."""
    from .drought import MAX_ZERO, least_mm
    at = np.nonzero(b.t.day == 1)[0]
    at = np.unique(np.r_[0, at])
    days = np.diff(np.r_[at, len(b.t)])[:, None]
    rain, warm = np.add.reduceat(b.v("pr"), at, 0, dtype="float64"), np.add.reduceat(b.v("tasmax"), at, 0, dtype="float64") / days
    month, ref = b.t.month.values[at], b.base[at]
    both, used = np.zeros(rain.shape), np.zeros(rain.shape[1], bool)
    for m in range(1, 13):
        i = np.nonzero(month == m)[0]
        r0, w0 = rain[i[ref[i]]], warm[i[ref[i]]]
        ok = (r0.mean(0) >= least_mm(1)) & ((r0 <= 0).mean(0) <= MAX_ZERO)
        lo, hi = np.quantile(r0, dry / 100, axis=0, method="median_unbiased"), np.quantile(w0, hot / 100, axis=0, method="median_unbiased")
        both[i] = ok & (rain[i] < lo) & (warm[i] > hi)
        used |= ok
    year = np.searchsorted(b.first, at, "right") - 1
    out = np.zeros((len(b.first), rain.shape[1]))
    np.add.at(out, year, both)
    return np.where(used, out, np.nan)


METHODS = {f.__name__: f for f in (maximum_n_day_total, count_days, percentile_total, longest_spell, spell_count, annual_extreme, percentile_days, percentile_spell_days, heatwave,
                                   diurnal_range, growing_degree_days, water_balance, humid_heat, livestock_heat, hot_dry_months)}
