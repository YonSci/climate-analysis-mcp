"""Climatology, variability, anomalies and trends of annual or seasonal series."""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import kendalltau, norm, rankdata, theilslopes

from .config import BASELINE, SEASONS, previous_year_months
from .indices import complete_years, season_year


def period_values(da: xr.DataArray, season: str = "annual", how: str = "sum", season_start: int = 1) -> xr.DataArray:
    """One value per year from daily data: rainfall totals (how='sum') or means (how='mean').

    Annual totals are the daily mean x 365.25, as in the district notebooks. DJF and ONDJ are labelled
    by their January. Only complete years and seasons are kept.
    """
    if season == "annual":
        years = season_year(da.time.values, season_start)
        first, last = complete_years(da.time.values, season_start)
        inside = pd.DatetimeIndex(da.time.values)[(years >= first) & (years <= last)].normalize()
        if len(inside) > 1 and not (np.diff(inside.values) == np.timedelta64(1, "D")).all():
            raise ValueError("The daily data have missing, repeated or unordered days.")
        x = da
    elif season in SEASONS:
        months = SEASONS[season]
        x = da.isel(time=np.isin(da.time.dt.month.values, months))
        t = pd.DatetimeIndex(x.time.values)
        years = np.asarray(t.year + t.month.isin(previous_year_months(season)).astype(int))
        counts = pd.Series(years).value_counts().sort_index()
        need = [sum(pd.Period(f"{y - 1 if m in previous_year_months(season) else y}-{m:02d}").days_in_month for m in months)
                for y in counts.index]
        full = counts[counts.values == need]
        if full.empty:
            raise ValueError(f"The data do not cover one complete {season} season.")
        first, last = int(full.index[0]), int(full.index[-1])
        holes = [int(y) for y in counts.index if first < y < last and y not in full.index]
        if holes or len(full) != last - first + 1:
            raise ValueError(f"Days are missing or repeated in {season} of {holes or 'a whole year'}.")
    else:
        raise ValueError(f"Unknown season {season!r}. Use 'annual' or one of {list(SEASONS)}.")
    g = x.assign_coords(year=("time", years)).groupby("year")
    out = g.mean("time", skipna=False)
    if how == "sum":
        out = out * 365.25 if season == "annual" else g.sum("time", skipna=False)
    return out.sel(year=slice(first, last))


def _years(cal):
    return slice(int(cal[0][:4]), int(cal[1][:4]))


def climatology(y: xr.DataArray, cal=BASELINE) -> xr.Dataset:
    """Baseline mean, standard deviation and coefficient of variation (%) of yearly values."""
    b = y.sel(year=_years(cal))
    mean, std = b.mean("year"), b.std("year", ddof=1)
    return xr.Dataset({"mean": mean, "std": std, "cv": 100 * std / mean.where(mean > 0)})


def standardized_anomaly(y: xr.DataArray, cal=BASELINE) -> xr.DataArray:
    c = climatology(y, cal)
    return (y - c["mean"]) / c["std"].where(c["std"] > 0)


def _trend(v, years, method):
    if not np.isfinite(v).all():
        return np.nan, np.nan
    if np.ptp(v) == 0:
        return 0.0, 1.0         # an unchanging series has no trend; that is a result, not missing data
    slope = theilslopes(v, years)[0] * 10
    if method == "hamed_rao":
        import pymannkendall as mk
        return slope, mk.hamed_rao_modification_test(v).p
    return slope, kendalltau(years, v)[1]


def _limits(slopes, var, level):
    """Confidence limits of Sen's slope (Sen 1968) for each column: slopes sorted, var the variance of S."""
    n, c = len(slopes), norm.ppf(0.5 + level / 2) * np.sqrt(var)
    a, b = np.floor((n - c) / 2).astype(int), np.ceil((n + c) / 2).astype(int)
    k = np.arange(slopes.shape[1])
    return slopes[np.maximum(a - 1, 0), k], slopes[np.minimum(b, n - 1), k]


def _hamed_rao(v, years, with_variance=False, level=None):
    """Sen's slope per decade and Hamed-Rao p-value of many series (year, cell) at once.

    Same as pymannkendall.hamed_rao_modification_test (all lags whose rank autocorrelation is significant at 5 %; ties in the
    variance), except that the correction may only widen the variance, never shrink it. With shrinking, series of 45 years
    without any trend gave false alarms in 8.7 % of cases at the 5 % level and 1.3 % at the 0.1 % level, and some had no
    p-value at all; without it 4.8 % and 0.06 % (12,000 simulated series).
    """
    n = len(v)
    i, j = np.triu_indices(n, 1)
    d = v[j] - v[i]
    slopes = np.sort(d / (years[j] - years[i])[:, None], axis=0)
    slope = np.median(slopes, axis=0)
    step = np.median(d / (j - i)[:, None], axis=0)
    s = np.sign(d).sum(0)
    ties = (v[:, None] == v[None]).sum(0).astype(float)                         # size of the tied group of every value
    var = (n * (n - 1) * (2 * n + 5) - ((ties - 1) * (2 * ties + 5)).sum(0)) / 18
    rank = rankdata(v - np.arange(1, n + 1)[:, None] * step, axis=0)
    rank -= rank.mean(0)
    power = (rank ** 2).sum(0)
    extra, limit = np.zeros(v.shape[1]), norm.ppf(0.975) / np.sqrt(n)
    with np.errstate(invalid="ignore", divide="ignore"):
        for lag in range(1, n):
            r = (rank[lag:] * rank[:-lag]).sum(0) / power
            extra += np.where(np.abs(r) > limit, (n - lag) * (n - lag - 1) * (n - lag - 2) * r, 0)
        var = var * np.maximum(1 + 2 / (n * (n - 1) * (n - 2)) * extra, 1)
        z = np.where(s == 0, 0, (s - np.sign(s)) / np.sqrt(var))
    p = 2 * norm.sf(np.abs(z))              # not 1 - cdf, which is exactly 0 for very strong trends
    flat = np.ptp(v, axis=0) == 0
    out = np.where(flat, 0.0, slope * 10), np.where(flat, 1.0, p)
    if level:
        low, high = _limits(slopes, var, level)
        out = *out, low * 10, high * 10
    return (*out, var) if with_variance else out


def sen_interval(v, years, level: float = 0.95) -> dict:
    """Sen's slope per decade of one series with its confidence limits (Sen 1968): the ranks of the pairwise slopes at
    +-z times the standard deviation of S. The standard deviation is the one of the Hamed-Rao test, so autocorrelation widens the interval too."""
    v, years = np.asarray(v, float), np.asarray(years, float)
    if len(v) < 3 or not np.isfinite(v).all():
        return {"slope": np.nan, "low": np.nan, "high": np.nan, "p": np.nan}
    slope, p, low, high = (float(q[0]) for q in _hamed_rao(v[:, None], years, level=level))
    return {"slope": slope, "low": low, "high": high, "p": p}


def sensitivity(y: xr.DataArray, starts=(1985, 1991), cut: int = 5, shortest: int = 20) -> list[dict]:
    """The trend of one yearly series for other first and last years: the full series, later starts, and an end `cut` years earlier."""
    v, years = np.asarray(y.values, float), y.year.values.astype(int)
    out = []
    for last in (years[-1], years[-1] - cut):
        for first in (years[0], *(q for q in starts if q > years[0])):
            q = (years >= first) & (years <= last)
            if q.sum() >= shortest:
                out.append({"years": f"{first}-{last}", **sen_interval(v[q], years[q])})
    return out


def fdr(p: np.ndarray, tested: np.ndarray, alpha: float = 0.10) -> tuple[np.ndarray, float]:
    """Benjamini-Hochberg false discovery rate over the tested cells: significant cells and the p-value limit used.

    alpha=0.10 corresponds to about 5 % for spatially correlated fields (Wilks 2016).
    """
    tested = tested & np.isfinite(p)
    q = np.sort(p[tested])
    ok = np.nonzero(q <= alpha * np.arange(1, len(q) + 1) / max(len(q), 1))[0]
    if not len(ok):
        return np.zeros_like(tested), 0.0
    limit = float(q[ok[-1]])                    # may be 0 when a p-value is too small for the computer
    return tested & (p <= limit), limit


def trend(y: xr.DataArray, method: str = "original") -> xr.Dataset:
    """Sen's slope per decade and Mann-Kendall p-value.

    method='original' is the test of the district notebooks; 'hamed_rao' widens it for autocorrelation and also gives
    the 95 % confidence limits of the slope.
    """
    if method not in ("original", "hamed_rao"):
        raise ValueError("method must be 'original' or 'hamed_rao'.")
    if y.sizes["year"] < 10:
        raise ValueError(f"A trend needs at least 10 years; got {y.sizes['year']}.")
    if method == "hamed_rao":
        a = y.transpose("year", ...)
        v = a.values.reshape(a.sizes["year"], -1).astype("float64")
        out = np.full((4, v.shape[1]), np.nan)
        cells = np.nonzero(np.isfinite(v).all(0))[0]
        for k in range(0, len(cells), 2000):
            c = cells[k:k + 2000]
            out[:, c] = _hamed_rao(v[:, c], a.year.values.astype(float), level=0.95)
        at = {k: a[k] for k in a.dims[1:]}
        return xr.Dataset({k: xr.DataArray(o.reshape(a.shape[1:]), dims=a.dims[1:], coords=at) for k, o in zip(("slope_per_decade", "p_value", "slope_low", "slope_high"), out)})
    slope, p = xr.apply_ufunc(_trend, y, kwargs={"years": y.year.values, "method": method},
                              input_core_dims=[["year"]], output_core_dims=[[], []], vectorize=True)
    return xr.Dataset({"slope_per_decade": slope, "p_value": p})


def cv_change(y: xr.DataArray, cal=BASELINE, n: int = 1000, seed: int = 0) -> xr.Dataset:
    """Change in the coefficient of variation (percentage points) after the baseline, with a permutation p-value.

    Yearly values are divided by the mean of their own period, so a change in the mean alone does not count, and are then
    shuffled between the periods. This takes the different lengths of the periods into account.
    """
    y = y.transpose("year", ...)
    base = ((y.year >= int(cal[0][:4])) & (y.year <= int(cal[1][:4]))).values
    late = (y.year > int(cal[1][:4])).values
    keep = base | late
    v, late = y.values[keep], late[keep]
    ok = np.isfinite(v).all(0) & (v[~late].mean(0) > 0) & (v[late].mean(0) > 0)
    x = v[:, ok].astype("float32")
    cv = lambda a: 100 * a.std(0, ddof=1) / a.mean(0)
    change = cv(x[late]) - cv(x[~late])
    x[late] /= x[late].mean(0)
    x[~late] /= x[~late].mean(0)
    rng, hits, size = np.random.default_rng(seed), np.zeros(x.shape[1]), np.abs(change)
    s, q = x.sum(0), (x ** 2).sum(0)
    n1, n0 = int(late.sum()), int((~late).sum())
    part = lambda a, b, m: 100 * np.sqrt(np.maximum(b - a * a / m, 0) / (m - 1)) / np.maximum(a / m, 1e-6)
    for _ in range(n):
        z = x[rng.permutation(len(x))[:n1]]
        a, b = z.sum(0), (z ** 2).sum(0)
        hits += np.abs(part(a, b, n1) - part(s - a, q - b, n0)) >= size
    out = xr.Dataset()
    for k, w in (("cv_change", change), ("cv_change_p", (hits + 1) / (n + 1))):
        g = np.full(v.shape[1:], np.nan)
        g[ok] = w
        out[k] = (y.dims[1:], g)
    return out.assign_coords({k: y[k] for k in y.dims[1:]})
