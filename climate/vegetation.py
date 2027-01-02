"""Vegetation and forage conditions from satellite greenness (NDVI): growing-season mean, trend, and the Vegetation Condition Index (VCI).

    python -m climate.vegetation            fetches the data once (2.7 GB to download, about 0.2 GB kept)

Data: PKU GIMMS NDVI V1.2, the version joined with MODIS (Li and others 2023, Earth System Science Data 15, 4181-4203, doi:10.5281/zenodo.8253971), CC BY 4.0.
Half-monthly, 1/12 degree, 1982 to 2022. It was made consistent over the change of satellites, which older long records are not. It is not continued.
Nine cells make one cell of 0.25 degree; the two halves make a month.

NDVI shows how green the land is. It does not measure the weight or the quality of forage, and it does not tell grass from trees or crops.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import warnings
import zipfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import analysis, config, regions, variability
from .config import AFRICA, BASE, BASE_TAG, OUTPUTS, open_data, replace

METHOD = 2                                       # raise it when a calculation in this file changes
FIRST, LAST = 1982, 2022
RECORD = "https://zenodo.org/api/records/8253971"
WANTED = "PKU_GIMMS_NDVI_AVHRR_MODIS_consolidated_"
SOURCE = "PKU GIMMS NDVI V1.2, joined with MODIS, half-monthly, averaged from 1/12 to 0.25 degree"
MISSING, SCALE = 65535, 0.001
MODIS_FROM = 2003                                # from here on the values are those of MODIS
LEAST_CELLS = 5                                  # of the nine small cells
BARE = 0.1                                       # mean NDVI of the year: below it the land is bare or nearly so
FLAT = 0.1                                       # difference of the greenest and the least green month: below it every month is growing season
HALF = 0.5                                       # a month belongs to the growing season from this share of the way from the least green to the greenest month (White and others 1997)
COVER = 0.75                                     # share of the growing-season months that must have a VCI
LEAST_REFERENCE = 20                             # years of a VCI reference period
POOR = 35.0                                      # VCI below which vegetation is under stress (Kogan 1995)
r = analysis.r


def file() -> Path:
    return config.DATA / "vegetation" / "ndvi_africa.nc"


# ------------------------------------------------------------------ download

def _bits(qc, year):
    """True where a value was filled in or is doubtful: interpolated, snow, cloud, or estimated from other years. The codes have three digits."""
    return np.isin(qc % 10, (2, 3, 4)) if year >= MODIS_FROM else np.isin(qc // 10 % 10, (1, 2))


def _coarse(x, good):
    """Means of 3 x 3 cells with at least LEAST_CELLS values, and how many there are."""
    a, b = x.shape[0] // 3, x.shape[1] // 3
    n = good.reshape(a, 3, b, 3).sum((1, 3))
    s = np.where(good, x, 0).reshape(a, 3, b, 3).sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= LEAST_CELLS, s / n, np.nan), n


def read_half(path: str, year: int) -> tuple[np.ndarray, np.ndarray]:
    """One file: NDVI on the Africa grid (south to north), and the share (%) of its cells that were filled in or are doubtful."""
    import rasterio
    from rasterio.windows import Window
    n, w, s, e = AFRICA
    with rasterio.open(path) as f:
        if f.count < 2 or f.shape != (2160, 4320):
            raise RuntimeError(f"{path.rsplit('/', 1)[1]} has another layout than described by its makers.")
        if f.crs and (abs(f.transform.a - 1 / 12) > 1e-6 or abs(f.transform.c + 180) > 1e-6 or abs(f.transform.f - 90) > 1e-6):
            raise RuntimeError(f"{path.rsplit('/', 1)[1]} does not cover the world from 90° N and 180° W in cells of 1/12 degree.")
        win = Window(round((w + 180) * 12), round((90 - n) * 12), round((e - w) * 12), round((n - s) * 12))
        x, q = f.read(1, window=win).astype("int64"), f.read(2, window=win).astype("int64")
    good = x != MISSING
    if x[good].size and (x[good].min() < 0 or x[good].max() > 1000):
        raise RuntimeError(f"{path.rsplit('/', 1)[1]} holds impossible values.")
    v, _ = _coarse(x * SCALE, good)
    bad, _ = _coarse(100.0 * _bits(q, year), good)
    return v[::-1].astype("float32"), bad[::-1].astype("float32")


def read_zip(z: Path, done=None) -> xr.Dataset:
    """The months of one of the four files."""
    with zipfile.ZipFile(z) as q:
        known = {m[1]: n for n in q.namelist() if (m := re.search(r"_(\d{8})\.tif$", n))}
    a, b = (int(y) for y in re.search(r"_(\d{4})_(\d{4})\.", z.name).groups())
    t = pd.date_range(f"{a}-01-01", f"{b}-12-01", freq="MS")
    if gone := [f"{m:%Y%m}{h:02d}" for m in t for h in (1, 2) if f"{m:%Y%m}{h:02d}" not in known]:
        raise RuntimeError(f"{z.name} lacks {len(gone)} half-months, for example {gone[0]}.")
    lat, lon = config.grid()
    x, bad = np.empty((len(t), len(lat), len(lon)), "float32"), np.empty((len(t), len(lat), len(lon)), "float32")
    for i, m in enumerate(t):
        h = [read_half(f"/vsizip/{z.as_posix()}/{known[f'{m:%Y%m}{k:02d}']}", m.year) for k in (1, 2)]
        with _quiet():
            x[i], bad[i] = (np.nanmean(np.stack([p[j] for p in h]), 0) for j in (0, 1))
        if done:
            done(i + 1, len(t))
    c = {"time": t, "latitude": lat, "longitude": lon}
    return xr.Dataset({"ndvi": (tuple(c), x, {"units": "1", "long_name": "Mean NDVI of the month"}), "filled": (tuple(c), bad, {"units": "%", "long_name": "Share of values that were interpolated, cloudy, snowy or estimated"})}, coords=c)


@contextmanager
def _quiet():
    """Cells without any value give a missing mean, which is no reason for a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        yield


def check(ds: xr.Dataset) -> dict:
    """What would show a broken file."""
    t = pd.DatetimeIndex(ds.time.values)
    if not t.equals(pd.date_range(f"{FIRST}-01-01", f"{LAST}-12-01", freq="MS")):
        raise RuntimeError("NDVI: months are missing or double.")
    low, high, n = float(ds.ndvi.min()), float(ds.ndvi.max()), ds.ndvi.notnull().sum(("latitude", "longitude")).values
    if low < 0 or high > 1:
        raise RuntimeError(f"NDVI: impossible values ({low:g} to {high:g}).")
    if n.min() < 0.8 * np.median(n):
        raise RuntimeError(f"NDVI: {t[int(n.argmin())]:%Y-%m} has far fewer cells than the other months.")
    return {"months": f"{t[0]:%Y-%m} to {t[-1]:%Y-%m}", "cells_per_month": [int(n.min()), int(n.max())], "ndvi_range": [r(low, 3), r(high, 3)]}


def download(progress=None) -> dict:
    """Fetches the four files one after the other, checks each against its published checksum, keeps the months of Africa and deletes it."""
    import requests
    from .catalogue import _fetch
    d = file().parent
    d.mkdir(parents=True, exist_ok=True)
    if not file().exists():
        answer = requests.get(RECORD, headers={"User-Agent": "python-client"}, timeout=120)
        answer.raise_for_status()
        files = sorted((f for f in answer.json()["files"] if f["key"].startswith(WANTED)), key=lambda f: f["key"])
        if len(files) != 4:
            raise RuntimeError(f"Zenodo lists {len(files)} files instead of 4; the record may have changed. Nothing was fetched.")
        sums, parts, step = {}, [], 100 * len(files)
        for i, f in enumerate(files):
            part = d / (f["key"][:-4] + ".nc")
            want = f["checksum"].split(":")[1]
            if not part.exists():
                from .download import check_disk
                check_disk()
                z = d / f["key"]
                say = lambda a, b, base=0, size=60: progress(100 * i + base + round(size * a / b), step) if progress else None
                _fetch(f["links"]["self"], z, say, f["size"])
                with open(z, "rb") as q:
                    right = hashlib.file_digest(q, "md5").hexdigest() == want
                if not right:
                    z.unlink()
                    raise RuntimeError(f"{f['key']} arrived damaged (its checksum differs) and was deleted. Start the download again.")
                _write(read_zip(z, lambda a, b: say(a, b, 60, 40)).assign_attrs(md5=want), part)
                z.unlink()
            with open_data(part) as q:
                sums[f["key"]] = q.attrs["md5"]
            parts.append(part)
        ds = xr.concat([xr.load_dataset(p) for p in parts], "time").sortby("time")
        check(ds)
        ds.attrs = {"title": "PKU GIMMS NDVI V1.2, Africa, monthly, 0.25 degree", "source": SOURCE, "doi": "10.5281/zenodo.8253971", "licence": "CC BY 4.0", "md5_of_parts": json.dumps(sums)}
        _write(ds, file())
        for p in parts:
            p.unlink(missing_ok=True)
    with open_data(file()) as ds:
        found = check(ds)
    if progress:
        progress(400, 400)
    return found | {"file": str(file()), "size_mb": round(file().stat().st_size / 1e6), "source": SOURCE, "next": "analyze_vegetation now works for 1982-2022."}


def _write(ds, to: Path):
    tmp = to.with_suffix(f".{os.getpid()}.part")
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4, "dtype": "float32", "chunksizes": tuple(min(a, b) for a, b in zip((12, 74, 84), ds[v].shape))} for v in ds.data_vars})
    replace(tmp, to)


# ------------------------------------------------------------------ calculation

def growing_months(clim: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """From the mean NDVI of the 12 months (month, cell): which months are growing season, and the month (0-11) with which the year of the cell begins,
    the one after its least green month, so that no growing season is cut at New Year."""
    low, high = clim.min(0), clim.max(0)
    grows = (clim >= low + HALF * (high - low)) | (high - low < FLAT)
    return grows, np.where(high - low < FLAT, 0, (clim.argmin(0) + 1) % 12)


def condition(x: np.ndarray, reference=slice(None)) -> np.ndarray:
    """VCI in % (Kogan 1995) of (year, month, cell): 0 = the least green, 100 = the greenest value of the same month in the reference years.
    Values beyond that range, possible in other years, become 0 or 100. Where a month never changes there is no VCI."""
    low, high = x[reference].min(0), x[reference].max(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(high > low, np.clip(100 * (x - low) / (high - low), 0, 100), np.nan)


def by_season(x: np.ndarray, grows: np.ndarray, begins: np.ndarray, how) -> np.ndarray:
    """One value for each year and cell from (year, month, cell): how(values, months) over the growing months of the cell's own year.
    A year that begins in February to July has the number of the calendar year in which it begins, one that begins later the number of the next. Years that the record does not hold completely are missing."""
    years, _, cells = x.shape
    flat, out = x.reshape(years * 12, cells), np.full((years, cells), np.nan)
    for s in np.unique(begins):
        at = np.nonzero(begins == s)[0]
        use = np.roll(grows[:, at], -s, 0)
        for y in range(years):
            a = 12 * (y - (s >= 7)) + s
            if a >= 0 and a + 12 <= len(flat):
                out[y, at] = how(flat[a:a + 12, at], use)
    return out


def _share(q, v, use):
    """Sum of q over the growing months with a value, divided by their number; missing if fewer than COVER of the growing months have one."""
    has = use & np.isfinite(v)
    n = has.sum(0)
    return np.where(n >= COVER * use.sum(0), np.where(has, q, 0).sum(0) / np.maximum(n, 1), np.nan)


def _mean(v, use):
    return _share(v, v, use)


def _poor(v, use):
    """A month without a VCI is neither poor nor good: it does not count."""
    return 100 * _share(v < POOR, v, use)


def _known(v, use):
    return 100 * (use & np.isfinite(v)).sum(0) / use.sum(0)


def _trend(y: np.ndarray, years: np.ndarray):
    """Slope per decade, p-value and limits; each cell with the years it has, which are without gaps."""
    out = np.full((4, y.shape[1]), np.nan)
    has = np.isfinite(y)
    for pattern in np.unique(has, axis=1).T:
        at = np.nonzero((has == pattern[:, None]).all(0))[0]
        if pattern.sum() >= 30:
            out[:, at] = variability._hamed_rao(y[pattern][:, at].astype("float64"), years[pattern].astype(float), level=0.95)
    return out


def plan(region, start_year, end_year, year, vci_reference=None):
    """Refuses a wrong request before a job starts; else the baseline years, the single year, the region and the reference years of the VCI."""
    if not file().exists():
        raise ValueError("The vegetation data are not on this computer. Run download_data with dataset='ndvi' (2.7 GB once).")
    a, b = max(BASE[0], FIRST), BASE[1]
    year = year or end_year
    if not (b < start_year <= end_year <= LAST and end_year - start_year >= 4):
        raise ValueError(f"start_year and end_year must lie after the baseline {a}-{b}, end by {LAST}, the last year of the vegetation data, and hold at least 5 years.")
    if not FIRST <= year <= LAST:
        raise ValueError(f"year must lie in {FIRST}-{LAST}.")
    try:
        c, d = (int(y) for y in vci_reference or (FIRST, LAST))
    except (TypeError, ValueError):
        raise ValueError("vci_reference must be two years, for example [1982, 2010].") from None
    if not (FIRST <= c and d <= LAST and d - c + 1 >= LEAST_REFERENCE):
        raise ValueError(f"vci_reference must lie in {FIRST}-{LAST} and hold at least {LEAST_REFERENCE} years.")
    return a, b, year, regions.resolve(region), (c, d)


def analyze(region="Africa", start_year=2011, end_year=LAST, year=None, vci_reference=None, progress=None) -> dict:
    """NDVI of the growing season and vegetation condition of start_year..end_year against the baseline, the trend of 1982-2022, and one year.
    vci_reference: the years whose lowest and highest values are 0 and 100 of the VCI (default: the whole record)."""
    a, b, year, (rid, label, iso), scale = plan(region, start_year, end_year, year, vci_reference)
    with open_data(file()) as f:
        W = regions.region_weights(iso, f)
        m, sy, sx = analysis._box(W, f)
        d = f.isel(latitude=sy, longitude=sx).load()
    if progress:
        progress(1, 4)
    shape, years = m[sy, sx].shape, np.arange(FIRST, LAST + 1)
    x = d.ndvi.values.reshape(len(years), 12, -1).astype("float64")
    land = m[sy, sx].ravel()
    whole = land & np.isfinite(x).all((0, 1))
    clim = x[(years >= a) & (years <= b)].mean(0)
    with np.errstate(invalid="ignore"):
        ok = whole & (clim.mean(0) >= BARE)
    if not ok.any():
        raise ValueError(f"{label} has no cells with enough vegetation (mean NDVI of {BARE} or more) and a complete record.")
    at = np.nonzero(ok)[0]
    x, clim = x[:, :, at], clim[:, at]
    grows, begins = growing_months(clim)
    vci = condition(x, (years >= scale[0]) & (years <= scale[1]))
    green = by_season(x, grows, begins, _mean)
    state, poor = by_season(vci, grows, begins, _mean), by_season(vci, grows, begins, _poor)
    known = by_season(vci, grows, begins, _known)
    filled = by_season(d.filled.values.reshape(len(years), 12, -1)[:, :, at].astype("float64"), grows, begins, _mean)
    if progress:
        progress(2, 4)
    old, new = (years >= a) & (years <= b), (years >= start_year) & (years <= end_year)
    with _quiet():
        ref, now, p0, p1 = (np.nanmean(v[q], 0) for v, q in ((green, old), (green, new), (poor, old), (poor, new)))
        cloud, known = np.nanmean(filled, 0), np.nanmean(known, 0)
    slope, p, low, high = _trend(green, years)
    one = list(years).index(year)
    span, both = f"{start_year}-{end_year}", f"{start_year}-{end_year}_vs_{a}-{b}"
    full, scaled = f"{FIRST}-{LAST}", "-".join(map(str, scale))
    values = {"mean": (ref, "1", f"{a}-{b}", "Mean NDVI of the growing season"), "mean_recent": (now, "1", span, "Mean NDVI of the growing season"),
              "change": (now - ref, "1", both, "Difference of two means of the growing-season NDVI"), "change_pct": (100 * (now / ref - 1), "%", both, "Difference of two means in percent"),
              "slope_per_decade": (slope, "1/decade", full, "Sen's slope of the growing-season NDVI"), "slope_pct_per_decade": (100 * slope / ref, "%/decade", full, "Sen's slope in percent of the baseline mean"),
              "slope_low": (low, "1/decade", full, "Lower 95 % limit"), "slope_high": (high, "1/decade", full, "Upper 95 % limit"), "p_value": (p, "1", full, "Hamed-Rao p-value"),
              "poor_months": (p0, "%", f"{a}-{b}", f"Growing-season months with VCI below {POOR:.0f}"), "poor_months_recent": (p1, "%", span, f"Growing-season months with VCI below {POOR:.0f}"),
              "poor_months_change": (p1 - p0, "percentage points", both, "Difference of two shares"), "vci": (state[one], "%", str(year), "Mean VCI of the growing season"),
              "growing_months": (grows.sum(0).astype(float), "months", f"{a}-{b}", "Length of the growing season"), "filled": (cloud, "%", full, "Values of the growing season that were interpolated, cloudy or estimated"),
              "vci_coverage": (known, "%", full, "Growing-season months that have a VCI")}
    ds = xr.Dataset(coords={k: d[k] for k in ("latitude", "longitude")})
    for k, (v, unit, when, name) in values.items():
        g = np.full(ok.size, np.nan, "float32")
        g[at] = v
        ds[k] = (("latitude", "longitude"), g.reshape(shape), {"units": unit, "period": when, "long_name": name})
    tested = np.zeros(ok.size, bool)
    tested[at] = np.isfinite(p)
    sig, limit = variability.fdr(ds.p_value.values, tested.reshape(shape))
    ds["significant"] = (("latitude", "longitude"), np.where(tested.reshape(shape), sig, -1).astype("int8"), {"long_name": "Significant trend after false discovery rate correction (10 %)", "p_limit": limit, "flag_values": "-1 not tested, 0 no, 1 yes", "period": full})
    ds = analysis.with_reasons(ds, whole.reshape(shape), BARE_LAND=(whole & ~ok).reshape(shape), OTHER=~np.isfinite(ds.poor_months.values))
    ds.attrs = {"region": label, "variable": "vegetation", "season": "growing season", "baseline": f"{a}-{b}", "vci_reference": scaled,
                **(analysis.provenance([], FIRST, LAST, also=[file()], analysis="vegetation", region=rid, method=METHOD, recent=span, year=year, vci_reference=scaled) | {"source": SOURCE, "input_variables": "ndvi"})}
    path = analysis.save(ds, OUTPUTS / "vegetation" / rid / f"vegetation_{start_year}_{end_year}_{year}{'' if scale == (FIRST, LAST) else f'_vci{scaled}'}{BASE_TAG}.nc")
    if progress:
        progress(3, 4)

    w = W.reshape(m.shape)[sy, sx].ravel()[at]

    def mean(v):
        q = np.isfinite(v)
        return float((v[q] * w[q]).sum() / w[q].sum()) if w[q].sum() > 0.5 * w.sum() else np.nan
    table = pd.DataFrame({"year": years, "growing_season_ndvi": [mean(v) for v in green], "vci_pct": [mean(v) for v in state], "poor_months_pct": [mean(v) for v in poor]}).round(4)
    csv = Path(path).with_name(Path(path).stem + "_years.csv")
    table.to_csv(csv, index=False)
    s = sig.ravel()[at]
    share = lambda q: r(100 * w[q].sum() / w.sum(), 1)
    up = slope > 0
    if progress:
        progress(4, 4)
    worst = table.dropna().nsmallest(3, "vci_pct")
    return {"region": label, "baseline": f"{a}-{b}", "recent": span, "growing_season_ndvi": {"baseline": r(mean(ref), 3), "recent": r(mean(now), 3), "change_pct": r(100 * (mean(now) / mean(ref) - 1), 1)},
            "poor_vegetation_months_pct": {"baseline": r(mean(p0), 1), "recent": r(mean(p1), 1)}, "vci_of_year": {"year": year, "mean_pct": r(mean(state[one]), 1), "area_below_35_pct": r(100 * w[state[one] < POOR].sum() / w[q].sum(), 1) if (q := np.isfinite(state[one])).any() else None}, "vci_reference": scaled, "vci_months_with_value_pct": r(mean(known), 1),
            "years_with_lowest_vci": {int(q.year): r(q.vci_pct, 1) for q in worst.itertuples()},
            "trend": {"years": full, "area_greening_significant_pct": share(s & up), "area_browning_significant_pct": share(s & ~up), "area_not_significant_pct": share(~s), "median_pct_per_decade": r(np.nanmedian(100 * slope / ref), 2)},
            "filled_or_cloudy_values_pct": r(mean(cloud), 1), "area_with_values_pct_of_region": analysis.coverage(W.reshape(m.shape)[sy, sx], ok.reshape(shape), iso), "grid_file": path, "series_file": str(csv),
            "map_variables": [k for k in ds.data_vars if k not in config.NOT_MAPPED], "provenance": analysis._origin(path),
            "note": f"Means over each cell's own growing season (months in which its mean NDVI has passed half of the way from the least green to the greenest month). VCI: 0 = the least green, 100 = the greenest value of the same month in {FIRST}-{LAST}; below {POOR:.0f} is poor. Land with a mean NDVI below {BARE} is left out. Differences of two periods are not tested; the trend is.",
            "caution": "NDVI shows greenness, not the amount or quality of forage, and does not tell grass from trees or crops. Greening also comes from more carbon dioxide, irrigation and land use, not from rain alone. "
                       f"The record ends in {LAST}: it can not show the present state of pastures. In cloudy forest many values are filled in, and dense forest saturates the signal."}


if __name__ == "__main__":
    print(json.dumps(download(lambda a, b: print(f"{a} of {b}", flush=True)), indent=1))
