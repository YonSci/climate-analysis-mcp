"""Resumable yearly downloads for Africa: CHIRPS v3 daily rainfall, AgERA5 daily Tmax/Tmin and ERA5 monthly mean temperature.

    python -m climate.download chirps 1981 2025
    python -m climate.download agera5 1981 2025
    python -m climate.download era5_monthly 1981 2025
    python -m climate.download era5_moisture 1981 2025     (monthly dew point and soil moisture)
    python -m climate.download agera5_humidity 1981 2025   (daily vapour pressure, for humid heat)
    python -m climate.download era5 1981 2025        (daily, fallback, separate folder, slow queue)

The present year as end year gives its finished months, in a separate folder (data/africa/current).
Finished years are skipped, so running the same command again resumes a stopped download.
"""
from __future__ import annotations

import argparse
import io
import logging
import os
import shutil
import sys
import tempfile
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from .config import AFRICA, DATA, MIN_FREE_GB, UNITS, current_file, era5_file, grid, times, year_file, replace

log = logging.getLogger("climate.download")
CHIRPS = "https://data.chc.ucsb.edu/products/CHIRPS/v3.0/daily/final/rnl/p25/{0:%Y}/chirps-v3.0.rnl.{0:%Y.%m.%d}.tif"
CDS_DATASET = "derived-era5-single-levels-daily-statistics"
ERA5_STAT = {"tasmax": "daily_maximum", "tasmin": "daily_minimum"}


class NotPublished(RuntimeError):
    """The provider has not released (all of) this year yet."""


def _usable(f: Path, year: int) -> bool:
    """A finished year: readable and with every day (or month). Anything else is downloaded again."""
    if not f.exists():
        return False
    try:
        with xr.open_dataarray(f) as d:
            return pd.DatetimeIndex(d.time.values).equals(times(f.stem.split("_")[0], year))
    except Exception:
        log.warning("%s can not be read and will be downloaded again", f.name)
        return False


def _permanent(ex: Exception) -> bool:
    """CDS errors that waiting does not solve: no or wrong key, licence not accepted, invalid request."""
    t = str(ex).lower()
    if "queued requests" in t:
        return False
    code = getattr(getattr(ex, "response", None), "status_code", None)
    return code in (400, 401, 403, 404, 422) or any(w in t for w in ("configuration file", "missing/incomplete", "licence", "license", "unauthorized", "authentication", "forbidden"))


def check_disk():
    free = shutil.disk_usage(DATA).free / 1e9
    if free < MIN_FREE_GB:
        raise RuntimeError(f"Only {free:.1f} GB free on the data drive; free some space and run again to resume.")


def _save(da: xr.DataArray, name: str, year: int, f: Path | None = None, months: int = 12) -> Path:
    days = times(name, year, months)
    if not pd.DatetimeIndex(da.time.values).equals(days):
        raise RuntimeError(f"{name} {year}: expected {len(days)} time steps, got {da.sizes['time']}.")
    whole, f = f is None, f or year_file(name, year)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.part")
    enc = {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan),
           "chunksizes": (min(92, len(days)), 74, 84)}
    da.astype("float32").rename(name).to_netcdf(tmp, encoding={name: enc}, engine="netcdf4")
    replace(tmp, f)       # a stopped run never leaves a half-written year behind
    if whole:
        current_file(name, year).unlink(missing_ok=True)        # its months are now part of the complete year
    return f


def _chirps_day(session, day) -> np.ndarray:
    from rasterio.io import MemoryFile
    from rasterio.windows import from_bounds
    err = None
    part = DATA / "raw" / f"chirps_{day:%Y}" / f"{day:%Y%m%d}.npy"      # finished days survive a stop
    if part.exists():
        return np.load(part)
    for attempt in range(60):           # rides out about an hour without a connection
        try:
            r = session.get(CHIRPS.format(day), timeout=(20, 60))
            if r.status_code == 404:
                old = (pd.Timestamp.today() - day).days > 120
                raise NotPublished(f"CHIRPS v3 for {day:%Y-%m-%d} " + ("was not found although it should be out; the provider may have moved its files."
                                                                       if old else "is not published yet."))
            r.raise_for_status()
            n, w, s, e = AFRICA
            with MemoryFile(r.content) as m, m.open() as src:
                x = src.read(1, window=from_bounds(w, s, e, n, src.transform).round_offsets().round_lengths())
            x = np.where(x < 0, np.nan, x)[::-1].astype("float32")        # north-up file -> ascending latitude
            tmp = part.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp, "wb") as f:
                np.save(f, x)
            replace(tmp, part)
            return x
        except NotPublished:
            raise
        except Exception as ex:
            err = ex
            time.sleep(min(60, 3 * 2 ** min(attempt, 5)))
    raise RuntimeError(f"CHIRPS {day:%Y-%m-%d} failed after 60 attempts: {err}")


def chirps_year(year: int, threads: int = 3, months: int = 12) -> Path:
    """One year, or its first months. The single days of a part year are kept, so next month only the new days are fetched."""
    import requests
    if months == 12 and year >= date.today().year:
        raise NotPublished(f"CHIRPS {year} is not complete yet; the last full year is {date.today().year - 1}.")
    lat, lon = grid()
    days = times("pr", year, months)
    raw = DATA / "raw" / f"chirps_{year}"
    raw.mkdir(parents=True, exist_ok=True)
    with requests.Session() as s, ThreadPoolExecutor(threads) as ex:
        s.headers["User-Agent"] = "python-requests"
        try:
            x = np.stack(list(ex.map(lambda d: _chirps_day(s, d), days)))
        except BaseException:
            ex.shutdown(wait=False, cancel_futures=True)
            raise
    if x.shape[1:] != (len(lat), len(lon)):
        raise RuntimeError(f"Unexpected CHIRPS grid {x.shape[1:]}.")
    da = xr.DataArray(x, dims=("time", "latitude", "longitude"), coords={"time": days, "latitude": lat, "longitude": lon},
                      attrs={"units": UNITS["pr"], "long_name": "Daily precipitation", "source": "CHIRPS v3.0 final, rnl, 0.25 degree"})
    if months < 12:
        return _save(da, "pr", year, current_file("pr", year), months)
    f = _save(da, "pr", year)
    shutil.rmtree(raw, ignore_errors=True)
    return f


def era5_year(name: str, year: int) -> Path:
    import cdsapi
    if year >= date.today().year:
        raise NotPublished(f"ERA5 {year} is not complete yet; the last full year is {date.today().year - 1}.")
    lat, lon = grid()
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        target = Path(tmp) / "era5.download"
        cdsapi.Client(quiet=True, progress=False).retrieve(CDS_DATASET, {
            "product_type": "reanalysis", "variable": ["2m_temperature"], "year": str(year),
            "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
            "daily_statistic": ERA5_STAT[name], "time_zone": "utc+00:00", "frequency": "1_hourly",
            "area": list(AFRICA)}, str(target))
        files = [target]
        if zipfile.is_zipfile(target):
            with zipfile.ZipFile(target) as z:
                files = []
                for i, m in enumerate(x for x in z.namelist() if x.endswith(".nc")):
                    f = Path(tmp) / f"part{i}.nc"       # own names: never trust paths inside an archive
                    f.write_bytes(z.read(m))
                    files.append(f)
        parts = []
        for f in files:
            with xr.open_dataset(f) as d:
                t = next(v for v in d.data_vars if d[v].ndim >= 3)
                da = d[t].rename({"valid_time": "time"}) if "valid_time" in d.dims else d[t]
                parts.append(da.squeeze(drop=True).reset_coords(drop=True).load())
        da = xr.concat(parts, "time").sortby(["time", "latitude", "longitude"])
    if float(da.max()) > 200:
        da = da - 273.15
    # ERA5 cell centres are 0.125 degree away from the CHIRPS centres: bilinear interpolation
    da = da.interp(latitude=lat, longitude=lon, method="linear").transpose("time", "latitude", "longitude")
    da["time"] = pd.DatetimeIndex(da.time.values).normalize()
    da.attrs = {"units": "degC", "long_name": f"Daily {'maximum' if name == 'tasmax' else 'minimum'} 2 m temperature",
                "source": "ERA5 daily statistics (hourly sampling, UTC days), interpolated to the CHIRPS grid"}
    return _save(da, name, year, era5_file(name, year))


ERA5_MONTHLY = "reanalysis-era5-single-levels-monthly-means"


def era5_monthly_convert(archive: Path, years, part: bool = False) -> list[Path]:
    """Monthly means in one CDS file, moved to the CHIRPS grid and saved year by year. Years with preliminary months are left out;
    part=True saves the final months at their start instead."""
    lat, lon = grid()
    with xr.open_dataset(archive) as d:
        if set(d.data_vars) != {"t2m"} or d.t2m.attrs.get("units") != "K":
            raise RuntimeError(f"ERA5 monthly means: unexpected content {({k: v.attrs.get('units') for k, v in d.data_vars.items()})}.")
        x = d.t2m.load()
    x = x.rename({"valid_time": "time"}) if "valid_time" in x.dims else x
    version = np.broadcast_to(np.asarray(x.expver.values if "expver" in x.coords else "0001").astype(str), (x.sizes["time"],))
    x = x.reset_coords(drop=True).sortby("latitude").sortby("longitude")
    x = x.assign_coords(time=pd.DatetimeIndex(x.time.values).normalize())
    if x.latitude[0] > lat[0] or x.latitude[-1] < lat[-1] or x.longitude[0] > lon[0] or x.longitude[-1] < lon[-1]:
        raise RuntimeError("ERA5 monthly means: the file does not cover Africa.")
    out, early = [], []
    for y in years:
        k = np.nonzero(x.time.dt.year.values == y)[0]
        k = k[np.argsort(x.time.values[k])]
        final = np.array([v.lstrip("0") == "1" for v in version[k]])          # 0001 = final ERA5, 0005 = ERA5T
        if part:
            k = k[:_complete_months(x.time.values[k[np.cumprod(final) == 1]], "tas", y)]
        if (part and not len(k)) or (not part and not final.all()):
            early.append(y)
            continue
        # The ERA5 points are the corners of the CHIRPS cells, so bilinear interpolation is the mean of the four corners
        a = x.isel(time=k).interp(latitude=lat, longitude=lon, method="linear").transpose("time", "latitude", "longitude") - 273.15
        a.attrs = {"units": "degC", "long_name": "Monthly mean 2 m temperature",
                   "source": "ERA5 monthly means of the reanalysis (all hours, UTC), interpolated from 0.25 degree to the CHIRPS grid"}
        out.append(_save(a, "tas", y, current_file("tas", y), len(k)) if part else _save(a, "tas", y))
    if early:
        raise NotPublished(f"ERA5 for {', '.join(map(str, early))} still has preliminary months (ERA5T); the final data follow about three months later."
                           + (" The other years were saved." if out else ""))
    return out


def _era5_monthly_get(years, months: int, part: bool = False) -> list[Path]:
    return _cds_monthly(["2m_temperature"], years, months, lambda f: era5_monthly_convert(f, years, part))


def _cds_monthly(variables, years, months: int, convert) -> list[Path]:
    """All these years in one small request."""
    import cdsapi
    check_disk()
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        target = Path(tmp) / "era5_monthly.nc"
        for attempt in range(5):
            try:
                cdsapi.Client(quiet=True, progress=False).retrieve(ERA5_MONTHLY, {
                    "product_type": ["monthly_averaged_reanalysis"], "variable": variables, "year": [str(y) for y in years],
                    "month": [f"{m:02d}" for m in range(1, months + 1)], "time": ["00:00"], "data_format": "netcdf",
                    "download_format": "unarchived", "area": list(AFRICA)}, str(target))
                break
            except Exception as ex:
                if _permanent(ex):
                    raise RuntimeError(f"CDS refused the request, so it was not repeated: {str(ex).strip()[:300]}") from ex
                if attempt == 4:
                    raise
                log.info("ERA5 monthly means: request failed (%s), next try in 1 minute", str(ex)[:150])
                time.sleep(60)
        if zipfile.is_zipfile(target):
            with zipfile.ZipFile(target) as z:
                inside = [n for n in z.namelist() if n.endswith(".nc")]
                if len(inside) != 1:
                    raise RuntimeError(f"ERA5 monthly means: {len(inside)} files in the archive, expected 1.")
                data = z.read(inside[0])
            target = Path(tmp) / "unpacked.nc"
            target.write_bytes(data)
        return convert(target)


SOIL = {"swvl1": 7, "swvl2": 21, "swvl3": 72}             # thickness of the layers in cm: 0-1 m together


def era5_moisture_convert(archive: Path, years) -> list[Path]:
    """Monthly dew point and soil moisture of the top metre, moved to the CHIRPS grid. Sea and lake points of ERA5 hold no soil
    water; they are left out of the interpolation, so coasts do not look dry."""
    lat, lon = grid()
    with xr.open_dataset(archive) as d:
        if not {"d2m", *SOIL} <= set(d.data_vars) or d.d2m.attrs.get("units") != "K":
            raise RuntimeError(f"ERA5 moisture: unexpected content {sorted(d.data_vars)}.")
        d = d[["d2m", *SOIL]].load()
    d = d.rename({"valid_time": "time"}) if "valid_time" in d.dims else d
    version = np.broadcast_to(np.asarray(d.expver.values if "expver" in d.coords else "0001").astype(str), (d.sizes["time"],))
    d = d.reset_coords(drop=True).sortby("latitude").sortby("longitude").assign_coords(time=pd.DatetimeIndex(d.time.values).normalize())
    if d.latitude[0] > lat[0] or d.latitude[-1] < lat[-1] or d.longitude[0] > lon[0] or d.longitude[-1] < lon[-1]:
        raise RuntimeError("ERA5 moisture: the file does not cover Africa.")
    water = sum(d[k] * cm for k, cm in SOIL.items()) / sum(SOIL.values())
    soil = ((water > 1e-4).any("time") & water.notnull().all("time")).astype("float32")
    move = lambda x: x.interp(latitude=lat, longitude=lon, method="linear")
    part = move(soil)
    out, early = [], []
    for y in years:
        k = np.nonzero(d.time.dt.year.values == y)[0]
        k = k[np.argsort(d.time.values[k])]
        if len(k) != 12 or not all(v.lstrip("0") == "1" for v in version[k]):
            early.append(y)
            continue
        dew = move(d.d2m.isel(time=k)).transpose("time", "latitude", "longitude") - 273.15
        dew.attrs = {"units": "degC", "long_name": "Monthly mean 2 m dew point", "source": "ERA5 monthly means, interpolated from 0.25 degree to the CHIRPS grid"}
        wet = (move((water * soil).isel(time=k)) / part.where(part >= 0.25)).transpose("time", "latitude", "longitude")
        wet.attrs = {"units": "m3/m3", "long_name": "Soil moisture, 0-1 m", "source": "ERA5 monthly means, layers 1-3 weighted by thickness, interpolated between land points to the CHIRPS grid"}
        out += [_save(dew, "tdew", y), _save(wet, "swvl", y)]
    if early:
        raise NotPublished(f"ERA5 for {', '.join(map(str, early))} is not complete or still preliminary." + (" The other years were saved." if out else ""))
    return out


def _era5_moisture(start: int, end: int, progress) -> list[Path]:
    if end >= date.today().year:
        raise NotPublished(f"ERA5 {end} is not complete yet; the last full year is {date.today().year - 1}.")
    missing = [y for y in range(start, end + 1) if not all(_usable(year_file(n, y), y) for n in NAMES["era5_moisture"])]
    if missing:
        _cds_monthly(["2m_dewpoint_temperature", *(f"volumetric_soil_water_layer_{i}" for i in (1, 2, 3))], missing, 12, lambda f: era5_moisture_convert(f, missing))
    if progress:
        progress(end - start + 1, end - start + 1)
    return [year_file(n, y) for y in range(start, end + 1) for n in NAMES["era5_moisture"]]


def elevation() -> Path:
    """Height of the land of ERA5 on the CHIRPS grid: one small field that never changes, for the Penman-Monteith formula."""
    from .evaporation import elevation_file
    f = elevation_file()
    if f.exists():
        return f

    def convert(archive):
        lat, lon = grid()
        with xr.open_dataset(archive) as d:
            if "z" not in d or d.z.attrs.get("units") != "m**2 s**-2":
                raise RuntimeError(f"ERA5 geopotential: unexpected content {sorted(d.data_vars)}.")
            z = d.z.load().squeeze(drop=True).reset_coords(drop=True).sortby("latitude").sortby("longitude") / 9.80665
        if z.latitude[0] > lat[0] or z.latitude[-1] < lat[-1] or z.longitude[0] > lon[0] or z.longitude[-1] < lon[-1]:
            raise RuntimeError("ERA5 geopotential: the file does not cover Africa.")
        z = z.interp(latitude=lat, longitude=lon, method="linear").transpose("latitude", "longitude").astype("float32").rename("elevation")
        if not bool(z.notnull().all()) or not 2000 < float(z.max()) < 6000:
            raise RuntimeError(f"ERA5 geopotential: implausible heights up to {float(z.max()):.0f} m.")
        z.attrs = {"units": "m", "long_name": "Height of the land surface in ERA5", "source": "ERA5 geopotential / 9.80665, interpolated from 0.25 degree to the CHIRPS grid"}
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.part")
        z.to_netcdf(tmp)
        replace(tmp, f)
        return [f]
    return _cds_monthly(["geopotential"], [2000], 1, convert)[0]


def _era5_monthly(start: int, end: int, progress) -> list[Path]:
    if end >= date.today().year:
        raise NotPublished(f"ERA5 {end} is not complete yet; the last full year is {date.today().year - 1}.")
    missing = [y for y in range(start, end + 1) if not _usable(year_file("tas", y), y)]
    if missing:
        _era5_monthly_get(missing, 12)
    if progress:
        progress(end - start + 1, end - start + 1)
    return [year_file("tas", y) for y in range(start, end + 1)]


AGERA5 = "sis-agrometeorological-indicators"
AGERA5_STAT = {"tasmax": ("24_hour_maximum", "Temperature_Air_2m_Max_24h"), "tasmin": ("24_hour_minimum", "Temperature_Air_2m_Min_24h"),
               "vp": ("24_hour_mean", "Vapour_Pressure_Mean_24h")}


def agera5_request(name: str, year: int, stop: threading.Event, months: int = 12):
    """Have CDS prepare one year. CDS rejects requests when this dataset's queue is full, so wait and ask again."""
    import cdsapi
    if months == 12 and year >= date.today().year:
        raise NotPublished(f"AgERA5 {year} is not complete yet; the last full year is {date.today().year - 1}.")
    for attempt in range(100):
        try:
            return cdsapi.Client(quiet=True, progress=False).retrieve(AGERA5, {
                "variable": ["vapour_pressure" if name == "vp" else "2m_temperature"], "statistic": [AGERA5_STAT[name][0]], "year": [str(year)],
                "month": [f"{m:02d}" for m in range(1, months + 1)], "day": [f"{d:02d}" for d in range(1, 32)],
                "version": "2_0", "area": list(AFRICA)})
        except Exception as ex:
            if _permanent(ex):
                raise RuntimeError(f"CDS refused the request, so it was not repeated: {str(ex).strip()[:300]}") from ex
            err = ex
            log.info("%s %s: request failed (%s), next try in 5 minutes", name, year, str(ex).strip().splitlines()[-1][:150])
            if stop.wait(300):
                break
    raise RuntimeError(f"AgERA5 {name} {year} failed: {err}")


def _overlap(src, dst, src_res, dst_res):
    """Overlap length of every target cell (rows) with every source cell (columns)."""
    a = np.minimum(src[None] + src_res / 2, dst[:, None] + dst_res / 2)
    b = np.maximum(src[None] - src_res / 2, dst[:, None] - dst_res / 2)
    return np.clip(a - b, 0, None)


def agera5_convert(archive: Path, name: str, year: int, part: bool = False) -> Path:
    """Area-average the 0.1 degree daily files in the archive to the CHIRPS grid; cells without data are left out of the mean."""
    lat, lon = grid()
    days, out, wy, wx, first = [], [], None, None, None
    with zipfile.ZipFile(archive) as z:
        for n in sorted(x for x in z.namelist() if x.endswith(".nc")):
            with xr.open_dataset(io.BytesIO(z.read(n)), engine="h5netcdf") as d:
                a = d[AGERA5_STAT[name][1]].isel(time=0).load()
                if a.attrs.get("units") != ("hPa" if name == "vp" else "K"):
                    raise RuntimeError(f"AgERA5 {name} {year}: unexpected units {a.attrs.get('units')!r}.")
                days.append(d.time.values[0])
            if first is not None and not (np.array_equal(first[0], a.lat.values) and np.array_equal(first[1], a.lon.values)):
                raise RuntimeError(f"AgERA5 {name} {year}: the grid changes within the year ({n}).")
            if wy is None:
                first = a.lat.values, a.lon.values
                wy = _overlap(a.lat.values, lat, 0.1, 0.25) * np.cos(np.deg2rad(a.lat.values))
                wx = _overlap(a.lon.values, lon, 0.1, 0.25).T
            ok = np.isfinite(a.values)
            w = wy @ ok.astype(float) @ wx
            t = wy @ np.where(ok, a.values, 0).astype(float) @ wx
            out.append(np.where(w > 0, t / np.where(w > 0, w, 1) - (0 if name == "vp" else 273.15), np.nan).astype("float32"))
    da = xr.DataArray(np.stack(out), dims=("time", "latitude", "longitude"),
                      coords={"time": pd.DatetimeIndex(days).normalize(), "latitude": lat, "longitude": lon},
                      attrs={"units": UNITS[name], "long_name": "Daily mean vapour pressure" if name == "vp" else f"Daily {'maximum' if name == 'tasmax' else 'minimum'} 2 m temperature",
                             "source": "AgERA5 v2.0 (local-time days), area-averaged from 0.1 degree to the CHIRPS grid"})
    if part:
        m = _complete_months(da.time.values, name, year)
        if not m:
            raise NotPublished(f"AgERA5 has no complete month for {year} yet.")
        return _save(da.isel(time=slice(len(times(name, year, m)))), name, year, current_file(name, year), m)
    return _save(da, name, year)


def agera5_year(name: str, year: int, result, part: bool = False) -> Path:
    raw = DATA / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=raw) as tmp:
        for attempt in range(10):
            target = Path(tmp) / f"agera5_{attempt}.zip"
            try:
                result.download(str(target))
                with zipfile.ZipFile(target) as z:
                    if bad := z.testzip():
                        raise RuntimeError(f"damaged file in the archive: {bad}")
                break
            except Exception as ex:
                log.info("%s %s: download failed (%s), next try in 1 minute", name, year, str(ex)[:150])
                target.unlink(missing_ok=True)
                if attempt == 9:
                    raise
                time.sleep(60)
        for attempt in range(10):
            try:
                return agera5_convert(target, name, year, part)
            except (OSError, MemoryError) as ex:        # typically no free memory while something else is running
                if attempt == 9:
                    raise
                log.info("%s %s: conversion failed (%s), next try in 1 minute", name, year, str(ex)[:150])
                time.sleep(60)


def _agera5(todo, progress) -> list[Path]:
    """One request at a time at CDS; the next year is prepared there while this one is transferred."""
    missing = [t for t in todo if not _usable(year_file(*t), t[1])]
    done, stop = len(todo) - len(missing), threading.Event()
    ex = ThreadPoolExecutor(1)
    try:
        nxt = ex.submit(agera5_request, *missing[0], stop) if missing else None
        for i, (n, y) in enumerate(missing):
            check_disk()
            t = time.time()
            result = nxt.result()
            nxt = ex.submit(agera5_request, *missing[i + 1], stop) if i + 1 < len(missing) else None
            f = agera5_year(n, y, result)
            log.info("%s %s saved: %.0f MB in %.0f s", n, y, f.stat().st_size / 1e6, time.time() - t)
            if progress:
                progress(done + i + 1, len(todo))
    finally:
        stop.set()
        ex.shutdown(wait=False, cancel_futures=True)
    return [year_file(*t) for t in todo]


def _complete_months(t, name: str, year: int) -> int:
    """How many months from January on have all their time steps."""
    t = pd.DatetimeIndex(t)
    m = 0
    while m < 12 and (want := times(name, year, m + 1)).isin(t).all() and t[:len(want)].equals(want):
        m += 1
    return m


def months_on_disk(name: str, year: int) -> int:
    """Months in the file of a year that is not complete yet."""
    f = current_file(name, year)
    if not f.exists():
        return 0
    try:
        with xr.open_dataarray(f) as d:
            return _complete_months(d.time.values, name, year)
    except Exception:
        return 0


WAIT = {"pr": 14, "tasmax": 10, "tasmin": 10, "vp": 10, "tas": 6}        # days after the end of a month before it is worth asking for it


def _part_year(names, year: int) -> list[Path]:
    """The published months, from January on, of a year that is not complete."""
    out = []
    for n in names:
        seen = pd.Timestamp.today() - pd.Timedelta(days=WAIT[n])
        last = seen.month - 1 if seen.year == year else 11 if seen.year > year else 0
        nothing = NotPublished(f"No month of {year} is published yet.")
        if n == "pr":                       # the last day of a month shows whether the month is out
            import requests
            (DATA / "raw" / f"chirps_{year}").mkdir(parents=True, exist_ok=True)
            with requests.Session() as s:
                while last:
                    try:
                        _chirps_day(s, times(n, year, last)[-1])
                        break
                    except NotPublished:
                        last -= 1
        if not last:
            raise nothing
        f = current_file(n, year)
        if months_on_disk(n, year) < last:
            check_disk()
            t = time.time()
            if n == "pr":
                chirps_year(year, months=last)
            elif n == "tas":
                _era5_monthly_get([year], last, part=True)
            else:
                agera5_year(n, year, agera5_request(n, year, threading.Event(), last), part=True)
            log.info("%s %s, %d months saved: %.0f MB in %.0f s", n, year, months_on_disk(n, year), f.stat().st_size / 1e6, time.time() - t)
        out.append(f)
    return out


def download(dataset: str, start: int, end: int, progress=None) -> list[Path]:
    """Complete years, and the finished months of the present year if it is the end year. The same is done for last year
    while its last months are not published."""
    this = date.today().year
    if dataset == "era5" or end < this - 1:
        return _full_years(dataset, start, end, progress)
    if dataset == "era5_moisture":
        return _full_years(dataset, start, end, progress)       # complete years only
    names = NAMES.get(dataset)
    if end > this or not names or not 1981 <= start <= end:
        if names and end > this:
            raise NotPublished(f"{end} is in the future; the present year is {this}.")
        return _full_years(dataset, start, end, progress)       # raises the message for wrong input
    out, part = [], [this] if end == this else []
    if start < this:
        try:
            out = _full_years(dataset, start, this - 1, progress)
        except NotPublished:
            before = [year_file(n, y) for y in range(start, this - 1) for n in names]
            if not all(f.exists() for f in before):
                raise
            out, part = before, [this - 1, *part]
    for y in part:
        try:
            out += _part_year(names, y)
        except NotPublished:
            if not out:
                raise
            log.info("%s: no finished month of %s is published yet", dataset, y)
    return out


NAMES = {"chirps": ["pr"], "agera5": ["tasmax", "tasmin"], "era5_monthly": ["tas"], "era5_moisture": ["tdew", "swvl"], "agera5_humidity": ["vp"], "era5": ["tasmax", "tasmin"]}


def _full_years(dataset: str, start: int, end: int, progress=None) -> list[Path]:
    names = NAMES.get(dataset)
    if names is None:
        raise ValueError(f"Unknown dataset {dataset!r}. Use 'chirps', 'agera5', 'era5_monthly', 'era5_moisture' or 'agera5_humidity'.")
    if not 1981 <= start <= end:
        raise ValueError("Years must satisfy 1981 <= start <= end.")
    todo = [(n, y) for y in range(start, end + 1) for n in names]
    if dataset == "agera5_humidity":
        elevation()                                     # the same formula needs both
    if dataset in ("agera5", "agera5_humidity"):
        return _agera5(todo, progress)
    if dataset == "era5_moisture":
        return _era5_moisture(start, end, progress)
    if dataset == "era5_monthly":
        return _era5_monthly(start, end, progress)
    out = []
    for i, (n, y) in enumerate(todo, 1):
        f = era5_file(n, y) if dataset == "era5" else year_file(n, y)
        if not _usable(f, y):
            check_disk()
            t = time.time()
            f = chirps_year(y) if n == "pr" else era5_year(n, y)
            log.info("%s %s saved: %.0f MB in %.0f s", n, y, f.stat().st_size / 1e6, time.time() - t)
        out.append(f)
        if progress:
            progress(i, len(todo))
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("dataset", choices=["chirps", "agera5", "era5_monthly", "era5_moisture", "agera5_humidity", "era5"])
    a.add_argument("start", type=int)
    a.add_argument("end", type=int)
    a = a.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(message)s")
    download(a.dataset, a.start, a.end)
