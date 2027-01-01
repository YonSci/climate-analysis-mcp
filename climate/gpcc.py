"""Monthly rain-gauge analysis of GPCC (Deutscher Wetterdienst) for all of Africa, in cells of 1 degree, for comparison with CHIRPS.

The files of several years or of one month come from the open data server of DWD, each with an MD5 checksum. What is there and intact is not fetched again.
GPCC adds a month about two months later; the recent months rest on fewer gauges than the older ones.
"""
from __future__ import annotations

import gzip
import hashlib
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from . import config
from .config import replace

URL = "https://opendata.dwd.de/climate_environment/GPCC/GPCC_Precipitation_Analysis_Monthly/Version_2025/100_degree/"
NAME = "gpcc_precipitation_analysis_monthly_{}_v2025_100.nc.gz"
FIRST, KEEP = 1981, ["precip", "precip_infill", "gauge"]
LAT, LON = np.arange(-35.5, 38), np.arange(-25.5, 58)          # the cells of 1 degree that hold 16 cells of the Africa grid
TRIES = 5


def folder() -> Path:
    return config.DATA / "raw" / "compare" / "gpcc"


def file() -> Path:
    return config.DATA / "raw" / "compare" / "gpcc_africa.nc"


def months_of(part: str) -> pd.DatetimeIndex:
    """'1981_1985' is five years, '2025_11' one month."""
    a, b = part.split("_")
    return pd.date_range(f"{a}-01-01", f"{b}-12-01", freq="MS") if len(b) == 4 else pd.DatetimeIndex([f"{a}-{b}-01"])


def _ask(s, name: str) -> bytes:
    import requests
    for k in range(TRIES):
        try:
            q = s.get(URL + name, timeout=120)
            q.raise_for_status()
            return q.content
        except requests.RequestException as e:
            if k == TRIES - 1 or getattr(e.response, "status_code", 500) in (403, 404):
                raise RuntimeError(f"GPCC: {name or 'the list of files'} could not be fetched from Deutscher Wetterdienst ({type(e).__name__}). Start the download again later; finished files are kept.") from e
            time.sleep(5 * 2 ** k)


def parts(listing: str) -> list[str]:
    """The files needed from 1981 on, without a gap. A year that DWD has already joined into a longer file is not taken twice."""
    found = sorted(set(re.findall(NAME.format(r"(\d{4}_\d{2,4})").replace(".nc.gz", r"\.nc\.gz"), listing)), key=lambda p: (-len(p), p))       # files of years before files of months
    out, seen = [], set()
    for p in found:
        m = set(months_of(p))
        if min(m).year >= FIRST and not m & seen:
            out.append(p)
            seen |= m
    if not seen or sorted(seen) != list(pd.date_range(f"{FIRST}-01-01", max(seen), freq="MS")):
        raise RuntimeError("GPCC: the months on the server have a gap, so nothing was changed.")
    return sorted(out)


def read(path: Path) -> xr.Dataset:
    """One file, cut to Africa, with months from its name: the time axis in the files is not uniform."""
    when = months_of(re.search(r"monthly_(\d{4}_\d{2,4})_v", path.name)[1])
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        tmp.write_bytes(gzip.decompress(path.read_bytes()))
        with xr.open_dataset(tmp, decode_times=False) as d:
            x = d[KEEP].sortby("lat").sortby("lon").sel(lat=slice(-36, 38), lon=slice(-26, 58)).load()
    finally:
        tmp.unlink(missing_ok=True)
    if x.sizes["time"] != len(when) or not (np.array_equal(x.lat, LAT) and np.array_equal(x.lon, LON)):
        raise RuntimeError(f"GPCC: unexpected months or cells in {path.name}.")
    return x.assign_coords(time=when)


def check(g: xr.Dataset) -> dict:
    """What would show a broken file: gaps in time, impossible values, land that comes and goes."""
    t = pd.DatetimeIndex(g.time.values)
    if not t.equals(pd.date_range(f"{FIRST}-01-01", t[-1], freq="MS")):
        raise RuntimeError("GPCC: months are missing or double.")
    land = g.precip.notnull()
    if not bool((land == land.isel(time=0)).all()):
        raise RuntimeError("GPCC: the cells with data change from month to month.")
    low, high = float(g.precip.min()), float(g.precip.max())
    if low < 0 or high > 5000 or float(g.gauge.min()) < 0:
        raise RuntimeError(f"GPCC: impossible values ({low:g} to {high:g} mm a month).")
    return {"months": f"{t[0]:%Y-%m} to {t[-1]:%Y-%m}", "land_cells": int(land.isel(time=0).sum()), "highest_mm_in_a_month": round(high, 1)}


def download(progress=None) -> dict:
    import requests
    folder().mkdir(parents=True, exist_ok=True)
    with requests.Session() as s:
        s.headers["User-Agent"] = "python-requests"
        todo, new, sums = parts(_ask(s, "").decode("utf-8", "replace")), [], {}
        for i, p in enumerate(todo, 1):
            f = folder() / NAME.format(p)
            want = _ask(s, f"readme_md5_{p}_v2025_100.txt").decode().split()[0].lower()
            if not f.exists() or hashlib.md5(f.read_bytes()).hexdigest() != want:
                data = _ask(s, f.name)
                if hashlib.md5(data).hexdigest() != want:
                    raise RuntimeError(f"GPCC: {f.name} arrived damaged (its checksum differs). Start the download again.")
                tmp = f.with_suffix(f".{os.getpid()}.part")
                tmp.write_bytes(data)
                replace(tmp, f)
                new.append(p)
            sums[p] = want
            if progress:
                progress(i, len(todo) + 1)
    g = xr.concat([read(folder() / NAME.format(p)) for p in todo], "time").sortby("time")
    info = check(g)
    g.attrs = {"title": "GPCC Precipitation Analysis Monthly, Version 2025, 1 degree, cut to Africa", "institution": "Deutscher Wetterdienst", "source_url": URL, "md5_of_parts": str(sums)}
    tmp = file().with_suffix(f".{os.getpid()}.part")
    g.to_netcdf(tmp, encoding={k: {"zlib": True, "complevel": 4, "dtype": "float32"} for k in KEEP})
    replace(tmp, file())
    if progress:
        progress(len(todo) + 1, len(todo) + 1)
    return info | {"new_files": len(new), "files": len(todo), "file": str(file()), "size_mb": round(file().stat().st_size / 1e6, 1), "next": "compare_datasets now uses it; whole years only."}


if __name__ == "__main__":
    print(download(lambda n, m: print(f"{n} of {m}", flush=True)))
