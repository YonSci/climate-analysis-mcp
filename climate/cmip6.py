"""Daily CMIP6 projections for Africa from NASA NEX-GDDP-CMIP6 v2.0 (0.25 degree, bias-adjusted), one model at a time.

    python -m climate.cmip6 MRI-ESM2-0
    python -m climate.cmip6 MRI-ESM2-0 archive

Rainfall, Tmax and Tmin of 1981-2010 (historical) and 2041-2070 (SSP5-8.5) are fetched in monthly pieces from the subset service of NASA,
because longer pieces break off and can not be resumed. Finished pieces and years are skipped, so the same command continues a stopped download.
The second command takes the same version from the public archive of NASA at Amazon instead. It has whole years of the whole world only (about 230 MB each);
each file is checked against the published checksum, cut to Africa and deleted.
The files have the grid and units of the other daily files. They are kept apart: a model is compared with its own past, never with observed years.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import xarray as xr

from . import config
from .config import grid, patient, replace
from .download import check_disk

log = logging.getLogger("climate.cmip6")
SERVICE = "https://ds.nccs.nasa.gov/thredds/ncss/grid/AMES/NEX/GDDP-CMIP6"
ARCHIVE = "https://nex-gddp-cmip6.s3.us-west-2.amazonaws.com"
MODELS = {                                          # member, name of the grid in the file names, calendar
    "MRI-ESM2-0": ("r1i1p1f1", "gn", "standard"),
    "MPI-ESM1-2-HR": ("r1i1p1f1", "gn", "standard"),
    "CMCC-ESM2": ("r1i1p1f1", "gn", "noleap"),
    "INM-CM5-0": ("r1i1p1f1", "gr1", "noleap"),
}
PERIODS = {"historical": (1981, 2010), "ssp585": (2041, 2070)}
VARIABLES = {"pr": ("mm/day", 0, 2500), "tasmax": ("degC", -40, 65), "tasmin": ("degC", -50, 55)}       # unit and plausible range
SIDES = {"west": (334.13, 359.88, -25.875, 104), "east": (0.13, 57.88, 0.125, 232)}                     # the service cuts at the Greenwich meridian
AT_ONCE = 6
PAUSES = (10, 30, 60, 120, 300)                     # seconds; the last is repeated
ROOM_GB = 1.0                                       # free memory for one year of Africa; with less the download waits
NETCDF = threading.Lock()                           # the NetCDF library crashes when two threads use it at the same time
TRIES = 60                                          # about four and a half hours without any success for one piece


class Incomplete(RuntimeError):
    """The service sent something other than the piece that was asked for."""


def folder(model: str) -> Path:
    return config.DATA / "cmip6" / model


def file(model: str, scenario: str, name: str, year: int) -> Path:
    return folder(model) / scenario / name / f"{name}_{year}.nc"


def days(model: str, year: int, month: int | None = None) -> list[str]:
    """The days of the calendar of the model; two of the models have no 29 February."""
    d = pd.date_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y-%m-%d")
    return [x for x in d if (month is None or int(x[5:7]) == month) and not (MODELS[model][2] == "noleap" and x.endswith("02-29"))]


def address(model: str, scenario: str, name: str, year: int, month: int, side: str) -> str:
    member, mesh, _ = MODELS[model]
    w, e = SIDES[side][:2]
    d = days(model, year, month)
    return (f"{SERVICE}/{model}/{scenario}/{member}/{name}/{name}_day_{model}_{scenario}_{member}_{mesh}_{year}_v2.0.nc?var={name}&north=37.88&south=-35.87&west={w}&east={e}"
            f"&time_start={d[0]}T00:00:00Z&time_end={d[-1]}T23:59:59Z&accept=netcdf4")


def _drop(f: Path):
    """Deletes a file of no further use. One that a virus scanner holds for longer stays, and is written over or found again later."""
    try:
        patient(f.unlink, missing_ok=True)
    except PermissionError:
        log.info("%s is in use and was left", f.name)


def _room(stop: threading.Event):
    """Waits while other programs need the memory. Without this the whole download ends when the computer has none left."""
    import psutil
    told = False
    while psutil.virtual_memory().available / 1e9 < ROOM_GB and not stop.is_set():
        if not told:
            log.info("waiting for %.1f GB of free memory", ROOM_GB)
            told = True
        stop.wait(20)


def _short_of_memory(e: Exception) -> bool:
    return isinstance(e, MemoryError) or "HDF error" in str(e)          # the NetCDF library reports a lack of memory like this


def _tidy(model):
    """Deletes pieces of finished years, which another program held when they were no longer needed, and halves of broken downloads."""
    d = folder(model) / "pieces"
    ready = {}
    for f in d.glob("*") if d.exists() else ():
        name, scenario, year = f.name.split("_")[:3]
        key = (scenario, name, int(year))
        if key not in ready:
            ready[key] = usable(model, *key)
        if f.suffix == ".part" or ready[key]:
            _drop(f)


def _read(f: Path, model, name, year, month, side) -> xr.DataArray:
    """A piece, if it is exactly what was asked for."""
    with NETCDF, xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as d:
        x = d[name].load()
    if [t.strftime("%Y-%m-%d") for t in x.time.values] != days(model, year, month):
        raise Incomplete(f"{x.sizes['time']} days instead of {len(days(model, year, month))}")
    lat, (first, n) = grid()[0], SIDES[side][2:]
    lon = (x.lon.values + 180) % 360 - 180
    if x.shape[1:] != (len(lat), n) or not np.allclose(x.lat, lat, atol=1e-3) or not np.allclose(lon, first + .25 * np.arange(n), atol=1e-3):
        raise Incomplete("another grid")
    seen = np.isfinite(x.values)
    if not seen.any() or not (seen == seen[0]).all():
        raise Incomplete("cells without values on single days")
    return x


def piece(model, scenario, name, year, month, side, stop: threading.Event) -> Path:
    f = folder(model) / "pieces" / f"{name}_{scenario}_{year}_{month:02d}_{side}.nc"
    if f.exists():
        try:
            _read(f, model, name, year, month, side)
            return f
        except Exception:
            _drop(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp, odd = f.with_suffix(f".{os.getpid()}.part"), 0
    for n in range(TRIES):
        if stop.is_set():
            raise RuntimeError("stopped")
        try:
            with requests.get(address(model, scenario, name, year, month, side), headers={"User-Agent": "python-client"}, timeout=(30, 180)) as r:
                r.raise_for_status()
                tmp.write_bytes(r.content)
            _read(tmp, model, name, year, month, side)
            replace(tmp, f)
            return f
        except Exception as e:
            _drop(tmp)
            code = getattr(getattr(e, "response", None), "status_code", None)
            odd += isinstance(e, Incomplete)
            if code in (400, 401, 403, 404) or odd >= 5 or n == TRIES - 1:          # waiting does not help
                raise RuntimeError(f"{name} {year}-{month:02d} {side}: {type(e).__name__} {e}"[:300]) from e
            pause = PAUSES[min(n, len(PAUSES) - 1)]
            log.info("%s %s-%02d %s: %s, next try in %s s", name, year, month, side, type(e).__name__, pause)
            stop.wait(pause)


def archive_key(model, scenario, name, year) -> str:
    member, mesh, _ = MODELS[model]
    return f"NEX-GDDP-CMIP6/{model}/{scenario}/{member}/{name}/{name}_day_{model}_{scenario}_{member}_{mesh}_{year}_v2.0.nc"


def checksums(model) -> dict[str, str]:
    """The published MD5 sums of the archive for one model."""
    with requests.get(f"{ARCHIVE}/index_v2.0_md5.txt", headers={"User-Agent": "python-client"}, timeout=(30, 180)) as r:
        r.raise_for_status()
        return {k: md5 for md5, k in (q.split(None, 1) for q in r.text.splitlines() if f"/{model}/" in q)}


def world(model, scenario, name, year, md5: str, stop: threading.Event) -> Path:
    """One year of the whole world from the archive, complete by its checksum. A broken download goes on where it stopped."""
    f = folder(model) / "pieces" / f"{name}_{scenario}_{year}_world.nc"
    if f.exists():
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp, wrong = f.with_suffix(f".{os.getpid()}.part"), 0
    for n in range(TRIES):
        if stop.is_set():
            raise RuntimeError("stopped")
        try:
            have = tmp.stat().st_size if tmp.exists() else 0
            with requests.get(f"{ARCHIVE}/{archive_key(model, scenario, name, year)}", headers={"User-Agent": "python-client"} | ({"Range": f"bytes={have}-"} if have else {}), stream=True, timeout=(30, 120)) as r:
                if r.status_code != 416:                                # 416: everything is here already
                    r.raise_for_status()
                    with open(tmp, "ab" if r.status_code == 206 else "wb") as out:
                        for block in r.iter_content(1 << 20):
                            out.write(block)
                            if stop.is_set():
                                raise RuntimeError("stopped")
                    size = int(r.headers.get("Content-Length", 0)) + (have if r.status_code == 206 else 0)
                    if tmp.stat().st_size < size:                       # the library does not report a connection that ends early
                        raise requests.exceptions.ConnectionError("the connection ended early")
            with open(tmp, "rb") as q:
                right = hashlib.file_digest(q, "md5").hexdigest() == md5
            if not right:                                               # only now: Windows does not delete an open file
                _drop(tmp)
                raise Incomplete("the checksum differs from the published one")
            replace(tmp, f)
            return f
        except Exception as e:
            code = getattr(getattr(e, "response", None), "status_code", None)
            wrong += isinstance(e, Incomplete)
            if stop.is_set() or code in (400, 401, 403, 404) or wrong >= 3 or n == TRIES - 1:
                _drop(tmp)
                raise RuntimeError(f"{name} {year}: {type(e).__name__} {e}"[:300]) from e
            pause = PAUSES[min(n, len(PAUSES) - 1)]
            log.info("%s %s: %s, next try in %s s", name, year, type(e).__name__, pause)
            stop.wait(pause)


def _africa(f: Path, model, name, year):
    """Month by month, the two sides of Africa of a file of the whole world: first day, first column and values.
    Needs no lock: on this route the other threads only fetch and never open a NetCDF file."""
    lat, lon = grid()
    with xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as d:
        x = d[name]
        if x.dims != ("time", "lat", "lon") or [t.strftime("%Y-%m-%d") for t in x.time.values] != days(model, year):
            raise Incomplete("the days or dimensions are not those of the year")
        t = pd.DatetimeIndex(days(model, year))
        here = (x.lon.values + 180) % 360 - 180
        top = int(np.argmin(np.abs(x.lat.values - lat[0])))
        for first, n in (q[2:] for q in SIDES.values()):
            left = int(np.argmin(np.abs(here - first)))
            part = x.isel(lat=slice(top, top + len(lat)), lon=slice(left, left + n))
            if part.shape[1:] != (len(lat), n) or not np.allclose(part.lat, lat, atol=1e-3) or not np.allclose(here[left:left + n], first + .25 * np.arange(n), atol=1e-3):
                raise Incomplete("another grid")
            for month in range(1, 13):
                at = np.flatnonzero(t.month == month)
                yield int(at[0]), int(np.argmin(np.abs(lon - first))), part.isel(time=slice(at[0], at[-1] + 1)).values


def usable(model, scenario, name, year) -> bool:
    f = file(model, scenario, name, year)
    if not f.exists():
        return False
    try:
        with NETCDF, patient(xr.open_dataset, f) as d:
            return list(pd.DatetimeIndex(d.time.values).strftime("%Y-%m-%d")) == days(model, year)
    except Exception:
        log.warning("%s can not be read and will be made again", f.name)
        return False


def join(model, scenario, name, year, pieces: dict | Path) -> dict:
    """One yearly file from its 24 pieces or from a file of the whole world, in the units and on the grid of the observed files. Gives what was found in it."""
    lat, lon = grid()
    t = pd.DatetimeIndex(days(model, year))
    x = np.full((len(t), len(lat), len(lon)), np.nan, "float32")
    for i, j, p in _africa(pieces, model, name, year) if isinstance(pieces, Path) else ():
        x[i:i + len(p), :, j:j + p.shape[2]] = p
    for (month, side), f in pieces.items() if isinstance(pieces, dict) else ():
        p = _read(f, model, name, year, month, side)
        i = int(np.argmin(np.abs(lon - SIDES[side][2])))
        x[np.flatnonzero(t.month == month)[0]:][:p.sizes["time"], :, i:i + p.sizes["lon"]] = p.values
    unit, least, most = VARIABLES[name]
    if name == "pr":                                # in place: a year of Africa needs 146 MB
        x *= 86400
    else:
        x -= 273.15
    seen = np.isfinite(x)
    if not seen.any() or not (seen == seen[0]).all():
        raise Incomplete(f"{name} {year}: the months do not cover the same cells")
    found = {"cells": int(seen[0].sum()), "lowest": round(float(np.nanmin(x)), 3), "highest": round(float(np.nanmax(x)), 2), "mean": round(float(np.nanmean(x, dtype="float64")), 4)}
    if name == "pr":
        found["days_below_zero"] = int((x < 0).sum())
        x[x < 0] = 0
    if found["lowest"] < least - (1e-3 if name == "pr" else 0) or found["highest"] > most:
        found["outside_plausible_range"] = int(((x < least) | (x > most)).sum())
        log.warning("%s %s %s: values from %s to %s", name, scenario, year, found["lowest"], found["highest"])
    member, mesh, cal = MODELS[model]
    da = xr.DataArray(x, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": lat, "longitude": lon}, name=name,
                      attrs={"units": unit, "source": f"NASA NEX-GDDP-CMIP6 v2.0, {model} {member} {scenario}, daily, bias-adjusted, 0.25 degree", "doi": "10.7917/OFSG3345", "model_calendar": cal, "licence": "CC-BY 4.0"})
    f = file(model, scenario, name, year)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".{os.getpid()}.part")
    with NETCDF:
        da.to_netcdf(tmp, engine="netcdf4", encoding={name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan), "chunksizes": (min(92, len(t)), 74, 84)}})
    replace(tmp, f)
    for q in pieces.values() if isinstance(pieces, dict) else [pieces]:
        _drop(q)
    return found


def _note(model, key, found):
    f = folder(model) / "checks.json"
    known = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    known[key] = found
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(known, indent=1, sort_keys=True), encoding="utf-8")
    replace(tmp, f)


def wanted(model) -> list[tuple]:
    """The first future year comes first, so that it can be compared early with an independent copy."""
    a, b = PERIODS["ssp585"]
    return [(s, v, y) for s, y in [("ssp585", a), *[(s, y) for s, (p, q) in PERIODS.items() for y in range(p, q + 1) if (s, y) != ("ssp585", a)]] for v in VARIABLES]


def same(model, scenario, name, year, other: Path) -> dict:
    """Compares a finished year with the same year of a file of the whole world from the archive."""
    with patient(xr.open_dataarray, file(model, scenario, name, year)) as d:
        mine = d.values
    far, cells = 0.0, 0
    for i, j, p in _africa(other, model, name, year):
        p = np.maximum(p * 86400, 0) if name == "pr" else p - 273.15
        q = mine[i:i + len(p), :, j:j + p.shape[2]]
        if (np.isfinite(p) != np.isfinite(q)).any():
            return {"equal": False, "reason": "other cells have values"}
        far, cells = max(far, float(np.nanmax(np.abs(p - q)))), cells + int(np.isfinite(p).sum())
    return {"equal": far < 1e-3, "largest_difference": far, "values": cells}


def download(model: str, progress=None, route: str = "service") -> dict:
    if route not in ("service", "archive"):
        raise ValueError("route must be 'service' (monthly pieces of Africa) or 'archive' (whole world from Amazon).")
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(MODELS)}.")
    units = wanted(model)
    todo = [u for u in units if not usable(model, *u)]
    done, stop, failed, begun = len(units) - len(todo), threading.Event(), [], time.time()
    if progress:
        progress(done, len(units))
    _tidy(model)
    pieces = [(m, s) for m in range(1, 13) for s in SIDES]
    sums = checksums(model) if route == "archive" and todo else {}
    if lost := [u for u in todo if route == "archive" and archive_key(model, *u) not in sums]:
        raise RuntimeError(f"The archive has no checksum for {len(lost)} files, for example {archive_key(model, *lost[0])}.")
    with ThreadPoolExecutor(2 if route == "archive" else AT_ONCE) as pool:
        sent = {}

        def send(u):
            if u in sent:                                               # two threads must never write the same file
                return
            if route == "archive":
                sent[u] = {"world": pool.submit(world, model, *u, sums[archive_key(model, *u)], stop)}
            else:
                sent[u] = {q: pool.submit(piece, model, *u, *q, stop) for q in pieces}

        try:
            for i, u in enumerate(todo):
                check_disk()
                t = time.time()
                for q in todo[i:i + 2]:                                 # the next file starts while the last pieces of this one arrive
                    send(q)
                try:
                    for n in range(6):
                        try:
                            _room(stop)
                            parts = {q: f.result() for q, f in sent.pop(u).items()}
                            found = join(model, *u, parts.get("world", parts))
                            break
                        except Exception as e:
                            if n == 5 or not _short_of_memory(e):
                                raise
                            log.info("%s %s %s: %s, trying again", *u, type(e).__name__)
                            stop.wait(PAUSES[min(n, len(PAUSES) - 1)])
                            send(u)                                     # pieces on disk are checked and used again
                except Exception as e:                                  # one bad file must not end a night of downloading
                    log.warning("%s %s %s failed: %s", *u, e)
                    failed.append(f"{u[1]} {u[0]} {u[2]}: {e}"[:200])
                    if len(failed) >= 5:
                        raise RuntimeError("Five files failed: " + "; ".join(failed)) from e
                    continue
                _note(model, f"{u[1]}_{u[0]}_{u[2]}", found)
                done += 1
                log.info("%s %s %s saved: %.0f MB in %.0f s, %s", *u, file(model, *u).stat().st_size / 1e6, time.time() - t, found)
                if progress:
                    progress(done, len(units))
        except BaseException:
            stop.set()
            pool.shutdown(cancel_futures=True)
            raise
    if failed:
        raise RuntimeError(f"{len(failed)} files are missing, the others are saved. Start again to fetch them. " + "; ".join(failed))
    return {"model": model, "files": len(units), "size_mb": round(sum(file(model, *u).stat().st_size for u in units) / 1e6), "hours": round((time.time() - begun) / 3600, 1), "folder": str(folder(model)), "next": "Calculate the indices of both periods, then the daily files can be deleted."}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(json.dumps(download(sys.argv[1], lambda a, b: log.info("%s of %s", a, b), *sys.argv[2:3]), indent=1))
