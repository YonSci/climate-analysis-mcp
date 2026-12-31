"""Daily CMIP6 projections for Africa from NASA NEX-GDDP-CMIP6 v2.0 (0.25 degree, bias-adjusted), one model at a time.

    python -m climate.cmip6 MRI-ESM2-0

Rainfall, Tmax and Tmin of 1981-2010 (historical) and 2041-2070 (SSP5-8.5) are fetched in monthly pieces from the subset service of NASA,
because longer pieces break off and can not be resumed. Finished pieces and years are skipped, so the same command continues a stopped download.
The files have the grid and units of the other daily files. They are kept apart: a model is compared with its own past, never with observed years.
"""
from __future__ import annotations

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
    with xr.open_dataset(f, decode_times=xr.coders.CFDatetimeCoder(use_cftime=True)) as d:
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


def usable(model, scenario, name, year) -> bool:
    f = file(model, scenario, name, year)
    if not f.exists():
        return False
    try:
        with patient(xr.open_dataset, f) as d:
            return list(pd.DatetimeIndex(d.time.values).strftime("%Y-%m-%d")) == days(model, year)
    except Exception:
        log.warning("%s can not be read and will be made again", f.name)
        return False


def join(model, scenario, name, year, pieces: dict) -> dict:
    """One yearly file from its 24 pieces, in the units and on the grid of the observed files. Gives what was found in it."""
    lat, lon = grid()
    t = pd.DatetimeIndex(days(model, year))
    x = np.full((len(t), len(lat), len(lon)), np.nan, "float32")
    for (month, side), f in pieces.items():
        p = _read(f, model, name, year, month, side)
        i = int(np.argmin(np.abs(lon - SIDES[side][2])))
        x[np.flatnonzero(t.month == month)[0]:][:p.sizes["time"], :, i:i + p.sizes["lon"]] = p.values
    unit, least, most = VARIABLES[name]
    if name == "pr":                                # in place: a year of Africa needs 146 MB
        x *= 86400
    else:
        x -= 273.15
    seen = np.isfinite(x)
    if not (seen == seen[0]).all():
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
    da.to_netcdf(tmp, engine="netcdf4", encoding={name: {"zlib": True, "complevel": 4, "shuffle": True, "dtype": "float32", "_FillValue": np.float32(np.nan), "chunksizes": (min(92, len(t)), 74, 84)}})
    replace(tmp, f)
    for q in pieces.values():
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


def download(model: str, progress=None) -> dict:
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}. Use one of {', '.join(MODELS)}.")
    units = wanted(model)
    todo = [u for u in units if not usable(model, *u)]
    done, stop, failed, begun = len(units) - len(todo), threading.Event(), [], time.time()
    if progress:
        progress(done, len(units))
    _tidy(model)
    pieces = [(m, s) for m in range(1, 13) for s in SIDES]
    with ThreadPoolExecutor(AT_ONCE) as pool:
        sent = {}
        send = lambda u: sent.setdefault(u, {q: pool.submit(piece, model, *u, *q, stop) for q in pieces})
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
                            found = join(model, *u, {q: f.result() for q, f in sent.pop(u).items()})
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
    print(json.dumps(download(sys.argv[1], lambda a, b: log.info("%s of %s", a, b)), indent=1))
