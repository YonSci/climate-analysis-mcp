"""Checks of the yearly data files. Results are kept in data/africa/qc.json and reused while a file is unchanged."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
import xarray as xr

from . import regions
from .config import DATA, MONTHLY, RES, TMIN_ABOVE_PCT, UNITS, current_file, grid, times, year_file, replace

VERSION = {"pr": 1, "tasmax": 1, "tasmin": 2, "tas": 1, "tdew": 1, "swvl": 2, "vp": 1}     # raise a number when a check changes: files are then read again
# ERA5 files are packed, so completely dry soil can come out as -0.00001; it is read as zero
RANGES = {"pr": (0, 2000), "tasmax": (-25, 60), "tasmin": (-35, 50), "tas": (-20, 48), "tdew": (-45, 35), "swvl": (-0.001, 0.8), "vp": (0, 60)}


def stamp(path) -> list:
    s = path.stat()
    return [s.st_size, s.st_mtime_ns]


def file_sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checksums(names, years) -> dict[str, str]:
    """SHA-256 of the yearly input files. Kept in data/africa/checksums.json and calculated again only when size or time of a file changed."""
    from concurrent.futures import ThreadPoolExecutor
    store = DATA / "africa" / "checksums.json"

    def read():
        try:
            return json.loads(store.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    known, files = read(), {f"{n}_{y}": year_file(n, y) for n in names for y in years}
    todo = [k for k, f in files.items() if known.get(k, {}).get("file") != stamp(f)]
    if todo:
        with ThreadPoolExecutor(3) as ex:
            new = {k: {"file": s, "sha256": h} for k, s, h in ex.map(lambda k: (k, stamp(files[k]), file_sha256(files[k])), todo)}
        known = {**read(), **new}                   # another process may have added some
        tmp = store.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(known), encoding="utf-8")
        try:
            replace(tmp, store)
        except PermissionError:                     # in use by another process: they are calculated again next time
            tmp.unlink(missing_ok=True)
    return {k: known[k]["sha256"] for k in files}


def _sha(x: bytes) -> str:
    return hashlib.sha1(x).hexdigest()[:12]


def inspect(name: str, year: int, months: int = 12) -> dict:
    """The checks of one file; with fewer than 12 months, of the file with the finished months of that year."""
    where = year_file if months == 12 else current_file
    f = where(name, year)
    try:
        with xr.open_dataarray(f) as d:
            da = d.load()
    except Exception as e:
        return {"problems": [f"the file can not be read ({type(e).__name__}); delete it and download the year again"]}
    bad = []
    if da.name != name or da.dims != ("time", "latitude", "longitude"):
        return {"problems": [f"unexpected content: {da.name} {da.dims}"]}
    if not pd.DatetimeIndex(da.time.values).equals(times(name, year, months)):
        bad.append(f"{'months' if name in MONTHLY else 'days'} missing, repeated or out of order")
    if da.attrs.get("units") != UNITS[name]:
        bad.append(f"units are {da.attrs.get('units')!r}, expected {UNITS[name]!r}")
    for c, axis in zip((da.latitude.values, da.longitude.values), grid()):
        on = np.abs(c[:, None] - axis[None]).min(1) < 1e-4
        if not on.all() or (len(c) > 1 and not np.allclose(np.diff(c), RES, atol=1e-4)):
            bad.append(f"the cells are not on the {RES} degree project grid")
            break
    W = regions.region_weights(regions.countries().iso3, da).reshape(da.shape[1:]) > 0
    v = da.values[:, W]
    ok = np.isfinite(v)
    full = ok.all(0)
    part = int((ok.any(0) & ~full).sum())
    if part:
        bad.append(f"{part} land cells with gaps")
    if not full.any():
        bad.append("no land cell has complete data")
    lo, hi = (float(np.nanmin(v)), float(np.nanmax(v))) if ok.any() else (None, None)
    if ok.any() and (lo < RANGES[name][0] or hi > RANGES[name][1]):
        bad.append(f"values {lo:.1f} to {hi:.1f} are outside {RANGES[name]}")
    out = {"problems": bad, "min": lo, "max": hi, "land_cells": int(full.sum()), "missing_pct": round(100 * float((~ok).mean()), 3),
           "mask": _sha(np.packbits(full).tobytes()), "grid": _sha(np.round(np.r_[da.latitude.values, da.longitude.values], 4).tobytes()),
           "shape": f"{da.sizes['latitude']} x {da.sizes['longitude']}"}
    other = where("tasmax", year)
    if name == "tasmin" and other.exists():
        with xr.open_dataarray(other) as d:
            x = d.load()
        if x.shape != da.shape or not all(np.allclose(x[c], da[c], atol=1e-4) for c in ("latitude", "longitude")):
            bad.append("the cells are not the same as those of tasmax")
            out["pair"] = stamp(other)
        else:
            over = v - x.values[:, W]
            n = int((over > 0.01).sum())
            out |= {"pair": stamp(other), "above": n, "above_pct": 100 * n / over.size, "above_max": round(float(np.nanmax(over)), 2) if n else 0.0}
            if out["above_pct"] >= TMIN_ABOVE_PCT:            # AgERA5 itself has a few such days
                bad.append(f"Tmin is above Tmax in {n} land values ({out['above_pct']:.3f} %; the limit is {TMIN_ABOVE_PCT} %)")
    return out


def records(name: str, years, progress=None) -> dict[int, dict]:
    """Check result of every year; only new or changed files are read."""
    store = DATA / "africa" / "qc.json"
    try:
        known = json.loads(store.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        known = {}
    out, new = {}, {}
    for i, y in enumerate(years):
        f, key = year_file(name, y), f"{name}_{y}"
        r = known.get(key)
        pair = stamp(year_file("tasmax", y)) if name == "tasmin" and year_file("tasmax", y).exists() else None
        if not r or r["file"] != stamp(f) or r["version"] != VERSION[name] or r.get("pair") != pair:
            r = {**inspect(name, y), "file": stamp(f), "version": VERSION[name]}
            if not (name == "tasmin" and pair and r.get("pair") != pair and not r["problems"]):
                new[key] = r
        out[y] = r
        if progress:
            progress(i + 1, len(years))
    if new:
        try:
            known = json.loads(store.read_text(encoding="utf-8"))       # another process may have added results
        except (OSError, ValueError):
            pass
        tmp = store.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({**known, **new}), encoding="utf-8")
        replace(tmp, store)
    return out


def problems(name: str, recs: dict[int, dict]) -> list[str]:
    out = [f"{name} {y}: {p}" for y, r in recs.items() for p in r["problems"]]
    good = {y: r for y, r in recs.items() if "mask" in r}
    if good:
        first = min(good)
        for y, r in good.items():
            if r["grid"] != good[first]["grid"]:
                out.append(f"{name} {y}: grid differs from {first}")
            elif r["mask"] != good[first]["mask"]:
                out.append(f"{name} {y}: other land cells have data than in {first}")
    return out


def same_grid(recs: dict[str, dict[int, dict]]) -> list[str]:
    """Variables that are calculated together must have the same cells: two shifted grids can have the same number of rows and columns."""
    first = {n: next((x["grid"] for x in r.values() if "grid" in x), None) for n, r in recs.items()}
    have = [n for n in first if first[n]]
    return [f"{n}: the cells are not the same as those of {have[0]}" for n in have[1:] if first[n] != first[have[0]]]


def require(names, start: int, end: int):
    """Calculations refuse data that did not pass."""
    recs = {n: records(n, range(start, end + 1)) for n in names}
    bad = [p for n in names for p in problems(n, recs[n])] + same_grid(recs)
    if bad:
        raise ValueError(f"The data did not pass the checks: {'; '.join(bad[:5])}" + (f" and {len(bad) - 5} more" if len(bad) > 5 else "")
                         + ". Run check_data for the full list.")
