"""Work on the downloaded Africa files: checks, indices, variability. Writes files, returns small summaries."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import xarray as xr

from . import __version__, download, drought, evaporation, indices, methods, onset, returns, quality, rainy_season, regions, registry, variability
from .config import ARID_MM, BASE, BASE_TAG, BASELINE, BOUNDARIES, DATA, MONTHLY, NOT_MAPPED, OUTPUTS, SEASON_MM, SEASONS, SOIL_MM, TMIN_ABOVE_PCT, UNITS, previous_year_months, season_months, year_dir, year_file, replace, open_data

DATASETS = {"chirps": ("pr",), "agera5": ("tasmax", "tasmin"), "era5_monthly": ("tas",), "era5_moisture": ("tdew", "swvl"), "agera5_humidity": ("vp",)}
SOURCES = {"pr": "CHIRPS v3.0 final, daily RNL, 0.25 degree", "tasmax": "AgERA5 v2.0", "tasmin": "AgERA5 v2.0", "tas": "ERA5 monthly means, 0.25 degree", "tdew": "ERA5 monthly means, 0.25 degree", "swvl": "ERA5 monthly means, 0.25 degree", "vp": "AgERA5 v2.0"}
VARIABLES = {"rainfall": "pr", "tmax": "tasmax", "tmin": "tasmin", "tmean": "tas", "humidity": "rh", "vpd": "vpd", "soil_moisture": "swvl"}
DERIVED = {"pet": ("tasmax", "tasmin"), "pet_pm": ("tasmax", "tasmin", "vp"), "rh": ("tas", "tdew"), "vpd": ("tas", "tdew")}          # monthly values calculated from other variables
YEARLY_UNITS = {"pr": "mm", "rh": "%", "vpd": "hPa", "swvl": "%"}                             # the others are in degC


def inputs(name: str) -> list[str]:
    """The variables on disk behind a monthly variable."""
    return list(DERIVED.get(name, (name,)))


# Why a cell has no value. Stored in every result file as the coordinate `exclusion`.
ANALYSED, NO_DATA, ARID, DRY_SEASON, FEW_WET_DAYS, NO_RAINS, OTHER, SOIL_BREAKS, BARE_LAND = range(9)
REASONS = ("analysed", "no complete input data or outside the region", f"mean annual rainfall below {ARID_MM:.0f} mm", f"mean rainfall of the season below {SEASON_MM:.0f} mm",
           "too few wet days in the baseline", "the fixed months are not a rainy season", "the definition gives no value here", f"ERA5 soil moisture has breaks where the annual rainfall is below {SOIL_MM:.0f} mm", "bare or nearly bare land (mean NDVI below 0.1)")


def with_reasons(ds, covered, **why):
    """Adds the reason codes. covered: cells of the region with complete input data; why: masks by name of the code, the first that applies counts."""
    code = np.where(covered, ANALYSED, NO_DATA).astype("int8")
    for k, q in why.items():
        code[(code == ANALYSED) & np.asarray(q)] = globals()[k]
    return ds.assign_coords(exclusion=(("latitude", "longitude"), code, {"long_name": "Why a cell has no value in some or all variables", "flag_values": ", ".join(map(str, range(len(REASONS)))), "flag_meanings": "; ".join(REASONS)}))
# Raise a number when a calculation changes, so that results made before are calculated again. Indices have their own numbers in indices.VERSION.
METHODS = {"variability": 1, "drought": 2, "dry spells in the rainy season": 1}
# The same for the stored monthly values of the yearly files (data/africa/monthly_sum); those not named have 1.
MONTHLY_METHODS = {"pet_pm": evaporation.METHOD}
CALIBRATED = indices.CALIBRATED


DAILY_LIMITED = {k for k, i in registry.annual().items() if "pr" in i.required_variables and i.category in ("rainfall_extremes", "persistence")}


def span(years) -> str:
    return f"{int(years[0])}-{int(years[-1])} ({len(years)} years)" if len(years) else "none"


def years_on_disk(name: str) -> list[int]:
    return sorted(int(f.stem.split("_")[1]) for f in year_dir(name).glob(f"{name}_????.nc"))


def part_years(name: str) -> dict[int, str]:
    """Years that are not complete yet, with the months on disk. They can be checked, but the analyses need complete years."""
    out = {}
    for f in sorted((DATA / "africa" / "current").glob(f"{name}_????.nc")):
        y = int(f.stem.split("_")[1])
        if (m := download.months_on_disk(name, y)) and y not in years_on_disk(name):
            out[y] = "January" if m == 1 else f"January-{date(2000, m, 1):%B}"
    return out


def latest_year() -> int | None:
    """Last complete year of any variable on disk."""
    return max((max(y) for names in DATASETS.values() for n in names if (y := years_on_disk(n))), default=None)


def last_year(names) -> int:
    """Last year on disk for all these variables: the end year when none is given."""
    have = {n: years_on_disk(n) for n in names}
    none = [n for n, y in have.items() if not y]
    if none:
        raise ValueError(f"No data on disk for {', '.join(none)}. Call download_data first.")
    return min(y[-1] for y in have.values())


def _spans(years):
    out = []
    for y in years:
        if out and y == out[-1][1] + 1:
            out[-1][1] = y
        else:
            out.append([y, y])
    return [f"{a}-{b}" if a != b else str(a) for a, b in out]


def need(names, start: int, end: int):
    if start > end:
        raise ValueError("start_year must not be after end_year.")
    for n in names:
        gone = sorted(set(range(start, end + 1)) - set(years_on_disk(n)))
        if gone:
            ds = next(k for k, v in DATASETS.items() if n in v)
            raise ValueError(f"{n} is missing for {', '.join(_spans(gone))}. Call download_data with dataset='{ds}' for these years first."
                             + (f" {max(p)} is not complete yet (on disk: {p[max(p)]}), and analyses need complete years." if (p := part_years(n)) and max(p) in gone else ""))


def save(ds: xr.Dataset, path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.part")
    ds.to_netcdf(tmp, encoding={v: {"zlib": True, "complevel": 4} for v in ds.data_vars})
    replace(tmp, path)
    return str(path)


def r(x, n=2):
    x = float(x)
    return round(x, n) if np.isfinite(x) else None


def _p(x):
    """A p-value with two significant digits: a very small one must not look like zero."""
    x = float(x)
    return float(f"{x:.2g}") if np.isfinite(x) else None


def available() -> dict:
    return {
        "datasets": {d: {n: _spans(years_on_disk(n)) or "nothing downloaded" for n in v} for d, v in DATASETS.items()},
        "part_years": {n: p for v in DATASETS.values() for n in v if (p := part_years(n))},
        "indices": {k: f"{v[1]} [{v[2]}]" for k, v in indices.INDICES.items()},
        "spi_months": list(drought.SCALES), "seasons": ["annual", *SEASONS],
        "baseline": f"{BASELINE[0][:4]}-{BASELINE[1][:4]}",
        "default_end_year": {d: last_year(v) if all(years_on_disk(n) for n in v) else None for d, v in DATASETS.items()},
        "regions": "Africa, any country name or ISO3 code, a group id, a box (bbox:south,west,north,east), a river basin or province (basin:NAME, province:COUNTRY/NAME, see list_areas), an own area (area:NAME, made with add_area) or a place (point:latitude,longitude)", "own_areas": regions._area_names(),
        "groups": {g["id"]: f"{g['name']} ({g['countries']})" for g in regions.group_list()},
        "results": sorted(str(f.relative_to(OUTPUTS)) for f in OUTPUTS.rglob("*.nc"))[-40:],
        "output_folder": str(OUTPUTS),
    }


def check(dataset: str, start: int, end: int) -> dict:
    """Every year: readable, complete, on the project grid, right units and range, gaps over land, Tmin below Tmax;
    and the same cells with data in all years."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}. Use one of {list(DATASETS)}.")
    if start > end:
        raise ValueError("start_year must not be after end_year.")
    problems, out, every = [], {}, {}
    for n in DATASETS[dataset]:
        have = [y for y in years_on_disk(n) if start <= y <= end]
        part = {y: m for y, m in part_years(n).items() if start <= y <= end}
        gone = sorted(set(range(start, end + 1)) - set(have) - set(part))
        if gone:
            problems.append(f"{n}: missing years {', '.join(_spans(gone))}")
        recs = quality.records(n, have) | {y: quality.inspect(n, y, download.months_on_disk(n, y)) for y in part}
        problems += quality.problems(n, recs)
        every[n] = recs
        good = [x for x in recs.values() if "mask" in x]
        if good:
            seen = [x for x in good if x["min"] is not None]
            out[n] = {"years": _spans(have), "min": r(min(x["min"] for x in seen)) if seen else None, "max": r(max(x["max"] for x in seen)) if seen else None,
                      "units": UNITS[n], "land_cells": min(x["land_cells"] for x in good), "missing_pct_of_land_values": max(x["missing_pct"] for x in good),
                      "grid": good[0]["shape"], "source": SOURCES[n]}
            if part:
                out[n]["part_years"] = part
            if above := [x for x in good if "above" in x]:
                out[n]["tmin_above_tmax"] = {"land_values": sum(x["above"] for x in above), "highest_yearly_pct": r(max(x["above_pct"] for x in above), 4),
                                             "largest_degC": max(x["above_max"] for x in above), "accepted_below_pct": TMIN_ABOVE_PCT}
    problems += quality.same_grid(every)
    return {"dataset": dataset, "passed": not problems, "problems": problems[:30], "problem_count": len(problems), "variables": out}


def _load(names, start, end, sy, sx) -> xr.Dataset:
    """Daily values of one block. Files are opened one at a time: 45 open files keep gigabytes of cached data in memory."""
    time = pd.date_range(f"{start}-01-01", f"{end}-12-31")
    out, coords = {}, {}
    for n in names:
        v, k = None, 0
        for y in range(start, end + 1):
            with open_data(year_file(n, y), True) as f:
                x = f.isel(latitude=sy, longitude=sx).load()
            if v is None:
                v = np.empty((len(time), *x.shape[1:]), "float32")
            coords = coords or {"latitude": x.latitude, "longitude": x.longitude}
            if x.shape[1:] != v.shape[1:] or not all(np.allclose(x[c], coords[c], atol=1e-4) for c in coords):       # the arrays are joined by position
                raise ValueError(f"{n} {y} does not have the same cells as the other input files. Run check_data.")
            v[k:k + len(x)] = x.values
            k += len(x)
        out[n] = (("time", "latitude", "longitude"), v, {"units": UNITS[n]})
    return xr.Dataset(out, coords={"time": time, **coords})


def _affordable_workers() -> int:
    """Worker processes that fit in the free memory (about 0.4 GB each, 1 GB kept for the main process)."""
    import psutil
    return max(1, int((psutil.virtual_memory().available / 1e9 - 1.0) / 0.4))


def _box(W, da):
    """Slices of the bounding box of the region on the grid."""
    m = W.reshape(da.sizes["latitude"], da.sizes["longitude"]) > 0
    a, b = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    if not len(a):
        raise ValueError("The region has no cells on the data grid.")
    return m, slice(int(a[0]), int(a[-1]) + 1), slice(int(b[0]), int(b[-1]) + 1)


def coverage(w, ok, iso) -> float:
    """Share of the land area of the region with a value, in %. The land area comes from the borders, so places without data count."""
    return r(min(100 * float(np.ravel(w)[np.ravel(ok)].sum()) / regions.area(iso), 100), 1)


def clean_months(wet_months):
    """Sorted month list without repeats; None means the whole year."""
    if wet_months is None:
        return None
    months = sorted({int(m) for m in wet_months})
    if not months or months[0] < 1 or months[-1] > 12:
        raise ValueError("wet_months must list at least one month between 1 and 12, or be left out.")
    return months


LIBRARIES = ("xclim", "numpy", "scipy", "pymannkendall")              # a new minor version of them can change a number, so results are then calculated again


@lru_cache(1)
def _libraries() -> dict:
    from importlib.metadata import version
    return {p: ".".join(version(p).split(".")[:2]) for p in LIBRARIES}


def fingerprint(files: dict, **settings) -> str:
    """The one identity of a calculation: checksums of its input and ancillary files, borders, baseline, libraries, method versions and settings.
    A stored result is used again only if its fingerprint is the same."""
    x = dict(files=files, baseline=BASELINE, arid=ARID_MM, boundaries=boundaries_sha256(), libraries=_libraries(), **settings)
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16]


class Signature(str):
    """A fingerprint that also knows what the same request was called until version 1.16."""
    before = None


def _input_sha256(sums: dict) -> str:
    return hashlib.sha256("\n".join(f"{k} {v}" for k, v in sorted(sums.items())).encode()).hexdigest()


def signature(names, start, end, **settings) -> Signature:
    """Identifies the content of the input files, method and settings, so that outdated result files are never reused."""
    from importlib.metadata import version
    if (m := METHODS.get(settings.get("analysis"), 1)) > 1:
        settings = {**settings, "method": m}
    sums = quality.checksums(names, range(start, end + 1))
    out = Signature(fingerprint(sums, **settings))
    if "elevation" not in settings:                 # until 1.16: size and time of the files instead of their content
        old = {k: v.before[0] if isinstance(v, Signature) and v.before else v for k, v in settings.items()}
        files = {f"{n}_{y}": quality.stamp(year_file(n, y)) for n in names for y in range(start, end + 1)}
        x = dict(files=files, baseline=BASELINE, arid=ARID_MM, xclim=version("xclim"), **old)
        out.before = hashlib.sha1(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()[:16], _input_sha256(sums)
    return out


@lru_cache(1)
def code_version() -> dict:
    """Checksum of the program files and, in a git copy, the commit."""
    import subprocess
    from pathlib import Path
    here, h = Path(__file__).parent, hashlib.sha256()
    for f in sorted(here.rglob("*.py")):
        h.update(f.relative_to(here).as_posix().encode() + f.read_bytes().replace(b"\r\n", b"\n"))
    git = lambda *a: subprocess.run(["git", "-C", str(here), *a], capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
    try:
        q = git("rev-parse", "HEAD")
        commit = q.stdout.strip() + (" with local changes" if git("status", "--porcelain", "--", str(here)).stdout.strip() else "") if q.returncode == 0 else "not a git copy"
    except (OSError, subprocess.SubprocessError):
        commit = "unknown"
    return {"code_sha256": h.hexdigest(), "code_commit": commit}


@lru_cache(4)
def _boundaries_sha(stamp) -> str:
    return quality.file_sha256(BOUNDARIES / "countries.geojson")


def boundaries_sha256() -> str:
    return _boundaries_sha(tuple(quality.stamp(BOUNDARIES / "countries.geojson")))


def provenance(names, start, end, sig=None, also=(), **settings) -> dict:
    """Where a result came from, written into every result file. also: further input files, such as the finished months of the present year."""
    from importlib.metadata import version
    day = lambda s: datetime.fromtimestamp(s, timezone.utc).strftime("%Y-%m-%d")
    names = sorted(names)
    made = [f.stat().st_mtime for f in (*(year_file(n, y) for n in names for y in range(start, end + 1)), *also)]
    if also:
        settings["further_files"] = {f.name: quality.file_sha256(f) for f in also}
    return {"source": "; ".join(dict.fromkeys(SOURCES[n] for n in names)), "input_variables": ", ".join(names), "input_years": f"{start}-{end}",
            "input_files_written": f"{day(min(made))} to {day(max(made))}", "settings": json.dumps({"baseline": "-".join(b[:4] for b in BASELINE), **settings}),
            "signature": str(sig or signature(names, start, end, **settings)), "tool": f"Africa climate tools {__version__}",
            "libraries": ", ".join(f"{p} {version(p)}" for p in ("xclim", "xarray", "numpy", "scipy", "pymannkendall", "pandas", "netCDF4", "geopandas", "shapely")),
            "input_sha256": _input_sha256(quality.checksums(names, range(start, end + 1)) | settings.get("further_files", {})),
            "boundaries_sha256": boundaries_sha256(), "quality_checks": json.dumps({n: quality.VERSION[n] for n in names}), **code_version(),
            "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}


def _origin(path) -> dict:
    """The short form of the provenance for a tool answer."""
    with open_data(path) as f:
        out = {k: f.attrs[k] for k in ("source", "input_years", "input_files_written", "tool", "created", "code_commit") if k in f.attrs}
    return out | {"file_sha256": quality.file_sha256(path)}


REQUIRED = ("code_sha256", "input_sha256", "quality_checks")          # a result without these comes from version 1.10 or older, whose trend test was corrected later


def _made_before(a: dict, sig) -> bool:
    """A result of version 1.11 to 1.16 stays in use if its record proves the same: the same request, the same content of the input, the same libraries."""
    if not getattr(sig, "before", None):
        return False
    had = dict(x.rsplit(" ", 1) for x in a.get("libraries", "").split(", ") if " " in x)
    return (a.get("signature"), a.get("input_sha256")) == sig.before and all(".".join(had.get(p, "").split(".")[:2]) == v for p, v in _libraries().items())


def _is_current(path, sig) -> bool:
    try:
        with open_data(path) as f:
            return (f.attrs.get("signature") == sig or _made_before(f.attrs, sig)) and f.attrs.get("boundaries_sha256") == boundaries_sha256() and all(k in f.attrs for k in REQUIRED)
    except Exception:
        return False


def index_file(k, region_id, start, end, season_start, wet_months):
    tag = ""
    if k in indices.RAIN_KEYS and season_start != 1:
        tag += f"_from{season_start:02d}"
    if k in ("CDD", "CDDcal") and wet_months:
        tag += "_wet" + "-".join(str(m) for m in wet_months)
    return OUTPUTS / "indices" / region_id / f"{k}_{start}_{end}{tag}{BASE_TAG}.nc"


def index_signature(k, iso, start, end, rainfall_year_start=1, wet_months=None) -> str:
    height = {"elevation": evaporation.elevation_sha256(), "formula": evaporation.METHOD} if registry.get(k).parameters.get("formula") == "penman_monteith" else {}
    return signature(sorted(indices.required_variables([k])), start, end, **height, index=k, method=indices.VERSION.get(k, 1), region=iso,
                     season_start=rainfall_year_start if k in indices.RAIN_KEYS else 1, wet_months=wet_months if k in ("CDD", "CDDcal") else None)


def compute_index(which, region="Africa", start_year=1981, end_year=None, rainfall_year_start=1, wet_months=None,
                  workers=6, progress=None) -> dict:
    which = list(dict.fromkeys(which))
    bad = [k for k in which if k not in indices.INDICES]
    if bad or not which:
        raise ValueError(f"Unknown index {bad}. Use one of {list(indices.INDICES)}.")
    end_year = end_year or last_year(indices.required_variables(which))
    wet_months = clean_months(wet_months)
    if not 1 <= rainfall_year_start <= 12:
        raise ValueError("Months must be between 1 and 12.")
    base = BASE
    if CALIBRATED & set(which) and (start_year > base[0] or end_year < base[1]):
        raise ValueError(f"{sorted(CALIBRATED & set(which))} are calibrated on {base[0]}-{base[1]}; the years must include that period.")
    rid, label, iso = regions.resolve(region)
    files = {k: index_file(k, rid, start_year, end_year, rainfall_year_start, wet_months) for k in which}
    need(sorted(indices.required_variables(which)), start_year, end_year)
    sigs = {k: index_signature(k, iso, start_year, end_year, rainfall_year_start, wet_months) for k in which}
    todo = [k for k in which if not _is_current(files[k], sigs[k])]
    if todo:
        names = sorted(indices.required_variables(todo))
        quality.require(names, start_year, end_year)
        with open_data(year_file(names[0], start_year)) as f:
            full = f[["latitude", "longitude"]].load()
        m, sy, sx = _box(regions.region_weights(iso, full), full)
        d, m = full.isel(latitude=sy, longitude=sx), m[sy, sx]
        ny, nx = m.shape
        workers = min(workers, _affordable_workers())
        # blocks small enough to hold the full daily record in memory (about 1.2 GB for three variables)
        cuts = lambda s, step: [slice(max(k, s.start) - s.start, min(k + step, s.stop) - s.start) for k in range(s.start // step * step, s.stop, step)]
        import psutil
        wide = 84 if psutil.virtual_memory().available > 1.0e9 + 0.65e9 * len(names) else 42       # half blocks when memory is short
        blocks = [(a, b) for a in cuts(sy, 74) for b in cuts(sx, wide)]        # the chunks of the files, or halves of them
        blocks = [b for b in blocks if m[b].any()]
        total, done, out, covered = int(m.sum()), 0, {}, {}
        for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(v, "1")
        ex = ProcessPoolExecutor(workers, mp_context=indices.SPAWN) if workers > 1 and total > 400 else None
        try:
            for a, b in blocks:
                part = _load(names, start_year, end_year, slice(sy.start + a.start, sy.start + a.stop),
                             slice(sx.start + b.start, sx.start + b.stop))
                # Each index needs only its own variables: a gap in temperature must not remove a rainfall result.
                for need_vars in sorted({tuple(sorted(indices.required_variables([k]))) for k in todo}):
                    keys = [k for k in todo if tuple(sorted(indices.required_variables([k]))) == need_vars]
                    ok = xr.DataArray(m[a, b], dims=("latitude", "longitude"))
                    for v in need_vars:
                        ok = ok & part[v].notnull().all("time")
                    if not bool(ok.any()):
                        continue
                    res = indices.compute_grid(part, valid=ok, executor=ex, workers=workers, which=keys,
                                               season_start=rainfall_year_start, wet_months=wet_months)
                    for k, x in res.items():
                        covered.setdefault(k, np.zeros((ny, nx), bool))[a, b] = ok.values
                        if k not in out:
                            out[k] = xr.DataArray(np.full((x.sizes["time"], ny, nx), np.nan, "float32"), name=k, attrs=x.attrs,
                                                  dims=x.dims, coords={"time": x.time.values, "latitude": d.latitude.values,
                                                                       "longitude": d.longitude.values})
                        out[k].values[:, a, b] = x.values
                done += int(m[a, b].sum())
                if progress:
                    progress(done, total)
        finally:
            if ex:
                ex.shutdown(cancel_futures=True)
        if not out:
            raise ValueError(f"{label} has no land cells with complete data.")
        dry = None
        if {"SPI12", "SPEI12"} & set(todo):
            dry = yearly("pr", "annual", start_year, end_year, 1).sel(year=slice(*base)).mean("year") < ARID_MM
            dry = dry.isel(latitude=sy, longitude=sx).values
        for k, x in out.items():
            if k in ("SPI12", "SPEI12"):
                x = x.where(~xr.DataArray(dry, dims=("latitude", "longitude")))
                x.attrs = {**out[k].attrs, "mask": f"cells below {ARID_MM:.0f} mm/yr in the baseline are not shown"}
            x.attrs["region"] = label
            lost = ~np.isfinite(x.values).any(0)
            why = {"ARID": lost & dry} if k in ("SPI12", "SPEI12") else {"FEW_WET_DAYS": lost} if k.startswith(("R95", "R99")) else {}
            save(with_reasons(x.to_dataset(name=k), covered[k], **why, OTHER=lost).assign_attrs(provenance(
                indices.required_variables([k]), start_year, end_year, sigs[k], index=k, method=indices.VERSION.get(k, 1),
                rainfall_year_start=rainfall_year_start if k in indices.RAIN_KEYS else 1,
                wet_months=wet_months if k in ("CDD", "CDDcal") else None)), files[k])
    summary = {}
    for k, f in files.items():
        with open_data(f, True) as fx:
            x = fx.load()
        s = regions.zonal_mean(regions.region_weights(iso, x), x, [rid]).isel(region=0)
        s = s.assign_coords(time=s.time.dt.year).rename(time="year")
        b, n = s.sel(year=slice(*base)), s.sel(year=slice(base[1] + 1, None))
        summary[k] = {"file": str(f), "units": x.attrs.get("units"), "baseline_mean": r(b.mean()) if b.size else None,
                      "mean_after_baseline": r(n.mean()) if n.size else None, "years": f"{int(s.year[0])}-{int(s.year[-1])}", "baseline_years_used": span(b.year.values)}
        w = regions.region_weights(iso, x)[0]
        summary[k]["area_with_values_pct_of_region"] = coverage(w, np.isfinite(x.values).any(0), iso)
        if k in ("SPI12", "SPEI12"):
            q = x.values[np.isfinite(x.values)]
            summary[k]["values_at_or_beyond_3_pct"] = r(100 * (np.abs(q) >= 3).mean()) if q.size else None
            summary[k]["limit_note"] = f"{base[1] - base[0] + 1} baseline years can not grade values beyond 3" + ("; SPEI is cut there." if k == "SPEI12" else ".")
        if k in DAILY_LIMITED:
            summary[k]["caution"] = "Daily CHIRPS amounts are 5-day totals split with ERA5 timing."
        if s.sizes["year"] >= 10 and np.isfinite(s).all():
            t = variability.trend(s)
            summary[k] |= {"trend_per_decade": r(t.slope_per_decade, 3), "trend_p_value": _p(t.p_value)}
    return {"region": label, "indices": summary, "provenance": _origin(files[which[0]]), "note": "Area-weighted regional means of annual values."}


# ------------------------------------------------------------------ variability

def checked(names, start: int, end: int):
    """The one gate to the data: the years are on disk and passed the checks of quality.py. Results of the checks are stored, so a file is read once until it changes."""
    need(names, start, end)
    quality.require(names, start, end)


@lru_cache(4096)
def _passed(names, year, stamps) -> bool:
    quality.require(names, year, year)
    return True


def _monthly(name: str, year: int) -> xr.DataArray:
    """Monthly rainfall and evapotranspiration totals, or monthly means x days, for one year (cached; small). Refuses a year that did not pass the checks."""
    used = tuple(inputs(name))
    _passed(used, year, (str(DATA), *(tuple(quality.stamp(year_file(n, year))) for n in used)))
    return _monthly_file(name, year, DATA / "africa" / "monthly_sum" / f"{name}_{year}.nc", monthly_fingerprint(name, year)).copy()


@lru_cache(4096)
def _year_sums(names, year, stamps) -> dict:
    return quality.checksums(names, [year])


def monthly_fingerprint(name: str, year: int) -> str:
    """Identity of the stored monthly values of one year: content of its input, height of the land where the formula uses it, method version and libraries."""
    used = tuple(inputs(name))
    more = {"elevation": evaporation.elevation_sha256()} if name == "pet_pm" else {}
    return hashlib.sha256(json.dumps(dict(variable=name, files=_year_sums(used, year, (str(DATA), *(tuple(quality.stamp(year_file(n, year))) for n in used))), method=MONTHLY_METHODS.get(name, 1),
                                          **({"xclim": _libraries()["xclim"]} if name == "pet" else {}), **more), sort_keys=True).encode()).hexdigest()[:16]


def _monthly_sums(name, year) -> xr.DataArray:
    d = {}
    for n in inputs(name):
        with open_data(year_file(n, year), True) as f:
            d[n] = f.load()
    if name == "pet":
        from xclim.indices import potential_evapotranspiration
        high, low = d["tasmax"].assign_attrs(units="degC"), np.minimum(d["tasmin"], d["tasmax"]).assign_attrs(units="degC")
        high["latitude"].attrs = low["latitude"].attrs = {"units": "degrees_north", "standard_name": "latitude"}
        x = potential_evapotranspiration(tasmin=low, tasmax=high, method="HG85").transpose("time", "latitude", "longitude")
        return (x * 86400).groupby("time.month").sum("time", skipna=False).astype("float32").drop_attrs()
    if name == "pet_pm":
        lat, lon = np.meshgrid(d["tasmax"].latitude, d["tasmax"].longitude, indexing="ij")
        height, month, out = evaporation.elevation(lat, lon), d["tasmax"].time.dt.month.values, []
        for k in (np.flatnonzero(month == q) for q in range(1, 13)):                    # month by month, to keep the memory small
            x = [d[n].transpose("time", "latitude", "longitude").values[k] for n in ("tasmax", "tasmin", "vp")]
            out.append(evaporation.penman_monteith(*x, d["tasmax"].time.dt.dayofyear.values[k][:, None, None], lat[None], height[None]).sum(0))
        return xr.DataArray(np.array(out, "float32"), dims=("month", "latitude", "longitude"), coords={"month": range(1, 13), "latitude": d["tasmax"].latitude.values, "longitude": d["tasmax"].longitude.values})
    if name in ("rh", "vpd"):                       # from monthly means: a little lower than the mean of hourly deficits
        full, part = methods.saturation(d["tas"]), methods.saturation(np.minimum(d["tdew"], d["tas"]))
        x = 100 * part / full if name == "rh" else full - part
    elif name == "swvl":
        x = 100 * d[name].clip(0)
    else:
        x = d[name]
    if set(inputs(name)) <= set(MONTHLY):           # monthly means x days, so seasons are weighted by the length of the months
        return (x * x.time.dt.days_in_month).assign_coords(time=x.time.dt.month).rename(time="month")
    return x.groupby("time.month").sum("time", skipna=False)


@lru_cache(50)                              # one variable, about 5 MB a year for all of Africa; a changed input file is read again
def _monthly_file(name, year, f, mark) -> xr.DataArray:
    def old():
        if not f.exists():
            return True
        with open_data(f) as d:
            return d.attrs.get("fingerprint") != mark
    if old():
        x = _monthly_sums(name, year).to_dataset(name=name).assign_attrs(fingerprint=mark)
        if old():                               # another job may have made it in the meantime
            save(x, f)
    with open_data(f, True) as d:
        return d.load()


def yearly(name, season, start, end, season_start=1, cut=lambda x: x) -> xr.DataArray:
    """Same definitions as variability.period_values, from cached monthly sums of the yearly files. cut: takes the needed part of the grid."""
    checked(inputs(name), start, end)
    x = xr.concat([cut(_monthly(name, y)).assign_coords(year=y) for y in range(start, end + 1)], "year")
    if season == "annual":
        months = [(season_start + i - 1) % 12 + 1 for i in range(12)]
        prev = [m for m in months if season_start > 1 and m >= season_start]
    else:
        months = list(season_months(season))
        prev = previous_year_months(season)
    years = range(start + (1 if prev else 0), end + 1)
    if not len(years):
        raise ValueError("The years do not cover one complete season.")
    out = []
    for y in years:
        parts = [(y - 1 if m in prev else y, m) for m in months]
        days = sum(pd.Period(f"{a}-{m:02d}").days_in_month for a, m in parts)
        s = sum(x.sel(year=a, month=m, drop=True) for a, m in parts)
        s = (s / days * 365.25 if season == "annual" else s) if name == "pr" else s / days
        out.append(s.assign_coords(year=y))
    return xr.concat(out, "year")


def add_significance(ds, name, start, end):
    """1 = significant after the false discovery rate correction, 0 = not significant, -1 = not tested (too dry or no trend value)."""
    p = ds.p_value.values
    tested = np.isfinite(p)
    if name == "pr":
        base = yearly("pr", "annual", start, end).sel(year=slice(*BASE)).mean("year")
        tested &= (base.sel(latitude=ds.latitude, longitude=ds.longitude).values >= ARID_MM) & (ds["mean"].values >= SEASON_MM)
    sig, limit = variability.fdr(p, tested)
    ds["significant"] = (ds.p_value.dims, np.where(tested, sig, -1).astype("int8"))
    ds["significant"].attrs = {"long_name": "Significant trend after false discovery rate correction (10 %)", "p_limit": limit,
                               "flag_values": "-1 not tested, 0 no, 1 yes"}


DROUGHT_INPUTS = {"SPI": ["pr"], "SPEI": ["pr", "tasmax", "tasmin"], "SSMI": ["pr", "swvl"]}          # rain also decides which cells are too dry


def drought_inputs(index, pet="hargreaves") -> list[str]:
    if pet not in evaporation.FORMULAS:
        raise ValueError(f"pet must be one of {', '.join(evaporation.FORMULAS)}.")
    if pet == "hargreaves":
        return DROUGHT_INPUTS[index]
    if index != "SPEI":
        raise ValueError(f"pet belongs to SPEI; {index} uses no evapotranspiration.")
    evaporation.need_elevation()
    return [*DROUGHT_INPUTS[index], "vp"]


def analyze_drought(region="Africa", start_year=None, end_year=None, first_year=1981, scale=12, month=None, index="SPI", pet="hargreaves", progress=None) -> dict:
    """Drought frequency, severity and duration in start_year..end_year from monthly SPI, SPEI or SSMI (soil moisture) over `scale` months, calibrated on the baseline.

    With `month` (1-12) also a file with the SPI at the end of that month in every year, for maps of single years.
    """
    if scale not in drought.SCALES:
        raise ValueError(f"scale must be one of {', '.join(map(str, drought.SCALES))} months.")
    if month is not None and month not in range(1, 13):
        raise ValueError("month must be between 1 and 12.")
    if index not in drought.FAMILY:
        raise ValueError(f"index must be one of {', '.join(drought.FAMILY)}.")
    var, short, spi_only = f"{index}{scale}", f"{index}-{scale}", index == "SPI"
    names, fao = drought_inputs(index, pet), pet == "penman_monteith"
    tag, formula = ("_pm", {"evaporation": pet}) if fao else ("", {})
    end_year = end_year or last_year(names)
    base = BASE
    start_year = start_year or base[1] + 1
    if first_year > base[0] or end_year < base[1] or not first_year < start_year <= end_year:
        raise ValueError(f"Use first_year <= {base[0]} and first_year < start_year <= end_year, with end_year {base[1]} or later.")
    if (start_year - first_year) * 12 < scale - 1:
        raise ValueError(f"{short} has its first value after {scale} months of data; start_year must be {first_year + -(-(scale - 1) // 12)} or later.")
    need(names, first_year, end_year)
    quality.require(names, first_year, end_year)
    rid, label, iso = regions.resolve(region)
    parts = []
    for y in range(first_year, end_year + 1):
        x = _monthly("pr", y) if spi_only else _monthly("pr", y) - _monthly("pet_pm" if fao else "pet", y) if index == "SPEI" else _monthly("swvl", y)
        x = x.rename(month="time")
        t = pd.date_range(f"{y}-01-01", periods=12, freq="MS")
        parts.append(x.assign_coords(time=t).astype("float32"))
    rate = xr.concat(parts, "time")
    m, sy, sx = _box(regions.region_weights(iso, rate), rate)
    soil = index == "SSMI"
    ann = yearly("pr", "annual", *base).mean("year")
    wet = ann >= (SOIL_MM if soil else ARID_MM)
    covered = (rate.notnull().all("time").values & ann.notnull().values & m)[sy, sx]
    rate = rate.where(wet & xr.DataArray(m, dims=("latitude", "longitude"))).isel(latitude=sy, longitude=sx)
    too_dry = ~wet.isel(latitude=sy, longitude=sx).values
    if progress:
        progress(1, 3)
    spi = drought.monthly_spi(rate, scale) if spi_only else drought.monthly_index(rate, scale, index)
    if progress:
        progress(2, 3)
    ds = drought.summary(spi, start_year, end_year, n=scale, family=index)
    ds["latest"].attrs["long_name"] = f"{short} for {drought.window(scale, 12)} {end_year}"
    if index == "SSMI":
        from scipy.special import ndtr
        ds["latest_percentile"] = (100 * ds["latest"].copy(data=ndtr(ds["latest"].values))).assign_attrs(long_name=f"Soil moisture percentile for {drought.window(scale, 12)} {end_year}", units="percentile")
    lost = ~ds["mean"].notnull().values
    ds = with_reasons(ds, covered, **{"SOIL_BREAKS" if soil else "ARID": too_dry & lost}, DRY_SEASON=lost)
    more = ({} if scale == 12 else {"scale": scale}) | ({} if spi_only else {"index": index}) | ({"soil_mm": SOIL_MM} if soil else {}) | ({"pet": pet, "elevation": evaporation.elevation_sha256(), "formula": evaporation.METHOD} if fao else {})
    ds.attrs = {"region": label, "variable": var, "season": f"{start_year}-{end_year}", "baseline": f"{base[0]}-{base[1]}", **formula,
                **provenance(names, first_year, end_year, analysis="drought", drought_years=f"{start_year}-{end_year}", region=rid, **more)}
    path = save(ds, OUTPUTS / "drought" / rid / f"{var}_monthly_{start_year}_{end_year}{tag}{BASE_TAG}.nc")
    w = regions.region_weights(iso, ds["mean"])
    s = regions.zonal_mean(w, ds.to_array("v"), [rid]).isel(region=0)
    extent = drought.extent(spi, w[0])
    csv = OUTPUTS / "drought" / rid / f"{var}_area_in_drought_{first_year}_{end_year}{tag}{BASE_TAG}.csv"
    one = {}
    if month:
        x = spi.isel(time=np.flatnonzero(spi.time.dt.month == month))
        x = x.isel(time=np.flatnonzero(np.isfinite(x.values).any((1, 2))))
        name = drought.MONTHS[month - 1]
        if not x.sizes["time"]:
            raise ValueError(f"{label} has no {short} for {drought.window(scale, month)}: these months are a dry season there. Choose another month.")
        x = x.assign_coords(time=pd.to_datetime([f"{y}-01-01" for y in x.time.dt.year.values])).rename(var)
        x.attrs = {"long_name": f"{short} for {drought.window(scale, month)}", "units": "1"}
        f = save(with_reasons(x.to_dataset(), covered, **{"SOIL_BREAKS" if soil else "ARID": too_dry}, DRY_SEASON=~np.isfinite(x.values).any(0)).assign_attrs(region=label, month=month, **formula, **provenance(names, first_year, end_year, analysis="drought", region=rid, scale=scale, month=month, **({"pet": pet} if fao else {}), **({} if spi_only else {"index": index}), **({"soil_mm": SOIL_MM} if soil else {}))),
                 OUTPUTS / "drought" / rid / f"{var}_{name}_{first_year}_{end_year}{tag}{BASE_TAG}.nc")
        one = {"one_month": {"months": drought.window(scale, month), "file": f, "variable": var, "years": f"{x.time.dt.year.values[0]}-{end_year}",
                             "hint": "For a map of one year give make_map this file with start_year = end_year = that year."}}
    extent.round(2).to_csv(csv, index_label="month")
    ever = coverage(w[0], ds["mean"].notnull().values, iso)
    recent = extent.loc[f"{start_year}-01":f"{end_year}-12"]
    wide = recent["pct_area_le_1"].where(recent["pct_area_with_value"] >= 50)          # not from a month in which most of the area has its dry season
    top = wide.idxmax() if wide.notna().any() else None
    if progress:
        progress(3, 3)
    return {"region": label, "index": short, "years": f"{start_year}-{end_year}", "area_means": {str(k): r(s.sel(v=k)) for k in s.v.values if k not in drought.DATES},
            "units": {k: v[1].replace("SPI-12", short) for k, v in drought.NAMES.items()}, "grid_file": path, **one, "area_with_values_pct_of_region": ever,
            "area_in_drought": {"unit": "% of the area with a value in that month", "latest_month": {"month": recent.index[-1]} | {k: r(v, 1) for k, v in recent.iloc[-1].items()},
                                "largest": {"month": top, "pct_area_le_1": r(wide.max(), 1)}, "monthly_file": str(csv)},
            "map_variables": [v for v in ds.data_vars if v not in NOT_MAPPED], "provenance": _origin(path),
            "caution": ("Soil moisture is that of the ERA5 land model, not measured, and has not been compared with observations here. It has breaks on 1 January 2000, 2010 and 2015, so land below 600 mm of rain a year is left out; small breaks remain elsewhere. " if index == "SSMI" else "Evapotranspiration is the FAO-56 Penman-Monteith value with estimated radiation and a wind of 2 m/s. " if fao else "Evapotranspiration follows temperature only (Hargreaves formula). " if index == "SPEI" else "") + "Few rain gauges report in the Congo Basin since 1990, so the strength of drought in Central Africa is uncertain. The gauge-only GPCC data show about half of the CHIRPS drying there.",
            "note": f"A drought event is an unbroken spell of {short} below 0 that reaches -1; it ends when {short} is 0 or more. Events count if they reach -1 inside the period, with their whole length. {short} below -3 can not be graded with {base[1] - base[0] + 1} baseline years" + ("." if scale == 12 and spi_only else "; values are limited to -3 to 3.") + "" + f" Cells below {SOIL_MM if soil else ARID_MM:.0f} mm a year are not included."
                    + (f" Months whose {scale}-month rainfall is a dry season (baseline mean below {drought.least_mm(scale):.0f} mm, or more than 10 % of the totals without rain) have no value and end an event; shares count the other months only." if scale < 12 and spi_only else "")
                    + (f" The fits rest on {(12 * (base[1] - base[0] + 1) - (scale - 1 if first_year == base[0] else 0)) // 12} to {-(-(12 * (base[1] - base[0] + 1) - (scale - 1 if first_year == base[0] else 0)) // 12)} totals for each calendar month, and these overlap, so long droughts are few." if scale > 12 else "")}


def analyze_rainy_season(region="Africa", season="main", start_year=1981, end_year=None, progress=None) -> dict:
    """Dry spells inside the rainy season (fixed months per region of Africa): longest spell, number of spells of at least 7, 10
    and 15 days, and the share of seasons with a spell of 15 days or more; mean since the baseline, change and trend."""
    base = BASE
    if season not in ("main", "second"):
        raise ValueError("season must be 'main' or 'second'.")
    end_year = end_year or last_year(["pr"])
    if start_year > base[0] or end_year <= base[1]:
        raise ValueError(f"The years must include the baseline {base[0]}-{base[1]} and at least one later year.")
    need(["pr"], start_year, end_year)
    quality.require(["pr"], start_year, end_year)
    second = season == "second"
    rid, label, iso = regions.resolve(region)
    clim = xr.concat([_monthly("pr", y) for y in range(base[0], base[1] + 1)], "y").mean("y")
    m, sy, sx = _box(regions.region_weights(iso, clim), clim)
    clim, inside = clim.isel(latitude=sy, longitude=sx), m[sy, sx]
    zone = np.where(inside, rainy_season.zones(clim), -1)
    rain, share, n = rainy_season.season_rain(clim, zone, second)
    ok = rainy_season.usable(rain, share, n, second) & inside
    if not ok.any():
        raise ValueError(f"{label} has no {season} rainy season in this calendar." + (" Use season='main'." if second else ""))
    zone = np.where(ok, zone, -1)

    def load(y):
        with open_data(year_file("pr", y), True) as f:
            return f.isel(latitude=sy, longitude=sx).load()

    ys = rainy_season.yearly_spells(load, zone, start_year, end_year, second, progress)
    dims, like = ("latitude", "longitude"), clim.isel(month=0, drop=True)
    ds = xr.Dataset(coords={k: like[k] for k in dims})
    ds["zone"] = (dims, np.where(ok, zone, np.nan).astype("float32"), {"long_name": "Rainy season used", "units": ""})
    ds["season_rain"] = (dims, np.where(ok, rain, np.nan).astype("float32"), {"long_name": f"Mean rainfall of the season, {base[0]}-{base[1]}", "units": "mm"})
    before, after = ys.sel(year=slice(*base)), ys.sel(year=slice(base[1] + 1, None))
    spans = {"": f"{base[1] + 1}-{end_year}", "_change": f"{base[1] + 1}-{end_year}_vs_{base[0]}-{base[1]}", "_trend": f"{start_year}-{end_year}"}
    series = {**{k: ys[k] for k in ys.data_vars}, "seasons_with_15": 100.0 * (ys["spells_15"] > 0).where(ys["spells_15"].notnull())}
    for k, x in series.items():
        a, b = x.sel(year=before.year).mean("year"), x.sel(year=after.year).mean("year")
        unit = {"longest": "days", "seasons_with_15": "% of seasons"}.get(k, "spells per season")
        ds[k] = b.assign_attrs(units=unit, period=spans[""])
        ds[f"{k}_change"] = (b - a).assign_attrs(units="percentage points" if k == "seasons_with_15" else unit, period=spans["_change"])
    t = _trend_two_starts(ys["longest"])
    ds["longest_slope_per_decade"] = t.slope_per_decade.assign_attrs(units="days/decade", period=spans["_trend"])
    ds["p_value"] = t.p_value
    sig, limit = variability.fdr(t.p_value.values, ok & np.isfinite(t.p_value.values))
    ds["significant"] = (dims, np.where(ok & np.isfinite(t.p_value.values), sig, -1).astype("int8"), {"p_limit": limit, "flag_values": "-1 not tested, 0 no, 1 yes"})
    ds = with_reasons(ds, inside & clim.notnull().all("month").values, NO_RAINS=~ok)
    ds.attrs = {"region": label, "variable": "dry_spells", "season": season, "baseline": f"{base[0]}-{base[1]}", "years": f"{start_year}-{end_year}"}
    info = provenance(["pr"], start_year, end_year, analysis="dry spells in the rainy season", season=season, region=rid, trend_method="hamed_rao", calendar=rainy_season.CALENDAR)
    ds.attrs |= info
    folder = OUTPUTS / "rainy_season" / rid
    path = save(ds, folder / f"dry_spells_{season}_{start_year}_{end_year}{BASE_TAG}.nc")
    yearly_path = save(ys.assign_attrs(region=label, season=season, **info), folder / f"dry_spells_{season}_{start_year}_{end_year}{BASE_TAG}_yearly.nc")
    w = regions.region_weights(iso, like).reshape(ok.shape)
    mean = lambda x, q: r((x.values[q] * w[q]).sum() / w[q].sum())
    rows = {}
    for i, z in enumerate(rainy_season.ZONES):
        q = zone == i
        if q.any():
            tested = q & (ds.significant.values >= 0)
            up = lambda s: r(100 * w[tested & (ds.significant.values == 1) & (s * ds.longest_slope_per_decade.values > 0)].sum() / w[tested].sum(), 1)
            rows[z[0]] = {"months": rainy_season.months_name(z[1 + second]), **{f"{k}_{spans['']}": mean(ds[k], q) for k in series},
                          **{f"{k}_change": mean(ds[f"{k}_change"], q) for k in series}, "area_tested_pct_of_zone": r(100 * w[tested].sum() / w[q].sum(), 1), "area_longer_significant_pct": up(1), "area_shorter_significant_pct": up(-1)}
    return {"region": label, "season": season, "zones": rows, "area_included_pct_of_region": coverage(w, ok, iso), "grid_file": path, "yearly_file": yearly_path, "provenance": _origin(path), "map_variables": [v for v in ds.data_vars if v not in NOT_MAPPED],
            "note": f"The shares of area with longer or shorter spells are of the area tested. Dry day: less than 1 mm. Spells are cut at the first and last day of the season. Cells need at least {rainy_season.MIN_SEASON_MM:.0f} mm in the season. "
                    "Seasons across the year end start in 1982.",
            "caution": "Daily CHIRPS amounts are 5-day totals split with ERA5 timing, so single dry spells are uncertain; use the maps for patterns, not for single places."}


def _trend_two_starts(x: xr.DataArray) -> xr.Dataset:
    """Trend where seasons across the year end have no value for the first year."""
    a, b = variability.trend(x, "hamed_rao"), variability.trend(x.isel(year=slice(1, None)), "hamed_rao")
    return a.where(a.p_value.notnull(), b)


def analyze(variable, region="Africa", season="annual", start_year=1981, end_year=None, rainfall_year_start=1,
            trend_method="hamed_rao", trend_start=None, trend_end=None, progress=None) -> dict:
    """Climatology, CV, period change, standardised anomalies and trend for rainfall, tmax, tmin or tmean.

    The trend covers all years, or trend_start..trend_end if given.
    """
    if variable not in VARIABLES:
        raise ValueError(f"Unknown variable {variable!r}. Use one of {list(VARIABLES)}. Trends of indices come from compute_index.")
    if trend_method not in ("original", "hamed_rao"):
        raise ValueError("trend_method must be 'original' or 'hamed_rao'.")
    base = BASE
    end_year = end_year or last_year(inputs(VARIABLES[variable]))
    if start_year > base[0] or end_year < base[1]:
        raise ValueError(f"The years must include the baseline {base[0]}-{base[1]}.")
    t0, t1 = trend_start or start_year, trend_end or end_year
    if not start_year <= t0 < t1 <= end_year or t1 - t0 < 9:
        raise ValueError("The trend period must lie within the years and cover at least 10 years.")
    name = VARIABLES[variable]
    names = inputs(name) + (["pr"] if name == "swvl" else [])              # rain decides where soil moisture can be used
    need(names, start_year, end_year)
    quality.require(names, start_year, end_year)
    rid, label, iso = regions.resolve(region)
    y = yearly(name, season, start_year, end_year, rainfall_year_start if name == "pr" else 1)
    W = regions.region_weights(iso, y)
    m, sy, sx = _box(W, y)
    y = y.where(xr.DataArray(m, dims=("latitude", "longitude"))).isel(latitude=sy, longitude=sx)
    here = np.isfinite(y.values).all(0)
    if name == "swvl":
        ann = yearly("pr", "annual", *base).mean("year").isel(latitude=sy, longitude=sx).values
        broken, here = ann < SOIL_MM, here & np.isfinite(ann)              # coastal cells without rainfall data can not be judged
        y = y.where(~broken & here)
        if not np.isfinite(y.values).any():
            raise ValueError(f"Soil moisture can not be used in {label}: everywhere the annual rainfall is below {SOIL_MM:.0f} mm, where ERA5 soil moisture has breaks in 2000, 2010 and 2015.")
    if progress:
        progress(1, 3)
    units = YEARLY_UNITS.get(name, "degC")
    used = span(y.sel(year=slice(*base)).year.values)        # DJF and July-June years start in 1982
    ds = variability.climatology(y)
    if name == "pr":
        ann = yearly("pr", "annual", start_year, end_year).sel(year=slice(*base)).mean("year").isel(latitude=sy, longitude=sx)
        ds["cv"] = ds["cv"].where(rainy := (ann >= ARID_MM) & (ds["mean"] >= SEASON_MM))
        ds["cv"].attrs = {"units": "%", "long_name": "Coefficient of variation"}
    else:
        ds = ds.drop_vars("cv")            # a ratio to a Celsius mean has no meaning
    ty = y.sel(year=slice(t0, t1))
    t = variability.trend(ty, trend_method)
    if progress:
        progress(2, 3)
    ds["slope_per_decade"], ds["p_value"] = t.slope_per_decade, t.p_value
    for k in ("slope_low", "slope_high"):
        if k in t:
            ds[k] = t[k].assign_attrs(units=f"{units}/decade", long_name=f"{'Lower' if k == 'slope_low' else 'Upper'} 95 % confidence limit of Sen's slope", period=f"{int(ty.year[0])}-{int(ty.year[-1])}")
    trend_span = f"{int(ty.year[0])}-{int(ty.year[-1])}"
    if name == "pr":
        ds["slope_pct_per_decade"] = (100 * ds["slope_per_decade"] / ds["mean"]).where(rainy)
        ds["slope_pct_per_decade"].attrs = {"units": "%/decade", "long_name": f"Sen's slope {trend_span} as a share of the {used[:9]} mean", "period": trend_span}
    recent = y.sel(year=slice(base[1] + 1, None))
    if recent.sizes["year"]:
        after = f"{int(recent.year[0])}-{end_year}"
        ds["mean_recent"] = recent.mean("year").assign_attrs(units=units, long_name=f"Mean {after}", period=after)
        if name == "pr" and recent.sizes["year"] >= 10:
            c = variability.cv_change(y)
            sig, limit = variability.fdr(c.cv_change_p.values, rainy.values)
            ds["cv_change"] = c.cv_change.where(rainy).assign_attrs(units="percentage points", long_name=f"{after} minus {used[:9]}", period=f"{after}_vs_{used[:9]}")
            ds["cv_change_significant"] = (rainy.dims, np.where(rainy.values, sig, -1).astype("int8"), {
                "long_name": "Permutation test, false discovery rate 10 %", "p_limit": limit, "flag_values": "-1 not tested, 0 no, 1 yes"})
        ds["change"] = recent.mean("year") - ds["mean"]
        if name == "pr":
            ds["change_pct"] = (100 * ds["change"] / ds["mean"]).where(rainy)
            ds["change_pct"].attrs = {"units": "%", "long_name": f"{int(recent.year[0])}-{end_year} minus {used[:9]}"}
        ds["change"].attrs = {"units": units, "long_name": f"{int(recent.year[0])}-{end_year} minus {used[:9]}"}
    add_significance(ds, name, start_year, end_year)
    here = here if name == "swvl" else np.isfinite(ds["mean"].values)
    ds = with_reasons(ds, here, **({"SOIL_BREAKS": broken} if name == "swvl" else {"ARID": ann.values < ARID_MM, "DRY_SEASON": ds["mean"].values < SEASON_MM} if name == "pr" else {}))
    ds["mean"].attrs = {"units": units, "long_name": f"Mean {used[:9]}"}
    ds["std"].attrs = {"units": units, "long_name": "Interannual standard deviation"}
    ds["slope_per_decade"].attrs = {"units": f"{units}/decade", "long_name": f"Sen's slope {int(ty.year[0])}-{int(ty.year[-1])}"}
    for k in ("mean", "std", "cv"):
        if k in ds:
            ds[k].attrs["period"] = used[:9]
    ds["slope_per_decade"].attrs["period"] = trend_span
    for k in ("change", "change_pct"):
        if k in ds:
            ds[k].attrs["period"] = f"{after}_vs_{used[:9]}"
    ds["p_value"].attrs = {"units": "1", "long_name": f"Mann-Kendall p-value ({trend_method})"}
    ds.attrs = {"region": label, "variable": variable, "season": season, "baseline": used[:9], "baseline_years_used": used,
                **provenance(names, start_year, end_year, analysis="variability", **({"soil_mm": SOIL_MM} if name == "swvl" else {}), season=season, region=rid, trend_method=trend_method, trend_years=trend_span,
                             rainfall_year_start=rainfall_year_start if name == "pr" and season == "annual" else 1)}
    tag = f"_from{rainfall_year_start:02d}" if name == "pr" and season == "annual" and rainfall_year_start != 1 else ""
    if (t0, t1) != (start_year, end_year):
        tag += f"_trend{t0}-{t1}"
    stem = OUTPUTS / "variability" / rid / f"{variable}_{season}_{start_year}_{end_year}{tag}{BASE_TAG}_{trend_method}"
    path = save(ds, stem.with_name(stem.name + ".nc"))
    w = regions.region_weights(iso, y)
    s = regions.zonal_mean(w, y, [rid]).isel(region=0)
    z = variability.standardized_anomaly(s)
    csv = stem.with_name(stem.name + "_series.csv")
    pd.DataFrame({"year": s.year.values, f"{variable}_{units}": s.values.round(2), "std_anomaly": z.values.round(2)}).to_csv(csv, index=False)
    rt = variability.trend(s.sel(year=slice(t0, t1)), trend_method)
    area = w.reshape(y.shape[1:])
    land, known = np.isfinite(ds["mean"].values), np.isfinite(ds.p_value.values)
    sig = known & (ds.significant.values == 1)
    known &= ds.significant.values >= 0
    up = sig & (ds.slope_per_decade.values > 0)
    share = lambda q: r(100 * area[q].sum() / area[known].sum(), 1) if known.any() else None
    c = variability.climatology(s)
    order = np.argsort(z.values)
    res = {"region": label, "variable": variable, "season": season, "units": units, "baseline_mean": r(c["mean"]), "baseline_years_used": used,
           "baseline_std": r(c["std"]), "trend_per_decade": r(rt.slope_per_decade, 3), "trend_p_value": _p(rt.p_value), "trend_years": trend_span,
           "area_tested_pct_of_region": coverage(w[0], known, iso), "area_too_dry_to_test_pct_of_region": coverage(w[0], land & ~known, iso),
           "area_without_data_pct_of_region": r(max(100 - coverage(w[0], land, iso), 0), 1),
           "trend_for_other_periods": [{k: v if k == "years" else _p(v) if k == "p" else r(v, 3) for k, v in q.items()} for q in variability.sensitivity(s)],
           "area_not_significant_pct": share(known & ~sig),
           "area_significant_increase_pct": share(up), "area_significant_decrease_pct": share(sig & ~up),
           "lowest_years": {int(s.year[i]): r(z[i]) for i in order[:3]}, "highest_years": {int(s.year[i]): r(z[i]) for i in order[-3:]},
           "grid_file": path, "series_file": str(csv), "provenance": _origin(path), "map_variables": [v for v in ds.data_vars if v not in NOT_MAPPED],
           "significance": "False discovery rate 10 % over the cells tested; for rainfall, only cells with at least 100 mm a year and 25 mm in the season.",
           "note": "The shares of significant area are of the area tested; the tested, too dry and no-data shares are of the land area of the region. trend_for_other_periods shows how much the regional trend depends on the first and last year. Annual rainfall is scaled to 365.25 days. Regional values are area-weighted; lowest/highest years are standardised anomalies against the baseline."}
    if name == "swvl":
        res["caution"] = (f"Soil moisture is that of the ERA5 land model, not measured. It has breaks on 1 January 2000, 2010 and 2015, so land below {SOIL_MM:.0f} mm of rain a year is left out and counts as area without data. "
                          "Small breaks remain in wetter land, so do not take the size of a trend as established.")
    if name == "pr":
        res["caution"] = ("CHIRPS is ERA5 rainfall in 1981 and for about half of 1982 and 1984, because satellite data are missing, and has lost most of its gauges in "
                          "Central Africa since 1990. Repeat important trends with trend_start=1985. The gauge-only GPCC data show about half of the Congo Basin drying.")
        res["baseline_cv_pct"] = r(c["cv"], 1)
        if "cv_change" in ds:
            cs, ok = ds.cv_change_significant.values, ds.cv_change_significant.values >= 0
            pct = lambda q: r(100 * area[q].sum() / area[ok].sum(), 1) if ok.any() else None
            res["cv_after_baseline_pct"] = r(variability.climatology(s, (f"{base[1] + 1}", f"{end_year}"))["cv"], 1)
            res["area_cv_significant_increase_pct"] = pct((cs == 1) & (ds.cv_change.values > 0))
            res["area_cv_significant_decrease_pct"] = pct((cs == 1) & (ds.cv_change.values < 0))
    if "change" in ds:
        res["change_after_baseline"] = r(s.sel(year=slice(base[1] + 1, None)).mean() - c["mean"])
    if progress:
        progress(3, 3)
    return res


# ------------------------------------------------------------------ one month against normal

def last_month(name) -> str:
    """The last month on disk, also of a year that is not complete."""
    y = [(max(years_on_disk(name)), 12)] if years_on_disk(name) else []
    y += [(k, download.months_on_disk(name, k)) for k in part_years(name)]
    if not y:
        raise ValueError(f"No data on disk for {name}. Call download_data first.")
    return "{}-{:02d}".format(*max(y))


def _months_of(name, year) -> xr.DataArray:
    """Monthly sums (rain) or means x days of a complete year, or of the finished months of the present one."""
    if year in years_on_disk(name):
        return _monthly(name, year)
    from .config import current_file
    n = download.months_on_disk(name, year)
    if not n:
        raise ValueError(f"{name} has no data for {year}. Call download_data first.")
    if bad := quality.problems(name, {year: quality.inspect(name, year, n)}):
        raise ValueError(f"The data of {year} did not pass the checks: {'; '.join(bad[:3])}")
    with open_data(current_file(name, year), True) as f:
        x = f.load()
    if name in MONTHLY:
        return (x * x.time.dt.days_in_month).assign_coords(time=x.time.dt.month).rename(time="month")
    return x.groupby("time.month").sum("time", skipna=False)


def analyze_month(month=None, region="Africa", progress=None) -> dict:
    """Rainfall of one month (YYYY-MM) against the baseline: total, difference, percent of normal, rank, SPI-1 and SPI-3; mean temperature if ERA5 has the month."""
    month = month or last_month("pr")
    y, m = int(month[:4]), int(month[5:])
    base = BASE
    if not base[1] < y or month > last_month("pr"):
        raise ValueError(f"month must lie between {base[1] + 1}-01 and {last_month('pr')}.")
    need(["pr"], base[0], y - 1)
    quality.require(["pr"], base[0], y - 1)
    rid, label, iso = regions.resolve(region)
    parts = []
    for k in range(base[0], y + 1):
        x = _months_of("pr", k)
        x = x.sel(month=x.month <= (m if k == y else 12))
        parts.append(x.rename(month="time").assign_coords(time=pd.to_datetime([f"{k}-{q:02d}-01" for q in x.month.values])).astype("float32"))
    rate = xr.concat(parts, "time")
    box, sy, sx = _box(regions.region_weights(iso, rate), rate)
    rate = rate.isel(latitude=sy, longitude=sx)
    inside = box[sy, sx] & rate.notnull().all("time").values
    rate = rate.where(xr.DataArray(inside, dims=("latitude", "longitude")))
    same = rate.isel(time=np.flatnonzero(rate.time.dt.month == m))
    v, years = same.values, same.time.dt.year.values
    normal = v[years <= base[1]].mean(0)
    dims, name = ("latitude", "longitude"), f"{drought.MONTHS[m - 1]} {y}"
    ds = xr.Dataset(coords={k: rate[k] for k in dims})
    put = lambda k, q, unit, text, **a: ds.__setitem__(k, (dims, np.asarray(q, "float32"), {"units": unit, "long_name": text, "period": name, **a}))
    put("total", v[-1], "mm", f"Rainfall, {name}")
    put("normal", normal, "mm", f"Mean rainfall of {drought.MONTHS[m - 1]}, {base[0]}-{base[1]}")
    put("anomaly", v[-1] - normal, "mm", f"Rainfall minus normal, {name}")
    dry = normal < drought.least_mm(1)
    put("percent_of_normal", np.where(dry, np.nan, 100 * v[-1] / np.where(dry, 1, normal)), "%", f"Rainfall in percent of normal, {name}")
    for n in (1, 3):
        put(f"spi_{n}", drought.monthly_spi(rate, n).values[-1], "1", f"SPI-{n}, {name}")
    names, tnote = ["pr"], None
    if last := (last_month("tas") if years_on_disk("tas") else None):
        if month <= last:
            days = pd.Period(month).days_in_month
            get = lambda k: _months_of("tas", k).sel(month=m, drop=True).isel(latitude=sy, longitude=sx).values
            t0 = np.mean([get(k) / pd.Period(f"{k}-{m:02d}").days_in_month for k in range(base[0], base[1] + 1)], 0)
            t = get(y) / days
            put("temperature", np.where(inside, t, np.nan), "degC", f"Mean temperature, {name}")
            put("temperature_anomaly", np.where(inside, t - t0, np.nan), "degC", f"Mean temperature minus normal, {name}")
            names.append("tas")
        else:
            tnote = f"ERA5 temperature ends in {last}."
    ds = with_reasons(ds, inside, DRY_SEASON=dry & inside)
    from .config import current_file
    target = {n: year_file(n, y) if y in years_on_disk(n) else current_file(n, y) for n in names}            # the month itself belongs to the inputs
    whole = provenance(names, base[0], y - 1, also=list(target.values()), analysis="one month", month=month, region=rid)
    whole["target_month_files"] = json.dumps({n: {"file": f.name, "sha256": quality.file_sha256(f), "year": "complete" if y in years_on_disk(n) else f"months to {last_month(n)}"} for n, f in target.items()})
    whole["input_years"] = f"{base[0]}-{y}"
    if y not in years_on_disk("pr"):
        whole["preliminary"] = "The year is not complete."
    ds.attrs = {"region": label, "variable": "one_month", "season": name, "baseline": f"{base[0]}-{base[1]}", **whole}
    path = save(ds, OUTPUTS / "monthly" / rid / f"month_{month}{BASE_TAG}.nc")
    w = regions.region_weights(iso, same).reshape(inside.shape)
    ts = np.nansum(np.where(inside, v, 0) * w, (1, 2)) / w[inside].sum()
    mean = lambda k: r((np.nan_to_num(ds[k].values) * w)[np.isfinite(ds[k].values)].sum() / w[np.isfinite(ds[k].values)].sum(), 2) if np.isfinite(ds[k].values).any() else None
    n0 = ts[years <= base[1]].mean()
    return {"region": label, "month": month, "rainfall_mm": r(ts[-1], 1), "normal_mm": r(n0, 1), "percent_of_normal": r(100 * ts[-1] / n0, 0) if n0 >= 1 else None, "rank_from_driest": f"{int((ts < ts[-1]).sum()) + 1} of {len(ts)}",
            "temperature_anomaly_degC": mean("temperature_anomaly") if "temperature_anomaly" in ds else None, "area_with_spi3_of_minus1_or_lower_pct": r(100 * w[(q := ds["spi_3"].values) <= -1].sum() / max(w[np.isfinite(q)].sum(), 1e-9), 1),
            "area_with_spi3_value_pct": coverage(w, np.isfinite(ds["spi_3"].values), iso), "grid_file": path, "map_variables": list(ds.data_vars), "provenance": _origin(path),
            "note": f"Normal: mean of {base[0]}-{base[1]}. Percent of normal and SPI-1 need a normal of at least {drought.least_mm(1):.0f} mm in the month." + (f" {tnote}" if tnote else ""),
            "caution": "One month of one satellite and gauge product; the final CHIRPS data can change after the first release."}


# ------------------------------------------------------------------ return levels, onset and cessation

def analyze_return_levels(index, region="Africa", start_year=1981, end_year=None, year=None, adjust_trend=None, progress=None) -> dict:
    """Return levels of an annual maximum or minimum for 2 to 50 years with 90 % limits, and the return period of the value of one year.

    adjust_trend: move every year along Sen's slope to the last year first, so the levels describe the climate of the last year (default: temperature yes, rainfall no).
    """
    if index not in returns.MAXIMA + returns.MINIMA:
        raise ValueError(f"Return levels need an annual maximum or minimum: {', '.join(returns.MAXIMA + returns.MINIMA)}.")
    end_year = end_year or last_year(indices.required_variables([index]))
    if end_year - start_year + 1 < returns.LEAST_YEARS:
        raise ValueError(f"Return levels need at least {returns.LEAST_YEARS} years.")
    if year is not None and not start_year <= year <= end_year:
        raise ValueError(f"year must lie between {start_year} and {end_year}.")
    rain = "pr" in indices.required_variables([index]) and index.startswith("Rx")
    adjust = (not rain) if adjust_trend is None else bool(adjust_trend)
    info = compute_index([index], region, start_year, end_year, progress=progress)
    with open_data(info["indices"][index]["file"]) as f:
        x = f[index].load()
        sig = f.attrs["signature"]
    rid, label, iso = regions.resolve(region)
    years = x.time.dt.year.values
    v = x.values.reshape(len(years), -1).astype("float64")
    covered, sign = np.isfinite(v).all(0), -1 if index in returns.MINIMA else 1
    dry = np.zeros(len(covered), bool)
    if rain:
        ann = yearly("pr", "annual", start_year, end_year).mean("year").sel(latitude=x.latitude, longitude=x.longitude)
        dry = ann.values.ravel() < ARID_MM
    use = np.nonzero(covered & ~dry)[0]
    if not len(use):
        raise ValueError(f"{label} has no cells with enough rain for return levels.")
    t = variability.trend(xr.DataArray(v[:, use], dims=("year", "cell"), coords={"year": years}), "hamed_rao")
    significant, limit = variability.fdr(t.p_value.values, np.isfinite(t.p_value.values))
    w = regions.region_weights(iso, x)[0]
    moving = r(100 * w[use][significant].sum() / w[use].sum(), 1)
    z = v[:, use] + (t.slope_per_decade.values / 10 * (years[-1] - years)[:, None] if adjust else 0)
    res = returns.analyse(sign * z, progress=progress)
    dims, shape = ("latitude", "longitude"), x.shape[1:]
    ds = xr.Dataset(coords={k: x[k] for k in dims})
    unit = x.attrs["units"]
    span_ = f"{years[0]}-{years[-1]}"

    def put(name, values, **attrs):
        g = np.full(len(covered), np.nan, "float32")
        g[use] = values
        ds[name] = (dims, g.reshape(shape), {"period": span_, **attrs})
    side = {"": "", "_low": ", lower 90 % limit", "_high": ", upper 90 % limit"}
    for n in returns.PERIODS:
        for s, text in side.items():
            other = {"_low": "_high", "_high": "_low"}.get(s, s) if sign < 0 else s
            put(f"level_{n}{s}", sign * res[f"level_{n}{other}"], units=unit, long_name=f"{index} with a return period of {n} years{text}")
    put("shape", res["shape"], units="1", long_name="Shape of the GEV distribution (below 0: heavy tail)")
    put("fit_r", res["fit_r"], units="1", long_name="Correlation of the sorted yearly values with the fitted distribution")
    top = 2 * len(years)
    if year is not None:
        k = int(np.nonzero(years == year)[0][0])
        put("return_period", np.minimum(returns.period(returns.fit(sign * z), sign * v[k, use]), top), units="years", long_name=f"Return period of {index} in {year}", year=year)
    ds = with_reasons(ds, covered.reshape(shape), ARID=dry.reshape(shape), OTHER=~np.isfinite(ds["level_2"].values))
    ds.attrs = {"region": label, "variable": "return_levels", "index": index, "season": "annual", "baseline": span_, "trend_adjusted": "yes" if adjust else "no",
                **provenance(indices.required_variables([index]), start_year, end_year, analysis="return levels", index=index, region=rid, adjust_trend=adjust, year=year, index_signature=sig)}
    path = save(ds, OUTPUTS / "return_levels" / rid / (f"{index}_{start_year}_{end_year}" + (f"_year{year}" if year else "") + ("" if adjust == (not rain) else "_adjusted" if adjust else "_unadjusted") + f"{BASE_TAG}.nc"))
    mean = lambda k: r(regions.zonal_mean(w[None], ds[k], [rid])[0])
    good = np.isfinite(ds["level_2"].values).ravel()
    out = {"region": label, "index": index, "units": unit, "years": span_, "area_mean_levels": {f"{n} years": {"level": mean(f"level_{n}"), "low": mean(f"level_{n}_low"), "high": mean(f"level_{n}_high")} for n in returns.PERIODS},
           "trend_adjusted": adjust, "area_with_significant_trend_pct": moving, "area_with_values_pct_of_region": coverage(w, good, iso), "grid_file": path, "map_variables": [k for k in ds.data_vars if k not in NOT_MAPPED], "provenance": _origin(path),
           "note": "GEV distribution fitted by L-moments in every cell; 90 % limits from a parametric bootstrap. Area means of the levels of single cells are not levels of the area mean. "
                   + (f"Values were moved along Sen's slope to {years[-1]}, so levels describe the climate of {years[-1]}." if adjust else "The fit assumes that the climate did not change during the record" + (f", but {moving} % of the area has a significant trend." if moving else ".")),
           "caution": f"{len(years)} years can not support levels far beyond 50 years; return periods are cut at {top} years. " + ("CHIRPS smooths heavy rain in space and splits 5-day totals with ERA5 timing: do not use these levels as design rainfall." if rain else "")}
    if year is not None:
        q = ds["return_period"].values.ravel()
        ok = np.isfinite(q)
        out["year"] = {"year": year, "area_with_return_period_of_10_years_or_more_pct": r(100 * w[ok & (q >= 10)].sum() / w[ok].sum(), 1), "of_50_years_or_more_pct": r(100 * w[ok & (q >= 50)].sum() / w[ok].sum(), 1)}
    return out


ONSET = 1           # raise it when the rules of onset.py change


def _common(calendar, which, weight) -> str:
    """The search months that hold the largest area, with their share of it."""
    area = np.bincount(which, weight, len(calendar))
    return f"{rainy_season.months_name(calendar[int(area.argmax())])} ({100 * area.max() / area.sum():.0f} % of the area)"


def analyze_onset(region="Africa", season="main", start_year=1981, end_year=None, windows="fixed", progress=None) -> dict:
    """Onset, cessation and length of the rainy season, false onsets and years without onset; change since the baseline and trends.
    windows: where the dates are searched: 'fixed' months of each region, or the 'usual' season that the mean year of the cell itself shows (usual.py)."""
    if windows not in ("fixed", "usual"):
        raise ValueError("windows must be 'fixed' or 'usual'.")
    free = windows == "usual"
    base = BASE
    if season not in ("main", "second"):
        raise ValueError("season must be 'main' or 'second'.")
    end_year = end_year or last_year(["pr"])
    if start_year > base[0] or end_year - base[1] < 10:
        raise ValueError(f"The years must include the baseline {base[0]}-{base[1]} and at least 10 later years.")
    need(["pr"], start_year, end_year)
    quality.require(["pr"], start_year, end_year)
    second = season == "second"
    rid, label, iso = regions.resolve(region)
    clim = xr.concat([_monthly("pr", y) for y in range(base[0], base[1] + 1)], "y").mean("y")
    m, sy, sx = _box(regions.region_weights(iso, clim), clim)
    clim, inside = clim.isel(latitude=sy, longitude=sx), m[sy, sx]
    zone = np.where(inside, rainy_season.zones(clim), -1)
    search, calendar = zone, None
    if free:
        from . import usual
        u = usual.fields(region)
        k = "second_" if second else ""
        search, calendar = onset.usual_windows(u[k + "onset"].values.ravel(), u[k + "length"].values.ravel())
        search, rain = search.reshape(zone.shape), u[k + "share"].values / 100 * clim.sum("month").values
        with np.errstate(invalid="ignore"):
            ok = (search >= 0) & (rain >= rainy_season.MIN_SEASON_MM) & inside
    else:
        rain, share, n = rainy_season.season_rain(clim, zone, second)
        ok = rainy_season.usable(rain, share, n, second) & inside
    if not ok.any():
        raise ValueError(f"{label} has no {season} rainy season" + (" that stands out in its mean year." if free else " in this calendar.") + (" Use season='main'." if second else ""))
    at = np.nonzero(ok.ravel())[0]

    def load(y):
        with open_data(year_file("pr", y), True) as f:
            return f.isel(latitude=sy, longitude=sx).values.reshape(f.sizes["time"], -1)[:, at]
    z = onset.every_year(load, search.ravel()[at], start_year, end_year, second, progress, calendar)
    years = np.arange(start_year, end_year + 1)
    b, a = (years >= base[0]) & (years <= base[1]), years > base[1]
    dims, shape = ("latitude", "longitude"), ok.shape
    ds = xr.Dataset(coords={k: clim[k] for k in dims})

    def put(name, v, **attrs):
        g = np.full(ok.size, np.nan, "float32")
        g[at] = v
        ds[name] = (dims, g.reshape(shape), attrs)
    now, vs, whole = f"{base[1] + 1}-{end_year}", f"{base[1] + 1}-{end_year}_vs_{base[0]}-{base[1]}", f"{start_year}-{end_year}"
    known = np.isfinite(z["no_onset"])              # seasons with data
    seasons = lambda q: known[q].sum(0)

    def average(x, q):
        """Mean over the seasons with a value, if these are at least two thirds."""
        c = np.isfinite(x[q]).sum(0)
        with np.errstate(all="ignore"):
            return np.where((c >= 2 / 3 * seasons(q)) & (c > 0), np.where(np.isfinite(x[q]), x[q], 0).sum(0) / np.maximum(c, 1), np.nan)
    p_limits = {}
    for k in ("onset", "cessation", "length"):
        unit = "days" if k == "length" else "day of the year"
        put(f"{k}_reference", average(z[k], b), units=unit, period=f"{base[0]}-{base[1]}")
        put(k, average(z[k], a), units=unit, period=now)
        put(f"{k}_change", ds[k].values.ravel()[at] - ds[f"{k}_reference"].values.ravel()[at], units="days", period=vs)
        full = np.nonzero(known.any(1))[0]
        t = variability.trend(xr.DataArray(z[k][full], dims=("year", "cell"), coords={"year": years[full]}), "hamed_rao")
        put(f"{k}_slope_per_decade", t.slope_per_decade.values, units="days/decade", period=f"{years[full[0]]}-{years[full[-1]]}")
        tested = np.isfinite(t.p_value.values)
        sig, p_limits[k] = variability.fdr(t.p_value.values, tested)
        put(f"{k}_p", t.p_value.values)
        g = np.full(ok.size, -1, "int8")
        g[at] = np.where(tested, sig, -1)
        ds[f"{k}_significant"] = (dims, g.reshape(shape), {"p_limit": p_limits[k], "flag_values": "-1 not tested, 0 no, 1 yes"})
    if free:                                         # a year is a circle here: cells with other seasons count their days from another January
        for k in ("onset", "cessation", "onset_reference", "cessation_reference"):
            ds[k] = (ds[k] % 365).assign_attrs(ds[k].attrs)
    for k in ("false_onset", "no_onset"):
        before, after = (100 * np.nansum(z[k][q], 0) / np.maximum(np.isfinite(z[k][q]).sum(0), 1) for q in (b, a))
        enough = np.isfinite(z[k][a]).sum(0) >= 5
        put(k, np.where(enough, after, np.nan), units="% of seasons", period=now)
        put(f"{k}_change", np.where(enough, after - before, np.nan), units="percentage points", period=vs)
    if free:
        put("window_first_month", np.array([calendar[q][0] for q in search.ravel()[at]], float), units="month", long_name="First month of the usual season of the cell; the search begins one month earlier")
        put("window_last_month", np.array([calendar[q][-1] for q in search.ravel()[at]], float), units="month", long_name="Last month of the usual season of the cell")
    ds = with_reasons(ds, inside & clim.notnull().all("month").values, NO_RAINS=~ok, OTHER=~np.isfinite(ds["length"].values))
    ds.attrs = {"region": label, "variable": "season_onset", "season": season, "search_windows": windows, "baseline": f"{base[0]}-{base[1]}", "years": whole}
    info = provenance(["pr"], start_year, end_year, analysis="onset and cessation", season=season, region=rid, trend_method="hamed_rao", calendar=rainy_season.CALENDAR, rules=ONSET, **({"windows": windows, "usual": usual.METHOD} if free else {}), **onset.SETTINGS)
    ds.attrs |= info
    folder = OUTPUTS / "rainy_season" / rid
    tag = "_usual-windows" if free else ""
    path = save(ds, folder / f"onset_{season}_{start_year}_{end_year}{tag}{BASE_TAG}.nc")
    grid_ = {}
    for k, v in z.items():
        g = np.full((len(years), ok.size), np.nan, "float32")
        g[:, at] = v
        grid_[k] = (("year", *dims), g.reshape(len(years), *shape))
    yearly_path = save(xr.Dataset(grid_, coords={"year": years, **{k: clim[k] for k in dims}}).assign_attrs(region=label, season=season, days=f"onset and cessation are days after 1 January of the year of the last {'' if free else 'fixed '}month of the season", **info), folder / f"onset_{season}_{start_year}_{end_year}{tag}{BASE_TAG}_yearly.nc")
    w, rows = regions.region_weights(iso, clim).reshape(shape), {}
    for i, zone_ in enumerate(rainy_season.ZONES):
        q = ok & (zone == i)
        if not q.any():
            continue

        def mean(k):
            v = ds[k].values
            g = q & np.isfinite(v)
            if (part := k.split("_")[0]) in ("onset", "cessation", "length"):       # the same cells for both periods, so that the change is their difference
                g &= np.isfinite(ds[f"{part}_change"].values)
            return float((v[g] * w[g]).sum() / w[g].sum()) if w[g].sum() > 0.5 * w[q].sum() else np.nan

        def date_(k):
            if not free:
                return onset.day_name(mean(k)) if np.isfinite(mean(k)) else None
            g = q & np.isfinite(ds[k].values) & np.isfinite(ds[f"{k.split('_')[0]}_change"].values)            # dates of cells with other seasons: mean on the circle of the year
            if not w[g].sum() > 0.5 * w[q].sum():
                return None
            day, close = onset.middle_day(ds[k].values[g], w[g])
            return onset.day_name(day) if close >= usual.CLOSE else "differs too much inside the zone"
        shares = lambda k: {s: r(100 * w[q & (ds[f"{k}_significant"].values == 1) & (g * ds[f"{k}_slope_per_decade"].values > 0)].sum() / max(w[q & (ds[f"{k}_significant"].values >= 0)].sum(), 1e-9), 1) for s, g in (("later" if k != "length" else "longer", 1), ("earlier" if k != "length" else "shorter", -1))}
        rows[zone_[0]] = {**({"most_common_months": _common(calendar, search[q], w[q])} if free else {"fixed_months": rainy_season.months_name(zone_[1 + second])}), f"onset_{base[0]}-{base[1]}": date_("onset_reference"), f"onset_{now}": date_("onset"), f"cessation_{base[0]}-{base[1]}": date_("cessation_reference"), f"cessation_{now}": date_("cessation"),
                          f"length_days_{now}": r(mean("length"), 0), "onset_change_days": r(mean("onset_change"), 1), "cessation_change_days": r(mean("cessation_change"), 1), "length_change_days": r(mean("length_change"), 1),
                          "false_onset_pct_of_seasons": r(mean("false_onset"), 1), "no_onset_pct_of_seasons": r(mean("no_onset"), 1),
                          "area_significant_pct_of_tested": {k: shares(k) for k in ("onset", "cessation", "length")}, "area_with_length_pct_of_zone": r(100 * w[q & np.isfinite(ds["length"].values)].sum() / w[q].sum(), 1)}
    return {"region": label, "season": season, "zones": rows, "area_included_pct_of_region": coverage(w, ok, iso), "grid_file": path, "yearly_file": yearly_path, "provenance": _origin(path), "map_variables": [k for k in ds.data_vars if k not in NOT_MAPPED],
            "note": f"Onset: first wet day from which 3 days bring at least {onset.START_MM:.0f} mm and no {onset.DRY_RUN} dry days in a row follow within {onset.LOOK} days, searched from one month before the {'usual season of the cell, which its mean year shows' if free else 'fixed season'}. Cessation: a soil store of at most {onset.STORE:.0f} mm that loses {onset.LOSS:.0f} mm a day is empty, from the first day of the last {'' if free else 'fixed '}month of the season on. "
                    "A mean needs a date in two thirds of the seasons; trends need one in all seasons, so they cover less area. Where two rainy seasons run into each other the store does not empty and there is no cessation.",
            "caution": "The thresholds are the same everywhere and are not those of a crop or of a national service. Daily CHIRPS amounts are 5-day totals split with ERA5 timing, so dates are uncertain by several days."}
