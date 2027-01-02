"""Results for GIS and web maps: Cloud Optimized GeoTIFF, XYZ map tiles and a STAC item. No borders are drawn into these files."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from . import __version__, names as naming
from .config import NOT_MAPPED, OUTPUTS, RES, replace
from .drought import DATES
from .other_baseline import follows_file

NODATA = -9999.0
MAX_ZOOM = 6            # a cell of 0.25 degree is about 11 pixels wide there; more zoom shows nothing new


CLASSES = ("significant", "exclusion", "seasons")                 # codes and counts of which the mean says nothing


def overview(da: xr.DataArray) -> str:
    """How the smaller copies for zooming out are made. Classes: the most frequent one. Dates, which can not be averaged over New Year, and p-values: the nearest cell. All else: the mean."""
    n = str(da.name)
    if "flag_values" in da.attrs or "flag_meanings" in da.attrs or n in CLASSES or n.endswith("_significant") or da.dtype.kind in "bi" and not n.startswith("days_removed"):
        return "mode"
    return "nearest" if n == "p_value" or n.endswith("_p") or str(da.attrs.get("units", "")).startswith(("day of the year", "month of the year")) or n in DATES else "average"


def cog(da: xr.DataArray, path: Path, tags: dict) -> Path:
    """One variable as Cloud Optimized GeoTIFF in WGS 84. A yearly variable gets one band for each year. Values are not resampled in the full resolution."""
    import rasterio
    from rasterio.io import MemoryFile
    from rasterio.shutil import copy
    from rasterio.transform import from_origin
    x = da.transpose(..., "latitude", "longitude").sortby("latitude", ascending=False).sortby("longitude")
    v = x.values.reshape(-1, *x.shape[-2:]).astype("float32")
    how = overview(da)
    bands = [str(y) for y in x.time.dt.year.values] if "time" in x.dims else [str(da.name)]
    place = from_origin(float(x.longitude[0]) - RES / 2, float(x.latitude[0]) + RES / 2, RES, RES)
    with MemoryFile() as m:
        with m.open(driver="GTiff", height=v.shape[1], width=v.shape[2], count=len(v), dtype="float32", crs="EPSG:4326", transform=place, nodata=NODATA) as f:
            f.write(np.where(np.isfinite(v), v, NODATA))
            f.update_tags(**{k: str(t) for k, t in tags.items()}, overview_resampling=how)
            for i, b in enumerate(bands, 1):
                f.set_band_description(i, b)
        tmp = path.with_suffix(f".{os.getpid()}.tif")
        with m.open() as f, rasterio.Env():
            copy(f, tmp, driver="COG", compress="DEFLATE", predictor="FLOATING_POINT", overview_resampling=how)
    replace(tmp, path)
    return path


def geojson(da: xr.DataArray, path: Path, tags: dict) -> Path:
    """Every cell with a value as a square with its value (one map, not one for each year)."""
    h, cells = RES / 2, []
    for i, j in np.argwhere(np.isfinite(da.values)):
        y, x = float(da.latitude[i]), float(da.longitude[j])
        w, e, s, n = round(x - h, 4), round(x + h, 4), round(y - h, 4), round(y + h, 4)
        cells.append({"type": "Feature", "properties": {"value": float(f"{float(da.values[i, j]):.5g}")}, "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}})
    tmp = path.with_suffix(f".{os.getpid()}.part")
    tmp.write_text(json.dumps({"type": "FeatureCollection", "name": path.stem, "properties": {k: str(v) for k, v in tags.items()}, "features": cells}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    replace(tmp, path)
    return path


def tiles(v, lat, lon, breaks, colors, folder: Path, zooms=range(0, MAX_ZOOM + 1)) -> int:
    """Transparent PNG tiles of 256 pixels in Web Mercator (XYZ order), each pixel with the class colour of the cell it lies in."""
    from PIL import Image
    rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] + [255] for c in colors] + [[0, 0, 0, 0]], "uint8")
    cls = np.where(np.isfinite(v), np.digitize(np.where(np.isfinite(v), v, 0), breaks), len(colors))
    ok = np.argwhere(np.isfinite(v))
    h = RES / 2
    s, w = lat[ok[:, 0].min()] - h, lon[ok[:, 1].min()] - h
    n, e = lat[ok[:, 0].max()] + h, lon[ok[:, 1].max()] + h
    made = 0
    for z in zooms:
        k = 2 ** z
        tx = lambda q: int(np.clip((q + 180) / 360 * k, 0, k - 1))
        ty = lambda q: int(np.clip((1 - np.arcsinh(np.tan(np.radians(q))) / np.pi) / 2 * k, 0, k - 1))
        for i in range(tx(w), tx(e) + 1):
            x = (i + (np.arange(256) + 0.5) / 256) / k * 360 - 180
            a = np.floor((x - lon[0] + h) / RES).astype(int)
            for j in range(ty(n), ty(s) + 1):
                y = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * (j + (np.arange(256) + 0.5) / 256) / k))))
                b = np.floor((y - lat[0] + h) / RES).astype(int)
                inside = ((b >= 0) & (b < len(lat)))[:, None] & ((a >= 0) & (a < len(lon)))[None]
                c = np.where(inside, cls[np.clip(b, 0, len(lat) - 1)][:, np.clip(a, 0, len(lon) - 1)], len(colors))
                if (c == len(colors)).all():
                    continue
                f = folder / str(z) / str(i) / f"{j}.png"
                f.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgb[c]).save(f, optimize=True)
                made += 1
    return made


def interval(period: str) -> tuple[str, str]:
    """First and last day of the observed period: '2011-2025_vs_1981-2010', '2011-2025', '2025' or 'December 2025'."""
    import pandas as pd
    from .drought import MONTHS
    period = period.split("_vs_")[0].strip()
    if m := re.fullmatch(r"(\d{4})(?:\s*[-\u2013]\s*(\d{4}))?", period):
        a, b = int(m[1]), int(m[2] or m[1])
        if a <= b:
            return f"{a}-01-01", f"{b}-12-31"
    if (m := re.fullmatch(r"(\w+) (\d{4})", period)) and m[1] in MONTHS:
        t = pd.Period(f"{m[2]}-{MONTHS.index(m[1]) + 1:02d}")
        return f"{t.start_time:%Y-%m-%d}", f"{t.end_time:%Y-%m-%d}"
    raise ValueError(f"The period {period!r} of this result can not be written as dates, so no STAC item was made.")


def stac_item(name: str, da, ds, assets: dict, title: str) -> dict:
    """STAC 1.0.0 item with the projection extension."""
    import hashlib
    h = RES / 2
    w, s, e, n = (float(q) for q in (da.longitude.min() - h, da.latitude.min() - h, da.longitude.max() + h, da.latitude.max() + h))
    a = {**ds.attrs, **da.attrs}
    label = f"{int(da.time.dt.year[0])}-{int(da.time.dt.year[-1])}" if "time" in da.dims else str(a.get("period") or a.get("years") or a.get("input_years", ""))
    (first, last), other = interval(label), label.split("_vs_")[1:]                     # '2011-2025_vs_1981-2010': the observed period, then the one it is compared with
    when = {"start_datetime": f"{first}T00:00:00Z", "end_datetime": f"{last}T23:59:59Z"}
    if other:
        a0, b0 = interval(other[0])
        when |= {"climate:reference_start": f"{a0}T00:00:00Z", "climate:reference_end": f"{b0}T23:59:59Z"}
    return {"type": "Feature", "stac_version": "1.0.0", "stac_extensions": ["https://stac-extensions.github.io/projection/v1.1.0/schema.json"], "id": name, "bbox": [w, s, e, n],
            "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
            "properties": {"title": title, "datetime": None, **when, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "proj:epsg": 4326, "gsd": 27750, "climate:variable": str(da.name), "climate:units": a.get("units", ""),
                           "climate:period": a.get("period", label), "climate:source": a.get("source", ""), "climate:settings": json.loads(a.get("settings", "{}")), "climate:signature": a.get("signature", ""), "climate:tool": f"Africa climate tools {__version__}"},
            "links": [{"rel": "self", "href": f"./{name}.json", "type": "application/geo+json"}],
            "assets": {k: {"href": f"./{p.name}", "type": t, "roles": r, **({"checksum:sha256": hashlib.sha256(p.read_bytes()).hexdigest()} if p.is_file() else {})} for k, (p, t, r) in assets.items()}}


@follows_file
def export(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, formats=("cog", "stac"), work: str | None = None) -> dict:
    """Writes one variable of a result file for GIS. With years, the mean over them; a yearly file without years gives one band per year."""
    from . import maps, mapstyle as st
    if not formats or set(formats) - {"cog", "tiles", "stac", "geojson"}:
        raise ValueError("formats must name some of: cog, tiles, stac, geojson.")
    p, ds = maps.open_result(path)
    names = [v for v in ds.data_vars if ds[v].dims[-2:] == ("latitude", "longitude")]
    variable = variable or next(v for v in names if v not in NOT_MAPPED)
    if variable not in names:
        raise ValueError(f"{variable!r} is not in this file. Use one of {names}.")
    da, years = ds[variable], None
    if "time" in da.dims:
        attrs, t = da.attrs, da.time.dt.year.values
        years = max(start_year or int(t[0]), int(t[0])), min(end_year or int(t[-1]), int(t[-1]))
        if years[0] > years[1]:
            raise ValueError("No data in these years.")
        da = da.sel(time=slice(str(years[0]), str(years[1])))
        mean = da.mean("time").assign_attrs({**attrs, "period": "-".join(map(str, dict.fromkeys(years)))})
        if start_year or end_year:
            da = mean
    elif start_year or end_year:
        raise ValueError("This file holds results for fixed periods, so years can not be chosen here.")
    else:
        mean = da
    if da.ndim > 3 or ("time" not in da.dims and da.ndim != 2):
        raise ValueError(f"{variable} has the dimensions {da.dims}, which can not be exported.")
    region = maps.region_of(ds, da, p)
    folder = OUTPUTS / "maps" / naming.work_folder(work, region) / "gis"
    folder.mkdir(parents=True, exist_ok=True)
    name = naming.map_name(p.stem, ds.attrs, region, variable, years, da.attrs.get("period"))
    if "time" in da.dims:
        name = name.replace("_mean_", "_yearly_")
    title = str(da.attrs.get("long_name") or variable)
    tags = {"title": title, "units": da.attrs.get("units", ""), "region": region, **{k: ds.attrs[k] for k in ("source", "input_years", "signature", "tool") if k in ds.attrs}}
    out, assets = {"folder": str(folder)}, {}
    if "cog" in formats or "stac" in formats:
        f = cog(da, folder / f"{name}.tif", tags)
        out["cog"] = str(f)
        assets["data"] = (f, "image/tiff; application=geotiff; profile=cloud-optimized", ["data"])
    if "geojson" in formats:
        f = geojson(mean, folder / f"{name.replace('_yearly_', '_mean_')}.geojson", tags)
        out["geojson"] = str(f)
        assets["cells"] = (f, "application/geo+json", ["data"])
    if "tiles" in formats:
        if variable in NOT_MAPPED:
            raise ValueError(f"{variable} has no map style, so tiles can not be made. Use cog.")
        s = st.describe(ds, mean, variable, years)
        out["tile_count"] = tiles(mean.values, mean.latitude.values, mean.longitude.values, s.breaks, s.colors, folder / f"{name}_tiles")
        legend = folder / f"{name}_legend.json"
        legend.write_text(json.dumps({"title": s.title, "subtitle": s.subtitle, "key": s.key, "limits": s.breaks, "colors": s.colors, "labels": s.labels, "zoom": [0, MAX_ZOOM], "tiles": f"./{name}_tiles/{{z}}/{{x}}/{{y}}.png", "scheme": "xyz"}, ensure_ascii=False, indent=1), encoding="utf-8")
        out |= {"tiles": str(folder / f"{name}_tiles" / "{z}" / "{x}" / "{y}.png"), "legend": str(legend)}
        assets["legend"] = (legend, "application/json", ["metadata"])
    if "stac" in formats:
        f = folder / f"{name}.json"
        f.write_text(json.dumps(stac_item(name, da if 'time' in da.dims else mean, ds, assets, title), ensure_ascii=False, indent=1), encoding="utf-8")
        out["stac"] = str(f)
    return out | {"variable": variable, "units": da.attrs.get("units"), "note": "Coordinates are WGS 84 (EPSG:4326), one pixel for one 0.25 degree cell; no-data is -9999. The files hold no borders; add them from UN Geospatial data and keep the disclaimer when you publish a map."}
