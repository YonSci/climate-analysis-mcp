"""Outlines of the user: from a GeoJSON, KML, KMZ, GeoPackage or Shapefile to an own area in data/areas/, usable as region 'area:NAME'."""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import geopandas as gpd
import pandas as pd

from . import regions
from .config import RES, replace

SUFFIXES = (".geojson", ".json", ".kml", ".kmz", ".gpkg", ".shp", ".zip")
MOST_AREAS, MOST_SHAPES, MOST_MB = 50, 20000, 200


def _read(p: Path, layer: str | None = None) -> gpd.GeoDataFrame:
    import pyogrio
    source = p
    if p.suffix.lower() == ".zip":
        import zipfile
        if not zipfile.is_zipfile(p):
            raise ValueError(f"{p.name} can not be read: it is not a ZIP file, or it is damaged.")
        with zipfile.ZipFile(p) as z:
            inside = [i for i in z.infolist() if i.filename.lower().endswith(".shp") and not i.filename.startswith("__MACOSX")]
            if sum(i.file_size for i in z.infolist()) > 5 * MOST_MB * 1e6:
                raise ValueError(f"{p.name} is too large when unpacked.")
        if len(inside) != 1:
            raise ValueError(f"{p.name} must hold exactly one Shapefile (.shp with .shx, .dbf and .prj); it holds {len(inside)}.")
        source = f"/vsizip/{p.as_posix()}/{inside[0].filename}"
    try:
        layers = [str(n) for n, kind in pyogrio.list_layers(source) if kind is not None]
        if layer is not None and layer not in layers:
            raise ValueError(f"No layer {layer!r} in {p.name}. There are: {', '.join(layers[:20])}.")
        parts = [gpd.read_file(source, layer=n) for n in ([layer] if layer else layers)]
    except ValueError:
        raise
    except Exception as e:                       # the reader has its own kinds of errors
        raise ValueError(f"{p.name} can not be read as an outline: {str(e)[:200]}") from None
    parts = [q for q in parts if len(q)]
    if not parts:
        raise ValueError(f"{p.name} holds no shapes.")
    if any(q.crs is None for q in parts):
        raise ValueError(f"{p.name} does not say its coordinate system. A Shapefile needs its .prj file.")
    if len(parts) > 1 and p.suffix.lower() == ".gpkg":
        raise ValueError(f"{p.name} has several layers. Choose one with layer: {', '.join(layers[:20])}.")
    return gpd.GeoDataFrame(pd.concat([q.to_crs(4326) for q in parts], ignore_index=True), crs=4326)        # folders of a KML file are layers


def clean_name(text) -> str:
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")[:60].strip("_")


def add_area(path: str, name: str | None = None, split_by: str | None = None, values: list[str] | None = None, layer: str | None = None, overwrite: bool = False) -> dict:
    """Saves the outline of a file as one own area, or with split_by as one area for each value of a column, for example each sub-basin."""
    p = Path(path).expanduser()
    if p.suffix.lower() not in SUFFIXES:
        raise ValueError(f"Use one of these formats: {', '.join(SUFFIXES)} (.zip = a Shapefile with its .shx, .dbf and .prj).")
    if not p.is_file():
        raise ValueError(f"There is no file {p}.")
    if p.stat().st_size > MOST_MB * 1e6:
        raise ValueError(f"{p.name} is larger than {MOST_MB} MB. Simplify the outline first.")
    g = _read(p, layer)
    if len(g) > MOST_SHAPES:
        raise ValueError(f"{p.name} holds {len(g)} shapes; the limit is {MOST_SHAPES}.")
    columns = [c for c in g.columns if c != "geometry"]
    if values and not split_by:
        raise ValueError("values needs split_by, the column that holds them.")
    if split_by and split_by not in columns:
        raise ValueError(f"No column {split_by!r}. The file has: {', '.join(columns[:40]) or 'no columns'}.")
    solid = g.geometry.notna() & g.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])
    skipped, g = int((~solid).sum()), g[solid]
    g = g.set_geometry(g.geometry.force_2d().make_valid())
    base = clean_name(name if name is not None else p.stem)
    if not base:
        raise ValueError("name must have letters or digits.")
    if split_by:
        key = g[split_by].astype(str).str.strip()
        chosen = list(dict.fromkeys(str(v).strip() for v in values)) if values else sorted(key[g[split_by].notna()].unique())
        if gone := [v for v in chosen if v not in set(key)]:
            raise ValueError(f"{split_by} has no value {', '.join(gone[:5])}. There are: {', '.join(sorted(key.unique())[:30])}.")
        if len(chosen) > MOST_AREAS:
            raise ValueError(f"{split_by} has {len(chosen)} values; the limit is {MOST_AREAS} areas. Choose some with values, for example {chosen[:3]}.")
        parts = {f"{base}_{clean_name(v)}" if name is not None else clean_name(v): g[key == v] for v in chosen}
        if len({k.lower() for k in parts}) < len(chosen) or not all(clean_name(v) for v in chosen):
            raise ValueError(f"The values of {split_by} do not give different names. Choose another column.")
    else:
        parts = {base: g}
    have, made, outside = {n.lower() for n in regions._area_names()}, {}, []
    if not overwrite and (old := [n for n in parts if n.lower() in have]):
        raise ValueError(f"There is already an area {', '.join(old[:5])}. Choose another name, or overwrite=true to replace it.")
    for n, q in parts.items():
        shape = q.geometry.union_all() if len(q) else None
        shape = gpd.GeoSeries([shape], crs=4326).explode(ignore_index=True) if shape is not None else gpd.GeoSeries([], crs=4326)
        shape = shape[shape.geom_type.isin(["Polygon", "MultiPolygon"])]
        if not len(shape):
            raise ValueError(f"{p.name} holds no polygon{f' for {n}' if split_by else ''}. For single places use the region 'point:latitude,longitude'.")
        w, s, e, t = shape.total_bounds
        if not (-180 <= w <= e <= 180 and -90 <= s <= t <= 90):
            raise ValueError(f"The coordinates of {p.name} are not degrees ({w:.0f} to {e:.0f}, {s:.0f} to {t:.0f}). Its coordinate system is missing or wrong.")
        one = gpd.GeoDataFrame(geometry=[shape.union_all()], crs=4326)
        land = regions.countries().clip(one, keep_geom_type=True).to_crs(6933).area.sum() / 1e6
        if land <= 0:
            outside.append(n)
        else:
            made[n] = one, land, float(one.to_crs(6933).area.sum()) / 1e6
    if not made:
        raise ValueError(f"The outlines of {p.name} hold no African land. Are latitude and longitude exchanged?")
    out = []
    for n, (one, land, full) in made.items():
        f = regions.area_file(n)
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_name(f"{n}.{os.getpid()}.part")
        one.assign(name=n, source=p.name).to_file(tmp, driver="GeoJSON")
        replace(tmp, f)
        cells = land / _cell_km2(one)
        out.append({"region": f"area:{n}", "land_km2": round(land, 1 if land < 100 else 0), "about_cells": round(cells, 1), **({"outside_african_land_pct": round(100 * (1 - land / full), 1)} if land / full < 0.99 else {})})
    small = [q["region"] for q in out if q["about_cells"] < 4]
    return {"areas": out, "folder": str(regions.area_file("x").parent), **({"no_african_land": outside[:20]} if outside else {}), **({"shapes_without_area_left_out": skipped} if skipped else {}),
            **({"columns": columns[:40]} if not split_by and len(g) > 1 else {}),
            **({"caution": f"Smaller than about four cells of {RES} degrees: {', '.join(small[:10])}. Their values are those of the surrounding cells, and small differences between them mean little."} if small else {}),
            "next": "Use the region name, for example 'area:NAME', in any analysis, in compare_regions or in a report."
                    + (f" The {len(g)} shapes of the file were joined; split_by gives one area for each value of a column." if not split_by and len(g) > 1 else "")}


def _cell_km2(one) -> float:
    from shapely.geometry import box
    c = one.geometry.iloc[0].representative_point()
    return float(gpd.GeoSeries([box(c.x, c.y, c.x + RES, c.y + RES)], crs=4326).to_crs(6933).area.iloc[0]) / 1e6
