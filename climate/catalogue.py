"""Ready-made areas: the river basins and the provinces (first administrative level) of Africa, as regions 'basin:NAME' and 'province:COUNTRY/NAME'.

    python -m climate.catalogue                 both layers
    python -m climate.catalogue basins          river basins only (4 MB)

Basins: FAO, Hydrological basins in Africa (from HydroSHEDS and Hydro1K), 25 large basins with their sub-basins, CC BY 4.0.
Provinces: FAO, Global Administrative Unit Layers (GAUL) 2024, level 1, CC BY 4.0. The download is the file of the whole world (324 MB); only Africa is kept.
There are no districts here: a grid cell of about 28 km is too coarse for them. Every province is cut to its country in the UN boundaries,
so the borders of this project stay those of the United Nations, whatever the layer shows.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import pandas as pd

from . import config
from .areas import clean_name
from .config import RES, replace

BUCKET = "https://storage.googleapis.com/fao-maps-catalog-data/"
LAYERS = {
    "basins": {"url": BUCKET + "geonetwork/aquamaps/hydrobasins_africa.zip", "mb": 4,
               "source": "FAO, Hydrological basins in Africa (from HydroSHEDS and Hydro1K), CC BY 4.0", "page": "https://data.apps.fao.org/catalog/dataset/e54e2014-d23b-402b-8e73-c827628d17f4"},
    "provinces": {"url": BUCKET + "boundaries/GAUL_2024_L1.zip", "mb": 324,
                  "source": "FAO. 2024. Global Administrative Unit Layers (GAUL), level 1. https://data.apps.fao.org/?lang=en. Licence: CC-BY-4.0. Cut to the UN boundaries", "page": "https://data.apps.fao.org/catalog/iso/34f97afc-6218-459a-971d-5af1162d318a"}}
SPELLING = {"Madasgacar": "Madagascar"}                  # in the source
DETAIL = 0.002                                           # degrees, about 200 m: outlines are simplified to this, far below the size of a cell
TRIES, SMALL = 30, 4                                     # SMALL: cells; the values of smaller areas are those of their surroundings


def folder() -> Path:
    return config.DATA / "catalogue"


def file(layer: str) -> Path:
    return folder() / f"{layer}.gpkg"


def _fetch(url: str, to: Path, progress=None, want: int | None = None):
    """A large file, which goes on where it stopped. want: its size, if known; some servers do not say it, and then a broken transfer looks like the end."""
    import requests
    n, before, why = 0, -1, "it stayed incomplete"
    while n < TRIES:
        try:
            have = to.stat().st_size if to.exists() else 0
            with requests.get(url, headers={"User-Agent": "python-client"} | ({"Range": f"bytes={have}-"} if have else {}), stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and have and have == (want or have):
                    return
                r.raise_for_status()
                more = r.status_code == 206
                total = r.headers.get("Content-Range", "").rpartition("/")[2] if more else r.headers.get("Content-Length", "")
                size = want or (int(total) if total.isdigit() else None)
                with open(to, "ab" if more else "wb") as out:
                    for block in r.iter_content(1 << 16):
                        out.write(block)
                        if progress and size:
                            progress(out.tell(), size)
            if size is None or to.stat().st_size >= size:
                return
        except requests.RequestException as e:
            why = type(e).__name__
            if getattr(e.response, "status_code", 500) in (403, 404):
                break
        now = to.stat().st_size if to.exists() else 0
        n, before = (1 if now > before else n + 1), max(now, before)          # a slow line that still moves is not given up
        time.sleep(min(60, 5 * 2 ** n))
    raise RuntimeError(f"{to.name} could not be fetched from {url.split('/')[2]} ({why}). Start again later; it goes on where it stopped.")


def _shapefile(z: Path, to: str) -> str:
    """Unpacked, because jumping about inside a packed file takes many minutes."""
    import zipfile
    if not zipfile.is_zipfile(z):
        z.unlink(missing_ok=True)
        raise RuntimeError(f"{z.name} arrived damaged and was deleted. Start again.")
    with zipfile.ZipFile(z) as q:
        inside = [n for n in q.namelist() if n.lower().endswith((".shp", ".gpkg"))]
    if len(inside) != 1:
        raise RuntimeError(f"{z.name} holds {len(inside)} layers instead of one; the provider may have changed it. Nothing was written.")
    with zipfile.ZipFile(z) as q:
        q.extractall(to)
    return str(Path(to) / inside[0])


def _solid(g: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    g = g[g.geometry.notna()].copy()
    g["geometry"] = g.geometry.make_valid()
    g = g.explode(ignore_index=True)
    return g[g.geom_type == "Polygon"]


def basins(source) -> gpd.GeoDataFrame:
    """One row for each large basin (part is empty) and one for each named sub-basin."""
    g = _solid(gpd.read_file(source))
    g["basin"] = g.MAJ_NAME.str.strip().replace(SPELLING)
    g["part"] = g.SUB_NAME.fillna("").str.strip()
    small = g[g.part != ""].dissolve(["basin", "part"], as_index=False)[["basin", "part", "geometry"]]
    return gpd.GeoDataFrame(pd.concat([g.dissolve("basin", as_index=False)[["basin", "geometry"]].assign(part=""), small], ignore_index=True), crs=g.crs).to_crs(4326)


def provinces(source, countries: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """The provinces of each country, cut to the country in the UN boundaries."""
    head = gpd.read_file(source, rows=1)
    name = {c.lower(): c for c in head.columns}
    try:
        iso, title = name["iso3_code"], name["gaul1_name"]
    except KeyError:
        raise RuntimeError(f"The layer has other columns than expected: {', '.join(head.columns)}. Nothing was written.") from None
    w, s, e, t = countries.total_bounds
    g = gpd.read_file(source, bbox=(w, s, e, t), columns=[iso, title])
    g = _solid(g[g[iso].isin(countries.iso3)].rename(columns={iso: "iso3", title: "part"})).to_crs(4326)
    g["part"] = g.part.fillna("").str.strip()
    g = g[(g.part != "") & ~g.part.str.lower().str.contains("unknown|not available|administrative unit")].dissolve(["iso3", "part"], as_index=False)[["iso3", "part", "geometry"]]
    out = []
    for c in countries.itertuples():
        own = g[g.iso3 == c.iso3]
        if len(own):
            out.append(own.clip(c.geometry, keep_geom_type=True).assign(country=c.name))
    return gpd.GeoDataFrame(pd.concat(out, ignore_index=True), crs=4326)


def download(layers=None, progress=None) -> dict:
    """Fetches the layers that are not there yet and keeps only Africa."""
    from .regions import countries
    layers, done = list(layers or LAYERS), {}
    if wrong := [q for q in layers if q not in LAYERS]:
        raise ValueError(f"Unknown layer {wrong[0]!r}. Use {' or '.join(LAYERS)}.")
    folder().mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(layers):
        if not file(k).exists():
            z = folder() / f"{k}.part.zip"
            _fetch(LAYERS[k]["url"], z, (lambda a, b: progress(round(100 * (i + .9 * a / b)), 100 * len(layers))) if progress else None)
            with tempfile.TemporaryDirectory(dir=folder(), ignore_cleanup_errors=True) as d:
                layer = _shapefile(z, d)
                g = basins(layer) if k == "basins" else provinces(layer, countries())
            g["geometry"] = g.geometry.simplify(DETAIL).make_valid()
            g = g[g.geom_type.isin(["Polygon", "MultiPolygon", "GeometryCollection"])].reset_index(drop=True)
            tmp = folder() / f"{k}.{os.getpid()}.gpkg"
            tmp.unlink(missing_ok=True)
            g.to_file(tmp, driver="GPKG")
            replace(tmp, file(k))
            z.unlink(missing_ok=True)
            _layer.cache_clear()
        done[k] = len(_layer(k))
        if progress:
            progress(100 * (i + 1), 100 * len(layers))
    return {"areas": done, "folder": str(folder()), "sources": {k: LAYERS[k]["source"] for k in layers}, "next": "list_areas gives the names. Use them as region, for example 'basin:Niger' or 'province:Kenya/Turkana'."}


@lru_cache(2)
def _layer(k: str) -> gpd.GeoDataFrame:
    if not file(k).exists():
        raise ValueError(f"The {k} are not on this computer. Run download_data with dataset='areas' ({sum(q['mb'] for q in LAYERS.values())} MB once), or: python -m climate.catalogue {k}")
    return gpd.read_file(file(k))


def _norm(t) -> str:
    from .regions import _norm
    return _norm(str(t))


def _whole(row) -> str:
    """The name to use as region."""
    return f"province:{row.country}/{row.part}" if hasattr(row, "country") else f"basin:{row.basin}" + (f"/{row.part}" if row.part else "")


def find(region: str) -> tuple[str, str, Path]:
    """(short id, display name, file with the outline) of 'basin:Nile', 'basin:Nile/Blue Nile 1', 'province:Kenya/Turkana' or 'province:Turkana'."""
    kind, _, name = region.partition(":")
    kind, parts = kind.strip().lower(), [q.strip() for q in name.split("/", 1)]
    g = _layer("basins" if kind == "basin" else "provinces")
    if not _norm(name):
        raise ValueError("Give a name, for example 'basin:Niger' or 'province:Kenya/Turkana'. list_areas gives the names.")
    if kind == "basin":
        whole = g[(g.part == "") & (g.basin.map(_norm) == _norm(parts[0]))] if len(parts) == 1 else g[:0]
        hit = whole if len(whole) else g[(g.part != "") & (g.part.map(_norm) == _norm(parts[-1])) & ((g.basin.map(_norm) == _norm(parts[0])) if len(parts) == 2 else True)]
    else:
        hit = g[g.part.map(_norm) == _norm(parts[-1])]
        if len(parts) == 2:
            hit = hit[(hit.iso3.map(_norm) == _norm(parts[0])) | (hit.country.map(_norm) == _norm(parts[0]))]
    if len(hit) > 1:
        raise ValueError(f"There are several areas with the name {name!r}: " + "; ".join(_whole(r) for r in hit.head(8).itertuples()) + ".")
    if not len(hit):
        near = search(kind, parts[-1])[:5]
        raise ValueError(f"No {kind} {name!r}." + (f" Did you mean {'; '.join(near)}?" if near else " list_areas gives the names."))
    row = next(hit.itertuples())
    short = f"{kind}_" + clean_name(row.iso3 + "_" + row.part if kind == "province" else row.basin + ("_" + row.part if row.part else ""))
    label = f"{row.part}, {row.country}" if kind == "province" else f"{row.part} ({row.basin} basin)" if row.part else row.basin if row.basin.startswith(("Africa,", "Madagascar")) or "Coast" in row.basin else f"{row.basin} basin"
    f = folder() / "used" / f"{short}.geojson"
    if not f.exists() or f.stat().st_mtime < file("basins" if kind == "basin" else "provinces").stat().st_mtime:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.part")
        gpd.GeoDataFrame({"region": [_whole(row)], "source": [LAYERS["basins" if kind == "basin" else "provinces"]["source"]]}, geometry=[row.geometry], crs=4326).to_file(tmp, driver="GeoJSON")
        replace(tmp, f)
    return short, label, f


def from_folder(short: str) -> str:
    """The region of a result folder such as 'basin_Nile_Blue_Nile_1', so that saved results can be opened again."""
    f = folder() / "used" / f"{short}.geojson"
    if not f.exists():
        raise ValueError(f"Unknown region {short!r}.")
    return json.loads(f.read_text(encoding="utf-8"))["features"][0]["properties"]["region"]


def search(kind: str, text: str) -> list[str]:
    g, t = _layer("basins" if kind == "basin" else "provinces"), _norm(text)
    import difflib
    names = {_whole(r): _norm(r.part or r.basin) for r in g.itertuples()} if kind == "basin" else {_whole(r): _norm(r.part) for r in g.itertuples()}
    inside = [k for k, n in names.items() if t and t in n]
    return inside or [k for k, n in names.items() if n in difflib.get_close_matches(t, names.values(), 5, 0.75)]


def list_areas(kind: str, inside: str | None = None, search_for: str | None = None) -> dict:
    """Names of the catalogue: the large basins, the sub-basins of one of them, or the provinces of one country; or a search by name."""
    from . import regions
    g = _layer("basins" if kind == "basin" else "provinces")
    if search_for:
        names = search(kind, search_for)
        g = g[[_whole(r) in names for r in g.itertuples()]]
    elif kind == "basin":
        if inside and not (g.basin.map(_norm) == _norm(inside)).any():
            raise ValueError(f"No basin {inside!r}. There are: {', '.join(sorted(g.basin.unique()))}.")
        g = g[(g.basin.map(_norm) == _norm(inside)) & (g.part != "")] if inside else g[g.part == ""]
    elif not inside:
        n = g.groupby("country").size()
        return {"provinces_by_country": {k: int(v) for k, v in n.items()}, "next": "Give a country to see its provinces.", "source": LAYERS["provinces"]["source"]}
    else:
        rid, label, iso = regions.resolve(inside)
        g = g[g.iso3.isin(iso)]
        if not len(g):
            raise ValueError(f"The catalogue has no provinces for {label}.")
    km2 = g.to_crs(6933).area / 1e6
    cell = 111.3 ** 2 * RES ** 2
    rows = sorted([[_whole(r), round(a), round(a / cell, 1)] for r, a in zip(g.itertuples(), km2)], key=lambda q: q[0])
    few = sum(q[2] < SMALL for q in rows)
    return {"columns": ["region", "km2", "about_cells"], "areas": rows[:100], **({"not_shown": len(rows) - 100} if len(rows) > 100 else {}), "source": LAYERS["basins" if kind == "basin" else "provinces"]["source"],
            **({"caution": f"{few} of them are smaller than about {SMALL} grid cells of {RES} degrees. Their values are those of the surroundings, and small differences between them mean little."} if few else {}),
            "next": "Use a name from the first column as region in any analysis, map or report."}


if __name__ == "__main__":
    print(json.dumps(download([q for q in sys.argv[1:]] or None), indent=1, ensure_ascii=False))
