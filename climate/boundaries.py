"""Downloads the United Nations boundaries and writes them for Africa:  python -m climate.boundaries

Source: UN Geodata simplified (BNDA areas, BNDL lines), from the open UN Geospatial portal; no account is needed. The files are not
part of this repository, because the UN terms do not let users pass the data on. They allow no commercial use, and maps must name
the United Nations as the source and carry its disclaimer.

A country is the union of its areas without status 99. Western Sahara is its own unit. Undetermined areas (status 99) belong to no country.
Files that are already there are kept, unless --again is given.
"""
from __future__ import annotations

import json
import sys

import geopandas as gpd
import requests
from pyproj import Geod
from shapely.geometry import MultiPolygon
from shapely.validation import make_valid

from .config import BOUNDARIES, DISCLAIMER

ITEM = "https://geoportal.un.org/arcgis/sharing/rest/content/items/{}/data"
AREAS, LINES = "6d6fb235f64d47248a5e3b78ef4b6273", "ac1dcb39489341128750c28d0eb4ae0e"
AFRICA = ("DZA AGO BEN BWA BFA BDI CPV CMR CAF TCD COM COG COD CIV DJI EGY GNQ ERI SWZ ETH GAB GMB GHA GIN GNB KEN LSO LBR LBY MDG MWI MLI MRT MUS "
          "MAR MOZ NAM NER NGA RWA STP SEN SYC SLE SOM ZAF SSD SDN TZA TGO TUN UGA ZMB ZWE ESH").split()
UNDETERMINED = {"Abyei": (28.4, 9.6), "Halaib Triangle": (35.9, 22.4), "Bir Tawil": (33.9, 21.8), "Ilemi area": (35.1, 4.8)}     # named by location, not by claimant
TYPES = {1: "international", 2: "special", 3: "undetermined", 99: "undetermined"}      # 0 is coast
BOX = (-26, -35, 64, 38)
FILES = ("countries.geojson", "undetermined.geojson", "boundary_lines.geojson")


def _get(item: str) -> gpd.GeoDataFrame:
    r = requests.get(ITEM.format(item), timeout=120)
    r.raise_for_status()
    return gpd.GeoDataFrame.from_features(r.json()["features"], crs=4326)


def _multi(g) -> MultiPolygon:
    parts = [q for p in getattr(g, "geoms", [g]) for q in getattr(p, "geoms", [p]) if q.geom_type == "Polygon"]
    return MultiPolygon(parts)


def _km2(g) -> float:
    return round(abs(Geod(ellps="WGS84").geometry_area_perimeter(g)[0]) / 1e6, 1)


def build(areas: gpd.GeoDataFrame, lines: gpd.GeoDataFrame):
    """The three layers for Africa: countries, undetermined areas and lines."""
    areas = areas[areas.georeg == "AFR"].copy()
    areas["geometry"] = areas.geometry.apply(make_valid)
    own = areas[(areas.stscod != 99) & areas.iso3cd.isin(AFRICA)]
    missing = sorted(set(AFRICA) - set(own.iso3cd))
    if missing:
        raise ValueError(f"The UN file has no area for {missing}; it may have changed. Nothing was written.")
    rows = []
    for iso, q in own.groupby("iso3cd"):
        g = _multi(q.geometry.union_all())
        rows.append({"iso3": iso, "name": q.nam_en.iloc[0], "stscod": int(q.stscod.iloc[0]), "area_km2": _km2(g), "geometry": g})
    countries, open_, seen = gpd.GeoDataFrame(rows, crs=4326), [], []
    for g in areas[areas.stscod == 99].geometry:
        if any(g.equals(s) for s in seen):          # Abyei comes twice, under both countries
            continue
        seen.append(g)
        c = g.centroid
        far = {n: ((x - c.x) ** 2 + (y - c.y) ** 2) ** 0.5 for n, (x, y) in UNDETERMINED.items()}
        name = min(far, key=far.get)
        open_.append({"name": name if far[name] <= 2 else f"Undetermined area near {c.x:.1f}E {c.y:.1f}N", "stscod": 99, "area_km2": _km2(g), "geometry": _multi(g)})
    from shapely.geometry import box
    kind = lines.bdytyp.map(TYPES)
    lines = lines[kind.notna() & lines.intersects(box(*BOX))].assign(boundary_type=kind)[["boundary_type", "iso3cd", "geometry"]]
    if set(lines.boundary_type) != set(TYPES.values()):
        raise ValueError("The UN file lacks one of the three kinds of boundary line; it may have changed. Nothing was written.")
    return countries, gpd.GeoDataFrame(open_, crs=4326), lines


def main() -> int:
    have = [n for n in FILES if (BOUNDARIES / n).exists()]
    if len(have) == len(FILES) and "--again" not in sys.argv:
        print(f"The boundaries are already in {BOUNDARIES}. Use --again to download them again.")
        return 0
    layers = build(_get(AREAS), _get(LINES))
    BOUNDARIES.mkdir(parents=True, exist_ok=True)
    for name, x in zip(FILES, layers):
        d = json.loads(x.to_json(drop_id=True)) | {"source": "UN Geospatial, UN Geodata simplified", "disclaimer": DISCLAIMER}
        (BOUNDARIES / name).write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    print(f"{len(layers[0])} countries, {len(layers[1])} undetermined areas and {len(layers[2])} lines written to {BOUNDARIES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
