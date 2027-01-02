"""Countries and country groups, and exact area-weighted means over them (no districts).

Western Sahara is its own unit; undetermined areas belong to no country (UN practice).
"""
from __future__ import annotations

from functools import lru_cache

import geopandas as gpd
import numpy as np
import xarray as xr
import yaml
from shapely.geometry import box

from .config import BOUNDARIES, RES, reference


@lru_cache(1)
def countries() -> gpd.GeoDataFrame:
    return gpd.read_file(BOUNDARIES / "countries.geojson")[["iso3", "name", "geometry"]]


@lru_cache(1)
def groups() -> dict:
    return yaml.safe_load(reference("country_groups.yaml").read_text(encoding="utf-8"))


def overlap_weights(gdf, lat, lon, res=RES) -> np.ndarray:
    """W[region, cell] = overlap area in EPSG:6933; same method as the district notebooks."""
    cells = [box(x - res / 2, y - res / 2, x + res / 2, y + res / 2) for y in lat for x in lon]
    cg = gpd.GeoDataFrame({"cid": np.arange(len(cells))}, geometry=cells, crs=4326).to_crs(6933)
    dg = gpd.GeoDataFrame({"did": np.arange(len(gdf))}, geometry=gdf.geometry.values, crs=gdf.crs).to_crs(6933)
    ov = gpd.overlay(dg, cg, how="intersection", keep_geom_type=True)
    W = np.zeros((len(gdf), len(cells)))
    np.add.at(W, (ov["did"].values, ov["cid"].values), ov.area.values)
    return W


def zonal_mean(W, da: xr.DataArray, names) -> xr.DataArray:
    """Area-weighted mean per region, ignoring missing cells. Keeps any leading dimension."""
    x = da.transpose(..., "latitude", "longitude")
    lead = x.dims[:-2]
    v = x.values.reshape(-1, x.sizes["latitude"] * x.sizes["longitude"])
    ok = np.isfinite(v)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (np.where(ok, v, 0.0) @ W.T) / (ok @ W.T)
    m = m.reshape([x.sizes[k] for k in lead] + [len(W)])
    return xr.DataArray(m, dims=[*lead, "region"], coords={**{k: x[k] for k in lead}, "region": list(names)})


READY = "~"                 # before the name of an area of the catalogue (catalogue.py); names of the user never hold it


def area_file(name: str):
    """GeoJSON file of an area of the user, such as a river basin: data/areas/NAME.geojson; or of an area of the catalogue that was asked for."""
    from .config import DATA
    if name.startswith(READY):
        return DATA / "catalogue" / "used" / f"{name[1:]}.geojson"
    return DATA / "areas" / f"{name}.geojson"


def credit(rid: str) -> str:
    """The source of an outline of the catalogue, which its licence asks for on every map; empty for other regions."""
    return {"basin": " Basin outline: FAO, Hydrological basins in Africa, CC BY 4.0.", "province": " Province outline: FAO 2024, GAUL, CC BY 4.0, cut to the UN boundaries."}.get(rid.partition("_")[0], "") if "_" in rid else ""


def _area_names() -> list[str]:
    return sorted(f.stem for f in area_file("x").parent.glob("*.geojson")) if area_file("x").parent.exists() else []


@lru_cache(8)
def _own_area(token: str) -> gpd.GeoDataFrame:
    g = gpd.read_file(area_file(token.split(":")[1]))
    if g.crs is None or not len(g) or not set(g.geom_type) <= {"Polygon", "MultiPolygon"}:
        raise ValueError(f"The area {token.split(':')[1]} must be a GeoJSON file with polygons.")
    g = gpd.GeoDataFrame(geometry=[g.to_crs(4326).geometry.make_valid().union_all()], crs=4326)
    return countries().clip(g, keep_geom_type=True).reset_index(drop=True)


def shapes(iso) -> gpd.GeoDataFrame:
    """The land of a region, country by country: from ISO3 codes, one 'bbox:S,W,N,E' or one 'area:NAME:HASH'."""
    c = countries()
    if iso[0].startswith("bbox:"):
        s, w, n, e = (float(x) for x in iso[0][5:].split(","))
        return c.clip(box(w, s, e, n), keep_geom_type=True).reset_index(drop=True)
    if iso[0].startswith("area:"):
        return _own_area(iso[0])
    return c[c.iso3.isin(iso)].reset_index(drop=True)


def is_shape(iso) -> bool:
    """A box or an own area, which cuts through countries."""
    return iso[0].startswith(("bbox:", "area:"))


def _box_of(folder: str) -> str:
    """'bbox:12,-15,17,35' from the folder name 'box_12N-17N_15W-35E'."""
    import re
    m = re.fullmatch(r"box_([\d.]+)([NS])-([\d.]+)([NS])_([\d.]+)([EW])-([\d.]+)([EW])", folder)
    if not m:
        raise ValueError(f"Unknown region {folder!r}.")
    s, n, w, e = (float(m[i]) * (-1 if m[i + 1] in "SW" else 1) for i in (1, 3, 5, 7))
    return f"bbox:{s:g},{w:g},{n:g},{e:g}"


def is_point(region_id: str) -> bool:
    return region_id.startswith("point_")


def _point(text: str) -> tuple[str, str, list[str]]:
    """A place in degrees. Its values are those of the grid cell in which it lies, so the region is the land of that cell."""
    import re
    if m := re.fullmatch(r"point_([\d.]+)([NS])_([\d.]+)([EW])", text):
        y, x = (float(m[i]) * (-1 if m[i + 1] in "SW" else 1) for i in (1, 3))
    else:
        try:
            y, x = (float(q) for q in text.split(":", 1)[1].split(","))
        except (ValueError, IndexError):
            raise ValueError("Give a point as 'point:latitude,longitude', for example 'point:-1.29,36.82'.") from None
    if not (-90 <= y <= 90 and -180 <= x <= 180):
        raise ValueError("The latitude of a point must lie within -90 to 90 and the longitude within -180 to 180.")
    y, x = round(y, 4) + 0.0, round(x, 4) + 0.0
    s, w = np.floor(y / RES) * RES, np.floor(x / RES) * RES
    if not countries().intersects(box(w, s, w + RES, s + RES)).any():
        raise ValueError(f"The point {y:g}, {x:g} lies in a grid cell without African land. Is it latitude first, then longitude?")
    lat, lon = f"{abs(y):g}{'N' if y >= 0 else 'S'}", f"{abs(x):g}{'E' if x >= 0 else 'W'}"
    return f"point_{lat}_{lon}", f"Point {lat}, {lon}", [f"bbox:{s:g},{w:g},{s + RES:g},{w + RES:g}"]


def _norm(s: str) -> str:
    import unicodedata
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in s if ch.isalnum())


_ALIASES = {"drc": "COD", "drcongo": "COD", "tanzania": "TZA", "ivorycoast": "CIV", "swaziland": "SWZ",
            "capeverde": "CPV", "congo": "COG", "libya": "LBY", "gambia": "GMB", "eastafrica": "sro_eastern",
            "westafrica": "sro_west", "southernafrica": "sro_southern", "northafrica": "sro_north",
            "centralafrica": "sro_central"}


def group_list() -> list[dict]:
    return [dict(id=g["id"], name=g["name"], countries=len(g["members"]), note=g.get("note"))
            for c in groups()["categories"] for g in c["groups"]]


def resolve(region: str) -> tuple[str, str, list[str]]:
    """(short id, display name, ISO3 list) of a country, a country group, 'Africa' (all 55 UN units) or the African land
    in a box 'bbox:south,west,north,east' in degrees, of the grid cell of a place 'point:latitude,longitude', or of a river basin
    or province of the catalogue: 'basin:Nile', 'basin:Nile/Blue Nile 1', 'province:Kenya/Turkana'."""
    c = countries()
    if region.strip().lower().startswith(("point:", "point_")):
        return _point(region.strip())
    if region.startswith("box_"):
        region = _box_of(region)
    if region.strip().lower().startswith(("basin:", "province:", "basin_", "province_")):
        import hashlib
        from . import catalogue
        region = region.strip()
        short, label, f = catalogue.find(catalogue.from_folder(region) if ":" not in region else region)
        token = f"area:{READY}{short}:{hashlib.sha256(f.read_bytes()).hexdigest()[:12]}"
        if not len(_own_area(token)):
            raise ValueError(f"{label} holds no African land.")
        return short, label, [token]
    if region.lower().startswith(("area:", "area_")):
        name = region[5:]
        f = area_file(name)
        if name not in _area_names():
            raise ValueError(f"No area {name!r}. Save its outline as a GeoJSON file in {f.parent}" + (f"; there are: {', '.join(_area_names())}." if _area_names() else "."))
        import hashlib
        token = f"area:{name}:{hashlib.sha256(f.read_bytes()).hexdigest()[:12]}"           # another outline under the same name is another region
        if not len(_own_area(token)):
            raise ValueError(f"The area {name} holds no African land.")
        return f"area_{name}", name.replace("_", " "), [token]
    if region.strip().lower().startswith("bbox:"):
        try:
            s, w, n, e = (float(x) for x in region.split(":", 1)[1].split(","))
        except ValueError:
            raise ValueError("Give a box as 'bbox:south,west,north,east', for example 'bbox:-5,33,5,42'.") from None
        if not (-90 <= s < n <= 90 and -180 <= w < e <= 180) or not c.intersects(box(w, s, e, n)).any():
            raise ValueError("The box must have south < north and west < east, and contain African land.")
        lat, lon = (lambda x: f"{abs(x):g}{'N' if x >= 0 else 'S'}"), (lambda x: f"{abs(x):g}{'E' if x >= 0 else 'W'}")
        name = f"{lat(s)}-{lat(n)}, {lon(w)}-{lon(e)}"
        return "box_" + name.replace(", ", "_"), f"Box {name}", [f"bbox:{s},{w},{n},{e}"]
    key = _norm(region)
    if key == "africa":
        return "africa", "Africa", list(c.iso3)
    key = _norm(_ALIASES.get(key, key))
    for iso, name in zip(c.iso3, c["name"]):
        if key in (_norm(iso), _norm(name)):
            return iso.lower(), name, [iso]
    for cat in groups()["categories"]:
        for g in cat["groups"]:
            if key in (_norm(g["id"]), _norm(g["name"]), _norm(g["name"].split(" - ")[0]), _norm(g["name"].split(" (")[0])):
                return g["id"], g["name"], list(g["members"])
    near = [n for n in c["name"] if key[:4] and key[:4] in _norm(n)][:5]
    raise ValueError(f"Unknown region {region!r}. Use 'Africa', a country name or ISO3 code, or a group id such as "
                     f"'sadc', 'ecowas', 'igad', 'sahel'." + (f" Did you mean {near}?" if near else ""))


@lru_cache(16)
def _weights(iso: tuple, lat: tuple, lon: tuple) -> np.ndarray:
    return overlap_weights(shapes(iso), np.array(lat), np.array(lon)).sum(axis=0, keepdims=True)


@lru_cache(64)
def _area(iso: tuple) -> float:
    return float(shapes(iso).to_crs(6933).area.sum())


def area(iso) -> float:
    """Land area of the region from its exact shape, in the unit of region_weights: the denominator for coverage, whether or not there are data."""
    return _area(tuple(iso))


def region_weights(iso, da) -> np.ndarray:
    """W[1, cell] for the union of the given countries on the grid of `da`."""
    return _weights(tuple(iso), tuple(da.latitude.values), tuple(da.longitude.values))
