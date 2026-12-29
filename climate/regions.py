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

from .config import BOUNDARIES, REFERENCE, RES


@lru_cache(1)
def countries() -> gpd.GeoDataFrame:
    return gpd.read_file(BOUNDARIES / "countries.geojson")[["iso3", "name", "geometry"]]


@lru_cache(1)
def groups() -> dict:
    return yaml.safe_load((REFERENCE / "country_groups.yaml").read_text(encoding="utf-8"))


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
    in a box 'bbox:south,west,north,east' in degrees."""
    c = countries()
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
    c = countries()
    if iso[0].startswith("bbox:"):
        s, w, n, e = (float(x) for x in iso[0][5:].split(","))
        part = c.clip(box(w, s, e, n), keep_geom_type=True).reset_index(drop=True)
        return overlap_weights(part, np.array(lat), np.array(lon)).sum(axis=0, keepdims=True)
    return overlap_weights(c[c.iso3.isin(iso)].reset_index(drop=True), np.array(lat), np.array(lon)).sum(axis=0, keepdims=True)


@lru_cache(64)
def _area(iso: tuple) -> float:
    c = countries()
    if iso[0].startswith("bbox:"):
        s, w, n, e = (float(x) for x in iso[0][5:].split(","))
        part = c.clip(box(w, s, e, n), keep_geom_type=True)
    else:
        part = c[c.iso3.isin(iso)]
    return float(part.to_crs(6933).area.sum())


def area(iso) -> float:
    """Land area of the region from its exact shape, in the unit of region_weights: the denominator for coverage, whether or not there are data."""
    return _area(tuple(iso))


def region_weights(iso, da) -> np.ndarray:
    """W[1, cell] for the union of the given countries on the grid of `da`."""
    return _weights(tuple(iso), tuple(da.latitude.values), tuple(da.longitude.values))
