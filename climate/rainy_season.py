"""Dry spells inside the rainy season, with fixed months for each region of Africa.

The months follow the usual regional calendars and were checked against the CHIRPS 1981-2010 climatology. Regions with two
rainy seasons have a main (first) and a second one. Cells where the fixed season is not a rainy season are left out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from . import regions

# name, main season, second season (None = one rainy season)
ZONES = [
    ("North Africa", (11, 12, 1, 2, 3, 4), None),
    ("Sahel and Sudan belt", (6, 7, 8, 9), None),
    ("Guinea coast", (4, 5, 6, 7), (9, 10, 11)),
    ("Ethiopian highlands", (6, 7, 8, 9), (2, 3, 4, 5)),
    ("Horn and equatorial East Africa", (3, 4, 5), (10, 11, 12)),
    ("Central Africa", (3, 4, 5), (9, 10, 11)),
    ("Southern Africa", (11, 12, 1, 2, 3), None),
    ("South-western Cape", (5, 6, 7, 8, 9), None),
]
SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
NORTH = {"MAR", "DZA", "TUN", "LBY", "EGY", "ESH"}
CENTRAL = {"GAB", "COG", "GNQ", "STP", "COD"}
SOUTH = {"AGO", "ZMB", "MWI", "MOZ", "ZWE", "BWA", "NAM", "ZAF", "LSO", "SWZ", "MDG", "COM", "MUS"}
EAST = {"KEN", "SOM", "UGA", "RWA", "BDI", "TZA", "SYC"}
COAST = {"CIV", "GHA", "TGO", "BEN", "NGA", "LBR", "CMR"}
CALENDAR = 2                 # raise this when ZONES or zone_of change, so that stored results are calculated again (2: all of the Central African Republic June-September)
LIMITS = [7, 10, 15]
MIN_SEASON_MM = 75.0         # a cell needs this much rain in the season
MIN_SHARE = {False: 1.0, True: 0.6}      # and this part of an even share of the year (main, second season)


def months_name(months) -> str:
    return f"{SHORT[months[0] - 1]}-{SHORT[months[-1] - 1]}" if months else "none"


def zone_of(iso: str, lat, lon):
    """Index in ZONES of cells of one country."""
    z = np.full(np.shape(lat), 1)                                # Sahel and Sudan belt, also Eritrea, Djibouti, South Sudan and the Central African Republic
    if iso in NORTH:
        z[:] = 0
    elif iso in COAST:
        z[lat < 8] = 2
        if iso == "CMR":
            z[lat < 4] = 5
    elif iso == "ETH":
        z[:] = 3
        z[((lat < 8) & (lon >= 38)) | ((lat < 10) & (lon >= 42))] = 4
    elif iso in EAST:
        z[:] = 4
        if iso == "TZA":
            z[lat < -5] = 6
    elif iso in CENTRAL:
        z[:] = 5
        if iso == "COD":
            z[lat < -8] = 6
    elif iso in SOUTH:
        z[:] = 6
        if iso == "ZAF":
            z[(lat < -31) & (lon < 21)] = 7
    return z


def zones(da: xr.DataArray) -> np.ndarray:
    """Zone of every cell on the grid of `da` (-1 = outside Africa); a cell belongs to the country that covers most of it."""
    c = regions.countries()
    W = regions.overlap_weights(c, da.latitude.values, da.longitude.values)
    lon, lat = np.meshgrid(da.longitude.values, da.latitude.values)
    who, out = np.where(W.sum(0) > 0, W.argmax(0), -1).reshape(lat.shape), np.full(lat.shape, -1)
    for i, iso in enumerate(c.iso3):
        q = who == i
        out[q] = zone_of(iso, lat[q], lon[q])
    return out


def spells(dry: np.ndarray) -> np.ndarray:
    """dry (day, cell) of one season -> longest dry spell, and the number of dry spells of at least 7, 10 and 15 days."""
    run = np.zeros(dry.shape[1], "int32")
    out = np.zeros((1 + len(LIMITS), dry.shape[1]), "float32")
    for d in dry:
        run = np.where(d, run + 1, 0)
        out[0] = np.maximum(out[0], run)
        for k, n in enumerate(LIMITS, 1):
            out[k] += run == n                                  # counted once, on the day the spell reaches this length
    return out


def yearly_spells(load, zone: np.ndarray, start: int, end: int, second: bool = False, progress=None) -> xr.Dataset:
    """Spell figures of every season. load(year) gives the daily rainfall (time, latitude, longitude).

    A season across the year end is labelled by the year of its last month; only complete seasons are used.
    """
    names = ["longest", *(f"spells_{n}" for n in LIMITS)]
    years = np.arange(start, end + 1)
    out = {k: np.full((len(years), *zone.shape), np.nan, "float32") for k in names}
    before, coords = None, None
    for i, y in enumerate(years):
        x = load(y)
        coords, month, v = {"latitude": x.latitude.values, "longitude": x.longitude.values}, x.time.dt.month.values, x.values
        for z, (_, *season) in enumerate(ZONES):
            months = season[second]
            cells = zone == z
            if months is None or not cells.any():
                continue
            late = [m for m in months if m > months[-1]]        # months in the year before
            now = [m for m in months if m <= months[-1]]
            if late and before is None:
                continue
            parts = [before[0][np.isin(before[1], late)][:, cells]] if late else []
            p = np.concatenate([*parts, v[np.isin(month, now)][:, cells]])
            r = np.where(np.isfinite(p).all(0), spells(p < 1.0), np.nan)
            for k, name in enumerate(names):
                out[name][i][cells] = r[k]
        q = month >= 9
        before = v[q].copy(), month[q]
        if progress:
            progress(i + 1, len(years))
    return xr.Dataset({k: (("year", "latitude", "longitude"), a) for k, a in out.items()}, coords={"year": years, **coords})


def usable(rain, share, months, second: bool = False) -> np.ndarray:
    """Cells where the fixed months really are a rainy season."""
    with np.errstate(invalid="ignore"):
        return (rain >= MIN_SEASON_MM) & (share >= MIN_SHARE[second] * 100 * months / 12)


def season_rain(monthly: xr.DataArray, zone: np.ndarray, second: bool = False):
    """Mean season rainfall and its share of the year, from the mean monthly rainfall (month, latitude, longitude)."""
    v = monthly.transpose("month", "latitude", "longitude").values
    rain, n = np.full(zone.shape, np.nan), np.full(zone.shape, np.nan)
    for z, (_, *season) in enumerate(ZONES):
        if season[second]:
            c = zone == z
            rain[c], n[c] = v[np.array(season[second]) - 1][:, c].sum(0), len(season[second])
    with np.errstate(invalid="ignore", divide="ignore"):
        return rain, 100 * rain / v.sum(0), n
