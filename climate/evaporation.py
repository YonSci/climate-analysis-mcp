"""Reference evapotranspiration by the FAO-56 Penman-Monteith equation, with the FAO rules for data that are missing.

The data hold temperature and humidity, but no radiation and no wind. FAO-56 (Allen and others 1998) gives rules for this case, used here:
radiation from the daily temperature range (equation 50, factor 0.16 for inland places) and a wind of 2 m/s everywhere.
Humidity is the daily mean vapour pressure of AgERA5. The height of the land, for the air pressure, is that of ERA5.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import xarray as xr

from . import config
from .config import open_data

METHOD = 1                              # raise it when the formula or the height of the land is used in another way
INLAND, WIND = 0.16, 2.0                # factor of equation 50; m/s at 2 m height
SOLAR, STEFAN, ALBEDO = 0.0820, 4.903e-9, 0.23
FORMULAS = {"hargreaves": "Hargreaves formula", "penman_monteith": "FAO-56 Penman-Monteith formula with estimated radiation and a wind of 2 m/s"}


def elevation_file():
    return config.DATA / "africa" / "elevation.nc"


@lru_cache(2)
def _elevation(path, changed) -> xr.DataArray:
    with open_data(path, True) as f:
        return f.load()


def need_elevation():
    f = elevation_file()
    if not f.exists():
        raise ValueError("The Penman-Monteith formula needs the height of the land, which is not on this computer. Run download_data with dataset='agera5_humidity' again: it skips the years on disk and fetches this small file.")
    return f


@lru_cache(4)
def _sha(path, stamp) -> str:
    from .quality import file_sha256
    return file_sha256(path)


def elevation_sha256() -> str:
    """Checksum of the heights, which are an input of every Penman-Monteith result."""
    f = need_elevation()
    s = f.stat()
    return _sha(f, (s.st_size, s.st_mtime_ns))


def elevation(lat, lon) -> np.ndarray:
    """Height in m at cells given by two arrays of the same shape."""
    f = need_elevation()
    z = _elevation(f, f.stat().st_mtime_ns)
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    i, j = (np.abs(z[k].values[:, None] - q.ravel()[None]).argmin(0) for k, q in (("latitude", lat), ("longitude", lon)))
    if np.abs(z.latitude.values[i] - lat.ravel()).max() > 0.13 or np.abs(z.longitude.values[j] - lon.ravel()).max() > 0.13:
        raise ValueError("The height of the land is not known for these cells.")
    return z.values[i, j].reshape(lat.shape)


def sky_radiation(day, lat):
    """Radiation outside the atmosphere in MJ/m2 a day (FAO-56 equation 21). day: 1-366; lat in degrees."""
    day, lat = np.asarray(day, float), np.radians(lat)
    near, tilt = 1 + 0.033 * np.cos(2 * np.pi * day / 365), 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)
    sunset = np.arccos(np.clip(-np.tan(lat) * np.tan(tilt), -1, 1))
    return 24 * 60 / np.pi * SOLAR * near * (sunset * np.sin(lat) * np.sin(tilt) + np.cos(lat) * np.cos(tilt) * np.sin(sunset))


def penman_monteith(tmax, tmin, vapour, day, lat, height, radiation=None, wind=WIND):
    """Reference evapotranspiration in mm a day (FAO-56 equation 6). Temperatures in degC, vapour pressure in hPa, height in m; radiation in MJ/m2 a day, if measured.
    Tmin above Tmax (a few days in AgERA5) counts as no range; air can not hold more than saturation."""
    tmin = np.minimum(tmin, tmax)
    full = lambda t: 0.6108 * np.exp(17.27 * t / (t + 237.3))                       # kPa
    t, es = (tmax + tmin) / 2, (full(tmax) + full(tmin)) / 2
    ea = np.minimum(np.asarray(vapour) / 10, es)
    slope = 4098 * full(t) / (t + 237.3) ** 2
    gamma = 0.665e-3 * 101.3 * ((293 - 0.0065 * height) / 293) ** 5.26
    outside = sky_radiation(day, lat)
    clear = (0.75 + 2e-5 * height) * outside
    sun = np.minimum(INLAND * np.sqrt(tmax - tmin) * outside if radiation is None else radiation, clear)
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.clip(np.where(clear > 0, sun / clear, 0), 0.3, 1)               # the range of ASCE-EWRI 2005
    loss = STEFAN * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2 * (0.34 - 0.14 * np.sqrt(ea)) * (1.35 * share - 0.35)
    net = (1 - ALBEDO) * sun - loss
    return np.maximum((0.408 * slope * net + gamma * 900 / (t + 273) * wind * (es - ea)) / (slope + gamma * (1 + 0.34 * wind)), 0)
