"""The usual start and end of the rainy seasons in every cell, from the mean year of the baseline and without fixed months."""
from __future__ import annotations

import numpy as np
import xarray as xr

from . import analysis, onset, quality, rainy_season, regions
from .config import ARID_MM, BASE, BASE_TAG, OUTPUTS, open_data, year_file

METHOD = 1                      # raise it when onset.usual_seasons or this file changes the results
CLOSE = 0.8                     # below this the dates of a zone lie so far apart (a standard deviation of about 40 days) that their mean says nothing
UNITS = {"onset": "day of the year", "cessation": "day of the year", "length": "days", "share": "% of annual rainfall"}
r = analysis.r


def fields(region) -> xr.Dataset:
    """The stored result for these years and this method, or a new one."""
    rid, _, _ = regions.resolve(region)
    a, b = BASE
    path, sig = OUTPUTS / "rainy_season" / rid / f"usual_seasons{BASE_TAG}.nc", analysis.signature(["pr"], a, b, **_settings(rid))
    if not (path.exists() and analysis._is_current(path, sig)):
        path = usual_seasons(region)["grid_file"]
    with open_data(path) as f:
        return f.load()


def _settings(rid) -> dict:
    return dict(analysis="usual rainy seasons", region=rid, smoothing_days=onset.SMOOTH, method=METHOD)


def usual_seasons(region="Africa", progress=None) -> dict:
    a, b = BASE
    analysis.need(["pr"], a, b)
    quality.require(["pr"], a, b)
    rid, label, iso = regions.resolve(region)
    clim = xr.concat([analysis._monthly("pr", y) for y in range(a, b + 1)], "y").mean("y")
    m, sy, sx = analysis._box(regions.region_weights(iso, clim), clim)
    clim = clim.isel(latitude=sy, longitude=sx)
    land = m[sy, sx] & clim.notnull().all("month").values
    ok = land & (clim.sum("month").values >= ARID_MM)
    if not ok.any():
        raise ValueError(f"{label} has no land with {ARID_MM:.0f} mm of rain a year or more.")
    at, total, years = np.nonzero(ok.ravel())[0], 0, range(a, b + 1)
    for i, y in enumerate(years, 1):
        with open_data(year_file("pr", y), True) as f:
            x = f.isel(latitude=sy, longitude=sx).load()
        x = x.isel(time=~((x.time.dt.month == 2) & (x.time.dt.day == 29)).values)
        total = total + x.values.reshape(365, -1)[:, at].astype("float64")
        if progress:
            progress(i, len(years) + 1)
    z = onset.usual_seasons(total / len(years))
    ds = xr.Dataset(coords={k: clim[k] for k in ("latitude", "longitude")})
    for k, v in z.items():
        g = np.full(ok.size, np.nan, "float32")
        g[at] = v
        ds[k] = (("latitude", "longitude"), g.reshape(ok.shape), {"units": UNITS.get(k.removeprefix("second_"), "1"), "period": f"{a}-{b}"})
    ds = analysis.with_reasons(ds, land, ARID=~ok)
    ds.attrs = {"region": label, "variable": "usual_season", "season": "annual", "baseline": f"{a}-{b}", "days": "counted from 1 January = 0 in a year of 365 days",
                **analysis.provenance(["pr"], a, b, **_settings(rid))}
    path = analysis.save(ds, OUTPUTS / "rainy_season" / rid / f"usual_seasons{BASE_TAG}.nc")
    w, zone, rows = regions.region_weights(iso, clim).reshape(ok.shape), np.where(ok, rainy_season.zones(clim), -1), {}

    centre = [(ds[h + "onset"].values + ds[h + "length"].values / 2) % 365 for h in ("", "second_")]
    swap = centre[1] < centre[0]                            # the other season comes first in the calendar year

    def about(q, which=None):
        """which: None = the one season, 0 or 1 = the first or second season of the calendar year."""
        v = {k: ds[k].values if which is None else np.where(swap == (which == 0), ds["second_" + k].values, ds[k].values) for k in UNITS}

        def mid(k):
            day, close = onset.middle_day(v[k][q], w[q])
            return onset.day_name(day) if close >= CLOSE else "differs too much inside the zone"
        mean = lambda k: r(float((v[k][q] * w[q]).sum() / w[q].sum()), 0)
        return {"start": mid("onset"), "end": mid("cessation"), "length_days": mean("length"), "share_of_rain_pct": mean("share")}
    for i, known in enumerate(rainy_season.ZONES):
        q = zone == i
        if not w[q].sum() > 0:
            continue
        one, two = q & (ds.seasons.values == 1), q & (ds.seasons.values == 2)
        row = {"land_with_two_seasons_pct": r(float(100 * w[two].sum() / w[q].sum()), 1)}
        if w[one].sum() > 0.05 * w[q].sum():
            row["where_one_season"] = about(one)
        if w[two].sum() > 0.05 * w[q].sum():
            row |= {"where_two_first_of_the_year": about(two, 0), "where_two_second_of_the_year": about(two, 1)}
        rows[known[0]] = row | {"fixed_months_of_the_other_tools": " and ".join(rainy_season.months_name(s) for s in known[1:] if s)}
    if progress:
        progress(len(years) + 1, len(years) + 1)
    return {"region": label, "period": f"{a}-{b}", "zones": rows, "area_included_pct_of_region": analysis.coverage(w, ok, iso), "grid_file": path, "provenance": analysis._origin(path), "map_variables": list(ds.data_vars),
            "note": "Season of the mean year (Liebmann and Marengo 2001): it begins when days become wetter than the mean day of the year and ends when they become drier. A cell has two seasons where the half-yearly wave of its mean year is stronger than the yearly one. "
                    "onset, cessation, length and share describe the season with more rain, second_* the other one. Dates of a zone are means on the circle of the year.",
            "caution": "These are dates of the average year, not of a single year, and not sowing dates. The method finds a season everywhere, also where it rains all year: look at length and share there. dates='yearly' gives yearly dates, false starts and trends."}
