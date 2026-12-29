"""PNG maps of result files: Africa Albers equal-area projection, UN boundary styles and disclaimer."""
from __future__ import annotations

import re
import textwrap
from datetime import date
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely.geometry import LineString, Polygon

from . import __version__, drought, names as naming, rainy_season, regions
from .config import ARID_MM, BASELINE, BOUNDARIES, DISCLAIMER, NOT_MAPPED, OUTPUTS, SEASON_MM

ALBERS = "ESRI:102022"      # Africa Albers Equal Area Conic
BLUE = ["#eaf2fb", "#c3daf3", "#93bce6", "#5d98d3", "#3072b3", "#174a7c", "#0b2747"]
ORANGE = ["#fdeee3", "#f9cfb0", "#f1a676", "#dd7a42", "#b45320", "#75330f", "#431a05"]
DRY = ["#fffbe0", "#fdeaa0", "#f9c85c", "#ec9a35", "#c96f20", "#8f4715", "#4f250c"]      # yellow - brown
WET = ["#6e380b", "#a9692b", "#d9ab6d", "#f0ddc0", "#e9e9e6", "#c5e3df", "#79bdb6", "#2f8a81", "#0a4f48"]
DRIER = WET[::-1]
HOT = ["#1c5a9c", "#6a9fd4", "#bdd5ec", "#e9e9e6", "#f3c0ae", "#d9745b", "#9e2a1c"]
BASE = f"{BASELINE[0][:4]}-{BASELINE[1][:4]}"
ARID = f"mean annual rainfall below {ARID_MM:.0f} mm"
ARID_SEASON = f"mean rainfall below {ARID_MM:.0f} mm a year or {SEASON_MM:.0f} mm in the season"
DRY_SEASON = f"dry season in these months, or mean annual rainfall below {ARID_MM:.0f} mm"
CHIRPS = "Rainfall: CHIRPS v3.0 final, daily RNL product, 0.25° (doi:10.15780/G2JQ0P)."
ERA5 = "Temperature: ERA5 monthly means, 0.25° (doi:10.24381/cds.f17050d7)."
AGERA5 = "Temperature: AgERA5 v2.0, averaged to 0.25° (doi:10.24381/cds.6c68c9bb)."
SPLIT = " Daily amounts are 5-day totals split with ERA5 timing."

# title, what one value means, class limits, colours, reason for cells without a value
INDEX = {
    "CDDcal": ("Longest dry spell within the calendar year", "Days in a row with less than 1 mm; spells are split at 31 December",
            [10, 20, 30, 45, 60, 90, 120, 180, 240, 300], DRY, None),
    "CDD": ("Longest dry spell (CDD)", "Days in a row with less than 1 mm; spells continue across 31 December",
                [10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 365], DRY, None),
    "PRCPTOT": ("Annual rainfall on wet days (PRCPTOT)", "Rainfall accumulated on days with at least 1 mm",
                [50, 100, 250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000], BLUE, None),
    "R95pTOT": ("Share of annual wet-day rainfall from very wet days (R95pTOT)", f"Very wet: above the 95th percentile of wet days in {BASE}",
                [5, 10, 15, 20, 25, 30, 35, 40, 50], BLUE, f"fewer than 100 wet days in {BASE}"),
    "R95p": ("Rain falling on very wet days (R95p)", f"Very wet: above the 95th percentile of wet days in {BASE}",
             [10, 25, 50, 100, 150, 200, 300, 400, 600, 800], BLUE, f"fewer than 100 wet days in {BASE}"),
    "Rx5day": ("Wettest five days of the year (Rx5day)", "Largest rainfall total over any 5 days in a row",
               [10, 25, 50, 75, 100, 125, 150, 200, 250, 300], BLUE, None),
    "R1mm": ("Wet days (R1mm)", "Number of days with at least 1 mm", [5, 10, 25, 50, 75, 100, 125, 150, 200, 250], BLUE, None),
    "R20mm": ("Very heavy rain days (R20mm)", "Number of days with at least 20 mm", [1, 2, 5, 10, 15, 20, 30, 40, 60], BLUE, None),
    "SDII": ("Mean rainfall per wet day (SDII)", "Annual rainfall on days with at least 1 mm, divided by the number of these days", [2, 4, 6, 8, 10, 12, 14, 16, 20], BLUE, None),
    "SPI12": ("12-month rainfall anomaly (SPI-12, January-December)", f"Relative to {BASE}", None, WET, ARID),
    "SPEI12": ("12-month water balance anomaly (SPEI-12, January-December)", f"Relative to {BASE}", None, WET, ARID),
    "TXx": ("Hottest day of the year (TXx)", "Highest daily maximum temperature", [20, 25, 27.5, 30, 32.5, 35, 37.5, 40, 42.5, 45, 47.5], ORANGE, None),
    "TXge35": ("Very hot days", "Days with a maximum temperature of 35 °C or more", [1, 10, 30, 60, 90, 120, 150, 180, 240, 300], ORANGE, None),
    "WSDI": ("Days in warm spells (WSDI)", f"At least 6 days in a row above the 90th percentile of {BASE}", [5, 10, 15, 20, 30, 40, 60, 80, 120], ORANGE, None),
}
SHARE = [0.5, 2, 5, 10, 15, 20, 25, 30, 40, 50, 60]                    # the first class holds cells without any such month (1 of 180 months = 0.56 %)
YEARS = ["#eaf2fb", "#93bce6", "#3072b3", "#0b2747"]
SPELL = {   # title, what a value means, classes, classes of the change
    "longest": ("Longest dry spell in the rainy season", "days in a row with less than 1 mm", [5, 7, 10, 12, 15, 20, 25, 30, 40, 60], [-10, -5, -3, -1, 1, 3, 5, 10]),
    "spells_7": ("Dry spells of 7 days or more in the rainy season", "number per season", [0.5, 1, 1.5, 2, 3, 4, 5, 6], [-1.5, -1, -0.5, -0.2, 0.2, 0.5, 1, 1.5]),
    "spells_10": ("Dry spells of 10 days or more in the rainy season", "number per season", [0.1, 0.25, 0.5, 1, 1.5, 2, 3, 4], [-1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1]),
    "spells_15": ("Dry spells of 15 days or more in the rainy season", "number per season", [0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3], [-1, -0.5, -0.25, -0.1, 0.1, 0.25, 0.5, 1]),
    "seasons_with_15": ("Rainy seasons with a dry spell of 15 days or more", "share of seasons", [5, 10, 20, 30, 40, 50, 60, 70, 80, 90], [-40, -20, -10, -5, 5, 10, 20, 40]),
}
DROUGHT = {
    "pct_months_le_1": (SHARE, DRY), "pct_months_le_1_5": (SHARE, DRY), "pct_months_le_2": (SHARE, DRY),       # one scale, so the maps can be compared
    "change_pct_months_le_1": ([-30, -20, -10, -5, 5, 10, 20, 30], DRIER),
    "minimum": ([-3, -2.5, -2, -1.5, -1], DRY[::-1]), "longest_event_minimum": ([-3, -2.5, -2, -1.5, -1], DRY[::-1]),
    "longest_event_mean": ([-2, -1.75, -1.5, -1.25, -1, -0.75], DRY[::-1]), "minimum_year": (None, YEARS),
    "longest_drought": ([0.5, 3, 6, 9, 12, 18, 24, 36, 48, 60], DRY), "longest_event": ([0.5, 6, 12, 18, 24, 36, 48, 60, 84, 120], DRY),
    "max_severity": ([0.5, 10, 20, 30, 40, 50, 75, 100, 150], DRY),
    "events": ([0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], DRY), "mean": (None, WET), "latest": (None, WET)}
EVENTS_SHORT = [0.5, 3.5, 6.5, 9.5, 12.5, 15.5, 18.5]                    # below 12 months there are many more events
SEASON = {"annual": "annual", "MAM": "March-May", "JJAS": "June-September", "FMAM": "February-May", "ONDJ": "October-January", "OND": "October-December", "DJF": "December-February"}
SPI_CLASS = [-2, -1.5, -1, 1, 1.5, 2]                                  # usual drought and wetness classes, one year or month
SPI_MEAN = [-1.25, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1.25]          # averages over years are much closer to zero
TREND = [-60, -40, -20, -10, -5, 5, 10, 20, 40, 60]                    # one scale for all seasons, so the maps can be compared
TREND_PCT = [-20, -15, -10, -5, -2, 2, 5, 10, 15, 20]
TEMP = {"tmax": [10, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42], "tmin": [-3, 0, 3, 6, 9, 12, 15, 18, 21, 24, 27],
        "tmean": [3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33]}      # the same for all seasons
TEMP_STD = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.25, 1.5]
TEMP_CHANGE = [-1.5, -1.25, -1, -0.75, -0.5, -0.25, 0.25, 0.5, 0.75, 1, 1.25, 1.5]
TEMP_TREND = [-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
TOTAL = [50, 100, 250, 500, 750, 1000, 1250, 1500, 2000, 2500, 3000]
SEASON_TOTAL = [10, 25, 50, 100, 150, 200, 300, 400, 500, 750, 1000, 1500]
LIMIT = {"pct_months_le_1": "-1 or lower (moderate drought or worse)", "pct_months_le_1_5": "-1.5 or lower (severe drought or worse)", "pct_months_le_2": "-2 or lower (extreme drought)"}


def _auto(v, diverging, n=8):
    from matplotlib.ticker import MaxNLocator
    if diverging:
        top = float(np.nanquantile(np.abs(v), 0.97)) or 1.0
        t = MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]).tick_values(0, top)
        return (t[1] - t[0]) * np.array([-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5])
    lo, hi = (float(q) for q in np.nanquantile(v, [0.03, 0.97]))
    hi = hi if hi > lo else lo + 1
    t = MaxNLocator(n, steps=[1, 2, 2.5, 5, 10]).tick_values(lo, hi)
    t = t[(t > lo) & (t < hi)]
    return t if len(t) >= 2 else np.linspace(lo, hi, n)


def class_limits(v, lev, ramp, variable: str) -> list:
    """Class limits of a map. Fixed classes keep maps comparable; a small region that would show only a few of them gets its own.
    A class includes its lower limit."""
    if variable == "zone":
        return list(np.arange(0.5, len(rainy_season.ZONES) - 1))
    if lev is None or variable != "minimum_year" and len(np.unique(np.digitize(v[np.isfinite(v)], lev))) < min(4, len(lev)):
        return list(_auto(v, ramp in (WET, DRIER, HOT)))
    return list(lev)


def _style(ds, da, variable, years):
    """Title, subtitle, class limits (None = from the data), colours, reason for hatching, data source."""
    subject, season = ds.attrs.get("variable", variable), ds.attrs.get("season", "annual")
    region = ds.attrs.get("region", da.attrs.get("region", ""))
    source = CHIRPS
    if variable in INDEX:
        name, sub, lev, ramp, why = INDEX[variable]
        y0, y1 = years
        if variable in ("SPI12", "SPEI12"):
            lev = SPI_CLASS if y0 == y1 else SPI_MEAN
            short = "SPI-12" if variable == "SPI12" else "SPEI-12"
            name = f"{short} for January-December {y0}" if y0 == y1 else f"Mean December {short}, {y0}-{y1}"
            sub = ("January-December rainfall" if variable == "SPI12" else "January-December rainfall minus potential evapotranspiration") + f", standardised against {BASE}"
        when = f"{y0}" if y0 == y1 else f"Mean of the yearly values, {y0}-{y1}"
        if variable in ("TXx", "TXge35", "WSDI"):
            source = AGERA5
        elif variable == "SPEI12":
            source += " " + AGERA5 + " Evaporation: Hargreaves formula. Values are limited to -3 to 3."
        elif variable not in ("SPI12", "PRCPTOT"):
            source += SPLIT
        return f"{region}: {name}", sub if variable in ("SPI12", "SPEI12") else f"{sub}. {when}", lev, ramp, why, source
    n = drought.scale_of(subject)
    if n and variable == subject:                   # one month of every year
        y0, y1 = years
        months = drought.window(n, ds.attrs["month"])
        name = f"SPI-{n} for {months} {y0}" if y0 == y1 else f"Mean SPI-{n} for {months}, {y0}-{y1}"
        return f"{region}: {name}", f"Rainfall of the {'month' if n == 1 else f'{n} months'}, standardised against {BASE}", SPI_CLASS if y0 == y1 else SPI_MEAN, WET, DRY_SEASON if n < 12 else ARID, source
    if n:
        short = f"SPI-{n}"
        lev, ramp = DROUGHT[variable]
        lev = lev or (SPI_CLASS if variable == "latest" else SPI_MEAN)
        name, sub = da.attrs["long_name"], f"{season}, all months. {short} relative to {BASE}"
        if variable in LIMIT:
            name, sub = name, f"Share of months with {short} of {LIMIT[variable]}, {season}"
        elif variable == "change_pct_months_le_1":
            name, sub = "Change in the share of months in drought", f"Months with {short} of {LIMIT['pct_months_le_1']}, {season} compared with {BASE}"
            source += f" The baseline has {361 - n} months, because the first {n}-month total ends in {drought.MONTHS[(n - 1) % 12]} {1981 + (n - 1) // 12}." if n >= 12 else " Months in the dry season do not count."
        elif variable == "events":
            lev = EVENTS_SHORT if n < 12 else lev
            sub = f"{season}. An event is an unbroken spell of {short} below 0 that reaches -1"
        elif variable in ("longest_event", "max_severity", "longest_event_mean", "longest_event_minimum"):
            what = {"longest_event": f"First to last month with {short} below 0", "max_severity": f"Sum of {short} below 0, sign reversed"}.get(variable, f"{short} during the event")
            sub = f"{what}, in events that reach -1 in {season}"
        elif variable in ("minimum", "minimum_year"):
            sub = f"{season}. {short} relative to {BASE}" + ("; 30 years can not grade values below -3" if variable == "minimum" else "")
            lev = [2013, 2015, 2017, 2019, 2021, 2023] if variable == "minimum_year" else lev
        elif variable == "longest_drought":
            sub = f"{season}. Shorter than the drought event, which also includes months between -1 and 0"
        elif variable == "latest":
            sub = f"Relative to {BASE}"
        return f"{region}: {name}", sub, lev, ramp, DRY_SEASON if n < 12 and variable == "latest" else ARID, source
    if subject == "dry_spells":
        order = {"main": "main rainy season", "second": "second rainy season"}[season]
        why = f"no {order}, or less than {rainy_season.MIN_SEASON_MM:.0f} mm in it"
        if variable == "zone":
            return f"{region}: Fixed months of the {order}", "Dry spells are counted in these months", None, BLUE, why, source
        if variable == "longest_slope_per_decade":
            return f"{region}: Trend in the longest dry spell", f"Sen's slope {da.attrs['period']}, {order}", [-5, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 5], DRIER, why, source + SPLIT
        change = variable.endswith("_change")
        name, what, lev, dlev = SPELL[variable.removesuffix("_change")]
        when = da.attrs["period"].replace("_vs_", " compared with ")
        return (f"{region}: {'Change: ' + name[0].lower() + name[1:] if change else name}", f"{what[0].upper()}{what[1:]}, {order} (fixed months per region), {when}",
                dlev if change else lev, DRIER if change else DRY, why, source + SPLIT)
    rain = subject == "rainfall"
    base = ds.attrs.get("baseline", BASE)
    what = "rainfall" if rain else {"tmax": "mean daily maximum temperature", "tmin": "mean daily minimum temperature", "tmean": "mean temperature"}.get(subject, subject)
    if not rain:
        source = ERA5 if subject == "tmean" else AGERA5
    s = SEASON.get(season, season)
    total = (TOTAL if season == "annual" else SEASON_TOTAL) if rain else TEMP.get(subject)
    against = str(da.attrs.get("long_name", "")).replace(" minus ", " compared with ")
    name, sub, lev, ramp = {
        "mean": (f"{s[0].upper()}{s[1:]} {what}", f"Mean {ds.attrs.get('baseline_years_used', base)}", total, BLUE if rain else ORANGE),
        "mean_recent": (f"{s[0].upper()}{s[1:]} {what}", str(da.attrs.get("long_name", "")), total, BLUE if rain else ORANGE),
        "cv_change": (f"Change in the year-to-year variability of {s} {what}", f"Coefficient of variation, {against}", [-15, -10, -5, -2, 2, 5, 10, 15], HOT),
        "slope_pct_per_decade": (f"Relative trend in {s} {what}", str(da.attrs.get("long_name", "")), TREND_PCT, WET),
        "std": (f"Year-to-year variation of {s} {what}", f"Standard deviation, {base}", None if rain else TEMP_STD, BLUE if rain else ORANGE),
        "cv": (f"Year-to-year variability of {s} {what}", f"Coefficient of variation, {base}", [10, 15, 20, 25, 30, 40, 50, 60, 80, 100], ORANGE),
        "change": (f"Change in {s} {what}", against, [-200, -100, -50, -25, 25, 50, 100, 200] if rain else TEMP_CHANGE, WET if rain else HOT),
        "change_pct": (f"Relative change in {s} {what}", against, [-30, -20, -10, -5, 5, 10, 20, 30], WET),
        "slope_per_decade": (f"Trend in {s} {what}", str(da.attrs.get("long_name", "Sen's slope")), TREND if rain else TEMP_TREND, WET if rain else HOT),
    }[variable]
    return f"{region}: {name}", sub, lev, ramp, ((ARID if season == "annual" else ARID_SEASON) if variable in ("cv", "change_pct", "cv_change", "slope_pct_per_decade") else None), source


def _edges(c):
    d = np.diff(c).mean()
    return np.append(c - d / 2, c[-1] + d / 2)


def _file_name(p, ds, da, variable, years) -> str:
    """Name in the publication collection: region, subject and the period shown (not the period of the data archive)."""
    if years:
        what, when = variable, f"{years[0]}" if years[0] == years[1] else f"mean_{years[0]}-{years[1]}"
        what += f"_{drought.MONTHS[ds.attrs['month'] - 1]}" if ds.attrs.get("month") else ""
        what += "".join(re.findall(r"_(?:from|wet)[\d-]+", p.stem))
    elif drought.scale_of(ds.attrs.get("variable")):
        what, when = f"{ds.attrs['variable']}_{variable}", ds.attrs["season"]
        if variable == "latest":
            what, when = f"{ds.attrs['variable']}_December", ds.attrs["season"][-4:]
    else:
        what = f"{ds.attrs.get('variable', p.stem)}_{ds.attrs.get('season', '')}{''.join(re.findall(r'_from[0-9]+', p.stem))}_{variable}"
        what += "_original" if p.stem.endswith("_original") and variable.startswith("slope") else ""
        when = da.attrs.get("period") or ds.attrs.get("baseline", "")
    return f"{p.parent.name}_{what}_{when}"


ISLANDS = {"Cabo Verde": (-25.6, 14.6, -22.4, 17.4), "São Tomé and Príncipe": (6.2, -0.3, 7.7, 1.9), "Comoros": (43.0, -12.6, 44.7, -11.2),
           "Seychelles": (55.1, -5.0, 56.1, -4.1), "Mauritius": (57.1, -20.7, 58.0, -19.8)}


def _islands(ax, X, Y, v, cmap, norm, coast, to_xy):
    """Enlarged small island states in the empty Atlantic corner."""
    spots = [(0.012, 0.325), (0.135, 0.325), (0.258, 0.325), (0.074, 0.165), (0.197, 0.165)]
    for (name, (w, s, e, n)), (x, y) in zip(ISLANDS.items(), spots):
        a = ax.inset_axes([x, y, 0.115, 0.115], zorder=5)
        a.set_facecolor("#f6f8fa")
        cx, cy = to_xy([w, e, w, e], [s, s, n, n])
        mx, my, half = (min(cx) + max(cx)) / 2, (min(cy) + max(cy)) / 2, max(max(cx) - min(cx), max(cy) - min(cy)) / 2
        a.pcolormesh(X, Y, np.ma.masked_invalid(v), cmap=cmap, norm=norm, shading="flat", rasterized=True)
        coast.boundary.plot(ax=a, color="#6b6b68", lw=0.7)
        a.set(xlim=(mx - half, mx + half), ylim=(my - half, my + half), xticks=[], yticks=[], xlabel="", ylabel="")
        a.set_aspect("equal")
        a.set_title(name.replace(" and ", "\nand "), fontsize=6.5, color="#4a4a46", pad=2)
        for q in a.spines.values():
            q.set(color="#a9a8a2", lw=0.5)


def region_of(ds, da, p) -> str:
    return ds.attrs.get("region") or da.attrs.get("region") or p.parent.name


def _publication(path, variable, start_year, end_year, work=None) -> dict:
    from . import publication
    p = Path(path).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or p.suffix != ".nc" or not p.exists():
        raise ValueError(f"No such result file. Give the path of a .nc file under {OUTPUTS}.")
    with xr.open_dataset(p) as f:
        names = [v for v in f.data_vars if v not in NOT_MAPPED]
        variable = variable or names[0]
        t = f.time.dt.year.values if "time" in f.dims else None
        if variable in names:
            attrs, region, period = dict(f.attrs), region_of(f, f[variable], p), f[variable].attrs.get("period")
    if variable not in names:
        raise ValueError(f"{variable!r} is not in this file. Use one of {names}.")
    if t is None and (start_year or end_year):
        raise ValueError("This file holds results for fixed periods, so years can not be chosen here. Run the analysis for the years you need.")
    years = None if t is None else (max(start_year or int(t[0]), int(t[0])), min(end_year or int(t[-1]), int(t[-1])))
    if years and years[0] > years[1]:
        raise ValueError("No data in these years.")
    folder = OUTPUTS / "maps" / naming.work_folder(work, region)
    r = publication.export(p, variable, years, folder, name=naming.map_name(p.stem, attrs, region, variable, years, period) + "_publication")
    return {"folder": str(folder), "map": r["png"], **{k: r[k] for k in ("pdf", "webp", "captions", "metadata")}, "variable": variable, "style": "publication"}


def make_map(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, pdf: bool = False,
             style: str = "standard", work: str | None = None) -> dict:
    """Map one variable. Annual index files are averaged over start_year..end_year (default: all years).
    All maps with the same work (a short name) go to one folder, outputs/maps/DATE_WORK/. style='publication' makes the print version of climate/publication.py (all of Africa only)."""
    if style == "publication":
        return _publication(path, variable, start_year, end_year, work)
    if style != "standard":
        raise ValueError("style must be 'standard' or 'publication'.")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.patheffects import withStroke
    from pyproj import Transformer
    p = Path(path).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or p.suffix != ".nc" or not p.exists():
        raise ValueError(f"No such result file. Give the path of a .nc file under {OUTPUTS}.")
    with xr.open_dataset(p) as f:
        ds = f.load()
    names = [v for v in ds.data_vars if v not in NOT_MAPPED]
    variable = variable or names[0]
    if variable not in names:
        raise ValueError(f"{variable!r} is not in this file. Use one of {names}.")
    da, years = ds[variable], None
    if "time" not in da.dims and (start_year or end_year):
        raise ValueError("This file holds results for fixed periods, so years can not be chosen here. Run the analysis for the years you need.")
    if "time" in da.dims:
        attrs, da = da.attrs, da.sel(time=slice(str(start_year) if start_year else None, str(end_year) if end_year else None))
        if not da.sizes["time"]:
            raise ValueError("No data in these years.")
        years = int(da.time.dt.year[0]), int(da.time.dt.year[-1])
        da = da.mean("time").assign_attrs(attrs)
    v = da.values
    if not np.isfinite(v).any():
        raise ValueError("The map would be empty: no valid cells.")
    title, sub, lev, ramp, why, source = _style(ds, da, variable, years)
    div = ramp in (WET, DRIER, HOT)
    zones = variable == "zone"
    lev = class_limits(v, lev, ramp, variable)
    n = len(lev) + 1
    cols = [LinearSegmentedColormap.from_list("r", ramp)(x) for x in np.linspace(0, 1, n)]
    if zones:
        cols = ["#8c6bb1", "#e0a030", "#238b45", "#d6604d", "#9ecae1", "#1b5e8c", "#a6c85a", "#5a5a5a"]
    cmap = ListedColormap(cols[1:-1], "m").with_extremes(under=cols[0], over=cols[-1])

    lat, lon = da.latitude.values, da.longitude.values
    to_xy = Transformer.from_crs(4326, ALBERS, always_xy=True).transform
    X, Y = to_xy(*np.meshgrid(_edges(lon), _edges(lat)))
    shown = np.isfinite(v)
    rows, colsx = np.nonzero(shown.any(1))[0], np.nonzero(shown.any(0))[0]
    africa = p.parent.name == "africa"
    c, und = regions.countries(), gpd.read_file(BOUNDARIES / "undetermined.geojson")
    # Coast = outer rings of the merged land. Closing hairline gaps first keeps shared borders out of it:
    # borders are only drawn from the UN line data, in the UN style.
    merged = gpd.GeoSeries([*c.geometry, *und.geometry], crs=4326).to_crs(ALBERS).buffer(2000).union_all().buffer(-2000)
    coast = gpd.GeoSeries([Polygon(g.exterior) for g in getattr(merged, "geoms", [merged])], crs=ALBERS)
    if africa:
        x0, y0, x1, y1 = coast[coast.area > 5e11].total_bounds       # mainland and Madagascar, plus the nearer islands
        x0, x1 = x0 - 9e5, x1 + 7e5
    else:
        i, j = slice(rows[0], rows[-1] + 2), slice(colsx[0], colsx[-1] + 2)
        x0, x1, y0, y1 = X[i, j].min(), X[i, j].max(), Y[i, j].min(), Y[i, j].max()
    pad = 0.025 * max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = x0 - pad, x1 + pad, y0 - pad, y1 + pad
    h = 7.4
    fig, ax = plt.subplots(figsize=(min(max(h * (x1 - x0) / (y1 - y0), 5.6), 11) + 1.5, h + 1.3), dpi=170, layout="constrained")
    ax.set_facecolor("#f6f8fa")
    coast.plot(ax=ax, facecolor="#ffffff", edgecolor="#bdbcb6", hatch="////" if why else None, lw=0, zorder=0)
    im = ax.pcolormesh(X, Y, np.ma.masked_invalid(v), cmap=cmap, norm=(norm := BoundaryNorm(lev, cmap.N)), shading="flat", zorder=1, rasterized=True)
    halo = [withStroke(linewidth=1.7, foreground="#ffffff", alpha=0.65)]          # keeps borders visible on dark colours
    key = []
    test = "cv_change_significant" if variable == "cv_change" else "significant"
    if variable in ("slope_per_decade", "slope_pct_per_decade", "cv_change", "longest_slope_per_decade"):
        fdr = test in ds
        sig = ds[test].values == 1 if fdr else ds.p_value.values < 0.05
        untested = shown & (ds[test].values == -1) if fdr else np.zeros(v.shape, bool)
        if untested.any():
            cx, cy = to_xy(*np.meshgrid(lon, lat))
            q = ax.contourf(cx, cy, untested.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=1.5)
            q.set_edgecolor("#a3a29c"); q.set_linewidth(0)
            key.append(Patch(facecolor="#e9e9e6", edgecolor="#a3a29c", hatch="////", lw=0.4, label="Not tested: " + (ARID if ds.attrs.get("season") == "annual" else ARID_SEASON if variable != "longest_slope_per_decade" else "no trend value")))
        step = max(1, round(len(rows) / 75)) if sig.sum() > 400 else 1            # mark every cell when there are few
        at = np.argwhere(sig)
        at = at[(at[:, 0] % step == 0) & (at[:, 1] % step == 0)]
        ax.scatter(*to_xy(lon[at[:, 1]], lat[at[:, 0]]), s=2.6 if africa else 6, c="#1a1a19", lw=0, zorder=2)
        key.append(Line2D([], [], ls="", marker="o" if sig.any() else "", ms=3, color="#1a1a19", label=("No cell with a s" if not sig.any() else "S") + ("ignificant change" if variable == "cv_change" else "ignificant trend") + (" (false discovery rate 10%)" if fdr else " (p < 0.05)") + (f", 1 cell in {step * step} marked" if step > 1 else "")))
    lakes = gpd.read_file(BOUNDARIES / "lakes.geojson").to_crs(ALBERS)
    lakes = lakes[lakes.representative_point().within(coast.union_all())]
    lakes.boundary.plot(ax=ax, color="#1f5fa8", lw=0.7, zorder=3, path_effects=halo)
    coast.boundary.plot(ax=ax, color="#6b6b68", lw=0.7, zorder=3)
    lines = gpd.read_file(BOUNDARIES / "boundary_lines.geojson").to_crs(ALBERS)
    lines = lines[lines.geometry.interpolate(0.5, normalized=True).within(coast.buffer(10000).union_all())]      # Africa only
    for kind, ls in (("international", "-"), ("undetermined", (0, (2, 2))), ("special", (0, (4, 2, 1, 2)))):
        for g in lines[lines.boundary_type == kind].geometry.explode():
            ax.plot(*g.coords.xy, color="#525252", lw=0.6 if kind == "international" else 1.0, ls=ls, zorder=4, path_effects=halo)
    if africa:
        _islands(ax, X, Y, v, cmap, norm, coast, to_xy)
    gap = 20 if africa else (5 if (y1 - y0) > 1.2e6 else 2)
    ticks = {"x": ([], []), "y": ([], [])}
    frame = {"x": LineString([(x0, y0), (x1, y0)]), "y": LineString([(x0, y0), (x0, y1)])}
    for k in range(-60, 100, gap):
        for axis in ("x", "y"):
            s = np.linspace(-60, 60, 241) if axis == "x" else np.linspace(-60, 100, 321)
            line = LineString(np.column_stack(to_xy(np.full_like(s, k), s) if axis == "x" else to_xy(s, np.full_like(s, k))))
            if axis == "y" and abs(k) > 60:
                continue
            ax.plot(*line.coords.xy, color="#8a9097", lw=0.35, alpha=0.6, zorder=0.5)
            hit = line.intersection(frame[axis])
            if hit.geom_type == "Point":
                ticks[axis][0].append(hit.x if axis == "x" else hit.y)
                ticks[axis][1].append(f"{abs(k)}°" + ("" if k == 0 else ("E" if k > 0 else "W") if axis == "x" else ("N" if k > 0 else "S")))
    ax.set_xticks(*ticks["x"]); ax.set_yticks(*ticks["y"])
    ax.tick_params(length=0, labelsize=7.5, labelcolor="#5f5f5b")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    for s in ax.spines.values():
        s.set(color="#c9c8c3", lw=0.6)
    cb = fig.colorbar(im, ax=ax, shrink=0.8, extend="both", ticks=lev, pad=0.015, spacing="uniform")
    cb.ax.set_yticklabels([f"{t:,.10g}" for t in lev]) if variable != "events" else cb.set_ticks([(a + b) / 2 for a, b in zip(lev, lev[1:])], labels=[f"{a + 0.5:.0f}" if b - a == 1 else f"{a + 0.5:.0f}-{b - 0.5:.0f}" for a, b in zip(lev, lev[1:])])
    if div and 0 not in lev and lev[0] < 0 < lev[-1]:               # name the middle of the near-zero class
        cb.set_ticks([*lev, 0], labels=[*(f"{t:,.10g}" for t in lev), "0"])
    if variable != "events":
        counts = bool(drought.scale_of(ds.attrs.get("variable"))) and lev[0] == 0.5
        top = "whole year" if variable == "CDD" and lev[-1] == 365 else f"{lev[-1]:,.10g} or more"
        for y, t, va in ((1.065, top, "bottom"), (-0.065, "none" if counts else f"below {lev[0]:,.10g}", "top")):
            cb.ax.text(0.5, y, t, transform=cb.ax.transAxes, ha="center", va=va, fontsize=8, color="#3d3d3a")
    else:
        for y, t, va in ((1.065, f"{lev[-1] + 0.5:.0f} or more", "bottom"), (-0.065, "0", "top")):
            cb.ax.text(0.5, y, t, transform=cb.ax.transAxes, ha="center", va=va, fontsize=8, color="#3d3d3a")
    u = da.attrs.get("units", "")
    if variable in ("PRCPTOT", "R95p") or u == "mm" and ds.attrs.get("season") == "annual":
        u = "mm per year"
    elif u == "mm" and variable in ("mean", "mean_recent", "std", "change"):
        u = "mm per season"
    elif variable in ("CDD", "CDDcal", "R1mm", "R20mm"):
        u = "days" if variable.startswith("CDD") else "days per year"
    u = {"%/decade": "% per decade", "mm/day": "mm per wet day", "days/decade": "days per decade", "degC/decade": "°C per decade"}.get(u, u).replace("degC", "°C").replace("mm/decade", "mm per decade")
    cb.set_label("standardised units" if u == "1" else u, color="#3d3d3a", fontsize=10)
    cb.outline.set_visible(False)
    if variable == "minimum_year":                                  # each class holds two years
        cb.set_ticks([(a + b) / 2 for a, b in zip(lev, lev[1:])], labels=[f"{a}-{a + 1}" for a in lev[:-1]])
        for t, x in zip(cb.ax.texts, (f"{lev[-1]} or later", f"{lev[0] - 1} or earlier")):
            t.set_text(x)
    if zones:                                                       # names instead of a colour scale
        cb.remove()
        found = sorted({int(z) for z in v[np.isfinite(v)]})
        side = [Patch(facecolor=cols[z], label=f"{rainy_season.ZONES[z][0]}\n{rainy_season.months_name(rainy_season.ZONES[z][1 + (ds.attrs['season'] == 'second')])}") for z in found]
        fig.legend(handles=side, loc="outside right center", fontsize=9, frameon=False, labelspacing=1.2)
    if why:
        key.append(Patch(facecolor="#ffffff", edgecolor="#bdbcb6", hatch="////", lw=0.4, label=f"Not shown: {why}"))
    if key:
        for k in key:
            k.set_label(textwrap.fill(k.get_label(), 48))
        ax.legend(handles=key, loc="lower left", fontsize=7.5, frameon=True, facecolor="#ffffff", edgecolor="none", framealpha=0.9)
    ax.set_title(title + "\n", loc="left", fontsize=12.5, color="#1a1a19", pad=5, fontweight="bold")
    ax.text(0, 1.012, sub, transform=ax.transAxes, fontsize=9.5, color="#4a4a46", va="bottom")
    fig.get_layout_engine().set(h_pad=0.16, w_pad=0.08)
    if variable == "cv_change":
        source += " Permutation test (1,000 shuffles) of yearly values divided by the mean of their period."
    if variable.startswith("slope") or variable == "longest_slope_per_decade":
        if da.attrs.get("units") != "degC/decade" and da.attrs.get("period", "1981") < "1983":
            source += " CHIRPS uses ERA5 rainfall where satellite data are missing: all of 1981, about half of 1982 and 1984."
        source += f" Mann-Kendall test with {'Hamed-Rao correction (never narrower than without it)' if 'hamed_rao' in p.stem or variable == 'longest_slope_per_decade' else 'no autocorrelation correction'}" + ", Benjamini-Hochberg false discovery rate for this map."
    note = [*textwrap.wrap(source + f" Projection: Africa Albers Equal Area. Lakes: Natural Earth. Map made {date.today()}, Africa climate tools {__version__}.", 125), *textwrap.wrap(DISCLAIMER, 125)]
    fig.supxlabel("\n".join(note), fontsize=7.5, color="#5f5f5b", x=0.02, ha="left")
    region = region_of(ds, da, p)
    out = OUTPUTS / "maps" / naming.work_folder(work, region) / (naming.map_name(p.stem, ds.attrs, region, variable, years, da.attrs.get("period")) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)
    return {"folder": str(out.parent), "map": str(out), **({"pdf": str(out.with_suffix(".pdf"))} if pdf else {}), "variable": variable, "units": da.attrs.get("units"), "min": round(float(np.nanmin(v)), 2),
            "median": round(float(np.nanmedian(v)), 2), "max": round(float(np.nanmax(v)), 2)}
