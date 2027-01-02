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

from . import __version__, drought, names as naming, rainy_season, regions, registry
from .config import ARID_MM, BASE as SPAN, BASELINE, BOUNDARIES, DISCLAIMER, NOT_MAPPED, OUTPUTS, SEASON_MM, SOIL_MM, open_data, reference
from .other_baseline import follows_file

ALBERS = "ESRI:102022"      # Africa Albers Equal Area Conic
BLUE = ["#eaf2fb", "#c3daf3", "#93bce6", "#5d98d3", "#3072b3", "#174a7c", "#0b2747"]
ORANGE = ["#fdeee3", "#f9cfb0", "#f1a676", "#dd7a42", "#b45320", "#75330f", "#431a05"]
DRY = ["#fffbe0", "#fdeaa0", "#f9c85c", "#ec9a35", "#c96f20", "#8f4715", "#4f250c"]      # yellow - brown
WET = ["#6e380b", "#a9692b", "#d9ab6d", "#f0ddc0", "#e9e9e6", "#c5e3df", "#79bdb6", "#2f8a81", "#0a4f48"]
DRIER = WET[::-1]
WETNESS = ["#f3e3b8", "#e3c98a", "#c9c88f", "#93bfa0", "#4f9fa3", "#23719a", "#143f6b"]      # dry to wet without a neutral middle
GREEN = ["#f3ecd2", "#dfe0a3", "#b5cc78", "#82b25a", "#4f9344", "#256f36", "#0c4427"]
BROWN_GREEN = ["#6e380b", "#a9692b", "#d9ab6d", "#f0ddc0", "#e9e9e6", "#cfe3c0", "#8dbf78", "#3f8a45", "#0c4f27"]
CONDITION = ["#8f4715", "#dd9a4a", "#f0ddb0", "#d3dfa2", "#82b25a", "#256f36"]
MONTH_RING = ["#2f5d9b", "#4f93c0", "#7cbcb0", "#86b65a", "#c9c24a", "#efb93f", "#e58a3a", "#cc5a45", "#a8456f", "#7b4a94", "#54529c", "#3b4f97"]      # twelve months in a circle: December ends near January
SUPPORTED = ["#d9a066", "#e6e2c8", "#3f8f8a"]
HOT = ["#1c5a9c", "#6a9fd4", "#bdd5ec", "#e9e9e6", "#f3c0ae", "#d9745b", "#9e2a1c"]
BASE = f"{BASELINE[0][:4]}-{BASELINE[1][:4]}"
ARID = f"mean annual rainfall below {ARID_MM:.0f} mm"
SOIL = f"mean annual rainfall below {SOIL_MM:.0f} mm, where ERA5 soil moisture has breaks"
ARID_SEASON = f"mean rainfall below {ARID_MM:.0f} mm a year or {SEASON_MM:.0f} mm in the season"
DRY_SEASON = f"dry season in these months, or mean annual rainfall below {ARID_MM:.0f} mm"
NDVI = "Vegetation: PKU GIMMS NDVI V1.2, 1982-2022, averaged from 1/12° to 0.25° (doi:10.5281/zenodo.8253971)."
CHIRPS = "Rainfall: CHIRPS v3.0 final, daily RNL product, 0.25° (doi:10.15780/G2JQ0P)."
ERA5 = "Temperature: ERA5 monthly means, 0.25° (doi:10.24381/cds.f17050d7)."
MOISTURE = "Soil moisture and humidity: ERA5 monthly means, 0.25° (doi:10.24381/cds.f17050d7)."
AGERA5 = "Temperature: AgERA5 v2.0, averaged to 0.25° (doi:10.24381/cds.6c68c9bb)."
HUMID = AGERA5.replace("Temperature", "Temperature and humidity", 1)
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
DIVERGING = (WET, DRIER, HOT, BROWN_GREEN)
RAMPS = {"BLUE": BLUE, "DRY": DRY, "ORANGE": ORANGE, "WET": WET, "WETNESS": WETNESS}
INDEX.update({k: (i.map.title, i.map.what.format(b=BASE), i.map.breaks, RAMPS[i.map.ramp], i.excluded and i.excluded.format(b=BASE)) for k, i in registry.from_registry().items()})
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
    "latest_percentile": ([2, 5, 10, 20, 30, 70, 80, 90, 95, 98], WET),
    "recovery": ([2, 3, 4, 6, 8, 10, 12, 18, 24], DRY),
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


# monthly means other than temperature: name, unit, classes of the mean, of the change, of the trend, colours, colours of a change, direction words
STATE = {
    "humidity": ("relative humidity", "%", [20, 30, 40, 50, 60, 70, 80, 90], [-6, -4, -2, -1, 1, 2, 4, 6], [-3, -2, -1, -0.5, 0.5, 1, 2, 3], WETNESS, WET, "Moister", "Drier"),
    "vpd": ("vapour pressure deficit", "hPa", [4, 7, 10, 14, 18, 22, 27, 33], [-4, -2, -1, -0.5, 0.5, 1, 2, 4], [-1.5, -1, -0.5, -0.2, 0.2, 0.5, 1, 1.5], DRY, DRIER, "Drier air", "Moister air"),
    "soil_moisture": ("soil moisture (0-1 m)", "%", [5, 10, 15, 20, 25, 30, 35, 40], [-4, -2, -1, -0.5, 0.5, 1, 2, 4], [-2, -1, -0.5, -0.2, 0.2, 0.5, 1, 2], WETNESS, WET, "Wetter", "Drier"),
}
DATE_ON, DATE_OFF = [-61, -31, 0, 59, 90, 120, 151, 181], [59, 90, 120, 151, 181, 243, 273, 304]       # first days of months, counted from 1 January
DAYS_CHANGE, DAYS_TREND = [-20, -10, -5, -2, 2, 5, 10, 20], [-5, -3, -2, -1, 1, 2, 3, 5]
LEVELS = {"Rx1day": [20, 30, 40, 50, 60, 80, 100, 125, 150, 200], "Rx5day": [25, 50, 75, 100, 150, 200, 250, 300, 400, 500]}


def extra(ds, da, variable) -> dict | None:
    """Wording, classes and colours of the onset and return-level maps, for both styles."""
    subject, period = ds.attrs.get("variable"), str(da.attrs.get("period", ""))
    if subject == "season_onset":
        rains = {"main": "main rainy season", "second": "second rainy season"}[ds.attrs["season"]]
        what = variable.split("_")[0]
        name = {"onset": "start", "cessation": "end", "length": "length"}.get(what)
        around = ds.attrs.get("search_windows") == "usual"
        x = dict(why=f"no {rains} {'that stands out' if around else 'in the fixed months'}, or too few seasons with a date", split=True, sig=None, up="", down="", dates=False, key="Duration (days)")
        better = DRIER if what == "onset" else WET              # a later start is brown, a later end or a longer season green
        words = ("Longer", "Shorter") if what == "length" else ("Later", "Earlier")
        if name and variable.endswith("_change"):
            return x | dict(title=f"Change in the {name} of the {rains}", sub="Difference of two means", lev=DAYS_CHANGE, ramp=better, key="Change (days)", up=words[0], down=words[1])
        if name and variable.endswith("_slope_per_decade"):
            return x | dict(title=f"Trend in the {name} of the {rains}", sub="Sen's slope", lev=DAYS_TREND, ramp=better, key="Trend (days/decade)", up=words[0], down=words[1], sig=f"{what}_significant")
        if around and name and what != "length":
            return x | dict(title=f"Mean {name} of the {rains}", sub="Searched around the usual season of each place", lev=MONTH_STARTS, ramp=MONTH_RING, key="Month", labels=list(MONTHS), split=False, fixed=True)
        if what == "length":
            return x | dict(title=f"Mean length of the {rains}", sub="From onset to cessation", lev=[30, 60, 90, 120, 150, 180, 210, 240], ramp=BLUE)
        if name:
            return x | dict(title=f"Mean {name} of the {rains}", sub="Rain-based onset, 20 mm in 3 days" if what == "onset" else "Soil store of 100 mm is empty", lev=DATE_ON if what == "onset" else DATE_OFF, ramp=BLUE if what == "onset" else DRY, dates=True, key="Date")
        text = "a false start" if what == "false" else "no onset"
        if variable.endswith("_change"):
            return x | dict(title=f"Change in the share of seasons with {text}", sub="Difference of two shares", lev=DAYS_CHANGE, ramp=DRIER, key="Change (percentage points)", up="More", down="Fewer")
        return x | dict(title=f"Seasons with {text}", sub=f"Share of all {rains}s", lev=[5, 10, 15, 20, 30, 40, 50, 60] if what == "false" else [1, 5, 10, 20, 30, 40, 50], ramp=DRY, key="Share (% of seasons)")
    if subject == "usual_season":
        other = variable.startswith("second_")
        what, which = variable.removeprefix("second_"), "second rainy season" if other else "main rainy season"
        x = dict(why="one rainy season only, or annual rainfall below 100 mm" if other else ARID, split=False, sig=None, up="", down="", dates=False, fixed=True)
        rule = "From the mean year, without fixed months"
        if what in ("onset", "cessation"):
            return x | dict(title=f"Usual {'start' if what == 'onset' else 'end'} of the {which}", sub=rule, lev=MONTH_STARTS, ramp=MONTH_RING, key="Month", labels=list(MONTHS))
        if what == "length":
            return x | dict(title=f"Usual length of the {which}", sub=rule, lev=[60, 90, 120, 150, 180, 210, 240], ramp=BLUE, key="Duration (days)")
        if what == "share":
            return x | dict(title=f"Share of the yearly rain in the {which}", sub=rule, lev=[30, 40, 50, 60, 70, 80, 90], ramp=BLUE, key="Share (% of annual rainfall)")
        return x | dict(title="One or two rainy seasons", sub="Yearly against half-yearly wave of the mean year", lev=[1.5], ramp=["#e0a030", "#1b5e8c"], key="Rainy seasons", labels=["One", "Two"])
    if subject == "vegetation":
        x = dict(why="bare or nearly bare land (mean NDVI below 0.1)", split=False, sig=None, up="", down="", dates=False, fixed=True, source=NDVI)
        season = "Mean of the growing season of each place"
        if variable in ("mean", "mean_recent"):
            return x | dict(title="Greenness of the vegetation (NDVI)", sub=season, lev=[0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8], ramp=GREEN, key="NDVI")
        if variable in ("change", "change_pct"):
            pct = variable == "change_pct"
            return x | dict(title="Change in the greenness of the vegetation", sub=f"{season}, difference of two means", lev=[-15, -10, -5, -2, 2, 5, 10, 15] if pct else [-0.08, -0.04, -0.02, -0.01, 0.01, 0.02, 0.04, 0.08], ramp=BROWN_GREEN, key="Change (%)" if pct else "Change in NDVI", up="Greener", down="Less green")
        if variable in ("slope_per_decade", "slope_pct_per_decade"):
            pct = "pct" in variable
            return x | dict(title="Trend in the greenness of the vegetation", sub=f"{season}, Sen's slope", lev=[-6, -4, -2, -1, 1, 2, 4, 6] if pct else [-0.03, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, 0.03], ramp=BROWN_GREEN, key="Trend (%/decade)" if pct else "Trend (NDVI/decade)", up="Greener", down="Less green", sig="significant", untested="no trend value")
        if variable == "vci":
            return x | dict(title=f"Vegetation condition in {period}", sub="Growing season of each place; below 35 is poor", lev=[20, 35, 50, 65, 80], ramp=CONDITION, key="Condition (VCI in %)", year=period)
        if variable.startswith("poor_months"):
            d = variable.endswith("_change")
            return x | dict(title=f"{'Change in the share' if d else 'Share'} of months with poor vegetation", sub="Growing-season months with a VCI below 35", lev=[-20, -15, -10, -5, 5, 10, 15, 20] if d else [5, 10, 15, 20, 30, 40, 50, 60], ramp=DRIER if d else DRY, key="Change (percentage points)" if d else "Share (% of months)", up="More poor months" if d else "", down="Fewer" if d else "")
        if variable == "growing_months":
            return x | dict(title="Length of the growing season", sub="Months in which the vegetation is at least half green", lev=[3.5, 4.5, 5.5, 6.5, 7.5, 9.5, 11.5], ramp=GREEN, key="Duration (months)", labels=["3 or less", "4", "5", "6", "7", "8-9", "10-11", "12"])
        return x | dict(title="Vegetation data that were filled in or cloudy", sub=season, lev=[5, 10, 20, 30, 40, 60, 80], ramp=DRY, key="Share (% of values)")
    if subject in ("one_month", "event"):
        days = subject == "event"
        x = dict(why=None, split=False, sig=None, up="", down="", dates=False, month=True)
        name, lev, ramp, key, up, down = {
            "total": ("Rainfall", [1, 10, 25, 50, 100, 150, 200, 300, 400], BLUE, "Rainfall (mm)", "", ""), "normal": ("Normal rainfall", [1, 10, 25, 50, 100, 150, 200, 300, 400], BLUE, "Rainfall (mm)", "", ""),
            "anomaly": ("Rainfall minus normal", [-100, -50, -25, -10, 10, 25, 50, 100], WET, "Difference (mm)", "Wetter", "Drier"), "percent_of_normal": ("Rainfall in percent of normal", [25, 50, 75, 90, 110, 125, 150, 200], WET, "Percent of normal", "Wetter", "Drier"),
            "spi_1": ("Rainfall anomaly of 1 month", SPI_CLASS, WET, "SPI-1 (standard units)", "Wetter", "Drier"), "spi_3": ("Rainfall anomaly of 3 months", SPI_CLASS, WET, "SPI-3 (standard units)", "Wetter", "Drier"),
            "temperature": ("Mean temperature", TEMP["tmean"], ORANGE, "Temperature (°C)", "", ""), "wettest_day": ("Wettest day", [5, 10, 20, 30, 40, 50, 75, 100, 150], BLUE, "Rainfall (mm/day)", "", ""), "hottest_day": ("Hottest day", [20, 25, 28, 30, 32, 35, 38, 40, 45], ORANGE, "Temperature (°C)", "", ""),
            "temperature_anomaly": ("Maximum temperature minus normal" if days else "Temperature minus normal", [-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2], HOT, "Difference (°C)", "Warmer", "Cooler")}[variable]
        dry = "a dry month or season there" if variable in ("percent_of_normal", "spi_1", "spi_3") else None
        return x | dict(title=f"{name}, {period}", sub="Highest daily value" if variable in ("wettest_day", "hottest_day") else f"Mean of the same days, {ds.attrs['baseline']}" if days and variable == "normal" else f"Same days of {ds.attrs['baseline']}" if days and variable != "total" else f"Relative to {BASE}" if variable not in ("total", "temperature") else "Total of the days" if days else "Total of the month" if variable == "total" else "Mean of all hours", lev=lev, ramp=ramp, key=key, up=up, down=down, why=dry, source=AGERA5 if days and ("temperature" in variable or variable == "hottest_day") else ERA5 if "temperature" in variable else CHIRPS)
    if subject == "return_levels":
        k = ds.attrs["index"]
        name = INDEX[k][0]
        rain, bare = k.startswith("Rx"), name[0].lower() + name[1:].replace(f" ({k})", "")
        x = dict(why=ARID if rain else None, split=rain, sig=None, up="", down="", dates=False)
        now = f"; climate of {period[-4:]}" if ds.attrs.get("trend_adjusted") == "yes" else ""
        if variable == "return_period":
            return x | dict(title=f"Return period of the {bare} of {da.attrs['year']}", sub=f"Fitted to {period}{now}", lev=[2, 3, 5, 10, 20, 50], ramp=DRY, key="Return period (years)", year=str(da.attrs["year"]))
        n = variable.split("_")[1]
        return x | dict(title=f"{name.split(' (')[0]}, {n}-year return level", sub=f"GEV distribution fitted to {period}{now}", lev=LEVELS.get(k, INDEX[k][2]), ramp=BLUE if rain else ORANGE, key="Rainfall (mm)" if rain else "Temperature (°C)")
    return free(ds, variable, period)


def free(ds, variable, period) -> dict | None:
    """Maps of fields.py: one year against normal, trends of free years, two data sets, and extremes that come together."""
    subject, k = ds.attrs.get("variable"), ds.attrs.get("index")
    if subject not in ("year_anomaly", "free_trend", "dataset_difference", "compound", "projection"):
        return None
    x = dict(why=None, split=False, sig=None, up="", down="", dates=False)
    if subject == "compound":
        name, n = {"hot_dry": "hot and dry", "hot_wet": "hot and wet"}[k], ds.attrs["scale"]
        x |= dict(why="a dry season in most months, or annual rainfall below 100 mm", source=f"{CHIRPS} {AGERA5}")
        rule = f"Hottest tenth of the same months in {BASE}, and SPI-{n} of {'-1 or lower' if k == 'hot_dry' else '1 or higher'}"
        if variable == "share_change":
            return x | dict(title=f"Change in the share of months that are {name}", sub=rule, lev=[-15, -10, -5, -2, 2, 5, 10, 15], ramp=HOT, key="Change (percentage points)", up="More", down="Fewer")
        return x | dict(title=f"Months that are {name}", sub=rule, lev=[1, 2, 3, 4, 6, 8, 10, 15, 20], ramp=ORANGE, key="Share (% of months)")
    season = ds.attrs.get("season", "annual")
    s, rain = SEASON.get(season, season), k == "rainfall"
    warm = k in ("tmax", "tmin", "tmean")
    if rain or warm:
        what = f"{s} " + {"rainfall": "rainfall", "tmax": "mean daily maximum temperature", "tmin": "mean daily minimum temperature", "tmean": "mean temperature"}[k]
        unit, ramp, up, down = ("mm", WET, "Wetter", "Drier") if rain else ("°C", HOT, "Warmer", "Cooler")
        x["source"] = CHIRPS if rain else ERA5 if k == "tmean" else AGERA5
    else:
        title, _, _, look, x["why"] = INDEX[k]
        title = title.split(" (")[0]
        what, unit = title[0].lower() + title[1:], {"degC": "°C", "1": "standard units"}.get(registry.get(k).units, registry.get(k).units)
        ramp, up, down = {id(DRY): DRIER, id(ORANGE): HOT}.get(id(look), WET), "Higher", "Lower"
        needs = registry.get(k).required_variables
        x["source"] = " ".join([CHIRPS + SPLIT] * ("pr" in needs) + [HUMID if "vp" in needs else AGERA5] * (needs != ["pr"]))
    x |= dict(ramp=ramp, up=up, down=down)
    dry = ARID if season == "annual" else ARID_SEASON
    if subject == "projection":
        a, b = ds.attrs["baseline"], period.split("_vs_")[0]
        x["source"] = f"{ds.attrs['source']} (doi:{ds.attrs['doi']})."
        who = f"{ds.attrs['model']}, {ds.attrs['scenario']}"
        x["why"] = x["why"] or ds.attrs.get("excluded_text")
        if variable == "change_pct":
            return x | dict(title=f"Projected relative change: {what}", sub=f"{who}, compared with {a} of the same model", lev=[-40, -30, -20, -10, -5, 5, 10, 20, 30, 40], key="Change (%)", why=dry)
        if variable == "change":
            lev = [-400, -200, -100, -50, -25, 25, 50, 100, 200, 400] if rain else [-3, -2.5, -2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2, 2.5, 3] if unit == "°C" else [-q for q in PROJECTED[k][::-1]] + PROJECTED[k] if k in PROJECTED else None
            unit = "percentage points" if unit == "%" else unit
            return x | dict(title=f"Projected change: {what}", sub=f"{who}, compared with {a} of the same model", lev=lev, key=f"Change ({unit})")
        usual, colours = (TOTAL, BLUE) if rain else (TEMP[k], ORANGE) if warm else INDEX[k][2:4]
        return x | dict(title=f"{what[0].upper()}{what[1:]} in the model", sub=who if b != a else f"{ds.attrs['model']}, historical run", lev=usual, ramp=colours, key=f"Mean ({unit})", up="", down="")
    if subject == "year_anomaly":
        year, ref = period.split("_vs_")
        x |= dict(year=year)
        if variable == "anomaly_pct":
            return x | dict(title=f"Difference from normal in {year}: {what}", sub=f"In percent of the mean {ref}", lev=[-60, -40, -20, -10, 10, 20, 40, 60], key="Difference (% of mean)", why=dry)
        if variable == "anomaly_sd":
            return x | dict(title=f"Unusual values in {year}: {what}", sub=f"In standard deviations of the years {ref}", lev=[-2, -1.5, -1, -0.5, 0.5, 1, 1.5, 2], key="Difference (standard deviations)", why=dry if rain else x["why"])
        return x | dict(title=f"Difference from normal in {year}: {what}", sub=f"Compared with the mean {ref}", lev=([-400, -200, -100, -50, 50, 100, 200, 400] if season == "annual" else [-200, -100, -50, -25, 25, 50, 100, 200]) if rain else [-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2] if warm else None, key=f"Difference ({unit})")
    if subject == "free_trend":
        x |= dict(sig="significant", untested="mean <100 mm/year" + ("" if season == "annual" else " or <25 mm/season") if rain else "no trend value", up="Increasing" if not warm else "Warming", down="Decreasing" if not warm else "Cooling")
        if variable == "slope_pct_per_decade":
            return x | dict(title=f"Relative trend in {what}", sub="Sen's slope", lev=TREND_PCT, key="Trend (% of mean per decade)", why=dry)
        return x | dict(title=f"Trend in {what}", sub="Sen's slope", lev=TREND if rain else TEMP_TREND if warm else None, key=f"Trend ({unit}/decade)")
    one, two = ds.attrs["datasets"].split("; ")
    x |= dict(source=f"{one} and {two}.", up=f"{one.split(' ')[0]} higher", down=f"{one.split(' ')[0]} lower")
    if variable in ("reliability", "gauge_support"):
        x |= dict(up="", down="", ramp=SUPPORTED, lev=[0.5, 1.5], why=dry, fixed=True)
        if variable == "reliability":
            return x | dict(title=f"How well other data support {what}", sub="Weakest of four points: gauges, correlation, mean and trend", key="Support", labels=["Weak", "Partial", "Better"])
        return x | dict(title="Rain gauges behind the data", sub="In cells of 1°, in at least half of the months", key="Gauge in the cell", labels=["None", "1981–1990 only", "Last ten years"])
    if variable == "correlation":
        return x | dict(title=f"Agreement of two data sets: {what}", sub=f"Correlation of the yearly values of {one} and {two}", lev=[0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], ramp=BLUE, key="Correlation", up="", down="", why=dry if rain else None)
    if variable == "difference_pct":
        return x | dict(title=f"Difference of two data sets: {what}", sub=f"{one} minus {two}, in percent", lev=[-50, -25, -10, -5, 5, 10, 25, 50], key="Difference (%)", why=dry)
    return x | dict(title=f"Difference of two data sets: {what}", sub=f"{one} minus {two}", lev=[-400, -200, -100, -50, 50, 100, 200, 400] if rain and season == "annual" else [-200, -100, -50, -25, 25, 50, 100, 200] if rain else [-2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2], key=f"Difference ({unit})")


MONTHS = drought.MONTHS
MONTH_STARTS = [31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]                 # counted from 1 January = 0
PROJECTED = {"TXge35": [10, 30, 60, 100, 150], "TR20": [10, 30, 60, 100, 150], "WSDI": [10, 50, 100, 150, 200], "Rx5day": [5, 10, 20, 30, 50], "R20mm": [1, 2, 3, 5, 7], "CDD": [5, 10, 20, 30, 50], "R95pTOT": [2.5, 5, 7.5, 10, 15]}      # one scale for all models


def day_text(x) -> str:
    """'1 Jun' for a day counted from 1 January."""
    from .onset import day_name
    d, m = day_name(x).split(" ")
    return f"{d} {m[:3]}"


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


SCALES = ("auto", "fixed", "adaptive")


def class_limits(v, lev, ramp, variable: str, scale: str = "auto") -> list:
    """Class limits of a map. Fixed classes keep maps comparable; a small region that would show only a few of them gets its own.
    A class includes its lower limit. scale='fixed' always keeps the fixed classes, 'adaptive' always takes them from the values of this map."""
    if scale not in SCALES:
        raise ValueError(f"scale must be one of {', '.join(SCALES)}.")
    if ramp in (MONTH_RING, SUPPORTED, CONDITION) or variable == "growing_months" or lev is not None and len(lev) == 1:          # classes with names, or with a meaning of their own
        return list(lev)
    if scale == "fixed" and lev is None and variable != "zone":
        raise ValueError(f"{variable} has no fixed classes. Use scale='auto'.")
    if lev is not None and scale == "fixed":
        return list(lev)
    if lev is not None and scale == "adaptive" and variable not in ("zone", "minimum_year", "events"):
        return list(_auto(v, ramp in DIVERGING))
    if variable == "zone":
        return list(np.arange(0.5, len(rainy_season.ZONES) - 1))
    if lev is None or variable != "minimum_year" and len(np.unique(np.digitize(v[np.isfinite(v)], lev))) < min(4, len(lev)):
        return list(_auto(v, ramp in DIVERGING))
    return list(lev)


def family_of(subject) -> str:
    return {"SPI": "Rainfall", "SPEI": "Rainfall minus potential evapotranspiration", "SSMI": "Soil moisture (0-1 m)"}[str(subject).rstrip("0123456789")]


def evaporation_note(formula="hargreaves") -> str:
    return " Evaporation: Hargreaves formula." if formula == "hargreaves" else " Evaporation: FAO-56 Penman-Monteith, estimated radiation, wind 2 m/s."


def drought_source(subject, formula="hargreaves") -> str:
    f = str(subject).rstrip("0123456789")
    return CHIRPS if f == "SPI" else CHIRPS + " " + (AGERA5 if formula == "hargreaves" else HUMID) + evaporation_note(formula) + " Values are limited to -3 to 3." if f == "SPEI" else MOISTURE + " Values are limited to -3 to 3."


def _style(ds, da, variable, years):
    """Title, subtitle, class limits (None = from the data), colours, reason for hatching, data source."""
    subject, season = ds.attrs.get("variable", variable), ds.attrs.get("season", "annual")
    region = ds.attrs.get("region", da.attrs.get("region", ""))
    source, arid = CHIRPS, SOIL if "SSMI" in str(subject) or subject == "soil_moisture" else ARID
    if x := extra(ds, da, variable):
        when = f"{str(da.attrs.get('period', '')).replace('_vs_', ' compared with ')}"
        source = (CHIRPS + (SPLIT if x["split"] else "")) if "pr" in ds.attrs.get("input_variables", "pr") else AGERA5
        return f"{region}: {x['title']}", x["sub"] if subject in ("return_levels", "one_month", "event") else f"{x['sub']}, {when}", x["lev"], x["ramp"], x["why"], x.get("source", source)
    if variable in INDEX and "month" not in ds.attrs:
        name, sub, lev, ramp, why = INDEX[variable]
        y0, y1 = years
        if variable in ("SPI12", "SPEI12"):
            lev = SPI_CLASS if y0 == y1 else SPI_MEAN
            short = "SPI-12" if variable == "SPI12" else "SPEI-12"
            name = f"{short} for January-December {y0}" if y0 == y1 else f"Mean December {short}, {y0}-{y1}"
            sub = ("January-December rainfall" if variable == "SPI12" else "January-December rainfall minus potential evapotranspiration") + f", standardised against {BASE}"
        when = f"{y0}" if y0 == y1 else f"Mean of the yearly values, {y0}-{y1}"
        needs = registry.get(variable).required_variables
        if "pr" not in needs:
            source = (HUMID if "vp" in needs else AGERA5) + (evaporation_note(registry.get(variable).parameters.get("formula", "hargreaves")) if variable in ("PET", "PETpm") else "")
        elif variable == "SPEI12":
            source += " " + AGERA5 + " Evaporation: Hargreaves formula. Values are limited to -3 to 3."
        elif len(needs) > 1:
            source += " " + (HUMID if "vp" in needs else AGERA5) + (evaporation_note(registry.get(variable).parameters.get("formula", "hargreaves")) if "tasmin" in needs else "")
        elif variable not in ("SPI12", "PRCPTOT"):
            source += SPLIT
        return f"{region}: {name}", sub if variable in ("SPI12", "SPEI12") else f"{sub}. {when}", lev, ramp, why, source
    n = drought.scale_of(subject)
    if n and variable == subject:                   # one month of every year
        y0, y1 = years
        months = drought.window(n, ds.attrs["month"])
        short, source = drought.label(subject), drought_source(subject, ds.attrs.get("evaporation", "hargreaves"))
        name = f"{short} for {months} {y0}" if y0 == y1 else f"Mean {short} for {months}, {y0}-{y1}"
        return f"{region}: {name}", f"{family_of(subject)} of the {'month' if n == 1 else f'{n} months'}, standardised against {BASE}", SPI_CLASS if y0 == y1 else SPI_MEAN, WET, DRY_SEASON if n < 12 and "SPI" in subject else arid, source
    if n:
        short, source = drought.label(subject), drought_source(subject, ds.attrs.get("evaporation", "hargreaves"))
        lev, ramp = DROUGHT[variable]
        lev = lev or (SPI_CLASS if variable == "latest" else SPI_MEAN)
        name, sub = da.attrs["long_name"], f"{season}, all months. {short} relative to {BASE}"
        if variable in LIMIT:
            name, sub = name, f"Share of months with {short} of {LIMIT[variable]}, {season}"
        elif variable == "change_pct_months_le_1":
            name, sub = "Change in the share of months in drought", f"Months with {short} of {LIMIT['pct_months_le_1']}, {season} compared with {BASE}"
            source += f" {drought.baseline_note(n)}" if n >= 12 else " Months in the dry season do not count."
        elif variable == "events":
            lev = EVENTS_SHORT if n < 12 else lev
            sub = f"{season}. An event is an unbroken spell of {short} below 0 that reaches -1"
        elif variable in ("longest_event", "max_severity", "longest_event_mean", "longest_event_minimum"):
            what = {"longest_event": f"First to last month with {short} below 0", "max_severity": f"Sum of {short} below 0, sign reversed"}.get(variable, f"{short} during the event")
            sub = f"{what}, in events that reach -1 in {season}"
        elif variable in ("minimum", "minimum_year"):
            sub = f"{season}. {short} relative to {BASE}" + (f"; {SPAN[1] - SPAN[0] + 1} years can not grade values below -3" if variable == "minimum" else "")
            lev = [2013, 2015, 2017, 2019, 2021, 2023] if variable == "minimum_year" else lev
        elif variable == "recovery":
            sub = f"Months from the lowest {short} to the first month at 0 or above, mean of the events that ended in {season}"
            return f"{region}: Time to recover from drought", sub, lev, ramp, arid + ", or no event that ended", source
        elif variable == "longest_drought":
            sub = f"{season}. Shorter than the drought event, which also includes months between -1 and 0"
        elif variable in ("latest", "latest_percentile"):
            sub = f"Relative to {BASE}"
        return f"{region}: {name}", sub, lev, ramp, DRY_SEASON if n < 12 and "SPI" in subject and variable == "latest" else arid, source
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
    what = "rainfall" if rain else {"tmax": "mean daily maximum temperature", "tmin": "mean daily minimum temperature", "tmean": "mean temperature", **{k: v[0] for k, v in STATE.items()}}.get(subject, subject)
    state = STATE.get(subject)
    if not rain:
        source = MOISTURE if state else ERA5 if subject == "tmean" else AGERA5
    s = SEASON.get(season, season)
    total = (TOTAL if season == "annual" else SEASON_TOTAL) if rain else state[2] if state else TEMP.get(subject)
    tone = BLUE if rain else state[5] if state else ORANGE
    both = WET if rain else state[6] if state else HOT
    against = str(da.attrs.get("long_name", "")).replace(" minus ", " compared with ")
    name, sub, lev, ramp = {
        "mean": (f"{s[0].upper()}{s[1:]} {what}", f"Mean {ds.attrs.get('baseline_years_used', base)}", total, tone),
        "mean_recent": (f"{s[0].upper()}{s[1:]} {what}", str(da.attrs.get("long_name", "")), total, tone),
        "cv_change": (f"Change in the year-to-year variability of {s} {what}", f"Coefficient of variation, {against}", [-15, -10, -5, -2, 2, 5, 10, 15], HOT),
        "slope_pct_per_decade": (f"Relative trend in {s} {what}", str(da.attrs.get("long_name", "")), TREND_PCT, WET),
        "std": (f"Year-to-year variation of {s} {what}", f"Standard deviation, {base}", None if rain or state else TEMP_STD, tone),
        "cv": (f"Year-to-year variability of {s} {what}", f"Coefficient of variation, {base}", [10, 15, 20, 25, 30, 40, 50, 60, 80, 100], ORANGE),
        "change": (f"Change in {s} {what}", against, [-200, -100, -50, -25, 25, 50, 100, 200] if rain else state[3] if state else TEMP_CHANGE, both),
        "change_pct": (f"Relative change in {s} {what}", against, [-30, -20, -10, -5, 5, 10, 20, 30], WET),
        "slope_per_decade": (f"Trend in {s} {what}", str(da.attrs.get("long_name", "Sen's slope")), TREND if rain else state[4] if state else TEMP_TREND, both),
    }[variable]
    return f"{region}: {name}", sub, lev, ramp, arid if subject == "soil_moisture" else ((ARID if season == "annual" else ARID_SEASON) if variable in ("cv", "change_pct", "cv_change", "slope_pct_per_decade") else None), source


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


def subject_is_percentile(variable) -> bool:
    return variable == "latest_percentile"


def scale_used(usual, lev) -> str:
    return "fixed" if usual is not None and [float(q) for q in usual] == [float(q) for q in lev] else "adaptive"


def refuse_blank(da, variable, years) -> None:
    """A standardised index has a mean of zero over the baseline in every cell, so a map of that mean is one blank colour."""
    if not years or not (drought.scale_of(variable) or str(variable).startswith("SSMI")):
        return
    a, b = SPAN
    if a <= years[0] < years[1] <= b and not (np.abs(np.nan_to_num(da.values)) >= SPI_MEAN[4]).any():
        raise ValueError(f"This map would be one blank colour: {variable} is scaled to a mean of zero over {a}-{b} in every cell, so its mean over {years[0]}-{years[1]} shows nothing. "
                         f"Choose years after {b}, a single year, or map the months in drought from analyze_drought.")


def region_of(ds, da, p) -> str:
    return ds.attrs.get("region") or da.attrs.get("region") or p.parent.name


def open_result(path):
    """Path and content of a result file; only files below the output folder are read."""
    p = Path(path).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or p.suffix != ".nc" or not p.exists():
        raise ValueError(f"No such result file. Give the path of a .nc file under {OUTPUTS}.")
    with open_data(p) as f:
        return p, f.load()


def _publication(path, variable, start_year, end_year, work=None, scale="auto") -> dict:
    from . import publication
    p = Path(path).resolve()
    if not p.is_relative_to(OUTPUTS.resolve()) or p.suffix != ".nc" or not p.exists():
        raise ValueError(f"No such result file. Give the path of a .nc file under {OUTPUTS}.")
    with open_data(p) as f:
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
    r = publication.export(p, variable, years, folder, name=naming.map_name(p.stem, attrs, region, variable, years, period) + "_publication", scale=scale)
    return {"folder": str(folder), "map": r["png"], **{k: r[k] for k in ("pdf", "webp", "captions", "metadata")}, "variable": variable, "style": "publication", "scale": r["scale"]}


@follows_file
def make_map(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, pdf: bool = False,
             style: str = "standard", work: str | None = None, scale: str = "auto") -> dict:
    """Map one variable. Annual index files are averaged over start_year..end_year (default: all years).
    All maps with the same work (a short name) go to one folder, outputs/maps/DATE_WORK/. style='publication' makes the print version of climate/publication.py.
    scale: 'fixed' classes for comparing maps, 'adaptive' classes from this map, 'auto' = fixed unless fewer than four of them would show."""
    if regions.is_point(Path(path).parent.name):
        raise ValueError("A place is one grid cell, so a map would show one colour. compare_regions gives its table and chart.")
    if style == "publication":
        return _publication(path, variable, start_year, end_year, work, scale)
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
    from . import mapstyle
    matplotlib.rcdefaults(); plt.rcParams.update(mapstyle.register_fonts())               # the same look, whichever map was drawn before
    p, ds = open_result(path)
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
    refuse_blank(da, variable, years)
    title, sub, lev, ramp, why, source = _style(ds, da, variable, years)
    div = ramp in DIVERGING
    zones = variable == "zone"
    usual, lev = lev, class_limits(v, lev, ramp, variable, scale)
    used = scale_used(usual, lev)
    look = extra(ds, da, variable) or {}
    n = len(lev) + 1
    cols = [LinearSegmentedColormap.from_list("r", ramp)(x) for x in np.linspace(0, 1, n)]
    if zones:
        cols = ["#8c6bb1", "#e0a030", "#238b45", "#d6604d", "#9ecae1", "#1b5e8c", "#a6c85a", "#5a5a5a"]
    cmap = ListedColormap(cols[1:-1] or cols[-1:], "m").with_extremes(under=cols[0], over=cols[-1])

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
    try:
        iso = regions.resolve(p.parent.name)[2]
    except ValueError:                                              # a folder that is not a region
        iso = None
    whole = iso is None or len(iso) > 50
    coast.plot(ax=ax, facecolor="#ffffff" if whole else "#f1f2f2", edgecolor="#bdbcb6", hatch="////" if why and whole else None, lw=0, zorder=0)
    if not whole:                                                   # neighbours are not "not shown", they are not part of the map
        gpd.GeoSeries(regions.shapes(iso).geometry, crs=4326).to_crs(ALBERS).plot(ax=ax, facecolor="#ffffff", edgecolor="#bdbcb6", hatch="////" if why else None, lw=0, zorder=0.1)
    im = ax.pcolormesh(X, Y, np.ma.masked_invalid(v), cmap=cmap, norm=(norm := BoundaryNorm(lev if len(lev) > 1 else [lev[0], lev[0] + 1e9], cmap.N)), shading="flat", zorder=1, rasterized=True)
    halo = [withStroke(linewidth=1.7, foreground="#ffffff", alpha=0.65)]          # keeps borders visible on dark colours
    key = []
    test = look.get("sig") or ("cv_change_significant" if variable == "cv_change" else "significant")
    if look.get("sig") or variable in ("slope_per_decade", "slope_pct_per_decade", "cv_change", "longest_slope_per_decade"):
        fdr = test in ds
        sig = ds[test].values == 1 if fdr else ds.p_value.values < 0.05
        untested = shown & (ds[test].values == -1) if fdr else np.zeros(v.shape, bool)
        if untested.any():
            cx, cy = to_xy(*np.meshgrid(lon, lat))
            q = ax.contourf(cx, cy, untested.astype(float), levels=[0.5, 1.5], colors="none", hatches=["////"], zorder=1.5)
            q.set_edgecolor("#a3a29c"); q.set_linewidth(0)
            key.append(Patch(facecolor="#e9e9e6", edgecolor="#a3a29c", hatch="////", lw=0.4, label="Not tested: " + (ARID if ds.attrs.get("season") == "annual" and ds.attrs.get("variable") == "rainfall" else ARID_SEASON if ds.attrs.get("variable") == "rainfall" else look.get("untested") or "no trend value")))
        step = max(1, round(len(rows) / 75)) if sig.sum() > 400 else 1            # mark every cell when there are few
        at = np.argwhere(sig)
        at = at[(at[:, 0] % step == 0) & (at[:, 1] % step == 0)]
        ax.scatter(*to_xy(lon[at[:, 1]], lat[at[:, 0]]), s=2.6 if africa else 6, c="#1a1a19", lw=0, zorder=2)
        key.append(Line2D([], [], ls="", marker="o" if sig.any() else "", ms=3, color="#1a1a19", label=("No cell with a s" if not sig.any() else "S") + ("ignificant change" if variable == "cv_change" else "ignificant trend") + (" (false discovery rate 10%)" if fdr else " (p < 0.05)") + (f", 1 cell in {step * step} marked" if step > 1 else "")))
    lakes = gpd.read_file(reference("boundaries/lakes.geojson")).to_crs(ALBERS)
    lakes = lakes[lakes.representative_point().within(coast.union_all())]
    lakes.boundary.plot(ax=ax, color="#1f5fa8", lw=0.7, zorder=3, path_effects=halo)
    coast.boundary.plot(ax=ax, color="#6b6b68", lw=0.7, zorder=3)
    lines = gpd.read_file(BOUNDARIES / "boundary_lines.geojson").to_crs(ALBERS)
    lines = lines[lines.geometry.interpolate(0.5, normalized=True).within(coast.buffer(10000).union_all())]      # Africa only
    for kind, ls in (("international", "-"), ("undetermined", (0, (2, 2))), ("special", (0, (4, 2, 1, 2)))):
        for g in lines[lines.boundary_type == kind].geometry.explode():
            ax.plot(*g.coords.xy, color="#525252", lw=0.6 if kind == "international" else 1.0, ls=ls, zorder=4, path_effects=halo)
    if p.parent.name.startswith(("basin_", "province_", "area_")):                      # the pieces in each country as one outline
        gpd.GeoSeries([gpd.GeoSeries(regions.shapes(iso).geometry, crs=4326).to_crs(ALBERS).buffer(1).union_all()], crs=ALBERS).boundary.plot(ax=ax, color="#1a1a19", lw=0.9, zorder=4.5, path_effects=halo)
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
    if look.get("dates"):
        cb.ax.set_yticklabels([day_text(t) for t in lev])
    if div and 0 not in lev and lev[0] < 0 < lev[-1]:               # name the middle of the near-zero class
        cb.set_ticks([*lev, 0], labels=[*(f"{t:,.10g}" for t in lev), "0"])
    if variable != "events":
        counts = bool(drought.scale_of(ds.attrs.get("variable"))) and lev[0] == 0.5
        top = "whole year" if variable == "CDD" and lev[-1] == 365 else f"{lev[-1]:,.10g} or more"
        low = f"below {lev[0]:,.10g}"
        if look.get("dates"):
            top, low = f"{day_text(lev[-1])} or later", f"before {day_text(lev[0])}"
        for y, t, va in ((1.065, top, "bottom"), (-0.065, "none" if counts else low, "top")):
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
    if look or subject_is_percentile(variable):
        u = look.get("key", "Percentile")
    elif variable in ("AI", "AIpm"):
        u = "rainfall / potential evapotranspiration"
    elif variable in registry.from_registry() and "/year" in registry.get(variable).map.key:
        u = registry.get(variable).map.key.split("(")[-1].rstrip(")").replace("/year", " per year")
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
    if look.get("labels"):
        cb.remove()
        side = [Patch(facecolor=q, label=t) for q, t in zip(cols, look["labels"])]
        fig.legend(handles=side, loc="outside right center", fontsize=9, frameon=False, labelspacing=0.9, title=look["key"])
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
    if used == "adaptive" and usual is not None:
        source += " The classes were chosen for this map; do not compare its colours with other maps."
    if "slope" in variable:
        if source.startswith("Rainfall") and da.attrs.get("period", "1981") < "1983":
            source += " CHIRPS uses ERA5 rainfall where satellite data are missing: all of 1981, about half of 1982 and 1984."
        source += f" Mann-Kendall test with {'Hamed-Rao correction (never narrower than without it)' if 'hamed_rao' in p.stem or ds.attrs.get('variable') in ('dry_spells', 'season_onset', 'vegetation') else 'no autocorrelation correction'}" + ", Benjamini-Hochberg false discovery rate for this map."
    note = [*textwrap.wrap(source + regions.credit(p.parent.name) + f" Projection: Africa Albers Equal Area. Lakes: Natural Earth. Map made {date.today()}, Africa climate tools {__version__}.", 125), *textwrap.wrap(DISCLAIMER, 125)]
    fig.supxlabel("\n".join(note), fontsize=7.5, color="#5f5f5b", x=0.02, ha="left")
    region = region_of(ds, da, p)
    out = OUTPUTS / "maps" / naming.work_folder(work, region) / (naming.map_name(p.stem, ds.attrs, region, variable, years, da.attrs.get("period")) + ".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if pdf:
        fig.savefig(out.with_suffix(".pdf"), dpi=300)
    plt.close(fig)
    return {"folder": str(out.parent), "map": str(out), **({"pdf": str(out.with_suffix(".pdf"))} if pdf else {}), "variable": variable, "units": da.attrs.get("units"), "scale": used, "class_limits": [float(q) for q in lev], "min": round(float(np.nanmin(v)), 2),
            "median": round(float(np.nanmedian(v)), 2), "max": round(float(np.nanmax(v)), 2)}
