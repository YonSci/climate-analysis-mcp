"""Standalone caption, alt text and metadata of a publication map. Every figure in them is taken from the result file."""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np

from . import __version__, drought, evaporation, mapstyle as st, maps, onset, rainy_season, regions, registry, vegetation
from .config import ARID_MM, BASE as SPAN, BASELINE, DISCLAIMER, SEASON_MM

BASE = st.typeset(f"{BASELINE[0][:4]}-{BASELINE[1][:4]}")
SOURCES = {
    "CHIRPS": {"name": "CHIRPS v3.0 final, daily RNL product", "doi": "10.15780/G2JQ0P", "grid_degrees": 0.25},
    "NEX-GDDP-CMIP6": {"name": "NASA NEX-GDDP-CMIP6 v2.0", "doi": "10.7917/OFSG3345", "grid_degrees": 0.25},
    "AgERA5": {"name": "AgERA5 v2.0, averaged from 0.1° to 0.25°", "doi": "10.24381/cds.6c68c9bb", "grid_degrees": 0.25},
    "ERA5": {"name": "ERA5 monthly means", "doi": "10.24381/cds.f17050d7", "grid_degrees": 0.25},
}
SOURCES["NDVI"] = {"name": "PKU GIMMS NDVI V1.2, averaged from 1/12° to 0.25°", "doi": "10.5281/zenodo.8253971", "grid_degrees": 0.25}
SPLIT = "CHIRPS daily amounts are 5-day totals divided with ERA5 timing, so the length of single spells and daily intensities are less certain than totals."
FREE = ("year_anomaly", "free_trend", "dataset_difference", "compound", "projection")             # maps of fields.py, with a period of their own
EARLY = "CHIRPS holds ERA5 rainfall for all of 1981 and about half of 1982 and 1984, because satellite data are missing."


def sources(ds) -> list[str]:
    v = ds.attrs.get("input_variables", "").split(", ")
    if ds.attrs.get("variable") == "projection":
        return ["NEX-GDDP-CMIP6"]
    return [k for k, names in (("CHIRPS", {"pr"}), ("AgERA5", {"tasmax", "tasmin", "vp"}), ("ERA5", {"tas", "tdew", "swvl"}), ("NDVI", {"ndvi"})) if names & set(v)]


def source_line(ds) -> str:
    if ds.attrs.get("variable") == "projection":
        return f"{ds.attrs['source']} (doi:{ds.attrs['doi']}), {ds.attrs['licence']}".replace("0.25 degree", "0.25° grid")
    kind = {"NDVI": "Vegetation", "CHIRPS": "Rainfall", "AgERA5": "Temperature and humidity" if "vp" in ds.attrs.get("input_variables", "").split(", ") else "Temperature", "ERA5": "Soil moisture" if "swvl" in ds.attrs.get("input_variables", "") else "Temperature and humidity" if "tdew" in ds.attrs.get("input_variables", "") else "Temperature"}
    return ". ".join(f"{kind[k]}: {SOURCES[k]['name']} (doi:{SOURCES[k]['doi']})" for k in sources(ds)) + ("" if {"AgERA5", "NDVI"} & set(sources(ds)) else ", 0.25° grid") + ds.attrs.get("second_source", "")


def _months() -> str:
    return "; ".join(f"{z[0]} {st.typeset(rainy_season.months_name(z[1]))}" for z in rainy_season.ZONES)


def _months2() -> str:
    return "; ".join(f"{z[0]} {st.typeset(rainy_season.months_name(z[2]))}" for z in rainy_season.ZONES if z[2])


def _method(ds, variable, p) -> list[str]:
    subject, season = ds.attrs.get("variable", variable), ds.attrs.get("season", "annual")
    out = []
    if subject in FREE:
        k, base = ds.attrs["index"], st.typeset(ds.attrs["baseline"])
        if subject == "year_anomaly":
            out += [f"Normal is the mean of {base}. The map shows one year; it is no trend and was not tested."]
        elif subject == "projection":
            out += [f"One climate model, compared with its own {base} and not with observed years. Other models can give another size and even another sign of change, above all for rainfall. The change was not tested. {ds.attrs['scenario']} is a scenario with very high emissions, not a forecast."]
            out += [st.typeset(ds.attrs["model_note"])] if "model_note" in ds.attrs else []
            out += [ds.attrs["values_removed_text"]] if "values_removed_text" in ds.attrs else []
            return out + ([f"The index is {k}. {registry.get(k).definition}"] if k not in ("rainfall", "tmax", "tmin") else [])
        elif subject == "dataset_difference":
            rain = k == "rainfall"
            out += [("Both data sets were compared on cells of 1°, so 16 grid cells share one value. CHIRPS and GPCC share rain gauges and are not independent; where no gauge reports, GPCC is filled from the surroundings." if rain else
                     "AgERA5 is made from ERA5, so the two are not independent; the mean of its daily maximum and minimum is not the mean of all hours."), "Agreement does not show that either data set is right."]
            if variable == "reliability":
                from . import fields
                from .knowledge import AGREES
                out += [f"The weakest of four points decides. Gauges: good if the 1° cell has one in at least half of the recent months, partial if only in 1981–1990. Correlation of yearly values: good from {AGREES[0]}, weak below {AGREES[1]}. Means: good within {fields.MEAN_DIFF[0]} %, weak beyond {fields.MEAN_DIFF[1]} %. Trends: partial at most if their 95 % intervals do not overlap.",
                        "The limits are fixed rules of this program, not a measured accuracy; no national station records were used."]
            return out + ([EARLY] if rain and "1981" in ds.attrs["baseline"] else [])
        elif subject == "compound":
            n, dry = ds.attrs["scale"], k == "hot_dry"
            out += [f"A month counts if its mean daily maximum temperature is above the 90th percentile of the same calendar month in {base} and its SPI-{n} is {'−1 or lower' if dry else '1 or higher'}. Months of a dry season do not count.",
                    "Heat is measured against the baseline, so warming alone makes such months more frequent."]
            return out + (["The map shows a difference of two shares; it is descriptive and was not tested."] if variable == "share_change" else [])
        if k not in ("rainfall", "tmax", "tmin", "tmean"):
            i = registry.get(k)
            return out + [f"The index is {k}. {i.definition}"] + ([SPLIT] if i.required_variables == ["pr"] else [])
        subject = k                                                     # the notes on rainfall and temperature below hold as well
    if subject == "season_onset":
        around = ds.attrs.get("search_windows") == "usual"
        out += [f"Onset is the first day with rain from which {onset.START_DAYS} days bring at least {onset.START_MM:.0f} mm and no {onset.DRY_RUN} dry days in a row (less than 1 mm) follow within {onset.LOOK} days; the search begins one month before " + ("the usual season of each cell, which its mean year " + f"{BASE} shows without fixed months." if around else "the fixed months of each region (" + (_months2() if season == "second" else _months()) + ")."),
                f"The season ends when a soil store of at most {onset.STORE:.0f} mm, which gains the rain and loses {onset.LOSS:.0f} mm a day from the onset on, is empty, not before the first day of the last {'month of the usual season' if around else 'fixed month'}.",
                "A false start is an earlier day with enough rain that is followed by a dry spell of 10 days or more. Means need a date in two thirds of the seasons, trends a date in every season.",
                "The thresholds are the same everywhere and are not those of a crop or a national service. Results can jump " + ("where the usual season of neighbouring cells differs; the main season is the one with more rain, which is not the same one everywhere." if around else "at the borders of the regions."), SPLIT]
        if variable.endswith("_change"):
            out += ["The map shows a difference of two means; it is descriptive and was not tested."]
    elif subject == "usual_season":
        out += [f"The season comes from the mean year of {BASE} alone, without fixed months: it begins when days become wetter than the mean day of the year and ends when they become drier (Liebmann and Marengo 2001). A cell has two seasons where the half-yearly wave of its mean year is stronger than the yearly one; the main season is the one with more rain.",
                "These are dates of the average year, not of a single year and not sowing dates. The method finds a season everywhere, also where it rains all year.", "At the border between one and two seasons, dates can jump."]
    elif subject == "one_month":
        out += [f"Normal is the mean of the same month in {BASE}. Places where the month is usually dry have no percentage and no SPI.", "The map describes one month and is not a forecast."]
    elif subject == "event":
        out += [f"Normal is the mean of the same days in {st.typeset(ds.attrs["baseline"])}. Places that are usually dry at this time have no percentage.", "The map describes the days of one event. It gives no cause and no damage.", SPLIT]
    elif subject == "vegetation":
        out += ["NDVI shows how green the land is. It does not show the amount or the quality of forage and does not tell grass from trees or crops."]
        if variable != "growing_months":
            out += [f"Values are for the growing season of each cell: the months in which its mean NDVI of {st.typeset(ds.attrs['baseline'])} has passed half of the way from the least green to the greenest month."]
        if variable == "vci" or variable.startswith("poor"):
            out += [f"The Vegetation Condition Index places each month between the least green (0) and the greenest (100) value of the same month in {st.typeset(ds.attrs.get('vci_reference', f'{vegetation.FIRST}-{vegetation.LAST}'))}; below {vegetation.POOR:.0f} is called poor."]
        if "change" in variable:
            out += ["The map shows a difference of two periods; it is descriptive and was not tested."]
        if variable.startswith(("slope", "change")):
            out += ["Greening can also come from more carbon dioxide, irrigation and land use, not from rain alone."]
        out += [f"The record ends in {vegetation.LAST}. In cloudy forest many values are filled in, and NDVI hardly rises further where the forest is dense."]
    elif subject == "return_levels":
        k = ds.attrs["index"]
        out += [f"A generalised extreme value distribution was fitted by L-moments to the yearly values of {k} in every cell.", "A level with a return period of 50 years is reached or passed with a chance of 2 % in any one year; it is not a forecast.",
                (f"Yearly values were first moved along Sen’s slope to {ds.attrs['baseline'][-4:]}, so the map describes the climate of that year." if ds.attrs.get("trend_adjusted") == "yes" else "The fit assumes that the climate did not change during the record."),
                "The 90 % limits are in the data file."] + (["CHIRPS smooths heavy rain in space; these levels are not design rainfall.", SPLIT] if k.startswith("Rx") else [])
    elif variable == "SPEI12" and "variable" not in ds.attrs:
        out += [f"SPEI-12 is January–December rainfall minus Hargreaves potential evapotranspiration, in standard units of a log-logistic distribution fitted to {BASE}; values are limited to −3 to 3."]
    elif variable in registry.from_registry():
        i = registry.get(variable)
        out += [f"The index is {variable}. {i.definition}"] + ([SPLIT] if i.required_variables == ["pr"] else [])
    elif variable == "CDD":
        out += ["The index is CDD, the largest number of days in a row with less than 1 mm of rain.",
                "Spells continue across 31 December. Each calendar year takes the greatest length reached on any of its days, so a spell that spans two years can count in both.",
                "Lengths are capped at 365 days in each year; the class ≥365 holds cells that reach the cap in every year, which does not mean that every day of a calendar year was dry.",
                "1981 is left out, because a spell that began before the record would be cut short; a spell still running on 31 December 2025 counts with its length to that day.",
                "The version that splits spells at 31 December is a separate product (CDDcal).", SPLIT]
    elif variable == "CDDcal":
        out += ["The index counts the largest number of days in a row with less than 1 mm of rain inside each calendar year; spells are split at 31 December, as in the district notebooks. CDD, which lets spells continue, is a separate product.", SPLIT]
    elif variable == "PRCPTOT":
        out += ["The index is PRCPTOT: rainfall is summed over the days with at least 1 mm in each calendar year, and these totals are then averaged over the years.", "Rain on days below 1 mm is not included. " + SPLIT]
    elif variable in ("R95p", "R95pTOT"):
        out += [f"The index is {variable}. The threshold of each cell is the 95th percentile of its days with at least 1 mm in {BASE}." + (" Values are the share of the rain on days with at least 1 mm." if variable == "R95pTOT" else ""), SPLIT]
    elif variable in ("Rx5day", "R1mm", "R20mm", "SDII"):
        out += [f"The index is {variable}, calculated for each calendar year" + (" and averaged over the years." if "–" in p.period else "."), SPLIT]
    elif variable in ("TXx", "TXge35", "WSDI"):
        out += [f"The index is {variable}, calculated from daily maximum temperature for each calendar year" + (" and averaged over the years." if "–" in p.period else ".")]
        if variable == "WSDI":
            out += [f"The 90th percentile is that of the calendar day in {BASE}, so later years get slightly more warm-spell days than the warming alone would give."]
    elif n := drought.scale_of(subject):
        fam, sh = subject.rstrip("0123456789"), drought.label(subject)
        out += [f"SPI-{n} is the {n}-month rainfall total, expressed in standard units of a gamma distribution fitted to {BASE}." if fam == "SPI" else
                f"{sh} is the {n}-month {'rainfall minus potential evapotranspiration (' + evaporation.FORMULAS[ds.attrs.get('evaporation', 'hargreaves')] + ')' if fam == 'SPEI' else 'mean soil moisture of the top metre in the ERA5 land model, which was not compared with measurements'}, in standard units of a log-logistic distribution fitted to {BASE}."]
        if fam == "SSMI":
            out += ["ERA5 soil moisture has breaks on 1 January 2000, 2010 and 2015, which are large in dry land; cells with a mean annual rainfall below 600 mm are therefore left out, and small breaks may remain in the others."]
        if n != 12 or fam != "SPI":
            out += [f"Values are limited to −3 to 3, because {SPAN[1] - SPAN[0] + 1} baseline years cannot grade beyond."]
        if n < 12 and fam == "SPI":
            out += [f"A calendar month has no value where its {'rainfall' if n == 1 else f'{n}-month rainfall'} is that of a dry season: a mean below {drought.least_mm(n):.0f} mm, or more than 10 % of the {BASE} totals without rain."]
            if variable not in ("latest", "latest_percentile", subject):
                out += ["Shares and events use the other months only, and an event ends when a dry season begins."]
        if subject != variable and variable not in ("mean", "latest", "latest_percentile", "minimum", "minimum_year") and not variable.startswith(("pct", "change")) and variable != "longest_drought":
            out += [f"A drought event is an unbroken run of months with {sh} below 0 that reaches −1; events count with their whole length if they reach −1 inside the period."]
        if variable == "change_pct_months_le_1":
            out += [st.typeset(drought.baseline_note(n))] if n >= 12 else []
        if variable == "minimum" and n == 12:
            out += [f"Values below −3 cannot be graded with {SPAN[1] - SPAN[0] + 1} baseline years."]
        out += ["In the Congo Basin the number of gauges in CHIRPS has fallen sharply since 1990, so the strength of drought there is uncertain."]
    elif subject == "dry_spells":
        second = season == "second"
        out += ["A dry day has less than 1 mm of rain. Spells are counted only inside fixed months for each region and are cut at the first and last day of the season: " + (_months2() if second else _months()) + ".",
                "Results can jump at the borders of the regions, because the months change there."]
        out += [f"Cells are excluded where the mean {BASE} rainfall of these months is below 75 mm, or where the months hold less than {'60 % of ' if second else ''}an even share of the annual rain (for example 25 % for three months), so they are not a rainy season."
                .replace("(for example 25 % for three months)", "(for three months: 15 % of the year)" if second else "(for three months: 25 % of the year)")]
        if variable.endswith("_change"):
            out += ["The map shows a difference of two means; it is descriptive and was not tested."]
        out += [SPLIT]
    else:
        rain = subject == "rainfall"
        if rain:
            out += ["Totals are those of all days" + (", scaled to a year of 365.25 days." if season == "annual" else " of the season.")]
        else:
            out += [{"tmax": "Values are means of the daily maximum temperature at 2 m.", "tmin": "Values are means of the daily minimum temperature at 2 m.", "tmean": "Values are means of all hours of temperature at 2 m.", "soil_moisture": "Values are the share of the soil volume filled with water in the top metre of the ERA5 land model; they were not compared with measurements. ERA5 soil moisture has breaks on 1 January 2000, 2010 and 2015, which are large in dry land; cells with a mean annual rainfall below 600 mm are therefore left out, and small breaks may remain in the others.",
                     **dict.fromkeys(("humidity", "vpd"), "Values were calculated from monthly mean temperature and dew point; the mean of hourly deficits is higher.")}[subject]]
        if season in ("DJF", "ONDJ"):
            out += [f"{season} is labelled by the year of its January and starts in 1982."]
        if variable in ("change", "change_pct"):
            out += ["The map shows a difference of two means; it is descriptive and was not tested."]
        if rain and ("1981" in p.period or "1982" in p.period):
            out += [EARLY]
        if rain and variable in ("slope_per_decade", "slope_pct_per_decade", "change", "change_pct"):
            out += ["In the Congo Basin the number of gauges in CHIRPS has fallen sharply since 1990, and gauge-only GPCC data show about half of the annual drying there; do not take its size as established."]
        if subject in ("tmax", "tmin"):
            out += ["Against weather stations of NOAA, maximum temperatures of AgERA5 are about 1.6 °C too low and minimum temperatures about 0.6 °C too high (median for 1981–2025); they are not corrected here." + (" The cooling on the coast around Luanda is unverified and may be a fault of the reanalysis." if subject == "tmax" and variable.startswith(("slope", "change")) else "")]
    return out


def _test(L, p) -> list[str]:
    ds, s = L.ds, L.stats
    if not p.significance:
        return []
    n, m = s["cells_significant"], s["cells_tested"]
    limit = s["p_limit"]
    if p.significance == "cv_change_significant":
        how = f"Change was tested by permutation (1,000 shuffles of yearly values divided by the mean of their period) with a Benjamini–Hochberg false discovery rate of 10 % for this map: {n:,} of {m:,} tested cells are significant."
    else:
        plain = "original" in L.path.stem
        how = ("Slopes are Sen’s slopes. They were tested with the Mann–Kendall test " + ("without a correction for autocorrelation, " if plain else "and the Hamed–Rao correction for autocorrelation, which may only widen the variance and never narrow it, ") +
               f"and a Benjamini–Hochberg false discovery rate of 10 % for this map (p ≤ {limit:.4f}): {n:,} of {m:,} tested cells are significant.")
    out = [how]
    if n and L.region_id != "africa":
        out += ["Dots mark significant cells" + (", one dot for each block of 4 × 4 grid cells that holds at least one; the thinning was done after the test." if L.dot_rule.startswith("1") else ".")]
    elif n:
        out += [f"On the main map one dot stands for each block of 4 × 4 grid cells (1° × 1°) that holds at least one significant cell, and sits on the significant cell nearest its centre; the enlarged island views mark every significant cell. Dots of coastal cells are placed on their land part. "
                "The thinning was done after the test. A cell without a dot is therefore not necessarily non-significant; the full flags are in the data file and in the full-density proof."]
    if s["cells_untested"]:
        out += [f"Hatched cells were not tested ({p.untested}): {s['cells_untested']:,} cells. Their colour still shows the calculated value."]
    return out


def caption(L) -> str:
    p, ds = L.product, L.ds
    lines = [f"{p.title}, {L.region}. {p.subtitle.replace(' · ', '; ')}."]
    lines += _method(ds, L.variable, p) + _test(L, p)
    if p.excluded:
        lines += [f"Hatching on white marks cells that are excluded, not missing: {p.excluded} ({L.stats['cells_excluded']:,} cells)."] if L.stats["cells_excluded"] else []
    if L.stats["no_data_shown"]:
        lines += ["Grey land has no data or belongs to an area of undetermined status, which is attributed to no country and not analysed."]
    if p.kind != "categories" and not p.labels:
        lines += [f"Each class includes its lower limit. Class limits: {', '.join(st.number(b, p.kind == 'diverging') for b in p.breaks)}."]
    if p.scale == "adaptive" and p.kind != "categories":
        lines += ["The classes were chosen for this map; do not compare its colours with other maps."]
    notes = [f"{k}: {v}" for k, v in L.notes.items()]
    lines += ["The grid is 0.25° and values are not smoothed or interpolated; cells are clipped to the outline of the region for display only. Pale grey land lies outside the region."] if L.region_id != "africa" else []
    lines += [] if L.region_id != "africa" else ["The grid is 0.25° and values are not smoothed or interpolated; cells are clipped to the coastline for display only. In the enlarged island views the scales differ, and the coastlines add no climate detail."
              + " The Seychelles view shows the inner islands and the Mauritius view the main island only." + (f" {'; '.join(notes)}." if notes else "")]
    lines += [source_line(ds) + f". Projection: Africa Albers Equal Area Conic ({maps.ALBERS}). Boundaries: UN Geospatial (simplified). Lakes: Natural Earth.{regions.credit(L.region_id)} {DISCLAIMER}"]
    return " ".join(lines)


def alt_text(L) -> str:
    p, s = L.product, L.stats
    if p.kind == "categories":
        return f"Map of {L.region} with the {p.title[0].lower()}{p.title[1:]}: " + "; ".join(x.replace("\n", " ") for x in p.labels if x) + "."
    unit = p.key[p.key.find("(") + 1:-1] if "(" in p.key else ""
    num = lambda x: st.number(round(x, 1 if abs(x) < 20 else 0), p.kind == "diverging")
    by = sorted(s["subregion_means"].items(), key=lambda t: t[1])
    out = f"Map of {L.region}: {p.title[0].lower()}{p.title[1:]}{'' if p.title.endswith(p.period) else ', ' + p.period}. "
    if L.variable == "minimum_year":
        return out + f"The median year is {s['median']:.0f}."
    if len(by) == 1:
        out += f"The area mean is {num(by[0][1])}" + (f" ({unit})." if unit else ".")
    elif by:
        out += f"Area means run from {num(by[0][1])} in {by[0][0]} to {num(by[-1][1])} in {by[-1][0]}" + (f" ({unit})." if unit else ".")
    if p.kind == "diverging":
        out += f" {p.up}: {s['area_pct_above_middle']:.0f} % of the mapped area; {p.down.lower()}: {s['area_pct_below_middle']:.0f} %; the rest is in the middle class."
    if p.significance:
        out += f" {s['cells_significant']:,} of {s['cells_tested']:,} tested cells are significant."
    return out


def metadata(L, files: dict) -> dict:
    p, ds = L.product, L.ds
    from importlib.metadata import version
    from pyproj import CRS
    crs = CRS(maps.ALBERS)
    return {
        "title": p.title, "subtitle": p.subtitle, "key": p.key, "variable": L.variable, "period": p.period, "baseline": st.typeset(ds.attrs["baseline"]) if ds.attrs.get("variable") in FREE else BASE, "region": L.region, "series": "Africa climate maps",
        "caption": caption(L), "alt_text": alt_text(L),
        "input": {"file": L.path.name, "folder": L.path.parent.relative_to(maps.OUTPUTS).as_posix(), "data": [SOURCES[k] for k in sources(ds)],
                  "run": {k: (json.loads(v) if k == "settings" else v) for k, v in ds.attrs.items() if k in ("source", "input_years", "input_files_written", "settings", "signature", "tool", "libraries", "created")}},
        "classification": {"limits": p.breaks, "rule": "a class includes its lower limit; the first and last class are open", "scale": p.scale, "colors": p.colors, "labels": p.labels, "cells_per_class": L.stats["cells_per_class"],
                           **({"positive": p.up, "negative": p.down} if p.kind == "diverging" else {})},
        "thresholds": {"arid_mm_per_year": ARID_MM, "season_mm": SEASON_MM, "rainy_season_mm": rainy_season.MIN_SEASON_MM, "dry_day_mm": 1.0},
        "mask": {"excluded": p.excluded or None, "not_tested": p.untested or None, "dots": "one per 4 x 4 block with a significant cell, after testing; every cell in the island views" if p.significance else None},
        "statistics": L.stats, "island_notes": L.notes,
        "projection": {"code": maps.ALBERS, "name": crs.name, "method": crs.coordinate_operation.method_name,
                       "parameters": {x.name: x.value for x in crs.coordinate_operation.params}, "frame_m": dict(zip(("x0", "x1", "y0", "y1"), L.frame))},
        "layers": {"boundaries": "UN Geospatial BNDA_simplified (areas) and BNDL_simplified (lines)", "lakes": "Natural Earth", "disclaimer": DISCLAIMER},
        "page_mm": st.PAGE, "font": st.FONT, "software": {"tool": f"Africa climate tools {__version__}", **{k: version(k) for k in ("matplotlib", "geopandas", "shapely", "pyproj", "numpy")}},
        "map_created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": files,
    }


def subregions(ds, v) -> dict:
    """Area-weighted means of the ECA subregions of which at least a tenth has values."""
    import xarray as xr
    da = xr.DataArray(v, dims=("latitude", "longitude"), coords={"latitude": ds.latitude, "longitude": ds.longitude})
    out = {}
    for g in ("sro_north", "sro_west", "sro_central", "sro_eastern", "sro_southern"):
        _, name, iso = regions.resolve(g)
        w = regions.region_weights(iso, da)
        x = float(regions.zonal_mean(w, da, [g])[0])
        if np.isfinite(x) and w[0][np.isfinite(v).ravel()].sum() > 0.1 * w.sum():          # not from a few cells
            out[name.split(" (")[0]] = round(x, 3)
    return out
