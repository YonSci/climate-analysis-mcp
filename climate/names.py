"""Names of folders and files that people open: date, area and work, for example

outputs/maps/2026-12-29_Rainfall-trends-for-the-water-briefing/2026-12-29_Kenya_rainfall_MAM_trend-per-decade_1981-2025.png

The names of the map collection in outputs/publication/ and of the result files (.nc) are fixed and are not made here.
"""
from __future__ import annotations

import re
import unicodedata
from datetime import date

from .config import BASE_TAG
from .drought import MONTHS, scale_of

SUBJECT = {"tmax": "maximum-temperature", "tmin": "minimum-temperature", "tmean": "mean-temperature", "dry_spells": "dry-spells", "season_onset": "rainy-season", "usual_season": "usual-rainy-season", "soil_moisture": "soil-moisture", "event": "event", "vegetation": "vegetation", "one_month": "month"}
QUANTITY = {"vci": "condition-index", "poor_months": "poor-months", "poor_months_recent": "recent-poor-months", "poor_months_change": "poor-months-change", "growing_months": "growing-season-length", "filled": "filled-values", "gauge_support": "rain-gauges", "second_onset": "second-season-start", "second_cessation": "second-season-end", "second_length": "second-season-length", "second_share": "second-season-share", "mean_historical": "model-past-mean", "mean_future": "model-future-mean", "mean_recent": "recent-mean", "std": "standard-deviation", "cv": "coefficient-of-variation", "cv_change": "coefficient-of-variation-change", "change_pct": "change-percent",
            "slope_per_decade": "trend-per-decade", "slope_pct_per_decade": "trend-percent-per-decade", "longest": "longest-spell", "longest_change": "longest-spell-change",
            "latest_percentile": "December-percentile", "longest_slope_per_decade": "longest-spell-trend-per-decade", "zone": "season-zones", "pct_months_le_1": "months-in-drought-percent", "pct_months_le_1_5": "months-in-severe-drought-percent",
            "pct_months_le_2": "months-in-extreme-drought-percent", "change_pct_months_le_1": "months-in-drought-change", "latest": "December"}


def slug(text: str, longest: int = 60) -> str:
    """Letters, digits and hyphens only, cut at a whole word."""
    t = unicodedata.normalize("NFKD", str(text).replace("’", "").replace("–", "-").replace("'", "")).encode("ascii", "ignore").decode()
    t = re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-")
    if len(t) > longest:
        cut = t[:longest + 1]
        t = (cut.rsplit("-", 1)[0] if "-" in cut else cut[:longest]).strip("-")
    return t


def today() -> str:
    return date.today().isoformat()


def work_folder(work: str | None, region: str, kind: str = "maps") -> str:
    """Folder of one piece of work. The same text on the same day gives the same folder."""
    if work is not None and not slug(work):
        raise ValueError("work must be a short name with letters or digits, for example 'Rainfall trends in Kenya'.")
    return f"{today()}_{slug(work) if work else f'{slug(region)}-{kind}'}"


def report_name(title: str, region: str) -> str:
    t, r = slug(title), slug(region, 40)
    return f"{today()}_{t or 'Climate-report'}" if f"-{r}-".lower() in f"-{t}-".lower() else f"{today()}_{r}_{t or 'Climate-report'}"


def map_name(stem: str, attrs: dict, region: str, variable: str, years, period: str | None) -> str:
    """Name of one map file. stem: name of the result file; years: the averaged years of a yearly file."""
    extra = [q.replace("_", "") for q in re.findall(r"_(?:from|wet)[\d-]+", stem)]
    if years:
        what = [SUBJECT.get(attrs.get("variable"), ""), MONTHS[attrs["month"] - 1] if attrs.get("month") else "", f"{attrs['season']}-season" if attrs.get("variable") == "dry_spells" else "", QUANTITY.get(variable, variable), *extra, "mean" if years[0] != years[1] else ""]
        when = "-".join(str(y) for y in dict.fromkeys(years))
    elif scale_of(attrs.get("variable")):
        what = [attrs["variable"], "Penman-Monteith" if attrs.get("evaporation") == "penman_monteith" else "", "monthly-mean" if variable == "mean" else QUANTITY.get(variable, variable)]
        when = attrs["season"][-4:] if variable.startswith("latest") else attrs["season"]
    else:
        v = attrs.get("variable")
        what = [{"year_anomaly": "", "free_trend": "", "dataset_difference": "two-data-sets", "compound": "months", "projection": attrs.get("model", "")}.get(v, SUBJECT.get(v, v or stem)), *([SUBJECT.get(attrs["index"], attrs["index"])] if v in ("year_anomaly", "free_trend", "dataset_difference", "compound", "projection") else []), f"{attrs['season']}-season" if v == "dry_spells" else (attrs["index"] if v == "return_levels" else attrs.get("season", "")), QUANTITY.get(variable, variable), *extra]
        what += ["original-test"] if stem.endswith("_original") and "slope" in variable else []
        when = period or attrs.get("baseline", "")
    part = lambda t: re.sub(r"[^A-Za-z0-9]+", "-", str(t)).strip("-")
    return "_".join([today(), slug(region, 40), *(part(w) for w in what if w), *([part(when)] if when else [])]) + BASE_TAG
