"""Onset, cessation, length and false onset of the rainy season, in every cell and year.

Onset (after Sivakumar 1988): the first day with rain from which three days bring at least 20 mm and no 10 dry days in a row follow within
30 days. The search begins one month before the fixed season of the region (rainy_season.ZONES) and ends with its last but one month.
False onset: an earlier day brings the 20 mm, but a dry spell of 10 days or more follows within the 30 days.
Cessation: from the onset a soil store of at most 100 mm gains the rain and loses 5 mm a day. The season ends on the first day of
the last fixed month or later on which the store is empty; the search goes on for two months after the fixed season.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rainy_season

WET, START_MM, START_DAYS, DRY_RUN, LOOK = 1.0, 20.0, 3, 10, 30
STORE, LOSS, AFTER = 100.0, 5.0, 2
SETTINGS = {"wet_day_mm": WET, "onset_mm": START_MM, "onset_days": START_DAYS, "dry_run_days": DRY_RUN, "look_ahead_days": LOOK, "store_mm": STORE, "loss_mm_per_day": LOSS, "months_after": AFTER}
NAMES = ("onset", "cessation", "length", "false_onset", "no_onset")


def window(months, year: int):
    """First day of the search, last possible onset, first possible cessation, last day of the search; the season is labelled by the year of its last month."""
    end = pd.Period(f"{year}-{months[-1]:02d}", "M")
    start = end - (len(months) - 1)
    return (start - 1).start_time.normalize(), (end - 1).end_time.normalize(), end.start_time.normalize(), (end + AFTER).end_time.normalize()


def one_season(p, last_onset: int, first_end: int) -> dict:
    """p: daily rain (day, cell) of one search window. Results as day numbers from 0; NaN = none."""
    n, m = p.shape
    dry = p < WET
    c = np.concatenate([np.zeros((1, m)), np.cumsum(p, 0, dtype="float64")])
    three = c[np.minimum(np.arange(n) + START_DAYS, n)] - c[:-1]
    run = np.zeros(m, "int32")
    ends = np.zeros((n, m), bool)                   # a dry spell reaches its 10th day here
    for i in range(n):
        run = np.where(dry[i], run + 1, 0)
        ends[i] = run == DRY_RUN
    e = np.concatenate([np.zeros((1, m), "int32"), np.cumsum(ends, 0, dtype="int32")])
    i = np.arange(last_onset + 1)
    # spells that begin after the first day: their 10th day lies 10 to 30 days after it
    broken = (e[np.minimum(i + LOOK + 1, n)] - e[np.minimum(i + DRY_RUN, n)]) > 0
    begin = ~dry[i] & (three[i] >= START_MM)
    good = begin & ~broken
    has = good.any(0)
    onset = np.where(has, good.argmax(0), n)
    false = ((begin & broken) & (i[:, None] < onset)).any(0)
    store, end = np.zeros(m), np.full(m, -1)
    for d in range(n):
        on = d >= onset
        store = np.where(on, np.clip(store + p[d] - LOSS, 0, STORE), 0)
        end = np.where(on & (end < 0) & (d >= first_end) & (store <= 0), d, end)
    end = np.where(end >= 0, end, np.nan)
    first = np.where(has, onset, np.nan)
    return {"onset": first, "cessation": end, "length": end - first, "false_onset": np.where(has, false, np.nan), "no_onset": (~has).astype(float)}


def every_year(load, zone, start: int, end: int, second: bool = False, progress=None) -> dict:
    """Yearly results of all seasons with complete data. load(year) gives daily rain (day, cell) or None; zone: zone of each cell (-1 = none).
    Onset and cessation are days counted from 1 January of the label year (0), so a day in the year before is negative."""
    years = np.arange(start, end + 1)
    out = {k: np.full((len(years), len(zone)), np.nan, "float32") for k in NAMES}
    kept = {}

    def rain(y):
        if y not in kept:
            kept[y] = load(y) if start <= y <= end else None
        return kept[y]
    for i, y in enumerate(years):
        for old in [q for q in kept if q < y - 1]:
            del kept[old]
        for z, (_, *season) in enumerate(rainy_season.ZONES):
            months, cells = season[second], np.nonzero(zone == z)[0]
            if months is None or not len(cells):
                continue
            a, last, first_end, b = window(months, y)
            if a.year < start or b.year > end:
                continue
            parts = []
            for q in range(a.year, b.year + 1):
                x, first = rain(q), pd.Timestamp(q, 1, 1)
                parts.append(x[max((a - first).days, 0):(b - first).days + 1][:, cells])
            r = one_season(np.concatenate(parts), (last - a).days, (first_end - a).days)
            shift = (a - pd.Timestamp(y, 1, 1)).days
            for k, v in r.items():
                out[k][i, cells] = v + shift if k in ("onset", "cessation") else v
        if progress:
            progress(i + 1, len(years))
    return out


def day_name(x) -> str:
    """'12 June' for a day counted from 1 January."""
    d = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(round(float(x))))
    return f"{d.day} {d:%B}"
