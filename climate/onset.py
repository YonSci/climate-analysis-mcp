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


def every_year(load, zone, start: int, end: int, second: bool = False, progress=None, calendar=None) -> dict:
    """Yearly results of all seasons with complete data. load(year) gives daily rain (day, cell) or None; zone: zone of each cell (-1 = none).
    calendar: the months of each zone; without it the fixed season of rainy_season.ZONES.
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
        for z, months in enumerate(calendar or [q[1 + second] for q in rainy_season.ZONES]):
            cells = np.nonzero(zone == z)[0]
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


LONGEST = 9                     # months: a longer usual season is no season to search in


def usual_windows(first, length) -> tuple[np.ndarray, list]:
    """Search months of each cell from the usual start (day of the year, 0 = 1 January) and length (days) of its season: the month of its start to the month of its end, at least three.
    Gives the number of the window of each cell (-1 = no season, or one of more than nine months) and the months of every window."""
    first, length = np.asarray(first, float), np.asarray(length, float)
    known, out, windows = np.isfinite(first) & np.isfinite(length), np.full(len(first), -1), {}
    month = pd.date_range("2001-01-01", periods=365).month.values
    for i in np.flatnonzero(known):
        a, last = int(first[i]) % 365, int(first[i]) % 365 + int(length[i]) - 1
        n = max((month[last % 365] - month[a]) % 12 + 1 + 12 * (length[i] > 330), 3)
        if n <= LONGEST:
            out[i] = windows.setdefault(tuple(int((month[a] + k - 1) % 12 + 1) for k in range(n)), len(windows))
    return out, list(windows)


def day_name(x) -> str:
    """'12 June' for a day counted from 1 January."""
    d = pd.Timestamp(2001, 1, 1) + pd.Timedelta(days=int(round(float(x))))
    return f"{d.day} {d:%B}"


# ------------------------------------------------------------------ the usual season, from the mean year alone

SMOOTH, MINDAYS = 30, 365


def _pairs(c, most: int = 2) -> list[tuple[int, int]]:
    """The largest rises of a circular curve, as (day of the low, day of the next high). Small waves are removed one after another, the smallest first."""
    n = len(c)
    step = np.sign(np.diff(np.r_[c, c[0]]))
    for i in range(1, 2 * n):                               # flat parts continue the direction before them
        if step[i % n] == 0:
            step[i % n] = step[i % n - 1]
    turn = [i for i in range(n) if step[i - 1] != step[i]]                       # a low or a high at day i
    while len(turn) > 2 * most:
        size = [abs(c[turn[k]] - c[turn[(k + 1) % len(turn)]]) for k in range(len(turn))]
        k = int(np.argmin(size))
        gone = {turn[k], turn[(k + 1) % len(turn)]}
        turn = [q for q in turn if q not in gone]
    lows = [k for k, q in enumerate(turn) if step[q] > 0]
    return [(turn[k], turn[(k + 1) % len(turn)]) for k in lows]


def usual_seasons(rain) -> dict:
    """The rainy seasons of the mean year, without any fixed months (Liebmann and Marengo 2001; two seasons as in Dunning and others 2016).

    rain: mean daily rain of the 365 calendar days (day, cell). The sum of (rain - mean of the year) falls while days are drier than the mean and rises while they
    are wetter: the season begins on the day after its lowest point and ends on its highest. A cell has two seasons if the half-yearly wave of its mean year
    is stronger than the yearly one; then the sum is smoothed over 30 days and its two largest rises are the seasons. The first of them is the one with more rain.
    Days count from 1 January = 0; a length counts both ends.
    """
    rain = np.asarray(rain, "float64")
    n, m = rain.shape
    if n != MINDAYS:
        raise ValueError("The mean year must have 365 days.")
    wave = np.abs(np.fft.rfft(rain, axis=0))[1:3]
    total = rain.sum(0)
    good = np.isfinite(total) & (total > 0)
    two = good & (wave[1] > wave[0])
    c = np.cumsum(rain - rain.mean(0), 0)
    out = {k: np.full(m, np.nan) for k in ("onset", "cessation", "length", "share", "second_onset", "second_cessation", "second_length", "second_share")}
    w = np.arange(-(SMOOTH // 2), SMOOTH // 2 + 1)
    weight = np.ones(len(w))
    weight[[0, -1]] = 0.5                                   # 30 days, centred
    soft = np.full(c.shape, np.nan)
    if two.any():
        soft[:, two] = sum(g * np.roll(c[:, two], -int(k), 0) for k, g in zip(w, weight)) / weight.sum()
    at = np.arange(m)
    low, high = np.where(good, np.nan_to_num(c).argmin(0), 0), np.where(good, np.nan_to_num(c).argmax(0), 0)
    length = (high - low - 1) % n + 1
    out["onset"][good], out["cessation"][good], out["length"][good] = ((low + 1) % n)[good], high[good], length[good]
    out["share"][good] = (100 * (c[high, at] - c[low, at] + length * rain.mean(0)) / np.where(good, total, 1))[good]
    seasons = np.where(good, 1.0, np.nan)
    for i in np.flatnonzero(two):
        found = _pairs(soft[:, i])
        if len(found) < 2:
            continue
        parts = []
        for a, b in found:
            days = (b - a - 1) % n + 1
            parts.append((100 * rain[(a + 1 + np.arange(days)) % n, i].sum() / total[i], (a + 1) % n, b, days))
        parts.sort(key=lambda q: -q[0])
        seasons[i] = 2
        for head, (share, a, b, days) in zip(("", "second_"), parts):
            out[f"{head}onset"][i], out[f"{head}cessation"][i], out[f"{head}length"][i], out[f"{head}share"][i] = a, b, days, share
    return out | {"seasons": seasons}


def middle_day(days, weight) -> tuple[float, float]:
    """Mean of dates on the circle of the year, so that 20 December and 10 January meet at the turn of the year, and how close together the dates are (1 = all on one day, 0 = all over the year)."""
    z = (np.exp(2j * np.pi * np.asarray(days, float) / 365) * weight).sum() / np.sum(weight)
    return float(np.angle(z) * 365 / (2 * np.pi) % 365), float(np.abs(z))
