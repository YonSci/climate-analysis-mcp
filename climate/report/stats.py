"""The arithmetic of the reports. Small functions without files, so every rule can be tested with a few numbers."""
from __future__ import annotations

import numpy as np

from .. import variability


def area_mean(values, area, total=None, min_coverage=0.0) -> dict:
    """Mean over the valid area: sum(value x area) / sum(area with a value). `total` is the area the result should stand for
    (default: all areas given). Below `min_coverage` (%) the mean is withheld, not estimated."""
    v, a = np.asarray(values, float), np.asarray(area, float)
    ok = np.isfinite(v)
    valid = float(a[ok].sum())
    total = float(a.sum()) if total is None else float(total)
    cover = 100 * valid / total if total > 0 else 0.0
    mean = float((v[ok] * a[ok]).sum() / valid) if valid > 0 else np.nan
    return {"mean": mean if cover >= min_coverage else np.nan, "coverage_pct": cover, "valid_area": valid, "withheld": bool(cover < min_coverage or not valid)}


def area_shares(flag, slope, area, total) -> dict:
    """Areas of a trend map. flag: 1 significant, 0 tested without a detected trend, -1 not tested, NaN no data.
    Shares of significance are of the tested area; the other areas are stated next to it."""
    f, s, a = np.asarray(flag, float), np.asarray(slope, float), np.asarray(area, float)
    up, down, none = (float(a[q].sum()) for q in ((f == 1) & (s > 0), (f == 1) & (s < 0), (f == 0) | ((f == 1) & (s == 0))))
    tested, untested = up + down + none, float(a[f == -1].sum())
    pct = lambda x, of: 100 * x / of if of > 0 else np.nan
    return {"tested_area": tested, "outside_area": float(total) - tested, "tested_pct": pct(tested, total), "untested_pct": pct(untested, total),
            "no_data_pct": pct(float(total) - tested - untested, total), "up_pct": pct(up, tested), "down_pct": pct(down, tested), "none_pct": pct(none, tested)}


def threshold_shares(values, limits=(-1.0, -1.5, -2.0)) -> dict:
    """Share of the valid values at or below each limit. The shares are nested: the first includes the others."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return {x: 100 * float((v <= x).mean()) if len(v) else np.nan for x in limits}


def runs(values, limit=-1.0) -> dict:
    """Unbroken runs of months at or below the limit. A missing month ends a run."""
    n = longest = count = now = 0
    for x in values:
        if np.isfinite(x) and x <= limit:
            now, n = now + 1, n + 1
            count += now == 1
            longest = max(longest, now)
        else:
            now = 0
    return {"months": n, "runs": count, "longest": longest}


def difference(ref: float, recent: float, unit: str, min_ref: float = 0.0) -> dict:
    """Recent minus reference. Shares differ in percentage points; a relative change is given only for amounts in mm with a
    reference above `min_ref`, never for temperatures, standardised values or a reference of zero."""
    d = recent - ref
    rel = 100 * d / ref if unit == "mm" and np.isfinite(ref) and ref > 0 and ref >= min_ref else np.nan
    return {"change": d, "unit": "percentage points" if unit.startswith("%") else unit, "change_pct": rel}


def trend(values, years) -> dict:
    """Sen's slope per decade from the real years, 95 % limits, and the p-value of the Mann-Kendall test with the Hamed-Rao correction."""
    return variability.sen_interval(values, years)


def detected(p, alpha=0.10) -> np.ndarray:
    """Which of the regional trends count as detected: Benjamini-Hochberg over the family of tests given."""
    p = np.asarray(p, float)
    return variability.fdr(p, np.isfinite(p), alpha)[0]


# ------------------------------------------------------------------ numbers in text, one rule for all editions
MISSING = "n/a"


def decimals(value: float, unit: str, kind: str) -> int:
    a = abs(value)
    if kind.startswith("given"):            # a figure of the user keeps its own decimals
        return int(kind[5:])
    if unit == "degree days":
        return 0
    if unit == "mm":
        return 0 if a >= 99.5 or (kind in ("mean", "change") and a >= 9.95) else 1
    if unit == "degC":
        return 1 if kind == "mean" else 2
    if unit in ("1", "SD"):
        return 2
    if unit in ("years", "months of record", "cells", "km2", "rank", "day of the year"):
        return 0
    return 1


def show(value, unit: str, kind: str = "mean", signed: bool = False, absolute: bool = False) -> str:
    """The displayed number without its unit: real minus sign, no '-0'."""
    if value is None or not np.isfinite(value):
        return MISSING
    if kind == "p":
        return "<0.001" if value < 0.001 else f"{value:.3f}"
    if kind == "date":                      # days counted from 1 January
        from ..onset import day_name
        return day_name(value)
    v = abs(value) if absolute else value
    t = f"{abs(v):,.{decimals(v, unit, kind)}f}"
    zero = not t.strip("0.,")
    return ("" if zero else "−" if v < 0 else "+" if signed else "") + t


UNIT = {"mm": "mm", "degC": "°C", "%": "%", "percentage points": "percentage points", "days": "days", "1": "", "SD": "standard deviations", "months": "months",
        "events": "events", "years": "years", "mm/day": "mm/day", "km2": "km²", "heatwaves": "heatwaves", "spells": "spells", "degree days": "°C days", "day of the year": "", "rank": ""}


def unit_text(unit: str, decade: bool = False) -> str:
    return UNIT.get(unit, unit) + (" per decade" if decade else "")
