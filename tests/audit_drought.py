"""Independent check of the drought events and the rainy-season dry spells at single places.

Uses plain loops and SciPy's gamma fit, none of the project's calculation code, on the stored daily rainfall.
Run after the two Africa analyses: python tests/audit_drought.py
"""
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
SITES = {  # name: (lat, lon, main season months, second season months)
    "Niamey": (13.5, 2.1, (6, 7, 8, 9), None), "Accra hinterland": (6.6, -1.6, (4, 5, 6, 7), (9, 10, 11)),
    "Addis Ababa": (9.0, 38.7, (6, 7, 8, 9), (2, 3, 4, 5)), "Nairobi": (-1.3, 36.9, (3, 4, 5), (10, 11, 12)),
    "Kisangani": (0.6, 25.2, (3, 4, 5), (9, 10, 11)), "Lusaka": (-15.4, 28.4, (11, 12, 1, 2, 3), None),
    "Harare": (-17.9, 31.1, (11, 12, 1, 2, 3), None), "Cape Town": (-33.9, 19.0, (5, 6, 7, 8, 9), None),
    "Bangui": (4.4, 18.6, (6, 7, 8, 9), None),
    "Algiers": (36.6, 3.1, (11, 12, 1, 2, 3, 4), None), "Buta": (2.8, 24.7, (3, 4, 5), (9, 10, 11)),
}


def daily():
    lat, lon = (xr.DataArray([s[i] for s in SITES.values()], dims="site") for i in (0, 1))
    parts = []
    for y in range(1981, 2026):
        with xr.open_dataarray(next((ROOT / "data/africa/pr").glob(f"*{y}*.nc"))) as f:
            parts.append(f.sel(latitude=lat, longitude=lon, method="nearest").load().transpose("time", "site").to_pandas())
    return pd.concat(parts)


def spi12(rain):
    x = rain.resample("MS").sum().rolling(12).sum()
    out = x * np.nan
    for m in range(1, 13):
        q = x[x.index.month == m].dropna()
        ref = q[:"2010-12"]
        k, _, scale = stats.gamma.fit(ref[ref > 0], floc=0)
        zero = (ref == 0).mean()
        out[q.index] = stats.norm.ppf(zero + (1 - zero) * stats.gamma.cdf(q, k, scale=scale))
    return out.dropna()


def events(spi):
    """Months in a row below zero with at least one month of -1 or lower since 2011."""
    groups = [spi[[t for t, _ in g]] for below, g in groupby(spi.items(), key=lambda p: p[1] < 0) if below]
    return [g for g in groups if (g["2011":] <= -1).any()]


def seasons(rain, months):
    for y in range(1981, 2026):
        parts = [rain[(rain.index.year == (y - 1 if m > months[-1] else y)) & (rain.index.month == m)] for m in months]
        if all(len(p) for p in parts):
            yield y, [len(list(g)) for dry, g in groupby(pd.concat(parts) < 1) if dry]


rain, bad = daily(), 0
D = xr.open_dataset(ROOT / "outputs/drought/africa/SPI12_monthly_2011_2025.nc")
R = {k: xr.open_dataset(ROOT / f"outputs/rainy_season/africa/dry_spells_{k}_1981_2025.nc") for k in ("main", "second")}
for i, (name, (lat, lon, *calendar)) in enumerate(SITES.items()):
    here = dict(latitude=lat, longitude=lon, method="nearest")
    s = spi12(rain[i]); e = events(s); d = D.sel(**here); now = s["2011":]
    want = {"events": len(e), "minimum": now.min(), "minimum_year": now.idxmin().year, "pct_months_le_1": 100 * (now <= -1).mean(), "latest": now.iloc[-1],
            "longest_event": max(map(len, e), default=0), "max_severity": max((-g.sum() for g in e), default=0)}
    text = "no event"
    if e:
        big = max(e, key=len)
        want |= {"longest_event_start": int(big.index[0].strftime("%Y%m")), "longest_event_end": int(big.index[-1].strftime("%Y%m"))}
        text = f"{len(e)} events, longest {len(big)} months ({big.index[0]:%Y-%m} to {big.index[-1]:%Y-%m})"
    off = [(k, v, float(d[k])) for k, v in want.items() if abs(v - float(d[k])) > 0.02 * max(1, abs(v)) * (k in ("max_severity", "minimum", "latest", "pct_months_le_1"))]
    for k, months in zip(("main", "second"), calendar):
        r = R[k].sel(**here)
        if months is None or np.isnan(float(r.longest)):
            continue
        q = dict(seasons(rain[i], months)); new, old = [[v for y, v in q.items() if a <= y <= b] for a, b in ((2011, 2025), (1981, 2010))]
        f = {"longest": lambda v: max(v, default=0), "spells_7": lambda v: sum(n >= 7 for n in v), "spells_10": lambda v: sum(n >= 10 for n in v), "seasons_with_15": lambda v: 100 * any(n >= 15 for n in v)}
        for var, g in f.items():
            a, b = np.mean([g(v) for v in new]), np.mean([g(v) for v in old])
            off += [(k, var, x, float(y)) for x, y in ((a, r[var]), (a - b, r[f"{var}_change"])) if abs(x - float(y)) > 1e-3]
    bad += bool(off)
    print(f"{name:17s} {'agrees' if not off else off}   {text}, minimum {now.min():.2f} in {now.idxmin():%Y-%m}")
print("all sites agree" if not bad else f"{bad} sites differ")
sys.exit(bool(bad))
