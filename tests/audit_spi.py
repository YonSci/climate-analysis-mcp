"""Independent check of the SPI over 1 to 48 months at single places: SciPy's gamma fit and plain loops on the stored daily rainfall.

    python tests/audit_spi.py            every SPI*_monthly_2011_2025.nc and SPI*_MONTH_1981_2025.nc in outputs/drought/africa
"""
import re
import sys
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
PLACES = {"Niamey": (13.6, 2.1), "Addis Ababa": (9.1, 38.7), "Nairobi": (-1.3, 36.9), "Kisangani": (0.6, 25.2), "Lusaka": (-15.4, 28.4), "Cape Town": (-33.9, 19.1), "Algiers": (36.6, 3.1), "Bangui": (4.4, 18.6)}
MONTHS = pd.date_range("2000-01-01", periods=12, freq="MS").month_name().tolist()
lat, lon = (xr.DataArray([p[i] for p in PLACES.values()], dims="place") for i in (0, 1))
parts = []
for y in range(1981, 2026):
    with xr.open_dataarray(ROOT / f"data/africa/pr/pr_{y}.nc") as f:
        parts.append(f.sel(latitude=lat, longitude=lon, method="nearest").load().transpose("time", "place").to_pandas())
rain = pd.concat(parts).astype(float).resample("MS").sum()
bad = 0


def spi(x, n):
    out = pd.Series(np.nan, x.index)
    total = pd.Series([x.iloc[i - n + 1:i + 1].sum() if i >= n - 1 else np.nan for i in range(len(x))], x.index)
    for m in range(1, 13):
        q = total[total.index.month == m].dropna()
        ref = q[:"2010-12"]
        zero = (ref == 0).mean()
        if n < 12 and (ref.mean() < 25 * n / 3 or zero > 0.1):
            continue
        k, _, scale = stats.gamma.fit(ref[ref > 0], floc=0)
        out[q.index] = stats.norm.ppf(zero + (1 - zero) * stats.gamma.cdf(q, k, scale=scale))
        if n != 12:                         # 30 years can not grade beyond 3
            out[q.index] = out[q.index].clip(-3, 3)
    return out


for n in (1, 3, 6, 9, 12, 24, 48):
    file = ROOT / f"outputs/drought/africa/SPI{n}_monthly_2011_2025.nc"
    if not file.exists():
        print(f"SPI-{n}: no result file")
        continue
    D = xr.open_dataset(file)
    single = [(MONTHS.index(m[1]) + 1, xr.open_dataarray(f)) for f in file.parent.glob(f"SPI{n}_*_1981_2025.nc") if (m := re.match(rf"SPI{n}_([A-Z][a-z]+)_1981", f.name))]
    for i, name in enumerate(PLACES):
        s = spi(rain[i], n)
        now = s["2011":].dropna()
        runs = [[t for t, _ in g] for below, g in groupby(s.items(), key=lambda p: p[1] < 0) if below]
        ev = [s[g] for g in runs if (s[g]["2011":] <= -1).any()]
        old = s[:"2010"].dropna()
        want = {"pct_months_le_1": 100 * (now <= -1).mean(), "pct_months_le_2": 100 * (now <= -2).mean(), "change_pct_months_le_1": 100 * ((now <= -1).mean() - (old <= -1).mean()), "minimum": now.min(), "mean": now.mean(),
                "events": len(ev), "longest_event": max(map(len, ev), default=0), "max_severity": max((-g.sum() for g in ev), default=0), "latest": s.iloc[-1]}
        if n < 12:
            want["months_used"] = now.index.month.nunique()
        d = D.sel(latitude=lat[i], longitude=lon[i], method="nearest")
        off = [(k, round(v, 3), round(float(d[k]), 3)) for k, v in want.items() if not (np.isnan(v) and np.isnan(float(d[k]))) and (not np.isfinite(v) or not abs(v - float(d[k])) <= 0.01 * max(1, abs(v)))]
        for m, x in single:
            a, b = s[s.index.month == m], x.sel(latitude=lat[i], longitude=lon[i], method="nearest").to_pandas()
            a = a[a.index.year >= b.index[0].year].values
            if not np.allclose(a, b.values, atol=0.01, equal_nan=True):
                off.append((MONTHS[m - 1], float(np.nanmax(np.abs(a - b.values)))))
        bad += bool(off)
        print(f"SPI-{n:<2} {name:12} {'agrees' if not off else off}   {now.index.month.nunique():2} months, {len(ev):2} events, longest {want['longest_event']:2}, lowest {now.min():.2f}" + (f", checked for {', '.join(MONTHS[m - 1] for m, _ in single)}" if single else ""))
print("all places agree" if not bad else f"{bad} differences")
sys.exit(bool(bad))
