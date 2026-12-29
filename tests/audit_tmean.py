"""ERA5 monthly mean temperature: recalculated with separate code at 9 places, and compared with AgERA5 (Tmax + Tmin) / 2.

Needs outputs/variability/africa/{tmean,tmax,tmin}_annual_1981_2025_hamed_rao.nc and tmean for JJAS and DJF. Ends with exit code 1 on a difference.
"""
import sys
from calendar import monthrange
from itertools import combinations
from pathlib import Path

import netCDF4
import numpy as np
import xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climate import regions

SITES = {"Niamey": (13.51, 2.11), "Khartoum": (15.50, 32.56), "Addis Ababa": (9.03, 38.74), "Kisangani": (0.52, 25.20), "Nairobi": (-1.29, 36.82),
         "Lusaka": (-15.39, 28.32), "Beira": (-19.84, 34.84), "Aswan": (24.09, 32.90), "Bloemfontein": (-29.09, 26.16)}
YEARS = range(1981, 2026)
OUT = ROOT / "outputs/variability/africa"

lat, lon, v = None, None, []
for y in YEARS:
    with netCDF4.Dataset(ROOT / f"data/africa/era5_monthly/tas_{y}.nc") as f:
        lat, lon = f["latitude"][:].filled(), f["longitude"][:].filled()
        v.append(np.stack([f["tas"][:, np.abs(lat - a).argmin(), np.abs(lon - b).argmin()].filled(np.nan) for a, b in SITES.values()], 1))
v = np.stack(v).astype(float)                       # year, month, place


def season(months, before=()):
    out = []
    for i, y in enumerate(YEARS):
        if before and i == 0:
            continue
        parts = [(i - (m in before), m) for m in months]
        d = [monthrange(YEARS[k], m)[1] for k, m in parts]
        out.append(sum(n * v[k, m - 1] for n, (k, m) in zip(d, parts)) / sum(d))
    return np.array(out)


bad = 0
for name, x in (("annual", season(range(1, 13))), ("JJAS", season((6, 7, 8, 9))), ("DJF", season((12, 1, 2), (12,)))):
    with xr.open_dataset(OUT / f"tmean_{name}_1981_2025_hamed_rao.nc") as f:
        ds = f.load()
    y0 = 2026 - len(x)
    sl = np.array([10 * np.median([(q[j] - q[i]) / (j - i) for i, j in combinations(range(len(q)), 2)]) for q in x.T])
    for i, (place, (a, b)) in enumerate(SITES.items()):
        p = ds.sel(latitude=a, longitude=b, method="nearest")
        d = [abs(float(p["mean"]) - x[:2011 - y0, i].mean()), abs(float(p.change) - (x[2011 - y0:, i].mean() - x[:2011 - y0, i].mean())), abs(float(p.slope_per_decade) - sl[i])]
        ok = max(d) < 1e-3
        bad += not ok
        print(f"{name:6} {place:13} mean {float(p['mean']):5.1f}  change {float(p.change):+.2f}  trend {float(p.slope_per_decade):+.2f}  {'agrees' if ok else f'DIFFERS {d}'}")

f = {k: xr.open_dataset(OUT / f"{k}_annual_1981_2025_hamed_rao.nc").load() for k in ("tmean", "tmax", "tmin")}
print("\nERA5 mean of all hours against AgERA5 (Tmax + Tmin) / 2, Africa, area-weighted")
for k in ("mean", "change", "slope_per_decade"):
    a, b = f["tmean"][k], (f["tmax"][k] + f["tmin"][k]) / 2
    ok = (np.isfinite(a) & np.isfinite(b)).values
    w = regions.region_weights(regions.countries().iso3, a).reshape(ok.shape) * ok
    w /= w.sum()
    a, b = np.where(ok, a, 0), np.where(ok, b, 0)
    m, n = (w * a).sum(), (w * b).sum()
    r = (w * (a - m) * (b - n)).sum() / np.sqrt((w * (a - m) ** 2).sum() * (w * (b - n) ** 2).sum())
    d = np.abs(a - b)[ok]
    print(f"  {k:17} {m:6.2f} {n:6.2f}  spatial correlation {r:.3f}  median difference {np.median(d):.2f}, 99th percentile {np.quantile(d, .99):.2f} degC")
print("\nall places agree" if not bad else f"\n{bad} differences")
sys.exit(bool(bad))
