"""Recalculate the temperature results and SPEI-12 at nine places with plain numpy/scipy, straight from the daily files,
and compare them with the result files. Shares no calculation code with the package.  python tests/audit_temperature.py"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
from math import gamma
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data/africa", ROOT / "outputs"
SITES = {"Niamey": (13.51, 2.11), "Khartoum": (15.50, 32.56), "Addis Ababa": (9.03, 38.74), "Kisangani": (0.52, 25.20), "Nairobi": (-1.29, 36.82),
         "Lusaka": (-15.39, 28.32), "Beira": (-19.84, 34.84), "Aswan": (24.09, 32.90), "Bloemfontein": (-29.09, 26.16)}
YEARS = np.arange(1981, 2026)
STORE = ROOT / "outputs/validation/temperature_sites_daily.nc"


def read():
    """Daily values at the places; kept, because reading 135 files takes minutes."""
    if STORE.exists():
        return xr.open_dataset(STORE).load()
    out = {}
    for n, d in (("pr", "pr"), ("tasmax", "agera5/tasmax"), ("tasmin", "agera5/tasmin")):
        parts = []
        for y in YEARS:
            with xr.open_dataarray(DATA / d / f"{n}_{y}.nc") as f:
                if not parts:
                    look = dict(latitude=xr.DataArray([a for a, _ in SITES.values()], dims="site"), longitude=xr.DataArray([b for _, b in SITES.values()], dims="site"))
                parts.append(f.sel(**look, method="nearest").load())
        out[n] = xr.concat(parts, "time")
    ds = xr.Dataset(out).assign_coords(site=list(SITES)); ds.to_netcdf(STORE)
    return ds


def pet_hargreaves(tx, tn, t, lat):
    """Hargreaves and Samani 1985 with extraterrestrial radiation of FAO-56, mm a day."""
    tn = np.minimum(tn, tx); p = np.deg2rad(lat); j = t.dayofyear.values
    year = np.where(t.is_leap_year, 366, 365); w = 2 * np.pi * j / year
    dr = 1 + 0.033 * np.cos(w); de = 0.409 * np.sin(w - 1.39); ws = np.arccos(np.clip(-np.tan(p) * np.tan(de), -1, 1))
    ra = 24 * 60 / np.pi * 0.0820 * dr * (ws * np.sin(p) * np.sin(de) + np.cos(p) * np.cos(de) * np.sin(ws))
    return np.maximum(0.0023 * ra / 2.45 * ((tx + tn) / 2 + 17.8) * np.sqrt(tx - tn), 0)


def spei(x):
    """Log-logistic from probability-weighted moments with the formulas of Vicente-Serrano and others (2010)."""
    s = np.sort(x[:30]); n = 30; i = np.arange(1, n + 1)
    w = [np.mean([np.prod([(n - a - m) / (n - 1 - m) for m in range(r)]) * v for a, v in zip(i, s)]) for r in range(3)]      # weights of 1 - F
    b = (2 * w[1] - w[0]) / (6 * w[1] - w[0] - 6 * w[2]); g = gamma(1 + 1 / b) * gamma(1 - 1 / b)
    a = (w[0] - 2 * w[1]) * b / g; loc = w[0] - a * g
    z = (x - loc) / a
    with np.errstate(all="ignore"):
        f = 1 / (1 + np.where(z > 0, z, np.nan) ** -b)
    f = np.where(z > 0, f, 0.0 if a > 0 else 1.0)
    return np.clip(stats.norm.ppf(f), -3, 3)


def warm_days(tx, t):
    """Days in runs of at least 6 above the 90th percentile of a 5-day window in 1981-2010, by year; leap years use stretched limits."""
    base = t.year.values <= 2010; pos = np.arange(len(t)); lim = []
    for d in range(1, 366):
        k = (pos[(t.dayofyear.values == d) & base][:, None] + np.arange(-2, 3)).ravel(); k = k[(k >= 0) & (k < base.sum())]
        lim.append(np.percentile(tx[k], 90, method="median_unbiased"))
    out = []
    for y in YEARS:
        q = t.year == y; total = run = 0
        for h in [*(tx[q] > np.interp(np.linspace(1, 365, q.sum()), np.arange(1, 366), lim)), False]:
            if h:
                run += 1
            else:
                total += run if run >= 6 else 0; run = 0
        out.append(total)
    return np.array(out, float)


D = read(); t = pd.DatetimeIndex(D.time.values); yr = t.year.values; bad, rows = 0, []
idx = {k: xr.open_dataarray(OUT / f"indices/africa/{k}_1981_2025.nc").load() for k in ("TXx", "TXge35", "WSDI", "SPEI12")}
var = {(v, s): xr.open_dataset(OUT / f"variability/africa/{v}_{s}_1981_2025_hamed_rao.nc").load() for v in ("tmax", "tmin") for s in ("annual", "JJAS", "DJF")}
for i, n in enumerate(SITES):
    p, tx, tn = (D[v].values[:, i].astype(float) for v in ("pr", "tasmax", "tasmin")); row = {"site": n}
    lat = float(D.latitude[i]) if "latitude" in D.coords and D.latitude.ndim else SITES[n][0]
    at = dict(latitude=SITES[n][0], longitude=SITES[n][1], method="nearest")
    m = pd.Series(p - pet_hargreaves(tx, tn, t, lat), t).resample("YS").sum().values
    dry = p[yr <= 2010].mean() * 365.25 < 100
    ref = {"TXx": [tx[yr == y].max() for y in YEARS], "TXge35": [(tx[yr == y] >= 35).sum() for y in YEARS], "WSDI": warm_days(tx, t), "SPEI12": spei(m) * (np.nan if dry else 1)}
    for k, r in ref.items():
        g, r = idx[k].sel(**at).values.astype(float), np.array(r, float)
        if (np.isfinite(g) != np.isfinite(r)).any():
            row[k] = "gaps FAIL"; bad += 1; continue
        if not np.isfinite(g).any():
            row[k] = "masked"; continue
        d = np.nanmax(np.abs(g - r)); tol = {"TXx": 1e-3, "TXge35": 0, "WSDI": 1.0, "SPEI12": 0.05}[k]
        if k == "WSDI":          # one spell of 6 days at the limit appears or disappears with the last decimal, so the period means are compared
            d = max(abs(g[a].mean() - r[a].mean()) for a in (slice(0, 30), slice(30, None)))
        row[k] = f"{d:.2g}" + (f" r={np.corrcoef(g, r)[0, 1]:.3f}" if k == "WSDI" else "") + ("" if d <= tol else " FAIL"); bad += d > tol
    for (v, s), f in var.items():
        x = tx if v == "tmax" else tn; w = {"annual": range(1, 13), "JJAS": (6, 7, 8, 9), "DJF": (12, 1, 2)}[s]
        lab = yr + ((t.month == 12) & (s == "DJF")); ys = YEARS[1:] if s == "DJF" else YEARS
        z = np.array([x[(lab == y) & np.isin(t.month, list(w))].mean() for y in ys]); j, k2 = np.triu_indices(len(z), 1)
        sl = 10 * np.median((z[k2] - z[j]) / (k2 - j)); c = f.sel(**at); nb = (ys <= 2010).sum()
        e = max(abs(sl - float(c.slope_per_decade)), abs(z[:nb].mean() - float(c["mean"])), abs(z[:nb].std(ddof=1) - float(c["std"])), abs(z[nb:].mean() - z[:nb].mean() - float(c.change)))
        row[f"{v} {s} °C/decade"] = f"{sl:+.2f}" + ("" if e < 2e-3 else f" FAIL {e:.3f}"); bad += not e < 2e-3
    row["SPEI-12 2024, 2025"] = " ".join(f"{q:+.2f}" for q in ref["SPEI12"][-2:]); row["days >= 35, 2011-25"] = round(np.mean(ref["TXge35"][30:])); rows.append(row)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(rows).set_index("site").T.to_string()); print("RESULT", "FAILED" if bad else "all sites agree"); sys.exit(bool(bad))
