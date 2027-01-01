"""SPI-12 and SPI-3 of CHIRPS v3 and of the gauge-only GPCC v2025 at single places: the program against SciPy, for each data set.

    python tests/audit_spi_datasets.py          needs data/africa/pr and data/raw/compare/gpcc_africa.nc
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, drought
from climate.config import DATA

PLACES = {"Niamey": (13.5, 2.5), "Addis Ababa": (9.5, 38.5), "Nairobi": (-1.5, 36.5), "Lusaka": (-15.5, 28.5), "Pretoria": (-25.5, 28.5), "Accra": (6.5, -.5), "Tunis": (36.5, 9.5), "Kisangani": (.5, 25.5)}
lat, lon = (xr.DataArray([p[i] for p in PLACES.values()], dims="place") for i in (0, 1))
g = xr.open_dataset(DATA / "raw/compare/gpcc_africa.nc"); name = next(v for v in g.data_vars if v in ("precip", "p"))
g = g[name].rename({k: v for k, v in (("lat", "latitude"), ("lon", "longitude")) if k in g[name].dims}).sel(time=slice("1981", None)); last = int(g.time.dt.year[-1]) - (int(g.time.dt.month[-1]) < 12); g = g.sel(time=slice(None, str(last)))          # whole years
gpcc = g.sel(latitude=lat, longitude=lon, method="nearest").transpose("time", "place").to_pandas(); gpcc.index = pd.date_range("1981-01-01", periods=len(gpcc), freq="MS")
parts = []
for y in range(1981, last + 1):                                     # straight from the daily files: 16 cells of 0.25 degree make one of GPCC
    with xr.open_dataarray(DATA / f"africa/pr/pr_{y}.nc") as f:
        parts.append(np.stack([f.sel(latitude=slice(a - .5, a + .5), longitude=slice(b - .5, b + .5)).mean(("latitude", "longitude")).values for a, b in PLACES.values()], 1))
days = pd.date_range("1981-01-01", f"{last}-12-31"); chirps = pd.DataFrame(np.concatenate(parts), days).astype(float).resample("MS").sum()


def by_scipy(x, n):
    total = x.rolling(n).sum(); out = pd.Series(np.nan, x.index)
    for m in range(1, 13):
        y = total[total.index.month == m].dropna(); base = y[:"2010"]; dry = (base == 0).mean(); k, _, s = stats.gamma.fit(base[base > 0], floc=0)
        out[y.index] = stats.norm.ppf(dry + (1 - dry) * stats.gamma.cdf(y, k, scale=s))
    return out if n == 12 else out.clip(-3, 3)


bad = 0
for n in (3, 12):
    print(f"SPI-{n}, 1981-{last}\n{'place':12} {'largest difference program - SciPy':>36} {'correlation':>12} {'months of -1 or lower, %':>26}\n{'':12} {'CHIRPS':>18}{'GPCC':>18} {'of the two':>12} {'CHIRPS':>13}{'GPCC':>13}")
    for i, place in enumerate(PLACES):
        got, worst = {}, {}
        for k, t in (("CHIRPS", chirps), ("GPCC", gpcc)):
            x = pd.Series(t.iloc[:, i].values, t.index); s = drought.monthly_spi(xr.DataArray(x.values[:, None, None], dims=("time", "latitude", "longitude"), coords={"time": x.index, "latitude": [0.], "longitude": [0.]}, attrs={"units": "mm"}), n).to_series().droplevel(["latitude", "longitude"])
            w = by_scipy(x, n); ok = s.notna(); got[k] = s; worst[k] = float(np.abs(s[ok] - w[ok]).clip(upper=9)[np.abs(w[ok]) < 5].max())
        both = got["CHIRPS"].notna() & got["GPCC"].notna(); share = [100 * (got[k][both] <= -1).mean() for k in got]; bad += max(worst.values()) > .01
        print(f"{place:12} {worst['CHIRPS']:18.4f}{worst['GPCC']:18.4f} {got['CHIRPS'][both].corr(got['GPCC'][both]):12.2f} {share[0]:13.1f}{share[1]:13.1f}")
print("differences above 0.01:", bad); sys.exit(bool(bad))
