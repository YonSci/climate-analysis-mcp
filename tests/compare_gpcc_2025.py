"""December 2025 SPI-12 of CHIRPS v3 against the gauge-only GPCC Monitoring Product v2022 (1 degree, 1982-2025).
GPCC fills cells without gauges from the surroundings and the long-term mean, which hides droughts. So only cells with a gauge in at least
half of the months of 2025 are compared, and a country needs such cells on at least a quarter of its area.
Needs the 528 monthly files in data/raw/compare/mon.   python tests/compare_gpcc_2025.py  ->  outputs/validation/"""
import gzip, io, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from climate import analysis, drought, regions
RAW, OUT, Y = ROOT / "data/raw/compare", ROOT / "outputs/validation", range(1982, 2026)
time = pd.date_range("1982-01-01", periods=12 * len(Y), freq="MS")
small = RAW / "gpcc_monitoring_africa.nc"
if not small.exists():
    parts = []
    for t in time:
        f = RAW / "mon" / f"monitoring_v2022_10_{t:%Y_%m}.nc.gz"
        with xr.open_dataset(io.BytesIO(gzip.decompress(f.read_bytes())), engine="scipy", decode_times=False) as d:
            x = d[["p", "s"]].squeeze(drop=True).sortby("lat").sortby("lon").sel(lat=slice(-36, 38), lon=slice(-26, 58)).load()
        parts.append(x.expand_dims(time=[t]))
    xr.concat(parts, "time").rename(p="precip", s="gauge", lat="latitude", lon="longitude").to_netcdf(small)
g = xr.open_dataset(small).load()
assert g.sizes["time"] == len(time) and float(g.precip.min()) >= 0
c = xr.concat([analysis._monthly("pr", y).rename(month="time").assign_coords(time=pd.date_range(f"{y}-01-01", periods=12, freq="MS")) for y in Y], "time")
n = c.isel(time=0).notnull().coarsen(latitude=4, longitude=4).sum()
c = c.coarsen(latitude=4, longitude=4).mean().where(n >= 8)
assert np.allclose(c.latitude, g.latitude) and np.allclose(c.longitude, g.longitude)
both = c.notnull().all("time") & g.precip.notnull().all("time")
data = {"CHIRPS": c.where(both), "GPCC": g.precip.where(both)}
spi = {k: drought.monthly_spi12(x).isel(time=-1) for k, x in data.items()}
gdf = regions.countries(); W = regions.overlap_weights(gdf, c.latitude.values, c.longitude.values, res=1.0)
gauged = ((g.gauge.sel(time="2025") >= 1).sum("time") >= 6).values
wet = (data["CHIRPS"].sel(time=slice("1982", "2010")).mean("time") * 12 >= analysis.ARID_MM).values & both.values
rows = []
for iso, w in zip(gdf.iso3, W):
    w = w.reshape(both.shape) * wet; area = w.sum(); w = w * gauged
    if (w > 0).sum() < 3 or w.sum() < 0.25 * area:
        continue
    row = {"iso3": iso, "cells": int((w > 0).sum()), "gauged_area_pct": 100 * w.sum() / area}
    for k, x in data.items():
        m = xr.DataArray(np.nansum(x.values * w, axis=(1, 2)) / w.sum(), dims="time", coords={"time": time})
        y = m.groupby("time.year").sum(); base = float(y.sel(year=slice(1982, 2010)).mean())
        s = drought.monthly_spi12(m.expand_dims(latitude=[0], longitude=[0]).transpose("time", "latitude", "longitude")).values.ravel()
        row |= {f"{k}_2025_pct": 100 * (float(y[-1]) / base - 1), f"{k}_spi12": s[-1], f"{k}_area_drought_pct": 100 * float((w * (spi[k].values <= -1)).sum() / w.sum()),
                f"{k}_rank_of_44": int((y <= y[-1]).sum())}
    rows.append(row)
t = pd.DataFrame(rows).round(2).sort_values("CHIRPS_spi12"); t.to_csv(OUT / "chirps_vs_gpcc_december_2025.csv", index=False)
W1 = np.cos(np.deg2rad(np.broadcast_to(c.latitude.values[:, None], wet.shape)))
for name, q0 in (("cells with gauges", wet & gauged), ("cells without", wet & ~gauged)):
    a, b, w = spi["CHIRPS"].values[q0], spi["GPCC"].values[q0], W1[q0]
    ok = np.isfinite(a) & np.isfinite(b); p = lambda q: round(100 * float(w[q & ok].sum() / w[ok].sum()), 1)
    print(f"{name}: {ok.sum()} cells, {100 * w.sum() / W1[wet].sum():.0f} % of the area, correlation {np.corrcoef(a[ok], b[ok])[0, 1]:.2f}, SPI-12 of -1 or lower: "
          f"CHIRPS {p(a <= -1)} %, GPCC {p(b <= -1)} %, both {p((a <= -1) & (b <= -1))} %")
for iso in ("COD", "COG", "AGO", "ZMB", "ZWE", "MWI", "MOZ", "BWA", "NAM", "ZAF", "MDG", "TZA"):
    q = W[list(gdf.iso3).index(iso)].reshape(both.shape) * wet
    print(iso, f"gauged area {100 * (q * gauged).sum() / q.sum():.0f} %", end="; ")
print(); print(t.to_string(index=False))
