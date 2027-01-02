"""Compare CHIRPS v3 with the gauge-only GPCC Analysis Monthly Version 2025 (1 degree, 1981-2024).
Needs the nine 1981-2024 files in data/raw/compare/gpcc and the CHIRPS fill maps and station counts in data/raw/compare/{fill,stn}.
python tests/compare_gpcc.py  ->  outputs/validation/"""
import gzip, re, sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from climate import analysis, drought, regions, variability
RAW, OUT = ROOT / "data/raw/compare", ROOT / "outputs/validation"; OUT.mkdir(parents=True, exist_ok=True)
small = RAW / "gpcc_africa.nc"
if not small.exists():
    parts = []
    for f in sorted((RAW / "gpcc").glob("*.nc.gz")):
        tmp = RAW / "tmp.nc"; tmp.write_bytes(gzip.decompress(f.read_bytes()))
        with xr.open_dataset(tmp) as d:
            parts.append(d[["precip", "precip_infill", "gauge"]].sortby("lat").sel(lat=slice(-36, 38), lon=slice(-26, 58)).load())
        tmp.unlink()
    xr.concat(parts, "time").sortby("time").to_netcdf(small)
g = xr.open_dataset(small).load()
g = g.isel(time=slice(0, 528)); assert g.sizes["time"] == 528, g.sizes                 # 1981-2024, the years of docs/validation.md; python -m climate.gpcc fetches newer months too
g = g.assign_coords(time=pd.date_range("1981-01-01", periods=528, freq="MS")).rename(lat="latitude", lon="longitude")
c = xr.concat([analysis._monthly("pr", y).rename(month="time").assign_coords(time=pd.date_range(f"{y}-01-01", periods=12, freq="MS")) for y in range(1981, 2025)], "time")
n = c.isel(time=0).notnull().coarsen(latitude=4, longitude=4).sum()
c = c.coarsen(latitude=4, longitude=4).mean().where(n >= 8)                       # 1 degree, at least half land
assert np.allclose(c.latitude, g.latitude) and np.allclose(c.longitude, g.longitude)
both = c.notnull().all("time") & g.precip.notnull().all("time")
africa = regions.overlap_weights(regions.countries(), c.latitude.values, c.longitude.values, res=1.0).sum(0).reshape(both.shape)
both = both & xr.DataArray(africa > 0, dims=("latitude", "longitude"))
data = {"CHIRPS v3": c.where(both), "GPCC v2025": g.precip.where(both), "GPCC v2025, gaps infilled": g.precip_infill.where(both)}
BOX = {"Congo Basin 5S-5N 15-30E": (-5, 15, 5, 30), "Eastern DRC 4S-2N 26-30E": (-4, 26, 2, 30), "Sahel 12-17N 15W-35E": (12, -15, 17, 35), "Ethiopia 4-14N 34-42E": (4, 34, 14, 42),
       "Zambia 17-9S 23-33E": (-17, 23, -9, 33), "Angola 17-6S 13-23E": (-17, 13, -6, 23), "Madagascar 25-13S 44-50E": (-25, 44, -13, 50), "Lake Victoria 4S-2N 30-36E": (-4, 30, 2, 36)}
rows, series = [], {}
for b, (s, w, no, e) in BOX.items():
    cut = lambda x: x.sel(latitude=slice(s, no), longitude=slice(w, e))
    gauges = cut(g.gauge.where(both)).sum(["latitude", "longitude"]).resample(time="YS").mean().values
    ref = None
    for k, x in data.items():
        x = cut(x); m = x.weighted(np.cos(np.deg2rad(x.latitude))).mean(["latitude", "longitude"])
        y = m.groupby("time.year").sum(); base = float(y.sel(year=slice(1981, 2010)).mean()); series[(b, k)] = y.values
        spi = drought.monthly_spi12(m.expand_dims(latitude=[0], longitude=[0])).values.ravel()
        t = [variability.trend(y.sel(year=slice(a, None)), "hamed_rao") for a in (1981, 1985)]
        ref = y if ref is None else ref
        rows.append({"region": b, "data": k, "mean_1981_2010_mm": base, "change_2011_2024_pct": 100 * (float(y.sel(year=slice(2011, None)).mean()) / base - 1),
                     "trend_1981_2024": float(t[0].slope_per_decade), "p": float(t[0].p_value), "trend_1985_2024": float(t[1].slope_per_decade), "p_1985": float(t[1].p_value),
                     "2024_pct": 100 * (float(y[-1]) / base - 1), "SPI12_Dec_2024": spi[-1], "rank_2024_driest_of_44": int((y <= y[-1]).sum()),
                     "correlation_with_CHIRPS": float(np.corrcoef(ref, y)[0, 1]), "gauges_1981_1990": gauges[:10].mean(), "gauges_2015_2024": gauges[-10:].mean()})
t = pd.DataFrame(rows).round(2); t.to_csv(OUT / "chirps_vs_gpcc_regions.csv", index=False)
CITY = {"Kisangani": (.52, 25.2), "Mbandaka": (.05, 18.26), "Kindu": (-2.94, 25.92), "Kananga": (-5.9, 22.42), "Kinshasa": (-4.33, 15.31), "Lubumbashi": (-11.66, 27.48)}
rows = []
for k, x in data.items():
    spi = drought.monthly_spi12(x.where(both, drop=False))
    for city, (la, lo) in CITY.items():
        z = x.sel(latitude=la, longitude=lo, method="nearest"); y = z.groupby("time.year").sum(); base = float(y.sel(year=slice(1981, 2010)).mean())
        gg = g.gauge.sel(latitude=la, longitude=lo, method="nearest")
        rows.append({"place": city, "data": k, "mean_1981_2010": base, "2024_mm": float(y[-1]), "2024_mm_change": float(y[-1]) - base, "2024_pct": 100 * (float(y[-1]) / base - 1), "percentile_2024": 100 * float((y < y[-1]).mean()),
                     "SPI12_Dec_2024": float(spi.sel(latitude=la, longitude=lo, method="nearest")[-1]), "months": int(z.notnull().sum()), "gauges_in_cell_81_90": float(gg[:120].mean()), "gauges_in_cell_2024": float(gg[-12:].mean())})
u = pd.DataFrame(rows).round(2).sort_values(["place", "data"]); u.to_csv(OUT / "chirps_vs_gpcc_drc_places.csv", index=False)
A, B = ({k: v.groupby("time.year").sum(skipna=False) for k, v in data.items()}[k] for k in ("CHIRPS v3", "GPCC v2025"))
ch = {k: 100 * (y.sel(year=slice(2011, None)).mean("year") / y.sel(year=slice(1981, 2010)).mean("year") - 1) for k, y in (("CHIRPS", A), ("GPCC", B))}
wet = A.sel(year=slice(1981, 2010)).mean("year") >= 100
gb = g.gauge.where(both).resample(time="YS").mean()
xr.Dataset({"change_chirps": ch["CHIRPS"].where(wet), "change_gpcc": ch["GPCC"].where(wet), "gauges_early": gb[:10].mean("time"), "gauges_late": gb[-10:].mean("time"), "wet": wet}).to_netcdf(OUT / "chirps_vs_gpcc_change.nc")
ok = (wet & both).values; p, q = ch["CHIRPS"].values[ok], ch["GPCC"].values[ok]
pd.set_option("display.width", 260, "display.max_columns", 30); print(t.to_string()); print(u.to_string())
print(f"cells {ok.sum()}: same sign {100 * (np.sign(p) == np.sign(q)).mean():.0f}%, where CHIRPS changes by 5% or more {100 * (np.sign(p) == np.sign(q))[abs(p) >= 5].mean():.0f}%, correlation of change {np.corrcoef(p, q)[0, 1]:.2f}")


def figure():
    import geopandas as gpd, matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
    from pyproj import Transformer
    from climate import maps
    from climate.config import BOUNDARIES, DISCLAIMER
    d = xr.open_dataset(OUT / "chirps_vs_gpcc_change.nc").load()
    X, Y = Transformer.from_crs(4326, maps.ALBERS, always_xy=True).transform(*np.meshgrid(maps._edges(d.longitude.values), maps._edges(d.latitude.values)))
    lines = gpd.read_file(BOUNDARIES / "boundary_lines.geojson").to_crs(maps.ALBERS); land = maps.regions.countries().to_crs(maps.ALBERS).buffer(2000).union_all().buffer(-2000)
    lines = lines[lines.geometry.interpolate(0.5, normalized=True).within(land.buffer(10000))]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.7), dpi=150, layout="constrained")
    def ramp(cols, lev):
        c = [LinearSegmentedColormap.from_list("r", cols)(x) for x in np.linspace(0, 1, len(lev) + 1)]
        return ListedColormap(c[1:-1]).with_extremes(under=c[0], over=c[-1]), BoundaryNorm(lev, len(lev) - 1)
    a, b = ramp(maps.WET, [-30, -20, -10, -5, 5, 10, 20, 30]), ramp(maps.BLUE, [0.1, 0.5, 1, 2, 3, 5, 10])
    for ax, k, t, (cm, no) in zip(axes, ("change_chirps", "change_gpcc", "gauges_early", "gauges_late"), ("CHIRPS v3: change in annual rainfall", "GPCC v2025: change in annual rainfall", "Gauges in GPCC, 1981-1990", "Gauges in GPCC, 2015-2024"), (a, a, b, b)):
        gpd.GeoSeries([land], crs=maps.ALBERS).plot(ax=ax, facecolor="#ffffff", edgecolor="#bdbcb6", hatch="////", lw=0)
        im = ax.pcolormesh(X, Y, np.ma.masked_invalid(d[k].values), cmap=cm, norm=no)
        gpd.GeoSeries([land], crs=maps.ALBERS).boundary.plot(ax=ax, color="#6b6b68", lw=0.6)
        for kind, ls in (("international", "-"), ("undetermined", (0, (2, 2))), ("special", (0, (4, 2, 1, 2)))):
            for q in lines[lines.boundary_type == kind].geometry.explode():
                ax.plot(*q.coords.xy, color="#525252", lw=0.45, ls=ls)
        ax.set(xlim=(-4.75e6, 4.2e6), ylim=(-4.4e6, 4.3e6), xticks=[], yticks=[], xlabel="", ylabel=""); ax.set_aspect("equal"); ax.set_title(t, fontsize=11, loc="left", fontweight="bold")
        for q in ax.spines.values():
            q.set(color="#c9c8c3", lw=0.6)
        if k in ("change_gpcc", "gauges_late"):
            cb = fig.colorbar(im, ax=axes[:2] if k == "change_gpcc" else axes[2:], orientation="horizontal", shrink=0.6, extend="both", ticks=no.boundaries, pad=0.02, aspect=40)
            cb.ax.set_xticklabels([f"{z:g}" for z in no.boundaries]); cb.set_label("% change, 2011-2024 compared with 1981-2010" if k == "change_gpcc" else "average number of gauges per 1° cell and month")
    fig.suptitle("Is the rainfall change in CHIRPS supported by gauge-only data?", x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.supxlabel("CHIRPS v3.0 (doi:10.15780/G2JQ0P) averaged to 1°; GPCC Analysis Monthly Version 2025, 1°, Deutscher Wetterdienst. Hatched: mean annual rainfall below 100 mm, or less than half land. Projection: Africa Albers Equal Area.\n" + DISCLAIMER, fontsize=8, x=0.01, ha="left", color="#5f5f5b")
    fig.savefig(OUT / "chirps_vs_gpcc.png")


figure()
