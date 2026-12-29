"""Gate: the package must reproduce the saved Ghana and Zambia results of the district notebooks.

    python tests/validate_notebooks.py Ghana --workers 4
"""
import argparse, sys, time
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import indices, regions, variability

ROOT = Path(__file__).resolve().parents[2]
NC, SHP, REF = ROOT / "netcdf_files", ROOT / "Shapfile", ROOT / "outputs/district_maps"
CFG = {
    "Ghana": dict(files=("ghana_temp_pr_1981_2010_proc.nc", "gh_temp_precip_2010_2024_preprocessed.nc"),
                  shp=f"zip://{SHP}/Ghana/Ghana shapefiles.zip!Gh_260_MMDAs.shp", start=1, wet=None, tag="annual_1981_2024"),
    "Zambia": dict(files=("zm_temp_precip_1981_2010_preprocessed.nc", "zm_temp_precip_2010_2024_preprocessed.nc"),
                   shp=f"zip://{SHP}/Zambia/District.zip!District/Districts.shp", start=7, wet=(11, 12, 1, 2, 3),
                   tag="julyjune_1982_2024"),
}


def main():
    a = argparse.ArgumentParser(); a.add_argument("country", choices=CFG); a.add_argument("--workers", type=int, default=4); a.add_argument("--only", nargs="*")
    a = a.parse_args(); c = CFG[a.country]; t0 = time.time(); bad = 0
    parts = [xr.open_dataset(NC / f)[["pr", "tasmax", "tasmin"]].drop_vars(["lat", "lon"], errors="ignore").load() for f in c["files"]]
    valid = parts[0].pr.isel(time=0).notnull() & (parts[0].pr.sum("time") > 0) & (parts[1].pr.sum("time") > 0)
    full = xr.concat(parts, "time"); full = full.isel(time=~full.get_index("time").duplicated())
    got = indices.compute_grid(full, valid=valid, workers=a.workers, which=a.only or list(indices.NOTEBOOK), season_start=c["start"], wet_months=c["wet"], notebook=True)
    print(f"{a.country}: {int(valid.sum())} cells in {time.time() - t0:.0f} s", flush=True)
    for k, g in got.items():
        tag = c["tag"] if k in indices.RAIN_KEYS else "annual_1981_2024"
        r = xr.open_dataarray(REF / a.country / "indices" / f"{a.country.lower()}_{k.replace('CDDcal', 'CDD')}_{tag}.nc").transpose("time", "latitude", "longitude")
        # by year: the saved Ghana SPI/SPEI files are stamped 1 December, all others 1 January
        same = g.shape == r.shape and np.array_equal(g.time.dt.year, r.time.dt.year)
        rv, gv = r.where(valid).values, g.values
        nan = same and np.array_equal(np.isfinite(rv), np.isfinite(gv))
        diff = float(np.nanmax(np.abs(rv - gv))) if same else np.nan
        ok = nan and diff <= 1e-3 * max(1.0, float(np.nanmax(np.abs(rv)))) ; bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'} {k:8s} max difference {diff:.2e}  same years {same}  same gaps {nan}")
    gdf = gpd.read_file(c["shp"]).to_crs(4326).reset_index(drop=True); gdf["geometry"] = gdf.geometry.buffer(0)
    W = regions.overlap_weights(gdf, full.latitude.values, full.longitude.values)
    daily = regions.zonal_mean(W, full.pr.where(valid), range(len(gdf)))
    tr = variability.trend(variability.period_values(daily, season_start=c["start"]))
    ref = pd.read_csv(REF / a.country / "comparison" / f"{a.country}_variability_district_values.csv", encoding="utf-8-sig")
    base = regions.zonal_mean(W, parts[0].pr.mean("time").where(valid), range(len(gdf)))
    for name, g, r, tol in (("Sen slope", tr.slope_per_decade, "pr_trend_sen_mm_per_decade", 0.11), ("MK p-value", tr.p_value, "pr_trend_pvalue", 2e-3),
                            ("mean rainfall", base, "pr_mean_1981_2010", 2e-3)):
        rv = ref[r].values; diff = float(np.nanmax(np.abs(g.values - rv)))
        ok = np.array_equal(np.isfinite(g.values), np.isfinite(rv)) and diff <= tol; bad += not ok
        print(f"  {'PASS' if ok else 'FAIL'} {name:13s} max difference {diff:.2e} over {len(rv)} districts")
    print("RESULT", a.country, "FAILED" if bad else "all checks pass"); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
