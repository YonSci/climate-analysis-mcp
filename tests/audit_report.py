"""Independent check of the headline numbers of a saved report, with separate code:
python tests/audit_report.py REPORT_ID

Rainfall is read from the daily files. Cells count by the share of their centre points inside the country shapes and by
cos(latitude); no weights, trend or drought function of the package is used. Small differences at coasts are expected."""
import csv, json, sys
from pathlib import Path
import geopandas as gpd, numpy as np, shapely, xarray as xr
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent; sys.stdout.reconfigure(encoding="utf-8")
folder = ROOT / "outputs/reports" / sys.argv[1]
rec = {r["id"]: float(r["value"]) for r in csv.DictReader(open(folder / "statistics.csv", encoding="utf-8-sig")) if r["value"]}
scope = json.loads((folder / "audit/manifest.json").read_text(encoding="utf-8"))["resolved"]
shapes = gpd.read_file(next(ROOT.rglob("countries.geojson")))
groups = {"all": scope["iso3"]}
if scope["region_id"] == "africa":                                  # typed from the ECA list, not read from the package
    groups |= {"sro_west": "BEN BFA CPV CIV GMB GHA GIN GNB LBR MLI NER NGA SEN SLE TGO".split(), "sro_southern": "AGO BWA SWZ LSO MWI MUS MOZ NAM ZAF ZMB ZWE".split()}
years = range(1981, scope["trend_period"][1] + 1)

W, Y = None, []
for y in years:
    with xr.open_dataset(ROOT / f"data/africa/pr/pr_{y}.nc") as d:
        v = d["pr"].transpose("time", "latitude", "longitude"); total = v.sum("time", skipna=False).values * 365.25 / v.sizes["time"]
        if W is None:
            lat, lon = d.latitude.values, d.longitude.values; o = (np.arange(4) - 1.5) / 16      # 4 x 4 points in a cell of 0.25 degree
            X, Z = np.meshgrid((lon[:, None] + o).ravel(), (lat[:, None] + o).ravel()); W = {}
            for g, iso in groups.items():
                s = shapes[shapes.iso3.isin(iso)].geometry.union_all(); shapely.prepare(s)
                W[g] = shapely.contains_xy(s, X, Z).reshape(len(lat), 4, len(lon), 4).mean((1, 3)) * np.cos(np.radians(lat))[:, None]
    Y.append(total)
Y = np.stack(Y); ok = np.isfinite(Y).all(0); t = np.asarray(years); worst = 0
for g, w in W.items():
    m = (Y[:, ok] * w[ok]).sum(1) / w[ok].sum(); a, b = m[t <= 2010].mean(), m[t > 2010].mean()
    for name, mine in (("ref", a), ("recent", b), ("change", b - a), ("trend", 10 * stats.theilslopes(m, t)[0]), ("change_pct", 100 * (b - a) / a)):
        theirs = rec[f"rainfall.annual.{g}.{name}"]; off = abs(mine - theirs); limit = 1.0 if name in ("change", "change_pct", "trend") else .005 * a; worst += off > limit
        print(f"{g:13}{name:11} report {theirs:9.2f}   separate {mine:9.2f}   {'ok' if off <= limit else 'DIFFERENT'}")
print("all within the limits" if not worst else f"{worst} differ"); sys.exit(bool(worst))
