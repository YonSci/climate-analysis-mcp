"""Recalculates projected changes at single cells with NumPy only and compares them with the result files. Needs the daily files of the model.

    python tests/audit_projections.py MRI-ESM2-0
"""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import netCDF4, numpy as np

MODEL = sys.argv[1]; DATA, OUT = os.environ["CLIMATE_MCP_DATA"], os.environ["CLIMATE_MCP_OUTPUTS"]
PLACES = {"Khartoum": (15.625, 32.625), "Gedaref": (14.125, 33.875), "Addis Ababa": (9.125, 38.875), "Nairobi": (-1.375, 36.875), "Kisangani": (.625, 25.125), "Niamey": (13.625, 2.125), "Lusaka": (-15.375, 28.375), "Cape Town": (-33.625, 18.875), "Cairo": (30.125, 31.375), "Antananarivo": (-18.875, 47.625)}
PERIODS = {"historical": range(1981, 2011), "ssp585": range(2041, 2071)}
at = {k: (int(round((a + 35.875) * 4)), int(round((o + 25.875) * 4))) for k, (a, o) in PLACES.items()}


def read(job):
    s, n, y = job
    with netCDF4.Dataset(f"{DATA}/cmip6/{MODEL}/{s}/{n}/{n}_{y}.nc") as f:
        f.set_auto_mask(False); lat, lon, v = f["latitude"][:], f["longitude"][:], f[n]
        out = {}
        for k, (i, j) in at.items():
            assert abs(lat[i] - PLACES[k][0]) < 1e-3 and abs(lon[j] - PLACES[k][1]) < 1e-3
            out[k] = v[:, i, j].astype("f8")
    return job, out


jobs = [(s, n, y) for s, q in PERIODS.items() for n in ("pr", "tasmax", "tasmin") for y in q]
day = dict(map(read, jobs))
worst, n_checked, bad = {}, 0, []
for k in PLACES:
    get = lambda n, s, y: day[s, n, y][k]
    wet = np.concatenate([get("pr", "historical", y) for y in PERIODS["historical"]]); wet = wet[wet >= 1]; p95 = np.quantile(wet, .95) if len(wet) >= 100 else np.nan
    mean = {}
    def faulty(s, y):                                      # above the record and more than 6 degC above the median of the 15 days on each side, also across New Year
        q = PERIODS[s]; now = get("tasmax", s, y)
        if not (now > 56.7).any(): return False
        a = get("tasmax", s, y - 1)[-15:] if y > q[0] else now[:0]; b = get("tasmax", s, y + 1)[:15] if y < q[-1] else now[:0]; row = np.r_[a, now, b]
        return any(row[t] > 56.7 and not (np.median(np.r_[row[max(t - 15, 0):t], row[t + 1:t + 16]]) <= 56.7 and row[t] - np.median(np.r_[row[max(t - 15, 0):t], row[t + 1:t + 16]]) <= 6) for t in range(len(a), len(a) + len(now)))
    for s, q in PERIODS.items():
        v = {i: [] for i in ("rainfall", "tmax", "tmin", "Rx5day", "R20mm", "CDD", "R95pTOT", "TXx", "TXge35", "TR20")}; carry = np.nan
        for y in q:
            p, x, m = (get(n, s, y) for n in ("pr", "tasmax", "tasmin")); lost = faulty(s, y)
            v["rainfall"].append(p.mean() * 365.25); v["R20mm"].append((p >= 20).sum())
            before = get("pr", s, y - 1)[-4:] if y > q[0] else np.full(4, -1e9)                        # the first four days have no 5-day total in the first year
            v["Rx5day"].append(np.convolve(np.r_[before, p], np.ones(5), "valid").max())
            v["R95pTOT"].append(100 * p[p > p95].sum() / p[p >= 1].sum() if p95 == p95 and (p >= 1).any() else np.nan)
            run = 0 if y == q[0] else carry; longest = 0
            for d in p < 1: run = run + 1 if d else 0; longest = max(longest, run)
            carry = run; v["CDD"].append(np.nan if y == q[0] else min(longest, 365))
            for i, z in (("tmax", x.mean()), ("TXx", x.max()), ("TXge35", (x >= 35).sum())): v[i].append(np.nan if lost else z)
            v["tmin"].append(m.mean()); v["TR20"].append((m > 20).sum())
        for i, z in v.items():
            z = np.array(z, "f8"); mean[i, s] = np.nanmean(z) if np.isfinite(z).sum() >= 24 else np.nan
    for i in v:
        with netCDF4.Dataset(f"{OUT}/projections/africa/{i}_{MODEL}_ssp585_2041-2070_vs_1981-2010.nc") as f:
            f.set_auto_mask(False); a, b = at[k]
            for name, want in (("mean_historical", mean[i, "historical"]), ("mean_future", mean[i, "ssp585"]), ("change", mean[i, "ssp585"] - mean[i, "historical"])):
                have = float(f[name][a, b]); n_checked += 1; d = 0 if np.isnan(have) and np.isnan(want) else abs(have - want); worst[i] = max(worst.get(i, 0), d)
                if not d <= max(1e-3, 1e-4 * abs(want)): bad.append((k, i, name, round(have, 3), round(float(want), 3)))
print(n_checked, "comparisons, largest differences", {i: float(f"{d:.1g}") for i, d in worst.items()}); print("not equal:", bad or "none"); sys.exit(bool(bad))
