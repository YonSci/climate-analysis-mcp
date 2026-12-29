"""Recalculate the rainfall results at eleven places with plain numpy/scipy, straight from the daily files,
and compare them with the result files. Shares no calculation code with the package.  python tests/audit_points.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy import stats
ROOT = Path(__file__).resolve().parent.parent
PR, OUT = ROOT / "data/africa/pr", ROOT / "outputs"
SITES = {"Aswan": (24.09, 32.90), "Niamey": (13.51, 2.11), "Dakar": (14.72, -17.47), "Addis Ababa": (9.03, 38.74), "Gambella": (8.25, 34.59),
         "Kisangani": (0.52, 25.20), "Nairobi": (-1.29, 36.82), "Windhoek": (-22.56, 17.08), "Beira": (-19.84, 34.84),
         "Toamasina": (-18.15, 49.40), "Cape Town": (-33.92, 18.42)}
YEARS = np.arange(1981, 2026)


def hamed_rao(z):
    """Mann-Kendall p-value; significant rank autocorrelation can only widen the variance. Written from the published formulas."""
    n = len(z); s = sum(np.sign(z[b] - z[a]) for a in range(n) for b in range(a + 1, n))
    slope = np.median([(z[b] - z[a]) / (b - a) for a in range(n) for b in range(a + 1, n)])
    r = stats.rankdata(z - slope * np.arange(n)); r = r - r.mean()
    c = [np.sum(r[k:] * r[:n - k]) / np.sum(r * r) for k in range(1, n)]
    extra = sum((n - k) * (n - k - 1) * (n - k - 2) * q for k, q in enumerate(c, 1) if abs(q) > 1.959964 / np.sqrt(n))
    ties = np.unique(z, return_counts=True)[1]
    var = (n * (n - 1) * (2 * n + 5) - np.sum(ties * (ties - 1) * (2 * ties + 5))) / 18 * max(1, 1 + 2 * extra / (n * (n - 1) * (n - 2)))
    return 2 * stats.norm.sf(max(abs(s) - 1, 0) / np.sqrt(var))


def longest(dry):
    best = run = 0
    for x in dry:
        run = run + 1 if x else 0
        best = max(best, run)
    return best


with xr.open_dataarray(PR / "pr_2020.nc") as f:
    one = f.isel(time=0).load()
lat, lon = one.latitude.values, one.longitude.values
ok = np.argwhere(np.isfinite(one.values))
cells = {n: tuple(ok[np.argmin((lat[ok[:, 0]] - a) ** 2 + (lon[ok[:, 1]] - b) ** 2)]) for n, (a, b) in SITES.items()}
iy, ix = (np.array([c[k] for c in cells.values()]) for k in (0, 1))
days, vals = [], []
for y in YEARS:
    with xr.open_dataarray(PR / f"pr_{y}.nc") as f:
        vals.append(f.load().values[:, iy, ix].astype(float)); days.append(pd.DatetimeIndex(f.time.values))
t, P = days[0].append(days[1:]), np.concatenate(vals)
res = {k: xr.open_dataarray(OUT / f"indices/africa/{k}_1981_2025.nc").load() for k in ("CDDcal", "CDD", "PRCPTOT", "R95pTOT", "R95p", "Rx5day", "SPI12", "R1mm", "R20mm", "SDII")}
dro = xr.open_dataset(OUT / "drought/africa/SPI12_monthly_2011_2025.nc").load()
var = {s: xr.open_dataset(OUT / f"variability/africa/rainfall_{s}_1981_2025_hamed_rao.nc").load() for s in ("annual", "JJAS", "DJF")}
land = np.isfinite(var["annual"]["mean"].values)
yr, base, bad, rows = t.year.values, t.year.values <= 2010, 0, []
for i, n in enumerate(SITES):
    p, at = P[:, i], dict(latitude=lat[iy[i]], longitude=lon[ix[i]])
    q = np.percentile(p[base & (p >= 1)], 95) if (base & (p >= 1)).any() else np.nan
    five = np.convolve(p, np.ones(5))[: len(p)]; five[:4] = np.nan          # sum of a day and the four before it
    ref = {k: [] for k in res}; run = 0
    few = (base & (p >= 1)).sum() < 100
    for y in YEARS:
        x = p[yr == y]; w = x[x >= 1].sum()
        ref["CDDcal"].append(longest(x < 1)); ref["PRCPTOT"].append(w); m1 = (x >= 1).sum(); ref["R1mm"].append(m1); ref["R20mm"].append((x >= 20).sum()); ref["SDII"].append(w / m1 if m1 else np.nan); ref["Rx5day"].append(np.nanmax(five[yr == y]))
        ref["R95pTOT"].append(100 * x[x > q].sum() / w if w > 0 else np.nan)
        ref["R95p"].append(np.nan if few else x[x > q].sum()); b = 0
        for z in x < 1:
            run = run + 1 if z else 0; b = max(b, min(run, 365))
        ref["CDD"].append(b)
    ref["CDD"] = ref["CDD"][1:]                                    # no value for 1981: its first dry spell may have begun earlier
    cdd = [np.nan] + ref["CDD"]
    dry = p[base].mean() * 365.25 < 100                            # SPI, CV and drought are not shown there
    if few:
        ref["R95pTOT"] = [np.nan] * 45
    m = pd.Series(p, t).resample("MS").sum().rolling(12).sum(); full = m; m = m[m.index.month == 12].values
    a, _, sc = stats.gamma.fit(m[:30][m[:30] > 0], floc=0)
    ref["SPI12"] = m * np.nan if dry else stats.norm.ppf(stats.gamma.cdf(m, a, scale=sc))
    line, s = {}, full * np.nan
    for mo in range(1, 13):
        z = full[full.index.month == mo].dropna(); f = z[z.index.year <= 2010]
        a, _, sc = stats.gamma.fit(f[f > 0], floc=0); s[z.index] = stats.norm.ppf(stats.gamma.cdf(z, a, scale=sc))
    was = s[:"2010"].dropna(); assert len(was) == 349; more = 100 * (s["2011":] <= -1).mean() - 100 * (was <= -1).mean()
    s = s["2011":]; g = dro.sel(**at); c = [100 * (s <= v).mean() for v in (-1, -1.5, -2)] + [s.min(), longest(s <= -1), more]
    g = [float(g[k]) for k in ("pct_months_le_1", "pct_months_le_1_5", "pct_months_le_2", "minimum", "longest_drought", "change_pct_months_le_1")]
    bd = max(abs(np.subtract(c, g))) > 0.01; bad += bd or (np.isnan(g[0]) != dry); line["drought"] = ("masked" if dry else "missing FAIL") if np.isnan(g[0]) else f"{g[0]:.0f}% {g[4]:.0f}mo" + (" FAIL" if bd else "")
    for k in res:
        g, r = res[k].sel(**at).values.astype(float), np.array(ref[k], float)
        if not np.isfinite(g).any():
            wrong = np.isfinite(r).any(); bad += wrong; line[k] = "missing FAIL" if wrong else "masked"; continue
        gap = np.isfinite(g) != np.isfinite(r)
        d = np.nanmax(np.abs(g - r)); tol = {"SPI12": 0.02}.get(k, 2e-3 * max(1, np.nanmax(np.abs(r))))
        line[k] = f"{d:.1e}" + ("" if d <= tol else " FAIL") + (f" gaps:{gap.sum()} FAIL" if gap.any() else ""); bad += (d > tol) or gap.any()
    for s, mon in (("annual", range(1, 13)), ("JJAS", (6, 7, 8, 9)), ("DJF", (12, 1, 2))):
        z = np.array([p[(yr == y) & np.isin(t.month, list(mon))].sum() for y in YEARS])
        if s == "DJF":                                             # December belongs to the next year; 1981 is not complete
            z = np.array([p[((yr == y - 1) & (t.month == 12)) | ((yr == y) & (t.month < 3))].sum() for y in YEARS[1:]])
        if s == "annual":
            z = z / np.array([(yr == y).sum() for y in YEARS]) * 365.25
        j, k2 = np.triu_indices(len(z), 1); sl = 10 * np.median((z[k2] - z[j]) / (k2 - j)); v = var[s].sel(**at)
        d = abs(sl - float(v.slope_per_decade)); line[f"Sen {s}"] = f"{sl:+.1f}" + ("" if not d > 0.02 else " FAIL"); bad += bool(d > 0.02)
        d = abs(hamed_rao(z) - float(v.p_value)); tested = int(v.significant) >= 0          # elsewhere rounding of almost zero rain decides the ranks
        line[f"p {s}"] = "not tested" if not tested else f"{float(v.p_value):.3f}" + ("" if d < 5e-3 else " FAIL"); bad += bool(tested and not d < 5e-3)
        n0 = 29 if s == "DJF" else 30; rel = float(v.slope_pct_per_decade)
        if np.isfinite(rel) and abs(rel - 100 * sl / z[:n0].mean()) > 0.02:
            line[f"Sen {s}"] += " % FAIL"; bad += 1
        if s == "annual":
            cv = 100 * z[:30].std(ddof=1) / z[:30].mean(); g = float(v.cv)
            line["CV 81-10"] = "masked" if np.isnan(g) else f"{g:.1f}" + ("" if abs(cv - g) < 0.05 else " FAIL"); bad += bool(abs(cv - g) >= 0.05)
            h = z[30:].std(ddof=1) / z[30:].mean() * 100 - cv; g = float(v.cv_change); bad += bool(abs(h - g) > 0.05); line["CV change"] = "masked" if np.isnan(g) else f"{g:+.1f}" + (" FAIL" if abs(h - g) > 0.05 else "")
            line["CV 81-25"] = f"{100 * z.std(ddof=1) / z.mean():.1f}"
    line["CDD 11-25"] = round(np.mean(cdd[30:])); line["CDDcal 11-25"] = round(np.mean(ref["CDDcal"][30:]))
    line["mean mm"] = round(p.mean() * 365.25); line["wet days/yr"] = round((p[base] >= 1).sum() / 30, 1); rows.append({"site": n, **line})
for s, v in var.items():                                           # false discovery rate, with scipy
    m = (var["annual"]["mean"].values >= 100) & (v["mean"].values >= (100 if s == "annual" else 25)) & np.isfinite(v.p_value.values)
    want = stats.false_discovery_control(v.p_value.values[m]) <= 0.10; got = v.significant.values
    wrong = int((want != (got[m] == 1)).sum() + (got[~m] != -1).sum()); bad += wrong; print(f"FDR {s}: {m.sum()} cells tested, {want.sum()} significant, {wrong} differ")
pd.set_option("display.width", 250, "display.max_columns", 30)
print(pd.DataFrame(rows).set_index("site").T.to_string()); print("RESULT", "FAILED" if bad else "all sites agree"); sys.exit(bool(bad))
