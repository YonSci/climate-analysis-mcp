"""Heat stress of livestock at single places with separate code, and how much the estimate of the daily mean temperature matters.

    python tests/audit_livestock.py          needs the daily AgERA5 files, the monthly ERA5 files and outputs/indices/africa/THI*
"""
import math, sys
from itertools import groupby
from pathlib import Path
import numpy as np, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate.config import DATA, OUTPUTS
PLACES = {"Dakar": (14.625, -16.875), "Massawa": (15.625, 39.375), "Kismayo": (-.375, 42.375), "Kinshasa": (-4.375, 15.375), "Maputo": (-25.875, 32.375), "Niamey": (13.625, 2.125), "Juba": (4.875, 31.625), "Tunis": (36.625, 10.125)}
day = lambda v, y: xr.open_dataarray(DATA / f"africa/agera5/{v}/{v}_{y}.nc")


def thi(t, e): return .8 * t + min(1., e / (6.112 * math.exp(17.67 * t / (t + 243.5)))) * (t - 14.3) + 46.4          # another saturation formula (Bolton) than the program


bad = 0; print(f"{'place':10}{'year':>6}" + "".join(f"{k:>9}{'program':>9}" for k in ("THIx", "THI72", "THI79", "THI79L")) + "   days with THI 79 if the mean were the ERA5 mean")
for y in (1983, 2010, 2024):
    a, b, v = (day(n, y) for n in ("tasmax", "tasmin", "vp"))
    with xr.open_dataarray(DATA / f"africa/era5_monthly/tas_{y}.nc") as f: real = f.load()
    for place, (la, lo) in PLACES.items():
        at = dict(latitude=la, longitude=lo, method="nearest", tolerance=.01); hi, lw, e = (q.sel(**at).values.astype(float) for q in (a, b, v)); t = (hi + lw) / 2; x = [thi(p, q) for p, q in zip(t, e)]
        on = [q >= 79 for q in x]; mine = max(x), sum(q >= 72 for q in x), sum(on), max((len(list(g)) for k, g in groupby(on) if k), default=0); line = f"{place:10}{y:6}"
        for k, m, limit in zip(("THIx", "THI72", "THI79", "THI79L"), mine, (.1, 2, 3, 12)):                 # the longest run depends on single days at the limit and can begin in the year before
            with xr.open_dataset(OUTPUTS / f"indices/africa/{k}_1981_2025.nc") as d: p = float(d[k].sel(time=str(y)).sel(**at).squeeze())
            bad += not abs(p - m) <= limit; line += f"{m:9.2f}{p:9.2f}"
        mon = a.time.dt.month.values; shift = np.array([float(real[q - 1].sel(**at)) - t[mon == q].mean() for q in range(1, 13)])
        print(line + f"   {sum(thi(p + shift[q - 1], r) >= 79 for p, q, r in zip(t, mon, e)):4d}  (ERA5 minus estimate {shift.mean():+.2f} degC)")
print("beyond the limits:", bad); sys.exit(bool(bad))
