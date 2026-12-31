"""Humid-heat indices at single places with separate code: the heat index of the US National Weather Service and the wet-bulb formula of Stull (2011).

    python tests/audit_humid_heat.py          needs the daily AgERA5 files and outputs/indices/africa/HIx, HIge41, WBx and HHD
"""
import math, sys
from pathlib import Path
import xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate.config import DATA, OUTPUTS
PLACES = {"Dakar": (14.625, -16.875), "Massawa": (15.625, 39.375), "Kismayo": (-.375, 42.375), "Kinshasa": (-4.375, 15.375), "Maputo": (-25.875, 32.375), "Niamey": (13.625, 2.125), "Nairobi": (-1.375, 36.875), "Tunis": (36.625, 10.125)}


def heat_index(c, rh):
    f = c * 1.8 + 32; hi = (f + 61 + (f - 68) * 1.2 + rh * .094) / 2
    if (hi + f) / 2 >= 80:
        hi = -42.379 + 2.04901523 * f + 10.14333127 * rh - .22475541 * f * rh - .00683783 * f * f - .05481717 * rh * rh + .00122874 * f * f * rh + .00085282 * f * rh * rh - .00000199 * f * f * rh * rh
        if rh < 13 and 80 <= f <= 112: hi -= (13 - rh) / 4 * math.sqrt((17 - abs(f - 95)) / 17)
        elif rh > 85 and 80 <= f <= 87: hi += (rh - 85) / 10 * (87 - f) / 5
    return (hi - 32) / 1.8


def wet_bulb(c, rh): return c * math.atan(.151977 * math.sqrt(rh + 8.313659)) + math.atan(c + rh) - math.atan(rh - 1.676331) + .00391838 * rh ** 1.5 * math.atan(.023101 * rh) - 4.686035


bad = 0; print(f"{'place':10}{'year':>6}" + "".join(f"{k:>10}{'program':>10}" for k in ("HIx", "HIge41", "WBx", "HHD")))
for y in (1983, 2010, 2024):
    t, v = (xr.open_dataarray(DATA / f"africa/agera5/{n}/{n}_{y}.nc") for n in ("tasmax", "vp"))
    for place, (a, b) in PLACES.items():
        at = dict(latitude=a, longitude=b, method="nearest", tolerance=.01); h, w = [], []
        for c, e in zip(t.sel(**at).values.tolist(), v.sel(**at).values.tolist()):
            rh = min(100., 100 * e / (6.112 * math.exp(17.67 * c / (c + 243.5)))); h.append(heat_index(c, rh)); w.append(wet_bulb(c, rh))
        mine = max(h), sum(q >= 41 for q in h), max(w), sum(q >= 28 for q in w); line = f"{place:10}{y:6}"
        for k, m, limit in zip(("HIx", "HIge41", "WBx", "HHD"), mine, (.3, 2, .1, 2)):
            with xr.open_dataset(OUTPUTS / f"indices/africa/{k}_1981_2025.nc") as d: p = float(d[k].sel(time=str(y)).sel(**at).squeeze())
            bad += not abs(p - m) <= limit; line += f"{m:10.2f}{p:10.2f}"
        print(line)
print("beyond the limits:", bad); sys.exit(bool(bad))
