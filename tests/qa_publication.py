"""Quality check of the publication maps against their source files, with separate code. Writes outputs/publication/QA_CHECKS.json.

    .venv\\Scripts\\python tests\\qa_publication.py

For every map: values, grid, classes, mask counts and flags; colours read back from the finished PNG; page size, fonts and text of the PDF;
the same frames everywhere. Ends with exit code 1 if a check fails.
"""
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.colors import BoundaryNorm
from PIL import Image
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from climate import mapstyle as st, maps, publication as pub, regions
from climate.config import OUTPUTS

Image.MAX_IMAGE_PIXELS = None
F = pub.FOLDER
rgb = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)])


def classes_old(v, lev):
    """Class numbers of the standard maps: matplotlib's BoundaryNorm with open ends."""
    x = BoundaryNorm(lev, len(lev) - 1)(np.ma.masked_invalid(v)).filled(-99)
    return np.where(x == -99, -1, np.clip(x, -1, len(lev) - 1) + 1)


def one(job):
    path, var, years = job
    bad, ds = [], xr.open_dataset(OUTPUTS / path).load()
    ds.close()
    da = ds[var]
    v = (da.sel(time=slice(str(years[0]), str(years[1]))).mean("time") if years else da).values
    L = pub.layers(path, var, years)
    name = pub.name_of(L, years)
    meta = json.loads((F / f"metadata/{name}.json").read_text(encoding="utf-8"))
    ok = lambda c, t: None if c else bad.append(t)
    ok(np.array_equal(v, L.values, equal_nan=True), "values changed")
    ok(np.allclose(np.diff(ds.latitude), 0.25) and np.allclose(np.diff(ds.longitude), 0.25), "grid is not 0.25 degree")
    lev = meta["classification"]["limits"]
    old = classes_old(v, lev)
    ok(np.array_equal(old, L.classes), "classes differ from the standard maps")
    ok(np.bincount(old[old >= 0], minlength=len(lev) + 1).tolist() == meta["classification"]["cells_per_class"], "class counts in the metadata")
    fixed = maps._style(ds, da, var, years)[2]
    ok(fixed is None or list(map(float, fixed)) == lev or var == "zone", "class limits differ from the standard maps")
    ok(int(np.isfinite(v).sum()) == meta["statistics"]["cells_with_value"], "number of cells")
    africa = regions.region_weights(regions.countries().iso3, ds).reshape(v.shape) > 0
    source = np.logical_and.reduce([pub._coverage(n).sel(latitude=ds.latitude, longitude=ds.longitude).values for n in ds.attrs["input_variables"].split(", ")])
    ok(not (africa & source & L.no_data).any(), f"{int((africa & source & L.no_data).sum())} cells called 'no data' have source data")
    ok(not (L.excluded & np.isfinite(v)).any() and not (L.excluded & L.no_data).any(), "a cell with a value is marked excluded")
    if L.product.significance:
        flag = ds[L.product.significance].values
        ok(np.array_equal(L.significant, (flag == 1) & np.isfinite(v)) and np.array_equal(L.untested, (flag == -1) & np.isfinite(v)), "significance flags changed")
        ok(not (L.dots & ~L.significant).any(), "a dot on a cell that is not significant")
        blocks = lambda m: {(i // 4, j // 4) for i, j in np.argwhere(m)}
        ok(blocks(L.dots) == blocks(L.significant) and L.dots.sum() == len(blocks(L.dots)), "a block with a significant cell has no dot")
        ok(meta["statistics"]["cells_significant"] == int(L.significant.sum()), "significant cells in the metadata")
    # colour direction
    c = L.product.colors
    if L.product.kind == "diverging":
        green = lambda h: rgb(h)[1] > rgb(h)[0] + 40
        brown = lambda h: rgb(h)[0] > rgb(h)[2] + 60
        kind = maps._style(ds, da, var, years)[3]
        want = {str(maps.WET): (brown, green), str(maps.DRIER): (green, brown)}.get(str(kind))
        ok(want is None or want[0](c[0]) and want[1](c[-1]), "sign and colour do not match")
    # colours read from the finished picture inside the cells; cells below a dot (at most 1 in 16 inland) are left out, as the dot covers the places looked at
    im = Image.open(F / f"png/{name}.png")
    ok(abs(im.width - 4252) <= 1 and abs(im.height - 4843) <= 1 and round(im.info["dpi"][0]) == 600 and "icc_profile" in im.info, f"PNG {im.size}")
    a = np.asarray(im)
    lon, lat = np.meshgrid(ds.longitude, ds.latitude)
    X, Y = Transformer.from_crs(4326, maps.ALBERS, always_xy=True).transform(lon, lat)
    x0, x1, y0, y1 = st.FRAME
    px = ((st.MAP[0] + (X - x0) / (x1 - x0) * st.MAP[2]) / 25.4 * 600).astype(int)
    py = ((st.MAP[1] + (y1 - Y) / (y1 - y0) * st.MAP[3]) / 25.4 * 600).astype(int)
    from shapely import contains_xy
    q = np.argwhere((L.classes >= 0) & ~L.dots & contains_xy(pub.geography()["land"], X, Y))
    q = q[np.random.default_rng(0).choice(len(q), min(4000, len(q)), replace=False)]
    want = np.array([rgb(h) for h in c])[L.classes[q[:, 0], q[:, 1]]]
    # a line, hatch or dot can cover the centre: look at five places inside the cell (a cell is about 9 pixels wide)
    seen = np.zeros(len(q), bool)
    for dy, dx in ((0, 0), (2, 2), (-2, 2), (2, -2), (-2, -2)):
        seen |= (np.abs(a[py[q[:, 0], q[:, 1]] + dy, px[q[:, 0], q[:, 1]] + dx].astype(int) - want) <= 2).all(1)
    share = round(100 * float(seen.mean()), 2)
    ok(share > 99, f"only {share} % of the cells have their colour in the PNG")
    # PDF
    raw = (F / f"pdf/{name}.pdf").read_bytes()
    box = [float(t) for t in re.search(rb"/MediaBox \[([^\]]+)\]", raw)[1].split()]
    ok(abs(box[2] / 72 * 25.4 - 180) < 0.1 and abs(box[3] / 72 * 25.4 - 205) < 0.1, "PDF page size")
    ok(b"/FontFile2" in raw and b"/Type3" not in raw and set(re.findall(rb"/FontName /(?:[A-Z]{6}\+)?([\w-]+)", raw)) <= {b"SourceSans3-Regular", b"SourceSans3-Semibold", b"SourceSans3-It"}, "fonts are not embedded as TrueType")
    text = subprocess.run(["pdftotext", "-enc", "UTF-8", str(F / f"pdf/{name}.pdf"), "-"], capture_output=True).stdout.decode("utf-8", "ignore") if PDFTOTEXT else None
    if text is not None:
        flat = re.sub(r"\s+", " ", text)
        ok(L.product.title in flat and maps.DISCLAIMER in flat, "title or disclaimer can not be selected in the PDF")
    w = Image.open(F / f"webp/{name}.webp")
    ok(w.size == (1417, 1614), f"WebP {w.size}")
    ok((F / f"captions/{name}.txt").stat().st_size > 500 and meta["alt_text"], "caption or alt text missing")
    # the frame, read from the picture: corner lines of the map and the five island views
    g = a.astype(int).sum(2)
    line = lambda x, y: tuple(int(t) for t in (np.argmin(g[int(y / 25.4 * 600), int(x / 25.4 * 600) - 8:int(x / 25.4 * 600) + 9]),))
    frame = [line(st.MAP[0], 60), line(st.MAP[0] + st.MAP[2], 60), *(line(6 + 34 * k, 170) for k in range(5))]
    return {"map": name, "problems": bad, "colour_match_pct": share, "frame": frame, "views": meta["island_views"], "notes": meta["island_notes"], "limits": lev,
            "cells": meta["statistics"]["cells_with_value"], "excluded": meta["statistics"]["cells_excluded"], "significant": meta["statistics"].get("cells_significant")}


try:
    subprocess.run(["pdftotext", "-v"], capture_output=True)
    PDFTOTEXT = True
except OSError:
    PDFTOTEXT = False


def palettes():
    """Smallest difference between neighbouring classes (OKLab x 100), normal and simulated colour vision, and order of lightness."""
    M = {"normal": np.eye(3), "deuteranopia": [[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]],
         "protanopia": [[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]],
         "tritanopia": [[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]}
    out = {}
    for name, c in {"dry spells, 12 classes": st.shades(st.DRYNESS, 12), "rainfall, 12": st.shades(st.RAIN, 12), "heat, 12": st.shades(st.HEAT, 12), "change B, 9": st.diverging(st.DRIER, 9),
                    "trend D, 11": st.diverging(st.WETTER, 11), "temperature trend, 13": st.diverging(st.WARMER, 13)}.items():
        r = {k: round(float(100 * np.linalg.norm(np.diff(st.oklab(np.clip(st.linear(c) @ np.array(m).T, 0, 1)), axis=0), axis=1).min()), 1) for k, m in M.items()}
        light = st.oklab(st.linear(c))[:, 0]
        d = np.diff(light)
        n = len(c) // 2
        r["ordered_lightness"] = bool((d < 0).all() if "," in name and "change" not in name and "trend" not in name else (d[:n] > 0).all() and (d[n:] < 0).all())
        ends = st.oklab(np.clip(st.linear([c[0], c[-1]]) @ np.array(M["deuteranopia"]).T, 0, 1))
        r["ends_apart_deuteranopia"] = round(float(100 * np.linalg.norm(ends[0] - ends[1])), 1)
        out[name] = r
    return out


def edges():
    """Exact class limits and the values next to them."""
    bad = []
    for job in pub.REFERENCE:
        p = pub.layers(*job).product
        for k, b in enumerate(p.breaks):
            got = [int(np.digitize(x, p.breaks)) for x in (np.nextafter(b, -np.inf), b, np.nextafter(b, np.inf))]
            if got != [k, k + 1, k + 1]:
                bad.append(f"{p.title}: {b} {got}")
    return bad


def rules():
    """The exclusion of product B and the test mask of product D, worked out again from the monthly rainfall."""
    from climate import analysis, rainy_season as rs
    b, d = pub.layers(*pub.REFERENCE[1]), pub.layers(*pub.REFERENCE[3])
    clim = xr.concat([analysis._monthly("pr", y) for y in range(1981, 2011)], "y").mean("y", skipna=False).sel(latitude=b.ds.latitude, longitude=b.ds.longitude)
    inside = regions.region_weights(regions.countries().iso3, b.ds.zone).reshape(b.values.shape) > 0
    year = clim.sum("month", skipna=False).values
    have = np.isfinite(year) & inside
    rain, share, n = rs.season_rain(clim, np.where(inside, rs.zones(b.ds.zone), -1))
    with np.errstate(invalid="ignore"):
        keep = have & (rain >= 75) & (share >= 100 * n / 12)
        dry = have & ((year < 100) | (clim.sel(month=[10, 11, 12]).sum("month", skipna=False).values < 25))
    return {"B_excluded": int((have & ~keep).sum()), "B_excluded_on_map": int(b.excluded.sum()), "B_same_cells": bool(np.array_equal(have & ~keep, b.excluded)),
            "D_untested": int(dry.sum()), "D_untested_on_map": int(d.untested.sum()), "D_cells_that_differ": int((dry ^ d.untested).sum()),
            "B_excluded_only_by_the_share_rule": int((have & (rain >= 75) & ~keep).sum())}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = pub.collection()
    pub.geography()
    with ThreadPoolExecutor(3) as ex:
        res = list(ex.map(one, jobs))
    bad = [f"{r['map']}: {p}" for r in res for p in r["problems"]]
    if len({json.dumps(r["frame"]) for r in res}) > 1:
        bad.append("the frames do not coincide")
    if len({json.dumps({k: v["frame_m"] for k, v in r["views"].items()}) for r in res}) > 1:
        bad.append("the island views differ")
    bad += edges()
    out = {"maps": len(res), "failures": bad, "lowest_colour_match_pct": min(r["colour_match_pct"] for r in res), "pdf_text_checked": PDFTOTEXT, "rules": rules(), "palettes": palettes(), "results": res}
    (F / "QA_CHECKS.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "results"}, indent=1, ensure_ascii=False))
    sys.exit(bool(bad))
