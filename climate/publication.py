"""Publication maps of Africa, or of a country, group, box or own area: fixed page, one style, print and screen exports, caption and metadata.

    python -m climate.publication reference            the four reference maps
    python -m climate.publication all                  the whole collection (99 maps)
    python -m climate.publication FILE.nc VARIABLE     one map; add --years 2011 2025 for an index

Files go to outputs/publication/. The standard maps in outputs/maps/ are not touched.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import xarray as xr
from shapely import segmentize, unary_union
from shapely.geometry import LineString, Polygon, box

from . import captions, drought, mapstyle as st, maps, regions
from .config import BOUNDARIES, DATA, DISCLAIMER, NOT_MAPPED, OUTPUTS, RES, reference

FOLDER = OUTPUTS / "publication"
IDX, DRY1 = "indices/africa/{}_1981_2025.nc", "rainy_season/africa/dry_spells_{}_1981_2025.nc"
VAR, SPI = "variability/africa/{}_{}_{}_2025_hamed_rao.nc", "drought/africa/SPI12_monthly_2011_2025.nc"
REFERENCE = [(IDX.format("CDD"), "CDD", (2011, 2025)), (DRY1.format("main"), "longest_change", None),
             (IDX.format("PRCPTOT"), "PRCPTOT", (1981, 2010)), (VAR.format("rainfall", "OND", 1981), "slope_per_decade", None)]


def collection() -> list[tuple]:
    """Every map of the collection: file, variable, years (index files only)."""
    out = list(REFERENCE)
    out += [(IDX.format(k), k, (2011, 2025)) for k in ("CDDcal", "PRCPTOT", "R1mm", "R20mm", "R95pTOT", "R95p", "Rx5day", "SDII", "TXx", "TXge35", "WSDI", "SPI12", "SPEI12")]
    out += [(IDX.format(k), k, (y, y)) for k, y in (("SPI12", 2024), ("SPEI12", 2024), ("SPEI12", 2025))]
    out += [(SPI, v, None) for v in ("pct_months_le_1", "pct_months_le_1_5", "pct_months_le_2", "change_pct_months_le_1", "minimum", "minimum_year", "longest_drought", "longest_event",
                                     "max_severity", "events", "mean", "latest")]
    out += [(DRY1.format("main"), v, None) for v in ("zone", "longest", "longest_slope_per_decade", "seasons_with_15", "seasons_with_15_change", "spells_10")]
    out += [(DRY1.format("second"), v, None) for v in ("zone", "longest", "longest_change", "longest_slope_per_decade", "seasons_with_15")]
    for q in ("rainfall", "tmax", "tmin", "tmean"):
        for s in ("annual", "MAM", "JJAS", "OND", "DJF"):
            out += [(VAR.format(q, s, 1981), v, None) for v in ("mean", "slope_per_decade")]
            if q == "rainfall":
                out += [(VAR.format(q, s, 1981), "slope_pct_per_decade", None)]
        out += [(VAR.format(q, "annual", 1981), v, None) for v in (("mean_recent", "change", "change_pct", "cv", "cv_change") if q == "rainfall" else ("change", "std"))]
    out += [("variability/africa/rainfall_annual_1981_2025_trend1985-2025_hamed_rao.nc", "slope_per_decade", None)]
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ geography, the same for every map

@lru_cache(1)
def geography() -> dict:
    c, und = regions.countries(), gpd.read_file(BOUNDARIES / "undetermined.geojson")
    # Hairline gaps between the country areas are closed first, so shared borders never look like coast
    merged = gpd.GeoSeries([*c.geometry, *und.geometry], crs=4326).to_crs(maps.ALBERS).buffer(2000).union_all().buffer(-2000)
    coast = gpd.GeoSeries([Polygon(g.exterior) for g in merged.geoms], crs=maps.ALBERS)
    inside = coast.buffer(10000).union_all()
    lakes = gpd.read_file(reference("boundaries/lakes.geojson")).to_crs(maps.ALBERS)
    lines = gpd.read_file(BOUNDARIES / "boundary_lines.geojson").to_crs(maps.ALBERS)
    lines = lines[lines.geometry.interpolate(0.5, normalized=True).within(inside)]
    return {"coast": list(coast), "land": coast.union_all(), "lakes": list(lakes[lakes.representative_point().within(coast.union_all())].geometry),
            "lines": [(t, g) for t, m in zip(lines.boundary_type, lines.geometry) for g in getattr(m, "geoms", [m])]}


@lru_cache(1)
def _projector():
    from pyproj import Transformer
    return Transformer.from_crs(4326, maps.ALBERS, always_xy=True).transform


def path_of(geoms):
    """One matplotlib path of polygons with holes."""
    from matplotlib.path import Path as P
    v, k = [], []
    for g in geoms:
        for q in getattr(g, "geoms", [g]):
            if q.geom_type != "Polygon":
                continue
            for r in (q.exterior, *q.interiors):
                a = np.asarray(r.coords)[:, :2]
                v.append(a)
                k += [P.MOVETO, *[P.LINETO] * (len(a) - 2), P.CLOSEPOLY]
    return P(np.concatenate(v), k) if v else None


def cells_path(mask, lat, lon):
    """Outline of grid cells from their true corners, projected."""
    if not mask.any():
        return None
    h, runs = RES / 2, []
    for i in np.nonzero(mask.any(1))[0]:
        d = np.diff(np.r_[0, mask[i].astype(int), 0])
        runs += [box(lon[a] - h, lat[i] - h, lon[b - 1] + h, lat[i] + h) for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0])]
    from shapely import transform
    g = segmentize(unary_union(runs), RES)
    return path_of([transform(g, lambda a: np.column_stack(_projector()(a[:, 0], a[:, 1])))])


@lru_cache(16)
def _coverage(name: str, years: tuple) -> xr.DataArray:
    """Cells for which the source has data in the first and last year used. Every calculation refuses data whose land cells differ between years."""
    from . import analysis
    return xr.concat([analysis._monthly(name, y).notnull().all("month") for y in dict.fromkeys(years)], "y").all("y")


def covered(ds) -> np.ndarray:
    """Cells with complete input data: from the reasons stored in the result, or for older files from the input files of its own years."""
    if "exclusion" in ds.coords:
        return ds["exclusion"].values != 1
    out = np.ones((ds.sizes["latitude"], ds.sizes["longitude"]), bool)
    years = tuple(int(y) for y in ds.attrs["input_years"].split("-"))
    for n in ds.attrs["input_variables"].split(", "):
        out &= _coverage(n, years).reindex(latitude=ds.latitude, longitude=ds.longitude, method="nearest", tolerance=1e-3, fill_value=False).values
    return out


# ------------------------------------------------------------------ what is drawn

@dataclass
class Layers:
    path: Path
    variable: str
    ds: xr.Dataset
    values: np.ndarray
    product: st.Product
    classes: np.ndarray                 # class of every cell, -1 = no value
    excluded: np.ndarray
    no_data: np.ndarray
    untested: np.ndarray
    significant: np.ndarray
    dots: np.ndarray                    # the significant cells that carry a dot on the main map
    stats: dict
    notes: dict
    dot_rule: str = "1 dot per 1° block"
    region_id: str = "africa"
    region: str = "Africa"
    iso: tuple = ()
    frame: tuple = st.FRAME


def thin(sig: np.ndarray, block: int) -> np.ndarray:
    """One cell for each block that holds a significant cell: the one nearest the centre of the block."""
    out, mid = np.zeros_like(sig), (block - 1) / 2
    at = np.argwhere(sig)
    best = {}
    for i, j in at:
        d = (i % block - mid) ** 2 + (j % block - mid) ** 2
        k = (i // block, j // block)
        if k not in best or d < best[k][0]:
            best[k] = (d, i, j)
    for _, i, j in best.values():
        out[i, j] = True
    return out


def layers(path, variable: str, years=None, scale: str = "auto") -> Layers:
    path = Path(path)
    path = path if path.is_absolute() else OUTPUTS / path
    rid, label, iso = regions.resolve(path.parent.name)
    whole = rid == "africa"
    with xr.open_dataset(path) as f:
        ds = f.load()
    if variable not in ds.data_vars or variable in NOT_MAPPED:
        raise ValueError(f"{variable!r} can not be mapped from {path.name}.")
    da = ds[variable]
    if "time" in da.dims:
        attrs = da.attrs
        da = da.sel(time=slice(*(str(y) for y in years))) if years else da
        if not da.sizes["time"]:
            raise ValueError("No data in these years.")
        years = int(da.time.dt.year[0]), int(da.time.dt.year[-1])
        da = da.mean("time").assign_attrs(attrs)
    elif years:
        raise ValueError("This file holds results for fixed periods, so years can not be chosen here.")
    v = da.values
    here = regions.region_weights(iso, da).reshape(v.shape)
    if not whole:
        v = np.where(here > 0, v, np.nan)
    if not np.isfinite(v).any():
        raise ValueError("The map would be empty: no valid cells.")
    maps.refuse_blank(da.copy(data=v), variable, years)
    p = st.describe(ds, da.copy(data=v), variable, years, scale)
    shown = np.isfinite(v)
    cls = np.where(shown, np.digitize(np.where(shown, v, 0), p.breaks), -1)
    africa, has_data = here > 0, covered(ds)
    excluded = africa & has_data & ~shown if p.excluded else np.zeros(v.shape, bool)
    no_data = ~shown & ~excluded
    flag = ds[p.significance].values if p.significance else np.zeros(v.shape)
    sig, untested = shown & (flag == 1), shown & (flag == -1)
    lat, lon = ds.latitude.values, ds.longitude.values
    # places that fall on grey land inside the frame
    x, y = _projector()(*np.meshgrid(lon, lat))
    from shapely import contains_xy, prepare
    land = geography()["land"]
    prepare(land)
    stats = {"cells_with_value": int(shown.sum()), "cells_excluded": int(excluded.sum()), "cells_no_data_in_africa": int((africa & ~has_data).sum()),
             "cells_per_class": np.bincount(cls[shown], minlength=len(p.colors)).tolist(), "no_data_shown": bool((contains_xy(land, x, y) & no_data).any() if whole else (africa & no_data).any()),
             "min": round(float(np.nanmin(v)), 4), "median": round(float(np.nanmedian(v)), 4), "max": round(float(np.nanmax(v)), 4)}
    if p.significance:
        stats |= {"cells_tested": int((shown & (flag >= 0)).sum()), "cells_significant": int(sig.sum()), "cells_untested": int(untested.sum()),
                  "p_limit": float(ds[p.significance].attrs.get("p_limit", np.nan))}
    if p.kind != "categories":
        stats["subregion_means"] = captions.subregions(ds, v) if whole else {label: round(float((v[shown] * here[shown]).sum() / here[shown].sum()), 3)}
    if p.kind == "diverging":
        w = here * shown                            # exact overlap of cell and region
        up, down = next((b for b in p.breaks if b > 0), np.inf), max((b for b in p.breaks if b < 0), default=-np.inf)
        z = np.where(shown, v, 0)
        stats |= {"area_pct_above_middle": round(float(100 * (w * (z >= up)).sum() / w.sum()), 1), "area_pct_below_middle": round(float(100 * (w * (z < down)).sum() / w.sum()), 1)}
    dots = thin(sig, st.DOT["block"])
    # what each island view can say
    notes = {}
    for name, (_, (w0, s0, e0, n0), _) in st.ISLANDS.items() if whole else ():
        q = africa & (np.abs(lat - (s0 + n0) / 2) < (n0 - s0) / 2)[:, None] & (np.abs(lon - (w0 + e0) / 2) < (e0 - w0) / 2)[None]
        if not (q & shown).any():
            notes[name] = "excluded" if (q & excluded).any() else "no data"
    if whole:
        return Layers(path, variable, ds, v, p, cls, excluded, no_data, untested, sig, dots, stats, notes)
    few = sig.sum() <= 600
    return Layers(path, variable, ds, v, p, cls, excluded, no_data, untested, sig, sig if few else dots, stats, notes, "every cell" if few else "1 dot per 1° block", rid, label, tuple(iso), region_frame(iso))


def region_frame(iso) -> tuple:
    """Frame of a regional page: the region with a margin, in the shape of the panel."""
    x0, y0, x1, y1 = gpd.GeoSeries(regions.shapes(iso).geometry, crs=4326).to_crs(maps.ALBERS).total_bounds
    cx, cy, m = (x0 + x1) / 2, (y0 + y1) / 2, 1.08 * max((x1 - x0) / st.MAP_REGION[2], (y1 - y0) / st.MAP_REGION[3])
    return cx - m * st.MAP_REGION[2] / 2, cx + m * st.MAP_REGION[2] / 2, cy - m * st.MAP_REGION[3] / 2, cy + m * st.MAP_REGION[3] / 2


# ------------------------------------------------------------------ drawing

class Page:
    """Text and boxes placed in mm from the top left corner."""
    def __init__(self, fig):
        self.ax = fig.add_axes([0, 0, 1, 1], zorder=10)
        self.ax.set(xlim=(0, st.PAGE[0]), ylim=(st.PAGE[1], 0))
        self.ax.axis("off")
        self.ax.patch.set_visible(False)
        self.texts = []

    def text(self, x, y, t, size, color=st.INK, weight="normal", ha="left", va="baseline", style="normal", room=None, spacing=1.18):
        """room = width in mm the text must fit; a text that is too wide is an error, never shrunk."""
        if room is not None and (w := max(width(q, size, weight) for q in t.split("\n"))) > room + 0.05:
            raise ValueError(f"Text does not fit ({w:.1f} of {room:.1f} mm): {t!r}")
        for k, q in enumerate(t.split("\n")):              # y is the baseline of the first line
            self.texts.append(self.ax.text(x, y + k * size * spacing * 25.4 / 72, q, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, fontstyle=style))

    def rule(self, x0, x1, y):
        self.ax.plot([x0, x1], [y, y], color=st.RULE, lw=0.4, solid_capstyle="butt")

    def box(self, x, y, w, h, **k):
        from matplotlib.patches import Rectangle
        self.ax.add_patch(r := Rectangle((x, y), w, h, **{"lw": 0, **k}))
        return r


@lru_cache(4096)
def width(t: str, size: float, weight="normal") -> float:
    """Width of one line in mm."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    return TextPath((0, 0), t, size=size, prop=FontProperties(family=st.FONT, weight=weight)).get_extents().width * 25.4 / 72 if t.strip() else 0


def wrap(t: str, size: float, room: float, weight="normal") -> str:
    lines, now = [], ""
    for w in t.split(" "):
        if now and width(f"{now} {w}", size, weight) > room:
            lines.append(now)
            now = w
        else:
            now = f"{now} {w}".strip()
    return "\n".join([*lines, now])


def _axes(fig, x, y, w, h, frame):
    W, H = st.PAGE
    ax = fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])
    ax.set(xlim=frame[:2], ylim=frame[2:], xticks=[], yticks=[], facecolor=st.OCEAN)
    for s in ax.spines.values():
        s.set(color=st.RULE, lw=st.LINE["frame"])
    return ax


def _on_land(lon, lat):
    """Projected cell centres; where the centre of a coastal cell lies in the sea, a point on the land part of the cell."""
    from shapely import contains_xy
    x, y = (np.array(q) for q in _projector()(lon, lat))
    land, h = geography()["land"], RES / 2
    for k in np.nonzero(~contains_xy(land, x, y))[0]:
        s = np.array([(-h, -h), (h, -h), (h, h), (-h, h)])
        g = Polygon(np.column_stack(_projector()(lon[k] + s[:, 0], lat[k] + s[:, 1]))).intersection(land)
        if not g.is_empty and g.area > 0:
            q = max(getattr(g, "geoms", [g]), key=lambda t: t.area).representative_point()
            x[k], y[k] = q.x, q.y
        else:
            x[k] = np.nan                               # no land in the drawn, simplified coastline
    return x, y


def _border_tones(L: Layers, X, Y):
    """Lightness below every point of the borders, averaged over about 100 km, so one thin line stays visible without a second one."""
    from scipy.ndimage import distance_transform_edt, uniform_filter
    light = st.oklab(st.linear(L.product.colors))[:, 0]
    f = np.where(L.classes >= 0, light[L.classes], 1.0)
    f = np.where(L.no_data, np.nan, f)
    k = distance_transform_edt(np.isnan(f), return_distances=False, return_indices=True)
    return uniform_filter(f[tuple(k)], 5)


def _inside(shape, x, y, lon, lat):
    """Moves dots that lie outside the region to the middle of the part of their cell inside it."""
    from shapely import contains_xy
    from shapely.geometry import Polygon
    x, y, tr, h = np.array(x, float), np.array(y, float), _projector(), RES / 2
    for k in np.nonzero(~contains_xy(shape, x, y))[0]:
        a, b = np.array([-h, h, h, -h]) + lon[k], np.array([-h, -h, h, h]) + lat[k]
        part = Polygon(np.c_[tr(a, b)]).intersection(shape)
        x[k], y[k] = (part.representative_point().coords[0] if not part.is_empty else (np.nan, np.nan))
    return x, y


def _geo(ax, L, edges, tone, main=True, clip=None, shape=None):
    """Everything that belongs to one map view, main map and island views alike."""
    from matplotlib.collections import LineCollection, PathCollection
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import PathPatch
    G, (X, Y) = geography(), edges
    land = clip or PathPatch(path_of(G["coast"]), transform=ax.transData, facecolor="none", lw=0)
    base = PathPatch(land.get_path(), facecolor=st.NO_DATA, lw=0, zorder=1)
    ax.add_patch(base)
    lat, lon = L.ds.latitude.values, L.ds.longitude.values

    def put(a):
        ax.add_artist(a)
        a.set_clip_path(PathPatch(land.get_path(), transform=ax.transData))

    if (q := cells_path(L.excluded, lat, lon)) is not None:
        put(PathPatch(q, facecolor=st.EXCLUDED, lw=0, zorder=2))
        put(PathPatch(q, facecolor="none", edgecolor=st.HATCH["excluded"], hatch=st.HATCH["main" if main else "island"], lw=0, zorder=2.5))
    im = ax.pcolormesh(X, Y, np.ma.masked_less(L.classes, 0), cmap=ListedColormap(L.product.colors), vmin=-0.5, vmax=len(L.product.colors) - 0.5, shading="flat", rasterized=True, zorder=2, antialiased=False)
    im.set_clip_path(PathPatch(land.get_path(), transform=ax.transData))
    if (q := cells_path(L.untested, lat, lon)) is not None:
        put(PathPatch(q, facecolor="none", edgecolor=st.HATCH["untested"], hatch=st.HATCH["main" if main else "island"], lw=0, zorder=2.6))
    big = [g for g in G["coast"] if g.area > 5e9]
    small = [g for g in G["coast"] if g.area <= 5e9]             # a full line would hide the colours of the small islands on the main map
    for group, lw in ((big, st.LINE["coast"]), (small, st.LINE["islet"] if main else st.LINE["coast"])):
        ax.add_patch(PathPatch(path_of(group), facecolor="none", edgecolor=st.COAST, lw=lw, zorder=4, joinstyle="round"))
    if main:
        from pyproj import Transformer
        back = Transformer.from_crs(maps.ALBERS, 4326, always_xy=True).transform
        style = {"international": "solid", "undetermined": (0, (4, 3)), "special": (0, (7, 3, 1.5, 3))}
        shores = [("lake", q) for g in G["lakes"] for part in getattr(g, "geoms", [g]) for q in (part.exterior, *part.interiors)]
        for kind, g in shores + G["lines"]:
            xy = np.asarray(segmentize(g, 20000).coords)[:, :2]
            la, lo = back(xy[:, 0], xy[:, 1])[::-1]
            i = np.clip(np.round((la - lat[0]) / RES).astype(int), 0, len(lat) - 1)
            j = np.clip(np.round((lo - lon[0]) / RES).astype(int), 0, len(lon) - 1)
            pale = tone[i, j] < 0.60
            cut = np.r_[0, np.nonzero(np.diff(pale.astype(int)))[0] + 1, len(xy) - 1]
            for a, b in zip(cut, cut[1:]):
                if b > a:
                    color = (st.LAKE if kind == "lake" else st.BORDER)["light" if pale[a] else "dark"]
                    lw = st.LINE["lake"] if kind == "lake" else st.LINE["border"] * (1 if kind == "international" else 1.25)
                    ax.plot(*xy[a:b + 1].T, color=color, lw=lw, ls=style.get(kind, "solid"), zorder=3 if kind == "lake" else 3.5,
                            solid_capstyle="butt", solid_joinstyle="round")
    marks = L.dots if main else L.significant
    if marks.any():
        i, j = np.nonzero(marks)
        at = _on_land(lon[j], lat[i])
        if shape is not None:               # a border cell gets its dot in the part that is shown
            at = _inside(shape, *at, lon[j], lat[i])
        ax.scatter(*at, s=(st.DOT["size"] * (1.6 if getattr(L, "region_id", "africa") != "africa" else 1 if main else 1.3)) ** 2, c=st.INK, edgecolors="#ffffff", linewidths=st.DOT["edge"], zorder=5)


def _graticule(ax, frame=st.FRAME, panel=st.MAP):
    tr = _projector()
    x0, x1, y0, y1 = frame
    wide = (x1 - x0) / 111000
    gap = next((g for g, least in ((20, 60), (10, 25), (5, 10), (2, 5), (1, 2.5)) if wide > least), 0.5)
    edge = {"x": LineString([(x0, y0), (x1, y0)]), "y": LineString([(x0, y0), (x0, y1)])}
    mm = (x1 - x0) / panel[2]
    for k in np.arange(-40, 100, gap):
        for axis in ("x", "y"):
            if axis == "y" and abs(k) > 40:
                continue
            s = np.linspace(-60, 60, 241) if axis == "x" else np.linspace(-60, 100, 321)
            line = LineString(np.column_stack(tr(np.full_like(s, k), s) if axis == "x" else tr(s, np.full_like(s, k))))
            hit = line.intersection(edge[axis])
            if hit.geom_type != "Point" or not (x0 + 4 * mm < hit.x < x1 - 4 * mm if axis == "x" else y0 + 4 * mm < hit.y < y1 - 3 * mm):
                continue                            # only lines that can carry their label
            ax.plot(*line.coords.xy, color=st.GRATICULE, lw=st.LINE["graticule"], zorder=0.5)
            t = f"{abs(k):g}°" + ("" if k == 0 else ("E" if k > 0 else "W") if axis == "x" else ("N" if k > 0 else "S"))
            pos = (hit.x, y0 + 1.6 * mm) if axis == "x" else (x0 + 1.4 * mm, hit.y)
            ax.text(*pos, t, fontsize=st.SIZE["label"], color=st.QUIET, ha="center" if axis == "x" else "left", va="center" if axis == "y" else "baseline", zorder=6,
                    bbox=dict(facecolor=st.OCEAN, edgecolor="none", pad=0.8))


def _key(pg: Page, L: Layers):
    p, (x, y, w, h) = L.product, st.KEY
    top = y + 3.0
    title = wrap(p.key, st.SIZE["key"], w, "semibold")
    pg.text(x, top, title, st.SIZE["key"], weight="semibold", room=w)
    top += 3.4 * (title.count("\n") + 1) - 1.0
    sw, sh, gap = 6.5, 5.7, 0.25
    if p.kind == "categories":
        for c, t in zip(p.colors, p.labels):
            if t:
                name, months = t.split("\n")
                name = wrap(name, st.SIZE["symbol"], w - sw - 1.6)
                pg.box(x, top, sw, 4.2, facecolor=c)
                pg.text(x + sw + 1.6, top + 2.4, name, st.SIZE["symbol"], room=w - sw - 1.6)
                pg.text(x + sw + 1.6, top + 2.4 + 3.1 * (name.count("\n") + 1), months, st.SIZE["symbol"], st.QUIET)
                top += 3.1 * (name.count("\n") + 2) + 2.2
        return
    n, div = len(p.colors), p.kind == "diverging"
    sh = min(sh, 74 / n)
    if div:
        pg.text(x, top + 2.4, p.up, st.SIZE["key"], room=w)
        top += 3.7
    mid = lambda k: top + (n - 1 - k + 0.5) * sh        # the highest class is on top
    for k, c in enumerate(p.colors):
        pg.box(x, top + (n - 1 - k) * sh + gap / 2, sw, sh - gap, facecolor=c)
    tx, s, num = x + sw + 1.6, st.SIZE["key"], lambda b: st.number(b, st.signed(p))
    room = w - sw - 1.6
    if p.labels:
        for k, t in enumerate(p.labels):
            pg.text(tx, mid(k), t, s, va="center_baseline", room=room)
    else:
        first, last = p.breaks[0], p.breaks[-1]
        pg.text(tx, mid(n - 1), "≥" + num(last), s, va="center_baseline", room=room)
        pg.text(tx, mid(0), p.names.get(0, "<" + num(first)), s, va="center_baseline", room=room)
        c = n // 2 if div and n % 2 and p.breaks[n // 2 - 1] < 0 < p.breaks[n // 2] else None
        for k in range(1, len(p.breaks) - 1):
            if c is None or k not in (c - 1, c):
                yy = top + (n - 1 - k) * sh
                pg.ax.plot([x + sw, x + sw + 0.9], [yy, yy], color=st.QUIET, lw=0.4, solid_capstyle="butt")
                pg.text(tx, yy, num(p.breaks[k]), s, va="center_baseline", room=room)
        if c is not None:
            pg.text(tx, mid(c), f"{num(p.breaks[c - 1])} to {num(p.breaks[c])}", s, va="center_baseline", room=room)
            pg.text(x + sw / 2, mid(c), "0", st.SIZE["label"], st.QUIET, ha="center", va="center_baseline")
    top += n * sh
    if div:
        pg.text(x, top + 3.0, p.down, st.SIZE["key"], room=w)
        top += 3.7
    # symbols, only those on the map
    items = []
    if p.significance:
        items.append(("dot", ("Significant " + ("change" if p.significance.startswith("cv") else "trend") + " (" + L.dot_rule + ")") if L.significant.any() else "No significant " + ("change" if p.significance.startswith("cv") else "trend")))
    if L.untested.any():
        items.append(("untested", "Not tested: " + p.untested))
    if L.excluded.any():
        items.append(("excluded", "Excluded: " + p.excluded))
    if L.stats["no_data_shown"]:
        items.append(("none", "No data"))
    top += 4.5
    for kind, t in items:
        t = wrap(t, st.SIZE["symbol"], w - sw - 1.6)
        if kind == "dot":
            pg.ax.scatter([x + sw / 2], [top + 1.7], s=st.DOT["size"] ** 2, c=st.INK, edgecolors="#ffffff", linewidths=st.DOT["edge"]) if L.significant.any() else None
        elif kind == "none":
            pg.box(x, top, sw, 3.4, facecolor=st.NO_DATA)
        else:
            face = st.EXCLUDED if kind == "excluded" else p.colors[len(p.colors) // 2]
            pg.box(x, top, sw, 3.4, facecolor=face)
            pg.box(x, top, sw, 3.4, facecolor="none", edgecolor=st.HATCH[kind], hatch=st.HATCH["main"])
            pg.box(x, top, sw, 3.4, facecolor="none", edgecolor=st.RULE, lw=0.4)
        pg.text(x + sw + 1.6, top + 2.5, t, st.SIZE["symbol"], room=w - sw - 1.6)
        top += 3.15 * (t.count("\n") + 1) + 1.7
    if top > y + h + 1.7:
        raise ValueError(f"The key is {top - y - h:.1f} mm too long.")


def _islands(fig, pg, L, edges):
    x, y, w, h = st.STRIP
    vw, gutter, dy, vh = st.VIEW
    pg.text(x, y + 3.1, "Enlarged views · scales vary · 0.25° grid", st.SIZE["label"], st.QUIET, room=w)
    out = {}
    tr = _projector()
    for k, (name, (label, (w0, s0, e0, n0), _)) in enumerate(st.ISLANDS.items()):
        s = np.linspace(0, 1, 20)
        px, py = tr(np.r_[w0 + s * (e0 - w0), w0 + s * (e0 - w0), np.full(20, w0), np.full(20, e0)], np.r_[np.full(20, s0), np.full(20, n0), s0 + s * (n0 - s0), s0 + s * (n0 - s0)])
        cx, cy = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
        m = max((px.max() - px.min()) / vw, (py.max() - py.min()) / vh)             # metres in one mm: the same both ways
        frame = (cx - m * vw / 2, cx + m * vw / 2, cy - m * vh / 2, cy + m * vh / 2)
        X0 = x + k * (vw + gutter)
        ax = _axes(fig, X0, y + dy, vw, vh, frame)
        _geo(ax, L, edges, None, main=False)
        pg.text(X0, y + dy - 1.4 - 2.9 * label.count("\n"), label, st.SIZE["label"], room=vw)
        km = next(q for q in (100, 50, 20, 10) if q * 1000 / m <= 8)
        a, b = X0 + vw - 1.5 - km * 1000 / m, y + dy + vh - 1.4
        pg.ax.plot([a, X0 + vw - 1.5], [b, b], color=st.QUIET, lw=0.6, solid_capstyle="butt")
        pg.text(X0 + vw - 1.5, b - 0.9, f"{km} km", st.SIZE["label"], st.QUIET, ha="right")
        if name in L.notes:
            pg.text(X0 + vw, y + dy - 1.4, L.notes[name].capitalize(), st.SIZE["label"], st.QUIET, style="italic", ha="right")
        out[name] = {"frame_m": [round(q) for q in frame], "note": L.notes.get(name)}
    return out


def _locator(fig, L) -> dict:
    """Small map of Africa with the region."""
    from matplotlib.patches import PathPatch
    x0, x1, y0, y1 = st.FRAME
    y, x = (y0 + y1) / 2, (x0 + x1) / 2
    m = max((x1 - x0) / st.LOCATOR[2], (y1 - y0) / st.LOCATOR[3]) * 0.93
    ax = _axes(fig, *st.LOCATOR, (x - m * st.LOCATOR[2] / 2, x + m * st.LOCATOR[2] / 2, y - m * st.LOCATOR[3] / 2, y + m * st.LOCATOR[3] / 2))
    for s in ax.spines.values():
        s.set_visible(False)
    ax.add_patch(PathPatch(path_of(geography()["coast"]), facecolor=st.NO_DATA, lw=0))
    g = gpd.GeoSeries(regions.shapes(L.iso).geometry, crs=4326).to_crs(maps.ALBERS)
    ax.add_patch(PathPatch(path_of(list(g)), facecolor=st.INK, edgecolor=st.INK, lw=0.4))
    return {}


def figure(L: Layers):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(st.register_fonts())
    p = L.product
    fig = plt.figure(figsize=(st.PAGE[0] / 25.4, st.PAGE[1] / 25.4), facecolor="#ffffff")
    pg = Page(fig)
    lat, lon = L.ds.latitude.values, L.ds.longitude.values
    edges = _projector()(*np.meshgrid(maps._edges(lon), maps._edges(lat)))
    whole = L.region_id == "africa"
    ax = _axes(fig, *(st.MAP if whole else st.MAP_REGION), L.frame)
    _graticule(ax, L.frame, st.MAP if whole else st.MAP_REGION)
    if whole:
        _geo(ax, L, edges, _border_tones(L, *edges))
    else:
        from .report.figures import _draw, _scale_bar
        _draw(ax, L, L.iso, False)
        _scale_bar(pg, st.MAP_REGION[0], st.MAP_REGION[1] + st.MAP_REGION[3] - 5, st.MAP_REGION[2], (L.frame[1] - L.frame[0]) / st.MAP_REGION[2])
    x, y, w, h = st.HEADER
    pg.text(x, y + 3.0, L.region.upper(), st.SIZE["series"], st.QUIET, "semibold")
    pg.text(x, y + 9.4, p.title, st.SIZE["title"], weight="semibold", room=w)
    pg.text(x, y + 14.8, p.subtitle, st.SIZE["subtitle"], st.QUIET, room=w)
    _key(pg, L)
    views = _islands(fig, pg, L, edges) if whole else _locator(fig, L)
    x, y, w, h = st.FOOTER
    pg.rule(x, x + w, y + 2.4)
    t = wrap(captions.source_line(L.ds) + ".", st.SIZE["credit"], w) + "\nProjection: Africa Albers Equal Area Conic. Boundaries: UN Geospatial. Lakes: Natural Earth." + regions.credit(L.region_id)
    pg.text(x, y + 5.8, t, st.SIZE["credit"], st.QUIET, room=w)
    pg.text(x, y + 5.8 + 3.0 * (t.count("\n") + 1) + 1.0, wrap(DISCLAIMER, st.SIZE["credit"], w), st.SIZE["credit"], st.QUIET, room=w)
    if 5.8 + 3.0 * (t.count("\n") + 1) + 1.0 + 3.0 * wrap(DISCLAIMER, st.SIZE["credit"], w).count("\n") > h:
        raise ValueError("The credits do not fit the footer.")
    return fig, views


def name_of(L: Layers, years) -> str:
    da = L.ds[L.variable]
    if "time" in da.dims:
        years = years or (int(da.time.dt.year[0]), int(da.time.dt.year[-1]))
    name = maps._file_name(L.path, L.ds, da, L.variable, years)
    # The mean of all months would get the same name as the mean of the December values (index file)
    v = L.ds.attrs.get("variable")
    return name.replace(f"{v}_mean_", f"{v}_monthly_mean_") if drought.scale_of(v) and L.variable == "mean" else name


def export(path, variable: str, years=None, folder: Path = FOLDER, dpi: int = st.DPI, name: str | None = None, scale: str = "auto") -> dict:
    """Print PDF, 600 dpi PNG, WebP preview, caption and metadata of one map.
    With a name all files go directly into the folder; without one they get the names and subfolders of the collection."""
    import io

    import matplotlib.pyplot as plt
    from PIL import Image, ImageCms
    L = layers(path, variable, years, scale)
    fig, views = figure(L)
    flat = {"captions": "_caption.txt", "metadata": "_metadata.json"}
    kinds = ("pdf", "png", "webp", "captions", "metadata")
    files = {k: folder / f"{name}{flat.get(k, f'.{k}')}" for k in kinds} if name else None
    name = name or name_of(L, years)
    files = files or {k: folder / k / f"{name}.{'json' if k == 'metadata' else 'txt' if k == 'captions' else k}" for k in kinds}
    for f in files.values():
        f.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(files["pdf"], dpi=dpi, metadata={"Title": f"{L.product.title}, {L.region}, {L.product.period}", "Subject": captions.alt_text(L), "Creator": "Africa climate tools"})
    buf = io.BytesIO()
    fig.savefig(buf, dpi=dpi, format="png")
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img.save(files["png"], dpi=(dpi, dpi), icc_profile=icc)
    small = tuple(round(q / 25.4 * st.PREVIEW_DPI) for q in st.PAGE)
    img.resize(small, Image.LANCZOS).save(files["webp"], quality=90, method=6, icc_profile=icc)
    meta = captions.metadata(L, {k: f.relative_to(folder).as_posix() for k, f in files.items()})
    meta["island_views"] = views
    files["captions"].write_text(f"{meta['caption']}\n\nAlt text: {meta['alt_text']}\n", encoding="utf-8")
    files["metadata"].write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"name": name, "pixels": img.size, "scale": L.product.scale, **{k: str(f) for k, f in files.items()}}


def _one(job):
    t = time.time()
    try:
        r = export(*job)
        return f"{r['name']}  {time.time() - t:.0f} s", None
    except Exception as e:
        return f"{job[0]} {job[1]}", f"{type(e).__name__}: {e}"


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", help="reference, all, or a result file under outputs/")
    a.add_argument("variable", nargs="?")
    a.add_argument("--years", type=int, nargs=2)
    a.add_argument("--workers", type=int, default=2)
    a = a.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    jobs = {"reference": REFERENCE, "all": collection()}.get(a.what) if a.what in ("reference", "all") else [(a.what, a.variable, tuple(a.years) if a.years else None)]
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    if len(jobs) > 1 and a.workers > 1:
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            res = []
            for r in ex.map(_one, jobs):
                res.append(r)
                print(*(q for q in r if q))
    else:
        res = [_one(j) for j in jobs]
        for r in res:
            print(*(q for q in r if q))
    bad = [r for r in res if r[1]]
    print(f"{len(res) - len(bad)} of {len(res)} maps made in {FOLDER}")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
