"""Figures of a report at their printed size (170 mm wide): map panels in the publication style, time series and trend intervals.

Maps use the class limits, masks and tests of the result files. Charts are drawn from the same yearly values as the tables.
"""
from __future__ import annotations

import io
import re
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import xarray as xr

from .. import mapstyle as st, maps, publication as pub, regions
from ..config import OUTPUTS, RES
from . import stats

WIDTH = 170.0           # mm, the text width of the A4 page
TXT = {"title": 8.5, "text": 7.5, "small": 7.0}
WET, DRY_, BAR, BAND = "#4b9f95", "#b37a3b", "#4c8fc6", "#ebeced"


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(st.register_fonts() | {"svg.fonttype": "path", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": st.RULE, "axes.linewidth": 0.5,
                                               "xtick.color": st.QUIET, "ytick.color": st.QUIET, "xtick.major.width": 0.4, "ytick.major.width": 0.4, "xtick.major.size": 2, "ytick.major.size": 0,
                                               "xtick.labelsize": TXT["small"], "ytick.labelsize": TXT["small"]})
    return plt


def save(fig, folder: Path, name: str, vector: bool) -> dict:
    """Charts as SVG and PNG, maps as PNG at 400 dpi."""
    from PIL import Image
    plt = _plt()
    out = {}
    if vector:
        fig.savefig(folder / f"{name}.svg", metadata={"Date": None, "Creator": "Africa climate tools"})
        out["svg"] = f"{name}.svg"
    buf = io.BytesIO()
    fig.savefig(buf, dpi=400, format="png")
    size = [float(q) * 25.4 for q in fig.get_size_inches()]
    plt.close(fig)
    buf.seek(0)
    Image.open(buf).convert("RGB").save(folder / f"{name}.png", dpi=(400, 400), optimize=True)
    return out | {"png": f"{name}.png", "width_mm": round(size[0], 1), "height_mm": round(size[1], 1)}


# ------------------------------------------------------------------ maps

def panel(path, variable, years, iso) -> SimpleNamespace:
    """What one map shows: the same masks and tests as the publication maps, for any region."""
    with xr.open_dataset(path) as f:
        ds = f.load()
    da = ds[variable]
    if "time" in da.dims:
        attrs = da.attrs
        da = da.sel(time=slice(*(str(y) for y in years))).mean("time").assign_attrs(attrs)
        years = tuple(years)
        maps.refuse_blank(da, variable, years)
    p = st.describe(ds, da, variable, years)
    v = da.values
    here = regions.region_weights(iso, da).reshape(v.shape) > 0
    v = np.where(here, v, np.nan)
    shown = np.isfinite(v)
    excluded = here & pub.covered(ds) & ~shown if p.excluded else np.zeros(v.shape, bool)
    flag = ds[p.significance].values if p.significance else np.zeros(v.shape)
    sig = shown & (flag == 1)
    return SimpleNamespace(ds=ds, da=da, variable=variable, years=years, product=p, values=v, shown=shown, excluded=excluded, no_data=~shown & ~excluded, here=here,
                           untested=shown & (flag == -1), significant=sig, dots=pub.thin(sig, st.DOT["block"]))


def _classify(L, p):
    L.product, L.classes = p, np.where(L.shown, np.digitize(np.where(L.shown, L.values, 0), p.breaks), -1)


@lru_cache(4)
def _shape(iso: tuple):
    """Projected outline of the region, and the frame of its map with the height-to-width ratio kept between 0.6 and 1.15."""
    import geopandas as gpd
    part = regions.shapes(iso)
    g = gpd.GeoSeries(part.geometry, crs=4326).to_crs(maps.ALBERS).union_all()
    x0, y0, x1, y1 = g.bounds
    m = 0.04 * max(x1 - x0, y1 - y0)
    x0, x1, y0, y1 = x0 - m, x1 + m, y0 - m, y1 + m
    w, h = x1 - x0, y1 - y0
    if h / w > 1.15:
        d = (h / 1.15 - w) / 2
        x0, x1 = x0 - d, x1 + d
    elif h / w < 0.6:
        d = (0.6 * w - h) / 2
        y0, y1 = y0 - d, y1 + d
    return g, (x0, x1, y0, y1)


def _draw(ax, L, iso, africa):
    from matplotlib.patches import PathPatch
    lat, lon = L.ds.latitude.values, L.ds.longitude.values
    edges = pub._projector()(*np.meshgrid(maps._edges(lon), maps._edges(lat)))
    tone = pub._border_tones(L, *edges)
    if africa:
        pub._geo(ax, L, edges, tone)
        return edges
    g, _ = _shape(tuple(iso))
    around = PathPatch(pub.path_of(pub.geography()["coast"]), facecolor="#f1f2f2", edgecolor=st.COAST, lw=0.3, zorder=0.2)
    ax.add_patch(around)
    clip = PathPatch(pub.path_of([g]), transform=ax.transData, facecolor="none", lw=0)
    pub._geo(ax, L, edges, tone, main=True, clip=clip, shape=g)
    ax.add_patch(PathPatch(pub.path_of([g]), facecolor="none", edgecolor=st.INK, lw=0.7, zorder=4.5, joinstyle="round"))
    return edges


def _colour_key(pg, p, x, y, w):
    """Horizontal key: limits below the class borders; the outer classes are open."""
    n = len(p.colors)
    title = p.key
    pg.text(x + w / 2, y + 2.4, title, TXT["text"], weight="semibold", ha="center", room=w)
    top = y + 3.9
    if p.up:
        pg.text(x, top + 2.4, p.down, TXT["small"], st.QUIET)
        pg.text(x + w, top + 2.4, p.up, TXT["small"], st.QUIET, ha="right")
        top += 3.4
    sw = w / n
    for k, c in enumerate(p.colors):
        pg.box(x + k * sw + 0.1, top, sw - 0.2, 3.4, facecolor=c)
    dates = bool(p.labels) and str(p.labels[0]).startswith("before ")      # "from 1 Mar" is too long below a class: the date stands at its border
    if p.labels and not dates:
        for k, t in enumerate(p.labels):
            pg.text(x + (k + 0.5) * sw, top + 6.4, t, TXT["small"], ha="center", room=sw)       # labels that would run into each other are an error
        return top + 7.4
    names = [t.removeprefix("from ") for t in p.labels[1:]] if dates else [st.number(b, st.signed(p)) for b in p.breaks]
    wide = max(pub.width(t, TXT["small"]) for t in names) + 1.0
    step = int(np.ceil(wide / sw))
    mid = (len(names) - 1) / 2
    for k, t in enumerate(names):
        # with fewer labels than limits, both sides of a diverging key keep the same ones
        far = k if p.kind != "diverging" else int(abs(k - mid) - (0 if len(names) % 2 else 0.5))
        if far % step == 0:
            pg.text(x + (k + 1) * sw, top + 6.4, t, TXT["small"], ha="center")
    return top + 7.4


def _symbols(pg, panels, y):
    """One line of symbols for all panels: only those that occur."""
    items = []
    if any(L.significant.any() for L in panels):
        items.append(("dot", "Significant (1 dot per 1° block)"))
    if any(L.product.significance and not L.significant.any() for L in panels):
        one = [L for L in panels if L.product.significance and not L.significant.any()]
        items.append(("none", f"No significant cell: {', '.join(L.label for L in one)}" if len(panels) > 1 else "No significant cell"))
    for kind, word in (("untested", "Not tested: "), ("excluded", "Excluded: ")):
        for t in dict.fromkeys(getattr(L.product, kind) for L in panels if getattr(L, kind).any()):
            items.append((kind, word + t))
    if any((L.here & L.no_data).any() for L in panels):
        items.append(("grey", "No data"))
    x = 0.3
    for kind, t in items:
        lead = 0 if kind == "none" else 7.6
        room = pub.width(t, TXT["small"]) + lead + 5
        if x > 1 and x + room > WIDTH + 4:
            x, y = 0.3, y + 4.2
        if kind == "dot":
            pg.ax.scatter([x + 3], [y + 1.6], s=(st.DOT["size"] * 1.4) ** 2, c=st.INK, edgecolors="#ffffff", linewidths=st.DOT["edge"])
        elif kind == "grey":
            pg.box(x, y, 6, 3, facecolor=st.NO_DATA)
        elif kind != "none":
            pg.box(x, y, 6, 3, facecolor=st.EXCLUDED if kind == "excluded" else "#f0efea")
            pg.box(x, y, 6, 3, facecolor="none", edgecolor=st.HATCH[kind], hatch=st.HATCH["main"])
            pg.box(x, y, 6, 3, facecolor="none", edgecolor=st.RULE, lw=0.4)
        pg.text(x + lead, y + 2.4, t, TXT["small"], st.QUIET, room=WIDTH - lead)
        x += room
    return y + (4.2 if items else 0)


def _strip(fig, pg, L, edges, x, y, w, size):
    """The five island views of Africa below a map panel, each with its own scale."""
    short = {"Cabo Verde": "Cabo Verde", "São Tomé and Príncipe": "São Tomé\nand Príncipe", "Comoros": "Comoros", "Seychelles": "Seychelles", "Mauritius": "Mauritius"}
    gap = 1.2
    vw = (w - 4 * gap) / 5
    vh, tr = 9.5, pub._projector()
    W, H = size
    for k, (name, (_, (w0, s0, e0, n0), _)) in enumerate(st.ISLANDS.items()):
        s = np.linspace(0, 1, 20)
        px, py = tr(np.r_[w0 + s * (e0 - w0), w0 + s * (e0 - w0), np.full(20, w0), np.full(20, e0)], np.r_[np.full(20, s0), np.full(20, n0), s0 + s * (n0 - s0), s0 + s * (n0 - s0)])
        m = max((px.max() - px.min()) / vw, (py.max() - py.min()) / vh)
        cx, cy = (px.min() + px.max()) / 2, (py.min() + py.max()) / 2
        X0 = x + k * (vw + gap)
        ax = fig.add_axes([X0 / W, 1 - (y + vh) / H, vw / W, vh / H])
        ax.set(xlim=(cx - m * vw / 2, cx + m * vw / 2), ylim=(cy - m * vh / 2, cy + m * vh / 2), xticks=[], yticks=[], facecolor=st.OCEAN)
        for q in ax.spines.values():
            q.set(visible=True, color=st.RULE, lw=st.LINE["frame"])
        pub._geo(ax, L, edges, None, main=False)
        for j, t in enumerate(short[name].split("\n")):
            pg.text(X0, y + vh + 2.5 + 2.4 * j, t, 6.5 if w > 75 else 6.0, st.QUIET, room=vw + gap + 0.6)


def map_figure(panels: list, iso, shared=False, scale="auto"):
    """Up to six maps, two in a row, or three small ones of a region. `shared` = one colour key for all; otherwise every map has its own."""
    africa = len(iso) > 50
    plt = _plt()
    if shared:                           # class limits from all panels together, so equal colours mean equal values
        L0 = panels[0]
        _, _, lev, ramp, _, _ = maps._style(L0.ds, L0.da, L0.variable, L0.years)
        lim = [float(q) for q in maps.class_limits(np.concatenate([L.values[L.shown] for L in panels]), lev, ramp, L0.variable, scale)]
        colors = (st.diverging if L0.product.kind == "diverging" else st.shades)(next(b for a, b in st.PALETTE if a == ramp), len(lim) + 1)
    for L in panels:
        if shared:
            L.product.breaks, L.product.colors = lim, colors
        _classify(L, L.product)
    cols = 1 if len(panels) == 1 else 3 if len(panels) in (3, 5, 6) and shared and not africa else 2
    gap, rows = 6.0 if cols < 3 else 4.0, -(-len(panels) // cols)
    w = 110.0 if cols == 1 else 70.0 if rows > 1 and cols == 2 else (WIDTH - 0.6 - gap * (cols - 1)) / cols        # two rows of maps fit one page
    left = (WIDTH - cols * w - gap * (cols - 1)) / 2
    frame = st.FRAME if africa else _shape(tuple(iso))[1]
    h = w * (frame[3] - frame[2]) / (frame[1] - frame[0])
    head, strip, key = 5.0, 16.5 if africa else 2.0, 15.5
    one = head + h + strip + (0 if shared else key)
    H = rows * one + (key if shared else 0) + 11
    fig = plt.figure(figsize=(WIDTH / 25.4, H / 25.4), facecolor="#ffffff")
    pg = pub.Page.__new__(pub.Page)
    pg.ax = fig.add_axes([0, 0, 1, 1], zorder=10)
    pg.ax.set(xlim=(0, WIDTH), ylim=(H, 0))
    pg.ax.axis("off")
    pg.ax.patch.set_visible(False)
    pg.texts = []
    low = 0
    for k, L in enumerate(panels):
        x = left + (k % cols) * (w + gap)
        y = (k // cols) * one
        pg.text(x, y + 3.2, f"{L.letter}  {L.label}", TXT["title"], weight="semibold", room=w)
        ax = fig.add_axes([x / WIDTH, 1 - (y + head + h) / H, w / WIDTH, h / H])
        ax.set(xlim=frame[:2], ylim=frame[2:], xticks=[], yticks=[], facecolor=st.OCEAN)
        for q in ax.spines.values():
            q.set(visible=True, color=st.RULE, lw=st.LINE["frame"])
        edges = _draw(ax, L, iso, africa)
        if africa:
            _strip(fig, pg, L, edges, x, y + head + h + 1.0, w, (WIDTH, H))
        else:
            _scale_bar(pg, x, y + head + h, w, (frame[1] - frame[0]) / w)
        if not shared:
            low = max(low, _colour_key(pg, L.product, x + 2, y + head + h + strip, w - 4))
    if shared:
        low = _colour_key(pg, panels[0].product, 20, rows * one, WIDTH - 40)
    end = _symbols(pg, panels, low + 1.8)
    return _crop(fig, pg, H, end + 0.5)


def frame(fig, title: str, foot: list[str]):
    """Adds a title above and source lines below a finished sheet, without changing the size of the maps."""
    import textwrap
    H = fig.get_size_inches()[1] * 25.4
    heads = textwrap.wrap(title, 92)
    lines = [q for t in foot for q in textwrap.wrap(t, 138)]
    top, low = 4.0 + 5.0 * len(heads), 3.0 + 3.2 * len(lines)
    new = H + top + low
    for ax in fig.axes:
        x0, y0, w, h = ax.get_position().bounds
        ax.set_position([x0, (y0 * H + low) / new, w, h * H / new])
    fig.set_size_inches(WIDTH / 25.4, new / 25.4)
    for k, t in enumerate(heads):
        fig.text(0.002, 1 - (4.2 + 5.0 * k) / new, t, fontsize=11, fontweight="semibold", color=st.INK, va="baseline")
    for k, t in enumerate(lines):
        fig.text(0.002, (low - 3.0 - 3.2 * k) / new, t, fontsize=6.5, color=st.QUIET, va="baseline")


def _scale_bar(pg, x, y, w, metres):
    km = next((q for q in (1000, 500, 200, 100, 50, 20, 10, 5) if q * 1000 / metres <= w / 4), 2)
    a, b = x + w - 2 - km * 1000 / metres, x + w - 2
    pg.ax.plot([a, b], [y - 2, y - 2], color=st.INK, lw=0.7, solid_capstyle="butt")
    pg.ax.text(b, y - 3, f"{km:,} km", fontsize=TXT["small"], color=st.INK, ha="right", bbox=dict(facecolor="#ffffff", alpha=0.8, edgecolor="none", pad=0.6))


def _crop(fig, pg, H, used):
    """Take away the empty strip at the bottom without changing any size."""
    for ax in fig.axes:
        x0, y0, w, h = ax.get_position().bounds
        if ax is pg.ax:
            ax.set_ylim(used, 0)
            ax.set_position([0, 0, 1, 1])
        else:
            top = (1 - y0 - h) * H
            ax.set_position([x0, 1 - (top + h * H) / used, w, h * H / used])
    fig.set_size_inches(WIDTH / 25.4, used / 25.4)
    return fig


# ------------------------------------------------------------------ charts

def _grid_of(n):
    cols = 1 if n == 1 else 2 if n in (2, 4) else 3
    return cols, -(-n // cols)


def series_figure(b, stem, places, kind):
    """Small charts on one scale. kind 'series': yearly difference from the reference mean in %; 'area': yearly share of the area."""
    ev, plt = b.ev, _plt()
    places = [q for q in places if f"{stem}.{q}" in ev.series and all(x is not None for x in ev.series[f"{stem}.{q}"]["values"])]
    if not places:
        return None
    cols, rows = _grid_of(len(places))
    fig, axes = plt.subplots(rows, cols, figsize=(WIDTH / 25.4, (12 + 40 * rows if cols > 1 else 62) / 25.4), sharex=True, sharey=True, squeeze=False)
    top = 0
    for ax, q in zip(axes.flat, places):
        s = ev.series[f"{stem}.{q}"]
        x, v = np.array(s["years"]), np.array(s["values"], float)
        ax.axvspan(b.base[0] - 0.5, b.base[1] + 0.5, color=BAND, lw=0, zorder=0)
        if b.s.get("form"):
            ax.axvspan(b.new[0] - 0.5, b.new[1] + 0.5, color="#dcd6c6", lw=0, zorder=0)
        ax.grid(axis="y", color="#dfe1e3", lw=0.4)
        ax.set_axisbelow(True)
        if kind == "series":
            ref = ev.v(f"{stem}.{q}.ref")
            rel = s["unit"] == "mm"
            v = 100 * (v - ref) / ref if rel else v - ref
            ax.bar(x, v, width=0.78, color=np.where(v >= 0, WET, DRY_), lw=0)
            ax.axhline(0, color=st.QUIET, lw=0.6)
            if b.strength(f"{stem}.{q}.trend") != "none":            # Sen's line through the median point, the estimator of the tables
                slope = ev.v(f"{stem}.{q}.trend") / 10 * (100 / ref if rel else 1)
                c = np.median(v - slope * x)
                ax.plot(x[[0, -1]], c + slope * x[[0, -1]], color=st.INK, lw=1.0)
        else:
            ax.bar(x, v, width=0.78, color=DRY_, lw=0)
        top = max(top, np.abs(v).max())
        ax.set_title(b.p.names[q], fontsize=TXT["title"], fontweight="semibold", loc="left", color=st.INK, pad=3)
        ax.set_xlim(b.start - 0.8, b.end + 0.8)
        ax.set_xticks([y for y in range(1980, b.end + 1, 10) if y >= b.start])
        ax.tick_params(labelbottom=True)
    for ax in axes.flat[len(places):]:
        ax.axis("off")
    axes[0, 0].set_ylim((-1.06 * top, 1.06 * top) if kind == "series" else (0, min(1.06 * top, 100)))
    from matplotlib.ticker import FuncFormatter
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda t, _: st.number(round(t, 6), kind == "series")))
    for r in range(rows):
        axes[r, 0].set_ylabel("Difference (%)" if kind == "series" else "Area (%)", fontsize=TXT["text"], color=st.QUIET)
    fig.tight_layout(pad=0.4, w_pad=1.2, h_pad=1.2)
    return fig


def cycle_figure(b, names):
    """Mean rainfall of the months in two periods."""
    from ..rainy_season import SHORT
    ev, plt = b.ev, _plt()
    fig, ax = plt.subplots(figsize=(WIDTH / 25.4, 62 / 25.4))
    x = np.arange(12)
    for tag, move, color, key in (("ref", -0.2, "#9fb3c0", "base"), ("recent", 0.2, "#23719a", "new")):
        ax.bar(x + move, [ev.v(f"cycle.{tag}.m{k + 1}") for k in range(12)], width=0.36, color=color, lw=0, label=names[key])
    ax.set_xticks(x, SHORT)
    ax.set_xlim(-0.6, 11.6)
    ax.grid(axis="y", color="#dfe1e3", lw=0.4)
    ax.set_axisbelow(True)
    ax.set_ylabel("Rainfall (mm/month)", fontsize=TXT["text"], color=st.QUIET)
    ax.legend(fontsize=TXT["small"], frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1), borderaxespad=0.2)
    fig.tight_layout(pad=0.4)
    return fig


def forest_figure(b, stems):
    """Relative trend and 95 % interval of every region, one panel for each indicator."""
    from .evidence import SHORT
    ev, plt = b.ev, _plt()
    places = [q for q in b.p.main if any(ev.ok(f"{s}.{q}.trend_pct") for s in stems)]
    fig, axes = plt.subplots(1, len(stems), figsize=(WIDTH / 25.4, (17 + 6.5 * len(places)) / 25.4), sharey=True, squeeze=False)
    y = np.arange(len(places))[::-1]
    for ax, s in zip(axes[0], stems):
        ax.axvline(0, color=st.QUIET, lw=0.7, zorder=1)
        ax.grid(axis="x", color="#dfe1e3", lw=0.4)
        ax.set_axisbelow(True)
        for k, q in zip(y, places):
            r = f"{s}.{q}"
            if not ev.ok(f"{r}.trend_pct"):
                ax.text(0, k, " n/a", fontsize=TXT["small"], color=st.QUIET, va="center")
                continue
            m, lo, hi = (ev.v(f"{r}.{x}") for x in ("trend_pct", "trend_pct_low", "trend_pct_high"))
            c = WET if m > 0 else DRY_
            seen = b.strength(f"{r}.trend") != "none"
            ax.plot([lo, hi], [k, k], color=c, lw=1.5, solid_capstyle="round", zorder=2)
            ax.plot(m, k, "o", ms=5, mfc=c if seen else "#ffffff", mec=c, mew=1.2, zorder=3)
        ax.set_title("Annual rainfall" if s.startswith("rainfall") else SHORT[s.split(".")[0]], fontsize=TXT["title"], fontweight="semibold", loc="left", color=st.INK, pad=4)
        ax.set_xlabel("% of reference mean per decade", fontsize=TXT["small"], color=st.QUIET)
        ax.xaxis.set_major_formatter(lambda t, _: st.number(round(t, 6), True))
        ax.spines["left"].set_visible(False)
        ax.set_ylim(-0.6, len(places) - 0.4)
    axes[0, 0].set_yticks(y, [b.p.names[q] for q in places], fontsize=TXT["text"], color=st.INK)
    fig.tight_layout(pad=0.4, w_pad=1.5)
    return fig


# ------------------------------------------------------------------ all figures of a report

LABEL = {"mean": "Mean, {base}", "mean_recent": "Mean, {new}", "change_pct": "Relative change", "slope_per_decade": "Trend, {trend}", "cv": "Variability, {base}", "cv_change": "Change in variability",
         "pct_months_le_1": "Months in drought, {new}", "change_pct_months_le_1": "Change in months in drought", "longest_change": "Change in the longest dry spell", "longest_slope_per_decade": "Trend in the longest dry spell",
         "Rx5day": "Wettest five days", "CDD": "Longest dry spell", "onset": "Mean start, {new}", "length_change": "Change in the length", "percent_of_normal": "Percent of normal", "spi_3": "Three months (SPI-3)", "total": "Rainfall", "anomaly": "Rainfall minus normal", "temperature_anomaly": "Maximum temperature minus normal",
         "THI72": "Moderate: cattle and sheep", "THI79": "High: dairy cattle, goats, pigs", "THI84": "Extreme: pigs", "THI79L": "Longest run of high stress"}


FOLDER = "figures-and-maps"
FILE = {"means": "mean-rainfall", "trend": "rainfall-trends", "series": "rainfall-by-year", "seasons": "seasonal-rainfall-trends", "cv": "rainfall-variability", "tmax": "maximum-temperature",
        "tmin": "minimum-temperature", "tmean": "mean-temperature", "extremes": "wettest-days-and-dry-spells", "forest": "trends-by-region", "spells": "rainy-season-dry-spells",
        "drought": "drought", "area": "area-in-drought", "cycle": "rainfall-by-month", "onset": "rainy-season", "levels": "return-levels", "heat": "heat", "water": "water-balance", "month": "month", "farm": "livestock-heat-stress", "scales": "drought-by-timescale", "means_p": "difference", "years_p": "rainfall-by-year", "index_p": "indices", "normal_p": "normals", "event_f": "event"}


def draw(block, b, folder: Path, prefix: str = "") -> dict | None:
    d = block["draw"]
    span = lambda a: f"{a[0]}–{a[1]}"
    names = {"base": span(b.s["baseline"]), "new": span(b.s["comparison"]), "trend": span(b.s["trend_period"])}
    if d["kind"] == "maps":
        from .evidence import SEASON_NAME
        names = {"base": span(b.s["baseline"]), "new": span(b.s["comparison"]), "trend": span(b.s["trend_period"])}
        ps = []
        for k, (key, variable, years) in enumerate(d["panels"]):
            L = panel(b.maps[key], variable, years, b.s["iso3"])
            season = key.split(".")[1] if "." in key else "annual"
            scale = re.match(r"(SPE?I)(\d+)_drought$", key)
            L.letter, L.label = "ABCD"[k], f"{scale[1]}-{scale[2]}" if scale else SEASON_NAME[season] if season != "annual" else LABEL[variable].format(**names) if variable in LABEL else L.product.title
            ps.append(L)
        fig = map_figure(ps, b.s["iso3"], d.get("shared", False))
    elif d["kind"] in ("series", "area"):
        fig = series_figure(b, d["stem"], d["places"], d["kind"])
    elif d["kind"] == "cycle":
        fig = cycle_figure(b, names)
    else:
        fig = forest_figure(b, d["stems"])
    if fig is None:
        return None
    return save(fig, folder, f"{prefix}Figure-{block['number']:02d}_{FILE.get(block['id'], block['id'])}", d["kind"] != "maps")
