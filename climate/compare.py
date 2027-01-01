"""Profiles of several regions or places in one request: a table that compares them, the year of each one by month, and a chart for each."""
from __future__ import annotations

import csv
import json
from calendar import monthrange

import numpy as np
import xarray as xr

from . import analysis, indices, names, regions, variability
from .config import BASE, BASE_TAG, OUTPUTS, SEASONS

MOST = 20
MIN_COVERAGE = 50.0                          # %, below this no value is given for a region
BASIC = {"rainfall": ("pr", "mm"), "tmax": ("tasmax", "degC"), "tmin": ("tasmin", "degC"), "tmean": ("tas", "degC")}
LONG = {"rainfall": "Rainfall", "tmax": "Mean maximum temperature", "tmin": "Mean minimum temperature", "tmean": "Mean temperature"}
DEFAULT = ("rainfall", "tmax", "tmin", "Rx5day", "CDD", "TXge35")
COLUMNS = ["region", "indicator", "season", "unit", "baseline_mean", "recent_mean", "change", "change_pct", "trend_per_decade", "trend_low", "trend_high", "p_value", "trend", "area_with_values_pct"]
TREND_NOTE = ("detected = p below 0.05 (Mann-Kendall test, corrected for autocorrelation) over all years and also from 1985 on; sensitive = only over all years; not detected = neither. "
              "Many tests at once: about one in twenty can be detected by chance.")


def _frame(isos):
    b = np.array([regions.shapes(i).total_bounds for i in isos])
    return b[:, 0].min() - 0.25, b[:, 1].min() - 0.25, b[:, 2].max() + 0.25, b[:, 3].max() + 0.25


def _cut(da, *isos):
    """The part of the grid around one or more regions: the exact overlap is then calculated for few cells."""
    w, s, e, n = _frame(isos)
    return da.sel(latitude=slice(s, n), longitude=slice(w, e))


def _mean(da, iso) -> tuple[xr.DataArray, float]:
    """Mean of a region in every year or month, from the cells that have a value in all of them, and the share of its land with values."""
    x = _cut(da, iso)
    if not x.sizes["latitude"] or not x.sizes["longitude"]:
        return None, 0.0
    lead = [d for d in x.dims if d not in ("latitude", "longitude")]
    ok = x.notnull().all(lead)
    w = regions.region_weights(iso, x)
    if not (w[0] * ok.values.ravel()).any():
        return None, 0.0
    return regions.zonal_mean(w, x.where(ok), ["r"]).isel(region=0), analysis.coverage(w[0], ok.values, iso)


def _index_field(k, region, rid, iso, start, end) -> xr.DataArray:
    """Yearly values of an index: from the file for all of Africa when it is there and current, otherwise calculated for the region. Both have the same values in every cell."""
    whole = regions.resolve("Africa")[2]
    f = analysis.index_file(k, "africa", start, end, 1, None)
    if not analysis._is_current(f, analysis.index_signature(k, whole, start, end)):
        f = analysis.index_file(k, rid, start, end, 1, None)
        if not analysis._is_current(f, analysis.index_signature(k, iso, start, end)):
            analysis.compute_index([k], region, start, end)
    with analysis.open_data(f) as d:
        x = _cut(d[k], iso).load()
    return x.assign_coords(time=x.time.dt.year.values).rename(time="year")


def _row(label, key, season, unit, s, cover, base) -> dict:
    row = dict.fromkeys(COLUMNS) | {"region": label, "indicator": key, "season": season, "unit": unit, "area_with_values_pct": cover}
    if s is None or cover < MIN_COVERAGE:
        return row | {"trend": "no value"}
    s = s.dropna("year")
    old, new = s.sel(year=slice(*base)), s.sel(year=slice(base[1] + 1, None))
    a, b = float(old.mean()), float(new.mean()) if new.sizes["year"] else np.nan
    r = analysis.r
    row |= {"baseline_mean": r(a), "recent_mean": r(b), "change": r(b - a), "change_pct": r(100 * (b / a - 1), 1) if unit == "mm" and a > 0 else None}
    if s.sizes["year"] >= 20:
        t = variability.sen_interval(s.values, s.year.values)
        late = s.sel(year=slice(1985, None))
        u = variability.sen_interval(late.values, late.year.values)
        found, holds = t["p"] < 0.05, u["p"] < 0.05 and u["slope"] * t["slope"] > 0
        row |= {"trend_per_decade": r(t["slope"], 3), "trend_low": r(t["low"], 3), "trend_high": r(t["high"], 3), "p_value": analysis._p(t["p"]),
                "trend": "detected" if found and holds else "sensitive" if found else "not detected"}
    return row


def _chart(label, months, spans, f):
    """Rain above, temperature below: two scales are never put into one frame."""
    from .report.figures import TXT, _plt
    from .rainy_season import SHORT
    from . import mapstyle as st
    plt = _plt()
    rain, heat = "rainfall" in months, [k for k in ("tmax", "tmin") if k in months]
    fig, axes = plt.subplots(rain + bool(heat), 1, figsize=(170 / 25.4, (18 + 52 * (rain + bool(heat))) / 25.4), squeeze=False, sharex=True)
    axes, x = list(axes[:, 0]), np.arange(12)
    if rain:
        ax = axes[0]
        for i, (move, color) in enumerate(((-0.2, "#9fb3c0"), (0.2, "#23719a"))[:len(spans)]):
            ax.bar(x + move, months["rainfall"][i], width=0.36, color=color, lw=0, label=st.typeset(spans[i]))
        ax.set_ylabel("Rainfall (mm/month)", fontsize=TXT["text"], color=st.QUIET)
        ax.legend(fontsize=TXT["small"], frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2)
    if heat:
        ax = axes[-1]
        for k, color in (("tmax", "#b45320"), ("tmin", "#5f7fa8")):
            if k not in months:
                continue
            for i, dash in enumerate(("--", "-")[:len(spans)]):
                ax.plot(x, months[k][i], dash, color=color, lw=1.0 if i == 0 else 1.6)
            ax.annotate({"tmax": "Daily maximum", "tmin": "Daily minimum"}[k], (11, months[k][-1][11]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=TXT["small"], color=st.QUIET, annotation_clip=False)
        ax.set_ylabel("Temperature (°C)", fontsize=TXT["text"], color=st.QUIET)
        from matplotlib.lines import Line2D
        ax.legend([Line2D([], [], color=st.QUIET, ls=d, lw=w) for d, w in (("--", 1.0), ("-", 1.6))][:len(spans)], [st.typeset(q) for q in spans], fontsize=TXT["small"], frameon=False, ncol=2,
                  loc="lower right", bbox_to_anchor=(1, 1), borderaxespad=0.2, handlelength=2.6)
    for ax in axes:
        ax.grid(axis="y", color="#dfe1e3", lw=0.4)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.6, 11.6)
    axes[-1].set_xticks(x, SHORT)
    fig.text(0.01, 0.985, label, fontsize=TXT["title"] + 1, fontweight="semibold", va="top")
    fig.tight_layout(pad=0.6, rect=(0, 0, 1, 0.95))
    fig.savefig(f, dpi=300)
    plt.close(fig)


def compare_regions(region_list, indicators=None, season="annual", start_year=1981, end_year=None, work=None, progress=None) -> dict:
    """See the tool of the same name in server.py."""
    ask = plan(region_list, indicators, season, start_year, end_year)
    places, ind, end_year, base = ask["places"], ask["indicators"], ask["end_year"], ask["baseline"]
    analysis.checked(sorted({v for k in ind for v in ([BASIC[k][0]] if k in BASIC else indices.required_variables([k]))}), start_year, end_year)
    spans = [f"{base[0]}-{base[1]}", *([f"{base[1] + 1}-{end_year}"] if end_year > base[1] else [])]
    rows, monthly, series, charts = [], [], {}, []
    steps, done = len(ind) + 1, 0
    title = places[0][2] if len(places) == 1 else f"{len(places)} regions"
    folder = OUTPUTS / "profiles" / (names.work_folder(work, title, "profile") + BASE_TAG)
    part = folder.name[11:]
    tell = progress or (lambda *a: None)
    near = lambda x: _cut(x, *(p[3] for p in places))
    for k in ind:
        whole = analysis.yearly(BASIC[k][0], season, start_year, end_year, cut=near) if k in BASIC else None
        for region, rid, label, iso in places:
            field = whole if k in BASIC else _index_field(k, region, rid, iso, start_year, end_year)
            if k not in BASIC and np.isnan(field.values[0]).all():
                field = field.isel(year=slice(1, None))                   # spells that run over the year end have no first year
            s, cover = _mean(field, iso)
            unit = BASIC[k][1] if k in BASIC else indices.INDICES[k][2]
            rows.append(_row(label, k, season if k in BASIC else "annual", unit, s, cover, base))
            if s is not None and cover >= MIN_COVERAGE:
                series[label, k] = s
        done += 1
        tell(done, steps)
    cycle = {}
    for k in [q for q in ind if q in BASIC]:
        x = xr.concat([near(analysis._monthly(BASIC[k][0], y)).assign_coords(year=y) for y in range(start_year, end_year + 1)], "year")
        if k != "rainfall":                          # stored as mean x days
            x = x / xr.DataArray([[monthrange(y, m)[1] for m in x.month.values] for y in x.year.values], dims=("year", "month"), coords={"year": x.year, "month": x.month})
        for region, rid, label, iso in places:
            m, cover = _mean(x, iso)
            if m is None or cover < MIN_COVERAGE:
                continue
            two = [m.sel(year=slice(base[0], base[1])).mean("year").values, *([m.sel(year=slice(base[1] + 1, None)).mean("year").values] if len(spans) > 1 else [])]
            cycle.setdefault(label, {})[k] = two
            monthly += [{"region": label, "indicator": k, "unit": "mm/month" if k == "rainfall" else BASIC[k][1], "period": p, **{f"{i + 1:02d}": analysis.r(v, 1) for i, v in enumerate(q)}} for p, q in zip(spans, two)]
    folder.mkdir(parents=True, exist_ok=True)
    out = {"comparison": folder / f"{names.today()}_{part}_comparison.csv", "months": folder / f"{names.today()}_{part}_months.csv", "years": folder / f"{names.today()}_{part}_years.csv"}
    _csv(out["comparison"], COLUMNS, rows)
    if monthly:
        _csv(out["months"], list(monthly[0]), monthly)
    else:
        out.pop("months")
    span = range(start_year, end_year + 1)
    _csv(out["years"], ["region", "indicator", "year", "value"], [{"region": a, "indicator": k, "year": int(y), "value": analysis.r(v, 3)} for (a, k), s in series.items() for y, v in zip(s.year.values, s.values) if y in span and np.isfinite(v)])
    for region, rid, label, iso in places:
        if label in cycle and {"rainfall", "tmax", "tmin"} & set(cycle[label]):
            f = folder / f"{names.today()}_{names.slug(rid, 50)}_year-by-month.png"
            _chart(label, cycle[label], spans, f)
            charts.append(str(f))
    tell(steps, steps)
    used = sorted({v for k in ind for v in ([BASIC[k][0]] if k in BASIC else indices.required_variables([k]))})
    info = analysis.provenance(used, start_year, end_year, analysis="comparison of regions", regions=[p[1] for p in places], indicators=ind, season=season)
    points = [p[2] for p in places if regions.is_point(p[1])]
    notes = {"trend": TREND_NOTE, "periods": f"baseline {spans[0]}" + (f", recent {spans[1]}; the change between them is not tested" if len(spans) > 1 else ""),
             **({"places": "The values of a place are those of its grid cell of 0.25 degrees (about 28 km), not of a station."} if points else {}),
             **({"seasons": "Indices are always for the full year; the season applies to rainfall and temperature."} if season != "annual" and set(ind) - set(BASIC) else {}),
             **({"daily": "Daily rainfall timing comes from ERA5, so indices of heavy rain and dry spells are less certain than totals."} if set(ind) & set(analysis.DAILY_LIMITED) else {})}
    (folder / f"{names.today()}_{part}_about.json").write_text(json.dumps({"regions": [{"region": p[0], "name": p[2], "land_km2": round(regions.area(p[3]) / 1e6, 1)} for p in places], "notes": notes, **info}, indent=1, ensure_ascii=False), encoding="utf-8")
    short = ["region", "indicator", "unit", "baseline_mean", "recent_mean", "change", "trend_per_decade", "p_value", "trend"]
    answer = {"folder": str(folder), "files": {k: v.name for k, v in out.items()}, "charts": [f.rsplit("\\", 1)[-1].rsplit("/", 1)[-1] for f in charts], "season": season, "columns": short,
              "rows": [[q[c] for c in short] for q in rows[:45]], "notes": notes}
    if len(rows) > 45:
        answer["more"] = f"{len(rows) - 45} more rows are in the comparison file."
    if thin := sorted({q["region"] for q in rows if q["trend"] == "no value"}):
        answer["without_values"] = f"Less than {MIN_COVERAGE:.0f} % of the land has values for some indicators: {', '.join(thin)}."
    return answer


def _csv(f, columns, rows):
    with open(f, "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, columns)
        w.writeheader()
        w.writerows(rows)


def plan(region_list, indicators=None, season="annual", start_year=1981, end_year=None) -> dict:
    """The request with every region and indicator resolved. Wrong names are refused before any work starts."""
    if not region_list:
        raise ValueError("Give at least one region.")
    places, seen = [], set()
    for q in region_list:
        rid, label, iso = regions.resolve(q)
        if rid not in seen:
            seen.add(rid)
            places.append((q, rid, label, iso))
    if len(places) > MOST:
        raise ValueError(f"{len(places)} regions are too many for one request; the limit is {MOST}.")
    ind = list(dict.fromkeys(indicators or [k for k in DEFAULT if season == "annual" or k in BASIC]))
    if bad := [k for k in ind if k not in BASIC and k not in indices.INDICES]:
        raise ValueError(f"Unknown indicator {', '.join(bad)}. Use rainfall, tmax, tmin, tmean or an annual index such as Rx5day, CDD or TXge35.")
    if season != "annual" and season not in SEASONS:
        raise ValueError(f"Unknown season {season!r}. Use 'annual' or one of {list(SEASONS)}.")
    used = sorted({v for k in ind for v in ([BASIC[k][0]] if k in BASIC else indices.required_variables([k]))})
    end = end_year or analysis.last_year(used)
    base = BASE
    if start_year > base[0] or end < base[1]:
        raise ValueError(f"The years must include the baseline {base[0]}-{base[1]}.")
    analysis.need(used, start_year, end)
    return {"places": places, "indicators": ind, "end_year": end, "baseline": base, "start_year": start_year}
