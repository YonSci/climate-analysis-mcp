"""Free periods and decades: the mean of each period against a reference period, as a table, a chart of the years, and maps with one colour key."""
from __future__ import annotations

import json

import numpy as np
import xarray as xr

from . import analysis, compare, indices, names, regions
from .config import ARID_MM, BASE, BASE_TAG, OUTPUTS, SEASON_MM

LEAST, LEAST_REFERENCE, SHORT, MOST, FEW = 5, 10, 10, 9, 0.8          # years of a period and of the reference; below SHORT years a period is called short; share of the years that must have a value
COLUMNS = ["indicator", "season", "unit", "period", "years_used", "mean", "reference", "reference_mean", "difference", "difference_pct", "difference_in_sd", "area_with_values_pct", "note"]
NOTE = ("Differences between periods are not tested. difference_in_sd compares them with the usual spread between single years of the reference. A decade also holds slow natural swings, so one warm or wet decade is not a trend; "
        "analyze_variability tests trends.")


def decades(start: int, end: int) -> list[tuple[int, int]]:
    """1981-1990, 1991-2000 ...; the last one ends with the data and is left out below LEAST years."""
    first = start + (1 - start) % 10
    out = [(a, min(a + 9, end)) for a in range(first, end + 1, 10)]
    return [(a, b) for a, b in out if b - a + 1 >= LEAST]


def _years(q, what) -> tuple[int, int]:
    try:
        a, b = (int(y) for y in q)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be two years, for example [2001, 2010].") from None
    return a, b


def plan(region, indicators=None, periods=None, reference=None, season="annual", end_year=None) -> dict:
    """The request with its defaults. Wrong years are refused before any work starts."""
    ask = compare.plan([region], indicators or ["rainfall"], season, min(1981, BASE[0]), end_year)
    end = ask["end_year"]
    ref = _years(reference, "reference") if reference else BASE
    ps = decades(1981, end) if periods in (None, [], "decades") else list(dict.fromkeys(_years(p, "A period") for p in periods))
    if len(ps) > MOST:
        raise ValueError(f"{len(ps)} periods are too many; the limit is {MOST}.")
    for (a, b), least, what in ((ref, LEAST_REFERENCE, "reference"), *((p, LEAST, "period") for p in ps)):
        if not 1981 <= a <= b <= end:
            raise ValueError(f"The {what} {a}-{b} is not inside the data, which cover 1981-{end}.")
        if b - a + 1 < least:
            raise ValueError(f"The {what} {a}-{b} is too short; it needs at least {least} years. For single years use the yearly values of compare_regions.")
    return {**ask, "periods": ps, "reference": ref}


def _mean_of(x, a, b):
    """Mean over the years a..b in every cell, if at least FEW of the years have a value."""
    q = x.sel(year=slice(a, b))
    return q.mean("year").where(q.notnull().sum("year") >= FEW * (b - a + 1))


def _file(k, field, a, b, ref, season, rid, label, end, dry):
    """One period of rainfall or temperature in the form of a variability file, so that every map style and export works."""
    now, then = _mean_of(field, a, b), _mean_of(field, *ref)
    unit, when, vs = compare.BASIC[k][1], f"{a}-{b}", f"{a}-{b}_vs_{ref[0]}-{ref[1]}"
    ds = xr.Dataset({"mean_recent": now.assign_attrs(units=unit, long_name=f"Mean {when}", period=when), "change": (now - then).assign_attrs(units=unit, long_name=f"{when} minus {ref[0]}-{ref[1]}", period=vs)})
    if k == "rainfall":
        pct = (100 * (now - then) / then).where(~dry & (then >= SEASON_MM))
        ds["change_pct"] = pct.assign_attrs(units="%", long_name=f"{when} minus {ref[0]}-{ref[1]}", period=vs)
    covered = np.isfinite(now.values) & np.isfinite(then.values)
    ds = analysis.with_reasons(ds, covered, **({"ARID": dry.values, "DRY_SEASON": then.values < SEASON_MM} if k == "rainfall" else {}))
    ds.attrs = {"region": label, "variable": k, "season": season, "baseline": f"{ref[0]}-{ref[1]}", "baseline_years_used": f"{ref[0]}-{ref[1]}",
                **analysis.provenance([compare.BASIC[k][0]], 1981, end, analysis="period means", season=season, region=rid, period=when, reference=f"{ref[0]}-{ref[1]}")}
    return analysis.save(ds, OUTPUTS / "periods" / rid / f"{k}_{season}_{when}_vs_{ref[0]}-{ref[1]}.nc")


def _chart(label, title, unit, s, ps, ref, f):
    """The value of every year as a dot, the mean of every period as a line over its years, the reference as a dashed line."""
    from . import mapstyle as st
    from .report.figures import TXT, _plt
    plt = _plt()
    fig, ax = plt.subplots(figsize=(170 / 25.4, 78 / 25.4))
    ax.plot(s.year.values, s.values, "o", ms=3, color="#9fb3c0", mew=0, zorder=2)
    mean = float(s.sel(year=slice(*ref)).mean())
    ax.axhline(mean, color=st.QUIET, lw=0.9, ls=(0, (4, 3)), zorder=1)
    lo, hi = float(np.nanmin(s.values)), float(np.nanmax(s.values))
    room, seen = 0.055 * (hi - lo), []
    for a, b in sorted(ps):
        m = float(s.sel(year=slice(a, b)).mean())
        ax.plot([a - 0.4, b + 0.4], [m, m], color="#23719a", lw=2.2, solid_capstyle="butt", zorder=3)
        crowded = sum(not (b < c or a > d) for c, d in seen)             # periods that overlap get their label below the line
        ax.text((a + b) / 2, m + (room if crowded % 2 == 0 else -room), f"{m:,.0f}" if abs(m) >= 100 else f"{m:.1f}", ha="center", va="bottom" if crowded % 2 == 0 else "top", fontsize=TXT["small"], fontweight="semibold", color="#1b4f6b", zorder=4,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=0.6))
        seen.append((a, b))
    ax.set_ylim(lo - 3 * room, hi + 3 * room)
    ax.set_xlim(s.year.values[0] - 1.5, s.year.values[-1] + 1.5)
    ax.grid(axis="y", color="#dfe1e3", lw=0.4)
    ax.set_axisbelow(True)
    ax.set_ylabel(unit, fontsize=TXT["text"], color=st.QUIET)
    fig.text(0.01, 0.985, f"{label}: {title}", fontsize=TXT["title"] + 1, fontweight="semibold", va="top")
    fig.text(0.01, 0.905, st.typeset(f"Dots: single years. Blue lines: mean of each period. Dashed: mean of the reference {ref[0]}-{ref[1]}."), fontsize=TXT["small"], color=st.QUIET, va="top")
    fig.tight_layout(pad=0.6, rect=(0, 0, 1, 0.87))
    fig.savefig(f, dpi=300)
    plt.close(fig)


def compare_periods(region="Africa", indicators=None, periods=None, reference=None, season="annual", end_year=None, maps=True, work=None, progress=None) -> dict:
    """See the tool of the same name in server.py."""
    from . import mapstyle, panels
    ask = plan(region, indicators, periods, reference, season, end_year)
    (given, rid, label, iso), = ask["places"]
    ps, ref, end, ind, r = ask["periods"], ask["reference"], ask["end_year"], ask["indicators"], analysis.r
    folder = OUTPUTS / "periods" / (names.work_folder(work, label, "periods") + BASE_TAG)
    part, tell = folder.name[11:], progress or (lambda *a: None)
    folder.mkdir(parents=True, exist_ok=True)
    rows, years, files, notes = [], [], {"charts": [], "maps": [], "grids": []}, {"differences": NOTE}
    near = lambda x: compare._cut(x, iso)
    for step, k in enumerate(ind):
        basic = k in compare.BASIC
        field = analysis.yearly(compare.BASIC[k][0], season, 1981, end, cut=near) if basic else compare._index_field(k, given, rid, iso, 1981, end)
        if np.isnan(field.values[0]).all():
            field = field.isel(year=slice(1, None))                                # spells and seasons that run over the year end have no first year
        w = regions.region_weights(iso, field)
        field = field.where(xr.DataArray(w[0].reshape(field.shape[1:]) > 0, dims=("latitude", "longitude")))
        s, cover = compare._mean(field, iso)
        if s is None or cover < compare.MIN_COVERAGE:
            notes[k] = f"Less than {compare.MIN_COVERAGE:.0f} % of the land has values in all years, so no regional mean is given."
            continue
        s = s.dropna("year")
        unit, when = (compare.BASIC[k][1] if basic else indices.INDICES[k][2]), season if basic else "annual"
        old = s.sel(year=slice(*ref))
        mean, sd = float(old.mean()), float(old.std(ddof=1))
        for a, b in ps:
            q = s.sel(year=slice(a, b))
            m, n = float(q.mean()), q.sizes["year"]
            say = [f"short: {n} years"] if n < SHORT else []
            if (a, b) == ref:
                say.append("is the reference")
            elif a <= ref[1] and b >= ref[0]:
                say.append("shares years with the reference")
            rows.append(dict(zip(COLUMNS, [k, when, unit, f"{a}-{b}", n, r(m), f"{ref[0]}-{ref[1]}", r(mean), r(m - mean + 0.0), r(100 * (m / mean - 1), 1) if unit == "mm" and mean > 0 else None, (r((m - mean) / sd, 1) or 0.0) if sd > 0 else None, cover, "; ".join(say)])))
        years += [{"indicator": k, "season": when, "unit": unit, "year": int(y), "value": r(v, 3)} for y, v in zip(s.year.values, s.values)]
        title = compare.LONG[k] if basic else indices.INDICES[k][1].split(" (")[0]
        f = folder / f"{names.today()}_{names.slug(rid, 40)}_{k}_{when}_periods.png"
        _chart(label, title + ("" if when == "annual" else f", {mapstyle.maps.SEASON[when]}"), {"degC": "°C"}.get(unit, unit), s, ps, ref, f)
        files["charts"].append(f.name)
        if basic:
            dry = near(analysis.yearly("pr", "annual", 1981, end, cut=near).sel(year=slice(*ref)).mean("year")) < ARID_MM if k == "rainfall" else None
            made = [(p, _file(k, field, *p, ref, season, rid, label, end, dry)) for p in ps]
            files["grids"] += [f for _, f in made]
            shown = [(p, f) for p, f in made if p != ref]
            sheets = [{"path": f, "variable": "change_pct" if k == "rainfall" else "change", "label": mapstyle.typeset(f"{p[0]}-{p[1]}")} for p, f in shown]
        else:
            own = analysis.compute_index([k], given, 1981, end)["indices"][k]["file"] if maps and not regions.is_point(rid) else ""     # the region's own file: a map shows the region of its file
            sheets = [{"path": own, "variable": k, "start_year": a, "end_year": b, "label": mapstyle.typeset(f"{a}-{b}")} for a, b in ps]
        if maps and not regions.is_point(rid):
            try:
                if not 2 <= len(sheets) <= panels.MOST:
                    raise ValueError(f"a sheet holds 2 to {panels.MOST} maps and there are {len(sheets)}; use make_map with the files of single periods.")
                what = f"{title}, difference from {ref[0]}-{ref[1]}" if basic else f"{title}, mean of each period"
                m = panels.make_panels(panels=sheets, title=mapstyle.typeset(f"{label}: {what}" + ("" if when == "annual" else f", {mapstyle.maps.SEASON[when]}")), folder=folder)
                files["maps"].append(m["map"].replace("\\", "/").rsplit("/", 1)[-1])
            except ValueError as e:
                notes[f"map_{k}"] = f"No sheet of maps: {e}"
        tell(step + 1, len(ind))
    if not rows:
        raise ValueError(f"No values for {label}: " + " ".join(v for k, v in notes.items() if k != "differences"))
    f, g = folder / f"{names.today()}_{part}_periods.csv", folder / f"{names.today()}_{part}_years.csv"
    compare._csv(f, COLUMNS, rows)
    compare._csv(g, list(years[0]), years)
    used = sorted({v for k in ind for v in ([compare.BASIC[k][0]] if k in compare.BASIC else indices.required_variables([k]))})
    if set(ind) - set(compare.BASIC):
        notes["indices"] = f"Indices are for the full year. Percentiles, SPI and SPEI use the baseline {BASE[0]}-{BASE[1]}, whatever the reference period is."
    if set(ind) & set(analysis.DAILY_LIMITED):
        notes["daily"] = "Daily rainfall timing comes from ERA5, so indices of heavy rain and dry spells are less certain than totals."
    if "rainfall" in ind and any(a < 1985 for a, _ in (*ps, ref)):
        notes["early"] = "CHIRPS holds ERA5 rainfall for all of 1981 and about half of 1982 and 1984, so rainfall of the first decade is less certain."
    info = analysis.provenance(used, 1981, end, analysis="period means", region=rid, season=season, periods=[f"{a}-{b}" for a, b in ps], reference=f"{ref[0]}-{ref[1]}", indicators=ind)
    (folder / f"{names.today()}_{part}_about.json").write_text(json.dumps({"region": label, "notes": notes, **info}, indent=1, ensure_ascii=False), encoding="utf-8")
    short = ["indicator", "unit", "period", "years_used", "mean", "difference", "difference_pct", "difference_in_sd", "note"]
    return {"region": label, "season": season, "reference": f"{ref[0]}-{ref[1]}", "folder": str(folder), "files": {"table": f.name, "years": g.name, **files}, "columns": short, "rows": [[q[c] for c in short] for q in rows], "notes": notes}
