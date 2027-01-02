"""Reports that describe a period and test nothing: climatological normals, recent conditions, two periods of the user's choice, and one event.

They share the records, sentences and checks of the other reports. What they never say: that a difference is a trend, a significant change
or climate change. The reason stands in every one of them.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from .. import analysis, compare, periods, regions, rainy_season
from ..config import ARID_MM, SEASON_MM, open_data
from ..drought import MONTHS
from . import stats

DRY_AREA = {"SPI12": "Area in drought at the end of the year (SPI-12)", "SPEI12": "Area in drought at the end of the year (SPEI-12)"}
BASIC = ("rainfall", "tmean", "tmax", "tmin")
YEARS_SHOWN = 10
SHORT_PERIOD = 10           # years: a mean of fewer years says little about the climate


def span(q) -> str:
    return f"{q[0]}–{q[1]}" if q[0] != q[1] else str(q[0])


# ------------------------------------------------------------------ numbers

def build(b):
    """The evidence of a describing report. b is the Builder of evidence.py."""
    from .request import variables
    ev, s = b.ev, b.s
    b.detected, b.family, b.boxes = {}, {}, []
    if s["form"] == "event":
        event(b)
        return ev
    for k in s["indicators"]:
        try:
            analysis.need(variables(k), b.start, b.end)
        except ValueError as e:
            b.unavailable(k, str(e).split(" Call ")[0])
    ind = [k for k in s["indicators"] if k not in {g["indicator"] for g in ev.gaps}]
    if not ind:
        raise ValueError("None of the requested indicators has data for these years: " + "; ".join(g["reason"] for g in ev.gaps))
    b.inputs(sorted({v for k in ind for v in variables(k)}))
    if "pr" in b.inventory:
        b.guard("rainfall", b.cycle)
    b.place_facts()
    b.files.prepare([k for k in ind if k not in BASIC])
    for k in ind:
        for season in s["seasons"] if k in BASIC else ["annual"]:
            b.guard(k, lambda: compared(b, k, season), season if k in BASIC else None)
    if s["form"] == "normals":
        b.guard("rainfall", lambda: months(b, ind))
    if not ev.results:
        raise ValueError("No result could be produced: " + "; ".join(g["reason"] for g in ev.gaps))
    return ev


def compared(b, k, season):
    """Yearly area means of one indicator, and the mean of the period against the reference."""
    from .evidence import NAME, UNIT, rel
    from .request import variables
    s, p = b.s, b.p
    b.progress(f"{NAME[k]}, {season}")
    ref, now = b.base, b.new
    if k in BASIC:
        name = analysis.VARIABLES[k]
        near = lambda x: compare._cut(x, s["iso3"])
        x = analysis.yearly(name, season, b.start, b.end, cut=near)
        dry = near(analysis.yearly("pr", "annual", *ref, cut=near).mean("year")) < ARID_MM if k == "rainfall" else None
        path = Path(periods._file(k, x, *now, ref, season, s["region_id"], s["region_name"], b.end, dry))
        b.files._use(path, "calculated for this report")
        v, unit = flat_part(p, x), UNIT[k]
    else:
        path = b.files.index(k)
        with open_data(path) as f:
            x = f[k].load()
        x = x.assign_coords(time=x.time.dt.year).rename(time="year").sel(year=slice(b.start, b.end))
        v, unit = p.flat(x), UNIT[k]
    b.maps[f"{k}.{season}" if k in BASIC else k] = path
    years = x.year.values.astype(int)
    if not np.isfinite(v[0]).any():
        v, years = v[1:], years[1:]                     # spells and seasons across the year end have no first year
    keep = np.isfinite(v).all(0)
    if k in DRY_AREA:
        unit, v = "%", np.where(keep, 100.0 * (v <= -1), np.nan)
    for place in p.main:
        i = p.i(place)
        w, total = p.W[i], p.area[i]
        sea = float(w[~np.isfinite(v).any(0)].sum()) if k in DRY_AREA or k in ("R95p", "R95pTOT", "R99p", "R99pTOT", "SDII") else 0.0      # cells to which the definition does not apply
        part, open_to = float(w[keep].sum()), total - sea
        good = part > 0 and 100 * part / max(open_to, 1e-9) >= s["min_coverage_pct"] and part >= 0.1 * total
        note = None if good else "Too little of the area has data or meets the definition."
        if not good:
            b.ev.withheld.append({"indicator": k, "season": season, "place": place, "reason": note})
        y = v[:, keep] @ w[keep] / part if good else np.full(len(years), np.nan)
        records(b, f"period.{k}.{season}.{place}", y, years, unit, dict(indicator=k, place=place, place_name=p.names[place], season=season, source=rel(path), coverage_pct=round(100 * part / total, 2),
                                                                        eligible_coverage_pct=round(min(100 * part / max(open_to, 1e-9), 100), 2), note=note), SEASON_MM if k == "rainfall" else 1.0)


def flat_part(p, x):
    """Values of a part of the grid on the cells of the report; cells outside the part have no value."""
    return p.flat(x)


def records(b, at, y, years, unit, m, least):
    ev, ref, now = b.ev, b.base, b.new
    a, c = y[(years >= ref[0]) & (years <= ref[1])], y[(years >= now[0]) & (years <= now[1])]
    yr = years[(years >= ref[0]) & (years <= ref[1])]
    what = "area with a December value of −1 or lower" if m["indicator"] in DRY_AREA else "mean of the yearly values"
    form = "share" if unit == "%" else "mean"
    ev.add(f"{at}.ref", a.mean(), unit, form, statistic=f"{what}, reference", period=span((yr[0], yr[-1])), n=len(a), **m)
    sd = float(a.std(ddof=1))
    ev.add(f"{at}.sd", sd, unit, "change", statistic="standard deviation of the yearly values", period=span((yr[0], yr[-1])), n=len(a), **m)
    ev.series[at] = {"years": years.tolist(), "values": [None if not np.isfinite(q) else round(float(q), 4) for q in y], "unit": unit}
    if b.s["form"] == "normals":
        if np.isfinite(a).all():
            for tag, q, text in (("low", a.argmin(), "lowest yearly value"), ("high", a.argmax(), "highest yearly value")):
                ev.add(f"{at}.{tag}", a[q], unit, form, statistic=text, period=str(yr[q]), n=1, **m)
            for tag, q in (("p10", 10), ("p90", 90)):
                ev.add(f"{at}.{tag}", np.quantile(a, q / 100, method="median_unbiased"), unit, form, statistic=f"{q}th percentile of the yearly values", period=span((yr[0], yr[-1])), n=len(a), **m)
        return
    when, vs = span(now), f"{span(now)} minus {span((yr[0], yr[-1]))}"
    ev.add(f"{at}.now", c.mean(), unit, form, statistic=f"{what}, period described", period=when, n=len(c), **m)
    d = stats.difference(float(a.mean()), float(c.mean()), unit, least)
    k = dict(period=vs, reference=span((yr[0], yr[-1])), n=len(a) + len(c), **m)
    ev.add(f"{at}.diff", d["change"], d["unit"], "change", True, statistic="period described minus reference", **k)
    if unit == "mm":
        ev.add(f"{at}.diff_pct", d["change_pct"], "%", "change", True, statistic="difference relative to the reference", denominator="reference mean", **k)
    ev.add(f"{at}.diff_sd", d["change"] / sd if sd > 0 else np.nan, "SD", "change", True, statistic="difference divided by the standard deviation of single years", **k)
    ev.add(f"{at}.above", float((c > a.mean()).sum()) if np.isfinite(y).all() else np.nan, "years", "mean", statistic="years above the reference mean", period=when, n=len(c), **m)
    n = len(c)
    if 2 <= len(a) - n + 1 and np.isfinite(y).all():                     # how unusual is a mean of this many years?
        run = np.lib.stride_tricks.sliding_window_view(a, n).mean(-1)
        ev.add(f"{at}.lower", 100 * float((run < c.mean()).mean()), "%", "share", statistic=f"share of the runs of {n} years of the reference with a lower mean" if n > 1 else "share of the years of the reference with a lower value",
               period=when, reference=span((yr[0], yr[-1])), denominator="runs of the same length in the reference", n=len(run), n_unit="runs", **m)
    if n <= YEARS_SHOWN and m["place"] == "all":
        for q, z in zip(years[(years >= now[0]) & (years <= now[1])], c):
            ev.add(f"{at}.y{q}", z, unit, form, statistic="value of one year", period=str(q), n=1, **m)


def months(b, ind):
    """Normals of the twelve months for the whole area."""
    p, s = b.p, b.s
    for k in [k for k in BASIC if k in ind]:
        name = analysis.VARIABLES[k]
        x = np.stack([p.flat(analysis._monthly(name, y)) for y in range(b.base[0], b.base[1] + 1)])
        w, ok = p.W[0], np.isfinite(x).all((0, 1))
        if 100 * w[ok].sum() / p.area[0] < s["min_coverage_pct"]:
            continue
        y = x[:, :, ok] @ w[ok] / w[ok].sum()
        if name != "pr":                                # stored as means x days
            y = y / np.array([[np.datetime64(f"{a + (m == 12)}-{m % 12 + 1:02d}-01") - np.datetime64(f"{a}-{m:02d}-01") for m in range(1, 13)] for a in range(b.base[0], b.base[1] + 1)]).astype("timedelta64[D]").astype(float)
        for m in range(12):
            e = dict(indicator=k, place="all", place_name=p.names["all"], season=MONTHS[m], period=span(b.base), n=len(y), coverage_pct=round(100 * w[ok].sum() / p.area[0], 2), source=f"data/africa, {name}")
            b.ev.add(f"normal.{k}.m{m + 1}", y[:, m].mean(), "mm" if name == "pr" else "degC", "mean", statistic="mean of the month", **e)
            b.ev.add(f"normal.{k}.m{m + 1}_sd", y[:, m].std(ddof=1), "mm" if name == "pr" else "degC", "change", statistic="standard deviation of the month between years", **e)


def event(b):
    """Rainfall and temperature of the days of an event for every region of the report."""
    from .. import event as E
    from .evidence import rel
    ev, p, s = b.ev, b.p, b.s
    a, z = E.dates(s["dates"])
    whole = [k for k in ("pr", "tasmax", "tasmin") if z.year in analysis.years_on_disk(k) and min(analysis.years_on_disk(k)) <= b.base[0]]
    b.end = max(y for y in analysis.years_on_disk("pr") if y <= z.year)
    b.inputs(whole or ["pr"])
    b.progress("the days of the event in every year")
    r = E.analyze_event(a, z, s["region"])
    path = Path(r["grid_file"])
    b.files._use(path, "calculated for this report")
    b.maps["event"] = path
    if "tasmax" not in r["names"]:
        ev.gaps.append({"indicator": "tmax", "season": None, "reason": "Daily temperature is missing for these days."})
    like = xr.DataArray(r["inside"].astype("float32"), dims=("latitude", "longitude"), coords={k: r["rain"][k] for k in ("latitude", "longitude")})
    on = lambda x: p.flat(xr.DataArray(np.asarray(x, "float64"), dims=("t", "latitude", "longitude"), coords={"latitude": like.latitude, "longitude": like.longitude}))
    ok = np.nan_to_num(on(r["inside"][None].astype(float))[0]) > 0
    v, rain = {k: on(x) for k, x in r["values"].items()}, on(r["rain"].values)
    wet = on(r["grid"]["wettest_day"].values[None])[0]
    hottest = on(r["grid"]["hottest_day"].values[None])[0] if "hottest_day" in r["grid"] else None
    days = [E.date.fromisoformat(str(q)[:10]) for q in r["rain"].time.values]
    b.event_places, b.event_years, b.event_ref = [], len(r["years"]), r["span"].replace("-", "–")
    for place in p.main:
        i = p.i(place)
        w, at = p.W[i] * ok, f"event.{place}"
        if w.sum() < s["min_coverage_pct"] / 100 * p.area[i]:
            ev.withheld.append({"indicator": "rainfall", "season": None, "place": place, "reason": "Too little of the area has data."})
            continue
        mean = lambda x: np.nan_to_num(x) @ w / w.sum()
        e = dict(place=place, place_name=p.names[place], season=r["label"], source=rel(path), coverage_pct=round(100 * w.sum() / p.area[i], 2))
        nref = int(r["reference"].sum())
        for k, ind, unit, text in (("total", "rainfall", "mm", "rainfall of the days of the event"), ("dry", "rainfall", "days", "days with less than 1 mm, mean over the area"),
                                   ("tmax", "tmax", "degC", "mean daily maximum temperature"), ("tmin", "tmin", "degC", "mean daily minimum temperature")):
            if k not in v:
                continue
            y = mean(v[k])
            n0, x = y[r["reference"]].mean(), y[-1]
            now, old = dict(indicator=ind, period=f"{r['label']}", **e), dict(indicator=ind, period=b.event_ref, **e)
            ev.add(f"{at}.{k}", x, unit, "mean", statistic=text, n=1, **now)
            ev.add(f"{at}.{k}_normal", n0, unit, "mean", statistic=f"{text}, normal", n=nref, **old)
            ev.add(f"{at}.{k}_diff", x - n0, unit, "change", True, statistic=f"{text}, minus normal", reference=b.event_ref, **now)
            ev.add(f"{at}.{k}_rank", float((y < x).sum() + 1), "rank", "mean", statistic=f"{text}, rank from the lowest", n=len(y), **now)
        t, n0 = ev.v(f"{at}.total"), ev.v(f"{at}.total_normal")
        ev.add(f"{at}.pct", 100 * t / n0 if n0 >= 5 else np.nan, "%", "share", indicator="rainfall", statistic="rainfall in percent of normal", period=r["label"], reference=b.event_ref, denominator="mean rainfall of the same days", **e)
        d = mean(rain)
        j = int(np.argmax(d))
        ev.add(f"{at}.peak", d[j], "mm", "mean", indicator="rainfall", statistic="wettest day, mean over the area", period=E.label(days[j], days[j]), n=1, **e)
        ev.add(f"{at}.cell", np.nanmax(np.where(w > 0, wet, np.nan)), "mm", "mean", indicator="rainfall", statistic="highest daily rainfall in one grid cell", period=r["label"], n=1, **e)
        if hottest is not None:
            ev.add(f"{at}.hottest", np.nanmax(np.where(w > 0, hottest, np.nan)), "degC", "mean", indicator="tmax", statistic="highest daily maximum temperature in one grid cell", period=r["label"], n=1, **e)
        b.event_places.append(place)


def rules(i, r, v, near, study) -> list[str]:
    """What must hold for the records of these reports (used by check.py)."""
    root, what = i.rsplit(".", 1)
    kind, out = root.split(".")[0], []
    if kind == "period" and r.value is not None:
        if what == "diff" and not near(r.value, v(f"{root}.now") - v(f"{root}.ref"), 1e-4):
            out.append(f"{i}: not period minus reference")
        if what == "diff_pct" and not near(r.value, 100 * v(f"{root}.diff") / v(f"{root}.ref"), 1e-4):
            out.append(f"{i}: does not follow from the reference mean")
        if what == "diff_sd" and not near(r.value, v(f"{root}.diff") / v(f"{root}.sd"), 1e-4):
            out.append(f"{i}: does not follow from the standard deviation")
        ref, now = study["baseline"], study["comparison"]
        want = {span(ref), span((ref[0] + 1, ref[1]))} if what in ("ref", "sd", "p10", "p90") else {span(now)} if what in ("now", "above", "lower") else None
        if want and r.period not in want:
            out.append(f"{i}: period {r.period}")
    if kind == "event" and r.value is not None:
        if what.endswith("_diff") and not near(r.value, v(i[:-5]) - v(f"{i[:-5]}_normal"), 1e-4):
            out.append(f"{i}: not event minus normal")
        if what == "pct" and not near(r.value, 100 * v(f"{root}.total") / v(f"{root}.total_normal"), 1e-4):
            out.append(f"{i}: does not follow from total and normal")
    return out


# ------------------------------------------------------------------ text

def name_of(k) -> str:
    from .evidence import NAME
    return DRY_AREA.get(k) or ("Annual rainfall" if k == "rainfall" else NAME[k])


def write(st) -> list[dict]:
    """The text. st is the Story of story.py."""
    return {"event": write_event, "normals": write_normals}.get(st.s["form"], write_period)(st)


def heading(k, season):
    from .evidence import SEASON_NAME
    return SEASON_NAME[season]


def scope_box(st, claims):
    st.box("What this report is", claims, "note")


def sentence(st, k, where="all", kind="observation"):
    """One sentence on one indicator, without any word about significance."""
    at, w = f"period.{k}.annual.{where}", st.w
    if not st.has(f"{at}.now", f"{at}.ref", f"{at}.diff"):
        return None
    few = st.s["comparison"][0] == st.s["comparison"][1]
    t = f"{name_of(k)}: {{now}} in {{cfg:new}}, compared with {{ref}} in {{cfg:base}}. The difference is {{d}}"
    r = dict(now=f"{at}.now", ref=f"{at}.ref", d=f"{at}.diff")
    if st.has(f"{at}.diff_pct"):
        t, r["pct"] = t + " ({pct})", f"{at}.diff_pct"
    if st.has(f"{at}.diff_sd") and k not in DRY_AREA:
        t, r["sd"] = t + ", which is {sd} of single years", f"{at}.diff_sd"
    t += "."
    if st.has(f"{at}.above") and not few and k not in DRY_AREA:
        t, r["n"] = t + " Years above the reference mean: {n:num} of {cfg:new_years}.", f"{at}.above"
    return w.say(t, kind, **r)


def period_answer(st):
    w = st.w
    at, hot = "period.rainfall.annual.all", next((f"period.{k}.annual.all" for k in ("tmean", "tmax", "tmin") if st.has(f"period.{k}.annual.all.now")), None)
    t, r = [], {}
    if st.has(f"{at}.now"):
        t.append("rainfall over " + st.where + " was {a} a year on average, {d:abs} {d:more|less|different} than in {cfg:base}" + (" ({p})" if st.has(f"{at}.diff_pct") else ""))
        r |= dict(a=f"{at}.now", d=f"{at}.diff", **({"p": f"{at}.diff_pct"} if st.has(f"{at}.diff_pct") else {}))
    if hot:
        t.append("the " + name_of(hot.split(".")[1]).lower() + " was {h}, {x:abs} {x:higher|lower|different} than in {cfg:base}")
        r |= dict(h=f"{hot}.now", x=f"{hot}.diff")
    if not t:
        k = next((k for k in st.s["indicators"] if st.has(f"period.{k}.annual.all.now")), None)
        if not k:
            raise ValueError("Too little of the area has data for this report.")
        return sentence(st, k, kind="answer")
    return w.say("In {cfg:new}, " + ", and ".join(t) + ".", "answer", **r)


def nature(st):
    """What may be concluded. The words depend on the length of the periods only."""
    w, s = st.w, st.s
    n, m = (q[1] - q[0] + 1 for q in (s["comparison"], s["baseline"]))
    out = [w.say("This report describes conditions. It does not test trends, and the differences must not be called climate change.", "limitation")]
    if n < SHORT_PERIOD:
        out.append(w.say(("One year" if n == 1 else "A mean of {cfg:new_years} years") + " is mostly the result of year-to-year variation. Climate normals use thirty years or more.", "limitation"))
    else:
        out.append(w.say("A period of {cfg:new_years} years still holds slow natural swings. Use the climate change assessment for tested trends.", "limitation"))
    if m < 30:
        out.append(w.say("The reference period has only {cfg:ref_years} years, fewer than the thirty of a climate normal, so the reference itself is uncertain.", "limitation"))
    a, b = s["baseline"], s["comparison"]
    if a[0] <= b[1] and b[0] <= a[1]:
        out.append(w.say("The two periods share years, which makes the difference between them smaller.", "limitation"))
    return out


def regions_table(st, season_keys):
    """Differences by region and season for rainfall and temperature."""
    from .evidence import NAME, SEASON_NAME
    for k in [k for k in BASIC if k in st.s["indicators"]]:
        rows = []
        for q in st.p.main if len(st.p.main) <= 12 or k == "rainfall" else st.p.main[:1]:
            for season in season_keys if len(st.p.main) < 8 else ["annual"]:
                at = f"period.{k}.{season}.{q}"
                if st.has(f"{at}.now"):
                    rows.append([st.p.names[q], SEASON_NAME[season].capitalize() if season == "annual" else SEASON_NAME[season], *(("r", f"{at}.{x}") for x in ("ref", "now", "diff", *(["diff_pct"] if k == "rainfall" else []), "diff_sd"))])
        unit = "mm" if k == "rainfall" else "°C"
        st.table(f"{k}_p", NAME[k] + " by region and season", ["Region", "Season", f"Reference, {unit}", f"Period described, {unit}", f"Difference, {unit}", *(["Difference, %"] if k == "rainfall" else []), "Difference in SD"], rows,
                 "Reference {cfg:base}, period described {cfg:new}. SD: standard deviation of single years in the reference. The differences were not tested.")


def write_period(st):
    from .evidence import SHORT
    w, s, ev, p = st.w, st.s, st.ev, st.p
    credit, ind = st.credit(), [k for k in s["indicators"] if st.has(f"period.{k}.annual.all.ref")]
    st.head("Executive summary")
    st.para(period_answer(st))
    rows = []
    for k in ind:
        at = f"period.{k}.annual.all"
        rows.append([name_of(k) if k in ("rainfall", *DRY_AREA) else SHORT[k], stats.unit_text(ev.results[f"{at}.ref"].unit) or "index", *(("r", f"{at}.{x}") for x in ("ref", "now", "diff", "diff_sd", "lower")), f"{ev.results[f'{at}.ref'].coverage_pct:.0f}"])
    st.table("key", f"Key statistics for {st.where}", ["Indicator", "Unit", f"Reference {span(s['baseline'])}", f"Period {span(s['comparison'])}", "Difference", "Difference in SD", "Lower in the reference, %", "Area covered, %"], rows,
             "Area means of yearly values. SD: standard deviation of single years in the reference. Lower in the reference: share of all runs of as many years inside the reference that had a lower mean; near {cfg:zero} or a hundred percent means that the period is outside what the reference has seen. Differences were not tested.")
    st.head("Key findings")
    for k in ind:
        st.finding(sentence(st, k), topic={"rainfall": "rain", "SPI12": "drought", "SPEI12": "spei"}.get(k, "heat" if k in BASIC else "index"))
    far = [q for q in p.main[1:] if st.has(f"period.rainfall.annual.{q}.diff_pct")]
    if len(far) > 1:
        hi, lo = (f(far, key=lambda q: ev.v(f"period.rainfall.annual.{q}.diff_pct")) for f in (max, min))
        st.finding(w.say("Relative to the reference, annual rainfall was highest in {h:place} ({h}) and lowest in {l:place} ({l}).", h=f"period.rainfall.annual.{hi}.diff_pct", l=f"period.rainfall.annual.{lo}.diff_pct"), topic="contrast")
    st.bullets(st.findings, True)
    scope_box(st, nature(st))
    st.head("Conditions in the period")
    pan = [[f"{k}.annual", "change_pct" if k == "rainfall" else "change", None] for k in BASIC if f"{k}.annual" in st.b.maps][:2]
    if pan:
        st.figure("means_p", "Difference between {cfg:new} and {cfg:base}: " + " and ".join("annual rainfall, in percent" if q[0].startswith("rain") else name_of(q[0].split(".")[0]).lower() for q in pan) + ". The differences were not tested. Hatched areas, where present, are too dry for a percentage.",
                  f"Maps of {st.where} with the differences between the two periods.", credit, kind="maps", panels=pan)
    if "rainfall" in ind and st.has("period.rainfall.annual.all.now"):
        st.figure("years_p", "Annual rainfall of every year as difference from the mean of {cfg:base}. Light band: reference. Darker band: period described.", f"Bars of the yearly rainfall differences for {st.where}.", credit, kind="series", stem="period.rainfall.annual", places=p.main[:6])
    regions_table(st, s["seasons"])
    extra = [k for k in ind if k not in BASIC and k not in DRY_AREA]
    if extra:
        st.figure("index_p", "Mean of {cfg:new}: " + " and ".join(SHORT[k] for k in extra[:2]) + ".", f"Maps of {st.where}: " + " and ".join(SHORT[k] for k in extra[:2]) + ".", credit, kind="maps", panels=[[k, k, s["comparison"]] for k in extra[:2]])
    n = s["comparison"][1] - s["comparison"][0] + 1
    if 1 < n <= YEARS_SHOWN:
        st.head("Year by year")
        ys = range(s["comparison"][0], s["comparison"][1] + 1)
        st.table("years_t", f"Single years for {st.where}", ["Indicator", "Unit", *map(str, ys), "Reference mean"],
                 [[name_of(k) if k in ("rainfall", *DRY_AREA) else SHORT[k], stats.unit_text(ev.results[f"period.{k}.annual.all.ref"].unit) or "index", *(("r", f"period.{k}.annual.all.y{y}") for y in ys), ("r", f"period.{k}.annual.all.ref")] for k in ind], "Area means. Reference {cfg:base}.", wide=n > 6)
    closing(st)
    return st.number()


def write_normals(st):
    from .evidence import NAME, SEASON_NAME
    w, s, ev = st.w, st.s, st.ev
    credit, ind = st.credit(), [k for k in BASIC if st.has(f"period.{k}.annual.all.ref")]
    if not ind:
        raise ValueError("Too little of the area has data for this report.")
    st.head("Executive summary")
    t, r = [], {}
    if "rainfall" in ind:
        t.append("{a} of rain a year"); r["a"] = "period.rainfall.annual.all.ref"
    hot = next((k for k in ("tmean", "tmax", "tmin") if k in ind), None)
    if hot:
        t.append("a " + NAME[hot].lower() + " of {h}"); r["h"] = f"period.{hot}.annual.all.ref"
    st.para(w.say("The climate normal of {cfg:base} for " + st.where + " is " + " and ".join(t) + ".", "answer", **r))
    st.table("key", f"Annual normals for {st.where}", ["Indicator", "Unit", "Normal", "SD of single years", "Lowest year", "Tenth percentile", "Ninetieth percentile", "Highest year", "Area covered, %"],
             [[name_of(k), stats.unit_text(ev.results[f"period.{k}.annual.all.ref"].unit), *(("r", f"period.{k}.annual.all.{x}") for x in ("ref", "sd", "low", "p10", "p90", "high")), f"{ev.results[f'period.{k}.annual.all.ref'].coverage_pct:.0f}"] for k in ind],
             "Area means of yearly values in {cfg:base}. SD: standard deviation. Eight of ten years lie between the two percentiles.")
    st.head("Key findings")
    for k in ind:
        at = f"period.{k}.annual.all"
        st.finding(w.say(f"{name_of(k)}: the normal is {{a}}. Single years ranged from {{l}} in {{l:period}} to {{h}} in {{h:period}}.", a=f"{at}.ref", l=f"{at}.low", h=f"{at}.high"), topic="rain" if k == "rainfall" else "heat")
    st.bullets(st.findings, True)
    scope_box(st, [w.say("A climate normal is the mean of {cfg:ref_years} years. It describes the usual conditions of {cfg:base} and is the yardstick for other reports. It says nothing about change, and the climate of today can differ from it.", "limitation")])
    st.head("Normals by place and month")
    pan = [[f"{k}.annual", "mean_recent", None] for k in ind][:2]
    st.figure("normal_p", "Climate normal of {cfg:base}: " + " and ".join(name_of(q[0].split(".")[0]).lower() for q in pan) + ".", f"Maps of {st.where} with the climate normals.", credit, kind="maps", panels=pan)
    have = [k for k in ind if f"normal.{k}.m1" in ev.results]
    st.table("months_n", f"Monthly normals for {st.where}", ["Month", *(f"{NAME[k] if k == 'rainfall' else name_of(k)}, {'mm' if k == 'rainfall' else '°C'}" for k in have), *(["SD of rainfall, mm"] if "rainfall" in have else [])],
             [[MONTHS[m], *(("r", f"normal.{k}.m{m + 1}") for k in have), *([("r", f"normal.rainfall.m{m + 1}_sd")] if "rainfall" in have else [])] for m in range(12)] if have else [], "Means over {cfg:base}. SD: standard deviation between years.")
    for k in ind:
        rows = [[st.p.names[q], SEASON_NAME[z].capitalize() if z == "annual" else SEASON_NAME[z], *(("r", f"period.{k}.{z}.{q}.{x}") for x in ("ref", "sd", "p10", "p90"))] for q in st.p.main for z in (s["seasons"] if len(st.p.main) < 8 else ["annual"]) if st.has(f"period.{k}.{z}.{q}.ref")]
        unit = "mm" if k == "rainfall" else "°C"
        st.table(f"{k}_n", NAME[k] + ": normals by region and season", ["Region", "Season", f"Normal, {unit}", f"SD, {unit}", f"Tenth percentile, {unit}", f"Ninetieth percentile, {unit}"], rows, "Reference {cfg:base}.")
    closing(st)
    return st.number()


def write_event(st):
    w, s, ev, b = st.w, st.s, st.ev, st.b
    credit, places, a = st.credit(), b.event_places, "event.all"
    if "all" not in places:
        raise ValueError("Too little of the area has data for this event.")
    st.head("Executive summary")
    first = w.say("From {cfg:event}, " + st.where + " received {t} of rain on average, {d:abs} {d:more|less|different} than the normal of {n} for these days" + (" ({p} of normal)" if st.has(f"{a}.pct") else "") + ". Counted from the driest, this is number {r:num} of {cfg:event_years} years.", "answer",
                  t=f"{a}.total", d=f"{a}.total_diff", n=f"{a}.total_normal", r=f"{a}.total_rank", **({"p": f"{a}.pct"} if st.has(f"{a}.pct") else {}))
    st.finding(first, topic="rain")
    st.finding(w.say("The wettest day of the area was {x:period}, with a mean of {x}. The highest daily amount in one grid cell was {c}.", x=f"{a}.peak", c=f"{a}.cell"), topic="extremes")
    st.finding(w.say("Averaged over the area, {x} had less than one millimetre of rain, compared with the normal of {n}.", x=f"{a}.dry", n=f"{a}.dry_normal"), topic="dry")
    if st.has(f"{a}.tmax"):
        st.finding(w.say("The mean daily maximum temperature was {x}, {d:abs} {d:above|below|different from} normal. Counted from the coolest, this is number {r:num} of {cfg:event_years} years. The highest value in one grid cell was {h}.", x=f"{a}.tmax", d=f"{a}.tmax_diff", r=f"{a}.tmax_rank", h=f"{a}.hottest"), topic="heat")
    st.bullets(st.findings, True)
    scope_box(st, [w.say("This report describes the days of one event. It gives no cause, and it does not say whether climate change made the event more likely or stronger; that needs an attribution study.", "limitation"),
                   w.say("It has no data on floods, losses or people affected.", "limitation")])
    st.head("Rainfall and temperature" if st.has(f"{a}.tmax") else "Rainfall")
    hot = st.has(f"{a}.tmax")
    st.table("event_t", "The event by region", ["Region", "Rainfall, mm", "Normal, mm", "Difference, mm", "% of normal", "Rank from the driest", "Dry days", "Normal dry days", *(["Maximum temperature, °C", "Minus normal, °C", "Rank from the coolest"] if hot else [])],
             [[st.p.names[q], *(("r", f"event.{q}.{x}") for x in ("total", "total_normal", "total_diff", "pct", "total_rank", "dry", "dry_normal", *(("tmax", "tmax_diff", "tmax_rank") if hot else ())))] for q in places],
             "Normal: mean of the same days in {cfg:event_ref}. Rank among {cfg:event_years} years. Dry days: days with less than one millimetre. No percentage is given where the normal is below a few millimetres.", wide=hot)
    pan = [["event", "percent_of_normal", None], ["event", "temperature_anomaly" if hot else "anomaly", None]]
    if not ev.ok(f"{a}.pct"):
        pan = [["event", "total", None], *pan[1:]]
    st.figure("event_f", "From {cfg:event}: " + ("rainfall in percent of normal" if pan[0][1] != "total" else "rainfall") + (", and mean daily maximum temperature minus normal" if hot else ", and rainfall minus normal") + ". Normal: the same days in {cfg:event_ref}. Hatched areas, where present, are usually dry at this time.",
              f"Two maps of {st.where} for the days of the event.", credit, kind="maps", panels=pan)
    st.gap_box()
    st.head("Limitations")
    st.bullets([w.say("Daily rain of CHIRPS is a {cfg:daily} total divided over the days with ERA5 timing. The total of an event of a few days and the wettest day are less certain than monthly totals.", "limitation"),
                w.say("A grid cell of {cfg:grid} smooths local storms, so a rain gauge can show much more.", "limitation"),
                w.say("The dates were chosen in the request. Dates chosen after looking at an event make its rank look more unusual than it is.", "limitation"),
                w.say("The latest months of the data can still change when the providers revise them.", "limitation")])
    w.cite("chirps")
    if hot:
        w.cite("agera5")
    st.head("References")
    st.blocks.append({"type": "refs"})
    return st.number()


def closing(st):
    """Data, limits, definitions and sources: short, because nothing was tested."""
    from .evidence import DEFINITION, SHORT
    w, s = st.w, st.s
    st.data()
    st.head("Limitations")
    items = [w.say("Differences between periods are reported as sizes. They were not tested for significance.", "limitation")] if s["form"] != "normals" else []
    if any(v["source"] == "CHIRPS" for v in st.b.inventory.values()):
        items.append(w.say("The mix of satellites and rain gauges in CHIRPS changed over time, so a part of a difference between two periods can come from the data.", "limitation"))
    if any(st.uses(k) for k in ("R95p", "Rx5day", "Rx1day", "CDD")):
        items.append(w.say("Daily values: the timing of rain within {cfg:daily} periods comes from ERA5. Results on heavy rain and dry spells need confirmation from daily station records.", "limitation"))
    if any(k not in BASIC for k in s["indicators"]) and s["baseline"] != list(analysis.BASE):
        items.append(w.say("Percentiles and drought indices use the calibration period {cfg:calibration}, whatever the reference period of this report is.", "limitation"))
    items.append(w.say("No comparison with weather stations was made for this report.", "limitation"))
    st.bullets(items)
    for k in ("chirps",) if any(v["source"] == "CHIRPS" for v in st.b.inventory.values()) else ():
        w.cite(k)
    w.cite("un")
    st.head("References")
    st.blocks.append({"type": "refs"})
    if s["include_annex"]:
        st.head("Definitions", annex=True)
        st.table("definitions", "Definitions of the indicators", ["Indicator", "Definition", "Unit"], [[name_of(k) if k in DRY_AREA else SHORT[k], DEFINITION[k], "% of the area" if k in DRY_AREA else stats.unit_text(st.unit_of(k)) or "index"] for k in s["indicators"] if st.uses(k)], "Definitions follow the program code of the server.")
