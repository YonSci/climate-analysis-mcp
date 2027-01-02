"""Grid values against weather stations: rainfall, Tmax, Tmin, and the start and end of the rainy season.

    python -m climate.stations            fetches long daily records of NOAA for Africa (GHCN-Daily), at most one station in a box of 1.5 degrees

A user can give a file with own stations instead: a CSV with the columns station, latitude, longitude, date and one or more of pr (mm), tasmax, tasmin (degC),
and, if known, elevation (m).

How independent the comparison is depends on the variable, and every answer says it: CHIRPS is itself adjusted with rain gauges, among them many of these.
A station is one place and a grid value the mean of about 28 x 28 km, so a difference is not only an error of the grid.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis, config, names, onset, rainy_season, regions
from .config import OUTPUTS, RES, open_data, replace, year_file

METHOD = 1
SITE = "https://www.ncei.noaa.gov/pub/data/ghcn/daily/"
SOURCE = "GHCN-Daily version 3, NOAA National Centers for Environmental Information (Menne and others 2012), doi:10.7289/V5D21VHZ"
ELEMENTS = {"PRCP": "pr", "TMAX": "tasmax", "TMIN": "tasmin"}
VARIABLES = {"rainfall": ["pr"], "tmax": ["tasmax"], "tmin": ["tasmin"], "onset": ["pr"]}
POSSIBLE = {"pr": (0, 1000), "tasmax": (-25, 56.7), "tasmin": (-35, 50)}
BOX, LEAST_YEARS = 1.5, 15              # degrees; years that the lists of NOAA give for the station from 1981 on
WHOLE = 0.9                             # share of the days of a month that the station must have
GAPS = 0.05                             # share of the days of a season that may be missing for its dates
LEAST = {"pr": 24, "tasmax": 365, "tasmin": 365, "onset": 5}       # months, days, seasons
WET = 1.0                               # mm
CLOSE_DAYS = 10
INDEPENDENT = {"pr": "Not independent: CHIRPS is adjusted with rain gauges, and stations of this source are among them. The comparison shows how well the product keeps them, and is no proof for places without gauges.",
               "tasmax": "Partly independent: AgERA5 is made from ERA5, whose air temperature is a model result that is only indirectly guided by station temperatures.",
               "tasmin": "Partly independent: AgERA5 is made from ERA5, whose air temperature is a model result that is only indirectly guided by station temperatures."}
OWN = "Whether these stations were used to make the grid data is not known to this program."
r = analysis.r


def folder() -> Path:
    return config.DATA / "stations" / "ghcn"


# ------------------------------------------------------------------ stations

def _lists(text_stations: str, text_inventory: str) -> pd.DataFrame:
    """Stations of the region of the grid with the years of each element, from the two fixed-width lists of NOAA."""
    n, w, s, e = config.AFRICA
    place = {}
    for l in text_stations.splitlines():
        lat, lon = float(l[12:20]), float(l[21:30])
        if s < lat < n and w < lon < e:
            z = float(l[31:37])
            place[l[:11].strip()] = (lat, lon, z if z > -900 else np.nan, l[41:71].strip().title())
    rows = {}
    for l in text_inventory.splitlines():
        k, what = l[:11].strip(), l[31:35]
        if k in place and what in ELEMENTS:
            years = min(int(l[41:45]), 2025) - max(int(l[36:40]), 1981) + 1
            rows.setdefault(k, {})[ELEMENTS[what]] = max(years, 0)
    t = pd.DataFrame([dict(id=k, latitude=place[k][0], longitude=place[k][1], elevation=place[k][2], name=place[k][3], **{v: rows[k].get(v, 0) for v in ELEMENTS.values()}) for k in rows])
    return t


def choose(t: pd.DataFrame) -> pd.DataFrame:
    """The station with the longest record in each box of 1.5 degrees, so that countries with many stations do not decide the result. Rainfall and temperature count together."""
    t = t[(t.pr >= LEAST_YEARS) | (t.tasmax >= LEAST_YEARS)]
    t = t.assign(box=[f"{np.floor(a / BOX):.0f}_{np.floor(b / BOX):.0f}" for a, b in zip(t.latitude, t.longitude)], all=t.pr + t.tasmax + t.tasmin)
    return t.sort_values(["all", "id"], ascending=[False, True]).drop_duplicates("box").sort_values("id").drop(columns=["box", "all"]).reset_index(drop=True)


def _on_land(t: pd.DataFrame) -> np.ndarray:
    import xarray as xr
    lat, lon = config.grid()
    g = xr.Dataset(coords={"latitude": lat, "longitude": lon})
    W = regions.region_weights(regions.resolve("Africa")[2], g).reshape(len(lat), len(lon)) > 0
    i, j = np.floor((t.latitude.values - lat[0]) / RES + 0.5).astype(int), np.floor((t.longitude.values - lon[0]) / RES + 0.5).astype(int)
    return W[np.clip(i, 0, len(lat) - 1), np.clip(j, 0, len(lon) - 1)]


def download(progress=None) -> dict:
    """The two lists (48 MB, not kept) and one small file for each chosen station. Files on disk are not fetched again."""
    from concurrent.futures import ThreadPoolExecutor

    from .catalogue import _fetch
    d = folder()
    d.mkdir(parents=True, exist_ok=True)
    chosen = d / "stations.csv"
    if not chosen.exists():
        lists = [d / "ghcnd-stations.txt", d / "ghcnd-inventory.txt"]
        for f in lists:
            _fetch(SITE + f.name, f)
        t = _lists(*(f.read_text(encoding="utf-8", errors="replace") for f in lists))
        t = choose(t[_on_land(t)])
        t.to_csv(tmp := d / "stations.part", index=False)
        replace(tmp, chosen)
        for f in lists:
            f.unlink()
    t, done, failed = pd.read_csv(chosen), 0, []

    def one(k):
        f = d / f"{k}.csv.gz"
        if not f.exists():
            part = f.with_suffix(".part")
            part.unlink(missing_ok=True)
            try:
                _fetch(f"{SITE}by_station/{f.name}", part)
                read(part)                                      # a damaged file stops here
                replace(part, f)
            except Exception as e:
                failed.append(f"{k}: {type(e).__name__}")
    with ThreadPoolExecutor(4) as ex:
        for _ in ex.map(one, t.id):
            done += 1
            if progress:
                progress(done, len(t))
    if len(failed) > 0.05 * len(t):
        raise RuntimeError(f"{len(failed)} of {len(t)} stations could not be fetched ({', '.join(failed[:3])}). Start again; the others are kept.")
    return {"stations": len(t) - len(failed), "not_fetched": failed[:10], "folder": str(d), "source": SOURCE, "next": "validate_with_stations now works."}


def read(f) -> pd.DataFrame:
    """Daily values of one station file from 1981 on. Left out: values that failed a check of NOAA, and rain that is only presumed to be zero."""
    x = pd.read_csv(f, header=None, names=["id", "date", "element", "value", "mflag", "qflag", "sflag", "time"], dtype={"date": str, "mflag": str, "qflag": str, "sflag": str, "time": str}, compression="gzip")
    x = x[x.element.isin(ELEMENTS) & x.qflag.isna() & (x.mflag != "P") & (x.date >= "1981")]
    t = x.assign(date=pd.to_datetime(x.date, format="%Y%m%d"), value=x.value / 10, element=x.element.map(ELEMENTS)).pivot_table(index="date", columns="element", values="value", aggfunc="first")
    return possible(t)


def possible(t: pd.DataFrame) -> pd.DataFrame:
    for k, (a, b) in POSSIBLE.items():
        if k in t:
            t[k] = t[k].where(t[k].between(a, b))
    return t


def own(path) -> tuple[pd.DataFrame, dict]:
    """Stations of a file of the user."""
    f = Path(path)
    if not f.is_file():
        raise ValueError(f"There is no file {path}.")
    try:
        x = pd.read_csv(f)
    except (ValueError, UnicodeDecodeError) as e:
        raise ValueError(f"{f.name} can not be read as a CSV table ({e}).") from None
    x.columns = [str(c).strip().lower() for c in x.columns]
    if lack := {"station", "latitude", "longitude", "date"} - set(x.columns):
        raise ValueError(f"{f.name} lacks the columns {', '.join(sorted(lack))}. Needed: station, latitude, longitude, date, and pr, tasmax or tasmin.")
    if not set(POSSIBLE) & set(x.columns):
        raise ValueError(f"{f.name} has none of the columns pr (mm), tasmax, tasmin (degC).")
    try:
        x["date"] = pd.to_datetime(x["date"], format="ISO8601")
    except ValueError:
        raise ValueError("The dates must be written like 2015-04-30.") from None
    for c in ("latitude", "longitude", "elevation", *POSSIBLE):
        if c in x:
            x[c] = pd.to_numeric(x[c], errors="coerce")
    if x.duplicated(["station", "date"]).any():
        raise ValueError(f"{f.name} has more than one row for a station and day.")
    rows, days = [], {}
    for k, q in x.groupby("station"):
        if q[["latitude", "longitude"]].drop_duplicates().shape[0] != 1 or q[["latitude", "longitude"]].isna().any().any():
            raise ValueError(f"Station {k} must have one latitude and one longitude.")
        rows.append(dict(id=str(k), name=str(k), latitude=float(q.latitude.iloc[0]), longitude=float(q.longitude.iloc[0]), elevation=float(q.elevation.iloc[0]) if "elevation" in q else np.nan))
        days[str(k)] = possible(q.set_index("date")[[c for c in POSSIBLE if c in q]].sort_index())
    return pd.DataFrame(rows), days


# ------------------------------------------------------------------ measures

def _season(x, days) -> np.ndarray:
    """The smooth mean course of the year: three waves fitted to the days of the year."""
    w = 2 * np.pi * np.asarray(days, float)[:, None] * np.arange(1, 4) / 365.25
    a = np.hstack([np.ones((len(w), 1)), np.cos(w), np.sin(w)])
    return a @ np.linalg.lstsq(a, x, rcond=None)[0]


def scores(obs, est, groups, daily=False) -> dict:
    """Difference grid minus station, and two correlations: of the values, and of their anomalies, which the seasonal cycle can not lift.
    groups: the calendar month of each value, whose mean is taken off, or with daily the day of the year, for a smooth course of the year."""
    o, e = np.asarray(obs, float), np.asarray(est, float)
    d = e - o

    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and a.std() > 0 and b.std() > 0 else np.nan
    anomaly = lambda x: x - (_season(x, groups) if daily else pd.Series(x).groupby(np.asarray(groups)).transform("mean").values)
    return {"n": len(o), "station_mean": o.mean(), "grid_mean": e.mean(), "bias": d.mean(), "mae": np.abs(d).mean(), "rmse": np.sqrt((d ** 2).mean()), "correlation": corr(o, e), "correlation_of_anomalies": corr(anomaly(o), anomaly(e))}


def rain_scores(o: pd.Series, e: pd.Series) -> dict | None:
    """Monthly totals over the days that both have, from months with 90 % of the days; and how well wet days are met."""
    both = pd.concat([o, e], axis=1, keys=["o", "e"]).dropna()
    month = both.index.to_period("M")
    n = both.groupby(month).o.count()
    full = n[n.values >= WHOLE * n.index.days_in_month].index
    if len(full) < LEAST["pr"]:
        return None
    total = both.groupby(month).sum().loc[full]
    day = both[month.isin(full)]
    wet_o, wet_e = day.o >= WET, day.e >= WET
    hit = int((wet_o & wet_e).sum())
    out = scores(total.o, total.e, total.index.month)
    return out | {"bias_pct": 100 * out["bias"] / out["station_mean"] if out["station_mean"] > 0 else np.nan, "wet_days_found_pct": 100 * hit / max(int(wet_o.sum()), 1), "false_wet_days_pct": 100 * (1 - hit / max(int(wet_e.sum()), 1)),
                  "wet_days_per_year_station": 365.25 * wet_o.mean(), "wet_days_per_year_grid": 365.25 * wet_e.mean()}


def heat_scores(o: pd.Series, e: pd.Series) -> dict | None:
    both = pd.concat([o, e], axis=1, keys=["o", "e"]).dropna()
    return None if len(both) < LEAST["tasmax"] else scores(both.o, both.e, both.index.dayofyear, daily=True)


def onset_scores(o: pd.Series, e: pd.Series, months) -> dict | None:
    """Start and end of the season of every year, with the same rules for station and grid. Days that the station lacks are left dry in both, so the gap favours neither."""
    rows = []
    for y in range(int(o.index[0].year), int(o.index[-1].year) + 1):
        a, last, first_end, b = onset.window(months, y)
        t = pd.date_range(a, b)
        p, q = o.reindex(t), e.reindex(t)
        if q.isna().any() or p.isna().mean() > GAPS:
            continue
        z = onset.one_season(np.stack([p.fillna(0), q.where(p.notna(), 0)], 1), (last - a).days, (first_end - a).days)
        rows.append([*z["onset"], *z["cessation"]])
    if len(rows) < LEAST["onset"]:
        return None
    x = np.array(rows)
    d, c = x[:, 1] - x[:, 0], x[:, 3] - x[:, 2]
    has = np.isfinite(x[:, 0])
    both, ends = np.isfinite(d), np.isfinite(c)
    if both.sum() < LEAST["onset"]:
        return None
    return {"n": len(x), "onset_bias_days": d[both].mean(), "onset_mae_days": np.abs(d[both]).mean(), "onset_rmse_days": np.sqrt((d[both] ** 2).mean()), "onset_within_10_days_pct": 100 * (np.abs(d[both]) <= CLOSE_DAYS).mean(),
            "onset_found_pct": 100 * (has & np.isfinite(x[:, 1])).sum() / max(has.sum(), 1), "cessation_bias_days": c[ends].mean() if ends.any() else np.nan, "cessation_mae_days": np.abs(c[ends]).mean() if ends.any() else np.nan}


# ------------------------------------------------------------------ the comparison

def cells(t: pd.DataFrame, da) -> pd.DataFrame:
    """Row and column of the cell of each station; at a coast the nearest cell with data, at most one cell away."""
    lat, lon, ok, out = da.latitude.values, da.longitude.values, np.isfinite(da.isel(time=0).values), []
    for a, b in zip(t.latitude, t.longitude):
        i, j = int(np.abs(lat - a).argmin()), int(np.abs(lon - b).argmin())
        near = [(float(np.hypot(lat[p] - a, lon[q] - b)), p, q) for p in range(max(i - 1, 0), min(i + 2, len(lat))) for q in range(max(j - 1, 0), min(j + 2, len(lon))) if ok[p, q]]
        far = abs(lat[i] - a) > RES or abs(lon[j] - b) > RES
        out.append((-1, -1) if far or not near else (i, j) if ok[i, j] else min(near)[1:])
    return t.assign(row=[q[0] for q in out], column=[q[1] for q in out])


def plan(variable, region="Africa", start_year=1981, end_year=None, file=None):
    """Refuses a wrong request before a job starts."""
    if variable not in VARIABLES:
        raise ValueError(f"variable must be one of {', '.join(VARIABLES)}.")
    place = regions.resolve(region)
    if not file and not (folder() / "stations.csv").exists():
        raise ValueError("There are no station data on this computer. Run download_data with dataset='stations', or give a file with your own stations.")
    need = VARIABLES[variable]
    end_year = end_year or analysis.last_year(need)
    analysis.need(need, start_year, end_year)
    return place, need[0], end_year


def validate(variable="rainfall", region="Africa", start_year=1981, end_year=None, file=None, work=None, progress=None) -> dict:
    """Compares the grid cell of every station with the station."""
    (rid, label, iso), name, end_year = plan(variable, region, start_year, end_year, file)
    analysis.checked([name], start_year, end_year)
    if file:
        t, days = own(file)
    else:
        t = pd.read_csv(folder() / "stations.csv")
        t, days = t[[(folder() / f"{k}.csv.gz").exists() for k in t.id]], None
    with open_data(year_file(name, start_year), True) as f:
        inside = regions.region_weights(iso, f).reshape(f.sizes["latitude"], f.sizes["longitude"]) > 0
        t = cells(t, f)
    t = t[t.row >= 0]
    t = t[inside[t.row, t.column]].reset_index(drop=True)
    if t.empty:
        raise ValueError(f"No station lies in {label}.")
    obs = {}
    for k in t.id:
        d = days[k] if days else read(folder() / f"{k}.csv.gz")
        if name in d and len(q := d.loc[str(start_year):str(end_year), name].dropna()):
            obs[k] = q
    t = t[t.id.isin(obs)].reset_index(drop=True)
    parts, years = [], range(start_year, end_year + 1)
    for n, y in enumerate(years, 1):
        with open_data(year_file(name, y), True) as f:
            a, b, c, d = t.row.min(), t.row.max() + 1, t.column.min(), t.column.max() + 1
            x = f.isel(latitude=slice(a, b), longitude=slice(c, d))
            parts.append(pd.DataFrame(x.values[:, t.row.values - a, t.column.values - c], index=x.time.values, columns=t.id))
        if progress:
            progress(n, len(years) + 1)
    grid = pd.concat(parts)
    with open_data(year_file(name, start_year), True) as f:
        zone = rainy_season.zones(f.isel(time=0))[t.row, t.column]
        t["distance_km"] = [round(111.2 * float(np.hypot(f.latitude.values[i] - a, (f.longitude.values[j] - b) * np.cos(np.radians(a)))), 1) for i, j, a, b in zip(t.row, t.column, t.latitude, t.longitude)]
    t["zone"] = [rainy_season.ZONES[z][0] if z >= 0 else "" for z in zone]
    if name != "pr":
        from . import evaporation
        if evaporation.elevation_file().exists():
            with open_data(year_file(name, start_year), True) as f:
                t["grid_minus_station_height_m"] = (evaporation.elevation(f.latitude.values[t.row], f.longitude.values[t.column]) - t.elevation).round(0)
    rows = []
    for k, z in zip(t.id, zone):
        s = rain_scores(obs[k], grid[k]) if variable == "rainfall" else heat_scores(obs[k], grid[k]) if variable != "onset" else onset_scores(obs[k], grid[k], rainy_season.ZONES[z][1]) if z >= 0 else None
        if s:
            rows.append({"id": k} | {a: round(float(b), 3) for a, b in s.items()})
    if not rows:
        raise ValueError(f"None of the {len(t)} stations in {label} has enough {variable} values in {start_year}-{end_year}.")
    table = t.drop(columns=[c for c in ("row", "column", *POSSIBLE) if c in t]).merge(pd.DataFrame(rows), on="id")
    out = OUTPUTS / "validation" / names.work_folder(work, f"{label} {variable}", "stations")
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{names.today()}_{names.slug(label, 40)}_{variable}_against-stations_{start_year}-{end_year}.csv"
    table.to_csv(csv, index=False)
    measures = [c for c in rows[0] if c not in ("id", "station_mean", "grid_mean")]

    def about(q):
        return {"stations": len(q)} | {c: {"median": r(q[c].median()), "from": r(q[c].quantile(.1)), "to": r(q[c].quantile(.9))} if len(q) >= 10 else {"median": r(q[c].median())} for c in measures if q[c].notna().any()}
    found = {"region": label, "variable": variable, "years": f"{start_year}-{end_year}", "units": {"rainfall": "mm a month", "onset": "days"}.get(variable, "degC"), "all": about(table),
             "zones": {k: {"stations": len(q)} | {c: r(q[c].median()) for c in measures if c != "n" and q[c].notna().any()} for k, q in table.groupby("zone") if k and len(q) >= 3}}
    note = {"reading": "Each number is the median over the stations, 'from' and 'to' hold the middle 80 % of them. bias = grid minus station. correlation_of_anomalies leaves out the seasonal cycle. A station is one place, a grid value the mean of about 28 x 28 km.",
            "independence": OWN if file else INDEPENDENT[name], "source": Path(file).name if file else SOURCE}
    if variable == "rainfall":
        note["days"] = "Single days are compared only as wet or dry: the day of a gauge often ends at another hour, and CHIRPS splits five-day totals with the timing of ERA5."
    if "grid_minus_station_height_m" in table:
        note["height"] = "Air cools by about 0.65 degC for 100 m of height: read a bias together with grid_minus_station_height_m in the table."
    if variable == "onset":
        note["rules"] = "Station and grid follow the same rules, in the fixed main season of the zone. The dates are not those of a national service."
    info = analysis.provenance([name], start_year, end_year, also=[Path(file)] if file else [folder() / "stations.csv"], analysis="stations", region=rid, method=METHOD, variable=variable)
    (csv.with_suffix(".json")).write_text(json.dumps(found | note | {"provenance": info}, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    if progress:
        progress(len(years) + 1, len(years) + 1)
    return found | note | {"stations_without_enough_values": len(t) - len(table), "table": str(csv), "record": str(csv.with_suffix(".json"))}


if __name__ == "__main__":
    print(json.dumps(download(lambda a, b: print(a, "of", b, flush=True)), indent=1))
