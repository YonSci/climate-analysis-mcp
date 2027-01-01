"""Numbers of a report. Every number becomes one record with its place, period, unit, coverage and source file; the text may
only use these records. The maps and tests come from the same result files as the maps of the server."""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import xarray as xr
from pydantic import BaseModel, ConfigDict

from .. import analysis, captions, indices, onset, quality, rainy_season, regions, registry, variability
from ..drought import MONTHS
from ..config import ARID_MM, BASE_TAG, OUTPUTS, RES, SEASON_MM, SEASONS, grid, open_data
from . import stats
from .request import EXPOSURE, LEVELS_OF, SCALES, VARIABILITY, exposure_file, variables

SEASON_NAME = {"annual": "annual", "MAM": "March–May", "JJAS": "June–September", "OND": "October–December", "DJF": "December–February", "FMAM": "February–May", "ONDJ": "October–January"}
NAME = {"rainfall": "Rainfall", "rainfall_cv": "Year-to-year variability of rainfall", "tmax": "Mean daily maximum temperature", "tmin": "Mean daily minimum temperature",
        "tmean": "Mean temperature", "dry_spells": "Longest dry spell in the main rainy season", "PRCPTOT": "Rainfall on wet days", "CDD": "Longest dry spell of the year",
        "Rx5day": "Wettest five days of the year", "R95p": "Rainfall on very wet days", "R95pTOT": "Share of rainfall from very wet days", "R1mm": "Wet days",
        "R20mm": "Days with 20 mm or more", "SDII": "Rainfall per wet day", "SPI12": "12-month rainfall anomaly (SPI-12)", "SPEI12": "12-month water balance anomaly (SPEI-12)",
        "TXx": "Hottest day of the year", "TXge35": "Days of 35 °C or more", "WSDI": "Days in warm spells"}
SHORT = {**NAME, "rainfall_cv": "Rainfall variability", "tmax": "Maximum temperature", "tmin": "Minimum temperature", "CDD": "Longest dry spell (CDD)", "Rx5day": "Wettest five days (Rx5day)",
         "R95p": "Rain on very wet days (R95p)", "PRCPTOT": "Rain on wet days (PRCPTOT)", "dry_spells": "Longest dry spell, main rains"}
DEFINITION = {
    "rainfall": "Rainfall total of the year or season. Annual totals are scaled to 365.25 days; seasonal totals are plain sums.",
    "rainfall_cv": "Coefficient of variation: standard deviation of the yearly totals divided by their mean, calculated in every grid cell and then averaged over the area.",
    "tmax": "Mean of the daily maximum temperature.", "tmin": "Mean of the daily minimum temperature.", "tmean": "Mean of all hours.",
    "dry_spells": "Longest run of days with less than 1 mm inside fixed months of each region, cut at the first and last day of the season. Cells need 75 mm in the season and at least an even share of the annual rain.",
    "PRCPTOT": "Rainfall of the year on days with at least 1 mm.",
    "CDD": "Longest run of days with less than 1 mm. Runs continue across 31 December, are counted in the year in which they end or continue, and are limited to 365 days. The first year of the record has no value.",
    "Rx5day": "Largest rainfall total of any five days in a row within the calendar year. The report gives the mean of the yearly maxima, not a record.",
    "R95p": "Rainfall of the year on days above the 95th percentile of the wet days of the reference period. Needs 100 wet days in the reference period.",
    "R95pTOT": "R95p divided by PRCPTOT, for every cell and year, then averaged.",
    "R1mm": "Number of days with at least 1 mm.", "R20mm": "Number of days with at least 20 mm.", "SDII": "PRCPTOT divided by the number of days with at least 1 mm.",
    "SPI12": "Standardised precipitation index of 12-month totals: a gamma distribution with a separate share of zero totals, fitted for each calendar month on the reference period. Not shown below 100 mm of rain a year.",
    "SPEI12": "Standardised index of January–December rainfall minus evapotranspiration (Hargreaves formula), log-logistic distribution, limited to −3 to 3. Not shown below 100 mm of rain a year.",
    "TXx": "Highest daily maximum temperature of the year.", "TXge35": "Number of days with a maximum temperature of 35 °C or more.",
    "WSDI": "Days in spells of at least six days in a row above the 90th percentile of the reference period."}
NEW = {k: i for k, i in registry.from_registry().items() if not i.gaps}            # their wording comes from the registry
NAME |= {k: i.name.split(" (")[0] for k, i in NEW.items()} | {"Rx1day": "Wettest day of the year", "TNn": "Coldest night of the year", "TNx": "Warmest night of the year", "TXn": "Coldest day of the year", "month": "Rainfall and temperature of the month", "onset": "Onset and end of the main rainy season", "return_levels": "Return levels of extremes", "drought_scales": "Drought over several timescales"}
SHORT |= {k: f"{NAME[k]} ({k})" for k in NEW} | {k: NAME[k] for k in ("onset", "return_levels", "month", "drought_scales")}
DEFINITION |= {k: i.definition for k, i in NEW.items()} | {
    "month": "Rainfall total and mean temperature of one month, compared with the mean of the same month in the reference period.",
    "onset": f"Onset: first wet day from which {onset.START_DAYS} days bring at least {onset.START_MM:.0f} mm and no {onset.DRY_RUN} dry days in a row follow within {onset.LOOK} days. End: a soil store of at most {onset.STORE:.0f} mm that loses {onset.LOSS:.0f} mm a day is empty. The thresholds are the same everywhere.",
    "drought_scales": "Share of months with an index of −1 or lower, for SPI (rainfall) and SPEI (rainfall minus evapotranspiration, Hargreaves formula) over different numbers of months. Months whose totals are a dry season have no value.",
    "return_levels": "Value reached or passed on average once in the given number of years. Generalised extreme value distribution, fitted in every cell by L-moments to the yearly extremes; 90 % limits from a parametric bootstrap."}
UNIT = {"rainfall": "mm", "tmax": "degC", "tmin": "degC", "tmean": "degC", "dry_spells": "days", **{k: v[2] for k, v in indices.INDICES.items()}}


class Result(BaseModel):
    """One number and everything needed to judge it."""
    model_config = ConfigDict(extra="forbid")
    id: str
    indicator: str
    statistic: str
    place: str
    place_name: str
    season: str
    period: str
    value: float | None
    display: str
    unit: str
    per_decade: bool = False
    kind: str
    reference: str | None = None
    n: int | None = None
    n_unit: str = "years"
    coverage_pct: float | None = None           # of the area of the place
    eligible_coverage_pct: float | None = None  # of the area the definition applies to
    denominator: str | None = None
    status: Literal["ok", "withheld", "not_available"] = "ok"
    source: str
    note: str | None = None


class Blocked(ValueError):
    """The input data did not pass the checks: the report is stopped, and its audit folder says why."""


class Evidence:
    """Collects the records and refuses two records with one id."""
    def __init__(self, scope: dict):
        self.scope, self.results, self.series, self.files, self.gaps, self.checks = scope, {}, {}, {}, [], []
        self.withheld: list[dict] = []

    def add(self, id: str, value, unit: str, kind: str, signed=False, **k) -> Result:
        if id in self.results:
            raise RuntimeError(f"Two results have the id {id}.")
        value = None if value is None or not np.isfinite(value) else float(value)
        r = Result(id=id, value=value, display=stats.show(value, unit, kind, signed), unit=unit, kind=kind, **{"status": "ok" if value is not None else "withheld", **k})
        self.results[id] = r
        return r

    def check(self, rule: str, ok: bool, expected: str, observed: str, severity="critical", affected=(), action=""):
        self.checks.append({"group": "scientific_inputs", "rule": rule, "expected": expected, "observed": observed, "severity": severity, "affected": list(affected),
                            "action": "" if ok else action, "status": "passed" if ok else "failed"})
        return ok

    def ok(self, id: str) -> bool:
        return id in self.results and self.results[id].value is not None

    def v(self, id: str) -> float:
        return self.results[id].value

    def write_csv(self, path: Path):
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(Result.model_fields))
            w.writeheader()
            for r in self.results.values():
                w.writerow(r.model_dump())


# ------------------------------------------------------------------ places

class Places:
    """The places of a report on one part of the project grid, with exact overlap areas (km2)."""
    def __init__(self, scope: dict):
        import geopandas as gpd
        iso = scope["iso3"]
        part = regions.shapes(iso)
        x0, y0, x1, y1 = part.total_bounds
        lat, lon = grid()
        self.lat, self.lon = lat[(lat > y0 - RES) & (lat < y1 + RES)], lon[(lon > x0 - RES) & (lon < x1 + RES)]
        W = regions.overlap_weights(part, self.lat, self.lon) / 1e6
        area = gpd.GeoSeries(part.geometry, crs=part.crs).to_crs(6933).area.values / 1e6
        self.units = dict(zip(part.iso3, part["name"]))
        rows = [("all", scope["region_name"], np.ones(len(part), bool))]
        members = {g["id"]: g for cat in regions.groups()["categories"] for g in cat["groups"]}
        self.main, self.annex, extra = ["all"], [], []
        if scope["region_id"] == "africa":
            for g in ("sro_north", "sro_west", "sro_central", "sro_eastern", "sro_southern"):
                rows.append((g, members[g]["name"].split(" (")[0], part.iso3.isin(members[g]["members"]).values))
                self.main.append(g)
            # Sensitivity: most of the uncertain drying lies in one country of this subregion
            rows.append(("sro_eastern_without_cod", "Eastern Africa without the Democratic Republic of the Congo", part.iso3.isin(set(members["sro_eastern"]["members"]) - {"COD"}).values))
            extra = ["sro_eastern_without_cod"]
        if len(part) > 1 and not regions.is_shape(iso):
            for k, i in enumerate(part.iso3):
                rows.append((i.lower(), part["name"][k], np.arange(len(part)) == k))
                (self.annex if scope["region_id"] == "africa" else self.main).append(i.lower())
        self.annex += extra
        self.ids, self.names = [r[0] for r in rows], {r[0]: r[1] for r in rows}
        self.W = np.stack([W[r[2]].sum(0) for r in rows])
        self.area = np.array([area[r[2]].sum() for r in rows])

    def on_grid(self, da):
        """The part of a result file that belongs to this grid; anything off the grid is an error, never interpolated."""
        x = da.transpose(..., "latitude", "longitude")
        for k, axis in (("latitude", grid()[0]), ("longitude", grid()[1])):
            if np.abs(x[k].values[:, None] - axis[None]).min(1).max() > 1e-4:
                raise ValueError(f"The {k} values of a result are not on the {RES} degree project grid.")
        return x.reindex(latitude=self.lat, longitude=self.lon, method="nearest", tolerance=1e-3)

    def flat(self, da) -> np.ndarray:
        x = self.on_grid(da)
        return x.values.reshape(*x.shape[:-2], -1).astype("float64")

    def i(self, place):
        return self.ids.index(place)


# ------------------------------------------------------------------ result files

SAME, CHOSEN = "existing result with the same inputs, method and settings", "chosen in the request"
ADDED = "additional result: not chosen in the request, but needed for the chosen indicators and seasons"


class Files:
    """Finds current result files or calculates them. A file counts as current only when inputs, method and settings are the same."""
    def __init__(self, scope, ev, progress=None):
        self.s, self.ev, self.progress = scope, ev, progress or (lambda text: None)
        self.start, self.end = scope["trend_period"]
        self.fresh = set()

    def _use(self, path, how):
        with open_data(path) as f:
            a = dict(f.attrs)
        rel = Path(path).resolve().relative_to(OUTPUTS.resolve()).as_posix()
        self.ev.files[rel] = {"sha256": quality.file_sha256(path), "input_sha256": a.get("input_sha256"), "code_commit": a.get("code_commit"), "signature": a.get("signature"), "tool": a.get("tool"), "created": a.get("created"), "source": a.get("source"), "input_years": a.get("input_years"),
                              "input_files_written": a.get("input_files_written"), "settings": json.loads(a.get("settings", "{}")), "used_as": how}
        return Path(path)

    @staticmethod
    def _name(path):
        return Path(path).resolve().relative_to(OUTPUTS.resolve()).as_posix()

    def _find(self, options, compute, what):
        how = SAME
        if self.s["mode"] == "existing":            # the files that were chosen, and no others in their place
            mine = [(p, s) for p, s in options if self._name(p) in self.s["files"]]
            options, how = (mine, CHOSEN) if mine else (options, ADDED)
        for path, sig in options:
            if path.exists() and analysis._is_current(path, sig):
                return self._use(path, "calculated for this report" if self._name(path) in self.fresh else how)
        if self.s["mode"] == "existing":
            raise ValueError(f"{what}: the stored result is missing or was made from other input files, settings or methods. Calculate it again, or use mode 'analyze'.")
        self.progress(f"calculating {what}")
        return self._use(compute(), "calculated for this report")

    def _regions(self):
        own = (self.s["region_id"], self.s["region"])
        return [("africa", "Africa")] + ([own] if own[0] != "africa" else [])

    def _index_files(self, k):
        return [(analysis.index_file(k, rid, self.start, self.end, 1, None), analysis.index_signature(k, regions.resolve(name)[2], self.start, self.end)) for rid, name in self._regions()]

    def prepare(self, keys):
        """Calculates all missing indices together, so the daily data are read once and not again for every index."""
        if self.s["mode"] == "existing":
            return
        missing = [k for k in dict.fromkeys(keys) if not any(p.exists() and analysis._is_current(p, s) for p, s in self._index_files(k))]
        rain = [k for k in missing if set(indices.required_variables([k])) == {"pr"}]
        for part in (rain, [k for k in missing if k not in rain]):          # apart, because temperature needs three times the memory
            if len(part) > 1:
                self.progress(f"calculating {len(part)} indices: {', '.join(part)}")
                try:
                    x = analysis.compute_index(part, self.s["region"], self.start, self.end)
                except ValueError:                  # then each one alone, so that the reason is named for the right index
                    continue
                self.fresh |= {self._name(i["file"]) for i in x["indices"].values()}

    def index(self, k):
        return self._find(self._index_files(k), lambda: analysis.compute_index([k], self.s["region"], self.start, self.end)["indices"][k]["file"], f"index {k}")

    def variability(self, var, season):
        """Significance is judged over the cells of one map, so only results for the region of the report itself are used."""
        first = self.start + bool([m for m in SEASONS.get(season, ()) if m > SEASONS[season][-1]])
        rid = self.s["region_id"]
        sig = analysis.signature([analysis.VARIABLES[var]], self.start, self.end, analysis="variability", season=season, region=rid, trend_method="hamed_rao",
                                 trend_years=f"{first}-{self.end}", rainfall_year_start=1)
        path = OUTPUTS / "variability" / rid / f"{var}_{season}_{self.start}_{self.end}{BASE_TAG}_hamed_rao.nc"
        return self._find([(path, sig)], lambda: analysis.analyze(var, self.s["region"], season, self.start, self.end)["grid_file"], f"{var}, {season}")

    def drought(self, index="SPI", scale=12):
        a, names = self.s["comparison"][0], analysis.drought_inputs(index, "hargreaves")
        more = ({} if scale == 12 else {"scale": scale}) | ({} if index == "SPI" else {"index": index})
        opts = [(OUTPUTS / "drought" / rid / f"{index}{scale}_monthly_{a}_{self.end}{BASE_TAG}.nc", analysis.signature(names, self.start, self.end, analysis="drought", drought_years=f"{a}-{self.end}", region=rid, **more))
                for rid, _ in self._regions()]
        return self._find(opts, lambda: analysis.analyze_drought(self.s["region"], a, self.end, scale=scale, index=index)["grid_file"], f"monthly {index}-{scale} drought")

    def dry_spells(self):
        opts = [(OUTPUTS / "rainy_season" / rid / f"dry_spells_main_{self.start}_{self.end}{BASE_TAG}.nc",
                 analysis.signature(["pr"], self.start, self.end, analysis="dry spells in the rainy season", season="main", region=rid, trend_method="hamed_rao", calendar=rainy_season.CALENDAR)) for rid, _ in self._regions()]
        path = self._find(opts, lambda: analysis.analyze_rainy_season(self.s["region"], "main", self.start, self.end)["grid_file"], "dry spells of the rainy season")
        self._use(path.with_name(path.stem + "_yearly.nc"), "yearly values of the same calculation")
        return path


    def onset(self):
        opts = [(OUTPUTS / "rainy_season" / rid / f"onset_main_{self.start}_{self.end}{BASE_TAG}.nc",
                 analysis.signature(["pr"], self.start, self.end, analysis="onset and cessation", season="main", region=rid, trend_method="hamed_rao", calendar=rainy_season.CALENDAR, rules=analysis.ONSET, **onset.SETTINGS)) for rid, _ in self._regions()]
        return self._find(opts, lambda: analysis.analyze_onset(self.s["region"], "main", self.start, self.end)["grid_file"], "onset and end of the rainy season")

    def levels(self, k):
        names, adjust = indices.required_variables([k]), not k.startswith("Rx")
        opts = [(OUTPUTS / "return_levels" / rid / f"{k}_{self.start}_{self.end}{BASE_TAG}.nc", analysis.signature(sorted(names), self.start, self.end, analysis="return levels", index=k, region=rid, adjust_trend=adjust, year=None,
                 index_signature=analysis.index_signature(k, regions.resolve(name)[2], self.start, self.end))) for rid, name in self._regions()]
        return self._find(opts, lambda: analysis.analyze_return_levels(k, self.s["region"], self.start, self.end)["grid_file"], f"return levels of {k}")


def rel(path) -> str:
    return Path(path).resolve().relative_to(OUTPUTS.resolve()).as_posix()


# ------------------------------------------------------------------ building the evidence

class Builder:
    def __init__(self, scope: dict, progress=None):
        self.s, self.ev = scope, Evidence(scope)
        self.progress = progress or (lambda text: None)
        self.files = Files(scope, self.ev, self.progress)
        self.p = Places(scope)
        self.maps = {}                      # name -> file, for the figures
        self.start, self.end = scope["trend_period"]
        self.base, self.new = scope["baseline"], scope["comparison"]

    @lru_cache(None)
    def annual_reference(self):
        """Mean annual rainfall of the reference period, for the rules about dry cells."""
        y = analysis.yearly("pr", "annual", self.start, self.end).sel(year=slice(*self.base)).mean("year")
        return self.p.flat(y)

    def build(self) -> Evidence:
        if self.s.get("form"):
            from . import descriptive
            return descriptive.build(self)
        ind = self.s["indicators"]
        for k in ind:
            try:
                analysis.need(variables(k), self.start, self.end)
            except ValueError as e:
                self.unavailable(k, str(e).split(" Call ")[0])
        ind = [k for k in ind if k not in {g["indicator"] for g in self.ev.gaps}]
        if not ind:
            raise ValueError("None of the requested indicators has data for these years: " + "; ".join(g["reason"] for g in self.ev.gaps))
        self.inputs(sorted({v for k in ind for v in variables(k)}))
        for v in VARIABILITY:
            if v in ind:
                for s in self.s["seasons"]:
                    self.guard(v, lambda: self.period_values(v, s), s)
        if "pr" in self.inventory:
            self.guard("rainfall", self.cycle)
        self.place_facts()
        if "month" in ind:
            self.guard("month", self.month)
        if self.s.get("exposure"):
            self.exposure()
        self.files.prepare([k for k in (*ind, *(LEVELS_OF if "return_levels" in ind else ())) if k in indices.INDICES])
        for k in ind:
            if k in indices.INDICES:
                self.guard(k, lambda: self.index(k))
        if "SPI12" in ind:
            self.guard("SPI12", self.drought)
        if "drought_scales" in ind:
            self.guard("drought_scales", self.drought_scales)
        if "dry_spells" in ind:
            self.guard("dry_spells", self.dry_spells)
        if "onset" in ind:
            self.guard("onset", self.onset)
        if "return_levels" in ind:
            self.guard("return_levels", self.levels)
        if self.s["mode"] == "existing":
            left = [f for f in self.s["files"] if f not in self.ev.files]
            self.ev.check("Chosen results", not left, "every chosen result file is used, and additional ones are named in manifest.json",
                          f"{len(self.s['files'])} chosen, {len(left)} not used" + (f": {', '.join(left)}" if left else ""), affected=left, action="Choose results for calendar years with the standard settings, or use mode 'analyze'.")
        self.trend_family()
        self.gauges()
        if not self.ev.results:
            raise ValueError("No result could be produced: " + "; ".join(g["reason"] for g in self.ev.gaps))
        return self.ev

    def guard(self, k, fn, season=None):
        try:
            fn()
        except ValueError as e:
            if self.s["mode"] == "existing" or not self.s["allow_partial"]:
                raise
            self.unavailable(k, str(e), season)

    def unavailable(self, k, reason, season=None):
        if not self.s["allow_partial"]:
            raise ValueError(f"{NAME[k]}: {reason}")
        self.ev.gaps.append({"indicator": k, "season": season, "reason": reason})

    def inputs(self, names):
        """The stored checks of the input files, read again only for changed files."""
        self.progress("checking the input files")
        self.inventory = {}
        for n in names:
            rec = quality.records(n, range(self.start, self.end + 1))
            bad = quality.problems(n, rec)
            good = [x for x in rec.values() if "mask" in x]
            self.ev.check(f"Input files of {n}", not bad, "every day present once and in order, project grid, right unit, plausible range, the same land cells in all years",
                          f"{len(rec)} yearly files, {len(bad)} problems" + (f": {'; '.join(bad[:3])}" if bad else ""), affected=[n], action="Run check_data and download the years again.")
            sums = quality.checksums([n], range(self.start, self.end + 1))
            self.inventory[n] = {"sha256": sums, "years": f"{self.start}–{self.end}", "files": len(rec), "problems": len(bad), "missing_pct": max((x["missing_pct"] for x in good), default=None),
                                 "source": next(k for k in captions.sources(type("D", (), {"attrs": {"input_variables": n}})))}
        if any(c["status"] == "failed" for c in self.ev.checks):
            raise Blocked("The input data did not pass the checks: " + "; ".join(c["observed"] for c in self.ev.checks if c["status"] == "failed"))

    # -------------------------------------------------------------- yearly series and period comparison

    def series(self, k, season, da, unit, source, excluded=None, eligible="", places=None):
        """Area means of yearly values for every place, on the cells that have a value in all years, then reference, recent mean, change and trend."""
        ev, p = self.ev, self.p
        v, years = p.flat(da), da[da.dims[0]].values.astype(int)
        keep = np.isfinite(v).all(0)
        excluded = np.zeros(v.shape[1], bool) if excluded is None else excluded & ~keep
        base, new = (years >= self.base[0]) & (years <= self.base[1]), (years >= self.new[0]) & (years <= self.new[1])
        name = f"{k}.{season}"
        for place in places or p.ids:
            i = p.i(place)
            w, total = p.W[i], p.area[i]
            whole = float(w[keep].sum()) / total * 100
            open_to = total - float(w[excluded].sum())
            # An area smaller than one cell is still a country, so coverage of the eligible area decides
            part = float(w[keep].sum()) / open_to * 100 if open_to > 0 else 0.0
            good = part >= self.s["min_coverage_pct"] and w[keep].sum() > 0
            note = None if good else f"Only {part:.0f} % of the {'eligible ' if excluded.any() else ''}area has data; the limit is {self.s['min_coverage_pct']:.0f} %." if open_to > 0.005 * total else f"The definition does not apply to this place ({eligible})."
            y = v[:, keep] @ w[keep] / w[keep].sum() if good else np.full(len(years), np.nan)
            y = np.where(np.isfinite(y), y, np.nan)
            m = dict(indicator=k, place=place, place_name=p.names[place], season=season, source=source, coverage_pct=round(whole, 2), eligible_coverage_pct=round(part, 2), note=note)
            at = f"{name}.{place}"
            if not good:
                ev.withheld.append({"indicator": k, "season": season, "place": place, "reason": note})
            yb, yn = years[base], years[new]
            span = lambda q: f"{q[0]}–{q[-1]}"
            a, b = float(y[base].mean()), float(y[new].mean())
            sd = float(y[base].std(ddof=1))
            ev.add(f"{at}.ref", a, unit, "mean", statistic="reference mean", period=span(yb), n=len(yb), **m)
            ev.add(f"{at}.recent", b, unit, "mean", statistic="recent mean", period=span(yn), n=len(yn), **m)
            d = stats.difference(a, b, unit, SEASON_MM if k == "rainfall" else 1.0)
            vs = dict(period=f"{span(yn)} minus {span(yb)}", reference=span(yb), n=len(yb) + len(yn))
            ev.add(f"{at}.change", d["change"], d["unit"], "change", True, statistic="change of the mean", **vs, **m)
            if unit == "mm":
                ev.add(f"{at}.change_pct", d["change_pct"], "%", "change", True, statistic="relative change of the mean", denominator="reference mean", **vs, **m)
            ev.add(f"{at}.sd", sd, unit, "change", statistic="standard deviation of the yearly values", period=span(yb), n=len(yb), **m)
            ev.add(f"{at}.change_sd", d["change"] / sd if sd > 0 else np.nan, "SD", "change", True, statistic="change divided by the standard deviation of the yearly values", **vs, **m)
            for tag, first in (("trend", self.start), ("trend_check", self.s["check_trend_start"])):
                q = years >= first
                t = stats.trend(y[q], years[q])
                e = dict(period=span(years[q]), n=int(q.sum()), **m)
                method = "Sen's slope of the area mean"
                ev.add(f"{at}.{tag}", t["slope"], unit, "trend", True, per_decade=True, statistic=method, **e)
                ev.add(f"{at}.{tag}_low", t["low"], unit, "trend", True, per_decade=True, statistic="lower 95 % limit of the slope", **e)
                ev.add(f"{at}.{tag}_high", t["high"], unit, "trend", True, per_decade=True, statistic="upper 95 % limit of the slope", **e)
                ev.add(f"{at}.{tag}_p", t["p"], "1", "p", statistic="p-value, Mann-Kendall test with Hamed-Rao correction", **e)
                if tag == "trend" and unit == "mm":
                    ev.add(f"{at}.trend_pct", 100 * t["slope"] / a if a >= (SEASON_MM if k == "rainfall" else 1) else np.nan, "%", "trend", True, per_decade=True, statistic="slope divided by the reference mean", denominator="reference mean", **e)
                    ev.add(f"{at}.trend_pct_low", 100 * t["low"] / a if a > 0 else np.nan, "%", "trend", True, per_decade=True, statistic="lower 95 % limit, relative", denominator="reference mean", **e)
                    ev.add(f"{at}.trend_pct_high", 100 * t["high"] / a if a > 0 else np.nan, "%", "trend", True, per_decade=True, statistic="upper 95 % limit, relative", denominator="reference mean", **e)
            ev.series[at] = {"years": years.tolist(), "values": [None if not np.isfinite(x) else round(float(x), 4) for x in y], "unit": unit}
        return v, years, keep

    def period_values(self, var, season):
        self.progress(f"{NAME[var]}, {SEASON_NAME[season]}")
        ev, p = self.ev, self.p
        name, unit = analysis.VARIABLES[var], UNIT[var]
        path = self.files.variability(var, season)
        self.maps[f"{var}.{season}"] = path
        y = analysis.yearly(name, season, self.start, self.end)
        v, years, _ = self.series(var, season, y, unit, rel(path))
        with open_data(path) as f:
            g = {k: p.flat(f[k]) for k in ("mean", "change", "slope_per_decade", "p_value", "significant", "cv", "cv_change", "cv_change_significant") if k in f}
            limit = f["significant"].attrs.get("p_limit")
            cut = xr.where(f["mean"].notnull(), 1.0, np.nan)
        # the stored grid must be the one these yearly values give
        base, new = (years >= self.base[0]) & (years <= self.base[1]), (years >= self.new[0]) & (years <= self.new[1])
        land = np.isfinite(g["mean"])
        err = float(np.nanmax(np.abs(v[base][:, land].mean(0) - g["mean"][land]))), float(np.nanmax(np.abs(v[new][:, land].mean(0) - v[base][:, land].mean(0) - g["change"][land])))
        rng = np.random.default_rng(0)
        some = rng.choice(np.nonzero(land)[0], min(300, int(land.sum())), replace=False)
        t = variability.trend(xr.DataArray(v[:, some], dims=("year", "cell"), coords={"year": years}), "hamed_rao")
        slope = float(np.nanmax(np.abs(t.slope_per_decade.values - g["slope_per_decade"][some])))
        tol = 0.05 if unit == "mm" else 0.005
        ev.check(f"Stored grid, {var} {season}", max(err) < tol and slope < tol, "mean, change and slope equal a new calculation",
                 f"largest difference: mean {err[0]:.4f}, change {err[1]:.4f}, slope {slope:.4f} (slope: {len(some)} cells)", affected=[rel(path)], action="Delete the result file and calculate it again.")
        flag = np.where(np.isfinite(g["p_value"]), g["significant"], np.nan)
        for place in p.ids:
            i = p.i(place)
            a = stats.area_shares(flag, g["slope_per_decade"], p.W[i], p.area[i])
            m = dict(indicator=var, place=place, place_name=p.names[place], season=season, period=f"{years[0]}–{years[-1]}", source=rel(path), n=int((flag[p.W[i] > 0] >= 0).sum()), n_unit="cells tested")
            for q, label, of in (("tested", "area tested", "area of the place"), ("untested", "area not tested (too dry)", "area of the place"), ("no_data", "area without data", "area of the place"),
                                 ("up", "area with a significant increase", "area tested"), ("down", "area with a significant decrease", "area tested"), ("none", "tested area without a detected trend", "area tested")):
                ev.add(f"{var}.{season}.{place}.area_{q}", a[f"{q}_pct"], "%", "share", statistic=label, denominator=of, coverage_pct=round(a["tested_pct"], 2), **m)
        whole = [ev.results[f"{var}.{season}.all.area_{q}"].value or 0 for q in ("tested", "untested", "no_data", "up", "down", "none")]
        ev.check(f"Areas of the trend map, {var} {season}", abs(sum(whole[:3]) - 100) < 0.05 and (whole[0] == 0 or abs(sum(whole[3:]) - 100) < 0.05), "tested + not tested + no data = 100 %; increase + decrease + none = 100 % of the tested area",
                 f"{sum(whole[:3]):.2f} % and {sum(whole[3:]):.2f} %", affected=[rel(path)])
        self.p_limit = {**getattr(self, "p_limit", {}), f"{var}.{season}": limit}
        if var == "rainfall" and "rainfall_cv" in self.s["indicators"] and "cv" in g and "cv_change" in g:
            self.variation(season, path, g, years, base, new)

    def variation(self, season, path, g, years, base, new):
        ev, p = self.ev, self.p
        dry = np.isfinite(g["mean"]) & ~np.isfinite(g["cv"])
        for place in p.ids:
            i = p.i(place)
            w, total = p.W[i], p.area[i]
            open_to = total - float(w[dry].sum())
            keep = np.isfinite(g["cv"]) & np.isfinite(g["cv_change"])
            part = 100 * float(w[keep].sum()) / open_to if open_to > 0.005 * total else 0.0
            good = part >= self.s["min_coverage_pct"]
            m = dict(indicator="rainfall_cv", place=place, place_name=p.names[place], season=season, source=rel(path), coverage_pct=round(100 * float(w[keep].sum()) / total, 2), eligible_coverage_pct=round(part, 2),
                     note=None if good else "Too little of the place has at least 100 mm of rain a year and 25 mm in the season.", denominator="area with at least 100 mm a year and 25 mm in the season")
            mean = lambda x: float((x[keep] * w[keep]).sum() / w[keep].sum()) if good else np.nan
            a, d = mean(g["cv"]), mean(g["cv_change"])
            yb, yn, at = years[base], years[new], f"rainfall_cv.{season}.{place}"
            ev.add(f"{at}.ref", a, "%", "share", statistic="area mean of the CV of each cell", period=f"{yb[0]}–{yb[-1]}", n=len(yb), **m)
            ev.add(f"{at}.recent", a + d, "%", "share", statistic="area mean of the CV of each cell", period=f"{yn[0]}–{yn[-1]}", n=len(yn), **m)
            ev.add(f"{at}.change", d, "percentage points", "change", True, statistic="change of the area mean of the CV", period=f"{yn[0]}–{yn[-1]} minus {yb[0]}–{yb[-1]}", n=len(yb) + len(yn), **m)
            s = stats.area_shares(np.where(np.isfinite(g["cv_change"]), g["cv_change_significant"], np.nan), g["cv_change"], w, total)
            for q, label in (("up", "area with a significant increase of the CV"), ("down", "area with a significant decrease of the CV")):
                ev.add(f"{at}.area_{q}", s[f"{q}_pct"], "%", "share", statistic=label, period=f"{yn[0]}–{yn[-1]} minus {yb[0]}–{yb[-1]}", n=int((g["cv_change_significant"][w > 0] >= 0).sum()), n_unit="cells tested", **{**m, "denominator": "area tested"})

    def index(self, k):
        self.progress(NAME[k])
        path = self.files.index(k)
        self.maps[k] = path
        with open_data(path) as f:
            x = f[k].load()
        x = x.assign_coords(time=x.time.dt.year).rename(time="year")
        x = x.sel(year=slice(self.start, self.end))
        if not np.isfinite(x.isel(year=0).values).any():
            x = x.isel(year=slice(1, None))                        # CDD has no value for the first year
        v = self.p.flat(x)
        excluded, why = None, ""
        if k in ("SPI12", "SPEI12"):
            excluded, why = self.annual_reference() < ARID_MM, "less than 100 mm of rain a year"
        elif k in ("R95p", "R95pTOT"):
            excluded, why = np.isfinite(self.annual_reference()) & ~np.isfinite(v).any(0), "fewer than 100 wet days in the reference period"
        elif k in NEW and "exclusion" in x.coords:
            code = self.p.flat(x["exclusion"].astype("float32"))
            excluded, why = code >= analysis.ARID, NEW[k].excluded and NEW[k].excluded.format(b=registry.BASE.replace("-", "–")) or "the definition gives no value there"
        elif k == "SDII":
            excluded, why = np.isfinite(self.annual_reference()) & ~np.isfinite(v).all(0), "years without a wet day"
        v, years, keep = self.series(k, "annual", x, UNIT[k], rel(path), excluded, why)
        if k == "SPI12":                   # share of the area in drought at the end of every year
            for place in self.p.main:
                w = self.p.W[self.p.i(place)][keep]
                share = 100 * ((v[:, keep] <= -1) @ w) / w.sum() if w.sum() > 0 and self.ev.ok(f"SPI12.annual.{place}.ref") else np.full(len(years), np.nan)
                self.ev.series[f"SPI12_area.annual.{place}"] = {"years": years.tolist(), "values": [None if not np.isfinite(q) else round(float(q), 3) for q in share], "unit": "%"}
                if np.isfinite(share).all():
                    r = self.ev.results[f"SPI12.annual.{place}.ref"]
                    j = int(np.argmax(share))
                    m = dict(indicator="SPI12", place=place, place_name=r.place_name, season="annual", source=rel(path), coverage_pct=r.coverage_pct, eligible_coverage_pct=r.eligible_coverage_pct, denominator="area with at least 100 mm of rain a year")
                    self.ev.add(f"SPI12_area.annual.{place}.peak", share[j], "%", "share", statistic="largest area with a December SPI-12 of −1 or lower", period=str(years[j]), n=1, **m)
                    self.ev.add(f"SPI12_area.annual.{place}.last", share[-1], "%", "share", statistic="area with a December SPI-12 of −1 or lower", period=str(years[-1]), n=1, **m)

    def drought(self):
        self.progress("drought frequency")
        ev, p = self.ev, self.p
        path = self.files.drought()
        self.maps["drought"] = path
        with open_data(path) as f:
            g = {k: p.flat(f[k]) for k in ("pct_months_le_1", "pct_months_le_1_5", "pct_months_le_2", "change_pct_months_le_1", "events", "longest_event", "longest_drought", "max_severity", "recovery")}
        dry = self.annual_reference() < ARID_MM
        months, before = 12 * (self.end - self.new[0] + 1), 12 * (self.base[1] - self.base[0] + 1) - 11
        for place in p.ids:
            i = p.i(place)
            w, total = p.W[i], p.area[i]
            open_to = total - float(w[dry].sum())
            q = {k: stats.area_mean(x, w, open_to, 50.0 if k == "recovery" else self.s["min_coverage_pct"]) if open_to > 0.005 * total else {"mean": np.nan, "coverage_pct": 0.0, "valid_area": 0.0} for k, x in g.items()}
            c = q["pct_months_le_1"]
            m = dict(indicator="SPI12", place=place, place_name=p.names[place], season="all months", source=rel(path), coverage_pct=round(100 * c["valid_area"] / total, 2), eligible_coverage_pct=round(min(c["coverage_pct"], 100), 2),
                     denominator="months with a value, area with at least 100 mm of rain a year", note=None if np.isfinite(c["mean"]) else "Too little of the place has at least 100 mm of rain a year.")
            new, both = f"{self.new[0]}–{self.end}", f"{self.new[0]}–{self.end} minus {self.base[0]}–{self.base[1]}"
            n = dict(n=months, n_unit="months")
            at = f"drought.{place}"
            ev.add(f"{at}.ref", c["mean"] - q["change_pct_months_le_1"]["mean"], "%", "share", statistic="share of months with SPI-12 of −1 or lower", period=f"{self.base[0]}–{self.base[1]}", n=before, n_unit="months", **m)
            for tag, k, lim in (("recent", "pct_months_le_1", "−1"), ("severe", "pct_months_le_1_5", "−1.5"), ("extreme", "pct_months_le_2", "−2")):
                ev.add(f"{at}.{tag}", q[k]["mean"], "%", "share", statistic=f"share of months with SPI-12 of {lim} or lower", period=new, **n, **m)
            ev.add(f"{at}.change", q["change_pct_months_le_1"]["mean"], "percentage points", "change", True, statistic="change of the share of months with SPI-12 of −1 or lower", period=both, n=months + before, n_unit="months", **m)
            m["denominator"] = "area with at least 100 mm of rain a year"
            ev.add(f"{at}.events", q["events"]["mean"], "events", "mean", statistic="drought events per cell, area mean", period=new, **n, **m)
            ev.add(f"{at}.longest", q["longest_event"]["mean"], "months", "mean", statistic="longest drought event of each cell, area mean", period=new, **n, **m)
            ev.add(f"{at}.worst", q["max_severity"]["mean"], "SPI months", "mean", statistic="largest sum of SPI-12 below zero in one event, area mean", period=new, **n, **m)
            ev.add(f"{at}.recovery", q["recovery"]["mean"], "months", "mean", statistic="time from the lowest SPI-12 to the end of an event, mean over cells with an ended event", period=new, **n, **{**m, "denominator": "cells with an ended event"})

    def drought_scales(self):
        """Share of months in drought for short and long timescales. Short ones are dry spells of weeks to a season, long ones shortages of water."""
        ev, p = self.ev, self.p
        new, old, both = f"{self.new[0]}–{self.end}", f"{self.base[0]}–{self.base[1]}", f"{self.new[0]}–{self.end} minus {self.base[0]}–{self.base[1]}"
        self.scales = []
        for index, n in SCALES:
            self.progress(f"drought, {index}-{n}")
            path = self.files.drought(index, n)
            self.maps[f"{index}{n}_drought"] = path
            with open_data(path) as f:
                g = {k: p.flat(f[k]) for k in ("pct_months_le_1", "pct_months_le_1_5", "pct_months_le_2", "change_pct_months_le_1", "longest_event")}
            dry = self.annual_reference() < ARID_MM
            for place in p.main:
                i = p.i(place)
                w, total = p.W[i], p.area[i]
                open_to = total - float(w[dry].sum())
                q = {k: stats.area_mean(x, w, open_to, self.s["min_coverage_pct"]) if open_to > 0.005 * total else {"mean": np.nan, "coverage_pct": 0.0, "valid_area": 0.0} for k, x in g.items()}
                c = q["pct_months_le_1"]
                m = dict(indicator="drought_scales", place=place, place_name=p.names[place], season=f"{index}-{n}", source=rel(path), coverage_pct=round(100 * c["valid_area"] / total, 2), eligible_coverage_pct=round(min(c["coverage_pct"], 100), 2),
                         denominator="months with a value, area with at least 100 mm of rain a year")
                at = f"scales.{index}{n}.{place}"
                ev.add(f"{at}.ref", c["mean"] - q["change_pct_months_le_1"]["mean"], "%", "share", statistic=f"share of months with {index}-{n} of −1 or lower", period=old, **m)
                for tag, k, lim in (("recent", "pct_months_le_1", "−1"), ("severe", "pct_months_le_1_5", "−1.5"), ("extreme", "pct_months_le_2", "−2")):
                    ev.add(f"{at}.{tag}", q[k]["mean"], "%", "share", statistic=f"share of months with {index}-{n} of {lim} or lower", period=new, **m)
                ev.add(f"{at}.change", q["change_pct_months_le_1"]["mean"], "percentage points", "change", True, statistic=f"change of the share of months with {index}-{n} of −1 or lower", period=both, **m)
                ev.add(f"{at}.longest", q["longest_event"]["mean"], "months", "mean", statistic=f"longest {index}-{n} drought event of each cell, area mean", period=new, **{**m, "denominator": "area with at least 100 mm of rain a year"})
            self.scales.append((index, n))

    def dry_spells(self):
        self.progress("dry spells of the rainy season")
        ev, p = self.ev, self.p
        path = self.files.dry_spells()
        self.maps["dry_spells"] = path
        with open_data(path) as f:
            zone, change = p.flat(f["zone"]), p.flat(f["longest_change"])
        with open_data(path.with_name(path.stem + "_yearly.nc")) as f:
            x = f["longest"].load()
        v, years = p.flat(x), x.year.values
        w = p.W[0]
        self.zones = []
        for z, (name, months, _) in enumerate(rainy_season.ZONES):
            c = (zone == z) & (w > 0)
            if w[c].sum() < 0.01 * p.area[0]:
                continue
            q = np.isfinite(v[:, c]).all(1)
            y, t = v[q][:, c] @ w[c] / w[c].sum(), years[q]
            b, n = t <= self.base[1], t >= self.new[0]
            self.zones.append((z, name, analysis_months(months)))
            at = f"dry_spells.zone{z}"
            m = dict(indicator="dry_spells", place=f"zone{z}", place_name=name, season=analysis_months(months), source=rel(path), coverage_pct=round(100 * w[c].sum() / p.area[0], 2), denominator="cells of the zone where the months are a rainy season")
            span = lambda u: f"{u[0]}–{u[-1]}"
            ev.add(f"{at}.ref", y[b].mean(), "days", "mean", statistic="reference mean", period=span(t[b]), n=int(b.sum()), **m)
            ev.add(f"{at}.recent", y[n].mean(), "days", "mean", statistic="recent mean", period=span(t[n]), n=int(n.sum()), **m)
            ev.add(f"{at}.change", y[n].mean() - y[b].mean(), "days", "change", True, statistic="change of the mean", period=f"{span(t[n])} minus {span(t[b])}", n=len(t), **m)
            if abs(float((change[c] * w[c]).sum() / w[c].sum()) - ev.v(f"{at}.change")) > 0.02:
                raise RuntimeError(f"The yearly dry spells and the stored change disagree in {name}.")
            for tag, first in (("trend", self.start), ("trend_check", self.s["check_trend_start"])):
                k = t >= first
                s = stats.trend(y[k], t[k])
                e = dict(period=span(t[k]), n=int(k.sum()), **m)
                ev.add(f"{at}.{tag}", s["slope"], "days", "trend", True, per_decade=True, statistic="Sen's slope of the area mean", **e)
                ev.add(f"{at}.{tag}_low", s["low"], "days", "trend", True, per_decade=True, statistic="lower 95 % limit of the slope", **e)
                ev.add(f"{at}.{tag}_high", s["high"], "days", "trend", True, per_decade=True, statistic="upper 95 % limit of the slope", **e)
                ev.add(f"{at}.{tag}_p", s["p"], "1", "p", statistic="p-value, Mann-Kendall test with Hamed-Rao correction", **e)

    # -------------------------------------------------------------- facts of the place, seasonal cycle, onset, levels, one month, exposure

    def place_facts(self):
        ev, p = self.ev, self.p
        m = dict(indicator="place", place="all", place_name=p.names["all"], season="none", period="undated", source="data/boundaries/countries.geojson")
        ev.add("place.all.area", float(p.area[0]), "km2", "mean", statistic="land area in the map data", **m)
        self.zone_rows = []
        if "pr" not in self.inventory:
            return
        z, w = self.zone_map, p.W[0]
        for k, (name, months, second) in enumerate(rainy_season.ZONES):
            part = 100 * w[z == k].sum() / p.area[0]
            if part >= 1:
                ev.add(f"place.zone{k}.share", part, "%", "share", statistic="share of the area in the rainfall zone", denominator="area of the place", **{**m, "place": f"zone{k}", "place_name": name})
                self.zone_rows.append((k, name, analysis_months(months), analysis_months(second) if second else "–"))

    def cycle(self):
        """Mean rainfall of every month in both periods, and the rainfall zone of every cell."""
        ev, p = self.ev, self.p
        x = np.stack([p.flat(analysis._monthly("pr", y)) for y in range(self.start, self.end + 1)])
        w, years = p.W[0], np.arange(self.start, self.end + 1)
        ok = np.isfinite(x).all((0, 1))
        a, b = (x[(years >= q[0]) & (years <= q[1])].mean(0) for q in (self.base, self.new))
        clim = xr.DataArray(np.where(np.isfinite(a), a, np.nan).reshape(12, len(p.lat), len(p.lon)), dims=("month", "latitude", "longitude"), coords={"month": range(1, 13), "latitude": p.lat, "longitude": p.lon})
        self.zone_map = np.where(ok & (w > 0), rainy_season.zones(clim).ravel(), -1)
        if 100 * w[ok].sum() / p.area[0] < self.s["min_coverage_pct"]:
            return
        for tag, q, yrs in (("ref", a, self.base), ("recent", b, self.new)):
            for k in range(12):
                ev.add(f"cycle.{tag}.m{k + 1}", (q[k][ok] * w[ok]).sum() / w[ok].sum(), "mm", "mean", statistic="mean rainfall of the month", indicator="rainfall", place="all", place_name=p.names["all"], season=MONTHS[k], period=f"{yrs[0]}–{yrs[1]}",
                       n=yrs[1] - yrs[0] + 1, coverage_pct=round(100 * w[ok].sum() / p.area[0], 2), source="data/africa/pr")

    def onset(self):
        self.progress("onset and end of the rainy season")
        ev, p = self.ev, self.p
        path = self.files.onset()
        self.maps["onset"] = path
        keys = [f"{k}{s}" for k in ("onset", "cessation", "length") for s in ("_reference", "", "_change", "_significant", "_slope_per_decade")] + ["false_onset", "no_onset"]
        with open_data(path) as f:
            g, code = {k: p.flat(f[k]) for k in keys}, p.flat(f["exclusion"].astype("float32"))
        w, self.onset_zones = p.W[0], []
        for z, (name, months, _) in enumerate(rainy_season.ZONES):
            c = (self.zone_map == z) & (w > 0) & (code != analysis.NO_DATA) & (code != analysis.NO_RAINS)
            if w[c].sum() < 0.01 * p.area[0]:
                continue
            at, both = f"onset.zone{z}", f"{self.new[0]}–{self.end} minus {self.base[0]}–{self.base[1]}"
            m = dict(indicator="onset", place=f"zone{z}", place_name=name, season=analysis_months(months), source=rel(path))
            some = False
            for k in ("onset", "cessation", "length"):
                q = c & np.isfinite(g[f"{k}_change"])
                part = 100 * w[q].sum() / w[c].sum()
                mean = lambda x: float((x[q] * w[q]).sum() / w[q].sum()) if part >= 50 else np.nan
                a, b = mean(g[f"{k}_reference"]), mean(g[k])
                some |= np.isfinite(a)
                e = dict(coverage_pct=round(100 * w[q].sum() / p.area[0], 2), eligible_coverage_pct=round(part, 2), denominator="cells of the zone with a date in two thirds of the seasons", **m)
                unit, kind = ("days", "mean") if k == "length" else ("day of the year", "date")
                ev.add(f"{at}.{k}_ref", a, unit, kind, statistic=f"mean {k}", period=f"{self.base[0]}–{self.base[1]}", **e)
                ev.add(f"{at}.{k}_recent", b, unit, kind, statistic=f"mean {k}", period=f"{self.new[0]}–{self.end}", **e)
                ev.add(f"{at}.{k}_change", b - a, "days", "change", True, statistic=f"change of the mean {k}", period=both, **e)
            for k in ("false_onset", "no_onset"):
                q = c & np.isfinite(g[k])
                ev.add(f"{at}.{k}", (g[k][q] * w[q]).sum() / w[q].sum() if w[q].sum() > 0.5 * w[c].sum() else np.nan, "%", "share", statistic=f"seasons with {k.replace('_', ' ')}", period=f"{self.new[0]}–{self.end}", denominator="seasons", **m)
            if some:
                self.onset_zones.append((z, name, analysis_months(months)))
        if not self.onset_zones:
            raise ValueError("no rainfall zone of the area has a date in enough seasons")

    def levels(self):
        ev, p = self.ev, self.p
        self.level_keys = []
        for k in LEVELS_OF:
            self.progress(f"return levels of {k}")
            path = self.files.levels(k)
            self.maps[f"levels_{k}"] = path
            with open_data(path) as f:
                g, unit = {n: p.flat(f[n]) for n in f.data_vars if n.startswith("level_")}, f["level_20"].attrs["units"]
                code = p.flat(f["exclusion"].astype("float32"))
            for place in p.main:
                i = p.i(place)
                w, out = p.W[i], code >= analysis.ARID
                open_to = p.area[i] - float(w[out].sum())
                for n in (2, 10, 20, 50):
                    for s in ("", "_low", "_high"):
                        q = stats.area_mean(g[f"level_{n}{s}"], w, open_to, self.s["min_coverage_pct"]) if open_to > 0.005 * p.area[i] else {"mean": np.nan, "coverage_pct": 0.0}
                        ev.add(f"levels.{k}.{place}.y{n}{s}", q["mean"], unit, "mean", indicator="return_levels", place=place, place_name=p.names[place], season="annual", period=f"{self.start}–{self.end}", n=self.end - self.start + 1, source=rel(path),
                               statistic=f"area mean of the {n}-year return level of {k} of single cells" + {"": "", "_low": ", lower 90 % limit", "_high": ", upper 90 % limit"}[s], eligible_coverage_pct=round(min(q["coverage_pct"], 100), 2), denominator="area with at least 100 mm of rain a year" if k.startswith("Rx") else "area of the place")
            if ev.ok(f"levels.{k}.all.y20"):
                self.level_keys.append(k)

    def month(self):
        self.progress("the month against normal")
        ev, p, month = self.ev, self.p, self.s["month"]
        y, m = int(month[:4]), int(month[5:])
        path = Path(analysis.analyze_month(month, self.s["region"])["grid_file"])
        self.files._use(path, "calculated for this report")
        self.maps["month"] = path
        with open_data(path) as f:
            g = {k: p.flat(f[k]) for k in f.data_vars}
        x = np.stack([p.flat(analysis._months_of("pr", k).sel(month=m, drop=True)) for k in range(self.base[0], y + 1)])
        ok, name, ref = np.isfinite(x).all(0), f"{MONTHS[m - 1]} {y}", f"{self.base[0]}–{self.base[1]}"
        self.month_places = []
        for place in p.main:
            i = p.i(place)
            w, at = p.W[i] * ok, f"month.{place}"
            if w.sum() < self.s["min_coverage_pct"] / 100 * p.area[i]:
                ev.withheld.append({"indicator": "month", "season": None, "place": place, "reason": "Too little of the area has data."})
                continue
            s = np.nan_to_num(x) @ w / w.sum()
            a, normal = s[-1], s[:self.base[1] - self.base[0] + 1].mean()
            e = dict(indicator="month", place=place, place_name=p.names[place], season=MONTHS[m - 1], source=rel(path), coverage_pct=round(100 * w.sum() / p.area[i], 2))
            ev.add(f"{at}.total", a, "mm", "mean", statistic="rainfall of the month", period=name, n=1, **e)
            ev.add(f"{at}.normal", normal, "mm", "mean", statistic="mean rainfall of the same month", period=ref, n=self.base[1] - self.base[0] + 1, **e)
            ev.add(f"{at}.anomaly", a - normal, "mm", "change", True, statistic="rainfall minus normal", period=name, reference=ref, **e)
            ev.add(f"{at}.pct", 100 * a / normal if normal >= 5 else np.nan, "%", "share", statistic="rainfall in percent of normal", period=name, reference=ref, denominator="mean rainfall of the same month", **e)
            ev.add(f"{at}.rank", float((s < a).sum() + 1), "rank", "mean", statistic="rank from the driest", period=f"{self.base[0]}–{y}", n=len(s), **e)
            q, full = g["spi_3"], p.W[i]
            has = full[np.isfinite(q)].sum()
            ev.add(f"{at}.dry3", 100 * full[q <= -1].sum() / has if has > 0.5 * p.area[i] else np.nan, "%", "share", statistic="area with SPI-3 of −1 or lower", period=name, denominator="area with an SPI-3 value", **e)
            if "temperature_anomaly" in g:
                t = stats.area_mean(g["temperature_anomaly"], full, p.area[i], self.s["min_coverage_pct"])["mean"]
                ev.add(f"{at}.warm", t, "degC", "change", True, statistic="mean temperature minus normal", period=name, reference=ref, **e)
            self.month_places.append(place)
        self.month_years = y - self.base[0] + 1

    def exposure(self):
        """Exposure and vulnerability figures of the user, passed on with their sources and never combined with the hazard."""
        path = exposure_file(self.s["exposure"])
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows or set(EXPOSURE) - set(rows[0]):
            raise ValueError(f"{path.name} needs rows with the columns {', '.join(EXPOSURE)}.")
        self.exposure_rows = []
        for k, q in enumerate(rows[:40]):
            if not all((q[c] or "").strip() for c in EXPOSURE):
                raise ValueError(f"{path.name}, row {k + 2}: every column needs an entry, also the source.")
            try:
                value = float(q["value"].replace(",", ""))
            except ValueError:
                raise ValueError(f"{path.name}, row {k + 2}: {q['value']!r} is not a number.") from None
            self.ev.add(f"exposure.r{k + 1}", value, q["unit"].strip(), f"given{min(len(q['value'].strip().partition('.')[2]), 6)}", indicator="exposure", statistic=q["indicator"].strip(), place=q["place"].strip(), place_name=q["place"].strip(), season="none", period=q["year"].strip(), source=q["source"].strip(), note="supplied with the request, not checked")
            self.exposure_rows.append((f"exposure.r{k + 1}", q))
        self.ev.files[f"exposure/{path.name}"] = {"sha256": quality.file_sha256(path), "used_as": "exposure and vulnerability data supplied with the request"}

    def trend_family(self):
        """All trends of area means in the report are one family of tests; a second family holds the countries of the annex."""
        self.detected, self.family = {}, {}
        for name, places in (("main", self.p.main), ("annex", self.p.annex)):
            ids = [r.id for r in self.ev.results.values() if r.id.endswith(".trend_p") and r.value is not None and r.indicator != "SPI12" and (r.place in places or name == "main" and r.place.startswith("zone"))]
            if ids:
                found = stats.detected([self.ev.v(k) for k in ids])
                self.family[name] = len(ids)
                self.detected |= {k.removesuffix("_p"): bool(q) for k, q in zip(ids, found)}

    def strength(self, id: str) -> str:
        """none = no trend detected; firm = detected, and the same sign with p below 0.05 from the later start year; weak = detected in the full period only."""
        if not self.detected.get(id):
            return "none"
        a, b, p = self.ev.v(id), self.ev.results[id + "_check"].value, self.ev.results[id + "_check_p"].value
        return "firm" if b is not None and a * b > 0 and p is not None and p < 0.05 else "weak"

    def gauges(self):
        """The stored comparison with the gauge-only GPCC data, where it covers the region of the report."""
        path = OUTPUTS / "validation" / "chirps_vs_gpcc_regions.csv"
        want = {"africa": ["Congo Basin", "Sahel"], "cod": ["Congo Basin", "Eastern DRC"], "eth": ["Ethiopia"], "zmb": ["Zambia"], "ago": ["Angola"], "mdg": ["Madagascar"],
                "sro_central": ["Congo Basin"], "sahel": ["Sahel"], "sro_west": ["Sahel"], "sro_eastern": ["Congo Basin", "Ethiopia"]}.get(self.s["region_id"], [])
        self.boxes = []
        if not path.exists() or not want or "rainfall" not in self.s["indicators"]:
            return
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        self.ev.files[rel(path)] = {"used_as": "stored comparison with GPCC v2025 (tests/compare_gpcc.py)", "input_years": "1981-2024"}
        for name in want:
            hit = [r for r in rows if r["region"].startswith(name)]
            if len(hit) != 3:
                continue
            key = "box_" + name.lower().replace(" ", "_")
            self.boxes.append((key, name, hit[0]["region"].removeprefix(name).strip()))
            for tag, r in zip(("chirps", "gpcc", "infilled"), hit):
                m = dict(indicator="rainfall", place=key, place_name=hit[0]["region"], season="annual", period="1981–2024", n=44, source=rel(path), note=r["data"])
                self.ev.add(f"gauges.{key}.{tag}", float(r["trend_1981_2024"]), "mm", "trend", True, per_decade=True, statistic="Sen's slope of the area mean", **m)
                self.ev.add(f"gauges.{key}.{tag}_p", float(r["p"]), "1", "p", statistic="p-value, Mann-Kendall test with Hamed-Rao correction (stored with two decimals)", **m)
                if tag == "gpcc":
                    self.ev.add(f"gauges.{key}.corr", float(r["correlation_with_CHIRPS"]), "1", "corr", statistic="correlation of the yearly totals of CHIRPS and GPCC", **m)


def analysis_months(months) -> str:
    return rainy_season.months_name(months).replace("-", "–")
