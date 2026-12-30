"""Climate risk evidence for a domain: hazard, exposure, vulnerability and, only on request, a relative risk ranking. The four are never mixed up.

Hazard = share of recent years that were events (P) x their mean severity (S), from the place's own past. Risk = 100 x P x S x E x V.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from . import analysis, compare, indices, names, regions
from .config import BASE_TAG, DATA, OUTPUTS

COLUMNS = ("component", "place", "indicator", "value", "unit", "year", "source", "higher_means")
LEAST = 5                       # regions with all parts, below this a ranking says nothing
LEAST_YEARS = 10
MOST_YEARS_APART = 5            # figures of one indicator for different places
MEANING = {"hazard": "climate conditions that can do harm, compared with the past of the same place",
           "exposure": "people, land or assets that are where the hazard happens", "vulnerability": "how easily they are harmed, and how little they can cope",
           "risk": "all three together; none of them alone is a risk"}


@lru_cache(1)
def registry() -> dict:
    d = yaml.safe_load((Path(__file__).parent / "risk_domains.yaml").read_text(encoding="utf-8"))
    for k, v in d.items():
        if isinstance(v, dict):
            for h, ind in v["hazards"].items():
                if bad := [i for i in ind if i not in indices.INDICES] + [w for w in ind.values() if w not in ("high", "low")]:
                    raise ValueError(f"risk_domains.yaml, {k}, {h}: {bad}")
    return d


def domains() -> list[str]:
    return [k for k, v in registry().items() if isinstance(v, dict)]


def catalogue() -> dict:
    return {"meaning": MEANING, "domains": {k: {**registry()[k]} for k in domains()}, "data_file": f"a CSV file in {DATA / 'exposure'} with the columns {', '.join(COLUMNS)}",
            "columns": {"component": "exposure or vulnerability", "higher_means": "more or less risk with a higher value; exposure always more"}}


# ------------------------------------------------------------------ hazard

def scores(values, base, direction) -> np.ndarray:
    """0 to 1 for every year: 0 at or on the harmless side of the middle of the reference years, 1 from their 90th percentile on (10th for 'low')."""
    v, b = np.asarray(values, float), np.asarray(base, float)
    b = b[np.isfinite(b)]
    # share of reference years below the value, a tie counts half: a place where the index is always 0 stays in the middle
    p = 100 * ((b[None] < v[:, None]).sum(1) + 0.5 * (b[None] == v[:, None]).sum(1)) / len(b)
    s = np.clip(((p if direction == "high" else 100 - p) - 50) / 40, 0, 1)
    return np.where(np.isfinite(v), s, np.nan)


def frequency_severity(s, limit) -> tuple[float, float]:
    s = np.asarray(s, float)
    s = s[np.isfinite(s)]
    hit = s >= limit - 1e-9
    return float(hit.mean()) if len(s) else np.nan, float(s[hit].mean()) if hit.any() else 0.0


def _hazards(domain, places, start, end, base, tell) -> tuple[list, dict]:
    """Yearly scores of every hazard and region."""
    yearly, rows, d = {}, [], registry()[domain]["hazards"]
    todo = list(dict.fromkeys(k for q in d.values() for k in q))
    series = {}
    for n, k in enumerate(todo):
        for region, rid, label, iso in places:
            s, cover = compare._mean(_drop_first(compare._index_field(k, region, rid, iso, start, end)), iso)
            if s is not None and cover >= compare.MIN_COVERAGE:
                series[k, rid] = s
        tell(n + 1, len(todo) + 1)
    for h, ind in d.items():
        for region, rid, label, iso in places:
            if any((k, rid) not in series for k in ind):
                rows.append({"region": label, "hazard": h, "indicators": " and ".join(ind), "note": "no values for enough of the area"})
                continue
            years = sorted(set.intersection(*[set(series[k, rid].year.values.tolist()) for k in ind]))
            parts = [scores(series[k, rid].sel(year=years).values, series[k, rid].sel(year=slice(*base)).values, w) for k, w in ind.items()]
            s = np.mean(parts, 0)
            yearly[h, rid] = dict(zip(years, s))
            now, then = (np.array([v for y, v in yearly[h, rid].items() if a <= y <= b]) for a, b in ((base[1] + 1, end), base))
            p, q = frequency_severity(now, registry()["event"])
            p0, q0 = frequency_severity(then, registry()["event"])
            rows.append({"region": label, "hazard": h, "indicators": " and ".join(ind), "event_years": int(round(p * len(now))), "years": len(now), "frequency": round(p, 3), "severity": round(q, 3), "hazard_score": round(p * q, 3),
                         "reference_frequency": round(p0, 3), "reference_score": round(p0 * q0, 3), "note": ""})
    return rows, yearly


def _drop_first(x):
    return x.isel(year=slice(1, None)) if np.isnan(x.values[0]).all() else x


# ------------------------------------------------------------------ exposure and vulnerability

def read_data(name: str, places) -> list[dict]:
    """The rows of data/exposure/NAME.csv for the regions of the request, checked. Any doubt is an error: these figures are not produced here."""
    if not name or Path(name).name != name or not names.slug(name):
        raise ValueError("data is the name of a file in data/exposure/, without folder and ending.")
    f = DATA / "exposure" / f"{name.removesuffix('.csv')}.csv"
    if not f.is_file():
        raise ValueError(f"There is no file {f}. Without data, assess_risk writes an empty form with the right columns.")
    with open(f, encoding="utf-8-sig", newline="") as h:
        raw = list(csv.DictReader(h))
    if not raw or set(COLUMNS) - set(raw[0]):
        raise ValueError(f"{f.name} needs rows with the columns {', '.join(COLUMNS)}.")
    known, out, seen = {p[1]: p[2] for p in places}, [], {}
    for n, q in enumerate(raw, 2):
        q = {c: (q[c] or "").strip() for c in COLUMNS}
        at = f"{f.name}, line {n}"
        if not any(q.values()):
            continue
        if q["component"] and q["component"] not in ("exposure", "vulnerability"):
            raise ValueError(f"{at}: component must be exposure or vulnerability. The hazard is calculated here.")
        if empty := [c for c in COLUMNS if not q[c] and not (c == "higher_means" and q["component"] == "exposure")]:
            raise ValueError(f"{at}: {', '.join(empty)} is empty. Every figure needs its unit, year and source.")
        try:
            value, year = float(q["value"]), int(q["year"])
        except ValueError:
            raise ValueError(f"{at}: value must be a number without separators, and year a whole year.") from None
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{at}: value must be zero or more.")
        if not 1950 <= year <= 2100:
            raise ValueError(f"{at}: year {year} is not plausible.")
        if q["unit"] == "%" and value > 100:
            raise ValueError(f"{at}: a share can not be more than 100 %.")
        q["higher_means"] = q["higher_means"] or "more"
        if q["higher_means"] not in ("more", "less") or q["component"] == "exposure" and q["higher_means"] == "less":
            raise ValueError(f"{at}: higher_means must be more or less (risk); a higher exposure always means more.")
        try:
            rid = regions.resolve(q["place"])[0]
        except ValueError as e:
            raise ValueError(f"{at}: {e}") from None
        if rid not in known:
            continue
        key = q["component"], q["indicator"]
        same = seen.setdefault(key, {"unit": q["unit"], "higher_means": q["higher_means"], "years": {}})
        if (same["unit"], same["higher_means"]) != (q["unit"], q["higher_means"]):
            raise ValueError(f"{at}: {q['indicator']} has another unit or direction than in the lines before.")
        if rid in same["years"]:
            raise ValueError(f"{at}: {q['indicator']} is given twice for {known[rid]}.")
        same["years"][rid] = year
        out.append({**q, "value": value, "year": year, "place": known[rid], "rid": rid})
    if not out:
        raise ValueError(f"{f.name} has no figures for the regions of this request.")
    return out


def warnings_of(rows, places) -> list[str]:
    out = []
    for c, k in dict.fromkeys((q["component"], q["indicator"]) for q in rows):
        mine = [q for q in rows if (q["component"], q["indicator"]) == (c, k)]
        years = [q["year"] for q in mine]
        if max(years) - min(years) > MOST_YEARS_APART:
            out.append(f"{k}: the years {min(years)} to {max(years)} are far apart, so the places may not be comparable.")
        if len({q["source"] for q in mine}) > 1:
            out.append(f"{k}: the figures come from different sources, so the definitions may differ.")
        if lost := [p[2] for p in places if p[1] not in {q["rid"] for q in mine}]:
            out.append(f"{k}: no figure for {', '.join(lost[:5])}.")
    return out


# ------------------------------------------------------------------ relative risk

def _unit_values(rows, rids) -> np.ndarray:
    """0 to 1: a share as it is, anything else divided by the largest value. No place gets zero only because it is the lowest."""
    v = np.array([next(q["value"] for q in rows if q["rid"] == r) for r in rids])
    top = 100 if rows[0]["unit"] == "%" else v.max()
    v = v / top if top > 0 else v * 0
    return 1 - v if rows[0]["higher_means"] == "less" else v


def ranks(x) -> np.ndarray:
    """1 = highest. Equal values share a rank."""
    x = np.round(np.asarray(x, float), 12)
    return 1 + (x[None] > x[:, None]).sum(1)


def combine(yearly, hazards, rows, places, first, last) -> tuple[list[dict], list[str]]:
    """A relative score and rank for every hazard and exposure indicator, with the ranks that other reasonable choices would give."""
    label, out, notes = {p[1]: p[2] for p in places}, [], []
    of = lambda c: {k: [q for q in rows if (q["component"], q["indicator"]) == (c, k)] for k in dict.fromkeys(q["indicator"] for q in rows if q["component"] == c)}
    exposure, weak = of("exposure"), of("vulnerability")
    if not exposure or not weak:
        raise ValueError(f"A risk needs exposure and vulnerability. The file has no {'exposure' if not exposure else 'vulnerability'} figures for these regions.")
    for h in hazards:
        for e, mine in exposure.items():
            rids = [p[1] for p in places if (h, p[1]) in yearly and all(any(q["rid"] == p[1] for q in x) for x in [mine, *weak.values()])]
            if len(rids) < LEAST:
                notes.append(f"{h}, {e}: only {len(rids)} regions have all three parts. A ranking needs at least {LEAST}.")
                continue
            E, V = _unit_values(mine, rids), np.array([_unit_values(x, rids) for x in weak.values()])
            H = lambda limit: np.array([np.prod(frequency_severity([s for y, s in yearly[h, r].items() if first <= y <= last], limit)) for r in rids])
            limit = registry()["event"]
            R = 100 * H(limit) * E * V.mean(0)
            other = {"event limit 0.5": H(0.5) * E * V.mean(0), "event limit 0.7": H(0.7) * E * V.mean(0)}
            if len(weak) > 1:
                other |= {f"without {k}": H(limit) * E * np.delete(V, i, 0).mean(0) for i, k in enumerate(weak)}
            all_ranks = np.array([ranks(R), *(ranks(x) for x in other.values())])
            p, s = zip(*(frequency_severity([v for y, v in yearly[h, r].items() if first <= y <= last], limit) for r in rids))
            for i, r in enumerate(rids):
                out.append({"region": label[r], "hazard": h, "exposure_indicator": e, "frequency": round(p[i], 3), "severity": round(s[i], 3), "exposure": round(E[i], 3), "vulnerability": round(V.mean(0)[i], 3),
                            "relative_score": round(R[i], 2), "rank": int(all_ranks[0, i]), "rank_lowest": int(all_ranks[:, i].min()), "rank_highest": int(all_ranks[:, i].max()), "regions": len(rids)})
            if (moved := (np.ptp(all_ranks, 0) > 1).sum()):
                notes.append(f"{h}, {e}: the rank of {moved} of {len(rids)} regions moves by more than one place with other choices ({', '.join(other)}).")
    return out, notes


# ------------------------------------------------------------------ the request

def plan(domain, region_list, data=None, combine_parts=False, start_year=1981, end_year=None) -> dict:
    if domain not in domains():
        raise ValueError(f"Unknown domain {domain!r}. Use one of {', '.join(domains())}.")
    ind = list(dict.fromkeys(k for q in registry()[domain]["hazards"].values() for k in q))
    ask = compare.plan(region_list, ind, "annual", start_year, end_year)
    if ask["end_year"] - ask["baseline"][1] < LEAST_YEARS:
        raise ValueError(f"The years after {ask['baseline'][1]} must be at least {LEAST_YEARS} to say how often events happen.")
    if combine_parts and not data:
        raise ValueError("A risk can not be calculated from the hazard alone. Give data with exposure and vulnerability.")
    if data:
        ask["rows"] = read_data(data, ask["places"])
        if combine_parts and (n := len(ask["places"])) < LEAST:
            raise ValueError(f"A relative ranking needs at least {LEAST} regions; there are {n}.")
        if combine_parts and (gone := {"exposure", "vulnerability"} - {q["component"] for q in ask["rows"]}):
            raise ValueError(f"A risk needs exposure and vulnerability. The file has no {' and no '.join(sorted(gone))} figures for these regions.")
    return ask


def assess_risk(domain, region_list, data=None, combine_parts=False, start_year=1981, end_year=None, work=None, progress=None) -> dict:
    """See the tool of the same name in server.py."""
    ask = plan(domain, region_list, data, combine_parts, start_year, end_year)
    d, places, base, end, rows = registry()[domain], ask["places"], ask["baseline"], ask["end_year"], ask.get("rows", [])
    tell = progress or (lambda *a: None)
    folder = OUTPUTS / "risk" / (names.work_folder(work, f"{d['name']} {places[0][2] if len(places) == 1 else f'{len(places)} regions'}", "risk") + BASE_TAG)
    hazard, yearly = _hazards(domain, places, start_year, end, base, tell)
    folder.mkdir(parents=True, exist_ok=True)
    path = lambda what: folder / f"{names.today()}_{folder.name[11:]}_{names.slug(domain)}_{what}"
    files, notes = {"hazard": path("1-hazard.csv"), "hazard_years": path("1-hazard-by-year.csv")}, []
    head = ["region", "hazard", "indicators", "event_years", "years", "frequency", "severity", "hazard_score", "reference_frequency", "reference_score", "note"]
    compare._csv(files["hazard"], head, hazard)
    label = {p[1]: p[2] for p in places}
    compare._csv(files["hazard_years"], ["region", "hazard", "year", "score"], [{"region": label[r], "hazard": h, "year": y, "score": round(float(v), 3)} for (h, r), q in yearly.items() for y, v in q.items()])
    has = {q["component"] for q in rows}
    for n, c in ((2, "exposure"), (3, "vulnerability")):
        if c in has:
            files[c] = path(f"{n}-{c}.csv")
            compare._csv(files[c], list(COLUMNS), [{k: q[k] for k in COLUMNS} for q in rows if q["component"] == c])
    notes += warnings_of(rows, places)
    result = []
    if combine_parts:
        result, more = combine(yearly, d["hazards"], rows, places, base[1] + 1, end)
        notes += more
        if result:
            files["relative_risk"] = path("4-relative-risk.csv")
            compare._csv(files["relative_risk"], list(result[0]), result)
    if has != {"exposure", "vulnerability"}:
        files["form"] = path("form-to-fill.csv")
        compare._csv(files["form"], list(COLUMNS), [{"component": c, "place": p[2] if not regions.is_shape(p[3]) else p[0], "indicator": q["indicator"], "unit": q["unit"], "higher_means": q.get("higher_means", "more")}
                                                    for c in ("exposure", "vulnerability") if c not in has for q in d[c] for p in places])
    level = "relative risk ranking" if result else "hazard, exposure and vulnerability side by side, not combined" if len(has) == 2 else f"hazard and {has.pop()}" if has else "hazard only"
    say = {"scope": f"This is {level}. " + ("The score orders these regions only. It is not a probability, not a loss, and not checked against recorded impacts." if result else "It is not a risk assessment: risk needs hazard, exposure and vulnerability together."),
           "hazard": f"An event is a year whose score is {registry()['event']} or more on a scale from 0 (normal for {base[0]}-{base[1]} at the same place) to 1 (all its indicators in their most extreme tenth). Compare the hazard score with the reference score, the same measure for {base[0]}-{base[1]}. It shows how unusual {base[1] + 1}-{end} was for each place, not which place has the harsher climate. It uses the mean of each region, which hides local extremes in large countries.",
           "also_needed": d["also_needed"], **({"supplied_data": "Exposure and vulnerability come from the named sources. Format, units, years and completeness were checked, not whether the figures are right."} if rows else {})}
    used = sorted({v for q in d["hazards"].values() for k in q for v in indices.required_variables([k])})
    about = {"domain": d, "event_limit": registry()["event"], "definitions_version": registry()["version"], "level": level, "notes": say, "warnings": notes, "meaning": MEANING,
             "formula": "relative score = 100 x frequency x severity x exposure x vulnerability; shares as they are, other figures divided by the largest; vulnerability is the mean of its indicators" if result else None,
             **({"data_sha256": analysis.quality.file_sha256(DATA / "exposure" / f"{data.removesuffix('.csv')}.csv")} if data else {}),
             **analysis.provenance(used, start_year, end, analysis="risk evidence", domain=domain, regions=[p[1] for p in places])}
    path("about.json").write_text(json.dumps(about, indent=1, ensure_ascii=False), encoding="utf-8")
    tell(1, 1)
    short = ["region", "hazard", "event_years", "years", "hazard_score", "reference_score"]
    return {"domain": d["name"], "level": level, "folder": str(folder), "files": {k: v.name for k, v in files.items()}, "hazard_columns": short, "hazard": [[q.get(c) for c in short] for q in hazard[:40]],
            **({"risk_columns": ["region", "hazard", "exposure_indicator", "relative_score", "rank", "rank_lowest", "rank_highest"], "relative_risk": [[q[c] for c in ("region", "hazard", "exposure_indicator", "relative_score", "rank", "rank_lowest", "rank_highest")] for q in sorted(result, key=lambda q: (q["hazard"], q["exposure_indicator"], q["rank"]))[:40]]} if result else {}),
            "notes": say, **({"warnings": notes[:10]} if notes else {}),
            **({"next": f"Fill in the form, save it as a CSV file in {DATA / 'exposure'} and give its name as data."} if "form" in files else {})}
