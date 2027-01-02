"""Reports that describe a period (normals, recent conditions, two periods, one event), the livestock report and drought over several timescales."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
from climate.report.request import FORMS, ReportRequest, resolve

ASK = {"climate_normals": {}, "recent_conditions": dict(period=[2020, 2022]), "period_comparison": dict(period=[2013, 2022], reference=[1985, 2004]), "event": dict(dates=["2019-12-20", "2020-01-25"]), "livestock": {}, "drought": dict(indicators=["SPI12", "drought_scales"])}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from test_report import LAT, LON, make
    tmp = tmp_path_factory.mktemp("described"); rng = np.random.default_rng(8)
    def put(v, y, x, folder, units, t): f = tmp / "data/africa" / folder / f"{v}_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True); xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name=v, attrs={"units": units}, coords={"time": t, "latitude": LAT, "longitude": LON}).to_netcdf(f)
    for y in range(1981, 2023):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); n = (len(t), len(LAT), len(LON)); w = np.cos(2 * np.pi * (t.dayofyear.values - 15) / 365.25)[:, None, None]
        put("pr", y, rng.gamma(.5, 16, n) * (rng.random(n) < .4 * (1 + .9 * w)) * (1.5 if y >= 2020 else 1), "pr", "mm/day", t); tx = 27 + 7 * w + .04 * (y - 1981) + rng.normal(0, 2, n)
        put("tasmax", y, tx, "agera5/tasmax", "degC", t); put("tasmin", y, tx - 8, "agera5/tasmin", "degC", t); put("vp", y, 22 + 4 * w + rng.normal(0, 1, n), "agera5/vp", "hPa", t)
        m = xr.DataArray(tx - 4, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": LAT, "longitude": LON}).resample(time="MS").mean(); put("tas", y, m.values, "era5_monthly", "degC", m.time.values)
    with ThreadPoolExecutor(2) as pool:
        jobs = {k: pool.submit(make, tmp, region="Lesotho", template=k, formats=["html"], title=f"Test {k}", **q) for k, q in ASK.items()}
        return tmp, {k: j.result() for k, j in jobs.items()}


def read(world, kind):
    a = world[1][kind]; assert a["state"] == "ready_for_review" and not a["failed_checks"] and not a["gaps"], a
    f = Path(a["folder"]); stats = pd.read_csv(f / "statistics.csv", encoding="utf-8-sig").set_index("id"); return a, json.loads((f / "audit/report.json").read_text(encoding="utf-8")), stats


def mean_of(world, v, a, b, how="sum"):
    """The area mean of a file variable over days, straight from the daily files."""
    from climate import regions
    tmp, parts = world[0], []
    for y in range(int(a[:4]), int(b[:4]) + 1):
        with xr.open_dataarray(tmp / f"data/africa/{'pr' if v == 'pr' else 'agera5/' + v}/{v}_{y}.nc") as d: parts.append(d.sel(time=slice(a, b)).load())
    x = getattr(xr.concat(parts, "time").astype("float64"), how)("time"); w = regions.region_weights(["LSO"], x)[0].reshape(x.shape); return float((x.values * w).sum() / w.sum())


@pytest.mark.parametrize("kind", list(FORMS))
def test_describing_reports_never_claim_a_trend(world, kind):
    a, r, s = read(world, kind); text = json.dumps([b for b in r["blocks"] if b["type"] != "refs"], ensure_ascii=False).lower()
    assert not any(w in text for w in ("sen’s slope", "mann", "per decade", "trend detected", "statistically", "nan ", "none")) and not any(i.endswith((".trend", ".trend_p")) for i in s.index)
    facts = [k for k, _ in r["facts"]]; assert "Trend period" not in facts and "Recent period" not in facts
    if kind in ("recent_conditions", "period_comparison"): assert "must not be called climate change" in text
    assert a["findings"] and r["subtitle"].startswith("Lesotho, ")


def test_recent_conditions_numbers(world):
    _, r, s = read(world, "recent_conditions"); at = "period.rainfall.annual.all"
    year = {y: mean_of(world, "pr", f"{y}-01-01", f"{y}-12-31") / (366 if y % 4 == 0 else 365) * 365.25 for y in (*range(1981, 2011), 2020, 2021, 2022)}
    ref, now = np.mean([year[y] for y in range(1981, 2011)]), np.mean([year[y] for y in (2020, 2021, 2022)])
    assert s.value[f"{at}.ref"] == pytest.approx(ref, rel=1e-4) and s.value[f"{at}.now"] == pytest.approx(now, rel=1e-4) and s.value[f"{at}.diff_pct"] == pytest.approx(100 * (now / ref - 1), abs=.02) and 35 < s.value[f"{at}.diff_pct"] < 65
    assert s.value[f"{at}.above"] == 3 and s.value[f"{at}.lower"] == 100 and s.value[f"{at}.y2021"] == pytest.approx(year[2021], rel=1e-4)
    assert r["study"]["comparison"] == [2020, 2022] and any("thirty years or more" in json.dumps(b, ensure_ascii=False) for b in r["blocks"]); assert "SPI12" in set(s.indicator)
    assert not any("SPI" in q[0] and q[1] != "%" for b in r["blocks"] if b.get("id") == "key" for q in b["rows"])                    # no mean of a standardised index, which is zero by definition


def test_two_free_periods_and_their_limits(world):
    _, r, s = read(world, "period_comparison"); assert r["study"]["baseline"] == [1985, 2004] and set(s.period[[i for i in s.index if i.startswith("period.") and i.endswith(".annual.all.ref")]]) == {"1985–2004"}
    text = json.dumps(r["blocks"], ensure_ascii=False); assert "only 20 years" in text and "slow natural swings" in text


def test_normals(world):
    _, r, s = read(world, "climate_normals"); m = [mean_of(world, "pr", f"{y}-03-01", f"{y}-03-31") for y in range(1981, 2011)]
    assert s.value["normal.rainfall.m3"] == pytest.approx(np.mean(m), rel=1e-4) and s.value["normal.rainfall.m3_sd"] == pytest.approx(np.std(m, ddof=1), rel=1e-3)
    assert 31 < s.value["normal.tmax.m1"] < 36 and s.value["normal.tmin.m1"] == pytest.approx(s.value["normal.tmax.m1"] - 8, abs=.01) and r["subtitle"] == "Lesotho, 1981–2010"


def test_event_over_the_year_end(world):
    _, r, s = read(world, "event"); assert r["subtitle"] == "Lesotho, 20 December 2019 to 25 January 2020" and s.period["event.all.total"] == "20 December 2019 to 25 January 2020"
    total = {y: mean_of(world, "pr", f"{y}-12-20", f"{y + 1}-01-25") for y in range(1981, 2020)}; normal = np.mean([total[y] for y in range(1981, 2011)])
    assert s.value["event.all.total"] == pytest.approx(total[2019], rel=1e-4) and s.value["event.all.total_normal"] == pytest.approx(normal, rel=1e-4) and s.value["event.all.total_rank"] == 1 + sum(v < total[2019] for v in total.values())
    assert s.value["event.all.tmax"] == pytest.approx(mean_of(world, "tasmax", "2019-12-20", "2020-01-25", "mean"), abs=1e-3)


def test_livestock_report(world):
    _, r, s = read(world, "livestock"); t = next(b for b in r["blocks"] if b.get("id") == "species"); animals = {q[0] for q in t["rows"]}; assert animals == {"Dairy cattle", "Beef cattle", "Goats", "Sheep", "Pigs", "Poultry"}
    days = {q[2]: float(q[4]) for q in t["rows"]}; order = sorted(days, key=int); assert all(days[a] >= days[b] for a, b in zip(order, order[1:])) and days["72"] > 0
    text = json.dumps(r["blocks"], ensure_ascii=False); assert all(w in text for w in ("native tropical breeds", "camels", "not numbers of animals", "Thornton")) and "livestock" in next(b for b in r["blocks"] if b.get("id") == "sectors")["rows"][-1][0].lower()


def test_the_livestock_brief_keeps_its_warning_and_sources(world):
    from test_report import make
    a = make(world[0], region="Lesotho", template="livestock", profile="brief", formats=["html"], title="Test brief"); assert a["state"] == "ready_for_review", a
    text = next(Path(a["folder"]).glob("*.html")).read_text(encoding="utf-8"); assert all(w in text for w in ("probably too many in humid places", "Thornton", "Thom, E. C.", "Agrometeorological indicators"))


def test_drought_over_several_timescales(world):
    _, r, s = read(world, "drought"); t = next(b for b in r["blocks"] if b.get("id") == "scales"); assert [(q[0], q[1]) for q in t["rows"]] == [("SPI", "1"), ("SPI", "3"), ("SPI", "6"), ("SPI", "12"), ("SPI", "24"), ("SPEI", "3"), ("SPEI", "12")]
    assert s.value["scales.SPI12.all.recent"] == pytest.approx(s.value["drought.all.recent"]) and s.value["scales.SPI12.all.change"] == pytest.approx(s.value["scales.SPI12.all.recent"] - s.value["scales.SPI12.all.ref"])


@pytest.mark.parametrize("kw, word", [(dict(template="recent_conditions", period=[2005, 2009]), "after the baseline"), (dict(template="recent_conditions", period=[2011, 2025]), "1 to 9 years"), (dict(template="recent_conditions", period=[2024, 2027]), "not inside"),
                                      (dict(template="recent_conditions", reference=[1981, 1990]), "does not belong"), (dict(template="period_comparison", period=[2011, 2020]), "needs period and reference"), (dict(template="period_comparison", period=[2011, 2020], reference=[1990, 1992]), "at least 5"),
                                      (dict(template="period_comparison", period=[2011, 2020], reference=[2011, 2020]), "same years"), (dict(template="event"), "needs dates"), (dict(template="event", dates=["2024-05-10", "2024-04-20"]), "before the first"), (dict(template="event", dates=["2020-01-01", "2021-06-01"]), "366 days"),
                                      (dict(template="event", dates=["2024-02-30", "2024-03-02"]), "two days"), (dict(template="climate_normals", indicators=["CDD"]), "not possible"), (dict(template="recent_conditions", trend_period=[1981, 2025]), "does not belong"), (dict(template="drought", dates=["2024-01-01", "2024-02-01"]), "belongs to the template event"),
                                      (dict(template="recent_conditions", indicators=["rainfall_cv"]), "not possible")])
def test_wrong_requests_are_refused_with_the_reason(kw, word, monkeypatch):
    from climate import analysis
    monkeypatch.setattr(analysis, "years_on_disk", lambda n: list(range(1981, 2026)))
    with pytest.raises(ValueError, match=word): resolve(ReportRequest(region="Kenya", **kw))


def test_event_days_in_other_years():
    from climate import event as E
    assert E.moved(E.date(2024, 2, 29), -1) == E.date(2023, 2, 28) and E.label(E.date(2024, 4, 20), E.date(2024, 5, 10)) == "20 April to 10 May 2024" and E.label(E.date(2024, 5, 3), E.date(2024, 5, 3)) == "3 May 2024"
