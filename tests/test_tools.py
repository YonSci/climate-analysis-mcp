"""Free climatology, anomaly and trend, series, two data sets, joint extremes, definitions, confidence and the search for results, on small made-up data."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate import analysis, compare, config, download, fields, gis, jobs, knowledge, maps, panels, quality, registry, variability
from test_areas import LAT, LON, world
HERE = "bbox:-29.75,28,-29.25,28.75"


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (analysis, config, quality, download, fields, knowledge): monkeypatch.setattr(m, "DATA", tmp_path / "data", raising=False)
    for m in (analysis, config, jobs, maps, compare, panels, gis, fields, knowledge): monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out", raising=False)
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "out/jobs"); (tmp_path / "out/jobs").mkdir(parents=True)
    return tmp_path


def by_hand(name, years, months, before=()):
    """Regional value of every year straight from the daily files: whole cells, weighted with the cosine of the latitude."""
    out = {}
    for y in years:
        d = [xr.open_dataarray(config.year_file(name, q)).sel(latitude=slice(-29.7, -29.3), longitude=slice(28.1, 28.7)) for q in ([y - 1, y] if before else [y])]
        x = xr.concat(d, "time"); m = x.time.dt.month
        x = x.isel(time=np.flatnonzero((m.isin([k for k in months if k not in before]) & (x.time.dt.year == y)) | (m.isin(list(before)) & (x.time.dt.year == y - 1))))
        v = x.sum("time") if name == "pr" else x.mean("time")
        out[y] = float(v.weighted(np.cos(np.deg2rad(v.latitude))).mean())
    return pd.Series(out)


def printed(path, variable) -> str:
    """The caption of the print version."""
    m = maps.make_map(path, variable, style="publication", work="Print")
    return Path(m["captions"]).read_text(encoding="utf-8") if str(m["captions"]).endswith((".txt", ".md")) else str(m["captions"])


def test_months_in_a_row_become_a_season():
    n, m = config.season_name, config.season_months
    assert n([3, 4, 5]) == "MAM" and n([5]) == "May" and n([11, 12, 1]) == "November-January" and m("November-January") == (11, 12, 1) and m("May") == (5,) and m("DJF") == (12, 1, 2)
    assert config.previous_year_months("November-January") == [11, 12] and config.previous_year_months("May") == [] and config.previous_year_months("ONDJ") == [10, 11, 12]
    for q in ([1, 3], [], [13], list(range(1, 13)), "ab"):
        with pytest.raises(ValueError, match="months must be"): n(q)
    with pytest.raises(ValueError, match="Unknown season"): m("Spring")


def test_climatology_of_free_years_and_months(data):
    world(); r = fields.compute_climatology(HERE, ["rainfall", "tmax"], [1991, 2005], months=[11, 12, 1])
    rows = {q[0]: dict(zip(r["columns"], q)) for q in r["rows"]}
    for k, v in (("rainfall", "pr"), ("tmax", "tasmax")):
        s = by_hand(v, range(1991, 2006), [11, 12, 1], [11, 12]); q = rows[k]
        assert q["mean"] == pytest.approx(s.mean(), abs=.02 + 1e-3 * s.mean()) and q["standard_deviation"] == pytest.approx(s.std(), abs=.02) and q["years"] == 15 and q["wet_or_warm_year_90pct"] == pytest.approx(s.quantile(.9), abs=.05)
    assert r["season"] == "November-January" and "needs 30" in r["notes"]["short"] and len(r["mean_of_each_month_january_to_december"]["tmax"]) == 12 and r["mean_of_each_month_january_to_december"]["tmax"][0] - r["mean_of_each_month_january_to_december"]["tmax"][6] == pytest.approx(10, abs=.1)
    m = maps.make_map(r["grid_files"]["rainfall"], "mean", work="Rains"); assert "November-January" in Path(m["map"]).name and "1991-2005" in Path(m["map"]).name
    x = fields.compute_climatology(HERE, ["Rx5day"]); assert x["rows"][0][2] == 30 and "start_year=1981" in x["notes"]["maps"] and maps.make_map(x["grid_files"]["Rx5day"], start_year=1981, end_year=2010)["map"]


def test_one_year_against_normal(data):
    world(); r = fields.compute_anomaly(HERE, 2013, ["rainfall", "tmax"], [1985, 2004]); s = by_hand("pr", range(1981, 2016), range(1, 13)) / [366 if y % 4 == 0 else 365 for y in range(1981, 2016)] * 365.25
    q = dict(zip(r["columns"], r["rows"][0])); ref = s.loc[1985:2004]
    assert q["value"] == pytest.approx(s[2013], rel=1e-3) and q["difference"] == pytest.approx(s[2013] - ref.mean(), abs=.7) and q["difference_in_sd"] == pytest.approx((s[2013] - ref.mean()) / ref.std(), abs=.06) and q["rank_from_lowest"] == f"{int((s < s[2013]).sum()) + 1} of 35"
    with xr.open_dataset(r["grid_files"]["rainfall"]) as d: assert np.allclose((100 * d.anomaly / (d.anomaly / (d.anomaly_pct / 100))).values[0], d.anomaly_pct.values[0], equal_nan=True) and d.attrs["index"] == "rainfall" and json.loads(d.attrs["settings"])["reference"] == "1985-2004"
    for v in ("anomaly", "anomaly_pct", "anomaly_sd"): m = maps.make_map(r["grid_files"]["rainfall"], v, work="One year"); assert Path(m["map"]).stat().st_size > 20000 and "2013" in Path(m["map"]).name and "rainfall" in Path(m["map"]).name
    assert "Normal is the mean of 1985–2004" in printed(r["grid_files"]["rainfall"], "anomaly_pct")
    two = panels.make_panels(panels=[{"path": fields.compute_anomaly(HERE, y, ["tmax"])["grid_files"]["tmax"], "variable": "anomaly"} for y in (2012, 2013)], work="One year"); assert two["panels"] == ["2012", "2013"]
    assert "overlap" in fields.compute_anomaly(HERE, 1990)["notes"]
    with pytest.raises(ValueError, match="needs months of 1980"): fields.compute_anomaly(HERE, 1981, season="DJF")


def test_trend_of_free_years(data):
    world(); r = fields.compute_trend(HERE, ["tmax", "rainfall"], 1995, 2015, months=[7]); q = dict(zip(r["columns"], r["rows"][0])); s = by_hand("tasmax", range(1995, 2016), [7])
    y = np.arange(1995, 2016); sen = np.median([(s.iloc[j] - s.iloc[i]) / (y[j] - y[i]) for i in range(21) for j in range(i + 1, 21)]) * 10
    assert q["trend_per_decade"] == pytest.approx(sen, abs=.002) and q["low_95"] < q["trend_per_decade"] < q["high_95"] and q["p_value"] < .001 and q["area_significant_increase_pct"] == 100 and q["years"] == "1995-2015" and "21 years" in r["notes"]["short"]
    assert r["later_start"]["tmax"] == [] and [k["years"] for k in fields.compute_trend(HERE, ["tmax"])["later_start"]["tmax"]] == ["1986-2015", "1991-2015"]                 # at least about 20 years
    with xr.open_dataset(r["grid_files"]["tmax"]) as d: assert (d.significant.values[1:3, :3] == 1).any() and d.attrs["season"] == "July"
    m = maps.make_map(r["grid_files"]["tmax"], "slope_per_decade", work="Trend"); assert "July" in Path(m["map"]).name and "1995-2015" in Path(m["map"]).name
    assert "Hamed–Rao" in printed(r["grid_files"]["tmax"], "slope_per_decade")
    x = fields.compute_trend(HERE, ["TXx"], 1990, 2015); assert x["rows"][0][3] == pytest.approx(.5, abs=.1) and maps.make_map(x["grid_files"]["TXx"], "slope_per_decade")["map"]
    full = analysis.analyze("rainfall", HERE); z = fields.compute_trend(HERE, ["rainfall"]); assert z["rows"][0][3] == pytest.approx(full["trend_per_decade"], abs=.002) and z["rows"][0][6] == full["trend_p_value"]


@pytest.mark.parametrize("f, a, text", [("plan_climatology", dict(period=[2001, 2005]), "at least 10"), ("plan_climatology", dict(period=[1975, 2005]), "not inside"), ("plan_trend", dict(start_year=2010), "at least 10"), ("plan_anomaly", dict(year=2030), "not complete"),
                                        ("plan", dict(indicators=["CDD"], season="MAM"), "full year"), ("plan", dict(season="MAM", months=[1]), "either"), ("plan", dict(indicators=["nothing"]), "Unknown indicator"), ("plan_compound", dict(event="cold"), "event must"), ("plan_compound", dict(scale=2), "scale must")])
def test_wrong_requests(data, f, a, text):
    world()
    with pytest.raises(ValueError, match=text): getattr(fields, f)(HERE, **a)


def test_series(data):
    world(); r = fields.extract_timeseries([HERE, "point:-29.6,28.1"], ["rainfall", "tmax"], "monthly", 1990, 1992, "Two places"); t = pd.read_csv(Path(r["folder"]) / r["file"], encoding="utf-8-sig", index_col="date")
    assert t.shape == (36, 4) and r["rows"] == 36 and "28 km" in r["notes"]["places"]
    one = xr.open_dataarray(config.year_file("pr", 1991)).sel(latitude=-29.625, longitude=28.125); assert t.loc["1991-03", "Point 29.6S, 28.1E | rainfall (mm)"] == pytest.approx(float(one.sel(time="1991-03").sum()), abs=.01)
    d = fields.extract_timeseries(["point:-29.6,28.1"], ["rainfall", "tmin"], "daily", 1991, 1991); t = pd.read_csv(Path(d["folder"]) / d["file"], encoding="utf-8-sig", index_col="date")
    assert len(t) == 365 and np.allclose(t.iloc[:, 0], one.values, atol=1e-3) and "do not count wet days" in d["notes"]["daily"]
    for a, text in (((["Kenya"], ["tmean"], "daily"), "no daily series"), ((["Kenya"], ["Rx5day"]), "compare_regions"), (([],), "1 to 20"), ((["Kenya"], None, "hourly"), "frequency")):
        with pytest.raises(ValueError, match=text): fields.plan_series(*a)


def make_gauges(data, factor=1.25, gauge=1):
    """A data set of 1 degree made from the rainfall of the test, 25 % wetter."""
    x = xr.concat([analysis._monthly("pr", y).rename(month="time").assign_coords(time=pd.date_range(f"{y}-01-01", periods=12, freq="MS")) for y in range(1981, 2016)], "time")
    big = x.coarsen(latitude=4, longitude=4).mean() * factor; big = big.rename(latitude="lat", longitude="lon"); n = xr.full_like(big, gauge); n[-60:] = 0
    f = fields.gpcc_file(); f.parent.mkdir(parents=True, exist_ok=True); xr.Dataset({"precip": big, "gauge": n}).to_netcdf(f)


def test_two_data_sets(data, monkeypatch):
    lat, lon = np.arange(-30.875, -28.9, .25), np.arange(27.125, 29.1, .25)
    import test_areas; monkeypatch.setattr(test_areas, "LAT", lat); monkeypatch.setattr(test_areas, "LON", lon); world()
    with pytest.raises(ValueError, match="not on this computer"): fields.compare_datasets("Lesotho")
    make_gauges(data); r = fields.compare_datasets("Lesotho"); q = r["agreement"]
    assert q["mean_difference_pct"] == pytest.approx(-20, abs=.1) and q["correlation_of_yearly_values"] == pytest.approx(1, abs=.001) and r["area_with_gauges_pct"]["1981-1990"] == 100 and r["rows"][1][2] == pytest.approx(1.25 * r["rows"][0][2], rel=.01)
    for v in ("difference", "difference_pct", "correlation"): m = maps.make_map(r["grid_file"], v, work="Two"); assert "two-data-sets" in Path(m["map"]).name
    assert "share rain gauges" in printed(r["grid_file"], "correlation")
    s = fields.compare_datasets("Lesotho", season="DJF"); assert s["years"] == "1982-2015" and s["agreement"]["mean_difference_pct"] == pytest.approx(-20, abs=.1)
    c = knowledge.confidence("Lesotho", "rainfall"); g = {k["question"]: k["grade"] for k in c["questions"]}; assert c["confidence"] in ("low", "medium") and g["Does a second data set agree?"] == "good" and g["Do rain gauges support the data?"] == "good"
    assert knowledge.confidence("Lesotho", "CDD")["confidence"] == "low" and c["questions"][-1]["grade"] == "limited"


def test_hot_and_dry_together(data):
    world(); r = fields.analyze_compound_events(HERE, "hot_dry", 3); row = {q[0]: q for q in r["rows"]}
    rain, heat = (xr.concat([(lambda x: x.resample(time="MS").sum() if v == "pr" else x.resample(time="MS").mean())(xr.open_dataarray(config.year_file(v, y)).sel(latitude=-29.625, longitude=28.125)) for y in range(1981, 2016)], "time").to_series() for v in ("pr", "tasmax"))
    old = heat.index.year <= 2010; limit = heat[old].groupby(heat[old].index.month).quantile(.9); hot = heat.values > limit.loc[heat.index.month].values
    from climate import drought
    spi = drought.monthly_spi(xr.DataArray(rain.values[:, None, None], dims=("time", "latitude", "longitude"), coords={"time": rain.index, "latitude": [-29.625], "longitude": [28.125]}), 3).values.ravel(); ok = np.isfinite(spi); both = hot & (spi <= -1) & ok
    with xr.open_dataset(r["grid_file"]) as d:
        c = d.sel(latitude=-29.625, longitude=28.125); assert float(c.share_baseline) == pytest.approx(100 * both[old].sum() / ok[old].sum(), abs=.01) and float(c.share_recent) == pytest.approx(100 * both[~old].sum() / ok[~old].sum(), abs=.01)
    assert row["hot"][2] > row["hot"][1] and row["dry"][2] < row["dry"][1] and "warming alone" in r["notes"]["reading"]
    for v in ("share_baseline", "share_change"): assert "hot-dry" in Path(maps.make_map(r["grid_file"], v, work="Joint")["map"]).name
    assert "warming alone" in printed(r["grid_file"], "share_change")
    assert fields.analyze_compound_events(HERE, "hot_wet", 1)["rows"][0][0] == "hot and wet together"


def test_definitions_are_complete():
    for k in [*registry.all_indicators(), *knowledge.facts()["formulas"]]:
        q = knowledge.definition(k); assert q["definition"] and q.get("units") and (q.get("formula") or q.get("method")), k
    q = knowledge.definition("spi-12"); assert q["id"] == "SPI12" and "gamma" in q["formula"] and any("baseline" in t for t in q["limitations"])
    with pytest.raises(ValueError, match="Unknown indicator"): knowledge.definition("happiness")
    assert set(knowledge.facts()["datasets"]) == set(analysis.DATASETS) and all(set(q["variables"]) == set(analysis.DATASETS[d]) for d, q in knowledge.facts()["datasets"].items())


def test_facts_about_a_data_set(data):
    world(); q = knowledge.dataset("chirps"); assert q["on_this_computer"]["pr"]["complete_years"] == ["1981-2015"] and "run check_data" in q["on_this_computer"]["pr"]["checks"] and q["doi"] == "10.15780/G2JQ0P" and len(q["known_problems"]) >= 3
    quality.records("pr", range(1981, 2016)); assert knowledge.dataset("chirps")["on_this_computer"]["pr"]["checks"] == "all files passed" and knowledge.dataset("era5_moisture")["on_this_computer"]["swvl"]["complete_years"] == "none"


def test_search_finds_and_describes_results(data):
    world(); a = analysis.analyze("rainfall", HERE); fields.compute_trend(HERE, ["tmax"], 1990); q = knowledge.results("rainfall"); assert q["found"] == 1 and q["kinds"] == {"variability": 1, "trend": 1} and q["results"][0]["indicator"] == "rainfall"
    assert knowledge.results(region=HERE)["found"] == 2 and knowledge.results(region="Kenya")["found"] == 0 and knowledge.results(kind="trend", indicator="TMAX")["found"] == 1
    d = knowledge.result(q["results"][0]["id"]); v = {x["variable"]: x for x in d["values"]}
    assert v["mean"]["area_mean"] == pytest.approx(a["baseline_mean"], abs=.01) and d["input_data"].startswith("unchanged") and d["file_sha256"] == quality.file_sha256(a["grid_file"]) and knowledge.result(q["results"][0]["path"])["id"] == d["id"]
    f = config.year_file("pr", 2000); x = xr.open_dataarray(f).load(); x.close(); (x * 1.01).assign_attrs(x.attrs).rename("pr").to_netcdf(f); assert knowledge.result(d["id"])["input_data"].startswith("changed")
    with pytest.raises(ValueError, match="No result has the id"): knowledge.result("0123")


def test_squares_for_gis(data):
    world(); a = analysis.analyze("rainfall", HERE); g = gis.export(a["grid_file"], "mean", formats=("geojson",), work="Cells"); j = json.loads(Path(g["geojson"]).read_text(encoding="utf-8"))
    with xr.open_dataset(a["grid_file"]) as d: x = d["mean"].load()
    assert len(j["features"]) == int(np.isfinite(x.values).sum()) and "stac" not in g
    p = j["features"][0]; (w, s), (e, n) = p["geometry"]["coordinates"][0][0], p["geometry"]["coordinates"][0][2]; assert e - w == n - s == .25 and p["properties"]["value"] == pytest.approx(float(x.sel(latitude=(s + n) / 2, longitude=(w + e) / 2)), rel=1e-4)
