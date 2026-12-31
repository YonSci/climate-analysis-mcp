"""Another baseline, free periods and decades, on small made-up data."""
import json, sys
from pathlib import Path
import numpy as np, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate import analysis, compare, config, download, gis, jobs, maps, names, other_baseline, panels, periods, quality
from test_areas import read, world
HERE, OTHER = "bbox:-29.75,28,-29.25,28.75", [1984, 2013]


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (analysis, config, quality, download): monkeypatch.setattr(m, "DATA", tmp_path / "data", raising=False)
    for m in (analysis, config, jobs, maps, compare, periods, panels, gis): monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out", raising=False)
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "out/jobs"); (tmp_path / "out/jobs").mkdir(parents=True)
    return tmp_path


def by_hand(a, b):
    """Mean of the region from the daily files: whole cells, with the area of their latitude."""
    v = [float(np.average(q.sum("time").values, weights=np.cos(np.deg2rad(q.latitude.values))[:, None] * np.ones((1, 3)))) / q.sizes["time"] * 365.25
         for q in (xr.open_dataarray(config.year_file("pr", y)).sel(latitude=slice(-29.7, -29.3), longitude=slice(28.1, 28.7)) for y in range(a, b + 1))]
    return np.mean(v)


# ------------------------------------------------------------------ baseline

def test_which_baselines_are_accepted():
    f = config.baseline_years; assert f() == f([]) == (1981, 2010) and f([1991, 2020]) == f("1991-2020") == (1991, 2020) and config.BASE_TAG == "" and config.BASELINE == ("1981-01-01", "2010-12-31")
    for q, text in (([1995, 2010], "30 years"), ([1979, 2010], "1981 or later"), ([2020, 1991], "30 years"), ([1991], "two years"), ("abc", "two years")):
        with pytest.raises(ValueError, match=text): f(q)


def test_another_baseline_has_its_own_files_and_right_values(data):
    world(); usual = analysis.analyze("rainfall", HERE); before = quality.file_sha256(usual["grid_file"])
    x = other_baseline.call(OTHER, "climate.analysis", "analyze", "rainfall", HERE); f = Path(x["grid_file"])
    assert f.name == "rainfall_annual_1981_2015_base1984-2013_hamed_rao.nc" and Path(usual["grid_file"]).name == "rainfall_annual_1981_2015_hamed_rao.nc" and quality.file_sha256(usual["grid_file"]) == before
    assert x["baseline_mean"] == pytest.approx(by_hand(*OTHER), rel=2e-3) and usual["baseline_mean"] == pytest.approx(by_hand(1981, 2010), rel=2e-3) and x["baseline_mean"] != usual["baseline_mean"]
    assert x["trend_per_decade"] == usual["trend_per_decade"] and other_baseline.baseline_of(f) == tuple(OTHER) and other_baseline.baseline_of(usual["grid_file"]) == (1981, 2010) and other_baseline.baseline_of("none.nc") is None
    spi = other_baseline.call(OTHER, "climate.analysis", "compute_index", ["SPI12"], HERE)["indices"]["SPI12"]
    with xr.open_dataset(spi["file"]) as d: s = d["SPI12"].load()
    assert abs(float(s.sel(time=slice("1984", "2013")).mean())) < .05 < abs(float(s.sel(time=slice("1981", "2010")).mean())) and spi["baseline_years_used"].startswith("1984-2013")
    m = maps.make_map(str(f), "mean", work="Two baselines"); assert "1984-2013" in Path(m["map"]).name and Path(m["map"]).name.endswith("_base1984-2013.png") and Path(m["map"]).stat().st_size > 20000
    with pytest.raises(ValueError, match="same baseline; there are 1981-2010 and 1984-2013"): panels.make_panels(panels=[{"path": q, "variable": "mean"} for q in (usual["grid_file"], str(f))])
    with pytest.raises(ValueError, match="not in this file"): maps.make_map(str(f), "nothing")                         # the reason comes back from the other process


def test_a_job_gets_its_baseline_and_no_other(data, monkeypatch):
    seen = {}; monkeypatch.setattr(jobs.subprocess, "Popen", lambda *a, **k: seen.update(k["env"]))
    j = jobs.start("analyze_variability", {"variable": "rainfall", "baseline": OTHER}); assert seen["CLIMATE_MCP_BASELINE"] == "1984-2013"
    jobs._run(j["job_id"]); q = jobs.status(j["job_id"]); assert q["state"] == "failed" and "another baseline" in q["error"]               # this process has the usual one
    jobs.start("analyze_variability", {"variable": "tmax"}); assert seen["CLIMATE_MCP_BASELINE"] == "1981-2010"
    monkeypatch.setattr(jobs, "BASE", (1991, 2020)); assert "Only 5 years follow" in jobs.about_baseline(2025)["baseline_note"] and "Only 1 year follows" in jobs.about_baseline(2021)["baseline_note"] and "No year" in jobs.about_baseline(2020)["baseline_note"] and "baseline_note" not in jobs.about_baseline(2030)


def test_reports_say_which_baselines_they_can_use():
    ask = lambda b, **k: other_baseline.call(b, "climate.report.request", "check", {"region": "Kenya", "baseline": b, "trend_period": [b[0], 2025], **k})
    ask([1984, 2013])
    with pytest.raises(ValueError, match="ends in 2015 or earlier"): ask([1991, 2020])
    with pytest.raises(ValueError, match="begins before 1985"): ask([1986, 2015])


# ------------------------------------------------------------------ periods

def test_decades_and_wrong_periods(data):
    assert periods.decades(1981, 2025) == [(1981, 1990), (1991, 2000), (2001, 2010), (2011, 2020), (2021, 2025)] and periods.decades(1981, 2023)[-1] == (2011, 2020)
    world()
    for kw, text in ((dict(periods=[[2014, 2015]]), "at least 5"), (dict(periods=[[1990, 2020]]), "1981-2015"), (dict(reference=[1981, 1985]), "at least 10"), (dict(periods=[[1981]]), "two years"), (dict(periods=[[1981, 1986 + k] for k in range(10)]), "too many")):
        with pytest.raises(ValueError, match=text): periods.plan(HERE, **kw)


def test_periods_against_a_free_reference(data):
    world(); r = periods.compare_periods(HERE, ["rainfall", "tmax", "Rx5day"], [[1981, 1990], [1991, 2000], [2011, 2015]], [1991, 2005], work="Free periods"); folder = Path(r["folder"])
    rows = {(q["indicator"], q["period"]): q for q in read(folder, "periods")}; assert folder.name == f"{names.today()}_Free-periods" and len(rows) == 9 and r["reference"] == "1991-2005"
    for a, b in ((1981, 1990), (1991, 2000), (2011, 2015)):
        q = rows["rainfall", f"{a}-{b}"]; assert float(q["mean"]) == pytest.approx(by_hand(a, b), rel=2e-3) and float(q["difference"]) == pytest.approx(by_hand(a, b) - by_hand(1991, 2005), abs=1.5)
    assert rows["rainfall", "1981-1990"]["note"] == "" and "shares years" in rows["rainfall", "1991-2000"]["note"] and rows["rainfall", "2011-2015"]["note"] == "short: 5 years" and rows["tmax", "2011-2015"]["difference_pct"] == ""
    assert float(rows["tmax", "2011-2015"]["difference"]) == pytest.approx(.75, abs=.15)                              # 0.5 degC per decade, 15 years between the middles
    files = r["files"]; assert len(files["charts"]) == len(files["maps"]) == 3 == len(set(files["maps"])) and all((folder / f).stat().st_size > 20000 for f in files["charts"] + files["maps"]) and any("tmax_annual_change" in f for f in files["maps"])
    with xr.open_dataset(files["grids"][0]) as d: assert d.attrs["baseline"] == "1991-2005" and d["change"].attrs["period"] == "1981-1990_vs_1991-2005" and float(d["change"].mean()) == pytest.approx(float(rows["rainfall", "1981-1990"]["difference"]), rel=.05)
    assert "not tested" in r["notes"]["differences"] and json.loads(next(folder.glob("*_about.json")).read_text(encoding="utf-8"))["input_years"] == "1981-2015"


def test_a_place_has_no_maps_and_a_season_over_the_year_end_its_own_years(data):
    world(); r = periods.compare_periods("point:-29.6,28.1", ["rainfall"], None, None, "DJF"); q = {k[2]: k for k in r["rows"]}
    assert r["files"]["maps"] == [] and q["1981-1990"][3] == 9 and "short" in q["1981-1990"][-1] and list(q) == ["1981-1990", "1991-2000", "2001-2010", "2011-2015"]
