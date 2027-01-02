"""End to end: a real stdio client drives the server on synthetic data over Lesotho."""
import asyncio, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
LAT, LON = np.arange(-30.875, -28, .25), np.arange(26.875, 30, .25)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("mcp"); rng = np.random.default_rng(1)
    for y in range(1981, 2016):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); shape = (len(t), len(LAT), len(LON)); doy = t.dayofyear.values[:, None, None]
        tx = 24 + 7 * np.cos(2 * np.pi * doy / 365.25) + 0.05 * (y - 1981) + rng.normal(0, 2, shape)
        d = {"pr": rng.gamma(0.4, 6, shape) * (rng.random(shape) < 0.4), "tasmax": tx, "tasmin": tx - 12}
        for v, x in d.items():
            f = tmp / "data/africa" / (v if v == "pr" else f"agera5/{v}") / f"{v}_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True)
            xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name=v, attrs={"units": "mm/day" if v == "pr" else "degC"},
                         coords={"time": t, "latitude": LAT, "longitude": LON}).to_netcdf(f)
        f = tmp / f"data/africa/era5_monthly/tas_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True)
        m = xr.DataArray((tx - 6).astype("float32"), dims=("time", "latitude", "longitude"), name="tas", coords={"time": t, "latitude": LAT, "longitude": LON})
        m.resample(time="MS").mean().assign_attrs(units="degC").to_netcdf(f)
    return {**os.environ, "CLIMATE_MCP_DATA": str(tmp / "data"), "CLIMATE_MCP_OUTPUTS": str(tmp / "out")}


def session(env, body):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        async with stdio_client(StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")], env=env, cwd=str(Path.home()))) as (r, w):
            async with ClientSession(r, w) as s:
                await s.initialize()

                async def call(name, ok=True, **a):
                    x = await s.call_tool(name, a); text = x.content[0].text
                    assert bool(getattr(x, "is_error", getattr(x, "isError", False))) != ok, text
                    assert len(text) < 8000, "answers must stay small"
                    return json.loads(text) if ok else text

                async def job(name, **a):
                    j = await call(name, **a); t = time.time()
                    while j["state"] == "running":
                        assert time.time() - t < 400; await asyncio.sleep(1); j = await call("job_status", job_id=j["job_id"])
                    assert j["state"] == "finished", j
                    return j["result"]
                await body(s, call, job)
    asyncio.run(go())


def test_server(env):
    async def body(s, call, job):
        assert {t.name for t in (await s.list_tools()).tools} == {"list_available", "download_data", "check_data", "compute_index",
                                                                 "analyze_variability", "analyze_drought", "analyze_rainy_season", "make_map", "job_status", "cancel_job", "generate_report", "validate_report",
                                                                 "list_indicators", "analyze_onset", "analyze_return_levels", "analyze_month", "make_map_panels", "export_gis", "get_report_evidence", "add_interpretation", "add_area", "compare_regions", "compare_periods", "list_risk_domains", "assess_risk",
                                                                 "get_indicator_definition", "get_dataset_metadata", "assess_data_confidence", "query_results", "compute_climatology", "compute_anomaly", "compute_trend",
                                                                 "extract_timeseries", "compare_datasets", "analyze_compound_events", "list_areas", "analyze_vegetation", "analyze_projection", "validate_with_stations"}
        k = await call("list_indicators"); assert k["categories"]["livestock_heat"]["THI79"] and not any("CDD" in q for q in k["not_ready"].values())
        a = await call("list_available"); assert "CDD" in a["indices"]["persistence"] and {k: v for k, v in a["default_end_year"].items() if v} == {"chirps": 2015, "agera5": 2015, "era5_monthly": 2015}
        assert a["datasets"]["chirps"]["pr"] == ["1981-2015"]
        assert (await call("check_data", dataset="chirps", start_year=1981, end_year=2015))["passed"]
        c = await call("check_data", dataset="agera5", start_year=2014, end_year=2016)
        assert not c["passed"] and "2016" in c["problems"][0]
        v = await job("analyze_variability", variable="tmax", region="Lesotho", end_year=2015)
        assert v["trend_per_decade"] == pytest.approx(0.5, abs=0.1) and v["trend_p_value"] < 0.01 and v["area_significant_increase_pct"] > 90
        m = await call("make_map", path=v["grid_file"], variable="slope_per_decade", work="Heat in Lesotho"); assert Path(m["map"]).stat().st_size > 20000 and m["folder"].endswith("_Heat-in-Lesotho")
        assert (await call("check_data", dataset="era5_monthly", start_year=1981, end_year=2015))["passed"]
        u = await job("analyze_onset", region="Lesotho", dates="usual"); assert u["period"] == "1981-2010" and "sowing" in u["caution"] and Path(u["grid_file"]).name.startswith("usual_seasons")
        n = await job("analyze_variability", variable="tmean", region="Lesotho")        # the same series 6 degC lower, from monthly means
        assert n["baseline_mean"] == pytest.approx(v["baseline_mean"] - 6, abs=0.02) and n["trend_per_decade"] == pytest.approx(v["trend_per_decade"], abs=0.005)
        assert "ERA5 monthly" in n["provenance"]["source"]; await call("make_map", path=n["grid_file"], variable="mean")
        x = await job("compute_index", indices=["SPI12", "CDD", "TXx"], region="LSO", end_year=2015, rainfall_year_start=7, wet_months=[11, 12, 1, 2, 3])
        assert abs(x["indices"]["SPI12"]["baseline_mean"]) < 0.15 and x["indices"]["CDD"]["years"] == "1982-2015"
        await call("make_map", path=x["indices"]["SPI12"]["file"], start_year=2011, end_year=2015)
        # no end year: the last year on disk, not the last calendar year; every file says where it came from
        d = await job("analyze_drought", region="LSO", start_year=2006); assert d["years"] == "2006-2015"; assert 0 <= d["area_means"]["pct_months_le_1"] < 60
        e = __import__("pandas").read_csv(d["area_in_drought"]["monthly_file"], index_col=0); last = d["area_in_drought"]["latest_month"]
        assert len(e) == 35 * 12 and e.index[-1] == last["month"] == "2015-12" and last["pct_area_le_1"] == pytest.approx(e.iloc[-1]["pct_area_le_1"], abs=.06)
        assert d["area_in_drought"]["largest"]["pct_area_le_1"] == pytest.approx(e.loc["2006-01":, "pct_area_le_1"].max(), abs=.06)
        q = await job("analyze_drought", region="LSO", start_year=2006, scale=3, month=2); assert q["index"] == "SPI-3" and q["one_month"]["months"] == "December-February" and "SPI3_monthly" in q["grid_file"]
        await call("make_map", path=q["one_month"]["file"], start_year=2010, end_year=2010); await call("make_map", path=q["grid_file"], variable="latest")
        assert "month" in await call("analyze_drought", ok=False, region="LSO", month=13) and "not a result a report" in await call("generate_report", ok=False, mode="existing", results=[q["one_month"]["file"]])
        z = await job("analyze_rainy_season", region="LSO"); assert list(z["zones"]) == ["Southern Africa"] and z["zones"]["Southern Africa"]["months"] == "Nov-Mar"
        await call("make_map", path=z["grid_file"], variable="longest")
        for f in (v["grid_file"], x["indices"]["TXx"]["file"], x["indices"]["SPI12"]["file"], d["grid_file"], z["grid_file"], z["yearly_file"]):
            with xr.open_dataset(f) as g:
                assert {"source", "input_years", "input_files_written", "settings", "signature", "tool", "libraries", "created"} <= set(g.attrs), f
                assert ("AgERA5" if "tmax" in f or "TXx" in f else "CHIRPS") in g.attrs["source"] and g.attrs["input_years"] == "1981-2015"
        # the tools for free years and months, facts and search
        k = await job("compute_climatology", region="LSO", indicators=["rainfall", "tmax"], period=[1991, 2015], months=[11, 12, 1]); assert [q[0] for q in k["rows"]] == ["rainfall", "tmax"]
        k = await job("compute_trend", region="LSO", indicators=["tmax"], start_year=1985); assert k["rows"][0][2] == "1985-2015" and k["rows"][0][3] == pytest.approx(0.5, abs=.15)
        await call("make_map", path=k["grid_files"]["tmax"], variable="slope_per_decade")
        k = await job("compute_anomaly", region="LSO", year=2015, indicators=["tmax"]); assert k["year"] == 2015
        k = await job("extract_timeseries", region_list=["LSO"], indicators=["rainfall"]); assert k["rows"] == 35 * 12
        k = await job("analyze_compound_events", region="LSO"); assert k["event"] == "hot_dry"
        k = await job("compare_datasets", region="LSO", indicator="tmean"); assert [q[0] for q in k["rows"]][0] == "ERA5"
        k = await call("query_results", kind="trend"); assert k["found"] == 1 and k["results"][0]["years"] == "1985-2015"
        assert (await call("query_results", result=k["results"][0]["id"])); await call("get_indicator_definition", indicator="CDD"); await call("get_dataset_metadata", dataset="chirps")
        assert "wet_months" in await call("compute_index", ok=False, indices=["CDD"], region="LSO", end_year=2015, wet_months=[])
        assert "not running" in await call("cancel_job", ok=False, job_id=(await call("job_status"))["jobs"][0]["job_id"])
        assert "Unknown region" in await call("compute_index", ok=False, indices=["CDD"], region="Atlantis", end_year=2015)
        assert "download_data" in await call("compute_index", ok=False, indices=["CDD"], region="Lesotho", end_year=2020)
        assert "not published" in await call("download_data", ok=False, dataset="chirps", start_year=2020, end_year=2099)
        assert "No such result" in await call("make_map", ok=False, path=str(ROOT / "server.py"))
        assert "Unknown job" in await call("job_status", ok=False, job_id="nope"); assert "Unknown report" in await call("get_report_evidence", ok=False, report_id="nope"); assert "Unknown report" in await call("add_interpretation", ok=False, report_id="nope", paragraphs=[["x"]])
    session(env, body)


def test_yearly_matches_daily_definition(env, monkeypatch):
    from climate import analysis, config, quality, variability
    d = Path(env["CLIMATE_MCP_DATA"])
    monkeypatch.setattr(analysis, "DATA", d); monkeypatch.setattr(config, "DATA", d); monkeypatch.setattr(quality, "DATA", d)
    daily = xr.concat([xr.open_dataarray(d / f"africa/pr/pr_{y}.nc").load() for y in range(1981, 1986)], "time").astype("float64")
    for season, start in (("annual", 1), ("annual", 7), ("MAM", 1), ("DJF", 1)):
        a = analysis.yearly("pr", season, 1981, 1985, start); b = variability.period_values(daily, season, season_start=start)
        assert list(a.year.values) == list(b.year.values); np.testing.assert_allclose(a.values, b.values, rtol=1e-4)
