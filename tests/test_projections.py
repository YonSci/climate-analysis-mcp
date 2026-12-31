"""Projected change from one model, with made-up daily files: the joined record, the 56.7 degC rule and its traces in every result."""
import json
import numpy as np, pandas as pd, pytest, xarray as xr

from climate import analysis, captions, cmip6, config, indices, maps, projections as P, regions

LAT, LON = np.array([10.125, 10.375]), np.array([20.125, 20.375, 20.625])
MODEL = "MRI-ESM2-0"


def daily(name, scenario, year):
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31"); g = np.random.default_rng(year * 7 + len(name)); n = (len(t), 2, 3)
    season = np.sin(2 * np.pi * (t.dayofyear.values - 60) / 365.25)[:, None, None]
    if name == "pr": x = np.where(g.random(n) < .3 + .2 * season, g.gamma(.8, 9, n), 0) * (1.2 if scenario == "ssp585" else 1)
    else: x = (34 if name == "tasmax" else 20) + 5 * season + g.normal(0, 1.5, n) + (2 if scenario == "ssp585" else 0)
    return xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": LAT, "longitude": LON}, name=name)


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("cmip6")
    with pytest.MonkeyPatch.context() as m:
        m.setattr(config, "DATA", d)
        for n in cmip6.VARIABLES:
            for s, (a, b) in cmip6.PERIODS.items():
                for y in range(a, b + 1):
                    x = daily(n, s, y)
                    if n == "tasmax" and y == 1986: x.loc["1986-04-21", 10.125, 20.125] = 73.6           # as found in the real files
                    if n == "tasmax" and y == 2050: x.loc["2050-05-01":"2050-05-03", 10.375, 20.625] = 60; x.loc["2050-06-01", 10.375, 20.625] = 56.7
                    f = cmip6.file(MODEL, s, n, y); f.parent.mkdir(parents=True, exist_ok=True); x.to_netcdf(f)
        yield d


@pytest.fixture
def data(files, monkeypatch):
    monkeypatch.setattr(config, "DATA", files); return files


@pytest.fixture
def joined(data): return P.load(MODEL, ["pr", "tasmax", "tasmin"], slice(None), slice(None))


def test_the_joined_record_has_the_right_days(joined):
    d, _ = joined
    indices.check_days(d.time.values); assert d.sizes["time"] == (pd.Timestamp("2043-01-01") - pd.Timestamp("1981-01-01")).days
    for label, true in (("1981-01-01", "1981-01-01"), ("2010-12-31", "2010-12-31"), ("2013-01-01", "2041-01-01"), ("2016-02-29", "2044-02-29"), ("2042-12-31", "2070-12-31")):
        y = int(true[:4]); x = daily("pr", "historical" if y < 2011 else "ssp585", y).sel(time=true)
        np.testing.assert_array_equal(d.pr.sel(time=label), x)
    for y in range(2041, 2071): assert pd.Timestamp(f"{y}-01-01").is_leap_year == pd.Timestamp(f"{y - P.SHIFT}-01-01").is_leap_year


def test_only_values_above_the_limit_are_removed(joined):
    d, gone = joined
    assert gone["tasmin"].sum() == 0 and gone["tasmax"].sum() == 4 and "pr" not in gone
    assert gone["tasmax"][1986 - 1981, 0, 0] == 1 and gone["tasmax"][2050 - P.SHIFT - 1981, 1, 2] == 3
    assert float(d.tasmax.max()) == pytest.approx(56.7, abs=1e-4)                                            # 56.7 itself stays
    with xr.open_dataarray(cmip6.file(MODEL, "historical", "tasmax", 1986)) as f: assert float(f.max()) == pytest.approx(73.6, abs=1e-4)          # the file is unchanged


def test_neighbouring_good_days_stand_in_only_for_the_calculation():
    v = np.array([20, 60, 70, 30, 99], "float32")[:, None, None]; P.bridge(v); assert v.ravel().tolist() == [20, 25, 25, 30, 30]


def test_a_year_with_a_removed_day_has_no_value_in_that_cell_only(joined):
    d, gone = joined; r = P.block(d, ["TXx", "TXge35", "tmax", "WSDI", "Rx5day", "TNx", "CDD"], gone)
    for k in ("TXx", "TXge35", "tmax", "WSDI"):
        lost = [(int(r[k].year[a]), b, c) for a, b, c in np.argwhere(np.isnan(r[k].values))]; assert lost == [(1986, 0, 0), (2050, 1, 2)], k
    assert not np.isnan(r["Rx5day"]).any() and not np.isnan(r["TNx"]).any()                                 # they do not use Tmax
    assert np.isnan(r["CDD"].sel(year=[1981, 2041])).all() and int(np.isnan(r["CDD"]).sum()) == 12           # spells from before the periods
    assert r["TXx"].year.values.tolist() == [*range(1981, 2011), *range(2041, 2071)]


def test_values_are_those_of_a_plain_calculation(joined):
    d, gone = joined; r = P.block(d, ["TXx", "TXge35", "Rx5day", "R95pTOT", "tmin", "rainfall"], gone)
    base = np.concatenate([daily("pr", "historical", y).values[:, 1, 1] for y in range(1981, 2011)]); p95 = np.quantile(base[base >= 1].astype("float64"), .95)
    for y in (1990, 2044, 2070):
        s = "historical" if y < 2011 else "ssp585"; q = {n: daily(n, s, y).values[:, 1, 1].astype("float64") for n in cmip6.VARIABLES}; at = lambda k: float(r[k].sel(year=y)[1, 1])
        assert at("TXx") == pytest.approx(q["tasmax"].max(), rel=1e-5) and at("TXge35") == (q["tasmax"] >= 35).sum() and at("tmin") == pytest.approx(q["tasmin"].mean(), rel=1e-5)
        assert at("rainfall") == pytest.approx(q["pr"].mean() * 365.25, rel=1e-5) and at("R95pTOT") == pytest.approx(100 * q["pr"][q["pr"] > p95].sum() / q["pr"][q["pr"] >= 1].sum(), rel=1e-4)


def test_the_number_removed_stands_in_every_temperature_result(data, monkeypatch, tmp_path):
    monkeypatch.setattr(P, "OUTPUTS", tmp_path)
    monkeypatch.setattr(regions, "region_weights", lambda iso, x: np.ones((1, x.sizes["latitude"] * x.sizes["longitude"]))); monkeypatch.setattr(regions, "area", lambda iso: 6.)
    r = P.compute_projection(MODEL, ["rainfall", "tmax", "TXx", "TNx", "Rx5day"]); rows = {q[0]: dict(zip(r["columns"], q)) for q in r["rows"]}
    assert [rows[k]["daily_values_removed"] for k in ("rainfall", "tmax", "TXx", "TNx", "Rx5day")] == [0, 4, 4, 0, 0] and rows["tmax"]["change"] == pytest.approx(2, abs=.05)
    assert "4 daily temperatures above 56.7" in r["values_removed"]["TXx"] and "1981-2010: 1; 2041-2070: 3" in r["values_removed"]["TXx"] and "No daily temperature" in r["values_removed"]["TNx"]
    with xr.open_dataset(r["grid_files"]["TXx"]) as f:
        ds = f.load()
    assert ds.attrs["values_removed"] == 4 and json.loads(ds.attrs["settings"])["highest_temperature"] == 56.7
    assert int(ds.days_removed_historical.sum()) == 1 and int(ds.days_removed_future.sum()) == 3 and np.isfinite(ds.change).all()
    p = type("p", (), {}); text = " ".join(captions._method(ds, "change", p)); assert "Congo" in text and "treated as missing" in text and "not a forecast" in text and "One climate model" in text
    assert "NEX-GDDP" in captions.source_line(ds) and "CHIRPS" not in captions.source_line(ds) and "AgERA5" not in captions.source_line(ds)
    for v in ("mean_historical", "mean_future", "change"): x = maps.extra(ds, ds[v], v); assert MODEL in x["sub"] and "NEX-GDDP" in x["source"]
    with xr.open_dataset(tmp_path / "projections/africa/yearly/TXx_MRI-ESM2-0_ssp585_yearly.nc") as f: assert f.TXx.shape == (60, 2, 3) and int(f.TXx.isnull().sum()) == 2 and f.attrs["values_removed"] == 4
    with xr.open_dataset(r["grid_files"]["rainfall"]) as f: assert "values_removed" not in f.attrs and "change_pct" in f


def test_too_many_years_without_value_leave_the_cell_blank():
    x = xr.DataArray(np.ones((30, 2)), dims=("year", "c"), coords={"year": range(1981, 2011)}); x[:6, 0] = np.nan; x[:7, 1] = np.nan
    assert np.isfinite(P._mean(x, 1981, 2010)).values.tolist() == [True, False]


def test_requests_that_can_not_work_are_refused(data):
    with pytest.raises(ValueError, match="Unknown model"): P.compute_projection("GFDL")
    with pytest.raises(ValueError, match="29 February"): P.compute_projection("CMCC-ESM2")
    with pytest.raises(ValueError, match="can not be calculated"): P.compute_projection(MODEL, ["HIx"])
    f = cmip6.file(MODEL, "ssp585", "pr", 2060); g = f.with_suffix(".away"); f.rename(g)
    try:
        with pytest.raises(ValueError, match="1 daily files.*pr 2060"): P.compute_projection(MODEL, ["rainfall"])
    finally: g.rename(f)


def test_cells_without_a_result_say_why():
    c = {"year": [*range(1981, 2011), *range(2041, 2071)], "latitude": LAT, "longitude": LON}; one = xr.DataArray(np.ones((60, 2, 3), "float32"), dims=("year", "latitude", "longitude"), coords=c)
    x = one.copy(); x[:, 0, 0] = np.nan; r = P.result("R95pTOT", x, MODEL, {}, land=np.ones((2, 3), bool)); assert r.exclusion.values[0, 0] == analysis.FEW_WET_DAYS and r.exclusion.values[1, 1] == analysis.ANALYSED
    x = one.copy(); x[30:37, 0, 1] = np.nan; gone = {"tasmax": (x.isnull() * 1).astype(int)}; land = np.ones((2, 3), bool); land[1, 2] = False
    r = P.result("TXx", x.where(xr.DataArray(land, dims=("latitude", "longitude"))), MODEL, gone, land=land)
    assert r.exclusion.values[0, 1] == analysis.OTHER and r.exclusion.values[1, 2] == analysis.NO_DATA and "more than 6 of 30 years" in maps.extra(r, r.change, "change")["why"]
    assert maps.extra(r, r.change, "change")["lev"][-1] == 3
