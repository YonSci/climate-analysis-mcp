"""Data checks, result reuse, coverage, download and job safeguards, on small synthetic files."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, config, download, jobs, maps, quality, regions
LAT, LON = np.arange(-29.875, -29, .25), np.arange(27.875, 29, .25)


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (analysis, config, quality, download):
        monkeypatch.setattr(m, "DATA", tmp_path / "data", raising=False)
    for m in (analysis, jobs, maps):
        monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out", raising=False)
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "out/jobs"); (tmp_path / "out/jobs").mkdir(parents=True)
    return tmp_path


def put(name, year, change=None, units=None, lat=LAT, days=None):
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31"); rng = np.random.default_rng(year)
    v = rng.gamma(0.4, 6, (len(t), len(lat), len(LON))) if name == "pr" else np.full((len(t), len(lat), len(LON)), 30.0 if name == "tasmax" else 15.0)
    da = xr.DataArray(v.astype("float32"), dims=("time", "latitude", "longitude"), name=name, coords={"time": t, "latitude": lat, "longitude": LON},
                      attrs={"units": units or config.UNITS[name]})
    if change:
        change(da)
    f = config.year_file(name, year); f.parent.mkdir(parents=True, exist_ok=True)
    (da if days is None else da.isel(time=days)).to_netcdf(f)


def setv(where, value):
    def f(da): da[where] = value
    return f


@pytest.mark.parametrize("kw, text", [
    (dict(days=np.r_[0:100, 101:365]), "days missing"), (dict(days=np.r_[0:100, 99:365]), "days missing"), (dict(units="m"), "units"),
    (dict(change=setv((slice(None),), np.nan)), "no land cell"), (dict(change=setv((5, 1, 1), np.nan)), "gaps"),
    (dict(change=setv((5, 1, 1), -3)), "outside"), (dict(lat=LAT + 0.1), "project grid")])
def test_bad_files_are_found_and_refused(data, kw, text):
    put("pr", 1981); put("pr", 1982 if "days" not in kw else 1983, **kw)
    r = quality.records("pr", [1981, 1982 if "days" not in kw else 1983]); assert any(text in p for p in quality.problems("pr", r)), r


def test_moving_gap_corrupt_file_and_swapped_temperatures(data, monkeypatch):
    monkeypatch.setattr(quality, "TMIN_ABOVE_PCT", 0.05)        # this test has only 20 land cells: one value is already 0.014 %
    put("pr", 1981, setv((slice(None), 1, 1), np.nan)); put("pr", 1982, setv((slice(None), 2, 2), np.nan))
    r = analysis.check("chirps", 1981, 1982); assert not r["passed"] and "other land cells" in r["problems"][0]      # same number of cells
    with pytest.raises(ValueError, match="did not pass"):
        analysis.compute_index(["CDD"], "Lesotho", 1981, 1982, workers=1)
    config.year_file("pr", 1982).write_bytes(b"broken"); assert "can not be read" in analysis.check("chirps", 1981, 1982)["problems"][0]
    assert not download._usable(config.year_file("pr", 1982), 1982) and download._usable(config.year_file("pr", 1981), 1981)
    put("tasmin", 1981); assert not quality.records("tasmin", [1981])[1981]["problems"]
    put("tasmax", 1981, setv((9, 1, 1), 10.0)); x = quality.records("tasmin", [1981])[1981]                # a few such days are in AgERA5 itself: accepted, but counted
    assert not x["problems"] and x["above"] == 1 and 0.01 < x["above_pct"] < 0.02 and analysis.check("agera5", 1981, 1981)["variables"]["tasmin"]["tmin_above_tmax"]["land_values"] == 1
    put("tasmax", 1981, setv((slice(9, 30), 1, 1), 10.0)); assert "above Tmax in 21 " in quality.records("tasmin", [1981])[1981]["problems"][0]


def test_results_do_not_depend_on_the_request_and_old_ones_are_not_reused(data):
    gap = setv((slice(None), 1, 1), np.nan)
    for y in range(1981, 1984):
        put("pr", y); put("tasmax", y, gap)
    a = analysis.compute_index(["CDD", "TXx"], "Lesotho", 1981, 1983, workers=1)["indices"]
    both = xr.open_dataarray(a["CDD"]["file"]).load(); hot = xr.open_dataarray(a["TXx"]["file"]).load(); both.close(); hot.close()
    assert np.isnan(hot[:, 1, 1]).all() and np.isfinite(both[:, 1, 1]).all()
    f = Path(a["CDD"]["file"]); before = f.stat().st_mtime_ns
    analysis.compute_index(["CDD"], "Lesotho", 1981, 1983, workers=1); assert f.stat().st_mtime_ns == before        # unchanged input: reused
    put("pr", 1983, setv((slice(None),), 0.0)); analysis.compute_index(["CDD"], "Lesotho", 1981, 1983, workers=1)
    with xr.open_dataarray(f) as x:
        assert f.stat().st_mtime_ns != before and float(x[1].max()) >= 365       # 1983; CDD starts in 1982
    for bad in ([], [13]):
        with pytest.raises(ValueError, match="wet_months"):
            analysis.compute_index(["CDD"], "Lesotho", 1981, 1983, wet_months=bad)


def test_trend_period_baseline_label_and_coverage(data):
    for y in range(1981, 2016):
        put("tasmax", y, lambda da: da.__iadd__(max(0, da.time.dt.year.values[0] - 2000) * 0.1))
    r = analysis.analyze("tmax", "Lesotho", "DJF", 1981, 2015, trend_start=2002, trend_end=2015)
    assert r["baseline_years_used"] == "1982-2010 (29 years)" and r["trend_years"] == "2002-2015" and r["trend_per_decade"] == pytest.approx(1, abs=0.05)
    assert r["area_tested_pct_of_region"] == pytest.approx(43.5, abs=.1) and r["area_significant_increase_pct"] + r["area_not_significant_pct"] == pytest.approx(100)
    with pytest.raises(ValueError, match="fixed periods"):
        maps.make_map(r["grid_file"], "mean", 2011, 2015)
    with pytest.raises(ValueError, match="10 years"):
        analysis.analyze("tmax", "Lesotho", "annual", 1981, 2015, trend_start=2010)


def test_shifted_grids_are_refused(data):
    for y in range(1981, 1984):
        put("pr", y); put("tasmax", y, lat=LAT + .25); put("tasmin", y, lat=LAT + .25)               # same shape and on the project grid, one cell further north
    for n in ("pr", "tasmax", "tasmin"): assert not quality.problems(n, quality.records(n, [1981]))
    with pytest.raises(ValueError, match="cells are not the same"): quality.require(["pr", "tasmax", "tasmin"], 1981, 1983)
    with pytest.raises(ValueError, match="same cells"): analysis._load(["pr", "tasmax"], 1981, 1981, slice(None), slice(None))
    put("tasmin", 1981); assert any("not the same as those of tasmax" in p for p in quality.inspect("tasmin", 1981)["problems"])
    assert not analysis.check("agera5", 1981, 1983)["passed"]
    put("pr", 1982, lat=LAT[::-1]); assert any("project grid" in p for p in quality.inspect("pr", 1982)["problems"])       # upside down


def test_wet_months_have_their_own_file(data):
    for y in range(1981, 1984): put("pr", y)
    f = {tuple(m or ()): analysis.compute_index(["CDDcal", "CDD"], "Lesotho", 1981, 1983, wet_months=m, workers=1)["indices"] for m in (None, [6, 7, 8, 9], [2, 3, 4, 5])}
    for k in ("CDDcal", "CDD"): assert len({v[k]["file"] for v in f.values()}) == 3 and all(Path(v[k]["file"]).exists() for v in f.values())


def test_tested_area_counts_places_without_data(data):
    half = setv((slice(None), slice(None), slice(0, 2)), np.nan)
    for y in range(1981, 2016): put("tasmax", y, lambda da: (da.__iadd__((da.time.dt.year.values[0] - 1981) * .05), half(da)))
    r = analysis.analyze("tmax", "Lesotho", "annual", 1981, 2015); a, b, c = (r[k] for k in ("area_tested_pct_of_region", "area_too_dry_to_test_pct_of_region", "area_without_data_pct_of_region"))
    iso = ["LSO"]
    with xr.open_dataset(r["grid_file"]) as d: w = regions.region_weights(iso, d)[0]; ok = np.isfinite(d["mean"].values.ravel())
    assert 0 < a < 60 and a == pytest.approx(100 * w[ok].sum() / regions.area(iso), abs=.06) and b == 0 and a + c == pytest.approx(100, abs=.11) and r["area_significant_increase_pct"] == 100
    assert r["trend_for_other_periods"][0]["slope"] == pytest.approx(.5, abs=.01)


def test_results_name_their_exact_input_and_code(data, monkeypatch):
    for y in range(1981, 1984): put("pr", y)
    f = analysis.compute_index(["CDD"], "Lesotho", 1981, 1983, workers=1); path = f["indices"]["CDD"]["file"]
    with xr.open_dataset(path) as d: a = dict(d.attrs)
    assert all(len(a[k]) == 64 for k in ("input_sha256", "boundaries_sha256", "code_sha256")) and a["code_commit"] and f["provenance"]["file_sha256"] == quality.file_sha256(path)
    old = quality.checksums(["pr"], [1983]); put("pr", 1983, setv((3, 1, 1), 77.)); assert quality.checksums(["pr"], [1983]) != old
    sig = a["signature"]; assert analysis._is_current(path, sig); monkeypatch.setattr(analysis, "boundaries_sha256", lambda: "other"); assert not analysis._is_current(path, sig)
    s = lambda: analysis.signature(["pr"], 1981, 1982, analysis="drought"); before = s(); monkeypatch.setitem(analysis.METHODS, "drought", 99); assert s() != before


def test_un_boundary_rules():
    """Status 99 belongs to no country, Western Sahara is its own unit, a doubled area counts once, coast lines are left out."""
    import geopandas as gpd
    from shapely.geometry import LineString, box
    from climate import boundaries as b
    area = [{"iso3cd": iso, "nam_en": iso, "stscod": 3 if iso == "ESH" else 1, "georeg": "AFR", "geometry": box(i % 8, i // 8, i % 8 + 1, i // 8 + 1)} for i, iso in enumerate(b.AFRICA)]
    open_ = [{"iso3cd": iso, "nam_en": iso, "stscod": 99, "georeg": "AFR", "geometry": box(28, 9, 29, 10)} for iso in ("SDN", "SSD")]
    other = [{"iso3cd": "REU", "nam_en": "REU", "stscod": 3, "georeg": "AFR", "geometry": box(55, -21, 56, -20)}]
    lines = gpd.GeoDataFrame([{"iso3cd": "X", "bdytyp": k, "geometry": LineString([(0, 0), (1, 1)])} for k in (0, 1, 2, 3, 99)], crs=4326)
    c, u, l = b.build(gpd.GeoDataFrame(area + open_ + other, crs=4326), lines)
    assert len(c) == 55 and "ESH" in set(c.iso3) and "REU" not in set(c.iso3) and list(u.name) == ["Abyei"] and sorted(l.boundary_type) == ["international", "special", "undetermined", "undetermined"]
    with pytest.raises(ValueError, match="KEN"):
        b.build(gpd.GeoDataFrame([a for a in area if a["iso3cd"] != "KEN"], crs=4326), lines)


def test_box_region():
    rid, label, iso = regions.resolve("bbox:-30,28,-29,29"); assert rid == "box_30S-29S_28E-29E"
    da = xr.DataArray(np.zeros((8, 8)), coords={"latitude": np.arange(-30.375, -28.5, .25), "longitude": np.arange(27.625, 29.5, .25)}, dims=("latitude", "longitude"))
    assert (regions.region_weights(iso, da) > 0).sum() == 16
    for bad in ("bbox:1,2,3", "bbox:5,10,4,12", "bbox:-30,-20,-29,-19"):
        with pytest.raises(ValueError):
            regions.resolve(bad)


def test_agera5_area_average_keeps_a_constant_field(data, monkeypatch):
    import io, zipfile
    n, w, s, e = config.AFRICA; lat, lon = np.arange(379, -361, -1) / 10, np.arange(-259, 581) / 10
    v = np.full((1, len(lat), len(lon)), 300.0, "float32"); v[0, 300:320, 300:320] = np.nan
    ds = xr.Dataset({"Temperature_Air_2m_Max_24h": (("time", "lat", "lon"), v, {"units": "K"})}, coords={"time": [np.datetime64("2001-01-01")], "lat": lat, "lon": lon})
    f = data / "x.nc"; ds.to_netcdf(f, engine="h5netcdf"); z = data / "x.zip"
    with zipfile.ZipFile(z, "w") as a: a.write(f, "x.nc")
    got = {}; monkeypatch.setattr(download, "_save", lambda da, *k: got.update(da=da))
    download.agera5_convert(z, "tasmax", 2001); g = got["da"].values
    assert np.isnan(g).any() and np.nanmax(np.abs(g - 26.85)) < 1e-3


def era5_file(f, years, early=()):
    """A CDS-like file of monthly means whose value is latitude + month, north-up, in K."""
    lat, lon = np.arange(38, -36.01, -.25), np.arange(-26, 58.01, .25); t = pd.DatetimeIndex([f"{y}-{m:02d}-01" for y in years for m in range(1, 13)])
    v = (273.15 + lat[None, :, None] * 0.5 + t.month.values[:, None, None] + np.zeros((1, 1, len(lon)))).astype("float32")
    xr.Dataset({"t2m": (("valid_time", "latitude", "longitude"), v, {"units": "K"})}, coords={"valid_time": t, "latitude": lat, "longitude": lon, "number": 0,
               "expver": ("valid_time", ["0005" if (d.year, d.month) in early else "0001" for d in t])}).to_netcdf(f)
    return f


def test_era5_monthly_means(data):
    fs = download.era5_monthly_convert(era5_file(data / "a.nc", [1983, 1984]), [1983, 1984])
    assert [f.name for f in fs] == ["tas_1983.nc", "tas_1984.nc"] and all(download._usable(f, y) for f, y in zip(fs, (1983, 1984)))
    with xr.open_dataarray(fs[0]) as d:
        np.testing.assert_allclose(d.sel(latitude=-29.875, longitude=28.125).values, -29.875 / 2 + np.arange(1, 13), atol=1e-3)
    c = analysis.check("era5_monthly", 1983, 1984); assert c["passed"] and c["variables"]["tas"]["years"] == ["1983-1984"], c
    # months count by their number of days, and DJF takes December of the year before
    a = analysis.yearly("tas", "annual", 1983, 1984).sel(latitude=-29.875, longitude=28.125) + 29.875 / 2
    days = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]); assert float(a[1]) == pytest.approx((days * np.arange(1, 13)).sum() / 366, abs=1e-3)
    w = analysis.yearly("tas", "DJF", 1983, 1984).sel(latitude=-29.875, longitude=28.125) + 29.875 / 2
    assert list(w.year.values) == [1984] and float(w[0]) == pytest.approx((12 * 31 + 31 + 2 * 29) / 91, abs=1e-3)
    with pytest.raises(download.NotPublished, match="1986.*preliminary"):
        download.era5_monthly_convert(era5_file(data / "b.nc", [1985, 1986], early={(1986, 12)}), [1985, 1986])
    assert config.year_file("tas", 1985).exists() and not config.year_file("tas", 1986).exists()
    with pytest.raises(RuntimeError, match="expected 12"):
        download.era5_monthly_convert(era5_file(data / "c.nc", [1987]), [1987, 1988])
    with pytest.raises(ValueError, match="dataset='era5_monthly'"):
        analysis.need(["tas"], 1983, 1990)


def fixed_day(monkeypatch, today):
    """Pretend today is another day, for the module that decides what is published."""
    class D(download.date):
        @classmethod
        def today(cls): return cls(*map(int, today.split("-")))
    class P:
        def __getattr__(self, k): return getattr(pd, k)
    class T(pd.Timestamp):
        @classmethod
        def today(cls): return pd.Timestamp(today)
    q = P(); q.Timestamp = T; monkeypatch.setattr(download, "date", D); monkeypatch.setattr(download, "pd", q)


def test_finished_months_of_the_present_year(data, monkeypatch):
    lat, lon = config.grid(); asked, out_until = [], [pd.Timestamp("2026-10-31")]
    def day(session, d):
        asked.append(d)
        if d > out_until[0]: raise download.NotPublished("no")
        return np.full((len(lat), len(lon)), d.month, "float32")
    monkeypatch.setattr(download, "_chirps_day", day); fixed_day(monkeypatch, "2026-12-29")
    f = download.download("chirps", 2026, 2026)                       # November is asked for, but only October is out
    assert f == [config.current_file("pr", 2026)] and download.months_on_disk("pr", 2026) == 10 and asked[0] == pd.Timestamp("2026-11-30")
    assert analysis.part_years("pr") == {2026: "January-October"} and analysis.years_on_disk("pr") == []            # never mistaken for a complete year
    c = analysis.check("chirps", 2026, 2026); assert c["passed"] and c["variables"]["pr"]["part_years"] == {2026: "January-October"}, c
    with pytest.raises(ValueError, match="not complete yet .on disk: January-October"):
        analysis.need(["pr"], 2026, 2026)
    n = len(asked); download.download("chirps", 2026, 2026); assert len(asked) == n + 2                              # nothing new: only the look for November
    out_until[0] = pd.Timestamp("2026-11-30"); download.download("chirps", 2026, 2026); assert download.months_on_disk("pr", 2026) == 11
    fixed_day(monkeypatch, "2027-01-05"); f = download.download("chirps", 2026, 2026)                                # January: December is still missing
    assert f == [config.current_file("pr", 2026)] and download.months_on_disk("pr", 2026) == 11
    with pytest.raises(download.NotPublished, match="No month of 2027"):
        download.download("chirps", 2027, 2027)
    out_until[0] = pd.Timestamp("2026-12-31"); f = download.download("chirps", 2026, 2027)                           # complete: the part file goes
    assert f == [config.year_file("pr", 2026)] and not config.current_file("pr", 2026).exists() and analysis.years_on_disk("pr") == [2026]
    with pytest.raises(download.NotPublished, match="future"):
        download.download("chirps", 2026, 2028)


def test_part_year_keeps_final_era5_months_and_whole_agera5_months(data, monkeypatch):
    early = {(1990, m) for m in (9, 10, 11, 12)}
    f = download.era5_monthly_convert(era5_file(data / "a.nc", [1990], early), [1990], part=True)
    assert f == [config.current_file("tas", 1990)] and analysis.part_years("tas") == {1990: "January-August"} and analysis.check("era5_monthly", 1990, 1990)["passed"]
    with pytest.raises(download.NotPublished):
        download.era5_monthly_convert(era5_file(data / "b.nc", [1991], {(1991, 1)}), [1991], part=True)
    t = pd.date_range("2026-01-01", "2026-03-30"); assert download._complete_months(t, "tasmax", 2026) == 2 and download._complete_months(t.delete(3), "tasmax", 2026) == 0


def test_only_temporary_cds_errors_are_repeated():
    p = download._permanent
    assert p(Exception("Missing/incomplete configuration file: .cdsapirc")) and p(Exception("401 Client Error: Unauthorized")) and p(Exception("required licences not accepted"))
    assert not p(Exception("400 Bad Request ... Maximum number queued requests for this dataset has been reached")) and not p(ConnectionError("timed out"))


def test_job_launch_failure_and_cancel(data, monkeypatch):
    def refuse(*a, **k): raise OSError("no")
    with monkeypatch.context() as m:
        m.setattr(jobs.subprocess, "Popen", refuse); assert jobs.start("compute_index", {})["state"] == "failed"
    p = jobs.subprocess.Popen([sys._base_executable, "-c", "import time; time.sleep(60)"])
    (jobs.JOBS / "abc.json").write_text(json.dumps(dict(id="abc", kind="download", lane="download", args={}, state="running", done=0, total=1, started=time.time(), updated=time.time(), pid=p.pid)))
    assert jobs.cancel("abc")["state"] == "cancelled" and p.wait(5) is not None
    with pytest.raises(ValueError, match="not running"):
        jobs.cancel("abc")


def test_a_file_in_use_is_tried_again(tmp_path, monkeypatch):
    import os
    monkeypatch.setattr(time, "sleep", lambda s: None); real, n = os.replace, []
    def busy(a, b):
        n.append(1)
        if len(n) < 4: raise PermissionError(5, "Access is denied")
        return real(a, b)
    monkeypatch.setattr(os, "replace", busy); (tmp_path / "a").write_text("new"); (tmp_path / "b").write_text("old")
    config.replace(tmp_path / "a", tmp_path / "b"); assert (tmp_path / "b").read_text() == "new" and len(n) == 4
    with pytest.raises(PermissionError): config.patient(lambda: (_ for _ in ()).throw(PermissionError()))


def test_rounding_below_zero_in_dry_soil_is_accepted_and_read_as_zero(data, monkeypatch):
    t = pd.date_range("1981-01-01", periods=12, freq="MS"); f = config.year_file("swvl", 1981); f.parent.mkdir(parents=True, exist_ok=True)
    def soil(low):
        v = np.full((12, len(LAT), len(LON)), 0.2, "float32"); v[:, 0, 0] = low
        xr.DataArray(v, dims=("time", "latitude", "longitude"), name="swvl", coords={"time": t, "latitude": LAT, "longitude": LON}, attrs={"units": config.UNITS["swvl"]}).to_netcdf(f)
        return quality.records("swvl", [1981])[1981]["problems"]
    assert not any("outside" in p for p in soil(-1.2e-5)); x = analysis._monthly_sums("swvl", 1981); assert float(x.min()) == 0 and float(x[0, 1, 1]) == pytest.approx(620, rel=1e-4)
    assert any("outside" in p for p in soil(-0.05))


def test_soil_moisture_is_left_out_where_era5_has_breaks(data):
    """Cell (1, 1) has 180 mm of rain a year: no soil moisture result there, and the file says why."""
    def soil(y, v=0.2):
        t = pd.date_range(f"{y}-01-01", periods=12, freq="MS"); f = config.year_file("swvl", y); f.parent.mkdir(parents=True, exist_ok=True)
        x = v + 0.03 * np.random.default_rng(y).standard_normal((12, len(LAT), len(LON)))
        xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name="swvl", coords={"time": t, "latitude": LAT, "longitude": LON}, attrs={"units": config.UNITS["swvl"]}).to_netcdf(f)
    for y in range(1981, 2016):
        put("pr", y, lambda da: (setv((slice(None), 1, 1), 0.5)(da), setv((slice(None), 2, 2), np.nan)(da))); soil(y)        # (2, 2): no rainfall data
    a = analysis.analyze("soil_moisture", "Lesotho", end_year=2015); d = analysis.analyze_drought("Lesotho", 2011, 2015, scale=3, index="SSMI")
    assert "2000, 2010 and 2015" in a["caution"] and "2000, 2010 and 2015" in d["caution"] and "600 mm" in d["note"]
    for f, v in ((a["grid_file"], "mean"), (d["grid_file"], "pct_months_le_1")):
        with xr.open_dataset(f) as z:
            c = z.sel(latitude=LAT[1], longitude=LON[1]); assert np.isnan(float(c[v])) and int(c.exclusion) == analysis.SOIL_BREAKS and int(np.isfinite(z[v]).sum()) > 5
            assert "breaks" in maps._style(z.load(), z[v], v, None)[4]
            c = z.sel(latitude=LAT[2], longitude=LON[2]); assert np.isnan(float(c[v])) and int(c.exclusion) == analysis.NO_DATA
    assert len(analysis.REASONS) == analysis.SOIL_BREAKS + 1


def test_agera5_humidity_is_read_by_the_name_in_the_files(tmp_path, monkeypatch):
    """The files of AgERA5 v2.0 call it Vapour_Pressure_Mean_24h, in hPa."""
    import zipfile
    lat, lon = np.arange(1., -1, -.1), np.arange(20., 22, .1); z = tmp_path / "a.zip"; got = {}
    d = xr.Dataset({"Vapour_Pressure_Mean_24h": (("time", "lat", "lon"), np.full((1, len(lat), len(lon)), 21.5, "float32"), {"units": "hPa"})}, coords={"time": [np.datetime64("2001-01-01")], "lat": lat, "lon": lon})
    d.to_netcdf(tmp_path / "vp.nc", engine="h5netcdf")
    with zipfile.ZipFile(z, "w") as q: q.write(tmp_path / "vp.nc", "vp.nc")
    monkeypatch.setattr(download, "_save", lambda da, *a: got.update(da=da)); download.agera5_convert(z, "vp", 2001)
    assert np.nanmin(got["da"]) == pytest.approx(21.5, abs=1e-4) == np.nanmax(got["da"]) and got["da"].attrs["units"] == "hPa"
