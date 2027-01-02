"""The defects found in the technical review of 1 January 2027, each with the case that showed it, and the download of the rain-gauge data."""
import asyncio, gzip, hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server
from climate import analysis, compare, config, fields, gis, gpcc, jobs, maps, periods, quality
import test_areas, test_tools
from test_areas import LAT, LON, world                 # world is replaced by a copy of files made once, see data

folders = test_tools.data
HERE = "Lesotho"


@pytest.fixture(scope="module")
def once(tmp_path_factory):
    """The made-up files, written once; every test gets a copy."""
    d = tmp_path_factory.mktemp("world") / "data"
    with pytest.MonkeyPatch.context() as m:
        m.setattr(config, "DATA", d); test_areas.world()
    return d


@pytest.fixture
def data(folders, once, monkeypatch):
    monkeypatch.setattr(periods, "OUTPUTS", folders / "out"); analysis._passed.cache_clear(); monkeypatch.setitem(globals(), "world", lambda: shutil.copytree(once, folders / "data", dirs_exist_ok=True)); return folders


@pytest.fixture
def asked(monkeypatch):
    """What the server would give to the job runner."""
    out = []; monkeypatch.setattr(jobs, "start", lambda kind, args: out.append((kind, args)) or {"job_id": "x"}); return out


# ------------------------------------------------------------------ 4.1 temperature without rainfall
def test_temperature_requests_need_no_rainfall(data, asked, monkeypatch):
    world(); shutil.rmtree(config.year_dir("pr")); monkeypatch.setattr(server, "DATA", config.DATA)
    with pytest.raises(ValueError): analysis.last_year(["pr"])
    server.analyze_variability("tmax", HERE); server.compute_index(["TXge35"], HERE); server.compute_climatology(HERE, ["tmin"]); server.compute_trend(HERE, ["tmax"]); server.extract_timeseries([HERE], ["tmax"])
    server.generate_report(HERE, indicators=["tmax"]) if "indicators" in server.generate_report.__code__.co_varnames else None
    assert [k for k, _ in asked][:5] == ["analyze_variability", "compute_index", "compute_climatology", "compute_trend", "extract_timeseries"]
    assert jobs.about_baseline()["baseline"] == "1981-2010"
    with pytest.raises(Exception, match="ends after the last complete year on disk, 2015"): server.analyze_variability("tmax", HERE, baseline=[1991, 2020])


# ------------------------------------------------------------------ 4.2 one gate for all tools
def spoil(name, year, kind):
    f = config.year_file(name, year); x = xr.open_dataarray(f).load(); x.close(); a = x.attrs
    if kind == "impossible": x[10] = 5000.
    if kind == "units": a = {**a, "units": "K"}
    if kind == "days": x = x.isel(time=slice(0, -3))
    x.attrs = a; f.unlink(); x.to_netcdf(f)


TOOLS = {"climatology": lambda v: fields.compute_climatology(HERE, [v]), "anomaly": lambda v: fields.compute_anomaly(HERE, 2014, [v]), "trend": lambda v: fields.compute_trend(HERE, [v]), "series monthly": lambda v: fields.extract_timeseries([HERE], [v]),
         "series daily": lambda v: fields.extract_timeseries([HERE], [v], frequency="daily"), "regions": lambda v: compare.compare_regions([HERE], [v]), "periods": lambda v: periods.compare_periods(HERE, [v]),
         "compound": lambda v: fields.analyze_compound_events(HERE), "variability": lambda v: analysis.analyze(v, HERE)}


@pytest.mark.parametrize("kind", ["impossible", "units", "days"])
def test_no_tool_uses_data_that_did_not_pass(data, kind):
    world(); spoil("tasmax", 2014, kind)
    for name, run in TOOLS.items():
        with pytest.raises(ValueError, match="did not pass"): run("tmax"); pytest.fail(f"{name} accepted a file with wrong {kind}")


def test_a_repaired_file_is_accepted_and_a_file_spoiled_later_is_not(data):
    world(); good = config.year_file("tasmax", 2014).read_bytes(); TOOLS["trend"]("tmax")
    spoil("tasmax", 2014, "impossible")
    with pytest.raises(ValueError, match="did not pass"): TOOLS["trend"]("tmax")
    config.year_file("tasmax", 2014).write_bytes(good); TOOLS["trend"]("tmax")


# ------------------------------------------------------------------ 4.3 results of old versions
def test_a_result_without_full_origin_is_not_used_again(data):
    world(); analysis.compute_index(["TXge35"], HERE); f = next(Path(analysis.OUTPUTS).rglob("TXge35_*.nc")); d = xr.open_dataset(f).load(); d.close(); sig = d.attrs["signature"]; assert analysis._is_current(f, sig)
    for gone in ("boundaries_sha256", "code_sha256", "input_sha256", "quality_checks"):
        x = d.copy(); x.attrs = {k: v for k, v in d.attrs.items() if k != gone}; g = f.with_name(gone + ".nc"); x.to_netcdf(g); assert not analysis._is_current(g, sig), gone


# ------------------------------------------------------------------ 4.4 dates of the GIS item
@pytest.mark.parametrize("text,want", [("2011-2025_vs_1981-2010", ("2011-01-01", "2025-12-31")), ("2011-2025", ("2011-01-01", "2025-12-31")), ("2024", ("2024-01-01", "2024-12-31")),
                                       ("December 2025", ("2025-12-01", "2025-12-31")), ("February 2024", ("2024-02-01", "2024-02-29")), ("2041-2070_vs_1981-2010", ("2041-01-01", "2070-12-31"))])
def test_dates_of_a_period(text, want): assert gis.interval(text) == want


@pytest.mark.parametrize("text", ["", "2025-2011", "some day", "Winter 2024"])
def test_a_period_without_dates_gives_no_item(text):
    with pytest.raises(ValueError, match="can not be written as dates"): gis.interval(text)


def good_item(f):
    """The rules of STAC 1.0.0 for dates: without datetime both ends are needed, in the right order."""
    p = json.loads(Path(f).read_text(encoding="utf-8"))["properties"]; assert p["datetime"] is None
    a, b = (pd.Timestamp(p[k]) for k in ("start_datetime", "end_datetime")); assert a < b and str(a.tz) == "UTC"; return p


def test_gis_items_of_every_kind_of_result(data):
    world(); item = lambda r, v=None, **k: good_item(next(Path(q) for q in Path(gis.export(r, v, formats=("stac", "cog"), work=f"{Path(r).stem} {v}", **k)["folder"]).glob("*.json") if "stac" in q.name.lower() or "stac_version" in q.read_text(encoding="utf-8")))
    v = analysis.analyze("tmax", HERE)["grid_file"]
    c = item(v, "change"); assert (c["start_datetime"][:10], c["end_datetime"][:10], c["climate:reference_start"][:4], c["climate:reference_end"][:4]) == ("2011-01-01", "2015-12-31", "1981", "2010")
    assert item(v, "slope_per_decade")["end_datetime"][:4] == "2015"
    m = item(analysis.analyze_month("2015-02", HERE)["grid_file"], "total"); assert (m["start_datetime"][:10], m["end_datetime"][:10]) == ("2015-02-01", "2015-02-28")


# ------------------------------------------------------------------ 4.5 the month belongs to its own inputs
def test_the_origin_of_a_month_holds_the_month_itself(data):
    world(); one = analysis.analyze_month("2015-02", HERE)["grid_file"]; read = lambda f: {**xr.open_dataset(f).load().attrs}; a = read(one)
    t = json.loads(a["target_month_files"])["pr"]; assert t["sha256"] == quality.file_sha256(config.year_file("pr", 2015)) and t["year"] == "complete"
    f = config.year_file("pr", 2015); x = xr.open_dataarray(f).load(); x.close(); x[40] += 1; f.unlink(); x.to_netcdf(f)          # only the year of the month changes
    b = read(analysis.analyze_month("2015-02", HERE)["grid_file"]); assert a["input_sha256"] != b["input_sha256"] and a["signature"] != b["signature"]


# ------------------------------------------------------------------ 4.6 two baselines, two files
def test_onset_files_of_two_baselines_do_not_meet(data, monkeypatch):
    world()
    for y in range(2016, 2021):                                                                                             # ten years after the baseline
        x = xr.open_dataarray(config.year_file("pr", 2011 if y % 4 else 2012)).load(); x.close(); x = x.assign_coords(time=pd.date_range(f"{y}-01-01", f"{y}-12-31")); x.to_netcdf(config.year_file("pr", y))
    first = analysis.analyze_onset(HERE); before = {f.name: f.read_bytes() for f in Path(first["grid_file"]).parent.glob("*.nc")}
    monkeypatch.setattr(analysis, "BASE_TAG", "_base1985-2014"); second = Path(analysis.analyze_onset(HERE)["grid_file"])
    assert second.with_name(second.stem + "_yearly.nc").exists()                                                           # the name under which a report looks for it
    assert all((second.parent / n).read_bytes() == q for n, q in before.items()) and len(list(second.parent.glob("*.nc"))) == 2 * len(before)


# ------------------------------------------------------------------ the rain-gauge data
def gpcc_part(part, change=None):
    t = gpcc.months_of(part); lat, lon = np.arange(89.5, -90, -1), np.arange(-179.5, 180); x = np.full((len(t), 180, 360), 50., "float32"); x[:, :, :100] = np.nan
    if change: change(x)
    d = xr.Dataset({k: (("time", "lat", "lon"), x) for k in gpcc.KEEP}, coords={"time": np.arange(len(t)), "lat": lat, "lon": lon}); f = gpcc.folder() / "x.nc"; f.parent.mkdir(parents=True, exist_ok=True); d.to_netcdf(f)
    raw = gzip.compress(f.read_bytes(), 1); f.unlink(); return raw


class Dwd:
    """The server of DWD: a list, files and checksums."""
    def __init__(self, files, wrong=None): self.files, self.wrong, self.asked = files, wrong, []
    def __call__(self, s, name):
        self.asked.append(name)
        if not name: return " ".join(gpcc.NAME.format(p) for p in self.files).encode()
        if name.startswith("readme"): p = name[len("readme_md5_"):-len("_v2025_100.txt")]; return f"{hashlib.md5(self.files[p]).hexdigest()}  {gpcc.NAME.format(p)}".encode()
        p = name[len("gpcc_precipitation_analysis_monthly_"):-len("_v2025_100.nc.gz")]; return self.files[p] + (b"x" if p == self.wrong else b"")


def test_gauge_data_are_fetched_once_and_checked(data, monkeypatch):
    files = {p: gpcc_part(p) for p in ("1981_1985", "1986_01", "1986_02")}; dwd = Dwd(files); monkeypatch.setattr(gpcc, "_ask", dwd)
    r = gpcc.download(); assert r["months"] == "1981-01 to 1986-02" and r["new_files"] == 3 and fields.gpcc_file() == gpcc.file()
    with xr.open_dataset(gpcc.file()) as g: assert g.sizes == {"time": 62, "lat": 74, "lon": 84} and float(g.precip.max()) == 50
    dwd.asked.clear(); assert gpcc.download()["new_files"] == 0 and not [n for n in dwd.asked if n.endswith(".gz")]
    before = gpcc.file().read_bytes(); dwd.files["1986_03"] = gpcc_part("1986_03"); dwd.wrong = "1986_03"
    with pytest.raises(RuntimeError, match="arrived damaged"): gpcc.download()
    assert gpcc.file().read_bytes() == before


def test_gauge_months_without_gap_and_never_twice():
    text = lambda *p: " ".join(gpcc.NAME.format(q) for q in p)
    assert gpcc.parts(text("1976_1980", "1981_1985", "1986_1990", "1990_12", "1991_01")) == ["1981_1985", "1986_1990", "1991_01"]
    with pytest.raises(RuntimeError, match="gap"): gpcc.parts(text("1981_1985", "1986_02"))
    with pytest.raises(RuntimeError, match="gap"): gpcc.parts("nothing here")


def test_broken_gauge_data_are_refused(data, monkeypatch):
    def negative(x): x[3, :, 200] = -1
    monkeypatch.setattr(gpcc, "_ask", Dwd({"1981_1985": gpcc_part("1981_1985", negative)}))
    with pytest.raises(RuntimeError, match="impossible values"): gpcc.download()
    assert not gpcc.file().exists()
