"""The acceptance tests of the review of 31 December 2026 that no other file covers fully. docs/testing.md says where each one is.

    python tests/test_required.py --accept                  after a calculation was changed AND its version number raised
    python tests/test_required.py --accept --same-results   after a change that can not alter any result
"""
import hashlib, inspect, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, psutil, pytest, xarray as xr
from scipy import stats
sys.path.insert(0, str(Path(__file__).resolve().parent)); sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, compare, config, download, drought, fields, indices, jobs, maps, onset, panels, publication, quality, rainy_season, registry, returns, variability, vegetation
from climate import evaporation, projections, stations, usual
from test_areas import LAT, LON, world
HALF = "bbox:-29.75,28,-29.25,29"                # four cells from west to east; world(gap=True) has no rainfall in two of them
PRINTS = Path(__file__).with_name("method_fingerprints.json")


def results_in(folder, monkeypatch):
    for m in (analysis, config, jobs, maps, compare, panels, fields): monkeypatch.setattr(m, "OUTPUTS", folder, raising=False)
    monkeypatch.setattr(jobs, "JOBS", folder / "jobs"); (folder / "jobs").mkdir(parents=True, exist_ok=True); monkeypatch.setenv("CLIMATE_MCP_OUTPUTS", str(folder))


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (analysis, config, quality, download, fields): monkeypatch.setattr(m, "DATA", tmp_path / "data", raising=False)
    monkeypatch.setenv("CLIMATE_MCP_DATA", str(tmp_path / "data")); results_in(tmp_path / "out", monkeypatch); (tmp_path / "data").mkdir()
    return tmp_path


def daily(change=lambda x, t: x, years=range(1981, 1984), name="pr", lat=LAT, lon=LON):
    for y in years:
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); rng = np.random.default_rng(y); n = (len(t), len(lat), len(lon))
        x = change(rng.gamma(.4, 6, n) * (rng.random(n) < .3) if name == "pr" else np.full(n, 30. if name == "tasmax" else 15.), t)
        f = config.year_file(name, y); f.parent.mkdir(parents=True, exist_ok=True)
        xr.DataArray(np.asarray(x, "float32"), dims=("time", "latitude", "longitude"), name=name, coords={"time": t, "latitude": lat, "longitude": lon}, attrs={"units": config.UNITS[name]}).to_netcdf(f)


def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()


# ------------------------------------------------------------------ significance

@pytest.mark.parametrize("extra", [[], [0.], [0., 0., 0.], [5e-324, 1e-300, 1e-17], [0.] * 200, [1.] * 50, [.02] * 30])
def test_very_small_and_zero_p_values_are_classified_as_by_scipy(extra):
    for seed in range(20):
        rng = np.random.default_rng(seed); p = np.r_[extra, rng.random(150), rng.beta(.3, 8, 40)]; rng.shuffle(p)
        want = stats.false_discovery_control(p, method="bh") <= .10; got, limit = variability.fdr(p, np.ones(len(p), bool)); np.testing.assert_array_equal(got, want)
        assert got[p == 0].all() and limit == (p[want].max() if want.any() else 0)
        q = np.r_[p, np.nan, 0.]; tested = np.r_[np.ones(len(p), bool), True, False]; again = variability.fdr(q, tested)[0]; np.testing.assert_array_equal(again[:-2], want); assert not again[-2:].any()      # no value, or not tested: never significant


# ------------------------------------------------------------------ files that must not be mixed up

def test_wet_months_give_the_right_values_and_leave_the_other_files_alone(data):
    daily(); kept = {}
    for wet in (None, [6, 7, 8, 9], [2, 3, 4, 5], [6, 7, 8]):
        f = analysis.compute_index(["CDDcal"], "Lesotho", 1981, 1983, wet_months=wet, workers=1)["indices"]["CDDcal"]["file"]
        with xr.open_dataset(f) as d: got = d["CDDcal"].load()
        for y in (1981, 1983):
            x = xr.open_dataarray(config.year_file("pr", y)).load(); on = np.isin(x.time.dt.month, wet or range(1, 13)); run = best = 0
            for rain, use in zip(x.sel(latitude=-29.625, longitude=28.125).values, on): run = run + 1 if use and rain < 1 else 0; best = max(best, run)
            assert float(got.sel(time=str(y), latitude=-29.625, longitude=28.125).squeeze()) == best
        assert f not in kept and all(sha(k) == v for k, v in kept.items()); kept[f] = sha(f)


@pytest.mark.parametrize("shift", [.25, .125])
def test_a_shifted_grid_of_the_same_shape_stops_the_calculation(data, shift):
    daily(years=range(1981, 2012))
    for n in ("tasmax", "tasmin"): daily(name=n, years=range(1981, 2012), lat=LAT + shift)
    with pytest.raises(ValueError, match="cells are not the same|project grid"): analysis.compute_index(["SPEI12"], "Lesotho", 1981, 2011, workers=1)
    assert not list((data / "out").rglob("*.nc"))


# ------------------------------------------------------------------ coverage

def test_half_of_the_area_without_data_is_reported_as_half(data):
    world(gap=True); a = analysis.analyze("rainfall", HALF, "annual", 1981, 2015)
    assert a["area_tested_pct_of_region"] == pytest.approx(50, abs=.1) and a["area_without_data_pct_of_region"] == pytest.approx(50, abs=.1)
    assert analysis.compute_index(["CDD"], HALF, 1981, 2015, workers=1)["indices"]["CDD"]["area_with_values_pct_of_region"] == pytest.approx(50, abs=.1)
    for r in (fields.compute_climatology(HALF, ["rainfall"]), fields.compute_trend(HALF, ["rainfall"])): assert r["rows"][0][-1] == pytest.approx(50, abs=.1)
    assert fields.compute_climatology(HALF, ["tmax"])["rows"][0][-1] == 100
    r = fields.compute_climatology("bbox:-29.75,28,-29.25,28.75", ["rainfall"]); assert "rainfall" in r["notes"]                       # a third is too little for a regional value


# ------------------------------------------------------------------ calendar

def test_leap_years(data):
    daily(lambda x, t: np.ones_like(x), range(1981, 1989)); cell = dict(latitude=-29.625, longitude=28.125)
    v = lambda s: analysis.yearly("pr", s, 1981, 1988).sel(**cell).to_series(); a, w = v("annual"), v("DJF")
    np.testing.assert_allclose(a, 365.25, rtol=1e-6)                                                    # a year of 366 days is not wetter
    assert list(w.index) == list(range(1982, 1989)) and w.round(3).to_dict() == {y: 91 if y % 4 == 0 else 90 for y in w.index}        # the year of the January, with 29 February
    daily(lambda x, t: np.where(((t >= "1984-02-20") & (t <= "1984-03-05"))[:, None, None], 0., 5.) + 0 * x, [1984]); daily(lambda x, t: x * 0 + 5, [1983, 1985])
    f = analysis.compute_index(["CDDcal", "PRCPTOT"], "Lesotho", 1983, 1985, workers=1)["indices"]
    with xr.open_dataset(f["CDDcal"]["file"]) as d: assert float(d["CDDcal"].sel(time="1984", **cell).squeeze()) == 15        # 20 February to 5 March
    with xr.open_dataset(f["PRCPTOT"]["file"]) as d: assert float(d["PRCPTOT"].sel(time="1984", **cell).squeeze()) == 5 * (366 - 15)


def test_a_year_without_29_february_is_not_taken_for_a_complete_year(data):
    """Files in the 365-day calendar of some models are refused, not summed as if a day were missing by accident."""
    daily(); daily(years=[1984]); f = config.year_file("pr", 1984)
    with xr.open_dataarray(f) as d: x = d.load()
    f.unlink(); x[~((x.time.dt.month == 2) & (x.time.dt.day == 29)).values].to_netcdf(f)
    with pytest.raises(ValueError, match="1984"): analysis.compute_index(["CDD"], "Lesotho", 1981, 1984, workers=1)


# ------------------------------------------------------------------ SPI of two data sets

def spi_by_scipy(x, n):
    total = x.rolling(n).sum(); out = pd.Series(np.nan, x.index)
    for m in range(1, 13):
        y = total[total.index.month == m].dropna(); base = y[:"2010"]; dry = (base == 0).mean(); k, _, s = stats.gamma.fit(base[base > 0], floc=0)
        out[y.index] = stats.norm.ppf(dry + (1 - dry) * stats.gamma.cdf(y, k, scale=s))
    return out


@pytest.mark.parametrize("n", [3, 12])
def test_spi_of_two_data_sets_is_that_of_scipy_for_each(n):
    """Each data set gets its own distribution: a constant bias between them does not change the SPI, a different course does."""
    t = pd.date_range("1981-01-01", "2020-12-01", freq="MS"); rng = np.random.default_rng(3); a = rng.gamma(4, 25, len(t)); b = a * np.exp(rng.normal(0, .25, len(t)))
    cube = lambda v: xr.DataArray(np.asarray(v)[:, None, None], dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.125], "longitude": [36.125]}, attrs={"units": "mm"})
    s = {k: drought.monthly_spi(cube(v), n).to_series().droplevel(["latitude", "longitude"]) for k, v in (("A", a), ("B", b), ("A wetter", a * 1.7))}
    for k, v in (("A", a), ("B", b)):
        want = spi_by_scipy(pd.Series(v, t), n); want = want if n == 12 else want.clip(-3, 3); ok = want.notna(); assert np.abs(s[k][ok] - want[ok]).max() < 2e-3 and s[k][ok].notna().all()
    assert np.abs(s["A"] - s["A wetter"]).max() < 1e-3 and .5 < s["A"].corr(s["B"]) < .999


# ------------------------------------------------------------------ maps to be compared

def test_a_sheet_uses_one_scale_and_single_maps_the_fixed_one(tmp_path, monkeypatch):
    from test_products import LAT as Y, LON as X
    for m in (maps, panels, publication): monkeypatch.setattr(m, "OUTPUTS", tmp_path, raising=False)
    t = pd.date_range("1981-01-01", "2025-01-01", freq="YS"); files = []
    for k, factor in (("Rx1day", 1), ("Rx1day_strong", 3)):
        v = np.broadcast_to(factor * (12 + 30 * np.linspace(0, 1, len(X))), (45, len(Y), len(X))).astype("float32"); f = tmp_path / f"indices/ken/{k}_1981_2025.nc"; f.parent.mkdir(parents=True, exist_ok=True); files.append(str(f))
        xr.Dataset({"Rx1day": (("time", "latitude", "longitude"), v, {"units": "mm", "long_name": "Annual maximum 1-day rainfall", "baseline": "1981-01-01 to 2010-12-31", "year": "calendar year", "region": "Kenya"})}, coords={"time": t, "latitude": Y, "longitude": X},
                   attrs={"source": "test", "input_variables": "pr", "input_years": "1981-2025", "settings": '{"baseline": "1981-2010"}', "signature": k, "region": "Kenya"}).to_netcdf(f)
    one = [maps.make_map(f, "Rx1day", 2011, 2025, scale="fixed", work=f"One {i}") for i, f in enumerate(files)]; assert one[0]["class_limits"] == one[1]["class_limits"] and {q["scale"] for q in one} == {"fixed"}
    own = [maps.make_map(f, "Rx1day", 2011, 2025, scale="adaptive", work=f"Own {i}")["class_limits"] for i, f in enumerate(files)]; assert own[0] != own[1]             # so the choice matters
    sheet = lambda q: panels.make_panels(panels=[{"path": f, "variable": "Rx1day", "start_year": 2011, "end_year": 2025, "label": f"Map {i}"} for i, f in enumerate(q)], scale="adaptive", work="Sheet")
    a, b = sheet(files), sheet(files[::-1]); assert a["class_limits"] == b["class_limits"] and a["class_limits"][0] < 40 < a["class_limits"][-1]              # made from both maps, in any order


# ------------------------------------------------------------------ the same again, and old results

def same(a, b):
    with xr.open_dataset(a) as x, xr.open_dataset(b) as y:
        assert set(x.data_vars) == set(y.data_vars) and x.attrs["signature"] == y.attrs["signature"] and Path(a) != Path(b)
        for v in x.data_vars: np.testing.assert_array_equal(x[v].values, y[v].values, err_msg=v)


def test_the_same_request_gives_the_same_values(data, monkeypatch):
    world(); got = []
    for k, workers in (("first", 1), ("second", 2)):                                                    # also with another number of processes
        results_in(data / k, monkeypatch); i = analysis.compute_index(["CDD", "Rx5day", "SPI12"], HALF, 1981, 2015, workers=workers)["indices"]
        got.append([*(i[q]["file"] for q in ("CDD", "Rx5day", "SPI12")), analysis.analyze("rainfall", HALF, "annual", 1981, 2015)["grid_file"], analysis.analyze_drought(HALF, 2006, 2015)["grid_file"], analysis.analyze_return_levels("Rx5day", HALF, 1981, 2015)["grid_file"]])       # with shuffled years and drawn samples
    for a, b in zip(*got): same(a, b)


def test_a_new_method_version_replaces_old_results(data, monkeypatch):
    daily(); go = lambda: analysis.compute_index(["CDD"], "Lesotho", 1981, 1983, workers=1)["indices"]["CDD"]["file"]
    f = go(); old = Path(f).stat().st_mtime_ns
    with xr.open_dataset(f) as d: sig = d.attrs["signature"]
    assert go() == f and Path(f).stat().st_mtime_ns == old                                              # nothing changed: used again
    monkeypatch.setitem(indices.VERSION, "CDD", indices.VERSION.get("CDD", 1) + 1); assert not analysis._is_current(f, analysis.index_signature("CDD", analysis.regions.resolve("Lesotho")[2], 1981, 1983))
    assert go() == f and Path(f).stat().st_mtime_ns != old
    with xr.open_dataset(f) as d: assert d.attrs["signature"] != sig


def fingerprints() -> dict:
    """Text of every calculation without its comment lines, and the version that old results are recognised by."""
    A = analysis; text = lambda q: "\n".join(l.rstrip() for l in inspect.getsource(q).replace("\r\n", "\n").split("\n") if l.strip() and not l.strip().startswith("#"))
    rules = json.dumps({k: [i.method, i.parameters, i.required_variables] for k in sorted(registry.from_registry()) for i in [registry.get(k)]}, sort_keys=True, default=str)
    everything = {**{k: v for k, v in sorted(indices.VERSION.items())}, **A.METHODS}
    parts = {"indices": ([indices, indices.methods], rules, dict(sorted(indices.VERSION.items()))), "reading and adding up of the input": ([A._load, A._monthly, A._monthly_sums, A.yearly], "", everything)}
    own = {"vegetation": vegetation, "evapotranspiration": evaporation, "usual rainy seasons": usual, "projections": projections, "weather stations": stations}
    for k, q in {"variability": [variability, A.analyze], "drought": [drought, A.analyze_drought], "dry spells in the rainy season": [rainy_season, A.analyze_rainy_season], "onset and cessation": [onset, A.analyze_onset], "return levels": [returns, A.analyze_return_levels], "vegetation": [getattr(vegetation, q) for q in ("_bits", "_coarse", "read_half", "read_zip", "growing_months", "condition", "by_season", "_mean", "_poor", "_trend", "analyze", "_share", "_known")],
                 "evapotranspiration": [evaporation], "usual rainy seasons": [onset.usual_seasons, onset._pairs, onset.middle_day, usual], "projections": [projections], "weather stations": [getattr(stations, q) for q in ("read", "possible", "scores", "_season", "rain_scores", "heat_scores", "onset_scores", "cells", "validate")]}.items():
        parts[k] = q, "", own[k].METHOD if k in own else A.METHODS.get(k, 1)
    return {k: {"version": v, "code": hashlib.sha256(("\n".join(map(text, q)) + more).encode()).hexdigest()[:16]} for k, (q, more, v) in parts.items()}


def test_a_changed_calculation_must_get_a_new_version():
    known = json.loads(PRINTS.read_text(encoding="utf-8")); new = fingerprints(); changed = [k for k in new if new[k] != known.get(k)]
    assert not changed, f"The code of {changed} was changed. If results can differ, raise the number in analysis.METHODS or method_version of the index, so that old results are not used again; then run python tests/test_required.py --accept."


# ------------------------------------------------------------------ jobs

@pytest.mark.integration
def test_a_cancelled_job_leaves_no_process_and_no_half_file(data):
    daily(years=range(1981, 2013), lat=np.arange(-34.875, -15, .25), lon=np.arange(15.125, 35, .25)); j = jobs.start("compute_index", {"which": ["CDD", "Rx5day", "SPI12", "R95p"], "region": "bbox:-34,16,-16,34", "start_year": 1981, "end_year": 2012, "workers": 2}); t, tree, seen = time.time(), [], None
    while time.time() - t < 60 and len(tree) < 2 and (seen is None or time.time() - seen < 1):            # until its worker processes are there; with little free memory it works alone
        q = jobs._read(j["job_id"]); assert q["state"] == "running", q; time.sleep(.05)
        if q.get("pid"): seen = seen or time.time(); tree = [psutil.Process(q["pid"]), *(k for k in psutil.Process(q["pid"]).children(recursive=True) if "python" in k.name().lower())]
    assert tree and all(k.is_running() for k in tree); assert jobs.cancel(j["job_id"])["state"] == "cancelled"
    assert not psutil.wait_procs(tree, timeout=10)[1]                                                   # all of them have ended
    time.sleep(1); assert jobs.status(j["job_id"])["state"] == "cancelled" and not list((data / "out/indices").rglob("*.nc"))
    f = analysis.compute_index(["CDD"], "Lesotho", 1981, 2012, workers=1); assert Path(f["indices"]["CDD"]["file"]).exists()       # the same request works afterwards


if __name__ == "__main__" and "--accept" in sys.argv:
    old = json.loads(PRINTS.read_text(encoding="utf-8")) if PRINTS.exists() else {}; new = fingerprints(); silent = [k for k in new if k in old and new[k]["code"] != old[k]["code"] and new[k]["version"] == old[k]["version"]]
    if silent and "--same-results" not in sys.argv: sys.exit(f"{silent}: the code changed but not its version. Raise it, or add --same-results if no result can differ.")
    PRINTS.write_text(json.dumps(new, indent=1), encoding="utf-8"); print("Stored.")
