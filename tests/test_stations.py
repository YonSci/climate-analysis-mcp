"""Grid against weather stations, with made-up stations of known error, and the search windows of the rainy season."""
import gzip, json, socket, subprocess, sys, time
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate import analysis, captions, config, maps, onset, rainy_season, regions, stations as S, usual
from test_phase2 import data as plain_data, folders
from test_areas import LAT, LON, world
HERE = "bbox:-30,27.5,-29,29"


@pytest.fixture
def data(plain_data, monkeypatch):
    monkeypatch.setattr(S, "OUTPUTS", plain_data / "out"); return plain_data


def days(name="pr", i=1, j=1): return pd.concat([xr.open_dataarray(config.year_file(name, y)).load()[:, i, j].to_series() for y in range(1981, 2016)])


# ------------------------------------------------------------------ measures

def test_measures_against_numbers_worked_out_by_hand():
    s = S.scores([1, 2, 3, 4], [2, 2, 5, 5], [1, 1, 2, 2]); assert s["bias"] == 1 and s["mae"] == 1 and s["rmse"] == pytest.approx(np.sqrt(6 / 4)) and s["correlation"] == pytest.approx(np.corrcoef([1, 2, 3, 4], [2, 2, 5, 5])[0, 1]) and np.isnan(s["correlation_of_anomalies"])          # no anomalies, no correlation
    t = pd.date_range("2001-01-01", "2010-12-31"); season = pd.Series(20 + 10 * np.sin(2 * np.pi * t.dayofyear / 365), t); rng = np.random.default_rng(1); o, e = (season + rng.normal(0, 1, len(t)) for _ in "ab")
    s = S.heat_scores(o, e); assert s["correlation"] > .9 and abs(s["correlation_of_anomalies"]) < .1                 # two places that share only the season do not agree


def test_rain_uses_only_days_that_both_have():
    t = pd.date_range("2001-01-01", "2005-12-31"); o = pd.Series(np.where(t.day % 3 == 0, 9., 0.), t); e = o * 1.1; e[t.day % 6 == 0] = 0; e[t.day == 1] = 5; gap = o.copy(); gap["2002-03-05":"2002-03-20"] = np.nan; gap[t.day == 10] = np.nan
    s = S.rain_scores(gap, e); both = pd.concat([gap, e], axis=1, keys="oe").dropna(); both = both[~((both.index.year == 2002) & (both.index.month == 3))]; m = both.groupby(both.index.to_period("M")).sum()
    assert s["n"] == 59 and s["bias"] == pytest.approx((m.e - m.o).mean()) and s["bias_pct"] == pytest.approx(100 * (m.e.sum() / m.o.sum() - 1))
    wet = both.o >= 1; assert s["wet_days_found_pct"] == pytest.approx(100 * ((both.e >= 1) & wet).sum() / wet.sum()) and s["false_wet_days_pct"] == pytest.approx(100 * ((both.e >= 1) & ~wet).sum() / (both.e >= 1).sum())
    assert S.rain_scores(o["2001"], e["2001"]) is None                                                                  # one year is too little


def test_a_later_start_is_seen_as_later():
    t = pd.date_range("1999-01-01", "2012-12-31"); o = pd.Series(0., t); e = o.copy()
    for y in range(1999, 2013): o[f"{y}-06-10":f"{y}-09-20"] = 12; e[f"{y}-06-17":f"{y}-09-20"] = 12
    s = S.onset_scores(o, e, (6, 7, 8, 9)); assert s["onset_bias_days"] == 7 == s["onset_mae_days"] and s["onset_within_10_days_pct"] == 100 and s["onset_found_pct"] == 100 and s["cessation_bias_days"] == 0
    hole = o.copy(); hole["2005-06-01":"2005-08-30"] = np.nan; assert S.onset_scores(hole, e, (6, 7, 8, 9))["n"] == s["n"] - 1


# ------------------------------------------------------------------ files

def test_a_file_of_noaa(tmp_path):
    f = tmp_path / "X.csv.gz"; rows = ["X,19801231,PRCP,50,,,S,", "X,20010101,PRCP,123,,,S,", "X,20010102,PRCP,0,P,,S,", "X,20010103,PRCP,70,,G,S,", "X,20010101,TMAX,315,,,S,", "X,20010102,TMAX,999,,,S,", "X,20010101,SNOW,5,,,S,"]
    f.write_bytes(gzip.compress("\n".join(rows).encode())); t = S.read(f); assert t.pr.dropna().to_dict() == {pd.Timestamp("2001-01-01"): 12.3} and t.tasmax.dropna().to_dict() == {pd.Timestamp("2001-01-01"): 31.5}      # presumed zero, failed check and 99.9 degC are left out


def test_lists_of_noaa_and_one_station_for_each_box():
    st = lambda k, lat, lon, z, n: f"{k:<11} {lat:8.4f} {lon:9.4f} {z:6.1f}    {n:<30}"
    a = "\n".join([st("KE1", 0.1, 36.1, 1500, "ONE"), st("KE2", 0.9, 36.9, -999.9, "TWO"), st("KE3", 3.0, 36.0, 5, "THREE"), st("FR1", 48, 2, 50, "PARIS")]); inv = lambda k, e, y, z: f"{k:<11} {0:8.4f} {0:9.4f} {e} {y} {z}"
    t = S._lists(a, "\n".join([inv("KE1", "PRCP", 1950, 1999), inv("KE2", "PRCP", 1970, 2026), inv("KE2", "TMAX", 1990, 2010), inv("KE3", "PRCP", 2010, 2015), inv("FR1", "PRCP", 1900, 2026)])).set_index("id")
    assert set(t.index) == {"KE1", "KE2", "KE3"} and t.pr.to_dict() == {"KE1": 19, "KE2": 45, "KE3": 6} and np.isnan(t.elevation["KE2"]); assert S.choose(t.reset_index()).id.tolist() == ["KE2"]


# ------------------------------------------------------------------ the whole comparison

def csv(path, **more):
    pr, tx = days("pr"), days("tasmax"); rows = [pd.DataFrame(dict(station=k, latitude=LAT[1] + .02, longitude=LON[1] - .03, date=pr.index, pr=pr.values * f, tasmax=tx.values - d)) for k, f, d in (("wetter", 1.25, 2), ("same", 1, 0))]
    pd.concat(rows).assign(**more).to_csv(path, index=False); return str(path)


def test_known_errors_are_found(data):
    world(); f = csv(data / "own.csv"); r = S.validate("rainfall", HERE, 1981, 2015, file=f); t = pd.read_csv(r["table"]).set_index("id")
    assert t.bias_pct["wetter"] == pytest.approx(-20, abs=.1) and t.bias["same"] == pytest.approx(0, abs=1e-3) and t.correlation["wetter"] > .999 and t.n["same"] == 420 and "not known" in r["independence"] and r["all"]["stations"] == 2
    r = S.validate("tmax", HERE, 1981, 2015, file=f); t = pd.read_csv(r["table"]).set_index("id"); assert t.bias["wetter"] == pytest.approx(2, abs=1e-3) and t.rmse["wetter"] == pytest.approx(2, abs=1e-3) and json.loads(Path(r["record"]).read_text(encoding="utf-8"))["provenance"]["input_sha256"]
    assert Path(r["table"]).parent.name.endswith("-tmax-stations") or "tmax" in Path(r["table"]).name


def test_wrong_station_requests(data):
    world(); f = csv(data / "own.csv")
    with pytest.raises(ValueError, match="dataset='stations'"): S.plan("rainfall", HERE)
    with pytest.raises(ValueError, match="variable must be"): S.plan("wind", HERE)
    with pytest.raises(ValueError, match="No station lies"): S.validate("rainfall", "bbox:-29,28.5,-28.75,28.75", file=f)
    x = pd.read_csv(f)
    for change, word in ((x.drop(columns="latitude"), "lacks the columns latitude"), (x.drop(columns=["pr", "tasmax"]), "none of the columns"), (pd.concat([x, x[:1]]), "more than one row"), (x.assign(date="30.4.2015"), "must be written like"), (x.assign(latitude=np.arange(len(x)) / 1e5 - 29), "one latitude")):
        change.to_csv(data / "bad.csv", index=False)
        with pytest.raises(ValueError, match=word): S.own(data / "bad.csv")


# ------------------------------------------------------------------ windows of the rainy season

def test_months_of_the_usual_season():
    w, m = onset.usual_windows([160, 305, 100, np.nan, 20, 330], [100, 130, 20, 50, 330, 60]); assert [m[k] if k >= 0 else None for k in w] == [(6, 7, 8, 9), (11, 12, 1, 2, 3), (4, 5, 6), None, None, (11, 12, 1)]


def rains(two_regimes=True):
    """West: rain from 10 June for 100 days. East: from 5 November for 120 days."""
    for y in range(1981, 2021):
        f = config.year_file("pr", y); d = xr.load_dataarray(f) if f.exists() else xr.load_dataarray(config.year_file("pr", 1981 if y % 4 else 1984)); d = d.assign_coords(time=pd.date_range(f"{y}-01-01", f"{y}-12-31")); t = pd.DatetimeIndex(d.time.values); v = np.zeros(d.shape, "float32"); n = t.dayofyear.values; half = d.sizes["longitude"] // 2
        v[(n >= 161) & (n <= 260), :, :half] = 10; v[((n >= 309) | (n <= 63)), :, half:] = 10; (d.copy(data=v)).to_netcdf(f.with_suffix(".new")); d.close(); f.with_suffix(".new").replace(f)


def test_each_place_is_searched_around_its_own_season(data):
    world(); rains(); fixed, free = (analysis.analyze_onset("Lesotho", windows=w) for w in ("fixed", "usual")); assert fixed["grid_file"] != free["grid_file"]
    with xr.open_dataset(free["grid_file"]) as d: a = d.load()
    with xr.open_dataset(fixed["grid_file"]) as d: assert not (d.onset.notnull() & (a.window_first_month == 6)).any()                       # the fixed months (Nov-Mar) miss the June rains
    west, east = a.where(a.window_first_month == 6), a.where(a.window_first_month == 11); assert west.onset.notnull().any() and east.onset.notnull().any()
    for g, start, end in ((west, 160, 260), (east, 308, 63)):
        o, c = g.onset.values[g.onset.notnull()], g.cessation.values[g.cessation.notnull()]; assert np.allclose(o, start, atol=1) and (np.abs(c - end - 20) < 4).all()       # 100 mm of store last 20 days
    assert a.attrs["search_windows"] == "usual" and "differs too much" in json.dumps(free["zones"]) and "% of the area" in json.dumps(free["zones"]) and "usual season of the cell" in free["note"]
    assert "without fixed months" in " ".join(captions._method(a, "onset", type("p", (), {}))) and Path(maps.make_map(free["grid_file"], "onset")["map"]).stat().st_size > 20000
    assert usual.fields("Lesotho").attrs["signature"] and analysis.analyze_onset.__defaults__[4] == "fixed"
    with pytest.raises(ValueError, match="windows must"): analysis.analyze_onset("Lesotho", windows="own")


# ------------------------------------------------------------------ HTTP on this computer

def test_the_server_answers_over_http_on_this_computer_only():
    import asyncio
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    p = subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent.parent / "server.py"), "--http", str(port)], stderr=subprocess.DEVNULL)

    async def ask():
        async with streamable_http_client(f"http://127.0.0.1:{port}/mcp") as q:
            async with ClientSession(q[0], q[1]) as s: await s.initialize(); return {t.name for t in (await s.list_tools()).tools}
    try:
        for _ in range(240):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0: break
            time.sleep(.25)
        assert "validate_with_stations" in asyncio.run(ask())
        import urllib.request, urllib.error
        with pytest.raises(urllib.error.HTTPError) as e: urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/mcp", b"{}", {"Host": "evil.example", "Content-Type": "application/json", "Accept": "application/json, text/event-stream"}))
        assert e.value.code in (403, 421)                                                                                # a web page under another name can not use it
    finally: p.kill(); p.wait()
