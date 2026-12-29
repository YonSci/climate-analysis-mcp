"""The registry and the calculations behind the new indicators, each compared with a slow and simple calculation or a published value."""
import json, sys
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, pytest, xarray as xr
from scipy.stats import genextreme
from shapely.geometry import box
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import config, drought, indices, maps, mapstyle, methods, onset, registry, regions, returns

CAL = ("1981-01-01", "1995-12-31")


@pytest.fixture(scope="module")
def daily():
    t = pd.date_range("1981-01-01", "2000-12-31"); rng = np.random.default_rng(3); n = (len(t), 1, 4)
    warm = 28 + 6 * np.cos(2 * np.pi * t.dayofyear.values / 365.25)[:, None, None] + rng.normal(0, 3, n)
    x = {"pr": np.where(rng.random(n) < .4, rng.gamma(.7, 12, n), 0), "tasmax": warm, "tasmin": warm - rng.uniform(4, 14, n), "vp": rng.uniform(5, 30, n)}
    return xr.Dataset({k: (("time", "latitude", "longitude"), v.astype("float32")) for k, v in x.items()}, coords={"time": t, "latitude": ("latitude", [-10.125], {"units": "degrees_north"}), "longitude": 30.125 + np.arange(4) / 4})


@pytest.fixture(scope="module")
def block(daily): return methods.Block(daily, 1, CAL)


def by_year(daily, name): return [(y, g.values[:, 0]) for y, g in daily[name].groupby("time.year")]


def longest(on):
    best = run = 0
    for q in on: run = run + 1 if q else 0; best = max(best, run)
    return best


# ------------------------------------------------------------------ registry

def test_registry_is_complete_and_used_everywhere():
    a = registry.all_indicators(); new = registry.from_registry(); assert len(a) >= 40 and len(new) >= 25
    for k, i in new.items():
        assert i.method in methods.METHODS and k in maps.INDEX and k in mapstyle.INDEX and k in indices.INDICES, k
        assert i.reference and i.units and len(i.map.breaks) >= 4, k
    for k, i in a.items(): assert i.engine != "none" or i.note, f"{k}: an indicator that is not built needs a reason"


def test_a_wrong_entry_is_refused(tmp_path):
    head = "defaults: {frequency: annual, missing_data_policy: strict, method_version: 1, engine: code, tool: compute_index, year: calendar, parameters: {}}\nindicators:\n"
    e = "- {id: X1, name: n, category: c, units: mm, required_variables: [pr], method: m, reference: r%s}\n"; f = tmp_path / "i.yaml"
    f.write_text(head + e % ""); assert list(registry.load(f)) == ["X1"]
    for body, word in ((e % "" * 2, "twice"), (e % ", colour: red", "colour"), (e % ", engine: registry", "definition")):
        f.write_text(head + body)
        with pytest.raises(ValueError, match=word): registry.load(f)


def test_a_new_entry_alone_gives_an_index(daily, block):
    f = methods.METHODS["count_days"]; got = f(block, variable="pr", op=">=", threshold=35)
    assert got[3, 2] == sum(v >= 35 for v in by_year(daily, "pr")[3][1][:, 2])


# ------------------------------------------------------------------ methods against simple loops

def test_counts_extremes_and_spells(daily, block):
    M = methods.METHODS
    for i, (y, p) in enumerate(by_year(daily, "pr")):
        np.testing.assert_allclose(M["maximum_n_day_total"](block, days=1)[i], p.max(0), rtol=1e-6)
    tx, tn = by_year(daily, "tasmax"), by_year(daily, "tasmin")
    np.testing.assert_allclose(M["annual_extreme"](block, variable="tasmin", how="min"), [v.min(0) for _, v in tn])
    np.testing.assert_allclose(M["count_days"](block, variable="tasmax", op=">", threshold=30), [(v > 30).sum(0) for _, v in tx])
    np.testing.assert_allclose(M["diurnal_range"](block), [(a - b).mean(0) for (_, a), (_, b) in zip(tx, tn)], rtol=1e-4)
    np.testing.assert_allclose(M["growing_degree_days"](block, base=10, cap=30), [((np.clip(a, 10, 30) + np.clip(b, 10, 30)) / 2 - 10).sum(0) for (_, a), (_, b) in zip(tx, tn)], rtol=1e-4)


def test_a_spell_continues_over_the_new_year():
    t = pd.date_range("1981-01-01", "1982-12-31"); p = np.full((len(t), 1, 1), 5.0); p[350:380] = 0
    b = methods.Block(xr.Dataset({"pr": (("time", "latitude", "longitude"), p)}, coords={"time": t}), 1, CAL)
    assert methods.longest_spell(b, "pr", "<", 1).ravel().tolist() == [15, 30]
    assert methods.spell_count(b, "pr", "<", 1, min_days=10).ravel().tolist() == [1, 0]              # counted once, in the year in which it gets long enough


def test_daily_percentiles_and_heatwaves(daily, block):
    x, t = daily.tasmax.values[:, 0], daily.indexes["time"]; lim = block.limit("tasmax", 90)
    keep = ~((t.month == 2) & (t.day == 29)); v, y = x[keep], t.year.values[keep]; day = np.tile(np.arange(365), len(set(y)))
    for d, year in ((0, 1999), (40, 1998), (200, 1999), (364, 2000), (180, 1985), (2, 1990)):
        base = (y <= 1995) & (y != year); ref = v[y <= 1995].reshape(15, 365, -1)
        near = [ref[(k * 365 + d + s) % (15 * 365) // 365, (d + s) % 365] for k in range(15) if 1981 + k != year for s in range(-2, 3)]     # five days around the day, other years
        expect = np.quantile(near, .9, axis=0, method="median_unbiased"); got = lim[keep][(y == year) & (day == d)][0]
        np.testing.assert_allclose(got, expect, rtol=1e-5, err_msg=f"{year} {d}")
    hot = x > lim; share = methods.percentile_days(block, "tasmax", 90); years = t.year.values
    np.testing.assert_allclose(share[5], 100 * hot[years == 1986].mean(0)); assert 8 < share[:15].mean() < 12
    on = np.zeros_like(hot)
    for c in range(4):
        i = 0
        while i < len(hot):
            j = i
            while j < len(hot) and hot[j, c]: j += 1
            if j - i >= 3: on[i:j, c] = True
            i = max(j, i + 1)
    np.testing.assert_allclose(methods.heatwave(block, "tasmax", 90, 3, "days"), [on[years == q].sum(0) for q in range(1981, 2001)])
    m = methods.heatwave(block, "tasmax", 90, 3, "intensity"); q = on & (years == 1983)[:, None]
    np.testing.assert_allclose(m[2], [(x - lim)[q[:, c], c].mean() if q[:, c].any() else np.nan for c in range(4)], rtol=1e-4)


def test_very_wet_days_need_enough_wet_days(daily, block):
    x = daily.pr.values[:, 0]; y = daily.time.dt.year.values; got = methods.percentile_total(block, 99, False, 300)
    lim = np.array([np.quantile(x[(y <= 1995) & (x[:, c] >= 1), c], .99) for c in range(4)])
    np.testing.assert_allclose(got[17], np.where(x[y == 1998] > lim, x[y == 1998], 0).sum(0), rtol=1e-4)
    assert np.isnan(methods.percentile_total(block, 99, False, 10 ** 6)).all()


def test_humid_heat_matches_published_values():
    f = lambda t, rh: methods.heat_index((t - 32) / 1.8, np.array(float(rh))) * 1.8 + 32
    assert f(90, 70) == pytest.approx(106, abs=1) and f(100, 50) == pytest.approx(118, abs=1) and f(80, 40) == pytest.approx(80, abs=1)          # chart of the US National Weather Service
    assert methods.wet_bulb(20.0, 50.0) == pytest.approx(13.7, abs=.05) and methods.saturation(25.0) == pytest.approx(31.7, abs=.1)               # Stull 2011; FAO 56


def test_water_balance_adds_up(block):
    a = {k: methods.water_balance(block, k) for k in ("pet", "balance", "aridity")}; rain = block.total(block.v("pr"))
    np.testing.assert_allclose(a["balance"], rain - a["pet"], rtol=1e-6); np.testing.assert_allclose(a["aridity"], rain / a["pet"], rtol=1e-6); assert 900 < a["pet"].mean() < 2600


# ------------------------------------------------------------------ onset, return levels, drought

def rains(n=150, wet=range(0)):
    p = np.zeros((n, 1)); p[list(wet)] = 8.0
    return p


def test_onset_false_onset_and_cessation():
    p = rains(wet=range(60, 100)); r = onset.one_season(p, 90, 90)
    assert (r["onset"][0], r["false_onset"][0], r["no_onset"][0]) == (60, 0, 0)
    store, end = 0, None                                                                        # the soil store by hand
    for d in range(60, 150):
        store = min(max(store + p[d, 0] - 5, 0), 100)
        if d >= 90 and store <= 0: end = d; break
    assert r["cessation"][0] == end and r["length"][0] == end - 60
    p[20:23] = 8; r = onset.one_season(p, 90, 90); assert r["onset"][0] == 60 and r["false_onset"][0] == 1          # 24 mm, then 37 dry days
    r = onset.one_season(rains(), 90, 90); assert np.isnan(r["onset"][0]) and r["no_onset"][0] == 1 and np.isnan(r["false_onset"][0])
    p = rains(wet=range(60, 63)); p[72:100] = 8; assert onset.one_season(p, 90, 90)["onset"][0] == 60                 # 9 dry days are not a break
    p = rains(wet=range(60, 63)); p[73:100] = 8; assert onset.one_season(p, 90, 90)["onset"][0] == 73                 # 10 dry days are


def test_season_windows():
    a, last, first, b = onset.window([11, 12, 1, 2, 3], 2000)
    assert [str(x.date()) for x in (a, last, first, b)] == ["1999-10-01", "2000-02-29", "2000-03-01", "2000-05-31"] and onset.day_name(-17) == "15 December"


@pytest.mark.parametrize("k", [-.15, .2])
def test_return_levels_find_a_known_distribution(k):
    x = genextreme.rvs(k, loc=50, scale=12, size=(20000, 3), random_state=1); p = returns.fit(x); np.testing.assert_allclose(np.median(p[2]), k, atol=.02)
    for t in (2, 20, 50):
        z = returns.level(p, t); np.testing.assert_allclose(z, genextreme.ppf(1 - 1 / t, k, 50, 12), rtol=.02); np.testing.assert_allclose(returns.period(p, z), t, rtol=1e-6)


def test_return_level_limits_and_constant_series():
    x = genextreme.rvs(-.1, loc=50, scale=12, size=(45, 40), random_state=2); x[:, 0] = 7; r = returns.analyse(x, boot=100)
    assert np.isnan(r["level_20"][0]) and (r["level_20_low"][1:] < r["level_20"][1:]).mean() > .95 and (r["level_20_high"][1:] > r["level_20"][1:]).mean() > .95
    true = genextreme.ppf(.95, -.1, 50, 12); inside = ((r["level_20_low"][1:] <= true) & (true <= r["level_20_high"][1:])).mean(); assert inside > .75       # 90 % nominal


def test_recovery_time_counts_from_the_lowest_month():
    v = np.array([.5, -.5, -1.5, -2, -1, -.5, .2, .5, -.2, -1.2, -.4], "float64")[:, None]; e = drought.events(v, 0, np.arange(len(v)))
    assert e["recovery"][0] == 3 and e["ongoing"][0] == 1                                       # the second event has not ended, so it has no recovery time


def test_evaporation_index_is_standard_in_the_baseline():
    t = pd.date_range("1981-01-01", "2015-12-01", freq="MS"); b = np.random.default_rng(5).normal(-40, 60, (len(t), 1, 6)); d = xr.DataArray(b, dims=("time", "latitude", "longitude"), coords={"time": t}, attrs={"units": "mm"})
    z = drought.monthly_index(d, 3, "SPEI").values; ref = z[2:360]; assert np.isnan(z[:2]).all() and abs(np.nanmean(ref)) < .06 and .9 < np.nanstd(ref) < 1.1
    total = pd.DataFrame(b[:, 0]).rolling(3).sum().values; i = np.nonzero(t.month == 7)[0]
    assert (np.argsort(z[i, 0, 0]) == np.argsort(total[i, 0])).all()                            # wetter in, wetter out


# ------------------------------------------------------------------ regions

def test_boxes_and_own_areas(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA", tmp_path); (tmp_path / "areas").mkdir(); f = tmp_path / "areas/Upper_Basin.geojson"
    g = lambda b: gpd.GeoDataFrame(geometry=[b], crs=4326).to_file(f, driver="GeoJSON")
    g(box(36, -1, 37, 0)); rid, name, iso = regions.resolve("area:Upper_Basin"); assert (rid, name) == ("area_Upper_Basin", "Upper Basin")
    rb, _, ib = regions.resolve("bbox:-1,36,0,37"); assert regions.area(iso) == pytest.approx(regions.area(ib), rel=1e-6) and regions.resolve(rb)[2] == [f"bbox:-1.0,36.0,0.0,37.0"] or regions.area(regions.resolve(rb)[2]) == pytest.approx(regions.area(ib))
    g(box(36, -2, 37, 0)); assert regions.resolve("area:Upper_Basin")[2] != iso                  # another outline is another region
    g(box(-30, -2, -29, 0))
    with pytest.raises(ValueError, match="no African land"): regions.resolve("area:Upper_Basin")
    with pytest.raises(ValueError, match="No area"): regions.resolve("area:../secret")


def test_cells_on_the_border_count_by_their_share():
    d = xr.DataArray(np.array([[1.0, 5.0]]), dims=("latitude", "longitude"), coords={"latitude": [-.125], "longitude": [36.125, 36.375]})
    w = regions.region_weights(regions.resolve("bbox:-0.25,36,0,36.3")[2], d)[0]; assert w[1] / w[0] == pytest.approx(.2, rel=1e-3)                      # 0.05 of 0.25 degree
