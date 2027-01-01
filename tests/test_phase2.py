"""Penman-Monteith evapotranspiration, the usual rainy season of the mean year and the support of rainfall by other data, against published examples and made-up data with known answers."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate import analysis, captions, config, evaporation as E, fields, indices, maps, onset, registry, rainy_season, usual
import test_tools
from test_tools import make_gauges
import test_areas
from test_areas import LAT, LON, world

DAYS = np.arange(365)
folders = test_tools.data


@pytest.fixture
def data(folders, monkeypatch):
    monkeypatch.setattr(usual, "OUTPUTS", folders / "out")          # never the real results
    return folders


def height(lat=LAT, lon=LON, metres=1500.):
    f = E.elevation_file(); f.parent.mkdir(parents=True, exist_ok=True)
    xr.DataArray(np.full((len(lat), len(lon)), metres, "float32"), dims=("latitude", "longitude"), coords={"latitude": lat, "longitude": lon}, name="elevation").to_netcdf(f)


def humid(hpa=12.):
    """Vapour pressure files beside the other made-up files."""
    for f in list(config.year_file("tasmin", 1990).parent.glob("*.nc")):
        y = int(f.stem[-4:]); x = xr.open_dataarray(f).load(); v = xr.full_like(x, hpa).rename("vp"); v.attrs = {"units": "hPa"}
        g = config.year_file("vp", y); g.parent.mkdir(parents=True, exist_ok=True); v.to_netcdf(g); x.close()


# ------------------------------------------------------------------ Penman-Monteith
def test_examples_of_fao_56():
    assert float(E.sky_radiation(246, -20)) == pytest.approx(32.2, abs=.05)                                              # example 8
    assert float(E.sky_radiation(187, 50.8)) == pytest.approx(41.09, abs=.05)                                            # example 18, Brussels
    assert float(E.penman_monteith(21.5, 12.3, 14.09, 187, 50.8, 100, radiation=22.07, wind=2.078)) == pytest.approx(3.88, abs=.05)


def test_without_radiation_equal_to_the_steps_written_out():
    """Plain arithmetic for one day, step by step as in FAO-56, with the rules for missing radiation and wind."""
    from math import exp, sqrt
    tx, tn, ea, day, lat, z = 32., 18., 1.5, 100, 9., 1200.
    t = (tx + tn) / 2; e = lambda q: .6108 * exp(17.27 * q / (q + 237.3)); es = (e(tx) + e(tn)) / 2
    ra = float(E.sky_radiation(day, lat)); rs = .16 * sqrt(tx - tn) * ra; rso = (.75 + 2e-5 * z) * ra
    rnl = 4.903e-9 * ((tx + 273.16) ** 4 + (tn + 273.16) ** 4) / 2 * (.34 - .14 * sqrt(ea)) * (1.35 * rs / rso - .35)
    d = 4098 * e(t) / (t + 237.3) ** 2; g = .000665 * 101.3 * ((293 - .0065 * z) / 293) ** 5.26
    want = (.408 * d * (.77 * rs - rnl) + g * 900 / (t + 273) * 2 * (es - ea)) / (d + g * (1 + .34 * 2))
    assert float(E.penman_monteith(tx, tn, 10 * ea, day, lat, z)) == pytest.approx(want, rel=1e-6)


def test_drier_air_evaporates_more_and_bad_days_do_no_harm():
    f = lambda **k: float(E.penman_monteith(**{**dict(tmax=30., tmin=18., vapour=15., day=80, lat=5., height=500.), **k}))
    assert f(vapour=5.) > f() > f(vapour=20.) and f(tmax=35.) > f()
    assert f(vapour=99.) == f(vapour=60.)                                                                               # air holds no more than saturation
    assert f(tmin=31.) == f(tmin=30.) and np.isfinite(f(tmin=31.))                                                      # Tmin above Tmax counts as no range
    assert np.isnan(f(tmax=np.nan)) and np.isfinite(float(E.penman_monteith(5., -5., 3., 172, -89., 0.)))               # polar night: no radiation, no division by zero


def test_missing_height_names_the_download(data):
    with pytest.raises(ValueError, match="agera5_humidity"): E.elevation([0.], [0.])
    height()
    assert (E.elevation(LAT[:1], LON[:1]) == 1500).all()
    with pytest.raises(ValueError, match="not known for these cells"): E.elevation([LAT[0] + 3], [LON[0]])


def test_yearly_and_monthly_values_agree_and_spei_keeps_both_formulas(data):
    world(); height()
    with pytest.raises((ValueError, FileNotFoundError)): analysis.analyze_drought("Lesotho", index="SPEI", pet="penman_monteith")      # no humidity yet
    humid(); y = 1990
    d = analysis._load(["pr", "tasmax", "tasmin", "vp"], 1981, 2010, slice(None), slice(None))
    yearly = indices.compute_grid(d, which=["PETpm", "WBpm", "AIpm"])
    monthly = analysis._monthly("pet_pm", y).sum("month").values; rain = analysis._monthly("pr", y).sum("month").values
    at = [k for k, t in enumerate(yearly["PETpm"].time.dt.year.values) if t == y][0]
    np.testing.assert_allclose(yearly["PETpm"].values[at], monthly, rtol=1e-4)
    np.testing.assert_allclose(yearly["WBpm"].values[at], rain - monthly, atol=.1)
    np.testing.assert_allclose(yearly["AIpm"].values[at], rain / monthly, rtol=1e-3)
    one, two = (analysis.analyze_drought("Lesotho", index="SPEI", pet=p) for p in E.FORMULAS)
    assert one["grid_file"] != two["grid_file"] and Path(two["grid_file"]).stem.endswith("_pm") and Path(one["grid_file"]).exists()
    assert "Penman" in two["caution"] and "Hargreaves" in one["caution"] and "Penman" not in one["caution"]
    with xr.open_dataset(two["grid_file"]) as q: assert "Penman-Monteith" in E.FORMULAS[q.attrs["evaporation"]]
    for k, name in ((one, False), (two, True)):                                                                          # two maps of the same quantity say which formula they use
        text = maps.make_map(k["grid_file"], "pct_months_le_1", style="publication", work="Two"); assert ("Penman" in Path(text["map"]).name) == name
        assert ("Penman–Monteith" in str(json.load(open(text["metadata"], encoding="utf-8")))) == name
    for bad in (dict(index="SPI", pet="penman_monteith"), dict(index="SPEI", pet="thornthwaite")):
        with pytest.raises(ValueError, match="pet"): analysis.analyze_drought("Lesotho", **bad)


# ------------------------------------------------------------------ the usual season
def block(*parts, dry=.1):
    """Mean year with wet blocks (first day, last day, mm a day); a block may cross New Year."""
    x = np.full(365, dry)
    for a, b, mm in parts: x[(DAYS >= a) & (DAYS <= b) if a <= b else (DAYS >= a) | (DAYS <= b)] = mm
    return x


def test_one_season_is_found_to_the_day_also_across_new_year():
    z = onset.usual_seasons(np.stack([block((150, 269, 6.)), block((310, 90, 6.))], 1))
    assert z["seasons"].tolist() == [1, 1] and z["onset"].tolist() == [150, 310] and z["cessation"].tolist() == [269, 90] and z["length"].tolist() == [120, 146]
    assert z["share"][0] == pytest.approx(100 * 720 / (720 + 24.5)) and np.isnan(z["second_onset"]).all()


def test_two_seasons_the_wetter_one_first():
    z = onset.usual_seasons(block((74, 149, 5.), (283, 344, 7.))[:, None])
    assert z["seasons"][0] == 2 and z["share"][0] > z["second_share"][0] and z["share"][0] + z["second_share"][0] < 100.001
    for k, day in (("onset", 283), ("cessation", 344), ("second_onset", 74), ("second_cessation", 149)): assert abs(z[k][0] - day) <= 10, k        # 30-day smoothing shifts dates a little


def test_season_belongs_to_the_cell_and_not_to_its_place_in_the_year():
    """Moving the whole year by 100 days moves every date by 100 days and nothing else."""
    g = np.random.default_rng(4); x = np.stack([block((60, 200, 5.)), block((74, 149, 5.), (283, 344, 7.))], 1) * g.gamma(4, .25, (365, 2))
    one, two = onset.usual_seasons(x), onset.usual_seasons(np.roll(x, 100, 0))
    for k in ("onset", "cessation", "second_onset", "second_cessation"): np.testing.assert_array_equal((one[k] + 100) % 365, two[k])
    for k in ("length", "share", "seasons", "second_length"): np.testing.assert_allclose(one[k], two[k])


def test_no_rain_gives_no_season_and_a_leap_year_is_refused():
    z = onset.usual_seasons(np.stack([np.zeros(365), np.full(365, np.nan)], 1)); assert all(np.isnan(v).all() for v in z.values())
    with pytest.raises(ValueError, match="365"): onset.usual_seasons(np.ones((366, 1)))


def test_mean_date_meets_at_new_year():
    day, close = onset.middle_day([355, 10], [1, 1]); assert day == pytest.approx(0, abs=.01) or day == pytest.approx(365, abs=.01); assert close > .95
    assert onset.middle_day([0, 182.5], [1, 1])[1] < .01


def test_usual_season_of_files_equals_the_mean_year(data):
    world(); r = usual.usual_seasons("Lesotho")
    x = [xr.open_dataarray(config.year_file("pr", y)).load() for y in range(1981, 2011)]
    x = np.mean([q.isel(time=~((q.time.dt.month == 2) & (q.time.dt.day == 29)).values).values.astype("float64") for q in x], 0)
    with xr.open_dataset(r["grid_file"]) as f:
        f = f.load(); i, j = np.argwhere(np.isfinite(f.onset.values))[0]
        a, b = (int(np.abs(c - v).argmin()) for c, v in ((LAT, f.latitude.values[i]), (LON, f.longitude.values[j])))
        want = onset.usual_seasons(x[:, a, b][:, None])
        for k, v in want.items(): np.testing.assert_allclose(f[k].values[i, j], v[0], rtol=1e-5)
    assert r["period"] == "1981-2010" and set(r["zones"]) <= {z[0] for z in rainy_season.ZONES} and "sowing" in r["caution"]
    for v in ("onset", "seasons", "length"): assert Path(maps.make_map(r["grid_file"], v, work="Usual")["map"]).exists()


# ------------------------------------------------------------------ support by other data
def test_the_weakest_point_decides():
    c = {"latitude": [0.], "longitude": np.arange(6.)}; A = lambda v: xr.DataArray(np.array([v], float), dims=("latitude", "longitude"), coords=c)
    ds = xr.Dataset({"correlation": A([.9, .9, .7, .5, .9, .9]), "difference_pct": A([5, -5, 5, 5, -30, 5])})
    gauged = {"1981-1990": A([1, 1, 1, 1, 1, 0]), "now": A([1, 0, 1, 1, 1, 0])}
    g = np.random.default_rng(1); y = xr.DataArray(g.normal(0, 1, (40, 1, 6)), dims=("year", "latitude", "longitude"), coords={"year": np.arange(1981, 2021), **c})
    q = fields.reliability(ds, gauged, y, y, np.array([[True] * 6]))
    assert q["all"][0].tolist() == [2, 1, 1, 0, 0, 0] and q["gauges"][0].tolist() == [2, 1, 2, 2, 2, 0] and (q["trend"] == 2).all()
    steep = y + xr.DataArray(np.arange(40.), dims="year", coords={"year": y.year})
    q = fields.reliability(ds, gauged, steep, y, np.array([[True] * 5 + [False]])); assert q["all"][0, :5].tolist() == [1, 1, 1, 0, 0] and np.isnan(q["all"][0, 5])


def test_support_in_the_comparison_and_its_map(data, monkeypatch):
    monkeypatch.setattr(test_areas, "LAT", np.arange(-30.875, -28.9, .25)); monkeypatch.setattr(test_areas, "LON", np.arange(27.125, 29.1, .25)); world()
    make_gauges(data, 1.05); r = fields.compare_datasets("Lesotho"); q = r["reliability"]
    assert sum(q["area_pct"].values()) == pytest.approx(100, abs=.2) and "weakest" in q["how"]
    with xr.open_dataset(r["grid_file"]) as f: assert set(np.unique(f.reliability.values[np.isfinite(f.reliability.values)])) <= {0, 1, 2}
    for v in ("reliability", "gauge_support"): assert Path(maps.make_map(r["grid_file"], v, work="Support")["map"]).exists()
    from test_tools import printed; assert "not a measured accuracy" in printed(r["grid_file"], "reliability")


def test_two_named_classes_keep_two_colours(tmp_path, monkeypatch):
    """A map with a single class limit once drew both classes in the first colour."""
    import matplotlib; matplotlib.use("Agg"); from matplotlib import image
    lat, lon = np.arange(-4.875, 5, .25), np.arange(20.125, 30, .25); monkeypatch.setattr(maps, "OUTPUTS", tmp_path, raising=False)
    v = np.where(lat[:, None] > 0, 2., 1.) * np.ones((1, len(lon)))
    ds = xr.Dataset({"seasons": (("latitude", "longitude"), v.astype("float32"), {"units": "1", "long_name": "Rainy seasons"})}, coords={"latitude": lat, "longitude": lon}, attrs={"region": "Africa", "variable": "usual_season", "season": "annual", "baseline": "1981-2010", "years": "1981-2010"})
    f = tmp_path / "rainy_season/africa/usual_seasons.nc"; f.parent.mkdir(parents=True); ds.to_netcdf(f)
    im = (image.imread(maps.make_map(str(f), "seasons")["map"])[..., :3] * 255).round(); area = lambda rgb: (np.abs(im - rgb).max(-1) < 3).mean()
    one, two = area((0xe0, 0xa0, 0x30)), area((0x1b, 0x5e, 0x8c)); assert min(one, two) > .005 and .5 < one / two < 2
