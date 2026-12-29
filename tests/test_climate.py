import re, sys
from datetime import date
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import drought, indices, rainy_season, regions, variability


def daily(start="1981-01-01", end="2010-12-31", fill=2.0):
    t = pd.date_range(start, end)
    return xr.DataArray(np.full((len(t), 2, 2), fill), dims=("time", "latitude", "longitude"),
                        coords={"time": t, "latitude": [0.125, 0.375], "longitude": [30.125, 30.375]}, attrs={"units": "mm/day"})


def test_complete_years():
    t = pd.date_range("1981-01-01", "2024-12-31")
    assert indices.complete_years(t) == (1981, 2024)
    assert indices.complete_years(t, 7) == (1982, 2024)
    assert indices.complete_years(pd.date_range("1981-01-01", "2024-06-15"), 7) == (1982, 2023)


def test_known_rain_indices_and_sea_cells():
    pr = daily(); pr.loc[dict(time=slice("1990-03-01", "1990-03-20"))] = 0.0
    pr.loc[dict(time=slice("1995-05-01", "1995-05-05"))] = 50.0
    pr[:, 0, 0] = np.nan
    out = indices.compute_grid(pr.to_dataset(name="pr"), which=["CDD", "Rx5day"])
    assert out["CDD"].sel(time="1990").values[0, 1, 1] == 20
    assert out["Rx5day"].sel(time="1995").values[0, 1, 1] == 250
    assert np.isnan(out["CDD"].values[:, 0, 0]).all()


def test_dry_spell_limited_to_wet_months():
    pr = daily(); pr.loc[dict(time=slice("1990-07-01", "1990-08-30"))] = 0.0
    out = indices.compute_grid(pr.to_dataset(name="pr"), which=["CDD"], season_start=7, wet_months=(11, 12, 1, 2, 3))
    assert float(out["CDD"].max()) == 0


def test_seasons():
    assert np.allclose(variability.period_values(daily(), "MAM"), 2 * 92)
    djf = variability.period_values(daily(), "DJF")
    assert djf.year.values[0] == 1982 and djf.year.values[-1] == 2010
    assert np.allclose(djf.sel(year=1984), 2 * 91) and np.allclose(djf.sel(year=1983), 2 * 90)
    assert variability.period_values(daily(end="2010-12-28"), "OND").year.values[-1] == 2009
    with pytest.raises(ValueError):
        variability.period_values(daily(), "XYZ")


def test_trend_known_slope():
    y = xr.DataArray(np.arange(30) * 0.5 + np.random.default_rng(0).normal(0, 0.5, 30), dims="year", coords={"year": np.arange(1981, 2011)})
    for m in ("original", "hamed_rao"):
        t = variability.trend(y, m)
        assert float(t.slope_per_decade) == pytest.approx(5, abs=0.5) and float(t.p_value) < 0.01


def test_regions():
    c = regions.countries()
    assert len(c) == 55 and "ESH" in set(c.iso3)
    lat, lon = np.arange(-30.875, -28, .25), np.arange(26.875, 30, .25)
    les = c[c.iso3 == "LSO"]
    W = regions.overlap_weights(les, lat, lon)
    assert W.sum() / 1e6 == pytest.approx(30355, rel=0.02)
    one = xr.DataArray(np.full((len(lat), len(lon)), 3.0), dims=("latitude", "longitude"))
    assert float(regions.zonal_mean(W, one, ["LSO"])[0]) == pytest.approx(3)


def test_region_names():
    for q, n in (("Eastern Africa", 14), ("east africa", 14), ("SADC", 16), ("sahel", 10), ("DRC", 1), ("Cote d'Ivoire", 1), ("Africa", 55)):
        assert len(regions.resolve(q)[2]) == n, q
    with pytest.raises(ValueError):
        regions.resolve("Atlantis")


def test_spi_stays_realistic_below_the_baseline_range():
    pr = daily("1981-01-01", "2015-12-31")
    rng = np.random.default_rng(3)
    level = xr.DataArray(1 + 0.08 * rng.standard_normal(35), dims="year", coords={"year": range(1981, 2016)})
    level.loc[2015] = 0.75                      # 25 % drier than average, below every baseline year
    d = (pr * level.sel(year=pr.time.dt.year).drop_vars("year")).to_dataset(name="pr")
    s = indices.compute_annual_indices(d, which=["SPI12"])["SPI12"]
    assert abs(float(s.sel(time=slice(None, "2010")).mean())) < 0.1 and -6 < float(s[-1].max()) < -2


def test_dry_spell_across_the_year_end():
    pr = daily("1981-01-01", "1984-12-31", 5.0)
    pr.loc[dict(time=slice("1982-11-01", "1983-02-28"))] = 0.0          # 61 days in 1982 + 59 in 1983
    r = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["CDDcal", "CDD"], cal=("1981-01-01", "1984-12-31"))
    assert r["CDDcal"][:, 0, 0].values.tolist() == [0, 61, 59, 0] and r["CDD"][:, 0, 0].values.tolist() == [61, 120, 0]      # no CDD for the first year


def test_very_wet_day_amount_matches_its_share():
    rng = np.random.default_rng(5); pr = daily("1981-01-01", "2010-12-31"); pr[:] = rng.gamma(0.5, 8, pr.shape)
    r = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["PRCPTOT", "R95p", "R95pTOT"])
    np.testing.assert_allclose(r["R95p"], r["PRCPTOT"] * r["R95pTOT"] / 100, rtol=1e-4)


def test_false_discovery_rate():
    rng = np.random.default_rng(2); p = rng.random(5000); ok = np.ones(5000, bool)
    assert variability.fdr(p, ok)[0].sum() < 10 < (p < 0.05).sum()       # noise only: almost nothing is left
    p[:1000] = 1e-5
    assert variability.fdr(p, ok)[0][:1000].all() and not variability.fdr(p, ~ok)[0].any()


def test_drought_summary():
    from climate import drought
    t = pd.date_range("1981-01-01", "2015-12-01", freq="MS"); v = np.full((len(t), 1, 1), 0.5, "float32")
    v[-30:-20] = -1.6; v[-20:-18] = -0.5; v[-18:-15] = -1.2; v[-10:-7] = -2.5       # dips to -0.5 do not end a drought
    s = xr.DataArray(v, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.0], "longitude": [0.0]})
    d = drought.summary(s, 2011, 2015).isel(latitude=0, longitude=0)
    assert (float(d.events), float(d.longest_drought), float(d.minimum)) == (2, 10, -2.5)
    assert float(d.pct_months_le_1) == pytest.approx(100 * 16 / 60) and float(d.pct_months_le_2) == pytest.approx(5)


def test_spi_uses_totals_not_means_of_monthly_means():
    from scipy import special
    from climate.drought import _gamma_ml
    rng = np.random.default_rng(4); pr = daily("1981-01-01", "2012-12-31"); pr[:] = rng.gamma(0.3, 9, pr.shape)
    s = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["SPI12"])["SPI12"].values[:, 0, 0]
    t = pr[:, 0, 0].resample(time="YS").sum().values[:, None]; k, scale, _ = _gamma_ml(t[:30])
    np.testing.assert_allclose(s, special.ndtri(special.gammainc(k, t / scale))[:, 0], atol=2e-3)


def test_exact_thresholds():
    x = daily("1981-01-01", "2010-12-31", 20.0); x[0], x[1], x[2] = 35.0, 34.9, 35.1; x.attrs["units"] = "degC"
    assert float(indices.compute_annual_indices(x.to_dataset(name="tasmax"), which=["TXge35"])["TXge35"][0, 0, 0]) == 2
    pr = daily("1981-01-01", "2010-12-31", 1.0); pr[::10] = 50.0                  # exactly 1 mm is a wet day
    r = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["PRCPTOT", "R95pTOT", "R95p"])
    assert float(r["PRCPTOT"][0, 0, 0]) == 37 * 50 + 328 and float(r["R95p"][0, 0, 0]) == 0       # 50 mm is the percentile itself
    pr[4] = 100.0
    r = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["PRCPTOT", "R95pTOT"])
    assert float(r["R95pTOT"][0, 0, 0]) == pytest.approx(100 * 100 / float(r["PRCPTOT"][0, 0, 0]))


def test_hidden_gaps_and_empty_months_are_refused():
    d = daily().to_dataset(name="pr")
    with pytest.raises(ValueError, match="missing"):
        indices.compute_annual_indices(d.isel(time=np.arange(d.sizes["time"]) != 500), which=["CDD"])
    with pytest.raises(ValueError, match="wet_months"):
        indices.compute_annual_indices(d, which=["CDD"], wet_months=[])


def test_unchanging_series_has_zero_trend():
    y = xr.DataArray(np.full(30, 250.0), dims="year", coords={"year": np.arange(1981, 2011)})
    for m in ("original", "hamed_rao"):
        t = variability.trend(y, m); assert float(t.slope_per_decade) == 0 and float(t.p_value) == 1


def test_cdd_leaves_out_the_first_year():
    pr = daily("1981-01-01", "1983-12-31", 5.0); pr[:20] = 0.0           # this spell may have begun in 1980
    f = lambda **k: indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["CDD"], cal=("1981-01-01", "1983-12-31"), **k)["CDD"].time.dt.year.values.tolist()
    assert f() == [1982, 1983] and f(wet_months=[6, 7, 8]) == [1981, 1982, 1983]      # January outside the season: nothing is cut off


def test_wet_day_indices():
    pr = daily("1981-01-01", "1982-12-31", 0.0); pr[:10] = 1.0; pr[10:15] = 20.0; pr[15] = 0.99
    r = indices.compute_annual_indices(pr.to_dataset(name="pr"), which=["R1mm", "R20mm", "SDII"], cal=("1981-01-01", "1982-12-31"))
    assert [float(r[k][0, 0, 0]) for k in ("R1mm", "R20mm")] == [15, 5] and abs(float(r["SDII"][0, 0, 0]) - 110 / 15) < 1e-5
    assert np.isnan(float(r["SDII"][1, 0, 0])) and float(r["R1mm"][1, 0, 0]) == 0           # a year without wet days


def test_seasons_across_the_year_end():
    pr = daily("1981-01-01", "1984-12-31", 1.0); pr[pr.time.dt.month.isin([10, 11, 12]).values & (pr.time.dt.year == 1982).values] = 3.0
    y = variability.period_values(pr, "ONDJ")
    assert y.year.values.tolist() == [1982, 1983, 1984] and y[:, 0, 0].values.tolist() == [123, 92 * 3 + 31, 123]
    assert variability.period_values(pr, "FMAM")[:, 0, 0].values.tolist() == [120, 120, 120, 121]


def test_cv_change_ignores_a_change_of_the_mean():
    rng = np.random.default_rng(1); z = rng.standard_normal((45, 400, 1)) * 0.2 + 1
    a = z.copy(); a[30:] *= 3                                      # three times wetter, same relative variability
    b = z.copy(); b[30:] = 1 + (z[30:] - 1) * 3                    # three times more variable
    da = lambda v: xr.DataArray(v, dims=("year", "latitude", "longitude"), coords={"year": np.arange(1981, 2026), "latitude": np.arange(400), "longitude": [0]})
    x, w = variability.cv_change(da(a), n=300), variability.cv_change(da(b), n=300)
    assert 0.02 < float((x.cv_change_p < 0.05).mean()) < 0.09 and float((w.cv_change_p < 0.05).mean()) > 0.95      # about 5 % false alarms
    v = da(a).values[:, 0, 0]; cv = lambda q: 100 * q.std(ddof=1) / q.mean()
    assert abs(float(x.cv_change[0, 0]) - (cv(v[30:]) - cv(v[:30]))) < 1e-3


def test_drought_baseline_has_349_months():
    from climate import drought
    t = pd.date_range("1981-01-01", "2015-12-01", freq="MS"); rng = np.random.default_rng(2)
    spi = drought.monthly_spi12(xr.DataArray(rng.gamma(2, 40, (len(t), 1, 1)), dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.0], "longitude": [0.0]}))
    b, s = spi.sel(time=slice("1981", "2010")).values.ravel(), spi.sel(time=slice("2011", "2015")).values.ravel()
    assert np.isfinite(b).sum() == 349 and np.isfinite(s).sum() == 60
    want = 100 * (s <= -1).mean() - 100 * (b[np.isfinite(b)] <= -1).mean()
    assert abs(float(drought.summary(spi, 2011, 2015)["change_pct_months_le_1"][0, 0]) - want) < 1e-4


def test_hamed_rao_equals_the_library_but_never_narrows():
    import pymannkendall as mk
    from scipy.stats import theilslopes
    rng = np.random.default_rng(3); v = rng.gamma(1.5, 60, (45, 300)); v[:, 100:200] = np.round(v[:, 100:200] / 50) * 50      # many ties
    for t in range(1, 45):
        v[t, 200:] = 0.6 * v[t - 1, 200:] + 0.4 * v[t, 200:]                                                                 # autocorrelation
    years = np.arange(1981, 2026)
    r = variability.trend(xr.DataArray(v, dims=("year", "cell"), coords={"year": years}), "hamed_rao")
    with np.errstate(invalid="ignore"):
        lib = np.array([mk.hamed_rao_modification_test(x).p for x in v.T])
    plain = np.array([mk.original_test(x).p for x in v.T])
    np.testing.assert_allclose(r.slope_per_decade.values, [theilslopes(x, years)[0] * 10 for x in v.T], atol=1e-9)
    np.testing.assert_allclose(r.p_value.values, np.fmax(lib, plain), atol=1e-9)
    assert (lib > plain + 1e-6).sum() > 50 and (lib < plain - 1e-6).sum() > 10          # both cases occur in this test


def test_map_names_show_the_period_of_the_map(tmp_path, monkeypatch):
    from climate import analysis, maps
    monkeypatch.setattr(maps, "OUTPUTS", tmp_path)
    lat, lon = np.arange(-3, 3, 0.25) + 0.125, np.arange(20, 26, 0.25) + 0.125
    t = pd.to_datetime([f"{y}-01-01" for y in range(1981, 2026)]); v = np.random.default_rng(0).uniform(5, 300, (45, len(lat), len(lon)))
    da = xr.DataArray(v, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": lat, "longitude": lon}, attrs={"units": "days", "region": "Box"})
    f = tmp_path / "indices/box/CDD_1981_2025.nc"; analysis.save(da.to_dataset(name="CDD"), f)
    r = maps.make_map(str(f), None, 2011, 2025, pdf=True, work="Dry spells: São Tomé & co."); day = date.today().isoformat()
    folder = tmp_path / "maps" / f"{day}_Dry-spells-Sao-Tome-co"; assert Path(r["folder"]) == folder
    assert {x.name for x in folder.iterdir()} == {f"{day}_Box_CDD_mean_2011-2025.png", f"{day}_Box_CDD_mean_2011-2025.pdf"} and Path(r["pdf"]).exists()
    s = da[0].drop_vars("time"); ds = xr.Dataset({"slope_per_decade": (s - 150).assign_attrs(units="mm/decade", long_name="Sen's slope 1985-2025", period="1985-2025"), "p_value": s * 0 + 0.5,
                                                 "significant": (s.dims, np.where(s.values > 100, 0, -1).astype("int8"))}, attrs={"region": "Box", "variable": "rainfall", "season": "DJF"})
    f = tmp_path / "variability/box/rainfall_DJF_1981_2025_trend1985-2025_hamed_rao.nc"; analysis.save(ds, f)
    assert Path(maps.make_map(str(f), work="Dry spells: São Tomé & co.")["map"]) == folder / f"{day}_Box_rainfall_DJF_trend-per-decade_1985-2025.png"      # the same work: the same folder
    assert Path(maps.make_map(str(f))["folder"]).name == f"{day}_Box-maps"
    with pytest.raises(ValueError, match="short name"):
        maps.make_map(str(f), work="../ ??")


def test_every_map_of_the_collection_gets_its_own_name():
    from climate import maps, names, publication
    used = {}
    for path, variable, years in publication.collection():
        p = Path(path) if Path(path).is_absolute() else maps.OUTPUTS / path
        if not p.exists():
            pytest.skip("the results are not on this computer")
        with xr.open_dataset(p) as d:
            n = names.map_name(p.stem, d.attrs, maps.region_of(d, d[variable], p), variable, years, d[variable].attrs.get("period"))
        assert n not in used, (n, used[n], path); used[n] = path
        assert re.fullmatch(r"\d{4}-\d\d-\d\d_Africa(_[A-Za-z0-9-]+)+", n) and len(n) < 110, n


def test_names_of_work_folders_and_reports():
    from climate import names
    day = names.today()
    assert names.report_name("Rainfall in Kenya: trends", "Kenya") == f"{day}_Rainfall-in-Kenya-trends" and names.report_name("Rainfall trends", "Kenya") == f"{day}_Kenya_Rainfall-trends"
    assert names.report_name("Nigeria rainfall", "Niger") == f"{day}_Niger_Nigeria-rainfall" and names.report_name("تقرير", "Kenya") == f"{day}_Kenya_Climate-report"
    long = names.slug("word " * 40); assert len(long) <= 60 and long.endswith("word") and len(names.slug("x" * 200)) == 60


def _events_by_hand(x, first):
    """Slow and simple version of drought.events for one series: list of (start, end, sum) of every event."""
    found, i = [], 0
    while i < len(x):
        if x[i] >= 0:
            i += 1
            continue
        j = i
        while j < len(x) and x[j] < 0:
            j += 1
        if any(x[k] <= -1 for k in range(max(i, first), j)):
            found.append((i, j - 1, -x[i:j].sum()))
        i = j
    return found


def test_drought_events_equal_a_simple_count():
    rng = np.random.default_rng(3)
    v = np.zeros((240, 60))
    for i in range(1, 240):
        v[i] = 0.9 * v[i - 1] + rng.normal(0, 0.45, 60)
    r = drought.events(v, 60, np.arange(240))
    for c in range(60):
        e = _events_by_hand(v[:, c], 60)
        assert r["events"][c] == len(e) and r["event_months"][c] == sum(b - a + 1 for a, b, _ in e)
        if e:
            a, b, _ = max(e, key=lambda q: q[1] - q[0])
            assert (r["longest_event"][c], r["longest_event_start"][c], r["longest_event_end"][c]) == (b - a + 1, a, b)
            assert np.isclose(r["max_severity"][c], max(q[2] for q in e)) and np.isclose(r["longest_event_mean"][c], v[a:b + 1, c].mean())
            assert np.isclose(r["longest_event_minimum"][c], v[a:b + 1, c].min()) and r["ongoing"][c] == (e[-1][1] == 239)
    # one event can hold two runs at or below -1: fewer events than runs
    one = drought.events(np.array([[0.1], [-1.2], [-0.5], [-1.1], [0.0], [-0.9], [0.2]]), 0, np.arange(7))
    assert one["events"][0] == 1 and one["longest_event"][0] == 3


def test_contradicting_drought_results_are_refused():
    t = pd.date_range("1981-01-01", "2025-12-01", freq="MS")
    x = np.random.default_rng(1).normal(0, 1, (len(t), 2, 2)); x[:11] = np.nan
    spi = xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0, 1], "longitude": [0, 1]})
    good = drought.summary(spi, 2011, 2025)
    s = spi.sel(time=slice("2011", "2025"))
    months = drought.events(spi.values[11:], len(t) - 11 - 180, np.arange(len(t) - 11))["event_months"]
    land = np.ones((2, 2), bool)
    drought.check(s, good, months, land)
    with pytest.raises(RuntimeError, match="contradict"):
        drought.check(s, good.assign(events=good.events * 0), months, land)


def test_spells_are_counted_once():
    dry = np.zeros((60, 2), bool)
    dry[5:12, 0] = dry[20:36, 0] = True             # 7 and 16 days
    dry[0:6, 1] = True                              # 6 days
    assert rainy_season.spells(dry).T.tolist() == [[16, 2, 1, 1], [6, 0, 0, 0]]


def test_rainy_season_across_the_year_end():
    """Southern Africa Nov-Mar: a spell across 31 December is one spell, and dry days outside the season do not count."""
    def load(y):
        x = daily(f"{y}-01-01", f"{y}-12-31", 5.0)
        x.loc[{"time": slice(f"{y}-04-01", f"{y}-10-31")}] = 0
        if y == 2001:
            x.loc[{"time": slice("2001-12-22", None)}] = 0          # 10 days
        if y == 2002:
            x.loc[{"time": slice("2002-01-01", "2002-01-08")}] = 0  # 8 days more
        return x
    r = rainy_season.yearly_spells(load, np.full(load(2001).shape[1:], 6), 2001, 2003)
    assert np.isnan(r.longest.sel(year=2001)).all()                 # its November and December are unknown
    assert (r.longest.sel(year=2002) == 18).all() and (r.spells_15.sel(year=2002) == 1).all() and (r.longest.sel(year=2003) == 0).all()


def test_rainy_season_zones():
    z = lambda iso, lat, lon: rainy_season.ZONES[rainy_season.zone_of(iso, np.array([lat]), np.array([lon]))[0]][0]
    assert z("NER", 13.5, 2.1) == "Sahel and Sudan belt" and z("GHA", 5.6, -0.2) == "Guinea coast" and z("ETH", 9.0, 38.7) == "Ethiopian highlands"
    assert z("ETH", 5.0, 44.0) == "Horn and equatorial East Africa" and z("KEN", -1.3, 36.8) == "Horn and equatorial East Africa"
    assert z("ZMB", -15.4, 28.3) == "Southern Africa" and z("ZAF", -33.9, 18.4) == "South-western Cape" and z("COD", -11.7, 27.5) == "Southern Africa"
    assert z("CAF", 4.4, 18.6) == z("CAF", 9.0, 21.0) == "Sahel and Sudan belt" and z("COD", 3.5, 20.0) == "Central Africa"


def test_spi12_without_variation_has_no_value():
    """Totals that hardly change (a climatology used as filling) can not be fitted; the fit once ran on without end there."""
    t = pd.date_range("1981-01-01", "2012-12-01", freq="MS"); rng = np.random.default_rng(3)
    x = np.stack([np.full(len(t), 50.0), 50 + rng.normal(0, 1e-6, len(t)), rng.gamma(2, 25, len(t))], 1)[:, None]
    z = drought.monthly_spi12(xr.DataArray(x, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.0], "longitude": [0.0, 1.0, 2.0]}))
    assert np.isnan(z.values[:, 0, :2]).all() and np.isfinite(z.values[11:, 0, 2]).all()


def test_spei_log_logistic_against_known_distribution():
    """Exact quantiles of a known log-logistic distribution must give the normal quantiles back; values beyond its limit give -3."""
    from scipy import stats
    f = (np.arange(1, 4001) - 0.5) / 4000; c, loc, scale = 6.0, -900.0, 700.0
    x = stats.fisk.ppf(f, c, loc, scale)[:, None]; p = np.array([0.02, 0.2, 0.5, 0.9, 0.99])
    z = indices.log_logistic_index(np.r_[stats.fisk.ppf(p, c, loc, scale), -2000.0][:, None], x)[:, 0]
    np.testing.assert_allclose(z[:5], stats.norm.ppf(p), atol=0.02); assert z[5] == -3
    np.testing.assert_allclose(indices.log_logistic_index(-x[[79, 2000]], -x)[:, 0], -indices.log_logistic_index(x[[79, 2000]], x)[:, 0], atol=1e-6)      # negative skew
    assert np.isnan(indices.log_logistic_index(np.ones((3, 1)), np.ones((30, 1)))).all()


def test_warm_spells_known_answer():
    """Six hot days in a row count, five do not; a day with Tmin above Tmax does not remove SPEI."""
    t = pd.date_range("1981-01-01", "2012-12-31"); rng = np.random.default_rng(5)
    tx = 30 + rng.normal(0, 1, len(t)); y12 = t.year == 2012; tx[y12] = 25.0
    at = np.flatnonzero(y12); tx[at[50:56]] = 45; tx[at[100:105]] = 45; tx[at[200:210]] = 45
    d = lambda v, n: xr.DataArray(v[:, None].astype("float32"), dims=("time", "cell"), coords={"time": t, "latitude": ("cell", [5.0], {"units": "degrees_north", "standard_name": "latitude"})}, name=n)
    tn = tx - 10; tn[4000] = tx[4000] + 0.4
    r = indices.compute_annual_indices(xr.Dataset({"tasmax": d(tx, "tasmax"), "tasmin": d(tn, "tasmin"), "pr": d(rng.gamma(0.5, 6, len(t)), "pr")}), which=["WSDI", "SPEI12", "TXx"])
    assert float(r["WSDI"].sel(time="2012").squeeze()) == 16 and float(r["TXx"].sel(time="2012").squeeze()) == 45
    s = r["SPEI12"].squeeze(); assert s.sizes["time"] == 32 and np.isfinite(s).all() and abs(float(s[:30].mean())) < 0.1 and 0.85 < float(s[:30].std()) < 1.15


def test_extremely_strong_trends_stay_significant():
    y = np.arange(1981, 2026.); slope, p = variability._hamed_rao(np.arange(45.)[:, None], y); assert slope[0] == 10 and 0 < p[0] < 1e-18
    sig, limit = variability.fdr(np.array([0., .5]), np.ones(2, bool)); assert sig.tolist() == [True, False] and limit == 0
    assert not variability.fdr(np.array([.4, .5]), np.ones(2, bool))[0].any()
    assert variability.fdr(np.array([0., 0.]), np.array([False, True]))[0].tolist() == [False, True]


def test_grid_confidence_limits_equal_those_of_one_series():
    y = np.arange(1981, 2026); v = np.random.default_rng(4).normal(0, 1, (45, 12)) + np.linspace(0, 2, 45)[:, None]
    t = variability.trend(xr.DataArray(v.reshape(45, 3, 4), dims=("year", "latitude", "longitude"), coords={"year": y}), "hamed_rao")
    for k in range(12):
        one = variability.sen_interval(v[:, k], y); a = {n: float(t[n].values.ravel()[k]) for n in t}
        assert (a["slope_per_decade"], a["slope_low"], a["slope_high"], a["p_value"]) == pytest.approx((one["slope"], one["low"], one["high"], one["p"])) and a["slope_low"] < a["slope_per_decade"] < a["slope_high"]
        s = np.sort([(v[j, k] - v[i, k]) / (j - i) for i in range(45) for j in range(i + 1, 45)]) * 10; assert min(abs(s - one["low"])) < 1e-9 and min(abs(s - one["high"])) < 1e-9


def test_trend_for_other_periods():
    y = np.arange(1981, 2026); v = np.where(y < 1991, 0., (y - 1991.) * .1) + np.random.default_rng(0).normal(0, .01, 45)
    r = variability.sensitivity(xr.DataArray(v, dims="year", coords={"year": y}))
    assert [q["years"] for q in r] == ["1981-2025", "1985-2025", "1991-2025", "1981-2020", "1985-2020", "1991-2020"] and r[2]["slope"] == pytest.approx(1, abs=.02) and r[0]["slope"] < r[2]["slope"]


def test_area_in_drought_by_month():
    t = pd.date_range("2000-01-01", periods=3, freq="MS"); v = np.array([[[np.nan] * 3], [[-1., -2.5, 0.]], [[-1.6, .5, .5]]])
    x = drought.extent(xr.DataArray(v, dims=("time", "latitude", "longitude"), coords={"time": t}), [1., 3., 4.])
    assert np.isnan(x.iloc[0, :3]).all() and x.iloc[0, 3] == 0 and x.iloc[1].tolist() == pytest.approx([50, 37.5, 37.5, 100]) and x.iloc[2].tolist() == pytest.approx([12.5, 12.5, 0, 100]) and list(x.index)[-1] == "2000-03"


def monthly_rain(means, seed=0, years=45, cells=3):
    t = pd.date_range("1981-01-01", periods=12 * years, freq="MS"); m = np.asarray(means, float)[t.month.values - 1][:, None, None]
    return xr.DataArray(np.random.default_rng(seed).gamma(2, 1, (len(t), 1, cells)) * m / 2, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.], "longitude": np.arange(float(cells))}, attrs={"units": "mm"})


@pytest.mark.parametrize("n", [1, 3, 6, 9, 12, 24, 48])
def test_spi_of_every_length_equals_scipy(n):
    from scipy import stats
    x = monthly_rain([80] * 12, n); s = drought.monthly_spi(x, n); assert s.name == f"SPI{n}" and np.isnan(s.values[:n - 1]).all() and np.isfinite(s.values[n - 1:]).all()
    q = x[:, 0, 0].to_pandas().rolling(n).sum()
    for month in (1, 9):
        y = q[q.index.month == month].dropna(); ref = y[:"2010"]; k, _, scale = stats.gamma.fit(ref, floc=0); want = stats.norm.ppf(stats.gamma.cdf(y, k, scale=scale)); want = want if n == 12 else np.clip(want, -3, 3)
        assert np.abs(s[:, 0, 0].to_pandas()[y.index].values - want).max() < 1e-3 and np.nanmax(np.abs(s)) <= (3 if n != 12 else 9)
    with pytest.raises(ValueError, match="available for"): drought.monthly_spi(x, 5)


def test_dry_season_has_no_spi_and_ends_an_event():
    rain = [0, 0, 0, 5, 40, 100, 150, 180, 90, 20, 0, 0]; x = monthly_rain(rain)                     # a Sahel year
    s = drought.monthly_spi(x, 3); has = {m: bool(np.isfinite(s[s.time.dt.month == m][1:]).all()) for m in range(1, 13)}
    assert [m for m in has if has[m]] == [5, 6, 7, 8, 9, 10, 11] and all(np.isnan(s[s.time.dt.month == m]).all() for m in has if not has[m])    # Dec: 20 mm, Apr: 5 mm, May: 45 mm
    assert np.isfinite(drought.monthly_spi(x, 12)[11:]).all()
    d = drought.summary(s, 2011, 2025, n=3).isel(latitude=0); assert (d.months_used == 7).all() and np.isnan(d.latest).all() and (d.longest_event <= 7).all() and "SPI-3" in d.events.attrs["long_name"]
    v = s[-180:, 0, 0].values; v = v[np.isfinite(v)]; assert len(v) == 15 * 7 and float(d.pct_months_le_1[0]) == pytest.approx(100 * (v <= -1).mean(), abs=1e-3)
    e = drought.extent(s, np.ones(3)); assert e.loc["2015-02", "pct_area_with_value"] == 0 and np.isnan(e.loc["2015-02", "pct_area_le_1"]) and e.loc["2015-08", "pct_area_with_value"] == 100


def test_many_rainless_totals_have_no_spi():
    x = monthly_rain([60] * 12); r = np.random.default_rng(3).random((45, 3)); v = x.values
    for c, share in enumerate((0, .05, .3)):
        i = np.arange(6, 540, 12); v[i[np.argsort(r[:30, c])[:round(share * 30)]], 0, c] = 0           # rainless Julys in the baseline
    july = drought.monthly_spi(x, 1)[6::12, 0]; assert np.isfinite(july[:, :2]).all() and np.isnan(july[:, 2]).all()
    v[-6, 0, 0] = 0; assert float(drought.monthly_spi(x, 1)[-6, 0, 0]) == -3                          # the first rainless July on record: extreme, but not an impossible -8.2


def test_names_of_spi_lengths():
    from climate import names
    assert drought.scale_of("SPI3") == 3 and drought.scale_of("SPEI12") == 12 and drought.scale_of("CDD") is None and drought.scale_of(None) is None
    assert [drought.window(n, m) for n, m in ((1, 9), (3, 9), (3, 1), (12, 12), (12, 9), (24, 12))] == ["September", "July-September", "November-January", "January-December", "October-September", "the 24 months to December"]
    a = names.map_name("SPI3_September_1981_2025", {"month": 9}, "Kenya", "SPI3", (2025, 2025), None); assert a.endswith("Kenya_September_SPI3_2025")
    assert names.map_name("SPI6_monthly_2011_2025", {"variable": "SPI6", "season": "2011-2025"}, "Kenya", "events", None, None).endswith("Kenya_SPI6_events_2011-2025")
