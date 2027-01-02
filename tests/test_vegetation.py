"""Vegetation from NDVI, on made-up values with known answers and against a plain recalculation."""
import sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, captions, config, jobs, maps, regions, vegetation as V
LAT, LON = np.arange(-30.375, -28.5, .25), np.arange(27.125, 29.5, .25)
T = pd.date_range("1982-01-01", "2022-12-01", freq="MS")


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Lesotho: greenest in January, least green in July, rising by 0.02 a decade, with noise; one column of cells is bare."""
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    for m in (V, analysis, maps, jobs): monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out", raising=False)
    monkeypatch.setattr(analysis, "DATA", tmp_path / "data", raising=False)
    rng = np.random.default_rng(4)
    x = .4 + .2 * np.cos(2 * np.pi * (T.month.values - 1) / 12)[:, None, None] + .002 * (T.year.values - 1982)[:, None, None] + rng.normal(0, .01, (len(T), len(LAT), len(LON)))
    x[:, :, 5] = .05
    c = {"time": T, "latitude": LAT, "longitude": LON}
    ds = xr.Dataset({"ndvi": (tuple(c), x.astype("float32")), "filled": (tuple(c), np.full(x.shape, 10, "float32"))}, coords=c)
    V.file().parent.mkdir(parents=True); V._write(ds, V.file())
    return ds


def test_growing_season_crosses_new_year():
    clim = np.array([.6, .58, .55, .45, .3, .25, .2, .22, .3, .42, .5, .57])[:, None]          # greenest in January, least green in July
    grows, begins = V.growing_months(clim); assert begins[0] == 7 and [m + 1 for m in np.nonzero(grows[:, 0])[0]] == [1, 2, 3, 4, 10, 11, 12]
    flat, b = V.growing_months(np.full((12, 1), .7)); assert flat.all() and b[0] == 0        # evergreen: every month
    x = np.zeros((3, 12, 1)); x[1, 9:] = 1; x[2, :4] = 1                       # green from October of the 2nd year to April of the 3rd
    assert np.allclose(V.by_season(x, grows, begins, V._mean)[:, 0], [np.nan, 0, 1], equal_nan=True)     # one season, with the number of its January


def test_condition_index_runs_from_0_to_100_in_every_month():
    x = np.random.default_rng(1).random((41, 12, 7)); v = V.condition(x)
    assert np.allclose(v.min(0), 0) and np.allclose(v.max(0), 100) and np.isnan(V.condition(np.ones((5, 12, 1)))).all()
    i = np.argsort(x[:, 3, 2]); assert (np.diff(v[i, 3, 2]) >= 0).all()


def test_months_without_an_index_are_not_counted_as_good():
    use = np.ones((12, 3), bool); v = np.full((12, 3), 80.); v[:3, 0] = 10; v[9:, 0] = np.nan; v[:, 1] = np.nan; v[:4, 2] = np.nan
    assert np.allclose(V._poor(v, use), [100 * 3 / 9, np.nan, np.nan], equal_nan=True) and np.allclose(V._mean(v, use), [(30 + 480) / 9, np.nan, np.nan], equal_nan=True) and V._known(v, use).round().tolist() == [75, 0, 67]


def test_land_that_never_changes_has_no_share_of_poor_months(made):
    x = made.ndvi.values; x[:, :, 6] = .5; V._write(made.assign(ndvi=(made.ndvi.dims, x)), V.file()); r = V.analyze("Lesotho"); ds = xr.load_dataset(r["grid_file"]); c = ds.sel(longitude=LON[6])
    seen = c["mean"].notnull().values; assert seen.any() and c.poor_months.isnull().all() and c.poor_months_recent.isnull().all() and c.vci.isnull().all() and (c.vci_coverage.values[seen] == 0).all() and (c.exclusion.values[seen] == analysis.OTHER).all()
    assert (ds.sel(longitude=LON[3]).vci_coverage.dropna("latitude") == 100).all() and r["vci_months_with_value_pct"] < 100


def test_a_fixed_reference_period_of_the_index(made):
    x = np.arange(41.)[:, None, None] * np.ones((1, 12, 1)); v = V.condition(x, slice(0, 29))[:, 0, 0]; assert v[0] == 0 and v[14] == pytest.approx(50) and (v[28:] == 100).all()      # greener than ever in the reference: 100
    a, b = V.analyze("Lesotho"), V.analyze("Lesotho", vci_reference=[1982, 2010]); assert a["vci_reference"] == "1982-2022" and b["vci_reference"] == "1982-2010" and a["grid_file"] != b["grid_file"]
    with xr.open_dataset(a["grid_file"]) as p, xr.open_dataset(b["grid_file"]) as q: assert p.attrs["signature"] != q.attrs["signature"] and float(q.vci.mean()) > float(p.vci.mean()) and np.allclose(p["mean"], q["mean"], equal_nan=True)
    with xr.open_dataset(b["grid_file"]) as q: assert "1982–2010" in " ".join(captions._method(q, "vci", type("p", (), {})))
    for bad in ([1982, 1990], [1979, 2010], [2000], "x"):
        with pytest.raises(ValueError, match="vci_reference"): V.plan("Lesotho", 2011, 2022, None, bad)


def plain(x):
    """One cell, month by month."""
    s = pd.Series(x, T); clim = s["1982":"2010"].groupby(s["1982":"2010"].index.month).mean(); low, high = clim.min(), clim.max()
    grow = [m for m in range(1, 13) if clim[m] >= low + .5 * (high - low)]; begin = clim.idxmin() % 12 + 1
    vci = s.groupby(s.index.month).transform(lambda q: 100 * (q - q.min()) / (q.max() - q.min()))
    out = {}
    for y in range(1982, 2023):
        t = pd.date_range(f"{y if begin <= 7 else y - 1}-{begin:02d}-01", periods=12, freq="MS")
        if t[0] >= T[0] and t[-1] <= T[-1]:
            g = [q for q in t if q.month in grow]; out[y] = s[g].mean(), vci[g].mean(), 100 * (vci[g] < 35).mean()
    return pd.DataFrame(out, ["green", "vci", "poor"]).T


def test_the_result_is_that_of_a_plain_recalculation(made):
    r = V.analyze("Lesotho"); ds = xr.load_dataset(r["grid_file"]); assert r["baseline"] == "1982-2010" and r["vci_of_year"]["year"] == 2022
    at = np.argwhere(ds["mean"].notnull().values); assert len(at) > 20
    for i, j in at[::9]:
        lat, lon = float(ds.latitude[i]), float(ds.longitude[j]); q = plain(made.ndvi.sel(latitude=lat, longitude=lon).values.astype(float)); get = lambda k: float(ds[k][i, j])
        old, new = q.loc[:2010], q.loc[2011:2022]
        for k, want in {"mean": old.green.mean(), "mean_recent": new.green.mean(), "change": new.green.mean() - old.green.mean(), "poor_months": old.poor.mean(), "poor_months_recent": new.poor.mean(), "vci": q.vci[2022]}.items():
            assert get(k) == pytest.approx(want, rel=2e-4, abs=2e-5), k
        y = q.green; slopes = [(y[b] - y[a]) / (b - a) for a in y.index for b in y.index if b > a]; assert get("slope_per_decade") == pytest.approx(10 * np.median(slopes), rel=1e-3)
    assert r["trend"]["area_greening_significant_pct"] == 100 and r["trend"]["median_pct_per_decade"] == pytest.approx(100 * .02 / r["growing_season_ndvi"]["baseline"], abs=.4)
    bare = ds.sel(longitude=LON[5]); assert bare["mean"].isnull().all() and (bare.exclusion == analysis.BARE_LAND).any() and r["filled_or_cloudy_values_pct"] == 10
    t = pd.read_csv(r["series_file"]); assert list(t.year) == list(range(1982, 2023)) and t.growing_season_ndvi.isna().sum() == 1     # the season that began in 1981


def test_maps_and_their_words(made):
    r = V.analyze("Lesotho"); f = Path(r["grid_file"])
    for v in ("vci", "slope_pct_per_decade", "growing_months"): assert Path(maps.make_map(str(f), v)["map"]).stat().st_size > 20000
    from climate import publication
    for v, want in {"vci": "least green (0) and the greenest (100)", "change_pct": "was not tested", "growing_months": "amount or the quality of forage"}.items():
        L = publication.layers(f, v); words = captions.caption(L); assert want in words and "ends in 2022" in words and "zenodo.8253971" in words and captions.alt_text(L)
    with pytest.MonkeyPatch.context() as m:
        said = []; real = maps.textwrap.wrap; m.setattr(maps.textwrap, "wrap", lambda t, *a, **k: said.append(t) or real(t, *a, **k)); maps.make_map(str(f), "slope_per_decade", work="b")
    assert any("Hamed-Rao correction" in t for t in said)
    assert maps.class_limits(np.linspace(84, 96, 50), [20, 35, 50, 65, 80], maps.CONDITION, "vci") == [20, 35, 50, 65, 80]           # brown must mean poor on every map
    with xr.open_dataset(f) as ds: assert captions.sources(ds) == ["NDVI"] and "zenodo.8253971" in captions.source_line(ds)


def test_wrong_requests(made):
    for k in (dict(end_year=2023), dict(start_year=2005), dict(start_year=2020), dict(year=1981), dict(region="Atlantis")):
        with pytest.raises(ValueError): V.analyze(**{"region": "Lesotho"} | k)
    V.file().unlink()
    with pytest.raises(ValueError, match="dataset='ndvi'"): V.analyze("Lesotho")


def test_a_file_of_the_source_lands_on_the_right_cells(tmp_path):
    import rasterio; from rasterio.transform import from_origin
    row, col = np.mgrid[0:2160, 0:4320]; x = ((row // 3) % 700 + (col // 3) % 300).astype("uint16"); q = np.zeros_like(x)
    lat, lon = config.grid(); i, j = 100, 50; r, c = round((90 - lat[i]) * 12 - 1.5), round((lon[j] + 180) * 12 - 1.5)          # first of the nine small cells
    x[r:r + 3, c:c + 2] = 65535; x[r, c + 3:c + 6] = 65535; q[r + 1, c + 3] = 10; q[r, c + 6] = 1       # six of nine missing; three missing and one of six interpolated; a good one
    f = tmp_path / "PKU_x_20000101.tif"
    with rasterio.open(f, "w", driver="GTiff", height=2160, width=4320, count=2, dtype="uint16", crs=4326, transform=from_origin(-180, 90, 1 / 12, 1 / 12), compress="deflate") as g: g.write(x, 1); g.write(q, 2)
    with zipfile.ZipFile(tmp_path / "a_2000_2000.zip", "w") as z: z.write(f, f.name)
    v, bad = V.read_half(f"/vsizip/{(tmp_path / 'a_2000_2000.zip').as_posix()}/{f.name}", 2000); assert v.shape == (len(lat), len(lon))
    want = lambda a, b: ((round((90 - lat[a]) * 4 - .5) % 700) + (round((lon[b] + 180) * 4 - .5) % 300)) / 1000
    for a, b in ((0, 0), (len(lat) - 1, len(lon) - 1), (i, j + 1), (i + 3, j)): assert v[a, b] == pytest.approx(want(a, b), abs=1e-6)
    assert np.isnan(v[i, j]) and bad[i, j + 1] == pytest.approx(100 / 6) and bad[i, j + 2] == 0
    with pytest.raises(RuntimeError, match="lacks 23 half-months"): V.read_zip(tmp_path / "a_2000_2000.zip")
