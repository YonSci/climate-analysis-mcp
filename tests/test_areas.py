"""Outlines from files, places as regions, and several regions in one request, on small made-up data."""
import csv, json, sys, zipfile
from pathlib import Path
import geopandas as gpd, numpy as np, pandas as pd, pytest, xarray as xr
from shapely.geometry import LineString, Point, box
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, areas, compare, config, download, jobs, maps, quality, regions
from climate.report.request import ReportRequest, resolve
LAT, LON = np.arange(-29.875, -29, .25), np.arange(27.875, 29, .25)
TWO = gpd.GeoDataFrame({"basin": ["Upper Mara", "Lower Mara"], "code": [1, 2]}, geometry=[box(35, -2, 35.5, -1), box(35.5, -2, 36, -1)], crs=4326)


@pytest.fixture
def data(tmp_path, monkeypatch):
    for m in (analysis, config, quality, download):
        monkeypatch.setattr(m, "DATA", tmp_path / "data", raising=False)
    for m in (analysis, jobs, maps, compare):
        monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out", raising=False)
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "out/jobs"); (tmp_path / "out/jobs").mkdir(parents=True); regions._own_area.cache_clear()
    return tmp_path


# ------------------------------------------------------------------ outlines

def zipped(folder, g, prj=True):
    g.to_file(folder / "b.shp"); z = folder / "b.zip"
    with zipfile.ZipFile(z, "w") as h:
        for f in folder.glob("b.*"):
            if f.suffix != ".zip" and (prj or f.suffix != ".prj"): h.write(f, f"inner/{f.name}")
    return z


@pytest.mark.parametrize("kind", ["geojson", "kml", "gpkg", "shp", "zip", "utm"])
def test_every_format_gives_the_same_area(data, kind):
    f = data / f"b.{kind}"
    if kind == "zip": f = zipped(data, TWO)
    elif kind == "utm": f = data / "u.shp"; TWO.to_crs(32736).to_file(f)              # metres are turned into degrees
    else: TWO.to_file(f, driver={"geojson": "GeoJSON", "kml": "KML", "gpkg": "GPKG", "shp": None}[kind])
    r = areas.add_area(str(f), "Mara basin"); assert r["areas"][0]["region"] == "area:Mara_basin" and "split_by" in r["next"]
    rid, label, iso = regions.resolve("area:Mara_basin"); assert (rid, label) == ("area_Mara_basin", "Mara basin")
    assert regions.area(iso) == pytest.approx(regions.area(regions.resolve("bbox:-2,35,-1,36")[2]), rel=2e-3) and r["areas"][0]["land_km2"] == pytest.approx(regions.area(iso) / 1e6, abs=1)


def test_one_area_for_each_value_of_a_column(data):
    f = data / "b.geojson"; TWO.to_file(f, driver="GeoJSON")
    r = areas.add_area(str(f), split_by="basin"); assert [q["region"] for q in r["areas"]] == ["area:Lower_Mara", "area:Upper_Mara"]
    assert len(areas.add_area(str(f), "M", split_by="code", values=["2"])["areas"]) == 1 and regions.resolve("area:M_2")[1] == "M 2"
    with pytest.raises(ValueError, match="already an area"): areas.add_area(str(f), "upper mara")                       # Windows does not tell capitals apart
    before = regions.resolve("area:M_2")[2]; areas.add_area(str(f), "M_2", overwrite=True); assert regions.resolve("area:M_2")[2] != before
    with pytest.raises(ValueError, match="The file has: basin, code"): areas.add_area(str(f), "x", split_by="nome")
    with pytest.raises(ValueError, match="no value 9"): areas.add_area(str(f), "x", split_by="code", values=["9"])


def test_wrong_files_are_refused_with_the_reason(data):
    def bad(f, text, **k):
        with pytest.raises(ValueError, match=text): areas.add_area(str(f), k.pop("name", "x"), **k)
    bad(data / "a.txt", "formats"); bad(data / "none.kml", "no file")
    f = data / "a.geojson"; f.write_text("not json"); bad(f, "can not be read")
    put = lambda g, crs=4326: gpd.GeoDataFrame(geometry=[g], crs=crs).to_file(f, driver="GeoJSON")
    f.unlink(); put(Point(36, -1)); bad(f, "point:latitude")
    put(LineString([(36, -1), (37, -1)])); bad(f, "no polygon")
    put(box(-1.5, 36, -1, 37)); bad(f, "exchanged")
    put(box(500000, 9000000, 600000, 9100000)); bad(f, "not degrees")
    put(box(36, -1, 37, 0)); bad(f, "letters or digits", name="..//")
    r = areas.add_area(str(f), "../../secret"); assert r["areas"][0]["region"] == "area:secret" and [q.name for q in (data / "data/areas").iterdir()] == ["secret.geojson"]
    (d := data / "s").mkdir(); bad(zipped(d, TWO, prj=False), "coordinate system")
    (data / "z.zip").write_bytes(b"no zip"); bad(data / "z.zip", "can not be read|zip")


def test_small_and_partly_foreign_areas_are_named(data):
    f = data / "a.geojson"; gpd.GeoDataFrame(geometry=[box(36.4, -.2, 36.5, -.1)], crs=4326).to_file(f, driver="GeoJSON"); r = areas.add_area(str(f), "tiny"); assert "area:tiny" in r["caution"] and r["areas"][0]["about_cells"] < 1
    gpd.GeoDataFrame(geometry=[box(38, -5, 45, -3)], crs=4326).to_file(f, driver="GeoJSON"); assert areas.add_area(str(f), "coast")["areas"][0]["outside_african_land_pct"] > 30


# ------------------------------------------------------------------ places

def test_a_place_is_the_land_of_its_cell():
    rid, label, iso = regions.resolve("point:-1.29,36.82"); assert (rid, label, iso) == ("point_1.29S_36.82E", "Point 1.29S, 36.82E", ["bbox:-1.5,36.75,-1.25,37"])
    assert regions.resolve(rid) == (rid, label, iso) and regions.is_point(rid) and not regions.is_point("ken")
    assert regions.resolve("point:-1.25,36.75")[2] == ["bbox:-1.25,36.75,-1,37"]                                         # a place on the line belongs to one cell
    for q, text in (("point:36.82,-1.29", "latitude first"), ("point:1", "latitude,longitude"), ("point:95,10", "within"), ("point:a,b", "latitude,longitude")):
        with pytest.raises(ValueError, match=text): regions.resolve(q)


def test_a_place_gets_no_map_and_no_report(tmp_path):
    with pytest.raises(ValueError, match="one grid cell"): maps.make_map(str(tmp_path / "point_1S_36E" / "CDD_1981_2025.nc"))
    with pytest.raises(ValueError, match="not a single place"): resolve(ReportRequest(region="point:-1.29,36.82", trend_period=(1981, 2025)))


# ------------------------------------------------------------------ several regions

def world(gap=False):
    """1 mm more each day from west to east; the place in the east gets 20 % more after 2010 and warms by 0.5 degC per decade."""
    for y in range(1981, 2016):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); rng = np.random.default_rng(y); e = np.ones((len(t), len(LAT), 1)); m = t.month.values[:, None, None]
        rain = (1 + np.arange(len(LON))) * e * np.where(m <= 3, 2.0, .5) * (1 + .1 * rng.normal()) * (1.2 if y > 2010 else 1)
        warm = 20 + 5 * np.cos(2 * np.pi * (m - 1) / 12) * e + .05 * (y - 1981) + .1 * rng.normal() + np.arange(len(LON))
        if gap: rain = np.where(np.arange(len(LON)) < 3, np.nan, rain)
        for n, v in (("pr", rain), ("tasmax", warm), ("tasmin", warm - 10)):
            f = config.year_file(n, y); f.parent.mkdir(parents=True, exist_ok=True)
            xr.DataArray(np.broadcast_to(v, (len(t), len(LAT), len(LON))).astype("float32"), dims=("time", "latitude", "longitude"), name=n, coords={"time": t, "latitude": LAT, "longitude": LON}, attrs={"units": config.UNITS[n]}).to_netcdf(f)


def read(folder, end):
    with open(next(Path(folder).glob(f"*_{end}.csv")), encoding="utf-8-sig") as h: return list(csv.DictReader(h))


def test_several_regions_in_one_request(data, monkeypatch):
    world(); where = ["point:-29.6,28.1", "point:-29.6,28.6", "bbox:-29.75,28,-29.25,28.75", "point:-29.6,28.1"]
    r = compare.compare_regions(where, ["rainfall", "tmax", "Rx5day"], work="Three places"); assert r["folder"].endswith("_Three-places") and len(r["rows"]) == 9 and len(r["charts"]) == 3       # a repeated place counts once
    rows = {(q["region"], q["indicator"]): q for q in read(r["folder"], "comparison")}; west, east = "Point 29.6S, 28.1E", "Point 29.6S, 28.6E"
    for name, cell in ((west, (1, 0)), (east, (1, 2))):                                                                      # by hand from the daily files
        total = pd.Series({y: float(xr.open_dataarray(config.year_file("pr", y)).sel(latitude=-29.625, longitude=28.125 if name == west else 28.625).sum()) for y in range(1981, 2016)})
        days = pd.Series({y: 366 if y % 4 == 0 else 365 for y in total.index}); total = total / days * 365.25
        assert float(rows[name, "rainfall"]["baseline_mean"]) == pytest.approx(total.loc[:2010].mean(), abs=.02) and float(rows[name, "rainfall"]["recent_mean"]) == pytest.approx(total.loc[2011:].mean(), abs=.02)
    q = rows[west, "tmax"]; assert float(q["trend_per_decade"]) == pytest.approx(.5, abs=.08) and float(q["trend_low"]) < .5 < float(q["trend_high"]) and q["trend"] == "detected"
    m = {(q["region"], q["indicator"], q["period"]): q for q in read(r["folder"], "months")}; jan = float(m[west, "tmax", "1981-2010"]["01"]); jul = float(m[west, "tmax", "1981-2010"]["07"]); assert jan - jul == pytest.approx(10, abs=.1)
    assert len(read(r["folder"], "years")) == 9 * 35 and json.loads(next(Path(r["folder"]).glob("*_about.json")).read_text(encoding="utf-8"))["input_years"] == "1981-2015"
    assert "28 km" in r["notes"]["places"] and all((Path(r["folder"]) / c).stat().st_size > 20000 for c in r["charts"])


def test_the_file_of_africa_and_the_own_calculation_agree(data, monkeypatch):
    world(); a = compare.compare_regions(["bbox:-29.75,28,-29.25,28.75"], ["Rx5day", "CDD"], work="own")["rows"]
    analysis.compute_index(["Rx5day", "CDD"], "Africa", workers=1); monkeypatch.setattr(analysis, "compute_index", lambda *a, **k: pytest.fail("calculated again"))
    (data / "out/indices/box_29.75S-29.25S_28E-28.75E").rename(data / "gone"); assert compare.compare_regions(["bbox:-29.75,28,-29.25,28.75"], ["Rx5day", "CDD"], work="africa")["rows"] == a


def test_a_season_and_regions_without_values(data):
    world(gap=True); r = compare.compare_regions(["point:-29.6,28.1", "point:-29.6,28.6"], ["rainfall"], season="DJF"); q = {k[0]: k for k in r["rows"]}
    assert q["Point 29.6S, 28.1E"][3] is None and q["Point 29.6S, 28.1E"][-1] == "no value" and "28.1E" in r["without_values"] and q["Point 29.6S, 28.6E"][3] > 0


@pytest.mark.parametrize("a, text", [(([],), "at least one"), ((["Kenya"], ["Rx9day"]), "Unknown indicator"), ((["Atlantis"],), "Unknown region"), (([f"point:-1.{k:02d},36" for k in range(21)], ["rainfall"]), "too many"),
                                     ((["Kenya"], ["rainfall"], "annual", 1990), "baseline")])
def test_wrong_requests_are_refused_at_once(data, a, text):
    world() if text == "baseline" else None
    with pytest.raises(ValueError, match=text): compare.plan(*a)
