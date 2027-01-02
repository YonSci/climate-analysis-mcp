"""River basins and provinces by name, on made-up layers of the same form as those of FAO."""
import json, sys
from pathlib import Path
import geopandas as gpd, pytest
from shapely.geometry import box
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import catalogue, config, regions


@pytest.fixture
def made(tmp_path, monkeypatch):
    """Two basins (one with two named parts in three pieces) and the provinces of Lesotho and Kenya, built by the real functions."""
    monkeypatch.setattr(config, "DATA", tmp_path)
    catalogue._layer.cache_clear(); regions._own_area.cache_clear(); catalogue.folder().mkdir()
    b = gpd.GeoDataFrame({"MAJ_NAME": ["Orange", "Orange", "Orange", "Madasgacar"], "SUB_NAME": ["Caledon", "Senqu", "Senqu", None]},
                         geometry=[box(27, -30, 28, -29), box(28, -30, 29, -29), box(29, -30, 29.5, -29), box(45, -20, 46, -19)], crs=4326)
    b.to_file(tmp_path / "b.shp"); catalogue.basins(tmp_path / "b.shp").to_file(catalogue.file("basins"), driver="GPKG")
    p = gpd.GeoDataFrame({"iso3_code": ["LSO", "LSO", "KEN", "KEN", "KEN", "FRA"], "gaul1_name": ["Maseru", "Central", "Central", "Turkana", "Administrative unit not available", "Bretagne"]},
                         geometry=[box(27, -30, 28, -29), box(28, -30, 31, -29), box(36.5, -1, 37.5, 0), box(34, 2, 36.5, 5), box(38, 0, 39, 1), box(-4, 47, -1, 49)], crs=4326)
    p.to_file(tmp_path / "p.shp"); catalogue.provinces(tmp_path / "p.shp", regions.countries()).to_file(catalogue.file("provinces"), driver="GPKG")
    yield tmp_path
    catalogue._layer.cache_clear(); regions._own_area.cache_clear()


def test_basins_and_their_parts_are_regions(made):
    rid, label, iso = regions.resolve("basin:orange"); assert (rid, label) == ("basin_Orange", "Orange basin")
    part = regions.resolve("basin:Orange/Senqu"); assert part[:2] == ("basin_Orange_Senqu", "Senqu (Orange basin)") and regions.resolve("basin:senqu") == part
    both = regions.area(part[2]) + regions.area(regions.resolve("basin:caledon")[2]); assert both == pytest.approx(regions.area(iso), rel=1e-3)
    assert regions.resolve("basin_Orange_Senqu") == part                     # a result folder leads back to its region
    assert regions.resolve("basin:Madagascar")[1] == "Madagascar"            # the spelling mistake of the source is corrected


def test_provinces_stay_inside_their_country(made):
    rid, label, iso = regions.resolve("province:Lesotho/Central"); assert (rid, label) == ("province_LSO_Central", "Central, Lesotho")
    land = regions.countries().set_index("iso3").geometry["LSO"]; g = gpd.read_file(catalogue.folder() / "used" / f"{rid}.geojson")
    assert g.geometry[0].difference(land.buffer(0.001)).is_empty and g.total_bounds[2] < 29.6     # the made-up province reached to 31 degrees east
    assert regions.resolve("province:LSO/central")[0] == rid and regions.resolve("province:Turkana")[1] == "Turkana, Kenya"
    names = set(gpd.read_file(catalogue.file("provinces")).part); assert names == {"Maseru", "Central", "Turkana"}


def test_maps_name_the_source_of_the_outline(made):
    assert "FAO, Hydrological basins" in regions.credit("basin_Orange_Senqu") and "GAUL" in regions.credit("province_KEN_Turkana") and not any(map(regions.credit, ("africa", "east_africa", "KEN", "area_x")))


def test_wrong_and_double_names_are_explained(made):
    with pytest.raises(ValueError, match="several areas.*province:Kenya/Central"): regions.resolve("province:Central")
    with pytest.raises(ValueError, match="Did you mean province:Kenya/Turkana"): regions.resolve("province:Turkanna")
    for bad in ("basin:", "basin:Nowhere", "basin:Nile/Senqu", "basin_Not_there", "province:Uganda/Turkana"):
        with pytest.raises(ValueError): regions.resolve(bad)
    catalogue.file("basins").unlink(); catalogue._layer.cache_clear()
    with pytest.raises(ValueError, match="dataset='areas'"): regions.resolve("basin:Orange")


def test_lists_say_how_large_an_area_is(made):
    r = catalogue.list_areas("basin"); assert [q[0] for q in r["areas"]] == ["basin:Madagascar", "basin:Orange"]
    assert r["areas"][1][1] == pytest.approx(regions.area(regions.resolve("basin:Orange")[2]) / 1e6, rel=.01)
    assert [q[0] for q in catalogue.list_areas("basin", "orange")["areas"]] == ["basin:Orange/Caledon", "basin:Orange/Senqu"]
    assert catalogue.list_areas("province")["provinces_by_country"] == {"Kenya": 2, "Lesotho": 2}
    assert [q[0] for q in catalogue.list_areas("province", "Kenya")["areas"]] == ["province:Kenya/Central", "province:Kenya/Turkana"]
    assert [q[0] for q in catalogue.list_areas("province", search_for="turk")["areas"]] == ["province:Kenya/Turkana"]
    with pytest.raises(ValueError, match="There are: Madagascar, Orange"): catalogue.list_areas("basin", "Rhine")
    assert len(json.dumps(r)) < 3000


def test_a_broken_download_goes_on_where_it_stopped(tmp_path, monkeypatch):
    import requests
    whole, asked = bytes(range(256)) * 20, []

    class Answer:                                                # each connection brings 500 bytes and breaks; the third brings none
        def __init__(self, url, headers, **k):
            self.a = int(headers.get("Range", "bytes=0-")[6:-1]); asked.append(self.a); self.status_code = 206 if self.a else 200; self.headers = {"Content-Range": f"bytes {self.a}-/{len(whole)}"} if self.a else {"Content-Length": str(len(whole))}
        def __enter__(self): return self
        def __exit__(self, *e): pass
        def raise_for_status(self): pass
        def iter_content(self, n):
            if len(asked) != 3: yield whole[self.a:self.a + 500]
            if self.a + 500 < len(whole): raise requests.ConnectionError("gone")
    monkeypatch.setattr(requests, "get", Answer); monkeypatch.setattr(catalogue.time, "sleep", lambda s: None); monkeypatch.setattr(catalogue, "TRIES", 3)
    catalogue._fetch("https://example.org/a.zip", tmp_path / "a"); assert (tmp_path / "a").read_bytes() == whole and asked[:4] == [0, 500, 1000, 1000] and len(asked) > 3 * catalogue.TRIES
    # a server that does not say the size and ends quietly in the middle, as Zenodo does
    quiet = type("Quiet", (Answer,), {"__init__": lambda self, *a, **k: (Answer.__init__(self, *a, **k), setattr(self, "headers", {}))[0], "iter_content": lambda self, n: iter([whole[self.a:self.a + 700]])})
    monkeypatch.setattr(requests, "get", quiet); catalogue._fetch("https://example.org/c.zip", tmp_path / "c", want=len(whole)); assert (tmp_path / "c").read_bytes() == whole
    monkeypatch.setattr(requests, "get", Answer); monkeypatch.setattr(Answer, "iter_content", lambda self, n: iter(())); (tmp_path / "b").write_bytes(b"12")
    with pytest.raises(RuntimeError, match="b could not be fetched from example.org .it stayed incomplete"): catalogue._fetch("https://example.org/b.zip", tmp_path / "b")


def test_the_packed_layer_becomes_the_catalogue(made, monkeypatch):
    import shutil
    catalogue.file("basins").unlink(); catalogue._layer.cache_clear()
    (made / "z").mkdir(); [shutil.copy(f, made / "z") for f in made.glob("b.*")]; packed = shutil.make_archive(str(made / "packed"), "zip", made / "z")
    monkeypatch.setattr(catalogue, "_fetch", lambda url, to, progress=None: shutil.copy(packed, to))
    r = catalogue.download(["basins"]); assert r["areas"] == {"basins": 4} and {f.name for f in catalogue.folder().iterdir()} == {"basins.gpkg", "provinces.gpkg"}
    assert regions.resolve("basin:senqu")[1] == "Senqu (Orange basin)"


def test_another_layout_of_the_source_is_refused(made):
    gpd.GeoDataFrame({"iso": ["LSO"]}, geometry=[box(27, -30, 28, -29)], crs=4326).to_file(made / "q.shp")
    with pytest.raises(RuntimeError, match="other columns"): catalogue.provinces(made / "q.shp", regions.countries())
