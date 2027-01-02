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


def test_another_layout_of_the_source_is_refused(made):
    gpd.GeoDataFrame({"iso": ["LSO"]}, geometry=[box(27, -30, 28, -29)], crs=4326).to_file(made / "q.shp")
    with pytest.raises(RuntimeError, match="other columns"): catalogue.provinces(made / "q.shp", regions.countries())
