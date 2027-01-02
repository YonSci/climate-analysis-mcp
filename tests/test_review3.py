"""Points of the third review (2 January 2027): classes in GIS files, and stored results that must not outlive their inputs."""
import os, sys
from pathlib import Path
import numpy as np, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent))
from climate import analysis, config, evaporation as E, gis
from test_phase2 import data, folders, height, humid
from test_areas import world
HERE = "bbox:-29.75,28,-29.25,29"


# ------------------------------------------------------------------ smaller copies of classes and dates

@pytest.mark.parametrize("name, attrs, dtype, how", [("significant", {"flag_values": "-1 not tested, 0 no, 1 yes"}, "int8", "mode"), ("onset_significant", {}, "int8", "mode"), ("seasons", {"units": "1"}, "float32", "mode"), ("onset", {"units": "day of the year"}, "float32", "nearest"),
    ("minimum_month", {"units": "month"}, "float32", "nearest"), ("p_value", {}, "float32", "nearest"), ("onset_p", {}, "float32", "nearest"), ("mean", {"units": "mm"}, "float32", "average"), ("days_removed_future", {"units": "1"}, "int32", "average")])
def test_how_each_kind_is_made_smaller(name, attrs, dtype, how): assert gis.overview(xr.DataArray(np.zeros((2, 2), dtype), name=name, attrs=attrs)) == how


def grid(v, name, **attrs):
    n = len(v); return xr.DataArray(v, dims=("latitude", "longitude"), coords={"latitude": np.arange(n) * .25 - 10, "longitude": np.arange(n) * .25 + 10}, name=name, attrs=attrs)


def small(path, level=0):
    import rasterio
    with rasterio.open(path) as f: assert f.overviews(1); tags = f.tags()
    with rasterio.open(path, overview_level=level) as f: return f.read(1), tags


def test_a_smaller_copy_holds_only_classes_that_exist(tmp_path):
    rng = np.random.default_rng(1); v = rng.choice([-1, 0, 1], (1100, 1100), p=[.2, .2, .6]).astype("int8"); x, tags = small(gis.cog(grid(v, "significant", flag_values="-1, 0, 1"), tmp_path / "a.tif", {}))
    assert set(np.unique(x)) <= {-1, 0, 1} and tags["overview_resampling"] == "mode" and (x == 1).mean() > .6
    d = np.where(rng.random((1100, 1100)) < .5, 2, 363).astype("float32"); x, _ = small(gis.cog(grid(d, "onset", units="day of the year"), tmp_path / "b.tif", {})); assert set(np.unique(x)) == {2, 363}     # never a day in July between two days at New Year
    x, _ = small(gis.cog(grid(d, "mean", units="mm"), tmp_path / "c.tif", {})); assert len(np.unique(x)) > 2                                                # amounts are still averaged


# ------------------------------------------------------------------ one identity for every stored result

def heights(metres):
    """Another height in a file of the same size, one millisecond younger than the last: older than the stored months."""
    f = E.elevation_file(); s = f.stat() if f.exists() else None; height(metres=metres)
    if s: os.utime(f, ns=(s.st_atime_ns, s.st_mtime_ns + 1_000_000))


def test_stored_months_follow_the_height_and_the_method(data, monkeypatch):
    world(); heights(1500.); humid(); get = lambda: float(analysis._monthly("pet_pm", 1990).sum("month").max()); f = config.DATA / "africa/monthly_sum/pet_pm_1990.nc"
    a = get(); t = f.stat().st_mtime_ns; analysis._monthly_file.cache_clear(); assert get() == a and f.stat().st_mtime_ns == t                                 # nothing changed: used again
    heights(3500.); b = get(); assert abs(b - a) > 1
    with xr.open_dataset(f) as d: mark = d.attrs["fingerprint"]
    monkeypatch.setitem(analysis.MONTHLY_METHODS, "pet_pm", 99); get()
    with xr.open_dataset(f) as d: assert d.attrs["fingerprint"] != mark
    x = xr.load_dataset(f); x.attrs = {}; (x * 0).to_netcdf(f); analysis._monthly_file.cache_clear(); assert get() == pytest.approx(b)                        # a file without a record, newer than its input, is not trusted


def test_the_content_of_the_input_counts_and_not_its_date(data, monkeypatch):
    world(); go = lambda: Path(analysis.compute_index(["CDD"], HERE, 1981, 2015, workers=1)["indices"]["CDD"]["file"]); f = go(); made = f.stat().st_mtime_ns
    g = config.year_file("pr", 1990); os.utime(g); assert go().stat().st_mtime_ns == made                                                                     # copied or touched, the same content
    x = xr.load_dataarray(g); (x * 1.01).assign_attrs(x.attrs).to_netcdf(g); assert go().stat().st_mtime_ns != made
    made = f.stat().st_mtime_ns; monkeypatch.setattr(analysis, "_libraries", lambda: {"xclim": "99.9"}); assert go().stat().st_mtime_ns != made


def test_a_result_of_version_1_16_is_used_only_with_a_complete_proof(data):
    world(); f = Path(analysis.compute_index(["CDD"], HERE, 1981, 2015, workers=1)["indices"]["CDD"]["file"]); sig = analysis.index_signature("CDD", analysis.regions.resolve(HERE)[2], 1981, 2015)
    d = xr.load_dataset(f)
    def saved(**k): x = d.copy(); x.attrs = {**d.attrs, "signature": sig.before[0], **k}; g = f.with_name("old.nc"); g.unlink(missing_ok=True); x.to_netcdf(g); return g
    assert sig.before[0] != sig and analysis._is_current(saved(), sig) and not analysis._is_current(saved(), str(sig))
    for k in (dict(input_sha256="0" * 64), dict(libraries="xclim 0.1.0"), dict(signature="0" * 16), dict(boundaries_sha256="0")): assert not analysis._is_current(saved(**k), sig), k
