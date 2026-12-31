"""The CMIP6 download, with a made-up subset service."""
import re
import numpy as np, pandas as pd, pytest, requests, xarray as xr

from climate import cmip6, config

LAT = config.grid()[0]


class Service:
    """Answers like the service of NASA: monthly pieces in K or kg m-2 s-1, longitudes from 0 to 360."""
    def __init__(self, folder): self.folder, self.asked, self.faults = folder, [], []

    def get(self, url, **k):
        self.asked.append(url); fault = self.faults.pop(0) if self.faults else None
        if fault == "break": raise requests.exceptions.ChunkedEncodingError("Connection broken")
        name = re.search(r"var=(\w+)", url)[1]; a, b = re.search(r"time_start=([\d-]+)T.*time_end=([\d-]+)T", url).groups(); west = "west=334.13" in url
        t = xr.date_range(a, b, calendar="noleap" if "CMCC" in url else "standard", use_cftime=True) + pd.Timedelta("12h")
        if fault == "short": t = t[:-1]
        lon = 334.125 + .25 * np.arange(104) if west else .125 + .25 * np.arange(232)
        x = np.array([q.dayofyr for q in t], "float32")[:, None, None] + np.where(lon > 180, lon - 360, lon).astype("float32") / 100 + LAT.astype("float32")[:, None] / 1000
        x = (x / 86400 if name == "pr" else 273.15 + x / 10).astype("float32"); x[:, 0, 0] = np.nan
        f = self.folder / f"answer{len(self.asked)}.nc"
        xr.DataArray(x, dims=("time", "lat", "lon"), coords={"time": t, "lat": LAT, "lon": lon}, name=name).to_netcdf(f)
        r = requests.Response(); r.status_code = 404 if fault == "gone" else 200; r._content, r._content_consumed = f.read_bytes(), True; f.unlink(); return r


@pytest.fixture
def service(tmp_path, monkeypatch):
    s = Service(tmp_path); monkeypatch.setattr(config, "DATA", tmp_path); monkeypatch.setattr(cmip6.requests, "get", s.get); monkeypatch.setattr(cmip6, "check_disk", lambda: None); monkeypatch.setattr(cmip6, "ROOM_GB", 0)
    monkeypatch.setattr(cmip6, "PAUSES", (0,)); monkeypatch.setattr(cmip6, "AT_ONCE", 1); monkeypatch.setattr(cmip6, "PERIODS", {"historical": (1984, 1984), "ssp585": (2041, 2041)}); monkeypatch.setattr(cmip6, "VARIABLES", {"pr": ("mm/day", 0, 2500)})
    return s


@pytest.mark.parametrize("model, leap, v", [("MRI-ESM2-0", 366, "pr"), ("CMCC-ESM2", 365, "tasmax")])
def test_pieces_become_years(service, monkeypatch, model, leap, v):
    monkeypatch.setattr(cmip6, "VARIABLES", {v: {"pr": ("mm/day", 0, 2500), "tasmax": ("degC", -40, 65)}[v]})
    seen = []; r = cmip6.download(model, lambda a, b: seen.append((a, b)))
    assert r["files"] == 2 and seen[-1] == (2, 2) and len(service.asked) == 2 * 24 and "ssp585" in service.asked[0]
    with xr.open_dataarray(cmip6.file(model, "historical", v, 1984)) as d:
        assert d.dims == ("time", "latitude", "longitude") and d.sizes["time"] == leap and d.shape[1:] == tuple(len(q) for q in config.grid())
        np.testing.assert_allclose(d.longitude, config.grid()[1])
        for day, lat, lon in (("1984-01-01", 10.125, -20.125), ("1984-12-31", -5.125, .125), ("1984-07-04", 0.125, 40.125)):
            n = pd.Timestamp(day).dayofyear - (leap == 365 and day > "1984-03") + lon / 100 + lat / 1000
            assert float(d.sel(time=day, latitude=lat, longitude=lon)) == pytest.approx(n if v == "pr" else n / 10, abs=2e-3)
        assert np.isnan(d.values[:, 0, 0]).all() and d.attrs["units"] == cmip6.VARIABLES[v][0]
    assert not list((cmip6.folder(model) / "pieces").iterdir())
    n = len(service.asked); cmip6.download(model); assert len(service.asked) == n                     # nothing is fetched twice


def test_broken_and_short_pieces_are_fetched_again(service):
    service.faults = ["break", "short", None, "break"]; cmip6.download("MRI-ESM2-0"); assert len(service.asked) == 2 * 24 + 3


def test_a_missing_file_is_named_and_the_others_are_kept(service):
    service.faults = ["gone"]
    with pytest.raises(RuntimeError, match="1 files are missing.*pr ssp585 2041"): cmip6.download("MRI-ESM2-0")
    assert not cmip6.file("MRI-ESM2-0", "ssp585", "pr", 2041).exists() and cmip6.usable("MRI-ESM2-0", "historical", "pr", 1984)
    n = len(service.asked); cmip6.download("MRI-ESM2-0"); assert len(service.asked) == n + 1          # only the missing piece


def test_unknown_model():
    with pytest.raises(ValueError, match="Unknown model"): cmip6.download("GFDL")


def test_a_file_held_by_another_program_does_not_stop_the_download(service, monkeypatch):
    from pathlib import Path
    real = Path.unlink; monkeypatch.setattr(cmip6, "patient", lambda do, *a, **k: do(*a, **k))
    def held(self, *a, **k):
        if "_05_east" in self.name: raise PermissionError(32, "used by another process")
        return real(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", held); service.faults = [None] * 8 + ["break", "break"]
    assert cmip6.download("MRI-ESM2-0")["files"] == 2 and cmip6.usable("MRI-ESM2-0", "ssp585", "pr", 2041)


def test_short_memory_makes_the_download_wait_and_try_again(service, monkeypatch):
    real, bad = cmip6.join, [MemoryError("Unable to allocate"), RuntimeError("NetCDF: HDF error")]
    def join(*a):
        if bad: raise bad.pop(0)
        return real(*a)
    monkeypatch.setattr(cmip6, "join", join)
    assert cmip6.download("MRI-ESM2-0")["files"] == 2 and not bad and len(service.asked) == 2 * 24          # the pieces are not fetched twice


def test_the_download_waits_for_free_memory(monkeypatch):
    import psutil, threading, types
    free = iter([.2e9, .5e9, 3e9]); waits = []; stop = threading.Event(); monkeypatch.setattr(stop, "wait", waits.append)
    monkeypatch.setattr(psutil, "virtual_memory", lambda: types.SimpleNamespace(available=next(free))); cmip6._room(stop); assert waits == [20, 20]


def test_old_pieces_are_tidied_and_needed_ones_kept(service):
    cmip6.download("MRI-ESM2-0"); d = cmip6.folder("MRI-ESM2-0") / "pieces"
    old, half, needed = (d / n for n in ("pr_historical_1984_03_east.nc", "pr_ssp585_2042_03_east.99.part", "pr_ssp585_2042_04_east.nc"))
    for f in (old, half, needed): f.write_bytes(b"x")
    cmip6._tidy("MRI-ESM2-0"); assert not old.exists() and not half.exists() and needed.exists()
