"""The package, the container and the website say the same as the program. They are built and started on GitHub (package.yml, website.yml)."""
import importlib.util, re, subprocess, sys, tomllib
from pathlib import Path
import pytest
ROOT = Path(__file__).resolve().parent.parent


def test_the_package_needs_what_the_program_needs():
    p = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8")); lines = (q.split("#")[0].split(";")[0].strip() for q in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines())
    want = {q for q in lines if q and not q.startswith(("-", "pytest"))}; assert set(p["project"]["dependencies"]) == want
    for f in p["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"]: assert (ROOT / f).is_file(), f
    for f in re.findall(r"^COPY (.+) \S+$", (ROOT / "Dockerfile").read_text(encoding="utf-8"), re.M):
        assert all((ROOT / q).exists() for q in f.split()), f


def test_an_installed_package_keeps_data_in_the_home_folder(tmp_path):
    """The folder of the program can be read-only, so an installed copy must not write there."""
    import shutil
    shutil.copytree(ROOT / "climate", tmp_path / "site/climate", ignore=shutil.ignore_patterns("__pycache__")); d = tmp_path / "site/climate/shipped"; (d / "boundaries").mkdir(parents=True)
    shutil.copy(ROOT / "data/country_groups.yaml", d); shutil.copy(ROOT / "data/boundaries/lakes.geojson", d / "boundaries")
    import os; env = {k: v for k, v in os.environ.items() if not k.startswith("CLIMATE_MCP")} | {"CLIMATE_MCP_HOME": str(tmp_path / "home"), "PYTHONPATH": str(tmp_path / "site")}
    code = "from climate import config as c; print(c.DATA, c.OUTPUTS, c.reference('country_groups.yaml'), c.reference('boundaries/lakes.geojson'), sep='\\n')"
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True, check=True).stdout.split("\n")
    assert all(Path(q).is_relative_to(tmp_path / "home") for q in out[:2]) and all(Path(q).is_relative_to(d) for q in out[2:4])


def test_the_website_is_complete(tmp_path, monkeypatch):
    s = importlib.util.spec_from_file_location("build_site", ROOT / "website/build.py"); b = importlib.util.module_from_spec(s); s.loader.exec_module(b)
    monkeypatch.setattr(b, "PAGES", tmp_path / "pages"); b.main()                       # a link that leads nowhere stops it
    made = {f.relative_to(b.PAGES).as_posix() for f in b.PAGES.rglob("*.md")}; nav = set(re.findall(r"(\S+\.md)", (ROOT / "website/mkdocs.yml").read_text(encoding="utf-8").split("nav:")[1].replace("}", " ")))
    assert made == nav and "### list_areas" in (b.PAGES / "tools.md").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="leads nowhere"): b.convert("[a](docs/not-there.md)", ".")


def test_a_file_in_use_is_tried_again_and_a_damaged_one_is_not_waited_for(tmp_path, monkeypatch):
    import time, xarray as xr
    from climate import config
    waits, left = [], [OSError(-101, "NetCDF: HDF error"), PermissionError(13, "in use")]; monkeypatch.setattr(time, "sleep", waits.append); real = xr.open_dataset
    def busy(path):
        if left: raise left.pop()
        return real(path)
    f = tmp_path / "a.nc"; xr.Dataset({"x": 1}).to_netcdf(f); monkeypatch.setattr(xr, "open_dataset", busy)
    with config.open_data(f) as d: assert int(d.x) == 1 and len(waits) == 2
    monkeypatch.setattr(xr, "open_dataset", real); waits.clear(); f.write_bytes(f.read_bytes()[:60] + b"0" * 500)
    with pytest.raises((OSError, ValueError)): config.open_data(f)
    assert len(waits) <= 12
    with pytest.raises(FileNotFoundError): config.open_data(tmp_path / "none.nc")


def test_the_demo_data_get_a_folder_of_their_own(tmp_path, monkeypatch):
    import hashlib, shutil, zipfile
    import numpy as np, xarray as xr
    from climate import catalogue, config, demo
    monkeypatch.setattr(config, "DATA", tmp_path / "full"); monkeypatch.setattr(config, "HOME", tmp_path / "home"); monkeypatch.setattr(demo, "YEARS", range(2001, 2002))
    lat, lon = np.arange(-32.125, -27, .25), np.arange(25.125, 31, .25)
    for v in demo.VARIABLES:
        f = config.year_file(v, 2001); f.parent.mkdir(parents=True, exist_ok=True); t = config.times(v, 2001)
        xr.DataArray(np.random.default_rng(1).random((len(t), len(lat), len(lon)), "float32"), coords={"time": t, "latitude": lat, "longitude": lon}, dims=("time", "latitude", "longitude"), name=v, attrs={"units": config.UNITS[v]}).to_netcdf(f)
    monkeypatch.setattr(demo, "SHA256", demo.make(tmp_path / "a.zip")); monkeypatch.setattr(catalogue, "_fetch", lambda url, to, *a: shutil.copy(tmp_path / "a.zip", to))
    d = Path(demo.download()["folder"]); assert d == tmp_path / "home/demo" and not (d / "demo.part.zip").exists() and "Copernicus" in (d / "README.txt").read_text(encoding="utf-8")
    with xr.open_dataarray(d / "africa/pr/pr_2001.nc") as a, xr.open_dataarray(config.year_file("pr", 2001)) as b:
        assert a.attrs["units"] == "mm/day" or a.attrs == b.attrs; assert a.latitude[0] == -31.125 and a.longitude[-1] == 29.875 and a.equals(b.sel(latitude=a.latitude, longitude=a.longitude))
    shutil.rmtree(d); monkeypatch.setattr(demo, "SHA256", "0")
    with pytest.raises(RuntimeError, match="damaged"): demo.download()
