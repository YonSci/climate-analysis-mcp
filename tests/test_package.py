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
