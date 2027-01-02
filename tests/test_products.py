"""What people get: maps, sheets, GIS files, bulletins, the report templates and the clearance.

The pictures are compared with small reference pictures in tests/images. After an intended change of the style, make them again with
    CLIMATE_NEW_IMAGES=1 python -m pytest tests/test_products.py -k reference
and look at every picture before you commit it."""
import json, os, shutil, stat, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, pytest, xarray as xr
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent; IMAGES = ROOT / "tests/images"
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from climate import gis, maps, mapstyle, panels, publication, regions
from climate.report.request import TEMPLATES, ReportRequest, resolve


# ------------------------------------------------------------------ synthetic results of Kenya

LAT, LON = np.arange(-4.625, 4.7, .25), np.arange(33.875, 41.9, .25)
BASE = {"source": "CHIRPS v3.0 final, daily RNL, 0.25 degree", "input_variables": "pr", "input_years": "1981-2025", "settings": '{"baseline": "1981-2010"}', "signature": "test", "region": "Kenya"}


@pytest.fixture
def out(tmp_path, monkeypatch):
    for m in (maps, gis, panels, publication): monkeypatch.setattr(m, "OUTPUTS", tmp_path, raising=False)
    inside = regions.region_weights(["KEN"], xr.DataArray(np.zeros((len(LAT), len(LON))), dims=("latitude", "longitude"), coords={"latitude": LAT, "longitude": LON}))[0].reshape(len(LAT), -1) > 0
    y, x = np.meshgrid(np.linspace(0, 1, len(LAT)), np.linspace(0, 1, len(LON)), indexing="ij")
    code = np.where(inside, 0, 1).astype("int8"); code[(y > .7) & (x > .6) & inside] = 1; dry = code.copy(); dry[(y < .3) & inside] = 2
    exclusion = (("latitude", "longitude"), code, {"flag_values": "0, 1, 2"}); ok = np.where(code == 0, 1.0, np.nan); at = {"latitude": LAT, "longitude": LON, "exclusion": exclusion}
    t = pd.date_range("1981-01-01", "2025-01-01", freq="YS"); ramp = 10 + 100 * x
    a = xr.Dataset({"Rx1day": (("time", "latitude", "longitude"), (ok * (ramp + np.linspace(-9, 9, 45)[:, None, None])).astype("float32"), {"units": "mm", "long_name": "Annual maximum 1-day rainfall", "baseline": "1981-01-01 to 2010-12-31", "year": "calendar year", "region": "Kenya"})}, coords={"time": t, **at}, attrs=BASE)
    s = (x - .5) * 90; D = lambda v, units, name, period="1981-2010": (("latitude", "longitude"), (ok * v).astype("float32"), {"units": units, "long_name": name, "period": period})
    b = xr.Dataset({"mean": D(200 + 1200 * y, "mm", "Mean 1981-2010"), "slope_per_decade": D(s, "mm/decade", "Sen's slope 1981-2025", "1981-2025"), "cv": (("latitude", "longitude"), np.where(dry == 0, 10 + 60 * x, np.nan).astype("float32"), {"units": "%", "long_name": "Coefficient of variation", "period": "1981-2010"}), "p_value": D(np.where(abs(s) > 30, .001, .6), "1", "p"),
                    "significant": (("latitude", "longitude"), np.where(code == 0, np.where(abs(s) > 30, 1, 0), 0).astype("int8"), {"period": "1981-2025"})}, coords={**at, "exclusion": (("latitude", "longitude"), dry, {"flag_values": "0, 1, 2"})}, attrs={**BASE, "variable": "rainfall", "season": "annual", "baseline": "1981-2010", "baseline_years_used": "1981-2010 (30 years)"})
    files = {}
    for k, ds, f in (("index", a, "indices/ken/Rx1day_1981_2025.nc"), ("rain", b, "variability/ken/rainfall_annual_1981_2025_hamed_rao.nc")):
        files[k] = tmp_path / f; files[k].parent.mkdir(parents=True, exist_ok=True); ds.to_netcdf(files[k])
    return files


def same_picture(png, name, keep=False):
    """Compares means over small blocks, so other versions of the font renderer make no difference, but a moved, missing or recoloured part does."""
    im = Image.open(png).convert("RGB"); small = im.resize((360, round(360 * im.height / im.width)), Image.Resampling.BOX); ref = IMAGES / f"{name}.png"
    if keep and os.environ.get("CLIMATE_NEW_IMAGES"): IMAGES.mkdir(exist_ok=True); small.save(ref, optimize=True)
    old = Image.open(ref).convert("RGB"); assert old.size == small.size, f"{name}: the size changed from {old.size} to {small.size}"
    d = np.abs(np.asarray(small, float) - np.asarray(old, float)).max(2); part = [q.mean() for r in np.array_split(d, 24) for q in np.array_split(r, 24, 1)]
    return d.mean(), max(part)


PICTURES = {
    "standard_index": lambda f: maps.make_map(str(f["index"]), "Rx1day", 2011, 2025)["map"],
    "standard_trend": lambda f: maps.make_map(str(f["rain"]), "slope_per_decade")["map"],
    "publication_mean": lambda f: maps.make_map(str(f["rain"]), "mean", style="publication")["map"],
    "publication_trend": lambda f: maps.make_map(str(f["rain"]), "slope_per_decade", style="publication")["map"],
    "publication_dry_land": lambda f: maps.make_map(str(f["rain"]), "cv", style="publication")["map"],
    "panels": lambda f: panels.make_panels(str(f["index"]), "Rx1day", [[1981, 1995], [1996, 2010], [2011, 2025]])["map"]}


@pytest.mark.parametrize("name", PICTURES)
def test_pictures_equal_the_reference(out, name):
    mean, worst = same_picture(PICTURES[name](out), name, keep=True); assert mean < 1.5 and worst < 14, f"{name} differs from tests/images/{name}.png: mean {mean:.2f}, worst part {worst:.1f}"


@pytest.mark.parametrize("name", ["standard_index", "publication_mean"])
def test_a_report_before_does_not_change_a_map(out, name):
    """The style of report charts once stayed in the process and thinned the frame of the next standard map."""
    from climate.report import figures; figures._plt()
    mean, worst = same_picture(PICTURES[name](out), name); assert mean < 1.5 and worst < 14, (mean, worst)


def test_the_comparison_finds_a_small_fault(tmp_path):
    im = Image.open(IMAGES / "publication_trend.png").convert("RGB"); w, h = im.size; im.save(tmp_path / "x.png"); assert same_picture(tmp_path / "x.png", "publication_trend") == (0, 0)
    square = im.copy(); square.paste((240, 0, 0), (w // 2, h // 2, w // 2 + 16, h // 2 + 16))
    no_title = im.copy(); no_title.paste((255, 255, 255), (0, 0, w, h // 12))
    moved = im.copy(); moved.paste(im.crop((0, h // 10, w, h)), (4, h // 10))
    for bad in (square, no_title, moved):
        bad.save(tmp_path / "x.png"); mean, worst = same_picture(tmp_path / "x.png", "publication_trend"); assert mean >= 1.5 or worst >= 14


def test_every_cell_has_the_colour_of_its_class(out):
    """The picture itself: colours found in the map are those of the key, in the order of the values from west to east."""
    r = maps.make_map(str(out["index"]), "Rx1day", 2011, 2025); lim = r["class_limits"]; p, ds = maps.open_result(str(out["index"]))
    s = mapstyle.describe(ds, ds.Rx1day.sel(time=slice("2011", "2025")).mean("time").assign_attrs(ds.Rx1day.attrs, period="2011-2025"), "Rx1day", (2011, 2025)); im = np.asarray(Image.open(publication_of(out)).convert("RGB")).astype(int)
    rgb = [np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in s.colors]; row = im[int(im.shape[0] * .55)]; seen = []
    for px in row:
        k = next((i for i, c in enumerate(rgb) if (abs(px - c) <= 1).all()), None)
        if k is not None and (not seen or seen[-1] != k): seen.append(k)
    body = [k for i, k in enumerate(seen) if seen.index(k) == i]; assert len(body) >= 4 and body == sorted(body), (seen, lim)


def publication_of(out): return maps.make_map(str(out["index"]), "Rx1day", 2011, 2025, style="publication")["map"]


def test_fixed_and_adaptive_classes(out):
    f = str(out["index"]); a, b = (maps.make_map(f, "Rx1day", 2011, 2025, scale=k) for k in ("fixed", "adaptive"))
    assert a["class_limits"] == [5, 10, 20, 30, 40, 50, 60, 80, 100, 125] and a["scale"] == "fixed" and b["scale"] == "adaptive" and b["class_limits"] != a["class_limits"]
    with pytest.raises(ValueError, match="scale"): maps.make_map(f, "Rx1day", scale="own")


def test_a_sheet_has_one_key_and_refuses_what_can_not_be_compared(out):
    r = panels.make_panels(str(out["index"]), "Rx1day", [[1981, 1995], [2011, 2025]], pdf=True); m = json.loads(Path(r["metadata"]).read_text(encoding="utf-8"))
    assert r["panels"] == ["1981–1995", "2011–2025"] and len(m["class_limits"]) == len(m["colors"]) - 1 or len(m["class_limits"]) >= 4; assert Path(r["pdf"]).stat().st_size > 5000
    for kw, word in ((dict(path=str(out["index"]), periods=[[1981, 1990]]), "2 to 6"), (dict(path=str(out["index"]), periods=[[1981, 1990], [1970, 1980]]), "not all in"),
                     (dict(panels=[{"path": str(out["index"])}, {"path": str(out["rain"]), "variable": "mean"}]), "same quantity"), (dict(), "either")):
        with pytest.raises(ValueError, match=word): panels.make_panels(**kw)


def test_gis_files_hold_the_same_numbers(out):
    import rasterio
    r = gis.export(str(out["index"]), "Rx1day", 2011, 2025, ("cog", "tiles", "stac")); ds = xr.open_dataset(out["index"]); m = ds.Rx1day.sel(time=slice("2011", "2025")).mean("time")
    with rasterio.open(r["cog"]) as f:
        assert f.crs.to_epsg() == 4326 and f.nodata == -9999 and f.tags(ns="IMAGE_STRUCTURE")["LAYOUT"] == "COG" and f.tags()["units"] == "mm"
        for i, j in ((5, 20), (18, 10), (24, 16)):
            got = next(f.sample([(LON[j], LAT[i])]))[0]; assert got == pytest.approx(float(m[i, j]), abs=1e-3) or (got == -9999 and np.isnan(m[i, j]))
    s = json.loads(Path(r["stac"]).read_text(encoding="utf-8")); a = s["assets"]["data"]; assert s["bbox"] == pytest.approx([33.75, -4.75, 42, 4.75]) and s["properties"]["start_datetime"].startswith("2011") and a["href"] == f"./{Path(r['cog']).name}"
    import hashlib; assert a["checksum:sha256"] == hashlib.sha256(Path(r["cog"]).read_bytes()).hexdigest()
    # the pixel of one place in the web tiles has the colour of its class
    k = json.loads(Path(r["legend"]).read_text(encoding="utf-8")); lon, lat, z = LON[16], LAT[18], 6; n = 2 ** z; fx, fy = (lon + 180) / 360 * n, (1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n
    px = Image.open(r["tiles"].format(z=z, x=int(fx), y=int(fy))).convert("RGBA").getpixel((int(fx % 1 * 256), int(fy % 1 * 256))); c = k["colors"][int(np.digitize(float(m[18, 16]), k["limits"]))]
    assert px == (*(int(c[i:i + 2], 16) for i in (1, 3, 5)), 255) and r["tile_count"] >= 7
    y = gis.export(str(out["index"]), "Rx1day", formats=("cog",))
    with rasterio.open(y["cog"]) as f: assert f.count == 45 and f.descriptions[0] == "1981" and f.descriptions[-1] == "2025"


# ------------------------------------------------------------------ templates

@pytest.mark.parametrize("profile", ["brief", "assessment", "technical"])
@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_resolves(template, profile, monkeypatch):
    from climate import analysis
    monkeypatch.setattr(analysis, "years_on_disk", lambda n: list(range(1981, 2026))); monkeypatch.setattr(analysis, "last_month", lambda n: "2025-12", raising=False)
    more = {"period_comparison": dict(period=(2011, 2025), reference=(1981, 1995)), "event": dict(dates=("2024-04-20", "2024-05-10"))}.get(template, {})
    s = resolve(ReportRequest(region="Kenya", template=template, profile=profile, **more)); assert s["template"] == template and s["indicators"] and s["title"].endswith("Kenya") and s["question"].endswith("?")


@pytest.mark.parametrize("kw, word", [(dict(region="sadc", template="country_profile"), "one country"), (dict(region="Kenya", template="gossip"), "gossip"), (dict(region="Kenya", template="bulletin", month="2025-13"), "month"),
                                      (dict(region="Kenya", template="risk_evidence", exposure="../x"), "exposure")])
def test_wrong_template_options_are_refused(kw, word):
    with pytest.raises(ValueError, match=f"(?i){word}"): resolve(ReportRequest(trend_period=(1981, 2025), **kw))


# ------------------------------------------------------------------ complete reports from all templates

KINDS = ["climatology", "drought", "agricultural", "extremes", "country_profile", "risk_evidence", "bulletin", "temperature"]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from test_report import LAT, LON, make
    tmp = tmp_path_factory.mktemp("templates"); rng = np.random.default_rng(4)
    def put(v, y, x, folder, units, t): f = tmp / "data/africa" / folder / f"{v}_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True); xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name=v, attrs={"units": units}, coords={"time": t, "latitude": LAT, "longitude": LON}).to_netcdf(f)
    for y in range(1981, 2023):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); n = (len(t), len(LAT), len(LON)); w = np.cos(2 * np.pi * (t.dayofyear.values - 15) / 365.25)[:, None, None]
        put("pr", y, rng.gamma(.5, 16, n) * (rng.random(n) < .4 * (1 + .9 * w)), "pr", "mm/day", t); tx = 24 + 7 * w + .04 * (y - 1981) + rng.normal(0, 2, n)
        put("tasmax", y, tx, "agera5/tasmax", "degC", t); put("tasmin", y, tx - 12, "agera5/tasmin", "degC", t)
        m = xr.DataArray(tx - 6, dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": LAT, "longitude": LON}).resample(time="MS").mean(); put("tas", y, m.values, "era5_monthly", "degC", m.time.values)
    e = tmp / "data/exposure/test.csv"; e.parent.mkdir(parents=True)
    e.write_text("place,indicator,value,unit,year,source\nLesotho,Population,2300000,people,2020,Test table\nLesotho,Share of rural population,71,%,2020,Test table\n", encoding="utf-8")
    with ThreadPoolExecutor(2) as pool:
        jobs = {k: pool.submit(make, tmp, region="Lesotho", template=k, formats=["html"], title=f"Test {k}", **({"exposure": "test"} if k == "risk_evidence" else {})) for k in KINDS}
        return tmp, {k: j.result() for k, j in jobs.items()}


@pytest.mark.parametrize("kind", KINDS)
def test_report_of_every_template(world, kind):
    a = world[1][kind]; assert a["state"] == "ready_for_review" and not a["failed_checks"] and not a["gaps"], a
    r = json.loads((Path(a["folder"]) / "audit/report.json").read_text(encoding="utf-8")); heads = [h["text"].split(". ", 1)[-1] for h in r["contents"] if h["level"] == 1]
    if kind == "bulletin":                                                # one month: no trend period on the cover, and the heading names only what is there
        assert heads[0] == "Executive summary" and len(heads) <= 5 and "Rainfall and temperature" in heads and r["subtitle"] == "Lesotho, December 2022" and [k for k, _ in r["facts"]][:3] == ["Area", "Reference period", "Month"]; return
    units = {q[0]: q[-1] for b in r["blocks"] if b["type"] == "table" and "Definitions" in b["caption"] for q in b["rows"]}; assert units and all(("temperature" in k.lower() or "hottest" in k.lower() or "coldest" in k.lower() or "heat" in k.lower()) for k, u in units.items() if u == "°C"), units
    need = ["Executive summary", "Key findings", "Introduction and objectives", "Study area", "Data sources and quality", "Methodology", "Uncertainty and confidence", "Limitations", "Conclusions", "References"]
    assert [h for h in heads if h in need] == need
    text = json.dumps(r["blocks"], ensure_ascii=False); assert "nan" not in text.lower().replace("finance", "").replace("governance", "").split() and "None" not in text
    if kind == "risk_evidence": assert "Population" in text and "Test table" in text and "2,300,000" in text and "2,300,000.0" not in text
    first = lambda head: next(b for i, b in enumerate(r["blocks"]) if b["type"] in ("p", "list") and any(q["type"] == "heading" and q["text"].endswith(head) for q in r["blocks"][max(i - 1, 0):i]))
    if kind == "drought":                                                   # the question of the report is answered in the summary, the first finding and the conclusions
        assert all("in drought" in json.dumps(first(h), ensure_ascii=False)[:900] for h in ("Executive summary", "Key findings", "Conclusions"))
    for b in r["blocks"]:                                                   # no table may call a clear trend "not detected"
        if b["type"] == "table" and {"p", "Detected"} <= set(b.get("head", b.get("columns", []))):
            h = list(b.get("head", b.get("columns", []))); assert all(row[h.index("Detected")] != "no" or row[h.index("p")] != "<0.001" for row in b["rows"]), b["rows"]


def test_blocked_reports_keep_their_audit(world):
    from test_report import make
    tmp = world[0]; f = tmp / "data/africa/pr/pr_1999.nc"; keep = f.read_bytes()
    try:
        with xr.open_dataset(f) as d: x = d["pr"].load()
        f.unlink(); x[np.arange(len(x.time)) != 100].to_netcdf(f); word = make(tmp, ok=False, region="Lesotho", template="extremes", formats=["html"], title="Blocked")
    finally: f.write_bytes(keep)
    b = next((tmp / "out/reports").glob("*Blocked*")); v = json.loads((b / "audit/validation.json").read_text(encoding="utf-8"))
    assert v["state"] == "blocked" and "1999" in str(v["reasons"]) and (b / "audit/request.json").is_file() and not list(b.glob("*.html"))
    before = {q: q.read_bytes() for q in b.rglob("*") if q.is_file()}; again = make(tmp, region="Lesotho", template="extremes", formats=["html"], title="Blocked")       # the data are repaired
    assert again["state"] == "ready_for_review" and Path(again["folder"]) != b and all(q.read_bytes() == v for q, v in before.items())                    # the blocked audit stays as it was


def test_temperature_report_without_any_rainfall_file(tmp_path):
    from test_report import LAT, LON, make
    rng = np.random.default_rng(6)
    for y in range(1981, 2023):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); tx = 24 + 7 * np.cos(2 * np.pi * t.dayofyear.values / 365.25)[:, None, None] + .04 * (y - 1981) + rng.normal(0, 2, (len(t), len(LAT), len(LON)))
        d = {v: xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name=v, attrs={"units": "degC"}, coords={"time": t, "latitude": LAT, "longitude": LON}) for v, x in (("tasmax", tx), ("tasmin", tx - 12), ("tas", tx - 6))}
        d["tas"] = d["tas"].resample(time="MS").mean().assign_attrs(units="degC")
        for v, x in d.items(): f = tmp_path / "data/africa" / ("era5_monthly" if v == "tas" else f"agera5/{v}") / f"{v}_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True); x.to_netcdf(f)
    a = make(tmp_path, region="Lesotho", subject="temperature", formats=["html"], title="Only temperature"); assert not (tmp_path / "data/africa/pr").exists()
    assert a["state"] == "ready_for_review" and not a["gaps"] and not a["failed_checks"]
    m = json.loads((Path(a["folder"]) / "audit/manifest.json").read_text(encoding="utf-8")); assert m["results_used"] and not any("rainfall" in k or "SPI" in k for k in m["results_used"])


# ------------------------------------------------------------------ clearance

def test_clearance_from_review_to_approved_revision(world, tmp_path):
    from climate.report import clearance, engine
    f = tmp_path / "reports" / Path(world[1]["bulletin"]["folder"]).name; shutil.copytree(world[1]["bulletin"]["folder"], f)
    c = engine.validate(f)["clearance"]; assert [c[k] for k in clearance.STAGES] == ["passed"] * 4 + ["not_done"] * 2 and c["next"] == "scientific_review"
    with pytest.raises(ValueError, match="can not be authorised"): clearance.authorise(f, "B", "Head")
    assert engine.record_review(f, "Reviewer A", "Table 1 is unclear", "changes", "Climatologist")["state"] == "changes_requested"
    with pytest.raises(ValueError, match="can not be authorised"): clearance.authorise(f, "B", "Head")
    assert engine.record_review(f, "Reviewer A", "Read in full", "approve", "Climatologist")["state"] == "reviewed"
    with pytest.raises(ValueError, match="must not be"): clearance.authorise(f, "reviewer a", "Head")
    with pytest.raises(ValueError, match="role"): clearance.authorise(f, "Person B", " ")
    v = clearance.authorise(f, "Person B", "Head of unit"); g = Path(v["folder"]); assert v["state"] == "approved" and g.name.endswith("_rev1") and g.parent.name == "approved"
    html = next(g.glob("*.html")).read_text(encoding="utf-8"); assert "Approved, revision 1" in html and "Person B" in html and "not verified identities" in html
    assert not next(g.glob("*.html")).stat().st_mode & stat.S_IWRITE and len(clearance.history(f)) == 3 and clearance.unbroken(clearance.history(g))
    with pytest.raises(ValueError, match="already"): clearance.authorise(f, "Person B", "Head of unit")
    with pytest.raises(ValueError): engine.record_review(g, "Someone", "late", "approve", "x")
    h = next(g.glob("*.html")); os.chmod(h, 0o644); h.write_text(html.replace("rain", "snow", 1), encoding="utf-8"); assert engine.validate(g)["state"] == "changed_after_approval"
    for q in g.rglob("*"):
        if q.is_file(): os.chmod(q, 0o644)
    j = f / "audit/clearance.json"; x = json.loads(j.read_text(encoding="utf-8")); del x[0]; j.write_text(json.dumps(x), encoding="utf-8"); assert not clearance.unbroken(clearance.history(f)) and not engine.validate(f)["clearance_history_intact"]


def test_every_drought_result_has_a_map_or_is_named_as_unmapped():
    from climate import config, drought
    assert set(drought.NAMES) <= set(maps.DROUGHT) | set(config.NOT_MAPPED) and set(maps.DROUGHT) == set(mapstyle.DROUGHT)


def test_a_figure_credits_only_the_data_it_shows():
    from types import SimpleNamespace
    from climate.report import story
    cls = next(v for v in vars(story).values() if isinstance(v, type) and hasattr(v, "shown_data"))
    s = SimpleNamespace(b=SimpleNamespace(inventory={"pr": {}, "tasmax": {}, "tasmin": {}}))
    f = lambda **d: cls.shown_data(s, d)
    assert f(kind="maps", panels=[["rainfall.annual", "mean", None]]) == f(kind="cycle") == f(stem="SPI12_area.annual") == f(stems=["Rx5day.annual"]) == {"pr"}
    assert f(panels=[["levels_TXx", "level_20", None]]) == {"tasmax"} and f(panels=[["SPEI12", "SPEI12", None]]) == {"pr", "tasmax", "tasmin"} == f(panels=[["month", "x", None]])


def test_the_source_line_names_humidity():
    from climate import captions
    line = lambda v: captions.source_line(xr.Dataset(attrs={"input_variables": v})); assert line("tasmax, vp").startswith("Temperature and humidity: AgERA5") and line("tasmax, tasmin").startswith("Temperature: AgERA5")


def test_keys_can_be_read_and_carry_the_right_sign():
    from types import SimpleNamespace as N
    from climate import mapstyle as st, publication as pub
    from climate.report import figures
    figures._plt(); said = []
    pg = N(text=lambda x, y, t, size, *a, ha="left", **k: said.append((x, pub.width(t, size), t, ha)), box=lambda *a, **k: None)
    colors = ["#ffffff"] * 9; days = ["1 Nov", "1 Dec", "1 Jan", "1 Mar", "1 Apr", "1 May", "1 Jun", "1 Jul"]
    key = lambda **k: (said.clear(), figures._colour_key(pg, N(**{"key": "Key", "up": "", "down": "", "colors": colors, "labels": None, "kind": "diverging", **k}), 0, 0, 82), [q for q in said if q[2] != "Key"])[2]
    q = key(labels=[f"before {days[0]}", *(f"from {d}" for d in days)], breaks=list(range(8)), kind="sequential"); assert [t for *_, t, _ in q] == days
    assert all(b[0] - b[1] / 2 > a[0] + a[1] / 2 for a, b in zip(q, q[1:]))                         # neighbours do not touch
    assert [t for *_, t, _ in key(breaks=[25, 50, 75, 90, 110, 125, 150, 200])] == ["25", "50", "75", "90", "110", "125", "150", "200"] and "+20" in [t for *_, t, _ in key(breaks=[-30, -20, -10, -5, 5, 10, 20, 30])]
