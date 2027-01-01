"""Reports: the arithmetic, the date rules, the checks that must catch wrong numbers, and complete reports on synthetic data over Lesotho.

The complete reports run in their own processes with their own data and output folders. PDF needs Edge or Chrome and is skipped without one."""
import asyncio, json, os, re, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
import numpy as np, pandas as pd, pytest, xarray as xr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from climate import quality, variability
from climate.report import check, engine, render, stats
from climate.report.request import ReportRequest, resolve

LAT, LON = np.arange(-30.875, -28, .25), np.arange(26.875, 30, .25)
END = 2022
nan = np.nan


# ------------------------------------------------------------------ arithmetic

def test_area_weighting_and_coverage():
    r = stats.area_mean([10, 30], [1, 3]); assert r["mean"] == pytest.approx(25) and r["coverage_pct"] == 100       # not 20, the plain mean
    r = stats.area_mean([10, nan], [1, 3]); assert r["mean"] == pytest.approx(10) and r["coverage_pct"] == pytest.approx(25)
    r = stats.area_mean([10, nan], [1, 3], min_coverage=80); assert np.isnan(r["mean"]) and r["withheld"] and r["coverage_pct"] == pytest.approx(25)
    assert not stats.area_mean([10, nan], [4, 1], min_coverage=80)["withheld"]                                       # exactly at the limit


def test_area_denominator():
    # 100 km2: 60 tested, of these 12 up, 6 down, 42 none; 30 not tested, 10 without data
    r = stats.area_shares([1, 1, 0, -1, nan], [2, -2, .1, 1, nan], [12, 6, 42, 30, 10], 100)
    assert (r["up_pct"], r["down_pct"], r["none_pct"]) == pytest.approx((20, 10, 70))
    assert r["tested_area"] == 60 and r["outside_area"] == 40 and r["tested_pct"] == pytest.approx(60)
    assert (r["untested_pct"], r["no_data_pct"]) == pytest.approx((30, 10))


def test_drought_thresholds_and_runs():
    r = stats.threshold_shares([-2, -1.5, -1, -.99, 0, nan]); assert (r[-1.0], r[-1.5], r[-2.0]) == pytest.approx((60, 40, 20))
    assert stats.runs([-1.1, -1.3, 0, -1.2]) == {"months": 3, "runs": 2, "longest": 2}
    assert stats.runs([-1.1, nan, -1.2]) == {"months": 2, "runs": 2, "longest": 1}                                    # a gap ends a run
    assert np.isnan(stats.threshold_shares([nan])[-1.0])


def test_period_differences():
    r = stats.difference(20, 30, "%"); assert r["change"] == 10 and r["unit"] == "percentage points" and np.isnan(r["change_pct"])
    r = stats.difference(200, 150, "mm"); assert r["change"] == -50 and r["change_pct"] == pytest.approx(-25)
    r = stats.difference(0, 5, "mm"); assert r["change"] == 5 and np.isnan(r["change_pct"]) and stats.show(r["change_pct"], "%", "change") == "n/a"
    for unit in ("degC", "1"): assert np.isnan(stats.difference(10, 11, unit)["change_pct"])


def test_trend_uses_real_years():
    r = stats.trend([100, 102, 108], [2000, 2001, 2004]); assert r["slope"] == pytest.approx(20)                      # not 40, the slope per row
    y = np.arange(1981, 2026); t = stats.trend(100 + .5 * (y - 1981) + np.random.default_rng(1).normal(0, 3, 45), y)
    assert t["low"] < 5 < t["high"] and t["low"] < t["slope"] < t["high"] and t["p"] < .001
    assert stats.detected([.001, .5, nan, .9]).tolist() == [True, False, False, False]


def test_numbers_are_shown_by_one_rule():
    assert stats.show(-0.04, "mm", "change") == "0.0" and stats.show(-4.24, "mm", "change", True) == "−4.2" and stats.show(1234.4, "mm") == "1,234"
    assert stats.show(None, "mm") == stats.show(nan, "mm") == "n/a" and stats.show(.0004, "1", "p") == "<0.001"


def test_first_december_february_and_missing_day():
    t = pd.date_range("1981-01-01", "1984-12-31"); d = xr.DataArray(np.ones((len(t), 1, 1)), dims=("time", "latitude", "longitude"), coords={"time": t, "latitude": [0.], "longitude": [0.]}, name="pr")
    x = variability.period_values(d, "DJF"); assert int(x["year"][0]) == 1982 and float(x[0, 0, 0]) == 90             # 31 + 31 + 28 days
    keep = t != pd.Timestamp("1983-07-15")
    for season in ("JJAS", "annual"):
        with pytest.raises(ValueError, match="missing"): variability.period_values(d[keep], season)
    assert variability.period_values(d[keep], "OND").sizes["year"] == 4                                               # the other seasons are complete


# ------------------------------------------------------------------ options

@pytest.mark.parametrize("given, words", [
    ({"region": "Atlantis"}, "Atlantis"), ({}, "region"), ({"region": "Kenya", "baseline": [1991, 2020]}, "1981-2010"),
    ({"region": "Kenya", "results": ["a.nc"]}, "existing"), ({"mode": "existing"}, "results"), ({"mode": "existing", "results": ["x.nc"], "region": "Kenya"}, "region"),
    ({"mode": "existing", "results": ["../server.py"]}, "No such result"), ({"region": "Kenya", "indicators": ["wind"]}, "wind"), ({"region": "Kenya", "seasons": ["XYZ"]}, "XYZ"),
    ({"region": "Kenya", "comparison": [2011, 2015]}, "10 years"), ({"region": "Kenya", "comparison": [2011, 2025], "trend_period": [1981, 2024]}, "same year"),
    ({"region": "Kenya", "formats": []}, "format"), ({"region": "Kenya", "colour": "red"}, "colour"), ({"region": "Kenya", "formats": ["odt"]}, "odt")])
def test_impossible_options_are_refused(given, words):
    if "region" in given and "comparison" not in given: given = {**given, "trend_period": [1981, 2025]}
    with pytest.raises(ValueError, match=re.escape(words)): resolve(ReportRequest(**given))


def test_defaults_are_recorded():
    s = resolve(ReportRequest(region="Kenya", trend_period=(1981, 2025), indicators=["drought", "very wet days"], seasons=["OND"]))
    assert s["baseline"] == [1981, 2010] and s["comparison"] == [2011, 2025] and s["indicators"] == ["SPI12", "R95p"] and s["min_coverage_pct"] == 80


def test_subject_sets_indicators_title_and_last_year(monkeypatch):
    from climate import analysis
    monkeypatch.setattr(analysis, "years_on_disk", lambda n: list(range(1981, {"pr": 2023, "tas": 2025, "tasmax": 2024, "tasmin": 2024}[n] + 1)))
    s = resolve(ReportRequest(region="Kenya", subject="temperature")); assert s["trend_period"] == [1981, 2024] and "rainfall" not in s["indicators"] and s["title"] == "Temperature change and heat: Kenya" and "rain" not in s["question"]
    s = resolve(ReportRequest(region="Kenya", indicators=["tmean"])); assert s["trend_period"] == [1981, 2025] and s["subject"] == "temperature"
    s = resolve(ReportRequest(region="Kenya")); assert s["trend_period"] == [1981, 2023] and s["title"].startswith("Rainfall variability")
    s = resolve(ReportRequest(region="Kenya", subject="both")); assert {"rainfall", "tmean"} <= set(s["indicators"]) and s["title"] == "Rainfall and temperature change: Kenya"
    with pytest.raises(ValueError, match="not both"): resolve(ReportRequest(region="Kenya", subject="both", indicators=["tmean"]))


def test_chosen_files_are_never_replaced(tmp_path, monkeypatch):
    from climate import analysis
    from climate.report import evidence
    for m in (evidence, analysis): monkeypatch.setattr(m, "OUTPUTS", tmp_path)
    monkeypatch.setattr(analysis, "index_signature", lambda k, iso, *a: "sig" if iso == ["KEN"] or len(iso) > 1 else "")
    whole = {"boundaries_sha256": analysis.boundaries_sha256(), **dict.fromkeys(analysis.REQUIRED, "x")}            # without these a stored result does not count as current
    for rid in ("africa", "ken"):
        f = analysis.index_file("CDD", rid, 1981, 2025, 1, None); f.parent.mkdir(parents=True); xr.Dataset(attrs={"signature": "sig", "settings": "{}", **whole}).to_netcdf(f)
    def pick(mode, files):
        ev = SimpleNamespace(files={}); x = evidence.Files({"mode": mode, "files": files, "region_id": "ken", "region": "ken", "trend_period": [1981, 2025]}, ev); return x.index("CDD").parent.name, [q["used_as"] for q in ev.files.values()]
    assert pick("existing", ["indices/ken/CDD_1981_2025.nc"]) == ("ken", [evidence.CHOSEN]) and pick("analyze", [])[0] == "africa"
    assert pick("existing", ["indices/ken/Rx5day_1981_2025.nc"])[1] == [evidence.ADDED]
    xr.Dataset(attrs={"signature": "old", "settings": "{}"}).to_netcdf(tmp_path / "indices/ken/CDD_1981_2025.nc")
    with pytest.raises(ValueError, match="other input files"): pick("existing", ["indices/ken/CDD_1981_2025.nc"])     # an outdated chosen file is an error, not a reason to take another


# ------------------------------------------------------------------ complete reports

def build_data(tmp):
    rng = np.random.default_rng(1)
    for y in range(1981, END + 1):
        t = pd.date_range(f"{y}-01-01", f"{y}-12-31"); shape = (len(t), len(LAT), len(LON))
        season = 1 + .9 * np.cos(2 * np.pi * (t.dayofyear.values - 15) / 365.25)[:, None, None]
        x = rng.gamma(.5, 9, shape) * (rng.random(shape) < .35 * season) * (1 + .008 * (y - 1981))
        f = tmp / f"data/africa/pr/pr_{y}.nc"; f.parent.mkdir(parents=True, exist_ok=True)
        xr.DataArray(x.astype("float32"), dims=("time", "latitude", "longitude"), name="pr", attrs={"units": "mm/day"}, coords={"time": t, "latitude": LAT, "longitude": LON}).to_netcdf(f)


def environment(tmp):
    return {**os.environ, "CLIMATE_MCP_DATA": str(tmp / "data"), "CLIMATE_MCP_OUTPUTS": str(tmp / "out"), "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def make(tmp, ok=True, **request):
    """A report through the command line. Returns the answer, or the message when it is refused."""
    q = tmp / f"request_{abs(hash(json.dumps(request, sort_keys=True)))}.json"; q.write_text(json.dumps(request), encoding="utf-8")
    p = subprocess.run([sys.executable, "-m", "climate.report", "make", str(q)], cwd=ROOT, env=environment(tmp), capture_output=True, text=True, encoding="utf-8", timeout=900)
    assert (p.returncode == 0) == ok, p.stdout[-1500:] + p.stderr[-1500:]
    return json.loads(p.stdout[p.stdout.index("{"):]) if ok else p.stdout + p.stderr


def has_browser():
    return bool(render.browsers())


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("report"); build_data(tmp)
    full = make(tmp, region="Lesotho", indicators=["rainfall", "rainfall_cv", "CDD", "Rx5day", "SPI12"], formats=["pdf", "html", "docx"] if has_browser() else ["html", "docx"])
    return tmp, full


def parts(folder):
    load = lambda n: json.loads((Path(folder) / "audit" / n).read_text(encoding="utf-8"))
    return load("report.json"), load("evidence.json"), check.read_statistics(Path(folder) / "statistics.csv")


def failed(checks): return {c["rule"] for c in checks if c["status"] == "failed"}


def test_complete_report(world):
    tmp, a = world; f = Path(a["folder"])
    assert a["state"] == "ready_for_review" and not a["gaps"] and not a["failed_checks"] and a["checks"]["human_review"] == "not_done"
    for n in (f"{f.name}.html", f"{f.name}.docx", "statistics.csv", f"{f.name}.zip", *(f"audit/{k}.json" for k in ("report", "evidence", "manifest", "validation", "request"))): assert (f / n).stat().st_size > 200, n
    r, claims, results = parts(f)
    assert results["rainfall.DJF.all.ref"].period == "1982–2010" and results["rainfall.DJF.all.ref"].n == 29 and results["rainfall.annual.all.ref"].n == 30
    text = " ".join(check.canonical(r)); assert "no scientific review has been recorded" in text and "nan" not in text.lower().split()
    assert results["drought.all.change"].unit == "percentage points"
    # an independent mean from the files: weights by the area of the cells inside the country
    from climate import regions
    c = regions.countries(); part = c[c.iso3 == "LSO"].reset_index(drop=True); w = regions.overlap_weights(part, LAT, LON)[0]
    y = []
    for k in range(1981, 2011):
        with xr.open_dataset(tmp / f"data/africa/pr/pr_{k}.nc") as d: v = d["pr"].sum("time").values * 365.25 / d.sizes["time"]
        y.append(float((v * w.reshape(v.shape)).sum() / w.sum()))
    assert results["rainfall.annual.all.ref"].value == pytest.approx(np.mean(y), rel=1e-4)


def test_folder_and_files_carry_date_area_and_title(world):
    f = Path(world[1]["folder"]); assert re.fullmatch(r"\d{4}-\d\d-\d\d_.*Lesotho.*", f.name) and world[1]["report_id"] == f.name
    pics = sorted((f / engine.figures.FOLDER).iterdir()); assert pics and all(re.fullmatch(r"\d{4}-\d\d-\d\d_Lesotho_Figure-\d\d_[a-z-]+\.(png|svg)", x.name) for x in pics), [x.name for x in pics]
    assert {x.name for x in f.iterdir() if x.is_file()} == {"statistics.csv", f"{f.name}.zip", *(x.name for x in engine._edition_files(f).values())}


def test_a_name_is_never_used_twice(tmp_path):
    from climate import names
    n = f"{names.today()}_Work"; a, work, final = engine._reserve(tmp_path, n); assert a == n
    assert engine._reserve(tmp_path, n)[0] == f"{n}_2"                                   # the first is still being made
    os.replace(work, final); assert engine._reserve(tmp_path, n)[0] == f"{n}_3" and final.is_dir()


def test_formats_say_the_same(world):
    f = Path(world[1]["folder"]); r = parts(f)[0]; files = engine._edition_files(f); assert {"html", "docx"} <= set(files)
    c = check.editions(r, files); assert not failed(c) and all(" 0 missing, 0 unexpected" in x["observed"] for x in c) and len(c) == len(files)


def test_one_changed_number_in_an_edition_is_found(world, tmp_path):
    f = Path(world[1]["folder"]); r, _, results = parts(f); raw = (f / f"{f.name}.html").read_text(encoding="utf-8")
    old = f"{results['rainfall.annual.all.recent'].display}\u00a0mm"; assert old in raw
    g = tmp_path / "report.html"; g.write_text(raw.replace(old, "123\u00a0mm", 1), encoding="utf-8"); assert failed(check.editions(r, {"html": g}))
    g.write_text(raw.replace("</main>", "<p>Rainfall fell by 99 mm.</p></main>"), encoding="utf-8"); assert failed(check.editions(r, {"html": g}))


@pytest.mark.parametrize("what", ["value", "display", "period", "unit", "denominator", "claim", "reference", "table", "withheld", "loose"])
def test_wrong_evidence_is_found(world, what):
    r, claims, results = parts(world[1]["folder"]); assert not failed(check.evidence(r, claims, results))
    x = results["rainfall.annual.all.recent"]
    if what == "value": x.value += 100
    elif what == "display": x.display = "1"
    elif what == "period": x.period = "1995–2009"
    elif what == "unit": x.unit = "days"
    elif what == "denominator":                                                         # the same areas, but as shares of the whole place
        for k in ("up", "down", "none"):
            q = results[f"rainfall.annual.all.area_{k}"]; q.value *= .5; q.display = stats.show(q.value, q.unit, q.kind)
    elif what == "claim": claims["claims"][0]["text"] = claims["claims"][0]["text"].replace("rainfall", "rainfall, driven by El Niño,", 1)
    elif what == "reference": next(b for b in r["blocks"] if b["type"] == "figure")["number"] = 99
    elif what == "table":
        b = next(b for b in r["blocks"] if b.get("id") == "key"); b["rows"][0][2] = "5"
    elif what == "withheld": x.value, x.display, x.status = None, "n/a", "withheld"
    elif what == "loose": next(b for b in r["blocks"] if b["type"] == "p")["text"] += " Losses reached 5 million."
    assert failed(check.evidence(r, claims, results)), what


def test_a_map_with_a_wrong_title_is_found(tmp_path):
    f = tmp_path / "a.nc"; xr.Dataset({"mean": ("x", [1.])}, attrs={"variable": "rainfall", "season": "MAM"}).to_netcdf(f)
    story = lambda key: SimpleNamespace(blocks=[{"type": "figure", "number": 1, "draw": {"kind": "maps", "panels": [[key, "mean", None]]}}])
    assert not failed(engine._maps_match(story("rainfall.MAM"), SimpleNamespace(maps={"rainfall.MAM": f})))
    assert failed(engine._maps_match(story("rainfall.OND"), SimpleNamespace(maps={"rainfall.OND": f})))


def test_numbers_need_a_record():
    from climate.report.story import Writer
    with pytest.raises(RuntimeError): Writer(SimpleNamespace(results={}), {}).say("Rainfall fell by 12 mm.")


def test_one_failing_format_does_not_stop_the_others(world, tmp_path, monkeypatch):
    f = Path(world[1]["folder"]); shutil.copytree(f / engine.figures.FOLDER, tmp_path / engine.figures.FOLDER); (tmp_path / "audit").mkdir()
    def broken(*a, **k): raise RuntimeError("disk full")
    monkeypatch.setattr(render, "docx", broken); made, c = engine._editions(parts(f)[0], tmp_path, ["html", "docx"], lambda t: None)
    assert list(made) == ["html"] and "Making docx" in failed(c) and not (tmp_path / "report.docx").exists()


def test_review_is_only_by_a_person_and_for_these_files(world, tmp_path):
    f = tmp_path / "copy"; shutil.copytree(world[1]["folder"], f)
    assert engine.validate(f)["state"] == "ready_for_review"
    with pytest.raises(ValueError): engine.record_review(f, " ")
    assert engine.record_review(f, "Test reviewer")["state"] == "reviewed"
    g = engine._edition_files(f)["html"]; g.write_text(g.read_text(encoding="utf-8") + "<!-- changed -->", encoding="utf-8"); v = engine.validate(f)
    assert v["state"] == "draft_partial" and "Files unchanged" in v["failed_checks"][0] and not v["review"]["covers_these_files"]


def test_existing_results_incomplete_and_stale_data(world):
    tmp, a = world; used = [k for k in json.loads((Path(a["folder"]) / "audit/manifest.json").read_text(encoding="utf-8"))["results_used"] if "/variability/" in f"/{k}"]
    annual = next(k for k in used if "rainfall_annual" in k)
    with ThreadPoolExecutor(2) as pool:
        one = pool.submit(make, tmp, mode="existing", results=used, formats=["html"], profile="brief")
        two = pool.submit(make, tmp, region="Lesotho", indicators=["rainfall", "tmean"], seasons=["annual"], formats=["html"], profile="brief")
        three = one.result() and pool.submit(make, tmp, ok=False, region="Lesotho", indicators=["rainfall", "tmean"], seasons=["annual"], formats=["html"], allow_partial=False)
        old, part, refused = one.result(), two.result(), three.result()
    # nothing is calculated again, and the numbers are those of the first report
    m = json.loads((Path(old["folder"]) / "audit/manifest.json").read_text(encoding="utf-8")); assert {x["used_as"] for x in m["results_used"].values()} == {"chosen in the request"} and not old["additional_results"] and all(len(x["sha256"]) == 64 for x in m["results_used"].values())
    assert parts(old["folder"])[2]["rainfall.annual.all.trend"].value == parts(a["folder"])[2]["rainfall.annual.all.trend"].value and old["state"] == "ready_for_review"
    # exactly the supplied files, byte for byte, and no other
    from climate.quality import file_sha256
    assert {Path(k).name for k in m["results_used"]} == {Path(k).name for k in used} and all(x["sha256"] == file_sha256(tmp / "out" / k) for k, x in m["results_used"].items())
    # a missing indicator is a named gap, and the report says that it is a draft
    assert part["state"] == "draft_partial" and part["gaps"][0]["indicator"] == "tmean"; html = Path(part["files"]["html"]).read_text(encoding="utf-8")
    assert "Draft, incomplete" in html and "Not available: Mean temperature" in html
    r, claims, results = parts(part["folder"]); next(c for c in claims["claims"] if c["text"].startswith("Not available"))["text"] = "All is well."
    assert "Gaps are named" in failed(check.evidence(r, claims, results))
    assert "tas" in refused or "emperature" in refused
    # changed input: the stored result may not be used any more
    f = tmp / "data/africa/pr/pr_2000.nc"
    with xr.open_dataset(f) as d: x = d["pr"].load()
    f.unlink(); (x * 1.1).assign_attrs(units="mm/day").to_netcdf(f)
    assert "other input files" in make(tmp, ok=False, mode="existing", results=[annual], formats=["html"])
    # one day missing inside a year: no report
    f.unlink(); x[np.arange(len(x.time)) != 200].to_netcdf(f); word = make(tmp, ok=False, region="Lesotho", indicators=["rainfall"], seasons=["annual"], formats=["html"]); assert "problem" in word or "2000" in word
    f.unlink(); x.to_netcdf(f)


def test_real_client(tmp_path):
    from test_server import session
    build_data(tmp_path)

    async def body(s, call, job):
        assert "Atlantis" in await call("generate_report", ok=False, region="Atlantis")
        a = await job("generate_report", region="Lesotho", indicators=["rainfall"], seasons=["annual", "DJF"], profile="brief", formats=["html", "docx"])
        assert a["state"] == "ready_for_review" and Path(a["files"]["html"]).is_file() and Path(a["files"]["docx"]).is_file() and Path(a["bundle"]).is_file()
        assert (await call("validate_report", report_id=a["report_id"]))["passed"] and a["report_id"] in (await call("list_available"))["reports"]
        assert "Unknown report" in await call("validate_report", ok=False, report_id="../x")
        j = await call("analyze_variability", variable="rainfall", region="Lesotho", season="annual"); n = 0         # an earlier job by its id
        while j["state"] == "running" and n < 100: n += 1; await asyncio.sleep(1); j = await call("job_status", job_id=j["job_id"])
        b = await job("generate_report", mode="existing", results=[j["job_id"]], profile="brief", formats=["html"])
        assert b["state"] == "ready_for_review" and list(b["files"]) == ["html"]
    session(environment(tmp_path), body)
