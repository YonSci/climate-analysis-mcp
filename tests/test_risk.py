"""Hazard, exposure, vulnerability and risk stay apart; a ranking only on request and with all parts."""
import csv, json, sys
from pathlib import Path
import numpy as np, pytest, xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate import analysis, compare, config, regions, risk
WHERE = ["Kenya", "Uganda", "Ethiopia", "Somalia", "Rwanda", "Burundi"]
IDS = [regions.resolve(w)[0] for w in WHERE]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Yearly regional values without any grid: the n-th region has n + 2 extreme years after 2010."""
    for m in (risk, compare): monkeypatch.setattr(m, "OUTPUTS", tmp_path / "out")
    monkeypatch.setattr(risk, "DATA", tmp_path / "data"); (tmp_path / "data/exposure").mkdir(parents=True)
    monkeypatch.setattr(analysis, "need", lambda *a: None); monkeypatch.setattr(analysis, "last_year", lambda *a: 2025); monkeypatch.setattr(analysis, "provenance", lambda *a, **k: {"input_years": "1981-2025"})
    years = np.arange(1981, 2026)

    def field(k, region, rid, iso, start, end):
        v = np.concatenate([np.arange(1.0, 31), np.full(15, 5.0)]); v[30:30 + IDS.index(rid) + 2] = 99.0
        return xr.DataArray((v if k in ("Rx1day", "Rx5day", "HWF", "TXx", "CDD") else -v)[:, None], dims=("year", "x"), coords={"year": years})
    monkeypatch.setattr(compare, "_index_field", field); monkeypatch.setattr(compare, "_mean", lambda x, iso: (x.isel(x=0), 100.0))
    return tmp_path


def table(world, rows=None, change=None, name="d"):
    if rows is None:
        rows = [("exposure", w, "People", 100.0 * (6 - i), "persons", 2020, "Census", "") for i, w in enumerate(WHERE)]
        rows += [("vulnerability", w, "Poor housing", 50, "%", 2020, "Survey", "more") for w in WHERE] + [("vulnerability", w, "Warning", 20 * i, "%", 2020, "Survey", "less") for i, w in enumerate(WHERE)]
    rows = [list(r) for r in rows]
    for (i, c), v in (change or {}).items(): rows[i][risk.COLUMNS.index(c)] = v
    with open(world / f"data/exposure/{name}.csv", "w", newline="", encoding="utf-8") as h: csv.writer(h).writerows([risk.COLUMNS, *rows])
    return name


def read(r, what):
    with open(Path(r["folder"]) / r["files"][what], encoding="utf-8-sig") as h: return list(csv.DictReader(h))


def test_scores_follow_the_past_of_the_place():
    ref = np.arange(1, 31)                                                       # 30 different values
    assert risk.scores([0, 15.5, 31], ref, "high").tolist() == [0, 0, 1] and risk.scores([0, 15.5, 31], ref, "low").tolist() == [1, 0, 0]
    assert risk.scores([24.5], ref, "high")[0] == pytest.approx((80 - 50) / 40)              # 24 of 30 are lower: 80th percentile
    assert risk.scores([0, 0], np.zeros(30), "high").tolist() == [0, 0]                      # an index that is always zero is no hazard
    assert np.isnan(risk.scores([np.nan], ref, "high")[0])
    p, s = risk.frequency_severity([0, .5, .6, 1, np.nan], .6); assert (p, s) == (0.5, pytest.approx(.8)) and risk.frequency_severity([0, 0], .6) == (0, 0)


def test_the_registry_is_complete():
    assert risk.domains() == ["agriculture", "water", "floods", "health", "food_security", "infrastructure", "livestock"]
    for k, d in risk.catalogue()["domains"].items():
        assert d["hazards"] and d["exposure"] and d["vulnerability"] and d["also_needed"], k
        assert all(q["higher_means"] in ("more", "less") for q in d["vulnerability"]) and all("unit" in q for q in d["exposure"] + d["vulnerability"])
        for h, ind in d["hazards"].items(): assert not {"SPI12", "rainfall", "PRCPTOT"} <= set(ind) and len(set(ind) & {"SPI12", "SPEI12"}) < 2      # rain is not counted twice


def test_hazard_alone_is_never_called_a_risk(world):
    r = risk.assess_risk("floods", ["Kenya", "Uganda"], work="Floods"); assert r["level"] == "hazard only" and "not a risk assessment" in r["notes"]["scope"] and "relative_risk" not in r and "flood" in r["notes"]["also_needed"]
    h = {q["region"]: q for q in read(r, "hazard")}; assert (h["Kenya"]["event_years"], h["Uganda"]["event_years"], h["Kenya"]["years"]) == ("2", "3", "15") and float(h["Kenya"]["hazard_score"]) == pytest.approx(2 / 15, abs=.001)
    assert .2 < float(h["Kenya"]["reference_frequency"]) < .3                                      # an event is about the most extreme quarter
    form = read(r, "form"); assert {q["component"] for q in form} == {"exposure", "vulnerability"} and all(not q["value"] and not q["source"] for q in form) and tuple(form[0]) == risk.COLUMNS


def test_parts_stand_side_by_side_until_somebody_asks(world):
    r = risk.assess_risk("floods", WHERE, table(world)); assert "not combined" in r["level"] and "relative_risk" not in r and "form" not in r["files"] and {"exposure", "vulnerability"} <= set(r["files"])
    only = [("exposure", "KEN", "People", 5, "persons", 2020, "Census", "")]; r = risk.assess_risk("floods", ["Kenya"], table(world, only, name="e")); assert r["level"] == "hazard and exposure" and {q["component"] for q in read(r, "form")} == {"vulnerability"}


def test_the_relative_risk_by_hand(world):
    r = risk.assess_risk("floods", WHERE, table(world), True); q = {k["region"]: k for k in read(r, "relative_risk")}; assert r["level"] == "relative risk ranking"
    for i, w in enumerate(WHERE):
        name = regions.resolve(w)[1]; want = 100 * (i + 2) / 15 * 1 * (6 - i) / 6 * (.5 + (1 - .2 * i)) / 2; assert float(q[name]["relative_score"]) == pytest.approx(want, abs=.01), w
    s = [float(k["relative_score"]) for k in q.values()]; assert [int(k["rank"]) for k in q.values()] == [1 + sum(b > a for b in s) for a in s]
    assert all(int(k["rank_lowest"]) <= int(k["rank"]) <= int(k["rank_highest"]) for k in q.values()) and any(k["rank_lowest"] != k["rank_highest"] for k in q.values())
    assert "not a probability, not a loss" in r["notes"]["scope"]; a = json.loads(next(Path(r["folder"]).glob("*about.json")).read_text(encoding="utf-8")); assert a["formula"] and len(a["data_sha256"]) == 64


def test_no_ranking_without_all_parts(world):
    with pytest.raises(ValueError, match="hazard alone"): risk.plan("floods", WHERE, None, True)
    with pytest.raises(ValueError, match="at least 5 regions"): risk.plan("floods", WHERE[:4], table(world), True)
    with pytest.raises(ValueError, match="no vulnerability"): risk.plan("floods", WHERE, table(world, [("exposure", w, "People", 5, "persons", 2020, "C", "") for w in WHERE], name="x"), True)
    rows = [("exposure", w, "People", 5, "persons", 2020, "C", "") for w in WHERE] + [("vulnerability", w, "Poor", 5, "%", 2020, "C", "more") for w in WHERE[:4]]
    r = risk.assess_risk("floods", WHERE, table(world, rows, name="y"), True); assert "relative_risk" not in r and any("only 4 regions" in k for k in r["warnings"]) and "not combined" in r["level"]


@pytest.mark.parametrize("change, text", [({(0, "source"): ""}, "source is empty"), ({(0, "value"): "1,000"}, "number without separators"), ({(0, "value"): -1}, "zero or more"), ({(0, "value"): "nan"}, "zero or more"), ({(6, "value"): 120}, "more than 100"),
                                          ({(0, "component"): "hazard"}, "calculated here"), ({(0, "higher_means"): "less"}, "higher exposure"), ({(1, "place"): "KEN"}, "twice for Kenya"), ({(1, "unit"): "thousands"}, "another unit"),
                                          ({(0, "place"): "Atlantis"}, "line 2: Unknown region"), ({(0, "year"): 20}, "not plausible")])
def test_doubtful_figures_are_refused_with_their_line(world, change, text):
    with pytest.raises(ValueError, match=text): risk.plan("floods", WHERE, table(world, change=change))


def test_weak_points_of_the_data_are_named(world):
    r = risk.assess_risk("floods", WHERE, table(world, change={(0, "year"): 2009, (1, "source"): "Other"})); t = " ".join(r["warnings"]); assert "far apart" in t and "different sources" in t
    for bad, text in (("../secret", "without folder"), ("none", "no file")):
        with pytest.raises(ValueError, match=text): risk.plan("floods", WHERE, bad)
    with pytest.raises(ValueError, match="Unknown domain"): risk.plan("war", WHERE)


def test_equal_scores_share_a_rank():
    assert risk.ranks([3, 1, 3, 0]).tolist() == [1, 3, 1, 4]
