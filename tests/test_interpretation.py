"""The optional section "Synthesis (AI-assisted)". Phase 1: the short list of facts that a saved report gives to the assistant."""
import csv, json, shutil, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from climate.report import engine, facts
from test_report import build_data, make

ASK = dict(region="Lesotho", indicators=["rainfall", "rainfall_cv", "CDD", "Rx5day", "SPI12"], formats=["html"])


@pytest.fixture(scope="module")
def two(tmp_path_factory):
    """The same report twice on the same data."""
    tmp = tmp_path_factory.mktemp("facts"); build_data(tmp)
    return [Path(make(tmp, **ASK)["folder"]) for _ in range(2)]


def edit(folder, to, change):
    """A copy of the audit files and statistics with changed records."""
    shutil.copytree(folder / "audit", to / "audit")
    with open(folder / "statistics.csv", encoding="utf-8-sig", newline="") as f: rows = list(csv.DictReader(f))
    e = json.loads((to / "audit/evidence.json").read_text(encoding="utf-8"))
    rows = change(rows, e) or rows
    (to / "audit/evidence.json").write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")
    with open(to / "statistics.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    return to


def test_ids_are_the_same_in_two_runs(two):
    a, b = (facts.view(f) for f in two)
    assert a["facts"] == b["facts"] and a["limitations"] == b["limitations"] and a["report_id"] != b["report_id"]
    assert facts.every(facts.Saved(two[0])) == facts.every(facts.Saved(two[1]))


def test_a_value_is_shown_as_in_the_report(two):
    s = facts.Saved(two[0]); shown = {i: facts.fact(s, i) for i in facts.every(s)}; seen = 0
    assert set(shown) <= set(s.results)
    for c in s.audit["claims"]:
        for m in facts.check.re.finditer(r"\{(\w+)(?::p)?\}", c["template"]):
            i = c["results"].get(m[1])
            if i in shown and m[0] == f"{{{m[1]}}}": assert shown[i]["display"] in c["text"], c["id"]; seen += 1
            if i and i.endswith("_p") and i[:-2] in shown and m[0].endswith(":p}"): assert shown[i[:-2]]["p"] in c["text"], c["id"]; seen += 1
    assert seen > 10
    t = shown["rainfall.annual.all.trend"]; lo, hi = (s.results[f"rainfall.annual.all.trend_{k}"].display for k in ("low", "high"))
    assert t["interval"] == f"{lo} to {hi}\u00a0mm per decade" and t["label"] == "Trend in annual rainfall, Lesotho, 1981–2022" and t["coverage"] == 100
    assert shown["rainfall_cv.MAM.all.ref"]["label"] == "Reference level of year-to-year variability of March–May rainfall, Lesotho, 1981–2010"


def test_only_results_are_facts_and_the_report_is_not_changed(two):
    before = {q: q.stat().st_mtime_ns for q in two[0].rglob("*")}; v = facts.view(two[0]); s = facts.Saved(two[0])
    assert before == {q: q.stat().st_mtime_ns for q in two[0].rglob("*")} and engine.validate(two[0])["passed"]
    assert v["register"] == "technical" and v["periods"]["{cfg:base}"] == "1981–2010" and v["rules"] and set(v["status"]) >= {f["status"] for f in v["facts"]}
    assert not [i for i in facts.every(s) if i.endswith(("_p", "_low", "_high")) or "trend_check" in i]
    claims = {c["id"]: c for c in s.audit["claims"]}; assert v["limitations"] and all(claims[q["id"]]["text"] == q["text"] for q in v["limitations"])
    assert v["not_shown"] == len(facts.every(s)) - len(v["facts"])


def test_status(two, tmp_path):
    def change(rows, e):
        q = {r["id"]: r for r in rows}; e["detected"].update({f"rainfall.{k}.all.trend": True for k in ("annual", "MAM", "JJAS")} | {"rainfall.OND.all.trend": False})
        for k, p in (("annual", .001), ("MAM", .2)): q[f"rainfall.{k}.all.trend_check"]["value"] = q[f"rainfall.{k}.all.trend"]["value"]; q[f"rainfall.{k}.all.trend_check_p"]["value"] = p
        q["rainfall.JJAS.all.trend_check"]["value"] = -float(q["rainfall.JJAS.all.trend"]["value"]); q["rainfall.JJAS.all.trend_check_p"]["value"] = .001
        for k in ("trend", "trend_p", "trend_low", "trend_high", "ref"): q[f"rainfall.DJF.all.{k}"] |= {"value": "", "display": "n/a", "status": "withheld"}
    s = facts.Saved(edit(two[0], tmp_path, change)); get = lambda i: facts.fact(s, i)
    assert [get(f"rainfall.{k}.all.trend")["status"] for k in ("annual", "MAM", "JJAS", "OND", "DJF")] == ["detected", "sensitive", "sensitive", "not_detected", "withheld"]
    assert get("rainfall.MAM.all.trend_pct")["status"] == "sensitive" and get("rainfall.annual.all.change")["status"] == "descriptive"
    w = get("rainfall.DJF.all.trend"); assert w["display"] == "n/a" and not {"p", "interval"} & set(w)
    assert get("rainfall.DJF.all.ref")["status"] == "withheld"
    assert {f["status"] for f in facts.view(tmp_path, ["rainfall", "DJF"])["facts"]} >= {"withheld", "descriptive"}


def test_topics(two):
    s = facts.Saved(two[0]); got = lambda *t: {(s.results[f["id"]].indicator, s.results[f["id"]].season) for f in facts.view(two[0], list(t))["facts"]}
    assert got("CDD") == {("CDD", "annual")} and got("rainfall", "March–May") == {("rainfall", "MAM")} and got("Longest dry spell of the year", "lesotho") == got("cdd")
    assert got("rainfall", "MAM", "OND") == {("rainfall", "MAM"), ("rainfall", "OND")}
    with pytest.raises(ValueError, match="Unknown topic.*rainfall_cv"): facts.view(two[0], ["maize"])


def test_the_answer_stays_small_for_a_large_report(two, tmp_path):
    """As large as the report for Africa: 60 places with all their records, every one used by the text."""
    def change(rows, e):
        out = list(rows)
        for k in range(60):
            for r in rows:
                if ".all." in r["id"]: out.append(r | {"id": r["id"].replace(".all.", f".p{k}."), "place": f"p{k}", "place_name": f"Democratic Republic of the Place {k}"})
        e["claims"][0]["used"] = [r["id"] for r in out if r["value"]]
        return out
    f = edit(two[0], tmp_path, change); assert len(facts.Saved(f).results) > 10_000
    for t in (None, ["rainfall"], ["p7"], ["Democratic Republic of the Place 59", "annual"]):
        v = facts.view(f, t); assert facts.size(v) < 15_000 and len(v["facts"]) > 20 and v["not_shown"] > 0 and "topics" in v["note"]


def test_reports_without_results_are_refused(two, tmp_path):
    f = edit(two[0], tmp_path, lambda rows, e: e.pop("detected") and None)
    with pytest.raises(ValueError, match="older version"): facts.view(f)
    (f / "audit/validation.json").write_text('{"state": "blocked"}', encoding="utf-8")
    with pytest.raises(ValueError, match="blocked"): facts.view(f)
