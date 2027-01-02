"""The optional section "Synthesis (AI-assisted)". The short list of facts that a saved report gives to the assistant, and the checks of
the sentences that come back."""
import csv, json, os, re, shutil, sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from climate.report import check, engine, facts, interpret, stats
from climate.report.evidence import NAME, SHORT, Result
from climate.report.story import Writer
from test_report import build_data, has_browser, make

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


# ------------------------------------------------------------------ the rules for sentences

def small():
    """A report in memory: West has a detected trend, East a sensitive one, Mid none, and South was withheld."""
    s = object.__new__(facts.Saved); s.results, s.detected, s.ev = {}, {}, s
    def add(id, value, kind, unit="mm", signed=False, **k):
        ind, season, place, what = id.split("."); value = float("nan") if value is None else value
        s.results[id] = Result(id=id, indicator=ind, statistic=k.pop("statistic", what), place=place, place_name=place.title(), season=season, period=k.pop("period", "1981–2025"), value=None if value != value else value,
                               display=stats.show(value, unit, kind, signed), unit=unit, kind=kind, source="test", status="withheld" if value != value else "ok", **k)
    for place, slope, p, check_p, found in (("west", 20.6, .0004, .001, True), ("east", -18.9, .011, .2, True), ("mid", 3.1, .62, .7, False), ("south", None, None, None, False)):
        a = f"rainfall.annual.{place}"
        for t in ("trend", "trend_check"):
            for e, v in (("", slope), ("_low", slope and slope - 9), ("_high", slope and slope + 9)): add(f"{a}.{t}{e}", v, "trend", signed=True, per_decade=True)
            add(f"{a}.{t}_p", p if t == "trend" else check_p, "p", "1")
        s.detected[f"{a}.trend"] = found
        add(f"{a}.ref", slope and 700., "mean", period="1981–2010"); add(f"{a}.change", slope and slope * 2, "change", signed=True, period="2011–2025 minus 1981–2010")
    add("SPI12.annual.west.trend", .2, "trend", "1", True)
    s.audit = {"settings": {"base": "1981–2010", "new": "2011–2025", "trend": "1981–2025", "check": "1985–2025", "tests": 61}, "claims": [{"id": "C007", "kind": "limitation", "text": "One rainfall product.", "used": []}, {"id": "C001", "kind": "observation", "text": "x", "used": []}]}
    s.report = {"blocks": [{"type": "heading", "text": "9. Limitations"}, {"type": "p", "claims": ["C007"]}]}
    s.study, s.state, s.writer = {"audience": "technical"}, "ready_for_review", Writer(s, s.audit["settings"])
    return s


S = small()
W, E_, M, X = (f"rainfall.annual.{k}.trend" for k in ("west", "east", "mid", "south"))
OK = f"Annual rainfall in the west increased by {{{W}:abs}} over {{cfg:trend}} ({{{W}_p:p}})."
rules = lambda *t, register="technical": {q["rule"] for q in interpret.validate([list(t)], S, register)}

RULES = [  # rule, accepted, rejected
    ("no typed numbers", OK, f"Annual rainfall in the west increased by 20 mm, against {{{W}}} in the trend."),
    ("no typed numbers", f"The wettest five days of the year and SPI-12 agree with the trend of {{{W}}}.", f"Two regions have the trend of {{{W}}}."),
    ("known ids", OK, "Annual rainfall in the west has a trend of {rainfall.annual.north.trend}."),
    ("known ids", f"In {{cfg:new}} the west has a trend of {{{W}}}.", f"With {{cfg:tests}} tests the west has a trend of {{{W}}}."),
    ("grounded sentences", "The results rest on the data of a single source {C007}.", "The picture is the same in {cfg:trend} in all of the regions."),
    ("status not_detected", f"The centre shows no detected trend ({{{M}}}, {{{M}_p:p}}).", f"Rainfall in the centre increased by {{{M}}}."),
    ("status not_detected", f"The trend in the centre is not significant ({{{M}}}).", f"The trend in the centre is significant ({{{M}}})."),
    ("status sensitive", f"The decrease in the east ({{{E_}}}) is sensitive to the start year.", f"Annual rainfall in the east decreased by {{{E_}:abs}}."),
    ("status sensitive", f"In the east the trend is sensitive to the first years ({{{E_}}}).", f"The trend in the east is not sensitive to the first years ({{{E_}}})."),
    ("withheld results", f"The west has a trend of {{{W}}}.", f"The south has a trend of {{{X}}}."),
    ("withheld results", f"The place is {{{W}:place}}, which is in the west.", f"The place is {{{X}:place}}, which is in the south."),
    ("direction of the number", f"The west became wetter, by {{{W}:abs}}.", f"Annual rainfall in the west declined, with a trend of {{{W}}}."),
    ("direction of the number", f"Rainfall in the west was {{rainfall.annual.west.change:abs}} higher in {{cfg:new}}.", f"The trend in the west is {{{W}:abs}} over the record."),
    ("no causes", f"The increase of {{{W}}} coincides with that of the change, {{rainfall.annual.west.change}}.", f"The increase of {{{W}}} is due to a warmer ocean."),
    ("no causes", OK, f"The increase of {{{W}}} is consistent with El Nino and with climate\u00a0change."),
    ("no forecasts", f"Rainfall in the west has increased by {{{W}:abs}}.", f"Rainfall in the west will increase further than {{{W}}}."),
    ("no impacts", OK, f"The increase of {{{W}}} is good for the harvests of the west."),
    ("no advice", OK, f"Planners should use the trend of {{{W}}} for the west."),
    ("wording of associations", f"The increase of {{{W}}} occurs alongside the change of {{rainfall.annual.west.change}}.", f"The increase of {{{W}}} is correlated with the change of {{rainfall.annual.west.change}}."),
    ("names of indicators", OK, f"Annual precipitation in the west increased by {{{W}:abs}}."),
    ("language", "One data set stands behind these values {C007}.", f"La pluie annuelle dans cette grande région augmente, {{{W}}}."),
    ("form of a gap", OK, f"The trend in the west {{{W}:rose|fell|did not change}} in the record."),
    ("form of a gap", f"The west has a clear trend ({{{W}_p:p}}).", f"The west has a clear trend ({{{W}_p}})."),
    ("format", OK, f"The west has a trend of {{{W}}}. It is the only one of the regions."),
    ("format", OK, f"The west has a <b>trend</b> of {{{W}}}."),
]


@pytest.mark.parametrize("rule,good,bad", RULES, ids=[f"{i}-{q[0]}" for i, q in enumerate(RULES)])
def test_each_rule(rule, good, bad):
    assert interpret.validate([[good]], S) == [] and rule in rules(bad)
    q = next(q for q in interpret.validate([[good], [good, bad]], S) if q["rule"] == rule); assert (q["paragraph"], q["sentence"]) == (2, 2) and q["change"]


@pytest.mark.parametrize("text,rule", [
    ("Rainfall rose by ２０ mm in the west ({W}).", "no typed numbers"), ("Rainfall rose by ½ in the west ({W}).", "no typed numbers"), ("Rainfall rose by a third of the mean in the west ({W}).", "no typed numbers"),
    ("The in\u00adcrease in the centre is {M}.", "status not_detected"), ("The centre is DRYING and the trend is {M}.", "status not_detected"), ("The centre became more\u2010frequent in the record ({M}).", "status not_detected"),
    ("The west rose as a\u2009result of the warm sea ({W}).", "no causes"), ("The rise in the west is climate-change in the data ({W}).", "no causes"), ("The rise in the west ({W}) means food in\u200bsecurity.", "no impacts"),
    ("The west is wetter than the past [{W}](http://x.org).", "format"), ("The west has {W and the rest is open.", "format"), ("Дождь the west {W}.", "language"),
    ("The SPI-12 of the west has a significant trend ({SPI12.annual.west.trend}).", "status descriptive")])
def test_the_usual_ways_around_a_rule(text, rule):
    assert rule in rules(text.replace("{W", "{" + W).replace("{M}", "{" + M + "}"))


def test_length():
    n = len(interpret.fill(OK, S).split()); fits = interpret.WORDS_MAX // n
    assert interpret.validate([[OK] * fits], S) == [] and [q["rule"] for q in interpret.validate([[OK] * (fits + 1)], S)] == ["length"]
    assert interpret.validate([[OK]] * 5, S) == [] and [q["rule"] for q in interpret.validate([[OK]] * 6, S)] == ["length"]


def test_the_policy_register_may_use_other_names():
    t = f"Annual precipitation in the west increased by {{{W}:abs}}."; assert rules(t) == {"names of indicators"} and not rules(t, register="policy")


def test_names_of_the_report_break_no_rule():
    for n in {*NAME.values(), *SHORT.values()}: assert not rules(f"{n} is shown for the west, with a trend of {{{W}}}."), n


def test_wrong_input_gets_an_answer():
    for bad in (None, [], [[]], "text", [["a"], "b"], [[""]], [[5]]): assert interpret.validate(bad, S)[0]["rule"] == "format", bad


def test_the_filled_sentence_has_the_stored_numbers():
    assert interpret.fill(OK, S) == "Annual rainfall in the west increased by 20.6\u00a0mm per decade over 1981–2025 (p\u00a0<\u00a00.001)."


def test_validation_writes_nothing(two):
    before = {q: q.stat().st_mtime_ns for q in two[0].parent.rglob("*")}; s = facts.Saved(two[0])
    assert interpret.validate([["The mean of the area is {rainfall.annual.all.ref} in {cfg:base}."], ["It was 5."]], s) and before == {q: q.stat().st_mtime_ns for q in two[0].parent.rglob("*")}
    assert interpret.validate([["The mean of the area is {rainfall.annual.all.ref} in {cfg:base}."]], s) == []


# ------------------------------------------------------------------ the derived report

T = "rainfall.annual.all"
TEXT = [["The mean of annual rainfall in {%s.ref:place} was {%s.ref} in {cfg:base} and {%s.recent} in {cfg:new}." % (T, T, T)],
        ["The difference between the periods is {%s.change}." % T, "One data set stands behind these values {LIMIT}."]]


@pytest.fixture(scope="module")
def derived(tmp_path_factory):
    """A complete report in all formats, and the same report with the section."""
    tmp = tmp_path_factory.mktemp("derived"); build_data(tmp)
    parent = Path(make(tmp, **(ASK | {"formats": ["pdf", "html", "docx"] if has_browser() else ["html", "docx"]}))["folder"]); files = snapshot(parent)
    text = [[t.replace("LIMIT", facts.limitations(facts.Saved(parent))[0]["id"]) for t in p] for p in TEXT]
    return parent, files, text, engine.interpret(parent.name, text, "Test Model 1.0", root=parent.parent)


def facts_title(t): return re.sub(r"^\d+(\.\d+)?\.? ", "", t)


def snapshot(folder): return {q.relative_to(folder).as_posix(): (q.stat().st_mtime_ns, engine.sha(q)) for q in Path(folder).rglob("*") if q.is_file()}


def test_the_parent_is_not_changed(derived):
    parent, files, _, a = derived; assert snapshot(parent) == files and engine.validate(parent)["passed"]
    m = json.loads((Path(a["folder"]) / "audit/manifest.json").read_text(encoding="utf-8")); assert m["parent"]["report_id"] == parent.name == a["parent"] and m["parent"]["manifest_sha256"] == files["audit/manifest.json"][1]
    assert m["report_id"] == a["report_id"] == f"{parent.name}_interpreted" == Path(a["folder"]).name


def test_the_derived_report_passes_all_checks(derived):
    f = Path(derived[3]["folder"]); v = engine.validate(f); assert derived[3]["state"] == v["state"] == "ready_for_review" and v["passed"] and not v["failed_checks"], v
    assert set(engine._edition_files(f)) == set(engine._edition_files(derived[0])) and (f / f"{f.name}.zip").is_file()


def test_every_edition_has_the_section_and_its_label(derived):
    parent, _, _, a = derived; f = Path(a["folder"]); r, s = json.loads((f / "audit/report.json").read_text(encoding="utf-8")), facts.Saved(parent)
    note = interpret.NOTE.format(model="Test Model 1.0"); assert "language model (Test Model 1.0)" in dict(map(tuple, r["facts"]))["AI-assisted section"]
    title = next(b["text"] for b in r["blocks"] if b.get("id") == "synthesis"); value = s.show(f"{T}.ref"); assert title in [c["text"] for c in r["contents"]]
    for name, path in engine._edition_files(f).items():
        t = {"html": check.html_text, "docx": check.docx_text}.get(name, lambda p: check.pdf_text(p, r))(path); plain = check._plain(t)
        for want in (note, title, f"was {value} in 1981–2010", r["facts"][-1][1]): assert check._plain(want) in plain, (name, want)
    assert 'class="ai-note"' in (f / f"{f.name}.html").read_text(encoding="utf-8") and "ai-note" not in (parent / f"{parent.name}.html").read_text(encoding="utf-8")


def test_the_rest_of_the_report_is_the_same(derived):
    old, new = (json.loads((Path(q) / "audit/report.json").read_text(encoding="utf-8")) for q in (derived[0], derived[3]["folder"]))
    bare = lambda b: {**b, "text": facts_title(b["text"])} if b["type"] == "heading" else b
    k = next(i for i, b in enumerate(new["blocks"]) if b.get("id") == "synthesis"); rest = new["blocks"][:k] + new["blocks"][k + 2 + len(TEXT):]
    assert [bare(b) for b in rest] == [bare(b) for b in old["blocks"]] and new["blocks"][:k] == old["blocks"][:k] and new["facts"][:-1] == old["facts"]
    n = [int(b["text"].split(".")[0]) for b in new["blocks"] if b["type"] == "heading" and b["level"] == 1 and b["text"][0].isdigit()]; assert n == list(range(1, len(n) + 1))
    title = lambda i: facts_title(next(b["text"] for b in new["blocks"][i:] if b["type"] == "heading" and b["level"] == 1)); assert title(k + 1) in engine.AFTER


def test_the_audit_folder_says_who_wrote_what(derived):
    _, _, text, a = derived; f = Path(a["folder"]); i, e = (json.loads((f / f"audit/{n}.json").read_text(encoding="utf-8")) for n in ("interpretation", "evidence"))
    assert i["submitted"] == text and i["model"] == "Test Model 1.0" and i["date"] and i["rules_version"] and i["validator_version"] == interpret.VERSION
    mine = [c for c in e["claims"] if c["kind"] == interpret.KIND]; assert [c["id"] for c in mine] == [q["claim"] for q in i["sentences"]] and mine[0]["used"] == [f"{T}.ref", f"{T}.recent"]
    assert mine[2]["text"].endswith(f"(see “{facts.Saved(derived[0]).section[facts.limitations(facts.Saved(derived[0]))[0]['id']]}”).")


def test_a_changed_number_in_the_section_is_found(derived, tmp_path):
    f = tmp_path / Path(derived[3]["folder"]).name; shutil.copytree(derived[3]["folder"], f); p = f / f"{f.name}.html"; old = facts.Saved(derived[0]).show(f"{T}.change")
    raw = p.read_text(encoding="utf-8"); at = raw.index('id="synthesis"'); p.write_text(raw[:at] + raw[at:].replace(old, "99\u00a0mm", 1), encoding="utf-8")
    assert any("Same content: html" in x for x in engine.validate(f)["failed_checks"])


def test_second_section_rejection_and_wrong_parents(derived, tmp_path_factory):
    root = tmp_path_factory.mktemp("s"); parent = root / derived[0].name; shutil.copytree(derived[0], parent); text = derived[2]; run = lambda t, m=None, r=parent.name: engine.interpret(r, t, m, root=root)
    bad = run([[text[0][0], "Rainfall will increase by 5 mm."]]); assert bad["state"] == "rejected" and {q["sentence"] for q in bad["problems"]} == {2} and [q.name for q in root.iterdir()] == [parent.name]
    with pytest.raises(ValueError, match="name of the model"): run(text, "x{y}")
    # without a browser and Word this is quick: only the HTML file
    m = json.loads((parent / "audit/manifest.json").read_text(encoding="utf-8"))
    for n in [n for n in m["files"] if n.endswith((".pdf", ".docx")) and "/" not in n]: (parent / n).unlink(); del m["files"][n]
    (parent / "audit/manifest.json").write_text(json.dumps(m), encoding="utf-8")
    a, b = run(text), run(text); assert [a["report_id"], b["report_id"]] == [f"{parent.name}_interpreted", f"{parent.name}_interpreted_2"] and list(b["files"]) == ["html"]
    assert "(name not given)" in Path(a["files"]["html"]).read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="already has"): run(text, r=a["report_id"])
    (parent / "statistics.csv").write_bytes((parent / "statistics.csv").read_bytes() + b"\n")
    with pytest.raises(ValueError, match="were changed"): run(text)
    assert len(list(root.iterdir())) == 3


# ------------------------------------------------------------------ review, and the rules again later

def html_only(derived, root):
    """A small copy of the derived report with its HTML file only, so that a check takes seconds."""
    f = root / Path(derived[3]["folder"]).name; shutil.copytree(derived[3]["folder"], f); m = json.loads((f / "audit/manifest.json").read_text(encoding="utf-8"))
    for n in [n for n in m["files"] if n.endswith((".pdf", ".docx")) and "/" not in n]: (f / n).unlink(); del m["files"][n]
    (f / "audit/manifest.json").write_text(json.dumps(m), encoding="utf-8")
    return f


def test_approval_needs_the_section_to_be_read(derived, tmp_path_factory):
    f = html_only(derived, tmp_path_factory.mktemp("r"))
    with pytest.raises(ValueError, match="Read it, and confirm"): engine.record_review(f, "Reviewer A", "Read", role="Climatologist")
    assert not (f / "audit/review.json").exists() and engine.validate(f)["state"] == "ready_for_review"
    assert engine.record_review(f, "Reviewer A", "Sentence 2 is unclear", "changes")["state"] == "changes_requested"
    v = engine.record_review(f, "Reviewer A", "Read in full", role="Climatologist", ai_section_read=True); assert v["state"] == "reviewed" and v["review"]["ai_section_read"] is True and v["passed"]
    assert engine.clearance.history(f)[-1]["ai_section_read"] is True
    j = f / "audit/review.json"; r = json.loads(j.read_text(encoding="utf-8")); del r["ai_section_read"]; j.write_text(json.dumps(r), encoding="utf-8")
    assert engine.validate(f)["state"] == "ready_for_review"                        # a review without the statement does not count
    with pytest.raises(ValueError, match="can not be authorised"): engine.clearance.authorise(f, "Person B", "Head")


def test_a_report_without_the_section_is_reviewed_as_before(two, tmp_path_factory):
    f = tmp_path_factory.mktemp("w") / two[0].name; shutil.copytree(two[0], f); v = engine.record_review(f, "Reviewer A"); assert v["state"] == "reviewed" and "ai_section_read" not in v["review"]
    assert not [c for c in engine.validate(f)["failed_checks"] if "AI-assisted" in c]


def test_newer_rules_are_applied_to_an_old_section(derived, tmp_path_factory, monkeypatch):
    f = html_only(derived, tmp_path_factory.mktemp("n")); assert engine.validate(f)["passed"]
    monkeypatch.setitem(interpret.FIND, "advice", interpret._pattern(["stands behind"])); monkeypatch.setitem(facts.WORDS, "version", "2")
    v = engine.validate(f); assert not v["passed"] and len(v["failed_checks"]) == 1 and "no advice (stands behind)" in v["failed_checks"][0] and "rules have changed" in v["failed_checks"][0]


@pytest.mark.parametrize("what,found", [("text", "AI-assisted section: text"), ("label", "AI-assisted section: label"), ("record", "AI-assisted section: record")])
def test_a_changed_section_is_found_also_with_new_checksums(derived, tmp_path_factory, what, found):
    f = html_only(derived, tmp_path_factory.mktemp("c")); a = f / "audit"
    if what == "text": x = json.loads((a / "interpretation.json").read_text(encoding="utf-8")); x["submitted"][0][0] = x["submitted"][0][0].replace("mean", "level"); (a / "interpretation.json").write_text(json.dumps(x), encoding="utf-8")
    if what == "label": x = json.loads((a / "report.json").read_text(encoding="utf-8")); x["blocks"] = [b for b in x["blocks"] if b["type"] != "ai_note"]; (a / "report.json").write_text(json.dumps(x), encoding="utf-8")
    if what == "record": (a / "interpretation.json").unlink()
    m = json.loads((a / "manifest.json").read_text(encoding="utf-8")); m["files"] = {n: x | {"sha256": engine.sha(f / n)} for n, x in m["files"].items() if (f / n).is_file()}; (a / "manifest.json").write_text(json.dumps(m), encoding="utf-8")
    assert any(found in c for c in engine.validate(f)["failed_checks"])


def test_an_approved_report_keeps_its_section_and_its_state_when_rules_change(derived, tmp_path_factory, monkeypatch):
    f = tmp_path_factory.mktemp("a") / "r"; shutil.copytree(derived[3]["folder"], f)
    engine.record_review(f, "Reviewer A", "Read", role="Climatologist", ai_section_read=True)
    a = Path(engine.clearance.authorise(f, "Person B", "Head")["folder"]); v = engine.validate(a)
    assert v["state"] == "approved" and v["passed"] and (a / "audit/interpretation.json").is_file()
    monkeypatch.setitem(interpret.FIND, "advice", interpret._pattern(["stands behind"])); v = engine.validate(a)
    assert v["state"] == "approved" and not v["passed"] and engine.RULES_NOW in v["failed_checks"][0]       # a finding, but not a change of the approved files
    os.chmod(a / "audit/interpretation.json", 0o644); (a / "audit/interpretation.json").unlink(); assert engine.validate(a)["state"] == "changed_after_approval"


def test_command_line_asks_for_the_statement(derived, tmp_path_factory, monkeypatch, capsys):
    from climate.report import __main__ as cli
    f = html_only(derived, tmp_path_factory.mktemp("l")); monkeypatch.setattr(engine, "FOLDER", f.parent); go = ["x", "review", f.name, "--reviewer", "Reviewer A", "--role", "Climatologist", "--decision", "approve"]
    monkeypatch.setattr("sys.argv", go)
    with pytest.raises((SystemExit, ValueError)) as e: cli.main()
    assert "--ai-section-read" in str(e.value) and not (f / "audit/review.json").exists()
    monkeypatch.setattr("sys.argv", [*go, "--ai-section-read"])
    with pytest.raises(SystemExit) as e: cli.main()
    assert not e.value.code and '"state": "reviewed"' in capsys.readouterr().out


def test_documents_agree_with_the_program():
    root = Path(engine.__file__).parents[2]; read = lambda n: (root / n).read_text(encoding="utf-8")
    tools = re.findall(r"^@tool\s+def (\w+)", read("server.py"), re.M); assert len(tools) == 35
    for n in ("README.md", "USER_GUIDE.md"): t = read(n); assert all(f"`{k}`" in t for k in tools) and "thirty-seven tools" in t and "twenty-five" not in t and "interpretation.md" in t
    d = read("docs/interpretation.md"); assert all(f"`{k}`" in d for k in facts.WORDS["status"]) and all(k in d for k in facts.WORDS["linking"]) and f"{interpret.PARAGRAPHS} paragraphs or {interpret.WORDS_MAX} words" in d
    for n in ("README.md", "docs/reports.md", "docs/interpretation.md"):                      # links to files of the project lead somewhere
        for k in re.findall(r"\]\((?!https?:|#)([^)#]+)", read(n)): assert ((root / n).parent / k).exists(), (n, k)
    x = json.loads(next((root / "docs/examples").glob("*.interpretation.json")).read_text(encoding="utf-8")); assert not re.search(r"\d", re.sub(r"\{[^}]*\}|SPI-12", "", " ".join(q for p in x["submitted"] for q in p)))
