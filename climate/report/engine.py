"""Makes one report: request, evidence, text, figures, three editions, checks, folder.

The folder is built under a temporary name and gets its final name at the end, so a report is either complete or not there.
Nothing is ever overwritten.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from datetime import date, datetime, timezone
from pathlib import Path

from .. import __version__, captions, names
from ..config import OUTPUTS, replace
from . import check, clearance, descriptive, facts, figures, interpret as interpret_, render, stats
from .evidence import ADDED, Builder
from .request import ReportRequest, resolve
from .story import Story, event_label

SCHEMA = "1.1"
FOLDER = OUTPUTS / "reports"
STATUS = {"ready_for_review": ("Ready for review. Automatic checks passed; no scientific review has been recorded.", "Not reviewed"),
          "draft_partial": ("Draft, incomplete. Some requested results or formats are missing or failed a check; see “Coverage and gaps”. No scientific review has been recorded.", "Draft, incomplete")}
EXACT = re.compile(r"[−+<≥≤]?\d[\d,]*(\.\d+)?$|[−+]?[\d.,]+ to [−+]?[\d.,]+$|n/a$|–$")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dump(path: Path, x):
    path.write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding="utf-8")


def _layout(b: dict):
    """Alignment and column widths (mm, 170 in all) of a table, the same in every edition."""
    cols = list(zip(*b["rows"]))
    b["align"] = ["num" if j and sum(bool(EXACT.match(c)) for c in col) >= 0.6 * len(col) else "" for j, col in enumerate(cols)]
    need = []
    for j, col in enumerate(cols):
        word = max(len(w) for c in (b["columns"][j], *col) for w in re.split(r"[ ]", c)) * 1.0
        full = max(len(c) for c in col)
        after = 2.5 if j and b["align"][j - 1] == "num" and b["align"][j] != "num" else 0
        need.append(after + (max(word, full) + 1.5) if b["align"][j] == "num" else max(word + 1, min(full, 60) * (0.75 if full > 14 else 1.0)))
    # a column is never narrower than its longest word, so that Word does not break inside one; short names stay on one line where there is room
    def least_width(j, whole):
        gap = 2 + (2 if j and b["align"][j - 1] == "num" and b["align"][j] != "num" else 0)
        text = lambda c: len(c) if b["align"][j] == "num" or len(c) <= whole else max(map(len, c.split()), default=0)
        return gap + max([1.75 * len(w) for w in b["columns"][j].split()] + [1.6 * text(c) for c in cols[j]])
    least, whole = ([least_width(j, n) for j in range(len(cols))] for n in (0, 17))
    room, lack = max(0.0, 170 - sum(least)), sum(whole) - sum(least)
    least = [m + (n - m) * min(1.0, room / lack if lack else 0.0) for m, n in zip(least, whole)]
    free, share = max(0.0, 170 - sum(least)), [max(0.0, 170 * n / sum(need) - m) for n, m in zip(need, least)]
    wide = [m + free * s / (sum(share) or 1) for m, s in zip(least, share)]
    b["widths"] = [round(170 * w / sum(wide), 1) for w in wide]
    b["split"] = len(b["rows"]) > 14 or "num" not in b["align"]


def _until(scope) -> str:
    """The last day of the data: the end of the last year, or of the month of a bulletin."""
    if scope.get("dates") and int(scope["dates"][1][:4]) >= scope["trend_period"][1]:
        from .. import event
        d = event.last_day("pr")
        return f"{d.day} {d:%B %Y}"
    if not scope.get("month"):
        return f"31 December {scope['trend_period'][1]}"
    import pandas as pd
    p = pd.Period(scope["month"])
    return f"{p.days_in_month} {p.strftime('%B %Y')}"


def _when(scope) -> str:
    """The years or days a report is about."""
    if scope.get("dates"):
        return event_label(scope)
    return descriptive.span(scope["comparison"] if scope.get("form") else scope["trend_period"])


def _month_name(month: str) -> str:
    from ..drought import MONTHS
    return f"{MONTHS[int(month[5:]) - 1]} {month[:4]}"


def _record(scope, story: Story, b: Builder, state: str, made: str) -> dict:
    span = descriptive.span
    src = "; ".join(dict.fromkeys(captions.SOURCES[v["source"]]["name"] for v in b.inventory.values()))
    blocks = []
    for q in story.blocks:
        q = dict(q)
        if q["type"] == "figure":
            q["credit_text"] = q["credit"]["data"] + (" " + q["credit"]["map"] if q["draw"]["kind"] == "maps" else "")
        if q["type"] == "table":
            _layout(q)
        blocks.append(q)
    r = {"schema_version": SCHEMA, "kicker": scope.get("kicker") or "Climate assessment" if scope["profile"] != "brief" else "Climate brief", "title": scope["title"],
         "subtitle": f"{scope['region_name']}, {_month_name(scope['month']) if scope.get('month') else _when(scope)}", "status": state, "status_text": STATUS[state][0], "status_short": STATUS[state][1],
         "facts": [["Area", scope["region_name"]], ["Reference period", span(scope["baseline"])], *([["Month", _month_name(scope["month"])]] if scope.get("month") else [] if scope.get("form") == "normals" else [["Event", _when(scope)]] if scope.get("form") == "event" else [["Period described", span(scope["comparison"])]] if scope.get("form") else [["Recent period", span(scope["comparison"])], ["Trend period", span(scope["trend_period"])]]),
                   ["Data", src], ["Data until", _until(scope)], ["Prepared", made], ["Prepared by", f"Africa climate tools {__version__} (automated)"]],
         "study": {k: scope[k] for k in ("question", "region_id", "region_name", "baseline", "comparison", "trend_period", "seasons", "indicators", "audience", "profile", "language", "template", "month")} | {k: scope.get(k) for k in ("form", "dates")},
         "footer": f"Africa climate tools {__version__}, {made}.", "blocks": blocks}
    r["contents"] = [{"id": q["id"], "level": q["level"], "text": q["text"]} for q in blocks if q["type"] == "heading"]
    return r


def _maps_match(story, b) -> list[dict]:
    """Every map panel must show the region, season and quantity its title names."""
    import xarray as xr
    bad, n = [], 0
    for q in story.blocks:
        for key, variable, _ in q["draw"].get("panels", []) if q["type"] == "figure" else []:
            n += 1
            with xr.open_dataset(b.maps[key]) as f:
                a, ok = f.attrs, variable in f
            if "." in key and (a.get("variable"), a.get("season")) != tuple(key.split(".")) or not ok:
                bad.append(f"Figure {q['number']}: {key} {variable}")
    return [check.rule("evidence", "Map panels", not bad, "every map file holds the quantity and season in its title", f"{n} panels, {len(bad)} wrong: {bad}")]


def _editions(r, folder: Path, formats, note, stem: str = "report") -> tuple[dict, list]:
    """Writes the editions. A renderer that fails does not stop the others."""
    made, checks = {}, []

    def one(name, fn):
        note(f"making {name}")
        try:
            fn()
            made[name] = folder / f"{stem}.{name}"
        except Exception as e:
            (folder / f"{stem}.{name}").unlink(missing_ok=True)
            checks.append(check.rule("rendering", f"Making {name}", False, "the file is made", f"{type(e).__name__}: {e}", [name], action="The other formats are not affected."))
    if "html" in formats:
        one("html", lambda: (folder / f"{stem}.html").write_text(render.html_page(r, folder), encoding="utf-8"))
    if "pdf" in formats:
        one("pdf", lambda: render.pdf(r, folder, folder / f"{stem}.pdf"))
    if "docx" in formats:
        one("docx", lambda: render.docx(r, folder, folder / f"{stem}.docx"))
        proof = folder / "audit" / "word_proof.pdf"
        if "docx" in made and render.word_available():
            try:
                note("checking the Word file in Word")
                render.word_proof(folder / f"{stem}.docx", proof)
                render.docx(r, folder, folder / f"{stem}.docx", render.heading_pages(proof, r["contents"]))     # now with page numbers in the contents
                render.word_proof(folder / f"{stem}.docx", proof)
                checks += check.pdf_file(proof, r, "docx")
                checks += [{**c, "rule": "Same content: docx as printed by Word"} for c in check.editions(r, {"pdf": proof})]
            except Exception as e:
                checks.append(check.rule("rendering", "Word document printed by Word", False, "Word opens and prints the file", f"{type(e).__name__}: {e}", ["docx"], "warning"))
        elif "docx" in made:
            checks.append({**check.rule("rendering", "Word document printed by Word", True, "Word opens and prints the file", "Word is not installed here", ["docx"], "info"), "status": "not_checked"})
    note("comparing the editions")
    checks += check.editions(r, made)
    for name, path in made.items():
        checks += {"html": check.html_file, "pdf": check.pdf_file, "docx": check.docx_file}[name](path, r)
    return made, checks


def _summary(checks) -> dict:
    out = {}
    for g in ("scientific_inputs", "evidence", "editions", "rendering"):
        c = [x["status"] for x in checks if x["group"] == g]
        out[g] = "not_run" if not c else "failed" if "failed" in c else "passed"
    return out | {"human_review": "not_done"}


def _code_version() -> str:
    h = hashlib.sha256()
    for f in sorted(Path(__file__).parent.glob("*.*")):
        if f.suffix in (".py", ".html", ".css", ".yaml"):
            h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def _reserve(root: Path, name: str) -> tuple[str, Path, Path]:
    """The first free name: NAME, NAME_2, NAME_3 ... The building folder holds the name while the report is made."""
    n = 1
    while True:
        rid = name if n == 1 else f"{name}_{n}"
        work, final = root / f".building_{rid}", root / rid
        try:
            work.mkdir()
            if not final.exists():
                return rid, work, final
            work.rmdir()
        except FileExistsError:
            pass
        n += 1


def _edition_files(folder: Path) -> dict:
    """The HTML, PDF and Word file, as listed in the manifest. Reports made before version 1.9 are called report.*"""
    m = json.loads((folder / "audit" / "manifest.json").read_text(encoding="utf-8"))
    return {n.rsplit(".", 1)[1]: folder / n for n in m.get("files", {}) if "/" not in n and n.endswith((".html", ".pdf", ".docx")) and (folder / n).is_file()}


def generate(request: ReportRequest | dict, progress=None, root: Path | None = None) -> dict:
    """Makes the report and returns a short answer with paths, findings, gaps and the state."""
    from importlib.metadata import version
    note = progress or (lambda text: None)
    req = request if isinstance(request, ReportRequest) else ReportRequest(**request)
    scope = resolve(req)
    root = Path(root or FOLDER)
    now = datetime.now()
    root.mkdir(parents=True, exist_ok=True)
    for old in root.glob(".building_*"):                # left by a cancelled run
        if now.timestamp() - old.stat().st_mtime > 86400:
            shutil.rmtree(old, ignore_errors=True)
    rid, work, final = _reserve(root, names.report_name(scope["title"], scope["region_name"]))
    (work / figures.FOLDER).mkdir()
    (work / "audit").mkdir()
    base = {"report_id": rid, "schema_version": SCHEMA, "request": json.loads(req.model_dump_json(exclude_none=True)), "resolved": scope}
    b = None
    try:
        b = Builder(scope, note)
        ev = b.build()
        checks = list(ev.checks)
        ev.write_csv(work / "statistics.csv")
        if any(c["status"] == "failed" for c in checks):
            return _blocked(work, final, base, checks, [c["observed"] for c in checks if c["status"] == "failed"])
        note("writing the text")
        story = Story(b)
        story.write()
        for q in [q for q in story.blocks if q["type"] == "figure"]:
            note(f"drawing figure {q['number']}")
            q["files"] = figures.draw(q, b, work / figures.FOLDER, f"{rid[:10]}_{names.slug(scope['region_name'], 40)}_")
            if q["files"] is None:
                raise RuntimeError(f"Figure {q['number']} has no data.")
        state = "draft_partial" if ev.gaps else "ready_for_review"
        made = f"{now.day} {now:%B %Y}"
        claims = {"settings": story.w.cfg, "cited": story.w.cited, "numbers": story.numbers, "claims": story.w.claims, "gaps": ev.gaps}
        early = []
        for turn in range(2):
            r = _record(scope, story, b, state, made)
            text = check.evidence(r, claims, check.read_statistics(work / "statistics.csv")) + _maps_match(story, b)
            if any(c["status"] == "failed" for c in text):
                return _blocked(work, final, base, checks + text, [c["observed"] for c in text if c["status"] == "failed"])
            files, seen = _editions(r, work, scope["formats"], note, rid)
            bad = [c for c in seen if c["status"] == "failed" and c["severity"] == "critical"]
            if not bad or state == "draft_partial":
                break
            state = "draft_partial"                     # say so in the editions that can be made
            early = bad
        again = {c["rule"] for c in seen if c["status"] == "failed"}
        checks += text + seen + [{**c, "rule": c["rule"] + " (first attempt)"} for c in early if c["rule"] not in again]      # the reason for the draft stays on record
        _dump(work / "audit" / "report.json", r)
        _dump(work / "audit" / "evidence.json", {**claims, "series": ev.series, "withheld": ev.withheld, "detected": b.detected, "family_sizes": b.family, "map_p_limits": getattr(b, "p_limit", {})})
        validation = {"report_id": rid, "state": state, "summary": _summary(checks), "checks": checks, "gaps": ev.gaps, "withheld": ev.withheld, "review": None}
        _dump(work / "audit" / "validation.json", validation)
        _dump(work / "audit" / "request.json", base["request"])
        _dump(work / "audit" / "manifest.json", {**base, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool_version": __version__, "report_code": _code_version(),
              "libraries": {p: version(p) for p in ("numpy", "xarray", "scipy", "matplotlib", "jinja2", "python-docx", "pypdf", "pydantic")}, "results_used": ev.files, "inputs": b.inventory,
              "data_until": f"{scope['trend_period'][1]}-12-31", "command": f".venv\\Scripts\\python -m climate.report make outputs\\reports\\{rid}\\audit\\request.json",
              "files": {f.relative_to(work).as_posix(): {"sha256": sha(f), "bytes": f.stat().st_size} for f in sorted(work.rglob("*")) if f.is_file()}})
        _bundle(work, rid)
        replace(work, final)
    except Exception as e:                              # the reasons are kept also when the calculation could not be finished
        import traceback
        (work / "audit" / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        done = list(b.ev.checks) if b else []
        why = [c["observed"] for c in done if c["status"] == "failed"]
        if not why:
            done.append(check.rule("scientific_inputs", "Making the report", False, "data, calculation and text can be completed", f"{type(e).__name__}: {e}", action="Read audit/error.txt; correct the data or the request and make the report again."))
            why = [str(e) or type(e).__name__]
        return _blocked(work, final, base | ({"inputs": getattr(b, "inventory", {}), "results_used": b.ev.files, "gaps": b.ev.gaps} if b else {}), done, why)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return answer(final)


AFTER = ("Implications for decisions", "Sectoral implications", "Evidence-based recommendations", "Conclusions", "References")     # the section by the language model stands before the first of these


def _with_synthesis(r: dict, paragraphs: list[dict], model: str) -> dict:
    """A copy of the record with one more section. The sections after it move on by one number; nothing else is changed."""
    r = json.loads(json.dumps(r))
    title = lambda b: b["text"].split(" ", 1)[1] if b["type"] == "heading" and b["level"] == 1 and b["text"][0].isdigit() else None
    at = next(k for k, b in enumerate(r["blocks"]) if title(b) in AFTER)
    n = int(r["blocks"][at]["text"].split(".")[0])
    for b in r["blocks"][at:]:
        if b["type"] == "heading" and b["text"][0].isdigit():
            b["text"] = re.sub(r"^\d+", lambda m: str(int(m[0]) + 1), b["text"])
    r["blocks"][at:at] = [{"type": "heading", "level": 1, "text": f"{n}. {interpret_.TITLE}", "id": "synthesis"}, {"type": "ai_note", "text": interpret_.NOTE.format(model=model)}, *paragraphs]
    r["contents"] = [{"id": q["id"], "level": q["level"], "text": q["text"]} for q in r["blocks"] if q["type"] == "heading"]
    r["facts"].append(["AI-assisted section", f"Section {n}, “{interpret_.TITLE}”, was written by a language model ({model}). All other text was written by fixed rules."])
    return r


def interpret(report_id: str, paragraphs: list[list[str]], model: str | None = None, progress=None, root: Path | None = None) -> dict:
    """Makes a new report from a saved one: the same content and one section written by the assistant. The saved report is only read.
    Sentences that break a rule are returned with the reason, and then nothing is written."""
    note, parent = progress or (lambda text: None), Path(root or FOLDER) / report_id if root else folder_of(report_id)
    load = lambda n: json.loads((parent / "audit" / n).read_text(encoding="utf-8"))
    s, model, manifest, old = facts.Saved(parent), interpret_.model_name(model), load("manifest.json"), load("validation.json")
    if "parent" in manifest:
        raise ValueError(f"This report already has an AI-assisted section. Use the report it was made from: {manifest['parent']['report_id']}.")
    problems = interpret_.validate(paragraphs, s, facts.register(s))
    if problems:
        return {"state": "rejected", "problems": problems, "note": "Nothing was written. Correct these sentences and send all paragraphs again."}
    changed = [n for n, x in manifest["files"].items() if not (parent / n).is_file() or sha(parent / n) != x["sha256"]]
    if changed:
        raise ValueError(f"The files of this report were changed after it was made: {', '.join(changed[:3])}. Make the report again first.")
    home = parent.parent.parent if parent.parent.name == "approved" else parent.parent
    rid, work, final = _reserve(home, f"{parent.name}_interpreted")
    try:
        (work / "audit").mkdir()
        shutil.copytree(parent / figures.FOLDER, work / figures.FOLDER)
        shutil.copy2(parent / "statistics.csv", work / "statistics.csv")
        shutil.copy2(parent / "audit" / "request.json", work / "audit" / "request.json")
        claims, blocks = s.audit, []
        s.writer.claims, s.writer.cited = claims["claims"], list(claims["cited"])
        for p in paragraphs:
            said = [s.writer.say(interpret_.grammar(t.strip(), s), interpret_.KIND) for t in p]
            blocks.append({"type": "p", "claims": [q["claim"] for q in said], "text": " ".join(q["text"] for q in said)})
        r = _with_synthesis(load("report.json"), blocks, model)
        text = check.evidence(r, claims, check.read_statistics(work / "statistics.csv"))
        if bad := [c["observed"] for c in text if c["status"] == "failed"]:
            raise RuntimeError(f"The report with the new section did not pass the checks of its text, so it was not kept: {bad[0][:300]}")
        formats, state, early = list(_edition_files(parent)), old["state"] if old["state"] == "draft_partial" else "ready_for_review", []
        for turn in range(2):
            r |= {"status": state, "status_text": STATUS[state][0], "status_short": STATUS[state][1]}
            files, seen = _editions(r, work, formats, note, rid)
            bad = [c for c in seen if c["status"] == "failed" and c["severity"] == "critical"]
            if not bad or state == "draft_partial":
                break
            state, early = "draft_partial", bad
        again = {c["rule"] for c in seen if c["status"] == "failed"}
        checks = [c for c in old["checks"] if c["group"] == "scientific_inputs"] + text + seen + [{**c, "rule": c["rule"] + " (first attempt)"} for c in early if c["rule"] not in again]
        now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        _dump(work / "audit" / "report.json", r)
        _dump(work / "audit" / "evidence.json", claims)
        _dump(work / "audit" / "interpretation.json", {"submitted": paragraphs, "model": model, "date": now, "validator_version": interpret_.VERSION, "rules_version": facts.WORDS["version"], "register": facts.register(s),
              "sentences": [{"claim": c["id"], "results": c["used"]} for c in claims["claims"] if c["kind"] == interpret_.KIND]})
        _dump(work / "audit" / "validation.json", {**old, "report_id": rid, "state": state, "summary": _summary(checks), "checks": checks, "review": None})
        keep = {k: v for k, v in manifest.items() if k not in ("files", "report_id", "command", "created", "tool_version", "report_code")}
        _dump(work / "audit" / "manifest.json", {"report_id": rid, "parent": {"report_id": parent.name, "manifest_sha256": sha(parent / "audit" / "manifest.json"), "created": manifest["created"], "tool_version": manifest["tool_version"], "report_code": manifest["report_code"]}, **keep,
              "created": now, "tool_version": __version__, "report_code": _code_version(), "files": {f.relative_to(work).as_posix(): {"sha256": sha(f), "bytes": f.stat().st_size} for f in sorted(work.rglob("*")) if f.is_file()}})
        _bundle(work, rid)
        replace(work, final)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return answer(final) | {"parent": parent.name, "section": next(b["text"] for b in r["blocks"] if b.get("id") == "synthesis"),
                            "note": "Tell the user that this section was written by an assistant and that no person has reviewed it. The report it was made from is unchanged."}


def _bundle(folder: Path, rid: str):
    import zipfile
    files = [f for f in sorted(folder.rglob("*")) if f.is_file()]
    with zipfile.ZipFile(folder / f"{rid}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f"{rid}/{f.relative_to(folder).as_posix()}")


def _blocked(work, final, base, checks, reasons) -> dict:
    """No edition is made when a critical check fails; the folder stays and explains why."""
    shutil.rmtree(work / figures.FOLDER, ignore_errors=True)
    for f in [f for f in work.iterdir() if f.is_file() and f.suffix in (".html", ".pdf", ".docx", ".zip")]:
        f.unlink()
    _dump(work / "audit" / "validation.json", {"report_id": base["report_id"], "state": "blocked", "summary": _summary(checks), "checks": checks, "reasons": reasons, "gaps": [], "withheld": [], "review": None})
    _dump(work / "audit" / "request.json", base["request"])
    _dump(work / "audit" / "manifest.json", {**base, "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "tool_version": __version__, "report_code": _code_version()})
    replace(work, final)
    return {"report_id": base["report_id"], "state": "blocked", "reasons": reasons[:5], "folder": str(final), "note": "No report was made, because a critical check failed. Details: audit/validation.json."}


def answer(folder: Path) -> dict:
    v = json.loads((folder / "audit" / "validation.json").read_text(encoding="utf-8"))
    if v["state"] == "blocked":
        return {"report_id": v["report_id"], "state": "blocked", "reasons": v["reasons"][:5], "folder": str(folder)}
    r = json.loads((folder / "audit" / "report.json").read_text(encoding="utf-8"))
    first = next(b for b in r["blocks"] if b["type"] == "list")
    main = next((b for b in r["blocks"] if b.get("id") == "key"), None)
    failed = [c for c in v["checks"] if c["status"] == "failed"]
    return {"report_id": v["report_id"], "state": v["state"], "folder": str(folder), "files": {k: str(f) for k, f in _edition_files(folder).items()}, "bundle": str(next(folder.glob("*.zip"), "")), "statistics": str(folder / "statistics.csv"),
            "additional_results": [k for k, x in json.loads((folder / "audit" / "manifest.json").read_text(encoding="utf-8")).get("results_used", {}).items() if x.get("used_as") == ADDED],
            "findings": [i["text"] for i in first["items"]], "coverage_pct": {row[0]: row[-1] for row in main["rows"]} if main else {}, "gaps": v["gaps"], "withheld_places": sorted({g["place"] for g in v["withheld"]})[:20],
            "checks": v["summary"], "failed_checks": [f"{c['rule']}: {c['observed'][:200]}" for c in failed][:5],
            "failed_formats": sorted({c["affected"][0] for c in failed if c["rule"].startswith("Making")}), "review": v["review"] or "No scientific review has been recorded."}


def folder_of(report_id: str) -> Path:
    f = next((q for q in (FOLDER / str(report_id), FOLDER / "approved" / str(report_id)) if q.is_dir()), FOLDER / str(report_id))
    if not re.fullmatch(r"[A-Za-z0-9_-]+", report_id) or not (f / "audit" / "validation.json").is_file():
        raise ValueError(f"Unknown report {report_id!r}. Existing reports: {', '.join(list_reports()[:5]) or 'none'}.")
    return f


def list_reports() -> list[str]:
    return [f.name for f in sorted([*FOLDER.glob("[!.]*_*"), *(FOLDER / "approved").glob("[!.]*_*")], key=lambda p: p.stat().st_mtime, reverse=True) if (f / "audit" / "validation.json").is_file()] if FOLDER.exists() else []


RULES_NOW = "AI-assisted section: rules for sentences"


def _synthesis_checks(folder: Path, r: dict, claims: dict, manifest: dict) -> list[dict]:
    """The section written by a language model: still labelled, still the text that was submitted, and still within the rules as they are now."""
    out, f = [], folder / "audit" / "interpretation.json"
    if not f.is_file():
        return [check.rule("evidence", "AI-assisted section: record", False, "audit/interpretation.json says who wrote the section, when and by which rules", "the file is missing")]
    i, s = json.loads(f.read_text(encoding="utf-8")), facts.Saved(folder)
    label = [b["text"] for b in r["blocks"] if b["type"] == "ai_note"] == [interpret_.NOTE.format(model=i["model"])] and any(k == "AI-assisted section" and i["model"] in v for k, v in r["facts"])
    out.append(check.rule("evidence", "AI-assisted section: label", label, "the title page and the note under the heading say that a language model wrote the section", "both are there" if label else "a label is missing or changed"))
    said = [c["text"] for c in claims["claims"] if c["kind"] == interpret_.KIND]
    try:
        same = said == [interpret_.fill(t.strip(), s) for p in i["submitted"] for t in p]
    except (KeyError, RuntimeError, ValueError):
        same = False
    out.append(check.rule("evidence", "AI-assisted section: text", same, "the sentences are the submitted ones, with the stored numbers", f"{len(said)} sentences{'' if same else ', not the submitted ones'}"))
    problems = interpret_.validate(i["submitted"], s, i.get("register") or facts.register(s))
    then, now = (i.get("validator_version"), i.get("rules_version")), (interpret_.VERSION, facts.WORDS["version"])
    seen = "; ".join(f"paragraph {q['paragraph']}, sentence {q['sentence']}: {q['rule']}{' (' + q['found'] + ')' if q.get('found') else ''}" for q in problems[:3])
    out.append(check.rule("evidence", RULES_NOW, not problems, "every sentence passes the rules of the present version",
                          (f"{len(problems)} broken: {seen}" if problems else f"{len(said)} sentences passed") + (f". The rules have changed since the section was written (then {then[0]}/{then[1]}, now {now[0]}/{now[1]})" if then != now else ""),
                          severity="critical", action="Make a new section from the original report."))
    return out


def validate(folder: Path) -> dict:
    """Checks a saved report again: unchanged files, text against numbers, editions against the record."""
    folder = Path(folder)
    old = json.loads((folder / "audit" / "validation.json").read_text(encoding="utf-8"))
    if old["state"] == "blocked":
        return {"report_id": old["report_id"], "state": "blocked", "passed": False, "reasons": old["reasons"][:5], "clearance": clearance.stages(folder, None, False)}
    load = lambda n: json.loads((folder / "audit" / n).read_text(encoding="utf-8"))
    r, claims, manifest = load("report.json"), load("evidence.json"), load("manifest.json")
    changed = [n for n, x in manifest["files"].items() if not (folder / n).is_file() or sha(folder / n) != x["sha256"]]
    checks = [check.rule("evidence", "Files unchanged", not changed, "all files are as they were made", f"{len(changed)} changed or missing: {changed[:5]}", changed)]
    checks += check.evidence(r, claims, check.read_statistics(folder / "statistics.csv"))
    files = _edition_files(folder)
    checks += check.editions(r, files)
    for k, f in files.items():
        checks += {"html": check.html_file, "pdf": check.pdf_file, "docx": check.docx_file}[k](f, r)
    section = any(b["type"] == "ai_note" for b in r["blocks"]) or "parent" in manifest
    if section:
        checks += _synthesis_checks(folder, r, claims, manifest)
    if log_bad := not clearance.unbroken(clearance.history(folder)):
        checks.append(check.rule("evidence", "Clearance history", not log_bad, "no entry was changed or removed", "the checksums of the entries do not follow each other"))
    failed = [c for c in checks if c["status"] == "failed"]
    review = folder / "audit" / "review.json"
    rev = json.loads(review.read_text(encoding="utf-8")) if review.is_file() else None
    current = bool(rev) and all((folder / n).is_file() and sha(folder / n) == h for n, h in rev["files"].items())
    approve = current and rev.get("decision", "approve") == "approve" and (not section or rev.get("ai_section_read") is True)
    log = clearance.history(folder)
    if old["state"] == "approved":
        hard = [c for c in failed if c["rule"] != RULES_NOW]                # newer word lists do not change the files that were approved
        current, state = True, "changed_after_approval" if hard or not clearance.unbroken(log) else "approved"
    else:
        state = "draft_partial" if failed else ("reviewed" if approve else "changes_requested" if rev.get("decision") == "changes" else old["state"]) if current and old["state"] == "ready_for_review" else old["state"]
    return {"report_id": old["report_id"], "state": state, "passed": not failed, "checks_run": len(checks), "failed_checks": [f"{c['rule']}: {c['observed'][:250]}" for c in failed][:8], "earlier_summary": old["summary"], "clearance": clearance.stages(folder, rev, current), "clearance_history_intact": clearance.unbroken(log), "notice": clearance.NOTICE,
            "review": ({k: rev[k] for k in ("reviewer", "role", "date", "decision", "note", "ai_section_read") if k in rev} | {"covers_these_files": current}) if rev else "No scientific review has been recorded."}


def record_review(folder: Path, reviewer: str, note: str = "", decision: str = "approve", role: str = "", ai_section_read: bool = False) -> dict:
    """Notes who has reviewed which files, and whether they approve them or ask for changes. Only a person can do this, from the command line.
    A report with a section written by a language model can only be approved by a person who says that they have read that section."""
    folder = Path(folder)
    section = (folder / "audit" / "interpretation.json").is_file()
    if not reviewer.strip():
        raise ValueError("Give the name of the reviewer.")
    if decision not in ("approve", "changes"):
        raise ValueError("decision must be 'approve' or 'changes'.")
    if decision == "changes" and not note.strip():
        raise ValueError("Say in the note which changes are needed.")
    if section and decision == "approve" and not ai_section_read:
        raise ValueError(f"This report has a section written by a language model, “{interpret_.TITLE}”. Its reasoning is checked by no program. Read it, and confirm that with --ai-section-read.")
    if folder.parent.name == "approved":
        raise ValueError("An approved revision can not be changed. Review the report it was made from, or a new one.")
    if not validate(folder)["passed"]:
        raise ValueError("The report does not pass its checks, so a review can not be recorded.")
    files = {f.name: sha(f) for f in _edition_files(folder).values()}
    _dump(folder / "audit" / "review.json", {"reviewer": reviewer.strip(), "role": role.strip(), "date": date.today().isoformat(), "decision": decision, "note": note, **({"ai_section_read": bool(ai_section_read)} if section else {}), "files": files, "notice": clearance.NOTICE})
    clearance.note(folder, stage="scientific_review", result=decision, by=reviewer.strip(), role=role.strip(), remark=note, **({"ai_section_read": bool(ai_section_read)} if section else {}), reviewed_files=files)
    return validate(folder)
