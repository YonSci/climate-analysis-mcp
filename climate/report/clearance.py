"""The way from a finished report to an approved one:

data quality -> calculation -> evidence -> publication checks -> scientific review by a person -> authorised publication.

The first four stages are results of the automatic checks. The last two are entries that a person makes on the command line. An authorised
report becomes a new, numbered revision in outputs/reports/approved/, whose files are read-only and listed with checksums.

This is a record, not a proof of identity: the program runs on one computer and can not check who types a name.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ..config import replace

STAGES = ("data_quality", "calculation", "evidence", "publication_checks", "scientific_review", "authorisation")
NOTICE = "Names and roles were typed in on the computer that made the report. They are not verified identities or signatures."


def _read(f: Path):
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None


def _of(checks) -> str:
    s = [c["status"] for c in checks]
    return "not_run" if not s else "failed" if "failed" in s else "passed"


def history(folder: Path) -> list[dict]:
    return _read(folder / "audit" / "clearance.json") or []


def _link(e: dict) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in e.items() if k != "sha256"}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def unbroken(entries) -> bool:
    """Every entry carries the checksum of the one before, so a changed or removed entry shows."""
    before = ""
    for e in entries:
        if e.get("previous") != before or e.get("sha256") != _link(e):
            return False
        before = e["sha256"]
    return True


def note(folder: Path, **entry) -> dict:
    h = history(folder)
    e = {"n": len(h) + 1, "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), **entry, "previous": h[-1]["sha256"] if h else ""}
    e["sha256"] = _link(e)
    (folder / "audit" / "clearance.json").write_text(json.dumps([*h, e], indent=1, ensure_ascii=False), encoding="utf-8")
    return e


def stages(folder: Path, review: dict | None, current: bool) -> dict:
    v = _read(folder / "audit" / "validation.json")
    c = v["checks"]
    pick = lambda *g: [q for q in c if q["group"] in g]
    science = pick("scientific_inputs")
    data = [q for q in science if q["rule"].startswith("Input files")]
    out = {"data_quality": _of(data), "calculation": _of([q for q in science if q not in data]) if v["state"] != "blocked" else "failed" if _of(data) != "failed" else "not_run", "evidence": _of(pick("evidence")), "publication_checks": _of(pick("editions", "rendering"))}
    if out["calculation"] == "not_run" and v["state"] != "blocked":
        out["calculation"] = "passed"                                 # results were made, and this kind has no extra check
    out["scientific_review"] = "not_done" if not review else "outdated" if not current else {"approve": "approved", "changes": "changes_requested"}[review.get("decision", "approve")]
    done = [e for e in history(folder) if e["stage"] == "authorisation"]
    out["authorisation"] = f"approved as {done[-1]['revision']}" if done else "not_done"
    out["next"] = next((s for s in STAGES if out[s] not in ("passed", "approved") and not out[s].startswith("approved as")), None)
    return out


def authorise(folder: Path, by: str, role: str, remark: str = "") -> dict:
    """Makes the approved revision. Needs a report that passes all checks again now, and an approving review of exactly these files by another person."""
    from . import engine
    by, role = by.strip(), role.strip()
    if not by or not role:
        raise ValueError("Give the name and the role of the person who authorises the publication.")
    if folder.parent.name == "approved":
        raise ValueError("This is already an approved revision. Changes need a new report with its own review.")
    v = engine.validate(folder)
    if v["state"] != "reviewed" or v["clearance"]["scientific_review"] != "approved":
        raise ValueError(f"The report can not be authorised: its state is {v['state']} and the scientific review is {v['clearance']['scientific_review']}. It needs passed checks, no gaps and an approving review of the present files.")
    if not v["clearance_history_intact"]:
        raise ValueError("The clearance history was changed by hand, so the report can not be authorised.")
    review = _read(folder / "audit" / "review.json")
    if review["reviewer"].casefold() == by.casefold():
        raise ValueError("The person who authorises must not be the scientific reviewer.")
    if v["clearance"]["authorisation"] != "not_done":
        raise ValueError(f"These files are {v['clearance']['authorisation']} already.")
    rid = _read(folder / "audit" / "validation.json")["report_id"]
    root = folder.parent / "approved"
    root.mkdir(exist_ok=True)
    n = 1
    while (root / f"{rid}_rev{n}").exists():
        n += 1
    name = f"{rid}_rev{n}"
    final, work = root / name, root / f".building_{name}"
    work.mkdir()
    try:
        return _revision(engine, folder, work, final, name, n, rid, review, by, role, remark)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def _revision(engine, folder, work, final, name, n, rid, review, by, role, remark) -> dict:
    from . import check
    today = datetime.now().date().isoformat()
    shutil.copytree(folder, work, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.zip", "*.html", "*.pdf", "*.docx"))
    r = _read(work / "audit" / "report.json")
    r["status"], r["status_short"] = "approved", f"Approved, revision {n}"
    r["status_text"] = f"Approved, revision {n}. Scientific review: {review['reviewer']}{', ' + review['role'] if review.get('role') else ''}, {review['date']}. Publication authorised: {by}, {role}, {today}. {NOTICE}"
    formats = list(engine._edition_files(folder))
    files, seen = engine._editions(r, work, formats, lambda t: None, name)
    claims = _read(work / "audit" / "evidence.json")
    checks = [q for q in _read(work / "audit" / "validation.json")["checks"] if q["group"] == "scientific_inputs"] + check.evidence(r, claims, check.read_statistics(work / "statistics.csv")) + seen
    bad = [q for q in checks if q["status"] == "failed"]
    if bad:
        raise ValueError(f"The approved edition did not pass its checks: {bad[0]['rule']}: {bad[0]['observed'][:200]}")
    sign = {"by": by, "role": role, "date": today, "remark": remark, "revision": name, "notice": NOTICE}
    entry = dict(stage="authorisation", result="approved", **sign, reviewed_files=review["files"])
    dump = lambda f, x: (work / "audit" / f).write_text(json.dumps(x, indent=1, ensure_ascii=False), encoding="utf-8")
    dump("report.json", r)
    dump("validation.json", {**_read(work / "audit" / "validation.json"), "report_id": name, "state": "approved", "summary": engine._summary(checks) | {"human_review": "done"}, "checks": checks, "review": review, "authorisation": sign})
    dump("review.json", {**review, "applies_to": rid})
    note(work, **entry)
    old = _read(work / "audit" / "manifest.json")
    dump("manifest.json", {**old, "report_id": name, "made_from": rid, "files": {f.relative_to(work).as_posix(): {"sha256": engine.sha(f), "bytes": f.stat().st_size} for f in sorted(work.rglob("*")) if f.is_file() and f.name != "manifest.json"}})
    (work / "SHA256SUMS.txt").write_text("".join(f"{engine.sha(f)}  {f.relative_to(work).as_posix()}\n" for f in sorted(work.rglob("*")) if f.is_file()), encoding="utf-8")
    engine._bundle(work, name)
    replace(work, final)
    for f in final.rglob("*"):
        if f.is_file():
            os.chmod(f, 0o444)
    note(folder, **entry)
    return engine.validate(final) | {"folder": str(final), "files": {k: str(f) for k, f in engine._edition_files(final).items()}}
