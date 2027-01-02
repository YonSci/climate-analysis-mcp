"""Checks of a finished report: the text against the stored numbers, and the three editions against one record.

Every function works on plain records or files, so a saved report can be checked again at any time.
"""
from __future__ import annotations

import csv
import logging
import re
import unicodedata
from pathlib import Path

from . import descriptive, stats
from .evidence import NAME, UNIT, Result
from .story import FIELD, Writer

logging.getLogger("pypdf").setLevel(logging.ERROR)        # notes about the object count of browser PDFs


def rule(group, name, ok, expected, observed, affected=(), severity="critical", action="") -> dict:
    return {"group": group, "rule": name, "expected": expected, "observed": str(observed)[:600], "severity": severity, "affected": list(affected)[:20], "action": "" if ok else action, "status": "passed" if ok else "failed"}


def read_statistics(path: Path) -> dict[str, Result]:
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            row = {k: (None if v == "" else v) for k, v in row.items()}
            row["display"] = row["display"] or ""
            r = Result(**row)
            out[r.id] = r
    return out


class _Stored:
    def __init__(self, results):
        self.results = results


def _own_rules(i, r, v, near, study) -> list[str]:
    """Relations of the records that are not a period comparison of yearly values."""
    root, what = i.rsplit(".", 1)
    kind, out = root.split(".")[0], []
    ref, new = (f"{a}–{b}" for a, b in (study["baseline"], study["comparison"]))
    if kind == "onset" and what.endswith("_change") and r.value is not None and not near(r.value, v(f"{root}.{what[:-7]}_recent") - v(f"{root}.{what[:-7]}_ref"), 1e-4):
        out.append(f"{i}: not recent minus reference")
    if kind in ("onset", "cycle") and (what.endswith("_ref") or root == "cycle.ref") and r.period != ref or (what.endswith("_recent") or root == "cycle.recent") and r.period != new:
        out.append(f"{i}: period {r.period}")
    if kind == "month" and what == "anomaly" and r.value is not None and not near(r.value, v(f"{root}.total") - v(f"{root}.normal"), 1e-4):
        out.append(f"{i}: not total minus normal")
    if kind == "month" and what == "pct" and r.value is not None and not near(r.value, 100 * v(f"{root}.total") / v(f"{root}.normal"), 1e-4):
        out.append(f"{i}: does not follow from total and normal")
    if kind == "levels" and "_" not in what and r.value is not None and None not in (lo := v(i + "_low"), hi := v(i + "_high")) and not lo <= hi:
        out.append(f"{i}: the limits are in the wrong order")
    return out


def records(results: dict[str, Result], study: dict, check_start: int) -> dict:
    """Every record must have the period, unit and denominator its name stands for, and records that depend on each other must add up."""
    bad, (b0, b1), (n0, n1), (t0, t1) = [], study["baseline"], study["comparison"], study["trend_period"]
    v = lambda i: results[i].value if i in results else None
    near = lambda a, b, tol=1e-6: abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    firsts = lambda y, end: {f"{y}–{end}", f"{y + 1}–{end}"}                      # a season or dry spell across the year end starts one year later
    for i, r in results.items():
        root, what = i.rsplit(".", 1)
        if root.split(".")[0] in ("gauges", "SPI12_area", "place", "cycle", "levels", "exposure", "onset", "month", "period", "normal", "event"):
            bad += _own_rules(i, r, v, near, study) + descriptive.rules(i, r, v, near, study)
            continue
        share = root.split(".")[0] in ("rainfall_cv", "drought", "scales")
        want = (firsts(b0, b1) if what in ("ref", "sd") else {f"{n0}–{n1}"} if what in ("recent", "severe", "extreme", "events", "longest", "worst", "recovery") else {f"{check_start}–{t1}"} if what.startswith("trend_check")
                else {f"{n0}–{n1} minus {q}" for q in firsts(b0, b1)} if what.startswith("change") or (share and what.startswith("area_")) else firsts(t0, t1))
        if r.period not in want:
            bad.append(f"{i}: period {r.period} instead of {' or '.join(sorted(want))}")
        unit = UNIT.get(r.indicator)
        if what in ("ref", "recent", "sd", "trend", "trend_low", "trend_high") and not share and unit and r.unit != unit:
            bad.append(f"{i}: unit {r.unit} instead of {unit}")
        if what == "change" and r.unit != ("percentage points" if share or unit == "%" else unit or r.unit):
            bad.append(f"{i}: unit {r.unit} of a change")
        want = {"area_up": "area tested", "area_down": "area tested", "area_none": "area tested", "area_tested": "area of the place", "area_untested": "area of the place", "area_no_data": "area of the place"}.get(what)
        if want and r.denominator != want:
            bad.append(f"{i}: a share of {r.denominator!r} instead of {want!r}")
        if r.value is None:
            continue
        a, b = v(f"{root}.ref"), v(f"{root}.recent")
        if what == "change" and None not in (a, b) and not near(r.value, b - a, 1e-4):
            bad.append(f"{i}: {r.value} is not recent minus reference")
        top = {"change_pct": "change", "trend_pct": "trend", "trend_pct_low": "trend_low", "trend_pct_high": "trend_high"}.get(what)
        if top and a and v(f"{root}.{top}") is not None and not near(r.value, 100 * v(f"{root}.{top}") / a, 1e-4):
            bad.append(f"{i}: {r.value} % does not follow from the reference mean")
        parts = {"area_tested": ("area_tested", "area_untested", "area_no_data"), "area_none": ("area_up", "area_down", "area_none")}.get(what)
        if parts and None not in (q := [v(f"{root}.{k}") for k in parts]) and abs(sum(q) - 100) > 0.01:
            bad.append(f"{root}: {', '.join(parts)} add up to {sum(q):.2f} %")
    return rule("evidence", "Periods, units and denominators", not bad, "each record has the period, unit and denominator its name stands for; changes, percentages and area shares add up", f"{len(results)} records, {len(bad)} differences: {bad[:3]}", bad)


def evidence(report: dict, claims: dict, results: dict[str, Result]) -> list[dict]:
    """Writes every sentence and table cell again from the stored statistics and compares it with the report."""
    out, bad = [], []
    for r in results.values():
        if r.value is not None:
            want = stats.show(r.value, r.unit, r.kind)
            if r.display.lstrip("+") != want.lstrip("+"):
                bad.append(f"{r.id}: {r.display} instead of {want}")
        elif r.display != stats.MISSING:
            bad.append(f"{r.id}: a missing value is shown as {r.display}")
    out.append(rule("evidence", "Displayed numbers", not bad, "every displayed number is the stored value, rounded by one rule; a missing value is never a number", f"{len(results)} records, {len(bad)} differences: {bad[:3]}", bad))
    out.append(records(results, report["study"], int(claims["settings"]["check"][:4])))
    bad, w = [], Writer(_Stored(results), claims["settings"])
    w.cited = list(claims["cited"])
    span = list(report["study"]["trend_period"])
    if report["study"].get("month"):
        span[1] = max(span[1], int(report["study"]["month"][:4]))
    if report["study"].get("dates"):
        span[1] = max(span[1], int(report["study"]["dates"][1][:4]))
    for c in claims["claims"]:
        try:
            text, used, _ = w.fill(c["template"], c["results"])
        except Exception as e:
            bad.append(f"{c['id']}: {type(e).__name__} {e}")
            continue
        for k, t in claims["numbers"].items():
            text = text.replace("{" + k + "}", t)
        text = re.sub(r"\s*\((?:\{(?:fig|tab):[a-z_0-9]+\}(?:, )?)+\)", "", text)
        text = re.sub(r"(, )?\{(?:fig|tab):[a-z_0-9]+\}(, )?", "", text)
        if text != c["text"]:
            bad.append(f"{c['id']}: the text is {c['text'][:90]!r}, the numbers give {text[:90]!r}")
        for i in used:
            r = results[i]
            years = [int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", r.period)]
            if r.status != "ok" or r.value is None:
                bad.append(f"{c['id']}: uses the withheld result {i}")
            elif years and not i.startswith("exposure.") and (min(years) < span[0] or max(years) > span[1]):
                bad.append(f"{c['id']}: {i} covers {r.period}, outside the study period")
    out.append(rule("evidence", "Sentences", not bad, "every number, unit, direction word, place and period in a sentence follows from its records", f"{len(claims['claims'])} sentences, {len(bad)} differences: {bad[:3]}", bad))
    said = " ".join(c["text"] for c in claims["claims"] if c["kind"] == "gap")
    bad = [g["indicator"] for g in claims.get("gaps", []) if f"Not available: {NAME[g['indicator']]}" not in said]
    out.append(rule("evidence", "Gaps are named", not bad, "the text names every requested result that is missing", f"{len(claims.get('gaps', []))} gaps, not named: {bad}", bad))
    by_id, bad, n = {c["id"]: c["text"] for c in claims["claims"]}, [], 0
    for b in report["blocks"]:
        for x in [b, *b.get("items", [])]:
            if "claims" in x and x["text"] != " ".join(by_id.get(c, "?") for c in x["claims"]):
                bad.append(x["text"][:80])
        if b["type"] in ("p", "list", "box") and not all("claims" in x for x in (b["items"] if "items" in b else [b])):
            bad.append(f"text without a record: {str(b)[:80]}")
        if b["type"] == "table":
            for row, ids in zip(b["rows"], b["cells"]):
                for cell, i in zip(row, ids):
                    if i is None:
                        continue
                    n += 1
                    r = results.get(i)
                    if cell != (stats.MISSING if r is None or r.value is None else r.display):
                        bad.append(f"Table {b['number']}: {cell!r} is not {i}")
    out.append(rule("evidence", "Text blocks and table cells", not bad, "all paragraphs come from checked sentences; all numbers in tables are the stored ones", f"{n} cells with numbers, {len(bad)} differences: {bad[:3]}", bad))
    refs = {i["n"] for b in report["blocks"] if b["type"] == "refs" for i in b["items"]}
    texts = " ".join(t for t in canonical(report))
    have = {(b["type"].capitalize(), b["number"]) for b in report["blocks"] if b["type"] in ("table", "figure")}
    lost = [m[0] for m in re.finditer(r"(Table|Figure)\u00a0(\d+)", texts) if (m[1], int(m[2])) not in have]
    lost += [m for g in re.findall(r"\[(\d+(?:, \d+)*)\]", texts) for m in g.split(", ") if int(m) not in refs]
    lost += FIELD.findall(texts)
    out.append(rule("evidence", "References in the text", not lost, "every table, figure and source mentioned exists; no unfilled field is left", f"{len(lost)} broken: {lost[:5]}"))
    return out


# ------------------------------------------------------------------ comparing the editions

def canonical(r: dict) -> list[str]:
    """The text every edition has to show, in order."""
    out = [r["kicker"], r["title"], r["subtitle"], r["status_text"], *(x for f in r["facts"] for x in f)]
    for b in r["blocks"]:
        t = b["type"]
        if t in ("heading", "p", "quote", "ai_note"):
            out.append(b["text"])
        elif t == "list":
            out += [i["text"] for i in b["items"]]
        elif t == "box":
            out += [b["title"], *(i["text"] for i in b["items"])]
        elif t == "table":
            out += [f"Table {b['number']}. {b['caption']}", *b["columns"], *(c for row in b["rows"] for c in row), b["notes"]]
        elif t == "figure":
            out.append(f"Figure {b['number']}. {b['caption']} {b['credit_text']}")
        elif t == "refs":
            out += [i["text"] + (f" https://doi.org/{i['doi']}" if i["doi"] else "") for i in b["items"]]
    return out


def _plain(t: str) -> str:
    return re.sub(r"[\s\u00ad\u200b•]+", "", unicodedata.normalize("NFKC", t))


def compare(want: list[str], text: str) -> dict:
    """Looks for every text in order. Returns what is missing and the text that belongs to nothing."""
    hay, at, missing, extra = _plain(text), 0, [], []
    for t in want:
        q = _plain(t)
        if not q:
            continue
        k = hay.find(q, at)
        if k < 0:
            missing.append(t)
        else:
            if k > at:
                extra.append(hay[at:k])
            at = k + len(q)
    if at < len(hay):
        extra.append(hay[at:])
    return {"missing": missing, "extra": extra}


def html_text(path: Path) -> str:
    from lxml import html
    d = html.fromstring(path.read_text(encoding="utf-8"))
    main = d.get_element_by_id("main")
    for e in main.xpath(".//section[contains(@class,'toc')]|.//footer"):
        e.getparent().remove(e)
    return main.text_content()


def docx_text(path: Path) -> str:
    from docx import Document
    from docx.oxml.ns import qn
    out = []
    for p in Document(path).element.body.iter(qn("w:p")):
        style = p.find(f"{qn('w:pPr')}/{qn('w:pStyle')}")
        if style is None or not style.get(qn("w:val")).startswith("Contents"):
            out.append("".join(t.text or "" for t in p.iter(qn("w:t"))))
    return "\n".join(out)


def pdf_text(path: Path, r: dict) -> str:
    """Text of all pages without the running lines."""
    from pypdf import PdfReader
    out = []
    sheets = PdfReader(path).pages
    for k, p in enumerate(sheets):
        t = _plain(p.extract_text()).replace(f"Page{k + 1}of{len(sheets)}", "", 1)
        if k:
            for x in (r["title"], r["status_short"]):
                t = t.replace(_plain(x), "", 1)
        out.append(t)
    return "".join(out)


def editions(r: dict, files: dict[str, Path]) -> list[dict]:
    want, out = canonical(r), []
    for name, path in files.items():
        text = {"html": html_text, "docx": docx_text}.get(name, lambda p: pdf_text(p, r))(path)
        x = compare(want, text)
        # numbers that stand in an edition but in no record; the contents page and list numbers are expected
        loose = "".join(x["extra"])
        for h in r["contents"]:
            loose = re.sub(re.escape(_plain(h["text"])) + r"\d{0,3}", "", loose, count=1)
        loose = re.sub(r"^\d{1,2}\.$|Contents", "", loose)
        numbers = [q for q in x["extra"] if re.search(r"\d", q) and not re.fullmatch(r"(\d{1,2}\.)+", q) and q[:300] and re.search(r"\d", loose)] if name in ("html", "docx") else []
        numbers = [q for q in numbers if not q.startswith("Contents")]
        out.append(rule("editions", f"Same content: {name}", not x["missing"] and not numbers, "all texts, tables, captions, units, dates, warnings and references of the record, in order, and no other numbers",
                        f"{len(want)} texts, {len(x['missing'])} missing, {len(numbers)} unexpected: {(x['missing'] + numbers)[:3]}", [name]))
    return out


# ------------------------------------------------------------------ the files themselves

def html_file(path: Path, r: dict) -> list[dict]:
    from lxml import html
    raw = path.read_text(encoding="utf-8")
    d = html.fromstring(raw)
    outside = [e.get(a)[:60] for e in d.iter() if isinstance(e.tag, str) for a in ("src", "srcset", "data") if e.get(a) and not e.get(a).startswith("data:")] + [e.get("href") for e in d.iter("link")] + re.findall(r"url\((?!data:)[^)]*\)|@import[^;]*", raw)
    ids = {e.get("id") for e in d.iter() if isinstance(e.tag, str) and e.get("id")}
    broken = [a.get("href") for a in d.iter("a") if (a.get("href") or "").startswith("#") and a.get("href")[1:] not in ids]
    bad = [f"loads {q}" for q in outside] + [f"broken link {q}" for q in broken] + (["contains a script"] if d.xpath("//script") else []) + ["image without a description" for i in d.iter("img") if not i.get("alt")]
    figures = sum(b["type"] == "figure" for b in r["blocks"])
    if len(list(d.iter("img"))) != figures:
        bad.append("number of figures")
    return [rule("rendering", "HTML file", not bad, "one file that needs no network or script; all links lead somewhere; every figure has a description", f"{len(raw) / 1e6:.1f} MB, {len(bad)} problems: {bad[:5]}", ["html"])]


def pages(path: Path) -> list:
    """Every page as a small grey image."""
    import numpy as np
    import pypdfium2
    d = pypdfium2.PdfDocument(path)
    try:
        return [np.asarray(d[k].render(scale=1.0).to_pil().convert("L")) for k in range(len(d))]
    finally:
        d.close()


def pdf_file(path: Path, r: dict, name="pdf") -> list[dict]:
    import numpy as np
    from pypdf import PdfReader
    p, bad = PdfReader(path), []
    box = p.pages[0].mediabox
    if abs(float(box.width) - 595.3) > 1.5 or abs(float(box.height) - 841.9) > 1.5:
        bad.append(f"page size {box.width} x {box.height}")
    fonts = {}
    for g in p.pages:
        for f in ((g.get("/Resources") or {}).get("/Font") or {}).values():
            f = f.get_object()
            q = (f.get("/DescendantFonts") or [f])[0].get_object()
            e = q.get("/FontDescriptor")
            fonts[str(f.get("/BaseFont"))] = f.get("/Subtype") == "/Type3" or bool(e and any(k in e.get_object() for k in ("/FontFile", "/FontFile2", "/FontFile3")))
    bad += [f"font {k} is not embedded" for k, ok in fonts.items() if not ok]
    last = 0
    for k, a in enumerate(pages(path)):
        ink, mm = a < 250, a.shape[1] / 210
        body = ink[int(17 * mm):int(280 * mm)]
        if body.mean() < 0.004:
            bad.append(f"page {k + 1} is almost empty")
        if ink[:, :int(17 * mm)].any() or ink[:, int(193.5 * mm):].any():
            bad.append(f"page {k + 1}: content reaches into the side margin")
        last = max(last, 0 if k == len(p.pages) - 1 else 1 - (np.nonzero(body.any(1))[0][-1] + 1) / len(body))
    if name == "pdf":
        from .render import heading_pages
        if len(heading_pages(path, r["contents"])) != len(r["contents"]):
            bad.append("bookmarks are missing")
    return [rule("rendering", "PDF file" if name == "pdf" else "Word document printed by Word", not bad, "A4, fonts embedded, no empty page, nothing in the side margins" + (", a bookmark for every heading" if name == "pdf" else ""),
                 f"{len(p.pages)} pages, {len(fonts)} fonts, largest empty space at a page end {100 * last:.0f} %, {len(bad)} problems: {bad[:5]}", [name])]


def docx_file(path: Path, r: dict) -> list[dict]:
    from docx import Document
    from docx.oxml.ns import qn
    d, bad = Document(path), []
    n = {t: sum(b["type"] == t for b in r["blocks"]) for t in ("table", "figure", "heading", "box")}
    marks = {b.get(qn("w:name")) for b in d.element.body.iter(qn("w:bookmarkStart"))}
    bad += [f"broken link {h.get(qn('w:anchor'))}" for h in d.element.body.iter(qn("w:hyperlink")) if h.get(qn("w:anchor")) and h.get(qn("w:anchor")) not in marks]
    if len(d.tables) != n["table"] + n["box"] + 1:
        bad.append(f"{len(d.tables)} tables")
    if len(d.inline_shapes) != n["figure"]:
        bad.append(f"{len(d.inline_shapes)} figures")
    if sum(p.style.name.startswith("Heading") for p in d.paragraphs) != n["heading"]:
        bad.append("headings")
    bad += ["figure without a description" for s in d.inline_shapes if not s._inline.docPr.get("descr")]
    if sum(1 for _ in d.element.body.iter(qn("w:tblHeader"))) != n["table"]:
        bad.append("repeated table heads")
    return [rule("rendering", "Word file", not bad, "editable text, native tables with repeated heads, heading styles, figures with descriptions, links that lead somewhere", f"{n['table']} tables, {n['figure']} figures, {n['heading']} headings, {len(bad)} problems: {bad[:5]}", ["docx"])]
