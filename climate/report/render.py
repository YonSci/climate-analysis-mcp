"""The three editions of one report record: offline HTML, PDF (the same page printed by Edge or Chrome) and Word."""
from __future__ import annotations

import base64
import html
import io
import os
import re
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

from ..config import replace
from .figures import FOLDER

HERE = Path(__file__).parent
FONTS = HERE.parent / "fonts"
CROSS = re.compile(r"(Table|Figure)\u00a0(\d+)|\[(\d+(?:, \d+)*)\]")


# ------------------------------------------------------------------ HTML

@lru_cache(1)
def _fonts() -> str:
    """The three fonts, reduced to the characters of European languages and the symbols used."""
    from fontTools import subset
    out = []
    for name, weight, style in (("Regular", 400, "normal"), ("Semibold", 600, "normal"), ("It", 400, "italic")):
        o = subset.Options(flavor="woff", layout_features=["kern", "liga", "lnum", "tnum", "mark"])
        f = subset.load_font(str(next(FONTS.glob(f"*-{name}.ttf"))), o)
        s = subset.Subsetter(o)
        s.populate(unicodes=[*range(0x20, 0x250), *range(0x2010, 0x2027), 0x2032, 0x2190, 0x2192, 0x2212, 0x2248, 0x2264, 0x2265, 0x20AC])
        s.subset(f)
        b = io.BytesIO()
        subset.save_font(f, b, o)
        out.append(f'@font-face{{font-family:"Source Sans 3";font-weight:{weight};font-style:{style};src:url(data:font/woff;base64,{base64.b64encode(b.getvalue()).decode()}) format("woff")}}')
    return "".join(out)


def _css_text(t: str) -> str:
    return re.sub(r'[\\"<\n]', " ", t)


def _link(t: str):
    """Escaped text in which references to tables, figures and sources are links."""
    from markupsafe import Markup

    def one(m):
        if m[1]:
            return f'<a href="#{m[1].lower()}-{m[2]}">{m[0]}</a>'
        return "[" + ", ".join(f'<a href="#ref-{n}">{n}</a>' for n in m[3].split(", ")) + "]"
    return Markup(CROSS.sub(one, html.escape(t, quote=False)))


def html_page(r: dict, folder: Path, pages: dict | None = None) -> str:
    from jinja2 import Environment, FileSystemLoader

    def image(b):
        f = folder / FOLDER / (b["files"].get("svg") or b["files"]["png"])
        kind = "svg+xml" if f.suffix == ".svg" else "png"
        return f"data:image/{kind};base64,{base64.b64encode(f.read_bytes()).decode()}"
    env = Environment(loader=FileSystemLoader(HERE), autoescape=True, trim_blocks=True)
    css = _fonts() + (HERE / "style.css").read_text(encoding="utf-8").replace("RUNNING_TITLE", _css_text(r["title"])).replace("RUNNING_STATUS", _css_text(r["status_short"]))
    if any(b["type"] == "ai_note" for b in r["blocks"]):
        css += (HERE / "synthesis.css").read_text(encoding="utf-8")          # only here, so that every other report stays as it is
    return env.get_template("template.html").render(r=r, css=css, link=_link, image=image, pages=pages or {})


# ------------------------------------------------------------------ PDF

def browsers() -> list[str]:
    """Edge and Chrome, as far as installed; CLIMATE_MCP_BROWSER names another one."""
    if os.environ.get("CLIMATE_MCP_BROWSER"):
        return [os.environ["CLIMATE_MCP_BROWSER"]]
    found = [Path(b) / f for f in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe") for b in (os.environ.get(k) for k in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")) if b]
    return [str(f) for f in found if f.is_file()] + [p for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge") if (p := shutil.which(n))]


def _finished(pdf: Path) -> bool:
    try:
        return pdf.stat().st_size > 1000 and b"%%EOF" in pdf.read_bytes()[-1024:]
    except OSError:
        return False


def _stop(p):
    """Ends the browser that was started here, with its helper processes; other browser windows have other process trees."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True)
    else:
        p.kill()
    try:
        p.wait(10)
    except subprocess.TimeoutExpired:
        pass


def _print(page: str, out: Path, limit: float = 60):
    """Prints a page to PDF. A browser can hang after or before printing, so the file decides, and the next browser gets a try."""
    exes, why = browsers(), []
    if not exes:
        raise RuntimeError("No Edge or Chrome found. Install one, or give its path in the environment variable CLIMATE_MCP_BROWSER.")
    for exe in [*exes, exes[0]]:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            src, pdf = Path(tmp) / "report.html", Path(tmp) / "report.pdf"
            src.write_text(page, encoding="utf-8")
            p = subprocess.Popen([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-background-networking", "--disable-sync",
                                  f"--user-data-dir={Path(tmp) / 'profile'}", "--no-pdf-header-footer", "--generate-pdf-document-outline", f"--print-to-pdf={pdf}", src.as_uri()],
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            end = time.time() + limit
            while time.time() < end and not _finished(pdf):
                time.sleep(0.2)
            done = _finished(pdf)
            if done:
                shutil.copyfile(pdf, out)
            _stop(p)
            if done:
                return
            why.append(Path(exe).stem)
    raise RuntimeError(f"No PDF after {limit:.0f} seconds with {', '.join(why)}.")


def _once(title: str) -> str:
    """Chromium writes a heading twice into its bookmark when the heading was moved to the next page."""
    t = " ".join(title.split())
    half = len(t) // 2
    return t[:half] if len(t) > 3 and len(t) % 2 == 0 and t[:half] == t[half:] else t


def heading_pages(pdf: Path, contents: list) -> dict:
    """Page number of every heading, from the bookmarks of the PDF."""
    from pypdf import PdfReader
    p, found = PdfReader(pdf), []

    def walk(items):
        for i in items:
            walk(i) if isinstance(i, list) else found.append((_once(i.title), p.get_destination_page_number(i) + 1))
    walk(p.outline)
    out = {}
    for h in contents:
        want = " ".join(h["text"].split())
        k = next((k for k, (t, _) in enumerate(found) if t == want), None)
        if k is not None:
            out[h["id"]] = found[k][1]
            found = found[k + 1:]
    return out


def _bookmarks(w):
    """Every bookmark of a PDF, also the lower levels."""
    todo = [w.root_object["/Outlines"].get_object().get("/First")]
    while todo:
        o = todo.pop()
        if o is not None:
            o = o.get_object()
            todo += [o.get("/Next"), o.get("/First")]
            yield o


def pdf(r: dict, folder: Path, out: Path):
    """Printed twice: the first print gives the page numbers for the contents."""
    _print(html_page(r, folder), out)
    pages = heading_pages(out, r["contents"])
    if len(pages) != len(r["contents"]):
        raise RuntimeError(f"{len(r['contents']) - len(pages)} headings have no bookmark in the PDF.")
    _print(html_page(r, folder, pages), out)
    if heading_pages(out, r["contents"]) != pages:
        raise RuntimeError("The page numbers changed between the two prints.")
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter(clone_from=PdfReader(out))
    w.add_metadata({"/Title": r["title"], "/Subject": r["subtitle"], "/Creator": "Africa climate tools", "/Author": ""})
    from pypdf.generic import NameObject, TextStringObject
    for o in _bookmarks(w):
        if (t := _once(o["/Title"])) != o["/Title"]:
            o[NameObject("/Title")] = TextStringObject(t)
    tmp = out.with_suffix(".tmp")
    w.write(tmp)
    w.close()
    replace(tmp, out)


# ------------------------------------------------------------------ Word

class _Doc:
    def __init__(self, r, folder, pages):
        from docx import Document
        from docx.enum.table import WD_TABLE_ALIGNMENT
        from docx.shared import Mm, Pt, RGBColor
        self.r, self.folder, self.pages, self.Mm, self.Pt, self.RGB = r, folder, pages or {}, Mm, Pt, RGBColor
        self.center = WD_TABLE_ALIGNMENT.LEFT
        self.d, self.mark = Document(), 0
        self.styles()

    def styles(self):
        from docx.enum.style import WD_STYLE_TYPE
        from docx.oxml.ns import qn
        d, Pt, RGB, Mm = self.d, self.Pt, self.RGB, self.Mm
        s = d.sections[0]
        s.page_width, s.page_height, s.left_margin, s.right_margin, s.top_margin, s.bottom_margin = Mm(210), Mm(297), Mm(20), Mm(20), Mm(22), Mm(20)
        s.header_distance = s.footer_distance = Mm(10)
        s.different_first_page_header_footer = True
        ink, quiet = RGB(0x1D, 0x1F, 0x21), RGB(0x54, 0x58, 0x5C)

        def set(name, size, bold=False, color=ink, before=0, after=6, line=1.12, italic=False, keep=False, new=False, base="Normal"):
            y = d.styles.add_style(name, WD_STYLE_TYPE.PARAGRAPH) if new else d.styles[name]
            if new:
                y.base_style = d.styles[base]
            y.font.name, y.font.size, y.font.bold, y.font.italic, y.font.color.rgb = "Calibri", Pt(size), bold, italic, color
            f = y.element.get_or_add_rPr().get_or_add_rFonts()
            for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                f.attrib.pop(qn(k), None)
            for k in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
                f.set(qn(k), "Calibri")
            p = y.paragraph_format
            p.space_before, p.space_after, p.line_spacing, p.keep_with_next, p.widow_control = Pt(before), Pt(after), line, keep, True
        set("Normal", 11)
        set("Title", 24, True, after=6, line=1.05)
        pb = d.styles["Title"].element.pPr.find(qn("w:pBdr"))
        if pb is not None:
            d.styles["Title"].element.pPr.remove(pb)
        set("Subtitle", 13, color=quiet, after=8)
        set("Heading 1", 16, True, before=20, after=6, keep=True)
        set("Heading 2", 12.5, True, before=13, after=4, keep=True)
        set("Caption", 10, before=4, after=4)
        set("List Bullet", 11, after=4)
        set("List Number", 11, after=4)
        set("Table Text", 9, after=0, line=1.0, new=True)
        set("Note Text", 9, color=quiet, before=3, after=12, new=True)
        set("Kicker", 10.5, True, quiet, before=30, after=4, new=True)
        set("Box Heading", 11.5, True, before=2, after=3, keep=True, new=True)
        set("Contents Heading", 13, True, before=16, after=4, keep=True, new=True)
        set("Contents Text", 10.5, after=2, new=True)
        set("Header", 8.5, color=quiet, after=0)
        set("Footer", 8.5, color=quiet, after=0)
        for name in ("Header", "Footer"):                       # own tab stops only
            if (tabs := d.styles[name].element.pPr.find(qn("w:tabs"))) is not None:
                d.styles[name].element.pPr.remove(tabs)
        for e in d.styles["Subtitle"].element.rPr.findall(qn("w:spacing")) + d.styles["Title"].element.rPr.findall(qn("w:spacing")):
            e.getparent().remove(e)
        c = d.core_properties
        c.title, c.author, c.subject, c.comments, c.language, c.keywords = self.r["title"], "", self.r["subtitle"], self.r["status_text"], "en-GB", ""

    # --- small XML helpers
    def el(self, tag, **k):
        from docx.oxml import OxmlElement
        from docx.oxml.ns import qn
        e = OxmlElement(tag)
        for a, v in k.items():
            e.set(qn("w:" + a), str(v))
        return e

    def bookmark(self, p, name):
        self.mark += 1
        a, b = self.el("w:bookmarkStart", id=self.mark, name=name), self.el("w:bookmarkEnd", id=self.mark)
        p._p.insert(1 if p._p.pPr is not None else 0, a)
        p._p.append(b)

    def field(self, p, code, shown, bold=None):
        for kind, text in (("begin", None), (None, code), ("separate", None), ("text", shown), ("end", None)):
            run = p.add_run()
            run.bold = bold
            if kind in ("begin", "separate", "end"):
                run._r.append(self.el("w:fldChar", fldCharType=kind))
            elif kind == "text":
                run.text = text
            else:
                t = self.el("w:instrText")
                t.text = f" {text} "
                t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                run._r.append(t)

    def anchor(self, p, text, name):
        h = self.el("w:hyperlink", anchor=name, history=1)
        run = p.add_run(text)
        h.append(run._r)
        p._p.append(h)

    def web(self, p, text, url):
        from docx.opc.constants import RELATIONSHIP_TYPE
        from docx.oxml.ns import qn
        h = self.el("w:hyperlink", history=1)
        h.set(qn("r:id"), self.d.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
        run = p.add_run(text)
        run.font.color.rgb = self.RGB(0x17, 0x4D, 0x7E)
        h.append(run._r)
        p._p.append(h)

    def rich(self, p, text):
        at = 0
        for m in CROSS.finditer(text):
            if m.start() > at:
                p.add_run(text[at:m.start()])
            if m[1]:
                self.anchor(p, m[0], f"{m[1].lower()}_{m[2]}")
            else:
                p.add_run("[")
                for k, n in enumerate(m[3].split(", ")):
                    if k:
                        p.add_run(", ")
                    self.anchor(p, n, f"ref_{n}")
                p.add_run("]")
            at = m.end()
        if at < len(text):
            p.add_run(text[at:])
        return p

    def shade(self, cell, color):
        cell._tc.get_or_add_tcPr().append(self.el("w:shd", val="clear", color="auto", fill=color))

    # --- parts
    def front(self):
        d, r = self.d, self.r
        d.add_paragraph(r["kicker"], "Kicker")
        d.add_paragraph(r["title"], "Title")
        d.add_paragraph(r["subtitle"], "Subtitle")
        d.add_paragraph().add_run(r["status_text"]).bold = True
        self.grid([[k, v] for k, v in r["facts"]], None, [38, 132], ["", ""])
        # A long list gets its own page, so that it never leaves a few lines on the next one
        d.add_paragraph("Contents", "Contents Heading").paragraph_format.page_break_before = len(r["contents"]) > 22
        # A contents field with its entries already filled in, so nothing has to be updated before reading
        entries = r["contents"]
        for k, h in enumerate(entries):
            p = d.add_paragraph(style="Contents Text")
            p.paragraph_format.left_indent = self.Mm(6 * (h["level"] - 1))
            p.paragraph_format.tab_stops.add_tab_stop(self.Mm(170), 2, 1)
            if k == 0:
                for kind, text in (("begin", None), (None, ' TOC \\o "1-2" \\h \\z \\u '), ("separate", None)):
                    run = p.add_run()
                    if kind:
                        run._r.append(self.el("w:fldChar", fldCharType=kind))
                    else:
                        t = self.el("w:instrText")
                        t.text = text
                        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
                        run._r.append(t)
            page = self.pages.get(h["id"])
            self.anchor(p, h["text"] + (f"\t{page}" if page else ""), h["id"])
            if k == len(entries) - 1:
                p.add_run()._r.append(self.el("w:fldChar", fldCharType="end"))
        s = d.sections[0]
        s.header.paragraphs[0].text = f"{r['title']}\t{r['status_short']}"
        s.header.paragraphs[0].paragraph_format.tab_stops.add_tab_stop(self.Mm(170), 2)
        for f in (s.footer, s.first_page_footer):
            q = f.paragraphs[0]
            q.alignment = 2
            q.add_run("Page ")
            self.field(q, "PAGE", "1")
            q.add_run(" of ")
            self.field(q, "NUMPAGES", str(len(self.pages) or 1))

    def grid(self, rows, head, widths, align, keep=True):
        from docx.enum.table import WD_ALIGN_VERTICAL
        t = self.d.add_table(rows=0, cols=len(widths))
        t.alignment, t.autofit = self.center, False
        pr = t._tbl.tblPr
        pr.append(self.el("w:tblLayout", type="fixed"))
        m = self.el("w:tblCellMar")
        for side, w in (("top", 35), ("left", 0), ("bottom", 35), ("right", 70 if "num" in align else 140)):
            m.append(self.el(f"w:{side}", w=w, type="dxa"))
        pr.append(m)
        for k, row in enumerate(([head] if head else []) + rows):
            cells, top = t.add_row(), head and k == 0
            trp = cells._tr.get_or_add_trPr()
            trp.append(self.el("w:cantSplit"))
            if top:
                trp.append(self.el("w:tblHeader"))
            for j, (c, text) in enumerate(zip(cells.cells, row)):
                c.width = self.Mm(widths[j])
                p = c.paragraphs[0]
                p.style = "Table Text"
                if align[j] == "num":
                    p.alignment = 2
                elif j and align[j - 1] == "num":
                    p.paragraph_format.left_indent = self.Mm(2)
                p.paragraph_format.keep_with_next = bool(top or keep)
                if top:
                    p.add_run(text).bold = True
                    c.vertical_alignment = WD_ALIGN_VERTICAL.BOTTOM
                else:
                    self.rich(p, text)
                b = self.el("w:tcBorders")
                b.append(self.el("w:bottom", val="single", sz=8 if top else 4, color="1D1F21" if top else "D5D9DC", space=0))
                c._tc.get_or_add_tcPr().append(b)
        for j, w in enumerate(widths):
            t.columns[j].width = self.Mm(w)
        return t

    def table(self, b):
        p = self.d.add_paragraph(style="Caption")
        p.paragraph_format.keep_with_next, p.paragraph_format.space_before = True, self.Pt(12)
        p.add_run("Table\u00a0").bold = True
        self.field(p, "SEQ Table \\* ARABIC", str(b["number"]), True)
        p.add_run(". ").bold = True
        self.rich(p, b["caption"])
        self.bookmark(p, f"table_{b['number']}")
        self.grid(b["rows"], b["columns"], b["widths"], b["align"], keep=not b["split"])
        self.rich(self.d.add_paragraph(style="Note Text"), b["notes"])

    def figure(self, b):
        p = self.d.add_paragraph()
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after, p.paragraph_format.space_before = True, self.Pt(4), self.Pt(8)
        pic = p.add_run().add_picture(str(self.folder / FOLDER / b["files"]["png"]), width=self.Mm(b["files"]["width_mm"]))
        q = pic._inline.docPr
        q.set("descr", b["alt"])
        q.set("name", f"Figure {b['number']}")
        p = self.d.add_paragraph(style="Caption")
        p.paragraph_format.space_after = self.Pt(12)
        p.add_run("Figure\u00a0").bold = True
        self.field(p, "SEQ Figure \\* ARABIC", str(b["number"]), True)
        p.add_run(". ").bold = True
        self.rich(p, b["caption"])
        run = p.add_run(" " + b["credit_text"])
        run.font.size, run.font.color.rgb = self.Pt(8.5), self.RGB(0x54, 0x58, 0x5C)
        self.bookmark(p, f"figure_{b['number']}")

    def box(self, b):
        t = self.d.add_table(rows=1, cols=1)
        c = t.rows[0].cells[0]
        t._tbl.tblPr.append(self.el("w:tblInd", w=108, type="dxa"))
        t.rows[0]._tr.get_or_add_trPr().append(self.el("w:cantSplit"))
        self.shade(c, "F3F5F6")
        c.paragraphs[0].style = "Box Heading"
        c.paragraphs[0].add_run(b["title"])
        for i in b["items"]:
            self.rich(c.add_paragraph(style="List Bullet"), i["text"])
        self.d.add_paragraph().paragraph_format.space_after = self.Pt(2)

    def ai_note(self, text):
        """A frame around the note, so that the section can not be taken for one written by rules."""
        p = self.d.add_paragraph()
        p.paragraph_format.keep_with_next, p.paragraph_format.space_after = True, self.Pt(10)
        p.paragraph_format.left_indent = p.paragraph_format.right_indent = self.Mm(2)
        frame = self.el("w:pBdr")
        for side in ("top", "left", "bottom", "right"):
            frame.append(self.el(f"w:{side}", val="single", sz=6, space=5, color="8A4B08"))
        pr = p._p.get_or_add_pPr()
        pr.insert_element_before(frame, "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:jc", "w:rPr")
        pr.insert_element_before(self.el("w:shd", val="clear", color="auto", fill="FDF6EC"), "w:tabs", "w:suppressAutoHyphens", "w:spacing", "w:ind", "w:jc", "w:rPr")
        run = p.add_run(text)
        run.font.size, run.font.color.rgb = self.Pt(10), self.RGB(0x6B, 0x3A, 0x06)

    def build(self):
        d = self.d
        self.front()
        first = True
        for b in self.r["blocks"]:
            t = b["type"]
            if t == "heading":
                p = d.add_paragraph(b["text"], f"Heading {b['level']}")
                p.paragraph_format.page_break_before = first
                first = False
                self.bookmark(p, b["id"])
            elif t == "p":
                self.rich(d.add_paragraph(), b["text"])
            elif t == "ai_note":
                self.ai_note(b["text"])
            elif t == "quote":
                d.add_paragraph().add_run(b["text"]).italic = True
            elif t == "list":
                for i in b["items"]:
                    self.rich(d.add_paragraph(style="List Number" if b.get("ordered") else "List Bullet"), i["text"])
            elif t == "box":
                self.box(b)
            elif t == "table":
                self.table(b)
            elif t == "figure":
                self.figure(b)
            elif t == "refs":
                for i in b["items"]:
                    p = d.add_paragraph()
                    p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = self.Mm(8), self.Mm(-8)
                    p.paragraph_format.tab_stops.add_tab_stop(self.Mm(8))
                    p.add_run(f"{i['n']}.\t{i['text']}" + (" " if i["doi"] else ""))
                    if i["doi"]:
                        self.web(p, f"https://doi.org/{i['doi']}", f"https://doi.org/{i['doi']}")
                    self.bookmark(p, f"ref_{i['n']}")
        return d


def docx(r: dict, folder: Path, out: Path, pages: dict | None = None):
    _Doc(r, folder, pages).build().save(out)


def word_available() -> bool:
    return os.name == "nt" and any((Path(b) / "Microsoft Office/root/Office16/WINWORD.EXE").is_file() for b in (os.environ.get("ProgramFiles", ""), os.environ.get("ProgramFiles(x86)", "")) if b)


def word_proof(src: Path, out: Path):
    """Word itself turns the document into a PDF, in its own hidden window. This shows how it looks and gives the page numbers."""
    script = ("$ErrorActionPreference='Stop'; $w=New-Object -ComObject Word.Application; try { $w.Visible=$false; $w.DisplayAlerts=0; "
              "$d=$w.Documents.Open($env:REPORT_SRC,$false,$true,$false); $d.ExportAsFixedFormat($env:REPORT_OUT,17,$false,0,0,0,0,0,$true,$true,1); $d.Close([ref]0) } finally { $w.Quit([ref]0) }")
    env = {**os.environ, "REPORT_SRC": str(src.resolve()), "REPORT_OUT": str(out.resolve())}
    p = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", script], env=env, capture_output=True, timeout=240, stdin=subprocess.DEVNULL)
    if p.returncode or not out.exists():
        raise RuntimeError(f"Word could not open or print the document: {p.stderr.decode(errors='replace')[-300:]}")
