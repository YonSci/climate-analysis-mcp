"""Checks of the optional section "Synthesis (AI-assisted)" before anything is written.

The assistant sends sentences with gaps, in the grammar of story.Writer. A sentence passes only if every number in it is a gap, every gap
is a result or a stated limit of this report, and the words around the gap agree with the status of the result. The word lists are in
vocabulary.yaml. They find the usual wrong statements, not every one: whether the reasoning is right is for a person to judge."""
from __future__ import annotations

import re
import unicodedata

from . import facts
from .evidence import NAME, SHORT
from .story import FIELD, NAMES

VERSION = "1"                                   # of the checks; the word lists have their own version
PARAGRAPHS, WORDS_MAX = 5, 350
FORMS = {None, "abs", "num", "place", "period"}
GAP = "\u25a1"                                  # stands for a filled gap in the text that is checked
TITLE = "Synthesis (AI-assisted)"
NOTE = ("This section was written by a language model ({model}) from the results of this report. Every number was inserted by the program from the stored results and checked. "
        "The reasoning that connects the results has not been checked by the program; see the review status on the title page.")
KIND = "ai_synthesis"                           # of the sentences in audit/evidence.json
W = facts.WORDS


def _pattern(words) -> re.Pattern:
    one = lambda w: re.sub(r"(\\ |\\-|-)+", r"[\\s-]+", re.escape(_plain(w)).replace(r"\*", r"\w*"))
    return re.compile(r"(?<!\w)(?:" + "|".join(sorted(map(one, words), key=len, reverse=True)) + r")(?!\w)", re.IGNORECASE)


def _plain(t: str) -> str:
    """One form for letters, dashes and spaces, without accents and invisible characters, so that a word is found however it is typed."""
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c) and unicodedata.category(c) != "Cf")
    return re.sub(r"\s+", " ", re.sub("[\u2010-\u2015\u2212]", "-", t).replace("\u2019", "'"))


FIND = {k: _pattern(W[k]) for k in ("linking", "other_links", "sensitive", "decided", "negation", "numbers", "causes", "future", "impacts", "advice", "english")}
WAY = {k: _pattern(v) for k, v in W["direction"].items()}
DIRECTION = _pattern(W["direction"]["up"] + W["direction"]["down"] + W["direction"]["other"])
OTHER = {k: _pattern(v) for k, v in W["other_names"].items()}
INDICATOR = _pattern({*NAME.values(), *SHORT.values()})


def _base(s: facts.Saved, id: str) -> str | None:
    """The fact a gap belongs to: itself, or the value of which it gives p or a limit."""
    return next((b for b in (id, *(id.removesuffix(c) for c in facts.COMPANIONS if id.endswith(c) and id in s.results)) if b in s.known), None)


def grammar(template: str, s: facts.Saved) -> str:
    """The sentence with result gaps only: a limitation is printed as a reference to the section that states it, not repeated."""
    limits = {q["id"] for q in facts.limitations(s)}
    return FIELD.sub(lambda m: f"(see “{s.section.get(m[1]) or 'Limitations'}”)" if m[1] in limits else m[0], template)


def fill(template: str, s: facts.Saved) -> str:
    """The sentence as it will be printed."""
    return s.writer.fill(grammar(template, s), {})[0]


def model_name(name: str | None) -> str:
    """The name of the model as the assistant gives it, as plain text."""
    name = re.sub(r"\s+", " ", name or "").strip()
    if not name:
        return "name not given"
    if len(name) > 60 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .,_:/+()-]*", name):
        raise ValueError("Give the name of the model in at most 60 letters, digits and simple signs.")
    return name


def _sentence(t: str, s: facts.Saved, register: str, limits: set) -> list[tuple[str, str, str]]:
    """(rule, what was found, what to change) for one sentence."""
    if not isinstance(t, str) or not t.strip():
        return [("format", "", "Give one sentence as text.")]
    out, used, grounded = [], [], False
    bad = lambda rule, found, change: out.append((rule, found, change))
    for m in FIELD.finditer(t):
        key, how = m[1], m[2]
        if key == "cfg":
            if how not in facts.PERIODS:
                bad("known ids", m[0], "Only the gaps listed under periods may be used for years.")
        elif key in limits:
            grounded = True
            if how is not None:
                bad("form of a gap", m[0], f"Write {{{key}}} for a limitation.")
        elif not (base := _base(s, key)):
            bad("known ids", m[0], "This report has no such result. Take the ids from get_report_evidence.")
        else:
            grounded, r = True, s.results[key]
            used.append((base, how))
            if key.endswith("_p") and key != base:
                if how != "p":
                    bad("form of a gap", m[0], f"Write {{{key}:p}} for a p-value.")
            elif how not in FORMS:
                bad("form of a gap", m[0], "Use {ID}, {ID:abs}, {ID:num}, {ID:place} or {ID:period}, and {ID_p:p} for a p-value.")
            if facts.status(s, base) == "withheld" or r.value is None:
                bad("withheld results", m[0], "This result was withheld because the data do not cover the place. Leave it out.")
    if not grounded:
        bad("grounded sentences", "", "Refer to at least one result or limitation of the report, or leave the sentence out.")
    bare = _plain(FIELD.sub(f" {GAP} ", t)).strip()
    if re.search(r"[{}<>\[\]*_`#|\\]|https?:", bare) or "\n" in t.strip():
        bad("format", "", "Write plain text without markup, links or citations, and close every gap.")
    if re.search(r"[.!?]\s+\S", bare) or not bare.endswith((".", "!", "?")):
        bad("format", "", "Give exactly one sentence, ending with a full stop, for each entry.")
    # numbers: names such as SPI-12 and "Wettest five days of the year" are not numbers
    loose = INDICATOR.sub(" ", _plain(NAMES.sub(" ", FIELD.sub(f" {GAP} ", t))))
    if any(c.isnumeric() or c == "%" for c in loose):
        bad("no typed numbers", next(w for w in loose.split() if any(c.isnumeric() or c == "%" for c in w)), "Replace the number by the gap of the stored result.")
    hit = lambda what, where=loose: (m[0] if (m := (FIND.get(what) or what).search(where)) else None)
    if x := hit("numbers"):
        bad("no typed numbers", x, "Replace the number word by the gap of the stored result, or leave it out.")
    # words that agree with the status
    state = {b: facts.status(s, b) for b, _ in used}
    decision_free = [b for b, q in state.items() if q == "not_detected" or q == "descriptive" and s.results[b].kind == "trend"]
    if (x := hit(DIRECTION)) and "not_detected" in state.values():
        bad("status not_detected", x, f"No trend was detected for {next(b for b, q in state.items() if q == 'not_detected')}. Do not describe a direction in this sentence.")
    if decision_free and (x := hit("decided")) and not hit("negation") and not {"detected", "sensitive"} & set(state.values()):
        bad("status " + state[decision_free[0]], x, f"The report did not detect a trend for {decision_free[0]}.")
    if "sensitive" in state.values() and (not hit("sensitive") or re.search(r"\b(?:not|in)[\s-]*sensitive\b", loose, re.IGNORECASE)):
        bad("status sensitive", "", "Say in this sentence that the trend is sensitive to the start year.")
    # the direction in words is that of the numbers
    signs = {s.results[b].value > 0 for b, _ in used if s.results[b].value and s.results[b].kind in ("trend", "change") and s.results[b].statistic[:8] != "standard"}
    up, down = hit(WAY["up"]), hit(WAY["down"])
    if len(signs) == 1 and bool(up) != bool(down) and bool(up) != next(iter(signs)):
        bad("direction of the number", up or down, "The stored value has the other sign.")
    for b, how in used:
        r = s.results[b]
        if how == "abs" and r.value and r.value < 0 and not (hit(WAY["down"]) or hit(WAY["below"])) or how == "abs" and r.value and r.value > 0 and r.kind in ("trend", "change") and not (hit(WAY["up"]) or hit(WAY["above"])):
            bad("direction of the number", f"{{{b}:abs}}", f"Without its sign the value says no direction. Write {{{b}}}, or say in words whether it is higher or lower.")
    # what the report can not say
    for what, rule, change in (("causes", "no causes", "The data do not test causes. Describe the results only."), ("future", "no forecasts", "Write about the years of the report only."),
                               ("impacts", "no impacts", "The report has no data on impacts."), ("advice", "no advice", "Recommendations stay in the sections written by rules."),
                               ("other_links", "wording of associations", "Use one of: " + ", ".join(W["linking"]) + ".")):
        if x := hit(what):
            bad(rule, x, change)
    if register == "technical":
        for k, q in OTHER.items():
            if x := hit(q):
                bad("names of indicators", x, f"The report calls it “{NAME[k]}”.")
    letters = [c for c in bare if c.isalpha()]
    if any("LATIN" not in unicodedata.name(c, "") for c in letters) or len(bare.split()) >= 5 and not hit("english", bare):
        bad("language", "", "Write in English.")
    return out


def validate(paragraphs: list[list[str]], s: facts.Saved, register: str = "technical") -> list[dict]:
    """All broken rules, with the number of the paragraph and sentence, counted from 1. An empty list means that the text may be used. Writes nothing."""
    entry = lambda p, n, rule, found, change: {"paragraph": p, "sentence": n, "rule": rule, **({"found": found} if found else {}), "change": change}
    if not isinstance(paragraphs, list) or not paragraphs or not all(isinstance(p, list) and p for p in paragraphs):
        return [entry(None, None, "format", "", "Give a list of paragraphs, each a list of sentences.")]
    out, limits = [], {q["id"] for q in facts.limitations(s)}
    if len(paragraphs) > PARAGRAPHS:
        out.append(entry(None, None, "length", f"{len(paragraphs)} paragraphs", f"Write at most {PARAGRAPHS} paragraphs."))
    for i, p in enumerate(paragraphs, 1):
        for j, t in enumerate(p, 1):
            out += [entry(i, j, *q) for q in _sentence(t, s, register, limits)]
    if not any(q["rule"] in ("known ids", "form of a gap", "withheld results", "format") for q in out):          # only then can all gaps be filled
        n = sum(len(fill(t, s).split()) for p in paragraphs for t in p)
        if n > WORDS_MAX:
            out.append(entry(None, None, "length", f"{n} words", f"Shorten the text to {WORDS_MAX} words, counted after the numbers are filled in."))
    return out
