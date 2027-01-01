"""Reports from the command line.

    python -m climate.report make request.json
    python -m climate.report make --region Kenya --profile brief
    python -m climate.report check REPORT_ID
    python -m climate.report make --region Kenya --template drought
    python -m climate.report make --region Kenya --template bulletin --month 2026-11
    python -m climate.report make --region Kenya --template recent_conditions --baseline 1991 2020 --period 2021 2025
    python -m climate.report make --region Kenya --template event --dates 2024-04-20 2024-05-10
    python -m climate.report review REPORT_ID --reviewer "Name" --role "Climatologist" --decision approve --note "What was reviewed"
    python -m climate.report review REPORT_ID ... --ai-section-read     (for a report with the section "Synthesis (AI-assisted)")
    python -m climate.report authorise REPORT_ID --by "Name" --role "Head of unit"
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    from ..config import BASE, baseline_years, with_baseline
    from . import engine
    a = argparse.ArgumentParser(prog="python -m climate.report", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="what", required=True)
    m = s.add_parser("make", help="make a report")
    m.add_argument("request", nargs="?", help="JSON file with the options")
    m.add_argument("--region")
    m.add_argument("--title")
    from .request import TEMPLATES
    m.add_argument("--template", choices=list(TEMPLATES))
    m.add_argument("--month", help="bulletin: YYYY-MM")
    m.add_argument("--period", nargs=2, type=int, metavar=("FIRST", "LAST"), help="recent_conditions, period_comparison: the years described")
    m.add_argument("--reference", nargs=2, type=int, metavar=("FIRST", "LAST"), help="period_comparison: the years to compare with")
    m.add_argument("--dates", nargs=2, metavar=("FIRST", "LAST"), help="event: first and last day, YYYY-MM-DD")
    m.add_argument("--exposure", help="risk_evidence: name of data/exposure/NAME.csv")
    m.add_argument("--profile", choices=["brief", "assessment", "technical"])
    m.add_argument("--indicators", nargs="+")
    m.add_argument("--subject", choices=["rainfall", "temperature", "both"])
    m.add_argument("--baseline", nargs=2, type=int, metavar=("FIRST", "LAST"), help="reference period, default 1981 2010")
    m.add_argument("--seasons", nargs="+")
    m.add_argument("--formats", nargs="+")
    m.add_argument("--results", nargs="+", help="existing result files or job ids; nothing is calculated")
    s.add_parser("check", help="check a saved report again").add_argument("id")
    v = s.add_parser("review", help="record the review of a person")
    v.add_argument("id")
    v.add_argument("--reviewer", required=True)
    v.add_argument("--role", default="")
    v.add_argument("--decision", choices=["approve", "changes"], required=True)
    v.add_argument("--note", default="")
    v.add_argument("--ai-section-read", action="store_true", help="I have read the section written by a language model (needed to approve a report that has one)")
    z = s.add_parser("authorise", help="a second person releases a reviewed report as an approved revision")
    z.add_argument("id")
    z.add_argument("--by", required=True)
    z.add_argument("--role", required=True)
    z.add_argument("--note", default="")
    a = a.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    try:
        if a.what == "make":
            req = json.loads(Path(a.request).read_text(encoding="utf-8")) if a.request else {}
            req |= {k: v for k in ("baseline", "region", "title", "profile", "template", "month", "period", "reference", "dates", "exposure", "indicators", "subject", "seasons", "formats", "results") if (v := getattr(a, k)) is not None}
            if a.results:
                req["mode"] = "existing"
            if baseline_years(req.get("baseline")) != BASE:          # the baseline belongs to the process
                sys.exit(subprocess.run([sys.executable, "-m", "climate.report", *sys.argv[1:]], env=with_baseline(req.get("baseline"))).returncode)
            x = engine.generate(req, lambda t: print("..", t))
        elif a.what == "check":
            x = engine.validate(engine.folder_of(a.id))
        elif a.what == "authorise":
            from .clearance import authorise
            x = authorise(engine.folder_of(a.id), a.by, a.role, a.note)
        else:
            x = engine.record_review(engine.folder_of(a.id), a.reviewer, a.note, a.decision, a.role, a.ai_section_read)
    except ValueError as e:
        sys.exit(f"Not possible: {e}")
    print(json.dumps(x, indent=1, ensure_ascii=False))
    sys.exit(x["state"] == "blocked" or x.get("passed") is False)


if __name__ == "__main__":
    main()
