"""Long work runs in a separate process, so it outlives a tool-call timeout and the host itself."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import traceback
import uuid

from .config import BASE, OUTPUTS, PROJECT, baseline_years, replace, with_baseline

JOBS = OUTPUTS / "jobs"
STALE = 90      # seconds without a heartbeat


class _Lock:
    """Only one process at a time may register a job, so two calls can not start conflicting work."""
    def __enter__(self):
        self.f = JOBS / ".lock"
        for _ in range(200):
            try:
                os.close(os.open(self.f, os.O_CREAT | os.O_EXCL))
                return self
            except (FileExistsError, PermissionError):
                try:
                    if time.time() - self.f.stat().st_mtime > 30:       # left behind by a stopped process
                        self.f.unlink(missing_ok=True)
                except OSError:
                    pass
                time.sleep(0.05)
        raise RuntimeError("Another job is being registered; try again.")

    def __exit__(self, *a):
        self.f.unlink(missing_ok=True)


def _write(j):
    f = JOBS / f"{j['id']}.json"
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(j, indent=1), encoding="utf-8")
    for _ in range(20):                 # Windows refuses to replace a file that is being read
        try:
            replace(tmp, f)
            return True
        except PermissionError:
            time.sleep(0.05)
    tmp.unlink(missing_ok=True)         # the next heartbeat writes it again
    return False


def _read(job_id) -> dict:
    if not job_id.isalnum() or not (JOBS / f"{job_id}.json").exists():
        raise ValueError(f"Unknown job {job_id!r}. Call job_status without an id to list the jobs.")
    for _ in range(20):
        try:
            j = json.loads((JOBS / f"{job_id}.json").read_text(encoding="utf-8"))
            break
        except (PermissionError, ValueError):
            time.sleep(0.05)
    else:
        raise RuntimeError(f"The status file of job {job_id} can not be read just now; try again.")
    if j["state"] == "running" and time.time() - j["updated"] > STALE:
        j["state"] = "stopped"
        j["error"] = "The process ended unexpectedly. Start the same request again to resume."
    return j


def start(kind: str, args: dict) -> dict:
    JOBS.mkdir(parents=True, exist_ok=True)
    with _Lock():
        return _start(kind, args)


def cancel(job_id: str) -> dict:
    """Stop a running job and its worker processes. Finished years and results stay on disk."""
    j = _read(job_id)
    if j["state"] != "running" or not j.get("pid"):
        raise ValueError(f"Job {job_id} is not running (state: {j['state']}).")
    if os.name == "nt":
        subprocess.run(["taskkill", "/PID", str(j["pid"]), "/T", "/F"], capture_output=True)
    else:
        try:
            if os.getpgid(j["pid"]) == j["pid"]:         # a job leads its own group, with its workers in it
                os.killpg(j["pid"], 15)
            else:                                        # a group shared with other programs must not be stopped
                os.kill(j["pid"], 15)
        except ProcessLookupError:                       # it has just ended
            pass
    time.sleep(0.5)
    j = _read(job_id)
    if j["state"] == "running":
        j.update(state="cancelled", updated=time.time())
        _write(j)
    return status(job_id)


def _start(kind: str, args: dict) -> dict:
    lane = kind if kind == "download" else "compute"     # one heavy calculation at a time: memory is limited
    for f in JOBS.glob("*.json"):
        j = _read(f.stem)
        if j["state"] == "running" and j["lane"] == lane:
            if j["kind"] == kind and j["args"] == args:
                return status(j["id"])
            if lane == "compute" or j["args"].get("dataset") == args.get("dataset"):
                raise ValueError(f"Job {j['id']} ({j['kind']} {j['args']}) is still running; wait for it to finish.")
    j = {"id": uuid.uuid4().hex[:10], "kind": kind, "lane": lane, "args": args, "state": "running", "done": 0, "total": None,
         "started": time.time(), "updated": time.time()}
    _write(j)
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
    with open(JOBS / f"{j['id']}.log", "wb") as log:
        try:
            subprocess.Popen([sys.executable, "-m", "climate.jobs", j["id"]], cwd=PROJECT, env=with_baseline(args.get("baseline")), stdin=subprocess.DEVNULL, stdout=log, stderr=log, **flags)
        except OSError as e:
            j.update(state="failed", error=f"The job could not be started: {e}")
            _write(j)
    return status(j["id"])


def status(job_id: str | None = None) -> dict:
    if not job_id:
        files = sorted(JOBS.glob("*.json"), key=lambda f: f.stat().st_mtime, reverse=True)[:10] if JOBS.exists() else []
        return {"jobs": [{k: v for k, v in status(f.stem).items() if k != "result"} for f in files]}
    j = _read(job_id)
    out = {"job_id": j["id"], "kind": j["kind"], "args": j["args"], "state": j["state"],
           "minutes": round((j["updated"] - j["started"]) / 60, 1)}
    if j["total"]:
        out["progress"] = f"{j['done']} of {j['total']}"
    if j.get("stage") and j["state"] == "running":
        out["stage"] = j["stage"]
    return out | {k: j[k] for k in ("result", "error") if k in j}


CLIMATE = ("compute_index", "analyze_variability", "analyze_drought", "analyze_rainy_season", "analyze_onset", "usual_seasons", "compare_regions", "assess_risk", "analyze_vegetation")
FREE = ("compute_climatology", "compute_anomaly", "compute_trend", "extract_timeseries", "compare_datasets", "analyze_compound_events")          # in fields.py


def about_baseline(end_year=None) -> dict:
    """What a reader of a result must know about a baseline other than the usual one."""
    from . import analysis
    end = end_year or analysis.latest_year() or BASE[1]
    out, n = {"baseline": f"{BASE[0]}-{BASE[1]}"}, end - BASE[1]
    if n < 10:
        out["baseline_note"] = ("No year follows this baseline, so there is no change since the baseline." if n < 1 else
                                f"Only {n} year{'s' * (n > 1)} follow{'s' * (n == 1)} this baseline ({BASE[1] + 1}-{end}). {'Their' if n > 1 else 'Its'} mean shows recent weather and can not show a change of climate; use the trend, or compare_periods with longer periods.")
    return out


def _run(job_id):
    from . import analysis, download
    j = _read(job_id)
    j["pid"] = os.getpid()
    lock, stop = threading.Lock(), threading.Event()

    def beat(**kw):
        with lock:
            j.update(kw, updated=time.time())
            return _write(j)

    def pulse():
        while not stop.wait(15):
            beat()

    beat()                                                  # the process number is known at once, so the job can be cancelled from the start
    threading.Thread(target=pulse, daemon=True).start()
    a = dict(j["args"])
    years = a.get("baseline") if j["kind"] == "generate_report" else a.pop("baseline", None)
    try:
        if baseline_years(years) != BASE:
            raise RuntimeError("The job runs with another baseline than the one asked for.")
        progress = lambda n, total: beat(done=n, total=total)
        if j["kind"] == "download" and a["dataset"] == "cmip6":
            from . import cmip6
            res = cmip6.download(a["model"], progress, a.get("route", "service"))
        elif j["kind"] == "download" and a["dataset"] == "gpcc":
            from . import gpcc
            res = gpcc.download(progress)
        elif j["kind"] == "download" and a["dataset"] in ("areas", "ndvi", "stations"):
            from . import catalogue, stations, vegetation
            res = {"areas": catalogue, "ndvi": vegetation, "stations": stations}[a["dataset"]].download(progress=progress)
        elif j["kind"] == "validate_with_stations":
            from . import stations
            res = stations.validate(progress=progress, **a)
        elif j["kind"] == "analyze_vegetation":
            from . import vegetation
            res = vegetation.analyze(progress=progress, **a)
        elif j["kind"] == "compute_projection":
            from . import projections
            res = projections.compute_projection(progress=progress, **a)
        elif j["kind"] == "download":
            files = download.download(a["dataset"], a["start_year"], a["end_year"], progress)
            res = {"files": len(files), "size_mb": round(sum(f.stat().st_size for f in files) / 1e6), "folders": sorted({str(f.parent) for f in files}),
                   "first": files[0].name, "last": files[-1].name, "next": "Run check_data on these years."}
            if part := {n: p for n in analysis.DATASETS[a["dataset"]] if (p := analysis.part_years(n))}:
                res["part_years"] = part
        elif j["kind"] == "compute_index":
            res = analysis.compute_index(progress=progress, **a)
        elif j["kind"] == "analyze_drought":
            res = analysis.analyze_drought(progress=progress, **a)
        elif j["kind"] == "analyze_rainy_season":
            res = analysis.analyze_rainy_season(progress=progress, **a)
        elif j["kind"] == "usual_seasons":
            from . import usual
            res = usual.usual_seasons(progress=progress, **a)
        elif j["kind"] in ("analyze_return_levels", "analyze_onset", "analyze_month"):
            res = getattr(analysis, j["kind"])(progress=progress, **a)
        elif j["kind"] == "compare_regions":
            from . import compare
            res = compare.compare_regions(progress=progress, **a)
        elif j["kind"] == "compare_periods":
            from . import periods
            res = periods.compare_periods(progress=progress, **a)
        elif j["kind"] in FREE:
            from . import fields
            res = getattr(fields, j["kind"])(progress=progress, **a)
        elif j["kind"] == "assess_risk":
            from . import risk
            res = risk.assess_risk(progress=progress, **a)
        elif j["kind"] == "generate_report":
            from .report import engine
            res = engine.generate(a, lambda text: beat(stage=text))
        elif j["kind"] == "add_interpretation":
            from .report import engine
            res = engine.interpret(a["report_id"], a["paragraphs"], a.get("model"), lambda text: beat(stage=text))
        else:
            res = analysis.analyze(progress=progress, **a)
        if years and j["kind"] in CLIMATE:
            res |= about_baseline(a.get("end_year"))
        stop.set()
        for _ in range(10):
            if beat(state="finished", result=res):
                break
    except BaseException as e:
        stop.set()
        traceback.print_exc()
        beat(state="failed", error=f"{type(e).__name__}: {e}"[:600])


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    _run(sys.argv[1])
