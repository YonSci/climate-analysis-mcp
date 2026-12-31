"""Time and memory of the usual requests for all of Africa, each in a process of its own as in a real job.

    python tests/benchmark_africa.py [name ...]     needs the full record; writes outputs/benchmark/benchmark.json and a table for docs/performance.md

Results go to outputs/benchmark, so nothing stored is used or replaced. Memory is that of the process and all its workers, read four times a second:
"private" is what the request really needs, "in memory" what Windows or Linux held for it at one moment.
"""
import json, os, platform, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import psutil
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from climate import __version__
from climate.config import DATA, OUTPUTS

CASES = {
    "dry spells and 5-day rainfall": "analysis.compute_index(['CDD', 'Rx5day'], 'Africa', 1981, 2025)",
    "SPI-12 for each year": "analysis.compute_index(['SPI12'], 'Africa', 1981, 2025)",
    "rainfall: variability and trend": "analysis.analyze('rainfall', 'Africa', 'annual', 1981, 2025)",
    "maximum temperature: variability and trend": "analysis.analyze('tmax', 'Africa', 'annual', 1981, 2025)",
    "drought events from monthly SPI-12": "analysis.analyze_drought('Africa', 2011, 2025)",
    "climatology 1991-2020, March to May": "fields.compute_climatology('Africa', ['rainfall'], [1991, 2020], 'MAM')",
    "hot and dry months": "fields.analyze_compound_events('Africa')",
}


def run(code, out):
    env = {**os.environ, "CLIMATE_MCP_DATA": str(DATA), "CLIMATE_MCP_OUTPUTS": str(out)}; t = time.time(); real = private = most = 0
    main = f"from climate import analysis, fields\nif __name__ == '__main__': {code}\n"; f = Path(tempfile.mkdtemp()) / "case.py"; f.write_text(main, encoding="utf-8")
    with open(f.with_suffix(".log"), "wb") as log:
        p = subprocess.Popen([sys.executable, str(f)], cwd=ROOT, env={**env, "PYTHONPATH": str(ROOT)}, stdout=log, stderr=log, stdin=subprocess.DEVNULL); q = psutil.Process(p.pid)
        while p.poll() is None:
            a = b = n = 0
            try: tree = [q, *q.children(recursive=True)]
            except psutil.Error: break
            for k in tree:
                try: m = k.memory_info()
                except psutil.Error: continue
                a += m.rss; b += getattr(m, "private", m.rss); n += m.rss > 5e7
            real, private, most = max(real, a), max(private, b), max(most, n); time.sleep(.25)
        p.wait()
    ok = p.returncode == 0; words = f.with_suffix(".log").read_text(encoding="utf-8", errors="replace")[-600:]; shutil.rmtree(f.parent, ignore_errors=True)
    return {"seconds": round(time.time() - t), "private_gb": round(private / 1e9, 2), "in_memory_gb": round(real / 1e9, 2), "processes": most, "ok": ok, **({} if ok else {"message": words})}


if __name__ == "__main__":
    out = OUTPUTS / "benchmark"; f = out / "benchmark.json"; out.mkdir(parents=True, exist_ok=True); all_ = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    for k in sys.argv[1:] or CASES:
        free = round(psutil.virtual_memory().available / 1e9, 1); all_[k] = {**run(CASES[k], out), "free_before_gb": free, "version": __version__, "date": time.strftime("%Y-%m-%d")}
        print(k, all_[k], flush=True); f.write_text(json.dumps(all_, indent=1), encoding="utf-8")
    print(f"\n{platform.system()} {platform.release()}, {psutil.cpu_count(False)} cores, {psutil.virtual_memory().total / 1e9:.0f} GB\n\n| Request for all of Africa | Time | Memory needed | Processes |\n|---|---|---|---|")
    for k, v in all_.items(): print(f"| {k} | {v['seconds'] // 60} min {v['seconds'] % 60:02d} s | {v['private_gb']:.1f} GB | {v['processes']} |" if v["ok"] else f"| {k} | failed | | |")
