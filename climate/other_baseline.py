"""Runs a function in a process of its own with another baseline.

The baseline belongs to the process (config.BASE). Long work already has its own process (jobs.py). Maps, exports and checks of a request run
inside the server, so for a result with another baseline they are done here: then every title, key and caption names the right years.
"""
from __future__ import annotations

import functools
import importlib
import json
import subprocess
import sys

from . import config


def baseline_of(path) -> tuple[int, int] | None:
    """The baseline a result file was made with; None if the file can not be read or does not say."""
    try:
        with config.open_data(path) as f:
            text = json.loads(f.attrs.get("settings", "{}")).get("baseline")
        return config.baseline_years(text) if text else None
    except (OSError, ValueError, TypeError):
        return None


def call(baseline, module: str, function: str, *a, **k):
    """module.function(*a, **k) with this baseline: here if it is the baseline of this process, else in a new one. Arguments and answer are plain JSON values."""
    years = config.baseline_years(baseline)
    if years == config.BASE:
        return getattr(importlib.import_module(module), function)(*a, **k)
    flags = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {}
    env = config.with_baseline(years) | {"CLIMATE_MCP_DATA": str(config.DATA), "CLIMATE_MCP_OUTPUTS": str(config.OUTPUTS), "PYTHONIOENCODING": "utf-8"}
    q = subprocess.run([sys.executable, "-m", "climate.other_baseline"], input=json.dumps([module, function, a, k]), cwd=config.PROJECT, env=env, capture_output=True, encoding="utf-8", timeout=900, **flags)
    lines = q.stdout.strip().splitlines()
    try:
        x = json.loads(lines[-1])
    except (IndexError, ValueError):
        raise RuntimeError(f"The process with the baseline {years[0]}-{years[1]} ended unexpectedly: {q.stderr.strip()[-300:]}") from None
    if "refused" in x:
        raise ValueError(x["refused"])
    return x["answer"]


def follows_file(fn):
    """For a function whose first argument is a result file: work with the baseline of that file."""
    @functools.wraps(fn)
    def wrapped(path, *a, **k):
        years = baseline_of(path)
        return call(years, fn.__module__, fn.__name__, str(path), *a, **k) if years and years != config.BASE else fn(path, *a, **k)
    return wrapped


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8")
    module, function, a, k = json.loads(sys.stdin.read())
    out, sys.stdout = sys.stdout, sys.stderr            # nothing else may stand in the answer
    try:
        x = {"answer": getattr(importlib.import_module(module), function)(*a, **k)}
    except ValueError as e:
        x = {"refused": str(e)}
    print(json.dumps(x, default=str), file=out)
