"""Check the installation:  .venv\\Scripts\\python -m climate.doctor

Reports Python, package versions against requirements.txt, folders, disk space, downloaded years, the CDS key (only whether it
is there) and whether the server starts. Ends with exit code 1 if something must be fixed.
"""
from __future__ import annotations

import os
import re
import shutil
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import BOUNDARIES, DATA, MIN_FREE_GB, OUTPUTS, PROJECT, SHIPPED


def packages() -> list[str]:
    """Packages that are missing or have another version than requirements.txt asks for."""
    out = []
    for line in (SHIPPED if SHIPPED.is_dir() else PROJECT).joinpath("requirements.txt").read_text(encoding="utf-8").splitlines():
        m = re.match(r"([A-Za-z0-9_.-]+)(?:\[.*?\])?==(\S+)", line)
        if m:
            try:
                have = version(m[1])
            except PackageNotFoundError:
                have = "not installed"
            if have != m[2]:
                out.append(f"{m[1]}: {have}, expected {m[2]}")
    return out


def shared_packages() -> bool:
    """True if this environment also uses packages from another Python installation."""
    f = Path(sys.prefix) / "pyvenv.cfg"
    return not f.exists() or "include-system-site-packages = true" in f.read_text(encoding="utf-8").lower()


def server_tools() -> int:
    import asyncio
    if SHIPPED.is_dir():
        import climate_analysis_server as server
    else:
        sys.path.insert(0, str(PROJECT))
        import server
    return len(asyncio.run(server.mcp.list_tools()))


def main() -> int:
    failed = 0

    def show(ok, text, fatal=True):
        nonlocal failed
        failed += bool(fatal and not ok)
        print(f"{'ok     ' if ok else 'PROBLEM' if fatal else 'note   '} {text}")

    show(sys.version_info[:2] == (3, 13), f"Python {sys.version.split()[0]} (tested with 3.13)", fatal=False)
    show(not shared_packages(), "own environment, no packages from another Python" if not shared_packages() else "packages from another Python installation are visible")
    bad = packages()
    show(not bad, "package versions as in requirements.txt" if not bad else "; ".join(bad))
    show(all((BOUNDARIES / n).is_file() for n in ("countries.geojson", "undetermined.geojson", "boundary_lines.geojson")), f"country boundaries in {BOUNDARIES}" + (
        "" if (BOUNDARIES / "countries.geojson").is_file() else ": missing, run  python -m climate.boundaries"))
    if not bad:
        from . import analysis
        for d, names in analysis.DATASETS.items():
            for n in names:
                y = analysis._spans(analysis.years_on_disk(n))
                show(bool(y), f"{d} {n}: {', '.join(y) or 'nothing downloaded'}", fatal=False)
        try:
            n = server_tools()
            show(n > 0, f"server loads with {n} tools")
        except Exception as e:
            show(False, f"server does not load: {type(e).__name__}: {e}")
    folder = next(p for p in (DATA, *DATA.parents) if p.exists())
    free = shutil.disk_usage(folder).free / 1e9
    show(free > MIN_FREE_GB, f"{free:.0f} GB free for data (downloads stop below {MIN_FREE_GB:.0f} GB)", fatal=False)
    out = next(p for p in (OUTPUTS, *OUTPUTS.parents) if p.exists())
    show(os.access(out, os.W_OK), f"results are written to {OUTPUTS}")
    key = bool(os.environ.get("CDSAPI_KEY")) or Path(os.environ.get("CDSAPI_RC", Path.home() / ".cdsapirc")).exists()
    show(key, "CDS key found" if key else "no CDS key: needed only to download temperature", fatal=False)
    print("\nEverything needed is in place." if not failed else f"\n{failed} problem(s) to fix.")
    return int(failed > 0)


if __name__ == "__main__":
    sys.exit(main())
