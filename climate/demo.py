"""A small data set to try the program without the long downloads: Lesotho, 1981 to 2025.

    python -m climate.demo                      fetches it into the folder demo/ and checks it
    python -m climate.demo make FILE.zip        cuts it from the full data on this computer (for the maintainer)

It holds the same values as the full data: daily rainfall (CHIRPS), daily maximum and minimum temperature (AgERA5) and monthly mean temperature (ERA5), cut to a box around Lesotho.
It has a data folder of its own, so it never mixes with the full data. Only Lesotho can be analysed with it.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

from . import config

URL = "https://github.com/YonSci/climate-analysis-mcp/releases/download/v1.16/climate-demo_Lesotho_1981-2025.zip"
SHA256 = "4f2ee3df7a3de9f5e96269b83e65ed75b4a2ba789ceca4b9803e65725a45954b"
BOX = (-31.25, 26.5, -28.0, 30.0)                 # south, west, north, east: the country and at least one cell around it
YEARS = range(1981, 2026)
VARIABLES = ("pr", "tasmax", "tasmin", "tas")
ABOUT = """Demo data of Climate Analysis MCP: Lesotho, 1981 to 2025, in cells of 0.25 degree. The values are those of the full data, cut to a box.

Rainfall: CHIRPS v3.0 final, daily RNL product, Climate Hazards Center, UC Santa Barbara, doi:10.15780/G2JQ0P.
Maximum and minimum temperature: AgERA5 v2.0, averaged from 0.1 to 0.25 degree, doi:10.24381/cds.6c68c9bb.
Mean temperature: ERA5 monthly means, doi:10.24381/cds.f17050d7.
The temperature files were generated using Copernicus Climate Change Service information (2026), and contain modified information of that service.
Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.

This is an example to try the program, not a climate service for Lesotho.
"""


def folder() -> Path:
    return config.HOME / "demo"


def make(to: Path):
    """Cuts the demo data from the yearly files of the full data."""
    import tempfile
    s, w, n, e = BOX
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(to, "w") as z:
        z.writestr("README.txt", ABOUT)
        for v in VARIABLES:
            for y in YEARS:
                f, part = config.year_file(v, y), Path(tmp) / f"{v}_{y}.nc"
                with config.open_data(f, array=True) as d:
                    d.sel(latitude=slice(s, n), longitude=slice(w, e)).load().to_netcdf(part, encoding={v: {"zlib": True, "complevel": 9, "shuffle": True, "dtype": "float32"}})
                z.write(part, f.relative_to(config.DATA).as_posix())
                part.unlink()
    return hashlib.sha256(Path(to).read_bytes()).hexdigest()


def download() -> dict:
    """Fetches, checks and unpacks the demo data, unless they are there."""
    from .catalogue import _fetch
    d = folder()
    if not (d / "README.txt").exists():
        d.mkdir(parents=True, exist_ok=True)
        z = d / "demo.part.zip"
        _fetch(URL, z)
        if hashlib.sha256(z.read_bytes()).hexdigest() != SHA256:
            z.unlink()
            raise RuntimeError("The demo data arrived damaged and were deleted. Start again.")
        with zipfile.ZipFile(z) as q:
            q.extractall(d, [n for n in q.namelist() if n != "README.txt"])
            q.extract("README.txt", d)              # last: its presence says that everything is there
        z.unlink()
    return {"folder": str(d), "years": f"{YEARS[0]}-{YEARS[-1]}", "region": "Lesotho",
            "use": f"Set the environment variable CLIMATE_MCP_DATA to {d} before the server starts, and CLIMATE_MCP_OUTPUTS to another folder than usual. Then ask, for example: analyse the rainfall trend in Lesotho. Without the variable the program uses the full data again."}


if __name__ == "__main__":
    print(make(Path(sys.argv[2])) if sys.argv[1:2] == ["make"] else json.dumps(download(), indent=1))
