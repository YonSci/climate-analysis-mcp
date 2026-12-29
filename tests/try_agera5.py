"""One-year AgERA5 trial: logs queue, processing and transfer time and size. python tests/try_agera5.py tasmax 2020"""
import logging, sys, time
from pathlib import Path
import cdsapi
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from climate.config import AFRICA, DATA
name, year = sys.argv[1], int(sys.argv[2])
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stderr)
out = DATA / "raw" / "agera5_test" / f"{name}_{year}.zip"
t = time.time()
r = cdsapi.Client(progress=False).retrieve("sis-agrometeorological-indicators", {
    "variable": ["2m_temperature"], "statistic": ["24_hour_maximum" if name == "tasmax" else "24_hour_minimum"],
    "year": [str(year)], "month": [f"{m:02d}" for m in range(1, 13)], "day": [f"{d:02d}" for d in range(1, 32)],
    "version": "2_0", "area": list(AFRICA)})
t1 = time.time(); logging.info("READY after %.0f s, size %.0f MB", t1 - t, r.content_length / 1e6)
r.download(str(out)); logging.info("DOWNLOADED in %.0f s: %s", time.time() - t1, out)
