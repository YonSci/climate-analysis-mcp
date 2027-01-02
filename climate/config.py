"""Project settings. Paths are absolute because an MCP host starts the server from its own folder."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
SHIPPED = Path(__file__).resolve().parent / "shipped"      # only in the installed package: the few reference files that a copy of the repository has in data/
# A copy of the repository keeps data and results in itself. The installed package must not write next to the program, so it uses a folder of the user.
HOME = Path(os.environ.get("CLIMATE_MCP_HOME") or (Path.home() / "climate-analysis-mcp" if SHIPPED.is_dir() else PROJECT))
REFERENCE = HOME / "data"                 # boundaries and country groups
DATA = Path(os.environ.get("CLIMATE_MCP_DATA", HOME / "data"))
OUTPUTS = Path(os.environ.get("CLIMATE_MCP_OUTPUTS", HOME / "outputs"))
BOUNDARIES = REFERENCE / "boundaries"
NOT_MAPPED = ("window_first_month", "window_last_month", "vci_coverage", "days_removed_historical", "days_removed_future", "p_value", "significant", "cv_change_significant", "season_rain", "slope_low", "slope_high", "months_used", "shape", "fit_r", "ongoing", "minimum_month", "longest_event_start", "longest_event_end",
              *(f"level_{n}_{s}" for n in (2, 5, 10, 20, 50) for s in ("low", "high")), *(f"{k}_{s}" for k in ("onset", "cessation", "length") for s in ("p", "significant")))      # in result files, but without a map style
SEASON_MM = 25.0                          # seasonal trends are not tested, nor ratios shown, below this seasonal rainfall
SOIL_MM = 600.0                           # soil moisture is not used below this annual rainfall: ERA5 soil moisture has breaks there on 1 January 2000, 2010 and 2015
ARID_MM = 100.0                           # SPI, SPEI and rainfall CV are not shown below this annual rainfall


def reference(name: str) -> Path:
    """A reference file that comes with the program, such as country_groups.yaml. A file of the user in data/ goes first."""
    own = REFERENCE / name
    return own if own.exists() or not SHIPPED.is_dir() else SHIPPED / name


DEFAULT_BASELINE = (1981, 2010)
LEAST_BASELINE = 30                       # years: SPI, SPEI and percentiles need them


def baseline_years(years=None) -> tuple[int, int]:
    """A checked baseline: [1991, 2020], '1991-2020' or None for the default."""
    if not years:
        return DEFAULT_BASELINE
    try:
        a, b = (int(y) for y in (years.split("-") if isinstance(years, str) else years))
    except (TypeError, ValueError):
        raise ValueError("baseline must be two years, for example [1991, 2020].") from None
    if a < 1981 or b - a + 1 < LEAST_BASELINE:
        raise ValueError(f"The baseline {a}-{b} can not be used: it must begin in 1981 or later and hold at least {LEAST_BASELINE} years.")
    return a, b


# The baseline belongs to the process. Every calculation is a process of its own (jobs.py), so one with another baseline gets it in its
# environment, and its workers inherit it. Nothing changes the baseline of a running process.
BASE = baseline_years(os.environ.get("CLIMATE_MCP_BASELINE"))
BASELINE = (f"{BASE[0]}-01-01", f"{BASE[1]}-12-31")          # calibration and percentile baseline
BASE_TAG = "" if BASE == DEFAULT_BASELINE else f"_base{BASE[0]}-{BASE[1]}"      # in the names of result files, so results with different baselines never replace each other


def with_baseline(years) -> dict:
    """The environment of a process with this baseline."""
    return {**os.environ, "CLIMATE_MCP_BASELINE": "{}-{}".format(*baseline_years(years))}
RES = 0.25                                # degrees, CHIRPS v3 p25 grid
UNITS = {"pr": "mm/day", "tasmax": "degC", "tasmin": "degC", "tas": "degC", "tdew": "degC", "swvl": "m3/m3", "vp": "hPa"}
MONTHLY = ("tas", "tdew", "swvl")                         # variables stored as monthly means; the others are daily

SEASONS = {"MAM": (3, 4, 5), "JJAS": (6, 7, 8, 9), "OND": (10, 11, 12), "DJF": (12, 1, 2),
           "FMAM": (2, 3, 4, 5), "ONDJ": (10, 11, 12, 1)}        # Belg and Bega seasons of Ethiopia


MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")


def season_name(months) -> str:
    """The name of 1 to 11 months in a row, for example [11, 12, 1] = 'November-January'. A usual season keeps its short name."""
    try:
        m = tuple(int(x) for x in months)
    except (TypeError, ValueError):
        raise ValueError("months must be a list of numbers, for example [11, 12, 1].") from None
    if not 1 <= len(m) <= 11 or not all(1 <= x <= 12 for x in m) or any(b != a % 12 + 1 for a, b in zip(m, m[1:])):
        raise ValueError("months must be 1 to 11 months in a row, for example [3, 4, 5] or [11, 12, 1]. For the full year use season='annual'.")
    return next((k for k, v in SEASONS.items() if v == m), MONTH_NAMES[m[0] - 1] + (f"-{MONTH_NAMES[m[-1] - 1]}" if len(m) > 1 else ""))


def season_months(season: str) -> tuple[int, ...]:
    """The months of a season, given by its short name or by the name that season_name makes."""
    if season in SEASONS:
        return SEASONS[season]
    try:
        a, b = (MONTH_NAMES.index(x) for x in (season.split("-") * 2 if "-" not in season else season.split("-")))
    except ValueError:
        raise ValueError(f"Unknown season {season!r}. Use 'annual' or one of {list(SEASONS)}.") from None
    return tuple((a + i) % 12 + 1 for i in range((b - a) % 12 + 1))


def previous_year_months(season: str) -> list[int]:
    """Months of a season that fall in the year before its label: December for DJF, October-December for ONDJ."""
    m = season_months(season)
    return [x for x in m if x > m[-1]]


DISCLAIMER = ("The boundaries and names shown and the designations used on this map do not imply "
              "official endorsement or acceptance by the United Nations.")

# Africa including Cabo Verde, Mauritius and Seychelles: north, west, south, east (CDS order)
AFRICA = (38.0, -26.0, -36.0, 58.0)
TMIN_ABOVE_PCT = 0.01  # a year passes when Tmin is above Tmax in fewer than this share (%) of its land values
MIN_FREE_GB = 5.0      # downloads stop before the disk gets fuller than this


def grid():
    """Cell-centre latitudes (ascending) and longitudes of the CHIRPS 0.25 degree grid over Africa."""
    import numpy as np
    n, w, s, e = AFRICA
    return (np.arange(round((n - s) / RES)) * RES + s + RES / 2, np.arange(round((e - w) / RES)) * RES + w + RES / 2)


def year_file(name: str, year: int) -> Path:
    """Yearly Africa file; name is 'pr' (CHIRPS), 'tasmax' or 'tasmin' (AgERA5), or 'vp' (AgERA5), or 'tas', 'tdew' or 'swvl' (ERA5 monthly means)."""
    return year_dir(name) / f"{name}_{year}.nc"


def year_dir(name: str) -> Path:
    return DATA / "africa" / {"pr": "pr", **dict.fromkeys(MONTHLY, "era5_monthly")}.get(name, f"agera5/{name}")


def current_file(name: str, year: int) -> Path:
    """The finished months of a year that is not complete yet. Kept apart, so the analyses only ever see complete years."""
    return DATA / "africa" / "current" / f"{name}_{year}.nc"


def times(name: str, year: int, months: int = 12):
    """The time steps of a complete yearly file, or of its first months: every day, or the first day of every month."""
    import pandas as pd
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="MS" if name in MONTHLY else "D")
    return t[t.month <= months]


def era5_file(name: str, year: int) -> Path:
    """ERA5 daily statistics: kept apart as a fallback and for comparison, not used by the analysis."""
    return DATA / "africa" / name / f"{name}_{year}.nc"


def patient(do, *a, **k):
    """Tries again for 15 seconds. Windows refuses to open or replace a file while another job, a virus scanner or the search index uses it."""
    import time
    for n in range(60):
        try:
            return do(*a, **k)
        except OSError as e:                        # NetCDF calls a file that is being replaced an "HDF error" (-101), and a damaged one too: that is given up after 3 seconds
            if n == 59 or not (isinstance(e, PermissionError) or e.errno == -101 and n < 12):
                raise
            time.sleep(0.25)


def replace(tmp, final):
    import os
    return os.replace(tmp, final) if Path(final).is_dir() else patient(os.replace, tmp, final)


def open_data(path, array: bool = False):
    """xr.open_dataset or xr.open_dataarray of a file that another job may be writing at this moment."""
    import xarray as xr
    return patient(xr.open_dataarray if array else xr.open_dataset, path)
