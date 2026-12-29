"""MCP server for climate indices and variability over Africa. Tools return paths and short summaries, never grids."""
import functools
import logging
import sys
from datetime import date
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from climate import analysis, jobs, maps, regions
from climate.config import DATA
from climate.report import engine as reports
from climate.report.request import INDICATORS, ReportRequest, resolve as resolve_report

logging.basicConfig(level=logging.INFO, stream=sys.stderr)       # stdout belongs to the MCP protocol
Index = Literal["SPI12", "SPEI12", "CDD", "CDDcal", "TXx", "TXge35", "WSDI", "PRCPTOT", "R95pTOT", "R95p", "Rx5day", "R1mm", "R20mm", "SDII"]

mcp = MCPServer("Africa Climate", instructions=(
    "Climate indices and variability for Africa from daily CHIRPS v3 rainfall, daily AgERA5 maximum and minimum temperature and monthly ERA5 mean temperature (0.25 degree, 1981 onwards, "
    "baseline 1981-2010). Start with list_available. Without end_year, analyses run to the last year on disk. download_data, compute_index, analyze_variability, analyze_drought and analyze_rainy_season start background jobs; "
    "generate_report makes a complete PDF, HTML and Word report. Give make_map the same work name for all maps of one request. They return a job_id at once; poll job_status until the state is 'finished'. Results are for grid cells, countries and "
    "country groups, not districts. Daily CHIRPS timing comes from ERA5, so CDD, Rx5day and R95pTOT are less certain than totals."))


def last_full_year() -> int:
    """Asked at every call, because the server can stay open into a new year."""
    return date.today().year - 1


def tool(fn):
    """Register a tool whose expected errors reach the model as clear messages."""
    @functools.wraps(fn)
    def wrapped(*a, **k):
        try:
            return fn(*a, **k)
        except (ValueError, RuntimeError, OSError) as e:
            raise ToolError(str(e)) from e
    return mcp.tool()(wrapped)


@tool
def list_available() -> dict:
    """List the years on disk, the indices, seasons, country groups and existing result files."""
    return analysis.available() | {"report_indicators": list(INDICATORS), "reports": reports.list_reports()[:10]}


@tool
def download_data(dataset: Literal["chirps", "agera5", "era5_monthly"], start_year: int = 1981, end_year: int | None = None) -> dict:
    """Start or resume a background download for all of Africa: 'chirps' (daily rainfall), 'agera5' (daily Tmax and Tmin) or 'era5_monthly' (monthly mean temperature).
    Years already on disk are skipped. The default end is last year (complete years; its data appear in the course of January, final ERA5 about three months after the month). The full record takes hours; era5_monthly is one small request.
    With the present year as end_year, its finished months are downloaded too. They can be checked, but analyses use complete years only."""
    last = last_full_year()
    end_year = last if end_year is None else end_year
    if end_year > last + 1:
        raise ValueError(f"{end_year} is not published yet. The last full year is {last}; use {last + 1} for the finished months of this year.")
    if not 1981 <= start_year <= end_year:
        raise ValueError(f"Years must satisfy 1981 <= start_year <= end_year <= {last + 1}.")
    DATA.mkdir(parents=True, exist_ok=True)
    return jobs.start("download", dict(dataset=dataset, start_year=start_year, end_year=end_year))


@tool
def check_data(dataset: Literal["chirps", "agera5", "era5_monthly"], start_year: int, end_year: int) -> dict:
    """Check downloaded files for missing years, days or months, gaps over land, impossible values, wrong units and grid changes.
    Reads every file: allow a few seconds per year."""
    return analysis.check(dataset, start_year, end_year)


@tool
def compute_index(indices: list[Index], region: str = "Africa", start_year: int = 1981, end_year: int | None = None,
                  rainfall_year_start: int = 1, wet_months: list[int] | None = None) -> dict:
    """Start computing annual extreme indices for Africa, a country, a group or a box (e.g. 'Kenya', 'sadc', 'sahel', 'bbox:-5,33,5,42' as south,west,north,east).

    SPI12, SPEI12 (drought), CDD (longest dry spell, continuing across 31 December), CDDcal (the same, split at the year end as in the district notebooks), TXx, TXge35, WSDI (heat), PRCPTOT, R95pTOT (% of rain), R95p (mm), Rx5day, R1mm (wet days), R20mm (days of 20 mm or more), SDII (rain per wet day) (rainfall).
    rainfall_year_start: 1 for calendar years; use 7 for southern Africa, where one rainy season spans two calendar years.
    wet_months: count dry spells in these months only, e.g. [11, 12, 1, 2, 3] for Zambia.
    The finished job gives one file per index, with baseline mean, later mean and trend for the region."""
    regions.resolve(region)
    wet_months = analysis.clean_months(wet_months)
    names = sorted(analysis.indices.required_variables(indices))
    end_year = analysis.last_year(names) if end_year is None else end_year
    analysis.need(names, start_year, end_year)
    return jobs.start("compute_index", dict(which=list(indices), region=region, start_year=start_year, end_year=end_year,
                                            rainfall_year_start=rainfall_year_start, wet_months=wet_months))


@tool
def analyze_variability(variable: Literal["rainfall", "tmax", "tmin", "tmean"], region: str = "Africa",
                        season: Literal["annual", "MAM", "JJAS", "OND", "DJF", "FMAM", "ONDJ"] = "annual", start_year: int = 1981,
                        end_year: int | None = None, rainfall_year_start: int = 1,
                        trend_method: Literal["hamed_rao", "original"] = "hamed_rao", trend_start: int | None = None,
                        trend_end: int | None = None) -> dict:
    """Start a variability analysis: baseline mean, year-to-year variability (CV for rainfall, standard deviation for temperature),
    change since the baseline in the mean and (rainfall) in the CV, standardised anomalies, and Sen's slope with a Mann-Kendall test per grid cell and for the region.
    tmax and tmin are means of the daily maximum and minimum (AgERA5); tmean is the mean of all hours (ERA5 monthly means).
    start_year to end_year must include the 1981-2010 baseline; trend_start and trend_end limit the trend to a shorter period.
    DJF and ONDJ are labelled by their January. FMAM, JJAS and ONDJ are the seasons of Ethiopia. 'hamed_rao' corrects the test for autocorrelation; 'original' matches the district notebooks."""
    regions.resolve(region)
    end_year = analysis.last_year([analysis.VARIABLES[variable]]) if end_year is None else end_year
    analysis.need([analysis.VARIABLES[variable]], start_year, end_year)
    return jobs.start("analyze_variability", dict(variable=variable, region=region, season=season, start_year=start_year, end_year=end_year,
                                                  rainfall_year_start=rainfall_year_start, trend_method=trend_method,
                                                  trend_start=trend_start, trend_end=trend_end))


@tool
def analyze_drought(region: str = "Africa", start_year: int = 2011, end_year: int | None = None, scale: Literal[1, 3, 6, 9, 12, 24, 48] = 12,
                    month: int | None = None) -> dict:
    """Start a drought analysis from monthly SPI (calibrated on 1981-2010): share of months in moderate, severe and extreme
    drought, change since the baseline, lowest value and its date, number, longest duration, severity and dates of drought events, the latest SPI, and the share of the area in drought in every month.
    scale: months of rainfall behind each value. 1-3 for short dry periods and soil moisture, 3-6 for crops and seasons, 9-12 (default 12) for a year, 24-48 for rivers, lakes and groundwater.
    Below 12 months, the dry season of each place has no value. month (1-12): also save the SPI at the end of that month in every year, for a map of one year;
    for the rains of July to September use scale=3, month=9. Reports use SPI-12 only."""
    if month is not None and not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12.")
    regions.resolve(region)
    end_year = analysis.last_year(["pr"]) if end_year is None else end_year
    analysis.need(["pr"], 1981, end_year)
    return jobs.start("analyze_drought", dict(region=region, start_year=start_year, end_year=end_year, scale=scale, month=month))


@tool
def analyze_rainy_season(region: str = "Africa", season: Literal["main", "second"] = "main", end_year: int | None = None) -> dict:
    """Start a dry-spell analysis inside the rainy season, with fixed months per region of Africa (for example June-September in the Sahel,
    November-March in southern Africa; 'second' for the second season of East Africa, Ethiopia, the Guinea coast and Central Africa):
    longest dry spell, number of spells of at least 7, 10 and 15 days, share of seasons with 15 dry days in a row, change since 1981-2010 and trend."""
    regions.resolve(region)
    end_year = analysis.last_year(["pr"]) if end_year is None else end_year
    analysis.need(["pr"], 1981, end_year)
    return jobs.start("analyze_rainy_season", dict(region=region, season=season, end_year=end_year))


@tool
def make_map(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, pdf: bool = False,
             style: Literal["standard", "publication"] = "standard", work: str | None = None) -> dict:
    """Draw a PNG map from a result file. For variability files choose variable: mean, mean_recent, std, cv, cv_change, change, change_pct, slope_per_decade or slope_pct_per_decade.
    Index files are averaged over start_year to end_year (default: all years). pdf=True also saves a PDF for print.
    style='publication' (results for all of Africa only) makes a journal-quality page with enlarged island views: 600 dpi PNG, PDF, WebP, caption and metadata. It takes about half a minute.
    work: short name of what the user asked for, such as 'Rainfall trends in Kenya'. Always give it, and use exactly the same text for every map of one request: they are then together in the folder
    outputs/maps/DATE_WORK/, with the date, area and content in every file name. Tell the user the folder."""
    return maps.make_map(path, variable, start_year, end_year, pdf, style, work)


@tool
def generate_report(region: str | None = None, title: str | None = None, question: str | None = None, mode: Literal["analyze", "existing"] = "analyze",
                    results: list[str] | None = None, baseline: list[int] | None = None, comparison: list[int] | None = None, trend_period: list[int] | None = None,
                    seasons: list[str] | None = None, indicators: list[str] | None = None, subject: Literal["rainfall", "temperature", "both"] | None = None, audience: Literal["technical_and_policy", "technical", "policy"] = "technical_and_policy",
                    profile: Literal["brief", "assessment", "technical"] = "assessment", formats: list[Literal["pdf", "html", "docx"]] = ["pdf", "html", "docx"],
                    language: Literal["en"] = "en", allow_partial: bool = True, map_style: Literal["publication"] = "publication", include_annex: bool = True) -> dict:
    """Start a climate report as PDF, offline HTML and editable Word file, with maps, charts, tables, a statistics file and checks. Allow about 5 minutes.
    Everything is in one folder, outputs/reports/DATE_TITLE/, and the files carry the same name. Give a short title that names the work and the area, and tell the user the folder.

    mode 'analyze': give a region ('Africa', a country, a group or a box); missing results are calculated. mode 'existing': give results (files from list_available, or ids of finished jobs) and no region, seasons or indicators.
    indicators: see report_indicators in list_available, e.g. rainfall, rainfall_cv, PRCPTOT, CDD, Rx5day, R95p, SPI12, dry_spells. Without indicators, subject chooses the standard ones: rainfall (default), temperature or both. profile: brief (short), assessment (default) or technical (more indices).
    baseline must be [1981, 2010]; comparison is [2011, last year] and trend_period [1981, last year]. All text and numbers are written by rules from stored results. Use the findings of the finished job as they are:
    do not add numbers, causes or impacts, and say that no person has reviewed the report yet."""
    given = {k: v for k, v in dict(region=region, title=title, question=question, mode=mode, results=results, baseline=baseline, comparison=comparison, trend_period=trend_period, seasons=seasons,
                                   indicators=indicators, subject=subject, audience=audience, profile=profile, formats=formats, language=language, allow_partial=allow_partial, map_style=map_style, include_annex=include_annex).items() if v is not None}
    resolve_report(ReportRequest(**given))              # wrong options are answered at once
    return jobs.start("generate_report", given)


@tool
def validate_report(report_id: str) -> dict:
    """Check a saved report again: unchanged files, every sentence and table against the stored numbers, and the same content in PDF, HTML and Word."""
    return reports.validate(reports.folder_of(report_id))


@tool
def job_status(job_id: str | None = None) -> dict:
    """State, progress and result of a background job. Without job_id, list the ten most recent jobs."""
    return jobs.status(job_id)


@tool
def cancel_job(job_id: str) -> dict:
    """Stop a running background job. Years already downloaded and results already written are kept."""
    return jobs.cancel(job_id)


if __name__ == "__main__":
    mcp.run()
