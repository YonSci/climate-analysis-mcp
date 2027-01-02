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

from climate import analysis, areas, catalogue, compare, fields, gis, jobs, knowledge, maps, modules, other_baseline, regions, registry, returns, risk, stations, vegetation
from climate import cmip6, projections
from climate.config import BASE, DATA, baseline_years
from climate.report import engine as reports, facts, interpret
from climate.report.request import INDICATORS, TEMPLATES

logging.basicConfig(level=logging.INFO, stream=sys.stderr)       # stdout belongs to the MCP protocol
Index = Literal[tuple(registry.annual())]                         # from climate/indicators.yaml
Dataset = Literal[tuple(analysis.DATASETS)]
Extreme = Literal[returns.MAXIMA + returns.MINIMA]
Scale = Literal["auto", "fixed", "adaptive"]
SEASON = Literal["annual", "MAM", "JJAS", "OND", "DJF", "FMAM", "ONDJ"]

mcp = MCPServer("Africa Climate", instructions=(
    "Climate indices and variability for Africa from daily CHIRPS v3 rainfall, daily AgERA5 maximum and minimum temperature and monthly ERA5 temperature, humidity and soil moisture (0.25 degree, 1981 onwards, "
    "baseline 1981-2010 unless the user asks for another one, such as [1991, 2020]). Start with list_available; list_indicators names every indicator with its method and says which can be calculated now. Without end_year, analyses run to the last year on disk. download_data, compute_index, analyze_variability, analyze_drought, analyze_rainy_season, analyze_onset and analyze_return_levels start background jobs; "
    "generate_report makes a complete PDF, HTML and Word report. Only when the user asks for an interpretation of a report: call get_report_evidence, write only from its facts and rules, send the text with add_interpretation, and tell the user that this section is AI-assisted and has not been reviewed. Give make_map the same work name for all maps of one request. They return a job_id at once; poll job_status until the state is 'finished'. Results are for grid cells, countries and "
    "country groups, not districts; also river basins and provinces by name (list_areas), boxes, own areas (add_area) and places (point:latitude,longitude, the value of one grid cell). For several regions or a place use compare_regions; for decades or other periods use compare_periods. For free years and months: compute_climatology, compute_anomaly (one year or season against normal) and compute_trend; extract_timeseries gives daily or monthly values as a file. Before explaining an indicator call get_indicator_definition; when asked how reliable something is, call assess_data_confidence; look with query_results whether a result exists already. Daily CHIRPS timing comes from ERA5, so CDD, Rx5day and R95pTOT are less certain than totals."))


def start(kind: str, baseline, args: dict) -> dict:
    """Start a job. A baseline other than the usual one goes with it, and the result files carry its years in their names."""
    years = baseline_years(baseline)
    last = analysis.latest_year()                           # of any variable: a temperature request needs no rainfall
    if last and years[1] > last:
        raise ValueError(f"The baseline {years[0]}-{years[1]} ends after the last complete year on disk, {last}.")
    return jobs.start(kind, args | ({"baseline": list(years)} if years != BASE else {}))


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
    """List the years on disk, the ids of the indices (names: list_indicators), seasons, country groups and existing result files, and the seven modules of the server with their tools and what is not built yet."""
    found = analysis.available(); short = {k: {"tools": m["tools"], "not_or_partly_built": list(m["not_or_partly_built"])} for k, m in modules.overview().items()}; kinds = {}
    for k in found["indices"]:
        kinds.setdefault(registry.get(k).category, []).append(k)
    return found | {"indices": kinds, "modules": short, "report_indicators": list(INDICATORS), "reports": reports.list_reports()[:10]}


@tool
def list_indicators(category: str | None = None) -> dict:
    """List all climate indicators of the registry: id, name, unit, the tool that gives it (compute_index where none is named), and under not_ready those that cannot be calculated with the data on disk.
    With a category (e.g. rainfall_extremes) also the variables, method, parameters, policy for missing data, reference, definition and method version."""
    found = registry.catalogue(category)
    return {"baseline": registry.BASE} | ({"categories": found} if category else found)


@tool
def download_data(dataset: Dataset | Literal["gpcc", "ndvi", "areas", "stations"], start_year: int = 1981, end_year: int | None = None) -> dict:
    """Start or resume a background download for all of Africa: 'chirps' (daily rainfall), 'agera5' (daily Tmax and Tmin), 'era5_monthly' (monthly mean temperature),
    'era5_moisture' (monthly dew point and soil moisture) or 'agera5_humidity' (daily vapour pressure, several hours for the full record).
    'gpcc' is the monthly rain-gauge analysis of Deutscher Wetterdienst for compare_datasets (1 degree, from 1981 to its newest month, about 180 MB; the years asked for do not matter).
    'areas' is the catalogue of river basins and provinces of FAO for list_areas (330 MB once). 'ndvi' is the greenness of the vegetation 1982-2022 for analyze_vegetation (2.7 GB once, 0.2 GB kept). 'stations' are long daily records of weather stations of NOAA for validate_with_stations (about 50 MB of lists, then one small file each). The years do not matter for these three either.
    Years already on disk are skipped. The default end is last year (complete years; its data appear in the course of January, final ERA5 about three months after the month). The full record takes hours; era5_monthly is one small request.
    With the present year as end_year, its finished months are downloaded too. They can be checked, but analyses use complete years only."""
    last = last_full_year()
    end_year = last if end_year is None else end_year
    if end_year > last + 1:
        raise ValueError(f"{end_year} is not published yet. The last full year is {last}; use {last + 1} for the finished months of this year.")
    if not 1981 <= start_year <= end_year:
        raise ValueError(f"Years must satisfy 1981 <= start_year <= end_year <= {last + 1}.")
    DATA.mkdir(parents=True, exist_ok=True)
    if dataset in ("gpcc", "ndvi", "areas", "stations"):
        return jobs.start("download", {"dataset": dataset})
    return jobs.start("download", dict(dataset=dataset, start_year=start_year, end_year=end_year))


@tool
def check_data(dataset: Dataset, start_year: int, end_year: int) -> dict:
    """Check downloaded files for missing years, days or months, gaps over land, impossible values, wrong units and grid changes.
    Reads every file: allow a few seconds per year."""
    return analysis.check(dataset, start_year, end_year)


@tool
def compute_index(indices: list[Index], region: str = "Africa", start_year: int = 1981, end_year: int | None = None,
                  rainfall_year_start: int = 1, wet_months: list[int] | None = None, baseline: list[int] | None = None) -> dict:
    """Start computing annual extreme indices for Africa, a country, a group or a box (e.g. 'Kenya', 'sadc', 'sahel', 'bbox:-5,33,5,42' as south,west,north,east).

    Common ones: SPI12, SPEI12 (drought), PRCPTOT, Rx1day, Rx5day, R95p, R99p, R10mm, R20mm, SDII (rainfall), CDD (longest dry spell, continuing across 31 December), CWD, DSF, WSF (spells),
    TXx, TNn, TX90p, TN90p, WSDI, CSDI, HWN, HWF, HWD, HWI (heat and cold; HW = heatwaves), DTR, GDD, PET, WB, AI (water balance), HDM (hot and dry months). list_indicators explains all of them.
    CDDcal is CDD split at the year end, as in the district notebooks. HIx, HIge41, WBx and HHD (humid heat for people) need the dataset agera5_humidity.
    So do the THI indices of heat stress of livestock: THI72 (moderate, cattle and sheep), THI78 (high, sheep), THI79 (high, dairy cattle, goats, pigs), THI81 (poultry), THI82 (beef cattle), THI84, THI85, THI89 (extreme), THIx, THI79L (longest run), THI79I (mean excess). Never use the indices for people for animals. The limits are general ones for a species; native breeds stand more, and in humid places the days are probably too many, because the daily mean is estimated from Tmax and Tmin.
    rainfall_year_start: 1 for calendar years; use 7 for southern Africa, where one rainy season spans two calendar years.
    wet_months: count dry spells in these months only, e.g. [11, 12, 1, 2, 3] for Zambia.
    baseline: reference years of percentiles, SPI and SPEI, and of the baseline mean; default [1981, 2010], at least 30 years, for example [1991, 2020]. Only when the user asks for it.
    The finished job gives one file per index, with baseline mean, later mean and trend for the region."""
    regions.resolve(region)
    wet_months = analysis.clean_months(wet_months)
    names = sorted(analysis.indices.required_variables(indices))
    end_year = analysis.last_year(names) if end_year is None else end_year
    analysis.need(names, start_year, end_year)
    return start("compute_index", baseline, dict(which=list(indices), region=region, start_year=start_year, end_year=end_year,
                                            rainfall_year_start=rainfall_year_start, wet_months=wet_months))


@tool
def list_areas(kind: Literal["basin", "province"] = "basin", inside: str | None = None, search: str | None = None) -> dict:
    """Names of ready-made areas for the region of any analysis, map or report, with their size: the 25 large river basins of Africa ('basin:Niger'), the sub-basins of one of them (inside='Nile'),
    or the provinces, the first administrative level, of a country (kind='province', inside='Kenya', used as 'province:Kenya/Turkana'). search finds a part of a name. There are no districts.
    Areas smaller than a few grid cells show the climate of their surroundings: pass the caution on. Needs download_data with dataset='areas' once."""
    return catalogue.list_areas(kind, inside, search)


@tool
def add_area(path: str, name: str | None = None, split_by: str | None = None, values: list[str] | None = None, layer: str | None = None, overwrite: bool = False) -> dict:
    """Read an outline from a file on this computer (GeoJSON, KML, KMZ, GeoPackage, .shp, or a .zip with a Shapefile) and save it as an own area, for example a river basin.
    Afterwards 'area:NAME' works as region in every analysis, map and report. All shapes of the file are joined into one area. split_by = a column of the file makes one area for each of its values
    (for example each sub-basin, at most 50; values chooses some of them). The answer lists the columns and warns when an area is small compared with the 0.25 degree grid."""
    return areas.add_area(path, name, split_by, values, layer, overwrite)


@tool
def compare_regions(region_list: list[str], indicators: list[str] | None = None, season: Literal["annual", "MAM", "JJAS", "OND", "DJF", "FMAM", "ONDJ"] = "annual",
                    start_year: int = 1981, end_year: int | None = None, work: str | None = None, baseline: list[int] | None = None) -> dict:
    """Profile one place or compare up to 20 regions in one request. A region is a country, a group, 'basin:NAME' or 'province:COUNTRY/NAME' (see list_areas), 'bbox:south,west,north,east', 'area:NAME' (see add_area) or a place 'point:latitude,longitude'.
    indicators: rainfall, tmax, tmin, tmean (for the season) and annual indices such as Rx5day, CDD, TXge35. Default: rainfall, tmax, tmin, Rx5day, CDD, TXge35.
    Gives for each region the baseline mean, the later mean, the change and the trend with its interval and test, the values of every year, the year by month, and a chart, in the folder outputs/profiles/DATE_WORK/.
    The value of a place is that of its grid cell (about 28 km), not of a station: say so. baseline: default [1981, 2010], see compute_index. work: short name of the request. Starts a job."""
    ask = other_baseline.call(baseline, "climate.compare", "plan", list(region_list), indicators, season, start_year, end_year)
    return start("compare_regions", baseline, dict(region_list=list(region_list), indicators=ask["indicators"], season=season, start_year=start_year, end_year=ask["end_year"], work=work))


@tool
def compare_periods(region: str = "Africa", indicators: list[str] | None = None, periods: list[list[int]] | None = None, reference: list[int] | None = None,
                    season: Literal["annual", "MAM", "JJAS", "OND", "DJF", "FMAM", "ONDJ"] = "annual", end_year: int | None = None, maps: bool = True, work: str | None = None, baseline: list[int] | None = None) -> dict:
    """Compare free periods or decades with a reference period, for one region or place. periods: up to 9 pairs of years of at least 5 years, e.g. [[1981, 1995], [2011, 2025]]; they may overlap. Without periods: the decades 1981-1990, 1991-2000 and so on.
    reference: any period of at least 10 years, default [1981, 2010]. indicators: as in compare_regions, default rainfall. Gives the mean of each period, the difference and its size against the usual spread of single years, a chart of all years, and
    (maps=true) one sheet of up to 6 maps with one colour key. Starts a job; the files are in outputs/periods/DATE_WORK/. The differences are not tested: do not call them significant or a trend, and say when a period is short.
    baseline changes the calibration of percentiles, SPI and SPEI only, not the reference; leave it out unless the user asks for it."""
    ask = other_baseline.call(baseline, "climate.periods", "plan", region, indicators, periods, reference, season, end_year)
    return start("compare_periods", baseline, dict(region=region, indicators=ask["indicators"], periods=[list(p) for p in ask["periods"]], reference=list(ask["reference"]), season=season, end_year=ask["end_year"], maps=maps, work=work))


@tool
def get_indicator_definition(indicator: str) -> dict:
    """Definition, formula, units, input data, reference and limitations of one indicator, e.g. 'SPI12', 'CDD', 'rainfall' or 'season_onset'. Use it to explain a result; do not explain an indicator from memory."""
    return knowledge.definition(indicator)


@tool
def get_dataset_metadata(dataset: Dataset) -> dict:
    """Source, version, grid, processing, known problems and checks of one data set, and which years are on this computer."""
    return knowledge.dataset(dataset)


@tool
def assess_data_confidence(region: str, indicator: str = "rainfall", season: SEASON = "annual", months: list[int] | None = None) -> dict:
    """How far the data support statements on an indicator in a region: six questions (files, product, rain gauges, second data set, size of the region, stations), each graded by fixed rules, and medium or low as a whole.
    It is never high, because nothing was compared with national stations. The grade is about the data, not about one result. Can take half a minute."""
    return knowledge.confidence(region, indicator, season, months)


@tool
def query_results(text: str | None = None, region: str | None = None, indicator: str | None = None, kind: str | None = None, limit: int = 20, result: str | None = None) -> dict:
    """Search the stored result files, newest first, before calculating something again. text: words that must appear (indicator, season, years, folder). kind: folder such as indices, variability, trend or drought.
    result: the id or path of one file; gives its area mean, lowest and highest cell of each variable, origin, settings, checksum, and whether the input data have changed since. Changes nothing."""
    return knowledge.result(result) if result else knowledge.results(text, region, indicator, kind, limit)


@tool
def compute_climatology(region: str = "Africa", indicators: list[str] | None = None, period: list[int] | None = None, season: SEASON = "annual", months: list[int] | None = None) -> dict:
    """Start a climatology over free years (period, at least 10 years, default [1981, 2010]) and a season or months in a row, e.g. months=[11, 12, 1]: mean, year-to-year spread, CV, usual low and high year, the year by month, and a map file.
    indicators: rainfall, tmax, tmin, tmean, or yearly indices such as Rx5day (full year only). Below 30 years it is not a climatological normal: say so."""
    fields.plan_climatology(region, indicators, period, season, months)
    return start("compute_climatology", None, dict(region=region, indicators=indicators, period=period, season=season, months=months))


@tool
def compute_anomaly(region: str, year: int, indicators: list[str] | None = None, reference: list[int] | None = None, season: SEASON = "annual", months: list[int] | None = None) -> dict:
    """Start the comparison of one year, season or month (months=[5]) with the mean of a reference period (at least 10 years, default [1981, 2010]): difference, percent, standard deviations, rank among all years, and a file for maps (anomaly, anomaly_pct, anomaly_sd).
    indicators as in compute_climatology. A season over the year end carries the year of its January. For finished months of the present year use analyze_month."""
    fields.plan_anomaly(region, year, indicators, reference, season, months)
    return start("compute_anomaly", None, dict(region=region, year=year, indicators=indicators, reference=reference, season=season, months=months))


@tool
def compute_trend(region: str = "Africa", indicators: list[str] | None = None, start_year: int = 1981, end_year: int | None = None, season: SEASON = "annual", months: list[int] | None = None,
                  trend_method: Literal["hamed_rao", "original"] = "hamed_rao") -> dict:
    """Start a trend test over free years (at least 10) and a season or months in a row, for rainfall, temperature or yearly indices: Sen's slope with 95 % limits, Mann-Kendall test, share of the area with a significant trend, later start years, and a file for maps (slope_per_decade).
    The baseline need not be inside the years. Below 30 years say that natural swings can make or hide such a trend. For the full analysis with CV and change since the baseline use analyze_variability."""
    fields.plan_trend(region, indicators, start_year, end_year, season, months)
    return start("compute_trend", None, dict(region=region, indicators=indicators, start_year=start_year, end_year=end_year, season=season, months=months, trend_method=trend_method))


@tool
def extract_timeseries(region_list: list[str], indicators: list[str] | None = None, frequency: Literal["daily", "monthly"] = "monthly", start_year: int = 1981, end_year: int | None = None, work: str | None = None) -> dict:
    """Start writing a CSV file with the daily or monthly mean of up to 20 regions or places: a country, a group, 'bbox:south,west,north,east', 'area:NAME' (own polygon or river basin, see add_area) or 'point:latitude,longitude'.
    indicators: rainfall, tmax, tmin (daily or monthly) and tmean (monthly). Yearly and seasonal values come from compare_regions. The value of a place is that of its grid cell, not of a station."""
    fields.plan_series(region_list, indicators, frequency, start_year, end_year)
    return start("extract_timeseries", None, dict(region_list=list(region_list), indicators=indicators, frequency=frequency, start_year=start_year, end_year=end_year, work=work))


@tool
def compare_datasets(region: str = "Africa", indicator: Literal["rainfall", "tmean"] = "rainfall", season: SEASON = "annual", months: list[int] | None = None, start_year: int = 1981, end_year: int | None = None) -> dict:
    """Start a comparison of two data sets: rainfall of CHIRPS with the gauge-only GPCC (cells of 1 degree; needs the GPCC file on this computer), or mean temperature of ERA5 with AgERA5. Gives means, trends, correlation of the years, typical difference,
    the share of land with rain gauges, and a file for maps (difference, difference_pct, correlation). Agreement does not show that either is right."""
    fields.plan(region, [indicator], season, months)
    if indicator == "rainfall" and not fields.gpcc_file().exists():
        fields.pair("rainfall", "annual")
    return start("compare_datasets", None, dict(region=region, indicator=indicator, season=season, months=months, start_year=start_year, end_year=end_year))


@tool
def analyze_compound_events(region: str = "Africa", event: Literal["hot_dry", "hot_wet"] = "hot_dry", scale: Literal[1, 3, 6, 12] = 3, end_year: int | None = None, baseline: list[int] | None = None) -> dict:
    """Start an analysis of months that are hot and dry (or hot and wet) at the same place: maximum temperature in the hottest tenth of the same calendar month of the baseline, and an SPI over `scale` months of -1 or lower (+1 or higher).
    Gives the share of months before and after the end of the baseline, each part alone, what chance alone would give, and a file for maps. Warming alone makes such months more frequent: say which part changed. HDM in compute_index counts them per year with other limits."""
    other_baseline.call(baseline, "climate.fields", "plan_compound", region, event, scale, end_year)
    return start("analyze_compound_events", baseline, dict(region=region, event=event, scale=scale, end_year=end_year))


@tool
def list_risk_domains() -> dict:
    """The domains of assess_risk (agriculture, water, floods, health, food security, infrastructure): the climate hazards that are calculated, the exposure and vulnerability data the user must supply, and what is still missing for a risk assessment."""
    return risk.catalogue()


@tool
def assess_risk(domain: Literal[tuple(risk.domains())], region_list: list[str], data: str | None = None, combine: bool = False, start_year: int = 1981, end_year: int | None = None, work: str | None = None, baseline: list[int] | None = None) -> dict:
    """Climate risk evidence for a domain and up to 20 regions, with hazard, exposure, vulnerability and risk kept apart. Starts a job; the files are in outputs/risk/DATE_WORK/.
    Without data: the hazard only (how often and how strongly the years after the baseline, 2010, were extreme for each place), and an empty form for exposure and vulnerability. Never call this a risk.
    data: name of a CSV file of the user in data/exposure/ with component, place, indicator, value, unit, year, source, higher_means. Never invent or estimate such figures yourself; only the user supplies them, with their source.
    combine=true, only when the user asks for it and gives both parts for at least five regions: a relative ranking with the range of ranks under other choices. Say that it orders these regions only and is neither a probability nor a loss."""
    ask = other_baseline.call(baseline, "climate.risk", "plan", domain, list(region_list), data, combine, start_year, end_year)
    return start("assess_risk", baseline, dict(domain=domain, region_list=list(region_list), data=data, combine_parts=combine, start_year=start_year, end_year=ask["end_year"], work=work))


@tool
def analyze_variability(variable: Literal[tuple(analysis.VARIABLES)], region: str = "Africa",
                        season: Literal["annual", "MAM", "JJAS", "OND", "DJF", "FMAM", "ONDJ"] = "annual", start_year: int = 1981,
                        end_year: int | None = None, rainfall_year_start: int = 1,
                        trend_method: Literal["hamed_rao", "original"] = "hamed_rao", trend_start: int | None = None,
                        trend_end: int | None = None, baseline: list[int] | None = None) -> dict:
    """Start a variability analysis: baseline mean, year-to-year variability (CV for rainfall, standard deviation for temperature),
    change since the baseline in the mean and (rainfall) in the CV, standardised anomalies, and Sen's slope with a Mann-Kendall test per grid cell and for the region.
    tmax and tmin are means of the daily maximum and minimum (AgERA5); tmean is the mean of all hours (ERA5 monthly means).
    humidity (relative, %), vpd (vapour pressure deficit, hPa) and soil_moisture (0-1 m, % of the volume) need the dataset era5_moisture. Soil moisture is left out below 600 mm of rain a year, where ERA5 has breaks in 2000, 2010 and 2015.
    start_year to end_year must include the baseline (default [1981, 2010], see compute_index); trend_start and trend_end limit the trend to a shorter period.
    DJF and ONDJ are labelled by their January. FMAM, JJAS and ONDJ are the seasons of Ethiopia. 'hamed_rao' corrects the test for autocorrelation; 'original' matches the district notebooks."""
    regions.resolve(region)
    end_year = analysis.last_year(analysis.inputs(analysis.VARIABLES[variable])) if end_year is None else end_year
    analysis.need(analysis.inputs(analysis.VARIABLES[variable]) + (["pr"] if variable == "soil_moisture" else []), start_year, end_year)
    return start("analyze_variability", baseline, dict(variable=variable, region=region, season=season, start_year=start_year, end_year=end_year,
                                                  rainfall_year_start=rainfall_year_start, trend_method=trend_method,
                                                  trend_start=trend_start, trend_end=trend_end))


@tool
def analyze_drought(region: str = "Africa", start_year: int | None = None, end_year: int | None = None, scale: Literal[1, 3, 6, 9, 12, 24, 48] = 12,
                    month: int | None = None, index: Literal["SPI", "SPEI", "SSMI"] = "SPI", pet: Literal["hargreaves", "penman_monteith"] = "hargreaves", baseline: list[int] | None = None) -> dict:
    """Start a drought analysis from monthly SPI (calibrated on the baseline, default [1981, 2010], see compute_index): share of months in moderate, severe and extreme
    drought, change since the baseline, lowest value and its date, number, longest duration, severity and dates of drought events, the latest SPI, and the share of the area in drought in every month.
    scale: months of rainfall behind each value. 1-3 for short dry periods and soil moisture, 3-6 for crops and seasons, 9-12 (default 12) for a year, 24-48 for rivers, lakes and groundwater.
    Below 12 months, the dry season of each place has no value. month (1-12): also save the SPI at the end of that month in every year, for a map of one year;
    for the rains of July to September use scale=3, month=9. Default start_year: the year after the baseline.
    index: SPI (rain only, default), SPEI (rain minus potential evapotranspiration, so warming counts) or SSMI (soil moisture; needs era5_moisture, also gives percentiles, and leaves out land below 600 mm of rain a year). Reports use SPI-12 only.
    pet, for SPEI only: hargreaves (temperature only, default) or penman_monteith (FAO-56 with humidity, estimated radiation and a fixed wind; needs agera5_humidity). Running both shows how much a result depends on the formula."""
    if month is not None and not 1 <= month <= 12:
        raise ValueError("month must be between 1 and 12.")
    regions.resolve(region)
    names = analysis.drought_inputs(index, pet)
    end_year = analysis.last_year(names) if end_year is None else end_year
    analysis.need(names, 1981, end_year)
    return start("analyze_drought", baseline, dict(region=region, start_year=start_year or baseline_years(baseline)[1] + 1, end_year=end_year, scale=scale, month=month, index=index, **({} if pet == "hargreaves" else {"pet": pet})))


@tool
def analyze_rainy_season(region: str = "Africa", season: Literal["main", "second"] = "main", end_year: int | None = None, baseline: list[int] | None = None) -> dict:
    """Start a dry-spell analysis inside the rainy season, with fixed months per region of Africa (for example June-September in the Sahel,
    November-March in southern Africa; 'second' for the second season of East Africa, Ethiopia, the Guinea coast and Central Africa):
    longest dry spell, number of spells of at least 7, 10 and 15 days, share of seasons with 15 dry days in a row, change since the baseline (default [1981, 2010], see compute_index) and trend."""
    regions.resolve(region)
    end_year = analysis.last_year(["pr"]) if end_year is None else end_year
    analysis.need(["pr"], 1981, end_year)
    return start("analyze_rainy_season", baseline, dict(region=region, season=season, end_year=end_year))


@tool
def analyze_onset(region: str = "Africa", season: Literal["main", "second"] = "main", dates: Literal["yearly", "usual"] = "yearly", end_year: int | None = None, baseline: list[int] | None = None, windows: Literal["fixed", "usual"] = "fixed") -> dict:
    """Start an analysis of the start, end and length of the rainy season in every cell, false starts and years without onset, with the change since the baseline (default [1981, 2010]; it needs 10 later years) and trends.
    Rain-based rules, the same everywhere: 20 mm in 3 days and no 10 dry days in the next 30; the end comes when a soil store of 100 mm is empty. They are not the dates of a crop or a national service.
    dates='usual' gives instead the normal season of the average year, found from the rain itself without fixed months: one or two seasons per cell, their start, end, length and share of the rain. Use it for "when does the rainy season normally start"; season and end_year do not apply.
    windows, for yearly dates: 'fixed' searches in the same months for a whole region (national and regional calendars; season='main' is the first season of the year). 'usual' searches around the season that the mean year of each cell shows, which suits countries with several rainfall regimes, such as Ethiopia; there 'main' is the season with more rain in the cell."""
    regions.resolve(region)
    if dates == "usual":
        a, b = baseline_years(baseline)
        analysis.need(["pr"], a, b)
        return start("usual_seasons", baseline, dict(region=region))
    end_year = analysis.last_year(["pr"]) if end_year is None else end_year
    analysis.need(["pr"], 1981, end_year)
    return start("analyze_onset", baseline, dict(region=region, season=season, end_year=end_year) | ({"windows": windows} if windows != "fixed" else {}))


@tool
def analyze_vegetation(region: str = "Africa", start_year: int = 2011, end_year: int = vegetation.LAST, year: int | None = None, vci_reference: list[int] | None = None) -> dict:
    """Start an analysis of vegetation and forage conditions from satellite greenness (NDVI, 1982-2022, half-monthly data made monthly): mean of the growing season of each place, its change between 1982-2010 and start_year..end_year,
    its trend with a test, the Vegetation Condition Index (VCI) of one year (default end_year), and the share of growing-season months with poor vegetation (VCI below 35). Gives a file for maps and a table of all years.
    vci_reference: first and last of at least 20 years, whose lowest and highest values make 0 and 100 of the VCI (default [1982, 2022]); use the same ones for results that are to be compared.
    NDVI is greenness, not the amount or quality of forage, and the record ends in 2022: never describe present pastures with it. Needs download_data with dataset='ndvi' once. It has no free baseline."""
    vegetation.plan(region, start_year, end_year, year, vci_reference)
    return jobs.start("analyze_vegetation", dict(region=region, start_year=start_year, end_year=end_year, year=year, vci_reference=vci_reference))


@tool
def analyze_projection(model: Literal[tuple(cmip6.MODELS)], indicators: list[str] | None = None) -> dict:
    """Start the projected change for 2041-2070 under SSP5-8.5 against 1981-2010 of the same CMIP6 model (NASA NEX-GDDP-CMIP6, all of Africa). indicators: rainfall, tmax, tmin and annual indices of rainfall, Tmax and Tmin; default a set of 11.
    Needs the daily files of the model (21 GB or more), which are fetched only from the command line; the answer says so if they are missing. Gives a map file for each indicator, with mean_historical, mean_future and change, and a list of every temperature above 56.7 degC with the decision to keep or remove it.
    One model and one run: never call the result the expected future of a place, and pass the notes on. SSP5-8.5 is a scenario with very high emissions, not a forecast. The change is not tested."""
    which, _ = projections.plan(model, indicators)
    return jobs.start("compute_projection", dict(model=model, indicators=which))


@tool
def validate_with_stations(variable: Literal["rainfall", "tmax", "tmin", "onset"] = "rainfall", region: str = "Africa", start_year: int = 1981, end_year: int | None = None, file: str | None = None, work: str | None = None) -> dict:
    """Start a comparison of the grid data with weather stations: bias, mean absolute error, RMSE and correlation of monthly rainfall, daily Tmax or Tmin, wet days found and missed, or the yearly dates of onset and end of the rainy season. Gives a table with one row for each station and medians for Africa and each climate zone.
    file: a CSV of the user with the columns station, latitude, longitude, date (2015-04-30) and pr (mm), tasmax or tasmin (degC), if possible elevation (m). Without a file, stations of NOAA (GHCN-Daily), after download_data with dataset='stations'.
    Always pass on 'independence': CHIRPS is made with rain gauges, so its comparison with them is no independent proof. A station is one place, a grid value the mean of about 28 km."""
    _, _, end_year = stations.plan(variable, region, start_year, end_year, file)
    return jobs.start("validate_with_stations", dict(variable=variable, region=region, start_year=start_year, end_year=end_year, file=file, work=work))


@tool
def analyze_return_levels(index: Extreme, region: str = "Africa", start_year: int = 1981, end_year: int | None = None, year: int | None = None, adjust_trend: bool | None = None) -> dict:
    """Start an extreme-value analysis of a yearly maximum or minimum: levels with return periods of 2, 5, 10, 20 and 50 years with 90 % limits.
    year: also map the return period of that year's value, e.g. how rare the wettest day of 2019 was. adjust_trend moves all years to the climate of the last year first (default: temperature yes, rainfall no).
    Not design rainfall: CHIRPS smooths heavy rain in space."""
    regions.resolve(region)
    names = sorted(analysis.indices.required_variables([index]))
    end_year = analysis.last_year(names) if end_year is None else end_year
    analysis.need(names, start_year, end_year)
    return jobs.start("analyze_return_levels", dict(index=index, region=region, start_year=start_year, end_year=end_year, year=year, adjust_trend=adjust_trend))


@tool
def analyze_month(month: str | None = None, region: str = "Africa", baseline: list[int] | None = None) -> dict:
    """Start a comparison of one month (YYYY-MM, default the last on disk) with the baseline (default [1981, 2010], see compute_index): rainfall total, difference, percent of normal, rank, SPI-1 and SPI-3, and mean temperature if ERA5 has the month.
    Finished months of the present year work after download_data with that year. generate_report with template 'bulletin' makes a report of it."""
    regions.resolve(region)
    return start("analyze_month", baseline, dict(month=month, region=region))


@tool
def make_map(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, pdf: bool = False,
             style: Literal["standard", "publication"] = "standard", work: str | None = None, scale: Scale = "auto") -> dict:
    """Draw a PNG map from a result file. For variability files choose variable: mean, mean_recent, std, cv, cv_change, change, change_pct, slope_per_decade or slope_pct_per_decade.
    Index files are averaged over start_year to end_year (default: all years). pdf=True also saves a PDF for print.
    style='publication' makes a journal-quality page for Africa (with enlarged island views), a country, a group, a box or an own area: 600 dpi PNG, PDF, WebP, caption and metadata. It takes about half a minute.
    scale: 'fixed' keeps the standard classes, so maps can be compared; 'adaptive' makes classes for this map; 'auto' is fixed unless fewer than four classes would show. The answer says which was used.
    work: short name of what the user asked for, such as 'Rainfall trends in Kenya'. Always give it, and use exactly the same text for every map of one request: they are then together in the folder
    outputs/maps/DATE_WORK/, with the date, area and content in every file name. Tell the user the folder."""
    return maps.make_map(path, variable, start_year, end_year, pdf, style, work, scale)


@tool
def make_map_panels(path: str | None = None, variable: str | None = None, periods: list[list[int]] | None = None, panels: list[dict] | None = None, title: str | None = None,
                    work: str | None = None, scale: Scale = "auto", pdf: bool = False) -> dict:
    """Draw 2 to 6 maps on one sheet with the same frame and one colour key, so equal colours mean equal values. For an index file give path and periods, e.g. [[1981, 1995], [1996, 2010], [2011, 2025]].
    Or give panels, a list of {path, variable, start_year, end_year, label}, for example the rainfall trend of four seasons. All maps need the same region, quantity and unit. work: as in make_map."""
    from climate import panels as sheets
    return sheets.make_panels(path, variable, periods, panels, title, work, scale, pdf)


@tool
def export_gis(path: str, variable: str | None = None, start_year: int | None = None, end_year: int | None = None, formats: list[Literal["cog", "tiles", "stac", "geojson"]] = ["cog", "stac"], work: str | None = None) -> dict:
    """Export one variable of a result file for GIS or a web map: 'cog' (Cloud Optimized GeoTIFF, EPSG:4326, values not changed), 'tiles' (coloured PNG tiles, XYZ, zoom 0-6, with a legend file), 'geojson' (each cell as a square with its value, for small regions) and 'stac' (a STAC item with the metadata).
    A yearly file gives one band for each year; with start_year or end_year it gives the mean. The files hold no borders."""
    return gis.export(path, variable, start_year, end_year, tuple(formats), work)


@tool
def generate_report(region: str | None = None, title: str | None = None, question: str | None = None, mode: Literal["analyze", "existing"] = "analyze",
                    results: list[str] | None = None, baseline: list[int] | None = None, comparison: list[int] | None = None, trend_period: list[int] | None = None,
                    seasons: list[str] | None = None, indicators: list[str] | None = None, subject: Literal["rainfall", "temperature", "both"] | None = None, audience: Literal["technical_and_policy", "technical", "policy"] = "technical_and_policy",
                    profile: Literal["brief", "assessment", "technical"] = "assessment", formats: list[Literal["pdf", "html", "docx"]] = ["pdf", "html", "docx"],
                    template: Literal[tuple(TEMPLATES)] | None = None, month: str | None = None, period: list[int] | None = None, reference: list[int] | None = None, dates: list[str] | None = None, exposure: str | None = None, language: Literal["en"] = "en", allow_partial: bool = True, map_style: Literal["publication"] = "publication", include_annex: bool = True) -> dict:
    """Start a climate report as PDF, offline HTML and editable Word file, with maps, charts, tables, a statistics file and checks. Allow about 5 minutes.
    Everything is in one folder, outputs/reports/DATE_TITLE/, and the files carry the same name. Give a short title that names the work and the area, and tell the user the folder.

    mode 'analyze': give a region ('Africa', a country, a group or a box); missing results are calculated. mode 'existing': give results (files from list_available, or ids of finished jobs) and no region, seasons or indicators.
    indicators: see report_indicators in list_available, e.g. rainfall, rainfall_cv, PRCPTOT, CDD, Rx5day, R95p, SPI12, dry_spells. Without indicators, subject chooses the standard ones: rainfall (default), temperature or both. profile: brief (short), assessment (default) or technical (more indices).
    template: a domain report that sets indicators, seasons, title and question: climatology, trend, rainfall_variability, temperature, drought, agricultural, hydroclimate, extremes, country_profile (one country),
    risk_evidence (hazards; exposure = name of a CSV file in data/exposure/ with place, indicator, value, unit, year, source) or bulletin (one month, month = 'YYYY-MM', default the last on disk);
    livestock (heat stress of farm animals by species) or climate_change (tested changes of rainfall, temperature and extremes over the whole record).
    Four templates only describe and test nothing. Choose them when the user asks about short or special periods, and never call their differences climate change:
    climate_normals (means of the baseline), recent_conditions (1 to 9 years after the baseline, period = [2021, 2025], e.g. with baseline [1991, 2020]),
    period_comparison (any two periods: period and reference) and event (dates = ['2024-04-20', '2024-05-10'], 1 to 366 days).
    A state 'blocked' means that no report was made; the folder keeps the reasons. baseline: default [1981, 2010]; another one needs 30 years, must begin before 1985 and leave 10 later years, for example [1984, 2013]. comparison is always the years after the baseline and trend_period all years from its first. All text and numbers are written by rules from stored results. Use the findings of the finished job as they are:
    do not add numbers, causes or impacts, and say that no person has reviewed the report yet. A section that connects the results, written by you and labelled as AI-assisted, can be added with
    get_report_evidence and add_interpretation, only if the user asks for it."""
    given = {k: v for k, v in dict(region=region, title=title, question=question, mode=mode, results=results, baseline=baseline, comparison=comparison, trend_period=trend_period, seasons=seasons,
                                   indicators=indicators, subject=subject, template=template, month=month, period=period, reference=reference, dates=dates, exposure=exposure, audience=audience, profile=profile, formats=formats, language=language, allow_partial=allow_partial, map_style=map_style, include_annex=include_annex).items() if v is not None}
    given.pop("baseline", None)
    more = {} if baseline_years(baseline) == BASE else {"baseline": list(baseline_years(baseline))}
    other_baseline.call(baseline, "climate.report.request", "check", given | more)              # wrong options are answered at once
    return start("generate_report", baseline, given)


@tool
def validate_report(report_id: str) -> dict:
    """Check a saved report again: unchanged files, every sentence and table against the stored numbers, and the same content in PDF, HTML and Word.
    Also gives the clearance stages: data quality, calculation, evidence, publication checks, scientific review and authorisation. The last two are recorded by persons on the command line (python -m climate.report review / authorise), never by an assistant."""
    return reports.validate(reports.folder_of(report_id))


@tool
def get_report_evidence(report_id: str, topics: list[str] | None = None) -> dict:
    """Read the stored results of a saved report as a short list of facts: id, label, value as the report prints it, p, interval, status and coverage, with the limits that the report states and the rules for writing about them.
    Without topics, the results that the text of the report uses. topics selects others by indicator, place or season, e.g. ['rainfall', 'Kenya']. Describe a result only as its status allows. Changes nothing."""
    return facts.view(reports.folder_of(report_id), topics)


@tool
def add_interpretation(report_id: str, paragraphs: list[list[str]], model: str | None = None) -> dict:
    """Add the section "Synthesis (AI-assisted)" to a copy of a saved report. Only when the user asked for an interpretation; call get_report_evidence first and follow its rules.
    paragraphs: 1 to 5 lists of sentences. Never write a number: a gap such as {rainfall.annual.all.trend} is filled in by the program. model: your name as a model; it is printed in the report.
    If a sentence breaks a rule, the state is 'rejected', nothing is written, and problems says what to change; correct it and send all paragraphs again. Otherwise a job starts (about 2 minutes): poll job_status.
    The result is a new report with its own folder; the original is not changed. Tell the user that the section is AI-assisted and that no person has reviewed it."""
    interpret.model_name(model)
    saved = facts.Saved(reports.folder_of(report_id))
    if problems := interpret.validate(paragraphs, saved, facts.register(saved)):
        return {"state": "rejected", "problems": problems[:30], "note": "Nothing was written. Correct these sentences and send all paragraphs again."}
    return jobs.start("add_interpretation", {"report_id": report_id, "paragraphs": paragraphs, "model": model})


@tool
def job_status(job_id: str | None = None) -> dict:
    """State, progress and result of a background job. Without job_id, list the ten most recent jobs."""
    return jobs.status(job_id)


@tool
def cancel_job(job_id: str) -> dict:
    """Stop a running background job. Years already downloaded and results already written are kept."""
    return jobs.cancel(job_id)


def main():
    """Without arguments the server talks to the program that started it. With --http it waits for connections of this computer only."""
    import argparse
    p = argparse.ArgumentParser(description="MCP server of the Africa climate tools")
    p.add_argument("--http", nargs="?", type=int, const=8000, metavar="PORT", help="Streamable HTTP at http://127.0.0.1:PORT/mcp (default port 8000), for programs on this computer. There is no login, so it can not be opened to a network.")
    port = p.parse_args().http
    if port is None:
        mcp.run()
    else:
        mcp.run("streamable-http", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
