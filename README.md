# Climate Analysis MCP

**Climate intelligence and scientific evidence for Africa, through your AI assistant.**

[![Tests](https://github.com/YonSci/climate-analysis-mcp/actions/workflows/tests.yml/badge.svg)](https://github.com/YonSci/climate-analysis-mcp/actions/workflows/tests.yml)
[![Version](https://img.shields.io/badge/version-1.17-1b5e8c)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.13-1b5e8c)](requirements.txt)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-3f8f8a)](LICENSE)
[![Checks](https://img.shields.io/badge/checks-documented-3f8f8a)](docs/validation.md)

An open-source server for the [Model Context Protocol](https://modelcontextprotocol.io) (MCP). It connects an assistant such as Claude to climate data, tested methods, maps and reports for all of Africa. You ask in plain language; the program calculates on your own computer and returns numbers, maps and documents with their sources.

| 39 | 71 | 17 | 55 | 0.25° | 1981 to now |
|:---:|:---:|:---:|:---:|:---:|:---:|
| tools | indicators in the registry | report templates | countries and territories | grid, about 28 km | climate record |

> *"How has June-September rainfall in the Sahel changed since 1981? Make a map."*
> *"Analyse drought in Zambia for 2011-2025: how often, how long and how severe?"*
> *"Make a rainfall and drought report for Kenya as PDF and Word."*

**[Documentation website](https://yonsci.github.io/climate-analysis-mcp/)** · [Install](#install) · [First questions](#first-questions) · [Example report (PDF)](docs/examples/2026-12-30_Rainfall-and-drought-in-Kenya_interpreted.pdf) · [User guide](USER_GUIDE.md) · [Indicators](docs/indicators.md)

## Gallery

Every map was made by the program itself, from the full record.

| Rainfall trend, 1981-2025 | Mean temperature trend, 1981-2025 |
|---|---|
| ![Map of Africa: trend in annual rainfall per decade](docs/images/annual-rainfall-trend_1981-2025.webp) | ![Map of Africa: trend in mean temperature per decade](docs/images/mean-temperature-trend_1981-2025.webp) |
| **Change in drought months, 2011-2025** | **Longest dry spell in the rainy season, 2011-2025** |
| ![Map of Africa: change in the share of months with SPEI-12 of -1 or lower](docs/images/change-in-drought-months_2011-2025.webp) | ![Map of Africa: longest dry spell in the main rainy season](docs/images/longest-dry-spell-rainy-season_2011-2025.webp) |
| **Usual start of the rainy season** | **How well gauges support the rainfall data** |
| ![Map of Africa: month in which the main rainy season usually starts](docs/images/usual-start-of-the-rainy-season_1981-2010.webp) | ![Map of Africa: support of annual rainfall by rain gauges and a second data set](docs/images/support-of-the-rainfall-data_1981-2025.webp) |

*Read the maps of rainfall and drought together with the last one: where the support is weak, as in the Congo Basin, the size of a change is not established (see [Limits](#limits)).*

**Contents:** [What it does](#what-it-does) · [Why use it](#why-use-it) · [How it works](#how-it-works) · [How it is built](#how-it-is-built) · [Install](#install) · [Connect](#connect-it-to-an-assistant) · [First questions](#first-questions) · [The thirty-nine tools](#the-thirty-nine-tools) · [Quality](#quality-and-checks) · [Limits](#limits) · [Data and terms](#data-and-terms)

## What it does

| Subject | Results |
|---|---|
| **Variability and trends** | Rainfall, maximum, minimum and mean temperature, for the year or a season: mean, year-to-year variability, change since 1981-2010, trend per decade with its significance |
| **Drought** | Monthly SPI, SPEI (which also counts evaporation) or soil-moisture index over 1 to 48 months: share of months and of the area in drought, number, length and severity of drought events, time to recover, lowest value and its date |
| **Heavy rain** | Wettest day and five days (Rx1day, Rx5day), rain on very and extremely wet days (R95p, R99p), days with 10 or 20 mm or more, rain per wet day |
| **Rare events** | Levels reached once in 2 to 50 years, with their 90 % limits, and how rare one year was |
| **Rainy season** | Start, end and length in every place, false starts, seasons without a start, and their trends |
| **Dry spells** | Longest dry spell of the year (CDD), and dry spells of 7, 10 and 15 days inside the main and second rainy season of each region |
| **Heat and cold** | Hottest and coldest days and nights, warm and cold days and nights by percentile, heatwaves (number, days, length, intensity), tropical nights; heat index and wet-bulb temperature with an extra download |
| **Livestock** | Days of moderate, high and extreme heat stress for cattle, goats, sheep, pigs and poultry, each with its own limit of the temperature-humidity index; longest run and intensity |
| **Vegetation** | Greenness of the growing season from satellites (NDVI, 1982-2022), its trend, and months with poor vegetation by the Vegetation Condition Index; with an extra download |
| **Farming and water** | Potential evapotranspiration, water balance, aridity, growing degree days, hot and dry months; soil moisture and humidity with an extra download |
| **One month** | Rainfall and temperature of the latest or any month compared with normal |
| **Maps** | PNG and PDF maps, and a print style with caption and alt text, for Africa, a country, a group, a box or your own area; up to six maps on one sheet with one colour key |
| **Comparison** | Up to 20 countries, areas or places in one request: tables, yearly values and a chart of the year by month for each |
| **GIS files** | GeoTIFF (cloud optimized), web map tiles and STAC metadata |
| **Reports** | Seventeen kinds, such as climate change assessment, normals, recent conditions, one event, drought over several timescales, farming, livestock, country profile and monthly bulletin: a complete report as PDF, offline HTML and editable Word file, with maps, charts, tables, a statistics file and a record of its checks |

**Where:** all of Africa, 54 countries and Western Sahara, country groups (such as SADC, ECOWAS, IGAD, the Sahel), 25 large river basins with nearly 600 sub-basins and the provinces of each country by name, any box of latitude and longitude, your own outline (GeoJSON, KML or Shapefile), or one place by its coordinates. **Grid:** 0.25 degrees, about 28 km. **Reference period:** 1981-2010. There are no district results.

## Why use it

- **No programming.** A question replaces the usual chain of downloading, cutting, calculating, testing and mapping.
- **Numbers are calculated, not guessed.** The assistant receives its figures from the data on your disk. The text of a report is written by fixed rules. Only if you ask for it, a language model adds one labelled section: the program inserts and checks its numbers, and its reasoning is left for a person to review.
- **One method everywhere.** Every country is treated with the same data, reference period and tests, so results can be compared.
- **Honest about uncertainty.** Trends are corrected for autocorrelation and for testing many cells at once. Dry areas where an index has no meaning are left out and marked, not filled.
- **Traceable.** Every result file states its data, years, settings, versions and date. A report links each sentence to its numbers.
- **Private and free to run.** Data and results stay on your computer. The program is open source.
- **Continues after an interruption.** Downloads skip what is there, and unchanged results are used again.

**For whom:** climate and hydrology services, researchers and students, analysts in agriculture, water and disaster risk, and anyone who prepares climate briefings on African countries.

## How it works

```mermaid
flowchart LR
    U[You ask a question] --> A[AI assistant]
    A <-->|MCP over stdio| S[server.py<br/>39 tools]
    S --> J[Background job]
    D[(Yearly data files<br/>CHIRPS, AgERA5, ERA5)] --> Q[Data checks]
    Q --> C[Calculation<br/>indices, trends, drought]
    J --> C
    C --> R[(Result files<br/>NetCDF, CSV)]
    R --> M[Maps]
    R --> P[Reports]
    R -->|short summary and file paths| S
```

1. **You ask.** The assistant picks a tool and its options: the variable, region, season and years.
2. **The server checks the request.** Wrong regions, years or missing data are answered at once with a clear message.
3. **The work runs in the background.** The assistant gets a job number and asks for the state until the job is finished.
4. **The data are checked first.** Files with missing days, gaps, wrong units or impossible values are refused.
5. **The calculation runs on every grid cell**, and countries and groups get area-weighted averages.
6. **Files are saved** in `outputs/`. The assistant receives only a short summary and the file paths, never the large data.
7. **Maps and reports** are made from the stored results. All files of one request are in one folder with the date and the name of the work.

## How it is built

### Technology

The program is written in **Python 3.13**. It has no database and no web server: data and results are files on your computer.

| Part | Technology | Used for |
|---|---|---|
| **AI connection** | Model Context Protocol (MCP) Python SDK 2.4, stdio transport, or HTTP on the same computer | The thirty-nine tools an assistant can call |
| **Checked input** | Pydantic | Options of a report request; wrong values are refused |
| **Gridded data** | xarray, NumPy, pandas, NetCDF-4 (netCDF4, h5netcdf) | Daily fields, yearly files and results |
| **Data download** | Requests, Rasterio (CHIRPS GeoTIFF files), cdsapi (Copernicus Climate Data Store) | Resumable downloads |
| **Climate science** | xclim, SciPy, pymannkendall; own code for monthly SPI, rainy-season dry spells and grid trends | Indices, drought and trend tests |
| **Geography** | GeoPandas, Shapely, PyProj | Countries, area weights, map projection |
| **Maps and charts** | Matplotlib, Pillow, Source Sans 3 | PNG, PDF, SVG and WebP |
| **Reports** | Jinja2 and HTML/CSS; Edge or Chrome without a window for PDF; python-docx for Word; pypdf, pypdfium2 and lxml to check the files | PDF, HTML and Word editions |
| **Background work** | Python subprocesses and process pools, psutil | Long jobs in parallel, within the free memory |
| **Settings** | YAML, JSON | Country groups, references, job and report records |
| **Tests** | pytest, GitHub Actions | Automated tests on Windows and Linux |

Exact versions are in `requirements.txt` and `requirements.lock`. The AI model is not part of the program: any assistant that supports MCP brings its own.

### Structure

The project has seven modules; see [docs/architecture.md](docs/architecture.md). Each tool and file belongs to one of them.

| File | Purpose |
|---|---|
| `server.py` | MCP server: the thirty-nine tools and their descriptions |
| `climate/download.py`, `boundaries.py` | Resumable downloads of climate data and UN boundaries |
| `climate/quality.py` | File checks; calculations refuse data that did not pass |
| `climate/indices.py`, `variability.py` | Indices, trends and tests; also usable from a notebook |
| `climate/drought.py`, `rainy_season.py` | Monthly SPI over 1 to 48 months and drought events; dry spells inside the rainy season |
| `climate/indicators.yaml`, `registry.py`, `methods.py` | The registry: name, unit, method, parameters, reference and map classes of every indicator, and the calculations it names |
| `climate/onset.py`, `returns.py` | Start and end of the rainy season; return levels |
| `climate/analysis.py`, `jobs.py` | Africa-wide runs, regional summaries, result records; background jobs |
| `climate/regions.py`, `catalogue.py`, `data/country_groups.yaml` | Countries, groups and boxes; river basins and provinces by name |
| `climate/vegetation.py` | Greenness of the vegetation and its condition |
| `climate/maps.py`, `publication.py`, `mapstyle.py`, `captions.py`, `names.py` | Standard and print maps, captions, file names |
| `climate/panels.py`, `gis.py` | Sheets of several maps; GIS files |
| `climate/report/` | Reports: request, evidence, text, figures, three formats, checks |
| `climate/doctor.py` | Checks the installation |
| `tests/` | Automated tests, and separate recalculations (`audit_*.py`) |

**Main methods.** Trends: Sen's slope with the Mann-Kendall test, Hamed-Rao correction and a 10 % false discovery rate (Benjamini-Hochberg). SPI: gamma distribution. SPEI: Hargreaves evapotranspiration, or FAO-56 Penman-Monteith on request, and a log-logistic distribution. Details and reasons are in [docs/methods.md](docs/methods.md).

## Install

You need Python 3.13, git, about 1 GB for the program and up to 6.5 GB for the data. It is developed on Windows. In PowerShell:

    git clone https://github.com/YonSci/climate-analysis-mcp.git
    cd climate-analysis-mcp
    py -3.13 -m venv .venv
    .venv\Scripts\python -m pip install -r requirements.lock
    .venv\Scripts\python -m climate.boundaries      # UN boundaries, a few seconds, no account
    .venv\Scripts\python -m climate.doctor          # says what is missing, if anything

On Linux or macOS use `python3.13 -m venv .venv`, `.venv/bin/python` and `requirements.txt` (the lock file was made on Windows). See the [test runs](https://github.com/YonSci/climate-analysis-mcp/actions) for Linux; macOS has not been tried.

**Then download the data once.** You can stop and run a command again; finished years are skipped.

    .venv\Scripts\python -m climate.download chirps 1981 2025         # rainfall, 1.7 GB, no account; took about 6 hours here
    .venv\Scripts\python -m climate.download agera5 1981 2025         # maximum and minimum temperature, 4.8 GB
    .venv\Scripts\python -m climate.download era5_monthly 1981 2025   # mean temperature, one small request
    .venv\Scripts\python -m climate.gpcc                              # rain gauges for comparison, 180 MB, no account
    .venv\Scripts\python -m climate.catalogue                         # river basins and provinces by name, 330 MB, no account
    .venv\Scripts\python -m climate.vegetation                        # greenness of the vegetation 1982-2022, 2.7 GB, no account

Rainfall is enough for rainfall trends, SPI, dry spells, heavy rain and reports. Temperature needs a free account of the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu): accept the licence of each dataset there and put your own key in `.cdsapirc` in your home folder. Never put a key in this folder. PDF reports need Edge or Chrome.

**To try it without the long downloads:** `python -m climate.demo` fetches a small real data set of one country, Lesotho 1981-2025, into a folder of its own and says how to use it.

**Two other ways** for people who do not want to change the code:

- **As a package**, in an environment of its own: `pip install git+https://github.com/YonSci/climate-analysis-mcp.git`. The command `climate-analysis-mcp` starts the server. Data and results are then in `climate-analysis-mcp` in your home folder; `CLIMATE_MCP_HOME` sets another one.
- **In a container** (Docker): the three commands are at the top of the [Dockerfile](Dockerfile). Data and results stay in the volume `climate`. The program opens no network port.

GitHub builds and starts both for every change, on Linux and with made-up or no climate data. Full calculations were not run in the container.

## Connect it to an assistant

**Claude Code**, in PowerShell from the project folder:

    claude mcp add --scope user climate -- "$PWD\.venv\Scripts\python.exe" "$PWD\server.py"

If `claude` is not recognized, only the VS Code extension is installed. Its own copy works too:
`%USERPROFILE%\.vscode\extensions\anthropic.claude-code-<version>-win32-x64\resources\native-binary\claude.exe`

**Claude Desktop:** Settings, Developer, Edit Config, with your own folder:

    {"mcpServers": {"climate": {"command": "C:\\path\\climate-analysis-mcp\\.venv\\Scripts\\python.exe", "args": ["C:\\path\\climate-analysis-mcp\\server.py"]}}}

Other programs that start local MCP servers over stdio should work the same way; they have not been tried. For a program on the same computer that connects over HTTP, run `python server.py --http` and use `http://127.0.0.1:8000/mcp`. There is no login, so no other computer can connect. `CLIMATE_MCP_DATA` and `CLIMATE_MCP_OUTPUTS` set other folders for data and results.

The server runs on your own computer and has no login. Do not open it to the internet as it is.

## First questions

Start a new conversation and begin with "Using the climate tools":

- "... list what data is available."
- "... what is the trend in annual maximum temperature in Kenya, in °C per decade?"
- "... map the longest dry spells inside the main rainy season in Malawi."
- "... compare SPI-12 and SPEI-12 for Ethiopia."
- "... map the 3-month SPI of July to September 2025 for West Africa."
- "... when does the rainy season start in Senegal, and has this changed?"
- "... compare the heatwaves of 1981-1995, 1996-2010 and 2011-2025 in Kenya on one sheet."
- "... make a climate bulletin for Ethiopia for the last month."
- "... make a brief report for West Africa as a Word file."

The [user guide](USER_GUIDE.md) explains everything in plain steps, with more examples and how to read the maps.

## The thirty-nine tools

They are ordered by the seven modules of the project. [docs/architecture.md](docs/architecture.md) shows what each module covers, and what is only partly built or missing.

### 01 Data integration and management

| Tool | Purpose |
|---|---|
| `list_available` | Data on disk, indices, seasons, country groups and results |
| `download_data` | Download or continue a dataset |
| `get_dataset_metadata` | Origin, version, years and licence of a data set |

### 02 Data quality and scientific validation

| Tool | Purpose |
|---|---|
| `check_data` | Look for missing days, gaps, impossible values and wrong units |
| `compare_datasets` | CHIRPS against GPCC rainfall, with a map of how well gauges and GPCC support each cell, or ERA5 against AgERA5 temperature |
| `validate_with_stations` | Rainfall, temperature and season dates against weather stations of NOAA or your own file: bias, errors and correlation |
| `assess_data_confidence` | How far the data can be trusted for a region and an indicator, with the reasons |

### 03 Climate analysis engine

| Tool | Purpose |
|---|---|
| `list_indicators` | Every indicator with its method, and whether it can be calculated now |
| `get_indicator_definition` | Formula, unit and limits of an indicator |
| `compute_index` | Yearly climate indices |
| `analyze_variability` | Mean, variability, change and trend of rainfall or temperature |
| `compute_climatology` | Mean, spread and usual range of free years and months, also seasons such as November to January |
| `compute_anomaly` | One year compared with free reference years |
| `compute_trend` | Trend of free years and months, with a check of later start years |
| `compare_periods` | Decades or free periods against a reference period, with a table, a chart of the years and one sheet of maps |
| `extract_timeseries` | Daily or monthly values of countries, areas or points as a table (CSV) |
| `analyze_return_levels` | How strong events are that come once in 2 to 50 years |
| `analyze_compound_events` | Months that are hot and dry, or hot and wet, at the same time |
| `analyze_projection` | Change for 2041-2070 (SSP5-8.5) in one CMIP6 model, if its daily files are on the computer |

### 04 Drought and agroclimate intelligence

| Tool | Purpose |
|---|---|
| `analyze_drought` | Frequency, length and severity of droughts; SPEI with the Hargreaves or the Penman-Monteith formula |
| `analyze_rainy_season` | Dry spells inside the rainy season |
| `analyze_onset` | Start, end and length of the rainy season in every year, searched in fixed months or around the season of each place, or the usual season of the average year |
| `analyze_vegetation` | Greenness of the growing season, its change and trend, and the condition of the vegetation in one year |

### 05 Spatial intelligence and cartography

| Tool | Purpose |
|---|---|
| `list_areas` | Names and sizes of river basins, sub-basins and provinces |
| `add_area` | Read an own outline from GeoJSON, KML, GeoPackage or Shapefile |
| `compare_regions` | Profile of one place, or a comparison of up to 20 regions, with tables and charts |
| `make_map` | Map of a result |
| `make_map_panels` | Two to six maps on one sheet with one colour key |
| `export_gis` | GeoTIFF (cloud-optimised), GeoJSON, web map tiles and STAC metadata |

### 06 Scientific evidence and reporting

| Tool | Purpose |
|---|---|
| `generate_report` | Complete report as PDF, HTML and Word |
| `validate_report` | Check a saved report again |
| `get_report_evidence` | The stored results of a report as a short list of facts |
| `add_interpretation` | Add a section written by the assistant, labelled as AI-assisted, to a copy of a report |
| `query_results` | Search earlier results, and check whether one still fits its input data |

### 07 Operational monitoring and decision support

| Tool | Purpose |
|---|---|
| `analyze_month` | One month compared with normal |
| `list_risk_domains`, `assess_risk` | Hazard, exposure and vulnerability for seven domains, kept apart; a relative ranking only on request and with your data. See [docs/risk.md](docs/risk.md) |
| `job_status`, `cancel_job` | Follow or stop a background job |

## Quality and checks

- **Automated tests** (more than 200) cover the calculations, data checks, maps, reports and a real MCP client. They run on made-up data, so nobody needs the download to run them: `.venv\Scripts\python -m pytest tests`. [docs/testing.md](docs/testing.md) lists what each test shows, and [docs/performance.md](docs/performance.md) the time and memory for all of Africa.
- **Separate recalculation:** scripts that share no calculation code with the program repeat drought events and dry spells at 11 places, the SPI over 1 to 48 months at 8 places, temperature at 9 places, and the main numbers of a report.
- **Comparison with other data:** rainfall trends were compared with GPCC rain-gauge data; see [docs/validation.md](docs/validation.md), also for where the two disagree.
- **Pictures are tested too:** maps of made-up data are compared with stored reference pictures, so a moved, missing or recoloured part is found.
- **Reports check themselves:** every number in the text and tables is compared with the stored results, and PDF, HTML and Word with each other. A report with a serious fault is not made.

## Limits

- **No scientific peer review** has been made of the results or reports. Reports say so on their first page until a person records a review. An approved revision needs a second person; the program can not verify who they are.
- **Compared with public weather stations only.** No national service has checked the results, and many of the rain gauges are part of CHIRPS, so that comparison is not independent.
- **Congo Basin:** very few gauges report there now. Its drying in CHIRPS is not established.
- **Early years:** CHIRPS uses ERA5 rainfall for all of 1981 and about half of 1982 and 1984. Repeat important rainfall trends from 1985.
- **Daily rainfall is less certain than totals**, because CHIRPS splits five-day totals with ERA5. This affects dry spells and heavy rain.
- **Rainy seasons have fixed months** for each region, so results can jump where the months change.
- **Maximum temperature** of AgERA5 is about 1.6 °C lower than at 387 weather stations, so counts of days above a fixed limit are too low ([validation](docs/validation.md)).
- **Mean temperature** comes from ERA5, maximum and minimum from AgERA5. ERA5 warms faster than the middle of the two: 0.33 against 0.28 °C per decade for Africa in 1981-2025, with the largest gap found in the Congo Basin (0.38 against 0.24). Name the source with every temperature trend.
- **Greenness is not forage.** NDVI does not show the amount or quality of forage, does not tell grass from trees or crops, and the record used here ends in 2022.
- **Small basins and provinces** that cover only a few grid cells show the climate of their surroundings.
- **Return levels are not design rainfall.** CHIRPS is smoother than rain gauges, and 45 years say little about rarer events.
- **Start and end of the rainy season** follow one rain-based rule for all of Africa, not the rule of a crop or a national service.
- **The reasoning in an AI-assisted section is not verified by the program.** Its numbers and wording are checked, its conclusions are not. Read [how it works](docs/interpretation.md) before you use one.
- **A hazard is not a risk.** The program calculates climate hazards only. Exposure and vulnerability must come from you, with their sources, and a relative ranking is neither a probability nor a loss.
- **Its tools describe the past.** They make no forecasts and do not explain causes. Projections of single CMIP6 models can be calculated from the command line; one model is not a range of futures.

## Data and terms

| Data | Source | Terms |
|---|---|---|
| Rainfall | [CHIRPS v3](https://chc.ucsb.edu/data/chirps), Climate Hazards Center, UC Santa Barbara | See the CHIRPS page; name the source |
| Rain gauges, for comparison | [GPCC monthly analysis 2025](https://opendata.dwd.de/climate_environment/GPCC/html/), Deutscher Wetterdienst | See the GPCC page; name the source |
| Temperature | AgERA5 and ERA5, Copernicus Climate Change Service | Accept the licence in the Climate Data Store; name the source |
| Vegetation | [PKU GIMMS NDVI V1.2](https://doi.org/10.5281/zenodo.8253971), Li and others 2023 | CC BY 4.0 |
| River basins | [Hydrological basins in Africa](https://data.apps.fao.org/catalog/dataset/e54e2014-d23b-402b-8e73-c827628d17f4), FAO | CC BY 4.0 |
| Provinces | [GAUL 2024](https://data.apps.fao.org/catalog/iso/34f97afc-6218-459a-971d-5af1162d318a), level 1, FAO; cut to the countries of the UN boundaries | CC BY 4.0. Cite: FAO. 2024. Global Administrative Unit Layers (GAUL). [Accessed on DD Month YYYY]. https://data.apps.fao.org/?lang=en. Licence: CC-BY-4.0 |
| Boundaries | UN Geodata simplified, UN Geospatial | No commercial use, not to be passed on; name the source and keep the disclaimer on every map |
| Lakes | Natural Earth | Public domain |
| Font | Source Sans 3 | SIL Open Font License, in `climate/fonts/` |

The boundaries and names shown and the designations used on the maps do not imply official endorsement or acceptance by the United Nations. This project is not a product of any of these organisations.

## More

- [User guide](USER_GUIDE.md): plain instructions
- [Reports and maps](docs/reports.md): options, files and states of a report; the print map collection
- [The AI-assisted section](docs/interpretation.md): how it works, its rules, and what the checks can not find, with an [example](docs/examples/2026-12-30_Rainfall-and-drought-in-Kenya_interpreted.pdf)
- [Methods](docs/methods.md): definitions, choices and their reasons
- [Checks against other data](docs/validation.md)
- [Architecture](docs/architecture.md): the seven modules, and what is missing in each
- [Changes](CHANGELOG.md), [roadmap](ROADMAP.md), [contributing](CONTRIBUTING.md), [security](SECURITY.md)
- [How to cite](CITATION.cff): also cite the data you used
- [Report a problem](https://github.com/YonSci/climate-analysis-mcp/issues): say what you asked, what happened, and what `python -m climate.doctor` shows

**Licence:** the program is under the [MIT licence](LICENSE). The data, boundaries and font keep their own terms.
