# Architecture

**Climate Intelligence and Scientific Evidence MCP Server for Africa.** The project has seven modules. Each tool and each program file belongs to one of them, and a test checks that.

*This page is written by `python -m climate.modules` from `climate/modules.yaml`. Change that file, not this page.*

```mermaid
flowchart LR
    M01["01 Data integration and management"]
    M02["02 Data quality and scientific validation"]
    M03["03 Climate analysis engine"]
    M04["04 Drought and agroclimate intelligence"]
    M05["05 Spatial intelligence and cartography"]
    M06["06 Scientific evidence and reporting"]
    M07["07 Operational monitoring and decision support"]
    M01 --> M02 --> M03 --> M05
    M02 --> M04 --> M05
    M03 --> M06
    M04 --> M06
    M05 --> M06 --> M07
```

## 01 Data integration and management

Observations, reanalysis, forecasts and projections on one grid.

| Part | State | What there is |
|---|---|---|
| Observations | built | Daily rainfall of CHIRPS v3 (satellite and rain gauges) and monthly rain-gauge analysis of GPCC, both from 1981; monthly greenness of the vegetation from satellites (PKU GIMMS NDVI), 1982 to 2022 |
| Reanalysis | built | AgERA5 daily temperature and humidity; ERA5 monthly temperature, humidity and soil moisture |
| Projections | partly | NASA NEX-GDDP-CMIP6, one model at a time, SSP5-8.5 (analyze_projection); the daily files are fetched from the command line, and models are not combined yet |
| Forecasts | missing | No seasonal or weather forecast is read |

**Tools:** `list_available`, `download_data`, `get_dataset_metadata`

**Files:** `climate/download.py`, `climate/gpcc.py`, `climate/cmip6.py`, `climate/boundaries.py`, `climate/demo.py`

## 02 Data quality and scientific validation

Integrity, uncertainty and comparison of data sets.

| Part | State | What there is |
|---|---|---|
| Integrity | built | Missing days, gaps, units, impossible values and grid changes; calculations refuse data that did not pass |
| Uncertainty | built | Confidence limits, corrected significance, and a graded confidence with its reasons |
| Cross-dataset comparison | partly | Rainfall with the rain gauges of GPCC, and mean temperature with a second product; no independent satellite product |
| Weather stations | partly | Rainfall, Tmax, Tmin and the dates of the rainy season against daily stations of NOAA or a file of the user; CHIRPS is not independent of rain gauges, and no national service has checked the results |

**Tools:** `check_data`, `compare_datasets`, `validate_with_stations`, `assess_data_confidence`

**Files:** `climate/quality.py`, `climate/knowledge.py`, `climate/doctor.py`, `climate/stations.py`

## 03 Climate analysis engine

Climatology, variability, extremes and trends.

| Part | State | What there is |
|---|---|---|
| Climatology | built | Any years and months, and a free baseline of at least 30 years |
| Variability | built | Standard deviation, coefficient of variation and yearly anomalies |
| Extremes | built | Indices of heavy rain, heat and cold, heatwaves, return levels and hot-dry months |
| Trends | built | Sen's slope, Mann-Kendall test with Hamed-Rao correction and false discovery rate |

**Tools:** `list_indicators`, `get_indicator_definition`, `compute_index`, `analyze_variability`, `compute_climatology`, `compute_anomaly`, `compute_trend`, `compare_periods`, `extract_timeseries`, `analyze_return_levels`, `analyze_compound_events`, `analyze_projection`

**Files:** `climate/analysis.py`, `climate/indices.py`, `climate/methods.py`, `climate/registry.py`, `climate/variability.py`, `climate/returns.py`, `climate/fields.py`, `climate/periods.py`, `climate/event.py`, `climate/projections.py`, `climate/other_baseline.py`

## 04 Drought and agroclimate intelligence

SPI, SPEI, onset, cessation and agricultural conditions.

| Part | State | What there is |
|---|---|---|
| SPI and SPEI | built | 1 to 48 months, events and area in drought; SPEI with two evapotranspiration formulas; also soil moisture |
| Onset and cessation | built | In every year, in fixed months or around the usual season of each place, and the usual season of the average year |
| Agricultural conditions | partly | Dry spells, water balance, aridity, growing degree days and heat; no crop calendars, crop water need or yields |
| Vegetation and forage | partly | Greenness of the growing season, its trend, and the Vegetation Condition Index from 1982 to 2022; greenness is not the amount or quality of forage, and there are no newer years |
| Heat stress of livestock | partly | Temperature-humidity index with limits for six kinds of animals: days, longest run and intensity; no breeds, camels, shade, wind or sun |

**Tools:** `analyze_drought`, `analyze_rainy_season`, `analyze_onset`, `analyze_vegetation`

**Files:** `climate/drought.py`, `climate/evaporation.py`, `climate/rainy_season.py`, `climate/onset.py`, `climate/usual.py`, `climate/livestock.py`, `climate/vegetation.py`

## 05 Spatial intelligence and cartography

Regions, farms, basins and publication maps.

| Part | State | What there is |
|---|---|---|
| Regions | built | Countries, country groups, boxes, points, and the provinces of each country |
| Basins | built | 25 large basins and nearly 600 sub-basins of FAO by name, and own outlines from GeoJSON, KML, GeoPackage or Shapefile |
| Farms | partly | A farm gets the value of its grid cell of about 28 km, which is not the climate of the field |
| Publication maps | built | Print maps with UN boundaries, caption, alternative text and metadata; sheets of maps; GIS files |

**Tools:** `list_areas`, `add_area`, `compare_regions`, `make_map`, `make_map_panels`, `export_gis`

**Files:** `climate/regions.py`, `climate/areas.py`, `climate/catalogue.py`, `climate/compare.py`, `climate/maps.py`, `climate/mapstyle.py`, `climate/publication.py`, `climate/captions.py`, `climate/panels.py`, `climate/gis.py`

## 06 Scientific evidence and reporting

Statistics, narratives, PDF, HTML, Word and audit.

| Part | State | What there is |
|---|---|---|
| Statistics | built | Every number of a report is one record with its source file |
| Kinds of report | built | Seventeen: assessments with tested trends, and reports that only describe (normals, recent conditions, two free periods, one event) |
| Narratives | built | Text by fixed rules; an AI-assisted section only on request, checked and labelled; English only |
| PDF, HTML and Word | built | Three editions from one record |
| Audit | built | Text, tables and editions are compared with the stored results before a report is made |

**Tools:** `generate_report`, `validate_report`, `get_report_evidence`, `add_interpretation`, `query_results`

**Files:** `climate/report/`

## 07 Operational monitoring and decision support

Bulletins, monitoring workflows and external systems.

| Part | State | What there is |
|---|---|---|
| Bulletins | built | One month compared with normal, as a report; its calculation is the template bulletin of module 06 |
| Decision support | partly | Hazard, exposure and vulnerability kept apart for seven domains; exposure and vulnerability must come from the user |
| Monitoring workflows | partly | Background jobs, started by a person; no schedule, no alerts |
| External systems | partly | Files can be exported (GIS, CSV, Word), and programs on the same computer can connect over HTTP; there is no login, so no other computer and no other platform |

**Tools:** `analyze_month`, `list_risk_domains`, `assess_risk`, `job_status`, `cancel_job`

**Files:** `climate/jobs.py`, `climate/risk.py`

Used by all modules: `climate/__init__.py`, `climate/config.py`, `climate/names.py`, `climate/modules.py` and `server.py`, which only passes requests on.
