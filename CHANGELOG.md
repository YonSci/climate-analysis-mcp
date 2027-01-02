# Changes

Newest first. Dates are those of the commits. Results of older versions stay readable; where a calculation changed, they are calculated again.

## 1.17 (3 January 2027)

**New**
- Comparison with weather stations (`validate_with_stations`): monthly rainfall, wet days, daily Tmax and Tmin, and the dates of the rainy season, with stations of NOAA or your own file.
- First results against 429 stations in [validation](docs/validation.md): the maximum temperature of AgERA5 is about 1.6 °C too low, and yearly onset dates are uncertain by two to three weeks.
- Yearly onset and end of the rains around the usual season of each place (`analyze_onset`, `windows="usual"`), for countries with several rainfall regimes.
- Projected change as a tool (`analyze_projection`), one CMIP6 model at a time.
- HTTP for programs on the same computer: `python server.py --http`.
- Reference years of the Vegetation Condition Index can be chosen (`vci_reference`) and stand in every result.

**Corrected**
- Projections no longer refuse every temperature above 56.7 °C. A value that fits its own month is kept and flagged; a fault far above the days around it is left out. All are listed with their original number. A cell in which every day is a fault no longer stops the calculation.
- Months without a Vegetation Condition Index counted as months without stress. They now count as missing, and the share of months with a value is given.
- Smaller copies in GIS files averaged classes, such as significance, and dates. Classes now take the most frequent one, and dates and p-values the nearest cell.
- Stored results are recognised by the content of their input files, not by size and date, and by the versions of the libraries. Stored monthly evapotranspiration now notices another height of the land and another method version.

## 1.16 (2 January 2027)

**New**
- River basins and provinces by name as regions (`list_areas`, `basin:Niger`, `province:Kenya/Turkana`), from two layers of FAO. Provinces are cut to the countries of the UN boundaries. There are still no districts.
- Vegetation and forage conditions from satellite greenness, 1982-2022 (`analyze_vegetation`): growing season, change, trend, Vegetation Condition Index, maps.
- A [documentation website](https://yonsci.github.io/climate-analysis-mcp/), made from the files of this repository.
- Installation as a Python package, and a container.
- A small real data set of Lesotho, 1981-2025, to try the program without the long downloads: `python -m climate.demo`.

**Corrected**
- Two analyses at the same time could stop with "HDF error" when one read a monthly file that the other was just replacing. It now tries again.

## 1.15 (2 January 2027)

**New**
- Usual rainy season of the average year, without fixed months, with one or two seasons (`analyze_onset`, `dates="usual"`).
- FAO-56 Penman-Monteith evapotranspiration: `PETpm`, `WBpm`, `AIpm`, and SPEI with `pet="penman_monteith"`.
- Rain-gauge data of GPCC as a download (`download_data`, `dataset="gpcc"`), from 1981 to the newest month, each file checked against its checksum.
- Map of how well gauges and GPCC support the rainfall data (`compare_datasets`).
- Heat stress of livestock: temperature-humidity index with limits for cattle, goats, sheep, pigs and poultry, 11 indicators, a report `livestock` and a risk domain.
- Reports that describe a period and test nothing: `climate_normals`, `recent_conditions`, `period_comparison` and `event`; a report `climate_change`; and drought over several timescales in the drought report.
- Projections of one CMIP6 model at a time, from the command line.
- A second way to the CMIP6 files, for days when the NASA server does not answer: `python -m climate.cmip6 MODEL archive` takes the same version from the public Amazon archive and checks each file against its published checksum.
- The seven modules of the project in `climate/modules.yaml`, and generated pages for the [architecture](docs/architecture.md) and the [indicators](docs/indicators.md).

**Corrected**
- Requests for temperature alone no longer need rainfall data on the computer.
- Every analysis now refuses data that did not pass the checks. Before, climatology, anomaly, trend, series, comparison and compound tools looked only whether the files were there.
- Results without a complete record of origin (version 1.10 and older) are not used again.
- GIS items (STAC) of a comparison had an end before their start. They now give the observed period, and the reference period apart.
- The record of origin of a monthly bulletin holds the files of the month itself.
- Yearly files of the rainy season carry the baseline in their name. Two baselines could overwrite each other, and a report with another baseline did not find them.
- A standard map drawn after a report in the same process had another frame.
- The answers of `list_available` and `list_indicators` had grown long. Names of indices are now only in `list_indicators`, and what lacks data is listed once under `not_ready`.
- Worker processes start the same way on Linux as on Windows.

## 1.14 (31 December 2026)

Own areas, points and comparison of regions; free baselines, periods and decades; risk evidence for six domains; free climatology, anomaly and trend; series; comparison of data sets; compound extremes; data confidence; search for results. 35 tools. Acceptance tests and a benchmark for all of Africa.

## 1.13 (30 December 2026)

Registry of indicators with many new ones, eleven report templates, map sheets, GIS files. AI-assisted section of a report with checks and a label.

## 1.12 (29 December 2026)

SPI over 1, 3, 6, 9, 12, 24 and 48 months.

## 1.11 (29 December 2026)

Corrections after a technical review, among them p-values of very strong trends. Trend results of 1.10 should be calculated again.

## 1.10 (29 December 2026)

First public version.
