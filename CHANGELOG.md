# Changes

Newest first. Dates are those of the commits. Results of older versions stay readable; where a calculation changed, they are calculated again.

## 1.15 (not released yet)

**New**
- Usual rainy season of the average year, without fixed months, with one or two seasons (`analyze_onset`, `dates="usual"`).
- FAO-56 Penman-Monteith evapotranspiration: `PETpm`, `WBpm`, `AIpm`, and SPEI with `pet="penman_monteith"`.
- Rain-gauge data of GPCC as a download (`download_data`, `dataset="gpcc"`), from 1981 to the newest month, each file checked against its checksum.
- Map of how well gauges and GPCC support the rainfall data (`compare_datasets`).
- Projections of one CMIP6 model at a time, from the command line.
- The seven modules of the project in `climate/modules.yaml`, and generated pages for the [architecture](docs/architecture.md) and the [indicators](docs/indicators.md).

**Corrected**
- Requests for temperature alone no longer need rainfall data on the computer.
- Every analysis now refuses data that did not pass the checks. Before, climatology, anomaly, trend, series, comparison and compound tools looked only whether the files were there.
- Results without a complete record of origin (version 1.10 and older) are not used again.
- GIS items (STAC) of a comparison had an end before their start. They now give the observed period, and the reference period apart.
- The record of origin of a monthly bulletin holds the files of the month itself.
- Yearly files of the rainy season carry the baseline in their name. Two baselines could overwrite each other, and a report with another baseline did not find them.
- A standard map drawn after a report in the same process had another frame.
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
