# Checks of the Africa rainfall results (28 December 2026)

**CHIRPS against gauge-only GPCC v2025 (1 degree, 1981-2024)** - figure `chirps_vs_gpcc.png`, tables `chirps_vs_gpcc_regions.csv`, `chirps_vs_gpcc_drc_places.csv`

| Region | Correlation of yearly totals | CHIRPS trend, mm/decade | GPCC trend | GPCC trend, gaps infilled with station normals |
|---|---|---|---|---|
| Sahel | 0.97 | +29.6 | +32.5 | +29.5 |
| Congo Basin (5S-5N, 15-30E) | 0.50 | -44.3 | -22.5 | -3.2 (not significant) |
| Eastern DRC | 0.38 | -63.4 | -26.8 | -13.3 (not significant) |

GPCC itself has few gauges in Central Africa after 1990, so it can not settle how strong the drying is. Its 2024 values for Zambia (-61 %) also rest on few gauges.

**Early years.** The CHIRPS v3 fill maps show that ERA5 rainfall replaces missing satellite data in 72 of 72 five-day periods in 1981, 39 in 1982, 19 in 1983, 36 in 1984, 7-14 a year in 1985-1990 and almost none after 1994.

| Annual trend, mm/decade (p) | 1981-2025 | 1985-2025 | 1991-2025 |
|---|---|---|---|
| Sahel | +27.9 (<0.001) | +25.4 (<0.001) | +21.9 (0.002) |
| Congo Basin | -46.2 (0.001) | -38.9 (0.003) | -25.0 (0.053) |
| Madagascar | -53.3 (0.009) | -41.7 (0.067) | -44.8 (0.074) |
| Heavy rain, R95p, Africa | +10.9 (<0.001) | +10.9 (0.001) | +13.2 (0.001) |

**Gauges in CHIRPS**, average per month: Congo Basin 147 in 1981, 30 in 2010, 7 in 2024. Eastern DRC (4S-2N, 26-29.5E) 38, 5 and 0.5.

**Data integrity.** Monthly totals equal the producer's monthly files for 1981-04, 2023-07, 2024-01, 2024-10 and 2025-04 (largest difference 0.14 mm); no missing data stored as zero.

**R95p with at least 100, 200 or 300 wet days** in the baseline: trend +10.9, +11.5 and +12.1 mm/decade, all p 0.0001.

**Drought events and rainy-season dry spells**, recalculated with separate code from the daily rainfall at 10 places: all agree (`tests/audit_drought.py`).

**Longest dry spell in the main rainy season**, regional mean, days per decade (p) by first year of the trend

| Region | 1982 | 1985 | 1991 |
|---|---|---|---|
| Sahel and Sudan belt | -0.94 (<0.001) | -0.87 (<0.001) | -1.00 (<0.001) |
| Ethiopian highlands | -0.73 (0.001) | -0.54 (0.023) | -0.50 (0.074) |
| Southern Africa | -0.04 (0.85) | -0.03 (0.90) | -0.09 (0.79) |
| Horn and equatorial East Africa | +0.03 (0.99) | +0.38 (0.50) | -0.25 (0.61) |

The longer dry spells of September-November in the Congo Basin lie where CHIRPS lost most of its gauges, so they are not established.

**December 2025, CHIRPS against the GPCC Monitoring Product v2022** (1 degree, 1982-2025, baseline 1982-2010) - table `chirps_vs_gpcc_december_2025.csv`, script `tests/compare_gpcc_2025.py`

GPCC fills cells without gauges with neighbouring values and the long-term mean, so only cells with a gauge in at least six months of 2025 are compared: 35 % of the area. There, the SPI-12 maps correlate at 0.60, and the area at -1 or lower is 25 % (CHIRPS) and 23 % (GPCC); 14 % is in drought in both.

| 2025, cells with gauges | Area with gauges | CHIRPS rainfall and SPI-12 | GPCC rainfall and SPI-12 |
|---|---|---|---|
| Gabon | 30 % | -23 %, -3.1 | -20 %, -1.4 |
| DRC | 28 % | -11 %, -2.7 | -3 %, -3.1 |
| Angola | 35 % | -9 %, -1.4 | -4 %, -3.0 |
| South Sudan | 31 % | -12 %, -1.6 | +4 %, +0.6 |
| Zambia | 34 % | +4 %, +0.4 | -18 %, -1.8 |
| Zimbabwe | 45 % | +31 %, +1.3 | +3 %, +0.2 |
| Malawi | 73 % | +31 %, +1.9 | +16 %, +1.0 |
| Mozambique | 37 % | +29 %, +1.7 | +29 %, +2.0 |
| South Africa | 72 % | +16 %, +1.2 | +17 %, +1.1 |

Both show drought in Gabon, DRC and Angola and a wet year in Mozambique, Malawi and South Africa. They disagree on Zambia and South Sudan, so neither result is established there. Congo has gauges on only 20 % of its area and is not compared.

**Temperature and SPEI-12**, recalculated with separate code at 9 places (`tests/audit_temperature.py`): TXx, TXge35, seasonal means and trends are identical, SPEI-12 agrees within 0.01, and the mean number of warm-spell days within 1 day. The comparison of AgERA5 with stations is at the end of this page. It shows cooling of Tmax on the coast around Luanda, against the surroundings; this is not verified and may be a fault of the reanalysis.

**Mean temperature (ERA5 monthly means)**, all 45 years 1981-2025. Means, changes and trends for the year, June-September and December-February agree with separate code at 9 places (`tests/audit_tmean.py`). Means and changes for the year and all four seasons were also recalculated in all 41,777 land cells and are identical.

Against the middle of AgERA5 Tmax and Tmin, annual values, Africa:

| | ERA5 mean of all hours | AgERA5 (Tmax + Tmin) / 2 | Spatial correlation |
|---|---|---|---|
| Mean 1981-2010 | 24.13 degC | 24.19 degC | 0.977 |
| Change, 2011-2025 minus 1981-2010 | +0.72 degC | +0.61 degC | 0.878 |
| Trend 1981-2025, per decade | +0.33 degC | +0.28 degC | 0.900 |

The trends are close in the Sahara (0.46 and 0.45), the Sahel (0.32 and 0.30) and southern Africa (0.21 and 0.19), and further apart in the Congo Basin (0.38 and 0.24) and East Africa (0.30 and 0.21); these are simple means of the cells in boxes. The two are different quantities, and AgERA5 is itself made from ERA5, so this is not an independent check. The cause of the gap has not been studied, and ERA5 has not been compared with station data.

**SPI over 1 to 48 months**, recalculated with separate code (SciPy's gamma fit, plain loops) at 8 places for all seven lengths (`tests/audit_spi.py`): shares of months, number, length and severity of events, lowest, mean and latest values and the yearly values of one month agree. In 2011-2025 the share of months at -1 or lower is 15.7 % for SPI-1 and 22.1 % for SPI-48 (about 16 % is expected without a change); much of the increase at long lengths lies in the Congo Basin, where the CHIRPS drying is not established.

**Weather stations of NOAA (GHCN-Daily), 1981-2025, 2 January 2027** (`validate_with_stations`). 429 stations, at most one in a box of 1.5 degrees; not all have enough values. Each number is the median over the stations, in brackets the middle 80 % of them. Bias is grid minus station.

| | Stations | Bias | Mean absolute error | Correlation without the seasonal cycle |
|---|---|---|---|---|
| Rainfall, mm a month (CHIRPS) | 210 | +1.6 (-5.5 to +12.6), or +6.5 % | 13.0 | 0.75 (0.39 to 0.90) |
| Daily Tmax, °C (AgERA5) | 387 | -1.57 (-3.2 to -0.7) | 1.78 | 0.83 (0.66 to 0.96) |
| Daily Tmin, °C (AgERA5) | 391 | +0.62 (-0.8 to +2.0) | 1.39 | 0.77 (0.55 to 0.86) |

- **Tmax of AgERA5 is too low.** 375 of the 387 stations are warmer than their grid cell. Height does not explain it: the 244 stations within 50 m of the height of their cell give -1.55 °C. Nor does a shifted day: shifting the grid by one day lowers the correlation from 0.86 to 0.55 or less. The gap is largest in the Ethiopian highlands (-3.6 °C, about -2.2 °C after height; 7 stations).
- **What follows.** Counts of days above a fixed limit are too low. In a sample of 53 stations in 2012 the grid has 3,101 days of 35 °C or more, the stations 4,263. This concerns TXge35 and, through Tmax, the indices of heat stress. Percentile indices and changes between two periods depend less on a constant bias. Whether the bias changed over time was not examined. No value is corrected.
- **Rainy days.** CHIRPS finds 66 % of the wet days of the stations, and 59 % of its own wet days are dry at the station. It has 66 wet days a year where the stations have 44. Monthly totals are much better than single days.
- **Start and end of the rainy season**, 93 stations with a median of 11 seasons: the start is found 5.6 days too early, with a mean absolute error of 18.5 days, and lies within 10 days in 56 % of the seasons. The end differs by 5.9 days. Yearly dates of onset are therefore uncertain by two to three weeks; means of many years less.
- **Limits.** CHIRPS uses rain gauges, many of these among them, so the rainfall comparison is not independent. Station records have errors of their own, such as rain that was not reported. Most stations with enough rainfall lie in southern and North Africa; Central Africa and the Guinea coast have too few for a result of their own.
