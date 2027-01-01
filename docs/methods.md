# Methods

Daily CHIRPS v3 rainfall (`rnl`), AgERA5 v2.0 Tmax/Tmin (local-time days) and ERA5 monthly mean temperature, 0.25 degree, 1981 onwards, baseline 1981-2010. The calculations come from earlier district notebooks for Ghana and Zambia, called "the notebooks" here; they are not in this repository.

- Without an end year, analyses run to the last year on disk, and downloads to the last calendar year.
- With the present year as end year, a download also gets its finished months, into `data/africa/current/`. `check_data` covers them; the analyses use complete years only. The single CHIRPS days stay in `data/raw/` until the year is complete, so later downloads fetch only new days.
- Ghana and Zambia results differ from the earlier district maps: those used CHIRPS v2. Temperature is AgERA5 in both.
- AgERA5 (0.1 degree) is area-averaged to the CHIRPS grid; 33 coastal and island cells have rainfall but no temperature.
- **Mean temperature** (`tmean`) comes from the ERA5 monthly means: the mean of all hours, in UTC months. It is not (Tmax + Tmin) / 2, and it is for means, changes and trends only, because daily indices need daily data. Months count by their number of days.
- ERA5 is interpolated from its 0.25 degree points to the CHIRPS cells, without a height correction. Coastal cells include some sea air. Use AgERA5 for Tmax and Tmin.
- A year of ERA5 is saved only when it is final; preliminary months (ERA5T) are refused until about three months later.
- `climate.download era5` fetches ERA5 daily statistics to a separate folder; the analysis does not use them.
- CHIRPS daily values are 5-day totals split with ERA5 timing, so CDD, Rx5day and R95pTOT are less certain than totals.
- **Early CHIRPS years:** satellite data are missing in all of 1981 and about half of 1982 and 1984, and ERA5 rainfall is used instead (CHIRPS v3 fill maps). Repeat important trends with `trend_start=1985`.
- **Central Africa:** the number of gauges in CHIRPS fell from about 147 to 7 a month in 5S-5N, 15-30E between 1981 and 2024. GPCC shows about half of the CHIRPS drying there; see [validation.md](validation.md).
- `CDD` has no value for the first year of the data, because a dry spell that began before the record would be cut short.
- `CDD` continues dry spells across 31 December (365 = a full year or longer; the length is capped, because longer spells would depend on how long the record is). `CDDcal` splits them there, as the district notebooks do.
- `R95pTOT` (%) and `R95p` (mm) need at least 100 wet days in 1981-2010.
- Every NetCDF result states its data source and version, input years, the dates the input files were written, settings, tool and library versions, and when it was made. Results made with version 1.11 or later also hold SHA-256 checksums of the input files, the country borders and the program files, the git commit, and the versions of the data checks. The answer of the server gives the checksum of the result file. The `_series.csv` files have the same name as the NetCDF file they belong to.
- Index files also carry a signature of input files, method and settings, and are calculated again when any of them, or the country borders, change. The signature uses size and time of the input files; the checksums are for tracing a result. The other results are calculated at every request.
- DJF, ONDJ and July-June years start in 1982, so their baseline has 29 years (1982-2010). Results state the years used.
- Annual rainfall in the variability results is scaled to 365.25 days, as in the notebooks; `PRCPTOT` is a plain sum.
- Regions: Africa, countries, country groups, `bbox:south,west,north,east`, `area:NAME` with an outline in `data/areas/NAME.geojson` (made by `add_area`), or `point:latitude,longitude`, which stands for the land of the grid cell that holds the place.
- **Comparison of regions:** each mean uses the cells that have a value in all years. Below 50 % of the land area with values, no result is given. A trend is called detected when the test gives p < 0.05 over all years and also from 1985 on, sensitive when only over all years. Changes between the two periods are not tested.
- Rainfall CV and standard deviation are for 1981-2010; trends are for all years. Variability files hold the 95 % confidence limits of the slope in each cell (`slope_low`, `slope_high`), with the same variance as the test. `trend_for_other_periods` in the answer repeats the regional trend for starts in 1985 and 1991 and for an end five years earlier; these are not corrected for multiple tests.
- **Shares of area:** tested, too dry and without data are shares of the land area of the region from its borders, so places without data count. The shares with a significant trend are of the area tested.
- Variables that are calculated together must have the same cells; shifted or reversed grids are refused.
- Trend significance: Mann-Kendall test with the Hamed-Rao correction, then Benjamini-Hochberg with a 10 % false discovery rate for each map, over cells with at least 100 mm a year and 25 mm in the season. All significant lags of the rank autocorrelation are used, and ties are taken into account. The correction may only widen the variance: the standard version gives too many false alarms (8.7 % instead of 5 % in simulated series without a trend).
- Change in CV: permutation test of yearly values divided by the mean of their period, so that the different period lengths do not matter.
- The selected seasons overlap (December is in DJF and OND) and do not add up to the year. `FMAM`, `JJAS` and `ONDJ` are the seasons of Ethiopia. DJF and ONDJ are labelled by their January.
- **Drought event** (McKee and others 1993, WMO SPI guide): SPI-12 is below 0 without a break and reaches -1; it ends when SPI-12 is 0 or more. An event counts if it reaches -1 inside the period, and its whole length counts, also months before the period. `longest_event`, `max_severity` and `events` use this definition. `longest_drought` is the longest run of months at -1 or lower, so it is shorter.
- The drought results are checked against each other before they are saved (for example: no event without a drought month). A contradiction stops the calculation.
- **SPI over other lengths** (`analyze_drought` with `scale` 1, 3, 6, 9, 24 or 48): the method of SPI-12, with a separate gamma fit for each calendar month and 1981-2010 as baseline. The rules below differ from SPI-12:
  - *Dry season (below 12 months):* a calendar month has no value where the mean total of its months is below 25 mm for 3 months (8 mm for 1, 50 mm for 6, 75 mm for 9; the same rule as 100 mm for 12), or where more than 10 % of the baseline totals have no rain. There a few millimetres would decide between drought and wetness. A dry season ends a drought event, and shares of months count the other months only.
  - *Limits:* values are limited to -3 to 3. Without this, the first rainless month in the record would get -8.2. SPI-12 is not limited, so that it equals earlier results.
  - *Few values:* SPI-24 and SPI-48 rest on 26 to 29 overlapping totals for each calendar month, so long droughts are few and their number says little.
  - `month` also saves the SPI at the end of that month in every year (`SPI3_September_*.nc`), for maps of single years. Reports use SPI-12, and SPEI-12 in the drought and hydroclimate reports.
- `SPI*_area_in_drought_*.csv` holds the share of the area with SPI of -1, -1.5 and -2 or lower in every month, and in `pct_area_with_value` how much of the area has a value then. The area is the land with at least 100 mm of rain a year and without a dry season in that month.
- SPI-12 below -3 can not be graded with 30 baseline years; the map of the lowest value stops there.
- **Rainy-season dry spells** use fixed months for each region, listed in `climate/rainy_season.py`. Results jump at the region borders, because the months change there. All of the Central African Republic uses June-September: in its south March-May holds only a quarter of the annual rain. Cells need 75 mm in the season and at least an even share of the annual rain (60 % of it for the second season). Spells are cut at the first and last day of the season.
- Drought months: the baseline has 349 months, because the first 12-month total ends in December 1981.
- SPI-12 uses 12-month totals and a gamma distribution that starts at zero. The notebooks use means of monthly means and also fit a lower limit, which gives impossible values (-8.2) in some cells.
- **SPEI-12** is January-December rainfall minus Hargreaves evapotranspiration, with a log-logistic distribution fitted by L-moments (Vicente-Serrano and others 2010). Values are limited to -3 to 3. The notebooks use a maximum-likelihood fit with the same lower-limit fault as their SPI.
- **Tmin above Tmax** occurs in AgERA5 itself (6,956 land values in 1981-2025, at most 0.0023 % of a year, up to 2.06 degC). A year passes below 0.01 %; `check_data` reports the numbers and the files are not changed. For SPEI these days count as days without a temperature range.
- `WSDI` compares all years with percentiles of 1981-2010, so years after 2010 get slightly more warm-spell days than the warming alone would give.
- SPI, SPEI and rainfall CV are not shown where the baseline annual rainfall is below 100 mm.
- Use `rainfall_year_start=7` for southern Africa.
- **Publication maps** use the class limits, masks and test results of the standard maps, which stay as they are. To change the look, edit `climate/mapstyle.py` only. A text that does not fit its place is an error; it is never made smaller.
- Dots on publication maps: one for each block of 4 x 4 cells with at least one significant cell. The standard maps mark every fourth cell in both directions, so a small patch can go unmarked there.

## Indicators added in version 1.13

`climate/indicators.yaml` is the registry. Each entry has id, name, category, units, frequency, required variables, method, parameters, policy for missing data, reference, definition, method version and map classes. Calculations, maps, captions, reports and the server read it, so a new yearly index with an existing method needs only an entry there. Raise `method_version` when a definition changes; stored results are then calculated again. The tool `list_indicators` shows it.

- **R99p, R99pTOT** need 300 wet days in 1981-2010, so that at least about three lie above the limit.
- **TX90p, TN90p, TX10p, TN10p and heatwaves** use limits for each calendar day from a 5-day window over 1981-2010 (ETCCDI). For a year of the baseline the limit is calculated without that year; otherwise the end of the baseline would look like a jump. ETCCDI repeats another year in place of the one left out, which gives nearly the same.
- **Heatwave:** at least 3 days in a row above the 90th percentile of the calendar day, so it can also happen in the cool season. A run is counted in the year in which it gets long enough. `HWI`, the mean excess, has no value in a year without a heatwave, so it has no regional trend in reports.
- **Hot and dry months (HDM):** above the 80th percentile of temperature and below the 20th percentile of rainfall of the same calendar month. Dry-season months do not count.
- **PET, WB, AI** use the Hargreaves formula, which sees temperature only, not wind, humidity or cloud.
- **GDD** covers the calendar year with a base of 10 °C and a cap of 30 °C, not one crop season.
- **Heat index, wet-bulb temperature** (`HIx`, `HIge41`, `WBx`, `HHD`) combine the daily maximum temperature with the daily mean vapour pressure, so the humidity of the hottest hour is an estimate. HHD counts days with a wet-bulb temperature of 28 °C or more.
- **UTCI** is in the registry as not built: it needs hourly wind and radiation, or a very large hourly data set.
- **Start of the rainy season** (after Sivakumar 1988): the first wet day from which 3 days bring 20 mm and no 10 dry days in a row follow within 30 days. The search begins one month before the fixed season. A *false start* is an earlier day with the 20 mm but a dry spell of 10 days after it. **End:** a soil store of at most 100 mm, which loses 5 mm a day, is empty. The search ends two months after the fixed season; where the rains go on, as at the Guinea coast, there is no end and no length.
- Changes in start, end and length compare the same cells in both periods. Dates are uncertain by several days, because CHIRPS splits 5-day totals.
- **Return levels:** a generalised extreme value distribution fitted by L-moments in each cell, for 2, 5, 10, 20 and 50 years, with 90 % limits from 200 repeated samples. Temperatures are first moved to the climate of the last year with their trend; rainfall is not. Longer periods are not offered, because the record has 45 years.
- **Recovery time:** mean number of months from the lowest value of a drought event to its end, for events that have ended.
- **SPEI over 1 to 48 months** uses a log-logistic distribution for each calendar month. **SSMI**, the soil-moisture index, needs the dataset `era5_moisture`.
- **Soil moisture has breaks.** ERA5 was produced in separate segments, and its soil moisture jumps on 1 January 2000, 2010 and 2015. In land with less than 20 mm of rain a year the mean fell from 0.61 to 0.25 % of the volume from December 2014 to January 2015, and with 20 to 100 mm from 2.9 to 0.55 %, without a change in rain. In January 2000 more than half of the cells with 200 to 300 mm a year show a jump larger than four times the usual spread; above 600 mm it is at most 6 % of the cells. Soil moisture and SSMI therefore leave out cells with a mean annual rainfall below 600 mm (1981-2010). Small breaks remain, so the size of a trend is not established. ERA5 also holds values down to -0.00001 in completely dry soil, a rounding effect of its files; they are read as zero.
- **No map of the baseline mean of SPI, SPEI or SSMI.** These indices have a mean of zero over 1981-2010 in every cell by definition, so such a map is one blank colour. `make_map` refuses it and names better choices.
- **One month:** normal is the mean of the same month in 1981-2010.
- **Why a cell has no value** is stored in the coordinate `exclusion` of result files: 0 analysed, 1 no data, 2 too dry, 3 dry season, 4 too few wet days, 5 no rainy season, 6 other.
- **Own areas** are cut to the land of the UN boundaries. Cells on the border count by the share of their area inside.

## Commands for checks

Run from this folder, in PowerShell:

    .venv\Scripts\python -m climate.download chirps 1981 2025     # run again to resume; finished years are skipped
    .venv\Scripts\python -m climate.download agera5 1981 2025
    .venv\Scripts\python -m climate.download era5_monthly 1981 2025   # one small request
    .venv\Scripts\python -m pytest tests                          # about 20 minutes
    .venv\Scripts\python -m pytest tests\test_report.py            # the reports only
    .venv\Scripts\python tests\audit_points.py                  # independent recalculation at 11 places
    .venv\Scripts\python tests\audit_drought.py                 # the same for drought events and dry spells, at 11 places
    .venv\Scripts\python tests\audit_spi.py                   # the SPI over 1 to 48 months, at 8 places
    .venv\Scripts\python tests\audit_report.py REPORT_ID         # headline rainfall numbers of a report, with separate code
    .venv\Scripts\python tests\audit_temperature.py             # the same for temperature and SPEI-12, at 9 places
    .venv\Scripts\python tests\audit_tmean.py                   # the same for ERA5 mean temperature, and against AgERA5
    .venv\Scripts\python tests\audit_spi_datasets.py          # SPI of CHIRPS and of GPCC, each against SciPy, at 8 places
    .venv\Scripts\python tests\compare_gpcc.py                  # CHIRPS against gauge-only GPCC data
    .venv\Scripts\python tests\compare_gpcc_2025.py             # December 2025 drought against GPCC
    .venv\Scripts\python tests\validate_notebooks.py Zambia       # compare with the notebook results; needs files that are not here

## Other baselines and free periods

- **Baseline.** Every calculation runs in a process of its own, and the baseline is set for that process. It is used for the baseline mean, the CV, percentiles, SPI, SPEI and SSMI, the 100 mm limit for dry areas, and the division into "baseline" and "later years". Trends use all years and do not change, except that the dry areas left out of the test can differ. Maps and exports of a result file are drawn with the baseline stored in that file; maps with different baselines are not put on one sheet.
- **SPI-12 and a later baseline.** The record begins in 1981, so a baseline from 1981 has 349 twelve-month totals and one from 1982 or later has all of them.
- **`compare_periods`.** The mean of each period and of the reference, per cell and for the region. A cell has a mean if at least 80 % of the years have a value; the regional mean uses the cells with a value in all years. `difference_in_sd` divides the difference by the standard deviation of the yearly values in the reference. Nothing is tested: with free choice of periods, a test would find "significant" differences by the choice alone.
- Percentiles, SPI and SPEI keep the baseline when only the reference changes.

## Free years and months, two data sets, and joint events

- **`compute_climatology`, `compute_anomaly`, `compute_trend`** use the same yearly values, Sen's slope and Mann-Kendall test as the other tools; only the years and months are free. A season is any run of consecutive months; one that crosses New Year belongs to the year in which it ends. Cells need a value in all years. A trend needs at least 10 years, and below 30 years the answer says that natural swings can make or hide it. The trend is repeated from start years 5 and 10 years later, if about 20 years remain.
- **`compare_datasets`.** Rainfall: CHIRPS v3.0 is averaged to the 1 degree cells of GPCC v2025. Temperature: ERA5 monthly mean against the mean of AgERA5 Tmax and Tmin. The pairs are not independent: CHIRPS and GPCC share gauges, and AgERA5 is made from ERA5.
- **`analyze_compound_events`.** A month counts as hot if its mean Tmax is above the 90th percentile of the same calendar month in the baseline, as dry if the SPI (3 months by default) is -1 or lower, and as wet if it is +1 or higher. The share expected by chance is the product of the two single shares. Hot is measured against the baseline, so warming alone raises the share; the answer gives the single shares too.
- **`assess_data_confidence`** applies fixed rules, chosen for this program and not taken from a standard. It asks whether the files passed the checks, whether the product measures the quantity well, how much land has gauges (good from 50 %, weak below 20 %), how well a second data set agrees (correlation good from 0.8, weak below 0.6), and whether the region has at least 10 grid cells. One weak point gives "low", otherwise "medium". It never says "high", because nothing was compared with weather stations.

## Projected change from CMIP6 models

`python -m climate.cmip6 MODEL` fetches daily rainfall, Tmax and Tmin of NASA NEX-GDDP-CMIP6 v2.0; `python -m climate.projections MODEL` calculates yearly indices for 2041-2070 (SSP5-8.5) and for 1981-2010 of the same model, and the difference. A model is never compared with observed years. Thresholds from the baseline (R95pTOT, WSDI) come from the model's own 1981-2010.

- **Impossible temperatures.** Daily Tmax or Tmin above 56.7 °C, the highest air temperature ever measured (Death Valley, 1913, in the archive of the WMO), is treated as missing. The downloaded files are not changed. A year in which a cell has such a day has no value there in the indices that use this temperature, because one absent day can hide the hottest day or break a heat wave. A period needs values in 80 % of its years. The number removed is in every temperature result (`values_removed`, and for each cell `days_removed_historical` and `days_removed_future`), in the answer and in the map caption.
- **What the rule does not catch.** In MRI-ESM2-0, 1981-2010, it removes 427 Tmax values in 318 cells, mostly in Sudan and the Sahel, and no Tmin value. A further 1,784 values lie between 54 and 56.7 °C; some may be faults too, but no limit can tell. The index most open to them is TXx, the hottest day of the year.
- **Calculation.** Both periods are joined to one record so that the usual index code can be used: 2041 stands where 2013 would be, which keeps the leap years, and two repeated years fill the gap. No result uses the repeated years. The first year of each period has no dry spell (CDD), because its beginning is unknown. A removed day is bridged with the mean of its neighbours only while the code runs. In the temperature thresholds of WSDI this mean counts as one of about 150 values for a calendar day.
- **Congo Basin in MRI-ESM2-0.** Under SSP5-8.5 the central basin becomes about 1.7 °C hotter than its surroundings and loses about 340 mm of rain a year, abruptly around 2033 and in blocks of the coarse model grid. It is in the data of NASA, is absent in samples of SSP2-4.5, and is reported for the same run by Alinaghi and others (2026, preprint, arXiv:2608.07325). It is written into every caption of this model.
- **Files.** `outputs/projections/africa/` holds the means and the change, its folder `yearly` the value of every year, which stay when the daily files are deleted.
- **Models without 29 February.** CMCC-ESM2 and INM-CM5-0 have 365 days in every year. Their indices are calculated in that calendar, and no day is added. Both periods have the same calendar, so the change is not affected; compared with other models, a count of days can be lower by at most one in a leap year. Yearly rainfall is the daily mean times 365.25 for every model.
