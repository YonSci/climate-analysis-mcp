# Indicators

The 71 entries of the registry, with their unit, the data they need and the source of the definition. The tool `get_indicator_definition` gives the formula and the limits of each.

*This page is written by `python -m climate.modules` from `climate/indicators.yaml`.*

## Rainfall extremes

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `PRCPTOT` | Annual rainfall on wet days (>= 1 mm) | mm | pr | ETCCDI |
| `R1mm` | Wet days (>= 1 mm) | days | pr | ETCCDI |
| `R20mm` | Very heavy rain days (>= 20 mm) | days | pr | ETCCDI |
| `SDII` | Mean rainfall per wet day | mm/day | pr | ETCCDI |
| `R95p` | Rainfall on very wet days | mm | pr | ETCCDI |
| `R95pTOT` | Share of rainfall from very wet days | % | pr | ETCCDI |
| `Rx5day` | Annual maximum 5-day rainfall | mm | pr | ETCCDI |
| `Rx1day` | Annual maximum 1-day rainfall | mm | pr | ETCCDI |
| `R10mm` | Heavy rain days (>= 10 mm) | days | pr | ETCCDI |
| `R99p` | Rainfall on extremely wet days | mm | pr | ETCCDI |
| `R99pTOT` | Share of rainfall from extremely wet days | % | pr | ETCCDI |

## Persistence

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `CDD` | Longest dry spell (days < 1 mm), counted across year ends | days | pr | ETCCDI, continued across the year end |
| `CDDcal` | Longest dry spell (days < 1 mm), split at the year end | days | pr | ETCCDI |
| `CWD` | Longest wet spell (days >= 1 mm), counted across year ends | days | pr | ETCCDI, continued across the year end |
| `DSF` | Number of dry spells of 7 days or more | spells | pr | project definition, after ETCCDI dry days |
| `WSF` | Number of wet spells of 3 days or more | spells | pr | project definition, after ETCCDI wet days |

## Temperature extremes

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `TXx` | Annual maximum of daily Tmax | degC | tasmax | ETCCDI |
| `TXge35` | Days with Tmax of 35 degC or more | days | tasmax | ET-SCI |
| `TXn` | Annual minimum of daily Tmax | degC | tasmax | ETCCDI |
| `TNx` | Annual maximum of daily Tmin | degC | tasmin | ETCCDI |
| `TNn` | Annual minimum of daily Tmin | degC | tasmin | ETCCDI |
| `TX90p` | Warm days (Tmax above the 90th percentile) | % | tasmax | ETCCDI; leave-one-year-out in the baseline |
| `TX10p` | Cool days (Tmax below the 10th percentile) | % | tasmax | ETCCDI; leave-one-year-out in the baseline |
| `TN90p` | Warm nights (Tmin above the 90th percentile) | % | tasmin | ETCCDI; leave-one-year-out in the baseline |
| `TN10p` | Cool nights (Tmin below the 10th percentile) | % | tasmin | ETCCDI; leave-one-year-out in the baseline |

## Heat and cold spells

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `WSDI` | Warm spell duration index | days | tasmax | ETCCDI |
| `CSDI` | Cold spell duration index | days | tasmin | ETCCDI; leave-one-year-out in the baseline |
| `SU25` | Summer days (Tmax > 25 degC) | days | tasmax | ETCCDI |
| `TR20` | Tropical nights (Tmin > 20 degC) | days | tasmin | ETCCDI |
| `HWN` | Number of heatwaves | heatwaves | tasmax | ET-SCI, threshold Tmax above the 90th percentile; leave-one-year-out in the baseline |
| `HWF` | Days in heatwaves | days | tasmax | ET-SCI, threshold Tmax above the 90th percentile; leave-one-year-out in the baseline |
| `HWD` | Longest heatwave | days | tasmax | ET-SCI, threshold Tmax above the 90th percentile; leave-one-year-out in the baseline |
| `HWI` | Mean heatwave intensity above the threshold | degC | tasmax | project definition: mean excess above the threshold; ET-SCI HWM gives the temperature itself |

## Temperature variability

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `DTR` | Mean diurnal temperature range | degC | tasmax, tasmin | ETCCDI |

## Agricultural climate

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `GDD` | Growing degree days (base 10 degC, upper limit 30 degC) | degree days | tasmax, tasmin | McMaster and Wilhelm 1997, method 2; limits for maize |

## Water balance

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `PET` | Annual potential evapotranspiration (Hargreaves) | mm | tasmax, tasmin | Hargreaves and Samani 1985 |
| `WB` | Annual rainfall minus potential evapotranspiration | mm | pr, tasmax, tasmin | P - PET, Hargreaves |
| `AI` | Aridity index (rainfall / potential evapotranspiration) | 1 | pr, tasmax, tasmin | UNEP 1997 classes; PET by Hargreaves |
| `PETpm` | Annual potential evapotranspiration (FAO-56 Penman-Monteith) | mm | tasmax, tasmin, vp | Allen and others 1998 (FAO-56) |
| `WBpm` | Annual rainfall minus potential evapotranspiration (Penman-Monteith) | mm | pr, tasmax, tasmin, vp | P - PET, Allen and others 1998 (FAO-56) |
| `AIpm` | Aridity index (rainfall / Penman-Monteith evapotranspiration) | 1 | pr, tasmax, tasmin, vp | UNEP 1997 classes; PET by Allen and others 1998 (FAO-56) |

## Meteorological drought

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `SPI12` | 12-month standardised precipitation index | 1 | pr | McKee and others 1993; WMO-No. 1090 |
| `SPEI12` | 12-month standardised precipitation-evapotranspiration index | 1 | pr, tasmax, tasmin | Vicente-Serrano and others 2010 |
| `SPI` | Monthly SPI over 1, 3, 6, 9, 12, 24 or 48 months | 1 | pr | McKee and others 1993; WMO-No. 1090 |
| `SPEI` | Monthly SPEI over 1, 3, 6, 9, 12, 24 or 48 months | 1 | pr, tasmax, tasmin | Vicente-Serrano and others 2010 |

## Agricultural drought

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `SSMI` | Standardised soil moisture index (0-1 m) and soil moisture percentile | 1 | swvl, pr | Hao and AghaKouchak 2013 |
| `soil_moisture` | Soil moisture, 0-1 m | % | swvl, pr | ERA5 |

## Atmospheric stress

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `humidity` | Relative humidity from monthly means | % | tas, tdew | Allen and others 1998 (FAO 56) |
| `vpd` | Vapour pressure deficit from monthly means | hPa | tas, tdew | Allen and others 1998 (FAO 56) |

## Rainy season

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `dry_spells` | Dry spells inside the fixed rainy season | days | pr | project definition |
| `season_onset` | Onset, cessation, length and false onset of the rains | day | pr | after Sivakumar 1988 (onset) and soil water balance (cessation) |

## Human heat

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `HIx` | Annual maximum of the daily heat index | degC | tasmax, vp | Rothfusz 1990 (US National Weather Service) |
| `HIge41` | Days with a heat index of 41 degC or more | days | tasmax, vp | Rothfusz 1990; level 'danger' of the US National Weather Service |
| `WBx` | Annual maximum of the daily wet-bulb temperature | degC | tasmax, vp | Stull 2011 |
| `UTCI` | Universal thermal climate index | degC | utci | Bröde and others 2012 |

## Livestock heat

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `THIx` | Highest daily temperature-humidity index of the year | 1 | tasmax, tasmin, vp | Thom 1959, as used by Thornton and others 2021 |
| `THI72` | Days of moderate heat stress for cattle and sheep (THI of 72 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI78` | Days of high heat stress for sheep (THI of 78 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI79` | Days of high heat stress for dairy cattle, goats and pigs (THI of 79 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI81` | Days of high heat stress for poultry (THI of 81 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI82` | Days of high heat stress for beef cattle (THI of 82 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI84` | Days of extreme heat stress for pigs (THI of 84 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI85` | Days of extreme heat stress for poultry (THI of 85 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI89` | Days of extreme heat stress for dairy cattle and goats (THI of 89 or more) | days | tasmax, tasmin, vp | Thornton and others 2021, table 1 |
| `THI79L` | Longest run of days with high heat stress for dairy cattle, goats and pigs (THI of 79 or more) | days | tasmax, tasmin, vp | limit of Thornton and others 2021, table 1; run length defined for this project |
| `THI79I` | Mean excess of the temperature-humidity index above 79 on days of high heat stress | 1 | tasmax, tasmin, vp | limit of Thornton and others 2021, table 1; mean excess defined for this project |

## Compound

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `HDM` | Hot and dry months | months | pr, tasmax | project definition, after Zscheischler and Seneviratne 2017 |
| `HHD` | Hot and humid days (wet-bulb temperature of 28 degC or more) | days | tasmax, vp | Stull 2011; threshold chosen for this project |

## Vegetation

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `NDVI` | Greenness of the vegetation (NDVI) in the growing season, 1982-2022 | 1 | ndvi | Li and others 2023 (data); White and others 1997 (growing season) |
| `VCI` | Vegetation Condition Index, and share of months with poor vegetation | % | ndvi | Kogan 1995 |

## Recurrence

| Id | Name | Unit | Data | Reference |
|---|---|---|---|---|
| `return_levels` | Return levels and return periods of annual extremes | unit of the index | index | Hosking and Wallis 1997 |

Data: `pr` rainfall, `tasmax` and `tasmin` daily maximum and minimum temperature, `tas` mean temperature, `tdew` dew point, `vp` vapour pressure, `swvl` soil moisture, `ndvi` greenness of the vegetation.
