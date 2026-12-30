# Climate risk evidence

A drought index or a rainfall anomaly is a **hazard**, not a risk. `assess_risk` keeps four things apart:

| Part | Meaning | Comes from |
|---|---|---|
| Hazard | Climate conditions that can do harm, compared with the past of the same place | This program |
| Exposure | People, land or assets that are where the hazard happens | You, with source |
| Vulnerability | How easily they are harmed, and how little they can cope | You, with source |
| Risk | All three together | A relative ranking, only when you ask for it |

## Domains

| Domain | Hazards | Not covered |
|---|---|---|
| Agriculture | Drought (SPI-12, longest dry spell), heat (days in heatwaves) | Planting calendars, yields |
| Water resources | Drought (SPI-12, rainfall minus evaporation) | Basins, streamflow, reservoirs, demand |
| Floods | Heavy rain (wettest day, wettest five days) | Terrain, drainage, rivers: heavy rain is not a flood |
| Health | Heat (days in heatwaves, hottest day) | Humidity, health records |
| Food security | Drought (SPI-12, longest dry spell) | Crop conditions, IPC/CH, markets, conflict |
| Infrastructure | Heavy rain, heat | Design thresholds, station records |

`list_risk_domains` gives the same with examples of exposure and vulnerability data. The definitions are in `climate/risk_domains.yaml`.

## Use

1. *"Using the climate tools, assess the climate hazards for agriculture in Kenya, Uganda, Ethiopia, Somalia and Rwanda."* The folder `outputs/risk/DATE_WORK/` holds the hazard and an empty form.
2. Fill in the form and save it in `data/exposure/`, for example as `agriculture.csv`. Columns: `component,place,indicator,value,unit,year,source,higher_means`. `higher_means` says whether a higher value makes the risk larger (`more`) or smaller (`less`).
3. *"... the same with the data agriculture."* The parts now stand side by side, in separate files.
4. *"... and combine them into a relative ranking."* This needs all parts for at least five regions.

A figure without unit, year or source, a negative value, a share above 100 %, a place given twice or a changed unit is refused with its line. The program can not know whether a figure is right.

## Method

- **Score of a year, 0 to 1:** the percentile p of the regional value among the years 1981-2010 of the same region gives (p - 50) / 40, cut to 0 to 1, or the mirror image where low values are harmful. A hazard with two indicators takes their mean.
- **Event:** a year with a score of 0.6 or more. **Frequency** = share of the years after 2010 that were events. **Severity** = mean score of the events. **Hazard score** = frequency x severity. The reference score is the same for 1981-2010.
- **Relative score** = 100 x frequency x severity x exposure x vulnerability. Shares are used as they are, other figures are divided by the largest one among the regions, so no region gets zero only because it is the lowest. Vulnerability is the mean of its indicators with equal weights. Each exposure indicator gets its own ranking; different units are never added up.
- **Range of ranks:** the ranking is repeated with event limits of 0.5 and 0.7 and without each vulnerability indicator. Use a rank only as far as this range allows.

## Limits

- The hazard shows how unusual the recent years were for each place. A desert and a wet country can have the same drought score.
- It uses the mean of each region, which hides local extremes. Use smaller areas where that matters.
- Fifteen years give a frequency in steps of about 7 %.
- The weights, the limit of 0.6 and the equal treatment of indicators are choices of this project. They were not calibrated with recorded losses.
- The ranking is no probability, no expected loss and no forecast.
