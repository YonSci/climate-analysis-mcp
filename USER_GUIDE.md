# Africa climate server: user guide

You ask Claude a question in plain language. Claude calls this server, which does the calculation on your computer, saves the result files and gives Claude a short summary. You do not write code or call the tools yourself.

**Contents:** [Start](#1-start-using-it) · [What to ask](#2-what-to-ask) · [Regions, seasons and years](#3-regions-seasons-and-years) · [Results](#4-where-the-results-are) · [Reading a map](#5-reading-a-map) · [New data](#6-downloading-new-data) · [Cautions](#7-before-you-use-a-result) · [Problems](#8-if-something-goes-wrong) · [Reports](#9-making-a-report) · [Tool list](#10-the-thirty-nine-tools)

## 1. Start using it

Install and register the server once, as described in `README.md`. Then:

1. Open VS Code and the folder you work in. If you are asked whether you trust the folder, say yes.
2. Open Claude Code and start a **new** conversation. A conversation that was already open does not see a newly added or updated server.
3. Type `/mcp`. The list should show **climate** as connected.
4. Ask: *"Using the climate tools, list what data is available."*
5. The first time, Claude Code asks permission to use a climate tool. Allow it.

You never start the server yourself. Claude Code starts it when needed.

If you start `server.py` in a terminal, it prints nothing and waits. That is normal: it is waiting for Claude.

## 2. What to ask

Say **what**, **where**, **which season** and **which years**. Starting with "Using the climate tools" makes sure Claude uses the server and not general knowledge.

**Trends and variability** (rainfall, maximum, minimum and mean temperature)
- "Using the climate tools, how has June-September rainfall in the Sahel changed since 1981? Make a map."
- "What is the trend in annual maximum temperature in Kenya, in °C per decade?"
- "How much does March-May rainfall vary from year to year in East Africa?"
- "Repeat that trend starting in 1985."

**Drought**
- "Analyse drought in Zambia for 2011-2025: how often, how long and how severe?"
- "Map SPI-12 for southern Africa in 2024."
- "Map the 3-month SPI of July to September 2025 for the Sahel."
- "How much of Kenya was in drought in each month of 2025, by SPI-6?"
- "Compare SPI-12 and SPEI-12 for Ethiopia, and tell me how much warming adds to drought."
- "Does the change in SPEI-12 for Ethiopia depend on the evapotranspiration formula? Run Hargreaves and Penman-Monteith."
- "Map how well other data support the rainfall data in Africa."

**Extreme indices**
- "Calculate the longest dry spell and the wettest five days for Ghana."
- "How many days of 35 °C or more does Chad have now, compared with 1981-2010?"
- "Longest dry spells inside the main rainy season in Malawi."
- "How rare was the wettest day of 2019 in Mozambique?" (The answer gives return periods. It is not design rainfall.)
- "Which indicators are there for heat, and how is each one defined?"

**Rainy season and single months**
- "When does the rainy season start and end in Senegal, and has this changed?"
- "When does the rainy season normally start in East Africa, and where are there two seasons?"
- "How often does the season in Kenya begin with a false start?"
- "Compare last month in Ethiopia with normal." (Download the present year first.)

**Maps**
- "Make a map of the mean, and one of the change since 1981-2010, from that result. Also save a PDF."
- "Make these maps under the work name 'Rainfall trends in Kenya'." (The name of the folder; without it Claude chooses one.)
- "Put the maps of 1981-1995, 1996-2010 and 2011-2025 on one sheet with one colour key."
- "Use fixed classes, so I can compare it with the map of Uganda." (Or "classes that fit this map".)
- "Export that result as GeoTIFF for QGIS."

| Index | Meaning |
|---|---|
| `PRCPTOT` | Rainfall on wet days, mm a year |
| `R1mm`, `R10mm`, `R20mm` | Days with at least 1, 10 or 20 mm |
| `SDII` | Mean rainfall per wet day |
| `Rx1day`, `Rx5day` | Wettest day, wettest five days in a row |
| `R95p`, `R95pTOT` | Rain on very wet days, in mm, or as % of the year |
| `R99p`, `R99pTOT` | The same for extremely wet days |
| `CDD` | Longest dry spell, continuing across 31 December |
| `CDDcal` | The same, split at 31 December as in the earlier district notebooks |
| `CWD`, `DSF`, `WSF` | Longest wet spell; number of dry spells and of wet spells |
| `SPI12` | 12-month rainfall anomaly (January-December) |
| `SPEI12` | The same for rainfall minus evapotranspiration |
| `TXx` | Hottest day of the year |
| `TXge35` | Days of 35 °C or more |
| `WSDI`, `CSDI` | Days in warm spells, in cold spells |
| `TX90p`, `TN90p`, `TX10p`, `TN10p` | Share of warm days, warm nights, cool days, cool nights |
| `HWN`, `HWF`, `HWD`, `HWI` | Heatwaves (3 hot days or more): number, days, longest, intensity |
| `TR20`, `SU25`, `DTR` | Nights above 20 °C, days above 25 °C, difference between day and night |
| `PET`, `WB`, `AI`, `GDD`, `HDM` | Potential evapotranspiration, rainfall minus it, their ratio, growing degree days, hot and dry months |
| `HIx`, `HIge41`, `WBx`, `HHD` | Humid heat for people. These need the extra download `agera5_humidity` |
| `THI72`, `THI78`, `THI79`, `THI81`, `THI82`, `THI84`, `THI85`, `THI89`, `THIx`, `THI79L`, `THI79I` | Heat stress of farm animals by species. Same extra download |

Ask "list the indicators" for all of them, with definitions.

## 3. Regions, seasons and years

**Regions**
- All of Africa: "Africa".
- A country: "Kenya", "DRC", or its code such as "KEN".
- A group: "ECOWAS", "SADC", "IGAD", "EAC", "Sahel", "East Africa", "West Africa", "Southern Africa" and others. `list_available` shows them all.
- A box in degrees, in the order south, west, north, east: `bbox:12,-15,17,35`.

- A river basin: `basin:Niger`, or a part of one such as `basin:Nile/Blue Nile 1`. Ask: *"... list the sub-basins of the Zambezi."*
- A province (first administrative level): `province:Kenya/Turkana`. Ask: *"... list the provinces of Ethiopia."* A province or basin of a few grid cells shows the climate of its surroundings. Both need one download: *"... download the areas."*
- Your own area. Ask: *"Using the climate tools, add the area in D:\maps\tana.kml and call it Upper Tana."* Then use `area:Upper_Tana` like a country. GeoJSON, KML, KMZ, GeoPackage and Shapefile (`.shp`, or a `.zip` with its `.shx`, `.dbf` and `.prj`) work.
- Many areas from one file: *"... add one area for each value of the column BASIN in D:\maps\basins.zip."*
- One place: `point:-1.29,36.82` (latitude first, then longitude). Its values are those of its grid cell, about 28 km wide, not of a station. A place gets tables and a chart, but no map and no report.
- Several at once: *"... compare rainfall and heat in Kenya, Uganda, area:Upper_Tana and point:-1.29,36.82."* The tables and charts are in `outputs/profiles/`.

"Sahel" is a group of ten whole countries, without Sudan. It includes desert and wetter southern areas. For the Sahel belt itself, ask for the box `bbox:12,-15,17,35`.

There are no district results.

**Seasons:** annual, MAM, JJAS, OND, DJF, FMAM (Belg) and ONDJ (Bega). DJF and ONDJ carry the year of their January, so they start in 1982.

**Southern Africa:** one rainy season covers two calendar years. For annual rainfall and rainfall indices, add "use a rainfall year starting in July".

**Years:** without an end year, the analysis runs to the last complete year on disk. The baseline is 1981-2010.

**Another baseline:** add for example "use the baseline 1991-2020". It needs at least 30 years. The results get the years in their file names (`_base1991-2020`), so they never replace the usual ones, and maps show the baseline of their file. After 2020 there are only a few years, so a "change since the baseline" then shows recent weather and not a change of climate; the answer says so. A report needs ten years after its baseline, so its baseline must end in 2015 or earlier (with data to 2025).

**Decades and free periods:** "Compare the rainfall of Kenya by decade" or "Compare 1981-1995 with 2011-2025 for the March-May rains, reference 1991-2020". A period needs 5 years, the reference 10. The differences are not tested.

## 4. Where the results are

Everything is in the folder `outputs` inside the project folder.

| Folder | Content |
|---|---|
| `maps` | One folder for each piece of work, with the date and its name, for example `2026-12-29_Rainfall-trends-in-Kenya`. All maps of your request are in it, and each file name has the date, area, content and years |
| `variability\<region>` | Mean, variability, change and trend per grid cell (`.nc`), and the regional yearly values (`_series.csv`, opens in Excel) |
| `indices\<region>` | Yearly values of each index |
| `drought\<region>` | Drought frequency, severity and duration (`.nc`), and the share of the area in drought in every month (`.csv`) |
| `rainy_season\<region>` | Dry spells in the rainy season; its start, end and length |
| `return_levels\<region>`, `monthly\<region>` | Rare events; single months |
| `validation` | Checks against other data |

Each `.nc` file states its data source, years, settings and date.

A calculation runs in the background. A country usually takes from seconds to a few minutes; all of Africa takes longer. Claude checks the job; if it stops before the result is there, ask *"Is the job finished?"*. Only one calculation runs at a time.

## 5. Reading a map

- **Black dots:** the trend is statistically significant.
- **Grey diagonal lines:** not shown or not tested, for example because it is too dry. The legend gives the reason.
- **Trend maps** show the change per decade. **Change maps** show the years after 2010 minus 1981-2010.
- **SPI and SPEI:** -1 or lower is moderate drought, -1.5 severe, -2 extreme.
- **Which SPI length?** The number is the months of rainfall behind each value:

| Length | Use it for |
|---|---|
| 1 month | A dry month; changes quickly |
| 3 or 6 months | Crops, pasture and single rainy seasons |
| 9 or 12 months | A whole year; 12 is the standard and the one in reports |
| 24 or 48 months | Rivers, lakes and groundwater; only one or two events per place in 15 years |

- **Dry season:** below 12 months, a place has no value for months that are normally dry. On maps these areas are hatched. For a season, choose the last month and the length, for example 3 months to September.

**Maps for a publication.** For results of all of Africa, ask: *"Make a publication-style map of that result."* You get a fixed page of 180 × 205 mm with enlarged island views, as a 600 dpi PNG, a PDF and a WebP, with a caption and alt text. The files are in the same folder as your other maps, with `_publication` in the name. For a country, use the standard maps.

## 6. Downloading new data

| Ask | What happens |
|---|---|
| "Download CHIRPS rainfall up to 2026" | Adds missing complete years and the finished months of 2026 |
| "Download AgERA5 up to 2026" | The same for daily maximum and minimum temperature |
| "Download ERA5 monthly up to 2026" | The same for monthly mean temperature |
| "Check the CHIRPS data for 2020-2026" | Looks for missing days, gaps and impossible values |

- What is on disk is skipped. If a download stops, ask again and it continues.
- **Finished months of the present year** are stored apart, in `data\africa\current`. They can be checked, but **the analyses use complete years only**. When the year is complete, ask for the download again and it becomes part of the analyses.
- Publication: final CHIRPS comes in the course of the next month, AgERA5 after about ten days, final ERA5 after about three months.
- Temperature comes from the Copernicus Climate Data Store (CDS), where a request can wait in a queue for a long time. Keep the laptop on and connected.
- Downloads always cover all of Africa.

## 7. Before you use a result

- **Congo Basin:** CHIRPS has very few rain gauges there now. Do not present its drying as established.
- **Early years:** CHIRPS uses ERA5 rainfall for all of 1981 and about half of 1982 and 1984. Repeat important rainfall trends from 1985.
- **Dry spells and heavy rain:** daily CHIRPS amounts are estimates, so these are less certain than monthly and annual totals.
- **Hot days are undercounted.** The maximum temperature of AgERA5 is about 1.6 °C lower than at weather stations, so counts of days above 35 °C are too low.
- **Cooling on the coast around Luanda** may be a fault in AgERA5.
- **Temperature** was compared with public weather stations; no national service has checked it.
- **Mean temperature** is the mean of all hours (ERA5), not the middle of maximum and minimum (AgERA5). It shows faster warming, mostly in the Congo Basin and East Africa, so do not mix the two sources in one comparison.

More detail: [docs/validation.md](docs/validation.md) and [docs/methods.md](docs/methods.md).

## 8. If something goes wrong

| What you see | What to do |
|---|---|
| Claude answers without using the server | Start with "Using the climate tools", and check `/mcp` |
| **climate** is missing from `/mcp`, or failed | Start a new conversation. If it stays, run the installation check below |
| "... is missing for ... Call download_data" | Those years are not on disk: ask Claude to download them |
| "is not complete yet" or "not published yet" | Use an earlier end year |
| "Job ... is still running" | Wait, or say "Cancel that job" |
| Job "stopped" or "failed" | Ask for the same thing again; if it fails again, ask Claude to show the error |
| "Unknown region" | Use the country's name or code, or ask for the list of groups |
| Very slow, or out of memory | Close other programs, or ask for a country in place of all Africa |

Installation check, in PowerShell, from the project folder:

    .venv\Scripts\python -m climate.doctor

To register the server again, use the command under "Connect it to an assistant" in `README.md`.

## 9. Making a report

Ask in plain words. Claude starts the work and tells you when the files are ready; a country takes about 2 minutes, all of Africa about 5.

- "Using the climate tools, make a rainfall and drought report for Kenya."
- "Make a brief report for West Africa as Word file only."
- "Make the full assessment for Africa as PDF, HTML and Word."
- "Make a report for Kenya with the title 'Kenya drought briefing'." (The title becomes the name of the folder and files.)
- "Make a drought report for Zambia." "Make a climate profile of Ghana." "Make the climate bulletin for Ethiopia for November 2026."
- "Check report 2026-12-29_Kenya-drought-briefing again."

You find the files in `outputs/reports/`, in one folder with the date and title, for example `2026-12-29_Kenya-drought-briefing`:

| File | Use |
|---|---|
| `2026-12-29_Kenya-drought-briefing.pdf` | Print or send |
| The same name with `.docx` | Edit in Word |
| The same name with `.html` | Open in a browser, also without internet |
| `statistics.csv` | All numbers, for Excel |
| `figures-and-maps` | All figures and maps as pictures, with date, area and content in the name |
| The same name with `.zip` | Everything in one file |

Look at the status on the first page:

- **Ready for review**: all automatic checks passed. No person has judged the science yet.
- **Draft, incomplete**: something is missing. The box "Coverage and gaps" says what.

If you edit the Word file, save it under another name, because the check compares the original. When an expert has read a report, record it in PowerShell:

    .venv\Scripts\python -m climate.report review REPORT_ID --reviewer "Name" --role "Climatologist" --decision approve --note "What was reviewed"

Use `--decision changes` when something must be corrected first. After an approving review, a second person can release the report. This makes a read-only copy in `outputs/reports/approved/`, with "Approved, revision 1" on the first page:

    .venv\Scripts\python -m climate.report authorise REPORT_ID --by "Other name" --role "Head of unit"

The program records these names but can not check who typed them.

**An interpretation written by Claude.** The text of a report is written by fixed rules. If you want a section that connects the results, ask for it: "Add an interpretation to report 2026-12-29_Kenya-drought-briefing." You get a new report with the section "Synthesis (AI-assisted)"; the first one stays as it is. The program inserts and checks the numbers in this section. It does not check the reasoning, so have an expert read it. To approve such a report, that person adds `--ai-section-read` to the review command above. More in [docs/interpretation.md](docs/interpretation.md).

There are seventeen kinds of report: climatology, trend, climate change assessment, rainfall variability, temperature, drought (with several timescales), agricultural, livestock, hydroclimate, extremes, country profile, risk evidence, monthly bulletin, climate normals, recent conditions, comparison of two periods, and one event. The last four only describe; they test no trend, and say so. Examples: "Report the recent conditions of Kenya, 2021-2025 against 1991-2020." "Compare 2016-2025 with 1991-2010 for Ethiopia." "Make an event report for Kenya, 20 April to 10 May 2024." For risk evidence you can add your own table of exposure; see [docs/reports.md](docs/reports.md).

## 10. The thirty-nine tools

Claude chooses these for you. The names help if you want to be exact.

| Tool | Purpose |
|---|---|
| `list_available` | Data, regions, indices and results on disk |
| `download_data`, `check_data` | Fetch and check data |
| `analyze_variability` | Mean, variability, change and trend |
| `compare_regions` | Profile of one place, or a comparison of up to 20 regions |
| `compare_periods` | Decades or free periods against a reference period |
| `compute_climatology`, `compute_anomaly`, `compute_trend` | Normal, one year against normal, and trend, for years and months you choose |
| `extract_timeseries` | Values of a place as a table for Excel |
| `compare_datasets` | Two data sets side by side; for rainfall also a map of how well gauges and GPCC support each cell |
| `analyze_compound_events` | Heat and drought, or heat and heavy rain months, together |
| `validate_with_stations` | The data against weather stations of NOAA, or against your own stations in a CSV file |
| `assess_data_confidence` | How far the data can be trusted for your region |
| `get_indicator_definition`, `get_dataset_metadata` | What an indicator or a data set is |
| `query_results` | Find earlier results |
| `list_areas` | Names of river basins and provinces |
| `analyze_vegetation` | Greenness of the vegetation 1982-2022, its trend and condition |
| `add_area` | Read an own outline from a file |
| `list_indicators` | All indicators, their definitions, and which can be calculated now |
| `compute_index` | Yearly indices |
| `analyze_drought` | Drought events and area in drought from monthly SPI over 1 to 48 months |
| `analyze_rainy_season` | Dry spells inside the rainy season |
| `analyze_onset` | Start, end and length of the rainy season in every year, searched in fixed months or around the season of each place, or the usual season of the average year |
| `analyze_projection` | Change for 2041-2070 in one climate model |
| `analyze_return_levels` | Events that come once in 2 to 50 years |
| `analyze_month` | One month compared with normal |
| `make_map`, `make_map_panels` | One map, or several on a sheet |
| `export_gis` | Files for GIS and web maps |
| `list_risk_domains`, `assess_risk` | Climate risk evidence for agriculture, water, floods, health, food security or infrastructure |
| `generate_report`, `validate_report` | Make a report, or check a saved one |
| `get_report_evidence`, `add_interpretation` | Read the results of a report, and add an AI-assisted section to a copy of it |
| `job_status`, `cancel_job` | Follow or stop background work |
