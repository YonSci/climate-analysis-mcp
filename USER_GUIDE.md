# Africa climate server: user guide

You ask Claude a question in plain language. Claude calls this server, which does the calculation on your computer, saves the result files and gives Claude a short summary. You do not write code or call the tools yourself.

**Contents:** [Start](#1-start-using-it) · [What to ask](#2-what-to-ask) · [Regions, seasons and years](#3-regions-seasons-and-years) · [Results](#4-where-the-results-are) · [Reading a map](#5-reading-a-map) · [New data](#6-downloading-new-data) · [Cautions](#7-before-you-use-a-result) · [Problems](#8-if-something-goes-wrong) · [Reports](#9-making-a-report) · [Tool list](#10-the-twelve-tools)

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

**Extreme indices**
- "Calculate the longest dry spell and the wettest five days for Ghana."
- "How many days of 35 °C or more does Chad have now, compared with 1981-2010?"
- "Longest dry spells inside the main rainy season in Malawi."

**Maps**
- "Make a map of the mean, and one of the change since 1981-2010, from that result. Also save a PDF."
- "Make these maps under the work name 'Rainfall trends in Kenya'." (The name of the folder; without it Claude chooses one.)

| Index | Meaning |
|---|---|
| `PRCPTOT` | Rainfall on wet days, mm a year |
| `R1mm`, `R20mm` | Days with at least 1 mm, or 20 mm |
| `SDII` | Mean rainfall per wet day |
| `Rx5day` | Wettest five days in a row |
| `R95p`, `R95pTOT` | Rain on very wet days, in mm, or as % of the year |
| `CDD` | Longest dry spell, continuing across 31 December |
| `CDDcal` | The same, split at 31 December as in the earlier district notebooks |
| `SPI12` | 12-month rainfall anomaly (January-December) |
| `SPEI12` | The same for rainfall minus evapotranspiration |
| `TXx` | Hottest day of the year |
| `TXge35` | Days of 35 °C or more |
| `WSDI` | Days in warm spells |

## 3. Regions, seasons and years

**Regions**
- All of Africa: "Africa".
- A country: "Kenya", "DRC", or its code such as "KEN".
- A group: "ECOWAS", "SADC", "IGAD", "EAC", "Sahel", "East Africa", "West Africa", "Southern Africa" and others. `list_available` shows them all.
- A box in degrees, in the order south, west, north, east: `bbox:12,-15,17,35`.

"Sahel" is a group of ten whole countries, without Sudan. It includes desert and wetter southern areas. For the Sahel belt itself, ask for the box `bbox:12,-15,17,35`.

There are no district results.

**Seasons:** annual, MAM, JJAS, OND, DJF, FMAM (Belg) and ONDJ (Bega). DJF and ONDJ carry the year of their January, so they start in 1982.

**Southern Africa:** one rainy season covers two calendar years. For annual rainfall and rainfall indices, add "use a rainfall year starting in July".

**Years:** without an end year, the analysis runs to the last complete year on disk. The baseline is always 1981-2010.

## 4. Where the results are

Everything is in the folder `outputs` inside the project folder.

| Folder | Content |
|---|---|
| `maps` | One folder for each piece of work, with the date and its name, for example `2026-12-29_Rainfall-trends-in-Kenya`. All maps of your request are in it, and each file name has the date, area, content and years |
| `variability\<region>` | Mean, variability, change and trend per grid cell (`.nc`), and the regional yearly values (`_series.csv`, opens in Excel) |
| `indices\<region>` | Yearly values of each index |
| `drought\<region>` | Drought frequency, severity and duration (`.nc`), and the share of the area in drought in every month (`.csv`) |
| `rainy_season\<region>` | Dry spells in the rainy season |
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
- **Cooling on the coast around Luanda** may be a fault in AgERA5.
- **Temperature** has not been compared with station records.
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

    .venv\Scripts\python -m climate.report review REPORT_ID --reviewer "Name" --note "What was reviewed"

## 10. The twelve tools

Claude chooses these for you. The names help if you want to be exact.

| Tool | Purpose |
|---|---|
| `list_available` | Data, regions, indices and results on disk |
| `download_data`, `check_data` | Fetch and check data |
| `analyze_variability` | Mean, variability, change and trend |
| `compute_index` | Extreme indices, SPI-12 and SPEI-12 |
| `analyze_drought` | Drought events and area in drought from monthly SPI over 1 to 48 months |
| `analyze_rainy_season` | Dry spells inside the rainy season |
| `make_map` | Map of a result file |
| `generate_report`, `validate_report` | Make a report, or check a saved one |
| `job_status`, `cancel_job` | Follow or stop background work |
