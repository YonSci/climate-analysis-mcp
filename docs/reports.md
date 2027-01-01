# Reports and maps

The commands run in PowerShell from the project folder.

## Reports

A report is one analysis as PDF (A4), one offline HTML file and an editable Word file, with the same text, numbers, tables, maps and references in all three.
From Claude, use the tool `generate_report`. From PowerShell:

    .venv\Scripts\python -m climate.report make --region Kenya
    .venv\Scripts\python -m climate.report make request.json                          # all options, see below
    .venv\Scripts\python -m climate.report make --results variability/ken/rainfall_annual_1981_2025_hamed_rao.nc   # existing results only
    .venv\Scripts\python -m climate.report check REPORT_ID                            # check a saved report again
    .venv\Scripts\python -m climate.report review REPORT_ID --reviewer "Name" --role "Climatologist" --decision approve --note "What was reviewed"
    .venv\Scripts\python -m climate.report review REPORT_ID ... --ai-section-read     # also needed if the report has an AI-assisted section
    .venv\Scripts\python -m climate.report authorise REPORT_ID --by "Other name" --role "Head of unit"

`generate_report` returns a `job_id`. Ask `job_status` until the state is `finished`; the answer holds the file paths, findings, coverage, gaps and check results. `validate_report(report_id)` checks a saved report again.

Example of a request (tool arguments and `request.json` are the same; only `region` is required):

    {"title": "Rainfall variability, extremes and drought across Africa", "region": "Africa", "mode": "analyze",
     "seasons": ["annual", "MAM", "JJAS", "OND", "DJF"], "indicators": ["rainfall", "rainfall_cv", "PRCPTOT", "CDD", "Rx5day", "R95p", "SPI12", "dry_spells"],
     "profile": "assessment", "formats": ["pdf", "html", "docx"], "allow_partial": true}

| Argument | Meaning |
|---|---|
| `mode` | `analyze` reuses current results and calculates missing ones. `existing` takes `results` (files below `outputs/`, or ids of finished jobs), calculates nothing, and refuses results made from other input files or settings. A chosen file is never replaced by another one. Other stored results that are also needed (for example the yearly SPI-12 next to the monthly one) are named as additional in the answer, in the report and in `manifest.json` |
| `template` | A kind of report, see below. It sets indicators, seasons, title and question |
| `period`, `reference`, `dates` | For the describing reports, see below |
| `month` | For the bulletin: `YYYY-MM`; default the last month on disk |
| `exposure` | For `risk_evidence`: name of a table in `data/exposure/`, see below |
| `region` | `Africa`, a country, a country group, `bbox:south,west,north,east` or `area:NAME` for the outline in `data/areas/NAME.geojson` |
| `baseline` | Reference period, default 1981-2010. Another one needs at least 30 years, must begin before 1985 (trends are repeated from 1985) and leave 10 later years, for example `[1984, 2013]` |
| `comparison`, `trend_period` | Always the years after the baseline, and all years from its first; other years are refused, not changed. For other years use the template `recent_conditions` or `period_comparison`, or the tool `compare_periods` |
| `seasons`, `indicators` | See `list_available`; the defaults depend on `profile` and `subject` |
| `subject` | `rainfall` (default), `temperature` or `both`: the standard indicators when none are named. Title, question and last year follow the indicators |
| `profile` | `brief` (short, no annex), `assessment` or `technical` (more indices) |
| `formats` | Any of `pdf`, `html`, `docx` |
| `allow_partial` | `true`: a missing indicator becomes a named gap in a draft. `false`: no report without it |
| `title`, `question`, `include_annex` | Texts of the title page and scope; annexes on or off |
| `audience`, `language`, `map_style` | Kept with the report. The text is the same for every audience, in English, with publication maps |

### Kinds of report

| `template` | Content |
|---|---|
| `climatology` | Usual rainfall and temperature, yearly cycle, start of the rains |
| `trend` | Trends of means and extremes, and whether they hold from 1985 on |
| `rainfall_variability` | Year-to-year and seasonal rainfall variation, dry spells |
| `temperature` | Means, hot days and nights, heatwaves |
| `drought` | Frequency, severity, length, area and recovery time, with and without evaporation |
| `agricultural` | Start and length of the season, dry spells, heat, water balance |
| `hydroclimate` | Rainfall, evaporation and the balance between them |
| `extremes` | Heavy rain, dry spells, heat, return levels |
| `country_profile` | Overview of one country |
| `risk_evidence` | Hazards next to your own table of exposure and vulnerability. No risk score is calculated |
| `bulletin` | One month compared with normal, 1 to 2 pages |
| `livestock` | Days of heat stress of cattle, goats, sheep, pigs and poultry, with trends; rainfall and drought next to it |
| `climate_change` | Tested changes of rainfall, temperature and extremes over the whole record |

Four kinds describe a period and test nothing, so the limits for trends (10 later years, a baseline that begins before 1985) do not apply. Each of them says what it can not show.

| `template` | Needs | Content |
|---|---|---|
| `climate_normals` | nothing; `baseline` for other years, at least 30 | Means by month, season and region, with the range of single years |
| `recent_conditions` | `period`, 1 to 9 years after the baseline; default the last five | Differences from the baseline, each year on its own, and how often the baseline had a run of as many years with a lower mean |
| `period_comparison` | `period` and `reference` (at least 5 years), any years on disk | The same for two periods of your choice. Short or overlapping periods are named as a limit |
| `event` | `dates`: first and last day, at most 366 days | Rainfall, dry days and temperature of these days against the same days of the other years, with ranks. Normal leaves out the year of the event |

    .venv\Scripts\python -m climate.report make --region Kenya --template recent_conditions --baseline 1991 2020 --period 2021 2025
    .venv\Scripts\python -m climate.report make --region Kenya --template period_comparison --period 2016 2025 --reference 1991 2010
    .venv\Scripts\python -m climate.report make --region Kenya --template event --dates 2024-04-20 2024-05-10

The `drought` report compares SPI over 1, 3, 6, 12 and 24 months and SPEI over 3 and 12 months (`drought_scales`).

They are defined in `climate/report/templates.yaml`. `profile` sets the depth: `brief` has only summary, findings, main figures, recommendations and conclusions; `assessment` has all sections; `technical` adds more tables.

The sections are: executive summary, key findings, introduction and objectives, study area, data sources and quality, methodology, climatology, year-to-year variability, climate extremes (with drought and rare events), trends and period comparisons, cross-dataset validation, uncertainty and confidence, regional comparisons, exposure and vulnerability, sectoral implications, evidence-based recommendations, limitations, conclusions, references and annexes. A section without results is left out, except cross-dataset validation, which then says that there is no comparison.

**Confidence** of each finding follows fixed rules from the test and the data behind it. It is never "high", because no finding has been confirmed with national station records.

**Exposure table:** a CSV file with the columns `place,indicator,value,unit,year,source`, for example `Kenya,Rural population,71,%,2020,National census`. The values are shown with their source, and are neither checked nor combined with the hazards.

`REPORT_ID` is the folder name: date, area (when the title does not name it) and title, for example `2026-12-29_Rainfall-variability-extremes-and-drought-Kenya`; a second report with the same title on the same day ends in `_2`.

Files of a report, in `outputs/reports/REPORT_ID/`: `REPORT_ID.pdf`, `REPORT_ID.html`, `REPORT_ID.docx`, `statistics.csv` (every number with place, period, unit, coverage and source), `figures-and-maps/` (PNG; charts also as SVG), `REPORT_ID.zip` (everything), and in `audit/`: `report.json` (the one record behind all formats), `evidence.json` (sentence to numbers), `manifest.json` (inputs, settings, versions, checksums, command), `validation.json` and `request.json`. Making a report again never overwrites an old one. Reports made before version 1.9 keep their old names and can still be checked.

States: `blocked` (a critical check failed, no report is made; the folder keeps the request, the reasons and all checks up to there), `draft_partial` (something is missing or a format failed; the title page says so), `ready_for_review` (all automatic checks passed), `changes_requested` or `reviewed` (a person recorded a review on the command line, and the files have not changed since), `approved` (a released revision) and `changed_after_approval`.

### Clearance

Data quality → calculation → evidence → publication checks → scientific review → authorisation. The first four are results of the automatic checks; `validate_report` shows all six and what comes next. `authorise` runs every check again and needs an approving review of exactly these files by another person. It writes a new revision `outputs/reports/approved/REPORT_ID_rev1/` with the names on the first page, read-only files and `SHA256SUMS.txt`. `audit/clearance.json` lists every step; each entry holds the checksum of the one before, so a changed or removed entry shows.

This is a record, not a login: the program runs on one computer and can not check who types a name, and the owner of the computer can remove the write protection. An assistant has no tool for review or authorisation. An organisation that needs verified signatures should sign the approved PDF.

How the text is made: fixed sentences with gaps that only stored numbers can fill. A digit written by hand in a sentence stops the report. No language model writes any part of a report, with one exception that you have to ask for: the section "Synthesis (AI-assisted)". The program inserts and checks its numbers; its reasoning is left for a person to review. See [interpretation.md](interpretation.md). "Detected" for a regional mean uses Benjamini-Hochberg (10 %) over all regional trends of the report; "sensitive" means the trend is not confirmed from 1985 on.

| Problem | What to do |
|---|---|
| "No Edge or Chrome found" | PDF needs one of them. Install it, or set `CLIMATE_MCP_BROWSER` to its full path. HTML and Word are still made |
| `not_checked` for "Word document printed by Word" | Word is not installed. The Word file is made, but its contents list has no page numbers |
| "the stored result is missing or was made from other input files" | Use `mode` `analyze`, or calculate that result again |
| "... is missing for ... Call download_data" | The indicator has no data on disk; it becomes a gap, or an error with `allow_partial` false |
| State `blocked` | Read `reasons` in `audit/validation.json`; usually the input files need `check_data` |
| `validate_report` says files changed | Someone edited a file after the checks. Edit a copy, or make the report again |

## Maps

Maps made with the tool `make_map` go to `outputs/maps/DATE_WORK/`, one folder for each piece of work: give all maps of one request the same `work` text. File names hold the date, area, content and years, for example
`outputs/maps/2026-12-29_Rainfall-trends-in-Kenya/2026-12-29_Kenya_rainfall_MAM_trend-per-decade_1981-2025.png`. Without `work` the folder is `DATE_AREA-maps`. The same map made again on the same day for the same work replaces the earlier file. The naming rules are in `climate/names.py`.

- `style="publication"` works for Africa, countries, groups, boxes and own areas. Areas other than Africa get a locator map.
- `scale`: `fixed` keeps the standard classes, `adaptive` makes classes for this map, `auto` is fixed unless fewer than four classes would show. The answer and the metadata say which was used; compare only maps with the same classes.
- Hatched cells are excluded by the method, grey cells have no data. The result files hold the reason for every cell in the coordinate `exclusion`.
- `make_map_panels` puts 2 to 6 maps on one sheet with one colour key.
- `export_gis` writes a cloud optimized GeoTIFF, web map tiles (zoom 0 to 6) with a legend, and a STAC item into the subfolder `gis`. These files hold no borders.
- `tests/test_products.py` compares maps of made-up data with the pictures in `tests/images`. After an intended change of style, make them again (the command is at the top of the file) and look at each one.

Collection of publication maps of all of Africa, with fixed names (180 x 205 mm; 600 dpi PNG, PDF, WebP, caption, metadata), in `outputs/publication/`:

    .venv\Scripts\python -m climate.publication reference        # the four reference maps
    .venv\Scripts\python -m climate.publication all --workers 3   # the whole collection, about 15 minutes
    .venv\Scripts\python -m climate.publication indices/africa/CDD_1981_2025.nc CDD --years 2011 2025
    .venv\Scripts\python tests\publication_proofs.py              # before/after, colour vision, contact sheets
    .venv\Scripts\python tests\qa_publication.py                  # compares every map with its source file
