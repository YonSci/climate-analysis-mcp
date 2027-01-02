# Tests

The tests run on made-up data, so nobody needs the download. Each kind can be run alone:

| Kind | Command | What it covers |
|---|---|---|
| Unit | `python -m pytest -m unit` | Single rules and functions |
| Integration | `python -m pytest -m integration` | Files, jobs, reports and the server together |
| Scientific | `python -m pytest -m scientific` | Results against known answers, SciPy or a plain recalculation |
| Publication | `python -m pytest -m publication` | Maps against stored pictures, sheets, print layout, report templates |
| Performance | `python tests/benchmark_africa.py` | Time and memory for all of Africa; needs the full record, so it does not run on GitHub |

A test file belongs to one kind (`tests/conftest.py`). GitHub runs all but the performance tests on Windows and Linux for every pull request.
On a computer with 16 GB or less, run one file at a time.

## Acceptance tests

| Required | Where | What is shown |
|---|---|---|
| Very small and zero p-values | `test_required.py`, `test_climate.py` | The same cells as SciPy's Benjamini-Hochberg procedure, with p-values of 0, 5e-324 and 1e-300, and with ties |
| CDDcal with different wet months | `test_required.py`, `test_quality.py` | A file of its own for each request, right values, and earlier files unchanged byte for byte |
| Shifted coordinates, same shape | `test_required.py`, `test_quality.py` | A shift of a whole or half a cell stops the calculation, and no file is written |
| Half of the area without data | `test_required.py` | 50 % is reported by the index, variability, climatology and trend tools |
| Temperature report without rainfall | `test_products.py` | A complete report, with no rainfall file on the computer |
| Report from existing results | `test_report.py` | Exactly the supplied files, with their SHA-256; changed input data are refused |
| Failed data validation | `test_products.py` | A blocked audit that names the year, and that a later good report leaves unchanged |
| SPI of several data sets | `test_required.py`, `audit_spi_datasets.py` | SPI-3 and SPI-12 of each data set equal SciPy's; with real CHIRPS and GPCC data at 8 places |
| Leap years and calendars | `test_required.py` | Annual totals, December-February and dry spells over 29 February; observations without 29 February are refused, and models with a 365-day calendar are counted in that calendar |
| Comparison of maps | `test_required.py`, `test_products.py` | One set of classes on a sheet, in any order of the maps; the same fixed classes on single maps |
| Reproducibility | `test_required.py` | Equal values and signatures in a second run, also with another number of processes |
| Changed method | `test_required.py`, `test_quality.py` | Old results are calculated again; see below |
| Cancelled job | `test_required.py`, `test_quality.py` | The process and its workers have ended, no result file is left, and the same request works again |
| Penman-Monteith, usual rainy season, support of the rainfall data | `test_phase2.py` | Examples 8 and 18 of FAO-56; made-up seasons found on the right days, also across New Year; the weakest of the four points decides |
| All of Africa | `benchmark_africa.py` | [performance.md](performance.md) |
| River basins and provinces | `test_catalogue.py` | Parts of a basin add up to the basin, and a province stays inside its country of the UN boundaries |
| Vegetation | `test_vegetation.py` | The same means, condition index and trend as a plain recalculation month by month, and values of the source on the right cells |
| Third review: classes in GIS files, stored results | `test_review3.py` | Smaller copies of classes hold only classes that exist; another height, method, library or content of an input file leads to a new calculation |
| Weather stations, search windows, HTTP | `test_stations.py` | Stations with a known error give back that error; each place is searched around its own season; only this computer can connect |
| Package and website | `test_package.py`, `check_installed.py` | The same packages as the program, data outside the program folder, and no dead link |

## When a calculation is changed

Stored results are used again only if their fingerprint fits: content of the input files, boundaries, settings, libraries and the version number of the method ([methods.md](methods.md)). The number is raised by hand, in `METHODS` of
`climate/analysis.py` or as `method_version` of an index. `tests/method_fingerprints.json` holds a checksum of the code of each calculation, and a test fails when the code changed. Then:

- results can differ: raise the number, then `python tests/test_required.py --accept`
- no result can differ (other wording, faster code): `python tests/test_required.py --accept --same-results`

The checksum of the code does not cover the libraries. Their versions are part of the fingerprint of a result and are written into it, and `requirements.lock` fixes them.

## What the tests do not show

- They compare calculations with other calculations. The comparison with weather stations is a tool of its own (`validate_with_stations`), and its results are in [validation.md](validation.md).
- No tool compares the SPI of two data sets; the test and the audit script do. `compare_datasets` compares rainfall totals and mean temperature.
