# Time and memory for all of Africa

Measured on 31 December 2026 with version 1.14 and the full record (1981-2025, daily, 0.25 degree, about 42,000 land cells): Windows 11 laptop, Intel Core i7-1265U (10 cores), 16 GB of memory,
of which 2.6 to 3.4 GB was free. Other programs and a download were running, so these are times of ordinary use and not the best possible ones. Each request ran once.

| Request for all of Africa | Time | Memory reserved | Largest amount in memory | Processes |
|---|---|---|---|---|
| Rainfall: variability and trend | 32 s | 1.4 GB | 0.7 GB | 1 |
| Maximum temperature: variability and trend | 33 s | 1.4 GB | 0.7 GB | 1 |
| Climatology 1991-2020, March to May | 47 s | 1.9 GB | 1.0 GB | 1 |
| Hot and dry months | 1 min 18 s | 2.9 GB | 2.0 GB | 1 |
| Drought events from monthly SPI-12 | 2 min 07 s | 2.3 GB | 1.5 GB | 1 |
| Dry spells and 5-day rainfall, from daily data | 2 min 54 s | 2.7 GB | 2.2 GB | 5 |
| SPI-12 for each year, from daily data | 4 min 50 s | 2.6 GB | 2.2 GB | 5 |

- **Memory.** Have about 3 GB free for a request for all of Africa. The number of processes and the size of the blocks follow the free memory at the start: with less of it, index calculations use fewer processes and take longer.
- **One at a time.** The server runs one calculation at a time. Downloads may run next to it.
- **The first run is slower.** Requests from monthly values (variability, climatology, drought, hot and dry months) use stored monthly sums. They existed here; after a download they are made once, which is not in these times.
- **Again.** A finished yearly index is used again if its input, settings and method are unchanged.

Measure your own computer with `python tests/benchmark_africa.py`. It writes to `outputs/benchmark` and does not touch stored results.
