# Contributing

Corrections, tests, new indicators and better explanations are welcome.

**Report a problem** with one of the [forms](https://github.com/YonSci/climate-analysis-mcp/issues/new/choose). For a doubtful number, give the request, the region, the years, the result file and what you compared it with.

**Change the program**

1. Install it as in the [README](README.md#install). The tests run on made-up data, so you need no climate data.
2. Make a branch, and keep one subject per pull request.
3. A new yearly indicator with an existing method is one entry in `climate/indicators.yaml`, with its reference. Every new tool or file gets a place in `climate/modules.yaml`. Then run `python -m climate.modules`, which writes the generated pages.
4. Write a test that fails without your change. Compare a calculation with a published example or an independent recalculation, not with its own output.
5. If a calculation changed, follow [docs/testing.md](docs/testing.md#when-a-calculation-is-changed), so that old results are not used again.
6. Run the tests, one file at a time on a small computer: `python -m pytest tests/test_climate.py`.

**Rules of the project**

- Numbers come from the program, never from a language model.
- Limits are stated where the result is shown, not only in the documentation.
- No climate data, UN boundary files or keys in the repository.
- Hazard, exposure, vulnerability and impact stay apart.
