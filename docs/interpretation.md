# The AI-assisted section of a report

Reports are written by fixed rules. If you ask for it, your assistant can add one section that connects the results, "Synthesis (AI-assisted)". A language model writes its sentences. The program inserts every number from the stored results and checks the wording against a list of rules. **The program does not check the reasoning. A person has to do that.**

Without your request nothing changes: a report made without the section is the same as before.

Example: [Rainfall and drought in Kenya (PDF)](examples/2026-12-30_Rainfall-and-drought-in-Kenya_interpreted.pdf), section 3, and [the sentences as the model sent them](examples/2026-12-30_Rainfall-and-drought-in-Kenya_interpreted.interpretation.json). No person has reviewed this example.

## How to use it

Ask your assistant, for example: "Add an interpretation to report 2026-12-30_Rainfall-and-drought-in-Kenya."

1. The assistant reads the results with `get_report_evidence`: for each one its name, value, test, coverage and status, with the limits stated in the report and the writing rules.
2. It sends sentences with gaps to `add_interpretation`. A gap such as `{rainfall.annual.all.recent}` names a stored result.
3. If a sentence breaks a rule, nothing is written. The answer names the sentence, the rule and what to change.
4. If all sentences pass, the program makes a **new** report, `REPORT_ID_interpreted` (then `_interpreted_2`), in the formats of the first one, and runs all checks of a report on it. The first report is not changed.
5. A person reads the section and records a review (see below).

The program never calls a language model itself. The text always comes from the assistant that you use.

The title page says which section was written by a language model and names the model, as the assistant gave it; the program can not verify that name. A framed note stands under the heading of the section. Both are in the PDF, HTML and Word files.

## Status of a result

| Status | Meaning | What a sentence may say |
|---|---|---|
| `detected` | A trend was detected, also from 1985 on | Its direction |
| `sensitive` | A trend was detected in the full period only | Its direction, and that it is sensitive to the start year |
| `not_detected` | No trend was detected | No increase or decrease |
| `descriptive` | A value for which the report makes no decision on a trend, such as a mean, an area share or a difference between two periods | Its size, but not that a trend was detected |
| `withheld` | Too little coverage, or the definition does not apply | It may not be used |

## The rules

| Rule | Refused | Accepted |
|---|---|---|
| No typed numbers, in digits or words | "Rainfall was 737 mm." | "Annual rainfall was {rainfall.annual.all.recent}." |
| Known ids only | A gap with an id that this report does not have | An id from `get_report_evidence` |
| Every sentence rests on a result or a stated limit | "The pattern is striking." | A sentence with at least one gap |
| The status is respected | "Rainfall increased by {...}" for a trend that was not detected | "No trend was detected ({...})." |
| The direction agrees with the number | "fell" next to a positive trend | "rose" |
| No causes | "due to El Niño" | "occurs alongside", "coincides with", "is consistent with", "contrasts with" |
| No forecasts | "will", "is expected to" | The years of the report |
| No impacts | Losses, yields, food security, deaths | The climate results |
| No advice | "should", "recommend" | Recommendations stay in the sections written by rules |
| Names of the indicators | "precipitation" | "annual rainfall", as the report prints it |
| Length and language | More than 5 paragraphs or 350 words; other languages | English |

The word lists are in `climate/report/vocabulary.yaml`. You can add words there without changing the program; raise `version` in that file when you do.

## What the checks can and can not find

They can find: a number that is not from the results, an unknown or withheld result, a direction for an undetected trend, and the listed words for causes, forecasts, impacts and advice. A later change of the text, the numbers or the labels is found by `validate_report`.

They can **not** find:

- a wrong conclusion made of permitted words
- a cause, forecast or impact in words that are not on the lists
- an important result that the section leaves out
- a comparison that is correct in its numbers but misleading

Word lists reduce such errors; they do not exclude them. They also refuse some correct sentences. In the example, the first version put an undetected trend and the word "increase", which belonged to another result, into one sentence. It was refused and had to be split.

## Review

A report with this section can only be approved by a person who confirms that they have read it:

    .venv\Scripts\python -m climate.report review REPORT_ID --reviewer "Name" --role "Climatologist" --decision approve --ai-section-read --note "What was reviewed"

Without `--ai-section-read` the approval is refused. An assistant has no tool for it. The program records the statement; it can not check that the section was really read.

`validate_report` applies the present rules and word lists to the section again. If they have become stricter, a sentence that passed before can show up as a finding. For an approved revision this is reported, but does not mark its files as changed.

## What is recorded

In the folder `audit` of the new report: `interpretation.json` holds the sentences as submitted, the model name, the date and the versions of the checks and word lists; `evidence.json` links each printed sentence to its results; `manifest.json` names the first report under `parent`.
