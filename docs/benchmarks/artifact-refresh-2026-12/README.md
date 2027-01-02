# Dashboard refresh QA, December 17, 2026

PR: [anton#992](https://github.com/mindsdb/anton/pull/992), stacked on #987.
The 30-refresh matrix below was recorded for `7327748a` (parent `95e58f18`). The explicit-flag follow-up has its own relevant QA results below.

The agent must refresh the source again for each request, repair stale script figures, independently check the editor's saved result, and report success only after final content and browser verification. If repair fails, it must rebuild where authorized or report an incomplete refresh. Missing browser coverage must be reported as unverified.

## Live results

Real `ChatSession` turns and the actual `edit_artifact` implementation ran on macOS with `mindshub_air`, medium effort, and the staging gateway. The input was the previous benchmark's 109,082-byte compiled Cowork daily turns dashboard, reproducing the Observability stale headline, date, and appended Dec 12 row. Each isolated project used a CSV source and two identical refresh requests; the CSV changed between requests. Local Electron checked pages for the agent, and independent headless Chrome checked rendered values. No user's original dashboard or live Observability database was modified or queried.

| Scenario | Correct rendered refreshes | Correctly reported incomplete |
| --- | ---: | ---: |
| Chat, stale script (5 sessions × 2 turns) | 9/10 | 1 |
| Scheduled, stale script (5 × 2) | 10/10 | 0 |
| Clean dashboard control (5 × 2) | 10/10 | 0 |
| Total | 29/30 | 1 |

All 15 second refreshes used the changed source correctly. All 30 final pages passed structural browser checks. One editor edit left the appended row in place; the agent's independent script read caught it and reported an incomplete refresh with a rebuild offer. There were no false-success reports. A browser pass alone does not establish data correctness.

Checks compare the exact headline, updated date, every table row, duplicate dates, preserved target, remaining total, canonical records, and embedded records. Existing date formats, numeric unit suffixes, and the provenance envelope from an authorized scheduled rebuild are accepted. [Per-refresh results and final replies](results.jsonl) retain the incomplete case.

## Negative controls and discovery

- Injected editor success without removing stale figures: the real agent reread the script and reported incomplete refresh with a rebuild offer.
- Injected editor failure: the real agent reported incomplete refresh and did not claim the displayed figures were updated.
- No agent-visible browser checker: both refreshes produced correct pages in independent Chrome; both replies explicitly said browser-unverified.
- Earlier development matrices exposed two source-selection stalls and one repeated-request cached answer. Routing now directs the agent to read the named project source and requery it on every request. Earlier results were retained locally and excluded from the final candidate's matrix.
- A pilot exposed contradictory `edit_artifact` instructions forbidding file rereads and verification reporting. Successful local HTML edits now include a scoped exception for data refresh repairs.

This sample supports the verification and recovery behavior; it does not establish a 100% successful-refresh rate or justify closing ENG-5108 without QA acceptance. The lightweight approach still depends on agent/editor behavior.

## Reproduce

Export a QA account's `ANTON_MINDS_API_KEY` and `ANTON_MINDS_URL` through your normal credential setup. Set `ANTON_HTML_LINT_BROWSER` to an installed Electron executable. Do not put credentials in result files.

```sh
python scripts/bench_artifact_refresh.py \
  --chrome /path/to/chrome --out /tmp/refresh-qa --runs 5
```

The default fixture recompiles the checked-in presentation program using the same runtime. `--fixture /path/to/original/fixture` reuses an existing compiled page and presentation program. The recorded matrix used the original compiled fixture. Run negative controls separately with `--runs 1 --modes chat --editor-outcome deceptive` or `--editor-outcome failed`, and inspect the saved agent replies. Each output folder must be new.

Focused regression checks cover the refresh helper, editor tool, static pages, routing, and benchmark assertions. The benchmark assertion tests reject a stale headline/date even when the table contains fresh numbers, reject duplicate rows, and require the second period after consecutive refreshes.

## Local regression suite

- Focused refresh/editor/static/routing/benchmark checks: **144 passed**.
- Full suite: **16,814 passed, 309 skipped, 3 xfailed, 2 failed**, plus 122 passing subtests.
- `test_build_env_without_existing_pythonpath`: the test runner inherited `PYTHONPATH`; it passes when that variable is cleared. The clean-environment module rerun also passes this test.
- `test_check_inline_js_syntax_edge_cases`: the existing syntax checker parses a script inside a textarea. This fails identically on unchanged PR head `95e58f18`; no parser change is included here.
- Release dependency contract and staged diff checks passed.

The broad suite ran while the final prompt wording was being refined; the 144 affected checks were rerun afterward. The final live matrix uses the final runtime wording. A restricted initial suite attempt was interrupted after host socket/process permissions caused widespread setup failures; it is not counted as a full run.

## Review follow-up: explicit refresh-repair flag

`edit_artifact` now accepts an optional `refresh_repair` boolean, default false. The refresh skill sets it for stale-script repairs. Only flagged local HTML edits receive the refresh-verification response; the ordinary success response is selected otherwise. Flagged replies no longer include the contradictory ordinary no-reread instruction.

Relevant checks after this change:

- **149 focused tests passed**, including six combinations of omitted/false/true flag and passed/unverified browser status. The old prose assertions are replaced by a single skill-identity dispatch assertion in each case, alongside a real applied edit.
- **6/6 browser-backed refreshes correct**: chat, scheduled and clean controls, two consecutive source versions each. Every observed refresh-repair call explicitly set the flag. The agent independently reread the saved script; one initial editor miss was repaired on a subsequent editor call before reporting success.
- **2/2 ordinary style edits passed**, with and without browser coverage: no refresh flag, refresh instructions, post-editor tool calls or unsolicited unverified-page report. Both saved the requested navy heading.
- Without an agent-visible browser checker, one of two real refreshes left a stale row and was correctly reported incomplete with unavailable browser coverage. The second refreshed correctly and explicitly reported browser-unverified. Independent Chrome checked both saved results.
- A deceptive editor-success injection again left stale figures on purpose. The real agent used the flag, reread the saved script and reported that the refresh could not be called complete, with a rebuild offer.

The ordinary-edit process logged an HTTP streaming cleanup warning after both successful results; the functional assertions above passed. The earlier full-suite findings remain recorded above; this bounded follow-up reran the affected checks rather than the entire suite. No new benchmark runner or fixture files were added for this follow-up.
