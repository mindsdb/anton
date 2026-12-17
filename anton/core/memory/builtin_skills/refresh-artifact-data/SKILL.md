---
name: refresh-artifact-data
description: Refresh the numbers in an existing dashboard or report while preserving its page and layout.
metadata:
  display_name: Refresh dashboard or report data
  provenance: builtin
---
Use this procedure for chat and scheduled data refreshes. Use the page editor for changes to appearance or behavior. For both kinds of changes, finish the refresh before editing the page.

1. Find the existing artifact with `list_artifacts(match=[name_or_slug])`. Use the returned root and slug to locate its folder. A fullstack app reads live backend data; follow its backend workflow. For an HTML dashboard inspect the shape of its embedded data or its `observed-data.json`. If a page has neither and its figures are text in the HTML, as in a written report, do steps 2 and 4, with the section below in place of step 3. If its figures are set in script code, do not patch the script: treat it as a refusal in step 3.
2. Query the source for the requested period in one named scratchpad. Keep the result as a JSON-compatible Python dict or list named `fresh` in that scratchpad. Check the period, fields, types and units. An empty result would blank the page: refresh with it only when the source really has no rows for the period, never after a failed or partial query. Omit credentials. Keep intermediate results in memory.

   If a download is unavoidable, use `with tempfile.TemporaryDirectory() as run_dir:` in the scratchpad. Download into that directory and load the data into `fresh` inside the block. Exiting the block removes the directory and its contents on success or failure. Leave existing project files alone.
3. In the same scratchpad, run:

   ```python
   from anton.core.artifacts.refresh_data import refresh_data
   undo_refresh = refresh_data(artifact_folder, fresh)
   ```

   Use the folder from step 1 for `artifact_folder`. Pass only the value stored under the page's data key, in the same shape, not `{key: value}`. The helper preserves the existing data key and page code, refreshes derived map and figure data, and writes the page and canonical data file together. It refuses incompatible data and pages with zero or multiple embedded datasets. Report refusals; ask before proposing a rebuild that could change the layout. In a scheduled run nobody can answer: rebuild with `generate_artifact` on the existing slug and say the layout may have changed.
4. Read the scratchpad’s artifact lint result. If the browser check fails, call `undo_refresh()` in the same scratchpad and report the failure. If no browser check was available, say the page is unverified. On success, report the artifact and the period its new figures cover.

## A page that holds its figures as text

`refresh_data` refuses these pages. Change the figures in place instead, in the same scratchpad. Save the page once, in a cell of its own, and never run that cell again, or the undo is lost:

```python
from pathlib import Path
from anton.core.artifacts import report_tools as rt
page = Path(artifact_folder) / primary_file
original = page.read_bytes()
```

Then change the figures:

```python
rt.update(page, {
    paragraph_id: "New text",
    table_id: rt.table(columns, rows, caption=caption, id=table_id),
    section_id: rt.inline(rt.para(text), rt.bar_chart(labels, values, name=name), rt.table(columns, rows)),
})
```

- For the id of a paragraph or other text element, pass plain text. For the id of a table, pass `rt.table` with that same `id`, or the new table lands inside the old one.
- For the id of a section, pass every block it holds, charts included: all of its content except the heading is replaced.
- Give `rt.table` numbers as numbers, not text, or the column loses its alignment.
- Where an element has no id, replace its exact text in the file. Pass text from the source through `html.escape` first.
- Update every figure the new data changes: tables, charts, totals, shares, rankings, dates, captions and the sentences that quote them. Recompute each one. Keep the wording and layout otherwise.
- Read the page again and check that no old figure is left. If the browser check in step 4 fails, undo with `page.write_bytes(original)`.
