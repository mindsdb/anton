---
name: refresh-artifact-data
description: Refresh an existing dashboard’s numbers while preserving its page and layout.
metadata:
  display_name: Refresh dashboard data
  provenance: builtin
---
Use this procedure for chat and scheduled data refreshes. Use the page editor for changes to appearance or behavior. For both kinds of changes, finish the refresh before editing the page.

1. Find the existing artifact with `list_artifacts(match=[name_or_slug])`. Use the returned root and slug to locate its folder. A fullstack app reads live backend data; follow its backend workflow. For an HTML dashboard inspect the shape of its embedded data or its `observed-data.json`.
2. Query the source for the requested period in one named scratchpad. Keep the result as a JSON-compatible Python dict or list named `fresh` in that scratchpad. Check the period, fields, types and units. An empty result would blank the page: refresh with it only when the source really has no rows for the period, never after a failed or partial query. Omit credentials. Keep intermediate results in memory.

   If a download is unavoidable, use `with tempfile.TemporaryDirectory() as run_dir:` in the scratchpad. Download into that directory and load the data into `fresh` inside the block. Exiting the block removes the directory and its contents on success or failure. Leave existing project files alone.
3. In the same scratchpad, run:

   ```python
   from anton.core.artifacts.refresh_data import refresh_data
   undo_refresh = refresh_data(artifact_folder, fresh)
   ```

   Use the folder from step 1 for `artifact_folder`. The helper preserves the existing data key and page code, refreshes derived map and figure data, and writes the page and canonical data file together. It refuses incompatible data and pages with zero or multiple embedded datasets. Report refusals; ask before proposing a rebuild that could change the layout. In a scheduled run nobody can answer: rebuild with `generate_artifact` on the existing slug and say the layout may have changed.
4. Read the scratchpad’s artifact lint result. If the browser check fails, call `undo_refresh()` in the same scratchpad and report the failure. If no browser check was available, say the page is unverified, unless the lint line is the host's own `not checked in a browser: this deployment has no browser check, so that says nothing about the page`: then do not call the page unverified or say it may not display correctly, and do not call it browser-verified, tested or working. On success, report the artifact and the period its new figures cover.
