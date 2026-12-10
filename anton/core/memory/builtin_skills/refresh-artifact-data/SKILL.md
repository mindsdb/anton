---
name: refresh-artifact-data
description: Refresh a dashboard’s embedded data while keeping its layout.
metadata:
  display_name: Refresh dashboard data
  provenance: builtin
---
For a data-only refresh of an HTML artifact with one embedded dataset, use `update_artifact_data`. For a fullstack app, check how its backend supplies live data.

Read the artifact's `observed-data.json` for its shape. Query the requested source and reporting period in the scratchpad. Save the resulting JSON object or array as `fresh.json` in the temporary directory named in the tool description. Use an existing JSON file directly if the user supplied one. Keep the original fields and types. Exclude credentials.

Call `update_artifact_data(slug, data_file)`. The tool validates the data, updates the existing page and reports the result. If the page embeds zero or multiple datasets, or the new shape is incompatible, explain the limitation. A rebuild can change the layout and requires the user's approval. For a request that also changes the page, refresh the values first, then use the page editor for the requested layout or behavior change.
