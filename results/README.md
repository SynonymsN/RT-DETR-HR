# Results

This directory contains manuscript-aligned summary tables and selected logs.

## Summary Tables

- `gc10/table3_summary.csv`: progressive ablation on GC10-DET.
- `gc10/table4_summary.csv`: multi-scale encoder structural ablation.
- `gc10/table5_summary.csv`: hidden-dimension ablation.
- `gc10/table6_per_class_val.csv`: per-class GC10-DET validation comparison.
- `extensions/extension_summary.csv`: reviewer-response extension experiments.
- `selected_logs_manifest.csv`: manifest of the selected logs included in this release.

## Selected Logs

`selected_logs/` is intentionally curated. It does not include the full local `runs/` folder.

Some runs in the local experiment archive contain resumed or duplicate epoch records. Those runs are represented in the summary tables, but their raw CSV logs are not all copied here.
