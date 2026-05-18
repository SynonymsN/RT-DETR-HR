# Experiment Notes

## Included Evidence

This curated release includes:

- final RT-DETR-HR GC10-DET weight
- final GC10-DET run log and plots
- standard RT-DETR-R18 and Slim RT-DETR-R18 reference logs
- clean Table 4 and Table 5 supporting logs
- per-class GC10-DET validation comparison
- two extension experiments used in the response letter: directional LSK and shared detection head

## Excluded From Selected Logs

Some local raw logs were intentionally not copied into `results/selected_logs/`:

- runs with duplicate epochs caused by resumed training
- backup folders such as `*_bak_*`
- smoke tests and early exploratory runs
- additional generalization experiment folders that are outside the scope of this first curated GC10-DET release
- auxiliary ablation logs that are not needed to reproduce the released final model

The released summary tables provide the manuscript-aligned values for the included GC10-DET experiments.

## Hidden Dimension Note

The manuscript uses `C_hidden=192` because it gives the best balance between detection accuracy, precision, parameter count, and GFLOPs for the final RT-DETR-HR design. This first curated release focuses on the final model and the GC10-DET evidence needed to support the main reported result.
