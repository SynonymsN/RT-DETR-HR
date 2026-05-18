# RT-DETR-HR

This repository contains the code, configurations, selected training logs, and final GC10-DET weight for the revised manuscript:

**RT-DETR-HR: A Real-Time High-Resolution Detector with Asymmetric Heterogeneous Fusion for Optical Inspection of Steel Surface Defects**

## Main Released Result

The primary released GC10-DET model is:

`weights/rtdetr_hr_gc10_best.pt`

It corresponds to the final manuscript result:

| Dataset | Model | mAP50 | mAP50:95 | Recall | Precision | Params | GFLOPs |
|---|---|---:|---:|---:|---:|---:|---:|
| GC10-DET | RT-DETR-HR | 73.60 | 35.89 | 66.67 | 80.40 | 16.62M | 80.6 |

The supporting run directory in the selected logs is:

`results/selected_logs/gc10/final_rtdetr_hr`

## Repository Layout

```text
.
  ultralytics/                 # Clean source code used by RT-DETR-HR
  scripts/
    train_with_cfg.py          # YAML-driven training entrypoint with SIoU support
    table6_per_class_eval.py   # Per-class evaluation helper
  dataset/gc10_net/data.yaml   # Dataset path template
  results/
    gc10/                      # Manuscript summary tables
    extensions/                # Reviewer-response extension summaries
    selected_logs/             # Selected CSV logs and evaluation plots
  weights/
    rtdetr_hr_gc10_best.pt     # Final released GC10-DET weight
  docs/
    DATASETS.md
    DATA_AVAILABILITY.md
    EXPERIMENT_NOTES.md
```

## Training Example

Update `dataset/gc10_net/data.yaml` to point to your local GC10-DET dataset, then run:

```bash
python scripts/train_with_cfg.py \
  --cfg ultralytics/cfg/ablation_paper_hwd_slim1111/gc10_common_aug_siou_400.yaml \
  --cfg ultralytics/cfg/ablation_paper_hwd_slim1111/gc10_t3s_5_slim_backbone_hwd_lsk_p2_hybridslim192.yaml \
  --project runs/gc10-net/table3_paper_hwd_slim1111 \
  --name t3s_5_slim_backbone_hwd_lsk_p2_hybridslim192_siou_aug400 \
  --device 0
```

## Validation Example

```bash
python val.py \
  --model weights/rtdetr_hr_gc10_best.pt \
  --data dataset/gc10_net/data.yaml \
  --imgsz 640 \
  --device 0
```

## Prediction Example

```bash
python detect.py \
  --model weights/rtdetr_hr_gc10_best.pt \
  --source path/to/images \
  --imgsz 640 \
  --device 0
```

## FPS Example

```bash
python get_FPS.py --weights weights/rtdetr_hr_gc10_best.pt --device 0
```

## Notes

Only curated logs are included here. The full local `runs/` folder was not released because it also contains exploratory runs, resumed logs, backups, and experiments that are not part of the final manuscript evidence.

Additional notes on the curated release scope are available in `docs/EXPERIMENT_NOTES.md`.

## License

This release is based on the Ultralytics codebase and follows its AGPL-3.0 license terms. See `LICENSE`.
