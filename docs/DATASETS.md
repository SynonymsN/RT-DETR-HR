# Datasets

This release does not redistribute dataset images or annotations.

The experiments in the manuscript use public benchmark datasets. Download them from their original sources cited in the manuscript, then update the dataset YAML files in `dataset/`.

## GC10-DET

The released code and selected logs focus on GC10-DET. After downloading and converting the dataset to YOLO format, organize it as:

```text
dataset/gc10_net/
  images/
    train/
    val/
  labels/
    train/
    val/
  data.yaml
```

The class order used by this release is:

```text
0: crescent_gap
1: crease
2: silk_spot
3: water_spot
4: weld_line
5: inclusion
6: oil_spot
7: rolled_pit
8: punching
9: waist_folding
```

## Other Datasets

NEU-DET and DeepPCB are discussed in the manuscript as generalization datasets. This first curated release focuses on the GC10-DET code, configuration files, final weight, and selected logs for the main manuscript result.
