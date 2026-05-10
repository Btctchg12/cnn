# Data Directory

This directory separates lightweight metadata from large local FTW data.

## Split Files

- `split/train_2300.csv`, `split/validation_2300.csv`, `split/test_2300.csv`
- `split/train_5000.csv`, `split/validation_5000.csv`, `split/test_5000.csv`

These CSVs define the train, validation, and test splits used by the modeling
experiments.

## Local Data

The full FTW subset is large and is stored locally:

```text
data/ftwsubset_final/
├── <country>/
│   ├── chips_<country>.parquet
│   ├── data_config_<country>.json
│   ├── label_masks/instance/*.tif
│   └── s2_images/window_a|window_b/*.tif
```

The geometry extractor expects instance-mask files under:

```text
data/ftwsubset_final/<country>/label_masks/instance/*.tif
```

The CNN experiments expect Sentinel-2 image windows under each country's
`s2_images/` folder.
