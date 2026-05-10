# GeoFarmer Project

GeoFarmer analyzes agricultural field structure from Fields of the World (FTW)
instance-mask rasters. The project extracts field geometry, aggregates it to
chip-level features, clusters chips into farmland structure groups, and tests
baseline and CNN models that predict those cluster labels from Sentinel-2 imagery.

## Suggested Reading Order

Running the full pipeline requires the local FTW subset and can take several
hours. To understand the project without rerunning everything, start with the
saved notebooks and precomputed outputs:

1. `notebooks/geometry.ipynb` - geometry feature exploration and extraction logic.
2. `notebooks/clustering.ipynb` - PCA, K-Means clustering, and cluster interpretation.
3. `src/geometry/README.md` - detailed geometry feature definitions and extraction notes.
4. `src/models/baseline.ipynb` - baseline modeling experiments for comparison.
5. `src/models/cnn/README.md` - CNN modeling approach and reported metrics.

The main result files are:

- `outputs/labeled_geometry_features.csv` - final chip-level geometry features with cluster labels.
- `outputs/geometry_metric_features_final_minpx50_04-29.csv` - final extracted geometry features.
- `src/models/cnn/models/comparison_results/ml_cnn_model_comparison.csv` - model comparison table.
- `src/models/cnn/models/comparison_results/ml_cnn_model_comparison.png` - model comparison figure.

## Repository Structure

```text
geofarmer-project/
├── README.md
├── requirements.txt
├── data/
│   ├── README.md
│   ├── split/                    # train/test/validation split CSVs
│   └── ftwsubset_final/          # local large FTW data
├── notebooks/
│   ├── geometry.ipynb
│   ├── clustering.ipynb
│   └── model_debug.ipynb         # development/debug notebook; optional
├── outputs/
│   ├── labeled_geometry_features.csv
│   └── geometry_metric_features_final_minpx50_04-29.csv
└── src/
    ├── geometry/                 # reusable geometry feature extraction package
    └── models/
        ├── baseline.ipynb        # baseline model experiments
        └── cnn/                  # CNN experiments, splits, metrics, and results
```

## Tracked vs. Local Files

The repository is organized around lightweight project files, notebooks, source
code, split metadata, and result CSVs. Large FTW data and generated environment
folders are treated as local files:

- `data/ftwsubset_final/`
- `.venv/`
- `__pycache__/`
- `.DS_Store`
- `notebooks/final_display.ipynb`
- model checkpoint files such as `*.pt`, `*.pth`, `*.pkl`, and `*.joblib`

## Setup

Use Python 3.8 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The geometry pipeline depends on `numpy`, `pandas`, `rasterio`, and
`scikit-image`. The CNN experiments additionally require PyTorch and the
libraries listed in `src/models/cnn/README.md`.

## Running Geometry Feature Extraction

The reusable geometry extractor is in `src/geometry/`. It expects FTW-style
country folders with instance masks at:

```text
data/ftwsubset_final/<country>/label_masks/instance/*.tif
```

Example command:

```bash
python -m src.geometry.extract_features \
  --input_dir data/ftwsubset_final \
  --output_csv outputs/geometry_features_new.csv \
  --min_field_area_px 50
```

For a quick smoke test on a small subset, add country and chip limits:

```bash
python -m src.geometry.extract_features \
  --input_dir data/ftwsubset_final \
  --output_csv outputs/geometry_features_smoke_test.csv \
  --countries rwanda kenya \
  --max_chips_per_country 5 \
  --min_field_area_px 50
```

## Project Components

### Geometry Features

`src/geometry/` computes field-level area, perimeter, compactness,
rectangularity, and aspect ratio from instance masks. It then summarizes those
measurements into chip-level statistics such as coverage, field count, mean
area, field-size variability, largest-field fraction, and mean compactness.

See `src/geometry/README.md` for the full feature definitions and command-line
arguments.

### Clustering

The clustering workflow in `notebooks/clustering.ipynb` uses the extracted
geometry table to scale features, run PCA, fit K-Means clusters, and interpret
the resulting farmland structure groups.

### Baseline Modeling

The baseline work in `src/models/baseline.ipynb` provides a simpler model
comparison point before the CNN experiments. It uses the project outputs and
split files to test non-CNN modeling approaches against the geometry-derived
cluster labels.

### CNN Modeling

The CNN experiments in `src/models/cnn/` use paired Sentinel-2 windows to
predict the geometry-derived cluster labels. The reported held-out performance
is:

- Accuracy: `0.6456`
- Macro F1: `0.6016`

See `src/models/cnn/README.md` for experiment details and model notes.
