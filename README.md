# GeoFarmer Project

**GeoFarmer** analyzes agricultural field structure from the Fields of the World (FTW) dataset. The project extracts geometry metrics from field instance masks, clusters farmland patterns, and builds models to predict structure types from Sentinel-2 satellite imagery.

## Quick Start

**Requirements:** Python 3.8+

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Dataset:** Place the FTW subset in `data/ftwsubset_final/` (contains country folders with instance masks and S2 imagery).

## Repository Overview

```
geofarmer-project/
├── notebooks/                  # Analysis & exploration
│   ├── geometry.ipynb          # Feature extraction walkthrough
│   ├── clustering.ipynb        # Farmland pattern discovery
│   ├── baseline.ipynb          # Baseline model performance
│   └── cnn.ipynb               # CNN model performance
├── src/
│   ├── geometry/               # Field geometry extraction module
│   ├── models/cnn/             # CNN model experiments
│   └── data/                   # Data preprocessing utilities
├── data/                       # Dataset location & splits
├── outputs/                    # Precomputed features & results
└── requirements.txt
```

## How to Use This Project

### New to the project?
**Start here in this order:**

1. [notebooks/geometry.ipynb](notebooks/geometry.ipynb) — See how geometry metrics are extracted
2. [notebooks/clustering.ipynb](notebooks/clustering.ipynb) — Understand the farmland patterns
3. [notebooks/baseline.ipynb](notebooks/baseline.ipynb) — Check baseline model results
4. [notebooks/cnn.ipynb](notebooks/cnn.ipynb) — Check cnn model results

### Want to understand the components?

- **Geometry feature extraction** → See [src/geometry/README.md](src/geometry/README.md)
- **CNN models & results** → See [src/models/cnn/README.md](src/models/cnn/README.md)
- **Data utilities** → See [src/data/](src/data/) (data sampling scripts)

### Key Outputs

- `outputs/labeled_geometry_features.csv` — Final features with cluster labels
- `outputs/geometry_metric_features_final_minpx50_04-29.csv` — All extracted geometry metrics
- `src/models/cnn/models/comparison_results/` — Model performance comparisons

## Project Structure

The repository is organized around lightweight files (notebooks, code, splits, results). Large data files and environment artifacts are treated as local-only.

For technical details on each component, refer to the README files in each subdirectory:
- [src/geometry/README.md](src/geometry/README.md) — Geometry pipeline & feature definitions
- [src/models/cnn/README.md](src/models/cnn/README.md) — CNN experiments & performance
- [src/data/](src/data/) — Data utilities (sampling, preprocessing)
