# Geometry Feature Extraction Module

## Overview

The geometry module is a preprocessing pipeline that extracts quantitative geometry features from agricultural instance-mask rasters and aggregates them into chip-level summary statistics for downstream clustering and classification tasks.

Workflow:  
Instance mask (GeoTIFF) → Field geometry extraction → Optional reprojection to UTM → Small-field filtering → Chip-level aggregation → CSV output

---

# Module Structure

The geometry module consists of three core Python files:

- `field_features.py`
  Computes geometry measurements for individual fields within a mask.

- `chip_features.py` 
  Aggregates field-level measurements into chip-level summary statistics.

- `extract_features.py`  
  Runs the full extraction pipeline, including dataset traversal, reprojection, filtering, aggregation, and CSV export.

The pipeline is executed through the `process_dataset()` function in `extract_features.py`.

---

# Data Flow

```
Dataset Discovery
    ↓
Load instance mask
    ↓
(Optional) Reproject to local UTM
    ↓
Extract per-field geometry
    ↓
Remove invalid or small fields
    ↓
Aggregate chip-level statistics
    ↓
Save to CSV
```

The pipeline is robust to individual chip failures: problematic chips are logged and skipped without stopping the full extraction process.

---

# Expected Dataset Structure

```
input_dir/ 
├── <country>/ 
│   ├── label_masks/ 
│   │   └── instance/ 
│   │       ├── chip_001.tif 
│   │       └── ... └── ... 
```
Each .tif file should:
- contain an instance mask in band 1,
- use integer-valued field IDs,
- use 0 for background,
- and contain a valid geospatial CRS.

---

# Coordinate Systems and Reprojection

If rasters use geographic coordinates (lat/lon), the pipeline automatically reprojects them into local UTM coordinate systems before geometry calculations.

This ensures:
- area and perimeter are measured in meters rather than degrees,
- measurements are comparable across countries,
- and field IDs remain discrete through nearest-neighbor resampling.

Projected rasters are used directly without reprojection.

---

# Field-Level Features

The compute_field_features() function computes geometry measurements independently for each field ID.

| Feature | Description |
|---|---|
| area_px | Field area in pixels |
| area_sqm | Field area in square meters |
| perimeter_m | Boundary perimeter length |
| compactness | Circularity measure using area and perimeter |
| rectangularity | Ratio of field area to bounding-box area |
| aspect_ratio | Ratio of major to minor axis length |

Invalid fields (e.g. zero area or invalid geometry) are excluded from downstream aggregation.

---

# Chip-Level Features

After filtering, field-level measurements are aggregated into chip-level statistics.

Main outputs include:

| Feature | Description |
|---|---|
| num_raw_fields | Total fields detected before filtering |
| num_invalid_fields | Fields with invalid/empty geometry |
| num_dropped_small_fields | Fields removed due to size threshold |
| dropped_small_field_fraction | Fraction of fields dropped |
| min_field_area_px | Threshold setting (for reproducibility) |
| num_fields | Number of valid fields after filtering |
| mean_area_sqm | Mean field area |
| median_area_sqm | Median field area |
| mean_area_px | Mean field area in pixels |
| area_cv | Field size variation (coefficient of variation) |
| coverage | Fraction of chip covered by fields |
| fields_per_covered_area | Field density / fragmentation |
| largest_field_fraction | Dominance of largest field |
| mean_compactness | Average field compactness |
| mean_rectangularity | Average field regularity |
| std_rectangularity | Variation in field regularity |
| mean_aspect_ratio | Average field elongation |
| mean_perimeter_m | Average field perimeter |

---

# Small-Field Filtering

The pipeline optionally removes fields smaller than a specified pixel threshold:

```area_px < min_field_area_px ```

This is used to reduce segmentation noise and unstable tiny regions before aggregation.

The threshold:
- is user-configurable,
- recorded in the output CSV,
- and applied consistently across all chips.

---

# Running the Pipeline

## CLI Usage

Run from the project root:

```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset_final \
    --output_csv outputs/features.csv
```

Optional arguments:

```bash
--countries <country1> <country2> ...  # Subset of countries to process
--max_chips_per_country <N>            # Max chips per country (for quick testing)
--min_field_area_px <N>                # Minimum field size threshold in pixels (default: 0)
```

---

# Example Commands

## Baseline extraction

```
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --output_csv outputs/features.csv
```

## Small-field filtering

```
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --min_field_area_px 10 \
    --output_csv outputs/features_minpx10.csv
```

## Quick testing

```
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --max_chips_per_country 1 \
    --output_csv outputs/features_test.csv
```

---

# Python Usage

```
from src.geometry.extract_features import process_dataset
from pathlib import Path

df = process_dataset(
    input_dir=Path("data/ftwsubset_final"),
    countries=["france", "kenya"],
    max_chips_per_country=100,
    min_field_area_px=10
)

df.to_csv("outputs/features_sample.csv", index=False)
```

---

# Output CSV

The output CSV contains one row per successfully processed chip.

Columns include:
- metadata (chip_id, country)
- diagnostic filtering statistics
- field-count metrics
- area statistics
- coverage and fragmentation measures
- shape descriptors
- perimeter statistics


---

```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset_final \
    --output_csv outputs/features.csv
```

## Small-field filtering

```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset_final \
    --min_field_area_px 10 \
    --output_csv outputs/features_minpx10.csv
```

## Quick testing (small sample)

```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset_final \
    --max_chips_per_country 1 \
    --output_csv outputs/features_test.csv
```