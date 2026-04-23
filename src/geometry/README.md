# Geometry Feature Extraction

## Core Purpose
- Convert instance-mask TIF chips into a metric-consistent chip-level geometry table (one row per chip) for country separation and clustering.

## What the pipeline does
This module reads instance-mask rasters, computes per-field geometry, aggregates those
measurements to the chip level, and writes a CSV with one row per chip.

The current implementation expects this layout:

`input_dir/<country>/label_masks/instance/*.tif`

Each raster should contain:
- band 1 as an instance mask
- `0` for background
- non-zero integers for field instance IDs

## Data Flow (End-to-End)
- Discover chips under `input_dir/country/label_masks/instance/*.tif`.
- Open each chip and read band 1 as an instance mask (`0` background, non-zero field IDs).
- If CRS is geographic, reproject mask to local UTM (centroid-based zone) with nearest-neighbor resampling.
- Compute `pixel_area_sqm` from raster transform.
- For each field ID, compute per-field geometry in `field_features.py`.
- Optionally drop fields smaller than `--min_field_area_px` before chip-level aggregation.
  The default is `0`, which preserves the unfiltered baseline behavior.
- Aggregate per-field outputs to chip-level statistics in `chip_features.py`.
- Attach `chip_id` and `country`.
- Write one CSV row per valid chip in `extract_features.py`. Chips with no
  remaining valid fields after filtering are skipped.

## Files
- `field_features.py`: per-field geometry from one instance mask.
- `chip_features.py`: per-chip aggregation from per-field dictionaries.
- `extract_features.py`: dataset traversal, CRS handling, CSV output.
- `eda_geometry.ipynb`: visual/statistical analysis of extracted features.
- `scripts/run_geometry_features.py`: command-line wrapper for running the extraction pipeline from the repository root.

## Geometric Feature Dictionary

### Field-level (per instance)
- `area_px`: field area in pixels.
- `area_sqm`: physical area in square meters (`area_px * pixel_area_sqm`).
- `perimeter_m`: contour-based boundary length converted to meters using row/col pixel size.
- `compactness`: `4πA / P²` using `A=area_sqm` and `P=perimeter_m` (clamped to `<= 1.0`).
- `rectangularity`: `area_px / axis_aligned_bbox_area_px`.
- `aspect_ratio`: `major_axis_length / minor_axis_length` (always `>= 1`).

### Chip-level (aggregated output columns)
- `num_fields`: number of valid fields in chip.
- `num_raw_fields`: number of non-background field IDs before cleanup.
- `num_invalid_fields`: number of field IDs skipped because geometry could not be computed.
- `num_dropped_small_fields`: number of valid fields removed by the pixel-area threshold.
- `dropped_small_field_fraction`: share of raw field IDs removed by the pixel-area threshold.
- `min_field_area_px`: pixel-area threshold used for the run.
- `mean_area_sqm`: mean field area (sqm).
- `median_area_sqm`: median field area (sqm).
- `mean_area_px`: mean field area in pixels.
- `area_cv`: coefficient of variation of field area.
- `coverage`: post-filter total field area divided by chip area.
- `fields_per_covered_area`: post-filter field count normalized by post-filter total covered area.
- `mean_aspect_ratio`: mean field aspect ratio.
- `largest_field_fraction`: largest field area divided by total field area.
- `mean_compactness`: mean compactness.
- `mean_rectangularity`: mean rectangularity.
- `std_rectangularity`: rectangularity dispersion.
- `mean_perimeter_m` (optional): mean field perimeter in meters.

| Output column | Meaning | Units |
| --- | --- | --- |
| `chip_id` | Chip filename stem used as the chip identifier | none |
| `country` | Country folder name for the chip | none |
| `num_raw_fields` | Number of non-background field IDs before cleanup | count |
| `num_invalid_fields` | Number of field IDs skipped because geometry could not be computed | count |
| `num_dropped_small_fields` | Number of valid fields removed by the pixel-area threshold | count |
| `dropped_small_field_fraction` | Share of raw field IDs removed by the pixel-area threshold | fraction |
| `min_field_area_px` | Pixel-area threshold used for the run | pixels |
| `num_fields` | Number of valid field instances in the chip | count |
| `mean_area_sqm` | Mean field area | $m^2$ |
| `median_area_sqm` | Median field area | $m^2$ |
| `mean_area_px` | Mean field area | pixels |
| `area_cv` | Coefficient of variation of field area | none |
| `coverage` | Fraction of chip area covered by retained labeled fields | fraction |
| `fields_per_covered_area` | Retained field count normalized by retained total covered area | fields / $m^2$ |
| `mean_aspect_ratio` | Mean intrinsic aspect ratio (`major_axis_length / minor_axis_length`) | none |
| `largest_field_fraction` | Largest field area divided by total field area | fraction |
| `mean_compactness` | Mean compactness across fields | none |
| `mean_rectangularity` | Mean rectangularity across fields | fraction |
| `std_rectangularity` | Standard deviation of rectangularity across fields | none |
| `mean_perimeter_m` | Mean field perimeter across fields | $m$ |

## Critical Architectural Decisions
- Reproject to local UTM before area/perimeter math so geometric quantities are in metric units and comparable across countries.
- Use `skimage.measure.regionprops` for intrinsic shape descriptors to reduce orientation bias from axis-aligned-only approximations.
- Keep the small-field threshold configurable from the CLI so clustering can compare baseline and cleaned feature tables without changing code.
- Use nearest-neighbor reprojection for masks because field IDs are categorical labels, not continuous image values.

## How to run the pipeline

### 1) Install dependencies
From the project root:

```bash
pip install -r requirements.txt
```

### 2) Run geometry extraction
The simplest way to generate an unfiltered chip-level CSV is:

```bash
python scripts/run_geometry_features.py \
	--input_dir data/sample_data \
	--output_csv outputs/geometry_metric_features.csv
```

To limit processing to specific countries:

```bash
python scripts/run_geometry_features.py \
	--input_dir data/sample_data \
	--countries france rwanda \
	--output_csv outputs/geometry_metric_features.csv
```

For a quick smoke test, cap the number of chips per country:

```bash
python scripts/run_geometry_features.py \
	--input_dir data/sample_data \
	--max_chips_per_country 1 \
	--output_csv outputs/geometry_metric_features.csv
```

To generate a cleaned feature table, set `--min_field_area_px`. For example,
this removes field instances smaller than 10 pixels before aggregation:

```bash
python scripts/run_geometry_features.py \
	--input_dir data/sample_data \
	--min_field_area_px 10 \
	--output_csv outputs/geometry_metric_features_minpx10.csv
```

### 3) Recommended threshold runs
For the balanced small subset, generate these thresholded files:

```bash
python scripts/run_geometry_features.py \
	--input_dir data/ftwsubset_small \
	--min_field_area_px 0 \
	--output_csv outputs/geometry_metric_features_minpx0_04-22.csv

python scripts/run_geometry_features.py \
	--input_dir data/ftwsubset_small \
	--min_field_area_px 10 \
	--output_csv outputs/geometry_metric_features_minpx10_04-22.csv

python scripts/run_geometry_features.py \
	--input_dir data/ftwsubset_small \
	--min_field_area_px 25 \
	--output_csv outputs/geometry_metric_features_minpx25_04-22.csv

python scripts/run_geometry_features.py \
	--input_dir data/ftwsubset_small \
	--min_field_area_px 50 \
	--output_csv outputs/geometry_metric_features_minpx50_04-22.csv
```

Interpretation:
- `0`: unfiltered baseline.
- `10`: conservative cleanup for tiny fragments.
- `25`: moderate cleanup for more stable shape metrics.
- `50`: stronger upper sensitivity run; use cautiously because it may remove real smallholder fields.

To run the same extraction on the full `ftwsubset` folder, replace
`data/ftwsubset_small` with `data/ftwsubset` and update the output filename.
The current local `data/ftwsubset_small` folder contains 1,746 instance-mask
chips across 25 country folders.
