# Geometry Feature Extraction Module

## Overview

The geometry module is a preprocessing pipeline that extracts quantitative field-level geometry from agricultural instance-mask rasters and aggregates them into chip-level summary statistics. Its purpose is to create standardized, metric-consistent geometric features for downstream clustering and classification tasks.

**Key workflow**: Instance mask (GeoTIFF) → Field geometry computation → Reprojection to UTM → Optional filtering by field size → Chip-level aggregation → CSV output (one row per chip)

The module is designed to handle datasets organized in the FTW (fields, tracks, roads) structure with per-country folders and assumes rasters contain categorical field IDs rather than continuous imagery data.

## Architecture

### Module Structure

The geometry module consists of three core Python files:

- **[field_features.py](field_features.py)**: Computes geometry measurements for individual fields within a mask
- **[chip_features.py](chip_features.py)**: Aggregates per-field measurements into chip-level summary statistics
- **[extract_features.py](extract_features.py)**: Orchestrates the full extraction pipeline (I/O, reprojection, dataset traversal, CLI)

Each file has a single, well-defined responsibility. The pipeline is called through the `main()` function in `extract_features.py`.

### Data Flow

```
Dataset Discovery
    ↓
For each chip:
  1. Load instance mask from GeoTIFF
  2. [Reprojection] If geographic CRS → reproject to local UTM
  3. Extract per-field geometry (area, perimeter, compactness, etc.)
  4. [Filtering] Drop invalid fields, then drop small fields below threshold
  5. Aggregate remaining fields → chip-level statistics
  6. Attach metadata (chip_id, country)
    ↓
Concatenate all chips → DataFrame
    ↓
Save to CSV
```

The pipeline is robust to failures: errors on individual chips are logged and skipped rather than halting processing.

## Input Dataset Structure

The module expects data organized as follows:

```
input_dir/
├── <country_1>/
│   ├── label_masks/
│   │   └── instance/
│   │       ├── chip_001.tif
│   │       ├── chip_002.tif
│   │       └── ...
│   └── (other directories are ignored)
├── <country_2>/
│   ├── label_masks/
│   │   └── instance/
│   │       └── ...
└── ...
```

### Raster Specification

Each TIF file (`*.tif`) in the `instance/` folder must:
- Contain at least one band
- Have band 1 treated as the instance mask
- Use integer dtype (uint8, uint16, or uint32 typical)
- Have pixel values where:
  - `0` = background (unlabeled area)
  - `1 to N` = field instance IDs (each unique non-zero ID is a separate field)
- Have a valid geospatial CRS defined (geographic lat/lon or projected)

### Coordinate Reference Systems (CRS)

The module handles two scenarios:

1. **Geographic CRS (lat/lon)**: Automatically reprojected to local UTM before measurements
   - UTM zone determined by raster centroid longitude
   - Resampling uses nearest-neighbor (preserves discrete field IDs)
   - Pixel measurements (area, perimeter) computed in metric units

2. **Already projected (e.g., UTM, local survey coordinates)**: Used as-is
   - Pixel measurements computed directly from raster transform

This design ensures that:
- Area and perimeter computations are always in meters, not degrees
- Results are directly comparable across geographic regions
- Field IDs are never interpolated or smoothed during reprojection

## Field-Level Features

The `compute_field_features()` function measures each field (unique non-zero ID) independently:

| Feature | Computation | Notes |
|---------|-------------|-------|
| `area_px` | Count of field pixels | Integer pixel count |
| `area_sqm` | `area_px × pixel_area_sqm` | Converted to square meters after reprojection |
| `perimeter_m` | Traced contour boundary length | Uses `skimage.find_contours` + pixel distance conversion; includes closing segment |
| `compactness` | $\frac{4\pi \cdot \text{area\_sqm}}{\text{perimeter\_m}^2}$ | Range [0, 1]; clamped ≤ 1.0; measures circularity (1 = perfect circle) |
| `rectangularity` | $\frac{\text{area\_px}}{\text{bbox\_area\_px}}$ | Ratio of field area to axis-aligned bounding box; range [0, 1]; measures fill of bounding box |
| `aspect_ratio` | $\frac{\text{major\_axis\_length}}{\text{minor\_axis\_length}}$ | Always ≥ 1; computed via `skimage.regionprops`; invariant to field orientation |

**Validity**: A field returns `None` if:
- Area is 0 (no pixels match the field ID)
- Perimeter is 0 or could not be computed
- Bounding box has zero height or width
- Major/minor axis lengths are invalid

Invalid fields are excluded from chip-level summaries.

## Chip-Level Features

After filtering, the module aggregates valid field measurements into chip-level statistics:

| Feature | Computation | Meaning |
|---------|-------------|---------|
| `num_raw_fields` | Count of non-zero IDs | Before any filtering; diagnostic only |
| `num_invalid_fields` | Count of fields with missing geometry | Fields that returned `None`; diagnostic |
| `num_dropped_small_fields` | Count of valid fields below threshold | Diagnostic; shows filtering impact |
| `dropped_small_field_fraction` | Dropped / raw | Fraction removed by small-field filter |
| `min_field_area_px` | Threshold value used | Recorded for reproducibility |
| `num_fields` | Valid fields remaining | After both invalid and small-field filtering |
| `mean_area_sqm` | Mean of field areas | Using retained fields only |
| `median_area_sqm` | Median of field areas | Using retained fields only |
| `mean_area_px` | Mean of field areas in pixels | Before metric conversion |
| `area_cv` | $\frac{\text{std(areas)}}{\text{mean(areas)}}$ | Coefficient of variation; measures field size heterogeneity |
| `coverage` | $\frac{\text{total\_field\_area\_sqm}}{\text{chip\_area\_sqm}}$ | Fraction of chip covered by retained fields |
| `fields_per_covered_area` | $\frac{\text{num\_fields}}{\text{total\_field\_area\_sqm}}$ | Field density (count per sq. meter); fragmentation measure |
| `mean_aspect_ratio` | Mean of field aspect ratios | Elongation of fields; >1 indicates rectangular shapes |
| `largest_field_fraction` | $\frac{\max(\text{areas})}{\text{total\_field\_area}}$ | Dominance; fraction of area in largest field |
| `mean_compactness` | Mean of field compactness values | Average circularity; used for clustering |
| `mean_rectangularity` | Mean of rectangularity values | Regularity of field boundaries |
| `std_rectangularity` | Std. dev. of rectangularity | Dispersion of boundary regularity |
| `mean_perimeter_m` | Mean of field perimeter lengths | Average boundary complexity |

Additionally, all rows include:
- `chip_id`: filename stem (without `.tif` extension) — serves as unique chip identifier
- `country`: country folder name — used for dataset stratification

**Note**: A chip produces no output row if it has zero valid fields after filtering.

## Filtering and Validation Logic

The module applies two stages of filtering:

### Stage 1: Invalid Field Removal
Fields where geometry computation fails (returns `None`) are excluded. This happens when:
- Field ID is not present in the mask
- Perimeter calculation fails
- Bounding box is degenerate (zero height or width)
- Axis measurements are unavailable or invalid

### Stage 2: Small-Field Threshold
After computing geometry, fields with `area_px < min_field_area_px` are removed. This parameter is:
- User-configurable via CLI (default = 0, no filtering)
- Applied consistently to all chips
- Recorded in output CSV for traceability
- Useful for removing segmentation artifacts while preserving real smallholder plots

**Design rationale**: Filtering happens *after* validity checking and *before* chip aggregation. This allows threshold to be varied without re-running the expensive geometry computation. The diagnostic counts enable analysis of filtering impact without re-processing.

## Reprojection Details

When a raster uses geographic (lat/lon) CRS:

1. **UTM zone selection**: Determined from raster center:
   - Center longitude maps to UTM zone (6° per zone, numbered 1–60)
   - Center latitude determines hemisphere (EPSG 326xx for North, 327xx for South)

2. **Resampling**: Uses nearest-neighbor (`Resampling.nearest`)
   - Preserves discrete field IDs during transformation
   - Avoids interpolation that would blur field boundaries or create non-integer IDs

3. **Pixel measurements**: Computed from the target (UTM) transform:
   - `pixel_area_sqm`: computed from determinant of affine transform
   - `pixel_height_m`, `pixel_width_m`: computed as Euclidean norms of transform rows

4. **Perimeter calculation**: Contours traced on reprojected mask, distances computed using target pixel sizes

This ensures all geometric measurements use metric coordinates and are comparable across datasets.

## CLI Usage

Run the extraction pipeline from the project root via Python's module execution:

```bash
cd /path/to/project
python -m src.geometry.extract_features \
    --input_dir <path_to_data> \
    --output_csv <output_path> \
    [--countries country1 country2 ...] \
    [--max_chips_per_country N] \
    [--min_field_area_px threshold]
```

Or if importing into a script/notebook:

```python
from src.geometry.extract_features import process_dataset
from pathlib import Path

df = process_dataset(
    input_dir=Path("data/ftwsubset"),
    countries=["france", "kenya"],
    max_chips_per_country=100,
    min_field_area_px=10
)
df.to_csv("output.csv", index=False)
```

### CLI Arguments

| Argument | Type | Required | Default | Description |
|----------|------|----------|---------|-------------|
| `--input_dir` | Path | Yes | — | Root folder containing country subfolders with `label_masks/instance/*.tif` |
| `--output_csv` | Path | Yes | — | Output CSV file path (parent directories created if needed) |
| `--countries` | List | No | all folders | Specific countries to process (space-separated list); if omitted, all country folders discovered |
| `--max_chips_per_country` | Int | No | None | Cap on chips processed per country (useful for quick testing) |
| `--min_field_area_px` | Int | No | 0 | Minimum field area in pixels to include in aggregation; 0 = no filtering |

### Example Commands

**Minimal (baseline, unfiltered):**
```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --output_csv outputs/features_baseline.csv
```

**Specific countries only:**
```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --countries france kenya rwanda \
    --output_csv outputs/features_subset.csv
```

**Quick test (1 chip per country):**
```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --max_chips_per_country 1 \
    --output_csv outputs/features_test.csv
```

**Small-field filtering (remove fields < 10 px):**
```bash
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --min_field_area_px 10 \
    --output_csv outputs/features_filtered_minpx10.csv
```

**Compare multiple thresholds:**
```bash
for threshold in 0 10 25 50; do
  python -m src.geometry.extract_features \
      --input_dir data/ftwsubset \
      --min_field_area_px $threshold \
      --output_csv outputs/features_minpx${threshold}.csv
done
```

## Output CSV Structure

The output CSV has one row per successfully processed chip and is ordered as:

1. **Metadata**: `chip_id`, `country`
2. **Diagnostic counts**: `num_raw_fields`, `num_invalid_fields`, `num_dropped_small_fields`, `dropped_small_field_fraction`, `min_field_area_px`
3. **Aggregated counts**: `num_fields`
4. **Area statistics**: `mean_area_sqm`, `median_area_sqm`, `mean_area_px`, `area_cv`
5. **Coverage metrics**: `coverage`, `fields_per_covered_area`
6. **Shape statistics**: `mean_aspect_ratio`, `largest_field_fraction`, `mean_compactness`, `mean_rectangularity`, `std_rectangularity`
7. **Perimeter**: `mean_perimeter_m`

**Notes on reproducibility**:
- The `min_field_area_px` column records the threshold used, enabling traceability
- Diagnostic columns show how many fields were filtered at each stage
- To regenerate identical outputs, use the same threshold and input data
- Row ordering is determined by country folder order and alphabetical chip ordering within each country

## Caching and Intermediate Outputs

The module does not cache intermediate results. Each run:
- Discovers and processes all matching chips
- Recomputes all field and chip geometries
- Writes the complete output CSV

This design ensures outputs are always consistent with input data and parameters. For exploratory analysis, the `notebooks/geometry.ipynb` notebook reproduces the full pipeline and can be used to interactively inspect intermediate results.

## Architectural Decisions and Reasoning

### 1. UTM Reprojection for Metric Measurements
Geographic (lat/lon) coordinates distort distance measurements, especially away from the equator. By reprojecting to local UTM *before* computing area and perimeter, all measurements use consistent metric units and are directly comparable across regions with different latitudes.

### 2. Contour-Based Perimeter (Not Axis-Aligned Box Edges)
The perimeter is computed by tracing the field boundary using `skimage.find_contours`, converting to real-world distances, and closing the contour. This is more geometrically accurate than using bounding-box edges, which would severely underestimate perimeter for irregularly shaped fields.

### 3. Regionprops for Aspect Ratio
The aspect ratio uses `major_axis_length / minor_axis_length` from `skimage.regionprops`, which computes the principal axes of the field shape via image moments. This is invariant to field orientation and more robust than axis-aligned measurements.

### 4. Nearest-Neighbor Resampling for Masks
When reprojecting, the module uses nearest-neighbor interpolation instead of bilinear or other methods. This preserves discrete field IDs—bilinear resampling would create non-integer or intermediate values that corrupt the instance mask.

### 5. Post-Compute Filtering
The small-field threshold is applied *after* computing per-field geometry, not during discovery. This decouples expensive geometry computation from the filtering decision and enables threshold sweeps without re-running the full pipeline.

### 6. Per-Chip CSV Rows
One row per chip (not one per field) simplifies downstream clustering and modeling. Field-level details are summarized into chip-level statistics, enabling a clear chip→label workflow.

## Known Limitations and Considerations

1. **Import paths**: `chip_features.py` imports `compute_field_features` using a bare import statement (not a relative import). This assumes the geometry module folder is in `sys.path` when the module is executed. The entry point script handles this, but direct execution of chip_features.py may fail.

2. **Contour boundary**: The perimeter calculation assumes a closed contour. In edge cases (e.g., fields touching the raster boundary), the closing segment might be unexpectedly long. This is rare but worth noting.

3. **Small regions**: Fields with very small area (< 3–4 pixels) may have unstable aspect ratios and compactness values due to discretization effects.

4. **CRS assumptions**: The module assumes the input CRS is either:
   - A recognized geographic CRS (lat/lon), or
   - A recognized projected CRS with valid affine transform
   
   Unrecognized or improperly defined CRS may cause errors.

5. **Memory**: Large datasets (many chips, high resolution) may consume significant memory for the full DataFrame before writing to CSV. Processing is sequential per chip, but the output DataFrame accumulates in memory.

## Testing and Validation

For development and validation:

```bash
# Smoke test: verify pipeline runs with 1 chip per country
python -m src.geometry.extract_features \
    --input_dir data/ftwsubset \
    --max_chips_per_country 1 \
    --output_csv /tmp/test.csv

# Check output structure
python -c "import pandas as pd; df = pd.read_csv('/tmp/test.csv'); print(df.shape, df.columns.tolist())"

# Inspect a single row to verify column values make sense
python -c "import pandas as pd; df = pd.read_csv('/tmp/test.csv'); print(df.iloc[0])"
```

The output CSV can be validated by:
- Checking that `num_fields ≤ num_raw_fields`
- Verifying `dropped_small_field_fraction ∈ [0, 1]`
- Confirming `coverage ∈ [0, 1]`
- Ensuring `mean_compactness ≤ 1.0`
- Verifying `aspect_ratio ≥ 1.0`
