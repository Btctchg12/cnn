import numpy as np

try:
    # Preferred import when used as part of the src.geometry package.
    from .field_features import compute_field_features
except ImportError:  # fallback for direct execution from this folder
    # Fallback import for local script-style execution from geometry/.
    from field_features import compute_field_features


def extract_chip_features(
    mask,
    pixel_area_sqm=1.0,
    pixel_size_m=(1.0, 1.0),
    min_field_area_px=0,
):
    """
    Compute chip-level aggregated geometry features from an instance mask.

    Parameters
    ----------
    mask : np.ndarray
        2D instance mask where:
        - 0 denotes background pixels
        - each non-zero integer denotes one field instance ID
    pixel_area_sqm : float, default 1.0
        Area represented by one pixel, in square meters.
    pixel_size_m : tuple[float, float], default (1.0, 1.0)
        Pixel size as (row_size_m, col_size_m). Used for perimeter scaling.
    min_field_area_px : int, default 0
        Minimum field area in pixels required for a field to be included in
        chip-level aggregation. Use 0 to keep all valid fields.

    Returns
    -------
    dict | None
        Dictionary of chip-level summary features computed across all valid
        fields in the chip. Returns None when no non-background IDs exist or
        when no valid per-field feature rows can be produced.

    Notes
    -----
    This function aggregates per-field geometry produced by
    `compute_field_features` into one summary row per chip.

    This function intentionally keeps a small set of stable geometry features.
    """
    # Collect all unique IDs in the mask and drop the background ID 0.
    field_ids = np.unique(mask)
    field_ids = field_ids[field_ids != 0]

    # No non-background IDs means no fields in this chip.
    if len(field_ids) == 0:
        return None

    if min_field_area_px < 0:
        raise ValueError("min_field_area_px must be non-negative")

    # Compute per-field geometry for each instance ID.
    field_features = []
    num_invalid_fields = 0
    num_dropped_small_fields = 0
    for field_id in field_ids:
        # Isolate one field and compute its geometry features.
        feats = compute_field_features(
            mask,
            int(field_id),
            pixel_area_sqm=pixel_area_sqm,
            pixel_size_m=pixel_size_m,
        )

        # Skip IDs that produce invalid/empty geometry outputs.
        if feats is None:
            num_invalid_fields += 1
            continue

        # Optional cleanup: tiny fields have unstable perimeter/shape metrics
        # and can dominate aggregated chip features in noisy masks.
        if feats["area_px"] < min_field_area_px:
            num_dropped_small_fields += 1
            continue

        field_features.append(feats)

    # If every ID failed extraction or was filtered out, stop here.
    if not field_features:
        return None

    # Convert each per-field metric into NumPy arrays for vectorized summaries.
    areas_sqm = np.asarray([f["area_sqm"] for f in field_features], dtype=float)
    areas_px = np.asarray([f["area_px"] for f in field_features], dtype=float)
    perimeters_m = np.asarray([f["perimeter_m"] for f in field_features], dtype=float)
    compactnesses = np.asarray([f["compactness"] for f in field_features], dtype=float)
    rectangularities = np.asarray([f["rectangularity"] for f in field_features], dtype=float)
    aspect_ratios = np.asarray([f["aspect_ratio"] for f in field_features], dtype=float)

    # Total labeled field area and full chip area (all pixels in the array).
    total_field_area = float(np.sum(areas_sqm))
    chip_area = float(mask.size * pixel_area_sqm)

    # Coverage = fraction of chip occupied by labeled fields.
    coverage = total_field_area / (chip_area + 1e-6)

    chip_features = {
        # Raw and cleanup diagnostics. `num_fields` below is the post-filter
        # count used for aggregation.
        "num_raw_fields": int(len(field_ids)),
        "num_invalid_fields": int(num_invalid_fields),
        "num_dropped_small_fields": int(num_dropped_small_fields),
        "dropped_small_field_fraction": float(num_dropped_small_fields / (len(field_ids) + 1e-6)),
        "min_field_area_px": int(min_field_area_px),

        # Number of valid field instances in the chip.
        "num_fields": len(field_features),

        # Field area summaries.
        "mean_area_sqm": float(np.mean(areas_sqm)),
        "median_area_sqm": float(np.median(areas_sqm)),
        # Mean field size in pixels.
        "mean_area_px": float(np.mean(areas_px)),

        # Coefficient of variation of area: std/mean, captures size variability.
        "area_cv": float(np.std(areas_sqm) / (np.mean(areas_sqm) + 1e-6)),

        # Share of chip pixels covered by fields.
        "coverage": float(coverage),

        # Field count normalized by covered area (density-like measure).
        "fields_per_covered_area": float(len(field_features) / (total_field_area + 1e-6)),

        # Average width/height ratio across fields.
        "mean_aspect_ratio": float(np.mean(aspect_ratios)),

        # Fraction of total field area contributed by the largest field.
        "largest_field_fraction": float(np.max(areas_sqm) / (total_field_area + 1e-6)),

        # Mean shape compactness across fields.
        "mean_compactness": float(np.mean(compactnesses)),

        # Mean area/bounding-box-area ratio across fields.
        "mean_rectangularity": float(np.mean(rectangularities)),

        # Spread of rectangularity values across fields.
        "std_rectangularity": float(np.std(rectangularities)),

        # Optional but clean perimeter summary.
        "mean_perimeter_m": float(np.mean(perimeters_m)),
    }

    # One aggregated feature row representing this entire chip.
    return chip_features
