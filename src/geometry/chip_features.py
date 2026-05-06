import numpy as np

from field_features import compute_field_features

def extract_chip_features(mask, pixel_area_sqm=1.0, pixel_size_m=(1.0, 1.0), min_field_area_px=0):
    """
    Compute one summary row of geometry features for an entire chip.

    The mask contains many field instances. This function measures each field
    separately, optionally removes very small fields, and then summarizes all
    remaining fields into chip-level features.

    Returns None if the chip has no valid fields.
    """
    # Find all unique IDs in the mask and drop the background ID 0
    all_field_ids = np.unique(mask)
    field_ids = all_field_ids[all_field_ids != 0]

    # If no field IDs, the chip is empty
    if len(field_ids) == 0:
        return None

    if min_field_area_px < 0:
        raise ValueError("min_field_area_px must be non-negative")

    # Compute per-field geometry for each instance ID
    valid_field_features = []

    # Track how many fields were skipped and why 
    num_invalid_fields = 0
    num_dropped_small_fields = 0

    for field_id in field_ids:
        # Compute geometry features for every field 
        field_feature = compute_field_features(mask, int(field_id), pixel_area_sqm=pixel_area_sqm, pixel_size_m=pixel_size_m)

        # Skip IDs that produce invalid/empty geometry outputs
        if field_feature is None:
            num_invalid_fields += 1
            continue

        # Remove tiny fields that are below chosen threshold
        if field_feature["area_px"] < min_field_area_px:
            num_dropped_small_fields += 1
            continue

        valid_field_features.append(field_feature)

    # If all fields were invalid or dropped return None
    if not valid_field_features:
        return None

    # Convert each per-field metric into NumPy arrays for summaries
    areas_sqm = np.asarray([f["area_sqm"] for f in valid_field_features], dtype=float)
    areas_px = np.asarray([f["area_px"] for f in valid_field_features], dtype=float)
    perimeters_m = np.asarray([f["perimeter_m"] for f in valid_field_features], dtype=float)
    compactnesses = np.asarray([f["compactness"] for f in valid_field_features], dtype=float)
    rectangularities = np.asarray([f["rectangularity"] for f in valid_field_features], dtype=float)
    aspect_ratios = np.asarray([f["aspect_ratio"] for f in valid_field_features], dtype=float)

    # Total area covered by valid fields
    total_field_area_sqm = float(np.sum(areas_sqm))

    # Total area of the whole chip, including background
    total_chip_area_sqm = float(mask.size * pixel_area_sqm)

    # Fraction of the chip covered by fields
    field_coverage = total_field_area_sqm / (total_chip_area_sqm + 1e-6)

    # Count after invalid/small fields are removed
    num_valid_fields = len(valid_field_features)

    chip_features = {
        # Diagnostic counts 
        "num_raw_fields": int(len(field_ids)),
        "num_invalid_fields": int(num_invalid_fields),
        "num_dropped_small_fields": int(num_dropped_small_fields),
        "dropped_small_field_fraction": float(num_dropped_small_fields / (len(field_ids) + 1e-6)),
        "min_field_area_px": int(min_field_area_px),

        # Number of valid field instances in the chip
        "num_fields": len(num_valid_fields),

        # Field area summaries
        "mean_area_sqm": float(np.mean(areas_sqm)),
        "median_area_sqm": float(np.median(areas_sqm)),
        "mean_area_px": float(np.mean(areas_px)),

        # Coefficient of variation of area = std/mean, captures size variability
        "area_cv": float(np.std(areas_sqm) / (np.mean(areas_sqm) + 1e-6)),

        # How much of the chip is covered by fields
        "coverage": float(field_coverage),

        # Number of fields per square meter of covered area, fragmentation measure
        "fields_per_covered_area": float(len(valid_field_features) / (total_field_area_sqm + 1e-6)),

        # Mean elongation of fields
        "mean_aspect_ratio": float(np.mean(aspect_ratios)),

        # Fraction of total field area contributed by the largest field, dominance measure
        "largest_field_fraction": float(np.max(areas_sqm) / (total_field_area_sqm + 1e-6)),

        # Mean shape compactness across fields
        "mean_compactness": float(np.mean(compactnesses)),

        # Mean area/bounding-box-area ratio across fields
        "mean_rectangularity": float(np.mean(rectangularities)),

        # Spread of rectangularity values across fields
        "std_rectangularity": float(np.std(rectangularities)),

        # Mean boundary length
        "mean_perimeter_m": float(np.mean(perimeters_m))
    }

    return chip_features
