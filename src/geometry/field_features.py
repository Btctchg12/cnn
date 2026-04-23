import numpy as np
from skimage.measure import find_contours, regionprops

def compute_bbox_dims(field_mask):
    """
    Return tight bounding-box height and width for a binary field mask.

    Parameters
    ----------
    field_mask : np.ndarray
        2D binary-like mask for a single field.

    Returns
    -------
    tuple[int, int]
        (height, width). Returns (0, 0) when the mask has no foreground.
    """
    # Guard against unexpected shapes/types to avoid axis errors.
    if not isinstance(field_mask, np.ndarray):
        raise TypeError("field_mask must be a NumPy array")
    if field_mask.ndim != 2:
        raise ValueError("field_mask must be a 2D array")

    # Convert to bool so "occupied" means foreground pixel present.
    field_mask = field_mask.astype(bool, copy=False)

    # Row/column occupancy vectors: True where at least one field pixel exists.
    rows = np.any(field_mask, axis=1)
    cols = np.any(field_mask, axis=0)

    # Indices of occupied rows/cols define the tight bounding range.
    row_idx = np.where(rows)[0]
    col_idx = np.where(cols)[0]

    # Empty foreground => no valid box.
    if len(row_idx) == 0 or len(col_idx) == 0:
        return 0, 0

    # Inclusive span (+1) from first to last occupied index.
    height = int(row_idx[-1] - row_idx[0] + 1)
    width = int(col_idx[-1] - col_idx[0] + 1)
    return height, width


def compute_perimeter_m(field_mask, pixel_size_row_m, pixel_size_col_m):
    """
    Estimate region perimeter in meters from subpixel contours.

    Parameters
    ----------
    field_mask : np.ndarray
        2D binary mask of one field instance.
    pixel_size_row_m : float
        Pixel size along image rows, in meters.
    pixel_size_col_m : float
        Pixel size along image columns, in meters.

    Returns
    -------
    float
        Estimated perimeter length in meters.
    """
    contours = find_contours(field_mask.astype(np.uint8), level=0.5)
    if not contours:
        return 0.0

    perimeter_m = 0.0
    for contour in contours:
        if len(contour) < 2:
            continue

        deltas = np.diff(contour, axis=0)
        dy_m = deltas[:, 0] * pixel_size_row_m
        dx_m = deltas[:, 1] * pixel_size_col_m
        segment_lengths = np.hypot(dy_m, dx_m)
        perimeter_m += float(np.sum(segment_lengths))

        # Close the contour explicitly for robust length accounting.
        close_dy_m = (contour[0, 0] - contour[-1, 0]) * pixel_size_row_m
        close_dx_m = (contour[0, 1] - contour[-1, 1]) * pixel_size_col_m
        perimeter_m += float(np.hypot(close_dy_m, close_dx_m))

    return perimeter_m


def compute_field_features(mask, field_id, pixel_area_sqm=1.0, pixel_size_m=(1.0, 1.0)):
    """
    Compute geometry features for a single field ID inside an instance mask.

    Parameters
    ----------
    mask : np.ndarray
        2D instance mask where 0 is background and each non-zero integer value
        represents one field instance ID.
    field_id : int
        Field instance ID to isolate and summarize.

    pixel_size_m : tuple[float, float], default (1.0, 1.0)
        Pixel size as (row_size_m, col_size_m). This allows correct metric
        perimeter scaling when pixels are anisotropic.

    Returns
    -------
    dict | None
        Feature dictionary for the selected field, or None if the field does
        not exist / has zero area.
    """
    # Validate mask shape/type before any array operations.
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    # Build a binary mask for exactly one field instance.
    field_mask = (mask == field_id)

    # Area is the count of foreground pixels.
    area_px = int(np.sum(field_mask))

    # Missing field ID in this chip.
    if area_px == 0:
        return None

    pixel_size_row_m, pixel_size_col_m = pixel_size_m
    if pixel_size_row_m <= 0 or pixel_size_col_m <= 0:
        raise ValueError("pixel_size_m must contain positive values")

    # Compute intrinsic shape statistics from skimage.regionprops.
    props = regionprops(field_mask.astype(np.uint8))
    if not props:
        return None
    prop = props[0]

    # Preserve metric area downstream by converting pixel area to square meters.
    area_sqm = float(area_px * pixel_area_sqm)

    # Contour-based perimeter measured in meters, using row/col pixel sizes.
    perimeter_m = float(compute_perimeter_m(field_mask, pixel_size_row_m, pixel_size_col_m))
    if perimeter_m <= 0:
        return None

    # Axis-aligned bounding box dimensions for legacy rectangularity.
    height, width = compute_bbox_dims(field_mask)
    if height == 0 or width == 0:
        return None

    axis_bbox_area_px = max(height * width, 1)

    if hasattr(prop, "axis_major_length"):
        major_axis_length = float(prop.axis_major_length)
        minor_axis_length = float(prop.axis_minor_length)
    else:
        major_axis_length = float(prop.major_axis_length)
        minor_axis_length = float(prop.minor_axis_length)
    if major_axis_length <= 0 or minor_axis_length <= 0:
        return None

    # Compactness: 4πA/P² (closer to 1 is more circle-like). Clamp to 1.0 since
    # perimeter can still be discretization-approximate and may produce >1 noise.
    compactness = 4 * np.pi * area_sqm / (perimeter_m**2 + 1e-6)
    compactness = min(compactness, 1.0)

    # Rectangularity: fraction of axis-aligned bounding box occupied by the field.
    rectangularity = area_px / (axis_bbox_area_px + 1e-6)

    # Aspect ratio uses major/minor axis lengths and is always >= 1.
    aspect_ratio = major_axis_length / (minor_axis_length + 1e-6)

    # Return only numeric primitives for clean downstream DataFrame serialization.
    return {
        "field_id": int(field_id),
        "area_px": area_px,
        "area_sqm": area_sqm,
        "perimeter_m": perimeter_m,
        "compactness": float(compactness),
        "rectangularity": float(rectangularity),
        "aspect_ratio": float(aspect_ratio),
    }
