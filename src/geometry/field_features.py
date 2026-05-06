import numpy as np
from skimage.measure import find_contours, regionprops

def compute_bbox_dims(field_mask):
    """
    Compute the height and width of the smallest box that contains the field.

    The bounding box is aligned with the image axes and tightly wraps around
    the foreground pixels of the field.

    Returns (0, 0) if the mask is empty.
    """
    # Check for unexpected shapes/types to avoid errors
    if not isinstance(field_mask, np.ndarray):
        raise TypeError("field_mask must be a NumPy array")
    if field_mask.ndim != 2:
        raise ValueError("field_mask must be a 2D array")

    # Convert to boolean: True = field pixel, False = background
    field_mask = field_mask.astype(bool, copy=False)

    # Check which row and col contain any field pixels
    # True = row/col includes part of the field, False = fully background
    rows = np.any(field_mask, axis=1)
    cols = np.any(field_mask, axis=0)

    # Get the row and col numbers of nonbackground pixels
    row_idx = np.where(rows)[0]
    col_idx = np.where(cols)[0]

    # Empty foreground => no valid box
    if len(row_idx) == 0 or len(col_idx) == 0:
        return 0, 0

    # Compute box height and width from the first to last occupied row/col
    height = int(row_idx[-1] - row_idx[0] + 1)
    width = int(col_idx[-1] - col_idx[0] + 1)
    return height, width


def compute_perimeter_m(field_mask, pixel_height_m, pixel_width_m):
    """
    Compute the perimeter length of a field from its binary mask.

    The field boundary is traced using contour points, and the distances
    between neighboring points are summed to estimate the perimeter in meters.

    Returns 0.0 if no valid boundary is found.
    """

    # Find boundary lines around the field
    contours = find_contours(field_mask.astype(np.uint8), level=0.5)

    # No field found
    if not contours:
        return 0.0

    total_perimeter_m = 0.0

    for contour_points in contours:
        # Need at least 2 points to form a line
        if len(contour_points) < 2:
            continue

        # Compute movement between consecutive contour points
        point_steps = np.diff(contour_points, axis=0)

        # Convert row/column movement into real-world meter distances
        vertical_steps_m = point_steps[:, 0] * pixel_height_m
        horizontal_steps_m = point_steps[:, 1] * pixel_width_m

        # Compute length of each small boundary segment
        segment_lengths_m = np.hypot(vertical_steps_m, horizontal_steps_m)

        # Add all segment lengths together
        total_perimeter_m += float(np.sum(segment_lengths_m))

        # Connect last contour point back to first point so the boundary forms a closed loop
        closing_vertical_m = (contour_points[0, 0] - contour_points[-1, 0]) * pixel_height_m
        closing_horizontal_m = (contour_points[0, 1] - contour_points[-1, 1]) * pixel_width_m
        closing_length_m = np.hypot(closing_vertical_m, closing_horizontal_m)

        total_perimeter_m += float(closing_length_m)

    return total_perimeter_m


def compute_field_features(mask, field_id, pixel_area_sqm=1.0, pixel_size_m=(1.0, 1.0)):
    """
    Compute geometry measurements for one field in an instance mask.

    The mask contains many fields. Each field has its own ID number.
    This function selects one field ID and measures its size, boundary length,
    compactness, rectangularity, and elongation.

    Returns None if the field is missing or cannot be measured safely.
    """
    # Check that mask is a 2D NumPy array
    if not isinstance(mask, np.ndarray):
        raise TypeError("mask must be a NumPy array")
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")

    # Build a binary mask for one field instance
    field_mask = (mask == field_id)

    # Area = count of foreground pixels
    area_px = int(np.sum(field_mask))

    # Missing field ID in this chip
    if area_px == 0:
        return None

    pixel_size_row_m, pixel_size_col_m = pixel_size_m

    # Validate pixel size inputs
    if pixel_size_row_m <= 0 or pixel_size_col_m <= 0:
        raise ValueError("pixel_size_m must contain positive values")

    # Use skimage to get shape properties 
    props = regionprops(field_mask.astype(np.uint8))
    if not props:
        return None
    prop = props[0]

    # convert area to square meters
    area_sqm = float(area_px * pixel_area_sqm)

    # Contour-based perimeter calculation in meters
    perimeter_m = float(compute_perimeter_m(field_mask, pixel_size_row_m, pixel_size_col_m))
    if perimeter_m <= 0:
        return None

    # Get height and width of bounding box
    height, width = compute_bbox_dims(field_mask)
    if height == 0 or width == 0:
        return None

    # Compute area of bounding box in pixels
    axis_bbox_area_px = max(height * width, 1)

    # Get major and minor axis lengths
    if hasattr(prop, "axis_major_length"):
        major_axis_length = float(prop.axis_major_length)
        minor_axis_length = float(prop.axis_minor_length)
    else:
        major_axis_length = float(prop.major_axis_length)
        minor_axis_length = float(prop.minor_axis_length)
    if major_axis_length <= 0 or minor_axis_length <= 0:
        return None

    # Compactness = 4piA/P^2 (closer to 1 is more circle-like). Clamp to 1.0 
    compactness = 4 * np.pi * area_sqm / (perimeter_m**2 + 1e-6)
    compactness = min(compactness, 1.0)

    # Rectangularity = fraction of axis-aligned bounding box occupied by the field
    rectangularity = area_px / (axis_bbox_area_px + 1e-6)

    # Aspect ratio uses major/minor axis lengths and is always >= 1
    aspect_ratio = major_axis_length / (minor_axis_length + 1e-6)

    return {
        "field_id": int(field_id),
        "area_px": area_px,
        "area_sqm": area_sqm,
        "perimeter_m": perimeter_m,
        "compactness": float(compactness),
        "rectangularity": float(rectangularity),
        "aspect_ratio": float(aspect_ratio)
    }
