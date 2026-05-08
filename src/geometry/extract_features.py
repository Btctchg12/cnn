import argparse
import traceback
from math import floor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, calculate_default_transform, reproject

from chip_features import extract_chip_features


def iter_chip_paths(input_dir, countries):
    """
    Find all instance-mask chip files in the dataset folder.

    The dataset is organized by country. This function walks through the FTW folder structure
    and returns the path to each chip mask.

    If no country list is provided, all country folders are used. 
    """

    # If no countries are specified, use every folder by default 
    if countries is None:
        countries = [folder.name for folder in input_dir.iterdir() if folder.is_dir()]

    # Process one country at a time 
    for country in countries:
        # Expected FTW layout for instance-mask chips
        chip_folder = input_dir / country / "label_masks" / "instance"

        # Skip countries that do not contain the expected folder
        if not chip_folder.exists():
            print(f"[WARN] Missing chips folder for {country}: {chip_folder}")
            continue

        # Find every .tif mask file in sorted order and yield 
        for chip_path in sorted(chip_folder.glob("*.tif")):
            yield country, chip_path


def get_local_utm_crs(src):
    """
    Compute an appropriate local UTM coordinate system for a raster.

    The raster center location is used to determine the correct UTM zone.
    This allows area and distance measurements to be computed in meters
    instead of geographic degrees.
    """

    # Get the geographic boundaries of the raster
    bounds = src.bounds

    # Compute the center longitude of the raster 
    center_lon = (bounds.left + bounds.right) / 2.0

    # Compute the center latitude of the raster
    center_lat = (bounds.bottom + bounds.top) / 2.0

    # Convert longitude into a UTM zone number. Each UTM zone covers 6 deg of long
    utm_zone = int(floor((center_lon + 180.0) / 6.0)) + 1
    
    # EPSG codes for UTM zones differ by hemisphere: 326xx for northern, 327xx for southern
    epsg = 32600 + utm_zone if center_lat >= 0 else 32700 + utm_zone
    return CRS.from_epsg(epsg)


def load_geometry_mask(src):
    """
    Load one instance mask and get its real-world pixel measurements.

    If the mask is stored in latitude/longitude degrees, it is reprojected
    to a local UTM coordinate system first. This makes area and perimeter
    calculations use meters instead of degrees.

    Returns the mask, pixel area in square meters, and pixel size in meters.
    """

    original_mask = src.read(1)

    # Reproject if raster uses lat/lon coordinates
    if src.crs is not None and src.crs.is_geographic:
        # Choose a local UTM CRS based on the chip location
        target_crs = get_local_utm_crs(src)

        # Create output grid for the reprojected mask 
        target_transform, target_width, target_height = calculate_default_transform(
            src.crs,
            target_crs,
            src.width,
            src.height,
            *src.bounds
        )

        reprojected_mask = np.zeros((target_height, target_width), dtype=original_mask.dtype)

        # Reproject mask into metric coordinate system use nearest-neighbor interpolation to preserve discrete field IDs
        reproject(
            source=original_mask,
            destination=reprojected_mask,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=target_transform,
            dst_crs=target_crs,
            resampling=Resampling.nearest
        )

        # COmpute real world area and size of one pixel 
        pixel_area_sqm = float(abs(target_transform.a * target_transform.e - target_transform.b * target_transform.d))
        pixel_height_m = float(np.hypot(target_transform.b, target_transform.e))
        pixel_width_m = float(np.hypot(target_transform.a, target_transform.d))
        
        return reprojected_mask, pixel_area_sqm, (pixel_height_m, pixel_width_m)

    # If the raster is already projected use its existing transform
    pixel_area_sqm = float(abs(src.transform.a * src.transform.e - src.transform.b * src.transform.d))
    pixel_height_m = float(np.hypot(src.transform.b, src.transform.e))
    pixel_width_m = float(np.hypot(src.transform.a, src.transform.d))
    return original_mask, pixel_area_sqm, (pixel_height_m, pixel_width_m)


def process_dataset(input_dir, countries=None, max_chips_per_country=None, min_field_area_px=0):
    """
    Run geometry feature extraction on a group of chips.

    This function finds chip masks, loads each mask, computes chip-level
    geometry features, and stores the results in one DataFrame.

    Returns an empty DataFrame if no chips are successfully processed.
    """

    chip_feature_rows = []

    # Track how many chips have been processed for each country 
    processed_counts_by_country = {}

    for country, chip_path in iter_chip_paths(input_dir, countries):
        # If a maximum number of chips per country is set, stop once limit is reached
        if max_chips_per_country is not None:
            already_processed = processed_counts_by_country.get(country, 0)

            if already_processed >= max_chips_per_country:
                continue

        try:
            # Read the first raster band as the instance mask
            with rasterio.open(chip_path) as src:
                mask, pixel_area_sqm, pixel_size_m = load_geometry_mask(src)

            # Convert  mask into one aggregated chip feature dictionary
            features = extract_chip_features(
                mask,
                pixel_area_sqm=pixel_area_sqm,
                pixel_size_m=pixel_size_m,
                min_field_area_px=min_field_area_px
            )

            # Skip chip if no valid fields were found 
            if features is None:
                print(f"[SKIP] No valid fields after filtering: {chip_path.name}")
                continue

            # Attach chip metadata
            features["chip_id"] = chip_path.stem
            features["country"] = country

            chip_feature_rows.append(features)
            processed_counts_by_country[country] = processed_counts_by_country.get(country, 0) + 1

        except Exception as e:
            # Report error and continue processing 
            print(f"[ERROR] Failed on {chip_path}:")
            traceback.print_exc()

    # Create df with all chip features 
    df = pd.DataFrame(chip_feature_rows)

    # Keep metadata columns first
    if not df.empty:
        ordered_cols = ["chip_id", "country"] + [
            c for c in df.columns if c not in {"chip_id", "country"}
        ]
        df = df[ordered_cols]

    return df


def main() -> None:
    """Run the full geometry feature extraction pipeline from command line.
    
    This funciton reads user arguments, process the selected chips,
    and save final output as a CSV file. 
    """
    
    # Create command-line argument parser 
    parser = argparse.ArgumentParser(
        description="Extract chip-level geometry features from FTW instance masks."
    )

    # Path to the FTW dataset folder
    parser.add_argument(
        "--input_dir",
        type=Path,
        required=True,
        help="Root folder containing country folders.",
    )

    # Output CSV path
    parser.add_argument(
        "--output_csv",
        type=Path,
        required=True,
        help="Where to save the extracted CSV.",
    )

    # Optional subset of countries to process
    parser.add_argument(
        "--countries",
        nargs="*",
        default=None,
        help="Optional list of countries to process.",
    )

    # Optional limit for faster debugging and testing
    parser.add_argument(
        "--max_chips_per_country",
        type=int,
        default=None,
        help="Optional cap for quick testing.",
    )

    # Optional filter to remove tiny fields that are below a certain area threshold in pixels
    parser.add_argument(
        "--min_field_area_px",
        type=int,
        default=0,
        help=(
            "Minimum field area in pixels to include in chip-level aggregation. "
            "Use 0 for no small-field filtering."
        ),
    )

    # Read user arguments from command line
    args = parser.parse_args()

    # Run full extraction workflow
    df = process_dataset(
        input_dir=args.input_dir,
        countries=args.countries,
        max_chips_per_country=args.max_chips_per_country,
        min_field_area_px=args.min_field_area_px
    )

    # Report summary and exit early if nothing was produced
    print(f"Processed {len(df)} chips.")
    if df.empty:
        print("[WARN] No output rows generated.")
        return

    # Create output folder if it does not already exist
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    
    # Save final features to CSV
    df.to_csv(args.output_csv, index=False)
    print(f"Saved features to {args.output_csv}")


if __name__ == "__main__":
    main()
