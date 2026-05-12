import random
import shutil
import pandas as pd
from pathlib import Path

SOURCE_ROOT = Path(r"C:\Users\Tyler Lin\Downloads\ftwdata") #set this to local location of full dataset
DEST_ROOT = Path(r"C:\Users\Tyler Lin\Downloads\ftwsubset_test") #define subset folder to be created
TOTAL_TARGET = 6000
BASELINE = 100
SEED = 42
CHIP_ID_COLUMN = "aoi_id"

#only look at parts of the dataset we are interested in (e.g. not semantic segmentation masks)
SUBFOLDERS = [
    "label_masks/instance",
    "s2_images/window_a",
    "s2_images/window_b",
]

def get_country_dirs(source_root: Path) -> list[Path]:
    return [d for d in source_root.iterdir() if d.is_dir()]

#find files containing [chip_id] in filename
def find_chip_files(subfolder: Path, chip_id: str) -> list[Path]:
    return list(subfolder.glob(f"{chip_id}.*"))

#grab chips that have matching id files in all needed subfolders
def get_valid_chip_ids(country_dir: Path, chip_ids: list[str]) -> list[str]:
    valid = []
    for chip_id in chip_ids:
        all_found = True
        for subfolder_rel in SUBFOLDERS:
            subfolder = country_dir/subfolder_rel
            matches = find_chip_files(subfolder, chip_id)
            if not matches:
                all_found = False
                break
        if all_found:
            valid.append(chip_id)
    return valid

#calculate sample target chip amounts per country based on specified baseline and total target chip amount
def compute_sample_targets(country_dirs: list[Path], baseline: int, total_target: int) -> dict[str, int]:
    country_sizes = {}
    for country_dir in country_dirs:
        #each country has a parquet file listing information about each chip
        parquet_files = list(country_dir.glob("*.parquet"))
        df = pd.read_parquet(parquet_files[0], columns=[CHIP_ID_COLUMN])
        country_sizes[country_dir.name] = len(df)

    #set baseline to defined baseline (100 for this project) or total chips, whichever is smaller
    targets = {}
    baseline_total = 0
    for country, size in country_sizes.items():
        targets[country] = min(baseline, size)
        baseline_total += targets[country]

    remainder = total_target - baseline_total

    #fill rest of chips by sampling proportionally from remaining countries
    remaining_countries = {
        country: size for country, size in country_sizes.items() if size > baseline
    }

    remaining_chips = sum(remaining_countries.values())
    
    for country, size in remaining_countries.items():
        extra = int(remainder*(size/remaining_chips))
        targets[country]+=extra
    
    return targets

#sampling method
def process_country(country_dir: Path, dest_root: Path, target: int, seed: int):
    parquet_files = list(country_dir.glob("*.parquet"))
    parquet_path = parquet_files[0]
    df = pd.read_parquet(parquet_path)

    target = min(target, len(df))
    rng = random.Random(seed)
    collected = []
    remaining = df[CHIP_ID_COLUMN].astype(str).tolist()
    rng.shuffle(remaining)
    pointer = 0 #tracks where we are in remaining pool

    while len(collected) < target:
        needed = target - len(collected)

        if pointer >= len(remaining):
            break
        
        #new batch
        batch_ids = remaining[pointer: pointer + needed]
        pointer += len(batch_ids)

        #append valid chips from new batch to total collected chips
        valid = get_valid_chip_ids(country_dir, batch_ids)
        collected.extend(valid)

    df_sampled = df[df[CHIP_ID_COLUMN].astype(str).isin(collected)]
    dest_country = dest_root/country_dir.relative_to(country_dir.parent)
    dest_country.mkdir(parents=True, exist_ok=True)
    df_sampled.to_parquet(dest_country/parquet_path.name, index=False) #create new parquet for subset

    #each country has a json file that we also copy over
    for json_file in country_dir.glob("*.json"):
        shutil.copy2(json_file, dest_country/json_file.name)
    
    #create subset folder with same hierarchy as original dataset
    for chip_id in collected:
        for subfolder_rel in SUBFOLDERS:
            subfolder = country_dir/subfolder_rel
            for src_file in find_chip_files(subfolder, chip_id):
                dest_file = dest_country/subfolder_rel/src_file.name
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_file, dest_file)

if __name__ == "__main__":
    country_dirs = get_country_dirs(SOURCE_ROOT)
    targets = compute_sample_targets(country_dirs, BASELINE, TOTAL_TARGET)
    
    for country_dir in sorted(country_dirs):
        print(f"\nProcessing {country_dir.name}")
        process_country(country_dir, DEST_ROOT, targets[country_dir.name], SEED)
