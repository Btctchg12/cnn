# Data Sampling Module

## Overview

The data sampling module contains tools to extract a subset of chip samples from the complete Fields of The World benchmark dataset.

--

# Module Structure

The data module consists of one primary Python file:

- `datasampler.py`
Extracts a specified subset of chip data from a dataset with identical structure to the original dataset.

--

# Expected Dataset Structure

```
input_dir/ 
├── <country>/ 
│   ├── label_masks/ 
│   │   └── instance/ 
│   │       ├── chip_001.tif 
│   │       └── ...
│   ├── s2_images/
│   │   └── window_a/
│   │       ├── chip_001.tif 
│   │       └── ...
│   │   └── window_b/
│   │       ├── chip_001.tif 
│   │       └── ...
│   ├── chips_<country>.parquet
│   └── data_config_<country>.json
```
