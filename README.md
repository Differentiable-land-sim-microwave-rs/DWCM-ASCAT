# DWCM-ASCAT

DWCM-ASCAT is a physics-constrained differentiable water cloud model for estimating surface volumetric soil moisture from Advanced Scatterometer (ASCAT) C-band backscatter. The notebook trains the model on prepared ASCAT–MCCA SMAP matchups, selects weights using validation data, and reloads the selected weights for soil moisture retrieval.

The method was used to produce **DWCM ASCAT SM**, a daily 9 km soil moisture dataset over China based on observations from MetOp-A, MetOp-B, and MetOp-C. Access the dataset through the National Tibetan Plateau Data Center (TPDC) for academic research at no cost, subject to the portal's access requirements and the dataset terms. [DWCM ASCAT SM dataset record](https://data.tpdc.ac.cn/en/disallow/a8913857-c99a-4902-82dc-60e46709295a)

## Model

The vegetation branch uses a static network to estimate the scattering coefficient **C** from land-cover information and a dynamic network to estimate effective vegetation optical depth **VC**. The water cloud model limits VC according to a minimum two-way canopy transmissivity and the observed backscatter power. It subtracts the estimated vegetation contribution in the linear power domain and accounts for canopy attenuation to recover soil backscatter. A soil moisture network uses the recovered soil component and auxiliary surface predictors to estimate volumetric soil moisture.

The bare-soil branch uses the observed backscatter as the soil contribution. Both branches train against MCCA SMAP volumetric soil moisture. In the vegetation branch, the mean squared error (MSE) gradient passes through the water cloud model to update the vegetation parameter networks. Samples from multiple grid cells can share one set of model weights within a branch. Run each branch separately when training both.

## Run the notebook

1. Install the dependencies in a Python environment and start JupyterLab. The notebook can also be opened in VS Code with a Jupyter kernel.
2. Put your prepared matchup table in the working directory as `matched.csv`, or list one or more CSV paths in `DATA_FILES` in the first cell. The notebook assigns samples to training, validation, and test sets using their UTC dates.
3. Set the branch and output path in the first cell. Run the cells in order to read the data, train the model, and retrieve soil moisture on the test split.

```bash
python -m pip install -r requirements.txt
jupyter lab
```

Open [DWCM-ASCAT.ipynb](DWCM-ASCAT.ipynb) and select the environment used for installation. The notebook selects CUDA when PyTorch detects it and otherwise uses CPU. Set `DEVICE = "cpu"` to run on CPU explicitly.

### Training CSV format

Each row represents a paired ASCAT observation and MCCA SMAP target. The reader selects fields by name, so the CSV column order can vary. The values enter the network as supplied. Use consistent units and feature scaling across the three splits. The training inputs are already matched within ±6 hours using the nearest valid ASCAT observation for each MCCA SMAP observation in the same grid cell. The reader removes a row if both snow and frozen-soil probabilities exceed 50%.

| Fields | Description |
| --- | --- |
| `lst`, `lai`, `ks_slope`, `ks_curvature` | Land surface temperature, leaf area index, and ASCAT angular-response slope and curvature |
| `igbp` | Integer land-cover code from 0 to 17 |
| `LC_bare`, `LC_crops`, `LC_tree`, `LC_grass`, `LC_shrub` | Land-cover fractions for bare ground, crops, trees, grass, and shrubs |
| `stl1`, `dem`, `slope` | Soil temperature, elevation, and terrain slope |
| `bd`, `clay`, `sand`, `silt` | Bulk density and soil texture variables |
| `sig40` | ASCAT backscatter normalized to the 40° reference incidence angle, in dB |
| `cos_theta` | Cosine of the 40° reference incidence angle used for `sig40`, stored as 0.766 |
| `sm_smap` | MCCA SMAP volumetric soil moisture target, in m³/m³ |
| `ascat_date` | ASCAT UTC date in YYYY-MM-DD format. Alternatively, provide Unix seconds in `ascat_time` or `asact_time`. |
| `snow_prob`, `frozen_prob` | Snow and frozen-soil probabilities on the 0–100 scale for the joint quality screen |

The default partition uses **31 March 2015 through 31 December 2019** for training, **2020** for validation, and **2021–2023** for testing. The ASCAT UTC date determines the period of each prepared pair. The reader reports the snow/frozen and out-of-period exclusions separately.

### Training and inference

The notebook uses AdamW with a batch size of 4096 and trains for up to 3000 epochs. Training stops after 150 epochs without an improvement in validation MSE. The learning rates are 0.002 for the VC and soil moisture networks and 0.0001 for the C network. The notebook reports training and validation MSE each epoch and saves the best checkpoint to `runs/dwcm_best.pt` by default. It reloads that checkpoint to predict soil moisture and report bias, MSE, RMSE, and ubRMSE on the test set.

For new observations, supply a tensor with the 19 input features in the order defined by `FEATURES` and use the loaded checkpoint in the prediction cell. MCCA SMAP soil moisture serves as the training target and the reference for test metrics.

## Daily product

| Property | Specification |
| --- | --- |
| Area | ASCAT-covered areas of China |
| Grid | EASE-Grid 2.0 Global, 9 km |
| Period | June 2007 through December 2023 |
| Time step | One UTC date per file |
| File format | HDF5 (.h5) |
| Orbit products | Ascending, descending, and fused ascending and descending observations |

The ascending files are named `ASCAT_daily_asc_YYYYMMDD.h5`, the descending files `ASCAT_daily_des_YYYYMMDD.h5`, and the fused files `ASCAT_daily_fused_YYYYMMDD.h5`. For example, `ASCAT_daily_fused_20200701.h5` contains the fused grid for 1 July 2020. The fused value uses available valid observations from both orbit directions.

The contributing instruments change through the record. ASCAT-A contributes from June 2007 to November 2021, ASCAT-B from April 2013 to December 2023, and ASCAT-C from November 2019 to December 2023. Coverage and instrument contributions vary by date and grid cell.

### Main HDF5 fields

| Field | Meaning |
| --- | --- |
| `SM` | Daily surface volumetric soil moisture, in m³/m³ |
| `VC` | Daily effective vegetation optical depth, dimensionless |
| `date`, `time` | UTC product date and the corresponding Unix timestamp |
| `latitude`, `longitude`, `row`, `col` | Grid-cell centre coordinates and global EASE-Grid row and column indices |
| `obs_count` | Number of valid ASCAT observations contributing to the daily grid-cell composite |
| `sensors` | Source bitmask with A = 1, B = 2, and C = 4. A sum identifies multiple sensors, and zero indicates no valid ASCAT contribution. |
| `frozen_prob`, `snow_prob` | Frozen-soil and snow quality indicators |
| `wetland`, `topo` | Wetland or water-body and topographic-complexity indicators |
| `mask_subsurface` | Potential subsurface-scattering risk. Values are 0 for no flagged risk, 1 for potential risk, and 255 for missing. |
| `qa_flag` | Daily quality class for SM and VC |

The `qa_flag` values are 0 for no valid data, 1 for best quality, 2 for acceptable quality, and 3 for low reliability. The manual assigns the low-reliability flag when both snow and frozen-soil probabilities exceed 50% or the subsurface-scattering mask is greater than zero. Inspect `qa_flag` and `obs_count` before aggregating daily values. See the product documentation for the full field and quality definitions. [DWCM ASCAT SM dataset record](https://data.tpdc.ac.cn/en/disallow/a8913857-c99a-4902-82dc-60e46709295a)

## Plot a daily product

Download `ASCAT_daily_fused_20200701.h5` from the fused collection on TPDC. From the repository root, install the plotting dependencies and run the example.

```bash
python -m pip install -r examples/requirements.txt
python examples/read_dwcm_ascat_data.py /path/to/ASCAT_daily_fused_20200701.h5
```

The script also accepts ascending and descending files. It plots soil moisture, VC, contributing observation counts, and quality classes. The default `--qa standard` uses flags 1 and 2 for SM and VC. Use `--qa best` for flag 1 only or `--qa valid` to include flag 3. The count and QA panels show all valid SM cells. To include the geographic outlines and South China Sea inset, supply your approved geographic layers through `--province-shp` and `--boundary-shp`. Use `--help` for all options.

![Fused daily soil moisture, effective vegetation optical depth, observation count and quality class on 1 July 2020](examples/daily_product_20200701.png)

File structure and quality flags are documented in the [English product user manual](docs/DWCM_ASCAT_User_Manual.pdf).

## Citation and data use

Cite the dataset using the citation provided on the TPDC record and refer to the associated DWCM-ASCAT article when describing the method. The product manual specifies academic research use and restrictions on redistribution. Follow the current terms listed on the data portal. [Dataset citation and access](https://data.tpdc.ac.cn/en/disallow/a8913857-c99a-4902-82dc-60e46709295a)
