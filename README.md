# DESRGAN: Downscaling with Enhanced Super-Resolution Generative Adversarial Network

DESRGAN generates 8× high-resolution (5 km) daily precipitation forecasts for Australia by correcting ensemble seasonal climate forecasts from ACCESS-S1 using a GAN architecture. It produces forecasts up to 217 lead days.

Developed by Rui Wang and [Warren Jin](https://people.csiro.au/J/W/Warren-Jin).

## Introduction

This work addresses the challenge of providing high-resolution, skillful daily weather forecasts for upcoming months. Seasonal Climate Forecasts (SCF) from General Circulation Models (GCM) require downscaling to match local observations. We formulate ensemble downscaling as an optimisation problem and solve it with an 8× Single Image Super-Resolution (SISR) model. DESRGAN is trained on 60 km ACCESS-S1 rainfall forecasts and evaluated against 5 km AWAP observations, outperforming bicubic interpolation, Quantile Mapping, VDSR, and climatology on MAE and CRPS across three representative test years.

![DESRGAN architecture](/img/DESRGANstructure.png)

## Setup

```bash
pip install torch torchvision xarray netCDF4 opencv-python properscoring scipy
```

Training and inference expect the following data layout:

```
access/          # ACCESS-S1 input (60 km) — one subdir per ensemble member
  e01/da_pr_YYYYMMDD_e01.nc
  ...
awap/            # AWAP observations (5 km)
  YYYYMMDD.nc
```

Data access: NCI project [ub7](https://geonetwork.nci.org.au/geonetwork/srv/eng/catalog.search#/metadata/f5023_1291_6579_1882) (ACCESS-S1) and rr8 (AWAP).

## Usage

### 1. Pre-process ACCESS data

Crops to Australia, interpolates to an intermediate grid, and masks oceans:

```bash
python scripts/preprocess_access.py \
    --input_dir ./access \
    --output_dir ./pre_processed \
    --leading_time 7
```

### 2. Generate synthetic AWAP data (local testing only)

```bash
python scripts/generate_sample_awap.py \
    --output_dir ./awap \
    --start_year 2002 \
    --end_year 2003
```

### 3. Train

Edit `config.py` to set `START_TIME`, `END_TIME`, `VERSION`, and hyperparameters, then:

```bash
python train.py
```

Checkpoints are saved to `DESRGAN/checkpoint/v{VERSION}/`.

### 4. Inference

Run DESRGAN on ACCESS data to produce downscaled NetCDF outputs:

```bash
python test.py \
    --checkpoint DESRGAN/checkpoint/v3/model_G_i000010.pth \
    --input_dir ./access \
    --output_dir ./test_output \
    --years 2009 2011
```

### 5. Evaluation

Point `--file_ACCESS_dir` at the inference outputs from step 4 (not raw ACCESS data):

```bash
python eval_DESRGAN.py \
    --file_ACCESS_dir ./test_output/model_G_i000010 \
    --file_AWAP_dir ./awap \
    --output_dir ./eval_results \
    --years 2002 2007 2012
```

## Results

### CRPS comparison
| ![CRPS Skill Score](/img/CRPS_SS_2012-1.png) |
|:--:|
| *Average CRPS Skill Scores across Australia for forecasts made in 2012* |

### MAE comparison
| ![MAE](/img/MAE_2012-1.png) |
|:--:|
| *Average MAE across Australia for daily precipitation forecasts made on 48 initialisation dates in 2012* |

### Visual results

| ![Visual](/img/visual.gif) |
|:--:|
| *5 km precipitation forecasts (ensemble member e01). Lead time changes with each frame; target date shown in right panel* |
