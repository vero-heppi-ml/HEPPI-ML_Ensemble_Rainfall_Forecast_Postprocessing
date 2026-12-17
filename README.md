# HEPPI-ML-Ensemble-Rainfall-Forecast-Postprocessing
**Postprocessing of Ensemble Rainfall Forecasts over India with Deep Learning** 

This repository contains the code for the ML-based post-processing of 24 h accumulated precipitation
forecasts from the NCMRWF global ensemble over India, on a 0.25° x 0.25°
latitude-longitude grid, verified against IMD gridded analyses using distributional regression U-Net.

The repository contains the complete pipeline, the job scripts that produced
the published results. However, the large arrays - predicted
parameter fields, trained weights and per-pixel-day CRPS - are not included.

- [Method](#method)
- [Data](#data)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Running the pipeline](#running-the-pipeline)
- [Provenance and licence](#provenance-and-licence)

## Method

**Model.** The U-Net of Groenquist et al. (2021): a 32-filter stem at full
resolution, then `depth` encoder stages with 64 and 128 filters, a matching
decoder with skip connections, and a final 3 x 3 convolution giving the three
parameter fields. The released configuration uses `depth = 2` and ordinary
convolutions. The U-Net predicts, at every grid point, the three parameters of a **censored
shifted gamma distribution** (CSGD). Hyperparameters are chosen by **nested year-wise
cross-validation** with Optuna.


## Data
The dataset used is provided by NCMRWF India. The 23-member Day-1 ensemble precipitation forecasts from the NEPS-G system are available through the ECMWF TIGGE archive: https://ecds.ecmwf.int/datasets/tigge-forecasts. The gridded rainfall observations from the India Meteorological Department (IMD) are available at https://www.imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html.

## Repository layout

```
unet/
  pipeline.py           data loading, preprocessing, model, CRPS scoring (shared)
  nested_cv.py          stage 1: nested CV with Optuna, plus the final model per fold
  final_multiseed.py    stage 2: final models for several seeds, parameters averaged
utils/
  unet_india.py         U-Net, per-pixel scaling, CRPS losses, Keras wrappers
  scores.py             fair ensemble CRPS, CSGD cdf/quantile, Jolliffe-Primo tests
  maps.py               model grid and the CRPSS map
metrics/
  score_nested_cv.py    stage 3a: CRPS, CRPSS and maps, per year and pooled
  verify_nested_cv.py   stage 3b: ROC, reliability, Brier skill, rank histograms
preprocessing/
  ensemble_stats.py     raw ensemble members -> the four predictor fields
jobs/
  env.sh                paths and modules, sourced by every job script
  job_nested_cv.sh      stage 1 as a six-task GPU array, one outer fold per task
  job_final_3seed.sh    stage 2 as a six-task GPU array
  job_postprocess.sh    stage 3, CPU only
output/                 released result

```

Every script is runnable on its own and documents its arguments with
`--help`; the job scripts show the settings that produced the released results.

## Installation

Python 3.9 with TensorFlow 2.8:

```bash
python3 -m venv tf_env39
source tf_env39/bin/activate
pip install -r requirements.txt
```

TensorFlow 2.8 needs CUDA 11.3 and cuDNN 8.2 for GPU training. Training was
done on one NVIDIA A100; the post-processing scripts need no GPU. On an HPC
system with environment modules, put the module commands in `jobs/env.sh`.

## Running the pipeline

With SLURM, from the `jobs/` directory:

```bash
sbatch job_nested_cv.sh                  # stage 1: six outer folds, two GPUs at a time
sbatch job_final_3seed.sh                # stage 2: three seeds per fold
sbatch job_postprocess.sh nested_cv_3seed  # stage 3: scores, maps, verification
```

Stage 1 is resumable: a fold stopped by the walltime continues from its Optuna
journal when the same array index is resubmitted, and a fold whose search has
already finished exits in seconds.


```bash
export UNET_DATA_DIR=/path/to/data

cd unet
python3 nested_cv.py --outer_index 0 --log_inputs --loc_clim \
    --depths 2 --batch_sizes 8,16,32,64 --epoch_choices 10,15,20,30,40 --n_trials 30
python3 nested_cv.py --summary                     # once all six folds are done

python3 final_multiseed.py --outer_index 0 --seeds 42,43,44 --log_inputs --loc_clim

cd ../metrics
python3 score_nested_cv.py nested_cv_3seed
python3 verify_nested_cv.py nested_cv_3seed
```

`score_nested_cv.py` and `verify_nested_cv.py` check every path before writing
and refuse to write outside this repository; the input data are only read.


## Base reference code

This work started from the code released with *Distributional Regression U-Nets
for the Postprocessing of Precipitation Ensemble Forecasts* by R. Pic,
C. Dombry, P. Naveau and M. Taillardat
([arXiv:2407.02125](https://arxiv.org/abs/2407.02125)), which is MIT licensed
and which the `LICENSE` file reproduces. 


## Acknowledgment
This work was supported by the HEavy Precipitation forecast Postprocessing for India with Machine Learning (HEPPI-ML) project under the Weather and Climate Science for Service Partnership (WCSSP) India programme, funded by the UK Government’s International Science Partnerships Fund, with the UK Met Office as a delivery partner, and by the Natural Environment Research Council (NERC; grant no. NE/X014827/1) through the Bridge project. 
We thank the National Centre for Medium Range Weather Forecasting (NCMRWF), India, for providing the NEPS-G ensemble rainfall forecasts. We also thank Romain Pic, Clément Dombry, Philippe Naveau, and Maxime Taillardat for making their distributional regression U-Net code publicly available. We gratefully acknowledge the use of the
University of Birmingham’s BlueBEAR High Performance Computing (HPC) service for model training and evaluation
