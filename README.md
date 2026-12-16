# HEPPI-ML_Ensemble_Rainfall_Forecast_Postprocessing
Code accompanying the paper: # Postprocessing of Ensemble Rainfall Forecasts over India with Deep Learning 

Code for the statistical post-processing of 24 h accumulated precipitation
forecasts from the NCMRWF global ensemble over India, on a 0.25° x 0.25°
(128 x 128) latitude-longitude grid, verified against IMD gridded analyses.

A U-Net predicts, at every grid point, the three parameters of a **censored
shifted gamma distribution** (CSGD). Hyperparameters are chosen by **nested year-wise
cross-validation** with Optuna.

The repository contains the complete pipeline, the job scripts that produced
the published results. The large arrays - predicted
parameter fields, trained weights and per-pixel-day CRPS - are not included;
see [Reproducing the released results](#reproducing-the-released-results).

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
convolutions.

**Nested cross-cross testing.** Each of the six years 2019-2024 is held out once
as the outer test year. Within the remaining five development years, Optuna
(TPE sampler, median pruner) searches the learning rate, the batch size and the
number of epochs by leave-one-year-out inner cross-validation, scoring each
inner fold by its pixel-day-weighted validation CRPS at the final epoch.

## Data

The dataset used is based on the Indian subcontinent provided by NCMRWF. In the present study, Day-1 rainfall forecasts from 23 ensemble members of NEPS-G were used for 2019–2024 period.
The daily observed rainfall was obtained from the India Meteorological Department (IMD) gridded rainfall dataset at
0.25◦ × 0.25◦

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


## Provenance and licence

This work started from the code released with *Distributional Regression U-Nets
for the Postprocessing of Precipitation Ensemble Forecasts* by R. Pic,
C. Dombry, P. Naveau and M. Taillardat
([arXiv:2407.02125](https://arxiv.org/abs/2407.02125)), which is MIT licensed
and which the `LICENSE` file reproduces. The U-Net, the CRPS losses and the
`NN_*_model` wrappers derive from that repository. Added here: the NCMRWF/IMD
India configuration on the 0.25° grid, the location-climatology and static
input channels, the per-pixel scaling of this domain, the numerical safeguards
in the losses (parameter clipping, NaN guards, masking of sea points), the
nested year-wise cross-validation with Optuna, the multi-seed final models and
the verification scripts.

References
- Pic, R., Dombry, C., Naveau, P. and Taillardat, M. (2024), arXiv:2407.02125.
- Groenquist, P. et al. (2021), *Deep learning for post-processing ensemble weather forecasts*, Phil. Trans. R. Soc. A.
- Scheuerer, M. and Hamill, T. M. (2015), *Statistical post-processing of ensemble precipitation forecasts by fitting censored, shifted gamma distributions*, Mon. Weather Rev.
- Jordan, A., Krueger, F. and Lerch, S. (2019), *Evaluating probabilistic forecasts with scoringRules*, J. Stat. Softw.
- Jolliffe, I. T. and Primo, C. (2008), *Evaluating rank histograms using decompositions of the chi-square test statistic*, Mon. Weather Rev.
